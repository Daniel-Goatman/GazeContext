import Foundation
import AppKit
import GazeContextCore
import GazeEstimator
import TextBoxTracker
import DictationRunner

@MainActor
final class GazeContextSessionController {
    private let overlayController = CornerBracketOverlayController(
        appearance: CornerBracketAppearance(
            style: .diagonalTwoCorner,
            strokeWidth: 1.8,
            cornerRadius: 12.0,
            armLength: 22.0,
            boxPaddingPoints: 8.0,
            alpha: 0.85
        ),
        springConfig: OverlaySpringAnimator.Config(
            positionStiffness: 280.0,
            positionDamping: 33.5,
            opacityStiffness: 170.0,
            opacityDamping: 26.0
        )
    )
    private let screenCapturer = ScreenFrameCapturer(targetFPS: 3.0)
    private let faceExtractor = VisionFaceLandmarkExtractor()
    private let sharedCameraFeeder = SharedCameraFrameFeeder(maxFPS: 28.0, maxWidth: 960, jpegQuality: 0.72)
    private let calibrationController = CalibrationOverlayController()
    private let micRecorder = MicrophoneRecorder()
    private let parakeetClient = ParakeetTranscriptionClient()
    // Full-frame `.fast` Vision OCR (~28ms on 1920x1080) with tighter paragraph clustering
    // so separate paragraphs stay cleanly framed instead of merging into giant columns.
    private let textDetector = FullFrameVisionTextDetector(
        mode: .fast,
        usesLanguageCorrection: false,
        clusterConfig: TextBlockClusterer.Config(
            maxVerticalGapFactor: 1.32,
            minVerticalGapAllowance: 0.007,
            columnGutterThreshold: 0.035
        )
    )
    private let ocrQueue = DispatchQueue(label: "com.gazecontext.ocr", qos: .utility)
    private let storage: SessionStorage

    // Use z-score-standardized linear Ridge model + 5-frame median + smooth One-Euro filter
    // for live webcam tracking so 5-point calibration never overfits or explodes to screen edges.
    private var gazePipeline = GazePipeline(
        model: LiveLinearGazeModel(lambda: 5.0),
        filter: MedianOneEuroGazeFilter(windowSize: 5, minCutoff: 0.45, beta: 0.015, dCutoff: 1.0)
    )
    // Snappier stability-gated dwell config: rejects <0.45s glances while jumping to a newly
    // fixated section in ~0.65-0.8s instead of ~1.5-2.0s.
    private var stabilizer = VelocityGatedDwellStabilizer(
        config: VelocityGatedDwellStabilizer.Config(
            saccadeVelocityThreshold: 1.4,
            decayTau: 0.85,
            fixationGain: 1.65,
            initialLockScore: 0.35,
            hysteresisMargin: 0.18,
            minSwitchScore: 0.42,
            minHoldDuration: 0.50,
            minCandidateFixationDuration: 0.55,
            softHitRadius: 0.055,
            minGazeConfidence: 0.20
        )
    )
    private var timeline = GazeContextTimeline()
    // Calibrated directly from live MediaPipe 6-point EAR telemetry:
    // - Both eyes open: relL ≈ 0.90–1.05, relR ≈ 0.90–1.05
    // - Bilateral blink: BOTH drop to rel < 0.25 (asymmetry < 0.12)
    // - Single-eye wink: winking eye drops to rel 0.08–0.35 while the open eye naturally
    //   cheek-squints to rel 0.50–0.87 (asymmetry 0.35–0.57).
    // Setting bilateralBlinkRelativeThreshold=0.35 & openRelativeThreshold=0.45 prevents
    // cheek-squinting during a wink from being misclassified as a bilateral blink.
    private var winkDetector = WinkDetector(
        config: WinkDetectorConfig(
            closedRelativeThreshold: 0.48,
            openRelativeThreshold: 0.45,
            minAsymmetry: 0.25,
            bilateralBlinkRelativeThreshold: 0.35,
            blinkRefractoryDuration: 0.12,
            holdDuration: 0.06,
            cooldownDuration: 0.85,
            maxAbsYaw: 0.45,
            minFaceConfidence: 0.35,
            maxMissedFrames: 3,
            baselineTau: 3.0
        )
    )
    private let shutterSound: NSSound? = NSSound(
        contentsOfFile: "/System/Library/Components/CoreAudio.component/Contents/SharedSupport/SystemSounds/system/Screen Capture.aif",
        byReference: true
    )
    private var gazeLookback = GazeLookbackBuffer(retentionDuration: 1.5)
    private var latestBlocks: [ScreenTextBlock] = []
    private var latestGazePoint: NormalizedPoint?
    private var isOCRInFlight = false
    public private(set) var isCalibrating = false
    public private(set) var hasLiveCalibration = false
    public private(set) var isWinkCaptureEnabled = true
    public private(set) var winkCaptureScope: WinkCaptureScope = .windowUnderGaze
    public var isWinkSoundEnabled = true
    public private(set) var isAutoInsertEnabled = true
    private let autoInsertService = AutoInsertService()
    private var lastWinkCaptureUptime: TimeInterval = -.infinity
    private let minWinkCaptureInterval: TimeInterval = 0.80

    private var gazeWorkerClient: ExternalGazeWorkerClient?
    private var gazeTask: Task<Void, Never>?
    private var scrollMonitor: Any?
    private var activeLockedRect: NormalizedRect?
    private var activeWindowRect: NormalizedRect?
    private var lastActiveAppName: String?
    private var scrollOffsetY: Double = 0.0
    private var lastScrollEventTime: TimeInterval = 0.0
    private var lastTimelineRecordTime: TimeInterval = -.infinity
    private var lastRecordedBlockID: String?
    private var lastStatusMessage: String?
    private var demoTimer: Timer?
    private var sessionStartTime: TimeInterval?
    private var sessionID: String?
    private var sessionDirURL: URL?
    private var currentAudioURL: URL?
    private var screenFrameCount = 0
    private var gazeFrameCount = 0
    /// `"nose"` = pure 3D nose-arrow ray (default), `"hybrid"` = 3D nose-arrow + MediaPipe eye blendshape assist.
    public private(set) var mediaPipeMode: String = "nose"
    private var winkCaptureCount = 0
    private var sessionWinkCaptures: [(timestamp: TimeInterval, path: String, appName: String)] = []

    public private(set) var isSessionActive = false
    public private(set) var isDemoRunning = false
    public var onStatusChange: ((String) -> Void)?
    public var onWinkCapture: ((String) -> Void)?

    init() {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let sessionsRoot = home.appendingPathComponent("Documents/GazeContext/sessions", isDirectory: true)
        self.storage = SessionStorage(rootDirectory: sessionsRoot)
        if !loadSavedCalibration() {
            precalibrateDefault()
        }
    }

    private var calibrationFileURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Documents/GazeContext/calibration.json")
    }

    private var noseCalibrationFileURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Documents/GazeContext/nose_calibration.json")
    }

    private func makeMediaPipeWorkerConfig(mode: String? = nil) -> ExternalGazeWorkerConfig {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let venvPython = "\(home)/Documents/GazeContext/.venv-gaze/bin/python"
        let scriptPath = "\(home)/Documents/GazeContext/python/gaze_mediapipe_worker.py"
        let modelPath = "\(home)/Documents/GazeContext/models/face_landmarker.task"
        let selectedMode = mode ?? mediaPipeMode
        return ExternalGazeWorkerConfig(
            executablePath: venvPython,
            arguments: [
                "-u",
                scriptPath,
                "--stdin-jpeg",
                "--mode", selectedMode,
                "--fps", "30",
                "--model", modelPath,
                "--calibration", noseCalibrationFileURL.path
            ]
        )
    }

    func toggleTrackingMode() -> Bool {
        mediaPipeMode = (mediaPipeMode == "nose") ? "hybrid" : "nose"
        let isHybrid = (mediaPipeMode == "hybrid")
        logLine("Switched MediaPipe tracking mode to: \(isHybrid ? "3D Nose + Eye Assist" : "3D Nose Arrow")")
        if isSessionActive {
            restartMediaPipeGazeStream()
        }
        return isHybrid
    }

    func runLiveCalibration() async {
        guard !isCalibrating else { return }
        if isSessionActive {
            _ = await stopSession()
        }
        stopDemo()

        isCalibrating = true
        defer { isCalibrating = false }

        do {
            let client = ExternalGazeWorkerClient(config: makeMediaPipeWorkerConfig(mode: "nose"))
            let result = try await calibrationController.runMediaPipeFivePointCalibration(
                using: client,
                cameraFeeder: sharedCameraFeeder
            ) { [weak self] msg in
                self?.onStatusChange?(msg)
            }
            let payload: [String: Any] = [
                "wx": result.wx,
                "wy": result.wy,
                "samples": result.sampleCount,
                "updatedAt": ISO8601DateFormatter().string(from: Date())
            ]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted])
            try data.write(to: noseCalibrationFileURL, options: .atomic)
            hasLiveCalibration = true
            logLine("MediaPipe 3D nose-arrow 5-point calibration saved (\(result.sampleCount) samples): wx=\(result.wx), wy=\(result.wy)")
            onStatusChange?("Calibrated 3D Nose (\(result.sampleCount) samples)")
        } catch {
            logLine("Calibration ERROR: \(error)")
            onStatusChange?("Calibration failed: \(error.localizedDescription)")
        }
    }

    private func saveCalibration(_ samples: [CalibrationSample]) {
        if let data = try? JSONEncoder().encode(samples) {
            try? data.write(to: calibrationFileURL, options: .atomic)
        }
    }

    private func loadSavedCalibration() -> Bool {
        guard let data = try? Data(contentsOf: calibrationFileURL),
              let samples = try? JSONDecoder().decode([CalibrationSample].self, from: data),
              samples.count >= 10 else {
            return false
        }
        do {
            try gazePipeline.calibrate(with: samples)
            hasLiveCalibration = true
            logLine("Loaded saved live calibration (\(samples.count) samples).")
            return true
        } catch {
            return false
        }
    }

    var sessionsRootURL: URL { storage.rootDirectory }

    func toggleOverlayStyle() -> CornerBracketStyle {
        let next: CornerBracketStyle = overlayController.appearance.style == .diagonalTwoCorner
            ? .fourCorner
            : .diagonalTwoCorner
        overlayController.setStyle(next)
        return next
    }

    func toggleAutoInsert() -> Bool {
        isAutoInsertEnabled.toggle()
        logLine("Auto-insert on finish \(isAutoInsertEnabled ? "enabled" : "disabled").")
        return isAutoInsertEnabled
    }

    func toggleWinkCapture() -> Bool {
        isWinkCaptureEnabled.toggle()
        winkDetector.reset()
        logLine("Wink-to-screenshot \(isWinkCaptureEnabled ? "enabled" : "disabled").")
        return isWinkCaptureEnabled
    }

    func cycleWinkCaptureScope() -> WinkCaptureScope {
        let all = WinkCaptureScope.allCases
        let idx = all.firstIndex(of: winkCaptureScope) ?? 0
        winkCaptureScope = all[(idx + 1) % all.count]
        logLine("Wink capture scope set to: \(winkCaptureScope.displayName)")
        return winkCaptureScope
    }

    func startSession() async {
        guard !isSessionActive else { return }
        stopDemo()

        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        let id = "session-\(formatter.string(from: Date()))"
        self.sessionID = id
        let dir = storage.rootDirectory.appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        self.sessionDirURL = dir

        self.stabilizer.reset()
        self.winkDetector.reset()
        self.gazeLookback.reset()
        self.timeline = GazeContextTimeline()
        self.latestBlocks = []
        self.isOCRInFlight = false
        self.screenFrameCount = 0
        self.gazeFrameCount = 0
        self.winkCaptureCount = 0
        self.sessionWinkCaptures = []
        self.lastTimelineRecordTime = -.infinity
        self.lastRecordedBlockID = nil
        self.lastStatusMessage = nil
        self.sessionStartTime = ProcessInfo.processInfo.systemUptime
        self.isSessionActive = true

        overlayController.show()
        onStatusChange?("Starting capture...")
        logLine("Starting live session \(id)...")

        // 1. Start MediaPipe 3D Nose-Arrow gaze stream + passive scroll-tracking monitor
        restartMediaPipeGazeStream()
        startScrollMonitor()
        // Prime Electron/Chromium accessibility tree early so auto-insert
        // can immediately read focused editable elements when dictation finishes.
        autoInsertService.primeFrontmostApplicationAccessibility()

        // Pre-warm Parakeet MLX in the background while the user is talking so stopping the
        // session transcribes in ~0.4s instead of waiting ~3s for a cold model load.
        let client = self.parakeetClient
        Task.detached(priority: .utility) {
            try? await client.start()
        }

        // 2. Start microphone recording
        let audioURL = dir.appendingPathComponent("recording.wav")
        self.currentAudioURL = audioURL
        do {
            try micRecorder.startRecording(to: audioURL)
            logLine("Microphone recording started.")
        } catch {
            logLine("Microphone ERROR: \(error)")
            onStatusChange?("Mic unavailable (gaze+OCR only): \(error.localizedDescription)")
        }

        // 3. Start global screen capture + single-flight OCR
        screenCapturer.onFrame = { [weak self] frame in
            Task { @MainActor [weak self] in
                await self?.handleScreenFrame(frame)
            }
        }
        do {
            try await screenCapturer.start()
            logLine("ScreenCaptureKit started successfully.")
        } catch {
            logLine("ScreenCaptureKit ERROR: \(error)")
            onStatusChange?("Screen capture unavailable: \(error.localizedDescription)")
        }

        onStatusChange?("Recording + Gaze Active")
    }

    func stopSession() async -> URL? {
        guard isSessionActive else { return nil }
        isSessionActive = false
        let targetPIDAtStop = NSWorkspace.shared.frontmostApplication?.processIdentifier

        stopScrollMonitor()
        sharedCameraFeeder.stop()
        gazeTask?.cancel()
        gazeTask = nil
        gazeWorkerClient?.stop()
        gazeWorkerClient = nil
        faceExtractor.stop()
        await screenCapturer.stop()
        overlayController.hide()

        let recordedURL = micRecorder.stopRecording()
        let endElapsed = sessionElapsedTime()
        timeline.finish(at: endElapsed)

        onStatusChange?("Transcribing with Parakeet...")

        var segments: [TranscriptSegment] = []
        if let recordedURL, FileManager.default.fileExists(atPath: recordedURL.path) {
            do {
                let res = try await parakeetClient.transcribe(audioURL: recordedURL, sessionTimeOffset: 0.0)
                segments = timeline.attachContext(to: res.segments)
            } catch {
                segments = [
                    TranscriptSegment(
                        startTime: 0,
                        endTime: endElapsed,
                        text: "[Transcription failed: \(error.localizedDescription)]",
                        contextRefID: timeline.contextID(at: endElapsed * 0.5)
                    )
                ]
            }
        }

        let id = sessionID ?? "session-\(Int(Date().timeIntervalSince1970))"

        // Prioritize context chunks actually referenced by speech segments so the pasted prompt
        // stays focused and concise (fall back to all chunks if no speech was recorded).
        let referencedIDs = Set(segments.compactMap(\.contextRefID))
        let exportChunks: [ContextChunk]
        if !referencedIDs.isEmpty {
            exportChunks = timeline.contextIndex.chunks.filter { referencedIDs.contains($0.id) }
        } else {
            exportChunks = timeline.contextIndex.chunks
        }

        var md = TranscriptAssembler().renderMarkdown(
            sessionTitle: "GazeContext Session (\(id))",
            segments: segments,
            chunks: exportChunks
        )

        // Append any wink screenshots captured during the session so coding agents get both
        // the spoken transcript, referenced text blocks, AND every annotated screenshot path.
        if !sessionWinkCaptures.isEmpty {
            md += "\n## Wink Screenshots\n\n"
            for (idx, cap) in sessionWinkCaptures.enumerated() {
                md += "- **Wink #\(idx + 1)** (\(cap.appName) @ \(String(format: "%.1fs", cap.timestamp))): `\(cap.path)`\n"
            }
        }

        // Copy to clipboard AND auto-insert via Cmd+V into focused text field.
        let insertResult: AutoInsertResult
        if isAutoInsertEnabled {
            insertResult = await autoInsertService.insertByPasting(md, dictatedIntoPID: targetPIDAtStop)
        } else {
            let pasteboard = NSPasteboard.general
            pasteboard.clearContents()
            pasteboard.setString(md, forType: .string)
            insertResult = .copiedOnly(reason: "Auto-insert disabled")
        }

        let export = SessionExport(
            sessionID: id,
            segments: segments,
            chunks: exportChunks
        )
        let savedDir = try? storage.saveSession(export: export, markdown: md)
        NSSound(named: NSSound.Name("Glass"))?.play()
        switch insertResult {
        case .pasted(let appName):
            logLine("Session \(id) finished: auto-inserted \(md.count) chars into \(appName) (\(segments.count) speech segments, \(exportChunks.count) ctx, \(sessionWinkCaptures.count) shots).")
            onStatusChange?("Inserted into \(appName) (\(exportChunks.count) ctx, \(sessionWinkCaptures.count) shots)")
        case .copiedOnly(let reason):
            logLine("Session \(id) finished: \(reason) — \(md.count) chars (\(segments.count) speech segments, \(exportChunks.count) ctx, \(sessionWinkCaptures.count) shots).")
            onStatusChange?("Copied to clipboard (\(exportChunks.count) ctx, \(sessionWinkCaptures.count) shots)")
        }
        return savedDir
    }

    func toggleSimulatedDemo() {
        if isDemoRunning {
            stopDemo()
        } else {
            startDemo()
        }
    }

    private func startDemo() {
        // Stop any active live session so empty OCR locks don't overwrite the demo brackets.
        if isSessionActive {
            isSessionActive = false
            gazeTask?.cancel()
            gazeTask = nil
            gazeWorkerClient?.stop()
            gazeWorkerClient = nil
            faceExtractor.stop()
            _ = micRecorder.stopRecording()
            Task { await screenCapturer.stop() }
        }
        isDemoRunning = true
        overlayController.update(gazePoint: nil)
        overlayController.show()
        let boxes: [NormalizedRect] = [
            NormalizedRect(x: 0.08, y: 0.14, width: 0.36, height: 0.28),
            NormalizedRect(x: 0.52, y: 0.14, width: 0.40, height: 0.32),
            NormalizedRect(x: 0.52, y: 0.54, width: 0.38, height: 0.26),
            NormalizedRect(x: 0.08, y: 0.52, width: 0.36, height: 0.30)
        ]
        var idx = 0
        overlayController.update(targetRect: boxes[0])
        onStatusChange?("Demo Overlay Active")
        print("[GazeContext] Demo overlay started (4 animated boxes).")
        fflush(stdout)
        demoTimer = Timer.scheduledTimer(withTimeInterval: 2.2, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self, self.isDemoRunning else { return }
                idx = (idx + 1) % boxes.count
                self.overlayController.update(targetRect: boxes[idx])
            }
        }
    }

    private func stopDemo() {
        demoTimer?.invalidate()
        demoTimer = nil
        if isDemoRunning {
            isDemoRunning = false
            overlayController.hide()
            onStatusChange?("Idle")
        }
    }

    private func handleScreenFrame(_ frame: CapturedScreenFrame) async {
        guard isSessionActive, !isOCRInFlight else { return }
        isOCRInFlight = true
        defer { isOCRInFlight = false }

        let gazeHint = latestGazePoint
        let detector = textDetector
        let image = frame.image
        let appName = frame.appName
        let windowTitle = frame.windowTitle

        // Run synchronous Vision OCR on a dedicated serial GCD queue (never the Swift
        // cooperative thread pool!) so webcam gaze streaming and UI never starve.
        let blocks: [ScreenTextBlock] = await withCheckedContinuation { continuation in
            ocrQueue.async {
                let detected = (try? detector.detectTextBlocks(
                    in: image,
                    gazeHint: gazeHint,
                    appName: appName,
                    windowTitle: windowTitle
                )) ?? []
                continuation.resume(returning: detected)
            }
        }

        guard isSessionActive else { return }
        // Clip/filter blocks strictly inside the active gazed window (excluding macOS menu bar & Dock)
        // so brackets never spill out of Chrome/Cursor onto the Dock or background windows.
        let probePoint = gazeHint ?? NormalizedPoint(x: 0.5, y: 0.5)
        let windowInfo = ScreenFrameCapturer.queryWindowUnder(normalizedPoint: probePoint)
        let windowBounds = windowInfo?.normalizedRect
        self.activeWindowRect = windowBounds

        // If the user switched to a different app (e.g. a loading screen with no text),
        // immediately clear the previous app's lock so stale brackets don't linger.
        let currentApp = windowInfo?.appName ?? frame.appName
        if let prevApp = lastActiveAppName, let curr = currentApp, prevApp != curr {
            stabilizer.reset()
            activeLockedRect = nil
            scrollOffsetY = 0.0
            overlayController.update(targetRect: nil)
        }
        lastActiveAppName = currentApp

        let filteredBlocks: [ScreenTextBlock] = blocks.compactMap { block in
            var rect = block.boundingBox
            // Reject menu bar and Dock regions
            if rect.maxY < 0.03 || rect.minY > 0.905 {
                return nil
            }
            if let win = windowBounds {
                // Keep only blocks whose center falls inside the active app window,
                // and clamp their bounding box cleanly inside the window edges.
                guard win.contains(rect.center, padding: 0.005) else { return nil }
                guard let clipped = rect.intersection(win) else { return nil }
                guard clipped.width > 0.012, clipped.height > 0.008 else { return nil }
                rect = clipped
            }
            var copy = block
            copy.boundingBox = rect
            return copy
        }

        self.latestBlocks = filteredBlocks
        if filteredBlocks.isEmpty {
            stabilizer.reset()
            activeLockedRect = nil
            scrollOffsetY = 0.0
            overlayController.update(targetRect: nil)
        } else if ProcessInfo.processInfo.systemUptime - lastScrollEventTime > 0.18 {
            // Only zero the scroll offset once scrolling has paused briefly, avoiding
            // a double-jump while the user is mid-scroll.
            self.scrollOffsetY = 0.0
        }
        self.screenFrameCount += 1
        if screenFrameCount == 1 || screenFrameCount % 6 == 0 {
            logLine("Screen frame #\(screenFrameCount): detected \(filteredBlocks.count)/\(blocks.count) in-window text blocks (app=\(currentApp ?? "?"))")
        }
    }

    /// Computes the scrollable content viewport inside the active app window (insetting the
    /// top title/tab bar chrome so scroll-shifted brackets never slide into toolbars or outside the app).
    private func contentViewportRect() -> NormalizedRect? {
        guard let win = activeWindowRect else { return nil }
        let topChromeInset = min(0.065, win.height * 0.12)
        let edgeInset = 0.006
        let y = win.minY + topChromeInset
        let h = max(0.05, win.height - topChromeInset - edgeInset)
        let x = win.minX + edgeInset
        let w = max(0.05, win.width - 2.0 * edgeInset)
        return NormalizedRect(x: x, y: y, width: w, height: h)
    }

    private func startScrollMonitor() {
        stopScrollMonitor()
        scrollOffsetY = 0.0
        scrollMonitor = NSEvent.addGlobalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
            let dyPoints: CGFloat = event.hasPreciseScrollingDeltas
                ? event.scrollingDeltaY
                : event.scrollingDeltaY * 12.0
            Task { @MainActor [weak self] in
                self?.handleScrollDelta(dyPoints: Double(dyPoints))
            }
        }
    }

    private func stopScrollMonitor() {
        if let monitor = scrollMonitor {
            NSEvent.removeMonitor(monitor)
            scrollMonitor = nil
        }
        scrollOffsetY = 0.0
        activeLockedRect = nil
    }

    private func handleScrollDelta(dyPoints: Double) {
        guard isSessionActive, let baseRect = activeLockedRect else { return }
        let screenH = Double(NSScreen.main?.frame.height ?? 1080.0)
        guard screenH > 1 else { return }

        lastScrollEventTime = ProcessInfo.processInfo.systemUptime
        // In macOS NSEvent, scrollingDeltaY > 0 moves page content DOWN (increasing top-left Y).
        scrollOffsetY += dyPoints / screenH
        scrollOffsetY = min(max(scrollOffsetY, -0.45), 0.45)

        var shifted = baseRect
        shifted.y += scrollOffsetY
        if let contentWin = contentViewportRect() {
            // If the scrolled block leaves the app's content viewport, fade out smoothly
            // instead of squishing or spilling into the toolbar / Dock.
            if shifted.minY < contentWin.minY || shifted.maxY > contentWin.maxY {
                overlayController.update(targetRect: nil)
            } else {
                overlayController.update(targetRect: shifted)
            }
        } else {
            overlayController.update(targetRect: shifted)
        }
    }

    private func logLine(_ message: String) {
        let line = "[GazeContext] \(message)\n"
        print(line, terminator: "")
        fflush(stdout)
        let logURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Documents/GazeContext/gaze-context.log")
        if let data = line.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: logURL.path),
               let handle = try? FileHandle(forWritingTo: logURL) {
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: data)
                try? handle.close()
            } else {
                try? data.write(to: logURL)
            }
        }
    }

    private func restartMediaPipeGazeStream() {
        sharedCameraFeeder.stop()
        gazeTask?.cancel()
        gazeWorkerClient?.stop()
        let client = ExternalGazeWorkerClient(config: makeMediaPipeWorkerConfig())
        self.gazeWorkerClient = client
        let modeLabel = mediaPipeMode

        gazeTask = Task { [weak self] in
            guard let self else { return }
            self.logLine("Starting MediaPipe 3D gaze worker via shared AVCaptureSession (mode=\(modeLabel))...")
            do {
                let stream = client.startDetailed()
                try await self.sharedCameraFeeder.start(requestPermission: true) { jpegData in
                    client.sendLengthPrefixedFrame(jpegData)
                }
                for try await frame in stream {
                    if Task.isCancelled { break }
                    await self.handleMediaPipeFrame(frame)
                }
            } catch {
                if !Task.isCancelled {
                    self.logLine("MediaPipe worker ERROR: \(error)")
                    await MainActor.run {
                        self.onStatusChange?("Gaze worker error: \(error.localizedDescription)")
                    }
                }
            }
            self.sharedCameraFeeder.stop()
        }
    }

    private func handleMediaPipeFrame(_ frame: ExternalGazeDetailedFrame) async {
        guard isSessionActive else { return }
        let now = sessionElapsedTime()
        var sample = frame.gazeSample
        sample.timestamp = now
        latestGazePoint = sample.point
        overlayController.update(gazePoint: sample.point)

        let isOnScreen = frame.onScreen ?? true
        let state = stabilizer.update(gaze: sample, blocks: latestBlocks)

        // Only show brackets when there is a clear, active focus point on screen:
        // hide if nose is turned away, no blocks exist, or stability dropped below threshold.
        let hasClearFocus = isOnScreen
            && !latestBlocks.isEmpty
            && state.lockedBlock != nil
            && state.stabilityScore >= 0.22

        if hasClearFocus, let rect = state.lockedBlock?.boundingBox {
            activeLockedRect = rect
            var shifted = rect
            shifted.y += scrollOffsetY
            if let contentWin = contentViewportRect() {
                if shifted.minY < contentWin.minY || shifted.maxY > contentWin.maxY {
                    overlayController.update(targetRect: nil)
                } else {
                    overlayController.update(targetRect: shifted)
                }
            } else {
                overlayController.update(targetRect: shifted)
            }
        } else {
            activeLockedRect = nil
            overlayController.update(targetRect: nil)
        }

        // Feed gaze lookback + geometric EAR (falling back to blendshapes if absent) into
        // WinkDetector ONLY when the nose ray is within the screen bounds (+12% edge padding),
        // so blinking while turned away from the screen never triggers a false capture.
        gazeLookback.append(timestamp: now, gazePoint: sample.point, lockedBlock: hasClearFocus ? state.lockedBlock : nil)
        if isWinkCaptureEnabled {
            if !isOnScreen {
                winkDetector.reset()
            } else if let openness = frame.resolvedEyeOpenness {
                let leftOpen = openness.left
                let rightOpen = openness.right
                let winkFeatures = FaceLandmarkFeatures(
                    timestamp: now,
                    leftPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                    rightPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                    eyeOpenness: 0.5 * (leftOpen + rightOpen),
                    leftEyeOpenness: leftOpen,
                    rightEyeOpenness: rightOpen,
                    noseTip: sample.point,
                    faceCenter: NormalizedPoint(x: 0.5, y: 0.5),
                    faceScale: 0.3,
                    yaw: 0.0,
                    pitch: 0.0,
                    roll: 0.0,
                    pupilConfidence: 0.95,
                    faceConfidence: sample.confidence
                )
                if let winkEvent = winkDetector.update(with: winkFeatures) {
                    handleWinkCapture(event: winkEvent, fallbackState: state)
                }
            }
        }

        gazeFrameCount += 1
        if gazeFrameCount == 1 || gazeFrameCount % 30 == 0 {
            let lockLabel = hasClearFocus ? (state.lockedBlock?.id ?? "none") : "none"
            logLine(String(format: "Gaze #%d: (%.2f, %.2f) onScreen=%@ earL=%.3f earR=%.3f bL=%.2f bR=%.2f blocks=%d lock=%@",
                           gazeFrameCount, sample.point.x, sample.point.y,
                           isOnScreen ? "yes" : "no",
                           frame.earLeft ?? -1, frame.earRight ?? -1,
                           frame.blinkLeft ?? -1, frame.blinkRight ?? -1,
                           latestBlocks.count, lockLabel))
        }

        // Only index meaningful gazed text blocks (>= 1.2s dwell & >= 15 chars), and throttle
        // timeline indexing to transitions or 2 Hz (instead of 30 Hz) so MainActor stays O(1)
        // even during long 30+ minute sessions.
        if hasClearFocus,
           let block = state.lockedBlock,
           state.dwellDuration >= 1.2,
           block.text.trimmingCharacters(in: .whitespacesAndNewlines).count >= 15 {
            let blockChanged = (block.id != lastRecordedBlockID)
            if blockChanged || (now - lastTimelineRecordTime) >= 0.5 {
                lastTimelineRecordTime = now
                lastRecordedBlockID = block.id
                if let record = timeline.record(state: state, screenshotFilenameProvider: { [weak self] ctxID in
                    guard let self, let dir = self.sessionDirURL else { return nil }
                    let filename = "\(ctxID).png"
                    let url = dir.appendingPathComponent(filename)
                    do {
                        try self.screenCapturer.cropAndSaveLatest(normalizedRect: block.boundingBox, to: url)
                        return filename
                    } catch {
                        return nil
                    }
                }) {
                    let statusText = "Recording [\(record.chunk.id)]"
                    if statusText != lastStatusMessage {
                        lastStatusMessage = statusText
                        onStatusChange?(statusText)
                    }
                }
            }
        }
    }

    private func handleLandmarkFeatures(_ features: FaceLandmarkFeatures) async {
        guard isSessionActive else { return }
        let now = sessionElapsedTime()
        var timedFeatures = features
        timedFeatures.timestamp = now

        guard var sample = try? gazePipeline.process(timedFeatures) else { return }
        sample.timestamp = now
        latestGazePoint = sample.point
        overlayController.update(gazePoint: sample.point)

        let state = stabilizer.update(gaze: sample, blocks: latestBlocks)
        overlayController.update(state: state)
        gazeLookback.append(timestamp: now, gazePoint: sample.point, lockedBlock: state.lockedBlock)

        if isWinkCaptureEnabled, let winkEvent = winkDetector.update(with: timedFeatures) {
            handleWinkCapture(event: winkEvent, fallbackState: state)
        }

        gazeFrameCount += 1
        if gazeFrameCount == 1 || gazeFrameCount % 30 == 0 {
            let lockLabel = state.lockedBlock?.id ?? "none"
            logLine(String(format: "Gaze #%d: (%.2f, %.2f) L=%.2f R=%.2f src=%@ blocks=%d lock=%@",
                           gazeFrameCount, sample.point.x, sample.point.y,
                           timedFeatures.leftEyeOpenness, timedFeatures.rightEyeOpenness,
                           sample.source.rawValue, latestBlocks.count, lockLabel))
        }

        if let record = timeline.record(state: state, screenshotFilenameProvider: { [weak self] ctxID in
            guard let self, let dir = self.sessionDirURL, let rect = state.lockedBlock?.boundingBox else { return nil }
            let filename = "\(ctxID).png"
            let url = dir.appendingPathComponent(filename)
            do {
                try self.screenCapturer.cropAndSaveLatest(normalizedRect: rect, to: url)
                return filename
            } catch {
                return nil
            }
        }) {
            onStatusChange?("Recording [\(record.chunk.id)]")
        }
    }

    private func handleWinkCapture(event: WinkEvent, fallbackState: LockedTargetState) {
        let uptimeNow = ProcessInfo.processInfo.systemUptime
        guard (uptimeNow - lastWinkCaptureUptime) >= minWinkCaptureInterval else {
            return
        }
        lastWinkCaptureUptime = uptimeNow

        guard let frame = screenCapturer.latestFrame else {
            logLine("Wink (\(event.eye.rawValue)) detected but no screen frame available yet.")
            return
        }

        let snapshot = gazeLookback.snapshotBeforeWink(onsetTime: event.onsetTime)
        let gazePoint = snapshot?.gazePoint ?? latestGazePoint ?? NormalizedPoint(x: 0.5, y: 0.5)

        let windowInfo: ScreenFrameCapturer.WindowRegionInfo? = (winkCaptureScope == .windowUnderGaze)
            ? ScreenFrameCapturer.queryWindowUnder(normalizedPoint: gazePoint)
            : nil

        do {
            // Omit lockedBlock highlight on wink screenshots — only draw the crisp GAZE TARGET
            // crosshair since the user is often looking at non-text UI elements.
            let annotated = try GazeScreenshotAnnotator.annotate(
                fullScreenImage: frame.image,
                gazePoint: gazePoint,
                lockedBlock: nil,
                scope: winkCaptureScope,
                windowBounds: windowInfo?.normalizedRect,
                appName: windowInfo?.appName ?? frame.appName,
                windowTitle: windowInfo?.windowTitle ?? frame.windowTitle
            )

            winkCaptureCount += 1
            let capturesDir = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Documents/GazeContext/captures", isDirectory: true)
            let formatter = DateFormatter()
            formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
            let timestampSlug = formatter.string(from: Date())
            let archiveURL = capturesDir.appendingPathComponent("wink-\(timestampSlug)-\(winkCaptureCount).png")
            try? FileManager.default.createDirectory(at: capturesDir, withIntermediateDirectories: true)
            try? annotated.pngData.write(to: archiveURL, options: .atomic)

            if let sessionDir = sessionDirURL {
                let sessionURL = sessionDir.appendingPathComponent("wink-\(winkCaptureCount).png")
                try? annotated.pngData.write(to: sessionURL, options: .atomic)
            }

            overlayController.triggerCaptureFlash(at: gazePoint, cropRect: annotated.cropRect)
            if isWinkSoundEnabled {
                shutterSound?.stop()
                shutterSound?.play()
            }

            let appLabel = annotated.appName ?? "Screen"
            sessionWinkCaptures.append((
                timestamp: sessionElapsedTime(),
                path: archiveURL.path,
                appName: appLabel
            ))
            logLine(String(
                format: "Wink capture #%d (%@ eye, hold=%.0fms, relL=%.2f relR=%.2f): gaze=(%.2f, %.2f) app=%@ scope=%@ saved=%@",
                winkCaptureCount, event.eye.rawValue, event.holdDuration * 1000.0,
                event.leftRelativeOpenness, event.rightRelativeOpenness,
                gazePoint.x, gazePoint.y, appLabel, winkCaptureScope.rawValue, archiveURL.lastPathComponent
            ))
            let summary = "Wink captured (\(appLabel)) → Clipboard"
            onStatusChange?(summary)
            onWinkCapture?(summary)
        } catch {
            logLine("Wink capture ERROR: \(error)")
        }
    }

    private func sessionElapsedTime() -> TimeInterval {
        guard let start = sessionStartTime else { return 0 }
        return max(0, ProcessInfo.processInfo.systemUptime - start)
    }

    private func precalibrateDefault() {
        let sim = GazeSimulator(seed: 7)
        let samples = sim.generateCalibrationSequence(targets: CalibrationGrid.ninePoint(), samplesPerPoint: 8)
        try? gazePipeline.calibrate(with: samples)
    }
}
