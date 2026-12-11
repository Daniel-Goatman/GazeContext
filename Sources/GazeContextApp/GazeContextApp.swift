import Foundation
import AppKit
import GazeContextCore
import GazeEstimator
import TextBoxTracker
import DictationRunner

@MainActor
final class MenuBarAppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private let controller = GazeContextSessionController()
    private let hotkeyManager = GlobalHotkeyManager()

    private var toggleSessionItem: NSMenuItem!
    private var autoInsertItem: NSMenuItem!
    private var trackingModeItem: NSMenuItem!
    private var winkCaptureItem: NSMenuItem!
    private var winkScopeItem: NSMenuItem!
    private var demoItem: NSMenuItem!
    private var styleItem: NSMenuItem!
    private var statusLineItem: NSMenuItem!

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.isVisible = true
        if let button = statusItem.button {
            if let icon = NSImage(systemSymbolName: "viewfinder", accessibilityDescription: "GazeContext") {
                icon.isTemplate = true
                button.image = icon
                button.title = ""
            } else {
                button.title = "◎"
            }
            button.toolTip = "GazeContext — Gaze + Dictation Context"
        }

        let menu = NSMenu()
        statusLineItem = NSMenuItem(title: "Status: Idle", action: nil, keyEquivalent: "")
        statusLineItem.isEnabled = false
        menu.addItem(statusLineItem)
        menu.addItem(.separator())

        toggleSessionItem = NSMenuItem(title: "Start Dictation + Gaze Session  (⌃⌥G)", action: #selector(toggleSession), keyEquivalent: "s")
        toggleSessionItem.target = self
        menu.addItem(toggleSessionItem)

        autoInsertItem = NSMenuItem(title: "Auto-Insert on Finish: ON", action: #selector(toggleAutoInsert), keyEquivalent: "i")
        autoInsertItem.target = self
        menu.addItem(autoInsertItem)

        let calibrateItem = NSMenuItem(title: "Calibrate 3D Nose Arrow (5-Point, ~5s)", action: #selector(runCalibration), keyEquivalent: "c")
        calibrateItem.target = self
        menu.addItem(calibrateItem)

        trackingModeItem = NSMenuItem(title: "Tracking Mode: 3D Nose Arrow (MediaPipe)", action: #selector(toggleTrackingMode), keyEquivalent: "m")
        trackingModeItem.target = self
        menu.addItem(trackingModeItem)

        winkCaptureItem = NSMenuItem(title: "Wink-to-Screenshot: On", action: #selector(toggleWinkCapture), keyEquivalent: "w")
        winkCaptureItem.target = self
        menu.addItem(winkCaptureItem)

        winkScopeItem = NSMenuItem(title: "Wink Scope: \(controller.winkCaptureScope.displayName)", action: #selector(cycleWinkScope), keyEquivalent: "")
        winkScopeItem.target = self
        menu.addItem(winkScopeItem)

        demoItem = NSMenuItem(title: "Preview Smooth Corner Overlay (Demo)", action: #selector(toggleDemo), keyEquivalent: "d")
        demoItem.target = self
        menu.addItem(demoItem)

        styleItem = NSMenuItem(title: "Bracket Style: Diagonal 2-Corner", action: #selector(toggleStyle), keyEquivalent: "b")
        styleItem.target = self
        menu.addItem(styleItem)

        menu.addItem(.separator())

        let openFolderItem = NSMenuItem(title: "Open Sessions Folder", action: #selector(openSessionsFolder), keyEquivalent: "o")
        openFolderItem.target = self
        menu.addItem(openFolderItem)

        let screenPermItem = NSMenuItem(title: "Open Screen Recording Settings...", action: #selector(openScreenRecordingSettings), keyEquivalent: "")
        screenPermItem.target = self
        menu.addItem(screenPermItem)

        let axPermItem = NSMenuItem(title: "Open Accessibility Settings...", action: #selector(openAccessibilitySettings), keyEquivalent: "")
        axPermItem.target = self
        menu.addItem(axPermItem)

        let quitItem = NSMenuItem(title: "Quit GazeContext", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        statusItem.menu = menu

        controller.onStatusChange = { [weak self] text in
            guard let self else { return }
            self.statusLineItem.title = "Status: \(text)"
            if let button = self.statusItem.button {
                let symbol = self.controller.isSessionActive ? "record.circle.fill" : "viewfinder"
                if let icon = NSImage(systemSymbolName: symbol, accessibilityDescription: "GazeContext") {
                    icon.isTemplate = !self.controller.isSessionActive
                    button.image = icon
                }
                button.toolTip = "GazeContext — \(text)"
            }
        }
        controller.onWinkCapture = { [weak self] _ in
            guard let self, let button = self.statusItem.button else { return }
            if let camIcon = NSImage(systemSymbolName: "camera.viewfinder", accessibilityDescription: "Wink Captured") {
                camIcon.isTemplate = false
                button.image = camIcon
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
                guard let self, let button = self.statusItem.button else { return }
                let symbol = self.controller.isSessionActive ? "record.circle.fill" : "viewfinder"
                if let icon = NSImage(systemSymbolName: symbol, accessibilityDescription: "GazeContext") {
                    icon.isTemplate = !self.controller.isSessionActive
                    button.image = icon
                }
            }
        }
        let hotkeyRegistered = hotkeyManager.registerControlOptionG { [weak self] in
            self?.toggleSession()
        }
        print("[GazeContext] Menu bar icon ready (global hotkey ⌃⌥G registered=\(hotkeyRegistered)).")
        fflush(stdout)
    }

    @objc private func toggleSession() {
        Task { @MainActor in
            if controller.isSessionActive {
                toggleSessionItem.title = "Start Dictation + Gaze Session  (⌃⌥G)"
                _ = await controller.stopSession()
            } else {
                toggleSessionItem.title = "Stop Session & Copy Context  (⌃⌥G)"
                await controller.startSession()
            }
        }
    }

    @objc private func toggleAutoInsert() {
        let enabled = controller.toggleAutoInsert()
        autoInsertItem.title = enabled ? "Auto-Insert on Finish: ON" : "Auto-Insert on Finish: OFF"
    }

    @objc private func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func runCalibration() {
        Task { @MainActor in
            await controller.runLiveCalibration()
        }
    }

    @objc private func toggleTrackingMode() {
        let isHybrid = controller.toggleTrackingMode()
        trackingModeItem.title = isHybrid
            ? "Tracking Mode: 3D Nose + Eye Assist (MediaPipe)"
            : "Tracking Mode: 3D Nose Arrow (MediaPipe)"
    }

    @objc private func toggleWinkCapture() {
        let enabled = controller.toggleWinkCapture()
        winkCaptureItem.title = enabled
            ? "Wink-to-Screenshot: On"
            : "Wink-to-Screenshot: Off"
    }

    @objc private func cycleWinkScope() {
        let scope = controller.cycleWinkCaptureScope()
        winkScopeItem.title = "Wink Scope: \(scope.displayName)"
    }

    @objc private func toggleDemo() {
        controller.toggleSimulatedDemo()
        toggleSessionItem.title = controller.isSessionActive
            ? "Stop Session & Copy Context"
            : "Start Dictation + Gaze Session"
        demoItem.title = controller.isDemoRunning
            ? "Stop Overlay Demo"
            : "Preview Smooth Corner Overlay (Demo)"
    }

    @objc private func openScreenRecordingSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc private func toggleStyle() {
        let style = controller.toggleOverlayStyle()
        styleItem.title = style == .diagonalTwoCorner
            ? "Bracket Style: Diagonal 2-Corner"
            : "Bracket Style: 4-Corner"
    }

    @objc private func openSessionsFolder() {
        try? FileManager.default.createDirectory(at: controller.sessionsRootURL, withIntermediateDirectories: true)
        NSWorkspace.shared.open(controller.sessionsRootURL)
    }

    @objc private func quitApp() {
        NSApplication.shared.terminate(nil)
    }
}

@main
@MainActor
struct GazeContextMain {
    static func main() {
        let args = CommandLine.arguments
        if args.contains("--demo-system-test") {
            let semaphore = DispatchSemaphore(value: 0)
            Task.detached {
                await runHeadlessSystemDemo()
                semaphore.signal()
            }
            semaphore.wait()
            return
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let delegate = MenuBarAppDelegate()
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }

    private static func runHeadlessSystemDemo() async {
        print("=== GazeContext End-to-End Headless System Demo ===")
        do {
            let workspace = SyntheticWorkspaceRenderer.render()
            var gazePipeline = DefaultGazePipeline.makeRecommended()
            let simulator = GazeSimulator(seed: 42)
            let calSamples = simulator.generateCalibrationSequence(
                targets: CalibrationGrid.ninePoint(),
                samplesPerPoint: 10
            )
            try gazePipeline.calibrate(with: calSamples)

            let detector = GazeROIVisionTextDetector(roiWidthFraction: 0.45, roiHeightFraction: 0.45, mode: .accurate)
            let stabilizer = TextBoxTrackerDefaults.makeDefaultStabilizer()
            let timeline = GazeContextTimeline()

            // Simulate looking at Pane 0 (0-6s), Pane 1 (6-12s), returning to Pane 0 (12-18s).
            let targets: [(duration: TimeInterval, paneIndex: Int)] = [
                (6.0, 0),
                (6.0, 1),
                (6.0, 0)
            ]
            var rng = SeededGenerator(seed: 101)
            var t: TimeInterval = 0.0
            let dt: TimeInterval = 1.0 / 30.0
            var cachedBlocks: [ScreenTextBlock] = []
            var frameIndex = 0

            for seg in targets {
                let pane = workspace.regions[seg.paneIndex]
                let steps = Int(seg.duration / dt)
                for _ in 0..<steps {
                    let features = simulator.synthesizeFeatures(
                        for: pane.rect.center,
                        timestamp: t,
                        isBlinking: false,
                        isPupilDropout: false,
                        rng: &rng
                    )
                    let sample = try gazePipeline.process(features)
                    if frameIndex % 8 == 0 {
                        cachedBlocks = try detector.detectTextBlocks(in: workspace.image, gazeHint: sample.point)
                    }
                    let state = stabilizer.update(gaze: sample, blocks: cachedBlocks)
                    timeline.record(state: state)
                    t += dt
                    frameIndex += 1
                }
            }
            timeline.finish(at: t)

            // Run real Parakeet MLX transcription if a demo WAV path is provided via GAZECONTEXT_DEMO_WAV.
            let demoWavPath = ProcessInfo.processInfo.environment["GAZECONTEXT_DEMO_WAV"]
            var segments: [TranscriptSegment]
            if let demoWavPath, FileManager.default.fileExists(atPath: demoWavPath) {
                let demoWav = URL(fileURLWithPath: demoWavPath)
                let client = ParakeetTranscriptionClient()
                let res = try await client.transcribe(audioURL: demoWav, sessionTimeOffset: 0.0)
                await client.stop()
                segments = timeline.attachContext(to: res.segments)
                print("Parakeet transcribed \(segments.count) segments in \(res.elapsedMs) ms.")
            } else {
                segments = timeline.attachContext(to: [
                    TranscriptSegment(startTime: 2.0, endTime: 5.0, text: "Update this authentication handler."),
                    TranscriptSegment(startTime: 8.0, endTime: 11.0, text: "Check the failing test trace over here."),
                    TranscriptSegment(startTime: 14.0, endTime: 17.0, text: "Jump back to the handler and add retry logic.")
                ])
            }

            let md = TranscriptAssembler().renderMarkdown(
                sessionTitle: "GazeContext System Demo",
                segments: segments,
                chunks: timeline.contextIndex.chunks
            )
            let storage = SessionStorage(
                rootDirectory: FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent("Documents/GazeContext/sessions", isDirectory: true)
            )
            let savedDir = try storage.saveSession(
                export: SessionExport(sessionID: "demo-system-test", segments: segments, chunks: timeline.contextIndex.chunks),
                markdown: md
            )
            print("Context chunks indexed: \(timeline.contextIndex.chunks.count)")
            for c in timeline.contextIndex.chunks {
                print("  [\(c.id)] visits=\(c.visitCount), dwell=\(String(format: "%.1f", c.totalDwellSeconds))s, chars=\(c.text.count)")
            }
            print("Saved session to: \(savedDir.path)")
        } catch {
            print("System demo failed: \(error)")
            exit(1)
        }
    }
}
