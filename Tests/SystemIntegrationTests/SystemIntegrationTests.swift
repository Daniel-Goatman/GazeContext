import XCTest
import Foundation
@testable import GazeContextCore
@testable import GazeEstimator
@testable import TextBoxTracker
@testable import DictationRunner

final class SystemIntegrationTests: XCTestCase {
    /// Full end-to-end integration test combining:
    /// - Calibrated `HybridBlendedGazeModel` + `OneEuroGazeFilter` (with blink + glasses-glare nose fallback)
    /// - Real Apple Vision OCR (`GazeROIVisionTextDetector`) on a 1920x1080 4-pane synthetic coding workspace
    /// - `VelocityGatedDwellStabilizer` (verifying brief-glance rejection + true switches)
    /// - `OverlaySpringAnimator` convergence
    /// - `GazeContextTimeline` + `ContextIndex` deduplication on revisit (`ctx-1` -> `ctx-2` -> `ctx-1`)
    /// - Real Parakeet MLX transcription (`ParakeetTranscriptionClient`) on a local WAV fixture
    /// - `TranscriptAssembler` Markdown + `SessionStorage` disk persistence
    func testEndToEndGazeVisionParakeetPipeline() async throws {
        // 1. Render synthetic 4-pane coding workspace
        let workspace = SyntheticWorkspaceRenderer.render()
        XCTAssertEqual(workspace.regions.count, 4)

        // 2. Calibrate recommended gaze pipeline (HybridBlended + OneEuro)
        let simulator = GazeSimulator(seed: 2026)
        var gazePipeline = DefaultGazePipeline.makeRecommended()
        let calSamples = simulator.generateCalibrationSequence(
            targets: CalibrationGrid.ninePoint(),
            samplesPerPoint: 12
        )
        try gazePipeline.calibrate(with: calSamples)
        XCTAssertTrue(gazePipeline.isCalibrated)

        // 3. Configure recommended OCR detector, dwell stabilizer, overlay spring, and timeline
        let detector = GazeROIVisionTextDetector(
            roiWidthFraction: 0.45,
            roiHeightFraction: 0.45,
            mode: .accurate,
            usesLanguageCorrection: false
        )
        let stabilizer = TextBoxTrackerDefaults.makeDefaultStabilizer()
        var overlayAnimator = OverlaySpringAnimator()
        let timeline = GazeContextTimeline(similarityThreshold: 0.65)

        // 4. Simulate an 18-second session:
        //    - 0.0..6.0s: Reading Pane 0 (Code Editor), with a brief 0.35s glance to Pane 1 at 3.0s and a blink at 4.5s
        //    - 6.0..12.0s: Reading Pane 1 (Terminal Log), with a 1.5s glasses-glare pupil dropout at 8.5..10.0s
        //    - 12.0..18.0s: Returning to Pane 0 (Code Editor) -> must reuse [ctx-1] instead of duplicating!
        let dt: TimeInterval = 1.0 / 30.0
        let totalFrames = Int(18.0 / dt)
        var rng = SeededGenerator(seed: 777)
        var cachedBlocks: [ScreenTextBlock] = []
        var sawNoseFallback = false
        var lockSequence: [String] = []

        for idx in 0..<totalFrames {
            let t = Double(idx) * dt
            let targetPaneIndex: Int
            let isGlance = (t >= 3.0 && t < 3.35)
            let isBlink = (t >= 4.5 && t < 4.65)
            let isPupilDropout = (t >= 8.5 && t < 10.0)

            if isGlance {
                targetPaneIndex = 1
            } else if t < 6.0 {
                targetPaneIndex = 0
            } else if t < 12.0 {
                targetPaneIndex = 1
            } else {
                targetPaneIndex = 0
            }

            let targetPoint = workspace.regions[targetPaneIndex].rect.center
            let features = simulator.synthesizeFeatures(
                for: targetPoint,
                timestamp: t,
                isBlinking: isBlink,
                isPupilDropout: isPupilDropout,
                rng: &rng
            )

            let gazeSample = try gazePipeline.process(features)
            if gazeSample.source == .noseFallback {
                sawNoseFallback = true
            }

            // Run real Vision ROI OCR at ~4 Hz (every 8th gaze frame)
            if idx % 8 == 0 {
                cachedBlocks = try detector.detectTextBlocks(in: workspace.image, gazeHint: gazeSample.point)
            }

            let state = stabilizer.update(gaze: gazeSample, blocks: cachedBlocks)
            overlayAnimator.setTarget(rect: state.lockedBlock?.boundingBox)
            overlayAnimator.step(dt: dt)

            if let rec = timeline.record(state: state) {
                if lockSequence.last != rec.chunk.id {
                    lockSequence.append(rec.chunk.id)
                }
            }
        }
        timeline.finish(at: 18.0)

        // Verify automatic nose fallback fired during pupil dropout
        XCTAssertTrue(sawNoseFallback, "Expected HybridBlendedGazeModel to fall back to nose during pupil dropout")

        // Verify exact lock sequence: ctx-1 (Pane 0) -> ctx-2 (Pane 1) -> ctx-1 (Pane 0 revisit, deduplicated!)
        XCTAssertEqual(lockSequence, ["ctx-1", "ctx-2", "ctx-1"], "Expected brief glance to be ignored and revisit to reuse ctx-1")
        XCTAssertEqual(timeline.contextIndex.chunks.count, 2, "Expected exactly 2 unique deduplicated context chunks")
        XCTAssertGreaterThan(timeline.contextIndex.chunks[0].totalDwellSeconds, 6.0)
        XCTAssertGreaterThan(overlayAnimator.currentOpacity, 0.85, "Overlay should be smoothly visible on locked box")

        // 5. Run real Parakeet MLX transcription on a local WAV fixture if GAZECONTEXT_DEMO_WAV is set
        let demoWavPath = ProcessInfo.processInfo.environment["GAZECONTEXT_DEMO_WAV"]
        let segments: [TranscriptSegment]
        if let demoWavPath, FileManager.default.fileExists(atPath: demoWavPath) {
            let demoWav = URL(fileURLWithPath: demoWavPath)
            let client = ParakeetTranscriptionClient()
            let res = try await client.transcribe(audioURL: demoWav, sessionTimeOffset: 0.0)
            await client.stop()
            XCTAssertFalse(res.fullText.isEmpty, "Parakeet should return non-empty transcription")
            XCTAssertFalse(res.segments.isEmpty, "Parakeet should return timestamped segments")
            segments = timeline.attachContext(to: res.segments)
        } else {
            segments = timeline.attachContext(to: [
                TranscriptSegment(startTime: 2.0, endTime: 5.0, text: "Refactor this code block."),
                TranscriptSegment(startTime: 8.0, endTime: 11.0, text: "Fix this failing assertion."),
                TranscriptSegment(startTime: 14.0, endTime: 17.0, text: "Back in the first block, add a guard.")
            ])
        }

        // Verify segments received context references from the timeline
        let referencedIDs = Set(segments.compactMap(\.contextRefID))
        XCTAssertTrue(referencedIDs.contains("ctx-1"), "Transcript segments should reference ctx-1")
        XCTAssertTrue(referencedIDs.contains("ctx-2"), "Transcript segments should reference ctx-2")

        // 6. Render Markdown + save to temp session directory
        let md = TranscriptAssembler().renderMarkdown(
            sessionTitle: "System Integration Test Session",
            segments: segments,
            chunks: timeline.contextIndex.chunks
        )
        XCTAssertTrue(md.contains("## Transcript"))
        XCTAssertTrue(md.contains("## Context Index"))
        XCTAssertTrue(md.contains("### [ctx-1]"))
        XCTAssertTrue(md.contains("### [ctx-2]"))

        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("GazeContextSystemTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let storage = SessionStorage(rootDirectory: tempRoot)
        let savedDir = try storage.saveSession(
            export: SessionExport(sessionID: "integration-test", segments: segments, chunks: timeline.contextIndex.chunks),
            markdown: md
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: savedDir.appendingPathComponent("transcript.md").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: savedDir.appendingPathComponent("session.json").path))
    }

    func testExternalPythonMediaPipeWorkerSimulatedStream() async throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let scriptPath = repoRoot.appendingPathComponent("python/gaze_mediapipe_worker.py").path
        XCTAssertTrue(FileManager.default.fileExists(atPath: scriptPath))

        let config = ExternalGazeWorkerConfig.pythonMediaPipeWorker(
            scriptPath: scriptPath,
            simulate: true,
            maxFrames: 5,
            fps: 60.0
        )
        let client = ExternalGazeWorkerClient(config: config)
        let stream = client.start()

        var received: [GazeSample] = []
        for try await sample in stream {
            received.append(sample)
            if received.count >= 5 { break }
        }
        client.stop()

        XCTAssertEqual(received.count, 5)
        for sample in received {
            XCTAssertGreaterThanOrEqual(sample.point.x, 0.0)
            XCTAssertLessThanOrEqual(sample.point.x, 1.0)
            XCTAssertGreaterThanOrEqual(sample.point.y, 0.0)
            XCTAssertLessThanOrEqual(sample.point.y, 1.0)
        }
    }
}
