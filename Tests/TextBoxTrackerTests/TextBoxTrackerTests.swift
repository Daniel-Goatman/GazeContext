import XCTest
import CoreGraphics
import GazeContextCore
@testable import TextBoxTracker

final class TextBoxTrackerTests: XCTestCase {

    // MARK: - 1. Text Block Clustering

    func testTextBlockClustererMergesParagraphAndSplitsColumns() {
        let clusterer = TextBlockClusterer()

        // Left column: 3 lines with normal spacing (including slight indentation on line 2)
        // Right column: 2 lines separated by a wide column gutter (x = 0.55 vs 0.42)
        let observations: [OCRLineObservation] = [
            OCRLineObservation(boundingBox: NormalizedRect(x: 0.05, y: 0.10, width: 0.35, height: 0.024), text: "func hello() {", confidence: 0.98),
            OCRLineObservation(boundingBox: NormalizedRect(x: 0.08, y: 0.132, width: 0.30, height: 0.024), text: "print(\"world\")", confidence: 0.97),
            OCRLineObservation(boundingBox: NormalizedRect(x: 0.05, y: 0.164, width: 0.04, height: 0.024), text: "}", confidence: 0.99),

            OCRLineObservation(boundingBox: NormalizedRect(x: 0.56, y: 0.10, width: 0.36, height: 0.024), text: "Documentation overview", confidence: 0.96),
            OCRLineObservation(boundingBox: NormalizedRect(x: 0.56, y: 0.134, width: 0.34, height: 0.024), text: "Details about API usage.", confidence: 0.95),

            // Separate bottom block far below (large vertical gap)
            OCRLineObservation(boundingBox: NormalizedRect(x: 0.05, y: 0.60, width: 0.38, height: 0.024), text: "error: build failed", confidence: 0.99)
        ]

        let blocks = clusterer.cluster(observations: observations, appName: "Xcode", windowTitle: "Main.swift")
        XCTAssertEqual(blocks.count, 3, "Expected 3 distinct logical blocks (left code, right docs, bottom error)")

        let codeBlock = blocks.first(where: { $0.text.contains("func hello()") })
        XCTAssertNotNil(codeBlock)
        XCTAssertEqual(codeBlock?.lineCount, 3)
        XCTAssertEqual(codeBlock?.appName, "Xcode")
        XCTAssertEqual(codeBlock?.windowTitle, "Main.swift")

        let docsBlock = blocks.first(where: { $0.text.contains("Documentation overview") })
        XCTAssertNotNil(docsBlock)
        XCTAssertEqual(docsBlock?.lineCount, 2)
    }

    // MARK: - 2. Gaze ROI Coordinate Mapping

    func testGazeROICoordinateMappingRoundTrip() {
        // Interior gaze point
        let roi = GazeROIVisionTextDetector.computeROIRect(
            around: NormalizedPoint(x: 0.50, y: 0.50),
            widthFraction: 0.45,
            heightFraction: 0.45
        )
        XCTAssertEqual(roi.x, 0.275, accuracy: 1e-6)
        XCTAssertEqual(roi.y, 0.275, accuracy: 1e-6)
        XCTAssertEqual(roi.width, 0.45, accuracy: 1e-6)
        XCTAssertEqual(roi.height, 0.45, accuracy: 1e-6)

        // Edge gaze point should clamp without shrinking ROI size
        let edgeROI = GazeROIVisionTextDetector.computeROIRect(
            around: NormalizedPoint(x: 0.05, y: 0.95),
            widthFraction: 0.45,
            heightFraction: 0.45
        )
        XCTAssertEqual(edgeROI.x, 0.0, accuracy: 1e-6)
        XCTAssertEqual(edgeROI.y, 0.55, accuracy: 1e-6)
        XCTAssertEqual(edgeROI.width, 0.45, accuracy: 1e-6)
        XCTAssertEqual(edgeROI.height, 0.45, accuracy: 1e-6)

        // Mapping ROI-local rect back to full-screen normalized space
        let localRect = NormalizedRect(x: 0.2, y: 0.4, width: 0.5, height: 0.25)
        let mapped = GazeROIVisionTextDetector.mapROIRectToFullScreen(localRect: localRect, roi: roi)
        XCTAssertEqual(mapped.x, 0.275 + 0.2 * 0.45, accuracy: 1e-6)
        XCTAssertEqual(mapped.y, 0.275 + 0.4 * 0.45, accuracy: 1e-6)
        XCTAssertEqual(mapped.width, 0.5 * 0.45, accuracy: 1e-6)
        XCTAssertEqual(mapped.height, 0.25 * 0.45, accuracy: 1e-6)
    }

    // MARK: - 3. Real Apple Vision OCR & ROI Benchmark on Synthetic 1920x1080 Workspace

    func testRealVisionOCRAndBenchmark() throws {
        let workspace = SyntheticWorkspaceRenderer.render()
        XCTAssertEqual(workspace.image.width, 1920)
        XCTAssertEqual(workspace.image.height, 1080)

        let fullFast = FullFrameVisionTextDetector(mode: .fast)
        let fullAccurate = FullFrameVisionTextDetector(mode: .accurate)
        let gazeROI = GazeROIVisionTextDetector(roiWidthFraction: 0.45, roiHeightFraction: 0.45, mode: .accurate)

        let fastRes = try OCRBenchmarkRunner.benchmark(
            detector: fullFast,
            workspace: workspace,
            gazeHint: nil,
            targetRegions: workspace.regions,
            iterations: 3
        )
        let accurateRes = try OCRBenchmarkRunner.benchmark(
            detector: fullAccurate,
            workspace: workspace,
            gazeHint: nil,
            targetRegions: workspace.regions,
            iterations: 3
        )

        // Focus gaze on Region 0 (Code Editor) for GazeROI
        let codeRegion = workspace.regions[0]
        let roiRes = try OCRBenchmarkRunner.benchmark(
            detector: gazeROI,
            workspace: workspace,
            gazeHint: codeRegion.rect.center,
            targetRegions: [codeRegion],
            iterations: 3
        )

        print("""
        [BENCHMARK_OCR]
        \(fastRes.detectorName) | avg=\(String(format: "%.1f", fastRes.averageLatencyMs))ms (min=\(String(format: "%.1f", fastRes.minLatencyMs)), max=\(String(format: "%.1f", fastRes.maxLatencyMs))) | blocks=\(fastRes.detectedBlockCount)/\(fastRes.expectedBlockCount) | recall=\(String(format: "%.1f", fastRes.tokenRecall * 100))% | meanIoU=\(String(format: "%.2f", fastRes.meanIoU))
        \(accurateRes.detectorName) | avg=\(String(format: "%.1f", accurateRes.averageLatencyMs))ms (min=\(String(format: "%.1f", accurateRes.minLatencyMs)), max=\(String(format: "%.1f", accurateRes.maxLatencyMs))) | blocks=\(accurateRes.detectedBlockCount)/\(accurateRes.expectedBlockCount) | recall=\(String(format: "%.1f", accurateRes.tokenRecall * 100))% | meanIoU=\(String(format: "%.2f", accurateRes.meanIoU))
        \(roiRes.detectorName) | avg=\(String(format: "%.1f", roiRes.averageLatencyMs))ms (min=\(String(format: "%.1f", roiRes.minLatencyMs)), max=\(String(format: "%.1f", roiRes.maxLatencyMs))) | blocks=\(roiRes.detectedBlockCount)/\(roiRes.expectedBlockCount) | recall=\(String(format: "%.1f", roiRes.tokenRecall * 100))% | meanIoU=\(String(format: "%.2f", roiRes.meanIoU))
        """)

        // Verify real OCR found all 4 panes and achieved strong text recall
        XCTAssertGreaterThanOrEqual(accurateRes.detectedBlockCount, 4)
        XCTAssertLessThanOrEqual(accurateRes.detectedBlockCount, 6)
        XCTAssertGreaterThan(accurateRes.tokenRecall, 0.85, "Accurate Vision OCR should recall >85% of tokens")
        XCTAssertGreaterThan(roiRes.tokenRecall, 0.85, "GazeROI accurate OCR should recall >85% of target region tokens")
        XCTAssertGreaterThan(roiRes.meanIoU, 0.45, "GazeROI mapped bounding box should closely overlap ground-truth region")

        // Verify GazeROI falls back cleanly to full-frame when gazeHint is nil
        let fallbackBlocks = try gazeROI.detectTextBlocks(in: workspace.image, gazeHint: nil)
        XCTAssertGreaterThanOrEqual(fallbackBlocks.count, 4)
    }

    // MARK: - 4. Accessibility & Hybrid Graceful Degradation

    func testAccessibilityAndHybridDetectorDegradeCleanly() throws {
        let workspace = SyntheticWorkspaceRenderer.render()
        let axProvider = AccessibilityTextProvider()
        // Should never throw or crash even without Accessibility permission
        let axBlocks = try axProvider.detectTextBlocks(in: workspace.image, gazeHint: workspace.regions[0].rect.center)
        XCTAssertNotNil(axBlocks)

        let hybrid = HybridTextDetector(
            accessibilityProvider: axProvider,
            visionFallback: GazeROIVisionTextDetector(mode: .accurate)
        )
        let hybridBlocks = try hybrid.detectTextBlocks(in: workspace.image, gazeHint: workspace.regions[0].rect.center)
        XCTAssertFalse(hybridBlocks.isEmpty, "HybridTextDetector should return Vision blocks when AX is unavailable or doesn't cover gaze")
    }

    // MARK: - 5. ScreenFrameCapturer Crop & PNG Export

    func testScreenFrameCapturerCropAndSavePNG() throws {
        let workspace = SyntheticWorkspaceRenderer.render()
        let region = workspace.regions[0]

        let cropped = ScreenFrameCapturer.crop(image: workspace.image, normalizedRect: region.rect)
        XCTAssertNotNil(cropped)
        XCTAssertEqual(cropped?.width ?? 0, Int((region.rect.width * 1920.0).rounded()), accuracy: 2)
        XCTAssertEqual(cropped?.height ?? 0, Int((region.rect.height * 1080.0).rounded()), accuracy: 2)

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("gazecontext-test-\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        try ScreenFrameCapturer.savePNG(image: cropped!, to: tempURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tempURL.path))
        let data = try Data(contentsOf: tempURL)
        XCTAssertGreaterThan(data.count, 1000, "Saved PNG should be non-empty")
    }

    // MARK: - 6. BlockIdentityMatcher Continuity Under Jitter & Scrolling

    func testBlockIdentityMatcherPreservesIdentityAcrossJitter() {
        var matcher = BlockIdentityMatcher()
        let b1 = ScreenTextBlock(
            id: "frame1-a",
            boundingBox: NormalizedRect(x: 0.05, y: 0.10, width: 0.40, height: 0.30),
            text: "func stabilizeGazeTarget() { return lock }",
            confidence: 0.95
        )
        let first = matcher.match(blocks: [b1], timestamp: 0.0)
        XCTAssertEqual(first.count, 1)
        let canonicalID = first[0].id

        // Slightly shifted box + slightly different OCR text + brand new raw ID
        let b2 = ScreenTextBlock(
            id: "frame2-xyz",
            boundingBox: NormalizedRect(x: 0.055, y: 0.115, width: 0.395, height: 0.295),
            text: "func stabilizeGazeTarget() { return lock } // minor edit",
            confidence: 0.93
        )
        let second = matcher.match(blocks: [b2], timestamp: 0.25)
        XCTAssertEqual(second.count, 1)
        XCTAssertEqual(second[0].id, canonicalID, "Identity should persist across minor OCR jitter and scrolling")
    }

    // MARK: - 7. 30-Second Noisy Gaze Replay Benchmark Across All 3 Stabilizers

    func testGazeReplayBenchmarkAllStabilizers() {
        let regions = SyntheticWorkspaceRenderer.defaultRegions()
        let trace = GazeReplayBenchmarkRunner.generateTrace(regions: regions, fps: 30.0, duration: 30.0, seed: 42)
        XCTAssertEqual(trace.count, 900)

        let stabilizers: [any GazeDwellStabilizer] = [
            SlidingWindowMajorityStabilizer(),
            ExponentialDecayHysteresisStabilizer(),
            VelocityGatedDwellStabilizer()
        ]

        var results: [StabilizerBenchmarkResult] = []
        print("[BENCHMARK_STABILIZERS]")
        for stabilizer in stabilizers {
            let res = GazeReplayBenchmarkRunner.evaluate(stabilizer: stabilizer, trace: trace, regions: regions)
            results.append(res)
            print("\(res.stabilizerName) | falseSwitches=\(res.falseSwitchCount) | trueSwitches=\(res.trueSwitchCount)/\(res.expectedTrueSwitches) | avgLatency=\(String(format: "%.2f", res.averageSwitchLatencySec))s | maxLatency=\(String(format: "%.2f", res.maxSwitchLatencySec))s | stability=\(String(format: "%.1f", res.lockStabilityPercent))% | totalTransitions=\(res.totalTransitions)")
        }

        // Every stabilizer must detect all 4 true switches
        for res in results {
            XCTAssertEqual(res.trueSwitchCount, res.expectedTrueSwitches, "\(res.stabilizerName) should catch all 4 true switches")
        }

        // Winner (VelocityGatedDwellStabilizer) must have 0 false switches during brief glances and high stability
        let velocityRes = results.first(where: { $0.stabilizerName == "VelocityGatedDwell" })!
        XCTAssertEqual(velocityRes.falseSwitchCount, 0, "VelocityGatedDwellStabilizer must have 0 false switches during brief glances")
        XCTAssertLessThan(velocityRes.averageSwitchLatencySec, 2.0, "True-switch latency should be fast (<2.0s)")
        XCTAssertGreaterThan(velocityRes.lockStabilityPercent, 75.0, "Lock stability should be high (>75%)")
    }

    // MARK: - 8. OverlaySpringAnimator Headless Convergence Tests

    func testOverlaySpringAnimatorSmoothConvergenceAndFade() {
        var animator = OverlaySpringAnimator()
        XCTAssertEqual(animator.currentOpacity, 0.0, accuracy: 1e-6)

        // Setting first target while hidden snaps rect and fades opacity in smoothly
        let firstTarget = NormalizedRect(x: 0.04, y: 0.06, width: 0.42, height: 0.36)
        animator.setTarget(rect: firstTarget)
        XCTAssertEqual(animator.currentRect, firstTarget)
        XCTAssertEqual(animator.currentOpacity, 0.0, accuracy: 1e-6)

        for _ in 0..<45 { // 0.75s at 60fps
            animator.step(dt: 1.0 / 60.0)
        }
        XCTAssertEqual(animator.currentOpacity, 1.0, accuracy: 0.02)

        // Transitioning to a new target smoothly animates without snapping
        let secondTarget = NormalizedRect(x: 0.54, y: 0.56, width: 0.42, height: 0.36)
        animator.setTarget(rect: secondTarget)
        animator.step(dt: 1.0 / 60.0)
        // After 1 frame, it should have started moving, NOT snapped instantaneously
        XCTAssertGreaterThan(animator.currentRect.x, firstTarget.x)
        XCTAssertLessThan(animator.currentRect.x, secondTarget.x)

        // After 1.0 second of 60fps steps, it should be converged to secondTarget
        for _ in 0..<60 {
            animator.step(dt: 1.0 / 60.0)
        }
        XCTAssertEqual(animator.currentRect.x, secondTarget.x, accuracy: 0.005)
        XCTAssertEqual(animator.currentRect.y, secondTarget.y, accuracy: 0.005)
        XCTAssertEqual(animator.currentRect.width, secondTarget.width, accuracy: 0.005)
        XCTAssertEqual(animator.currentRect.height, secondTarget.height, accuracy: 0.005)
        XCTAssertTrue(animator.isSettled)

        // Clearing target smoothly fades out to 0
        animator.setTarget(rect: nil)
        for _ in 0..<60 {
            animator.step(dt: 1.0 / 60.0)
        }
        XCTAssertEqual(animator.currentOpacity, 0.0, accuracy: 0.01)
        XCTAssertTrue(animator.isSettled)
    }

    // MARK: - 6. Wink-to-Screenshot Gaze Annotator

    func testGazeScreenshotAnnotatorRendersReticleAndCropScopes() throws {
        let workspace = SyntheticWorkspaceRenderer.render()
        let windowRect = NormalizedRect(x: 0.05, y: 0.05, width: 0.45, height: 0.45)
        let gaze = NormalizedPoint(x: 0.25, y: 0.25)
        let block = ScreenTextBlock(
            id: "blk-code",
            boundingBox: NormalizedRect(x: 0.08, y: 0.12, width: 0.32, height: 0.22),
            text: "func authenticate() {}",
            confidence: 0.98,
            appName: "Xcode",
            windowTitle: "Auth.swift"
        )

        // 1. Window Under Gaze scope
        let winAnnotated = try GazeScreenshotAnnotator.annotate(
            fullScreenImage: workspace.image,
            gazePoint: gaze,
            lockedBlock: block,
            scope: .windowUnderGaze,
            windowBounds: windowRect,
            appName: "Xcode",
            windowTitle: "Auth.swift"
        )
        XCTAssertEqual(winAnnotated.cropRect.x, windowRect.x, accuracy: 1e-4)
        XCTAssertEqual(winAnnotated.cropRect.width, windowRect.width, accuracy: 1e-4)
        XCTAssertEqual(winAnnotated.localGazePoint.x, (0.25 - 0.05) / 0.45, accuracy: 1e-4)
        XCTAssertEqual(winAnnotated.localGazePoint.y, (0.25 - 0.05) / 0.45, accuracy: 1e-4)
        XCTAssertEqual(winAnnotated.image.width, Int((0.45 * 1920.0).rounded()), accuracy: 2)
        XCTAssertEqual(winAnnotated.image.height, Int((0.45 * 1080.0).rounded()), accuracy: 2)

        // Verify valid PNG magic header
        XCTAssertGreaterThan(winAnnotated.pngData.count, 1000)
        XCTAssertEqual(Array(winAnnotated.pngData.prefix(4)), [0x89, 0x50, 0x4E, 0x47])

        // 2. Gaze Centered Region scope
        let regionAnnotated = try GazeScreenshotAnnotator.annotate(
            fullScreenImage: workspace.image,
            gazePoint: NormalizedPoint(x: 0.80, y: 0.75),
            lockedBlock: nil,
            scope: .gazeCenteredRegion
        )
        XCTAssertEqual(regionAnnotated.cropRect.width, 0.50, accuracy: 1e-4)
        XCTAssertEqual(regionAnnotated.cropRect.height, 0.50, accuracy: 1e-4)

        // 3. Locked Text Block scope
        let boxAnnotated = try GazeScreenshotAnnotator.annotate(
            fullScreenImage: workspace.image,
            gazePoint: gaze,
            lockedBlock: block,
            scope: .lockedTextBlock
        )
        XCTAssertGreaterThan(boxAnnotated.cropRect.width, block.boundingBox.width)
        XCTAssertGreaterThan(boxAnnotated.cropRect.height, block.boundingBox.height)
    }
}
