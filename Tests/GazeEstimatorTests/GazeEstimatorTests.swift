import XCTest
import GazeContextCore
@testable import GazeEstimator

final class GazeEstimatorTests: XCTestCase {

    // MARK: - 1. Pure-Swift Ridge Linear Solver

    func testLinearSolverExact3x3System() throws {
        // 2x + y - z = 8
        // -3x - y + 2z = -11
        // -2x + y + 2z = -3
        // Exact solution: x = 2, y = 3, z = -1
        let a: [[Double]] = [
            [2, 1, -1],
            [-3, -1, 2],
            [-2, 1, 2],
        ]
        let b: [Double] = [8, -11, -3]
        let sol = try RidgeLinearSolver.solve(matrix: a, rhs: b)
        XCTAssertEqual(sol.count, 3)
        XCTAssertEqual(sol[0], 2.0, accuracy: 1e-9)
        XCTAssertEqual(sol[1], 3.0, accuracy: 1e-9)
        XCTAssertEqual(sol[2], -1.0, accuracy: 1e-9)
    }

    func testLinearSolverRejectsSingularMatrix() {
        let singular: [[Double]] = [
            [1, 2, 3],
            [2, 4, 6],
            [1, 1, 1],
        ]
        XCTAssertThrowsError(try RidgeLinearSolver.solve(matrix: singular, rhs: [1, 2, 3])) { error in
            XCTAssertEqual(error as? GazeEstimationError, .singularMatrix)
        }
    }

    func testRidgeRegressionRecoversQuadratic() throws {
        // y = 0.2 + 0.5*x - 0.3*x^2
        var design: [[Double]] = []
        var targets: [Double] = []
        for i in -10...10 {
            let x = Double(i) * 0.1
            design.append([1.0, x, x * x])
            targets.append(0.2 + 0.5 * x - 0.3 * x * x)
        }
        let weights = try RidgeLinearSolver.fitRidge(designMatrix: design, targets: targets, lambda: 1e-6)
        XCTAssertEqual(weights[0], 0.2, accuracy: 1e-4)
        XCTAssertEqual(weights[1], 0.5, accuracy: 1e-4)
        XCTAssertEqual(weights[2], -0.3, accuracy: 1e-4)
    }

    // MARK: - 2. Calibration Accuracy (5-point & 9-point)

    func testNinePointCalibrationAccuracyAcrossAllModels() throws {
        let sim = GazeSimulator(seed: 101)
        let calSamples = sim.generateCalibrationSequence(targets: CalibrationGrid.ninePoint(), samplesPerPoint: 12)

        var eyeModel = EyeAndPoseGazeModel()
        var noseModel = NoseFallbackGazeModel()
        var hybridModel = HybridBlendedGazeModel()

        try eyeModel.fit(samples: calSamples)
        try noseModel.fit(samples: calSamples)
        try hybridModel.fit(samples: calSamples)

        XCTAssertTrue(eyeModel.isCalibrated)
        XCTAssertTrue(noseModel.isCalibrated)
        XCTAssertTrue(hybridModel.isCalibrated)

        // Evaluate on unseen test points across the screen
        var rng = SeededGenerator(seed: 999)
        let testPoints = [
            NormalizedPoint(x: 0.25, y: 0.25),
            NormalizedPoint(x: 0.75, y: 0.25),
            NormalizedPoint(x: 0.25, y: 0.75),
            NormalizedPoint(x: 0.75, y: 0.75),
            NormalizedPoint(x: 0.50, y: 0.50),
        ]

        var eyeErr = 0.0
        var noseErr = 0.0
        var hybridErr = 0.0
        let framesPerPoint = 10
        for (idx, pt) in testPoints.enumerated() {
            var ex = 0.0, ey = 0.0
            var nx = 0.0, ny = 0.0
            var hx = 0.0, hy = 0.0
            for f in 0..<framesPerPoint {
                let t = Double(idx) * 2.5 + Double(f) * (1.0 / 30.0)
                let feat = sim.synthesizeFeatures(for: pt, timestamp: t, isBlinking: false, isPupilDropout: false, rng: &rng)
                let ep = try eyeModel.predict(from: feat).point
                let np = try noseModel.predict(from: feat).point
                let hp = try hybridModel.predict(from: feat).point
                ex += ep.x; ey += ep.y
                nx += np.x; ny += np.y
                hx += hp.x; hy += hp.y
            }
            let denom = Double(framesPerPoint)
            eyeErr += NormalizedPoint(x: ex / denom, y: ey / denom).distance(to: pt)
            noseErr += NormalizedPoint(x: nx / denom, y: ny / denom).distance(to: pt)
            hybridErr += NormalizedPoint(x: hx / denom, y: hy / denom).distance(to: pt)
        }
        eyeErr /= Double(testPoints.count)
        noseErr /= Double(testPoints.count)
        hybridErr /= Double(testPoints.count)

        XCTAssertLessThan(eyeErr, 0.05, "EyeAndPose mean error should be < 5% of screen")
        XCTAssertLessThan(hybridErr, 0.05, "HybridBlended mean error should be < 5% of screen")
        XCTAssertLessThan(noseErr, 0.18, "NoseFallback mean error should be < 18% of screen")
        XCTAssertLessThan(eyeErr, noseErr, "Eye+Pose should outperform Nose-only when pupils are visible")
    }

    func testFivePointCalibrationSucceeds() throws {
        let sim = GazeSimulator(seed: 7)
        let cal5 = sim.generateCalibrationSequence(targets: CalibrationGrid.fivePoint(), samplesPerPoint: 8)
        var hybrid = HybridBlendedGazeModel()
        try hybrid.fit(samples: cal5)
        XCTAssertTrue(hybrid.isCalibrated)

        var rng = SeededGenerator(seed: 8)
        let target = NormalizedPoint(x: 0.5, y: 0.5)
        let feat = sim.synthesizeFeatures(for: target, timestamp: 1.0, isBlinking: false, isPupilDropout: false, rng: &rng)
        let pred = try hybrid.predict(from: feat)
        XCTAssertLessThan(pred.point.distance(to: target), 0.08)
    }

    // MARK: - 3. Automatic Nose Fallback Under Pupil Dropout

    func testHybridAutomaticNoseFallbackUnderGlassesGlareDropout() throws {
        let sim = GazeSimulator(seed: 42)
        let cal = sim.generateCalibrationSequence(targets: CalibrationGrid.ninePoint(), samplesPerPoint: 12)

        var eyeModel = EyeAndPoseGazeModel()
        var hybridModel = HybridBlendedGazeModel()
        try eyeModel.fit(samples: cal)
        try hybridModel.fit(samples: cal)

        var rng = SeededGenerator(seed: 314)
        let target = NormalizedPoint(x: 0.78, y: 0.76)

        // Normal frame first
        let normalFeat = sim.synthesizeFeatures(for: target, timestamp: 1.0, isBlinking: false, isPupilDropout: false, rng: &rng)
        let normalPred = try hybridModel.predict(from: normalFeat)
        XCTAssertEqual(normalPred.source, .hybridBlended)
        XCTAssertFalse(normalPred.isBlinking)

        // Now simulate glasses glare pupil dropout (pupilConfidence = 0, corrupted pupil coords)
        let dropoutFeat = sim.synthesizeFeatures(for: target, timestamp: 1.033, isBlinking: false, isPupilDropout: true, rng: &rng)
        XCTAssertEqual(dropoutFeat.pupilConfidence, 0.0)

        let eyePred = try eyeModel.predict(from: dropoutFeat)
        let hybridPred = try hybridModel.predict(from: dropoutFeat)

        XCTAssertEqual(hybridPred.source, .noseFallback, "Hybrid model must report .noseFallback during pupil dropout")
        XCTAssertFalse(hybridPred.isBlinking)

        let eyeDist = eyePred.point.distance(to: target)
        let hybridDist = hybridPred.point.distance(to: target)
        XCTAssertLessThan(hybridDist, eyeDist * 0.5, "Hybrid fallback should dramatically outperform corrupted EyeAndPose during glare dropout")
    }

    // MARK: - 4. Blink Suppression

    func testHybridBlinkSuppressionHoldsLastValidPoint() throws {
        let sim = GazeSimulator(seed: 55)
        let cal = sim.generateCalibrationSequence(targets: CalibrationGrid.ninePoint(), samplesPerPoint: 10)
        var hybrid = HybridBlendedGazeModel()
        try hybrid.fit(samples: cal)

        var rng = SeededGenerator(seed: 56)
        let target = NormalizedPoint(x: 0.25, y: 0.25)

        let openFeat = sim.synthesizeFeatures(for: target, timestamp: 2.0, isBlinking: false, isPupilDropout: false, rng: &rng)
        let beforeBlink = try hybrid.predict(from: openFeat)
        XCTAssertFalse(beforeBlink.isBlinking)

        // 150ms blink with corrupted downward pupil spike
        let blinkFeat = sim.synthesizeFeatures(for: target, timestamp: 2.066, isBlinking: true, isPupilDropout: false, rng: &rng)
        let duringBlink = try hybrid.predict(from: blinkFeat)

        XCTAssertTrue(duringBlink.isBlinking)
        XCTAssertEqual(duringBlink.point, beforeBlink.point, "Hybrid model must freeze on last valid gaze point during short blinks")
    }

    // MARK: - 5. Temporal Smoothing Filters

    func testTemporalFiltersReduceFixationJitterAndRespondToSaccades() {
        var rng = SeededGenerator(seed: 1234)
        let dt = 1.0 / 30.0

        // Generate 45 noisy fixation frames at (0.2, 0.2), then a step saccade to (0.8, 0.8) for 30 frames
        var rawSamples: [GazeSample] = []
        for i in 0..<75 {
            let gt = i < 45 ? NormalizedPoint(x: 0.2, y: 0.2) : NormalizedPoint(x: 0.8, y: 0.8)
            let noisy = NormalizedPoint(
                x: gt.x + 0.015 * rng.nextGaussian(),
                y: gt.y + 0.015 * rng.nextGaussian()
            ).clamped()
            rawSamples.append(GazeSample(timestamp: Double(i) * dt, point: noisy, confidence: 0.9, source: .hybridBlended))
        }

        let rawFixationStd = stdDev(of: rawSamples[10..<45].map(\.point), around: NormalizedPoint(x: 0.2, y: 0.2))

        var ema = ExponentialMovingAverageFilter(alpha: 0.25)
        var oneEuro = OneEuroGazeFilter(minCutoff: 1.0, beta: 2.5, dCutoff: 1.0)
        var kalman = KalmanGazeFilter(processNoise: 35.0, measurementNoise: 0.0012)

        let emaOut = rawSamples.map { ema.filter($0) }
        let oneEuroOut = rawSamples.map { oneEuro.filter($0) }
        let kalmanOut = rawSamples.map { kalman.filter($0) }

        let emaStd = stdDev(of: emaOut[10..<45].map(\.point), around: NormalizedPoint(x: 0.2, y: 0.2))
        let oneEuroStd = stdDev(of: oneEuroOut[10..<45].map(\.point), around: NormalizedPoint(x: 0.2, y: 0.2))
        let kalmanStd = stdDev(of: kalmanOut[10..<45].map(\.point), around: NormalizedPoint(x: 0.2, y: 0.2))

        XCTAssertLessThan(emaStd, rawFixationStd * 0.75, "EMA should reduce fixation jitter")
        XCTAssertLessThan(oneEuroStd, rawFixationStd * 0.75, "OneEuro should reduce fixation jitter")
        XCTAssertLessThan(kalmanStd, rawFixationStd * 0.85, "Kalman should reduce fixation jitter")

        // Check saccade responsiveness 4 frames (~133ms) after the step jump at index 45
        let targetAfter = NormalizedPoint(x: 0.8, y: 0.8)
        let emaErrAfter = emaOut[49].point.distance(to: targetAfter)
        let oneEuroErrAfter = oneEuroOut[49].point.distance(to: targetAfter)
        XCTAssertLessThan(oneEuroErrAfter, emaErrAfter, "OneEuro should track rapid saccades with lower lag than EMA")
    }

    func testFiltersHoldPositionDuringBlink() {
        let s1 = GazeSample(timestamp: 0.0, point: NormalizedPoint(x: 0.4, y: 0.4), confidence: 0.9, source: .hybridBlended, isBlinking: false)
        let s2 = GazeSample(timestamp: 0.033, point: NormalizedPoint(x: 0.9, y: 0.9), confidence: 0.0, source: .hybridBlended, isBlinking: true)

        var ema = ExponentialMovingAverageFilter()
        _ = ema.filter(s1)
        XCTAssertEqual(ema.filter(s2).point, s1.point)

        var oneEuro = OneEuroGazeFilter()
        _ = oneEuro.filter(s1)
        XCTAssertEqual(oneEuro.filter(s2).point, s1.point)

        var kalman = KalmanGazeFilter()
        _ = kalman.filter(s1)
        XCTAssertEqual(kalman.filter(s2).point, s1.point)
    }

    // MARK: - 6. External Python Worker Bridge

    func testExternalGazeWorkerClientStreamsSimulatedPythonSamples() async throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let scriptPath = repoRoot.appendingPathComponent("python/gaze_mediapipe_worker.py").path
        XCTAssertTrue(FileManager.default.fileExists(atPath: scriptPath), "Python worker script must exist at \(scriptPath)")

        let config = ExternalGazeWorkerConfig.pythonMediaPipeWorker(
            scriptPath: scriptPath,
            simulate: true,
            maxFrames: 20,
            fps: 30.0
        )
        let client = ExternalGazeWorkerClient(config: config)

        var received: [GazeSample] = []
        for try await sample in client.start() {
            received.append(sample)
        }

        XCTAssertEqual(received.count, 20, "Should decode all 20 simulated JSONL GazeSamples from Python worker")
        XCTAssertTrue(received.allSatisfy { $0.source == .externalWorker })
        XCTAssertTrue(received.allSatisfy { $0.point.x >= 0 && $0.point.x <= 1 && $0.point.y >= 0 && $0.point.y <= 1 })
    }

    // MARK: - 7. Full Quantitative 3x3 Benchmark Matrix

    func testFullBenchmarkMatrixAndReport() throws {
        let results = try GazeBenchmark.runFullMatrix(simulator: GazeSimulator(seed: 42), fps: 30.0)
        XCTAssertEqual(results.count, 9, "Expected 3 models x 3 filters = 9 benchmark rows")

        let table = GazeBenchmark.formatMarkdownTable(results)
        print("\n=== GazeEstimator 3x3 Benchmark (1920x1080, 30 Hz) ===\n\(table)\n")

        let hybridOneEuro = try XCTUnwrap(results.first { $0.modelName == "HybridBlended" && $0.filterName == "OneEuro" })
        let eyeOneEuro = try XCTUnwrap(results.first { $0.modelName == "EyeAndPose" && $0.filterName == "OneEuro" })
        let noseOneEuro = try XCTUnwrap(results.first { $0.modelName == "NoseFallback" && $0.filterName == "OneEuro" })
        let hybridEMA = try XCTUnwrap(results.first { $0.modelName == "HybridBlended" && $0.filterName == "EMA" })

        // Verify core quantitative trade-offs:
        // 1. HybridBlended beats EyeAndPose dramatically during pupil dropouts (glare)
        XCTAssertLessThan(hybridOneEuro.dropoutRMSEPx, eyeOneEuro.dropoutRMSEPx * 0.5)
        // 2. HybridBlended beats EyeAndPose on overall RMSE across the full scenario
        XCTAssertLessThan(hybridOneEuro.overallRMSEPx, eyeOneEuro.overallRMSEPx)
        // 3. HybridBlended beats NoseFallback on steady fixation RMSE
        XCTAssertLessThan(hybridOneEuro.fixationRMSEPx, noseOneEuro.fixationRMSEPx)
        // 4. OneEuro beats EMA on saccade settling latency
        XCTAssertLessThan(hybridOneEuro.saccadeSettlingLatencyMs, hybridEMA.saccadeSettlingLatencyMs)
    }

    // MARK: - 8. Wink Detector & Pre-Wink Gaze Lookback

    func testWinkDetectorTriggersLeftAndRightHoldAndRejectsBilateralBlinks() {
        var detector = WinkDetector(config: WinkDetectorConfig(holdDuration: 0.20, cooldownDuration: 1.0))
        let dt = 1.0 / 30.0
        var t = 0.0

        func makeFrame(left: Double, right: Double, yaw: Double = 0.0) -> FaceLandmarkFeatures {
            FaceLandmarkFeatures(
                timestamp: t,
                leftPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                rightPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                eyeOpenness: (left + right) * 0.5,
                leftEyeOpenness: left,
                rightEyeOpenness: right,
                noseTip: NormalizedPoint(x: 0.5, y: 0.5),
                faceCenter: NormalizedPoint(x: 0.5, y: 0.5),
                faceScale: 0.32,
                yaw: yaw,
                pitch: 0.0,
                roll: 0.0,
                pupilConfidence: 0.9,
                faceConfidence: 0.95
            )
        }

        // Warm up baseline with 10 open frames
        for _ in 0..<10 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.85, right: 0.85)))
            t += dt
        }

        // 1. Sustained left wink (~270 ms): should trigger .left exactly once
        var leftEvents: [WinkEvent] = []
        for _ in 0..<9 {
            if let ev = detector.update(with: makeFrame(left: 0.12, right: 0.78)) {
                leftEvents.append(ev)
            }
            t += dt
        }
        XCTAssertEqual(leftEvents.count, 1)
        XCTAssertEqual(leftEvents.first?.eye, .left)

        // Holding closed longer must NOT re-trigger
        for _ in 0..<15 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.10, right: 0.80)))
            t += dt
        }

        // Re-open eyes and wait past cooldown
        for _ in 0..<35 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.85, right: 0.85)))
            t += dt
        }

        // 2. Bilateral blink (including 1-frame staggered onset and offset): 0 triggers
        XCTAssertNil(detector.update(with: makeFrame(left: 0.20, right: 0.80)))
        t += dt
        for _ in 0..<6 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.08, right: 0.08)))
            t += dt
        }
        XCTAssertNil(detector.update(with: makeFrame(left: 0.80, right: 0.20)))
        t += dt
        for _ in 0..<10 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.85, right: 0.85)))
            t += dt
        }

        // 3. Single-frame glitch: 0 triggers
        XCTAssertNil(detector.update(with: makeFrame(left: 0.05, right: 0.85)))
        t += dt
        for _ in 0..<6 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.85, right: 0.85)))
            t += dt
        }

        // 4. Strong head yaw asymmetry: 0 triggers
        for _ in 0..<10 {
            XCTAssertNil(detector.update(with: makeFrame(left: 0.10, right: 0.85, yaw: 0.48)))
            t += dt
        }

        // 5. Sustained right wink (~270 ms): should trigger .right exactly once
        var rightEvents: [WinkEvent] = []
        for _ in 0..<9 {
            if let ev = detector.update(with: makeFrame(left: 0.78, right: 0.14)) {
                rightEvents.append(ev)
            }
            t += dt
        }
        XCTAssertEqual(rightEvents.count, 1)
        XCTAssertEqual(rightEvents.first?.eye, .right)
    }

    func testWinkDetectorAdaptiveBaselineHandlesAsymmetricEyes() {
        var detector = WinkDetector(config: WinkDetectorConfig(holdDuration: 0.18, cooldownDuration: 0.8))
        let dt = 1.0 / 30.0
        var t = 0.0

        func step(left: Double, right: Double) -> WinkEvent? {
            defer { t += dt }
            return detector.update(with: FaceLandmarkFeatures(
                timestamp: t,
                leftPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                rightPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                eyeOpenness: (left + right) * 0.5,
                leftEyeOpenness: left,
                rightEyeOpenness: right,
                noseTip: NormalizedPoint(x: 0.5, y: 0.5),
                faceCenter: NormalizedPoint(x: 0.5, y: 0.5),
                faceScale: 0.32,
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                pupilConfidence: 0.9,
                faceConfidence: 0.95
            ))
        }

        // Natural asymmetry: left eye baseline ~0.62, right eye baseline ~0.88
        for _ in 0..<20 {
            XCTAssertNil(step(left: 0.62, right: 0.88))
        }

        // Deliberate right wink while left stays at its natural 0.58
        var triggered: WinkEvent?
        for _ in 0..<9 {
            if let ev = step(left: 0.58, right: 0.18) {
                triggered = ev
            }
        }
        XCTAssertEqual(triggered?.eye, .right)
    }

    func testGazeLookbackBufferFreezesPreWinkFixation() {
        var buffer = GazeLookbackBuffer(retentionDuration: 1.5)
        let block = ScreenTextBlock(
            id: "blk-1",
            boundingBox: NormalizedRect(x: 0.2, y: 0.3, width: 0.3, height: 0.2),
            text: "func handleWink()",
            confidence: 0.95
        )
        let dt = 1.0 / 30.0
        var t = 0.0
        // 30 frames (1.0s) of stable fixation at (0.30, 0.40)
        for _ in 0..<30 {
            buffer.append(timestamp: t, gazePoint: NormalizedPoint(x: 0.30, y: 0.40), lockedBlock: block)
            t += dt
        }
        let onsetTime = t
        // 8 frames of wink-yanked gaze far away at (0.88, 0.92)
        for _ in 0..<8 {
            buffer.append(timestamp: t, gazePoint: NormalizedPoint(x: 0.88, y: 0.92), lockedBlock: nil)
            t += dt
        }

        let snapshot = buffer.snapshotBeforeWink(onsetTime: onsetTime)
        XCTAssertNotNil(snapshot)
        XCTAssertEqual(snapshot!.gazePoint.x, 0.30, accuracy: 0.005)
        XCTAssertEqual(snapshot!.gazePoint.y, 0.40, accuracy: 0.005)
        XCTAssertEqual(snapshot!.lockedBlock?.id, "blk-1")
    }

    func testFaceLandmarkFeaturesLegacyDecodingBackwardsCompatibility() throws {
        // JSON without leftEyeOpenness / rightEyeOpenness (legacy calibration.json format)
        let legacyJSON = """
        {
          "timestamp": 1.25,
          "leftPupilOffset": {"x": 0.5, "y": 0.5},
          "rightPupilOffset": {"x": 0.5, "y": 0.5},
          "eyeOpenness": 0.77,
          "noseTip": {"x": 0.5, "y": 0.5},
          "faceCenter": {"x": 0.5, "y": 0.5},
          "faceScale": 0.32,
          "yaw": 0.0,
          "pitch": 0.0,
          "roll": 0.0,
          "pupilConfidence": 0.9,
          "faceConfidence": 0.95
        }
        """.data(using: .utf8)!

        let decoded = try JSONDecoder().decode(FaceLandmarkFeatures.self, from: legacyJSON)
        XCTAssertEqual(decoded.eyeOpenness, 0.77, accuracy: 1e-6)
        XCTAssertEqual(decoded.leftEyeOpenness, 0.77, accuracy: 1e-6)
        XCTAssertEqual(decoded.rightEyeOpenness, 0.77, accuracy: 1e-6)
    }

    func testExternalGazeDetailedFrameDecodesEARAndFallsBackToBlendshapes() throws {
        // Frame with both geometric EAR and cross-coupled blendshapes: EAR must take priority.
        let earJSON = """
        {
          "timestamp": 2.5,
          "point": {"x": 0.48, "y": 0.52},
          "onScreen": true,
          "confidence": 0.96,
          "source": "noseFallback",
          "isBlinking": false,
          "blinkLeft": 0.45,
          "blinkRight": 0.85,
          "earLeft": 0.28,
          "earRight": 0.105
        }
        """.data(using: .utf8)!

        let earFrame = try JSONDecoder().decode(ExternalGazeDetailedFrame.self, from: earJSON)
        XCTAssertEqual(earFrame.earLeft ?? -1, 0.28, accuracy: 1e-6)
        XCTAssertEqual(earFrame.earRight ?? -1, 0.105, accuracy: 1e-6)
        let earOpen = try XCTUnwrap(earFrame.resolvedEyeOpenness)
        XCTAssertEqual(earOpen.left, 0.28 / 0.35, accuracy: 1e-6)
        XCTAssertEqual(earOpen.right, 0.105 / 0.35, accuracy: 1e-6)

        // Legacy frame without earLeft/earRight: must fall back to 1.0 - blinkLeft/Right.
        let legacyJSON = """
        {
          "timestamp": 2.6,
          "point": {"x": 0.50, "y": 0.50},
          "confidence": 0.95,
          "source": "noseFallback",
          "isBlinking": false,
          "blinkLeft": 0.12,
          "blinkRight": 0.82
        }
        """.data(using: .utf8)!

        let legacyFrame = try JSONDecoder().decode(ExternalGazeDetailedFrame.self, from: legacyJSON)
        XCTAssertNil(legacyFrame.earLeft)
        XCTAssertNil(legacyFrame.earRight)
        let fallbackOpen = try XCTUnwrap(legacyFrame.resolvedEyeOpenness)
        XCTAssertEqual(fallbackOpen.left, 0.88, accuracy: 1e-6)
        XCTAssertEqual(fallbackOpen.right, 0.18, accuracy: 1e-6)
    }

    func testGeometricEARAsymmetricWinkVsBilateralBlink() {
        var detector = WinkDetector(
            config: WinkDetectorConfig(
                closedRelativeThreshold: 0.55,
                openRelativeThreshold: 0.68,
                minAsymmetry: 0.22,
                bilateralBlinkRelativeThreshold: 0.58,
                blinkRefractoryDuration: 0.16,
                holdDuration: 0.16,
                cooldownDuration: 1.0,
                maxAbsYaw: 0.45,
                minFaceConfidence: 0.35,
                maxMissedFrames: 3,
                baselineTau: 3.0
            )
        )
        let dt = 1.0 / 30.0
        var t = 0.0

        func step(earL: Double, earR: Double) -> WinkEvent? {
            defer { t += dt }
            let leftOpen = ExternalGazeDetailedFrame.normalizedOpenness(fromEAR: earL)
            let rightOpen = ExternalGazeDetailedFrame.normalizedOpenness(fromEAR: earR)
            return detector.update(with: FaceLandmarkFeatures(
                timestamp: t,
                leftPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                rightPupilOffset: NormalizedPoint(x: 0.5, y: 0.5),
                eyeOpenness: 0.5 * (leftOpen + rightOpen),
                leftEyeOpenness: leftOpen,
                rightEyeOpenness: rightOpen,
                noseTip: NormalizedPoint(x: 0.5, y: 0.5),
                faceCenter: NormalizedPoint(x: 0.5, y: 0.5),
                faceScale: 0.30,
                yaw: 0.0,
                pitch: 0.0,
                roll: 0.0,
                pupilConfidence: 0.95,
                faceConfidence: 0.96
            ))
        }

        // Warm up baseline with realistic open EAR (~0.29)
        for _ in 0..<15 {
            XCTAssertNil(step(earL: 0.29, earR: 0.29))
        }

        // 1. Asymmetric right-eye wink (right drops to 0.11, left stays high at 0.25) -> triggers .right
        var rightEvents: [WinkEvent] = []
        for _ in 0..<8 {
            if let ev = step(earL: 0.25, earR: 0.11) {
                rightEvents.append(ev)
            }
        }
        XCTAssertEqual(rightEvents.count, 1)
        XCTAssertEqual(rightEvents.first?.eye, .right)

        // Reopen and wait past cooldown
        for _ in 0..<35 {
            XCTAssertNil(step(earL: 0.29, earR: 0.29))
        }

        // 2. Bilateral blink (both eyes drop to <0.14 with 1-frame stagger) -> 0 triggers
        XCTAssertNil(step(earL: 0.15, earR: 0.26))
        for _ in 0..<5 {
            XCTAssertNil(step(earL: 0.10, earR: 0.11))
        }
        XCTAssertNil(step(earL: 0.27, earR: 0.14))
        for _ in 0..<10 {
            XCTAssertNil(step(earL: 0.29, earR: 0.29))
        }

        // 3. Asymmetric left-eye wink (left drops to 0.12, right stays high at 0.26) -> triggers .left
        var leftEvents: [WinkEvent] = []
        for _ in 0..<8 {
            if let ev = step(earL: 0.12, earR: 0.26) {
                leftEvents.append(ev)
            }
        }
        XCTAssertEqual(leftEvents.count, 1)
        XCTAssertEqual(leftEvents.first?.eye, .left)
    }

    // MARK: - Helpers

    private func stdDev(of points: [NormalizedPoint], around center: NormalizedPoint) -> Double {
        guard !points.isEmpty else { return 0.0 }
        let sumSq = points.reduce(0.0) { acc, p in
            let dx = p.x - center.x
            let dy = p.y - center.y
            return acc + dx * dx + dy * dy
        }
        return sqrt(sumSq / Double(points.count))
    }
}
