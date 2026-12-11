import Foundation
import GazeContextCore

/// Quantitative metrics for a single (estimation model × temporal filter) pipeline configuration.
public struct GazeBenchmarkResult: Codable, Sendable, Equatable {
    public var modelName: String
    public var filterName: String
    /// Overall RMSE in normalized screen units across the entire benchmark scenario.
    public var overallRMSENormalized: Double
    /// Overall RMSE in pixels on a 1920×1080 display.
    public var overallRMSEPx: Double
    /// RMSE during steady non-dropout fixations in pixels (1920×1080).
    public var fixationRMSEPx: Double
    /// Fixation jitter: standard deviation around local fixation centroid in pixels (1920×1080).
    public var fixationJitterPx: Double
    /// Average 90% saccade settling latency in milliseconds across step transitions.
    public var saccadeSettlingLatencyMs: Double
    /// RMSE during 2-second glasses-glare pupil dropouts in pixels (1920×1080).
    public var dropoutRMSEPx: Double
    /// RMSE during 150ms blinks in pixels (1920×1080).
    public var blinkRMSEPx: Double
    /// Combined RMSE across both pupil dropout and blink frames in pixels (1920×1080).
    public var dropoutAndBlinkRMSEPx: Double

    public init(
        modelName: String,
        filterName: String,
        overallRMSENormalized: Double,
        overallRMSEPx: Double,
        fixationRMSEPx: Double,
        fixationJitterPx: Double,
        saccadeSettlingLatencyMs: Double,
        dropoutRMSEPx: Double,
        blinkRMSEPx: Double,
        dropoutAndBlinkRMSEPx: Double
    ) {
        self.modelName = modelName
        self.filterName = filterName
        self.overallRMSENormalized = overallRMSENormalized
        self.overallRMSEPx = overallRMSEPx
        self.fixationRMSEPx = fixationRMSEPx
        self.fixationJitterPx = fixationJitterPx
        self.saccadeSettlingLatencyMs = saccadeSettlingLatencyMs
        self.dropoutRMSEPx = dropoutRMSEPx
        self.blinkRMSEPx = blinkRMSEPx
        self.dropoutAndBlinkRMSEPx = dropoutAndBlinkRMSEPx
    }
}

/// Runs the 3×3 benchmark matrix across all gaze estimation strategies and temporal filters.
public enum GazeBenchmark: Sendable {
    public static let referenceWidth: Double = 1920.0
    public static let referenceHeight: Double = 1080.0

    /// Runs all 3 estimation models × all 3 temporal filters (9 combinations) on a shared
    /// 9-point calibration set and 30 Hz synthetic benchmark scenario.
    public static func runFullMatrix(
        simulator: GazeSimulator = GazeSimulator(seed: 42),
        fps: Double = 30.0
    ) throws -> [GazeBenchmarkResult] {
        let calibration = simulator.generateCalibrationSequence(
            targets: CalibrationGrid.ninePoint(),
            samplesPerPoint: 12,
            fps: fps
        )
        let scenario = simulator.generateBenchmarkScenario(fps: fps)

        let modelFactories: [() -> any GazeEstimationModel] = [
            { EyeAndPoseGazeModel() },
            { NoseFallbackGazeModel() },
            { HybridBlendedGazeModel() },
        ]

        let filterFactories: [() -> any GazeTemporalFilter] = [
            { ExponentialMovingAverageFilter(alpha: 0.25) },
            { OneEuroGazeFilter(minCutoff: 1.0, beta: 2.5, dCutoff: 1.0) },
            { KalmanGazeFilter(processNoise: 35.0, measurementNoise: 0.0012) },
        ]

        var results: [GazeBenchmarkResult] = []
        results.reserveCapacity(modelFactories.count * filterFactories.count)

        for makeModel in modelFactories {
            var model = makeModel()
            try model.fit(samples: calibration)

            for makeFilter in filterFactories {
                model.resetState()
                var filter = makeFilter()
                filter.reset()

                var predictions: [GazeSample] = []
                predictions.reserveCapacity(scenario.count)

                for frame in scenario {
                    let raw = try model.predict(from: frame.features)
                    let smoothed = filter.filter(raw)
                    predictions.append(smoothed)
                }

                let result = evaluate(
                    modelName: model.strategyName,
                    filterName: filter.filterName,
                    frames: scenario,
                    predictions: predictions
                )
                results.append(result)
            }
        }

        return results
    }

    public static func evaluate(
        modelName: String,
        filterName: String,
        frames: [SimulatedGazeFrame],
        predictions: [GazeSample]
    ) -> GazeBenchmarkResult {
        precondition(frames.count == predictions.count)

        var allSqNorm = 0.0
        var allSqPx = 0.0
        var fixSqPx = 0.0
        var fixCount = 0
        var dropoutSqPx = 0.0
        var dropoutCount = 0
        var blinkSqPx = 0.0
        var blinkCount = 0
        var resilientSqPx = 0.0
        var resilientCount = 0

        for i in 0..<frames.count {
            let gt = frames[i].groundTruth
            let pred = predictions[i].point
            let dxNorm = pred.x - gt.x
            let dyNorm = pred.y - gt.y
            let sqNorm = dxNorm * dxNorm + dyNorm * dyNorm

            let dxPx = dxNorm * referenceWidth
            let dyPx = dyNorm * referenceHeight
            let sqPx = dxPx * dxPx + dyPx * dyPx

            allSqNorm += sqNorm
            allSqPx += sqPx

            switch frames[i].phase {
            case .fixation:
                fixSqPx += sqPx
                fixCount += 1
            case .pupilDropout:
                dropoutSqPx += sqPx
                dropoutCount += 1
                resilientSqPx += sqPx
                resilientCount += 1
            case .blink:
                blinkSqPx += sqPx
                blinkCount += 1
                resilientSqPx += sqPx
                resilientCount += 1
            case .saccade:
                break
            }
        }

        let n = max(1, frames.count)
        let overallRMSENorm = sqrt(allSqNorm / Double(n))
        let overallRMSEPx = sqrt(allSqPx / Double(n))
        let fixationRMSEPx = fixCount > 0 ? sqrt(fixSqPx / Double(fixCount)) : 0.0
        let dropoutRMSEPx = dropoutCount > 0 ? sqrt(dropoutSqPx / Double(dropoutCount)) : 0.0
        let blinkRMSEPx = blinkCount > 0 ? sqrt(blinkSqPx / Double(blinkCount)) : 0.0
        let dropoutAndBlinkRMSEPx = resilientCount > 0 ? sqrt(resilientSqPx / Double(resilientCount)) : 0.0

        let fixationJitterPx = computeFixationJitterPx(frames: frames, predictions: predictions)
        let saccadeLatencyMs = computeSaccadeSettlingLatencyMs(frames: frames, predictions: predictions)

        return GazeBenchmarkResult(
            modelName: modelName,
            filterName: filterName,
            overallRMSENormalized: overallRMSENorm,
            overallRMSEPx: overallRMSEPx,
            fixationRMSEPx: fixationRMSEPx,
            fixationJitterPx: fixationJitterPx,
            saccadeSettlingLatencyMs: saccadeLatencyMs,
            dropoutRMSEPx: dropoutRMSEPx,
            blinkRMSEPx: blinkRMSEPx,
            dropoutAndBlinkRMSEPx: dropoutAndBlinkRMSEPx
        )
    }

    /// Computes frame-to-frame / residual fixation jitter (std dev of `pred - gt` within steady
    /// fixation windows, removing constant bias per segment so jitter isolates stability/noise).
    private static func computeFixationJitterPx(
        frames: [SimulatedGazeFrame],
        predictions: [GazeSample]
    ) -> Double {
        var bySegment: [Int: [(dx: Double, dy: Double)]] = [:]
        for i in 0..<frames.count {
            guard frames[i].phase == .fixation else { continue }
            let dx = (predictions[i].point.x - frames[i].groundTruth.x) * referenceWidth
            let dy = (predictions[i].point.y - frames[i].groundTruth.y) * referenceHeight
            bySegment[frames[i].segmentIndex, default: []].append((dx, dy))
        }

        var sumVar = 0.0
        var totalSamples = 0
        for (_, residuals) in bySegment where residuals.count >= 5 {
            let meanX = residuals.reduce(0.0) { $0 + $1.dx } / Double(residuals.count)
            let meanY = residuals.reduce(0.0) { $0 + $1.dy } / Double(residuals.count)
            for r in residuals {
                let ex = r.dx - meanX
                let ey = r.dy - meanY
                sumVar += ex * ex + ey * ey
            }
            totalSamples += residuals.count
        }
        guard totalSamples > 0 else { return 0.0 }
        return sqrt(sumVar / Double(totalSamples))
    }

    /// Measures average 90% settling latency (ms) across all major step saccades between segments.
    ///
    /// For each transition from segment `k-1` to `k`, we measure how long it takes for the predicted
    /// gaze to traverse at least 90% of the step vector toward the new segment's settled prediction
    /// (so steady-state bias of a nose-only model doesn't artificially inflate filter settling time).
    private static func computeSaccadeSettlingLatencyMs(
        frames: [SimulatedGazeFrame],
        predictions: [GazeSample]
    ) -> Double {
        var transitionIndices: [Int] = []
        for i in 1..<frames.count {
            if frames[i].segmentIndex != frames[i - 1].segmentIndex {
                transitionIndices.append(i)
            }
        }
        guard !transitionIndices.isEmpty else { return 0.0 }

        var latenciesMs: [Double] = []
        for startIdx in transitionIndices {
            let prevPoint = predictions[startIdx - 1].point
            let seg = frames[startIdx].segmentIndex

            // Compute settled target position for this segment using frames 0.45s..0.95s after jump
            let t0 = frames[startIdx].features.timestamp
            var settledPts: [NormalizedPoint] = []
            var j = startIdx
            while j < frames.count && frames[j].segmentIndex == seg {
                let elapsed = frames[j].features.timestamp - t0
                if elapsed >= 0.45 && elapsed <= 0.95 && frames[j].phase == .fixation {
                    settledPts.append(predictions[j].point)
                }
                j += 1
            }
            guard !settledPts.isEmpty else { continue }
            let settledX = settledPts.reduce(0.0) { $0 + $1.x } / Double(settledPts.count)
            let settledY = settledPts.reduce(0.0) { $0 + $1.y } / Double(settledPts.count)
            let settledPoint = NormalizedPoint(x: settledX, y: settledY)

            let jumpDist = prevPoint.distance(to: settledPoint)
            guard jumpDist > 0.05 else { continue }
            let thresholdDist = jumpDist * 0.10 // within 10% of jump distance = 90% settled

            // Find earliest frame where distance to settledPoint stays <= thresholdDist for 2 consecutive frames
            var settledMs = 500.0
            var k = startIdx
            while k + 1 < frames.count && frames[k].segmentIndex == seg {
                let d0 = predictions[k].point.distance(to: settledPoint)
                let d1 = predictions[k + 1].point.distance(to: settledPoint)
                if d0 <= thresholdDist && d1 <= thresholdDist {
                    settledMs = (frames[k].features.timestamp - t0) * 1000.0
                    break
                }
                k += 1
            }
            latenciesMs.append(settledMs)
        }

        guard !latenciesMs.isEmpty else { return 0.0 }
        return latenciesMs.reduce(0.0, +) / Double(latenciesMs.count)
    }

    /// Formats benchmark results as a clean GitHub-flavored Markdown table.
    public static func formatMarkdownTable(_ results: [GazeBenchmarkResult]) -> String {
        var lines: [String] = [
            "| Model | Filter | Overall RMSE (norm) | Overall RMSE (px) | Fixation Jitter (px) | Saccade 90% Latency (ms) | Dropout RMSE (px) | Blink RMSE (px) | Dropout+Blink RMSE (px) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results {
            let row = String(
                format: "| %@ | %@ | %.4f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |",
                r.modelName,
                r.filterName,
                r.overallRMSENormalized,
                r.overallRMSEPx,
                r.fixationJitterPx,
                r.saccadeSettlingLatencyMs,
                r.dropoutRMSEPx,
                r.blinkRMSEPx,
                r.dropoutAndBlinkRMSEPx
            )
            lines.append(row)
        }
        return lines.joined(separator: "\n")
    }
}
