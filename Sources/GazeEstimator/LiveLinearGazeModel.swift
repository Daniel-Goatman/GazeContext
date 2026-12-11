import Foundation
import GazeContextCore

/// Standardized 1st-order Ridge linear gaze model engineered specifically for noisy real-world
/// Apple Vision webcam landmarks (5-point or 9-point calibration).
///
/// Unlike a 21-feature 2nd-order polynomial (which can wildly overfit 5 calibration targets and
/// explode toward screen edges on small eye jitter), z-score-standardized linear Ridge regression
/// with per-target outlier trimming produces bounded, monotone, well-conditioned screen predictions.
public enum LiveLinearGazeError: Error, Sendable {
    case insufficientSamples(required: Int, actual: Int)
    case notCalibrated
}

public struct LiveLinearGazeModel: GazeEstimationModel, Sendable {
    public var strategyName: String { forceNoseMode ? "LiveNoseHeadPointing" : "LiveLinearStandardized" }
    public var lambda: Double
    public var pupilFallbackThreshold: Double
    public var blinkOpennessThreshold: Double
    /// When true, uses ONLY translation-invariant geometric head/nose orientation (`yaw`, `pitch`).
    public var forceNoseMode: Bool

    private var eyeMeans: [Double] = []
    private var eyeStds: [Double] = []
    private var eyeWeightsX: [Double] = []
    private var eyeWeightsY: [Double] = []

    private var noseMeans: [Double] = []
    private var noseStds: [Double] = []
    private var noseWeightsX: [Double] = []
    private var noseWeightsY: [Double] = []

    private var lastValidPoint: NormalizedPoint?

    public init(
        lambda: Double = 3.0,
        pupilFallbackThreshold: Double = 0.35,
        blinkOpennessThreshold: Double = 0.12,
        forceNoseMode: Bool = false
    ) {
        self.lambda = lambda
        self.pupilFallbackThreshold = pupilFallbackThreshold
        self.blinkOpennessThreshold = blinkOpennessThreshold
        self.forceNoseMode = forceNoseMode
    }

    public var isCalibrated: Bool {
        !eyeWeightsX.isEmpty && !noseWeightsX.isEmpty
    }

    public mutating func resetState() {
        lastValidPoint = nil
    }

    public mutating func fit(samples: [CalibrationSample]) throws {
        let valid = samples.filter { $0.features.faceConfidence > 0.1 && $0.features.eyeOpenness >= blinkOpennessThreshold }
        guard valid.count >= 5 else {
            throw LiveLinearGazeError.insufficientSamples(required: 5, actual: valid.count)
        }

        // Trim per-target outliers so a single noisy Vision frame never skews the fit.
        let trimmed = Self.trimOutliersPerTarget(valid)
        let working = trimmed.count >= 5 ? trimmed : valid

        let targetsX = working.map(\.target.x)
        let targetsY = working.map(\.target.y)

        // Fit eye + pose standardized linear model
        let rawEye = working.map { Self.rawEyeFeatures($0.features) }
        let (eMeans, eStds, eDesign) = Self.standardize(rawEye)
        self.eyeMeans = eMeans
        self.eyeStds = eStds
        self.eyeWeightsX = try RidgeLinearSolver.fitRidge(designMatrix: eDesign, targets: targetsX, lambda: lambda)
        self.eyeWeightsY = try RidgeLinearSolver.fitRidge(designMatrix: eDesign, targets: targetsY, lambda: lambda)

        // Fit nose + pose fallback standardized linear model
        let rawNose = working.map { Self.rawNoseFeatures($0.features) }
        let (nMeans, nStds, nDesign) = Self.standardize(rawNose)
        self.noseMeans = nMeans
        self.noseStds = nStds
        self.noseWeightsX = try RidgeLinearSolver.fitRidge(designMatrix: nDesign, targets: targetsX, lambda: lambda)
        self.noseWeightsY = try RidgeLinearSolver.fitRidge(designMatrix: nDesign, targets: targetsY, lambda: lambda)

        self.lastValidPoint = nil
    }

    public mutating func predict(from features: FaceLandmarkFeatures) throws -> GazeSample {
        guard isCalibrated else {
            throw LiveLinearGazeError.notCalibrated
        }

        let isBlinking = features.eyeOpenness < blinkOpennessThreshold
        let isSingleEyeClosed = min(features.leftEyeOpenness, features.rightEyeOpenness) < 0.22
            && abs(features.leftEyeOpenness - features.rightEyeOpenness) >= 0.25
        if (isBlinking || isSingleEyeClosed), let held = lastValidPoint {
            return GazeSample(
                timestamp: features.timestamp,
                point: held,
                confidence: isBlinking ? 0.15 : 0.30,
                source: .hybridBlended,
                isBlinking: isBlinking
            )
        }

        let nosePt = predictStandardized(
            raw: Self.rawNoseFeatures(features),
            means: noseMeans,
            stds: noseStds,
            wx: noseWeightsX,
            wy: noseWeightsY
        )

        let point: NormalizedPoint
        let source: GazeSource
        let confidence: Double

        if forceNoseMode || features.pupilConfidence < pupilFallbackThreshold {
            point = nosePt.clamped()
            source = .noseFallback
            confidence = max(0.35, features.faceConfidence * 0.85)
        } else {
            let eyePt = predictStandardized(
                raw: Self.rawEyeFeatures(features),
                means: eyeMeans,
                stds: eyeStds,
                wx: eyeWeightsX,
                wy: eyeWeightsY
            )
            // Smoothly blend near the threshold
            let w = min(max((features.pupilConfidence - pupilFallbackThreshold) / (1.0 - pupilFallbackThreshold), 0.0), 1.0)
            point = NormalizedPoint(
                x: w * eyePt.x + (1.0 - w) * nosePt.x,
                y: w * eyePt.y + (1.0 - w) * nosePt.y
            ).clamped()
            source = .hybridBlended
            confidence = min(1.0, features.faceConfidence * (0.5 + 0.5 * features.pupilConfidence))
        }

        lastValidPoint = point
        return GazeSample(
            timestamp: features.timestamp,
            point: point,
            confidence: confidence,
            source: source,
            isBlinking: false
        )
    }

    private func predictStandardized(
        raw: [Double],
        means: [Double],
        stds: [Double],
        wx: [Double],
        wy: [Double]
    ) -> NormalizedPoint {
        var x = wx[0]
        var y = wy[0]
        for j in 0..<raw.count {
            // Clamp standardized z-scores to [-3.0, 3.0] so extreme landmark glitches can never explode.
            let z = min(max((raw[j] - means[j]) / stds[j], -3.0), 3.0)
            x += wx[j + 1] * z
            y += wy[j + 1] * z
        }
        return NormalizedPoint(x: x, y: y)
    }

    /// Translation- and scale-invariant eye + geometric head orientation features.
    /// Deliberately excludes raw camera `noseTip.x/y` and `faceCenter` so shifting in your chair
    /// never biases the gaze pointer toward a screen edge.
    private static func rawEyeFeatures(_ f: FaceLandmarkFeatures) -> [Double] {
        let px = 0.5 * (f.leftPupilOffset.x + f.rightPupilOffset.x)
        let py = 0.5 * (f.leftPupilOffset.y + f.rightPupilOffset.y)
        return [px, py, f.yaw, f.pitch]
    }

    /// Translation- and scale-invariant geometric nose/head-pointing features.
    private static func rawNoseFeatures(_ f: FaceLandmarkFeatures) -> [Double] {
        return [f.yaw, f.pitch]
    }

    private static func standardize(_ rows: [[Double]]) -> (means: [Double], stds: [Double], design: [[Double]]) {
        let n = rows.count
        let d = rows[0].count
        var means = Array(repeating: 0.0, count: d)
        for row in rows {
            for j in 0..<d { means[j] += row[j] }
        }
        for j in 0..<d { means[j] /= Double(n) }

        var stds = Array(repeating: 0.0, count: d)
        for row in rows {
            for j in 0..<d {
                let diff = row[j] - means[j]
                stds[j] += diff * diff
            }
        }
        for j in 0..<d {
            let variance = stds[j] / Double(max(n - 1, 1))
            stds[j] = max(sqrt(variance), 1e-4)
        }

        let design = rows.map { row -> [Double] in
            var v = [1.0]
            v.reserveCapacity(d + 1)
            for j in 0..<d {
                v.append((row[j] - means[j]) / stds[j])
            }
            return v
        }
        return (means, stds, design)
    }

    private static func trimOutliersPerTarget(_ samples: [CalibrationSample]) -> [CalibrationSample] {
        var groups: [String: [CalibrationSample]] = [:]
        for s in samples {
            let key = "\(Int((s.target.x * 100).rounded()))_\(Int((s.target.y * 100).rounded()))"
            groups[key, default: []].append(s)
        }

        var result: [CalibrationSample] = []
        for (_, group) in groups {
            if group.count < 5 {
                result.append(contentsOf: group)
                continue
            }
            let pxs = group.map { 0.5 * ($0.features.leftPupilOffset.x + $0.features.rightPupilOffset.x) }
            let pys = group.map { 0.5 * ($0.features.leftPupilOffset.y + $0.features.rightPupilOffset.y) }
            let medX = median(pxs)
            let medY = median(pys)
            let dists = zip(pxs, pys).map { hypot($0 - medX, $1 - medY) }
            let sortedDists = dists.sorted()
            let cutoff = sortedDists[Int(Double(sortedDists.count - 1) * 0.78)]
            for (idx, s) in group.enumerated() where dists[idx] <= cutoff + 1e-9 {
                result.append(s)
            }
        }
        return result
    }

    private static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 0 {
            return 0.5 * (sorted[mid - 1] + sorted[mid])
        }
        return sorted[mid]
    }
}

/// Two-stage temporal smoother for live webcam gaze:
/// 1. Sliding median filter (default 5 frames) kills single-frame Apple Vision landmark spikes.
/// 2. Heavily damped One-Euro filter smoothly glides during fixations while tracking deliberate jumps.
public struct MedianOneEuroGazeFilter: GazeTemporalFilter, Sendable {
    public var filterName: String { "MedianOneEuro" }
    public let windowSize: Int
    private var xs: [Double] = []
    private var ys: [Double] = []
    private var oneEuro: OneEuroGazeFilter

    public init(
        windowSize: Int = 5,
        minCutoff: Double = 0.45,
        beta: Double = 0.015,
        dCutoff: Double = 1.0
    ) {
        self.windowSize = max(1, windowSize)
        self.oneEuro = OneEuroGazeFilter(minCutoff: minCutoff, beta: beta, dCutoff: dCutoff)
    }

    public mutating func reset() {
        xs.removeAll()
        ys.removeAll()
        oneEuro.reset()
    }

    public mutating func filter(_ sample: GazeSample) -> GazeSample {
        if sample.isBlinking {
            return oneEuro.filter(sample)
        }
        xs.append(sample.point.x)
        ys.append(sample.point.y)
        if xs.count > windowSize { xs.removeFirst() }
        if ys.count > windowSize { ys.removeFirst() }

        let medX = Self.median(xs)
        let medY = Self.median(ys)
        var medSample = sample
        medSample.point = NormalizedPoint(x: medX, y: medY)
        return oneEuro.filter(medSample)
    }

    private static func median(_ values: [Double]) -> Double {
        let s = values.sorted()
        let m = s.count / 2
        return s.count % 2 == 0 ? 0.5 * (s[m - 1] + s[m]) : s[m]
    }
}
