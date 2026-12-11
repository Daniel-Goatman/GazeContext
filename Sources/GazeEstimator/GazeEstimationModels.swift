import Foundation
import GazeContextCore

/// Protocol shared by all gaze estimation strategies.
public protocol GazeEstimationModel: Sendable {
    var strategyName: String { get }
    var isCalibrated: Bool { get }
    mutating func fit(samples: [CalibrationSample]) throws
    mutating func predict(from features: FaceLandmarkFeatures) throws -> GazeSample
    mutating func resetState()
}

public extension GazeEstimationModel {
    mutating func resetState() {}
}

// MARK: - Option A: EyeAndPoseGazeModel

/// Option A: Ridge-regularized 2nd-order polynomial regression mapping eye/iris offsets
/// and head pose (`yaw`, `pitch`, `roll`, `faceCenter`) to normalized screen coordinates.
public struct EyeAndPoseGazeModel: GazeEstimationModel, Codable, Equatable {
    public var strategyName: String { "EyeAndPose" }
    public var regressor: RidgeRegressor2D
    public var blinkOpennessThreshold: Double

    public init(lambda: Double = 0.02, blinkOpennessThreshold: Double = 0.25) {
        self.regressor = RidgeRegressor2D(lambda: lambda)
        self.blinkOpennessThreshold = blinkOpennessThreshold
    }

    public var isCalibrated: Bool {
        regressor.isFitted
    }

    public static func featureVector(from f: FaceLandmarkFeatures) -> [Double] {
        let px = (f.leftPupilOffset.x + f.rightPupilOffset.x) * 0.5 - 0.5
        let py = (f.leftPupilOffset.y + f.rightPupilOffset.y) * 0.5 - 0.5
        let fcx = f.faceCenter.x - 0.5
        let fcy = f.faceCenter.y - 0.5
        let yaw = f.yaw
        let pitch = f.pitch
        let roll = f.roll

        return [
            // 1st-order eye + head pose terms
            px, py,
            yaw, pitch, roll,
            fcx, fcy,
            // 2nd-order polynomial interaction terms
            px * px, py * py, px * py,
            px * yaw, py * pitch,
        ]
    }

    public mutating func fit(samples: [CalibrationSample]) throws {
        // Prefer samples where eyes are open and pupils are confidently detected.
        let validSamples = samples.filter {
            $0.features.eyeOpenness >= blinkOpennessThreshold &&
            $0.features.pupilConfidence >= 0.3
        }
        let trainingSet = validSamples.count >= 5 ? validSamples : samples
        guard trainingSet.count >= 5 else {
            throw GazeEstimationError.insufficientCalibrationSamples(required: 5, actual: trainingSet.count)
        }

        let rawFeatures = trainingSet.map { Self.featureVector(from: $0.features) }
        let targetsX = trainingSet.map(\.target.x)
        let targetsY = trainingSet.map(\.target.y)
        try regressor.fit(rawFeatures: rawFeatures, targetsX: targetsX, targetsY: targetsY)
    }

    public func predict(from features: FaceLandmarkFeatures) throws -> GazeSample {
        let raw = Self.featureVector(from: features)
        let (x, y) = try regressor.predict(rawFeature: raw)
        let isBlinking = features.eyeOpenness < blinkOpennessThreshold
        let confidence = isBlinking ? 0.0 : max(0.0, min(1.0, features.pupilConfidence * features.faceConfidence))
        return GazeSample(
            timestamp: features.timestamp,
            point: NormalizedPoint(x: x, y: y).clamped(),
            confidence: confidence,
            source: .eyeAndPose,
            isBlinking: isBlinking
        )
    }
}

// MARK: - Option B: NoseFallbackGazeModel

/// Option B: Ridge-regularized 2nd-order polynomial regression using ONLY nose tip,
/// head pose (`yaw`, `pitch`, `roll`), and face center/scale. Completely immune to
/// glasses glare, eye occlusion, and pupil dropout.
public struct NoseFallbackGazeModel: GazeEstimationModel, Codable, Equatable {
    public var strategyName: String { "NoseFallback" }
    public var regressor: RidgeRegressor2D
    public var blinkOpennessThreshold: Double

    public init(lambda: Double = 0.12, blinkOpennessThreshold: Double = 0.25) {
        self.regressor = RidgeRegressor2D(lambda: lambda)
        self.blinkOpennessThreshold = blinkOpennessThreshold
    }

    public var isCalibrated: Bool {
        regressor.isFitted
    }

    public static func featureVector(from f: FaceLandmarkFeatures) -> [Double] {
        let nx = f.noseTip.x - 0.5
        let ny = f.noseTip.y - 0.5
        let fcx = f.faceCenter.x - 0.5
        let fcy = f.faceCenter.y - 0.5
        let relNx = f.noseTip.x - f.faceCenter.x
        let relNy = f.noseTip.y - f.faceCenter.y
        let fs = f.faceScale - 0.3
        let yaw = f.yaw
        let pitch = f.pitch
        let roll = f.roll

        return [
            // 1st-order nose + head pose + face geometry
            nx, ny, relNx, relNy,
            yaw, pitch, roll,
            fcx, fcy, fs,
            // 2nd-order polynomial terms
            nx * nx, ny * ny, nx * ny,
            yaw * yaw, pitch * pitch, yaw * pitch,
            nx * yaw, ny * pitch,
        ]
    }

    public mutating func fit(samples: [CalibrationSample]) throws {
        let validSamples = samples.filter { $0.features.faceConfidence >= 0.3 }
        let trainingSet = validSamples.count >= 5 ? validSamples : samples
        guard trainingSet.count >= 5 else {
            throw GazeEstimationError.insufficientCalibrationSamples(required: 5, actual: trainingSet.count)
        }

        let rawFeatures = trainingSet.map { Self.featureVector(from: $0.features) }
        let targetsX = trainingSet.map(\.target.x)
        let targetsY = trainingSet.map(\.target.y)
        try regressor.fit(rawFeatures: rawFeatures, targetsX: targetsX, targetsY: targetsY)
    }

    public func predict(from features: FaceLandmarkFeatures) throws -> GazeSample {
        let raw = Self.featureVector(from: features)
        let (x, y) = try regressor.predict(rawFeature: raw)
        let isBlinking = features.eyeOpenness < blinkOpennessThreshold
        let confidence = max(0.0, min(1.0, features.faceConfidence * 0.78))
        return GazeSample(
            timestamp: features.timestamp,
            point: NormalizedPoint(x: x, y: y).clamped(),
            confidence: confidence,
            source: .noseFallback,
            isBlinking: isBlinking
        )
    }
}

// MARK: - Option C: HybridBlendedGazeModel

/// Option C: Smoothly blends `EyeAndPoseGazeModel` and `NoseFallbackGazeModel` based on
/// `pupilConfidence`, holds/freezes smoothly during blinks (`eyeOpenness < threshold`),
/// and automatically falls back to `.noseFallback` during pupil dropouts (e.g. glasses glare).
public struct HybridBlendedGazeModel: GazeEstimationModel, Codable, Equatable {
    public var strategyName: String { "HybridBlended" }
    public var eyeModel: EyeAndPoseGazeModel
    public var noseModel: NoseFallbackGazeModel
    public var blinkOpennessThreshold: Double
    public var lowPupilConfidence: Double
    public var highPupilConfidence: Double
    public var maxBlinkHoldDuration: TimeInterval

    private var lastValidPoint: NormalizedPoint?
    private var lastValidTimestamp: TimeInterval?

    public init(
        eyeLambda: Double = 0.02,
        noseLambda: Double = 0.12,
        blinkOpennessThreshold: Double = 0.25,
        lowPupilConfidence: Double = 0.20,
        highPupilConfidence: Double = 0.75,
        maxBlinkHoldDuration: TimeInterval = 0.40
    ) {
        self.eyeModel = EyeAndPoseGazeModel(lambda: eyeLambda, blinkOpennessThreshold: blinkOpennessThreshold)
        self.noseModel = NoseFallbackGazeModel(lambda: noseLambda, blinkOpennessThreshold: blinkOpennessThreshold)
        self.blinkOpennessThreshold = blinkOpennessThreshold
        self.lowPupilConfidence = lowPupilConfidence
        self.highPupilConfidence = highPupilConfidence
        self.maxBlinkHoldDuration = maxBlinkHoldDuration
    }

    public var isCalibrated: Bool {
        eyeModel.isCalibrated && noseModel.isCalibrated
    }

    public mutating func resetState() {
        lastValidPoint = nil
        lastValidTimestamp = nil
    }

    public mutating func fit(samples: [CalibrationSample]) throws {
        try eyeModel.fit(samples: samples)
        try noseModel.fit(samples: samples)
        resetState()
    }

    /// Computes smoothstep blend weight in [0, 1] for the eye+pose model given `pupilConfidence`.
    public func eyeBlendWeight(for pupilConfidence: Double) -> Double {
        let span = max(highPupilConfidence - lowPupilConfidence, 1e-6)
        let t = max(0.0, min(1.0, (pupilConfidence - lowPupilConfidence) / span))
        return t * t * (3.0 - 2.0 * t)
    }

    public mutating func predict(from features: FaceLandmarkFeatures) throws -> GazeSample {
        guard isCalibrated else {
            throw GazeEstimationError.notCalibrated
        }

        let noseSample = try noseModel.predict(from: features)
        let isBlinking = features.eyeOpenness < blinkOpennessThreshold

        if isBlinking {
            // Freeze on the last valid gaze point during short blinks to avoid eyelid-occlusion jumps.
            if let heldPoint = lastValidPoint,
               let lastTs = lastValidTimestamp,
               (features.timestamp - lastTs) <= maxBlinkHoldDuration {
                return GazeSample(
                    timestamp: features.timestamp,
                    point: heldPoint,
                    confidence: max(0.25, features.faceConfidence * 0.5),
                    source: .hybridBlended,
                    isBlinking: true
                )
            }
            // If eyes remain closed past maxBlinkHoldDuration, fall back to nose-only head pose.
            return GazeSample(
                timestamp: features.timestamp,
                point: noseSample.point,
                confidence: noseSample.confidence * 0.7,
                source: .noseFallback,
                isBlinking: true
            )
        }

        let weight = eyeBlendWeight(for: features.pupilConfidence)
        let finalPoint: NormalizedPoint
        let finalSource: GazeSource
        let finalConfidence: Double

        if weight <= 0.05 {
            finalPoint = noseSample.point
            finalSource = .noseFallback
            finalConfidence = noseSample.confidence
        } else {
            let eyeSample = try eyeModel.predict(from: features)
            finalPoint = NormalizedPoint(
                x: weight * eyeSample.point.x + (1.0 - weight) * noseSample.point.x,
                y: weight * eyeSample.point.y + (1.0 - weight) * noseSample.point.y
            ).clamped()
            finalSource = .hybridBlended
            finalConfidence = max(
                0.0,
                min(1.0, weight * eyeSample.confidence + (1.0 - weight) * noseSample.confidence)
            )
        }

        lastValidPoint = finalPoint
        lastValidTimestamp = features.timestamp

        return GazeSample(
            timestamp: features.timestamp,
            point: finalPoint,
            confidence: finalConfidence,
            source: finalSource,
            isBlinking: false
        )
    }
}
