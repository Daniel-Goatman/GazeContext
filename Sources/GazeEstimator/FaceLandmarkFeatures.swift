import Foundation
import GazeContextCore

/// Extracted facial and ocular landmarks from a single camera frame.
public struct FaceLandmarkFeatures: Codable, Sendable, Equatable {
    /// Frame timestamp in seconds.
    public var timestamp: TimeInterval
    /// Left pupil center normalized within the left eye bounding box (0..1, ~0.5 is centered).
    public var leftPupilOffset: NormalizedPoint
    /// Right pupil center normalized within the right eye bounding box (0..1, ~0.5 is centered).
    public var rightPupilOffset: NormalizedPoint
    /// Normalized eye openness in [0, 1] (values near 0 indicate a blink / closed eyes).
    public var eyeOpenness: Double
    /// Left eye normalized openness in [0, 1] (used for single-eye wink detection).
    public var leftEyeOpenness: Double
    /// Right eye normalized openness in [0, 1] (used for single-eye wink detection).
    public var rightEyeOpenness: Double
    /// Nose tip location in normalized camera frame coordinates (top-left origin, 0..1).
    public var noseTip: NormalizedPoint
    /// Face bounding box center in normalized camera frame coordinates (top-left origin, 0..1).
    public var faceCenter: NormalizedPoint
    /// Normalized face scale (square root of face bounding box area in camera frame, typically 0.15..0.55).
    public var faceScale: Double
    /// Head yaw angle in radians (positive = turning right).
    public var yaw: Double
    /// Head pitch angle in radians (positive = looking down).
    public var pitch: Double
    /// Head roll angle in radians (head tilt).
    public var roll: Double
    /// Confidence in pupil/iris localization in [0, 1] (0 during glare/occlusion/dropout).
    public var pupilConfidence: Double
    /// Confidence in face and nose landmark detection in [0, 1].
    public var faceConfidence: Double

    public init(
        timestamp: TimeInterval,
        leftPupilOffset: NormalizedPoint,
        rightPupilOffset: NormalizedPoint,
        eyeOpenness: Double,
        leftEyeOpenness: Double? = nil,
        rightEyeOpenness: Double? = nil,
        noseTip: NormalizedPoint,
        faceCenter: NormalizedPoint,
        faceScale: Double,
        yaw: Double,
        pitch: Double,
        roll: Double,
        pupilConfidence: Double,
        faceConfidence: Double
    ) {
        self.timestamp = timestamp
        self.leftPupilOffset = leftPupilOffset
        self.rightPupilOffset = rightPupilOffset
        self.eyeOpenness = eyeOpenness
        self.leftEyeOpenness = leftEyeOpenness ?? eyeOpenness
        self.rightEyeOpenness = rightEyeOpenness ?? eyeOpenness
        self.noseTip = noseTip
        self.faceCenter = faceCenter
        self.faceScale = faceScale
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.pupilConfidence = pupilConfidence
        self.faceConfidence = faceConfidence
    }

    private enum CodingKeys: String, CodingKey {
        case timestamp
        case leftPupilOffset
        case rightPupilOffset
        case eyeOpenness
        case leftEyeOpenness
        case rightEyeOpenness
        case noseTip
        case faceCenter
        case faceScale
        case yaw
        case pitch
        case roll
        case pupilConfidence
        case faceConfidence
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.timestamp = try c.decode(TimeInterval.self, forKey: .timestamp)
        self.leftPupilOffset = try c.decode(NormalizedPoint.self, forKey: .leftPupilOffset)
        self.rightPupilOffset = try c.decode(NormalizedPoint.self, forKey: .rightPupilOffset)
        let openness = try c.decode(Double.self, forKey: .eyeOpenness)
        self.eyeOpenness = openness
        self.leftEyeOpenness = try c.decodeIfPresent(Double.self, forKey: .leftEyeOpenness) ?? openness
        self.rightEyeOpenness = try c.decodeIfPresent(Double.self, forKey: .rightEyeOpenness) ?? openness
        self.noseTip = try c.decode(NormalizedPoint.self, forKey: .noseTip)
        self.faceCenter = try c.decode(NormalizedPoint.self, forKey: .faceCenter)
        self.faceScale = try c.decode(Double.self, forKey: .faceScale)
        self.yaw = try c.decode(Double.self, forKey: .yaw)
        self.pitch = try c.decode(Double.self, forKey: .pitch)
        self.roll = try c.decode(Double.self, forKey: .roll)
        self.pupilConfidence = try c.decode(Double.self, forKey: .pupilConfidence)
        self.faceConfidence = try c.decode(Double.self, forKey: .faceConfidence)
    }

    /// Mean pupil offset across both eyes.
    public var meanPupilOffset: NormalizedPoint {
        NormalizedPoint(
            x: (leftPupilOffset.x + rightPupilOffset.x) * 0.5,
            y: (leftPupilOffset.y + rightPupilOffset.y) * 0.5
        )
    }
}

/// A paired landmark observation and known screen target used for model calibration.
public struct CalibrationSample: Codable, Sendable, Equatable {
    public var features: FaceLandmarkFeatures
    public var target: NormalizedPoint

    public init(features: FaceLandmarkFeatures, target: NormalizedPoint) {
        self.features = features
        self.target = target
    }
}

/// Standard screen calibration target grids in normalized display coordinates.
public enum CalibrationGrid: Sendable {
    /// 5-point calibration grid (4 corners with margin + center).
    public static func fivePoint(margin: Double = 0.12) -> [NormalizedPoint] {
        let lo = margin
        let hi = 1.0 - margin
        return [
            NormalizedPoint(x: 0.5, y: 0.5),
            NormalizedPoint(x: lo, y: lo),
            NormalizedPoint(x: hi, y: lo),
            NormalizedPoint(x: lo, y: hi),
            NormalizedPoint(x: hi, y: hi),
        ]
    }

    /// 9-point 3x3 calibration grid with configurable screen edge margin.
    public static func ninePoint(margin: Double = 0.10) -> [NormalizedPoint] {
        let coords = [margin, 0.5, 1.0 - margin]
        var points: [NormalizedPoint] = []
        points.reserveCapacity(9)
        for y in coords {
            for x in coords {
                points.append(NormalizedPoint(x: x, y: y))
            }
        }
        return points
    }
}
