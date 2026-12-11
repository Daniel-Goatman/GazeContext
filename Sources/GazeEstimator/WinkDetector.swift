import Foundation
import GazeContextCore

/// Which eye performed an intentional wink.
public enum WinkEye: String, Codable, Sendable, Equatable {
    case left
    case right
}

/// Configuration for `WinkDetector`'s adaptive-baseline hold state machine.
public struct WinkDetectorConfig: Sendable, Equatable {
    /// Relative openness below which an eye is considered closed (fraction of its adaptive open baseline).
    public var closedRelativeThreshold: Double
    /// Relative openness above which the non-winking eye is considered open.
    public var openRelativeThreshold: Double
    /// Minimum difference `(openRel - closedRel)` required to distinguish a wink from squinting.
    public var minAsymmetry: Double
    /// If *both* eyes fall below this relative openness, treat as a bilateral blink and abort/suppress.
    public var bilateralBlinkRelativeThreshold: Double
    /// Short refractory window after a bilateral blink to reject asynchronous blink reopening.
    public var blinkRefractoryDuration: TimeInterval
    /// Sustained single-eye closure duration required before triggering (hold-to-trigger).
    public var holdDuration: TimeInterval
    /// Minimum cooldown after a triggered wink before another wink can fire.
    public var cooldownDuration: TimeInterval
    /// Reject frames with extreme head yaw where the far-side eye landmarks foreshorten.
    public var maxAbsYaw: Double
    /// Minimum face detection confidence to process a frame.
    public var minFaceConfidence: Double
    /// Number of consecutive noisy/dropped frames tolerated inside a candidate wink before aborting.
    public var maxMissedFrames: Int
    /// Time constant (seconds) for the adaptive open-eye baseline EMA.
    public var baselineTau: TimeInterval

    public init(
        closedRelativeThreshold: Double = 0.42,
        openRelativeThreshold: Double = 0.62,
        minAsymmetry: Double = 0.28,
        bilateralBlinkRelativeThreshold: Double = 0.48,
        blinkRefractoryDuration: TimeInterval = 0.14,
        holdDuration: TimeInterval = 0.20,
        cooldownDuration: TimeInterval = 1.50,
        maxAbsYaw: Double = 0.35,
        minFaceConfidence: Double = 0.50,
        maxMissedFrames: Int = 1,
        baselineTau: TimeInterval = 4.0
    ) {
        self.closedRelativeThreshold = closedRelativeThreshold
        self.openRelativeThreshold = openRelativeThreshold
        self.minAsymmetry = minAsymmetry
        self.bilateralBlinkRelativeThreshold = bilateralBlinkRelativeThreshold
        self.blinkRefractoryDuration = blinkRefractoryDuration
        self.holdDuration = holdDuration
        self.cooldownDuration = cooldownDuration
        self.maxAbsYaw = maxAbsYaw
        self.minFaceConfidence = minFaceConfidence
        self.maxMissedFrames = max(0, maxMissedFrames)
        self.baselineTau = max(0.5, baselineTau)
    }
}

/// Emitted when an intentional single-eye wink completes its sustained hold.
public struct WinkEvent: Sendable, Equatable {
    public let eye: WinkEye
    /// Timestamp of the first frame where the wink asymmetry began (used for pre-wink gaze lookback).
    public let onsetTime: TimeInterval
    /// Timestamp when the wink hold threshold was satisfied.
    public let triggeredAt: TimeInterval
    public let holdDuration: TimeInterval
    public let leftRelativeOpenness: Double
    public let rightRelativeOpenness: Double

    public init(
        eye: WinkEye,
        onsetTime: TimeInterval,
        triggeredAt: TimeInterval,
        holdDuration: TimeInterval,
        leftRelativeOpenness: Double,
        rightRelativeOpenness: Double
    ) {
        self.eye = eye
        self.onsetTime = onsetTime
        self.triggeredAt = triggeredAt
        self.holdDuration = holdDuration
        self.leftRelativeOpenness = leftRelativeOpenness
        self.rightRelativeOpenness = rightRelativeOpenness
    }
}

/// Diagnostic snapshot of the detector's latest frame evaluation (helpful for live tuning logs).
public struct WinkDiagnostics: Sendable, Equatable {
    public let rawLeft: Double
    public let rawRight: Double
    public let baselineLeft: Double
    public let baselineRight: Double
    public let relativeLeft: Double
    public let relativeRight: Double
    public let phaseName: String
}

/// Deterministic, adaptive-baseline state machine that detects intentional single-eye winks
/// (left or right, hold-to-trigger) while rejecting bilateral blinks, squinting, and head turns.
public struct WinkDetector: Sendable {
    public enum Phase: Sendable, Equatable {
        case idle
        case candidate(eye: WinkEye, onsetTime: TimeInterval, missedFrames: Int)
        case awaitingReopen(eye: WinkEye, cooldownUntil: TimeInterval)
        case cooldown(until: TimeInterval)

        public var label: String {
            switch self {
            case .idle: return "idle"
            case .candidate(let eye, _, _): return "candidate(\(eye.rawValue))"
            case .awaitingReopen(let eye, _): return "awaitingReopen(\(eye.rawValue))"
            case .cooldown: return "cooldown"
            }
        }
    }

    public var config: WinkDetectorConfig
    public private(set) var phase: Phase = .idle
    public private(set) var baselineLeft: Double = 0.80
    public private(set) var baselineRight: Double = 0.80
    public private(set) var hasInitializedBaseline: Bool = false
    public private(set) var latestDiagnostics: WinkDiagnostics?

    private var lastTimestamp: TimeInterval?
    private var blinkSuppressUntil: TimeInterval = -.infinity

    public init(config: WinkDetectorConfig = WinkDetectorConfig()) {
        self.config = config
    }

    public mutating func reset() {
        phase = .idle
        baselineLeft = 0.80
        baselineRight = 0.80
        hasInitializedBaseline = false
        latestDiagnostics = nil
        lastTimestamp = nil
        blinkSuppressUntil = -.infinity
    }

    /// Processes a single `FaceLandmarkFeatures` frame and returns a `WinkEvent` when a
    /// sustained intentional single-eye wink triggers.
    @discardableResult
    public mutating func update(with features: FaceLandmarkFeatures) -> WinkEvent? {
        let now = features.timestamp
        let dt: TimeInterval
        if let prev = lastTimestamp, now > prev {
            dt = min(now - prev, 0.25)
        } else {
            dt = 1.0 / 30.0
        }
        lastTimestamp = now

        let rawL = max(0.0, min(1.0, features.leftEyeOpenness))
        let rawR = max(0.0, min(1.0, features.rightEyeOpenness))

        // Seed baseline on first clearly open, front-facing frame.
        if !hasInitializedBaseline
            && features.faceConfidence >= config.minFaceConfidence
            && abs(features.yaw) <= config.maxAbsYaw
            && rawL > 0.35 && rawR > 0.35
            && abs(rawL - rawR) < 0.30
        {
            baselineLeft = rawL
            baselineRight = rawR
            hasInitializedBaseline = true
        }

        let relL = rawL / max(baselineLeft, 0.25)
        let relR = rawR / max(baselineRight, 0.25)

        defer {
            latestDiagnostics = WinkDiagnostics(
                rawLeft: rawL,
                rawRight: rawR,
                baselineLeft: baselineLeft,
                baselineRight: baselineRight,
                relativeLeft: relL,
                relativeRight: relR,
                phaseName: phase.label
            )
        }

        // Guard: low confidence or strong head turn (far-side eye foreshortens).
        if features.faceConfidence < config.minFaceConfidence || abs(features.yaw) > config.maxAbsYaw {
            if case .candidate = phase {
                phase = .idle
            }
            return nil
        }

        // Guard: bilateral blink (both eyes closed or nearly closed).
        let isBilateralBlink = relL < config.bilateralBlinkRelativeThreshold
            && relR < config.bilateralBlinkRelativeThreshold
        if isBilateralBlink {
            blinkSuppressUntil = max(blinkSuppressUntil, now + config.blinkRefractoryDuration)
            if case .candidate = phase {
                phase = .idle
            }
            return nil
        }

        // Update adaptive per-eye open baseline only when both eyes are comfortably open & symmetric.
        let bothOpenAndSymmetric = relL >= 0.72 && relR >= 0.72 && abs(relL - relR) < 0.22
        if bothOpenAndSymmetric && now >= blinkSuppressUntil {
            let alpha = 1.0 - exp(-dt / config.baselineTau)
            baselineLeft = max(0.30, min(1.0, baselineLeft + alpha * (rawL - baselineLeft)))
            baselineRight = max(0.30, min(1.0, baselineRight + alpha * (rawR - baselineRight)))
        }

        let detectedWinkEye = classifySingleEyeWink(relL: relL, relR: relR)

        switch phase {
        case .awaitingReopen(let eye, let cooldownUntil):
            let closedEyeReopened = (eye == .left ? relL : relR) >= config.openRelativeThreshold
            if closedEyeReopened {
                if now >= cooldownUntil {
                    phase = .idle
                } else {
                    phase = .cooldown(until: cooldownUntil)
                }
            }
            return nil

        case .cooldown(let until):
            if now >= until {
                phase = .idle
            } else {
                return nil
            }
            // Fall through to evaluate current frame once cooldown has expired.
            return evaluateIdleOrCandidate(detectedEye: detectedWinkEye, now: now, relL: relL, relR: relR)

        case .idle, .candidate:
            return evaluateIdleOrCandidate(detectedEye: detectedWinkEye, now: now, relL: relL, relR: relR)
        }
    }

    private mutating func evaluateIdleOrCandidate(
        detectedEye: WinkEye?,
        now: TimeInterval,
        relL: Double,
        relR: Double
    ) -> WinkEvent? {
        if now < blinkSuppressUntil {
            phase = .idle
            return nil
        }

        switch phase {
        case .idle:
            if let eye = detectedEye {
                phase = .candidate(eye: eye, onsetTime: now, missedFrames: 0)
            }
            return nil

        case .candidate(let eye, let onsetTime, let missedFrames):
            if detectedEye == eye {
                let held = now - onsetTime
                if held >= config.holdDuration {
                    phase = .awaitingReopen(eye: eye, cooldownUntil: now + config.cooldownDuration)
                    return WinkEvent(
                        eye: eye,
                        onsetTime: onsetTime,
                        triggeredAt: now,
                        holdDuration: held,
                        leftRelativeOpenness: relL,
                        rightRelativeOpenness: relR
                    )
                } else {
                    phase = .candidate(eye: eye, onsetTime: onsetTime, missedFrames: 0)
                }
                return nil
            } else if let otherEye = detectedEye, otherEye != eye {
                // Switched eyes directly -> reset to new eye candidate.
                phase = .candidate(eye: otherEye, onsetTime: now, missedFrames: 0)
                return nil
            } else {
                // Brief single-frame landmark glitch tolerance.
                if missedFrames < config.maxMissedFrames {
                    phase = .candidate(eye: eye, onsetTime: onsetTime, missedFrames: missedFrames + 1)
                } else {
                    phase = .idle
                }
                return nil
            }

        case .awaitingReopen, .cooldown:
            return nil
        }
    }

    private func classifySingleEyeWink(relL: Double, relR: Double) -> WinkEye? {
        let leftWink = relL < config.closedRelativeThreshold
            && relR > config.openRelativeThreshold
            && (relR - relL) >= config.minAsymmetry
        let rightWink = relR < config.closedRelativeThreshold
            && relL > config.openRelativeThreshold
            && (relL - relR) >= config.minAsymmetry

        if leftWink && !rightWink {
            return .left
        } else if rightWink && !leftWink {
            return .right
        }
        return nil
    }
}
