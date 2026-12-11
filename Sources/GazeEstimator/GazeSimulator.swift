import Foundation
import GazeContextCore

/// Deterministic PRNG (SplitMix64) so synthetic benchmarks and tests are 100% reproducible.
public struct SeededGenerator: Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    public mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    /// Uniform random double in (0, 1).
    public mutating func nextUniform() -> Double {
        let bits = nextUInt64() >> 11
        return (Double(bits) + 0.5) / Double(1 << 53)
    }

    /// Standard normal random variate N(0, 1) via Box-Muller transform.
    public mutating func nextGaussian() -> Double {
        let u1 = max(nextUniform(), 1e-12)
        let u2 = nextUniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
    }
}

/// Phase tag for each simulated frame in the benchmark scenario.
public enum SimulationPhase: String, Codable, Sendable, Equatable {
    case fixation
    case saccade
    case blink
    case pupilDropout
}

/// A single simulated 30 Hz frame with synthetic landmarks and ground-truth screen gaze.
public struct SimulatedGazeFrame: Codable, Sendable, Equatable {
    public var features: FaceLandmarkFeatures
    public var groundTruth: NormalizedPoint
    public var phase: SimulationPhase
    /// Index of the current fixation segment (increments at each major quadrant saccade).
    public var segmentIndex: Int

    public init(
        features: FaceLandmarkFeatures,
        groundTruth: NormalizedPoint,
        phase: SimulationPhase,
        segmentIndex: Int
    ) {
        self.features = features
        self.groundTruth = groundTruth
        self.phase = phase
        self.segmentIndex = segmentIndex
    }
}

/// Generates realistic synthetic 30 Hz `FaceLandmarkFeatures` and ground-truth gaze targets
/// modeling coupled head-eye coordination, posture drift, sensor noise, blinks, and glasses glare.
public struct GazeSimulator: Sendable {
    public var seed: UInt64
    public var pupilNoiseStd: Double
    public var noseNoiseStd: Double
    public var poseNoiseStd: Double

    public init(
        seed: UInt64 = 42,
        pupilNoiseStd: Double = 0.0085,
        noseNoiseStd: Double = 0.0022,
        poseNoiseStd: Double = 0.0055
    ) {
        self.seed = seed
        self.pupilNoiseStd = pupilNoiseStd
        self.noseNoiseStd = noseNoiseStd
        self.poseNoiseStd = poseNoiseStd
    }

    /// Generates a 5-point or 9-point calibration sequence with subtle head variation and sensor noise.
    public func generateCalibrationSequence(
        targets: [NormalizedPoint] = CalibrationGrid.ninePoint(),
        samplesPerPoint: Int = 12,
        fps: Double = 30.0
    ) -> [CalibrationSample] {
        var rng = SeededGenerator(seed: seed ^ 0xA5A5_1234)
        let dt = 1.0 / fps
        var samples: [CalibrationSample] = []
        samples.reserveCapacity(targets.count * samplesPerPoint)

        var frameIdx = 0
        for (targetIdx, target) in targets.enumerated() {
            // Space calibration points by ~2.5s of posture phase so calibration covers
            // natural head-posture variation instead of aliasing a single posture with all targets.
            let baseTime = Double(targetIdx) * 2.5
            for sampleIdx in 0..<samplesPerPoint {
                let t = baseTime + Double(sampleIdx) * dt
                let features = synthesizeFeatures(
                    for: target,
                    timestamp: t,
                    isBlinking: false,
                    isPupilDropout: false,
                    rng: &rng
                )
                samples.append(CalibrationSample(features: features, target: target))
                frameIdx += 1
            }
        }
        return samples
    }

    /// Generates a comprehensive 30 Hz benchmark scenario covering:
    /// - Reading fixations across 4 screen quadrants + center with micro-saccades
    /// - 5 rapid step saccades between quadrants (for 90% settling latency measurement)
    /// - 3 periodic blinks (150 ms each)
    /// - 2 glasses-glare pupil dropouts (2.0 s each, where `pupilConfidence = 0`)
    /// - Subtle continuous head drift and realistic webcam sensor noise
    public func generateBenchmarkScenario(fps: Double = 30.0) -> [SimulatedGazeFrame] {
        var rng = SeededGenerator(seed: seed ^ 0x5EED_CAFE)
        let dt = 1.0 / fps

        struct SegmentSpec {
            let center: NormalizedPoint
            let durationSec: Double
            let blinkStartSec: Double?
            let dropoutStartSec: Double?
            let dropoutDurationSec: Double
            let readingMicroSaccades: Bool
        }

        let segments: [SegmentSpec] = [
            // Q1: Top-Left reading fixation + 150ms blink
            SegmentSpec(center: NormalizedPoint(x: 0.22, y: 0.24), durationSec: 3.5, blinkStartSec: 1.8, dropoutStartSec: nil, dropoutDurationSec: 0.0, readingMicroSaccades: true),
            // Q2: Top-Right reading fixation + 150ms blink
            SegmentSpec(center: NormalizedPoint(x: 0.78, y: 0.26), durationSec: 3.5, blinkStartSec: 1.9, dropoutStartSec: nil, dropoutDurationSec: 0.0, readingMicroSaccades: true),
            // Q3: Bottom-Right fixation + 2.0s glasses-glare pupil dropout
            SegmentSpec(center: NormalizedPoint(x: 0.76, y: 0.76), durationSec: 4.5, blinkStartSec: nil, dropoutStartSec: 1.5, dropoutDurationSec: 2.0, readingMicroSaccades: true),
            // Q4: Bottom-Left reading fixation + 150ms blink
            SegmentSpec(center: NormalizedPoint(x: 0.24, y: 0.74), durationSec: 3.5, blinkStartSec: 1.7, dropoutStartSec: nil, dropoutDurationSec: 0.0, readingMicroSaccades: true),
            // Center fixation + 2.0s glasses-glare pupil dropout
            SegmentSpec(center: NormalizedPoint(x: 0.50, y: 0.50), durationSec: 4.2, blinkStartSec: nil, dropoutStartSec: 1.3, dropoutDurationSec: 2.0, readingMicroSaccades: false),
            // Final jump back to Top-Right
            SegmentSpec(center: NormalizedPoint(x: 0.80, y: 0.22), durationSec: 2.8, blinkStartSec: nil, dropoutStartSec: nil, dropoutDurationSec: 0.0, readingMicroSaccades: false),
        ]

        let blinkDuration = 0.15 // 150 ms
        let saccadeWindow = 0.25 // first 250 ms after a step jump tagged as .saccade

        var frames: [SimulatedGazeFrame] = []
        var globalTime: TimeInterval = 0.0

        for (segIdx, seg) in segments.enumerated() {
            let frameCount = Int(round(seg.durationSec * fps))
            for localIdx in 0..<frameCount {
                let localTime = Double(localIdx) * dt

                // Subtle reading micro-saccades during steady fixation (disabled right after step jump
                // so saccade settling latency is measured against a clean step target).
                var target = seg.center
                if seg.readingMicroSaccades && localTime > 0.6 {
                    let driftX = 0.012 * sin(2.0 * Double.pi * 0.45 * localTime)
                    let driftY = 0.004 * cos(2.0 * Double.pi * 0.30 * localTime)
                    target = NormalizedPoint(x: target.x + driftX, y: target.y + driftY).clamped()
                }

                let isBlinking: Bool
                if let blinkStart = seg.blinkStartSec {
                    isBlinking = localTime >= blinkStart && localTime < (blinkStart + blinkDuration)
                } else {
                    isBlinking = false
                }

                let isDropout: Bool
                if let dropStart = seg.dropoutStartSec {
                    isDropout = localTime >= dropStart && localTime < (dropStart + seg.dropoutDurationSec)
                } else {
                    isDropout = false
                }

                let phase: SimulationPhase
                if isBlinking {
                    phase = .blink
                } else if isDropout {
                    phase = .pupilDropout
                } else if segIdx > 0 && localTime < saccadeWindow {
                    phase = .saccade
                } else {
                    phase = .fixation
                }

                let features = synthesizeFeatures(
                    for: target,
                    timestamp: globalTime,
                    isBlinking: isBlinking,
                    isPupilDropout: isDropout,
                    rng: &rng
                )
                frames.append(
                    SimulatedGazeFrame(
                        features: features,
                        groundTruth: target,
                        phase: phase,
                        segmentIndex: segIdx
                    )
                )
                globalTime += dt
            }
        }

        return frames
    }

    /// Forward generative model mapping a ground-truth screen point `(gx, gy)` to realistic
    /// facial + ocular landmarks with coupled head-eye motion, posture drift, and sensor noise.
    public func synthesizeFeatures(
        for target: NormalizedPoint,
        timestamp t: TimeInterval,
        isBlinking: Bool,
        isPupilDropout: Bool,
        rng: inout SeededGenerator
    ) -> FaceLandmarkFeatures {
        let dx = target.x - 0.5
        let dy = target.y - 0.5

        // Natural slow head posture drift independent of gaze target.
        // Using a combination of slow drift and per-frame micro-sway so calibration doesn't
        // spuriously correlate posture with target order.
        let postureYaw = 0.042 * sin(0.37 * t + 0.4) + 0.024 * cos(0.89 * t + 1.3)
        let posturePitch = 0.032 * cos(0.31 * t + 1.1) + 0.018 * sin(0.77 * t + 0.6)
        let postureRoll = 0.025 * sin(0.23 * t + 0.2)
        let postureFaceX = 0.018 * sin(0.29 * t + 0.8)
        let postureFaceY = 0.014 * cos(0.33 * t + 0.5)
        let faceScale = 0.32 + 0.008 * sin(0.21 * t)

        // Head turns partially toward the gaze target (~50% horizontal, ~45% vertical)
        let trueYaw = 0.30 * dx + postureYaw
        let truePitch = 0.22 * dy + posturePitch
        let trueRoll = postureRoll

        // Face center shifts slightly with posture and head turn
        let trueFaceX = 0.50 + postureFaceX + 0.03 * trueYaw
        let trueFaceY = 0.48 + postureFaceY + 0.025 * truePitch

        // Nose tip moves relative to face center as head yaws/pitches
        let trueNoseX = trueFaceX + 0.14 * faceScale * sin(trueYaw) + 0.008 * dx * dy
        let trueNoseY = trueFaceY + 0.16 * faceScale * sin(truePitch) + 0.015 * faceScale

        // Remaining gaze angle is covered by eye-in-head rotation (compensating for head pose!)
        let eyeAngleX = 0.68 * dx - 0.85 * trueYaw + 0.035 * dx * dy
        let eyeAngleY = 0.56 * dy - 0.80 * truePitch + 0.025 * dx * dx

        // Slight roll coupling into eye box coordinates
        let cosR = cos(trueRoll)
        let sinR = sin(trueRoll)
        let rotEyeX = eyeAngleX * cosR - eyeAngleY * sinR
        let rotEyeY = eyeAngleX * sinR + eyeAngleY * cosR

        let basePupilX = 0.50 + 0.55 * rotEyeX
        let basePupilY = 0.50 + 0.55 * rotEyeY

        let leftPupil: NormalizedPoint
        let rightPupil: NormalizedPoint
        let eyeOpenness: Double
        let pupilConfidence: Double

        if isBlinking {
            // Eyelid occlusion + downward Bell's phenomenon spike
            eyeOpenness = max(0.02, 0.06 + 0.02 * rng.nextGaussian())
            pupilConfidence = 0.0
            leftPupil = NormalizedPoint(
                x: basePupilX + 0.08 * rng.nextGaussian(),
                y: basePupilY + 0.28 + 0.07 * rng.nextGaussian()
            ).clamped()
            rightPupil = NormalizedPoint(
                x: basePupilX + 0.08 * rng.nextGaussian(),
                y: basePupilY + 0.28 + 0.07 * rng.nextGaussian()
            ).clamped()
        } else if isPupilDropout {
            // Glasses glare: eyes are open, but specular reflection corrupts pupil tracking
            eyeOpenness = max(0.55, min(1.0, 0.84 + 0.04 * rng.nextGaussian()))
            pupilConfidence = 0.0
            leftPupil = NormalizedPoint(
                x: 0.22 + 0.09 * rng.nextGaussian(),
                y: 0.24 + 0.09 * rng.nextGaussian()
            ).clamped()
            rightPupil = NormalizedPoint(
                x: 0.26 + 0.09 * rng.nextGaussian(),
                y: 0.26 + 0.09 * rng.nextGaussian()
            ).clamped()
        } else {
            eyeOpenness = max(0.55, min(1.0, 0.86 + 0.03 * rng.nextGaussian()))
            pupilConfidence = max(0.75, min(1.0, 0.93 + 0.03 * rng.nextGaussian()))
            leftPupil = NormalizedPoint(
                x: basePupilX + pupilNoiseStd * rng.nextGaussian(),
                y: basePupilY + pupilNoiseStd * rng.nextGaussian()
            ).clamped()
            rightPupil = NormalizedPoint(
                x: basePupilX + 0.004 + pupilNoiseStd * rng.nextGaussian(),
                y: basePupilY + pupilNoiseStd * rng.nextGaussian()
            ).clamped()
        }

        let noisyNose = NormalizedPoint(
            x: trueNoseX + noseNoiseStd * rng.nextGaussian(),
            y: trueNoseY + noseNoiseStd * rng.nextGaussian()
        ).clamped()
        let noisyFace = NormalizedPoint(
            x: trueFaceX + noseNoiseStd * rng.nextGaussian(),
            y: trueFaceY + noseNoiseStd * rng.nextGaussian()
        ).clamped()

        return FaceLandmarkFeatures(
            timestamp: t,
            leftPupilOffset: leftPupil,
            rightPupilOffset: rightPupil,
            eyeOpenness: eyeOpenness,
            noseTip: noisyNose,
            faceCenter: noisyFace,
            faceScale: max(0.15, faceScale + 0.002 * rng.nextGaussian()),
            yaw: trueYaw + poseNoiseStd * rng.nextGaussian(),
            pitch: truePitch + poseNoiseStd * rng.nextGaussian(),
            roll: trueRoll + poseNoiseStd * rng.nextGaussian(),
            pupilConfidence: pupilConfidence,
            faceConfidence: max(0.82, min(1.0, 0.96 + 0.02 * rng.nextGaussian()))
        )
    }
}
