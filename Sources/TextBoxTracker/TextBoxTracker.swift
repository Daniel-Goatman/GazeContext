import Foundation
import GazeContextCore

/// Factory providing recommended default detector and dwell stabilizer instances
/// based on empirical Vision OCR and gaze-replay benchmarks.
public enum TextBoxTrackerDefaults {
    /// Recommended default detector: Gaze-centered ROI Vision OCR (`.accurate`, 45%x45%)
    /// wrapped with Accessibility hybrid lookup for lowest latency and highest code recall.
    public static func makeDefaultDetector() -> HybridTextDetector {
        HybridTextDetector(
            accessibilityProvider: AccessibilityTextProvider(),
            visionFallback: GazeROIVisionTextDetector(
                roiWidthFraction: 0.45,
                roiHeightFraction: 0.45,
                mode: .accurate,
                usesLanguageCorrection: false
            )
        )
    }

    /// Recommended default dwell stabilizer: Velocity-gated exponential decay with hysteresis
    /// and fixation confirmation (0 false switches on brief glances, fast true-switch latency).
    public static func makeDefaultStabilizer() -> VelocityGatedDwellStabilizer {
        VelocityGatedDwellStabilizer()
    }
}
