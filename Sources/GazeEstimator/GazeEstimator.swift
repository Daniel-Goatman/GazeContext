import Foundation
import GazeContextCore

/// High-level gaze estimation pipeline combining a `GazeEstimationModel` with a `GazeTemporalFilter`.
public struct GazePipeline<Model: GazeEstimationModel, Filter: GazeTemporalFilter>: Sendable {
    public var model: Model
    public var filter: Filter

    public init(model: Model, filter: Filter) {
        self.model = model
        self.filter = filter
    }

    public var isCalibrated: Bool {
        model.isCalibrated
    }

    public mutating func calibrate(with samples: [CalibrationSample]) throws {
        try model.fit(samples: samples)
        filter.reset()
    }

    public mutating func reset() {
        model.resetState()
        filter.reset()
    }

    public mutating func process(_ features: FaceLandmarkFeatures) throws -> GazeSample {
        let rawSample = try model.predict(from: features)
        return filter.filter(rawSample)
    }
}

/// Convenience factory for the recommended default gaze pipeline (`HybridBlendedGazeModel` + `OneEuroGazeFilter`).
public enum DefaultGazePipeline: Sendable {
    public static func makeRecommended() -> GazePipeline<HybridBlendedGazeModel, OneEuroGazeFilter> {
        GazePipeline(
            model: HybridBlendedGazeModel(),
            filter: OneEuroGazeFilter()
        )
    }
}
