import Foundation
import GazeContextCore

/// Protocol shared by all temporal gaze smoothing filters.
public protocol GazeTemporalFilter: Sendable {
    var filterName: String { get }
    mutating func filter(_ sample: GazeSample) -> GazeSample
    mutating func reset()
}

// MARK: - Filter 1: ExponentialMovingAverageFilter

/// Baseline exponential moving average (EMA) low-pass filter.
public struct ExponentialMovingAverageFilter: GazeTemporalFilter, Equatable {
    public var filterName: String { "EMA" }
    public var alpha: Double
    public var holdDuringBlink: Bool

    private var state: NormalizedPoint?

    public init(alpha: Double = 0.25, holdDuringBlink: Bool = true) {
        self.alpha = max(0.01, min(1.0, alpha))
        self.holdDuringBlink = holdDuringBlink
    }

    public mutating func reset() {
        state = nil
    }

    public mutating func filter(_ sample: GazeSample) -> GazeSample {
        guard let prev = state else {
            state = sample.point
            return sample
        }
        if holdDuringBlink && sample.isBlinking {
            var out = sample
            out.point = prev
            return out
        }
        let next = NormalizedPoint(
            x: alpha * sample.point.x + (1.0 - alpha) * prev.x,
            y: alpha * sample.point.y + (1.0 - alpha) * prev.y
        ).clamped()
        state = next
        var out = sample
        out.point = next
        return out
    }
}

// MARK: - Filter 2: OneEuroGazeFilter

/// Velocity-adaptive 1€ (One Euro) low-pass filter (Casiez et al., CHI 2012).
/// Provides ultra-smooth suppression of micro-jitter during fixations while raising
/// the cutoff frequency automatically during rapid saccades to minimize lag.
public struct OneEuroGazeFilter: GazeTemporalFilter, Equatable {
    public var filterName: String { "OneEuro" }
    /// Minimum cutoff frequency in Hz (lower = smoother during fixation).
    public var minCutoff: Double
    /// Speed coefficient (higher = lower lag during fast saccades).
    public var beta: Double
    /// Derivative cutoff frequency in Hz.
    public var dCutoff: Double
    public var holdDuringBlink: Bool

    private var lastTimestamp: TimeInterval?
    private var prevX: Double?
    private var prevY: Double?
    private var prevDX: Double = 0.0
    private var prevDY: Double = 0.0

    public init(
        minCutoff: Double = 1.0,
        beta: Double = 2.5,
        dCutoff: Double = 1.0,
        holdDuringBlink: Bool = true
    ) {
        self.minCutoff = max(0.05, minCutoff)
        self.beta = max(0.0, beta)
        self.dCutoff = max(0.05, dCutoff)
        self.holdDuringBlink = holdDuringBlink
    }

    public mutating func reset() {
        lastTimestamp = nil
        prevX = nil
        prevY = nil
        prevDX = 0.0
        prevDY = 0.0
    }

    private static func smoothingFactor(dt: Double, cutoff: Double) -> Double {
        let tau = 1.0 / (2.0 * Double.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)
    }

    public mutating func filter(_ sample: GazeSample) -> GazeSample {
        guard let lastTs = lastTimestamp, let px = prevX, let py = prevY else {
            lastTimestamp = sample.timestamp
            prevX = sample.point.x
            prevY = sample.point.y
            prevDX = 0.0
            prevDY = 0.0
            return sample
        }

        if holdDuringBlink && sample.isBlinking {
            lastTimestamp = sample.timestamp
            var out = sample
            out.point = NormalizedPoint(x: px, y: py)
            return out
        }

        let dt = max(sample.timestamp - lastTs, 1e-4)
        lastTimestamp = sample.timestamp

        let rawDX = (sample.point.x - px) / dt
        let rawDY = (sample.point.y - py) / dt

        let alphaD = Self.smoothingFactor(dt: dt, cutoff: dCutoff)
        let dx = alphaD * rawDX + (1.0 - alphaD) * prevDX
        let dy = alphaD * rawDY + (1.0 - alphaD) * prevDY
        prevDX = dx
        prevDY = dy

        // Use isotropic 2D speed so diagonal saccades respond symmetrically.
        let speed = hypot(dx, dy)
        let cutoff = minCutoff + beta * speed
        let alpha = Self.smoothingFactor(dt: dt, cutoff: cutoff)

        let nextX = alpha * sample.point.x + (1.0 - alpha) * px
        let nextY = alpha * sample.point.y + (1.0 - alpha) * py
        prevX = nextX
        prevY = nextY

        var out = sample
        out.point = NormalizedPoint(x: nextX, y: nextY).clamped()
        return out
    }
}

// MARK: - Filter 3: KalmanGazeFilter

/// 2D constant-velocity Kalman filter tracking `[x, vx]` and `[y, vy]` independently.
public struct KalmanGazeFilter: GazeTemporalFilter, Equatable {
    public var filterName: String { "Kalman" }
    /// Process noise spectral density (higher = faster response to saccade acceleration).
    public var processNoise: Double
    /// Measurement noise variance in normalized screen units^2.
    public var measurementNoise: Double
    public var holdDuringBlink: Bool

    private struct AxisState: Equatable {
        var pos: Double
        var vel: Double
        var p00: Double
        var p01: Double
        var p10: Double
        var p11: Double

        mutating func predict(dt: Double, q: Double) {
            pos += vel * dt

            let dt2 = dt * dt
            let dt3 = dt2 * dt
            let dt4 = dt2 * dt2

            let np00 = p00 + dt * (p10 + p01) + dt2 * p11 + 0.25 * dt4 * q
            let np01 = p01 + dt * p11 + 0.5 * dt3 * q
            let np10 = p10 + dt * p11 + 0.5 * dt3 * q
            let np11 = p11 + dt2 * q

            p00 = np00
            p01 = np01
            p10 = np10
            p11 = np11
        }

        mutating func update(measurement z: Double, r: Double) {
            let y = z - pos
            let s = p00 + r
            guard s > 1e-12 else { return }
            let k0 = p00 / s
            let k1 = p10 / s

            pos += k0 * y
            vel += k1 * y

            let np00 = (1.0 - k0) * p00
            let np01 = (1.0 - k0) * p01
            let np10 = p10 - k1 * p00
            let np11 = p11 - k1 * p01

            p00 = np00
            p01 = np01
            p10 = np10
            p11 = np11
        }
    }

    private var lastTimestamp: TimeInterval?
    private var axisX: AxisState?
    private var axisY: AxisState?

    public init(
        processNoise: Double = 35.0,
        measurementNoise: Double = 0.0012,
        holdDuringBlink: Bool = true
    ) {
        self.processNoise = max(1e-6, processNoise)
        self.measurementNoise = max(1e-8, measurementNoise)
        self.holdDuringBlink = holdDuringBlink
    }

    public mutating func reset() {
        lastTimestamp = nil
        axisX = nil
        axisY = nil
    }

    public mutating func filter(_ sample: GazeSample) -> GazeSample {
        guard let lastTs = lastTimestamp, var xState = axisX, var yState = axisY else {
            lastTimestamp = sample.timestamp
            axisX = AxisState(pos: sample.point.x, vel: 0.0, p00: measurementNoise, p01: 0.0, p10: 0.0, p11: 1.0)
            axisY = AxisState(pos: sample.point.y, vel: 0.0, p00: measurementNoise, p01: 0.0, p10: 0.0, p11: 1.0)
            return sample
        }

        let dt = max(sample.timestamp - lastTs, 1e-4)
        lastTimestamp = sample.timestamp

        if holdDuringBlink && sample.isBlinking {
            // Dampen velocity and hold position during blink occlusion.
            xState.vel *= 0.5
            yState.vel *= 0.5
            axisX = xState
            axisY = yState
            var out = sample
            out.point = NormalizedPoint(x: xState.pos, y: yState.pos).clamped()
            return out
        }

        // Adapt measurement noise slightly when confidence drops.
        let confidenceScale = max(0.25, sample.confidence)
        let adaptiveR = measurementNoise / (confidenceScale * confidenceScale)

        xState.predict(dt: dt, q: processNoise)
        yState.predict(dt: dt, q: processNoise)

        xState.update(measurement: sample.point.x, r: adaptiveR)
        yState.update(measurement: sample.point.y, r: adaptiveR)

        axisX = xState
        axisY = yState

        var out = sample
        out.point = NormalizedPoint(x: xState.pos, y: yState.pos).clamped()
        return out
    }
}
