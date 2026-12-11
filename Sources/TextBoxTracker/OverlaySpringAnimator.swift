import Foundation
import GazeContextCore

/// Pure-Swift critically-damped / spring animator for smooth overlay position, size,
/// and opacity transitions. Headlessly unit-testable without requiring a display server.
public struct OverlaySpringAnimator: Sendable, Equatable {
    public struct Config: Sendable, Equatable {
        /// Spring stiffness for position & size interpolation.
        public var positionStiffness: Double
        /// Damping coefficient for position & size (2 * sqrt(stiffness) is critically damped).
        public var positionDamping: Double
        /// Spring stiffness for fade-in/out opacity transitions.
        public var opacityStiffness: Double
        /// Damping coefficient for opacity transitions.
        public var opacityDamping: Double
        /// Maximum sub-step duration to preserve numerical stability.
        public var maxSubStep: TimeInterval

        public init(
            positionStiffness: Double = 180.0,
            positionDamping: Double = 26.8,
            opacityStiffness: Double = 140.0,
            opacityDamping: Double = 23.6,
            maxSubStep: TimeInterval = 1.0 / 120.0
        ) {
            self.positionStiffness = positionStiffness
            self.positionDamping = positionDamping
            self.opacityStiffness = opacityStiffness
            self.opacityDamping = opacityDamping
            self.maxSubStep = maxSubStep
        }
    }

    public let config: Config
    public private(set) var currentRect: NormalizedRect
    public private(set) var targetRect: NormalizedRect?
    public private(set) var currentOpacity: Double
    public private(set) var targetOpacity: Double

    private var vx: Double = 0.0
    private var vy: Double = 0.0
    private var vw: Double = 0.0
    private var vh: Double = 0.0
    private var vOpacity: Double = 0.0

    public init(
        config: Config = Config(),
        initialRect: NormalizedRect = NormalizedRect(x: 0.5, y: 0.5, width: 0.0, height: 0.0),
        initialOpacity: Double = 0.0
    ) {
        self.config = config
        self.currentRect = initialRect
        self.targetRect = nil
        self.currentOpacity = min(max(initialOpacity, 0.0), 1.0)
        self.targetOpacity = min(max(initialOpacity, 0.0), 1.0)
    }

    /// Updates the desired target rectangle. Passing `nil` fades the overlay out smoothly.
    public mutating func setTarget(rect: NormalizedRect?) {
        if let newRect = rect {
            // If currently invisible, snap rect directly so brackets fade in cleanly in place
            // instead of flying across the screen from an old/zero rect.
            if currentOpacity < 0.02 {
                currentRect = newRect
                vx = 0.0
                vy = 0.0
                vw = 0.0
                vh = 0.0
            }
            targetRect = newRect
            targetOpacity = 1.0
        } else {
            targetRect = nil
            targetOpacity = 0.0
        }
    }

    /// Advances the spring simulation by `dt` seconds (automatically sub-stepping for stability).
    public mutating func step(dt: TimeInterval) {
        guard dt > 0 else { return }
        let clampedDT = min(dt, 0.25)
        let steps = max(1, Int(ceil(clampedDT / max(config.maxSubStep, 1e-4))))
        let subDT = clampedDT / Double(steps)

        for _ in 0..<steps {
            integrate(dt: subDT)
        }
    }

    /// Returns true when rect and opacity have converged within epsilon of their targets.
    public var isSettled: Bool {
        let opacitySettled = abs(currentOpacity - targetOpacity) < 1e-3 && abs(vOpacity) < 1e-2
        guard let target = targetRect else {
            return opacitySettled
        }
        let rectDiff = abs(currentRect.x - target.x)
            + abs(currentRect.y - target.y)
            + abs(currentRect.width - target.width)
            + abs(currentRect.height - target.height)
        let velMag = abs(vx) + abs(vy) + abs(vw) + abs(vh)
        return opacitySettled && rectDiff < 1e-3 && velMag < 1e-2
    }

    private mutating func integrate(dt: TimeInterval) {
        // Opacity spring
        let opForce = (targetOpacity - currentOpacity) * config.opacityStiffness - vOpacity * config.opacityDamping
        vOpacity += opForce * dt
        currentOpacity = min(max(currentOpacity + vOpacity * dt, 0.0), 1.0)

        guard let target = targetRect else { return }

        let fx = (target.x - currentRect.x) * config.positionStiffness - vx * config.positionDamping
        let fy = (target.y - currentRect.y) * config.positionStiffness - vy * config.positionDamping
        let fw = (target.width - currentRect.width) * config.positionStiffness - vw * config.positionDamping
        let fh = (target.height - currentRect.height) * config.positionStiffness - vh * config.positionDamping

        vx += fx * dt
        vy += fy * dt
        vw += fw * dt
        vh += fh * dt

        currentRect.x += vx * dt
        currentRect.y += vy * dt
        currentRect.width = max(0.0, currentRect.width + vw * dt)
        currentRect.height = max(0.0, currentRect.height + vh * dt)
    }
}
