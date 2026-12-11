import Foundation
import AppKit
import QuartzCore
import GazeContextCore

/// Visual style for the curved corner-bracket overlay framing the locked text box.
public enum CornerBracketStyle: String, Sendable, CaseIterable {
    /// Sleek diagonal 2-corner brackets (top-right & bottom-left curved arcs).
    case diagonalTwoCorner
    /// Subtle 4-corner curved brackets framing all four corners.
    case fourCorner
}

/// Visual appearance configuration for the corner-bracket overlay.
public struct CornerBracketAppearance: Sendable {
    public var style: CornerBracketStyle
    public var strokeWidth: CGFloat
    public var cornerRadius: CGFloat
    public var armLength: CGFloat
    public var boxPaddingPoints: CGFloat
    public var red: CGFloat
    public var green: CGFloat
    public var blue: CGFloat
    public var alpha: CGFloat

    public init(
        style: CornerBracketStyle = .diagonalTwoCorner,
        strokeWidth: CGFloat = 3.0,
        cornerRadius: CGFloat = 14.0,
        armLength: CGFloat = 24.0,
        boxPaddingPoints: CGFloat = 10.0,
        red: CGFloat = 0.28,
        green: CGFloat = 0.72,
        blue: CGFloat = 1.0,
        alpha: CGFloat = 0.92
    ) {
        self.style = style
        self.strokeWidth = strokeWidth
        self.cornerRadius = cornerRadius
        self.armLength = armLength
        self.boxPaddingPoints = boxPaddingPoints
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha
    }
}

/// Custom layer-backed view drawing smooth curved corner brackets using `CAShapeLayer`.
@MainActor
public final class CornerBracketOverlayView: NSView {
    private let bracketLayer = CAShapeLayer()
    private let gazeHaloOuterLayer = CAShapeLayer()
    private let gazeHaloInnerLayer = CAShapeLayer()
    private var bracketAppearance: CornerBracketAppearance
    private var currentRect: CGRect = .zero
    private var currentOpacity: CGFloat = 0.0
    private var currentGazePoint: CGPoint?
    private var smoothGazePoint: CGPoint?
    private var gazeVelocity: CGVector = .zero
    private var breathPhase: CGFloat = 0.0
    public var showGazeDot: Bool = true

    public init(frame frameRect: NSRect, appearance: CornerBracketAppearance = CornerBracketAppearance()) {
        self.bracketAppearance = appearance
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor

        bracketLayer.fillColor = NSColor.clear.cgColor
        bracketLayer.lineCap = .round
        bracketLayer.lineJoin = .round
        bracketLayer.shadowOpacity = 0.55
        bracketLayer.shadowRadius = 8.0
        bracketLayer.shadowOffset = .zero
        layer?.addSublayer(bracketLayer)

        // Wide, see-through morphing gaze halo (inspired by Tobii's translucent gaze bubble):
        // ultra-light center tint keeps underlying text 100% readable while soft glowing rings
        // gently stretch with movement and settle into a calm halo during fixation.
        gazeHaloOuterLayer.fillColor = NSColor(calibratedRed: 0.36, green: 0.78, blue: 1.0, alpha: 0.06).cgColor
        gazeHaloOuterLayer.strokeColor = NSColor(calibratedRed: 0.52, green: 0.86, blue: 1.0, alpha: 0.44).cgColor
        gazeHaloOuterLayer.lineWidth = 2.0
        gazeHaloOuterLayer.shadowColor = NSColor(calibratedRed: 0.35, green: 0.78, blue: 1.0, alpha: 0.85).cgColor
        gazeHaloOuterLayer.shadowOpacity = 0.65
        gazeHaloOuterLayer.shadowRadius = 10.0
        gazeHaloOuterLayer.shadowOffset = .zero
        layer?.addSublayer(gazeHaloOuterLayer)

        gazeHaloInnerLayer.fillColor = NSColor.clear.cgColor
        gazeHaloInnerLayer.strokeColor = NSColor(calibratedWhite: 1.0, alpha: 0.24).cgColor
        gazeHaloInnerLayer.lineWidth = 1.25
        layer?.addSublayer(gazeHaloInnerLayer)

        applyAppearance()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    public func updateAppearance(_ appearance: CornerBracketAppearance) {
        self.bracketAppearance = appearance
        applyAppearance()
        rebuildPath()
    }

    public func render(rect: CGRect, opacity: CGFloat, gazePoint: CGPoint? = nil) {
        currentRect = rect
        currentOpacity = min(max(opacity, 0.0), 1.0)
        currentGazePoint = gazePoint
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        bracketLayer.opacity = Float(currentOpacity)
        rebuildPath()
        if showGazeDot, let targetPt = currentGazePoint {
            // Smoothly glide the translucent halo and morph its shape slightly along velocity.
            let prev = smoothGazePoint ?? targetPt
            let lerpFactor: CGFloat = 0.28
            let nextPt = CGPoint(
                x: prev.x + (targetPt.x - prev.x) * lerpFactor,
                y: prev.y + (targetPt.y - prev.y) * lerpFactor
            )
            let dx = nextPt.x - prev.x
            let dy = nextPt.y - prev.y
            gazeVelocity = CGVector(
                dx: gazeVelocity.dx * 0.72 + dx * 0.28,
                dy: gazeVelocity.dy * 0.72 + dy * 0.28
            )
            smoothGazePoint = nextPt
            breathPhase += 0.045

            let speed = hypot(gazeVelocity.dx, gazeVelocity.dy)
            let motionNorm = min(speed / 22.0, 1.0)
            let breath = sin(breathPhase) * 1.6 * (1.0 - motionNorm * 0.7)

            // Base ~58px diameter see-through halo; gently elongates like a liquid lens when moving.
            let baseRadius: CGFloat = 29.0 + breath + motionNorm * 5.0
            let rx = baseRadius * (1.0 + motionNorm * 0.24)
            let ry = baseRadius * (1.0 - motionNorm * 0.14)
            let angle = speed > 0.6 ? atan2(gazeVelocity.dy, gazeVelocity.dx) : 0.0

            var transform = CGAffineTransform(translationX: nextPt.x, y: nextPt.y)
                .rotated(by: angle)
            let outerRect = CGRect(x: -rx, y: -ry, width: rx * 2, height: ry * 2)
            let innerRx = rx * 0.56
            let innerRy = ry * 0.56
            let innerRect = CGRect(x: -innerRx, y: -innerRy, width: innerRx * 2, height: innerRy * 2)

            gazeHaloOuterLayer.path = CGPath(ellipseIn: outerRect, transform: &transform)
            gazeHaloInnerLayer.path = CGPath(ellipseIn: innerRect, transform: &transform)
            gazeHaloOuterLayer.opacity = 1.0
            gazeHaloInnerLayer.opacity = Float(0.75 - motionNorm * 0.25)
        } else {
            smoothGazePoint = nil
            gazeVelocity = .zero
            gazeHaloOuterLayer.path = nil
            gazeHaloInnerLayer.path = nil
            gazeHaloOuterLayer.opacity = 0.0
            gazeHaloInnerLayer.opacity = 0.0
        }
        CATransaction.commit()
    }

    /// Plays a crisp Codex-style luminous shutter flash over the captured app/window rect
    /// when a wink-to-screenshot capture fires.
    public func triggerCaptureFlash(at gazePoint: CGPoint, cropRect: CGRect?) {
        guard let rootLayer = layer else { return }

        // Crisp Codex-style luminous shutter flash over the captured app/window rect.
        let targetRect = cropRect ?? bounds
        if targetRect.width > 8, targetRect.height > 8 {
            let flashLayer = CAShapeLayer()
            flashLayer.fillColor = NSColor(calibratedRed: 0.90, green: 0.96, blue: 1.0, alpha: 0.36).cgColor
            flashLayer.strokeColor = NSColor(calibratedWhite: 1.0, alpha: 0.98).cgColor
            flashLayer.lineWidth = 3.5
            flashLayer.shadowColor = NSColor(calibratedRed: 0.45, green: 0.80, blue: 1.0, alpha: 0.95).cgColor
            flashLayer.shadowOpacity = 0.85
            flashLayer.shadowRadius = 14.0
            flashLayer.shadowOffset = .zero
            flashLayer.path = CGPath(
                roundedRect: targetRect.insetBy(dx: 2, dy: 2),
                cornerWidth: 12,
                cornerHeight: 12,
                transform: nil
            )
            flashLayer.opacity = 0.0
            rootLayer.addSublayer(flashLayer)

            let flashAnim = CAKeyframeAnimation(keyPath: "opacity")
            flashAnim.values = [0.0, 1.0, 0.72, 0.0]
            flashAnim.keyTimes = [0.0, 0.14, 0.38, 1.0]
            flashAnim.duration = 0.34
            flashAnim.timingFunction = CAMediaTimingFunction(name: .easeOut)
            flashLayer.add(flashAnim, forKey: "winkAppShutterFlash")

            DispatchQueue.main.asyncAfter(deadline: .now() + 0.38) {
                flashLayer.removeFromSuperlayer()
            }
        }
    }

    private func applyAppearance() {
        let color = NSColor(
            calibratedRed: bracketAppearance.red,
            green: bracketAppearance.green,
            blue: bracketAppearance.blue,
            alpha: bracketAppearance.alpha
        ).cgColor
        bracketLayer.strokeColor = color
        bracketLayer.shadowColor = color
        bracketLayer.lineWidth = bracketAppearance.strokeWidth
    }

    private func rebuildPath() {
        guard currentRect.width > 2, currentRect.height > 2, currentOpacity > 0.005 else {
            bracketLayer.path = nil
            return
        }

        let padded = currentRect.insetBy(dx: -bracketAppearance.boxPaddingPoints, dy: -bracketAppearance.boxPaddingPoints)
        let r = min(bracketAppearance.cornerRadius, min(padded.width, padded.height) * 0.25)
        let arm = min(bracketAppearance.armLength, min(padded.width, padded.height) * 0.35)
        let path = CGMutablePath()

        // Note: AppKit NSView default coordinate system has origin at bottom-left:
        // minY is bottom, maxY is top.

        // Top-Right curved corner bracket
        addCornerBracket(
            to: path,
            start: CGPoint(x: padded.maxX - r - arm, y: padded.maxY),
            corner: CGPoint(x: padded.maxX, y: padded.maxY),
            end: CGPoint(x: padded.maxX, y: padded.maxY - r - arm),
            radius: r
        )

        // Bottom-Left curved corner bracket
        addCornerBracket(
            to: path,
            start: CGPoint(x: padded.minX + r + arm, y: padded.minY),
            corner: CGPoint(x: padded.minX, y: padded.minY),
            end: CGPoint(x: padded.minX, y: padded.minY + r + arm),
            radius: r
        )

        if bracketAppearance.style == .fourCorner {
            // Top-Left curved corner bracket
            addCornerBracket(
                to: path,
                start: CGPoint(x: padded.minX + r + arm, y: padded.maxY),
                corner: CGPoint(x: padded.minX, y: padded.maxY),
                end: CGPoint(x: padded.minX, y: padded.maxY - r - arm),
                radius: r
            )

            // Bottom-Right curved corner bracket
            addCornerBracket(
                to: path,
                start: CGPoint(x: padded.maxX - r - arm, y: padded.minY),
                corner: CGPoint(x: padded.maxX, y: padded.minY),
                end: CGPoint(x: padded.maxX, y: padded.minY + r + arm),
                radius: r
            )
        }

        bracketLayer.path = path
    }

    private func addCornerBracket(
        to path: CGMutablePath,
        start: CGPoint,
        corner: CGPoint,
        end: CGPoint,
        radius: CGFloat
    ) {
        path.move(to: start)
        path.addArc(tangent1End: corner, tangent2End: end, radius: radius)
        path.addLine(to: end)
    }
}

/// Manages a transparent, click-through floating `NSPanel` that smoothly animates
/// curved corner brackets around the currently locked `ScreenTextBlock`.
@MainActor
public final class CornerBracketOverlayController {
    public private(set) var appearance: CornerBracketAppearance
    public private(set) var animator: OverlaySpringAnimator

    private var panel: NSPanel?
    private var overlayView: CornerBracketOverlayView?
    private var animationTimer: Timer?
    private var lastTickTime: TimeInterval?
    private var latestNormalizedGaze: NormalizedPoint?

    public init(
        appearance: CornerBracketAppearance = CornerBracketAppearance(),
        springConfig: OverlaySpringAnimator.Config = OverlaySpringAnimator.Config()
    ) {
        self.appearance = appearance
        self.animator = OverlaySpringAnimator(config: springConfig)
    }

    public func show(on screen: NSScreen? = nil) {
        let mouseLocation = NSEvent.mouseLocation
        let screenUnderMouse = NSScreen.screens.first { NSMouseInRect(mouseLocation, $0.frame, false) }
        let targetScreen = screen ?? screenUnderMouse ?? NSScreen.main ?? NSScreen.screens.first
        let frame = targetScreen?.frame ?? CGRect(x: 0, y: 0, width: 1920, height: 1080)

        if panel == nil {
            let newPanel = NSPanel(
                contentRect: frame,
                styleMask: [.borderless, .nonactivatingPanel],
                backing: .buffered,
                defer: false
            )
            newPanel.isOpaque = false
            newPanel.backgroundColor = .clear
            newPanel.hasShadow = false
            newPanel.ignoresMouseEvents = true
            newPanel.level = .screenSaver
            newPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary]
            newPanel.hidesOnDeactivate = false

            let view = CornerBracketOverlayView(
                frame: CGRect(origin: .zero, size: frame.size),
                appearance: appearance
            )
            view.autoresizingMask = [.width, .height]
            newPanel.contentView = view

            self.panel = newPanel
            self.overlayView = view
        } else {
            panel?.setFrame(frame, display: false)
        }

        panel?.orderFrontRegardless()
        startAnimationLoop()
    }

    public func hide() {
        stopAnimationLoop()
        animator.setTarget(rect: nil)
        panel?.orderOut(nil)
    }

    public func setStyle(_ style: CornerBracketStyle) {
        appearance.style = style
        overlayView?.updateAppearance(appearance)
    }

    public func setAppearance(_ appearance: CornerBracketAppearance) {
        self.appearance = appearance
        overlayView?.updateAppearance(appearance)
    }

    /// Feeds the latest dwell stabilizer output into the smooth spring animator.
    public func update(state: LockedTargetState) {
        animator.setTarget(rect: state.lockedBlock?.boundingBox)
    }

    /// Directly updates the target normalized rectangle (`nil` fades out).
    public func update(targetRect: NormalizedRect?) {
        animator.setTarget(rect: targetRect)
    }

    /// Updates the optional live gaze reticle dot position (`nil` hides the dot).
    public func update(gazePoint: NormalizedPoint?) {
        latestNormalizedGaze = gazePoint
    }

    public func setShowGazeDot(_ show: Bool) {
        overlayView?.showGazeDot = show
    }

    /// Triggers a subtle visual shutter pulse at the frozen gaze point and captured crop region.
    public func triggerCaptureFlash(at gazePoint: NormalizedPoint, cropRect: NormalizedRect? = nil) {
        guard let overlayView else { return }
        let bounds = overlayView.bounds
        let pt = CGPoint(
            x: CGFloat(gazePoint.x) * bounds.width,
            y: CGFloat(1.0 - gazePoint.y) * bounds.height
        )
        let appKitCrop = cropRect?.toAppKitRect(screenFrame: CGRect(origin: .zero, size: bounds.size))
        overlayView.triggerCaptureFlash(at: pt, cropRect: appKitCrop)
    }

    private func startAnimationLoop() {
        guard animationTimer == nil else { return }
        lastTickTime = CACurrentMediaTime()
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.tick()
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        animationTimer = timer
    }

    private func stopAnimationLoop() {
        animationTimer?.invalidate()
        animationTimer = nil
        lastTickTime = nil
    }

    private func tick() {
        let now = CACurrentMediaTime()
        let dt = lastTickTime.map { now - $0 } ?? (1.0 / 60.0)
        lastTickTime = now

        animator.step(dt: dt)

        guard let overlayView else { return }
        let bounds = overlayView.bounds
        let appKitRect = animator.currentRect.toAppKitRect(screenFrame: CGRect(origin: .zero, size: bounds.size))
        let gazeCGPoint: CGPoint? = latestNormalizedGaze.map { pt in
            CGPoint(
                x: CGFloat(pt.x) * bounds.width,
                y: CGFloat(1.0 - pt.y) * bounds.height
            )
        }
        overlayView.render(rect: appKitRect, opacity: CGFloat(animator.currentOpacity), gazePoint: gazeCGPoint)
    }
}
