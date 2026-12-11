import Foundation
import AppKit
import QuartzCore
import GazeContextCore
import GazeEstimator

/// Fullscreen translucent 5-point calibration overlay that collects real webcam
/// `FaceLandmarkFeatures` while the user looks at 5 pulsing targets (~6 seconds total).
@MainActor
final class CalibrationOverlayController {
    private var panel: NSPanel?
    private var view: CalibrationOverlayView?

    /// Runs a fast 5-point calibration for the MediaPipe 3D nose-arrow ray worker.
    /// Fits a 3-parameter affine mapping `screen = w0 + w1 * ray_x + w2 * ray_y` per axis
    /// (impossible to overfit!) and returns `(wx, wy)`.
    func runMediaPipeFivePointCalibration(
        using workerClient: ExternalGazeWorkerClient,
        cameraFeeder: SharedCameraFrameFeeder,
        onProgress: ((String) -> Void)? = nil
    ) async throws -> (wx: [Double], wy: [Double], sampleCount: Int) {
        let targets: [NormalizedPoint] = [
            NormalizedPoint(x: 0.50, y: 0.50),
            NormalizedPoint(x: 0.14, y: 0.16),
            NormalizedPoint(x: 0.86, y: 0.16),
            NormalizedPoint(x: 0.86, y: 0.84),
            NormalizedPoint(x: 0.14, y: 0.84),
        ]
        let settleSeconds: TimeInterval = 0.45
        let samplesPerTarget = 16

        showPanel()
        defer { hidePanel() }

        let stream = workerClient.startDetailed()
        defer { workerClient.stop() }

        try await cameraFeeder.start(requestPermission: true) { jpegData in
            workerClient.sendLengthPrefixedFrame(jpegData)
        }
        defer { cameraFeeder.stop() }

        var designRows: [[Double]] = []
        var targetsX: [Double] = []
        var targetsY: [Double] = []

        var targetIndex = 0
        var targetStartedAt: TimeInterval?
        var countForCurrentTarget = 0

        view?.update(
            target: targets[0],
            progress: 0.0,
            instruction: "Point your nose comfortably at dot 1 / \(targets.count)"
        )
        onProgress?("Calibrating nose 1/\(targets.count)...")

        for try await frame in stream {
            if Task.isCancelled { break }
            if targetIndex >= targets.count { break }
            guard let ray = frame.ray, !frame.isBlinking else { continue }

            let now = frame.timestamp
            if targetStartedAt == nil {
                targetStartedAt = now
            }
            if (now - (targetStartedAt ?? now)) < settleSeconds {
                view?.update(
                    target: targets[targetIndex],
                    progress: 0.0,
                    instruction: "Point your nose at dot \(targetIndex + 1) / \(targets.count)"
                )
                continue
            }

            designRows.append([1.0, ray.x, ray.y])
            targetsX.append(targets[targetIndex].x)
            targetsY.append(targets[targetIndex].y)
            countForCurrentTarget += 1

            let progress = Double(countForCurrentTarget) / Double(samplesPerTarget)
            view?.update(
                target: targets[targetIndex],
                progress: progress,
                instruction: "Hold steady (\(targetIndex + 1) / \(targets.count))"
            )

            if countForCurrentTarget >= samplesPerTarget {
                targetIndex += 1
                countForCurrentTarget = 0
                targetStartedAt = nil
                if targetIndex < targets.count {
                    onProgress?("Calibrating nose \(targetIndex + 1)/\(targets.count)...")
                    view?.update(
                        target: targets[targetIndex],
                        progress: 0.0,
                        instruction: "Point your nose at dot \(targetIndex + 1) / \(targets.count)"
                    )
                } else {
                    break
                }
            }
        }

        let wx = try RidgeLinearSolver.fitRidge(designMatrix: designRows, targets: targetsX, lambda: 0.5)
        let wy = try RidgeLinearSolver.fitRidge(designMatrix: designRows, targets: targetsY, lambda: 0.5)
        return (wx, wy, designRows.count)
    }

    func runNinePointCalibration(
        using extractor: VisionFaceLandmarkExtractor,
        onProgress: ((String) -> Void)? = nil
    ) async throws -> [CalibrationSample] {
        let targets: [NormalizedPoint] = [
            NormalizedPoint(x: 0.50, y: 0.50),
            NormalizedPoint(x: 0.12, y: 0.14),
            NormalizedPoint(x: 0.50, y: 0.14),
            NormalizedPoint(x: 0.88, y: 0.14),
            NormalizedPoint(x: 0.88, y: 0.50),
            NormalizedPoint(x: 0.88, y: 0.86),
            NormalizedPoint(x: 0.50, y: 0.86),
            NormalizedPoint(x: 0.12, y: 0.86),
            NormalizedPoint(x: 0.12, y: 0.50),
        ]
        let settleSeconds: TimeInterval = 0.40
        let samplesPerTarget = 18

        showPanel()
        defer { hidePanel() }

        let stream = try await extractor.startStream(requestPermission: true)
        defer { extractor.stop() }

        var collected: [CalibrationSample] = []
        var targetIndex = 0
        var targetStartedAt: TimeInterval?
        var countForCurrentTarget = 0

        view?.update(
            target: targets[0],
            progress: 0.0,
            instruction: "Look naturally (eyes + slight head turn) at dot 1 / \(targets.count)"
        )
        onProgress?("Calibrating 1/\(targets.count)...")

        for await features in stream {
            if Task.isCancelled { break }
            if targetIndex >= targets.count { break }

            let now = features.timestamp
            if targetStartedAt == nil {
                targetStartedAt = now
            }

            let elapsed = now - (targetStartedAt ?? now)
            if elapsed < settleSeconds {
                // Waiting for user's eyes to settle on the new dot
                view?.update(
                    target: targets[targetIndex],
                    progress: 0.0,
                    instruction: "Look at the dot (\(targetIndex + 1) / \(targets.count))"
                )
                continue
            }

            // Skip blinks and low-confidence face frames
            if features.eyeOpenness < 0.12 || features.faceConfidence < 0.3 {
                continue
            }

            collected.append(CalibrationSample(features: features, target: targets[targetIndex]))
            countForCurrentTarget += 1
            let progress = Double(countForCurrentTarget) / Double(samplesPerTarget)
            view?.update(
                target: targets[targetIndex],
                progress: progress,
                instruction: "Hold steady (\(targetIndex + 1) / \(targets.count))"
            )

            if countForCurrentTarget >= samplesPerTarget {
                targetIndex += 1
                countForCurrentTarget = 0
                targetStartedAt = nil
                if targetIndex < targets.count {
                    onProgress?("Calibrating \(targetIndex + 1)/\(targets.count)...")
                    view?.update(
                        target: targets[targetIndex],
                        progress: 0.0,
                        instruction: "Look at the dot (\(targetIndex + 1) / \(targets.count))"
                    )
                } else {
                    break
                }
            }
        }

        return collected
    }

    private func showPanel() {
        let mouseLocation = NSEvent.mouseLocation
        let screen = NSScreen.screens.first { NSMouseInRect(mouseLocation, $0.frame, false) }
            ?? NSScreen.main
            ?? NSScreen.screens.first
        let frame = screen?.frame ?? CGRect(x: 0, y: 0, width: 1920, height: 1080)

        let p = NSPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        p.isOpaque = false
        p.backgroundColor = NSColor(calibratedWhite: 0.05, alpha: 0.65)
        p.hasShadow = false
        p.ignoresMouseEvents = true
        p.level = .screenSaver
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

        let v = CalibrationOverlayView(frame: CGRect(origin: .zero, size: frame.size))
        v.autoresizingMask = [.width, .height]
        p.contentView = v
        p.orderFrontRegardless()

        self.panel = p
        self.view = v
    }

    private func hidePanel() {
        panel?.orderOut(nil)
        panel = nil
        view = nil
    }
}

@MainActor
private final class CalibrationOverlayView: NSView {
    private let outerRing = CAShapeLayer()
    private let progressRing = CAShapeLayer()
    private let centerDot = CAShapeLayer()
    private let label = NSTextField(labelWithString: "")

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.clear.cgColor

        outerRing.fillColor = NSColor.clear.cgColor
        outerRing.strokeColor = NSColor(calibratedWhite: 1.0, alpha: 0.35).cgColor
        outerRing.lineWidth = 3.0
        layer?.addSublayer(outerRing)

        progressRing.fillColor = NSColor.clear.cgColor
        progressRing.strokeColor = NSColor(calibratedRed: 0.28, green: 0.78, blue: 1.0, alpha: 1.0).cgColor
        progressRing.lineWidth = 4.5
        progressRing.lineCap = .round
        layer?.addSublayer(progressRing)

        centerDot.fillColor = NSColor.white.cgColor
        layer?.addSublayer(centerDot)

        label.font = NSFont.systemFont(ofSize: 22, weight: .medium)
        label.textColor = NSColor.white
        label.alignment = .center
        label.translatesAutoresizingMaskIntoConstraints = false
        addSubview(label)
        NSLayoutConstraint.activate([
            label.centerXAnchor.constraint(equalTo: centerXAnchor),
            label.centerYAnchor.constraint(equalTo: centerYAnchor, constant: -90)
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func update(target: NormalizedPoint, progress: Double, instruction: String) {
        label.stringValue = instruction
        let pt = CGPoint(
            x: CGFloat(target.x) * bounds.width,
            y: CGFloat(1.0 - target.y) * bounds.height
        )
        let ringR: CGFloat = 26.0
        let dotR: CGFloat = 7.0

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        outerRing.path = CGPath(ellipseIn: CGRect(x: pt.x - ringR, y: pt.y - ringR, width: ringR * 2, height: ringR * 2), transform: nil)
        centerDot.path = CGPath(ellipseIn: CGRect(x: pt.x - dotR, y: pt.y - dotR, width: dotR * 2, height: dotR * 2), transform: nil)

        let arc = CGMutablePath()
        let startAngle = CGFloat.pi / 2
        let endAngle = startAngle - CGFloat(min(max(progress, 0.0), 1.0)) * 2.0 * CGFloat.pi
        arc.addArc(center: pt, radius: ringR, startAngle: startAngle, endAngle: endAngle, clockwise: true)
        progressRing.path = arc
        CATransaction.commit()
    }
}
