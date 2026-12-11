import Foundation
import CoreGraphics
import AppKit
import GazeContextCore

/// Capture scope strategy for wink-to-screenshot.
public enum WinkCaptureScope: String, Codable, Sendable, CaseIterable {
    /// Captures the topmost window under the pre-wink gaze point (falling back to frontmost window).
    case windowUnderGaze
    /// Captures a generous 50% x 50% display region centered on the pre-wink gaze point.
    case gazeCenteredRegion
    /// Captures the locked text block with surrounding context padding.
    case lockedTextBlock

    public var displayName: String {
        switch self {
        case .windowUnderGaze: return "Window Under Gaze"
        case .gazeCenteredRegion: return "Gaze Region (50%)"
        case .lockedTextBlock: return "Locked Text Box"
        }
    }
}

/// Visual styling options for VLM-friendly gaze marker embedding.
public struct GazeAnnotationStyle: Sendable {
    public var showLockedBlockBrackets: Bool
    public var showLabelBadge: Bool
    public var labelText: String

    public init(
        showLockedBlockBrackets: Bool = true,
        showLabelBadge: Bool = true,
        labelText: String = "GAZE TARGET"
    ) {
        self.showLockedBlockBrackets = showLockedBlockBrackets
        self.showLabelBadge = showLabelBadge
        self.labelText = labelText
    }
}

/// Result of cropping and visually annotating a screenshot with the user's pre-wink gaze marker.
public struct AnnotatedGazeScreenshot: @unchecked Sendable {
    public let image: CGImage
    public let pngData: Data
    public let cropRect: NormalizedRect
    /// Gaze point in crop-local normalized coordinates (top-left origin, 0..1).
    public let localGazePoint: NormalizedPoint
    public let appName: String?
    public let windowTitle: String?
    public let lockedBlockText: String?

    public init(
        image: CGImage,
        pngData: Data,
        cropRect: NormalizedRect,
        localGazePoint: NormalizedPoint,
        appName: String?,
        windowTitle: String?,
        lockedBlockText: String?
    ) {
        self.image = image
        self.pngData = pngData
        self.cropRect = cropRect
        self.localGazePoint = localGazePoint
        self.appName = appName
        self.windowTitle = windowTitle
        self.lockedBlockText = lockedBlockText
    }
}

public enum GazeScreenshotAnnotatorError: Error, Sendable {
    case cropFailed
    case contextCreationFailed
    case imageRenderFailed
}

/// Crops a display frame according to `WinkCaptureScope` and embeds a high-contrast,
/// text-preserving gaze reticle + optional locked text block brackets for coding agents (VLMs).
public enum GazeScreenshotAnnotator {

    /// Resolves the display-normalized crop rectangle for a given capture scope.
    public static func resolveCropRect(
        scope: WinkCaptureScope,
        gazePoint: NormalizedPoint,
        windowBounds: NormalizedRect?,
        lockedBlock: ScreenTextBlock?
    ) -> NormalizedRect {
        let clampedGaze = gazePoint.clamped()

        switch scope {
        case .windowUnderGaze:
            if let win = windowBounds, win.width >= 0.08, win.height >= 0.08 {
                return clampRect(win)
            }
            return gazeCenteredRect(around: clampedGaze, lockedBlock: lockedBlock)

        case .gazeCenteredRegion:
            return gazeCenteredRect(around: clampedGaze, lockedBlock: lockedBlock)

        case .lockedTextBlock:
            if let box = lockedBlock?.boundingBox, box.width >= 0.02, box.height >= 0.01 {
                let pad = 0.08
                let expanded = NormalizedRect(
                    x: box.minX - pad,
                    y: box.minY - pad,
                    width: box.width + pad * 2.0,
                    height: box.height + pad * 2.0
                )
                return clampRect(expanded)
            }
            return gazeCenteredRect(around: clampedGaze, lockedBlock: nil)
        }
    }

    /// Crops `fullScreenImage` and draws the VLM gaze marker + optional locked block frame.
    public static func annotate(
        fullScreenImage: CGImage,
        gazePoint: NormalizedPoint,
        lockedBlock: ScreenTextBlock? = nil,
        scope: WinkCaptureScope = .windowUnderGaze,
        windowBounds: NormalizedRect? = nil,
        appName: String? = nil,
        windowTitle: String? = nil,
        style: GazeAnnotationStyle = GazeAnnotationStyle()
    ) throws -> AnnotatedGazeScreenshot {
        let cropRect = resolveCropRect(
            scope: scope,
            gazePoint: gazePoint,
            windowBounds: windowBounds,
            lockedBlock: lockedBlock
        )

        guard let cropped = ScreenFrameCapturer.crop(image: fullScreenImage, normalizedRect: cropRect, padding: 0.0) else {
            throw GazeScreenshotAnnotatorError.cropFailed
        }

        let width = cropped.width
        let height = cropped.height
        guard width > 0, height > 0 else {
            throw GazeScreenshotAnnotatorError.cropFailed
        }

        let localGaze = NormalizedPoint(
            x: (gazePoint.x - cropRect.minX) / max(cropRect.width, 1e-6),
            y: (gazePoint.y - cropRect.minY) / max(cropRect.height, 1e-6)
        ).clamped()

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw GazeScreenshotAnnotatorError.contextCreationFailed
        }

        // Draw base cropped screenshot (CGContext origin is bottom-left).
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: width, height: height))

        // 1. Optional subtle cyan corner brackets around the locked text block.
        if style.showLockedBlockBrackets, let block = lockedBlock {
            if let inter = block.boundingBox.intersection(cropRect) {
                let lx = (inter.minX - cropRect.minX) / max(cropRect.width, 1e-6)
                let ly = (inter.minY - cropRect.minY) / max(cropRect.height, 1e-6)
                let lw = inter.width / max(cropRect.width, 1e-6)
                let lh = inter.height / max(cropRect.height, 1e-6)

                let rectW = CGFloat(lw) * CGFloat(width)
                let rectH = CGFloat(lh) * CGFloat(height)
                let rectX = CGFloat(lx) * CGFloat(width)
                let rectY = CGFloat(1.0 - ly - lh) * CGFloat(height)
                let boxRect = CGRect(x: rectX, y: rectY, width: rectW, height: rectH)

                drawLockedBlockHighlight(in: ctx, rect: boxRect, canvasSize: CGSize(width: width, height: height))
            }
        }

        // 2. High-contrast, open-center VLM gaze reticle at the pre-wink gaze point.
        let centerX = CGFloat(localGaze.x) * CGFloat(width)
        let centerY = CGFloat(1.0 - localGaze.y) * CGFloat(height)
        let center = CGPoint(x: centerX, y: centerY)
        let shortSide = CGFloat(min(width, height))
        let ringRadius = min(max(shortSide * 0.024, 18.0), 34.0)

        drawGazeReticle(in: ctx, center: center, radius: ringRadius)

        // 3. Optional compact legend pill ("GAZE TARGET") so VLMs ground the reticle immediately.
        if style.showLabelBadge {
            drawLabelBadge(
                in: ctx,
                text: style.labelText,
                reticleCenter: center,
                reticleRadius: ringRadius,
                canvasSize: CGSize(width: width, height: height)
            )
        }

        guard let annotated = ctx.makeImage() else {
            throw GazeScreenshotAnnotatorError.imageRenderFailed
        }
        let pngData = try ScreenFrameCapturer.encodePNGData(image: annotated)

        return AnnotatedGazeScreenshot(
            image: annotated,
            pngData: pngData,
            cropRect: cropRect,
            localGazePoint: localGaze,
            appName: appName ?? lockedBlock?.appName,
            windowTitle: windowTitle ?? lockedBlock?.windowTitle,
            lockedBlockText: lockedBlock?.text
        )
    }

    // MARK: - Drawing Helpers

    private static func drawLockedBlockHighlight(in ctx: CGContext, rect: CGRect, canvasSize: CGSize) {
        let padded = rect.insetBy(dx: -6.0, dy: -6.0)
            .intersection(CGRect(origin: .zero, size: canvasSize).insetBy(dx: 2.0, dy: 2.0))
        guard padded.width > 8, padded.height > 8 else { return }

        ctx.saveGState()
        // Subtle dashed outline for full block extent
        ctx.setStrokeColor(CGColor(red: 0.22, green: 0.74, blue: 0.97, alpha: 0.45))
        ctx.setLineWidth(1.5)
        ctx.setLineDash(phase: 0, lengths: [6.0, 4.0])
        ctx.stroke(padded)

        // Crisp 4-corner solid brackets in cyan
        ctx.setLineDash(phase: 0, lengths: [])
        ctx.setStrokeColor(CGColor(red: 0.22, green: 0.74, blue: 0.97, alpha: 0.90))
        ctx.setLineWidth(3.0)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        let arm = min(22.0, min(padded.width, padded.height) * 0.28)
        let r = min(8.0, arm * 0.45)

        let path = CGMutablePath()
        // Top-left
        path.move(to: CGPoint(x: padded.minX + arm, y: padded.maxY))
        path.addArc(tangent1End: CGPoint(x: padded.minX, y: padded.maxY),
                    tangent2End: CGPoint(x: padded.minX, y: padded.maxY - arm), radius: r)
        path.addLine(to: CGPoint(x: padded.minX, y: padded.maxY - arm))
        // Top-right
        path.move(to: CGPoint(x: padded.maxX - arm, y: padded.maxY))
        path.addArc(tangent1End: CGPoint(x: padded.maxX, y: padded.maxY),
                    tangent2End: CGPoint(x: padded.maxX, y: padded.maxY - arm), radius: r)
        path.addLine(to: CGPoint(x: padded.maxX, y: padded.maxY - arm))
        // Bottom-left
        path.move(to: CGPoint(x: padded.minX + arm, y: padded.minY))
        path.addArc(tangent1End: CGPoint(x: padded.minX, y: padded.minY),
                    tangent2End: CGPoint(x: padded.minX, y: padded.minY + arm), radius: r)
        path.addLine(to: CGPoint(x: padded.minX, y: padded.minY + arm))
        // Bottom-right
        path.move(to: CGPoint(x: padded.maxX - arm, y: padded.minY))
        path.addArc(tangent1End: CGPoint(x: padded.maxX, y: padded.minY),
                    tangent2End: CGPoint(x: padded.maxX, y: padded.minY + arm), radius: r)
        path.addLine(to: CGPoint(x: padded.maxX, y: padded.minY + arm))

        ctx.addPath(path)
        ctx.strokePath()
        ctx.restoreGState()
    }

    private static func drawGazeReticle(in ctx: CGContext, center: CGPoint, radius: CGFloat) {
        ctx.saveGState()

        // 1. Soft translucent outer halo (high visibility at coarse VLM patch resolution)
        let haloRadius = radius * 1.45
        let haloRect = CGRect(
            x: center.x - haloRadius,
            y: center.y - haloRadius,
            width: haloRadius * 2.0,
            height: haloRadius * 2.0
        )
        ctx.setFillColor(CGColor(red: 1.0, green: 0.23, blue: 0.19, alpha: 0.16))
        ctx.fillEllipse(in: haloRect)

        // 2. Outer white contrast ring (ensures legibility on dark-mode IDEs)
        let ringRect = CGRect(
            x: center.x - radius,
            y: center.y - radius,
            width: radius * 2.0,
            height: radius * 2.0
        )
        ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.92))
        ctx.setLineWidth(5.0)
        ctx.strokeEllipse(in: ringRect)

        // 3. Vivid coral-red inner ring (open center keeps text underneath 100% readable)
        ctx.setStrokeColor(CGColor(red: 1.0, green: 0.23, blue: 0.19, alpha: 0.98))
        ctx.setLineWidth(3.0)
        ctx.strokeEllipse(in: ringRect)

        // 4. Four exterior crosshair ticks (N/S/E/W) outside the ring
        let tickStart = radius + 4.0
        let tickEnd = radius + 13.0
        let ticks: [(CGPoint, CGPoint)] = [
            (CGPoint(x: center.x, y: center.y + tickStart), CGPoint(x: center.x, y: center.y + tickEnd)),
            (CGPoint(x: center.x, y: center.y - tickStart), CGPoint(x: center.x, y: center.y - tickEnd)),
            (CGPoint(x: center.x - tickStart, y: center.y), CGPoint(x: center.x - tickEnd, y: center.y)),
            (CGPoint(x: center.x + tickStart, y: center.y), CGPoint(x: center.x + tickEnd, y: center.y)),
        ]
        ctx.setLineCap(.round)
        // White backing stroke
        ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.90))
        ctx.setLineWidth(4.5)
        for (a, b) in ticks {
            ctx.move(to: a)
            ctx.addLine(to: b)
        }
        ctx.strokePath()
        // Coral-red foreground tick
        ctx.setStrokeColor(CGColor(red: 1.0, green: 0.23, blue: 0.19, alpha: 0.98))
        ctx.setLineWidth(2.5)
        for (a, b) in ticks {
            ctx.move(to: a)
            ctx.addLine(to: b)
        }
        ctx.strokePath()

        ctx.restoreGState()
    }

    private static func drawLabelBadge(
        in ctx: CGContext,
        text: String,
        reticleCenter: CGPoint,
        reticleRadius: CGFloat,
        canvasSize: CGSize
    ) {
        let font = NSFont.systemFont(ofSize: 12.0, weight: .bold)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: NSColor.white,
        ]
        let attributed = NSAttributedString(string: text, attributes: attrs)
        let textSize = attributed.size()

        let padX: CGFloat = 8.0
        let padY: CGFloat = 4.0
        let dotSpace: CGFloat = 12.0
        let pillW = textSize.width + padX * 2.0 + dotSpace
        let pillH = textSize.height + padY * 2.0

        // Place above reticle by default; flip below if near top edge (remember CG Y increases upward).
        let margin: CGFloat = 8.0
        let preferredY = reticleCenter.y + reticleRadius + 18.0
        let pillY: CGFloat
        if preferredY + pillH + margin <= canvasSize.height {
            pillY = preferredY
        } else {
            pillY = max(margin, reticleCenter.y - reticleRadius - 18.0 - pillH)
        }
        let pillX = min(max(margin, reticleCenter.x - pillW * 0.5), max(margin, canvasSize.width - pillW - margin))
        let pillRect = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)

        ctx.saveGState()
        let cornerRadius = pillH * 0.5
        let pillPath = CGPath(roundedRect: pillRect, cornerWidth: cornerRadius, cornerHeight: cornerRadius, transform: nil)
        ctx.setFillColor(CGColor(red: 0.08, green: 0.09, blue: 0.12, alpha: 0.86))
        ctx.addPath(pillPath)
        ctx.fillPath()

        ctx.setStrokeColor(CGColor(red: 1.0, green: 0.23, blue: 0.19, alpha: 0.90))
        ctx.setLineWidth(1.5)
        ctx.addPath(pillPath)
        ctx.strokePath()

        // Small red indicator dot on left inside pill
        let dotR: CGFloat = 3.5
        let dotCenter = CGPoint(x: pillRect.minX + padX + dotR, y: pillRect.midY)
        ctx.setFillColor(CGColor(red: 1.0, green: 0.23, blue: 0.19, alpha: 1.0))
        ctx.fillEllipse(in: CGRect(x: dotCenter.x - dotR, y: dotCenter.y - dotR, width: dotR * 2, height: dotR * 2))

        // Draw crisp text via NSGraphicsContext
        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx
        let textOrigin = CGPoint(
            x: pillRect.minX + padX + dotSpace,
            y: pillRect.minY + (pillH - textSize.height) * 0.5
        )
        attributed.draw(at: textOrigin)
        NSGraphicsContext.restoreGraphicsState()
        ctx.restoreGState()
    }

    private static func gazeCenteredRect(
        around gaze: NormalizedPoint,
        lockedBlock: ScreenTextBlock?
    ) -> NormalizedRect {
        let fracW = 0.50
        let fracH = 0.50
        let x = min(max(gaze.x - fracW * 0.5, 0.0), 1.0 - fracW)
        let y = min(max(gaze.y - fracH * 0.5, 0.0), 1.0 - fracH)
        var rect = NormalizedRect(x: x, y: y, width: fracW, height: fracH)

        if let box = lockedBlock?.boundingBox {
            let expandedBox = clampRect(
                NormalizedRect(
                    x: box.minX - 0.04,
                    y: box.minY - 0.04,
                    width: box.width + 0.08,
                    height: box.height + 0.08
                )
            )
            rect = clampRect(rect.union(expandedBox))
        }
        return rect
    }

    private static func clampRect(_ r: NormalizedRect) -> NormalizedRect {
        let x0 = min(max(r.minX, 0.0), 1.0)
        let y0 = min(max(r.minY, 0.0), 1.0)
        let x1 = min(max(r.maxX, x0), 1.0)
        let y1 = min(max(r.maxY, y0), 1.0)
        return NormalizedRect(x: x0, y: y0, width: max(0.01, x1 - x0), height: max(0.01, y1 - y0))
    }
}
