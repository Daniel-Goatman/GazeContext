import Foundation
import CoreGraphics
import Vision
import GazeContextCore

public typealias GazeNormalizedPoint = GazeContextCore.NormalizedPoint
public typealias GazeNormalizedRect = GazeContextCore.NormalizedRect

/// Recognition accuracy mode for Vision OCR detectors.
public enum VisionRecognitionMode: String, Sendable, CaseIterable {
    case fast
    case accurate

    var vnLevel: VNRequestTextRecognitionLevel {
        switch self {
        case .fast: return .fast
        case .accurate: return .accurate
        }
    }
}

/// Shared helper to execute Apple Vision `VNRecognizeTextRequest` on a `CGImage`.
enum VisionOCRRunner {
    static func recognizeLines(
        in image: CGImage,
        mode: VisionRecognitionMode,
        usesLanguageCorrection: Bool,
        minimumTextHeight: Float
    ) throws -> [OCRLineObservation] {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = mode.vnLevel
        request.usesLanguageCorrection = usesLanguageCorrection
        request.minimumTextHeight = minimumTextHeight

        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        try handler.perform([request])

        guard let results = request.results else { return [] }
        return results.compactMap { observation in
            guard let candidate = observation.topCandidates(1).first else { return nil }
            let normalizedRect = GazeContextCore.NormalizedRect.fromVisionRect(observation.boundingBox)
            return OCRLineObservation(
                boundingBox: normalizedRect,
                text: candidate.string,
                confidence: Double(candidate.confidence)
            )
        }
    }
}

/// Option A: Runs Apple Vision OCR on the full screen image and clusters text lines
/// into logical text blocks (paragraphs, code blocks, terminal logs).
public struct FullFrameVisionTextDetector: ScreenTextDetector {
    public let mode: VisionRecognitionMode
    public let usesLanguageCorrection: Bool
    public let minimumTextHeight: Float
    public let clusterer: TextBlockClusterer

    public var name: String {
        "FullFrameVision(\(mode.rawValue))"
    }

    public init(
        mode: VisionRecognitionMode = .accurate,
        usesLanguageCorrection: Bool = false,
        minimumTextHeight: Float = 0.008,
        clusterConfig: TextBlockClusterer.Config = .init()
    ) {
        self.mode = mode
        self.usesLanguageCorrection = usesLanguageCorrection
        self.minimumTextHeight = minimumTextHeight
        self.clusterer = TextBlockClusterer(config: clusterConfig)
    }

    public func detectTextBlocks(
        in image: CGImage,
        gazeHint: GazeContextCore.NormalizedPoint? = nil,
        appName: String? = nil,
        windowTitle: String? = nil
    ) throws -> [ScreenTextBlock] {
        let lines = try VisionOCRRunner.recognizeLines(
            in: image,
            mode: mode,
            usesLanguageCorrection: usesLanguageCorrection,
            minimumTextHeight: minimumTextHeight
        )
        return clusterer.cluster(observations: lines, appName: appName, windowTitle: windowTitle)
    }
}

/// Option B: Crops a smart Region-Of-Interest (ROI) around the current gaze point,
/// runs `.accurate` Vision OCR on the smaller crop for much lower latency, and maps
/// all bounding boxes back to full-screen normalized space. Falls back to full-frame
/// when `gazeHint` is `nil`.
public struct GazeROIVisionTextDetector: ScreenTextDetector {
    public let roiWidthFraction: Double
    public let roiHeightFraction: Double
    public let mode: VisionRecognitionMode
    public let usesLanguageCorrection: Bool
    public let minimumTextHeight: Float
    public let clusterer: TextBlockClusterer

    public var name: String {
        "GazeROIVision(\(mode.rawValue), \(Int((roiWidthFraction * 100).rounded()))x\(Int((roiHeightFraction * 100).rounded()))%)"
    }

    public init(
        roiWidthFraction: Double = 0.45,
        roiHeightFraction: Double = 0.45,
        mode: VisionRecognitionMode = .accurate,
        usesLanguageCorrection: Bool = false,
        minimumTextHeight: Float = 0.014,
        clusterConfig: TextBlockClusterer.Config = .init()
    ) {
        self.roiWidthFraction = min(max(roiWidthFraction, 0.15), 1.0)
        self.roiHeightFraction = min(max(roiHeightFraction, 0.15), 1.0)
        self.mode = mode
        self.usesLanguageCorrection = usesLanguageCorrection
        self.minimumTextHeight = minimumTextHeight
        self.clusterer = TextBlockClusterer(config: clusterConfig)
    }

    /// Computes a normalized ROI rectangle centered around `gaze`, clamped inside `[0, 1]^2`
    /// without shrinking the ROI dimensions near screen edges.
    public static func computeROIRect(
        around gaze: GazeContextCore.NormalizedPoint,
        widthFraction: Double,
        heightFraction: Double
    ) -> GazeContextCore.NormalizedRect {
        let clampedGaze = gaze.clamped()
        let w = min(max(widthFraction, 0.05), 1.0)
        let h = min(max(heightFraction, 0.05), 1.0)
        let x = min(max(clampedGaze.x - w * 0.5, 0.0), 1.0 - w)
        let y = min(max(clampedGaze.y - h * 0.5, 0.0), 1.0 - h)
        return GazeContextCore.NormalizedRect(x: x, y: y, width: w, height: h)
    }

    /// Maps a normalized rectangle inside an ROI crop back to full-screen normalized coordinates.
    public static func mapROIRectToFullScreen(
        localRect: GazeContextCore.NormalizedRect,
        roi: GazeContextCore.NormalizedRect
    ) -> GazeContextCore.NormalizedRect {
        GazeContextCore.NormalizedRect(
            x: roi.x + localRect.x * roi.width,
            y: roi.y + localRect.y * roi.height,
            width: localRect.width * roi.width,
            height: localRect.height * roi.height
        )
    }

    public func detectTextBlocks(
        in image: CGImage,
        gazeHint: GazeContextCore.NormalizedPoint? = nil,
        appName: String? = nil,
        windowTitle: String? = nil
    ) throws -> [ScreenTextBlock] {
        guard let gaze = gazeHint else {
            let fallback = FullFrameVisionTextDetector(
                mode: mode,
                usesLanguageCorrection: usesLanguageCorrection,
                minimumTextHeight: minimumTextHeight * Float(roiHeightFraction),
                clusterConfig: clusterer.config
            )
            return try fallback.detectTextBlocks(in: image, gazeHint: nil, appName: appName, windowTitle: windowTitle)
        }

        let roi = Self.computeROIRect(
            around: gaze,
            widthFraction: roiWidthFraction,
            heightFraction: roiHeightFraction
        )

        let imgW = Double(image.width)
        let imgH = Double(image.height)
        let cropX = max(0, Int((roi.x * imgW).rounded(.down)))
        let cropY = max(0, Int((roi.y * imgH).rounded(.down)))
        let cropW = min(image.width - cropX, max(1, Int((roi.width * imgW).rounded())))
        let cropH = min(image.height - cropY, max(1, Int((roi.height * imgH).rounded())))

        let pixelCropRect = CGRect(x: cropX, y: cropY, width: cropW, height: cropH)
        guard let cropped = image.cropping(to: pixelCropRect) else {
            return []
        }

        // Use exact pixel-aligned ROI for precise coordinate mapping back to full screen.
        let exactROI = GazeContextCore.NormalizedRect(
            x: Double(cropX) / imgW,
            y: Double(cropY) / imgH,
            width: Double(cropW) / imgW,
            height: Double(cropH) / imgH
        )

        let localLines = try VisionOCRRunner.recognizeLines(
            in: cropped,
            mode: mode,
            usesLanguageCorrection: usesLanguageCorrection,
            minimumTextHeight: minimumTextHeight
        )

        let mappedLines = localLines.map { line in
            OCRLineObservation(
                boundingBox: Self.mapROIRectToFullScreen(localRect: line.boundingBox, roi: exactROI),
                text: line.text,
                confidence: line.confidence
            )
        }

        return clusterer.cluster(observations: mappedLines, appName: appName, windowTitle: windowTitle)
    }
}
