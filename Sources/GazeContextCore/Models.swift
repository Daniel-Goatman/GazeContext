import Foundation
import CoreGraphics

/// Normalized coordinate in display space: (0, 0) is top-left, (1, 1) is bottom-right.
public struct NormalizedPoint: Codable, Sendable, Equatable, Hashable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public func clamped() -> NormalizedPoint {
        NormalizedPoint(
            x: min(max(x, 0.0), 1.0),
            y: min(max(y, 0.0), 1.0)
        )
    }

    public func distance(to other: NormalizedPoint) -> Double {
        hypot(x - other.x, y - other.y)
    }

    public func toScreenPoint(displaySize: CGSize) -> CGPoint {
        CGPoint(x: x * displaySize.width, y: y * displaySize.height)
    }
}

/// Normalized rectangle in top-left origin display space (0..1).
public struct NormalizedRect: Codable, Sendable, Equatable, Hashable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public var minX: Double { x }
    public var minY: Double { y }
    public var maxX: Double { x + width }
    public var maxY: Double { y + height }
    public var area: Double { max(0, width) * max(0, height) }

    public var center: NormalizedPoint {
        NormalizedPoint(x: x + width * 0.5, y: y + height * 0.5)
    }

    public func contains(_ point: NormalizedPoint, padding: Double = 0.0) -> Bool {
        point.x >= (minX - padding) &&
        point.x <= (maxX + padding) &&
        point.y >= (minY - padding) &&
        point.y <= (maxY + padding)
    }

    /// Shortest Euclidean distance from a point to the rectangle boundary (0 if inside).
    public func distance(to point: NormalizedPoint) -> Double {
        let dx = max(minX - point.x, 0.0, point.x - maxX)
        let dy = max(minY - point.y, 0.0, point.y - maxY)
        return hypot(dx, dy)
    }

    public func intersection(_ other: NormalizedRect) -> NormalizedRect? {
        let ix0 = max(minX, other.minX)
        let iy0 = max(minY, other.minY)
        let ix1 = min(maxX, other.maxX)
        let iy1 = min(maxY, other.maxY)
        guard ix1 > ix0, iy1 > iy0 else { return nil }
        return NormalizedRect(x: ix0, y: iy0, width: ix1 - ix0, height: iy1 - iy0)
    }

    public func union(_ other: NormalizedRect) -> NormalizedRect {
        let ux0 = min(minX, other.minX)
        let uy0 = min(minY, other.minY)
        let ux1 = max(maxX, other.maxX)
        let uy1 = max(maxY, other.maxY)
        return NormalizedRect(x: ux0, y: uy0, width: ux1 - ux0, height: uy1 - uy0)
    }

    public func iou(with other: NormalizedRect) -> Double {
        guard let inter = intersection(other) else { return 0.0 }
        let unionArea = area + other.area - inter.area
        guard unionArea > 0 else { return 0.0 }
        return inter.area / unionArea
    }

    /// Convert to AppKit screen coordinates (bottom-left origin) for a given screen frame.
    public func toAppKitRect(screenFrame: CGRect) -> CGRect {
        let rectX = screenFrame.origin.x + x * screenFrame.width
        let rectW = width * screenFrame.width
        let rectH = height * screenFrame.height
        let rectY = screenFrame.origin.y + (1.0 - (y + height)) * screenFrame.height
        return CGRect(x: rectX, y: rectY, width: rectW, height: rectH)
    }

    /// Convert from Apple Vision normalized coordinates (bottom-left origin) to top-left origin.
    public static func fromVisionRect(_ rect: CGRect) -> NormalizedRect {
        NormalizedRect(
            x: Double(rect.origin.x),
            y: Double(1.0 - rect.origin.y - rect.size.height),
            width: Double(rect.size.width),
            height: Double(rect.size.height)
        )
    }
}

/// Source backend used to produce a gaze sample.
public enum GazeSource: String, Codable, Sendable, Equatable {
    case eyeAndPose
    case noseFallback
    case hybridBlended
    case externalWorker
    case simulated
}

/// A single timestamped gaze prediction in normalized screen coordinates.
public struct GazeSample: Codable, Sendable, Equatable {
    public var timestamp: TimeInterval
    public var point: NormalizedPoint
    public var confidence: Double
    public var source: GazeSource
    public var isBlinking: Bool

    public init(
        timestamp: TimeInterval,
        point: NormalizedPoint,
        confidence: Double,
        source: GazeSource,
        isBlinking: Bool = false
    ) {
        self.timestamp = timestamp
        self.point = point
        self.confidence = confidence
        self.source = source
        self.isBlinking = isBlinking
    }
}

/// A detected logical text region on screen (paragraph, code block, terminal block, UI card).
public struct ScreenTextBlock: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var boundingBox: NormalizedRect
    public var text: String
    public var confidence: Double
    public var appName: String?
    public var windowTitle: String?
    public var lineCount: Int

    public init(
        id: String,
        boundingBox: NormalizedRect,
        text: String,
        confidence: Double,
        appName: String? = nil,
        windowTitle: String? = nil,
        lineCount: Int = 1
    ) {
        self.id = id
        self.boundingBox = boundingBox
        self.text = text
        self.confidence = confidence
        self.appName = appName
        self.windowTitle = windowTitle
        self.lineCount = lineCount
    }
}

/// Result emitted by the dwell stabilizer on each update tick.
public struct LockedTargetState: Codable, Sendable, Equatable {
    public var timestamp: TimeInterval
    public var lockedBlock: ScreenTextBlock?
    public var stabilityScore: Double
    public var dwellDuration: TimeInterval
    public var didTransition: Bool

    public init(
        timestamp: TimeInterval,
        lockedBlock: ScreenTextBlock?,
        stabilityScore: Double,
        dwellDuration: TimeInterval,
        didTransition: Bool
    ) {
        self.timestamp = timestamp
        self.lockedBlock = lockedBlock
        self.stabilityScore = stabilityScore
        self.dwellDuration = dwellDuration
        self.didTransition = didTransition
    }
}

/// A timestamped dictation segment produced by Parakeet.
public struct TranscriptSegment: Codable, Sendable, Equatable {
    public var startTime: TimeInterval
    public var endTime: TimeInterval
    public var text: String
    public var contextRefID: String?

    public init(
        startTime: TimeInterval,
        endTime: TimeInterval,
        text: String,
        contextRefID: String? = nil
    ) {
        self.startTime = startTime
        self.endTime = endTime
        self.text = text
        self.contextRefID = contextRefID
    }
}
