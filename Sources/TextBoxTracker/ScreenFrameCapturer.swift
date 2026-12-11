import Foundation
import CoreGraphics
import CoreImage
import CoreMedia
import AppKit
import ImageIO
import UniformTypeIdentifiers
@preconcurrency import ScreenCaptureKit
import GazeContextCore

/// A captured display frame along with active application/window metadata.
public struct CapturedScreenFrame: @unchecked Sendable {
    public let image: CGImage
    public let timestamp: TimeInterval
    public let appName: String?
    public let windowTitle: String?
    public let displaySize: CGSize

    public init(
        image: CGImage,
        timestamp: TimeInterval,
        appName: String?,
        windowTitle: String?,
        displaySize: CGSize
    ) {
        self.image = image
        self.timestamp = timestamp
        self.appName = appName
        self.windowTitle = windowTitle
        self.displaySize = displaySize
    }
}

public enum ScreenFrameCapturerError: Error, Sendable {
    case noDisplayAvailable
    case noFrameCapturedYet
    case cropFailed
    case pngEncodingFailed
}

/// Clean `ScreenCaptureKit` (`SCStream`) wrapper capturing display frames at configurable FPS
/// (default 4 FPS) as `CGImage` + active app/window metadata, plus cropping and PNG export helpers.
public final class ScreenFrameCapturer: NSObject, @unchecked Sendable {
    public let targetFPS: Double
    public var onFrame: (@Sendable (CapturedScreenFrame) -> Void)?

    private let stateLock = NSLock()
    private let sampleQueue = DispatchQueue(label: "com.gazecontext.screencapture.samples", qos: .userInitiated)
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var stream: SCStream?
    private var latestFrameStorage: CapturedScreenFrame?
    private var isRunningStorage: Bool = false

    public init(targetFPS: Double = 4.0) {
        self.targetFPS = max(0.5, min(targetFPS, 60.0))
        super.init()
    }

    public var isRunning: Bool {
        stateLock.withLock { isRunningStorage }
    }

    public var latestFrame: CapturedScreenFrame? {
        stateLock.withLock { latestFrameStorage }
    }

    /// Starts capturing the primary display (or a display matching `displayID`).
    public func start(displayID: CGDirectDisplayID? = nil) async throws {
        let alreadyRunning = stateLock.withLock { isRunningStorage }
        if alreadyRunning { return }

        let shareableContent = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let targetDisplay: SCDisplay?
        if let requestedID = displayID {
            targetDisplay = shareableContent.displays.first(where: { $0.displayID == requestedID })
                ?? shareableContent.displays.first
        } else {
            let mainID = CGMainDisplayID()
            targetDisplay = shareableContent.displays.first(where: { $0.displayID == mainID })
                ?? shareableContent.displays.first
        }

        guard let display = targetDisplay else {
            throw ScreenFrameCapturerError.noDisplayAvailable
        }

        // Exclude GazeContext's own floating overlay windows so live brackets/reticle dots
        // never pollute Vision OCR or wink-to-screenshot captures.
        let myPID = ProcessInfo.processInfo.processIdentifier
        let ownWindows = shareableContent.windows.filter {
            $0.owningApplication?.processID == myPID
        }
        let filter = SCContentFilter(display: display, excludingWindows: ownWindows)
        let config = SCStreamConfiguration()
        // Cap capture dimensions to 1920px wide (1x logical resolution) so Vision OCR stays fast
        // on Retina/4K displays without losing text legibility.
        let maxWidth = 1920
        if display.width > maxWidth {
            let scale = Double(maxWidth) / Double(display.width)
            config.width = maxWidth
            config.height = max(1, Int((Double(display.height) * scale).rounded()))
        } else {
            config.width = display.width
            config.height = display.height
        }
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.showsCursor = false
        config.queueDepth = 3
        let timescale: CMTimeScale = 600
        let intervalValue = CMTimeValue(max(1.0, (Double(timescale) / targetFPS).rounded()))
        config.minimumFrameInterval = CMTime(value: intervalValue, timescale: timescale)

        let newStream = SCStream(filter: filter, configuration: config, delegate: nil)
        try newStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: sampleQueue)
        try await newStream.startCapture()

        stateLock.withLock {
            self.stream = newStream
            self.isRunningStorage = true
        }
    }

    /// Stops capturing display frames.
    public func stop() async {
        let activeStream = stateLock.withLock { () -> SCStream? in
            let current = self.stream
            self.stream = nil
            self.isRunningStorage = false
            return current
        }

        if let activeStream {
            try? await activeStream.stopCapture()
        }
    }

    /// Crops a `NormalizedRect` (top-left origin) out of a `CGImage`.
    public static func crop(image: CGImage, normalizedRect: NormalizedRect, padding: Double = 0.0) -> CGImage? {
        let x0 = min(max(normalizedRect.minX - padding, 0.0), 1.0)
        let y0 = min(max(normalizedRect.minY - padding, 0.0), 1.0)
        let x1 = min(max(normalizedRect.maxX + padding, 0.0), 1.0)
        let y1 = min(max(normalizedRect.maxY + padding, 0.0), 1.0)
        guard x1 > x0, y1 > y0 else { return nil }

        let imgW = Double(image.width)
        let imgH = Double(image.height)
        let pixelX = max(0, Int((x0 * imgW).rounded(.down)))
        let pixelY = max(0, Int((y0 * imgH).rounded(.down)))
        let pixelW = min(image.width - pixelX, max(1, Int(((x1 - x0) * imgW).rounded())))
        let pixelH = min(image.height - pixelY, max(1, Int(((y1 - y0) * imgH).rounded())))

        return image.cropping(to: CGRect(x: pixelX, y: pixelY, width: pixelW, height: pixelH))
    }

    /// Encodes a `CGImage` as PNG `Data` in memory (for clipboard export and disk persistence).
    public static func encodePNGData(image: CGImage) throws -> Data {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data as CFMutableData,
            UTType.png.identifier as CFString,
            1,
            nil
        ) else {
            throw ScreenFrameCapturerError.pngEncodingFailed
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ScreenFrameCapturerError.pngEncodingFailed
        }
        return data as Data
    }

    /// Saves a `CGImage` to disk as a PNG file.
    public static func savePNG(image: CGImage, to url: URL) throws {
        let directory = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        guard let destination = CGImageDestinationCreateWithURL(
            url as CFURL,
            UTType.png.identifier as CFString,
            1,
            nil
        ) else {
            throw ScreenFrameCapturerError.pngEncodingFailed
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ScreenFrameCapturerError.pngEncodingFailed
        }
    }

    /// Crops a `NormalizedRect` from the latest captured screen frame and saves it as PNG.
    @discardableResult
    public func cropAndSaveLatest(
        normalizedRect: NormalizedRect,
        padding: Double = 0.01,
        to url: URL
    ) throws -> URL {
        guard let frame = latestFrame else {
            throw ScreenFrameCapturerError.noFrameCapturedYet
        }
        guard let cropped = Self.crop(image: frame.image, normalizedRect: normalizedRect, padding: padding) else {
            throw ScreenFrameCapturerError.cropFailed
        }
        try Self.savePNG(image: cropped, to: url)
        return url
    }

    /// Queries the frontmost application name and its frontmost on-screen window title.
    public static func queryActiveWindowMetadata() -> (appName: String?, windowTitle: String?) {
        let frontApp = NSWorkspace.shared.frontmostApplication
        let appName = frontApp?.localizedName
        let pid = frontApp?.processIdentifier

        guard let pid,
              let windowInfoList = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return (appName, nil)
        }

        for info in windowInfoList {
            guard let ownerPID = info[kCGWindowOwnerPID as String] as? pid_t,
                  ownerPID == pid,
                  let layer = info[kCGWindowLayer as String] as? Int,
                  layer == 0 else {
                continue
            }
            if let title = info[kCGWindowName as String] as? String, !title.isEmpty {
                return (appName, title)
            }
        }
        return (appName, nil)
    }

    /// Metadata and display-normalized bounds for an on-screen application window.
    public struct WindowRegionInfo: Sendable, Equatable {
        public let appName: String?
        public let windowTitle: String?
        public let normalizedRect: NormalizedRect

        public init(appName: String?, windowTitle: String?, normalizedRect: NormalizedRect) {
            self.appName = appName
            self.windowTitle = windowTitle
            self.normalizedRect = normalizedRect
        }
    }

    /// Finds the topmost on-screen standard window (excluding GazeContext itself) that contains
    /// `normalizedPoint`, or falls back to the frontmost application's primary window.
    public static func queryWindowUnder(
        normalizedPoint: NormalizedPoint,
        displayID: CGDirectDisplayID = CGMainDisplayID()
    ) -> WindowRegionInfo? {
        let displayBounds = CGDisplayBounds(displayID)
        guard displayBounds.width > 1, displayBounds.height > 1 else { return nil }

        guard let windowInfoList = CGWindowListCopyWindowInfo(
            [.optionOnScreenOnly, .excludeDesktopElements],
            kCGNullWindowID
        ) as? [[String: Any]] else {
            return nil
        }

        let myPID = ProcessInfo.processInfo.processIdentifier
        let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
        var frontmostFallback: WindowRegionInfo?

        for info in windowInfoList {
            guard let ownerPID = info[kCGWindowOwnerPID as String] as? pid_t,
                  ownerPID != myPID,
                  let layer = info[kCGWindowLayer as String] as? Int,
                  layer == 0,
                  let boundsDict = info[kCGWindowBounds as String] as? NSDictionary,
                  let rawBounds = CGRect(dictionaryRepresentation: boundsDict) else {
                continue
            }

            // Skip tiny utility/status windows.
            guard rawBounds.width >= 80, rawBounds.height >= 60 else { continue }

            // Intersect with target display and normalize to top-left [0, 1].
            let clipped = rawBounds.intersection(displayBounds)
            guard !clipped.isNull, clipped.width >= 60, clipped.height >= 50 else { continue }

            let normRect = NormalizedRect(
                x: Double((clipped.origin.x - displayBounds.origin.x) / displayBounds.width),
                y: Double((clipped.origin.y - displayBounds.origin.y) / displayBounds.height),
                width: Double(clipped.width / displayBounds.width),
                height: Double(clipped.height / displayBounds.height)
            )

            let appName = info[kCGWindowOwnerName as String] as? String
            let windowTitle = info[kCGWindowName as String] as? String
            let region = WindowRegionInfo(
                appName: appName,
                windowTitle: (windowTitle?.isEmpty == false) ? windowTitle : nil,
                normalizedRect: normRect
            )

            if normRect.contains(normalizedPoint) {
                return region
            }
            if frontmostFallback == nil, let frontPID, ownerPID == frontPID {
                frontmostFallback = region
            }
        }

        return frontmostFallback
    }
}

extension ScreenFrameCapturer: SCStreamOutput {
    public func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen,
              CMSampleBufferIsValid(sampleBuffer),
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else { return }

        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: CGRect(x: 0, y: 0, width: width, height: height)) else {
            return
        }

        let metadata = Self.queryActiveWindowMetadata()
        let frame = CapturedScreenFrame(
            image: cgImage,
            timestamp: Date().timeIntervalSinceReferenceDate,
            appName: metadata.appName,
            windowTitle: metadata.windowTitle,
            displaySize: CGSize(width: width, height: height)
        )

        let callback: (@Sendable (CapturedScreenFrame) -> Void)? = stateLock.withLock {
            self.latestFrameStorage = frame
            return self.onFrame
        }
        callback?(frame)
    }
}
