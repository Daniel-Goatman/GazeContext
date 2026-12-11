import Foundation
import CoreImage
import CoreVideo
import ImageIO
import UniformTypeIdentifiers
@preconcurrency import AVFoundation

/// Captures webcam frames via native macOS `AVCaptureSession` without exclusive device locking,
/// allowing GazeContext to share the built-in FaceTime camera concurrently alongside meeting apps
/// (Zoom, Google Meet, Safari, Slack, Teams).
///
/// Encodes each frame as a lightweight JPEG (<= 960px wide, ~18–25 KB) and delivers it via
/// `onJPEGFrame` so `ExternalGazeWorkerClient` can pipe it to `gaze_mediapipe_worker.py --stdin-jpeg`.
public final class SharedCameraFrameFeeder: NSObject, @unchecked Sendable {
    public let maxFPS: Double
    public let maxWidth: Int
    public let jpegQuality: Double

    private let captureQueue = DispatchQueue(label: "com.gazecontext.sharedcamera.capture", qos: .userInteractive)
    private let stateLock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var session: AVCaptureSession?
    private var onJPEGFrame: (@Sendable (Data) -> Void)?
    private var lastFrameTimestamp: TimeInterval = 0.0
    private var isRunningStorage = false

    public init(maxFPS: Double = 28.0, maxWidth: Int = 960, jpegQuality: Double = 0.72) {
        self.maxFPS = max(1.0, min(maxFPS, 60.0))
        self.maxWidth = max(320, maxWidth)
        self.jpegQuality = max(0.3, min(jpegQuality, 0.95))
        super.init()
    }

    deinit {
        stop()
    }

    public var isRunning: Bool {
        stateLock.withLock { isRunningStorage }
    }

    /// Starts the shared `AVCaptureSession` and streams JPEG frames to `onFrame`.
    public func start(
        requestPermission: Bool = true,
        onFrame: @escaping @Sendable (Data) -> Void
    ) async throws {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            break
        case .notDetermined:
            if requestPermission {
                let granted = await AVCaptureDevice.requestAccess(for: .video)
                if !granted { throw VisionCaptureError.cameraPermissionDenied }
            } else {
                throw VisionCaptureError.cameraPermissionDenied
            }
        case .denied:
            throw VisionCaptureError.cameraPermissionDenied
        case .restricted:
            throw VisionCaptureError.cameraPermissionRestricted
        @unknown default:
            throw VisionCaptureError.cameraPermissionDenied
        }

        // Prefer the built-in FaceTime HD camera over virtual/Continuity cameras.
        let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .unspecified)
            ?? AVCaptureDevice.default(for: .video)
        guard let device else {
            throw VisionCaptureError.cameraUnavailable
        }

        stop()

        let captureSession = AVCaptureSession()
        captureSession.beginConfiguration()
        // Use `.high` / default shared session preset without calling `device.lockForConfiguration()`
        // so macOS AVFoundation multiplexes the camera cleanly with active meeting apps.
        if captureSession.canSetSessionPreset(.hd1280x720) {
            captureSession.sessionPreset = .hd1280x720
        }

        let input: AVCaptureDeviceInput
        do {
            input = try AVCaptureDeviceInput(device: device)
        } catch {
            captureSession.commitConfiguration()
            throw VisionCaptureError.sessionConfigurationFailed(error.localizedDescription)
        }

        guard captureSession.canAddInput(input) else {
            captureSession.commitConfiguration()
            throw VisionCaptureError.sessionConfigurationFailed("Cannot add video device input.")
        }
        captureSession.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.setSampleBufferDelegate(self, queue: captureQueue)

        guard captureSession.canAddOutput(output) else {
            captureSession.commitConfiguration()
            throw VisionCaptureError.sessionConfigurationFailed("Cannot add video data output.")
        }
        captureSession.addOutput(output)
        captureSession.commitConfiguration()

        stateLock.withLock {
            self.session = captureSession
            self.onJPEGFrame = onFrame
            self.lastFrameTimestamp = 0.0
            self.isRunningStorage = true
        }

        captureQueue.async {
            captureSession.startRunning()
        }
    }

    public func stop() {
        let activeSession: AVCaptureSession? = stateLock.withLock {
            let s = self.session
            self.session = nil
            self.onJPEGFrame = nil
            self.isRunningStorage = false
            return s
        }
        if let activeSession {
            captureQueue.async {
                if activeSession.isRunning {
                    activeSession.stopRunning()
                }
            }
        }
    }

    private func encodeJPEG(from pixelBuffer: CVPixelBuffer) -> Data? {
        var ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = ciImage.extent
        if Int(extent.width) > maxWidth, extent.width > 0 {
            let scale = CGFloat(maxWidth) / extent.width
            ciImage = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }

        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
            return nil
        }

        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            data as CFMutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: jpegQuality
        ]
        CGImageDestinationAddImage(dest, cgImage, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            return nil
        }
        return data as Data
    }
}

extension SharedCameraFrameFeeder: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let now = ProcessInfo.processInfo.systemUptime
        let minInterval = 1.0 / maxFPS

        let handler: (@Sendable (Data) -> Void)? = stateLock.withLock {
            guard isRunningStorage, (now - lastFrameTimestamp) >= minInterval else {
                return nil
            }
            lastFrameTimestamp = now
            return onJPEGFrame
        }

        guard let handler, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        if let jpegData = encodeJPEG(from: pixelBuffer) {
            handler(jpegData)
        }
    }
}
