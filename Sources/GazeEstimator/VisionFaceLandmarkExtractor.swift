import Foundation
import CoreVideo
import CoreGraphics
import GazeContextCore

#if canImport(AVFoundation) && canImport(Vision)
@preconcurrency import AVFoundation
@preconcurrency import Vision

/// Errors surfaced by `VisionFaceLandmarkExtractor` when starting live webcam capture.
public enum VisionCaptureError: Error, Sendable, Equatable {
    case cameraPermissionDenied
    case cameraPermissionRestricted
    case cameraUnavailable
    case sessionConfigurationFailed(String)
}

/// Live webcam + Apple Vision face/eye landmark extractor.
///
/// Uses `VNDetectFaceLandmarksRequest` on incoming `CVPixelBuffer` frames from an
/// `AVCaptureSession` (front/default webcam) and degrades gracefully if camera permission
/// has not yet been granted.
public final class VisionFaceLandmarkExtractor: NSObject, @unchecked Sendable {
    private let captureQueue = DispatchQueue(label: "com.gazecontext.vision.capture", qos: .userInteractive)
    private let stateLock = NSLock()
    private var captureSession: AVCaptureSession?
    private var continuation: AsyncStream<FaceLandmarkFeatures>.Continuation?
    private var isRunning = false
    private let orientation: CGImagePropertyOrientation

    public init(orientation: CGImagePropertyOrientation = .upMirrored) {
        self.orientation = orientation
        super.init()
    }

    deinit {
        stop()
    }

    /// Current macOS camera authorization status without triggering a system prompt.
    public static func authorizationStatus() -> AVAuthorizationStatus {
        AVCaptureDevice.authorizationStatus(for: .video)
    }

    /// Requests camera access asynchronously if not determined, returning whether access is granted.
    public static func requestCameraAccessIfNeeded() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            return true
        case .notDetermined:
            return await AVCaptureDevice.requestAccess(for: .video)
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
    }

    /// Starts the webcam capture session and returns an `AsyncStream` of extracted `FaceLandmarkFeatures`.
    /// Throws `VisionCaptureError` cleanly if camera permission is denied/restricted or no camera exists.
    public func startStream(requestPermission: Bool = false) async throws -> AsyncStream<FaceLandmarkFeatures> {
        let status = Self.authorizationStatus()
        switch status {
        case .authorized:
            break
        case .notDetermined:
            if requestPermission {
                let granted = await Self.requestCameraAccessIfNeeded()
                if !granted {
                    throw VisionCaptureError.cameraPermissionDenied
                }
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

        guard let device = AVCaptureDevice.default(for: .video) else {
            throw VisionCaptureError.cameraUnavailable
        }

        let session = AVCaptureSession()
        session.beginConfiguration()
        if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }

        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else {
                session.commitConfiguration()
                throw VisionCaptureError.sessionConfigurationFailed("Unable to attach video input.")
            }
            session.addInput(input)
        } catch let error as VisionCaptureError {
            throw error
        } catch {
            session.commitConfiguration()
            throw VisionCaptureError.sessionConfigurationFailed(error.localizedDescription)
        }

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ]
        output.setSampleBufferDelegate(self, queue: captureQueue)

        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            throw VisionCaptureError.sessionConfigurationFailed("Unable to attach video data output.")
        }
        session.addOutput(output)
        session.commitConfiguration()

        let stream = AsyncStream<FaceLandmarkFeatures>(bufferingPolicy: .bufferingNewest(4)) { continuation in
            self.stateLock.lock()
            self.continuation?.finish()
            self.continuation = continuation
            self.captureSession = session
            self.isRunning = true
            self.stateLock.unlock()

            continuation.onTermination = { [weak self] _ in
                self?.stop()
            }
        }

        captureQueue.async {
            session.startRunning()
        }

        return stream
    }

    /// Stops any active capture session and finishes the output stream.
    public func stop() {
        stateLock.lock()
        let session = captureSession
        let cont = continuation
        captureSession = nil
        continuation = nil
        isRunning = false
        stateLock.unlock()

        cont?.finish()
        if let session {
            captureQueue.async {
                if session.isRunning {
                    session.stopRunning()
                }
            }
        }
    }

    /// Runs `VNDetectFaceLandmarksRequest` synchronously on a single `CVPixelBuffer`.
    public static func extractFeatures(
        from pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        orientation: CGImagePropertyOrientation = .upMirrored
    ) throws -> FaceLandmarkFeatures? {
        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        try handler.perform([request])

        guard let observations = request.results, !observations.isEmpty else {
            return nil
        }

        // Select the largest / most prominent face in the frame.
        guard let primaryFace = observations.max(by: { lhs, rhs in
            (lhs.boundingBox.width * lhs.boundingBox.height) < (rhs.boundingBox.width * rhs.boundingBox.height)
        }) else {
            return nil
        }

        return extractFeatures(from: primaryFace, timestamp: timestamp)
    }

    /// Converts a `VNFaceObservation` (with landmarks) into `FaceLandmarkFeatures`.
    public static func extractFeatures(
        from observation: VNFaceObservation,
        timestamp: TimeInterval
    ) -> FaceLandmarkFeatures? {
        guard let landmarks = observation.landmarks else {
            return nil
        }

        let faceRect = GazeContextCore.NormalizedRect.fromVisionRect(observation.boundingBox)
        let faceCenter = faceRect.center
        let faceScale = sqrt(max(0.0, faceRect.area))
        let faceConfidence = Double(observation.confidence)

        let roll = observation.roll?.doubleValue ?? 0.0

        // Nose tip in face-local (bottom-left origin) and camera frame (top-left origin).
        let noseLocal: CGPoint
        let noseTip: GazeContextCore.NormalizedPoint
        if let nosePoints = landmarks.noseCrest?.normalizedPoints, !nosePoints.isEmpty {
            noseLocal = nosePoints.last!
            noseTip = convertFaceLocalToCameraTopLeft(noseLocal, faceBoundingBox: observation.boundingBox)
        } else if let nosePoints = landmarks.nose?.normalizedPoints, !nosePoints.isEmpty {
            noseLocal = meanPoint(nosePoints)
            noseTip = convertFaceLocalToCameraTopLeft(noseLocal, faceBoundingBox: observation.boundingBox)
        } else {
            noseLocal = CGPoint(x: 0.5, y: 0.5)
            noseTip = faceCenter
        }

        // Compute continuous, translation- & scale-invariant geometric yaw and pitch from
        // face-local landmarks (Vision's built-in `observation.yaw` is quantized to 0 for front faces).
        let yaw: Double
        let pitch: Double
        if let leftPts = landmarks.leftEye?.normalizedPoints, !leftPts.isEmpty,
           let rightPts = landmarks.rightEye?.normalizedPoints, !rightPts.isEmpty {
            let leftCenter = meanPoint(leftPts)
            let rightCenter = meanPoint(rightPts)
            let eyeMid = CGPoint(x: (leftCenter.x + rightCenter.x) * 0.5, y: (leftCenter.y + rightCenter.y) * 0.5)
            let interOcular = max(hypot(Double(rightCenter.x - leftCenter.x), Double(rightCenter.y - leftCenter.y)), 0.05)

            // Horizontal nose offset relative to eye midpoint, normalized by inter-ocular distance.
            yaw = Double(noseLocal.x - eyeMid.x) / interOcular

            // Vertical nose position relative to eye-to-mouth span (or inter-ocular distance).
            if let lipPts = landmarks.outerLips?.normalizedPoints, !lipPts.isEmpty {
                let mouthCenter = meanPoint(lipPts)
                let eyeToMouth = max(Double(eyeMid.y - mouthCenter.y), 0.05)
                // Higher when tilting head down, lower when tilting head up.
                pitch = Double(eyeMid.y - noseLocal.y) / eyeToMouth
            } else {
                pitch = Double(eyeMid.y - noseLocal.y) / interOcular
            }
        } else {
            yaw = observation.yaw?.doubleValue ?? 0.0
            pitch = observation.pitch?.doubleValue ?? ((noseTip.y - faceCenter.y) * 2.5)
        }

        // Compute left & right pupil normalized offsets and eye aspect ratios (openness).
        let leftEyeMetrics = computeEyeMetrics(eyeRegion: landmarks.leftEye, pupilRegion: landmarks.leftPupil)
        let rightEyeMetrics = computeEyeMetrics(eyeRegion: landmarks.rightEye, pupilRegion: landmarks.rightPupil)

        let openness = (leftEyeMetrics.openness + rightEyeMetrics.openness) * 0.5
        let pupilConfidence: Double
        if leftEyeMetrics.hasPupil && rightEyeMetrics.hasPupil {
            pupilConfidence = min(1.0, faceConfidence * (openness > 0.25 ? 0.95 : 0.15))
        } else if leftEyeMetrics.hasPupil || rightEyeMetrics.hasPupil {
            pupilConfidence = min(1.0, faceConfidence * 0.5)
        } else {
            pupilConfidence = 0.0
        }

        return FaceLandmarkFeatures(
            timestamp: timestamp,
            leftPupilOffset: leftEyeMetrics.pupilOffset,
            rightPupilOffset: rightEyeMetrics.pupilOffset,
            eyeOpenness: max(0.0, min(1.0, openness)),
            leftEyeOpenness: max(0.0, min(1.0, leftEyeMetrics.openness)),
            rightEyeOpenness: max(0.0, min(1.0, rightEyeMetrics.openness)),
            noseTip: noseTip.clamped(),
            faceCenter: faceCenter.clamped(),
            faceScale: faceScale,
            yaw: yaw,
            pitch: pitch,
            roll: roll,
            pupilConfidence: pupilConfidence,
            faceConfidence: faceConfidence
        )
    }

    private struct EyeMetrics {
        let pupilOffset: GazeContextCore.NormalizedPoint
        let openness: Double
        let hasPupil: Bool
    }

    private static func computeEyeMetrics(
        eyeRegion: VNFaceLandmarkRegion2D?,
        pupilRegion: VNFaceLandmarkRegion2D?
    ) -> EyeMetrics {
        guard let eyePoints = eyeRegion?.normalizedPoints, eyePoints.count >= 4 else {
            return EyeMetrics(pupilOffset: GazeContextCore.NormalizedPoint(x: 0.5, y: 0.5), openness: 0.0, hasPupil: false)
        }

        var minX = Double.greatestFiniteMagnitude
        var maxX = -Double.greatestFiniteMagnitude
        var minY = Double.greatestFiniteMagnitude
        var maxY = -Double.greatestFiniteMagnitude

        for pt in eyePoints {
            minX = min(minX, Double(pt.x))
            maxX = max(maxX, Double(pt.x))
            minY = min(minY, Double(pt.y))
            maxY = max(maxY, Double(pt.y))
        }

        let width = max(maxX - minX, 1e-5)
        let height = max(maxY - minY, 1e-5)
        // Typical open-eye height/width aspect ratio is ~0.28..0.38; closed eye is <0.08.
        let aspectRatio = height / width
        let normalizedOpenness = max(0.0, min(1.0, (aspectRatio - 0.06) / 0.28))

        guard let pupilPoints = pupilRegion?.normalizedPoints, !pupilPoints.isEmpty else {
            return EyeMetrics(pupilOffset: GazeContextCore.NormalizedPoint(x: 0.5, y: 0.5), openness: normalizedOpenness, hasPupil: false)
        }

        let pupilCenter = meanPoint(pupilPoints)
        // Vision face-local coordinates have bottom-left origin; flip Y to top-left origin.
        let normX = (Double(pupilCenter.x) - minX) / width
        let normY = 1.0 - ((Double(pupilCenter.y) - minY) / height)

        return EyeMetrics(
            pupilOffset: GazeContextCore.NormalizedPoint(x: normX, y: normY).clamped(),
            openness: normalizedOpenness,
            hasPupil: true
        )
    }

    private static func meanPoint(_ points: [CGPoint]) -> CGPoint {
        guard !points.isEmpty else { return .zero }
        var sx: CGFloat = 0
        var sy: CGFloat = 0
        for p in points {
            sx += p.x
            sy += p.y
        }
        let count = CGFloat(points.count)
        return CGPoint(x: sx / count, y: sy / count)
    }

    private static func convertFaceLocalToCameraTopLeft(_ localPoint: CGPoint, faceBoundingBox: CGRect) -> GazeContextCore.NormalizedPoint {
        let visionX = faceBoundingBox.origin.x + localPoint.x * faceBoundingBox.size.width
        let visionY = faceBoundingBox.origin.y + localPoint.y * faceBoundingBox.size.height
        return GazeContextCore.NormalizedPoint(x: Double(visionX), y: Double(1.0 - visionY))
    }
}

extension VisionFaceLandmarkExtractor: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let timestamp = pts.isValid ? CMTimeGetSeconds(pts) : Date().timeIntervalSince1970

        if let features = try? Self.extractFeatures(from: pixelBuffer, timestamp: timestamp, orientation: orientation) {
            stateLock.lock()
            let cont = continuation
            stateLock.unlock()
            cont?.yield(features)
        }
    }
}
#endif
