import Foundation
import GazeContextCore

/// Errors thrown by `ExternalGazeWorkerClient`.
public enum ExternalGazeWorkerError: Error, Sendable {
    case launchFailed(String)
    case processExitedWithError(code: Int32, stderr: String)
    case malformedSampleLine(String)
}

/// Configuration for spawning an external gaze worker process (such as `python/gaze_mediapipe_worker.py`).
public struct ExternalGazeWorkerConfig: Sendable, Equatable {
    public var executablePath: String
    public var arguments: [String]
    public var workingDirectory: String?
    public var environment: [String: String]?

    public init(
        executablePath: String = "/usr/bin/env",
        arguments: [String],
        workingDirectory: String? = nil,
        environment: [String: String]? = nil
    ) {
        self.executablePath = executablePath
        self.arguments = arguments
        self.workingDirectory = workingDirectory
        self.environment = environment
    }

    /// Convenience configuration for launching the bundled `python/gaze_mediapipe_worker.py` script.
    public static func pythonMediaPipeWorker(
        scriptPath: String,
        simulate: Bool = false,
        maxFrames: Int? = nil,
        fps: Double = 30.0
    ) -> ExternalGazeWorkerConfig {
        var args = ["python3", "-u", scriptPath, "--fps", String(fps)]
        if simulate {
            args.append("--simulate")
        }
        if let maxFrames {
            args.append(contentsOf: ["--frames", String(maxFrames)])
        }
        return ExternalGazeWorkerConfig(executablePath: "/usr/bin/env", arguments: args)
    }
}

/// Extended frame decoded from `python/gaze_mediapipe_worker.py` JSONL lines,
/// carrying both the ready-to-use `GazeSample` and raw 3D ray intersection coordinates (in cm)
/// for fast 5-point affine calibration.
public struct ExternalGazeDetailedFrame: Codable, Sendable, Equatable {
    public var timestamp: TimeInterval
    public var point: NormalizedPoint
    public var rawPoint: NormalizedPoint?
    public var onScreen: Bool?
    public var confidence: Double
    public var source: GazeSource
    public var isBlinking: Bool
    public var ray: NormalizedPoint?
    public var eyeOffset: NormalizedPoint?
    public var blinkLeft: Double?
    public var blinkRight: Double?
    /// Raw geometric Eye Aspect Ratio (EAR) from MediaPipe 478-point face landmarks.
    /// Typically ~0.26–0.32 when open and <0.14 when closed, with minimal cross-eye coupling.
    public var earLeft: Double?
    public var earRight: Double?

    /// Converts a raw geometric EAR value into normalized `0...1` eye openness compatible with
    /// `WinkDetector`'s adaptive baseline (`ear / 0.35`, clamped to `0...1`).
    public static func normalizedOpenness(fromEAR ear: Double) -> Double {
        min(max(ear / 0.35, 0.0), 1.0)
    }

    /// Preferred per-eye normalized `0...1` openness: uses geometric EAR when present and falls
    /// back to MediaPipe `1.0 - blinkLeft/Right` blendshapes only when EAR is absent.
    public var resolvedEyeOpenness: (left: Double, right: Double)? {
        if let earL = earLeft, let earR = earRight {
            return (
                left: Self.normalizedOpenness(fromEAR: earL),
                right: Self.normalizedOpenness(fromEAR: earR)
            )
        }
        if let blinkL = blinkLeft, let blinkR = blinkRight {
            return (
                left: min(max(1.0 - blinkL, 0.0), 1.0),
                right: min(max(1.0 - blinkR, 0.0), 1.0)
            )
        }
        return nil
    }

    public var gazeSample: GazeSample {
        GazeSample(
            timestamp: timestamp,
            point: point.clamped(),
            confidence: confidence,
            source: source,
            isBlinking: isBlinking
        )
    }
}

/// Spawns an external gaze estimation worker and streams decoded `GazeSample` JSONL lines from stdout.
public final class ExternalGazeWorkerClient: @unchecked Sendable {
    public let config: ExternalGazeWorkerConfig
    private let lock = NSLock()
    private let stdinWriteQueue = DispatchQueue(label: "com.gazecontext.gazeworker.stdin", qos: .userInitiated)
    private var process: Process?
    private var stdinPipe: Pipe?
    private var isStdinWriteInFlight = false
    private var pendingLatestJPEG: Data?

    public init(config: ExternalGazeWorkerConfig) {
        self.config = config
    }

    deinit {
        stop()
    }

    /// Writes a 4-byte big-endian length-prefixed JPEG frame to the running worker's stdin
    /// using a single-slot latest-frame mailbox (drops stale frames if MediaPipe is busy so
    /// latency stays constant O(1) regardless of session duration).
    public func sendLengthPrefixedFrame(_ jpegData: Data) {
        guard !jpegData.isEmpty else { return }
        let shouldSchedule: Bool = lock.withLock {
            guard let proc = self.process, proc.isRunning, self.stdinPipe != nil else {
                return false
            }
            self.pendingLatestJPEG = jpegData
            if self.isStdinWriteInFlight {
                return false
            }
            self.isStdinWriteInFlight = true
            return true
        }
        guard shouldSchedule else { return }

        stdinWriteQueue.async { [weak self] in
            self?.drainLatestStdinFrame()
        }
    }

    private func drainLatestStdinFrame() {
        while true {
            let next: (Data, Pipe)? = lock.withLock {
                guard let proc = self.process, proc.isRunning,
                      let pipe = self.stdinPipe,
                      let data = self.pendingLatestJPEG else {
                    self.isStdinWriteInFlight = false
                    self.pendingLatestJPEG = nil
                    return nil
                }
                self.pendingLatestJPEG = nil
                return (data, pipe)
            }
            guard let (jpegData, pipe) = next else { return }

            var lengthBE = UInt32(jpegData.count).bigEndian
            var packet = Data(bytes: &lengthBE, count: 4)
            packet.append(jpegData)
            do {
                try pipe.fileHandleForWriting.write(contentsOf: packet)
            } catch {
                lock.withLock {
                    self.isStdinWriteInFlight = false
                    self.pendingLatestJPEG = nil
                }
                return
            }
        }
    }

    /// Streams full `ExternalGazeDetailedFrame` records (including raw 3D `ray` cm coordinates and blink scores).
    /// Uses `.bufferingNewest(2)` so the consumer always sees the freshest gaze point with zero queue lag.
    public func startDetailed() -> AsyncThrowingStream<ExternalGazeDetailedFrame, Error> {
        let config = self.config
        return AsyncThrowingStream(bufferingPolicy: .bufferingNewest(2)) { continuation in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: config.executablePath)
            proc.arguments = config.arguments
            if let workingDir = config.workingDirectory {
                proc.currentDirectoryURL = URL(fileURLWithPath: workingDir)
            }
            if let env = config.environment {
                var merged = ProcessInfo.processInfo.environment
                for (k, v) in env {
                    merged[k] = v
                }
                proc.environment = merged
            }

            let stdinPipe = Pipe()
            let stdoutPipe = Pipe()
            let stderrPipe = Pipe()
            proc.standardInput = stdinPipe
            proc.standardOutput = stdoutPipe
            proc.standardError = stderrPipe

            self.lock.withLock {
                self.process = proc
                self.stdinPipe = stdinPipe
            }

            do {
                try proc.run()
            } catch {
                continuation.finish(throwing: ExternalGazeWorkerError.launchFailed(error.localizedDescription))
                return
            }

            continuation.onTermination = { [weak self] _ in
                self?.stop()
            }

            DispatchQueue.global(qos: .userInitiated).async {
                let handle = stdoutPipe.fileHandleForReading
                let decoder = JSONDecoder()
                var buffer = Data()

                while true {
                    let chunk = handle.availableData
                    if chunk.isEmpty { break }
                    buffer.append(chunk)

                    while let newlineIndex = buffer.firstIndex(of: 0x0A) {
                        let lineData = buffer.subdata(in: 0..<newlineIndex)
                        buffer.removeSubrange(0...newlineIndex)

                        guard !lineData.isEmpty else { continue }
                        if let frame = try? decoder.decode(ExternalGazeDetailedFrame.self, from: lineData) {
                            continuation.yield(frame)
                        }
                    }
                }

                proc.waitUntilExit()
                self.lock.withLock {
                    if self.process === proc {
                        self.process = nil
                    }
                }

                if proc.terminationStatus != 0 && proc.terminationReason == .exit {
                    let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                    let errText = String(data: errData, encoding: .utf8) ?? ""
                    continuation.finish(throwing: ExternalGazeWorkerError.processExitedWithError(
                        code: proc.terminationStatus,
                        stderr: errText
                    ))
                } else {
                    continuation.finish()
                }
            }
        }
    }

    /// Starts the external worker process and returns an `AsyncThrowingStream` of `GazeSample` values.
    public func start() -> AsyncThrowingStream<GazeSample, Error> {
        let config = self.config
        return AsyncThrowingStream { continuation in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: config.executablePath)
            proc.arguments = config.arguments
            if let workingDir = config.workingDirectory {
                proc.currentDirectoryURL = URL(fileURLWithPath: workingDir)
            }
            if let env = config.environment {
                var merged = ProcessInfo.processInfo.environment
                for (k, v) in env {
                    merged[k] = v
                }
                proc.environment = merged
            }

            let stdoutPipe = Pipe()
            let stderrPipe = Pipe()
            proc.standardOutput = stdoutPipe
            proc.standardError = stderrPipe

            self.lock.lock()
            self.process = proc
            self.lock.unlock()

            continuation.onTermination = { [weak self] _ in
                self?.stop()
            }

            do {
                try proc.run()
            } catch {
                continuation.finish(throwing: ExternalGazeWorkerError.launchFailed(error.localizedDescription))
                return
            }

            let readerQueue = DispatchQueue(label: "com.gazecontext.external-worker.reader", qos: .userInitiated)
            readerQueue.async {
                let handle = stdoutPipe.fileHandleForReading
                let decoder = JSONDecoder()
                var buffer = Data()
                let newlineByte = UInt8(ascii: "\n")

                while true {
                    let chunk = handle.availableData
                    if chunk.isEmpty {
                        break
                    }
                    buffer.append(chunk)

                    while let newlineIndex = buffer.firstIndex(of: newlineByte) {
                        let lineData = buffer[..<newlineIndex]
                        buffer.removeSubrange(...newlineIndex)

                        if lineData.isEmpty { continue }
                        let trimmed = String(decoding: lineData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                        if trimmed.isEmpty { continue }

                        if let data = trimmed.data(using: .utf8),
                           let sample = try? decoder.decode(GazeSample.self, from: data) {
                            continuation.yield(sample)
                        }
                    }
                }

                // Flush trailing line if no final newline
                if !buffer.isEmpty {
                    let trimmed = String(decoding: buffer, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty,
                       let data = trimmed.data(using: .utf8),
                       let sample = try? decoder.decode(GazeSample.self, from: data) {
                        continuation.yield(sample)
                    }
                }

                proc.waitUntilExit()
                let stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
                let stderrText = String(decoding: stderrData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)

                self.lock.lock()
                if self.process === proc {
                    self.process = nil
                }
                self.lock.unlock()

                if proc.terminationStatus == 0 || proc.terminationReason == .uncaughtSignal {
                    continuation.finish()
                } else {
                    continuation.finish(
                        throwing: ExternalGazeWorkerError.processExitedWithError(
                            code: proc.terminationStatus,
                            stderr: stderrText
                        )
                    )
                }
            }
        }
    }

    /// Terminates the running external worker process, if any.
    public func stop() {
        lock.lock()
        let proc = process
        let inPipe = stdinPipe
        process = nil
        stdinPipe = nil
        pendingLatestJPEG = nil
        isStdinWriteInFlight = false
        lock.unlock()

        try? inPipe?.fileHandleForWriting.close()
        if let proc, proc.isRunning {
            proc.terminate()
        }
    }
}
