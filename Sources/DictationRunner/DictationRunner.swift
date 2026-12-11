import Foundation
import AVFoundation
import GazeContextCore

public struct ParakeetRunnerConfig: Sendable {
    public var pythonExecutable: String
    public var scriptPath: String
    public var modelDir: String?

    public init(
        pythonExecutable: String = ParakeetRunnerConfig.defaultPythonPath(),
        scriptPath: String = ParakeetRunnerConfig.defaultScriptPath(),
        modelDir: String? = nil
    ) {
        self.pythonExecutable = pythonExecutable
        self.scriptPath = scriptPath
        self.modelDir = modelDir
    }

    public static func defaultPythonPath() -> String {
        if let env = ProcessInfo.processInfo.environment["GAZECONTEXT_PARAKEET_PYTHON"], !env.isEmpty {
            return env
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/Documents/GazeContext/.venv-parakeet/bin/python",
            "\(home)/Documents/GazeContext/.venv/bin/python",
            "/opt/homebrew/bin/python3"
        ]
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return path
        }
        return "/usr/bin/env"
    }

    public static func defaultScriptPath() -> String {
        if let env = ProcessInfo.processInfo.environment["GAZECONTEXT_PARAKEET_SCRIPT"], !env.isEmpty {
            return env
        }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return "\(home)/Documents/GazeContext/python/parakeet_runner.py"
    }
}

public enum DictationError: Error, LocalizedError, Sendable {
    case processNotRunning
    case launchFailed(String)
    case runnerError(String)
    case invalidResponse(String)
    case audioCaptureFailed(String)

    public var errorDescription: String? {
        switch self {
        case .processNotRunning: return "Parakeet runner process is not running."
        case .launchFailed(let msg): return "Failed to launch Parakeet runner: \(msg)"
        case .runnerError(let msg): return "Parakeet runner error: \(msg)"
        case .invalidResponse(let msg): return "Invalid JSON response from Parakeet runner: \(msg)"
        case .audioCaptureFailed(let msg): return "Microphone capture error: \(msg)"
        }
    }
}

private struct RawParakeetSegment: Decodable {
    let start: Double
    let end: Double
    let text: String
}

private struct RawParakeetResponse: Decodable {
    let id: String?
    let ok: Bool?
    let event: String?
    let text: String?
    let segments: [RawParakeetSegment]?
    let elapsed_ms: Double?
    let load_ms: Double?
    let error: String?
}

public struct TranscriptionResult: Sendable {
    public var fullText: String
    public var segments: [TranscriptSegment]
    public var elapsedMs: Double

    public init(fullText: String, segments: [TranscriptSegment], elapsedMs: Double) {
        self.fullText = fullText
        self.segments = segments
        self.elapsedMs = elapsedMs
    }
}

/// Manages a persistent background Parakeet-MLX JSONL runner process so the model stays warm.
public actor ParakeetTranscriptionClient {
    public let config: ParakeetRunnerConfig
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var lineBuffer = Data()
    private var requestCounter: Int = 0
    public private(set) var modelLoadMs: Double?

    public init(config: ParakeetRunnerConfig = ParakeetRunnerConfig()) {
        self.config = config
    }

    public func start() throws {
        if let process, process.isRunning { return }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: config.pythonExecutable)
        var args = [config.scriptPath]
        if let modelDir = config.modelDir {
            args += ["--model-dir", modelDir]
        }
        proc.arguments = args

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        do {
            try proc.run()
        } catch {
            throw DictationError.launchFailed(error.localizedDescription)
        }

        self.process = proc
        self.stdinPipe = inPipe
        self.stdoutPipe = outPipe
        self.lineBuffer = Data()

        // Wait for the initial {"event": "ready", ...} line.
        let readyLine = try readLineSync(from: outPipe.fileHandleForReading)
        let decoded = try JSONDecoder().decode(RawParakeetResponse.self, from: Data(readyLine.utf8))
        guard decoded.event == "ready" else {
            throw DictationError.invalidResponse(readyLine)
        }
        self.modelLoadMs = decoded.load_ms
    }

    public func transcribe(audioURL: URL, sessionTimeOffset: TimeInterval = 0.0) throws -> TranscriptionResult {
        if process == nil || !(process?.isRunning ?? false) {
            try start()
        }
        guard let inPipe = stdinPipe, let outPipe = stdoutPipe else {
            throw DictationError.processNotRunning
        }

        requestCounter += 1
        let reqID = "\(requestCounter)"
        let payload: [String: Any] = [
            "id": reqID,
            "cmd": "transcribe",
            "audio_path": audioURL.path,
            "offset": sessionTimeOffset
        ]
        let reqData = try JSONSerialization.data(withJSONObject: payload)
        inPipe.fileHandleForWriting.write(reqData)
        inPipe.fileHandleForWriting.write(Data("\n".utf8))

        let responseLine = try readLineSync(from: outPipe.fileHandleForReading)
        let decoded = try JSONDecoder().decode(RawParakeetResponse.self, from: Data(responseLine.utf8))
        if decoded.ok != true {
            throw DictationError.runnerError(decoded.error ?? responseLine)
        }

        let segments = (decoded.segments ?? []).map {
            TranscriptSegment(startTime: $0.start, endTime: $0.end, text: $0.text, contextRefID: nil)
        }
        return TranscriptionResult(
            fullText: decoded.text ?? "",
            segments: segments,
            elapsedMs: decoded.elapsed_ms ?? 0.0
        )
    }

    public func stop() {
        if let inPipe = stdinPipe, let process, process.isRunning {
            let quit = Data("{\"cmd\":\"quit\"}\n".utf8)
            inPipe.fileHandleForWriting.write(quit)
            process.waitUntilExit()
        }
        process = nil
        stdinPipe = nil
        stdoutPipe = nil
        lineBuffer = Data()
    }

    private func readLineSync(from handle: FileHandle) throws -> String {
        while true {
            if let newlineIdx = lineBuffer.firstIndex(of: 0x0A) {
                let lineData = lineBuffer.subdata(in: 0..<newlineIdx)
                lineBuffer.removeSubrange(0...newlineIdx)
                guard let str = String(data: lineData, encoding: .utf8) else {
                    throw DictationError.invalidResponse("Non-UTF8 output")
                }
                return str
            }
            let chunk = handle.availableData
            if chunk.isEmpty {
                throw DictationError.processNotRunning
            }
            lineBuffer.append(chunk)
        }
    }
}

/// Captures microphone audio via AVAudioEngine and writes a 16kHz mono Float32 WAV file.
public final class MicrophoneRecorder: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private var audioFile: AVAudioFile?
    private var outputURL: URL?
    private var isRecording = false

    public init() {}

    public func startRecording(to url: URL) throws {
        guard !isRecording else { return }
        let inputNode = engine.inputNode
        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw DictationError.audioCaptureFailed("No active audio input device.")
        }

        let file = try AVAudioFile(forWriting: url, settings: inputFormat.settings)
        self.audioFile = file
        self.outputURL = url

        inputNode.installTap(onBus: 0, bufferSize: 4096, format: inputFormat) { [weak self] buffer, _ in
            guard let self, let file = self.audioFile else { return }
            try? file.write(from: buffer)
        }

        engine.prepare()
        try engine.start()
        isRecording = true
    }

    public func stopRecording() -> URL? {
        guard isRecording else { return nil }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        let url = outputURL
        audioFile = nil
        outputURL = nil
        isRecording = false
        return url
    }
}
