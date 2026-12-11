import Foundation

/// An indexed, deduplicated context chunk captured from what the user gazed at.
public struct ContextChunk: Codable, Sendable, Equatable, Identifiable {
    public var id: String               // e.g. "ctx-1"
    public var text: String
    public var appName: String?
    public var windowTitle: String?
    public var boundingBox: NormalizedRect
    public var firstSeenAt: TimeInterval
    public var lastSeenAt: TimeInterval
    public var totalDwellSeconds: TimeInterval
    public var visitCount: Int
    public var screenshotFilename: String?

    public init(
        id: String,
        text: String,
        appName: String? = nil,
        windowTitle: String? = nil,
        boundingBox: NormalizedRect,
        firstSeenAt: TimeInterval,
        lastSeenAt: TimeInterval,
        totalDwellSeconds: TimeInterval = 0,
        visitCount: Int = 1,
        screenshotFilename: String? = nil
    ) {
        self.id = id
        self.text = text
        self.appName = appName
        self.windowTitle = windowTitle
        self.boundingBox = boundingBox
        self.firstSeenAt = firstSeenAt
        self.lastSeenAt = lastSeenAt
        self.totalDwellSeconds = totalDwellSeconds
        self.visitCount = visitCount
        self.screenshotFilename = screenshotFilename
    }
}

/// Deduplicated index of gazed text blocks so returning to a previously seen section
/// points back to its existing `[ctx-N]` identifier instead of duplicating content.
public final class ContextIndex: @unchecked Sendable {
    public private(set) var chunks: [ContextChunk] = []
    private var cachedTokens: [Set<String>] = []
    public let similarityThreshold: Double
    private var nextID: Int = 1

    public init(similarityThreshold: Double = 0.72) {
        self.similarityThreshold = similarityThreshold
    }

    /// Registers or updates a locked text block, returning its canonical context ID (`ctx-N`)
    /// and whether this was a newly created chunk.
    @discardableResult
    public func register(
        block: ScreenTextBlock,
        timestamp: TimeInterval,
        dwellIncrement: TimeInterval = 0,
        screenshotFilename: String? = nil
    ) -> (chunk: ContextChunk, isNew: Bool) {
        let normalized = Self.normalizeText(block.text)
        guard !normalized.isEmpty else {
            let empty = ContextChunk(
                id: "ctx-0",
                text: block.text,
                appName: block.appName,
                windowTitle: block.windowTitle,
                boundingBox: block.boundingBox,
                firstSeenAt: timestamp,
                lastSeenAt: timestamp
            )
            return (empty, false)
        }

        let incomingTokens = Self.tokenizeNormalized(normalized)
        var bestIndex: Int?
        var bestScore: Double = 0.0

        for (idx, existing) in chunks.enumerated() {
            let existingTokens = cachedTokens[idx]
            let jaccard = Self.jaccard(incomingTokens, existingTokens)
            let containment = Self.overlapCoefficient(incomingTokens, existingTokens)
            let spatialOverlap = existing.boundingBox.iou(with: block.boundingBox) > 0.15
                || existing.boundingBox.distance(to: block.boundingBox.center) < 0.08
                || block.boundingBox.distance(to: existing.boundingBox.center) < 0.08

            // Match if overall Jaccard meets threshold, OR if one block is a spatially overlapping
            // clipped subset/superset of the other (common with Gaze-ROI OCR crops).
            let effectiveScore: Double
            if spatialOverlap && containment >= 0.72 {
                effectiveScore = max(jaccard, containment)
            } else {
                effectiveScore = jaccard
            }

            if effectiveScore >= similarityThreshold && effectiveScore > bestScore {
                bestScore = effectiveScore
                bestIndex = idx
            }
        }

        if let idx = bestIndex {
            var updated = chunks[idx]
            updated.lastSeenAt = max(updated.lastSeenAt, timestamp)
            updated.totalDwellSeconds += dwellIncrement
            updated.visitCount += 1
            if block.text.count > updated.text.count {
                updated.text = block.text
                cachedTokens[idx] = incomingTokens
            }
            if updated.screenshotFilename == nil, let screenshotFilename {
                updated.screenshotFilename = screenshotFilename
            }
            chunks[idx] = updated
            return (updated, false)
        }

        let id = "ctx-\(nextID)"
        nextID += 1
        let chunk = ContextChunk(
            id: id,
            text: block.text,
            appName: block.appName,
            windowTitle: block.windowTitle,
            boundingBox: block.boundingBox,
            firstSeenAt: timestamp,
            lastSeenAt: timestamp,
            totalDwellSeconds: dwellIncrement,
            visitCount: 1,
            screenshotFilename: screenshotFilename
        )
        chunks.append(chunk)
        cachedTokens.append(incomingTokens)
        return (chunk, true)
    }

    public func chunk(for id: String) -> ContextChunk? {
        chunks.first { $0.id == id }
    }

    private static func tokenizeNormalized(_ normalized: String) -> Set<String> {
        Set(normalized.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
    }

    private static func jaccard(_ a: Set<String>, _ b: Set<String>) -> Double {
        if a.isEmpty && b.isEmpty { return 1.0 }
        if a.isEmpty || b.isEmpty { return 0.0 }
        let inter = a.intersection(b).count
        let union = a.union(b).count
        return Double(inter) / Double(union)
    }

    private static func overlapCoefficient(_ a: Set<String>, _ b: Set<String>) -> Double {
        let denom = min(a.count, b.count)
        guard denom > 0 else { return 0.0 }
        return Double(a.intersection(b).count) / Double(denom)
    }

    /// Computes token-level Jaccard similarity between two normalized strings.
    public static func textSimilarity(_ a: String, _ b: String) -> Double {
        if a == b { return 1.0 }
        let tokensA = Set(a.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        let tokensB = Set(b.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        if tokensA.isEmpty && tokensB.isEmpty { return 1.0 }
        if tokensA.isEmpty || tokensB.isEmpty { return 0.0 }
        let inter = tokensA.intersection(tokensB).count
        let union = tokensA.union(tokensB).count
        return Double(inter) / Double(union)
    }

    /// Computes Szymkiewicz-Simpson overlap coefficient `|A ∩ B| / min(|A|, |B|)` to detect
    /// when an ROI-cropped OCR block is a subset or superset of an already-indexed block.
    public static func tokenOverlapCoefficient(_ a: String, _ b: String) -> Double {
        if a == b { return 1.0 }
        let tokensA = Set(a.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        let tokensB = Set(b.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        let denom = min(tokensA.count, tokensB.count)
        guard denom > 0 else { return 0.0 }
        return Double(tokensA.intersection(tokensB).count) / Double(denom)
    }

    public static func normalizeText(_ text: String) -> String {
        text
            .lowercased()
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }
}

/// Formats dictation segments + indexed gazed context into a clean Markdown document
/// tailored for pasting into coding agents.
public struct TranscriptAssembler: Sendable {
    public init() {}

    public func renderMarkdown(
        sessionTitle: String,
        createdAt: Date = Date(),
        segments: [TranscriptSegment],
        chunks: [ContextChunk]
    ) -> String {
        let iso = ISO8601DateFormatter()
        var lines: [String] = []
        lines.append("# \(sessionTitle)")
        lines.append("_Captured: \(iso.string(from: createdAt))_")
        lines.append("")
        lines.append("## Transcript")
        lines.append("")

        if segments.isEmpty {
            lines.append("_No speech segments recorded._")
        } else {
            var lastRef: String?
            for seg in segments {
                let trimmed = seg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                if let ref = seg.contextRefID, ref != lastRef {
                    lines.append("- **[\(ref)]** \(trimmed)")
                    lastRef = ref
                } else if let ref = seg.contextRefID {
                    lines.append("- \(trimmed) `[\(ref)]`")
                } else {
                    lines.append("- \(trimmed)")
                }
            }
        }

        lines.append("")
        lines.append("## Context Index")
        lines.append("")

        if chunks.isEmpty {
            lines.append("_No screen context blocks locked during this session._")
        } else {
            for chunk in chunks {
                var metaParts: [String] = []
                if let app = chunk.appName, !app.isEmpty { metaParts.append(app) }
                if let win = chunk.windowTitle, !win.isEmpty { metaParts.append("\"\(win)\"") }
                metaParts.append(String(format: "%.1fs dwell", chunk.totalDwellSeconds))
                if chunk.visitCount > 1 {
                    metaParts.append("\(chunk.visitCount) visits")
                }
                let meta = metaParts.joined(separator: " · ")
                lines.append("### [\(chunk.id)] (\(meta))")
                if let shot = chunk.screenshotFilename {
                    lines.append("_Screenshot: `\(shot)`_")
                }
                lines.append("```text")
                lines.append(chunk.text.trimmingCharacters(in: .whitespacesAndNewlines))
                lines.append("```")
                lines.append("")
            }
        }

        return lines.joined(separator: "\n")
    }
}

/// Persists a completed session (transcript.md, session.json, optional crops) into a session directory.
public struct SessionExport: Codable, Sendable {
    public var sessionID: String
    public var createdAt: Date
    public var segments: [TranscriptSegment]
    public var chunks: [ContextChunk]

    public init(sessionID: String, createdAt: Date = Date(), segments: [TranscriptSegment], chunks: [ContextChunk]) {
        self.sessionID = sessionID
        self.createdAt = createdAt
        self.segments = segments
        self.chunks = chunks
    }
}

public struct SessionStorage: Sendable {
    public let rootDirectory: URL

    public init(rootDirectory: URL) {
        self.rootDirectory = rootDirectory
    }

    public func saveSession(
        export: SessionExport,
        markdown: String
    ) throws -> URL {
        let dir = rootDirectory.appendingPathComponent(export.sessionID, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let mdURL = dir.appendingPathComponent("transcript.md")
        try markdown.write(to: mdURL, atomically: true, encoding: .utf8)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let jsonData = try encoder.encode(export)
        let jsonURL = dir.appendingPathComponent("session.json")
        try jsonData.write(to: jsonURL, options: .atomic)

        return dir
    }
}
