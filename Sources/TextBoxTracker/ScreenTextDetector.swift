import Foundation
import CoreGraphics
import GazeContextCore

/// A single raw OCR text line observation in top-left normalized coordinates (0...1).
public struct OCRLineObservation: Sendable, Equatable {
    public var boundingBox: NormalizedRect
    public var text: String
    public var confidence: Double

    public init(boundingBox: NormalizedRect, text: String, confidence: Double) {
        self.boundingBox = boundingBox
        self.text = text
        self.confidence = confidence
    }
}

/// Shared protocol for screen text-box detectors.
public protocol ScreenTextDetector: Sendable {
    var name: String { get }

    func detectTextBlocks(
        in image: CGImage,
        gazeHint: NormalizedPoint?,
        appName: String?,
        windowTitle: String?
    ) throws -> [ScreenTextBlock]
}

public extension ScreenTextDetector {
    func detectTextBlocks(
        in image: CGImage,
        gazeHint: NormalizedPoint? = nil,
        appName: String? = nil,
        windowTitle: String? = nil
    ) throws -> [ScreenTextBlock] {
        try detectTextBlocks(in: image, gazeHint: gazeHint, appName: appName, windowTitle: windowTitle)
    }
}

/// Clusters individual OCR line observations into logical paragraphs, code blocks,
/// terminal logs, and UI cards while preserving column gutters and section boundaries.
public struct TextBlockClusterer: Sendable {
    public struct Config: Sendable, Equatable {
        /// Maximum horizontal gap (as a multiple of average line height) to merge fragments on the same visual line.
        public var sameLineHorizontalGapFactor: Double
        /// Hard upper bound (normalized width) for merging fragments on the same visual line.
        public var sameLineMaxHorizontalGap: Double
        /// Minimum vertical overlap ratio to treat two observations as sitting on the same visual line.
        public var sameLineMinVerticalOverlap: Double
        /// Maximum vertical gap (as a multiple of average line height) between consecutive lines in one block.
        public var maxVerticalGapFactor: Double
        /// Minimum vertical gap allowance (normalized screen height) for very small text.
        public var minVerticalGapAllowance: Double
        /// Horizontal column gutter threshold (normalized width); lines separated horizontally by more than this will not merge.
        public var columnGutterThreshold: Double
        /// Maximum left-edge indentation shift (normalized width) allowed between adjacent lines in a code/paragraph block.
        public var maxIndentTolerance: Double
        /// Maximum ratio between two adjacent lines' heights to still merge into the same block.
        public var maxLineHeightRatio: Double

        public init(
            sameLineHorizontalGapFactor: Double = 2.4,
            sameLineMaxHorizontalGap: Double = 0.035,
            sameLineMinVerticalOverlap: Double = 0.45,
            maxVerticalGapFactor: Double = 2.1,
            minVerticalGapAllowance: Double = 0.012,
            columnGutterThreshold: Double = 0.045,
            maxIndentTolerance: Double = 0.08,
            maxLineHeightRatio: Double = 2.4
        ) {
            self.sameLineHorizontalGapFactor = sameLineHorizontalGapFactor
            self.sameLineMaxHorizontalGap = sameLineMaxHorizontalGap
            self.sameLineMinVerticalOverlap = sameLineMinVerticalOverlap
            self.maxVerticalGapFactor = maxVerticalGapFactor
            self.minVerticalGapAllowance = minVerticalGapAllowance
            self.columnGutterThreshold = columnGutterThreshold
            self.maxIndentTolerance = maxIndentTolerance
            self.maxLineHeightRatio = maxLineHeightRatio
        }
    }

    public let config: Config

    public init(config: Config = Config()) {
        self.config = config
    }

    public func cluster(
        observations: [OCRLineObservation],
        appName: String? = nil,
        windowTitle: String? = nil
    ) -> [ScreenTextBlock] {
        let cleaned = observations.compactMap { obs -> OCRLineObservation? in
            let trimmed = obs.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, obs.boundingBox.width > 0, obs.boundingBox.height > 0 else {
                return nil
            }
            return OCRLineObservation(boundingBox: obs.boundingBox, text: trimmed, confidence: obs.confidence)
        }
        guard !cleaned.isEmpty else { return [] }

        // Pass 1: Merge horizontally adjacent fragments on the same visual line.
        let lines = mergeSameRowFragments(cleaned)
            .sorted { lhs, rhs in
                if abs(lhs.boundingBox.minY - rhs.boundingBox.minY) > 0.004 {
                    return lhs.boundingBox.minY < rhs.boundingBox.minY
                }
                return lhs.boundingBox.minX < rhs.boundingBox.minX
            }

        // Pass 2: Vertically cluster lines into logical blocks using Union-Find.
        // Each line attaches to its closest compatible preceding line so two columns
        // are not transitively bridged across a gutter.
        var parent = Array(0..<lines.count)
        func find(_ x: Int) -> Int {
            var curr = x
            while parent[curr] != curr {
                parent[curr] = parent[parent[curr]]
                curr = parent[curr]
            }
            return curr
        }
        func union(_ a: Int, _ b: Int) {
            let ra = find(a)
            let rb = find(b)
            if ra != rb {
                parent[rb] = ra
            }
        }

        for i in 1..<lines.count {
            let current = lines[i]
            var bestCandidate: Int?
            var bestScore = Double.infinity

            for j in stride(from: i - 1, through: 0, by: -1) {
                let above = lines[j]
                let vGap = current.boundingBox.minY - above.boundingBox.maxY
                let avgH = (current.boundingBox.height + above.boundingBox.height) * 0.5
                let maxVGap = max(avgH * config.maxVerticalGapFactor, config.minVerticalGapAllowance)

                // Lines are sorted by minY, so once we're far above, we can stop scanning further back.
                if current.boundingBox.minY - above.boundingBox.minY > maxVGap + avgH * 3.5 {
                    break
                }

                guard vGap >= -min(current.boundingBox.height, above.boundingBox.height) * 0.55,
                      vGap <= maxVGap else {
                    continue
                }

                // Height consistency check
                let minH = max(min(current.boundingBox.height, above.boundingBox.height), 1e-5)
                let maxH = max(current.boundingBox.height, above.boundingBox.height)
                guard (maxH / minH) <= config.maxLineHeightRatio else {
                    continue
                }

                // Horizontal compatibility & column gutter check
                let hGap = horizontalGap(above.boundingBox, current.boundingBox)
                guard hGap <= config.columnGutterThreshold else {
                    continue
                }

                let overlapW = horizontalOverlap(above.boundingBox, current.boundingBox)
                let minW = max(min(above.boundingBox.width, current.boundingBox.width), 1e-5)
                let overlapRatio = overlapW / minW
                let leftDelta = abs(above.boundingBox.minX - current.boundingBox.minX)

                let horizontallyAligned = overlapRatio >= 0.15 || leftDelta <= config.maxIndentTolerance
                guard horizontallyAligned else {
                    continue
                }

                let score = max(0, vGap) + leftDelta * 0.35 + hGap * 2.0
                if score < bestScore {
                    bestScore = score
                    bestCandidate = j
                }
            }

            if let match = bestCandidate {
                union(match, i)
            }
        }

        // Group lines by connected component
        var groups: [Int: [OCRLineObservation]] = [:]
        for idx in 0..<lines.count {
            groups[find(idx), default: []].append(lines[idx])
        }

        // Convert each group to a ScreenTextBlock
        var blocks: [ScreenTextBlock] = []
        blocks.reserveCapacity(groups.count)

        for (_, groupLines) in groups {
            let sortedLines = groupLines.sorted { lhs, rhs in
                if abs(lhs.boundingBox.minY - rhs.boundingBox.minY) > 0.004 {
                    return lhs.boundingBox.minY < rhs.boundingBox.minY
                }
                return lhs.boundingBox.minX < rhs.boundingBox.minX
            }

            var unionBox = sortedLines[0].boundingBox
            var confidenceSum = 0.0
            var texts: [String] = []
            texts.reserveCapacity(sortedLines.count)

            for line in sortedLines {
                unionBox = unionBox.union(line.boundingBox)
                confidenceSum += line.confidence
                texts.append(line.text)
            }

            let joinedText = texts.joined(separator: "\n")
            let avgConfidence = confidenceSum / Double(sortedLines.count)
            let blockID = Self.deterministicBlockID(box: unionBox, text: joinedText)

            blocks.append(
                ScreenTextBlock(
                    id: blockID,
                    boundingBox: unionBox,
                    text: joinedText,
                    confidence: avgConfidence,
                    appName: appName,
                    windowTitle: windowTitle,
                    lineCount: sortedLines.count
                )
            )
        }

        // Return blocks sorted deterministically top-to-bottom, left-to-right.
        return blocks.sorted { lhs, rhs in
            if abs(lhs.boundingBox.minY - rhs.boundingBox.minY) > 0.02 {
                return lhs.boundingBox.minY < rhs.boundingBox.minY
            }
            return lhs.boundingBox.minX < rhs.boundingBox.minX
        }
    }

    private func mergeSameRowFragments(_ observations: [OCRLineObservation]) -> [OCRLineObservation] {
        let sorted = observations.sorted { lhs, rhs in
            if abs(lhs.boundingBox.center.y - rhs.boundingBox.center.y) > 0.006 {
                return lhs.boundingBox.center.y < rhs.boundingBox.center.y
            }
            return lhs.boundingBox.minX < rhs.boundingBox.minX
        }

        var used = Array(repeating: false, count: sorted.count)
        var merged: [OCRLineObservation] = []

        for i in 0..<sorted.count where !used[i] {
            used[i] = true
            var rowItems = [sorted[i]]

            var expanded = true
            while expanded {
                expanded = false
                for j in 0..<sorted.count where !used[j] {
                    let candidate = sorted[j]
                    let canAttach = rowItems.contains { existing in
                        areSameVisualLine(existing.boundingBox, candidate.boundingBox)
                    }
                    if canAttach {
                        used[j] = true
                        rowItems.append(candidate)
                        expanded = true
                    }
                }
            }

            rowItems.sort { $0.boundingBox.minX < $1.boundingBox.minX }
            var box = rowItems[0].boundingBox
            var confSum = 0.0
            var parts: [String] = []
            for item in rowItems {
                box = box.union(item.boundingBox)
                confSum += item.confidence
                parts.append(item.text)
            }
            merged.append(
                OCRLineObservation(
                    boundingBox: box,
                    text: parts.joined(separator: " "),
                    confidence: confSum / Double(rowItems.count)
                )
            )
        }

        return merged
    }

    private func areSameVisualLine(_ a: NormalizedRect, _ b: NormalizedRect) -> Bool {
        let vOverlap = min(a.maxY, b.maxY) - max(a.minY, b.minY)
        let minH = max(min(a.height, b.height), 1e-5)
        guard (vOverlap / minH) >= config.sameLineMinVerticalOverlap else {
            return false
        }
        let avgH = (a.height + b.height) * 0.5
        let hGap = horizontalGap(a, b)
        let maxGap = min(avgH * config.sameLineHorizontalGapFactor, config.sameLineMaxHorizontalGap)
        return hGap <= maxGap
    }

    private func horizontalGap(_ a: NormalizedRect, _ b: NormalizedRect) -> Double {
        max(0.0, max(a.minX - b.maxX, b.minX - a.maxX))
    }

    private func horizontalOverlap(_ a: NormalizedRect, _ b: NormalizedRect) -> Double {
        max(0.0, min(a.maxX, b.maxX) - max(a.minX, b.minX))
    }

    private static func deterministicBlockID(box: NormalizedRect, text: String) -> String {
        let qx = Int((box.x * 100).rounded())
        let qy = Int((box.y * 100).rounded())
        var hash: UInt64 = 14695981039346656037
        for byte in text.prefix(64).utf8 {
            hash ^= UInt64(byte)
            hash &*= 1099511628211
        }
        return String(format: "blk-%02d-%02d-%08llx", qx, qy, hash & 0xFFFF_FFFF)
    }
}
