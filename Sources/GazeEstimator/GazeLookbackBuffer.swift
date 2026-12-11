import Foundation
import GazeContextCore

/// Frozen pre-wink gaze state sampled from a short lookback window before wink onset.
public struct PreWinkGazeSnapshot: Sendable, Equatable {
    public let gazePoint: NormalizedPoint
    public let lockedBlock: ScreenTextBlock?
    public let sampleTimestamp: TimeInterval
    public let sampleCount: Int

    public init(
        gazePoint: NormalizedPoint,
        lockedBlock: ScreenTextBlock?,
        sampleTimestamp: TimeInterval,
        sampleCount: Int
    ) {
        self.gazePoint = gazePoint
        self.lockedBlock = lockedBlock
        self.sampleTimestamp = sampleTimestamp
        self.sampleCount = sampleCount
    }
}

/// Rolling time-window buffer of recent gaze points and locked text blocks.
///
/// Querying `[onsetTime - 0.25s, onsetTime - 0.15s]` freezes the exact point the user was
/// fixating on *before* facial muscles / eyelid closure during a wink could perturb gaze.
public struct GazeLookbackBuffer: Sendable {
    private struct Entry: Sendable {
        let timestamp: TimeInterval
        let gazePoint: NormalizedPoint
        let lockedBlock: ScreenTextBlock?
    }

    public var retentionDuration: TimeInterval
    private var entries: [Entry] = []

    public init(retentionDuration: TimeInterval = 1.5) {
        self.retentionDuration = max(0.3, retentionDuration)
    }

    public var count: Int { entries.count }

    public mutating func reset() {
        entries.removeAll(keepingCapacity: true)
    }

    public mutating func append(
        timestamp: TimeInterval,
        gazePoint: NormalizedPoint,
        lockedBlock: ScreenTextBlock?
    ) {
        entries.append(Entry(timestamp: timestamp, gazePoint: gazePoint, lockedBlock: lockedBlock))
        let cutoff = timestamp - retentionDuration
        if let firstValidIdx = entries.firstIndex(where: { $0.timestamp >= cutoff }), firstValidIdx > 0 {
            entries.removeFirst(firstValidIdx)
        }
    }

    /// Returns the median gaze point over `[onsetTime - lookbackMax, onsetTime - lookbackMin]`
    /// along with the locked block active near the center of that pre-wink window.
    public func snapshotBeforeWink(
        onsetTime: TimeInterval,
        lookbackMin: TimeInterval = 0.15,
        lookbackMax: TimeInterval = 0.25
    ) -> PreWinkGazeSnapshot? {
        guard !entries.isEmpty else { return nil }

        let windowStart = onsetTime - max(lookbackMin, lookbackMax)
        let windowEnd = onsetTime - min(lookbackMin, lookbackMax)
        let windowMid = (windowStart + windowEnd) * 0.5

        let inWindow = entries.filter { $0.timestamp >= windowStart && $0.timestamp <= windowEnd }
        if !inWindow.isEmpty {
            let medX = Self.median(inWindow.map(\.gazePoint.x))
            let medY = Self.median(inWindow.map(\.gazePoint.y))
            let representative = inWindow.min(by: { abs($0.timestamp - windowMid) < abs($1.timestamp - windowMid) })!
            return PreWinkGazeSnapshot(
                gazePoint: NormalizedPoint(x: medX, y: medY).clamped(),
                lockedBlock: representative.lockedBlock,
                sampleTimestamp: representative.timestamp,
                sampleCount: inWindow.count
            )
        }

        // Fallback 1: closest sample strictly before `windowEnd` (or before `onsetTime`).
        if let prior = entries.last(where: { $0.timestamp <= windowEnd })
            ?? entries.last(where: { $0.timestamp <= onsetTime })
        {
            return PreWinkGazeSnapshot(
                gazePoint: prior.gazePoint.clamped(),
                lockedBlock: prior.lockedBlock,
                sampleTimestamp: prior.timestamp,
                sampleCount: 1
            )
        }

        // Fallback 2: earliest available sample if wink occurred right after session start.
        let first = entries[0]
        return PreWinkGazeSnapshot(
            gazePoint: first.gazePoint.clamped(),
            lockedBlock: first.lockedBlock,
            sampleTimestamp: first.timestamp,
            sampleCount: 1
        )
    }

    private static func median(_ values: [Double]) -> Double {
        let s = values.sorted()
        let m = s.count / 2
        if s.count % 2 == 0 {
            return 0.5 * (s[m - 1] + s[m])
        }
        return s[m]
    }
}
