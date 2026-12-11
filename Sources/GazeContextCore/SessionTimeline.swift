import Foundation

/// A time interval during which a particular context chunk (`ctx-N`) was actively locked by gaze.
public struct ActiveContextSpan: Codable, Sendable, Equatable {
    public var contextID: String
    public var startTime: TimeInterval
    public var endTime: TimeInterval

    public init(contextID: String, startTime: TimeInterval, endTime: TimeInterval) {
        self.contextID = contextID
        self.startTime = startTime
        self.endTime = endTime
    }
}

/// Bridges the dwell stabilizer (`LockedTargetState`), the deduplicated `ContextIndex`,
/// and timestamped `TranscriptSegment`s from dictation.
public final class GazeContextTimeline: @unchecked Sendable {
    public let contextIndex: ContextIndex
    public private(set) var spans: [ActiveContextSpan] = []

    private var currentContextID: String?
    private var currentSpanStart: TimeInterval?
    private var lastTimestamp: TimeInterval?

    public init(similarityThreshold: Double = 0.72) {
        self.contextIndex = ContextIndex(similarityThreshold: similarityThreshold)
    }

    /// Feeds a stabilizer state update into the timeline and returns the canonical `ctx-N` ID
    /// (and whether it was newly created in the index) if a block is currently locked.
    @discardableResult
    public func record(
        state: LockedTargetState,
        screenshotFilenameProvider: ((String) -> String?)? = nil
    ) -> (chunk: ContextChunk, isNew: Bool)? {
        let dt: TimeInterval
        if let prev = lastTimestamp {
            dt = max(0.0, min(state.timestamp - prev, 2.0))
        } else {
            dt = 0.0
        }
        lastTimestamp = state.timestamp

        guard let block = state.lockedBlock else {
            closeCurrentSpan(at: state.timestamp)
            return nil
        }

        let (chunk, isNew) = contextIndex.register(
            block: block,
            timestamp: state.timestamp,
            dwellIncrement: dt,
            screenshotFilename: nil
        )

        if isNew, let provider = screenshotFilenameProvider, let filename = provider(chunk.id) {
            _ = contextIndex.register(
                block: block,
                timestamp: state.timestamp,
                dwellIncrement: 0,
                screenshotFilename: filename
            )
        }

        if currentContextID != chunk.id {
            closeCurrentSpan(at: state.timestamp)
            currentContextID = chunk.id
            currentSpanStart = state.timestamp
        }

        return (contextIndex.chunk(for: chunk.id) ?? chunk, isNew)
    }

    /// Finalizes any open span at `endTime`.
    public func finish(at endTime: TimeInterval) {
        closeCurrentSpan(at: endTime)
    }

    /// Looks up which `ctx-N` was active at a given session timestamp (falling back to the nearest
    /// span within `maxLookback` seconds if the user spoke right after glancing away).
    public func contextID(at timestamp: TimeInterval, maxLookback: TimeInterval = 2.0) -> String? {
        if let active = spans.last(where: { timestamp >= $0.startTime && timestamp <= $0.endTime }) {
            return active.contextID
        }
        // Check currently open span if finish() hasn't been called yet.
        if let openID = currentContextID, let openStart = currentSpanStart, timestamp >= openStart {
            return openID
        }
        // Otherwise pick the most recent span ending within maxLookback seconds.
        if let recent = spans.last(where: { $0.endTime <= timestamp && (timestamp - $0.endTime) <= maxLookback }) {
            return recent.contextID
        }
        return nil
    }

    /// Annotates each dictation segment with the context chunk active during its midpoint.
    public func attachContext(to segments: [TranscriptSegment], maxLookback: TimeInterval = 2.0) -> [TranscriptSegment] {
        segments.map { seg in
            let mid = (seg.startTime + seg.endTime) * 0.5
            var annotated = seg
            annotated.contextRefID = contextID(at: mid, maxLookback: maxLookback)
                ?? contextID(at: seg.startTime, maxLookback: maxLookback)
            return annotated
        }
    }

    private func closeCurrentSpan(at timestamp: TimeInterval) {
        if let id = currentContextID, let start = currentSpanStart, timestamp >= start {
            if let lastIdx = spans.indices.last, spans[lastIdx].contextID == id, abs(spans[lastIdx].endTime - start) < 0.05 {
                spans[lastIdx].endTime = timestamp
            } else {
                spans.append(ActiveContextSpan(contextID: id, startTime: start, endTime: timestamp))
            }
        }
        currentContextID = nil
        currentSpanStart = nil
    }
}
