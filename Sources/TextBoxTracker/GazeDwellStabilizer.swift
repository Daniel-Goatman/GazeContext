import Foundation
import GazeContextCore

/// Shared protocol for dwell stabilization / anti-jitter algorithms.
public protocol GazeDwellStabilizer: AnyObject, Sendable {
    var name: String { get }
    func update(gaze: GazeSample, blocks: [ScreenTextBlock]) -> LockedTargetState
    func reset()
}

/// Tracks logical text block identity across consecutive OCR frames using spatial IoU
/// and token-level Jaccard text similarity so minor OCR jitter or slight scrolling
/// preserves a block's persistent identity.
public struct BlockIdentityMatcher: Sendable {
    private struct TrackedEntry: Sendable {
        var canonicalID: String
        var block: ScreenTextBlock
        var tokens: Set<String>
        var lastSeen: TimeInterval
    }

    private var entries: [String: TrackedEntry] = [:]
    private var nextID: Int = 1
    public let staleTimeout: TimeInterval

    public init(staleTimeout: TimeInterval = 8.0) {
        self.staleTimeout = staleTimeout
    }

    public mutating func reset() {
        entries.removeAll()
        nextID = 1
    }

    /// Matches incoming blocks against tracked blocks and returns blocks with persistent canonical IDs.
    public mutating func match(
        blocks: [ScreenTextBlock],
        timestamp: TimeInterval
    ) -> [ScreenTextBlock] {
        // Prune stale tracks
        entries = entries.filter { timestamp - $0.value.lastSeen <= staleTimeout }

        let incomingTokens = blocks.map { Self.tokenize($0.text) }
        var matchedTrackIDs = Set<String>()
        var assignedTracks = Array<String?>(repeating: nil, count: blocks.count)

        // Compute candidate (blockIndex, trackID, score) pairs and greedily assign best matches.
        struct CandidatePair {
            let blockIndex: Int
            let trackID: String
            let score: Double
        }

        var pairs: [CandidatePair] = []
        for (idx, block) in blocks.enumerated() {
            let tokens = incomingTokens[idx]
            for (trackID, entry) in entries {
                let iou = entry.block.boundingBox.iou(with: block.boundingBox)
                let textSim = Self.jaccardSimilarity(entry.tokens, tokens)
                let centerDist = entry.block.boundingBox.center.distance(to: block.boundingBox.center)
                let proximityScore = max(0.0, 1.0 - centerDist / 0.18)

                let combined = 0.50 * iou + 0.35 * textSim + 0.15 * proximityScore
                let isAcceptable = iou >= 0.22
                    || (textSim >= 0.50 && centerDist <= 0.15)
                    || (combined >= 0.35 && centerDist <= 0.12)

                if isAcceptable {
                    pairs.append(CandidatePair(blockIndex: idx, trackID: trackID, score: combined))
                }
            }
        }

        pairs.sort { $0.score > $1.score }
        var matchedBlockIndices = Set<Int>()

        for pair in pairs {
            guard !matchedBlockIndices.contains(pair.blockIndex),
                  !matchedTrackIDs.contains(pair.trackID) else {
                continue
            }
            matchedBlockIndices.insert(pair.blockIndex)
            matchedTrackIDs.insert(pair.trackID)
            assignedTracks[pair.blockIndex] = pair.trackID
        }

        var resolvedBlocks: [ScreenTextBlock] = []
        resolvedBlocks.reserveCapacity(blocks.count)

        for (idx, rawBlock) in blocks.enumerated() {
            let canonicalID: String
            if let existingID = assignedTracks[idx] {
                canonicalID = existingID
            } else {
                canonicalID = "track-\(nextID)"
                nextID += 1
            }

            var canonicalBlock = rawBlock
            canonicalBlock.id = canonicalID

            entries[canonicalID] = TrackedEntry(
                canonicalID: canonicalID,
                block: canonicalBlock,
                tokens: incomingTokens[idx],
                lastSeen: timestamp
            )
            resolvedBlocks.append(canonicalBlock)
        }

        return resolvedBlocks
    }

    public func block(for canonicalID: String) -> ScreenTextBlock? {
        entries[canonicalID]?.block
    }

    public static func tokenize(_ text: String) -> Set<String> {
        let lower = text.lowercased()
        let parts = lower.components(separatedBy: CharacterSet.alphanumerics.inverted)
        return Set(parts.filter { $0.count >= 2 })
    }

    public static func jaccardSimilarity(_ a: Set<String>, _ b: Set<String>) -> Double {
        guard !a.isEmpty || !b.isEmpty else { return 0.0 }
        let intersectionCount = a.intersection(b).count
        let unionCount = a.union(b).count
        guard unionCount > 0 else { return 0.0 }
        return Double(intersectionCount) / Double(unionCount)
    }
}

/// Shared hit-testing helper for mapping a gaze point to the best matching block.
enum GazeHitResolver {
    struct HitResult {
        let block: ScreenTextBlock
        /// 1.0 for direct hit inside bounding box; decays linearly inside soft padding radius.
        let weight: Double
    }

    static func hitBlock(
        for gaze: GazeSample,
        in blocks: [ScreenTextBlock],
        softRadius: Double = 0.03,
        minConfidence: Double = 0.25
    ) -> HitResult? {
        guard !gaze.isBlinking, gaze.confidence >= minConfidence, !blocks.isEmpty else {
            return nil
        }

        let point = gaze.point.clamped()

        // Prefer direct hits; if overlapping, pick smallest area / closest center.
        let directHits = blocks.filter { $0.boundingBox.contains(point) }
        if let bestDirect = directHits.min(by: { lhs, rhs in
            let lDist = lhs.boundingBox.center.distance(to: point)
            let rDist = rhs.boundingBox.center.distance(to: point)
            if abs(lhs.boundingBox.area - rhs.boundingBox.area) > 0.02 {
                return lhs.boundingBox.area < rhs.boundingBox.area
            }
            return lDist < rDist
        }) {
            return HitResult(block: bestDirect, weight: 1.0)
        }

        // Fall back to nearest block within soft padding radius.
        var bestBlock: ScreenTextBlock?
        var bestDist = softRadius
        for block in blocks {
            let d = block.boundingBox.distance(to: point)
            if d <= bestDist {
                bestDist = d
                bestBlock = block
            }
        }

        guard let nearest = bestBlock else { return nil }
        let weight = max(0.25, 1.0 - (bestDist / max(softRadius, 1e-5)) * 0.65)
        return HitResult(block: nearest, weight: weight)
    }
}

// MARK: - Stabilizer 1: SlidingWindowMajorityStabilizer

/// Keeps a 3–5 second sliding window of gaze-to-block hits and switches lock when
/// a candidate holds more than `switchMajorityThreshold` (default 55%) of the window.
public final class SlidingWindowMajorityStabilizer: GazeDwellStabilizer, @unchecked Sendable {
    public struct Config: Sendable, Equatable {
        public var windowDuration: TimeInterval
        public var switchMajorityThreshold: Double
        public var initialLockDuration: TimeInterval
        public var initialMajorityThreshold: Double
        public var softHitRadius: Double
        public var minGazeConfidence: Double

        public init(
            windowDuration: TimeInterval = 3.5,
            switchMajorityThreshold: Double = 0.55,
            initialLockDuration: TimeInterval = 0.6,
            initialMajorityThreshold: Double = 0.50,
            softHitRadius: Double = 0.03,
            minGazeConfidence: Double = 0.25
        ) {
            self.windowDuration = windowDuration
            self.switchMajorityThreshold = switchMajorityThreshold
            self.initialLockDuration = initialLockDuration
            self.initialMajorityThreshold = initialMajorityThreshold
            self.softHitRadius = softHitRadius
            self.minGazeConfidence = minGazeConfidence
        }
    }

    private struct WindowSample {
        let timestamp: TimeInterval
        let blockID: String?
    }

    public let config: Config
    public var name: String { "SlidingWindowMajority" }

    private let lock = NSLock()
    private var matcher = BlockIdentityMatcher()
    private var window: [WindowSample] = []
    private var lockedID: String?
    private var lockAcquiredAt: TimeInterval?

    public init(config: Config = Config()) {
        self.config = config
    }

    public func reset() {
        lock.withLock {
            matcher.reset()
            window.removeAll()
            lockedID = nil
            lockAcquiredAt = nil
        }
    }

    public func update(gaze: GazeSample, blocks: [ScreenTextBlock]) -> LockedTargetState {
        lock.withLock {
            let tracked = matcher.match(blocks: blocks, timestamp: gaze.timestamp)
            let hit = GazeHitResolver.hitBlock(
                for: gaze,
                in: tracked,
                softRadius: config.softHitRadius,
                minConfidence: config.minGazeConfidence
            )

            window.append(WindowSample(timestamp: gaze.timestamp, blockID: hit?.block.id))
            let cutoff = gaze.timestamp - config.windowDuration
            if let firstValid = window.firstIndex(where: { $0.timestamp >= cutoff }) {
                if firstValid > 0 {
                    window.removeFirst(firstValid)
                }
            }

            let totalCount = max(window.count, 1)
            var counts: [String: Int] = [:]
            for sample in window {
                if let id = sample.blockID {
                    counts[id, default: 0] += 1
                }
            }

            let topEntry = counts.max(by: { $0.value < $1.value })
            let topID = topEntry?.key
            let topShare = Double(topEntry?.value ?? 0) / Double(totalCount)
            let windowSpan = (window.last?.timestamp ?? gaze.timestamp) - (window.first?.timestamp ?? gaze.timestamp)

            var didTransition = false
            if lockedID == nil {
                if let candidate = topID,
                   windowSpan >= config.initialLockDuration,
                   topShare >= config.initialMajorityThreshold {
                    lockedID = candidate
                    lockAcquiredAt = gaze.timestamp
                    didTransition = true
                }
            } else if let currentID = lockedID,
                      let candidate = topID,
                      candidate != currentID,
                      topShare > config.switchMajorityThreshold {
                lockedID = candidate
                lockAcquiredAt = gaze.timestamp
                didTransition = true
            }

            let currentLockedBlock = lockedID.flatMap { id in
                tracked.first(where: { $0.id == id }) ?? matcher.block(for: id)
            }
            let stability: Double
            if let id = lockedID {
                stability = Double(counts[id] ?? 0) / Double(totalCount)
            } else {
                stability = 0.0
            }
            let dwell = lockAcquiredAt.map { max(0.0, gaze.timestamp - $0) } ?? 0.0

            return LockedTargetState(
                timestamp: gaze.timestamp,
                lockedBlock: currentLockedBlock,
                stabilityScore: min(max(stability, 0.0), 1.0),
                dwellDuration: dwell,
                didTransition: didTransition
            )
        }
    }
}

// MARK: - Stabilizer 2: ExponentialDecayHysteresisStabilizer

/// Exponentially decays dwell scores per tracked block, boosts the gaze-hit block,
/// and requires a candidate to exceed the current locked block by a hysteresis margin
/// plus a minimum hold time before stealing focus.
public final class ExponentialDecayHysteresisStabilizer: GazeDwellStabilizer, @unchecked Sendable {
    public struct Config: Sendable, Equatable {
        public var decayTau: TimeInterval
        public var boostGain: Double
        public var initialLockScore: Double
        public var hysteresisMargin: Double
        public var minSwitchScore: Double
        public var minHoldDuration: TimeInterval
        public var softHitRadius: Double
        public var minGazeConfidence: Double

        public init(
            decayTau: TimeInterval = 1.8,
            boostGain: Double = 1.0,
            initialLockScore: Double = 0.55,
            hysteresisMargin: Double = 0.45,
            minSwitchScore: Double = 0.75,
            minHoldDuration: TimeInterval = 0.9,
            softHitRadius: Double = 0.03,
            minGazeConfidence: Double = 0.25
        ) {
            self.decayTau = decayTau
            self.boostGain = boostGain
            self.initialLockScore = initialLockScore
            self.hysteresisMargin = hysteresisMargin
            self.minSwitchScore = minSwitchScore
            self.minHoldDuration = minHoldDuration
            self.softHitRadius = softHitRadius
            self.minGazeConfidence = minGazeConfidence
        }
    }

    public let config: Config
    public var name: String { "ExponentialDecayHysteresis" }

    private let lock = NSLock()
    private var matcher = BlockIdentityMatcher()
    private var scores: [String: Double] = [:]
    private var lastTimestamp: TimeInterval?
    private var lockedID: String?
    private var lockAcquiredAt: TimeInterval?

    public init(config: Config = Config()) {
        self.config = config
    }

    public func reset() {
        lock.withLock {
            matcher.reset()
            scores.removeAll()
            lastTimestamp = nil
            lockedID = nil
            lockAcquiredAt = nil
        }
    }

    public func update(gaze: GazeSample, blocks: [ScreenTextBlock]) -> LockedTargetState {
        lock.withLock {
            let tracked = matcher.match(blocks: blocks, timestamp: gaze.timestamp)
            let dt: TimeInterval
            if let prev = lastTimestamp {
                dt = min(max(gaze.timestamp - prev, 0.0), 0.5)
            } else {
                dt = 1.0 / 30.0
            }
            lastTimestamp = gaze.timestamp

            // Decay existing scores
            let decayFactor = exp(-dt / max(config.decayTau, 0.05))
            for key in Array(scores.keys) {
                let decayed = (scores[key] ?? 0.0) * decayFactor
                if decayed < 1e-4 {
                    scores.removeValue(forKey: key)
                } else {
                    scores[key] = decayed
                }
            }

            // Boost gaze-hit block
            if let hit = GazeHitResolver.hitBlock(
                for: gaze,
                in: tracked,
                softRadius: config.softHitRadius,
                minConfidence: config.minGazeConfidence
            ) {
                let increment = dt * config.boostGain * hit.weight * min(max(gaze.confidence, 0.3), 1.0)
                scores[hit.block.id, default: 0.0] += increment
            }

            let bestEntry = scores.max(by: { $0.value < $1.value })
            var didTransition = false

            if lockedID == nil {
                if let best = bestEntry, best.value >= config.initialLockScore {
                    lockedID = best.key
                    lockAcquiredAt = gaze.timestamp
                    didTransition = true
                }
            } else if let currentID = lockedID,
                      let best = bestEntry,
                      best.key != currentID {
                let currentScore = scores[currentID] ?? 0.0
                let heldFor = lockAcquiredAt.map { gaze.timestamp - $0 } ?? 0.0
                if heldFor >= config.minHoldDuration,
                   best.value >= config.minSwitchScore,
                   best.value >= currentScore + config.hysteresisMargin {
                    lockedID = best.key
                    lockAcquiredAt = gaze.timestamp
                    didTransition = true
                }
            }

            let lockedBlock = lockedID.flatMap { id in
                tracked.first(where: { $0.id == id }) ?? matcher.block(for: id)
            }
            let totalScore = scores.values.reduce(0.0, +)
            let stability: Double
            if let id = lockedID, totalScore > 1e-6 {
                stability = min(max((scores[id] ?? 0.0) / totalScore, 0.0), 1.0)
            } else {
                stability = 0.0
            }
            let dwell = lockAcquiredAt.map { max(0.0, gaze.timestamp - $0) } ?? 0.0

            return LockedTargetState(
                timestamp: gaze.timestamp,
                lockedBlock: lockedBlock,
                stabilityScore: stability,
                dwellDuration: dwell,
                didTransition: didTransition
            )
        }
    }
}

// MARK: - Stabilizer 3: VelocityGatedDwellStabilizer

/// Estimates gaze velocity between samples, gates out fast saccades so dwell only
/// accumulates during genuine fixations, and combines exponential decay, hysteresis,
/// consecutive fixation confirmation, and block continuity matching.
public final class VelocityGatedDwellStabilizer: GazeDwellStabilizer, @unchecked Sendable {
    public struct Config: Sendable, Equatable {
        /// Maximum gaze speed (normalized screen units / second) considered a fixation.
        public var saccadeVelocityThreshold: Double
        public var decayTau: TimeInterval
        public var fixationGain: Double
        public var initialLockScore: Double
        public var hysteresisMargin: Double
        public var minSwitchScore: Double
        public var minHoldDuration: TimeInterval
        /// Minimum consecutive fixation time on a new candidate before switching focus.
        public var minCandidateFixationDuration: TimeInterval
        public var softHitRadius: Double
        public var minGazeConfidence: Double

        public init(
            saccadeVelocityThreshold: Double = 1.25,
            decayTau: TimeInterval = 1.5,
            fixationGain: Double = 1.15,
            initialLockScore: Double = 0.50,
            hysteresisMargin: Double = 0.35,
            minSwitchScore: Double = 0.65,
            minHoldDuration: TimeInterval = 0.75,
            minCandidateFixationDuration: TimeInterval = 0.65,
            softHitRadius: Double = 0.03,
            minGazeConfidence: Double = 0.25
        ) {
            self.saccadeVelocityThreshold = saccadeVelocityThreshold
            self.decayTau = decayTau
            self.fixationGain = fixationGain
            self.initialLockScore = initialLockScore
            self.hysteresisMargin = hysteresisMargin
            self.minSwitchScore = minSwitchScore
            self.minHoldDuration = minHoldDuration
            self.minCandidateFixationDuration = minCandidateFixationDuration
            self.softHitRadius = softHitRadius
            self.minGazeConfidence = minGazeConfidence
        }
    }

    public let config: Config
    public var name: String { "VelocityGatedDwell" }

    private let lock = NSLock()
    private var matcher = BlockIdentityMatcher()
    private var scores: [String: Double] = [:]
    private var lastGaze: GazeSample?
    private var lockedID: String?
    private var lockAcquiredAt: TimeInterval?
    private var activeFixationID: String?
    private var activeFixationDuration: TimeInterval = 0.0

    public init(config: Config = Config()) {
        self.config = config
    }

    public func reset() {
        lock.withLock {
            matcher.reset()
            scores.removeAll()
            lastGaze = nil
            lockedID = nil
            lockAcquiredAt = nil
            activeFixationID = nil
            activeFixationDuration = 0.0
        }
    }

    public func update(gaze: GazeSample, blocks: [ScreenTextBlock]) -> LockedTargetState {
        lock.withLock {
            let tracked = matcher.match(blocks: blocks, timestamp: gaze.timestamp)

            let dt: TimeInterval
            let velocity: Double
            if let prev = lastGaze {
                dt = min(max(gaze.timestamp - prev.timestamp, 0.0), 0.5)
                let dist = gaze.point.clamped().distance(to: prev.point.clamped())
                velocity = dt > 1e-4 ? (dist / dt) : 0.0
            } else {
                dt = 1.0 / 30.0
                velocity = 0.0
            }
            lastGaze = gaze

            let isSaccade = velocity > config.saccadeVelocityThreshold
            let isFixating = !isSaccade && !gaze.isBlinking && gaze.confidence >= config.minGazeConfidence

            if isFixating {
                // Decay scores only during fixations so brief saccade transit does not erase lock.
                let decayFactor = exp(-dt / max(config.decayTau, 0.05))
                for key in Array(scores.keys) {
                    let decayed = (scores[key] ?? 0.0) * decayFactor
                    if decayed < 1e-4 {
                        scores.removeValue(forKey: key)
                    } else {
                        scores[key] = decayed
                    }
                }

                if let hit = GazeHitResolver.hitBlock(
                    for: gaze,
                    in: tracked,
                    softRadius: config.softHitRadius,
                    minConfidence: config.minGazeConfidence
                ) {
                    let increment = dt * config.fixationGain * hit.weight * min(max(gaze.confidence, 0.35), 1.0)
                    scores[hit.block.id, default: 0.0] += increment

                    if activeFixationID == hit.block.id {
                        activeFixationDuration += dt
                    } else {
                        activeFixationID = hit.block.id
                        activeFixationDuration = dt
                    }
                } else {
                    activeFixationDuration = max(0.0, activeFixationDuration - dt * 0.5)
                }
            }

            let bestEntry = scores.max(by: { $0.value < $1.value })
            var didTransition = false

            if lockedID == nil {
                if let best = bestEntry,
                   best.value >= config.initialLockScore {
                    lockedID = best.key
                    lockAcquiredAt = gaze.timestamp
                    didTransition = true
                }
            } else if let currentID = lockedID,
                      let best = bestEntry,
                      best.key != currentID {
                let currentScore = scores[currentID] ?? 0.0
                let heldFor = lockAcquiredAt.map { gaze.timestamp - $0 } ?? 0.0
                let candidateFixation = (activeFixationID == best.key) ? activeFixationDuration : 0.0

                if heldFor >= config.minHoldDuration,
                   candidateFixation >= config.minCandidateFixationDuration,
                   best.value >= config.minSwitchScore,
                   best.value >= currentScore + config.hysteresisMargin {
                    lockedID = best.key
                    lockAcquiredAt = gaze.timestamp
                    didTransition = true
                }
            }

            let lockedBlock = lockedID.flatMap { id in
                tracked.first(where: { $0.id == id }) ?? matcher.block(for: id)
            }
            let totalScore = scores.values.reduce(0.0, +)
            let stability: Double
            if let id = lockedID, totalScore > 1e-6 {
                stability = min(max((scores[id] ?? 0.0) / totalScore, 0.0), 1.0)
            } else {
                stability = 0.0
            }
            let dwell = lockAcquiredAt.map { max(0.0, gaze.timestamp - $0) } ?? 0.0

            return LockedTargetState(
                timestamp: gaze.timestamp,
                lockedBlock: lockedBlock,
                stabilityScore: stability,
                dwellDuration: dwell,
                didTransition: didTransition
            )
        }
    }
}
