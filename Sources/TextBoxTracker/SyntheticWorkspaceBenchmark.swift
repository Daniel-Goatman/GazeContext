import Foundation
import CoreGraphics
import CoreText
import GazeContextCore

/// A ground-truth region in the synthetic 1920x1080 multi-pane coding workspace.
public struct SyntheticWorkspaceRegion: Sendable, Equatable {
    public let id: String
    public let label: String
    public let rect: NormalizedRect
    public let lines: [String]
    public let isDarkTheme: Bool

    public var fullText: String {
        lines.joined(separator: "\n")
    }

    public init(id: String, label: String, rect: NormalizedRect, lines: [String], isDarkTheme: Bool) {
        self.id = id
        self.label = label
        self.rect = rect
        self.lines = lines
        self.isDarkTheme = isDarkTheme
    }
}

/// Result of rendering the synthetic 1920x1080 coding workspace image.
public struct SyntheticWorkspace: @unchecked Sendable {
    public let image: CGImage
    public let regions: [SyntheticWorkspaceRegion]
}

/// Programmatically renders a crisp 1920x1080 multi-pane coding workspace `CGImage`
/// with 4 distinct regions (code editor, browser docs, terminal error log, PR review chat).
public enum SyntheticWorkspaceRenderer {
    public static func defaultRegions() -> [SyntheticWorkspaceRegion] {
        [
            SyntheticWorkspaceRegion(
                id: "region-code",
                label: "Code Editor",
                rect: NormalizedRect(x: 0.04, y: 0.06, width: 0.42, height: 0.36),
                lines: [
                    "func stabilizeGazeTarget(sample: GazeSample) -> LockedTargetState {",
                    "    let candidates = detector.detectTextBlocks(in: latestFrame)",
                    "    let velocity = computeAngularVelocity(from: previousSample)",
                    "    guard velocity < saccadeThreshold else { return currentLock }",
                    "    let updated = dwellScores.applyDecay(dt: sample.deltaTime)",
                    "    return resolveHysteresisLock(scores: updated, blocks: candidates)",
                    "}"
                ],
                isDarkTheme: true
            ),
            SyntheticWorkspaceRegion(
                id: "region-docs",
                label: "Browser Docs",
                rect: NormalizedRect(x: 0.54, y: 0.06, width: 0.42, height: 0.36),
                lines: [
                    "Vision Text Recognition Pipeline",
                    "Configure VNRecognizeTextRequest with either fast or accurate",
                    "recognition levels depending on your latency budget. Cropping",
                    "the input image to a gaze centered region of interest reduces",
                    "total pixel throughput by roughly eighty percent while keeping",
                    "character accuracy high for dense source code and error logs."
                ],
                isDarkTheme: false
            ),
            SyntheticWorkspaceRegion(
                id: "region-terminal",
                label: "Terminal Error Log",
                rect: NormalizedRect(x: 0.04, y: 0.56, width: 0.42, height: 0.36),
                lines: [
                    "error: cannot convert value of type NormalizedPoint to CGPoint",
                    "Sources/TextBoxTracker/OverlayController.swift:84:29",
                    "note: expected argument type CGRect in method toAppKitRect",
                    "warning: capture of non-sendable type SCStream in closure",
                    "Build failed with 1 error and 1 warning in 2.41 seconds",
                    "Run swift test --filter TextBoxTrackerTests after fixing."
                ],
                isDarkTheme: true
            ),
            SyntheticWorkspaceRegion(
                id: "region-chat",
                label: "PR Review Comment",
                rect: NormalizedRect(x: 0.54, y: 0.56, width: 0.42, height: 0.36),
                lines: [
                    "Reviewer Comment on Pull Request #42",
                    "Please verify that brief glances to the terminal pane do not",
                    "trigger a premature bracket jump while reading documentation.",
                    "Also confirm that the spring overlay fades smoothly when no",
                    "text block is locked and converges within half a second after",
                    "switching focus to a new region on screen."
                ],
                isDarkTheme: false
            )
        ]
    }

    public static func render(
        width: Int = 1920,
        height: Int = 1080,
        regions: [SyntheticWorkspaceRegion] = defaultRegions()
    ) -> SyntheticWorkspace {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            fatalError("Failed to create CGContext for SyntheticWorkspaceRenderer")
        }

        // Desktop wallpaper / window backdrop (neutral slate gray)
        ctx.setFillColor(red: 0.14, green: 0.15, blue: 0.18, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        let w = CGFloat(width)
        let h = CGFloat(height)

        for region in regions {
            // Convert top-left normalized rect to CoreGraphics bottom-left coordinates
            let paneX = CGFloat(region.rect.x) * w
            let paneW = CGFloat(region.rect.width) * w
            let paneH = CGFloat(region.rect.height) * h
            let paneY = h - (CGFloat(region.rect.y) * h + paneH)
            let paneRect = CGRect(x: paneX, y: paneY, width: paneW, height: paneH)

            // Draw pane background
            if region.isDarkTheme {
                ctx.setFillColor(red: 0.09, green: 0.10, blue: 0.13, alpha: 1.0)
            } else {
                ctx.setFillColor(red: 0.97, green: 0.97, blue: 0.98, alpha: 1.0)
            }
            ctx.fill(paneRect)

            // Subtle pane border
            ctx.setStrokeColor(red: 0.35, green: 0.38, blue: 0.44, alpha: 1.0)
            ctx.setLineWidth(2.0)
            ctx.stroke(paneRect)

            // Render crisp text lines using CoreText
            let fontName: CFString = region.isDarkTheme ? ("Menlo-Regular" as CFString) : ("HelveticaNeue" as CFString)
            let fontSize: CGFloat = region.isDarkTheme ? 20.0 : 22.0
            let font = CTFontCreateWithName(fontName, fontSize, nil)
            let textColor: CGColor = region.isDarkTheme
                ? CGColor(red: 0.93, green: 0.95, blue: 0.98, alpha: 1.0)
                : CGColor(red: 0.08, green: 0.09, blue: 0.12, alpha: 1.0)

            let attributes: [CFString: Any] = [
                kCTFontAttributeName: font,
                kCTForegroundColorAttributeName: textColor
            ]

            let leftPad: CGFloat = 24.0
            let topPad: CGFloat = 46.0
            let lineSpacing: CGFloat = 34.0

            ctx.textMatrix = .identity
            for (idx, lineText) in region.lines.enumerated() {
                let attrStr = CFAttributedStringCreate(
                    kCFAllocatorDefault,
                    lineText as CFString,
                    attributes as CFDictionary
                )!
                let ctLine = CTLineCreateWithAttributedString(attrStr)
                let baselineY = (paneY + paneH) - topPad - CGFloat(idx) * lineSpacing
                ctx.textPosition = CGPoint(x: paneX + leftPad, y: baselineY)
                CTLineDraw(ctLine, ctx)
            }
        }

        guard let cgImage = ctx.makeImage() else {
            fatalError("Failed to create CGImage from CGContext")
        }
        return SyntheticWorkspace(image: cgImage, regions: regions)
    }
}

// MARK: - OCR Benchmark

public struct OCRBenchmarkResult: Sendable {
    public let detectorName: String
    public let averageLatencyMs: Double
    public let minLatencyMs: Double
    public let maxLatencyMs: Double
    public let detectedBlockCount: Int
    public let expectedBlockCount: Int
    public let tokenRecall: Double
    public let meanIoU: Double
}

public enum OCRBenchmarkRunner {
    public static func benchmark(
        detector: any ScreenTextDetector,
        workspace: SyntheticWorkspace,
        gazeHint: NormalizedPoint?,
        targetRegions: [SyntheticWorkspaceRegion],
        iterations: Int = 3
    ) throws -> OCRBenchmarkResult {
        var latenciesMs: [Double] = []
        var lastBlocks: [ScreenTextBlock] = []

        for _ in 0..<max(1, iterations) {
            let start = CFAbsoluteTimeGetCurrent()
            lastBlocks = try detector.detectTextBlocks(in: workspace.image, gazeHint: gazeHint)
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            latenciesMs.append(elapsedMs)
        }

        // Compute token recall against target regions
        let expectedTokens = targetRegions.reduce(into: Set<String>()) { acc, region in
            acc.formUnion(BlockIdentityMatcher.tokenize(region.fullText))
        }
        let detectedTokens = lastBlocks.reduce(into: Set<String>()) { acc, block in
            acc.formUnion(BlockIdentityMatcher.tokenize(block.text))
        }
        let matchedCount = expectedTokens.intersection(detectedTokens).count
        let recall = expectedTokens.isEmpty ? 1.0 : Double(matchedCount) / Double(expectedTokens.count)

        // Compute mean best-IoU across target regions
        var iouSum = 0.0
        for region in targetRegions {
            let bestIoU = lastBlocks.map { $0.boundingBox.iou(with: region.rect) }.max() ?? 0.0
            iouSum += bestIoU
        }
        let meanIoU = targetRegions.isEmpty ? 0.0 : iouSum / Double(targetRegions.count)

        let avgMs = latenciesMs.reduce(0.0, +) / Double(latenciesMs.count)
        return OCRBenchmarkResult(
            detectorName: detector.name,
            averageLatencyMs: avgMs,
            minLatencyMs: latenciesMs.min() ?? avgMs,
            maxLatencyMs: latenciesMs.max() ?? avgMs,
            detectedBlockCount: lastBlocks.count,
            expectedBlockCount: targetRegions.count,
            tokenRecall: recall,
            meanIoU: meanIoU
        )
    }
}

// MARK: - 30-Second Noisy Gaze Replay Benchmark

public struct GazeReplaySample: Sendable {
    public let gaze: GazeSample
    public let groundTruthRegionID: String
    public let isBriefGlance: Bool
    public let blocksForFrame: [ScreenTextBlock]
}

public struct StabilizerBenchmarkResult: Sendable {
    public let stabilizerName: String
    public let falseSwitchCount: Int
    public let trueSwitchCount: Int
    public let expectedTrueSwitches: Int
    public let averageSwitchLatencySec: Double
    public let maxSwitchLatencySec: Double
    public let lockStabilityPercent: Double
    public let totalTransitions: Int
}

/// Deterministic seeded PRNG for reproducible gaze noise & OCR box jitter benchmarks.
struct SplitMix64 {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }

    mutating func nextDouble() -> Double {
        Double(nextUInt64() >> 11) * (1.0 / Double(1 << 53))
    }

    mutating func nextGaussian(mean: Double = 0.0, stdDev: Double = 1.0) -> Double {
        let u1 = max(nextDouble(), 1e-12)
        let u2 = nextDouble()
        let z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * .pi * u2)
        return mean + z0 * stdDev
    }
}

public enum GazeReplayBenchmarkRunner {
    /// Generates a deterministic 30-second noisy gaze trace at 30 Hz (900 samples):
    /// - 0..6s: Reading Region 0 with 2 brief 0.4s glances away to Region 1 (2.0..2.4s, 4.2..4.6s)
    /// - 6..12s: Genuinely switched to Region 1 with 1 brief 0.35s glance to Region 2 (9.0..9.35s)
    /// - 12..18s: Genuinely switched to Region 2 with 1 brief 0.4s glance to Region 3 (15.0..15.4s)
    /// - 18..24s: Genuinely switched to Region 3
    /// - 24..30s: Returned to Region 0
    /// Injects realistic Gaussian fixation noise (σ = 0.012), occasional blinks, and per-frame OCR box jitter.
    public static func generateTrace(
        regions: [SyntheticWorkspaceRegion] = SyntheticWorkspaceRenderer.defaultRegions(),
        fps: Double = 30.0,
        duration: TimeInterval = 30.0,
        seed: UInt64 = 42
    ) -> [GazeReplaySample] {
        precondition(regions.count >= 4, "Need at least 4 regions for replay trace")
        var rng = SplitMix64(seed: seed)
        let totalFrames = Int((duration * fps).rounded())
        let dt = 1.0 / fps

        var samples: [GazeReplaySample] = []
        samples.reserveCapacity(totalFrames)

        for frame in 0..<totalFrames {
            let t = Double(frame) * dt

            // Ground-truth focus region
            let gtIndex: Int
            switch t {
            case 0.0..<6.0: gtIndex = 0
            case 6.0..<12.0: gtIndex = 1
            case 12.0..<18.0: gtIndex = 2
            case 18.0..<24.0: gtIndex = 3
            default: gtIndex = 0
            }

            // Brief glances away (must NOT cause a false lock switch!)
            var lookIndex = gtIndex
            var isGlance = false
            if (t >= 2.0 && t < 2.4) || (t >= 4.2 && t < 4.6) {
                lookIndex = 1
                isGlance = true
            } else if t >= 9.0 && t < 9.35 {
                lookIndex = 2
                isGlance = true
            } else if t >= 15.0 && t < 15.4 {
                lookIndex = 3
                isGlance = true
            }

            let targetRect = regions[lookIndex].rect
            // Slow reading sweep inside the target box + Gaussian gaze jitter
            let sweepX = sin(t * 2.1) * targetRect.width * 0.25
            let sweepY = cos(t * 0.9) * targetRect.height * 0.20
            let jitterX = rng.nextGaussian(stdDev: 0.012)
            let jitterY = rng.nextGaussian(stdDev: 0.012)

            let gazePoint = NormalizedPoint(
                x: targetRect.center.x + sweepX + jitterX,
                y: targetRect.center.y + sweepY + jitterY
            ).clamped()

            // Simulate occasional brief 100ms blinks
            let isBlink = (t >= 10.5 && t < 10.6) || (t >= 21.0 && t < 21.1)

            let gaze = GazeSample(
                timestamp: t,
                point: gazePoint,
                confidence: isBlink ? 0.1 : min(1.0, max(0.65, 0.92 + rng.nextGaussian(stdDev: 0.05))),
                source: .simulated,
                isBlinking: isBlink
            )

            // Inject minor OCR bounding box jitter (±0.004) and fresh random IDs per frame
            // to verify BlockIdentityMatcher continuity!
            let frameBlocks = regions.enumerated().map { idx, region in
                let dx = rng.nextGaussian(stdDev: 0.003)
                let dy = rng.nextGaussian(stdDev: 0.003)
                let jitteredRect = NormalizedRect(
                    x: min(max(region.rect.x + dx, 0.0), 1.0 - region.rect.width),
                    y: min(max(region.rect.y + dy, 0.0), 1.0 - region.rect.height),
                    width: region.rect.width,
                    height: region.rect.height
                )
                return ScreenTextBlock(
                    id: "raw-f\(frame)-r\(idx)",
                    boundingBox: jitteredRect,
                    text: region.fullText,
                    confidence: 0.95,
                    appName: "BenchmarkWorkspace",
                    windowTitle: region.label,
                    lineCount: region.lines.count
                )
            }

            samples.append(
                GazeReplaySample(
                    gaze: gaze,
                    groundTruthRegionID: regions[gtIndex].id,
                    isBriefGlance: isGlance,
                    blocksForFrame: frameBlocks
                )
            )
        }

        return samples
    }

    public static func evaluate(
        stabilizer: any GazeDwellStabilizer,
        trace: [GazeReplaySample],
        regions: [SyntheticWorkspaceRegion] = SyntheticWorkspaceRenderer.defaultRegions()
    ) -> StabilizerBenchmarkResult {
        stabilizer.reset()

        // True switch timestamps: 6.0, 12.0, 18.0, 24.0
        let switchEvents: [(time: TimeInterval, targetRegionID: String)] = [
            (6.0, regions[1].id),
            (12.0, regions[2].id),
            (18.0, regions[3].id),
            (24.0, regions[0].id)
        ]

        var switchLatencies: [TimeInterval] = []
        var resolvedSwitches = Set<Int>()
        var falseSwitches = 0
        var totalTransitions = 0
        var fixationFrames = 0
        var correctLockFrames = 0

        for sample in trace {
            let state = stabilizer.update(gaze: sample.gaze, blocks: sample.blocksForFrame)
            let lockedRegionID = state.lockedBlock.flatMap { locked in
                regions.max(by: {
                    $0.rect.iou(with: locked.boundingBox) < $1.rect.iou(with: locked.boundingBox)
                })?.id
            }

            if state.didTransition {
                totalTransitions += 1
                // Check if this transition switched onto a non-ground-truth region
                if let lockedRegionID, lockedRegionID != sample.groundTruthRegionID {
                    falseSwitches += 1
                }
            }

            // Measure switch latency for each true switch event
            for (idx, event) in switchEvents.enumerated() where !resolvedSwitches.contains(idx) {
                if sample.gaze.timestamp >= event.time && sample.gaze.timestamp < event.time + 5.9 {
                    if lockedRegionID == event.targetRegionID {
                        switchLatencies.append(sample.gaze.timestamp - event.time)
                        resolvedSwitches.insert(idx)
                    }
                }
            }

            // Lock stability: % of non-glance fixation frames locked to ground-truth target
            if !sample.isBriefGlance && !sample.gaze.isBlinking {
                fixationFrames += 1
                if lockedRegionID == sample.groundTruthRegionID {
                    correctLockFrames += 1
                }
            }
        }

        let avgLatency = switchLatencies.isEmpty
            ? .infinity
            : switchLatencies.reduce(0.0, +) / Double(switchLatencies.count)
        let maxLatency = switchLatencies.max() ?? .infinity
        let stabilityPct = fixationFrames > 0
            ? (Double(correctLockFrames) / Double(fixationFrames)) * 100.0
            : 0.0

        return StabilizerBenchmarkResult(
            stabilizerName: stabilizer.name,
            falseSwitchCount: falseSwitches,
            trueSwitchCount: resolvedSwitches.count,
            expectedTrueSwitches: switchEvents.count,
            averageSwitchLatencySec: avgLatency,
            maxSwitchLatencySec: maxLatency,
            lockStabilityPercent: stabilityPct,
            totalTransitions: totalTransitions
        )
    }
}
