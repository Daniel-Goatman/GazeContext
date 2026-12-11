import XCTest
@testable import GazeContextCore

final class GazeContextCoreTests: XCTestCase {
    func testContextIndexDeduplicatesSimilarBlocks() {
        let index = ContextIndex(similarityThreshold: 0.7)
        let b1 = ScreenTextBlock(
            id: "b1",
            boundingBox: NormalizedRect(x: 0.1, y: 0.1, width: 0.3, height: 0.2),
            text: "func handleAuth(token: String) throws -> Session",
            confidence: 0.95,
            appName: "Xcode"
        )
        let b2 = ScreenTextBlock(
            id: "b2",
            boundingBox: NormalizedRect(x: 0.1, y: 0.12, width: 0.3, height: 0.2),
            text: "func handleAuth(token: String) throws -> Session {",
            confidence: 0.94,
            appName: "Xcode"
        )

        let r1 = index.register(block: b1, timestamp: 1.0, dwellIncrement: 3.0)
        let r2 = index.register(block: b2, timestamp: 12.0, dwellIncrement: 2.5)

        XCTAssertTrue(r1.isNew)
        XCTAssertFalse(r2.isNew)
        XCTAssertEqual(r1.chunk.id, "ctx-1")
        XCTAssertEqual(r2.chunk.id, "ctx-1")
        XCTAssertEqual(index.chunks.count, 1)
        XCTAssertEqual(index.chunks[0].visitCount, 2)
        XCTAssertEqual(index.chunks[0].totalDwellSeconds, 5.5, accuracy: 0.001)
    }

    func testTranscriptAssemblerMarkdownFormat() {
        let index = ContextIndex()
        let block = ScreenTextBlock(
            id: "b1",
            boundingBox: NormalizedRect(x: 0.1, y: 0.2, width: 0.4, height: 0.3),
            text: "let retryLimit = 3",
            confidence: 0.98,
            appName: "Cursor",
            windowTitle: "NetworkClient.swift"
        )
        let (chunk, _) = index.register(block: block, timestamp: 2.0, dwellIncrement: 4.0)
        let segs = [
            TranscriptSegment(startTime: 1.0, endTime: 4.0, text: "Increase this retry limit to five.", contextRefID: chunk.id)
        ]
        let md = TranscriptAssembler().renderMarkdown(
            sessionTitle: "GazeContext Session",
            segments: segs,
            chunks: index.chunks
        )
        XCTAssertTrue(md.contains("**[ctx-1]** Increase this retry limit to five."))
        XCTAssertTrue(md.contains("### [ctx-1]"))
        XCTAssertTrue(md.contains("let retryLimit = 3"))
    }
}
