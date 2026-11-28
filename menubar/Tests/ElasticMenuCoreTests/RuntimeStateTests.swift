import XCTest
@testable import ElasticMenuCore

final class RuntimeStateTests: XCTestCase {
    func testDecodesStateLineAndIgnoresUnknownKeys() throws {
        let line = #"{"line":"state","seq":7,"at":1.5,"budget":2147483648,"paused":true,"extra":[1]}"#
        let state = try JSONDecoder().decode(RuntimeState.self, from: Data(line.utf8))
        XCTAssertEqual(state, RuntimeState(seq: 7, at: 1.5, budget: 2_147_483_648, paused: true))
    }

    func testSplitterKeepsPartialTailAcrossReads() {
        var splitter = LineSplitter()
        XCTAssertEqual(splitter.feed(Data("ab\ncd".utf8)), [Data("ab".utf8)])
        XCTAssertEqual(splitter.feed(Data("e\n\n".utf8)), [Data("cde".utf8), Data()])
    }
}
