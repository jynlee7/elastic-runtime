import XCTest
@testable import ElasticMenuCore

private let fixtureURL = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("fixtures/state.json")

/// The fixture is a line from the Rust serializer (`menubar_fixture_matches_the_serializer`).
private func fixture() throws -> Data { try Data(contentsOf: fixtureURL) }

private func decode(_ json: [String: Any]) throws -> RuntimeState {
    try JSONDecoder().decode(RuntimeState.self, from: JSONSerialization.data(withJSONObject: json))
}

private func fixtureObject() throws -> [String: Any] {
    try XCTUnwrap(JSONSerialization.jsonObject(with: fixture()) as? [String: Any])
}

final class RuntimeStateTests: XCTestCase {
    func testDecodesTheRustFixture() throws {
        let state = try JSONDecoder().decode(RuntimeState.self, from: fixture())
        let mib: UInt64 = 1 << 20
        XCTAssertEqual(
            state,
            RuntimeState(
                seq: 7, at: 1_700_000_001.5, budget: 2048 * mib, full: 6144 * mib, floor: 2048 * mib,
                resident: 1600 * mib, footprint: 20 * mib, pressure: .warn, paused: false, games: ["Chess", "Steam"],
                candidates: [
                    .init(bundleId: "com.apple.TextEdit", name: "TextEdit", marked: false),
                    .init(bundleId: "com.valvesoftware.steam", name: "Steam", marked: true),
                ],
                gamesFileError: nil,
                lastResize: .init(at: 1_700_000_001.0, from: 6144 * mib, to: 2048 * mib, cause: .game("Chess"))))
        XCTAssertEqual(
            state.rows,
            [
                "Budget 2.0 of 6.0 GiB", "Holding 1.6 GiB (model) + 20 MiB", "Memory pressure warn", "Playing Chess, Steam",
                "Last resize shrank for Chess",
            ])
    }

    /// The memory row counts the mapped model in RAM, which `footprint` leaves out, and not the
    /// loader's charge, which can include pages macOS took (#137).
    func testMemoryRowShowsTheModelInRamNotTheChargeOrOnlyTheFootprint() throws {
        var object = try fixtureObject()
        object["charged"] = 1_363_148_800  // 1300 MiB charged, of which macOS took some
        object["resident"] = 1_276_538_880  // 1217.4 MiB, a warmed 1.7B q4_k_m at --budget 1300
        object["footprint"] = 21_390_950  // 20.4 MiB
        XCTAssertEqual(try decode(object).rows[1], "Holding 1.2 GiB (model) + 20 MiB")
    }

    /// Every field the app reads must fail the decode when the runtime renames it.
    func testRenamingAnyReadFieldFails() throws {
        let object = try fixtureObject()
        for key in ["seq", "at", "budget", "full", "floor", "resident", "footprint", "pressure", "paused", "games", "candidates", "games_file_error", "last_resize"] {
            var renamed = object
            renamed["\(key)_renamed"] = renamed.removeValue(forKey: key)
            XCTAssertThrowsError(try decode(renamed), "renaming \(key) must fail")
        }
        for key in ["bundle_id", "name", "marked"] {
            var root = object
            var list = try XCTUnwrap(root["candidates"] as? [[String: Any]])
            list[0]["\(key)_renamed"] = list[0].removeValue(forKey: key)
            root["candidates"] = list
            XCTAssertThrowsError(try decode(root), "renaming candidates.\(key) must fail")
        }
        for (path, keys) in [("last_resize", ["at", "from", "to", "cause"]), ("last_resize.cause", ["kind", "name"])] {
            for key in keys {
                var root = object
                var resize = try XCTUnwrap(root["last_resize"] as? [String: Any])
                if path == "last_resize" {
                    resize["\(key)_renamed"] = resize.removeValue(forKey: key)
                } else {
                    var cause = try XCTUnwrap(resize["cause"] as? [String: Any])
                    cause["\(key)_renamed"] = cause.removeValue(forKey: key)
                    resize["cause"] = cause
                }
                root["last_resize"] = resize
                XCTAssertThrowsError(try decode(root), "renaming \(path).\(key) must fail")
            }
        }
    }

    func testIgnoresUnknownKeysAndAcceptsNullLastResize() throws {
        var object = try fixtureObject()
        object["added_later"] = [1]
        object["last_resize"] = NSNull()
        let state = try decode(object)
        XCTAssertNil(state.lastResize)
        XCTAssertEqual(state.rows.last, "No resize yet")
    }

    func testCauseTable() throws {
        let cases: [(String, String)] = [
            (#"{"kind":"game","name":"Chess"}"#, "shrank for Chess"),
            (#"{"kind":"pressure"}"#, "shrank for memory pressure"),
            (#"{"kind":"games_quit","name":"Chess"}"#, "grew after Chess quit"),
            (#"{"kind":"pressure_eased"}"#, "grew after pressure eased"),
            (#"{"kind":"paused"}"#, "grew, resizing paused"),
            (#"{"kind":"resumed"}"#, "shrank when resizing resumed"),
        ]
        for (json, text) in cases {
            let cause = try JSONDecoder().decode(RuntimeState.Cause.self, from: Data(json.utf8))
            XCTAssertEqual(RuntimeState.Resize(at: 0, from: 6 << 30, to: 2 << 30, cause: cause).menuText, text)
        }
        XCTAssertEqual(
            try JSONDecoder().decode(RuntimeState.Cause.self, from: Data(#"{"kind":"new"}"#.utf8)), .other("new"))
        XCTAssertThrowsError(
            try JSONDecoder().decode(RuntimeState.Cause.self, from: Data(#"{"kind":"game"}"#.utf8)),
            "a known kind still needs its fields")
    }

    /// A cause added to the runtime after this app was built still decodes and shows (#63).
    func testUnknownCauseKindDecodesAndRenders() throws {
        var object = try fixtureObject()
        var resize = try XCTUnwrap(object["last_resize"] as? [String: Any])
        resize["cause"] = ["kind": "idle"]
        object["last_resize"] = resize
        XCTAssertEqual(try decode(object).rows.last, "Last resize shrank to 2.0 GiB (idle)")

        resize["from"] = resize["to"]
        resize["to"] = 6_442_450_944
        resize["cause"] = ["kind": "request", "by": "someone"]
        object["last_resize"] = resize
        XCTAssertEqual(try decode(object).rows.last, "Last resize grew to 6.0 GiB (request)")
    }

    func testGamesFileErrorIsShownUntilASaveWorks() throws {
        var object = try fixtureObject()
        object["games_file_error"] = "cannot save /g/games.json: Permission denied (os error 13)"
        let failed = try decode(object)
        XCTAssertEqual(failed.gamesFileRow, "Game list: cannot save /g/games.json: Permission denied (os error 13)")
        XCTAssertEqual(failed.rows.last, failed.gamesFileRow)
        XCTAssertEqual(failed.treatRows, [failed.gamesFileRow])

        object["games_file_error"] = NSNull()
        let saved = try decode(object)
        XCTAssertNil(saved.gamesFileError)
        XCTAssertNil(saved.gamesFileRow)
        XCTAssertEqual(saved.rows.last, "Last resize shrank for Chess")
        XCTAssertEqual(saved.treatRows, [])

        object["games_file_error"] = 13
        XCTAssertThrowsError(try decode(object), "a non-string error must fail")
    }

    /// A games file set aside at start names the moved file in the menu until a save works (#132).
    func testGamesFileSetAsideAtStartShowsAboveTheCandidates() throws {
        var object = try fixtureObject()
        let why = "/g/games.json is not valid (expected value at line 1 column 1); moved to /g/games.json.bad"
        object["games_file_error"] = why
        object["candidates"] = []
        let state = try decode(object)
        XCTAssertEqual(state.rows.last, "Game list: \(why)")
        XCTAssertEqual(state.treatRows, ["Game list: \(why)", RuntimeState.noCandidatesTitle])
    }

    func testCandidatesMayBeEmpty() throws {
        var object = try fixtureObject()
        object["candidates"] = []
        XCTAssertEqual(try decode(object).candidates, [])
    }

    func testPausedTitleAndLabel() throws {
        var object = try fixtureObject()
        object["paused"] = true
        XCTAssertEqual(try decode(object).title, "2.0G \u{23F8}")
        XCTAssertEqual(RuntimeState.pauseTitle, "Pause resizing (keep full budget)")
    }

    func testAccessibilityTitleNamesTheAppBudgetTotalAndPause() throws {
        var object = try fixtureObject()
        let state = try decode(object)
        XCTAssertEqual(
            state.accessibilityTitle, "Elastic runtime, budget \(gib(state.budget)) of \(gib(state.full)) GiB")
        object["paused"] = true
        XCTAssertEqual(
            try decode(object).accessibilityTitle,
            "Elastic runtime, budget \(gib(state.budget)) of \(gib(state.full)) GiB, resizing paused")
        XCTAssertEqual(RuntimeState.notRunningAccessibilityTitle, "Elastic runtime not running")
    }

    func testSplitterKeepsPartialTailAcrossReads() {
        var splitter = LineSplitter()
        XCTAssertEqual(splitter.feed(Data("ab\ncd".utf8)), [Data("ab".utf8)])
        XCTAssertEqual(splitter.feed(Data("e\n\n".utf8)), [Data("cde".utf8), Data()])
    }

    func testDefaultSocketPath() {
        let path = defaultSocketPath()
        XCTAssertTrue(path.hasSuffix("/elastic-\(getuid()).sock"), path)
        XCTAssertLessThan(path.utf8.count, 104)
    }
}
