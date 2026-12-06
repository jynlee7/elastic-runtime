import XCTest
@testable import ElasticMenuCore

/// Runs the probes' fake `server.py`, which speaks the design's protocol: a state line on connect
/// and on each change, latest wins, and `{"pause":bool}` requests.
private final class FakeServer {
    let process = Process()
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("em-\(UUID().uuidString.prefix(8))")
    var path: String { dir.appendingPathComponent("s.sock").path }

    init() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    func start() throws {
        let script = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("docs/design/probes/stage5/server.py").path
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["python3", "-I", script, path]
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        for _ in 0..<100 where !FileManager.default.fileExists(atPath: path) { Thread.sleep(forTimeInterval: 0.05) }
    }

    func stop() {
        if process.isRunning { process.terminate(); process.waitUntilExit() }
        try? FileManager.default.removeItem(at: dir)
    }
}

private final class Events: @unchecked Sendable {
    private let lock = NSCondition()
    private var items: [RuntimeEvent] = []

    func add(_ event: RuntimeEvent) { lock.lock(); items.append(event); lock.broadcast(); lock.unlock() }

    /// Waits until some event after the first `after` ones satisfies `match`.
    @discardableResult
    func wait(after: Int = 0, timeout: TimeInterval = 5, _ match: (RuntimeEvent) -> Bool) -> Int? {
        let deadline = Date(timeIntervalSinceNow: timeout)
        lock.lock(); defer { lock.unlock() }
        while true {
            if let i = items.indices.dropFirst(after).first(where: { match(items[$0]) }) { return i + 1 }
            if !lock.wait(until: deadline) { return nil }
        }
    }
}

private func isMarked(_ id: String, _ marked: Bool) -> (RuntimeEvent) -> Bool {
    {
        if case .state(let s) = $0 { return s.candidates.first { $0.bundleId == id }?.marked == marked }
        return false
    }
}

private func isPaused(_ paused: Bool) -> (RuntimeEvent) -> Bool {
    { if case .state(let s) = $0 { return s.paused == paused } else { return false } }
}

/// Accepts one client, sends `lines` with a newline after each, and keeps the connection open.
private func startLineServer(_ server: FakeServer, lines: [String]) throws {
    let script = """
        import os, socket, sys, time
        s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen()
        c, _ = s.accept()
        for line in sys.argv[2:]: c.sendall((line + "\\n").encode()); time.sleep(0.1)
        time.sleep(30)
        """
    server.process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    server.process.arguments = ["python3", "-I", "-c", script, server.path] + lines
    try server.process.run()
    for _ in 0..<100 where !FileManager.default.fileExists(atPath: server.path) { Thread.sleep(forTimeInterval: 0.05) }
}

final class RuntimeClientTests: XCTestCase {
    /// A runtime whose lines this app cannot decode leaves the client in an explicit incompatible
    /// state, not a stale snapshot and not "not running" (#63).
    func testEveryLineFailingToDecodeIsIncompatible() throws {
        let server = try FakeServer()
        defer { server.stop() }
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                    .deletingLastPathComponent().appendingPathComponent("fixtures/state.json"))) as? [String: Any])
        object["pressure"] = "extreme"
        let badPressure = try String(decoding: JSONSerialization.data(withJSONObject: object), as: UTF8.self)
        object["budget_renamed"] = object.removeValue(forKey: "budget")
        let renamed = try String(decoding: JSONSerialization.data(withJSONObject: object), as: UTF8.self)
        try startLineServer(server, lines: [badPressure, renamed])
        let events = Events()
        let client = RuntimeClient(path: server.path, retry: 0.2, onEvent: events.add)
        client.start()
        defer { client.stop() }

        let first = try XCTUnwrap(events.wait { if case .incompatible = $0 { true } else { false } })
        XCTAssertNotNil(events.wait(after: first) { if case .incompatible = $0 { true } else { false } })
        XCTAssertNil(
            events.wait(timeout: 0.5) { if case .incompatible = $0 { false } else { true } },
            "only incompatible events while every line fails")
    }

    func testPauseAndResumeRoundTrip() throws {
        let server = try FakeServer()
        defer { server.stop() }
        try server.start()
        let events = Events()
        let client = RuntimeClient(path: server.path, retry: 0.2, onEvent: events.add)
        client.start()
        defer { client.stop() }

        XCTAssertNotNil(events.wait(isPaused(false)), "no state line on connect")
        client.setPaused(true)
        let paused = try XCTUnwrap(events.wait(isPaused(true)), "pause was not acknowledged by a state line")
        client.setPaused(false)
        XCTAssertNotNil(events.wait(after: paused, isPaused(false)), "resume was not acknowledged")
    }

    func testMarkingAndUnmarkingAnAppRoundTrips() throws {
        let server = try FakeServer()
        defer { server.stop() }
        try server.start()
        let events = Events()
        let client = RuntimeClient(path: server.path, retry: 0.2, onEvent: events.add)
        client.start()
        defer { client.stop() }
        let steam = "com.valvesoftware.steam"

        XCTAssertNotNil(events.wait(isMarked(steam, false)), "no candidate list on connect")
        client.setGame(bundleId: steam, treat: true)
        let marked = try XCTUnwrap(events.wait(isMarked(steam, true)), "the mark was not acknowledged")
        client.setGame(bundleId: steam, treat: false)
        XCTAssertNotNil(events.wait(after: marked, isMarked(steam, false)), "the unmark was not acknowledged")
    }

    /// The probe server closes the connection on a request the runtime would reject.
    func testAMalformedRequestClosesTheConnectionAndTheClientReconnects() throws {
        let server = try FakeServer()
        defer { server.stop() }
        try server.start()
        let events = Events()
        let client = RuntimeClient(path: server.path, retry: 0.2, onEvent: events.add)
        client.start()
        defer { client.stop() }
        let first = try XCTUnwrap(events.wait { if case .state = $0 { true } else { false } })

        client.setGame(bundleId: "not a bundle id", treat: true)
        let down = try XCTUnwrap(events.wait(after: first) { if case .disconnected = $0 { true } else { false } })
        XCTAssertNotNil(events.wait(after: down) { if case .state = $0 { true } else { false } })
    }

    func testReconnectsAfterTheRuntimeRestarts() throws {
        let server = try FakeServer()
        defer { server.stop() }
        try server.start()
        let events = Events()
        let client = RuntimeClient(path: server.path, retry: 1, onEvent: events.add)
        client.start()
        defer { client.stop() }
        let first = try XCTUnwrap(events.wait { if case .state = $0 { true } else { false } })

        server.process.terminate()
        server.process.waitUntilExit()
        let down = try XCTUnwrap(events.wait(after: first) { if case .disconnected = $0 { true } else { false } })

        let restarted = Process()
        restarted.executableURL = server.process.executableURL
        restarted.arguments = server.process.arguments
        restarted.standardOutput = FileHandle.nullDevice
        try restarted.run()
        defer { restarted.terminate(); restarted.waitUntilExit() }
        let started = Date()
        XCTAssertNotNil(events.wait(after: down, timeout: 3) { if case .state = $0 { true } else { false } })
        XCTAssertLessThan(Date().timeIntervalSince(started), 2.5, "reconnect should take about 1 s")
    }
}
