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

private func isPaused(_ paused: Bool) -> (RuntimeEvent) -> Bool {
    { if case .state(let s) = $0 { return s.paused == paused } else { return false } }
}

final class RuntimeClientTests: XCTestCase {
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
