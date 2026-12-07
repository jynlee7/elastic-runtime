import Foundation

/// `<darwin user temp dir>/elastic-<uid>.sock`, where `elastic run` listens. The directory comes
/// from `confstr`, not `$TMPDIR`, because a login item and a shell can see different environments.
public func defaultSocketPath() -> String {
    var buf = [CChar](repeating: 0, count: Int(PATH_MAX))
    let n = confstr(_CS_DARWIN_USER_TEMP_DIR, &buf, buf.count)
    let dir = n > 0 ? String(cString: buf) : NSTemporaryDirectory()
    return (dir.hasSuffix("/") ? dir : dir + "/") + "elastic-\(getuid()).sock"
}

public enum RuntimeEvent: Sendable {
    case state(RuntimeState)
    /// Connected, but the latest line did not decode: the runtime speaks a newer protocol.
    case incompatible
    case disconnected
}

/// Subscribes to the runtime's socket on a background thread and reconnects every `retry` seconds
/// while the runtime is down. Each batch of lines read yields only the last, because every line
/// is a full snapshot.
public final class RuntimeClient: @unchecked Sendable {
    private let path: String
    private let retry: TimeInterval
    private let onEvent: @Sendable (RuntimeEvent) -> Void
    private let gate = NSCondition()
    private var fd: Int32 = -1
    private var stopped = false

    public init(path: String, retry: TimeInterval = 1, onEvent: @escaping @Sendable (RuntimeEvent) -> Void) {
        self.path = path
        self.retry = retry
        self.onEvent = onEvent
    }

    public func start() {
        Thread.detachNewThread { [self] in run() }
    }

    public func stop() {
        gate.lock()
        stopped = true
        if fd >= 0 { shutdown(fd, SHUT_RDWR) }
        gate.broadcast()
        gate.unlock()
    }

    /// Sends `{"pause":paused}`. The next state line carries the answer. Dropped while disconnected.
    public func setPaused(_ paused: Bool) {
        send(Data("{\"pause\":\(paused)}\n".utf8))
    }

    /// Sends `{"game":{"bundle_id":…,"treat":…}}`. The next state line carries the answer. Dropped
    /// while disconnected.
    public func setGame(bundleId: String, treat: Bool) {
        let request: [String: Any] = ["game": ["bundle_id": bundleId, "treat": treat] as [String: Any]]
        guard let json = try? JSONSerialization.data(withJSONObject: request) else { return }
        send(json + [10])
    }

    private func send(_ bytes: Data) {
        gate.lock()
        defer { gate.unlock() }
        guard fd >= 0 else { return }
        _ = bytes.withUnsafeBytes { write(fd, $0.baseAddress, bytes.count) }
    }

    private func run() {
        while true {
            gate.lock()
            if stopped { gate.unlock(); return }
            gate.unlock()
            if let connected = connect() {
                gate.lock()
                fd = connected
                let wasStopped = stopped
                gate.unlock()
                if !wasStopped { read(connected) }
                gate.lock()
                fd = -1
                gate.unlock()
                close(connected)
                onEvent(.disconnected)
            }
            gate.lock()
            if !stopped { _ = gate.wait(until: Date(timeIntervalSinceNow: retry)) }
            let done = stopped
            gate.unlock()
            if done { return }
        }
    }

    private func connect() -> Int32? {
        let sock = socket(AF_UNIX, SOCK_STREAM, 0)
        guard sock >= 0 else { return nil }
        var on: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            path.utf8CString.withUnsafeBytes {
                buf.copyMemory(from: UnsafeRawBufferPointer(rebasing: $0.prefix(buf.count - 1)))
            }
        }
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(sock, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
        if !ok { close(sock) }
        return ok ? sock : nil
    }

    private func read(_ sock: Int32) {
        var splitter = LineSplitter()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = Darwin.read(sock, &chunk, chunk.count)
            if n <= 0 { return }
            guard let line = splitter.feed(Data(chunk[0..<n])).last else { continue }
            do {
                onEvent(.state(try JSONDecoder().decode(RuntimeState.self, from: line)))
            } catch {
                FileHandle.standardError.write(Data("bad state line: \(error)\n".utf8))
                onEvent(.incompatible)
            }
        }
    }
}
