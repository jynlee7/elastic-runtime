// Throwaway: a MenuBarExtra that reads newline-delimited JSON state from a Unix socket.
// Build: swiftc -parse-as-library -O menubar.swift -o menubar
import SwiftUI
import Foundation

struct Cause: Decodable { let kind: String; let name: String? }
struct Resize: Decodable { let from: UInt64; let to: UInt64; let cause: Cause }
struct State: Decodable {
    let seq: UInt64; let at: Double; let budget: UInt64; let footprint: UInt64
    let pressure: String; let paused: Bool; let last_resize: Resize?
}

@MainActor final class Model: ObservableObject {
    @Published var state: State?
    private var fd: Int32 = -1

    init(path: String) {
        Thread.detachNewThread { [weak self] in self?.read(path: path) }
        if ProcessInfo.processInfo.environment["AUTOPAUSE"] != nil {
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self.setPaused(true) }
        }
    }

    nonisolated private func read(path: String) {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        var addr = sockaddr_un(); addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            _ = path.utf8CString.withUnsafeBytes { buf.copyMemory(from: UnsafeRawBufferPointer(rebasing: $0.prefix(buf.count - 1))) }
        }
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
        guard ok else { FileHandle.standardError.write("connect failed\n".data(using: .utf8)!); return }
        DispatchQueue.main.async { self.fd = fd }
        var pending = Data(); var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = Darwin.read(fd, &chunk, chunk.count)
            if n <= 0 { return }
            pending.append(contentsOf: chunk[0..<n])
            while let nl = pending.firstIndex(of: 10) {
                let line = pending[pending.startIndex..<nl]; pending = pending[(nl + 1)...]
                guard let s = try? JSONDecoder().decode(State.self, from: line) else { continue }
                DispatchQueue.main.async {
                    self.state = s
                    let lag = Date().timeIntervalSince1970 - s.at
                    print(String(format: "seq %llu applied, lag %.2f ms, paused %d", s.seq, lag * 1000, s.paused ? 1 : 0))
                    fflush(stdout)
                }
            }
        }
    }

    func setPaused(_ paused: Bool) {
        let line = "{\"pause\":\(paused)}\n"
        _ = line.withCString { Darwin.write(fd, $0, strlen($0)) }
    }
}

func gib(_ b: UInt64) -> String { String(format: "%.1f", Double(b) / 1_073_741_824) }

@main struct MenuBar: App {
    @StateObject var model = Model(path: CommandLine.arguments[1])
    init() { NSApplication.shared.setActivationPolicy(.accessory) }
    var body: some Scene {
        MenuBarExtra {
            if let s = model.state {
                Text("Budget \(gib(s.budget)) GiB, footprint \(gib(s.footprint)) GiB")
                Text("Pressure \(s.pressure)")
                if let r = s.last_resize {
                    Text("\(r.to < r.from ? "Shrank" : "Grew") for \(r.cause.name ?? r.cause.kind)")
                }
                Button(s.paused ? "Resume resizing" : "Pause resizing") { model.setPaused(!s.paused) }
            } else { Text("Not connected") }
            Divider()
            Button("Quit") { NSApplication.shared.terminate(nil) }
        } label: {
            Text(model.state.map { "\(gib($0.budget))G\($0.paused ? " ⏸" : "")" } ?? "–")
        }
    }
}
