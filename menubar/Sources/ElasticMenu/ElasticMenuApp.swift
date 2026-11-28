import ElasticMenuCore
import Foundation
import SwiftUI

/// Reads state lines from the runtime socket on a background thread. When `ELASTIC_MENU_TRACE`
/// names a file, appends `<seq> <unix seconds>` for each line applied.
@MainActor final class Model: ObservableObject {
    @Published var state: RuntimeState?

    var summary: String {
        guard let state else { return "Not connected" }
        return "Budget \(gib(state.budget)) GiB"
    }

    var title: String {
        guard let state else { return "-" }
        return "\(gib(state.budget))G"
    }

    init(path: String) {
        let trace = ProcessInfo.processInfo.environment["ELASTIC_MENU_TRACE"]
        Thread.detachNewThread { [weak self] in Model.read(path: path, trace: trace, into: self) }
    }

    nonisolated private static func connect(path: String) -> Int32? {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            path.utf8CString.withUnsafeBytes {
                buf.copyMemory(from: UnsafeRawBufferPointer(rebasing: $0.prefix(buf.count - 1)))
            }
        }
        let ok = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) == 0
            }
        }
        if !ok { close(fd) }
        return ok ? fd : nil
    }

    nonisolated private static func read(path: String, trace: String?, into model: Model?) {
        guard let fd = connect(path: path) else {
            FileHandle.standardError.write(Data("connect to \(path) failed\n".utf8))
            return
        }
        defer { close(fd) }
        let traceHandle = trace.flatMap { path -> FileHandle? in
            if !FileManager.default.fileExists(atPath: path) {
                FileManager.default.createFile(atPath: path, contents: nil)
            }
            return FileHandle(forWritingAtPath: path)
        }
        _ = try? traceHandle?.seekToEnd()
        var splitter = LineSplitter()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = Darwin.read(fd, &chunk, chunk.count)
            if n <= 0 { return }
            for line in splitter.feed(Data(chunk[0..<n])) {
                guard let state = try? JSONDecoder().decode(RuntimeState.self, from: line) else { continue }
                DispatchQueue.main.async {
                    model?.state = state
                    let stamp = "\(state.seq) \(Date().timeIntervalSince1970)\n"
                    try? traceHandle?.write(contentsOf: Data(stamp.utf8))
                }
            }
        }
    }
}

func gib(_ bytes: UInt64) -> String { String(format: "%.1f", Double(bytes) / 1_073_741_824) }

@main struct ElasticMenu: App {
    @StateObject private var model = Model(path: CommandLine.arguments.dropFirst().first ?? "")

    init() { NSApplication.shared.setActivationPolicy(.accessory) }

    var body: some Scene {
        MenuBarExtra {
            Text(model.summary)
            Divider()
            Button("Quit") { NSApplication.shared.terminate(nil) }
        } label: {
            Text(model.title)
        }
    }
}
