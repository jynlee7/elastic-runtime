import Foundation

/// The fields of a runtime `state` line that the app reads so far. Unknown keys are ignored.
public struct RuntimeState: Decodable, Equatable, Sendable {
    public let seq: UInt64
    public let at: Double
    public let budget: UInt64
    public let paused: Bool
}

/// Splits a byte stream into newline-terminated lines and keeps a partial tail between reads.
public struct LineSplitter {
    private var pending = Data()

    public init() {}

    public mutating func feed(_ bytes: Data) -> [Data] {
        pending.append(bytes)
        var lines: [Data] = []
        while let nl = pending.firstIndex(of: 10) {
            lines.append(Data(pending[pending.startIndex..<nl]))
            pending = Data(pending[(nl + 1)...])
        }
        return lines
    }
}
