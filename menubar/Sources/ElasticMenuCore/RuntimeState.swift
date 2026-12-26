import Foundation

/// The fields of a runtime `state` line that the app reads. Unknown keys are ignored. A missing
/// or retyped key fails the decode, `last_resize` included (a null is `nil`, an absent key is an
/// error), so a renamed field in the runtime cannot pass silently.
public struct RuntimeState: Decodable, Equatable, Sendable {
    public let seq: UInt64
    public let at: Double
    public let budget: UInt64
    public let full: UInt64
    public let floor: UInt64
    /// Model bytes the runtime holds that are in RAM, as `mincore` measures them.
    public let resident: UInt64
    /// The runtime's own memory besides the model: the kernel's footprint leaves out mapped weights.
    public let footprint: UInt64
    public let pressure: Pressure
    public let paused: Bool
    public let games: [String]
    public let candidates: [Candidate]
    /// Why the marked apps are not safe in the games file: a save failed, or the file was not valid
    /// at start and was set aside. `nil` once a save works.
    public let gamesFileError: String?
    public let lastResize: Resize?

    private enum CodingKeys: String, CodingKey {
        case seq, at, budget, full, floor, resident, footprint, pressure, paused, games, candidates
        case gamesFileError = "games_file_error"
        case lastResize = "last_resize"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        seq = try c.decode(UInt64.self, forKey: .seq)
        at = try c.decode(Double.self, forKey: .at)
        budget = try c.decode(UInt64.self, forKey: .budget)
        full = try c.decode(UInt64.self, forKey: .full)
        floor = try c.decode(UInt64.self, forKey: .floor)
        resident = try c.decode(UInt64.self, forKey: .resident)
        footprint = try c.decode(UInt64.self, forKey: .footprint)
        pressure = try c.decode(Pressure.self, forKey: .pressure)
        paused = try c.decode(Bool.self, forKey: .paused)
        games = try c.decode([String].self, forKey: .games)
        candidates = try c.decode([Candidate].self, forKey: .candidates)
        gamesFileError = try c.decode(String?.self, forKey: .gamesFileError)
        lastResize = try c.decode(Resize?.self, forKey: .lastResize)
    }

    public init(
        seq: UInt64, at: Double, budget: UInt64, full: UInt64, floor: UInt64, resident: UInt64,
        footprint: UInt64, pressure: Pressure, paused: Bool, games: [String], candidates: [Candidate],
        gamesFileError: String?, lastResize: Resize?
    ) {
        self.seq = seq
        self.at = at
        self.budget = budget
        self.full = full
        self.floor = floor
        self.resident = resident
        self.footprint = footprint
        self.pressure = pressure
        self.paused = paused
        self.games = games
        self.candidates = candidates
        self.gamesFileError = gamesFileError
        self.lastResize = lastResize
    }

    /// An app the user can mark as a game. The runtime lists the running apps that declare no game
    /// category, and the marked apps that are not running.
    public struct Candidate: Decodable, Equatable, Sendable {
        public let bundleId: String
        public let name: String
        public let marked: Bool

        public init(bundleId: String, name: String, marked: Bool) {
            self.bundleId = bundleId
            self.name = name
            self.marked = marked
        }

        private enum CodingKeys: String, CodingKey {
            case bundleId = "bundle_id"
            case name, marked
        }
    }

    public enum Pressure: String, Decodable, Equatable, Sendable {
        case normal, warn, critical
    }

    public struct Resize: Decodable, Equatable, Sendable {
        public let at: Double
        public let from: UInt64
        public let to: UInt64
        public let cause: Cause

        public init(at: Double, from: UInt64, to: UInt64, cause: Cause) {
            self.at = at
            self.from = from
            self.to = to
            self.cause = cause
        }

        /// The menu text for this resize. A cause the app does not know shows its kind and the size.
        public var menuText: String {
            switch cause {
            case .game(let name): "shrank for \(name)"
            case .pressure: "shrank for memory pressure"
            case .gamesQuit(let name): "grew after \(name) quit"
            case .pressureEased: "grew after pressure eased"
            case .paused: "grew, resizing paused"
            case .resumed: "shrank when resizing resumed"
            case .other(let kind): "\(to < from ? "shrank" : "grew") to \(gib(to)) GiB (\(kind))"
            }
        }
    }

    /// Why the runtime resized. `name` is the game for `game` and `gamesQuit`. `other` holds a kind
    /// added to the runtime after this app was built, so a new cause cannot fail the whole line.
    public enum Cause: Decodable, Equatable, Sendable {
        case game(String)
        case pressure
        case gamesQuit(String)
        case pressureEased
        case paused
        case resumed
        case other(String)

        private enum CodingKeys: String, CodingKey { case kind, name }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            switch try c.decode(String.self, forKey: .kind) {
            case "game": self = .game(try c.decode(String.self, forKey: .name))
            case "pressure": self = .pressure
            case "games_quit": self = .gamesQuit(try c.decode(String.self, forKey: .name))
            case "pressure_eased": self = .pressureEased
            case "paused": self = .paused
            case "resumed": self = .resumed
            case let kind: self = .other(kind)
            }
        }
    }
}

/// The menu's rows for one snapshot, as plain text.
public extension RuntimeState {
    static let pauseTitle = "Pause resizing (keep full budget)"
    static let treatTitle = "Treat as game"
    static let noCandidatesTitle = "No other apps running"

    var rows: [String] {
        [
            "Budget \(gib(budget)) of \(gib(full)) GiB",
            "Holding \(gib(resident)) GiB (model) + \(mib(footprint)) MiB",
            "Memory pressure \(pressure.rawValue)",
            games.isEmpty ? "No games running" : "Playing \(games.joined(separator: ", "))",
            lastResize.map { "Last resize \($0.menuText)" } ?? "No resize yet",
        ] + [gamesFileRow].compactMap { $0 }
    }

    /// Shown in the main rows and atop the "Treat as game" submenu while marks are not saved.
    var gamesFileRow: String? { gamesFileError.map { "Game list: \($0)" } }

    /// The rows of the "Treat as game" submenu above the candidates' toggles.
    var treatRows: [String] {
        [gamesFileRow].compactMap { $0 } + (candidates.isEmpty ? [Self.noCandidatesTitle] : [])
    }

    /// The text beside the icon.
    var title: String { paused ? "\(gib(budget))G ⏸" : "\(gib(budget))G" }

    /// What VoiceOver reads for the menu bar item: the app, the budget with its total and unit, and
    /// whether resizing is paused.
    var accessibilityTitle: String {
        "Elastic runtime, budget \(gib(budget)) of \(gib(full)) GiB" + (paused ? ", resizing paused" : "")
    }

    static let symbol = "memorychip"
    /// The symbol when no state is shown. SF Symbols has no slashed `memorychip`.
    static let disconnectedSymbol = "power"
    static let notRunningAccessibilityTitle = "Elastic runtime not running"
    static let incompatibleAccessibilityTitle = "Elastic runtime version not supported, update the menu app"
}

public func gib(_ bytes: UInt64) -> String { String(format: "%.1f", Double(bytes) / 1_073_741_824) }

public func mib(_ bytes: UInt64) -> String { String(format: "%.0f", Double(bytes) / 1_048_576) }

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
