import Foundation

/// What the OS reports for the app's login item. Mirrors `SMAppService.Status`.
public enum LoginItemStatus: Equatable, Sendable {
    case enabled, notRegistered, requiresApproval, notFound
}

/// The OS login item the toggle drives. The app target adapts `SMAppService.mainApp` to it, so
/// the toggle logic runs in tests without registering anything.
public protocol LoginItemService {
    var status: LoginItemStatus { get }
    func register() throws
    func unregister() throws
    func openSystemSettings()
}

/// The state behind the "Open at Login" rows. The OS owns the setting, so `refresh()` rereads it
/// each time the menu opens and nothing is stored here beyond the last register error.
@MainActor public final class LoginItem: ObservableObject {
    @Published public private(set) var status: LoginItemStatus
    @Published public private(set) var error: String?
    private let service: LoginItemService

    public static let title = "Open at Login"
    public static let approvalTitle = "Allow in System Settings > Login Items"

    public init(service: LoginItemService) {
        self.service = service
        status = service.status
    }

    /// On while registered, including while the user still has to approve it.
    public var isOn: Bool { status == .enabled || status == .requiresApproval }
    public var needsApproval: Bool { status == .requiresApproval }
    public var errorRow: String? { error.map { "Open at Login failed: \($0)" } }

    public func refresh() { status = service.status }

    public func setOn(_ on: Bool) {
        error = nil
        do {
            if on { try service.register() } else { try service.unregister() }
        } catch {
            self.error = error.localizedDescription
        }
        refresh()
    }

    public func openSystemSettings() { service.openSystemSettings() }
}
