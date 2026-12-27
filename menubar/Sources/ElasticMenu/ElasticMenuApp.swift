import ElasticMenuCore
import Foundation
import ServiceManagement
import SwiftUI

/// `SMAppService.mainApp` behind the protocol the toggle logic is tested against.
struct MainAppLoginItem: LoginItemService {
    var status: LoginItemStatus {
        switch SMAppService.mainApp.status {
        case .enabled: .enabled
        case .requiresApproval: .requiresApproval
        case .notFound: .notFound
        default: .notRegistered
        }
    }
    func register() throws { try SMAppService.mainApp.register() }
    func unregister() throws { try SMAppService.mainApp.unregister() }
    func openSystemSettings() { SMAppService.openSystemSettingsLoginItems() }
}

/// Holds the latest event. When `ELASTIC_MENU_TRACE` names a file, appends `<seq> <unix
/// seconds>` for each line applied.
@MainActor final class Model: ObservableObject {
    @Published var event: RuntimeEvent = .disconnected
    private var client: RuntimeClient?

    var state: RuntimeState? { if case .state(let state) = event { state } else { nil } }

    init(path: String) {
        let trace = ProcessInfo.processInfo.environment["ELASTIC_MENU_TRACE"].flatMap { path -> FileHandle? in
            if !FileManager.default.fileExists(atPath: path) {
                FileManager.default.createFile(atPath: path, contents: nil)
            }
            let handle = FileHandle(forWritingAtPath: path)
            _ = try? handle?.seekToEnd()
            return handle
        }
        let client = RuntimeClient(path: path) { [weak self] event in
            DispatchQueue.main.async {
                self?.event = event
                if case .state(let state) = event {
                    let stamp = "\(state.seq) \(Date().timeIntervalSince1970)\n"
                    try? trace?.write(contentsOf: Data(stamp.utf8))
                }
            }
        }
        client.start()
        self.client = client
    }

    func setPaused(_ paused: Bool) { client?.setPaused(paused) }
    func setGame(_ bundleId: String, _ treat: Bool) { client?.setGame(bundleId: bundleId, treat: treat) }
}

@main struct ElasticMenu: App {
    @StateObject private var model = Model(
        path: CommandLine.arguments.dropFirst().first ?? defaultSocketPath())

    @StateObject private var loginItem: LoginItem

    init() {
        NSApplication.shared.setActivationPolicy(.accessory)
        let item = LoginItem(service: MainAppLoginItem())
        _loginItem = StateObject(wrappedValue: item)
        NotificationCenter.default.addObserver(
            forName: NSMenu.didBeginTrackingNotification, object: nil, queue: .main
        ) { _ in MainActor.assumeIsolated { item.refresh() } }
    }

    var body: some Scene {
        MenuBarExtra {
            switch model.event {
            case .state(let state):
                ForEach(state.rows, id: \.self) { Text($0) }
                Divider()
                Menu(RuntimeState.treatTitle) {
                    ForEach(state.treatRows, id: \.self) { Text($0) }
                    ForEach(state.candidates, id: \.bundleId) { app in
                        Toggle(
                            app.name,
                            isOn: Binding(
                                get: { app.marked }, set: { model.setGame(app.bundleId, $0) }))
                    }
                }
                Toggle(
                    RuntimeState.pauseTitle,
                    isOn: Binding(get: { state.paused }, set: { model.setPaused($0) }))
            case .incompatible:
                Text("Runtime version not supported")
                Text("Update the menu app")
            case .disconnected:
                Text("Runtime not running")
                Text("Reconnecting every second")
            }
            Divider()
            Toggle(
                LoginItem.title,
                isOn: Binding(get: { loginItem.isOn }, set: { loginItem.setOn($0) }))
            if loginItem.needsApproval {
                Button(LoginItem.approvalTitle) { loginItem.openSystemSettings() }
            }
            if let row = loginItem.errorRow { Text(row) }
            Button("Quit") { NSApplication.shared.terminate(nil) }
        } label: {
            if let state = model.state {
                HStack {
                    Image(systemName: RuntimeState.symbol)
                    Text(state.title)
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(state.accessibilityTitle)
            } else {
                Image(systemName: RuntimeState.disconnectedSymbol)
                    .accessibilityLabel(
                        { if case .incompatible = model.event { true } else { false } }()
                            ? RuntimeState.incompatibleAccessibilityTitle
                            : RuntimeState.notRunningAccessibilityTitle)
            }
        }
    }
}
