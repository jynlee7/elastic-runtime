import XCTest
@testable import ElasticMenuCore

private struct Failure: LocalizedError {
    var errorDescription: String? { "denied" }
}

private final class FakeService: LoginItemService {
    var status: LoginItemStatus = .notRegistered
    var registerResult: LoginItemStatus = .enabled
    var failure: Error?
    var calls: [String] = []

    func register() throws {
        calls.append("register")
        if let failure { throw failure }
        status = registerResult
    }
    func unregister() throws {
        calls.append("unregister")
        if let failure { throw failure }
        status = .notRegistered
    }
    func openSystemSettings() { calls.append("settings") }
}

@MainActor final class LoginItemTests: XCTestCase {
    func testTurningOnRegistersAndTurningOffUnregisters() {
        let service = FakeService()
        let item = LoginItem(service: service)
        XCTAssertFalse(item.isOn)
        item.setOn(true)
        XCTAssertTrue(item.isOn)
        item.setOn(false)
        XCTAssertFalse(item.isOn)
        XCTAssertEqual(service.calls, ["register", "unregister"])
        XCTAssertNil(item.errorRow)
    }

    func testRefreshFollowsTheOSWhenTheUserRemovesTheItem() {
        let service = FakeService()
        service.status = .enabled
        let item = LoginItem(service: service)
        XCTAssertTrue(item.isOn)
        service.status = .notFound
        item.refresh()
        XCTAssertFalse(item.isOn)
    }

    func testRequiresApprovalShowsOnWithTheApprovalRow() {
        let service = FakeService()
        service.registerResult = .requiresApproval
        let item = LoginItem(service: service)
        XCTAssertFalse(item.needsApproval)
        item.setOn(true)
        XCTAssertTrue(item.isOn)
        XCTAssertTrue(item.needsApproval)
        item.openSystemSettings()
        XCTAssertEqual(service.calls, ["register", "settings"])
    }

    func testARegisterErrorBecomesARowAndTheToggleStaysOff() {
        let service = FakeService()
        service.failure = Failure()
        let item = LoginItem(service: service)
        item.setOn(true)
        XCTAssertFalse(item.isOn)
        XCTAssertEqual(item.errorRow, "Open at Login failed: denied")
    }

    func testTheNextAttemptClearsTheError() {
        let service = FakeService()
        service.failure = Failure()
        let item = LoginItem(service: service)
        item.setOn(true)
        service.failure = nil
        item.setOn(true)
        XCTAssertNil(item.errorRow)
        XCTAssertTrue(item.isOn)
    }
}
