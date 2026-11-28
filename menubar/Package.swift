// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "ElasticMenu",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "ElasticMenuCore"),
        .executableTarget(name: "ElasticMenu", dependencies: ["ElasticMenuCore"]),
        .testTarget(name: "ElasticMenuCoreTests", dependencies: ["ElasticMenuCore"]),
    ]
)
