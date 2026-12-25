// swift-tools-version: 6.1
import PackageDescription

let package = Package(
    name: "LinuxXe",
    dependencies: [.package(path: "../..", traits: ["Xe"])],
    targets: [
        .executableTarget(name: "LinuxXe", dependencies: [
            .product(name: "AFMKitCore", package: "AFMKit"),
            .product(name: "AFMKitInference", package: "AFMKit"),
            .product(name: "AFMKitXe", package: "AFMKit"),
            .product(name: "AFMOpenAICompat", package: "AFMKit"),
        ])
    ]
)
