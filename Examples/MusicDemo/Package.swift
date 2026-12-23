// swift-tools-version: 6.1
import PackageDescription

let package = Package(
    name: "MusicDemo",
    platforms: [.macOS("26.0")],
    dependencies: [.package(name: "AFMKit", path: "../..")],
    targets: [
        .executableTarget(name: "MusicDemo", dependencies: [
            .product(name: "AFMKitMusic", package: "AFMKit"),
            .product(name: "AFMKitMusicMLX", package: "AFMKit")
        ]),
        .executableTarget(name: "TrainSoundAdapter", dependencies: [
            .product(name: "AFMKitMusicMLX", package: "AFMKit")
        ])
    ]
)
