// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "MovioVoiceRuntime",
    platforms: [.macOS(.v14), .visionOS(.v2)],
    products: [.library(name: "MovioVoiceRuntime", targets: ["MovioVoiceRuntime"])],
    dependencies: [
        .package(path: "../FluidAudio")
    ],
    targets: [
        .target(name: "MovioVoiceRuntime", dependencies: [
            .product(name: "FluidAudio", package: "FluidAudio")
        ], resources: [.copy("Resources/mood-manifest.json")]),
        .testTarget(name: "MovioVoiceRuntimeTests", dependencies: ["MovioVoiceRuntime"],
                    resources: [.copy("Fixtures")])
    ]
)
