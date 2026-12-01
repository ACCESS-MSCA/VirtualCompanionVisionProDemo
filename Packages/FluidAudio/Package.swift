// swift-tools-version: 6.2
// Pinned upstream source; see UPSTREAM.txt. No non-visionOS binary dependencies.
import PackageDescription
let package = Package(
    name: "FluidAudio",
    platforms: [.macOS(.v14), .visionOS(.v2)],
    products: [.library(name: "FluidAudio", targets: ["FluidAudio"])],
    targets: [
        .target(name: "FluidAudio", dependencies: ["FastClusterWrapper", "MachTaskSelfWrapper", "LuxTtsG2pResources"],
                path: "Sources/FluidAudio", exclude: ["ASR/Parakeet/Unified/benchmark.md"],
                swiftSettings: [.define("TTS")]),
        .target(name: "LuxTtsG2pResources", path: "Sources/LuxTtsG2pResources", resources: [.process("Resources")]),
        .target(name: "FastClusterWrapper", path: "Sources/FastClusterWrapper", publicHeadersPath: "include"),
        .target(name: "MachTaskSelfWrapper", path: "Sources/MachTaskSelfWrapper", publicHeadersPath: "include")
    ], cxxLanguageStandard: .cxx17
)
