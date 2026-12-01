// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "MovioAgent", platforms: [.macOS(.v14), .visionOS(.v2)],
    products: [.library(name: "MovioAgent", targets: ["MovioAgent"]),
               .executable(name: "movio-agent-check", targets: ["MovioAgentCheck"])],
    targets: [.executableTarget(name: "MovioAgentCheck", dependencies: ["MovioAgent"]),
              .target(name: "MovioAgent", resources: [.process("Resources")]),
              .testTarget(name: "MovioAgentTests", dependencies: ["MovioAgent"])],
    swiftLanguageModes: [.v5])
