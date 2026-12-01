// swift-tools-version: 6.2
import PackageDescription
let package = Package(name: "MovioCLI", platforms: [.macOS(.v14)],
    products: [.executable(name: "movio", targets: ["MovioCLI"])],
    dependencies: [.package(path: "../MovioAgent"), .package(path: "../MovioVoiceRuntime")],
    targets: [.executableTarget(name: "MovioCLI", dependencies: [
        .product(name: "MovioAgent", package: "MovioAgent"),
        .product(name: "MovioVoiceRuntime", package: "MovioVoiceRuntime")])], swiftLanguageModes: [.v5])
