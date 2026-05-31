// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "QazSpeech",
    platforms: [.macOS("26.0")],
    targets: [
        .target(
            name: "QazSpeechKit",
            path: "Sources/QazSpeechKit",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "QazSpeech",
            dependencies: ["QazSpeechKit"],
            path: "Sources/QazSpeech",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "QazSpeechKitTests",
            dependencies: ["QazSpeechKit"],
            path: "Tests/QazSpeechKitTests",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "QazSpeechAppTests",
            dependencies: ["QazSpeech", "QazSpeechKit"],
            path: "Tests/QazSpeechAppTests",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
