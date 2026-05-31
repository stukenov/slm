// swift-tools-version: 6.0
import PackageDescription

// exp051 — QazSpeech: pure-native macOS / Apple Silicon transcriber.
// Apple frameworks only (AVFoundation, CoreML, Accelerate, SwiftUI, Foundation).
// No third-party SwiftPM deps — "чисто нативный swift".
let package = Package(
    name: "QazSpeech",
    platforms: [.macOS("26.0")],   // Liquid Glass (.glassEffect / GlassEffectContainer) needs macOS 26
    targets: [
        .executableTarget(
            name: "QazSpeech",
            path: "Sources/QazSpeech",
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
