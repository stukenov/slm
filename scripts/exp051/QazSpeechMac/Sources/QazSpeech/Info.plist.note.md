# Info.plist note — microphone permission

The SwiftPM `QazSpeech` executable target has no `Info.plist`, so `LiveRecorder`'s
microphone capture cannot prompt for permission when run via `swift run`.

When this app is packaged as a proper Xcode `.app` target (a later packaging task),
its `Info.plist` MUST declare the microphone usage description, or macOS will
silently deny mic access (and `AVCaptureDevice.requestAccess(for: .audio)` returns
`false`):

```xml
<key>NSMicrophoneUsageDescription</key>
<string>QazSpeech распознаёт речь на устройстве. Аудио не покидает ваш Mac.</string>
```

i.e. `NSMicrophoneUsageDescription = "QazSpeech распознаёт речь на устройстве. Аудио не покидает ваш Mac."`

(Recorded here so the packaging task doesn't forget it.)
