import XCTest
import AVFoundation
@testable import QazSpeechKit

final class LiveRecorderTests: XCTestCase {
    func testDownmixStereoToMono() {
        let interleavedStereo: [Float] = [0.0, 1.0, 0.2, 0.4]   // L,R,L,R
        let mono = LiveRecorder.downmixToMono(interleavedStereo, channels: 2)
        assertFloatsEqual(mono, [0.5, 0.3], accuracy: 1e-5)
    }
}

func assertFloatsEqual(_ a: [Float], _ b: [Float], accuracy: Float, file: StaticString = #file, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, file: file, line: line)
    for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line) }
}
