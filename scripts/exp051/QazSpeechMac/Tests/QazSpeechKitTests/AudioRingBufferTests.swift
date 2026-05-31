import XCTest
import Accelerate
@testable import QazSpeechKit

final class AudioRingBufferTests: XCTestCase {
    func testAppendAndTotalCount() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append([Float](repeating: 0.5, count: 1000))
        XCTAssertEqual(b.totalAppended, 1000)
    }

    func testLastSecondsReturnsTail() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append((0..<16000).map { Float($0) })   // 1s of ramp
        let last = b.lastSamples(seconds: 0.5, sampleRate: 16000)
        XCTAssertEqual(last.count, 8000)
        XCTAssertEqual(last.first, 8000)           // tail starts halfway
    }

    func testRangeByGlobalIndex() {
        let b = AudioRingBuffer(capacity: 16000 * 60)
        b.append((0..<1000).map { Float($0) })
        let seg = b.samples(from: 100, to: 200)    // global indices
        XCTAssertEqual(seg.count, 100)
        XCTAssertEqual(seg.first, 100)
    }

    func testRMSOfLastWindow() {
        let b = AudioRingBuffer(capacity: 16000)
        b.append([Float](repeating: 1.0, count: 320))
        XCTAssertEqual(b.rms(lastSamples: 320), 1.0, accuracy: 1e-4)
    }

    func testWrapAroundRetainsLatestAndClampsEvicted() {
        let b = AudioRingBuffer(capacity: 100)
        b.append((0..<150).map { Float($0) })       // overflow: oldest 50 evicted
        XCTAssertEqual(b.totalAppended, 150)
        let tail = b.samples(from: 100, to: 150)    // retained window
        XCTAssertEqual(tail.count, 50)
        XCTAssertEqual(tail.first, 100)
        XCTAssertEqual(tail.last, 149)
        XCTAssertEqual(b.samples(from: 0, to: 50), [])   // evicted indices clamp to empty
    }
}
