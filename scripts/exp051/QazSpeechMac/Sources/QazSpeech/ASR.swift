import Foundation
import CoreML

// MARK: - ASR engine interface

protocol ASREngine: Sendable {
    func transcribe(_ samples: [Float]) async throws -> String
}

/// No-op engine so the app builds/runs (diarization-only) before the CoreML model is present.
struct NullASR: ASREngine {
    func transcribe(_ samples: [Float]) async throws -> String { "" }
}

// MARK: - SentencePiece vocab + CTC greedy decode

/// Loads a `vocab.txt` (one subword piece per line, id == line index). NeMo CTC's
/// blank id is `vocabSize` (last). `▁` marks a word boundary (SentencePiece).
struct SentencePieceVocab: Sendable {
    let pieces: [String]
    var blankId: Int { pieces.count }

    init(contentsOf url: URL) throws {
        let raw = try String(contentsOf: url, encoding: .utf8)
        pieces = raw.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    /// Greedy CTC: collapse consecutive duplicates, drop blanks, detokenize.
    func decodeCTC(_ ids: [Int]) -> String {
        var out: [String] = []
        var prev = -1
        for id in ids {
            if id == prev { continue }
            prev = id
            if id == blankId || id < 0 || id >= pieces.count { continue }
            out.append(pieces[id])
        }
        return out.joined()
            .replacingOccurrences(of: "▁", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }
}

// MARK: - CoreML FastConformer (KK-RU). ANE/GPU accelerated via CoreML.

/// Runs the KK-RU FastConformer-CTC exported to CoreML. The export is expected to
/// take a raw 16 kHz waveform input (mel frontend baked into the graph) so Swift
/// stays free of fragile feature-extraction code. See convert_nemo_to_coreml.py.
final class CoreMLFastConformerCTC: ASREngine, @unchecked Sendable {
    private let model: MLModel
    private let vocab: SentencePieceVocab
    private let audioInputName: String
    private let lengthInputName: String?

    init(modelURL: URL, vocabURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all   // ANE + GPU + CPU
        model = try MLModel(contentsOf: modelURL, configuration: cfg)
        vocab = try SentencePieceVocab(contentsOf: vocabURL)

        let inputs = model.modelDescription.inputDescriptionsByName
        // pick the multiArray input as the waveform; a 1-D/"length" input (if any) gets the sample count
        let arrayInputs = inputs.filter { $0.value.type == .multiArray }
        guard let main = arrayInputs.first(where: { !$0.key.lowercased().contains("len") })?.key
                ?? arrayInputs.first?.key else {
            throw NSError(domain: "QazSpeech", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "CoreML model has no multiArray input"])
        }
        audioInputName = main
        lengthInputName = inputs.keys.first { $0.lowercased().contains("len") }
    }

    func transcribe(_ samples: [Float]) async throws -> String {
        guard !samples.isEmpty else { return "" }
        let n = samples.count
        let audio = try MLMultiArray(shape: [1, NSNumber(value: n)], dataType: .float32)
        let ptr = audio.dataPointer.bindMemory(to: Float.self, capacity: n)
        samples.withUnsafeBufferPointer { ptr.update(from: $0.baseAddress!, count: n) }

        var feats: [String: Any] = [audioInputName: audio]
        if let lenName = lengthInputName {
            let len = try MLMultiArray(shape: [1], dataType: .int32)
            len[0] = NSNumber(value: n)
            feats[lenName] = len
        }
        let out = try await model.prediction(from: MLDictionaryFeatureProvider(dictionary: feats))

        guard let logitsName = out.featureNames.first(where: {
            out.featureValue(for: $0)?.multiArrayValue != nil
        }), let logits = out.featureValue(for: logitsName)?.multiArrayValue else {
            return ""
        }
        return vocab.decodeCTC(Self.greedyArgmax(logits, blankCount: vocab.blankId + 1))
    }

    /// logits shape is [1, T, V] or [1, V, T]; V is whichever dim matches the vocab size.
    private static func greedyArgmax(_ logits: MLMultiArray, blankCount: Int) -> [Int] {
        let shape = logits.shape.map { $0.intValue }
        let strides = logits.strides.map { $0.intValue }
        // locate time (T) and vocab (V) axes among the non-batch dims
        let dims = Array(shape.enumerated().dropFirst())  // skip batch axis 0
        let vAxis = dims.first { $0.element == blankCount }?.offset ?? dims.max { $0.element < $1.element }!.offset
        let tAxis = dims.first { $0.offset != vAxis }!.offset
        let T = shape[tAxis], V = shape[vAxis]
        let p = logits.dataPointer.bindMemory(to: Float.self, capacity: logits.count)
        var ids = [Int](); ids.reserveCapacity(T)
        for t in 0..<T {
            var best = 0; var bestVal = -Float.greatestFiniteMagnitude
            for v in 0..<V {
                let idx = t * strides[tAxis] + v * strides[vAxis]
                let val = p[idx]
                if val > bestVal { bestVal = val; best = v }
            }
            ids.append(best)
        }
        return ids
    }
}
