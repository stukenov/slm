import Foundation
import CoreML

// MARK: - ASR engine interface

public protocol ASREngine: Sendable {
    func transcribe(_ samples: [Float]) async throws -> String
}

/// No-op engine so the app builds/runs (diarization-only) before the CoreML model is present.
public struct NullASR: ASREngine {
    public init() {}
    public func transcribe(_ samples: [Float]) async throws -> String { "" }
}

// MARK: - SentencePiece vocab + CTC greedy decode

/// Loads a `vocab.txt` (one subword piece per line, id == line index). NeMo CTC's
/// blank id is `vocabSize` (last). `▁` marks a word boundary (SentencePiece).
public struct SentencePieceVocab: Sendable {
    public let pieces: [String]
    public var blankId: Int { pieces.count }

    /// Load pieces from a file (one piece per line).
    public init(contentsOf url: URL) throws {
        let raw = try String(contentsOf: url, encoding: .utf8)
        pieces = raw.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    /// In-memory init for testing — pieces[i] is token id i; blank id = pieces.count.
    public init(pieces: [String]) {
        self.pieces = pieces
    }

    /// Greedy CTC: collapse consecutive duplicates, drop blanks, detokenize.
    public func decodeCTC(_ ids: [Int]) -> String {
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

/// Runs the KK-RU FastConformer-CTC exported to CoreML (e2e: raw 16 kHz audio ->
/// mel frontend -> encoder -> CTC, all in-graph, so Swift needs no feature code).
/// The export is fixed-window (CoreML can't run a data-dependent CTC time-dim), so
/// each call pads/truncates to `window` samples. Validated at 0.77% CER vs NeMo on
/// the exp050 podcast — see export_coreml.py / validate_coreml.py.
public final class CoreMLFastConformerCTC: ASREngine, @unchecked Sendable {
    private let model: MLModel
    private let vocab: SentencePieceVocab
    private let audioInputName: String
    private let lengthInputName: String?
    private let window = 480_000   // 30 s @ 16 kHz — must match coreml_meta.json n_samp

    public init(modelURL: URL, vocabURL: URL) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all   // ANE + GPU + CPU
        // MLModel(contentsOf:) only loads a *compiled* `.mlmodelc`. An `.mlpackage`/
        // `.mlmodel` must be compiled first via `MLModel.compileModel(at:)`. Compile on
        // demand and cache the result next to the source so we don't recompile each launch.
        model = try MLModel(contentsOf: Self.compiledModelURL(for: modelURL), configuration: cfg)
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

    /// Returns a compiled `.mlmodelc` URL for `url`. If `url` is already a compiled
    /// model (`.mlmodelc`) it is returned as-is. Otherwise the source (`.mlpackage` /
    /// `.mlmodel`) is compiled with `MLModel.compileModel(at:)`; the result is cached
    /// alongside the source as `<name>.mlmodelc` and reused on subsequent loads.
    private static func compiledModelURL(for url: URL) throws -> URL {
        if url.pathExtension == "mlmodelc" { return url }
        let cached = url.deletingPathExtension().appendingPathExtension("mlmodelc")
        let fm = FileManager.default
        // Reuse the cache only if it's newer than the source (re-export ⇒ recompile).
        if fm.fileExists(atPath: cached.path),
           let srcDate = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
           let cacheDate = (try? cached.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
           cacheDate >= srcDate {
            return cached
        }
        let compiled = try MLModel.compileModel(at: url)   // temp location
        try? fm.removeItem(at: cached)
        do {
            try fm.copyItem(at: compiled, to: cached)
            return cached
        } catch {
            // Couldn't persist the cache (e.g. read-only dir) — fall back to the temp build.
            return compiled
        }
    }

    public func transcribe(_ samples: [Float]) async throws -> String {
        guard !samples.isEmpty else { return "" }
        // fixed-window input: copy up to `window` samples, zero-pad the rest
        let audio = try MLMultiArray(shape: [1, NSNumber(value: window)], dataType: .float32)
        let ptr = audio.dataPointer.bindMemory(to: Float.self, capacity: window)
        let copy = min(samples.count, window)
        ptr.update(repeating: 0, count: window)
        samples.withUnsafeBufferPointer { ptr.update(from: $0.baseAddress!, count: copy) }

        var feats: [String: Any] = [audioInputName: audio]
        if let lenName = lengthInputName {
            let len = try MLMultiArray(shape: [1], dataType: .int32)
            len[0] = NSNumber(value: window)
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
        var ids = [Int](); ids.reserveCapacity(T)
        // CoreML usually emits Float16 logits — reading them as Float32 yields garbage.
        let at: (Int) -> Float
        switch logits.dataType {
        case .float16:
            let p = logits.dataPointer.bindMemory(to: Float16.self, capacity: logits.count)
            at = { Float(p[$0]) }
        case .double:
            let p = logits.dataPointer.bindMemory(to: Double.self, capacity: logits.count)
            at = { Float(p[$0]) }
        default:
            let p = logits.dataPointer.bindMemory(to: Float.self, capacity: logits.count)
            at = { p[$0] }
        }
        for t in 0..<T {
            var best = 0; var bestVal = -Float.greatestFiniteMagnitude
            for v in 0..<V {
                let val = at(t * strides[tAxis] + v * strides[vAxis])
                if val > bestVal { bestVal = val; best = v }
            }
            ids.append(best)
        }
        return ids
    }
}
