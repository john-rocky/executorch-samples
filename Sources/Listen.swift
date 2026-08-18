import ExecuTorch
import Foundation

/// Whisper-tiny: a WAV on disk becomes text, one token at a time.
///
/// There is no ASR runner on the Apple side of ExecuTorch — `extension/asr` has a C++ runner and
/// an Android binding and nothing for iOS — so the loop is written out here. It is short, because
/// the export splits the model the way the work actually divides: the encoder runs once over the
/// 30-second window, and only the decoder runs per token.
///
/// Mel spectrograms come from a third `.pte`, so even the feature extraction is ExecuTorch rather
/// than a hand-written FFT.
final class Listen: TextAct {
  let title = "Speech recognition"
  let subtitle = "Whisper-tiny"
  let backend = "Core ML · Neural Engine"
  let sceneOffsetSeconds: Double = 16

  /// `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` — Whisper decodes from a prompt,
  /// not from a bare start token, and giving it the wrong one yields a confused mixture of
  /// language and task tokens rather than an error.
  private static let promptTokens: [Int64] = [50258, 50259, 50359, 50363]
  private static let endOfText: Int64 = 50257
  private static let window = 128

  private var preprocessor: Module?
  private var encoder: Module?
  private var decoder: Module?
  private var samples: [Float] = []
  private var vocabulary: [Int: String] = [:]
  private var cancelled = false

  private var audioSeconds: Double { Double(samples.count) / 16000 }

  func prepare(directory: URL) {
    let files = FileManager.default
    func open(_ name: String) -> Module? {
      let path = directory.appendingPathComponent(name).path
      guard files.fileExists(atPath: path) else { return nil }
      let module = Module(filePath: path)
      do {
        try module.load()
        return module
      } catch {
        reelLog("%@ failed to load: %@", name, String(describing: error))
        return nil
      }
    }
    preprocessor = open("whisper_preprocess.pte")
    encoder = open("whisper_tiny_encoder_coreml_all.pte")
    decoder = open("whisper_tiny_decoder_coreml_all.pte")
    samples = Listen.readWav(directory.appendingPathComponent("speech.wav")) ?? []
    vocabulary = Listen.readVocabulary(directory.appendingPathComponent("whisper_tokenizer.json"))
  }

  func cancel() { cancelled = true }

  func run(sink: TextSink) {
    cancelled = false
    guard let preprocessor, let encoder, let decoder, !samples.isEmpty, !vocabulary.isEmpty else {
      sink.body("push the whisper .pte files, speech.wav and whisper_tokenizer.json")
      sink.stats("", "unavailable")
      sink.done()
      return
    }
    sink.stats("", String(format: "%.1f s of audio · encoding…", audioSeconds))
    let started = CFAbsoluteTimeGetCurrent()

    let mel: Value? = samples.withUnsafeBytes { raw in
      let audio = Tensor<Float>(bytes: raw.baseAddress!, shape: [samples.count])
      let outputs: [Value]? = try? preprocessor.forward([audio])
      return outputs?.first
    }
    guard let mel, let hidden = (try? encoder.forward([mel]) as [Value])?.first else {
      sink.stats("", "preprocessing failed")
      sink.done()
      return
    }

    var tokens = Self.promptTokens
    var transcript = ""
    while tokens.count < Self.window, !cancelled {
      var padded = tokens
      padded.append(contentsOf: repeatElement(0, count: Self.window - tokens.count))
      let step: [Value]? = padded.withUnsafeBytes { raw in
        let ids = Tensor<Int64>(bytes: raw.baseAddress!, shape: [1, Self.window])
        return try? decoder.forward([hidden, ids])
      }
      guard let logits: Tensor<Float> = step?.first?.tensor() else { break }

      // A step of greedy decoding is "read the row for the last real token, take its argmax,
      // append, run again" — the export carries no KV cache, so the window is re-read each time.
      let vocabulary = logits.shape[2]
      let row = (tokens.count - 1) * vocabulary
      let next = logits.withUnsafeBytes { buf -> Int64 in
        var best = 0
        var bestValue = -Float.greatestFiniteMagnitude
        for v in 0..<vocabulary where buf[row + v] > bestValue {
          bestValue = buf[row + v]
          best = v
        }
        return Int64(best)
      }
      if next == Self.endOfText { break }
      tokens.append(next)
      transcript = decode(tokens.dropFirst(Self.promptTokens.count).map { Int($0) })
      sink.body(transcript)
      sink.stats("", String(format: "%.1f s of audio · transcribing…", audioSeconds))
    }

    let elapsed = (CFAbsoluteTimeGetCurrent() - started) * 1000
    reelLog("transcript: %@", transcript)
    sink.stats(String(format: "%.0f ms", elapsed),
               String(format: "%.1f s of speech · %d tokens", audioSeconds, tokens.count - Self.promptTokens.count))
    sink.done()
  }

  // MARK: - Tokenizer

  /// Whisper uses GPT-2's byte-level BPE, so a token's characters are a reversible encoding of
  /// bytes rather than text. Decoding means mapping those characters back to bytes first.
  private func decode(_ ids: [Int]) -> String {
    let encoded = ids.compactMap { vocabulary[$0] }.joined()
    var bytes: [UInt8] = []
    for scalar in encoded.unicodeScalars {
      if let byte = Listen.byteDecoder[scalar] { bytes.append(byte) }
    }
    return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespaces)
  }

  /// GPT-2 maps the 188 printable bytes to themselves and the rest to code points from 256 up,
  /// so that every byte has a visible character. This is that table, inverted.
  private static let byteDecoder: [Unicode.Scalar: UInt8] = {
    let direct: Set<UInt8> = Set(UInt8(33)...UInt8(126))
      .union(Set(UInt8(161)...UInt8(172)))
      .union(Set(UInt8(174)...UInt8(255)))
    var map: [Unicode.Scalar: UInt8] = [:]
    for byte in direct {
      map[Unicode.Scalar(byte)] = byte
    }
    var next: UInt32 = 0
    for value in UInt8(0)...UInt8(255) where !direct.contains(value) {
      if let scalar = Unicode.Scalar(256 + next) {
        map[scalar] = value
      }
      next += 1
    }
    return map
  }()

  private static func readVocabulary(_ url: URL) -> [Int: String] {
    guard let data = try? Data(contentsOf: url),
          let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let model = root["model"] as? [String: Any],
          let vocab = model["vocab"] as? [String: Int] else { return [:] }
    var out: [Int: String] = [:]
    out.reserveCapacity(vocab.count)
    for (token, id) in vocab {
      out[id] = token
    }
    return out
  }

  // MARK: - Audio

  /// Reads 16-bit PCM mono and scales to [-1, 1], which is what the mel preprocessor expects.
  private static func readWav(_ url: URL) -> [Float]? {
    guard let data = try? Data(contentsOf: url), data.count > 44 else { return nil }
    return data.withUnsafeBytes { raw -> [Float]? in
      // Walk the chunk list rather than assuming a 44-byte header; recorders vary.
      var offset = 12
      while offset + 8 <= raw.count {
        let id = String(decoding: raw[offset..<(offset + 4)], as: UTF8.self)
        let size = Int(raw.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self))
        let body = offset + 8
        if id == "data" {
          let count = min(size, raw.count - body) / 2
          var out = [Float](repeating: 0, count: count)
          for i in 0..<count {
            let sample = raw.loadUnaligned(fromByteOffset: body + i * 2, as: Int16.self)
            out[i] = Float(sample) / 32768
          }
          return out
        }
        offset = body + size + (size % 2)
      }
      return nil
    }
  }
}
