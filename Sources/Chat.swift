import ExecuTorchLLM
import Foundation

/// LFM2.5-350M generating on whichever backend `engine.txt` names.
///
/// Both files hold the same weights: `lfm_coreml.pte` runs on the Neural Engine through
/// ExecuTorch's Core ML delegate, `lfm_xnnpack.pte` on the CPU through XNNPACK. Until
/// pytorch/executorch#21979 the Core ML one could not run at all — a buffer written a step after
/// it was read got taken for constant data, Core ML compiled it into a state, and the runtime has
/// no state to give it.
///
/// The prompt is fixed so the reel is reproducible: what is on screen is the decode rate, not the
/// model's taste.
final class Chat: TextAct {
  let title = "Text generation"
  let subtitle = "LFM2.5-350M"
  var backend = "Core ML · Neural Engine"
  let sceneOffsetSeconds: Double = 12

  private static let prompt = "In two sentences: why run a model on the phone instead of a server?"

  private var runner: TextRunner?
  /// Raised once `prepare` has finished, whether or not it found a model. Opening the Core ML
  /// build takes a while the first time — the delegate compiles it — and the act arrives before
  /// that is done, so it waits rather than reporting the model missing.
  private let ready = DispatchSemaphore(value: 0)
  private var missing = false
  private var startedAt = CFAbsoluteTimeGetCurrent()
  private var produced = 0

  func prepare(directory: URL) {
    let choice = (try? String(contentsOf: directory.appendingPathComponent("engine.txt"),
                              encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    let onCPU = choice == "cpu" || choice == "xnnpack"
    backend = onCPU ? "XNNPACK · CPU" : "Core ML · Neural Engine"
    let model = directory.appendingPathComponent(onCPU ? "lfm_xnnpack.pte" : "lfm_coreml.pte")
    let tokenizer = directory.appendingPathComponent("lfm_tokenizer.json")
    defer { ready.signal() }
    let files = FileManager.default
    guard files.fileExists(atPath: model.path), files.fileExists(atPath: tokenizer.path) else {
      missing = true
      return
    }
    let runner = TextRunner(modelPath: model.path, tokenizerPath: tokenizer.path)
    do {
      try runner.load()
      self.runner = runner
    } catch {
      reelLog("LLM failed to load: %@", String(describing: error))
    }
  }

  func run(sink: TextSink) {
    // The question goes up first, so the screen reads as a prompt waiting for an answer.
    sink.body(Self.prompt)
    sink.stats("", backend.hasPrefix("Core ML") ? "compiling for the Neural Engine…" : "opening…")
    // Waiting on a semaphore rather than polling a flag: the model is opened once, on another
    // thread, and this act cannot start without it.
    _ = ready.wait(timeout: .now() + 600)
    guard let runner, !missing else {
      sink.body("push lfm_coreml.pte, lfm_xnnpack.pte and lfm_tokenizer.json")
      sink.stats("", "unavailable")
      sink.done()
      return
    }
    sink.stats("", "thinking…")
    startedAt = CFAbsoluteTimeGetCurrent()
    produced = 0

    var reply = ""
    let config = Config {
      $0.maximumNewTokens = 64
      $0.temperature = 0.7
      $0.isEchoEnabled = false
    }
    // LFM2.5's own chat template. Feeding a bare prompt instead produces continuation rather than
    // an answer, which reads as the model misbehaving when it is the caller's mistake.
    let turn = "<|im_start|>user\n\(Self.prompt)<|im_end|>\n<|im_start|>assistant\n"
    do {
      try runner.generate(turn, config) { [weak self] token in
        guard let self else { return }
        // A short reply can arrive in one piece that ends with the stop marker, so strip it rather
        // than dropping the piece and losing the answer with it.
        reply += token.components(separatedBy: "<|im_end|>").first ?? ""
        self.produced += 1
        let answer = reply.replacingOccurrences(of: "*", with: "")
          .trimmingCharacters(in: .whitespacesAndNewlines)
        sink.body("\(Self.prompt)\n\n\(answer)")
        sink.stats(self.rate(), "\(self.produced) tokens")
      }
    } catch {
      reelLog("generation failed: %@", String(describing: error))
    }
    sink.stats(rate(), "\(produced) tokens")
    sink.done()
  }

  func cancel() {
    runner?.stop()
  }

  private func rate() -> String {
    let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
    guard elapsed > 0, produced > 0 else { return "" }
    return String(format: "%.1f tok/s", Double(produced) / elapsed)
  }
}
