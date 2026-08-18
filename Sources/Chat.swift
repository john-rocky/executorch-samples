import ExecuTorchLLM
import Foundation

/// Qwen3.5-0.8B at 8da4w: a prompt goes in, tokens stream out.
///
/// The prompt is fixed so the reel is reproducible — what is being shown is the decode rate on the
/// device, not the model's taste. This is the one act that does not run on the Neural Engine: the
/// LLM build is XNNPACK, so it is the CPU number.
final class Chat: TextAct {
  let title = "Text generation"
  let subtitle = "Qwen3.5-0.8B · 8da4w"
  let backend = "XNNPACK · CPU"
  let sceneOffsetSeconds: Double = 12

  private static let prompt = "In two sentences: why run a model on the phone instead of a server?"

  private var runner: TextRunner?
  private var startedAt = CFAbsoluteTimeGetCurrent()
  private var produced = 0

  func prepare(directory: URL) {
    let model = directory.appendingPathComponent("qwen.pte")
    let tokenizer = directory.appendingPathComponent("qwen_tokenizer.json")
    let files = FileManager.default
    guard files.fileExists(atPath: model.path), files.fileExists(atPath: tokenizer.path) else {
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
    guard let runner else {
      sink.body("push qwen.pte and qwen_tokenizer.json")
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
    // Qwen3.5 is a reasoning model: left alone it opens <think> and can spend thousands of tokens
    // there before answering. Pre-closing an empty think block is what the reference template does
    // for enable_thinking=false, and it is the difference between a two-second answer and a
    // seven-minute one.
    let turn = "<|im_start|>user\n\(Self.prompt)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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
