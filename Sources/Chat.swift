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
  private var opened = false
  /// Held after the answer is finished so it can be read. A single-act reel otherwise restarts
  /// the moment generation ends, and an answer that appears and vanishes every few seconds reads
  /// as the app malfunctioning rather than as a model that replied quickly.
  private static let holdSeconds: Double = 20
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
    defer { opened = true; ready.signal() }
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
    if !opened {
      sink.stats("", backend.hasPrefix("Core ML") ? "compiling for the Neural Engine…" : "opening…")
    }
    // Waiting on a semaphore rather than polling a flag: the model is opened once, on another
    // thread, and this act cannot start without it. Signalled straight back so the reel can come
    // round to this act again — a semaphore raised once admits one waiter, and the second lap
    // would otherwise sit here until the deadline with "compiling" on screen.
    _ = ready.wait(timeout: .now() + 600)
    ready.signal()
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
      // Greedy. A 350M model at temperature can sample a special token early and stop, which
      // on screen is six tokens of punctuation and an answer that never arrives — and off
      // screen is indistinguishable from a broken build. It is also what makes a recorded demo
      // reproducible.
      $0.temperature = 0
      $0.isEchoEnabled = false
    }
    // LFM2.5's own chat template, and the beginning-of-text marker it expects in front.
    //
    // The runner does not prepend one — the model carries `get_bos_id` in its metadata, but that
    // is for the runner's own bookkeeping, not something it adds to a prompt you supply. Without
    // it this model answers "[]." and stops after three tokens, which reads as a broken build and
    // is a missing token.
    // Whether the runner prepends the beginning-of-text marker itself differs between the host
    // and the device build, and a doubled one produces six tokens of punctuation rather than an
    // answer. `bos.txt` next to the models decides, so both can be tried without a reinstall.
    let wantsBOS = (try? String(contentsOf: FileManager.default.urls(for: .documentDirectory,
                                                                    in: .userDomainMask)[0]
      .appendingPathComponent("bos.txt"), encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines) == "yes"
    let start = wantsBOS ? "<|startoftext|>" : ""
    let turn = "\(start)<|im_start|>user\n\(Self.prompt)<|im_end|>\n<|im_start|>assistant\n"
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
    // Written down as well as shown, so a run can be read back without filming the screen and
    // the number in a post can be traced to a line in a log.
    reelLog("%@ | %@ | %d pieces in %.1f s = %@ | %@",
            title, backend, produced, CFAbsoluteTimeGetCurrent() - startedAt, rate(),
            reply.trimmingCharacters(in: .whitespacesAndNewlines))
    Thread.sleep(forTimeInterval: Self.holdSeconds)
    sink.done()
  }

  func cancel() {
    runner?.stop()
  }

  /// Whether the model is open. The reel asks before showing a waiting message.
  var isOpen: Bool { opened }

  private func rate() -> String {
    let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
    guard elapsed > 0, produced > 0 else { return "" }
    return String(format: "%.1f tok/s", Double(produced) / elapsed)
  }
}
