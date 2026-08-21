import ExecuTorchLLM
import Foundation

/// The conversation, and the model behind it.
///
/// Owns the runner directly rather than going through the reel: a chat is driven by what someone
/// types, not by a clock, and the two do not share a shape.
final class ChatModel: ObservableObject {
  struct Turn: Identifiable, Equatable {
    let id = UUID()
    let isMine: Bool
    var text: String
  }

  @Published var turns: [Turn] = []
  @Published var draft = ""
  @Published var isBusy = false
  @Published var status = ""
  @Published var rate = ""
  @Published private(set) var backend = ""
  @Published private(set) var model = "LFM2.5"
  @Published private(set) var size = ""
  @Published private(set) var isReady = false
  /// Set when something went wrong, and shown apart from the conversation. An error dressed as a
  /// reply reads as the model saying it, which sends people looking at the wrong thing.
  @Published var problem = ""

  private var runner: TextRunner?
  private let queue = DispatchQueue(label: "chat.model", qos: .userInitiated)
  private let documents = FileManager.default.urls(for: .documentDirectory,
                                                   in: .userDomainMask)[0]
  /// What the model was exported with. Kept here rather than read from the file because the
  /// runner does not expose it; both current builds use 2048.
  private let contextTokens = 2048
  /// The longest prompt sent to the current runner.
  ///
  /// The KV cache outlives a `generate` call and is not cleared for the next one, so a prompt
  /// shorter than the one before it leaves the tail of the old conversation in place and the
  /// model reads it: ask a long question in Japanese, then a short one in English, and the answer
  /// comes back in Japanese. Prompts grow while the history does, so this only bites once the
  /// history starts being trimmed — which is exactly when it would be hardest to explain.
  private var longestPromptSent = 0
  private var startedAt = CFAbsoluteTimeGetCurrent()
  private var produced = 0

  /// Which build to open, named in `Documents/engine.txt`. Both hold the same weights.
  private var onCPU: Bool {
    let choice = (try? String(contentsOf: documents.appendingPathComponent("engine.txt"),
                              encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return choice == "cpu" || choice == "xnnpack"
  }

  /// The `.pte` in Documents built for this backend, whatever it is called.
  ///
  /// Found rather than named, so the screen can say which file it opened. Fixed names hid the
  /// difference between a 350M and a 1.2B behind identical headers, and a benchmark you cannot
  /// attribute to a model is not a benchmark.
  private func modelFile(cpu: Bool) -> URL? {
    let mark = cpu ? "xnnpack" : "coreml"
    let files = (try? FileManager.default.contentsOfDirectory(at: documents,
                                                              includingPropertiesForKeys: nil))
      ?? []
    // The same folder holds the vision reel's models, so a name match alone would open a depth
    // estimator and try to generate text with it. Size is the discriminator that needs no
    // convention: the smallest language model here is an order of magnitude larger than the
    // largest vision one.
    let smallestLanguageModel = 150_000_000
    return files
      .filter { $0.pathExtension == "pte" && $0.lastPathComponent.lowercased().contains(mark) }
      .filter {
        let bytes = (try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        return (bytes ?? 0) >= smallestLanguageModel
      }
      .sorted { $0.lastPathComponent < $1.lastPathComponent }
      .first
  }

  func open() {
    guard runner == nil, !isBusy else { return }
    let cpu = onCPU
    backend = cpu ? "XNNPACK · CPU" : "Core ML"
    isBusy = true
    status = cpu ? "opening the model…" : "compiling for Core ML…"

    guard let model = modelFile(cpu: cpu) else {
      isBusy = false
      status = ""
      problem = "No \(cpu ? "XNNPACK" : "Core ML") model in Documents."
      return
    }
    // Named after the file, minus the backend and precision noise, so "lfm2_5_1_2b_coreml.pte"
    // reads as "lfm2_5_1_2b".
    self.model = model.deletingPathExtension().lastPathComponent
      .replacingOccurrences(of: "_coreml", with: "")
      .replacingOccurrences(of: "_xnnpack", with: "")
      .replacingOccurrences(of: "_8da4w", with: "")
      .replacingOccurrences(of: "_noquant", with: "")
      .replacingOccurrences(of: "_gpu", with: "")
    let megabytes = (try? model.resourceValues(forKeys: [.fileSizeKey]).fileSize).flatMap { $0 }
      .map { Double($0) / 1e6 } ?? 0
    self.size = megabytes > 0 ? String(format: "%.0f MB", megabytes) : ""
    let tokenizer = documents.appendingPathComponent("lfm_tokenizer.json")
    queue.async { [weak self] in
      guard let self else { return }
      let files = FileManager.default
      guard files.fileExists(atPath: tokenizer.path) else {
        DispatchQueue.main.async {
          self.isBusy = false
          self.status = ""
          self.problem = "lfm_tokenizer.json is missing from Documents."
        }
        return
      }
      let opened = TextRunner(modelPath: model.path, tokenizerPath: tokenizer.path)
      let began = CFAbsoluteTimeGetCurrent()
      do {
        try opened.load()
      } catch {
        DispatchQueue.main.async {
          self.isBusy = false
          self.status = ""
          self.problem = "The model would not open: \(error)"
        }
        return
      }
      let seconds = CFAbsoluteTimeGetCurrent() - began
      DispatchQueue.main.async {
        self.runner = opened
        self.isBusy = false
        self.isReady = true
        self.status = ""
        reelLog("chat opened %@ in %.1f s", self.backend, seconds)
      }
    }
  }

  func send() {
    let question = draft.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !question.isEmpty, !isBusy else { return }
    draft = ""
    problem = ""
    turns.append(Turn(isMine: true, text: question))
    dispatch(question)
  }

  /// Ask again after the runner was reopened, without adding the question to the transcript twice.
  private func send(retrying question: String) {
    dispatch(question)
  }

  private func dispatch(_ question: String) {
    guard let runner else {
      problem = "The model is not open yet."
      return
    }

    isBusy = true
    status = "thinking…"
    rate = ""
    produced = 0
    startedAt = CFAbsoluteTimeGetCurrent()
    var answer = ""
    var started = false

    let turn = conversation(endingWith: question)
    if estimate(turn) < longestPromptSent {
      // Shorter than something already in the cache. Opening the model again is the only way to
      // clear it, and it costs a second on XNNPACK and a compile on Core ML — worth it against
      // answering the wrong question.
      reelLog("chat | reopening: prompt shrank below the cache")
      self.runner = nil
      self.isReady = false
      self.longestPromptSent = 0
      turns.append(Turn(isMine: false, text: "…"))
      turns.removeLast()
      open()
      status = "clearing the context…"
      queue.async { [weak self] in
        DispatchQueue.main.async { self?.send(retrying: question) }
      }
      return
    }
    longestPromptSent = max(longestPromptSent, estimate(turn))
    let config = Config {
      $0.maximumNewTokens = 256
      // Greedy, so the same question gives the same answer and a demo is reproducible.
      $0.temperature = 0
      $0.isEchoEnabled = false
    }

    queue.async { [weak self] in
      guard let self else { return }
      do {
        try runner.generate(turn, config) { [weak self] piece in
          guard let self else { return }
          answer += piece.components(separatedBy: "<|im_end|>").first ?? ""
          self.produced += 1
          let text = answer.trimmingCharacters(in: .whitespacesAndNewlines)
          DispatchQueue.main.async {
            if !started {
              started = true
              self.status = ""
              self.turns.append(Turn(isMine: false, text: text))
            } else {
              self.turns[self.turns.count - 1].text = text
            }
            self.rate = self.currentRate()
          }
        }
      } catch {
        DispatchQueue.main.async {
          self.problem = "Generation failed: \(error)"
        }
      }
      let finished = self.currentRate()
      reelLog("chat | %@ | %d pieces in %.1f s = %@", self.backend, self.produced,
              CFAbsoluteTimeGetCurrent() - self.startedAt, finished)
      DispatchQueue.main.async {
        self.isBusy = false
        self.status = ""
        self.rate = finished
      }
    }
  }

  /// The whole conversation in LFM2.5's chat template, oldest turns dropped if it will not fit.
  ///
  /// Two details the model will not forgive. The beginning-of-text marker has to be there — the
  /// runner does not add it, and without it this model replies "[]." and stops after three
  /// tokens. And the context has a ceiling: a chat that runs long has to lose its beginning or
  /// the runner refuses the whole prompt, which is a worse way to lose it.
  private func conversation(endingWith question: String) -> String {
    // Room for the answer, in tokens, out of the model's context.
    let budget = contextTokens - 320
    var exchanges: [String] = []
    var spent = estimate(question) + 16

    // Backwards, so what falls off the end is the oldest thing said.
    var index = turns.count - 1
    while index >= 1 {
      let answer = turns[index], asked = turns[index - 1]
      guard !answer.isMine, asked.isMine else { index -= 1; continue }
      let pair = "<|im_start|>user\n\(asked.text)<|im_end|>\n"
        + "<|im_start|>assistant\n\(answer.text)<|im_end|>\n"
      let cost = estimate(pair)
      if spent + cost > budget { break }
      spent += cost
      exchanges.insert(pair, at: 0)
      index -= 2
    }

    return "<|startoftext|>" + exchanges.joined()
      + "<|im_start|>user\n\(question)<|im_end|>\n<|im_start|>assistant\n"
  }

  /// Roughly how many tokens a piece of text costs. Deliberately pessimistic: overshooting
  /// trims one exchange too many, undershooting has the runner reject the prompt outright.
  private func estimate(_ text: String) -> Int {
    text.count / 3 + 8
  }

    func stop() {
    runner?.stop()
  }

  private func currentRate() -> String {
    let elapsed = CFAbsoluteTimeGetCurrent() - startedAt
    guard elapsed > 0, produced > 0 else { return "" }
    return String(format: "%.0f tok/s", Double(produced) / elapsed)
  }
}
