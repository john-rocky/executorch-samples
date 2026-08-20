import AVFoundation
import Combine
import CoreVideo
import ExecuTorch
import UIKit

/// How long a vision act holds the screen. Text acts run until the model stops.
///
/// Long enough for the reveal to cross the frame and then leave the depth map alone for a while,
/// because the sweep and the footage are two different motions and only the second one shows what
/// the frame rate is doing.
private let visionSeconds: Double = 15

/// A text act that never finishes still has to hand the screen back. Generous, because the Core ML
/// delegate compiles a language model on first use and that is minutes, not seconds — a deadline
/// shorter than the compile turns the first run of a demo into a blank screen.
private let textTimeoutSeconds: Double = 600

/// Drives the reel: one model at a time, filling the screen, advancing on its own.
///
/// Loading is the long pole on this path, not inference — the Core ML delegate compiles the model
/// on first use — so the two text models are opened up front on their own thread and the vision
/// models are opened as their act arrives.
final class Engine: ObservableObject {
  @Published var stage: Frame?
  @Published var title = ""
  @Published var subtitle = ""
  @Published var backend = ""
  /// The number the reel exists to show, on its own so the view can set it big.
  @Published var headline = ""
  @Published var detail = ""
  @Published var body = ""
  /// Inferences finished since the act began, published so the view can draw the count rising.
  @Published var frames = 0
  @Published var showsText = false
  @Published var isGenerating = false
  @Published var index = 0

  var actCount: Int { acts.count }

  /// Every act is the same model on both engines. The reel exists to make one point, so it makes
  /// it four times rather than once among five other things.
  /// Which acts the reel plays, named in `Documents/reel.txt` (one per line: `depth`, `llm`).
  /// Choosing them by file rather than at build time means a demo can be re-aimed between two
  /// recordings without an install, which is the difference between two takes and two evenings.
  private lazy var acts: [Act] = {
    let named = (try? String(contentsOf: documents.appendingPathComponent("reel.txt"),
                             encoding: .utf8))?
      .lowercased().split(whereSeparator: { " ,\n".contains($0) }).map(String.init) ?? []
    let built: [Act] = named.compactMap {
      switch $0 {
      case "depth": return Depth()
      case "llm", "chat": return Chat()
      case "matte": return Matte()
      case "detect": return Detect()
      default: return nil
      }
    }
    return built.isEmpty ? [Depth()] : built
  }()

  /// Which build every vision act loads this run. Writing `cpu` into `Documents/engine.txt` makes
  /// the same reel run on XNNPACK instead, so the two recordings differ in one thing only.
  private lazy var useCPU: Bool = {
    let path = documents.appendingPathComponent("engine.txt")
    let choice = (try? String(contentsOf: path, encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return choice == "cpu" || choice == "xnnpack"
  }()
  private let queue = DispatchQueue(label: "reel.inference", qos: .userInitiated)
  private let documents = FileManager.default.urls(for: .documentDirectory,
                                                   in: .userDomainMask)[0]

  private var advanced = false
  private var deadline: DispatchWorkItem?
  private var actStartedAt = CFAbsoluteTimeGetCurrent()

  // Owned by `queue`.
  private var module: Module?
  private var processor: ImageProcessor?
  private var clip: SceneClip?
  private var camera: CameraSource?
  private var lastPlainFrame: CGImage?
  private var lastPlainFrameAge = 99
  /// Smoothed so the headline reads as a rate rather than flickering every frame.
  private var smoothedMs: Double = 0
  /// Smoothed frame-to-frame gap, which is what the screen is doing.
  private var smoothedPeriod: Double = 0
  /// Inferences finished since this act began. Two engines given the same nine seconds finish very
  /// different numbers of them, and unlike smoothness that difference survives a slow pan.
  private var actFrames = 0
  /// Every inference of the act now ending, so its steady state can be reported as a number rather
  /// than read back off a video frame.
  private var samples: [Double] = []
  /// The gap between one finished frame and the next — what the screen actually does, as opposed
  /// to what the model costs.
  private var periods: [Double] = []
  private var lastFrameAt: Double = 0
  private var decodeMs: [Double] = []
  private var drawMs: [Double] = []
  private var pullMs: [Double] = []
  private var prepMs: [Double] = []
  private var samplingAct = ""
  /// Writes one PNG per act into Documents when a file named `dump` sits next to the models, so
  /// what the reel draws can be looked at without filming the screen.
  ///
  /// The flag is consumed on read, so dumping lasts exactly one launch. Writing a five-megabyte
  /// PNG mid-act costs a visible hitch, which is fine while checking the rendering and ruins the
  /// recording it was checked for.
  private lazy var dumpsWanted: Bool = {
    let flag = documents.appendingPathComponent("dump")
    guard FileManager.default.fileExists(atPath: flag.path) else { return false }
    try? FileManager.default.removeItem(at: flag)
    return true
  }()
  private var dumped = Set<String>()

  private var act: Act { acts[index] }

  func start() {
    let clipURL = documents.appendingPathComponent("scene.mp4")
    if FileManager.default.fileExists(atPath: clipURL.path), let scene = SceneClip(url: clipURL) {
      clip = scene
      reelLog("playing scene.mp4 (%.1f s) in place of the camera", scene.lengthSeconds)
    } else {
      let source = CameraSource()
      source.onFrame = { [weak self] buffer in self?.consume(buffer) }
      source.start()
      camera = source
    }
    prepareTextActs()
    enter(0)
    if clip != nil {
      queue.async { [weak self] in self?.playClip() }
    }
  }

  /// Opens the LLM and Whisper while the vision acts play; both take long enough that opening them
  /// on arrival would put a blank screen in the middle of the reel.
  private func prepareTextActs() {
    let dir = documents
    let acts = self.acts
    Thread.detachNewThread {
      for act in acts.compactMap({ $0 as? TextAct }) {
        let start = CFAbsoluteTimeGetCurrent()
        act.prepare(directory: dir)
        reelLog("opened %@ in %.0f ms", act.title,
              (CFAbsoluteTimeGetCurrent() - start) * 1000)
      }
    }
  }

  // MARK: - Reel

  private func enter(_ next: Int) {
    index = next
    advanced = false
    actStartedAt = CFAbsoluteTimeGetCurrent()

    let current = act
    let isText = current is TextAct
    title = current.title
    subtitle = current.subtitle
    backend = current is VisionAct
        ? (useCPU ? "XNNPACK · CPU" : "Core ML · Neural Engine")
        : current.backend
    headline = ""
    detail = isText ? "" : "starting…"
    showsText = isText
    isGenerating = isText
    smoothedMs = 0
    smoothedPeriod = 0
    actFrames = 0
    frames = 0
    if isText { body = "" }
    // Until the incoming model produces something the screen would otherwise keep the outgoing
    // model's overlay under the new act's title, which reads as the reel showing a wrong answer.
    if !isText, let plain = lastPlainFrame {
      stage = Frame(photo: plain, detail: "")
    }
    reelLog("act %@", current.title)

    queue.async { [weak self] in self?.swapModel(to: current) }
    if let textAct = current as? TextAct { run(textAct) }

    let work = DispatchWorkItem { [weak self] in self?.advance() }
    deadline?.cancel()
    deadline = work
    DispatchQueue.main.asyncAfter(deadline: .now() + (isText ? textTimeoutSeconds : visionSeconds),
                                  execute: work)
  }

  private func advance() {
    guard !advanced else { return }
    advanced = true
    deadline?.cancel()
    (act as? TextAct)?.cancel()
    enter((index + 1) % acts.count)
  }

  private func swapModel(to current: Act) {
    reportSamples()
    samplingAct = current.title
    module = nil
    processor = nil
    guard let vision = current as? VisionAct else { return }
    let wanted = useCPU ? (vision.cpuFile ?? vision.file) : vision.file
    vision.backend = useCPU ? "XNNPACK · CPU" : "Core ML · Neural Engine"
    let path = documents.appendingPathComponent(wanted).path
    guard FileManager.default.fileExists(atPath: path) else {
      DispatchQueue.main.async { [weak self] in
        guard let self, self.act === current else { return }
        self.detail = "\(wanted) not on the device"
      }
      return
    }
    let loaded = Module(filePath: path)
    do {
      try loaded.load()
    } catch {
      reelLog("%@ failed to load: %@", wanted, String(describing: error))
      return
    }
    module = loaded
    processor = ImageProcessor(config: vision.config)
    clip?.seek(toSeconds: vision.sceneOffsetSeconds)
    DispatchQueue.main.async { [weak self] in
      guard let self, self.act === current else { return }
      self.detail = "running…"
    }
  }

  /// Logs the act that just ended. The first few inferences are dropped: on Core ML the first one
  /// pays for compiling the model, and quoting a median that includes it describes the load, not
  /// the model.
  private func reportSamples() {
    defer {
      samples = []; periods = []; decodeMs = []; drawMs = []; pullMs = []; prepMs = []
      lastFrameAt = 0
    }
    guard samples.count > 6, !samplingAct.isEmpty else { return }
    let steady = samples.dropFirst(3).sorted()
    let median = steady[steady.count / 2]
    let shownFps: Double
    if periods.count > 6 {
      let gaps = periods.dropFirst(3).sorted()
      shownFps = 1000 / max(gaps[gaps.count / 2], 0.001)
    } else {
      shownFps = 0
    }
    func mid(_ xs: [Double]) -> Double {
      guard xs.count > 4 else { return 0 }
      let s = xs.dropFirst(3).sorted()
      return s[s.count / 2]
    }
    reelLog("%@ | %@ | infer %.1f | prep %.1f | pull %.1f | decode %.1f | draw %.1f | screen %.1f fps",
            samplingAct, useCPU ? "XNNPACK" : "Core ML", median,
            mid(prepMs), mid(pullMs), mid(decodeMs), mid(drawMs), shownFps)
  }

  // MARK: - Frames

  /// Pulls the clip one frame per inference, re-queuing itself so the work stays on the thread
  /// that owns the module.
  ///
  /// Two things here are load-bearing. The pool is explicit because a frame allocates several
  /// full-resolution images and this loop never returns to a runloop that would drain them — left
  /// alone it climbs until the system kills the app. And the loop is paced to the clip's own frame
  /// rate: on the Neural Engine an inference costs single-digit milliseconds, so an unpaced loop
  /// re-renders the same 30 fps footage hundreds of times a second for nothing.
  private func playClip() {
    let started = CFAbsoluteTimeGetCurrent()
    autoreleasepool {
      let elapsed = CFAbsoluteTimeGetCurrent() - actStartedAt
      let pullStart = CFAbsoluteTimeGetCurrent()
      let pulled = clip?.frame(atActTime: elapsed)
      pullMs.append((CFAbsoluteTimeGetCurrent() - pullStart) * 1000)
      if let buffer = pulled {
        consumeOnQueue(buffer)
      }
    }
    let spent = CFAbsoluteTimeGetCurrent() - started
    let wait = max(0, 1.0 / 30 - spent)
    queue.asyncAfter(deadline: .now() + wait) { [weak self] in self?.playClip() }
  }

  private func consume(_ buffer: CVPixelBuffer) {
    queue.async { [weak self] in autoreleasepool { self?.consumeOnQueue(buffer) } }
  }

  private func consumeOnQueue(_ buffer: CVPixelBuffer) {
    let current = act
    let decodeStart = CFAbsoluteTimeGetCurrent()
    guard let source = cgImage(from: buffer) else { return }
    decodeMs.append((CFAbsoluteTimeGetCurrent() - decodeStart) * 1000)
    // Only kept for the moment an act changes, so it does not need refreshing every frame.
    if lastPlainFrameAge > 20 {
      lastPlainFrame = source
      lastPlainFrameAge = 0
    }
    lastPlainFrameAge += 1

    guard let vision = current as? VisionAct, let module, let processor else {
      // A text act still wants the clip behind it rather than a black screen.
      if current is TextAct {
        DispatchQueue.main.async { [weak self] in
          guard let self, self.act === current else { return }
          self.stage = Frame(photo: source, detail: "")
        }
      }
      return
    }

    do {
      let prepStart = CFAbsoluteTimeGetCurrent()
      let input = vision.adjust(try processor.process(buffer))
      prepMs.append((CFAbsoluteTimeGetCurrent() - prepStart) * 1000)
      let start = CFAbsoluteTimeGetCurrent()
      let outputs: [Value] = try module.forward([input])
      let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000
      // The comparison act runs the same input through the CPU build straight afterwards, so both
      // numbers on screen come from the same frame rather than from two different moments.
      let phase = min(1, (CFAbsoluteTimeGetCurrent() - actStartedAt) / visionSeconds)
      let drawStart = CFAbsoluteTimeGetCurrent()
      guard let frame = vision.render(outputs: outputs, source: source, phase: phase) else {
        return
      }
      drawMs.append((CFAbsoluteTimeGetCurrent() - drawStart) * 1000)
      samples.append(ms)
      let now = CFAbsoluteTimeGetCurrent()
      if lastFrameAt > 0 {
        let gap = (now - lastFrameAt) * 1000
        periods.append(gap)
        smoothedPeriod = smoothedPeriod == 0 ? gap : smoothedPeriod * 0.8 + gap * 0.2
      }
      lastFrameAt = now
      dump(frame, for: current)
      smoothedMs = smoothedMs == 0 ? ms : smoothedMs * 0.7 + ms * 0.3
      let shown = smoothedMs
      // The rate the screen is actually managing, not the one the inference time implies. They are
      // not the same number — an eight-millisecond model still leaves the compositing, the colour
      // mapping and the hand-off to the main thread to pay for — and putting the implied one on
      // screen next to visibly slower footage is a claim anybody can see is false.
      let rate = smoothedPeriod > 0 ? 1000 / smoothedPeriod : 0
      actFrames += 1
      let done = actFrames
      DispatchQueue.main.async { [weak self] in
        guard let self, self.act === current else { return }
        self.stage = frame
        self.headline = String(format: "%.0f ms", shown)
        self.frames = done
        self.detail = rate > 0
          ? String(format: "%.0f fps  ·  %@", rate, frame.detail)
          : frame.detail
      }
    } catch {
      reelLog("frame failed on %@: %@", current.title, String(describing: error))
    }
  }

  /// Saves the act's rendering once it has settled — early enough to be mid-act, late enough that
  /// a wipe or a sweep has somewhere to be.
  private func dump(_ frame: Frame, for current: Act) {
    guard dumpsWanted, !dumped.contains(current.title),
          CFAbsoluteTimeGetCurrent() - actStartedAt > 5.5,
          let png = UIImage(cgImage: frame.overlay ?? frame.photo).pngData() else { return }
    dumped.insert(current.title)
    let name = current.title.replacingOccurrences(of: " ", with: "_").lowercased()
    try? png.write(to: documents.appendingPathComponent("dump_\(name).png"))
  }

  private func cgImage(from buffer: CVPixelBuffer) -> CGImage? {
    let ci = CIImage(cvPixelBuffer: buffer)
    return Engine.ciContext.createCGImage(ci, from: ci.extent)
  }

  private static let ciContext = CIContext(options: [.useSoftwareRenderer: false])

  // MARK: - Text acts

  private func run(_ textAct: TextAct) {
    let sink = TextSink(
      body: { [weak self] text in
        DispatchQueue.main.async {
          guard let self, self.act === textAct else { return }
          self.body = text
        }
      },
      stats: { [weak self] headline, detail in
        DispatchQueue.main.async {
          guard let self, self.act === textAct else { return }
          self.headline = headline
          self.detail = detail
        }
      },
      done: { [weak self] in
        DispatchQueue.main.async {
          guard let self, self.act === textAct else { return }
          self.isGenerating = false
          self.advance()
        }
      })
    Thread.detachNewThread {
      textAct.run(sink: sink)
    }
  }
}

/// Where a ``TextAct`` writes. Every call lands on the main thread.
struct TextSink {
  let body: (String) -> Void
  /// The headline number and the line under it, kept apart so the view can size them differently.
  let stats: (String, String) -> Void
  let done: () -> Void
}

/// A model that produces text on its own clock rather than per frame.
protocol TextAct: Act {
  /// Open the model. Called off the main thread, before the reel reaches this act.
  func prepare(directory: URL)
  func run(sink: TextSink)
  /// Cut the act short because the reel's clock ran out; otherwise the abandoned work competes
  /// with the next act for the same cores.
  func cancel()
}
