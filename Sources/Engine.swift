import AVFoundation
import Combine
import CoreVideo
import ExecuTorch
import UIKit

/// How long a vision act holds the screen. Text acts run until the model stops.
private let visionSeconds: Double = 9

/// A text act that never finishes still has to hand the screen back.
private let textTimeoutSeconds: Double = 45

/// Drives the reel: one model at a time, filling the screen, advancing on its own.
///
/// Loading is the long pole on this path, not inference — the Core ML delegate compiles the model
/// on first use — so the two text models are opened up front on their own thread and the vision
/// models are opened as their act arrives.
final class Engine: ObservableObject {
  @Published var outputImage: UIImage?
  @Published var title = ""
  @Published var subtitle = ""
  @Published var backend = ""
  /// The number the reel exists to show, on its own so the view can set it big.
  @Published var headline = ""
  @Published var detail = ""
  @Published var body = ""
  @Published var showsText = false
  @Published var isGenerating = false
  @Published var index = 0

  var actCount: Int { acts.count }

  /// Every act is the same model on both engines. The reel exists to make one point, so it makes
  /// it four times rather than once among five other things.
  private let acts: [Act] = [Depth(), Matte(), Segment(), Detect()]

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
  private var lastPlainFrame: UIImage?
  private var lastPlainFrameAge = 99
  /// Smoothed so the headline reads as a rate rather than flickering every frame.
  private var smoothedMs: Double = 0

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
    Thread.detachNewThread { [acts] in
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
    if isText { body = "" }
    // Until the incoming model produces something the screen would otherwise keep the outgoing
    // model's overlay under the new act's title, which reads as the reel showing a wrong answer.
    if !isText, let plain = lastPlainFrame { outputImage = plain }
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
      if let clip, let buffer = clip.frame(atActTime: elapsed) {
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
    guard let source = cgImage(from: buffer) else { return }
    // Only kept for the moment an act changes, so it does not need refreshing every frame.
    if lastPlainFrameAge > 20 {
      lastPlainFrame = UIImage(cgImage: source)
      lastPlainFrameAge = 0
    }
    lastPlainFrameAge += 1

    guard let vision = current as? VisionAct, let module, let processor else {
      // A text act still wants the clip behind it rather than a black screen.
      if current is TextAct {
        let plain = UIImage(cgImage: source)
        DispatchQueue.main.async { [weak self] in
          guard let self, self.act === current else { return }
          self.outputImage = plain
        }
      }
      return
    }

    do {
      let input = vision.adjust(try processor.process(buffer))
      let start = CFAbsoluteTimeGetCurrent()
      let outputs: [Value] = try module.forward([input])
      let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000
      // The comparison act runs the same input through the CPU build straight afterwards, so both
      // numbers on screen come from the same frame rather than from two different moments.
      let phase = min(1, (CFAbsoluteTimeGetCurrent() - actStartedAt) / visionSeconds)
      guard let frame = vision.render(outputs: outputs, source: source, phase: phase) else {
        return
      }
      smoothedMs = smoothedMs == 0 ? ms : smoothedMs * 0.7 + ms * 0.3
      let shown = smoothedMs
      DispatchQueue.main.async { [weak self] in
        guard let self, self.act === current else { return }
        self.outputImage = frame.image
        self.headline = String(format: "%.0f ms", shown)
        self.detail = String(format: "%.0f fps  ·  %@", 1000 / max(shown, 0.001), frame.detail)
      }
    } catch {
      reelLog("frame failed on %@: %@", current.title, String(describing: error))
    }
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
