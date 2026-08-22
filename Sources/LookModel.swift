import ExecuTorch
import Foundation
import UIKit

/// A picture and what the model says about it.
///
/// Drives the three methods in the vision-language `.pte` directly rather than going through
/// `MultimodalRunner`. That runner hands `vision_encoder` an NCHW image and nothing else, and this
/// encoder takes the patch sequence: cutting the picture up inside the graph would have bridged
/// the two, but the `unfold` chain does not survive lowering — exported, it disagrees with itself
/// at corr 0.36 and the model describes every photograph as a pixelated abstract pattern.
final class LookModel: ObservableObject {
  @Published var picture: UIImage?
  @Published var answer = ""
  @Published var status = ""
  @Published var isBusy = false
  @Published var rate = ""
  /// Whatever the reader typed. Tokenized on the phone, so it is not a fixed demo script.
  @Published var question = "Describe this picture in one sentence."
  @Published private(set) var model = ""
  @Published private(set) var isReady = false
  /// Every vision-language model sitting in Documents, so a demo can switch sizes on the spot.
  @Published private(set) var choices: [String] = []


  private static let side = 512
  private static let patch = 16
  private static let tiles = (side / patch) * (side / patch)

  private var module: Module?
  private var tokenizer: VLTokenizer?
  private var files: [URL] = []
  private var vocabularies: [URL] = []
  private let queue = DispatchQueue(label: "look.model", qos: .userInitiated)
  private let documents = FileManager.default.urls(for: .documentDirectory,
                                                   in: .userDomainMask)[0]

  /// What is on the phone, and open the smallest of them.
  func scan() {
    guard files.isEmpty else { return }
    let all = (try? FileManager.default.contentsOfDirectory(
      at: documents, includingPropertiesForKeys: [.fileSizeKey])) ?? []
    // A model is anything with a tokenizer bundle beside it: `<name>.pte` next to
    // `<name>_tokenizer.json`. The two families need different bundles, so they are matched
    // by name rather than there being one of them.
    vocabularies = all.filter { $0.lastPathComponent.hasSuffix("_tokenizer.json") }
    files = all
      .filter { $0.pathExtension == "pte" && vocabulary(for: $0) != nil }
      .sorted { size(of: $0) < size(of: $1) }
    choices = files.map(Self.shortName)
    guard let first = files.first else {
      status = "Put a .pte and its matching _tokenizer.json in Documents."
      return
    }
    open(first)
  }

  /// Swap to another size. The old module is dropped first: two of these do not fit at once.
  func use(_ choice: String) {
    guard !isBusy, choice != model,
          let file = files.first(where: { Self.shortName($0) == choice }) else { return }
    module = nil
    isReady = false
    answer = ""
    rate = ""
    picture = nil
    open(file)
  }

  private func open(_ file: URL) {
    guard !isBusy else { return }
    guard let vocabulary = vocabulary(for: file),
          let words = VLTokenizer(path: vocabulary.path) else {
      status = "No tokenizer bundle beside \(file.lastPathComponent)."
      return
    }
    isBusy = true
    status = "opening the model…"
    model = Self.shortName(file)
    tokenizer = words
    question = words.question
    let started = CFAbsoluteTimeGetCurrent()

    queue.async { [weak self] in
      guard let self else { return }
      let opened = Module(filePath: file.path)
      do {
        // The three entry points, loaded up front: the first use of any of them is where the
        // delegate does its work, and paying for that mid-answer looks like a stall.
        for method in ["vision_encoder", "token_embeddings", "text_model"] {
          try opened.load(method)
        }
      } catch {
        DispatchQueue.main.async {
          self.isBusy = false
          self.status = "The model would not open: \(error)"
        }
        return
      }
      reelLog("look opened %@ in %.1f s", self.model, CFAbsoluteTimeGetCurrent() - started)
      DispatchQueue.main.async {
        self.module = opened
        self.isReady = true
        self.isBusy = false
        self.status = ""
      }
    }
  }

  /// The bundle whose name prefixes this model's, so two families can sit side by side.
  private func vocabulary(for file: URL) -> URL? {
    let stem = file.deletingPathExtension().lastPathComponent
    return vocabularies.first { candidate in
      let name = candidate.lastPathComponent.replacingOccurrences(of: "_tokenizer.json",
                                                                  with: "")
      return stem.hasPrefix(name)
    }
  }

  private func size(of file: URL) -> Int {
    (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
  }

  /// The name without the parts every one of them carries.
  private static func shortName(_ file: URL) -> String {
    file.deletingPathExtension().lastPathComponent
      .replacingOccurrences(of: "_xnnpack", with: "")
      .replacingOccurrences(of: "_8da4w", with: "")
  }

  func look(at image: UIImage) {
    guard let module, let tokenizer, !isBusy else { return }
    let asked = question.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !asked.isEmpty else { return }
    picture = image
    answer = ""
    rate = ""
    isBusy = true
    status = "looking…"
    let started = CFAbsoluteTimeGetCurrent()

    queue.async { [weak self] in
      guard let self else { return }
      do {
        // Either the picture or the patch sequence, depending on where the family's tower
        // starts: SmolVLM's begins with a convolution and takes NCHW, LFM2.5-VL's begins
        // with a linear layer over patches.
        let seen: [Value]
        if tokenizer.takesPicture {
          seen = try module.execute("vision_encoder", [try Self.pixels(from: image)])
        } else {
          var ones = [Int64](repeating: 1, count: Self.tiles)
          let mask = ones.withUnsafeBytes {
            Tensor<Int64>(bytes: $0.baseAddress!, shape: [1, Self.tiles])
          }
          seen = try module.execute("vision_encoder",
                                    [try Self.patches(from: image), mask])
        }

        // Prompt, picture, prompt, question, prompt. The image rows sit inside the words,
        // which is why the decoder takes embeddings rather than ids — and the piece between
        // the rows and the question is not optional: LFM2.5-VL closes the picture with an
        // `<|image_end|>` there.
        let sequence = try Self.join([
          try Self.embed(tokenizer.before, module),
          seen[0].tensor()!,
          try Self.embed(tokenizer.between + tokenizer.encode(asked) + tokenizer.after,
                         module),
        ])

        // All of it in one call, and one row per step after that. The decoder keeps its own
        // cache, and positions starting at zero are what clear it for a new picture.
        var at = sequence.shape[1]
        var out: [Value] = try module.execute("text_model", [sequence, Self.positions(0, at)])
        var produced: [Int] = []

        for _ in 0..<96 {
          guard let logits: Tensor<Float> = out[0].tensor() else { break }
          let next = Self.argmaxOfLastRow(logits)
          if next == tokenizer.endOfTurn { break }
          produced.append(next)
          let text = tokenizer.decode(produced)
          let elapsed = CFAbsoluteTimeGetCurrent() - started
          DispatchQueue.main.async {
            self.status = ""
            self.answer = text
            self.rate = String(format: "%.0f tok/s", Double(produced.count) / max(elapsed, 0.001))
          }
          out = try module.execute("text_model",
                                   [try Self.embed([next], module), Self.positions(at, 1)])
          at += 1
        }
        reelLog("look | %@ | %d tokens in %.1f s", self.model, produced.count,
                CFAbsoluteTimeGetCurrent() - started)
      } catch {
        DispatchQueue.main.async { self.status = "Looking failed: \(error)" }
      }
      DispatchQueue.main.async { self.isBusy = false }
    }
  }

  /// `count` positions starting at `from`, which is how the decoder is told where to write.
  private static func positions(_ from: Int, _ count: Int) -> Tensor<Int64> {
    var counted = (0..<count).map { Int64(from + $0) }
    return counted.withUnsafeBytes {
      Tensor<Int64>(bytes: $0.baseAddress!, shape: [1, count])
    }
  }

  // MARK: - Turning a photograph into what the encoder takes

  /// The picture as NCHW, scaled to [-1, 1]. Both families normalise the same way.
  private static func pixels(from image: UIImage) throws -> Tensor<Float> {
    let bytes = try drawn(image)
    var values = [Float](repeating: 0, count: 3 * side * side)
    for channel in 0..<3 {
      for pixel in 0..<(side * side) {
        values[channel * side * side + pixel] =
          Float(bytes[pixel * 4 + channel]) / 255.0 * 2 - 1
      }
    }
    return values.withUnsafeBytes {
      Tensor<Float>(bytes: $0.baseAddress!, shape: [1, 3, side, side])
    }
  }

  /// The square, drawn once into RGBA bytes.
  private static func drawn(_ image: UIImage) throws -> [UInt8] {
    guard let square = image.squareCropped(to: side), let cg = square.cgImage else {
      throw NSError(domain: "look", code: 1)
    }
    var bytes = [UInt8](repeating: 0, count: side * side * 4)
    guard let context = CGContext(data: &bytes, width: side, height: side,
                                  bitsPerComponent: 8, bytesPerRow: side * 4,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
    else { throw NSError(domain: "look", code: 2) }
    context.draw(cg, in: CGRect(x: 0, y: 0, width: side, height: side))
    return bytes
  }

  /// Centre-cropped to a square, resized, scaled to [-1, 1], cut into patches.
  ///
  /// Channels last *within* a patch — the row is (row, column, channel). The channel-major
  /// order a reader would assume is wrong by 1.98 in the worst element against the reference
  /// processor, and the model then reports seeing a pixelated pattern rather than a street.
  private static func patches(from image: UIImage) throws -> Tensor<Float> {
    let bytes = try drawn(image)
    let grid = side / patch
    var values = [Float](repeating: 0, count: tiles * patch * patch * 3)
    var at = 0
    for tileRow in 0..<grid {
      for tileColumn in 0..<grid {
        for y in 0..<patch {
          for x in 0..<patch {
            let pixel = ((tileRow * patch + y) * side + tileColumn * patch + x) * 4
            for channel in 0..<3 {
              values[at] = Float(bytes[pixel + channel]) / 255.0 * 2 - 1
              at += 1
            }
          }
        }
      }
    }
    return values.withUnsafeBytes {
      Tensor<Float>(bytes: $0.baseAddress!, shape: [1, tiles, patch * patch * 3])
    }
  }

  private static func embed(_ ids: [Int], _ module: Module) throws -> Tensor<Float> {
    var raw = ids.map(Int64.init)
    let tokens = raw.withUnsafeBytes {
      Tensor<Int64>(bytes: $0.baseAddress!, shape: [1, ids.count])
    }
    let out: [Value] = try module.execute("token_embeddings", [tokens])
    guard let rows: Tensor<Float> = out[0].tensor() else {
      throw NSError(domain: "look", code: 3)
    }
    return rows
  }

  /// Concatenates along the sequence axis, which is what splicing image rows into a prompt is.
  private static func join(_ parts: [Tensor<Float>]) throws -> Tensor<Float> {
    let width = parts[0].shape.last!
    var all: [Float] = []
    for part in parts {
      all.append(contentsOf: part.scalars())
    }
    let length = all.count / width
    return all.withUnsafeBytes {
      Tensor<Float>(bytes: $0.baseAddress!, shape: [1, length, width])
    }
  }

  private static func argmaxOfLastRow(_ logits: Tensor<Float>) -> Int {
    let scalars = logits.scalars()
    let width = logits.shape.last!
    let start = scalars.count - width
    var best = start
    for i in start..<scalars.count where scalars[i] > scalars[best] { best = i }
    return best - start
  }
}

extension UIImage {
  /// The middle square, at `side` points. Squashing instead is visible in the answer.
  func squareCropped(to side: Int) -> UIImage? {
    let shortest = min(size.width, size.height)
    let box = CGRect(x: (size.width - shortest) / 2, y: (size.height - shortest) / 2,
                     width: shortest, height: shortest)
    guard let cropped = cgImage?.cropping(to: CGRect(
      x: box.origin.x * scale, y: box.origin.y * scale,
      width: box.width * scale, height: box.height * scale)) else { return nil }
    let format = UIGraphicsImageRendererFormat.default()
    format.scale = 1
    let target = CGSize(width: side, height: side)
    return UIGraphicsImageRenderer(size: target, format: format).image { context in
      drawingImages(in: context.cgContext, size: target) { rect in
        context.cgContext.draw(cropped, in: rect)
      }
    }
  }
}
