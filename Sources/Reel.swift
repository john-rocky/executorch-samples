import CoreVideo
import ExecuTorch
import UIKit

/// What an act produced: the frame to show and one line naming what happened.
/// What an act wants on screen, as pieces rather than as a picture.
///
/// Composing them here — a full-resolution `UIGraphicsImageRenderer` pass, then a fresh `UIImage`
/// handed to SwiftUI to upload as a texture — cost more per frame than the model did once the
/// delegate was doing its job. Handing over the photograph, the model's own small output and where
/// the reveal has reached lets Core Animation scale and stack them on the GPU, which is what it is
/// for.
struct Frame {
  /// The source frame, shown underneath.
  let photo: CGImage
  /// The model's output, stretched over the photograph. Nil leaves the photograph bare.
  let overlay: CGImage?
  /// How much of the width the overlay covers, 0 to 1.
  let reveal: CGFloat
  let detail: String

  init(photo: CGImage, overlay: CGImage? = nil, reveal: CGFloat = 1, detail: String) {
    self.photo = photo
    self.overlay = overlay
    self.reveal = reveal
    self.detail = detail
  }
}

/// One segment of the reel.
///
/// Two kinds exist because two kinds of model are being shown. A ``VisionAct`` is pulled along by
/// the frame source and has nothing to do until a frame arrives. A ``TextAct`` drives itself and
/// streams text out at whatever rate the model produces it.
protocol Act: AnyObject {
  /// Shown large on screen; the reel is its own caption.
  var title: String { get }
  var subtitle: String { get }

  /// Which engine this act's model actually runs on. Shown on screen because it is the claim the
  /// reel is making, and because it is not the same for every act.
  var backend: String { get }

  /// Where in `scene.mp4` this act starts playing.
  ///
  /// Which model wants which footage is not a matter of taste: MODNet cuts a person out of a
  /// background, and pointed at an empty pavement it correctly reports no foreground at all.
  var sceneOffsetSeconds: Double { get }
}

// MARK: - Vision

/// A model fed by the frame source.
///
/// Each act owns its preprocessing because the normalizations genuinely differ — ImageNet, plain
/// 0-255, and [-1, 1] all appear among four models, and using the wrong one produces a
/// plausible-looking wrong answer rather than an error.
class VisionAct: Act {
  let title: String
  let subtitle: String
  /// The Core ML build.
  let file: String
  /// The XNNPACK build of the very same model, if there is one. A run uses one or the other, never
  /// both: the comparison is made by recording the reel twice and laying the two side by side,
  /// which keeps each run full screen.
  let cpuFile: String?
  let sceneOffsetSeconds: Double
  let config: ImageProcessorConfig
  var backend = "Core ML · Neural Engine"

  init(title: String, subtitle: String, file: String, cpuFile: String? = nil,
       sceneOffsetSeconds: Double, config: ImageProcessorConfig) {
    self.title = title
    self.subtitle = subtitle
    self.file = file
    self.cpuFile = cpuFile
    self.sceneOffsetSeconds = sceneOffsetSeconds
    self.config = config
  }

  /// Hook for the acts that need the tensor altered after preprocessing but before inference.
  func adjust(_ input: Tensor<Float>) -> Tensor<Float> { input }

  /// - Parameter phase: how far through this act's slot the frame is, 0 to 1.
  func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? { nil }
}

/// YOLOX-s: boxes drawn over the frame.
final class Detect: VisionAct {
  private static let side = 640
  private static let scoreThreshold: Float = 0.45
  private static let iouThreshold: Float = 0.45

  init() {
    super.init(
      title: "Object detection",
      subtitle: "YOLOX-s · COCO",
      file: "yolox_s_coreml_all.pte",
      cpuFile: "yolox_s_xnnpack_fp32.pte",
      sceneOffsetSeconds: 0,
      // YOLOX v0.3+ takes raw 0-255 pixels with no normalization at all. Feeding it the usual
      // 0-1 or ImageNet input does not fail, it just detects almost nothing.
      config: ImageProcessorConfig(
        targetWidth: Self.side, targetHeight: Self.side, resizeMode: .stretch,
        normalization: ImageNormalization(scaleFactor: 1, mean: [0, 0, 0],
                                          standardDeviation: [1, 1, 1])))
  }

  /// YOLOX expects BGR. The processor only ever produces RGB, so the two outer planes are swapped
  /// here rather than in the graph.
  override func adjust(_ input: Tensor<Float>) -> Tensor<Float> {
    let plane = Self.side * Self.side
    var scalars = input.scalars()
    guard scalars.count == plane * 3 else { return input }
    for i in 0..<plane {
      scalars.swapAt(i, 2 * plane + i)
    }
    return scalars.withUnsafeBytes { raw in
      Tensor<Float>(bytes: raw.baseAddress!, shape: [1, 3, Self.side, Self.side])
    }
  }

  override func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? {
    guard let raw: Tensor<Float> = outputs[0].tensor() else { return nil }
    let boxes = raw.withUnsafeBytes { buf -> [Detection] in
      decode(buf, sourceWidth: source.width, sourceHeight: source.height)
    }
    let kept = nonMaxSuppression(boxes)
    let counts = Dictionary(grouping: kept, by: { $0.classIndex })
      .map { "\($0.value.count) \(COCO.labels[$0.key])" }
      .sorted()
      .joined(separator: ", ")
    return Frame(photo: draw(kept, on: source).cgImage ?? source,
                 detail: kept.isEmpty ? "nothing over 45%" : counts)
  }

  private struct Detection {
    let rect: CGRect
    let score: Float
    let classIndex: Int
  }

  /// `[1, 8400, 85]`: cx, cy, w, h in input pixels, then objectness, then 80 class scores.
  private func decode(_ buf: UnsafeBufferPointer<Float>, sourceWidth: Int,
                      sourceHeight: Int) -> [Detection] {
    let stride = 85
    let anchors = buf.count / stride
    let sx = CGFloat(sourceWidth) / CGFloat(Self.side)
    let sy = CGFloat(sourceHeight) / CGFloat(Self.side)
    var out: [Detection] = []
    for a in 0..<anchors {
      let base = a * stride
      let objectness = buf[base + 4]
      if objectness < Self.scoreThreshold { continue }
      var best = 0
      var bestScore: Float = 0
      for c in 0..<80 {
        let s = buf[base + 5 + c]
        if s > bestScore {
          bestScore = s
          best = c
        }
      }
      let score = objectness * bestScore
      if score < Self.scoreThreshold { continue }
      let cx = CGFloat(buf[base]), cy = CGFloat(buf[base + 1])
      let w = CGFloat(buf[base + 2]), h = CGFloat(buf[base + 3])
      out.append(Detection(
        rect: CGRect(x: (cx - w / 2) * sx, y: (cy - h / 2) * sy, width: w * sx, height: h * sy),
        score: score, classIndex: best))
    }
    return out
  }

  private func nonMaxSuppression(_ boxes: [Detection]) -> [Detection] {
    var kept: [Detection] = []
    for candidate in boxes.sorted(by: { $0.score > $1.score }) {
      var overlaps = false
      for k in kept where k.classIndex == candidate.classIndex {
        let intersection = k.rect.intersection(candidate.rect)
        if intersection.isNull { continue }
        let inter = intersection.width * intersection.height
        let union = k.rect.width * k.rect.height + candidate.rect.width * candidate.rect.height
          - inter
        if union > 0, Float(inter / union) > Self.iouThreshold {
          overlaps = true
          break
        }
      }
      if !overlaps { kept.append(candidate) }
      if kept.count >= 40 { break }
    }
    return kept
  }

  private func draw(_ boxes: [Detection], on source: CGImage) -> UIImage {
    let size = CGSize(width: source.width, height: source.height)
    let bounds = CGRect(origin: .zero, size: size)
    let renderer = UIGraphicsImageRenderer(size: size, format: opaqueFormat())
    return renderer.image { ctx in
      let cg = ctx.cgContext
      drawingImages(in: cg, size: size) { rect in cg.draw(source, in: rect) }

      let lineWidth = max(4, size.width / 180)
      let fontSize = max(22, size.width / 30)
      let font = UIFont.monospacedDigitSystemFont(ofSize: fontSize, weight: .bold)

      for box in boxes {
        let color = boxColor(for: box.classIndex)
        cg.setStrokeColor(color.cgColor)
        cg.setLineWidth(lineWidth)
        cg.stroke(box.rect.insetBy(dx: -lineWidth / 2, dy: -lineWidth / 2))
      }

      // Labels go on after every box so a later box cannot draw over an earlier label, and each
      // one is nudged clear of the labels already placed. Clustered people used to stack four
      // labels on the same pixels and the result read as garbled text.
      var placed: [CGRect] = []
      for box in boxes.sorted(by: { $0.rect.minY < $1.rect.minY }) {
        let text = "\(COCO.labels[box.classIndex]) \(Int(box.score * 100))%"
        let attributes: [NSAttributedString.Key: Any] = [
          .font: font,
          .foregroundColor: UIColor.black,
        ]
        let textSize = (text as NSString).size(withAttributes: attributes)
        let padding = fontSize * 0.28
        var label = CGRect(x: box.rect.minX,
                           y: box.rect.minY - textSize.height - padding,
                           width: textSize.width + padding * 2,
                           height: textSize.height + padding * 0.6)
        // Above the box by default; inside it when that would fall off the top of the frame.
        if label.minY < 0 { label.origin.y = box.rect.minY + padding * 0.5 }
        label.origin.x = min(max(0, label.minX), size.width - label.width)
        var guard_ = 0
        while placed.contains(where: { $0.intersects(label) }), guard_ < 6 {
          label.origin.y += label.height + padding * 0.4
          guard_ += 1
        }
        guard bounds.contains(CGPoint(x: label.midX, y: label.midY)) else { continue }
        placed.append(label)

        let color = boxColor(for: box.classIndex)
        cg.setFillColor(color.cgColor)
        cg.fill(label)
        (text as NSString).draw(at: CGPoint(x: label.minX + padding, y: label.minY + padding * 0.3),
                                withAttributes: attributes)
      }
    }
  }
}

/// PIDNet-S: the Cityscapes palette over the frame.
final class Segment: VisionAct {
  private static let side = 1024
  private static let grid = 128
  private static let classes = 19

  init() {
    super.init(
      title: "Semantic segmentation",
      subtitle: "PIDNet-S · Cityscapes",
      file: "pidnet_s_cityscapes_coreml_all.pte",
      cpuFile: "pidnet_s_cityscapes_xnnpack_fp32.pte",
      sceneOffsetSeconds: 4,
      config: ImageProcessorConfig(targetWidth: Self.side, targetHeight: Self.side, resizeMode: .stretch,
                                   normalization: .imagenet()))
  }

  override func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? {
    guard let logits: Tensor<Float> = outputs[0].tensor() else { return nil }
    let g = Self.grid
    var rgba = [UInt8](repeating: 0, count: g * g * 4)
    var histogram = [Int](repeating: 0, count: Self.classes)
    logits.withUnsafeBytes { buf in
      let plane = g * g
      for i in 0..<plane {
        var best = 0
        var bestValue = -Float.greatestFiniteMagnitude
        for c in 0..<Self.classes {
          let v = buf[c * plane + i]
          if v > bestValue {
            bestValue = v
            best = c
          }
        }
        histogram[best] += 1
        let color = Cityscapes.palette[best]
        rgba[i * 4] = color.0
        rgba[i * 4 + 1] = color.1
        rgba[i * 4 + 2] = color.2
        rgba[i * 4 + 3] = 140
      }
    }
    guard let mask = imageFromRGBA(rgba, width: g, height: g) else { return nil }
    // "19 classes" is a property of the model and never changes; what the model actually said
    // about this frame is the interesting part, so the three largest classes are named instead.
    let total = Double(g * g)
    let top = histogram.enumerated()
      .filter { $0.element > 0 }
      .sorted { $0.element > $1.element }
      .prefix(3)
      .map { String(format: "%@ %.0f%%", Cityscapes.labels[$0.offset],
                    Double($0.element) * 100 / total) }
      .joined(separator: "  ·  ")
    return Frame(photo: composite(mask, over: source).cgImage ?? source, detail: top)
  }
}

/// Depth Anything V2-S: the colour ramp fills the frame.
final class Depth: VisionAct {
  private static let side = 518

  init() {
    super.init(
      title: "Monocular depth",
      subtitle: "Depth Anything V2-S",
      file: "depth_anything_v2_small_coreml_all.pte",
      cpuFile: "depth_anything_v2_small_xnnpack_fp32.pte",
      sceneOffsetSeconds: 8,
      config: ImageProcessorConfig(targetWidth: Self.side, targetHeight: Self.side, resizeMode: .stretch,
                                   normalization: .imagenet()))
  }

  override func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? {
    guard let depth: Tensor<Float> = outputs[0].tensor() else { return nil }
    let n = Self.side * Self.side
    var rgba = [UInt8](repeating: 255, count: n * 4)
    depth.withUnsafeBytes { buf in
      // The head emits relative inverse depth with no fixed range, so the ramp is normalized per
      // frame. That is why the colours breathe slightly as the scene moves.
      var lo = Float.greatestFiniteMagnitude
      var hi = -Float.greatestFiniteMagnitude
      for i in 0..<n {
        lo = min(lo, buf[i])
        hi = max(hi, buf[i])
      }
      let scale = hi > lo ? 255 / (hi - lo) : 0
      for i in 0..<n {
        let c = Turbo.table[Int((buf[i] - lo) * scale)]
        rgba[i * 4] = c.0
        rgba[i * 4 + 1] = c.1
        rgba[i * 4 + 2] = c.2
      }
    }
    guard let map = imageFromRGBA(rgba, width: Self.side, height: Self.side, smooth: true) else {
      return nil
    }
    // A full-screen ramp is pretty but says nothing about where it came from. Sweeping the reveal
    // across the frame keeps the photograph and its depth on screen together, so the eye can check
    // one against the other. Where the sweep has reached is a number now; the stacking is the
    // compositor's job.
    let sweep = min(1, max(0, (phase - 0.12) / 0.5))
    return Frame(photo: source, overlay: map, reveal: CGFloat(sweep),
                 detail: "near is red, far is blue")
  }
}

/// MODNet: the background is cut away.
final class Matte: VisionAct {
  private static let side = 512

  init() {
    super.init(
      title: "Background removal",
      subtitle: "MODNet",
      file: "modnet_portrait_matting_coreml_all.pte",
      cpuFile: "modnet_portrait_matting_xnnpack_fp32.pte",
      // The portrait half of the clip; a matting model on an empty street has nothing to cut out.
      sceneOffsetSeconds: 21,
      config: ImageProcessorConfig(
        targetWidth: Self.side, targetHeight: Self.side, resizeMode: .stretch,
        // (pixel / 255 - 0.5) / 0.5 maps 0-255 onto [-1, 1].
        normalization: ImageNormalization(scaleFactor: 1.0 / 255.0, mean: [0.5, 0.5, 0.5],
                                          standardDeviation: [0.5, 0.5, 0.5])))
  }

  override func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? {
    guard let alpha: Tensor<Float> = outputs[0].tensor() else { return nil }
    let n = Self.side * Self.side
    var mask = [UInt8](repeating: 0, count: n * 4)
    var covered = 0
    alpha.withUnsafeBytes { buf in
      for i in 0..<n {
        let a = max(0, min(1, buf[i]))
        if a > 0.5 { covered += 1 }
        mask[i * 4 + 3] = UInt8(a * 255)
      }
    }
    guard let alphaImage = imageFromRGBA(mask, width: Self.side, height: Self.side, smooth: true)
    else { return nil }
    let size = CGSize(width: source.width, height: source.height)
    let renderer = UIGraphicsImageRenderer(size: size, format: matteFormat())
    let cut = renderer.image { ctx in
      let cg = ctx.cgContext
      if let backdrop = CGGradient(
        colorsSpace: CGColorSpaceCreateDeviceRGB(),
        colors: [UIColor(red: 0.04, green: 0.44, blue: 0.34, alpha: 1).cgColor,
                 UIColor(red: 0.02, green: 0.20, blue: 0.28, alpha: 1).cgColor] as CFArray,
        locations: [0, 1]) {
        cg.drawLinearGradient(backdrop, start: .zero, end: CGPoint(x: 0, y: size.height),
                              options: [])
      }
      drawingImages(in: cg, size: size) { full in
        cg.saveGState()
        cg.clip(to: full, mask: alphaImage)
        cg.draw(source, in: full)
        cg.restoreGState()
      }
    }
    return Frame(photo: cut.cgImage ?? source,
                 detail: String(format: "foreground %.0f%%", Double(covered) * 100 / Double(n)))
  }
}

private func matteFormat() -> UIGraphicsImageRendererFormat {
  let format = UIGraphicsImageRendererFormat.default()
  format.opaque = true
  format.scale = 1
  return format
}

// MARK: - Drawing helpers

/// Draws CGImages the right way up inside a UIKit renderer.
///
/// `UIGraphicsImageRenderer` hands over a context in UIKit coordinates — origin top left, y
/// growing downwards — but `CGContext.draw` places an image in Core Graphics coordinates, so every
/// image comes out upside down while text drawn through UIKit lands upright. Flipping for the
/// image work and restoring before the text keeps both honest.
func drawingImages(in cg: CGContext, size: CGSize, _ body: (CGRect) -> Void) {
  cg.saveGState()
  cg.translateBy(x: 0, y: size.height)
  cg.scaleBy(x: 1, y: -1)
  body(CGRect(origin: .zero, size: size))
  cg.restoreGState()
}


private func opaqueFormat() -> UIGraphicsImageRendererFormat {
  let format = UIGraphicsImageRendererFormat.default()
  format.opaque = true
  format.scale = 1
  return format
}

/// Builds a CGImage from tightly packed RGBA bytes.
///
/// `smooth` decides how the image is upscaled to the frame. Continuous fields — depth, an alpha
/// matte — should be interpolated. A class map must not be: blending two palette entries invents a
/// colour that stands for no class at all.
func imageFromRGBA(_ rgba: [UInt8], width: Int, height: Int, smooth: Bool = false) -> CGImage? {
  guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
  return CGImage(
    width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
    bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
    provider: provider, decode: nil, shouldInterpolate: smooth, intent: .defaultIntent)
}

/// Stretches `overlay` across `source` and draws it on top.
func composite(_ overlay: CGImage, over source: CGImage) -> UIImage {
  let size = CGSize(width: source.width, height: source.height)
  let renderer = UIGraphicsImageRenderer(size: size, format: opaqueFormat())
  return renderer.image { ctx in
    drawingImages(in: ctx.cgContext, size: size) { rect in
      ctx.cgContext.draw(source, in: rect)
      ctx.cgContext.draw(overlay, in: rect)
    }
  }
}
