import ExecuTorch
import UIKit

/// The same graph, twice, on both engines at once.
///
/// Every other act shows a number you have to take on trust as fast. This one runs MODNet through
/// the Core ML delegate and through XNNPACK on the same frame, in the same second, and puts both
/// timings on screen — which is the only form of the claim that cannot be argued with.
///
/// Both models stay open for the length of the act and are dropped at the end of it. That is
/// deliberate: XNNPACK's Apple preset shares one workspace across every delegate instance, so the
/// fewer XNNPACK graphs alive at once, the better.
final class Versus: VisionAct {
  private static let side = 512
  private static let cpuFile = "modnet_portrait_matting_xnnpack_fp32.pte"

  private var cpu: Module?
  private var cpuMissing = false
  private var neuralMs: Double = 0
  private var cpuMs: Double = 0

  init() {
    super.init(
      title: "Same model, both engines",
      subtitle: "MODNet · Core ML vs XNNPACK",
      file: "modnet_portrait_matting_coreml_all.pte",
      sceneOffsetSeconds: 21,
      config: ImageProcessorConfig(
        targetWidth: Self.side, targetHeight: Self.side, resizeMode: .stretch,
        normalization: ImageNormalization(scaleFactor: 1.0 / 255.0, mean: [0.5, 0.5, 0.5],
                                          standardDeviation: [0.5, 0.5, 0.5])))
  }

  /// Times the CPU build on the same input the Neural Engine just ran, and keeps the mask from
  /// whichever one produced it — they are the same graph, so the mask is the same either way.
  func measureCPU(input: Tensor<Float>) {
    if cpu == nil, !cpuMissing {
      let path = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        .appendingPathComponent(Self.cpuFile).path
      guard FileManager.default.fileExists(atPath: path) else {
        cpuMissing = true
        return
      }
      let module = Module(filePath: path)
      do {
        try module.load()
        cpu = module
      } catch {
        reelLog("%@ failed to load: %@", Self.cpuFile, String(describing: error))
        cpuMissing = true
      }
    }
    guard let cpu else { return }
    let start = CFAbsoluteTimeGetCurrent()
    _ = try? cpu.forward([input]) as [Value]
    let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000
    cpuMs = cpuMs == 0 ? ms : cpuMs * 0.7 + ms * 0.3
  }

  func release() {
    cpu = nil
    cpuMissing = false
    neuralMs = 0
    cpuMs = 0
  }

  override func render(outputs: [Value], source: CGImage, phase: Double) -> Frame? {
    guard let alpha: Tensor<Float> = outputs[0].tensor() else { return nil }
    let n = Self.side * Self.side
    var mask = [UInt8](repeating: 0, count: n * 4)
    alpha.withUnsafeBytes { buf in
      for i in 0..<n {
        mask[i * 4 + 3] = UInt8(max(0, min(1, buf[i])) * 255)
      }
    }
    guard let alphaImage = imageFromRGBA(mask, width: Self.side, height: Self.side, smooth: true)
    else { return nil }

    let size = CGSize(width: source.width, height: source.height)
    let rect = CGRect(origin: .zero, size: size)
    let renderer = UIGraphicsImageRenderer(size: size, format: comparisonFormat())
    let image = renderer.image { ctx in
      let cg = ctx.cgContext
      if let backdrop = CGGradient(
        colorsSpace: CGColorSpaceCreateDeviceRGB(),
        colors: [UIColor(red: 0.04, green: 0.44, blue: 0.34, alpha: 1).cgColor,
                 UIColor(red: 0.02, green: 0.20, blue: 0.28, alpha: 1).cgColor] as CFArray,
        locations: [0, 1]) {
        cg.drawLinearGradient(backdrop, start: .zero, end: CGPoint(x: 0, y: size.height),
                              options: [])
      }
      // The mask and the frame have to be flipped together or the cut-out lands on the wrong half.
      drawingImages(in: cg, size: size) { full in
        cg.saveGState()
        cg.clip(to: full, mask: alphaImage)
        cg.draw(source, in: full)
        cg.restoreGState()
      }
      drawComparison(in: cg, size: size)
    }
    _ = rect
    let detail = cpuMs > 0 ? String(format: "%.1fx", cpuMs / max(neuralMs, 0.001))
                           : "push \(Self.cpuFile)"
    return Frame(image: image, detail: detail)
  }

  /// Records the Neural Engine timing the engine already measured for this act.
  func noteNeural(ms: Double) {
    neuralMs = ms
  }

  private func drawComparison(in cg: CGContext, size: CGSize) {
    guard neuralMs > 0, cpuMs > 0 else { return }
    let margin = size.width * 0.07
    let width = size.width - margin * 2
    let top = size.height * 0.13
    let rowHeight = size.height * 0.052
    let gap = rowHeight * 0.75
    let slowest = max(neuralMs, cpuMs)
    let labelFont = UIFont.systemFont(ofSize: size.width / 34, weight: .heavy)
    let valueFont = UIFont.monospacedDigitSystemFont(ofSize: size.width / 26, weight: .heavy)

    func row(_ index: Int, name: String, ms: Double, color: UIColor) {
      let y = top + CGFloat(index) * (rowHeight + gap)
      // The bar is proportional to time, so the slower engine draws the longer bar. Scaling by
      // speed instead would put the impressive number on the short bar and read backwards.
      let barWidth = max(6, width * CGFloat(ms / slowest))
      cg.setFillColor(UIColor.black.withAlphaComponent(0.45).cgColor)
      cg.fill(CGRect(x: margin, y: y, width: width, height: rowHeight))
      cg.setFillColor(color.cgColor)
      cg.fill(CGRect(x: margin, y: y, width: barWidth, height: rowHeight))

      (name as NSString).draw(
        at: CGPoint(x: margin + rowHeight * 0.35, y: y + rowHeight * 0.22),
        withAttributes: [.font: labelFont, .foregroundColor: UIColor.white])
      let value = String(format: "%.0f ms", ms) as NSString
      let valueSize = value.size(withAttributes: [.font: valueFont])
      value.draw(at: CGPoint(x: margin + width - valueSize.width - rowHeight * 0.35,
                             y: y + rowHeight * 0.14),
                 withAttributes: [.font: valueFont, .foregroundColor: UIColor.white])
    }

    row(0, name: "NEURAL ENGINE", ms: neuralMs,
        color: UIColor(red: 0.16, green: 0.83, blue: 0.6, alpha: 0.92))
    row(1, name: "CPU · XNNPACK", ms: cpuMs,
        color: UIColor(red: 0.98, green: 0.44, blue: 0.35, alpha: 0.92))
  }
}

private func comparisonFormat() -> UIGraphicsImageRendererFormat {
  let format = UIGraphicsImageRendererFormat.default()
  format.opaque = true
  format.scale = 1
  return format
}
