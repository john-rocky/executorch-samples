import SwiftUI
import UIKit

/// Where the reel's picture goes.
///
/// Three layers, and nothing per frame but their `contents`. The photograph sits underneath, the
/// model's output sits over it inside a clipping layer whose width is the reveal, and a hairline
/// marks the edge. Core Animation scales the model's small output up to the screen on the GPU.
///
/// The version this replaced composed the same picture on the CPU: a full-resolution
/// `UIGraphicsImageRenderer` pass into a fresh `UIImage`, handed to a SwiftUI `Image` that uploaded
/// it as a texture again. That cost more per frame than a delegated inference did — which is a
/// strange way to lose an argument about how fast the inference is.
struct Stage: UIViewRepresentable {
  let frame: Frame?

  func makeUIView(context: Context) -> StageView { StageView() }

  func updateUIView(_ view: StageView, context: Context) {
    view.show(frame)
  }
}

final class StageView: UIView {
  private let photoLayer = CALayer()
  private let reveal = CALayer()
  private let overlayLayer = CALayer()
  private let edge = CALayer()

  override init(frame: CGRect) {
    super.init(frame: frame)
    backgroundColor = .black
    // Both layers are given the same rectangle to fill, so neither needs to work out its own
    // geometry. The model's output is square because the processor stretched the frame into a
    // square to feed it; stretching it back onto the photograph's rectangle is what undoes that.
    photoLayer.contentsGravity = .resize
    overlayLayer.contentsGravity = .resize
    reveal.masksToBounds = true
    edge.backgroundColor = UIColor.white.cgColor
    edge.isHidden = true
    layer.addSublayer(photoLayer)
    reveal.addSublayer(overlayLayer)
    layer.addSublayer(reveal)
    layer.addSublayer(edge)
  }

  required init?(coder: NSCoder) { nil }

  func show(_ frame: Frame?) {
    guard let frame else { return }
    // Layer geometry is implicitly animated, and an animation between two frames of a video is a
    // smear. Every change here is a cut.
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    defer { CATransaction.commit() }

    photoLayer.contents = frame.photo
    let fill = fillRect(for: CGSize(width: frame.photo.width, height: frame.photo.height))
    photoLayer.frame = fill
    if let overlay = frame.overlay {
      overlayLayer.contents = overlay
      let width = bounds.width * max(0, min(1, frame.reveal))
      reveal.frame = CGRect(x: 0, y: 0, width: width, height: bounds.height)
      // The same rectangle as the photograph, and in the clip's coordinates that is the same
      // origin — so the depth stays registered to the frame under it as the reveal moves.
      overlayLayer.frame = fill
      reveal.isHidden = false
      edge.isHidden = width < 1 || width > bounds.width - 1
      edge.frame = CGRect(x: width - 1.5, y: 0, width: 3, height: bounds.height)
    } else {
      reveal.isHidden = true
      edge.isHidden = true
    }
  }

  /// The largest rectangle of `size`'s shape that covers `bounds`, centred. Letterboxing a demo
  /// looks like a mistake, so the picture is allowed to overflow instead.
  private func fillRect(for size: CGSize) -> CGRect {
    guard size.width > 0, size.height > 0, bounds.width > 0 else { return bounds }
    let scale = max(bounds.width / size.width, bounds.height / size.height)
    let filled = CGSize(width: size.width * scale, height: size.height * scale)
    return CGRect(x: (bounds.width - filled.width) / 2, y: (bounds.height - filled.height) / 2,
                  width: filled.width, height: filled.height)
  }
}
