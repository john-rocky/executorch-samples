package io.github.johnrocky.etvision

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Default boxes for an SSD head, in torchvision's `DefaultBoxGenerator` layout.
 *
 * SSD exports usually stop at the raw heads, leaving the anchors to the app — and the anchors are
 * not derivable from the output shapes. Getting them wrong shifts and rescales every box, which
 * looks like a badly trained model rather than a missing constant.
 *
 * Defaults match `ssdlite320_mobilenet_v3_large`. The generated boxes are `cxcywh` normalized to
 * the input, in the order the heads emit: for each feature level, row-major over the grid, and
 * within a cell the width-height pairs in [wideHeightPairs] order.
 *
 * @property scales One per feature level plus a trailing entry; level `k` uses `scales[k]` and
 *   `sqrt(scales[k] * scales[k + 1])`.
 * @property aspectRatios Extra aspect ratios per level, each contributing two boxes.
 * @property clip Whether width and height are clamped to `[0, 1]` before use.
 */
class DefaultBoxGenerator(
    val scales: FloatArray = floatArrayOf(0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.95f, 1.0f),
    val aspectRatios: Array<IntArray> =
        Array(6) { intArrayOf(2, 3) },
    val clip: Boolean = true,
) {
  init {
    require(scales.size == aspectRatios.size + 1) {
      "scales must have one more entry than aspectRatios"
    }
  }

  /** Width-height pairs for one feature level, in the reference's order. */
  fun widthHeightPairs(level: Int): List<Pair<Float, Float>> {
    val sk = scales[level]
    val skPrime = sqrt(scales[level] * scales[level + 1])
    val pairs = ArrayList<Pair<Float, Float>>()
    pairs.add(sk to sk)
    pairs.add(skPrime to skPrime)
    for (ar in aspectRatios[level]) {
      val root = sqrt(ar.toFloat())
      pairs.add((sk * root) to (sk / root))
      pairs.add((sk / root) to (sk * root))
    }
    return pairs
  }

  /**
   * Boxes for every cell of every level, as `cxcywh` normalized to the input.
   *
   * @param grids Feature map sizes as `(rows, cols)`, in head order.
   */
  fun generate(grids: List<Pair<Int, Int>>): FloatArray {
    require(grids.size == aspectRatios.size) { "one grid per feature level" }
    var total = 0
    for (level in grids.indices) total += grids[level].first * grids[level].second *
        widthHeightPairs(level).size
    val out = FloatArray(total * 4)
    var at = 0
    for (level in grids.indices) {
      val (rows, cols) = grids[level]
      val pairs = widthHeightPairs(level)
      for (y in 0 until rows) {
        // Cell centres sit at the half-pixel, which is why an off-by-half here survives testing on
        // large objects and fails on small ones.
        val cy = (y + 0.5f) / rows
        for (x in 0 until cols) {
          val cx = (x + 0.5f) / cols
          for ((w, h) in pairs) {
            out[at++] = cx
            out[at++] = cy
            out[at++] = if (clip) w.coerceIn(0f, 1f) else w
            out[at++] = if (clip) h.coerceIn(0f, 1f) else h
          }
        }
      }
    }
    return out
  }
}

/**
 * Decodes torchvision's SSD heads: per-level class logits and box regressions, both `[1, A*C, H,
 * W]`, against the default boxes.
 *
 * The export ships the heads raw, so everything here — anchor decode, the background class,
 * suppression — is the app's job. Two details decide whether the boxes land: the regression is in
 * the box coder's units, not pixels, and class 0 is background rather than the first label.
 *
 * @property numClasses Classes including background (91 for torchvision's COCO head).
 * @property scoreThreshold Minimum softmax score to keep.
 * @property iouThreshold Overlap for suppression.
 * @property maxDetections Cap on returned detections.
 * @property boxCoderWeights torchvision's `(dx, dy, dw, dh)` weights; the regression is divided by
 *   these before use.
 */
class SsdDecoder(
    val numClasses: Int = 91,
    val scoreThreshold: Float = 0.35f,
    val iouThreshold: Float = 0.55f,
    val maxDetections: Int = 100,
    val boxCoderWeights: FloatArray = floatArrayOf(10f, 10f, 5f, 5f),
    private val generator: DefaultBoxGenerator = DefaultBoxGenerator(),
) {
  init {
    require(numClasses > 1) { "numClasses includes background, so it must exceed 1" }
    require(boxCoderWeights.size == 4) { "boxCoderWeights must have four entries" }
  }

  /**
   * @param classHeads Per level, `[1, A*numClasses, H, W]` flattened.
   * @param boxHeads Per level, `[1, A*4, H, W]` flattened.
   * @param grids Feature map sizes as `(rows, cols)`, in the same order.
   * @param mapper Preprocessing geometry, used to return source-pixel boxes.
   */
  fun decode(
      classHeads: List<FloatArray>,
      boxHeads: List<FloatArray>,
      grids: List<Pair<Int, Int>>,
      mapper: CoordinateMapper,
  ): List<Detection> {
    require(classHeads.size == boxHeads.size && classHeads.size == grids.size) {
      "one class head, one box head and one grid per level"
    }
    val anchors = generator.generate(grids)
    val candidates = ArrayList<Detection>()
    var anchorAt = 0

    for (level in grids.indices) {
      val (rows, cols) = grids[level]
      val cells = rows * cols
      val perCell = generator.widthHeightPairs(level).size
      val cls = classHeads[level]
      val box = boxHeads[level]
      require(cls.size >= perCell * numClasses * cells) { "class head $level is too small" }
      require(box.size >= perCell * 4 * cells) { "box head $level is too small" }

      val logits = FloatArray(numClasses)
      for (cell in 0 until cells) {
        for (a in 0 until perCell) {
          // Heads are [1, A*C, H, W]: the anchor and channel index share the channel axis, and the
          // spatial index is the fastest-moving one.
          for (c in 0 until numClasses) {
            logits[c] = cls[(a * numClasses + c) * cells + cell]
          }
          val probabilities = softmax(logits)
          // Class 0 is background and never a detection.
          var best = 1
          for (c in 2 until numClasses) if (probabilities[c] > probabilities[best]) best = c
          if (probabilities[best] < scoreThreshold) {
            anchorAt += 4
            continue
          }

          val base = anchorAt
          anchorAt += 4
          val dx = box[(a * 4) * cells + cell] / boxCoderWeights[0]
          val dy = box[(a * 4 + 1) * cells + cell] / boxCoderWeights[1]
          val dw = box[(a * 4 + 2) * cells + cell] / boxCoderWeights[2]
          val dh = box[(a * 4 + 3) * cells + cell] / boxCoderWeights[3]

          val acx = anchors[base]
          val acy = anchors[base + 1]
          val aw = anchors[base + 2]
          val ah = anchors[base + 3]
          val cx = dx * aw + acx
          val cy = dy * ah + acy
          val w = exp(dw) * aw
          val h = exp(dh) * ah
          candidates.add(
              Detection(
                  mapper.toSourceNormalized(Box.fromCenter(cx, cy, w, h)),
                  probabilities[best],
                  // Report the label without the background offset, so index 0 is the first class.
                  best - 1,
              ))
        }
      }
    }
    return nonMaxSuppression(candidates, iouThreshold, maxDetections)
  }
}
