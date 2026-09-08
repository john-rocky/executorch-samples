package io.github.johnrocky.etvision

import kotlin.math.exp

/**
 * One detected object.
 *
 * @property box Bounds in source-image pixels, not model pixels.
 * @property score Confidence in `[0, 1]`.
 * @property classIndex Index into the model's label set.
 */
data class Detection(val box: Box, val score: Float, val classIndex: Int)

fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

/**
 * Greedy non-maximum suppression.
 *
 * Runs per class by default: two overlapping boxes with different labels are both kept, which is
 * what you want for a person holding a bottle. Pass `classAgnostic = true` to suppress across
 * labels instead.
 *
 * @param detections Candidates in any order.
 * @param iouThreshold Overlap above which the lower-scoring box is dropped.
 * @param maxDetections Cap on the returned list, applied after suppression.
 * @param classAgnostic Suppress across labels rather than within each label.
 * @return Survivors, highest score first.
 */
fun nonMaxSuppression(
    detections: List<Detection>,
    iouThreshold: Float = 0.45f,
    maxDetections: Int = 100,
    classAgnostic: Boolean = false,
): List<Detection> {
  require(iouThreshold in 0f..1f) { "iouThreshold must be in [0, 1]" }
  require(maxDetections > 0) { "maxDetections must be positive" }

  val sorted = detections.sortedByDescending { it.score }
  val kept = ArrayList<Detection>(minOf(maxDetections, sorted.size))
  val suppressed = BooleanArray(sorted.size)

  for (i in sorted.indices) {
    if (suppressed[i]) continue
    kept.add(sorted[i])
    if (kept.size >= maxDetections) break
    for (j in i + 1 until sorted.size) {
      if (suppressed[j]) continue
      if (!classAgnostic && sorted[j].classIndex != sorted[i].classIndex) continue
      if (intersectionOverUnion(sorted[i].box, sorted[j].box) > iouThreshold) {
        suppressed[j] = true
      }
    }
  }
  return kept
}

/**
 * Decodes the DETR-style head shared by RT-DETRv2 and D-FINE: per-query class logits plus boxes
 * in normalized centre form.
 *
 * Scores are `sigmoid` per class, not `softmax` over classes — these heads treat labels as
 * independent, so one query can carry two plausible labels and there is no background class to
 * discard. Candidates are taken as the top `maxDetections` over every (query, class) pair, which
 * is what the reference postprocessor does; taking `argmax` per query instead silently drops the
 * second label.
 *
 * @property numQueries Queries the model emits (300 for both shipped models).
 * @property numClasses Label count (80 for COCO).
 * @property scoreThreshold Minimum score to keep.
 * @property maxDetections Cap on returned detections.
 * @property iouThreshold Overlap for the optional NMS pass.
 * @property applyNms These heads are trained to be duplicate-free, so this defaults off. Turn it
 *   on if you lower [scoreThreshold] far enough to surface near-duplicates.
 */
class DetrDecoder(
    val numQueries: Int = 300,
    val numClasses: Int = 80,
    val scoreThreshold: Float = 0.5f,
    val maxDetections: Int = 100,
    val iouThreshold: Float = 0.45f,
    val applyNms: Boolean = false,
) {
  init {
    require(numQueries > 0) { "numQueries must be positive" }
    require(numClasses > 0) { "numClasses must be positive" }
    require(scoreThreshold in 0f..1f) { "scoreThreshold must be in [0, 1]" }
    require(maxDetections > 0) { "maxDetections must be positive" }
  }

  /**
   * @param logits Raw class logits, `[1, numQueries, numClasses]` flattened row-major.
   * @param boxes Normalized `cxcywh` in `[0, 1]`, `[1, numQueries, 4]` flattened row-major.
   * @param mapper Geometry of the preprocessing step, used to return source-pixel boxes.
   */
  fun decode(logits: FloatArray, boxes: FloatArray, mapper: CoordinateMapper): List<Detection> {
    require(logits.size >= numQueries * numClasses) {
      "logits holds ${logits.size} floats, need ${numQueries * numClasses}"
    }
    require(boxes.size >= numQueries * 4) {
      "boxes holds ${boxes.size} floats, need ${numQueries * 4}"
    }

    val candidates = ArrayList<Detection>()
    for (q in 0 until numQueries) {
      val logitBase = q * numClasses
      val boxBase = q * 4
      var decoded: Box? = null
      for (c in 0 until numClasses) {
        val score = sigmoid(logits[logitBase + c])
        if (score < scoreThreshold) continue
        // Decode lazily: most queries clear no class at all.
        val box =
            decoded
                ?: Box.fromCenter(
                        boxes[boxBase],
                        boxes[boxBase + 1],
                        boxes[boxBase + 2],
                        boxes[boxBase + 3],
                    )
                    .let { mapper.toSourceNormalized(it) }
                    .also { decoded = it }
        candidates.add(Detection(box, score, c))
      }
    }

    val ranked = candidates.sortedByDescending { it.score }
    return if (applyNms) {
      nonMaxSuppression(ranked, iouThreshold, maxDetections)
    } else {
      ranked.take(maxDetections)
    }
  }
}
