package io.github.johnrocky.etvision

/**
 * Decodes a single-channel segmentation head into a frame-sized probability map.
 *
 * Covers the shipped matting and salient-object models — U²-Net, DIS, ORMBG, MODNet, TwinLiteNet.
 * They emit one logit or probability per pixel, and differ only in whether the sigmoid is already
 * baked into the graph. Applying it twice is the usual way these come out washed out, so
 * [applySigmoid] is explicit rather than guessed.
 *
 * @property applySigmoid Whether the head emits logits. Set false for a model that already
 *   outputs probabilities.
 */
class SegmentationDecoder(val applySigmoid: Boolean = true) {

  /**
   * @param output Raw output, `[1, 1, H, W]` flattened.
   * @param modelWidth Width of the model output.
   * @param modelHeight Height of the model output.
   * @param mapper Preprocessing geometry, used to drop padding and return frame-sized output.
   * @return Probabilities in `[0, 1]` at frame size.
   */
  fun decode(
      output: FloatArray,
      modelWidth: Int,
      modelHeight: Int,
      mapper: CoordinateMapper,
  ): FloatMap {
    val plane = modelWidth * modelHeight
    require(output.size >= plane) { "output holds ${output.size} floats, need $plane" }
    val probabilities =
        if (applySigmoid) {
          FloatArray(plane) { sigmoid(output[it]) }
        } else {
          output.copyOf(plane)
        }
    return scaleRegion(FloatMap(modelWidth, modelHeight, probabilities), modelWidth, modelHeight, mapper)
  }

  /** Thresholds a probability map into a hard 0/255 alpha channel. */
  fun toAlpha(map: FloatMap, threshold: Float = 0.5f): ByteArray {
    require(threshold in 0f..1f) { "threshold must be in [0, 1]" }
    return ByteArray(map.width * map.height) {
      if (map.values[it] >= threshold) 255.toByte() else 0
    }
  }
}

/**
 * Decodes a multi-class segmentation head — PIDNet on Cityscapes among the shipped models.
 *
 * The winning class per pixel comes from an argmax over the channel axis. The head is a `[1, C, H,
 * W]` tensor, so consecutive pixels of one class are contiguous and consecutive channels are a
 * plane apart; walking it the other way round is the common transcription error and produces a
 * plausible-looking but wrong mask.
 *
 * @property numClasses Channels the head emits.
 */
class MultiClassSegmentationDecoder(val numClasses: Int) {
  init {
    require(numClasses > 1) { "numClasses must be greater than 1" }
  }

  /**
   * @param output Raw logits, `[1, numClasses, H, W]` flattened.
   * @param modelWidth Width of the model output.
   * @param modelHeight Height of the model output.
   * @return Per-pixel class indices at model-output resolution.
   */
  fun argmax(output: FloatArray, modelWidth: Int, modelHeight: Int): IntArray {
    val plane = modelWidth * modelHeight
    require(output.size >= numClasses * plane) {
      "output holds ${output.size} floats, need ${numClasses * plane}"
    }
    val labels = IntArray(plane)
    for (i in 0 until plane) {
      var best = 0
      var bestValue = output[i]
      for (c in 1 until numClasses) {
        val v = output[c * plane + i]
        if (v > bestValue) {
          bestValue = v
          best = c
        }
      }
      labels[i] = best
    }
    return labels
  }

  /**
   * Nearest-neighbour resize of a label map. Labels are categories, so they cannot be
   * interpolated — averaging class 3 and class 7 into 5 invents a class that was never predicted.
   */
  fun resizeLabels(
      labels: IntArray,
      width: Int,
      height: Int,
      targetWidth: Int,
      targetHeight: Int,
  ): IntArray {
    require(labels.size >= width * height) { "labels is smaller than its dimensions" }
    require(targetWidth > 0 && targetHeight > 0) { "Target dimensions must be positive" }
    val out = IntArray(targetWidth * targetHeight)
    val scaleX = width.toFloat() / targetWidth
    val scaleY = height.toFloat() / targetHeight
    for (y in 0 until targetHeight) {
      val srcY = (((y + 0.5f) * scaleY).toInt()).coerceIn(0, height - 1)
      for (x in 0 until targetWidth) {
        val srcX = (((x + 0.5f) * scaleX).toInt()).coerceIn(0, width - 1)
        out[y * targetWidth + x] = labels[srcY * width + srcX]
      }
    }
    return out
  }

  /** Paints a label map with a palette of packed `0xRRGGBB` colours, into RGBA bytes. */
  fun colorize(labels: IntArray, palette: IntArray): ByteArray {
    require(palette.size >= numClasses) {
      "palette holds ${palette.size} colours, need $numClasses"
    }
    val rgba = ByteArray(labels.size * 4)
    for (i in labels.indices) {
      val color = palette[labels[i]]
      rgba[i * 4] = ((color shr 16) and 0xFF).toByte()
      rgba[i * 4 + 1] = ((color shr 8) and 0xFF).toByte()
      rgba[i * 4 + 2] = (color and 0xFF).toByte()
      rgba[i * 4 + 3] = 255.toByte()
    }
    return rgba
  }
}
