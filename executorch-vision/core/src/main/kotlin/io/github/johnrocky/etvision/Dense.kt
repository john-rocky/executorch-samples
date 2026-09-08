package io.github.johnrocky.etvision

import kotlin.math.max
import kotlin.math.min

/**
 * A single-channel float map with its own dimensions — a mask, a depth map, a heatmap.
 *
 * Values carry no fixed range: [SegmentationDecoder] returns probabilities, [DepthDecoder] returns
 * `[0, 1]` after normalization, and a raw model output can be anything.
 */
class FloatMap(val width: Int, val height: Int, val values: FloatArray) {
  init {
    require(width > 0 && height > 0) { "Dimensions must be positive" }
    require(values.size >= width * height) {
      "values holds ${values.size} floats, need ${width * height}"
    }
  }

  operator fun get(x: Int, y: Int): Float = values[y * width + x]

  /** Crops to `[left, top, right, bottom]`, the form [CoordinateMapper.contentRegion] returns. */
  fun crop(region: IntArray): FloatMap {
    require(region.size == 4) { "region must be [left, top, right, bottom]" }
    val left = region[0]
    val top = region[1]
    val right = region[2]
    val bottom = region[3]
    require(left in 0 until right && right <= width) { "region exceeds the map width" }
    require(top in 0 until bottom && bottom <= height) { "region exceeds the map height" }
    val outWidth = right - left
    val outHeight = bottom - top
    val out = FloatArray(outWidth * outHeight)
    for (y in 0 until outHeight) {
      System.arraycopy(values, (top + y) * width + left, out, y * outWidth, outWidth)
    }
    return FloatMap(outWidth, outHeight, out)
  }

  /**
   * Bilinear resize. Used to bring a mask back to frame size after cropping away the letterbox
   * padding; cropping first and resizing second is what keeps the padded border out of the result.
   */
  fun resize(targetWidth: Int, targetHeight: Int): FloatMap {
    require(targetWidth > 0 && targetHeight > 0) { "Target dimensions must be positive" }
    if (targetWidth == width && targetHeight == height) {
      return FloatMap(width, height, values.copyOf())
    }
    val out = FloatArray(targetWidth * targetHeight)
    // Half-pixel centres, so the sampled grid matches what image libraries produce.
    val scaleX = width.toFloat() / targetWidth
    val scaleY = height.toFloat() / targetHeight
    for (y in 0 until targetHeight) {
      val srcY = ((y + 0.5f) * scaleY - 0.5f).coerceIn(0f, (height - 1).toFloat())
      val y0 = srcY.toInt()
      val y1 = min(y0 + 1, height - 1)
      val wy = srcY - y0
      for (x in 0 until targetWidth) {
        val srcX = ((x + 0.5f) * scaleX - 0.5f).coerceIn(0f, (width - 1).toFloat())
        val x0 = srcX.toInt()
        val x1 = min(x0 + 1, width - 1)
        val wx = srcX - x0
        val top = values[y0 * width + x0] * (1 - wx) + values[y0 * width + x1] * wx
        val bottom = values[y1 * width + x0] * (1 - wx) + values[y1 * width + x1] * wx
        out[y * targetWidth + x] = top * (1 - wy) + bottom * wy
      }
    }
    return FloatMap(targetWidth, targetHeight, out)
  }

  /** Rescales values to `[0, 1]` by their own min and max. Flat maps come back all zero. */
  fun normalized(): FloatMap {
    var lo = Float.MAX_VALUE
    var hi = -Float.MAX_VALUE
    for (v in 0 until width * height) {
      lo = min(lo, values[v])
      hi = max(hi, values[v])
    }
    val span = hi - lo
    val out = FloatArray(width * height)
    if (span > 0f) {
      for (v in out.indices) out[v] = (values[v] - lo) / span
    }
    return FloatMap(width, height, out)
  }

  /** Packs to 8-bit grayscale, clamping to `[0, 1]` first. */
  fun toGrayscaleBytes(): ByteArray {
    val out = ByteArray(width * height)
    for (i in out.indices) {
      out[i] = (values[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
    }
    return out
  }
}

/**
 * Turns a depth model's raw output into a `[0, 1]` map at frame size.
 *
 * Depth Anything V2 emits relative inverse depth: larger means nearer, and the scale is arbitrary
 * per frame. Normalizing per frame is therefore correct for display, and wrong for anything that
 * compares frames — a static scene will shimmer as the min and max wander. Pass a fixed range when
 * you need stability across a video.
 *
 * @property fixedRange Optional `(min, max)` to normalize against instead of the frame's own.
 */
class DepthDecoder(val fixedRange: Pair<Float, Float>? = null) {
  init {
    if (fixedRange != null) {
      require(fixedRange.second > fixedRange.first) { "fixedRange must be increasing" }
    }
  }

  /**
   * @param output Raw model output, `[1, H, W]` or `[1, 1, H, W]` flattened.
   * @param modelWidth Width of the model output.
   * @param modelHeight Height of the model output.
   * @param mapper Preprocessing geometry, used to drop padding and return frame-sized output.
   */
  fun decode(
      output: FloatArray,
      modelWidth: Int,
      modelHeight: Int,
      mapper: CoordinateMapper,
  ): FloatMap {
    val raw = FloatMap(modelWidth, modelHeight, output)
    val scaled = scaleRegion(raw, modelWidth, modelHeight, mapper)
    return if (fixedRange == null) {
      scaled.normalized()
    } else {
      val (lo, hi) = fixedRange
      val span = hi - lo
      FloatMap(
          scaled.width,
          scaled.height,
          FloatArray(scaled.width * scaled.height) {
            ((scaled.values[it] - lo) / span).coerceIn(0f, 1f)
          },
      )
    }
  }
}

/**
 * Crops a dense model output to the letterbox content and resizes it to frame size.
 *
 * The model output is often smaller than the model input (a decoder head at 1/4 resolution, say),
 * so the content region has to be scaled into output coordinates before cropping.
 */
internal fun scaleRegion(
    map: FloatMap,
    modelWidth: Int,
    modelHeight: Int,
    mapper: CoordinateMapper,
): FloatMap {
  val region = mapper.contentRegion()
  val sx = map.width.toFloat() / mapper.targetWidth
  val sy = map.height.toFloat() / mapper.targetHeight
  val left = (region[0] * sx).toInt().coerceIn(0, map.width - 1)
  val top = (region[1] * sy).toInt().coerceIn(0, map.height - 1)
  val right = (region[2] * sx + 0.5f).toInt().coerceIn(left + 1, map.width)
  val bottom = (region[3] * sy + 0.5f).toInt().coerceIn(top + 1, map.height)
  val cropped =
      if (left == 0 && top == 0 && right == map.width && bottom == map.height) {
        map
      } else {
        map.crop(intArrayOf(left, top, right, bottom))
      }
  return cropped.resize(mapper.sourceWidth, mapper.sourceHeight)
}

/**
 * Turns a super-resolution model's `[1, 3, H, W]` output into packed RGBA bytes.
 *
 * Output is in `[0, 1]`, and values outside it are clipping, not signal — clamping rather than
 * rescaling is what keeps a bright highlight from dimming the whole frame.
 */
object ImageDecoder {
  fun toRgba(output: FloatArray, width: Int, height: Int): ByteArray {
    val plane = width * height
    require(output.size >= 3 * plane) {
      "output holds ${output.size} floats, need ${3 * plane}"
    }
    val rgba = ByteArray(plane * 4)
    for (i in 0 until plane) {
      rgba[i * 4] = channelByte(output[i])
      rgba[i * 4 + 1] = channelByte(output[plane + i])
      rgba[i * 4 + 2] = channelByte(output[2 * plane + i])
      rgba[i * 4 + 3] = 255.toByte()
    }
    return rgba
  }

  private fun channelByte(v: Float): Byte =
      (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
}
