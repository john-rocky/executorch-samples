package io.github.johnrocky.etvision.android

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import io.github.johnrocky.etvision.Detection
import io.github.johnrocky.etvision.FloatMap

/**
 * Draws detection boxes and labels onto a copy of [source].
 *
 * Boxes are expected in source-image pixels — which is what the decoders return once they are
 * given a `CoordinateMapper`. Drawing model-space boxes on a frame-sized bitmap is the mistake
 * this signature is shaped to prevent.
 *
 * Stroke and text scale with the image so a 4K frame doesn't get hairline boxes.
 *
 * @param source The frame the detections were made on.
 * @param detections Boxes in source pixels.
 * @param labels Label names indexed by `classIndex`; indices past the end fall back to a number.
 * @param minScore Detections below this are skipped.
 */
fun drawDetections(
    source: Bitmap,
    detections: List<Detection>,
    labels: List<String> = emptyList(),
    minScore: Float = 0f,
): Bitmap {
  val out = source.copy(Bitmap.Config.ARGB_8888, true)
  val canvas = Canvas(out)
  val scale = maxOf(source.width, source.height) / 640f
  val stroke = (3f * scale).coerceAtLeast(2f)
  val textSize = (16f * scale).coerceAtLeast(14f)

  val boxPaint =
      Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = stroke
      }
  val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
  val textPaint =
      Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        this.textSize = textSize
        isFakeBoldText = true
      }
  val bounds = Rect()

  for (detection in detections) {
    if (detection.score < minScore) continue
    val color = PALETTE[detection.classIndex % PALETTE.size]
    boxPaint.color = color
    fillPaint.color = color
    val box = detection.box
    canvas.drawRect(box.x1, box.y1, box.x2, box.y2, boxPaint)

    val name = labels.getOrNull(detection.classIndex) ?: detection.classIndex.toString()
    val caption = "%s %.0f%%".format(name, detection.score * 100f)
    textPaint.getTextBounds(caption, 0, caption.length, bounds)
    val padding = stroke
    val labelHeight = bounds.height() + padding * 2
    // Put the label inside the box when there is no room above it.
    val labelTop = if (box.y1 - labelHeight >= 0) box.y1 - labelHeight else box.y1
    canvas.drawRect(
        box.x1,
        labelTop,
        box.x1 + bounds.width() + padding * 2,
        labelTop + labelHeight,
        fillPaint,
    )
    canvas.drawText(caption, box.x1 + padding, labelTop + labelHeight - padding, textPaint)
  }
  return out
}

/**
 * Blends a colourized label map over the frame.
 *
 * @param source The frame.
 * @param rgba Colourized labels at the frame's size, as packed RGBA.
 * @param alpha Overlay strength in `[0, 1]`.
 */
fun overlayLabels(source: Bitmap, rgba: ByteArray, alpha: Float = 0.5f): Bitmap {
  require(rgba.size >= source.width * source.height * 4) {
    "rgba is smaller than the bitmap it overlays"
  }
  require(alpha in 0f..1f) { "alpha must be in [0, 1]" }
  val out = source.copy(Bitmap.Config.ARGB_8888, true)
  val pixels = IntArray(source.width * source.height)
  out.getPixels(pixels, 0, source.width, 0, 0, source.width, source.height)
  for (i in pixels.indices) {
    val base = pixels[i]
    val r = blend((base shr 16) and 0xFF, rgba[i * 4].toInt() and 0xFF, alpha)
    val g = blend((base shr 8) and 0xFF, rgba[i * 4 + 1].toInt() and 0xFF, alpha)
    val b = blend(base and 0xFF, rgba[i * 4 + 2].toInt() and 0xFF, alpha)
    pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
  }
  return Bitmap.createBitmap(pixels, source.width, source.height, Bitmap.Config.ARGB_8888)
}

/** Renders a `[0, 1]` map as a translucent tint over the frame, for masks and heatmaps. */
fun tintWithMask(source: Bitmap, mask: FloatMap, color: Int = Color.CYAN): Bitmap {
  require(source.width == mask.width && source.height == mask.height) {
    "mask is ${mask.width}x${mask.height}, bitmap is ${source.width}x${source.height}"
  }
  val out = source.copy(Bitmap.Config.ARGB_8888, true)
  val pixels = IntArray(source.width * source.height)
  out.getPixels(pixels, 0, source.width, 0, 0, source.width, source.height)
  val tr = (color shr 16) and 0xFF
  val tg = (color shr 8) and 0xFF
  val tb = color and 0xFF
  for (i in pixels.indices) {
    val strength = mask.values[i].coerceIn(0f, 1f) * 0.6f
    val base = pixels[i]
    val r = blend((base shr 16) and 0xFF, tr, strength)
    val g = blend((base shr 8) and 0xFF, tg, strength)
    val b = blend(base and 0xFF, tb, strength)
    pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
  }
  return Bitmap.createBitmap(pixels, source.width, source.height, Bitmap.Config.ARGB_8888)
}

private fun blend(base: Int, over: Int, alpha: Float): Int =
    (base * (1f - alpha) + over * alpha).toInt().coerceIn(0, 255)

/** Distinct colours for adjacent class indices, so neighbouring labels stay tellable apart. */
private val PALETTE =
    intArrayOf(
        Color.rgb(239, 71, 111),
        Color.rgb(255, 209, 102),
        Color.rgb(6, 214, 160),
        Color.rgb(17, 138, 178),
        Color.rgb(190, 122, 246),
        Color.rgb(255, 140, 66),
        Color.rgb(72, 219, 251),
        Color.rgb(29, 209, 161),
    )
