package io.github.johnrocky.etvision

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Where fitted content sits inside the padded canvas. Mirrors the preprocessor's anchor. */
enum class Anchor {
  CENTER,
  TOP_LEFT,
}

/** How the source was fitted to the model input. Mirrors the preprocessor's resize mode. */
enum class ResizeMode {
  /** Scaled to the target dimensions directly, aspect ratio not preserved. */
  STRETCH,
  /** Scaled to fit inside the target, then padded. */
  LETTERBOX,
}

data class Box(val x1: Float, val y1: Float, val x2: Float, val y2: Float) {
  val width: Float
    get() = x2 - x1

  val height: Float
    get() = y2 - y1

  val area: Float
    get() = max(0f, width) * max(0f, height)

  fun clampTo(width: Float, height: Float): Box =
      Box(
          x1.coerceIn(0f, width),
          y1.coerceIn(0f, height),
          x2.coerceIn(0f, width),
          y2.coerceIn(0f, height),
      )

  /** Builds a box from a center point and size, the form most detection heads emit. */
  companion object {
    fun fromCenter(cx: Float, cy: Float, w: Float, h: Float): Box =
        Box(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f)
  }
}

fun intersectionOverUnion(a: Box, b: Box): Float {
  val overlap = Box(max(a.x1, b.x1), max(a.y1, b.y1), min(a.x2, b.x2), min(a.y2, b.y2)).area
  val union = a.area + b.area - overlap
  return if (union <= 0f) 0f else overlap / union
}

/**
 * Maps model-space coordinates back to source-image pixels.
 *
 * A detection model sees a resized, possibly padded copy of the frame, so its boxes are in that
 * space. Undoing the transform means subtracting the offset and dividing by the scale. Getting
 * either wrong shifts every box by a constant — invisible on square inputs, obvious on wide ones.
 *
 * The resized content size is the primary quantity here, and the padding offset is derived from
 * it, in that order. Doing it the other way round — deriving the scale from a reported padding —
 * is off by one pixel whenever `target - resized` is odd, because the preprocessor's offset is an
 * integer division. Build this with [of], which reproduces the preprocessor's own arithmetic.
 *
 * @property sourceWidth Width of the original frame, after orientation is applied.
 * @property sourceHeight Height of the original frame, after orientation is applied.
 * @property targetWidth Width the model consumes.
 * @property targetHeight Height the model consumes.
 * @property contentWidth Width of the resized content inside the model input.
 * @property contentHeight Height of the resized content inside the model input.
 * @property offsetX Left edge of the content inside the model input, in model pixels.
 * @property offsetY Top edge of the content inside the model input, in model pixels.
 */
class CoordinateMapper(
    val sourceWidth: Int,
    val sourceHeight: Int,
    val targetWidth: Int,
    val targetHeight: Int,
    val contentWidth: Int,
    val contentHeight: Int,
    val offsetX: Int,
    val offsetY: Int,
) {
  init {
    require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
    require(targetWidth > 0 && targetHeight > 0) { "Target dimensions must be positive" }
    require(contentWidth > 0 && contentHeight > 0) { "Content dimensions must be positive" }
    require(offsetX >= 0 && offsetY >= 0) { "Offsets must be non-negative" }
    require(offsetX + contentWidth <= targetWidth) { "Content overflows the target width" }
    require(offsetY + contentHeight <= targetHeight) { "Content overflows the target height" }
  }

  private val scaleX: Float = contentWidth.toFloat() / sourceWidth

  private val scaleY: Float = contentHeight.toFloat() / sourceHeight

  /** Maps a box in model pixels back to source pixels, clamped to the frame. */
  fun toSource(box: Box): Box =
      Box(
              (box.x1 - offsetX) / scaleX,
              (box.y1 - offsetY) / scaleY,
              (box.x2 - offsetX) / scaleX,
              (box.y2 - offsetY) / scaleY,
          )
          .clampTo(sourceWidth.toFloat(), sourceHeight.toFloat())

  /** Maps a box whose coordinates are normalized to [0, 1] of the model input. */
  fun toSourceNormalized(box: Box): Box =
      toSource(
          Box(
              box.x1 * targetWidth,
              box.y1 * targetHeight,
              box.x2 * targetWidth,
              box.y2 * targetHeight,
          ))

  /**
   * Maps a point in source pixels into model pixels.
   *
   * Prompt-driven models need this direction: a tap lands on the displayed frame, and the decoder
   * wants the same point in the padded square it was encoded in. Feeding it raw frame coordinates
   * puts the prompt somewhere else in the image, which looks like a bad model rather than a bad
   * transform.
   */
  fun toModelPoint(x: Float, y: Float): Pair<Float, Float> =
      Pair(x * scaleX + offsetX, y * scaleY + offsetY)

  /** Maps a point in model pixels back to source pixels. */
  fun toSourcePoint(x: Float, y: Float): Pair<Float, Float> =
      Pair(
          ((x - offsetX) / scaleX).coerceIn(0f, sourceWidth.toFloat()),
          ((y - offsetY) / scaleY).coerceIn(0f, sourceHeight.toFloat()),
      )

  /**
   * Content bounds inside the model input as `[left, top, right, bottom]`. Cropping a dense output
   * (a mask, a depth map) to this before resizing it back to the frame keeps the padded border out
   * of the result.
   */
  fun contentRegion(): IntArray =
      intArrayOf(offsetX, offsetY, offsetX + contentWidth, offsetY + contentHeight)

  companion object {
    /**
     * Builds the mapper for a given preprocessor geometry, reproducing the arithmetic the
     * preprocessor uses: scale to fit, round to whole pixels, then centre what is left over.
     *
     * @param sourceWidth Width of the original frame, after orientation.
     * @param sourceHeight Height of the original frame, after orientation.
     * @param targetWidth Width the model consumes.
     * @param targetHeight Height the model consumes.
     * @param mode How the source was fitted.
     * @param anchor Where fitted content sits; ignored for [ResizeMode.STRETCH].
     */
    fun of(
        sourceWidth: Int,
        sourceHeight: Int,
        targetWidth: Int,
        targetHeight: Int,
        mode: ResizeMode = ResizeMode.STRETCH,
        anchor: Anchor = Anchor.CENTER,
    ): CoordinateMapper {
      require(sourceWidth > 0 && sourceHeight > 0) { "Source dimensions must be positive" }
      require(targetWidth > 0 && targetHeight > 0) { "Target dimensions must be positive" }
      if (mode == ResizeMode.STRETCH) {
        return CoordinateMapper(
            sourceWidth,
            sourceHeight,
            targetWidth,
            targetHeight,
            targetWidth,
            targetHeight,
            0,
            0,
        )
      }
      val scale = min(targetWidth.toFloat() / sourceWidth, targetHeight.toFloat() / sourceHeight)
      val contentWidth = max(1, (sourceWidth * scale).roundToInt())
      val contentHeight = max(1, (sourceHeight * scale).roundToInt())
      val offsetX = if (anchor == Anchor.TOP_LEFT) 0 else (targetWidth - contentWidth) / 2
      val offsetY = if (anchor == Anchor.TOP_LEFT) 0 else (targetHeight - contentHeight) / 2
      return CoordinateMapper(
          sourceWidth,
          sourceHeight,
          targetWidth,
          targetHeight,
          contentWidth,
          contentHeight,
          offsetX,
          offsetY,
      )
    }
  }
}
