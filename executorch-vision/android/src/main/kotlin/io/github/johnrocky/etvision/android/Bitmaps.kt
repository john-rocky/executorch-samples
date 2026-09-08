package io.github.johnrocky.etvision.android

import android.graphics.Bitmap
import io.github.johnrocky.etvision.Anchor
import io.github.johnrocky.etvision.CoordinateMapper
import io.github.johnrocky.etvision.FloatMap
import io.github.johnrocky.etvision.ResizeMode
import java.nio.ByteBuffer

/**
 * Wraps packed RGBA bytes as an ARGB_8888 bitmap.
 *
 * Android names the format ARGB_8888 but stores it as RGBA in memory, which is the same order the
 * decoders emit — so this is a copy, not a swizzle.
 */
fun rgbaToBitmap(rgba: ByteArray, width: Int, height: Int): Bitmap {
  require(rgba.size >= width * height * 4) {
    "rgba holds ${rgba.size} bytes, need ${width * height * 4}"
  }
  val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
  bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(rgba))
  return bitmap
}

/** Renders a `[0, 1]` map as opaque grayscale. */
fun FloatMap.toGrayscaleBitmap(): Bitmap {
  val gray = toGrayscaleBytes()
  val rgba = ByteArray(width * height * 4)
  for (i in gray.indices) {
    rgba[i * 4] = gray[i]
    rgba[i * 4 + 1] = gray[i]
    rgba[i * 4 + 2] = gray[i]
    rgba[i * 4 + 3] = 255.toByte()
  }
  return rgbaToBitmap(rgba, width, height)
}

/**
 * Renders a `[0, 1]` map as a turbo-style colour ramp, the usual way depth is shown.
 *
 * The ramp is perceptually ordered rather than a raw hue sweep, so a viewer reads near and far
 * correctly instead of seeing rainbow banding where the data is smooth.
 */
fun FloatMap.toColorMappedBitmap(): Bitmap {
  val rgba = ByteArray(width * height * 4)
  for (i in 0 until width * height) {
    val t = values[i].coerceIn(0f, 1f)
    rgba[i * 4] = rampChannel(t, 0)
    rgba[i * 4 + 1] = rampChannel(t, 1)
    rgba[i * 4 + 2] = rampChannel(t, 2)
    rgba[i * 4 + 3] = 255.toByte()
  }
  return rgbaToBitmap(rgba, width, height)
}

/**
 * Applies a `[0, 1]` map as the alpha channel of [source], cutting the subject out of its
 * background. The map must already be at the bitmap's size — decode it through a
 * [CoordinateMapper] first and it will be.
 */
fun applyAlpha(source: Bitmap, mask: FloatMap): Bitmap {
  require(source.width == mask.width && source.height == mask.height) {
    "mask is ${mask.width}x${mask.height}, bitmap is ${source.width}x${source.height}"
  }
  val pixels = IntArray(source.width * source.height)
  source.getPixels(pixels, 0, source.width, 0, 0, source.width, source.height)
  for (i in pixels.indices) {
    val alpha = (mask.values[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt()
    pixels[i] = (pixels[i] and 0x00FFFFFF) or (alpha shl 24)
  }
  return Bitmap.createBitmap(pixels, source.width, source.height, Bitmap.Config.ARGB_8888)
}

/**
 * Builds the mapper for a preprocessor configured with the given target size and resize mode.
 *
 * Pass the same numbers the preprocessor was built with. On a build that includes the ExecuTorch
 * `ImageProcessor`, those are `config.targetWidth`, `config.targetHeight`, `config.resizeMode` and
 * `config.letterboxAnchor` — keeping preprocessing and postprocessing geometry from drifting
 * apart, which is the failure this whole class exists to prevent.
 *
 * @param sourceWidth Frame width after orientation is applied.
 * @param sourceHeight Frame height after orientation is applied.
 */
fun mapperFor(
    sourceWidth: Int,
    sourceHeight: Int,
    targetWidth: Int,
    targetHeight: Int,
    letterboxed: Boolean,
    topLeftAnchor: Boolean = false,
): CoordinateMapper =
    CoordinateMapper.of(
        sourceWidth,
        sourceHeight,
        targetWidth,
        targetHeight,
        if (letterboxed) ResizeMode.LETTERBOX else ResizeMode.STRETCH,
        if (topLeftAnchor) Anchor.TOP_LEFT else Anchor.CENTER,
    )

/** Five-stop ramp: dark blue, cyan, green, yellow, red. */
private val RAMP =
    arrayOf(
        intArrayOf(48, 18, 122),
        intArrayOf(33, 144, 213),
        intArrayOf(60, 196, 108),
        intArrayOf(250, 205, 47),
        intArrayOf(180, 30, 30),
    )

private fun rampChannel(t: Float, channel: Int): Byte {
  val scaled = t * (RAMP.size - 1)
  val index = scaled.toInt().coerceIn(0, RAMP.size - 2)
  val frac = scaled - index
  val lo = RAMP[index][channel]
  val hi = RAMP[index + 1][channel]
  return (lo + (hi - lo) * frac).toInt().coerceIn(0, 255).toByte()
}
