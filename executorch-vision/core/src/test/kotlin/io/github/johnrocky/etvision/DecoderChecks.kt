package io.github.johnrocky.etvision

import kotlin.math.abs

private var failures = 0

private fun check(ok: Boolean, what: String) {
  println("${if (ok) "PASS" else "FAIL"}  $what")
  if (!ok) failures++
}

private fun near(got: Float, want: Float, what: String, tol: Float = 1e-3f) {
  val ok = abs(got - want) < tol
  println("${if (ok) "PASS" else "FAIL"}  $what (got $got, want $want)")
  if (!ok) failures++
}

fun main() {
  // FloatMap: crop, resize, normalize.
  run {
    val m = FloatMap(4, 2, floatArrayOf(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f))
    val cropped = m.crop(intArrayOf(1, 0, 3, 2))
    check(cropped.width == 2 && cropped.height == 2, "crop dimensions")
    check(cropped.values.take(4) == listOf(1f, 2f, 5f, 6f), "crop copies the right window")

    val flat = FloatMap(2, 2, floatArrayOf(3f, 3f, 3f, 3f))
    check(flat.normalized().values.all { it == 0f }, "a flat map normalizes to zero")

    val ramp = FloatMap(2, 1, floatArrayOf(0f, 1f))
    val wide = ramp.resize(4, 1)
    check(wide.width == 4, "resize width")
    check(wide.values[0] < wide.values[3], "resize keeps the ramp increasing")
    check(wide.values.all { it in 0f..1f }, "bilinear resize does not overshoot")

    val same = ramp.resize(2, 1)
    check(same.values.contentEquals(floatArrayOf(0f, 1f)), "identity resize is exact")
  }

  // Dense output cropped to the letterbox content and stretched back to frame size.
  run {
    val mapper = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX)
    // Model output: padding rows are 0, the content band is 1.
    val values = FloatArray(100 * 100)
    for (y in 25 until 75) for (x in 0 until 100) values[y * 100 + x] = 1f
    val out = scaleRegion(FloatMap(100, 100, values), 100, 100, mapper)
    check(out.width == 200 && out.height == 100, "dense output comes back at frame size")
    check(out.values.all { abs(it - 1f) < 1e-3f }, "padding is cropped away, not blended in")
  }

  // Binary segmentation.
  run {
    val decoder = SegmentationDecoder(applySigmoid = true)
    val mapper = CoordinateMapper.of(2, 2, 2, 2, ResizeMode.STRETCH)
    val map = decoder.decode(floatArrayOf(10f, -10f, 10f, -10f), 2, 2, mapper)
    near(map.values[0], 1f, "sigmoid saturates high", tol = 1e-3f)
    near(map.values[1], 0f, "sigmoid saturates low", tol = 1e-3f)
    val alpha = decoder.toAlpha(map)
    check(alpha[0] == 255.toByte() && alpha[1] == 0.toByte(), "alpha threshold")

    val passthrough = SegmentationDecoder(applySigmoid = false)
    val raw = passthrough.decode(floatArrayOf(0.25f, 0.75f, 0.25f, 0.75f), 2, 2, mapper)
    near(raw.values[0], 0.25f, "probabilities pass through untouched")
  }

  // Multi-class argmax over a CHW tensor.
  run {
    val decoder = MultiClassSegmentationDecoder(numClasses = 2)
    // [1, 2, 1, 3]: class 0 plane then class 1 plane. Class 1 wins only at pixel 1.
    val logits = floatArrayOf(1f, 0f, 1f, 0f, 5f, 0f)
    val labels = decoder.argmax(logits, 3, 1)
    check(labels.contentEquals(intArrayOf(0, 1, 0)), "argmax walks the channel axis, not pixels")

    val bigger = decoder.resizeLabels(labels, 3, 1, 6, 1)
    check(bigger.toSet() == setOf(0, 1), "label resize invents no classes")

    val rgba = decoder.colorize(intArrayOf(0, 1), intArrayOf(0xFF0000, 0x00FF00))
    check(rgba[0] == 255.toByte() && rgba[1] == 0.toByte(), "palette red channel")
    check(rgba[5] == 255.toByte(), "palette green channel")
    check(rgba[3] == 255.toByte(), "palette is opaque")
  }

  // Classification.
  run {
    val probabilities = softmax(floatArrayOf(1f, 2f, 3f))
    near(probabilities.sum(), 1f, "softmax sums to one")
    check(probabilities[2] > probabilities[0], "softmax is monotone")

    // Without the max subtracted this overflows to NaN.
    val huge = softmax(floatArrayOf(100f, 200f, 300f))
    check(huge.none { it.isNaN() }, "softmax survives large logits")
    near(huge.sum(), 1f, "softmax still sums to one at scale")

    val top = topK(floatArrayOf(1f, 5f, 3f), k = 2)
    check(top.size == 2, "topK returns k entries")
    check(top[0].classIndex == 1 && top[1].classIndex == 2, "topK ranks by score")
    check(topK(floatArrayOf(1f, 2f), k = 10).size == 2, "topK clamps to the vector length")
  }

  // Embeddings.
  run {
    val v = floatArrayOf(3f, 4f)
    val unit = l2Normalize(v)
    near(unit[0], 0.6f, "L2 normalize x")
    near(unit[1], 0.8f, "L2 normalize y")
    check(l2Normalize(floatArrayOf(0f, 0f)).all { it == 0f }, "zero vector survives normalize")

    near(cosineSimilarity(floatArrayOf(1f, 0f), floatArrayOf(2f, 0f)), 1f, "cosine of parallel")
    near(cosineSimilarity(floatArrayOf(1f, 0f), floatArrayOf(0f, 1f)), 0f, "cosine of orthogonal")
    near(cosineSimilarity(floatArrayOf(1f, 0f), floatArrayOf(-1f, 0f)), -1f, "cosine of opposite")

    val ranked =
        rankBySimilarity(
            floatArrayOf(1f, 0f),
            listOf(floatArrayOf(0f, 1f), floatArrayOf(1f, 0f)),
        )
    check(ranked[0].classIndex == 1, "similarity ranking picks the aligned candidate")
  }

  // Head pose: the 6D representation, matching the reference construction.
  run {
    val identity = HeadPoseDecoder.rotationMatrix(floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f))
    check(
        identity.contentEquals(floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)),
        "identity 6D gives the identity matrix",
    )
    val level = HeadPoseDecoder.eulerAngles(identity)
    near(level.pitch, 0f, "identity pitch")
    near(level.yaw, 0f, "identity yaw")
    near(level.roll, 0f, "identity roll")

    // 90 degrees about z: x axis maps to y.
    val rolled = HeadPoseDecoder.rotationMatrix(floatArrayOf(0f, 1f, 0f, -1f, 0f, 0f))
    val pose = HeadPoseDecoder.decode(floatArrayOf(0f, 1f, 0f, -1f, 0f, 0f))
    near(pose.roll, 90f, "90 degree roll")
    near(pose.pitch, 0f, "roll does not leak into pitch")
    near(pose.yaw, 0f, "roll does not leak into yaw")

    near(HeadPoseDecoder.angleBetween(identity, rolled), 90f, "angle between the two rotations")
    near(HeadPoseDecoder.angleBetween(identity, identity), 0f, "angle with itself is zero")

    // Non-orthogonal input still produces an orthonormal frame.
    val messy = HeadPoseDecoder.rotationMatrix(floatArrayOf(2f, 0f, 0f, 1f, 1f, 0f))
    val colX = floatArrayOf(messy[0], messy[3], messy[6])
    near(
        kotlin.math.sqrt(colX[0] * colX[0] + colX[1] * colX[1] + colX[2] * colX[2]),
        1f,
        "columns are unit length after Gram-Schmidt",
    )
  }

  // Super-resolution output packing.
  run {
    // 1x1 pixel, values outside [0, 1] on purpose.
    val rgba = ImageDecoder.toRgba(floatArrayOf(1.5f, 0.5f, -0.5f), 1, 1)
    check(rgba[0] == 255.toByte(), "over-range clamps to 255")
    check(rgba[1] == 128.toByte(), "mid value rounds to 128")
    check(rgba[2] == 0.toByte(), "under-range clamps to 0")
    check(rgba[3] == 255.toByte(), "alpha is opaque")
  }

  println()
  println(if (failures == 0) "ALL PASS (0 failures)" else "FAILURES ($failures)")
  if (failures != 0) kotlin.system.exitProcess(1)
}
