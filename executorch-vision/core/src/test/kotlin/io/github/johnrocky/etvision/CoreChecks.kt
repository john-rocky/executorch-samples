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
  // Stretch: content fills the target, nothing is offset.
  run {
    val m = CoordinateMapper.of(640, 480, 224, 224, ResizeMode.STRETCH)
    check(m.contentWidth == 224 && m.contentHeight == 224, "stretch fills the target")
    check(m.offsetX == 0 && m.offsetY == 0, "stretch has no offset")
    val full = m.toSource(Box(0f, 0f, 224f, 224f))
    check(full == Box(0f, 0f, 640f, 480f), "stretch round-trips the full frame")
  }

  // Letterbox geometry matching the device-verified C++ case: 200x100 -> 100x100.
  run {
    val m = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX)
    check(m.contentWidth == 100 && m.contentHeight == 50, "letterbox content is 100x50")
    check(m.offsetX == 0 && m.offsetY == 25, "letterbox offset is (0, 25)")
    val full = m.toSource(Box(0f, 25f, 100f, 75f))
    check(full == Box(0f, 0f, 200f, 100f), "letterbox round-trips the content region")
  }

  // The odd-leftover case: deriving scale from padding alone would be wrong here.
  run {
    val m = CoordinateMapper.of(100, 33, 100, 100, ResizeMode.LETTERBOX)
    check(m.contentWidth == 100 && m.contentHeight == 33, "odd case content is 100x33")
    check(m.offsetY == 33, "odd case offset is 33 (67 / 2, truncated)")
    val full = m.toSource(Box(0f, 33f, 100f, 66f))
    check(full == Box(0f, 0f, 100f, 33f), "odd case round-trips exactly")
    // A padding-derived scale would give 34/33 here and shift the bottom edge.
    near(m.toSource(Box(0f, 33f, 100f, 66f)).height, 33f, "odd case height is not stretched")
  }

  // Top-left anchor puts everything at the origin.
  run {
    val m = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX, Anchor.TOP_LEFT)
    check(m.offsetX == 0 && m.offsetY == 0, "top-left anchor has no offset")
    check(m.contentHeight == 50, "top-left anchor still fits the content")
  }

  // Content region is what you crop a dense output to.
  run {
    val m = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX)
    check(m.contentRegion().contentEquals(intArrayOf(0, 25, 100, 75)), "content region bounds")
  }

  // Forward mapping, which prompt-driven models need.
  run {
    // SAM pads to a square from the top left, so the transform is scale then offset.
    val m = CoordinateMapper.of(1280, 960, 1024, 1024, ResizeMode.LETTERBOX, Anchor.TOP_LEFT)
    check(m.contentWidth == 1024 && m.contentHeight == 768, "longest side reaches 1024")
    check(m.offsetX == 0 && m.offsetY == 0, "top-left padding leaves the origin alone")
    val (mx, my) = m.toModelPoint(640f, 480f)
    near(mx, 512f, "centre x maps into model space")
    near(my, 384f, "centre y maps into model space")
    val (bx, by) = m.toSourcePoint(mx, my)
    near(bx, 640f, "point round-trips back to source x")
    near(by, 480f, "point round-trips back to source y")
  }

  // Centred padding offsets the forward mapping too.
  run {
    val m = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX)
    val (mx, my) = m.toModelPoint(100f, 50f)
    near(mx, 50f, "centred forward x")
    near(my, 50f, "centred forward y includes the 25px offset")
  }

  // IoU.
  run {
    val a = Box(0f, 0f, 10f, 10f)
    near(intersectionOverUnion(a, a), 1f, "IoU of a box with itself")
    near(intersectionOverUnion(a, Box(20f, 20f, 30f, 30f)), 0f, "IoU of disjoint boxes")
    // Half overlap: intersection 50, union 150.
    near(intersectionOverUnion(a, Box(5f, 0f, 15f, 10f)), 50f / 150f, "IoU of half-overlapping boxes")
  }

  // NMS keeps the best of an overlapping pair, and keeps both when labels differ.
  run {
    val strong = Detection(Box(0f, 0f, 10f, 10f), 0.9f, 0)
    val weak = Detection(Box(1f, 1f, 11f, 11f), 0.5f, 0)
    val kept = nonMaxSuppression(listOf(weak, strong), iouThreshold = 0.4f)
    check(kept.size == 1 && kept[0].score == 0.9f, "NMS keeps the higher score")

    val otherClass = weak.copy(classIndex = 1)
    val perClass = nonMaxSuppression(listOf(strong, otherClass), iouThreshold = 0.4f)
    check(perClass.size == 2, "NMS is per class by default")

    val agnostic =
        nonMaxSuppression(listOf(strong, otherClass), iouThreshold = 0.4f, classAgnostic = true)
    check(agnostic.size == 1, "class-agnostic NMS suppresses across labels")
  }

  // DETR decode: one query carries a confident class, the rest are background.
  run {
    val queries = 4
    val classes = 3
    val logits = FloatArray(queries * classes) { -10f }
    logits[1 * classes + 2] = 4f // query 1, class 2 -> sigmoid(4) = 0.982
    val boxes = FloatArray(queries * 4)
    // Query 1 covers the middle half of the frame, in normalized cxcywh.
    boxes[1 * 4] = 0.5f
    boxes[1 * 4 + 1] = 0.5f
    boxes[1 * 4 + 2] = 0.5f
    boxes[1 * 4 + 3] = 0.5f

    val mapper = CoordinateMapper.of(640, 640, 640, 640, ResizeMode.STRETCH)
    val decoder = DetrDecoder(numQueries = queries, numClasses = classes, scoreThreshold = 0.5f)
    val out = decoder.decode(logits, boxes, mapper)
    check(out.size == 1, "DETR decode finds exactly one detection")
    check(out[0].classIndex == 2, "DETR decode reports the right class")
    near(out[0].score, 0.98201376f, "DETR decode applies sigmoid, not softmax")
    check(out[0].box == Box(160f, 160f, 480f, 480f), "DETR decode maps cxcywh to source pixels")
  }

  // Two labels on one query both survive; an argmax-per-query decoder would drop one.
  run {
    val queries = 1
    val classes = 3
    val logits = floatArrayOf(3f, -10f, 2f)
    val boxes = floatArrayOf(0.5f, 0.5f, 0.2f, 0.2f)
    val mapper = CoordinateMapper.of(100, 100, 100, 100, ResizeMode.STRETCH)
    val decoder = DetrDecoder(numQueries = queries, numClasses = classes, scoreThreshold = 0.5f)
    val out = decoder.decode(logits, boxes, mapper)
    check(out.size == 2, "both labels on one query survive")
    check(out[0].classIndex == 0 && out[1].classIndex == 2, "labels are ranked by score")
    check(out[0].box == out[1].box, "both share the query's box")
  }

  // Letterboxed detection lands where it should in source pixels.
  run {
    val mapper = CoordinateMapper.of(200, 100, 100, 100, ResizeMode.LETTERBOX)
    val logits = floatArrayOf(5f)
    // Centre of the model input, half its width and height.
    val boxes = floatArrayOf(0.5f, 0.5f, 0.5f, 0.5f)
    val decoder = DetrDecoder(numQueries = 1, numClasses = 1, scoreThreshold = 0.5f)
    val out = decoder.decode(logits, boxes, mapper)
    // Model box is (25, 25)-(75, 75). Content starts at y=25 and is 50 tall, so the source box
    // spans the full height and the middle half of the width.
    check(out[0].box == Box(50f, 0f, 150f, 100f), "letterboxed box maps back to source pixels")
  }

  println()
  println(if (failures == 0) "ALL PASS (0 failures)" else "FAILURES ($failures)")
  if (failures != 0) kotlin.system.exitProcess(1)
}
