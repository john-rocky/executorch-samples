package io.github.johnrocky.etvision

import java.io.File
import kotlin.math.abs

private var failures = 0

private fun check(ok: Boolean, what: String) {
  println("${if (ok) "PASS" else "FAIL"}  $what")
  if (!ok) failures++
}

/**
 * Checks the default boxes against anchors dumped from torchvision's own `DefaultBoxGenerator`
 * for `ssdlite320_mobilenet_v3_large` at 320x320.
 *
 * Pass the path to that dump (`{"grids": [[h, w], ...], "anchors": [[x1, y1, x2, y2], ...]}` in
 * input pixels) as the first argument.
 */
fun main(args: Array<String>) {
  val dump = File(args.firstOrNull() ?: "/tmp/ssd_anchors.json")
  if (!dump.exists()) {
    println("SKIP  ${dump.path} not found")
    return
  }
  val text = dump.readText()

  val grids =
      Regex("\"grids\"\\s*:\\s*\\[(.*?)\\]\\s*,\\s*\"anchors\"", RegexOption.DOT_MATCHES_ALL)
          .find(text)!!
          .groupValues[1]
          .let { Regex("\\[(\\d+)\\s*,\\s*(\\d+)\\]").findAll(it) }
          .map { it.groupValues[1].toInt() to it.groupValues[2].toInt() }
          .toList()

  val reference =
      Regex("\"anchors\"\\s*:\\s*\\[(.*)\\]\\s*\\}", RegexOption.DOT_MATCHES_ALL)
          .find(text)!!
          .groupValues[1]
          .let { Regex("\\[([^\\[\\]]+)\\]").findAll(it) }
          .map { m -> m.groupValues[1].split(',').map { it.trim().toFloat() } }
          .toList()

  check(grids == listOf(20 to 20, 10 to 10, 5 to 5, 3 to 3, 2 to 2, 1 to 1), "grids read back")

  val generator = DefaultBoxGenerator()
  val mine = generator.generate(grids)
  check(mine.size / 4 == reference.size, "box count matches (${mine.size / 4} vs ${reference.size})")

  // The reference reports xyxy in input pixels; ours is cxcywh normalized.
  val side = 320f
  var worst = 0f
  var worstAt = -1
  for (i in reference.indices) {
    val cx = mine[i * 4]
    val cy = mine[i * 4 + 1]
    val w = mine[i * 4 + 2]
    val h = mine[i * 4 + 3]
    val got = floatArrayOf((cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side)
    for (j in 0 until 4) {
      val d = abs(got[j] - reference[i][j])
      if (d > worst) {
        worst = d
        worstAt = i
      }
    }
  }
  check(worst < 1e-2f, "every box matches the reference (worst %.5f px at index %d)".format(worst, worstAt))

  // The width-height pairs are what an off-by-one in the scale list would break first.
  val level0 = generator.widthHeightPairs(0)
  check(level0.size == 6, "level 0 has six width-height pairs")
  check(abs(level0[0].first - 0.2f) < 1e-6f, "first pair is the level's own scale")
  check(
      abs(level0[1].first - kotlin.math.sqrt(0.2f * 0.35f)) < 1e-6f,
      "second pair is the geometric mean with the next scale",
  )
  check(abs(level0[2].first / level0[2].second - 2f) < 1e-4f, "third pair has aspect ratio 2")
  check(abs(level0[4].first / level0[4].second - 3f) < 1e-4f, "fifth pair has aspect ratio 3")

  println()
  println(if (failures == 0) "ALL PASS (0 failures)" else "FAILURES ($failures)")
  if (failures != 0) kotlin.system.exitProcess(1)
}
