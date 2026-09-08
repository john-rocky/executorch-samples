package io.github.johnrocky.etvision

import java.io.File

private var failures = 0

private fun check(ok: Boolean, what: String) {
  println("${if (ok) "PASS" else "FAIL"}  $what")
  if (!ok) failures++
}

/**
 * Checks the tokenizer against ids produced by the reference implementation
 * (`transformers.CLIPTokenizer`, `openai/clip-vit-base-patch32`).
 *
 * Pass the directory holding `vocab.json` and `merges.txt` as the first argument.
 */
fun main(args: Array<String>) {
  val dir = File(args.firstOrNull() ?: "/tmp/clip_tok")
  val vocabFile = File(dir, "vocab.json")
  val mergesFile = File(dir, "merges.txt")
  if (!vocabFile.exists() || !mergesFile.exists()) {
    println("SKIP  ${dir.path} has no vocab.json / merges.txt")
    return
  }

  val tokenizer = ClipTokenizer.from(vocabFile.readText(), mergesFile.readText())

  val expected =
      mapOf(
          "a photo of a cat" to intArrayOf(49406, 320, 1125, 539, 320, 2368, 49407),
          "a dog running on the beach" to
              intArrayOf(49406, 320, 1929, 2761, 525, 518, 2117, 49407),
          // Uppercase is lowered, punctuation groups, and digits split one at a time.
          "HELLO World!! 123" to intArrayOf(49406, 3306, 1002, 748, 272, 273, 274, 49407),
      )

  for ((prompt, want) in expected) {
    val got = tokenizer.encode(prompt)
    val head = got.take(want.size).toIntArray()
    check(head.contentEquals(want), "encode(${'"'}$prompt${'"'}) matches the reference")
    if (!head.contentEquals(want)) {
      println("      want ${want.toList()}")
      println("      got  ${head.toList()}")
    }
  }

  val ids = tokenizer.encode("a photo of a cat")
  check(ids.size == 77, "output is the fixed context length")
  check(ids.drop(7).all { it == 49407 }, "padding uses the end-of-text id, not a pad id")

  val mask = tokenizer.attentionMask(ids)
  check(mask.take(7).all { it == 1 }, "mask covers the real tokens")
  check(mask.drop(7).all { it == 0 }, "mask clears the padding")

  val long = tokenizer.encode((1..200).joinToString(" ") { "word" })
  check(long.size == 77, "over-long input is truncated to the window")
  check(long.last() == 49407, "truncated input still ends with the end-of-text id")

  check(tokenizer.encode("").size == 77, "empty input still produces a full window")

  println()
  println(if (failures == 0) "ALL PASS (0 failures)" else "FAILURES ($failures)")
  if (failures != 0) kotlin.system.exitProcess(1)
}
