package io.github.johnrocky.etvision

/**
 * CLIP's byte-pair tokenizer, enough of it to drive the text encoder on device.
 *
 * Without this a CLIP deployment can only score labels that were embedded ahead of time on a
 * host. With it the label set is whatever the user types.
 *
 * Two details decide whether the ids match the reference. Digits are split one at a time, so
 * "123" is three tokens, not one. And padding uses the end-of-text id rather than a separate pad
 * id — CLIP has no pad token, and inventing one shifts every embedding.
 *
 * Text is lowercased and whitespace-collapsed. The reference also runs `ftfy` mojibake repair
 * first, which is a no-op for text that is already well-formed; supply repaired text if you are
 * feeding it scraped strings.
 *
 * @property vocab Token string to id, from CLIP's `vocab.json`.
 * @property ranks Merge pair to rank, from CLIP's `merges.txt` (line order is the rank).
 * @property contextLength Fixed sequence length the text encoder expects.
 */
class ClipTokenizer(
    private val vocab: Map<String, Int>,
    private val ranks: Map<Pair<String, String>, Int>,
    val contextLength: Int = 77,
) {
  private val startOfText = vocab[START] ?: error("vocab is missing $START")
  private val endOfText = vocab[END] ?: error("vocab is missing $END")
  private val cache = HashMap<String, List<String>>()

  /**
   * Encodes to a fixed-length id sequence: start id, the text, end id, then end ids as padding.
   * Text longer than the window is truncated so the end id is still last.
   */
  fun encode(text: String): IntArray {
    val ids = ArrayList<Int>(contextLength)
    ids.add(startOfText)
    for (match in PATTERN.findAll(clean(text))) {
      val piece = match.value.toByteArray(Charsets.UTF_8).joinToString("") { BYTE_TO_CHAR[it.toInt() and 0xFF] }
      for (part in bpe(piece)) {
        vocab[part]?.let { ids.add(it) }
        if (ids.size >= contextLength - 1) break
      }
      if (ids.size >= contextLength - 1) break
    }
    ids.add(endOfText)
    val out = IntArray(contextLength) { endOfText }
    for (i in ids.indices) out[i] = ids[i]
    return out
  }

  /** Attention mask matching [encode]: 1 through the end id, 0 for the padding after it. */
  fun attentionMask(ids: IntArray): IntArray {
    val mask = IntArray(ids.size)
    for (i in ids.indices) {
      mask[i] = 1
      if (ids[i] == endOfText) break
    }
    return mask
  }

  private fun clean(text: String): String = text.replace(WHITESPACE, " ").trim().lowercase()

  private fun bpe(token: String): List<String> {
    cache[token]?.let { return it }
    if (token.isEmpty()) return emptyList()

    // The word carries an end-of-word marker on its last character, which is how CLIP tells
    // "in" inside a word from "in" as a whole word.
    var word =
        if (token.length == 1) {
          mutableListOf(token + END_OF_WORD)
        } else {
          val list = token.substring(0, token.length - 1).map { it.toString() }.toMutableList()
          list.add(token.last() + END_OF_WORD)
          list
        }

    while (word.size > 1) {
      var bestRank = Int.MAX_VALUE
      var bestIndex = -1
      for (i in 0 until word.size - 1) {
        val rank = ranks[word[i] to word[i + 1]] ?: continue
        if (rank < bestRank) {
          bestRank = rank
          bestIndex = i
        }
      }
      if (bestIndex < 0) break
      val merged = ArrayList<String>(word.size - 1)
      var i = 0
      while (i < word.size) {
        if (i == bestIndex) {
          merged.add(word[i] + word[i + 1])
          i += 2
        } else {
          merged.add(word[i])
          i += 1
        }
      }
      word = merged
    }
    cache[token] = word
    return word
  }

  companion object {
    private const val START = "<|startoftext|>"
    private const val END = "<|endoftext|>"
    private const val END_OF_WORD = "</w>"
    private val WHITESPACE = Regex("\\s+")

    // Digits match one at a time, which is why "123" is three tokens.
    private val PATTERN =
        Regex(
            "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|\\p{L}+|\\p{N}|[^\\s\\p{L}\\p{N}]+",
            RegexOption.IGNORE_CASE,
        )

    /**
     * Byte to printable-character map. BPE operates on characters, so the bytes that have no
     * printable form are lifted into an unused block rather than dropped.
     */
    private val BYTE_TO_CHAR: Array<String> = buildByteToChar()

    private fun buildByteToChar(): Array<String> {
      val direct = ArrayList<Int>()
      for (b in '!'.code..'~'.code) direct.add(b)
      for (b in 0xA1..0xAC) direct.add(b)
      for (b in 0xAE..0xFF) direct.add(b)
      val mapped = direct.toMutableList()
      var next = 0
      for (b in 0..255) {
        if (b !in direct) {
          direct.add(b)
          mapped.add(256 + next)
          next += 1
        }
      }
      val table = Array(256) { "" }
      for (i in direct.indices) table[direct[i]] = mapped[i].toChar().toString()
      return table
    }

    /**
     * Builds a tokenizer from CLIP's two asset files.
     *
     * @param vocabJson Contents of `vocab.json`.
     * @param mergesText Contents of `merges.txt`.
     */
    @JvmStatic
    fun from(vocabJson: String, mergesText: String, contextLength: Int = 77): ClipTokenizer {
      val ranks = HashMap<Pair<String, String>, Int>()
      var rank = 0
      for (line in mergesText.lineSequence()) {
        if (line.isBlank() || line.startsWith("#version")) continue
        val parts = line.trim().split(' ')
        if (parts.size != 2) continue
        ranks[parts[0] to parts[1]] = rank++
      }
      return ClipTokenizer(parseFlatStringIntMap(vocabJson), ranks, contextLength)
    }

    /**
     * Parses `{"token": id, ...}`. CLIP's vocab is exactly this shape, and hand-parsing it keeps
     * the core module free of a JSON dependency so it stays runnable on a plain JVM.
     */
    internal fun parseFlatStringIntMap(json: String): Map<String, Int> {
      val out = HashMap<String, Int>(50000)
      var i = 0
      val n = json.length
      while (i < n) {
        while (i < n && json[i] != '"') i++
        if (i >= n) break
        val key = StringBuilder()
        i++
        while (i < n && json[i] != '"') {
          if (json[i] == '\\') {
            i++
            when (val esc = json[i]) {
              'n' -> key.append('\n')
              't' -> key.append('\t')
              'r' -> key.append('\r')
              'b' -> key.append('\b')
              'f' -> key.append('')
              'u' -> {
                key.append(json.substring(i + 1, i + 5).toInt(16).toChar())
                i += 4
              }
              else -> key.append(esc)
            }
          } else {
            key.append(json[i])
          }
          i++
        }
        i++
        while (i < n && json[i] != ':') i++
        i++
        while (i < n && json[i].isWhitespace()) i++
        val start = i
        while (i < n && (json[i].isDigit() || json[i] == '-')) i++
        if (i > start) out[key.toString()] = json.substring(start, i).toInt()
      }
      return out
    }
  }
}
