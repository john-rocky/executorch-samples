package io.github.johnrocky.etvision

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * One scored label.
 *
 * @property classIndex Index into the model's label set.
 * @property score Probability in `[0, 1]` after softmax.
 */
data class Classification(val classIndex: Int, val score: Float)

/**
 * Softmax over a logit vector, computed with the max subtracted.
 *
 * A classifier head can emit logits above 80, and `exp` of that overflows a Float to infinity —
 * which turns the whole vector into NaN. Subtracting the max leaves the result identical and the
 * arithmetic finite.
 */
fun softmax(logits: FloatArray): FloatArray {
  require(logits.isNotEmpty()) { "logits must not be empty" }
  var max = logits[0]
  for (v in logits) if (v > max) max = v
  var sum = 0f
  val out = FloatArray(logits.size)
  for (i in logits.indices) {
    val e = exp(logits[i] - max)
    out[i] = e
    sum += e
  }
  for (i in out.indices) out[i] /= sum
  return out
}

/** Top-`k` labels by probability, highest first. */
fun topK(logits: FloatArray, k: Int = 5): List<Classification> {
  require(k > 0) { "k must be positive" }
  val probabilities = softmax(logits)
  return probabilities
      .mapIndexed { index, score -> Classification(index, score) }
      .sortedByDescending { it.score }
      .take(minOf(k, probabilities.size))
}

/**
 * L2-normalizes an embedding in place of the caller's array, returning a new one.
 *
 * CLIP and DINOv2 embeddings are only comparable after this: cosine similarity assumes unit
 * length, and the raw vectors are not unit length. A zero vector is returned unchanged rather than
 * divided by zero.
 */
fun l2Normalize(embedding: FloatArray): FloatArray {
  var sum = 0f
  for (v in embedding) sum += v * v
  val norm = sqrt(sum)
  if (norm == 0f) return embedding.copyOf()
  return FloatArray(embedding.size) { embedding[it] / norm }
}

/**
 * Cosine similarity of two embeddings.
 *
 * Normalizes both, so it is correct whether or not the caller already did. The result is in
 * `[-1, 1]`.
 */
fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
  require(a.size == b.size) { "embeddings differ in length: ${a.size} vs ${b.size}" }
  val na = l2Normalize(a)
  val nb = l2Normalize(b)
  var dot = 0f
  for (i in na.indices) dot += na[i] * nb[i]
  return dot.coerceIn(-1f, 1f)
}

/**
 * Ranks candidate embeddings against a query, highest similarity first. This is the CLIP
 * zero-shot path: encode the labels once, encode the image per frame, rank.
 */
fun rankBySimilarity(query: FloatArray, candidates: List<FloatArray>): List<Classification> =
    candidates
        .mapIndexed { index, candidate -> Classification(index, cosineSimilarity(query, candidate)) }
        .sortedByDescending { it.score }
