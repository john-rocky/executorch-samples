package io.github.johnrocky.etvision

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Head orientation in degrees, in 6DRepNet's own convention.
 *
 * @property pitch Rotation about x, nodding.
 * @property yaw Rotation about y, shaking.
 * @property roll Rotation about z, tilting.
 */
data class HeadPose(val pitch: Float, val yaw: Float, val roll: Float)

/**
 * Decodes 6DRepNet's `[1, 6]` output.
 *
 * The head regresses a continuous 6D rotation representation rather than angles, because Euler
 * angles are discontinuous and a network trained to emit them fits the wrap-around badly. Turning
 * the six numbers into a rotation is a Gram-Schmidt step; the arithmetic below follows the
 * reference implementation operation for operation, including the gimbal-lock branch, so results
 * match it rather than merely resembling it.
 */
object HeadPoseDecoder {

  /**
   * Builds a rotation matrix from the 6D representation.
   *
   * @param output The model's six values.
   * @return A 3x3 rotation matrix, row-major: element `(row, col)` is at `row * 3 + col`.
   */
  fun rotationMatrix(output: FloatArray): FloatArray {
    require(output.size >= 6) { "output holds ${output.size} floats, need 6" }
    val xRaw = floatArrayOf(output[0], output[1], output[2])
    val yRaw = floatArrayOf(output[3], output[4], output[5])

    val x = normalize(xRaw)
    val z = normalize(cross(x, yRaw))
    val y = cross(z, x)

    // Columns are x, y, z.
    return floatArrayOf(
        x[0], y[0], z[0],
        x[1], y[1], z[1],
        x[2], y[2], z[2],
    )
  }

  /**
   * Extracts Euler angles from a rotation matrix, in degrees.
   *
   * Near gimbal lock the roll and pitch are not separable, and the reference resolves it by
   * pinning roll to zero and folding the rotation into pitch. Doing the same here keeps a
   * straight-down-facing head from flickering between two equivalent readings.
   *
   * @param r A 3x3 rotation matrix, row-major.
   */
  fun eulerAngles(r: FloatArray): HeadPose {
    require(r.size >= 9) { "rotation matrix holds ${r.size} floats, need 9" }
    val sy = sqrt(r[0] * r[0] + r[3] * r[3])
    val singular = sy < 1e-6f
    val pitch = if (singular) atan2(-r[5], r[4]) else atan2(r[7], r[8])
    val yaw = atan2(-r[6], sy)
    val roll = if (singular) 0f else atan2(r[3], r[0])
    return HeadPose(pitch.toDegrees(), yaw.toDegrees(), roll.toDegrees())
  }

  /** Convenience for the whole path: six model outputs to angles. */
  fun decode(output: FloatArray): HeadPose = eulerAngles(rotationMatrix(output))

  /**
   * Angle between two rotations, in degrees.
   *
   * This is the measure to trust when comparing a quantized model against its float original.
   * Correlation over a six-element output stays high while the pose is visibly wrong — on this
   * model an int8 build kept a correlation of 0.815 and still sat a median 46 degrees off.
   */
  fun angleBetween(a: FloatArray, b: FloatArray): Float {
    require(a.size >= 9 && b.size >= 9) { "rotation matrices must hold 9 floats" }
    // trace(A^T B), from which the rotation angle is acos((trace - 1) / 2).
    var trace = 0f
    for (i in 0 until 3) {
      for (j in 0 until 3) {
        trace += a[i * 3 + j] * b[i * 3 + j]
      }
    }
    val cos = ((trace - 1f) / 2f).coerceIn(-1f, 1f)
    return (kotlin.math.acos(cos)).toDegrees()
  }

  private fun normalize(v: FloatArray): FloatArray {
    val norm = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if (norm == 0f) return floatArrayOf(0f, 0f, 0f)
    return floatArrayOf(v[0] / norm, v[1] / norm, v[2] / norm)
  }

  private fun cross(a: FloatArray, b: FloatArray): FloatArray =
      floatArrayOf(
          a[1] * b[2] - a[2] * b[1],
          a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0],
      )

  private fun Float.toDegrees(): Float = (this * 180.0 / PI).toFloat()
}
