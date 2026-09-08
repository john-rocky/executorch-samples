package io.github.johnrocky.etsamdemo

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.MotionEvent
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import io.github.johnrocky.etvision.Anchor
import io.github.johnrocky.etvision.CoordinateMapper
import io.github.johnrocky.etvision.FloatMap
import io.github.johnrocky.etvision.ResizeMode
import io.github.johnrocky.etvision.SegmentationDecoder
import io.github.johnrocky.etvision.android.tintWithMask
import java.io.File
import kotlin.concurrent.thread
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import org.pytorch.executorch.extension.image.ImageProcessor
import org.pytorch.executorch.extension.image.ImageProcessorConfig
import org.pytorch.executorch.extension.image.Normalization

private const val TAG = "ETSAMDemo"

private const val BACKGROUND = 0xFF101014.toInt()
private const val ACCENT = 0xFF6FE3B4.toInt()
private const val MUTED = 0xFF9AA0A6.toInt()

/** SAM encodes into a 1024 square: longest side scaled, then padded from the top left. */
private const val SIDE = 1024

/**
 * Tap a point, get a mask. MobileSAM's encoder runs once for the photo; each tap runs only the
 * decoder, which is why this feels interactive on a phone at all.
 *
 * The part worth reading is the coordinate handling. A tap lands on the displayed bitmap, the
 * decoder wants that point inside the padded 1024 square it encoded, and the mask comes back at
 * 256x256 in that same padded space. Both directions go through one [CoordinateMapper] built from
 * the preprocessor's own geometry, so a tap and its mask cannot disagree about where they are.
 */
class MainActivity : AppCompatActivity() {

  private lateinit var view: ImageView
  private lateinit var status: TextView
  private lateinit var photo: Bitmap
  private lateinit var mapper: CoordinateMapper

  private var decoder: Module? = null
  private var embedding: EValue? = null
  /** SAM 2 and EdgeTAM also feed two high-resolution feature maps into the decoder. */
  private var featS0: EValue? = null
  private var featS1: EValue? = null
  private var family = "MobileSAM"
  /** Shown on screen so a recording carries its own evidence of which model ran. */
  private var modelName = "?"
  @Volatile private var busy = false

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    buildUi()
    thread {
      android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
      runCatching { load() }.onFailure { setStatus("failed: ${it.message}") }
    }
  }

  override fun onDestroy() {
    super.onDestroy()
    decoder?.destroy()
  }

  private fun load() {
    val dir = getExternalFilesDir(null) ?: error("no external files dir")
    val encoderFile = File(dir, "sam_encoder.pte")
    modelName = File(dir, "model_name.txt").let { if (it.exists()) it.readText().trim() else "SAM" }
    val decoderFile = File(dir, "sam_decoder.pte")
    photo = loadAsset("street.jpg")
    runOnUiThread { view.setImageBitmap(photo) }

    if (!encoderFile.exists() || !decoderFile.exists()) {
      setStatus("push sam_encoder.pte and sam_decoder.pte to ${dir.absolutePath}")
      return
    }

    // SAM's normalization is in 0-255 units, not 0-1: no scale factor, and the mean and standard
    // deviation are pixel values.
    val config =
        ImageProcessorConfig(
            targetWidth = SIDE,
            targetHeight = SIDE,
            resizeMode = org.pytorch.executorch.extension.image.ResizeMode.LETTERBOX,
            letterboxAnchor = org.pytorch.executorch.extension.image.LetterboxAnchor.TOP_LEFT,
            normalization =
                Normalization(
                    1.0f,
                    floatArrayOf(123.675f, 116.28f, 103.53f),
                    floatArrayOf(58.395f, 57.12f, 57.375f),
                ),
        )
    mapper =
        CoordinateMapper.of(
            photo.width,
            photo.height,
            SIDE,
            SIDE,
            ResizeMode.LETTERBOX,
            Anchor.TOP_LEFT,
        )

    setStatus("encoding the photo once…")
    val encodeMs =
        ImageProcessor(config).use { processor ->
          val input = processor.process(photo)
          val encoder = Module.load(encoderFile.absolutePath)
          val start = System.nanoTime()
          val outputs = encoder.forward(EValue.from(input))
          val ms = (System.nanoTime() - start) / 1e6
          // An output tensor's storage belongs to the Module that produced it. Holding the
          // EValue and destroying the encoder leaves it pointing at freed memory, and the next
          // decoder call segfaults with no Java exception to catch. Copy first.
          fun keep(index: Int): EValue {
            val t = outputs[index].toTensor()
            return EValue.from(Tensor.fromBlob(t.dataAsFloatArray, t.shape()))
          }
          embedding = keep(0)
          // MobileSAM's encoder emits one tensor; SAM 2.1 and EdgeTAM emit three. Reading the
          // count is enough to tell the two decoder contracts apart, so the same app runs either
          // family by swapping the two .pte files.
          if (outputs.size >= 3) {
            featS0 = keep(1)
            featS1 = keep(2)
            family = "SAM 2 family"
          }
          encoder.destroy()
          ms
        }
    decoder = Module.load(decoderFile.absolutePath)
    setStatus("$modelName · $family · encoder %.0f ms · tap the photo".format(encodeMs))
  }

  /** One foreground point. SAM also takes background points and boxes; this keeps to a tap. */
  private fun segment(sourceX: Float, sourceY: Float) {
    val model = decoder ?: return
    val embed = embedding ?: return
    if (busy) return
    busy = true
    thread {
      android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
      runCatching {
            val (mx, my) = mapper.toModelPoint(sourceX, sourceY)
            val s0 = featS0
            val s1 = featS1
            // The two families differ in prompt rank as well as in decoder arity: MobileSAM takes
            // [1,N,2], SAM 2 and EdgeTAM take [1,1,N,2].
            val pointShape =
                if (s0 != null) longArrayOf(1, 1, 1, 2) else longArrayOf(1, 1, 2)
            val labelShape = if (s0 != null) longArrayOf(1, 1, 1) else longArrayOf(1, 1)
            val points = EValue.from(Tensor.fromBlob(floatArrayOf(mx, my), pointShape))
            // 1 = foreground, 0 = background, -1 = padding. The label dtype differs between the
            // families: MobileSAM's decoder takes float labels, SAM 2 and EdgeTAM take int64.
            // Passing the wrong one aborts the process with `Abort message: 'ptr'` rather than
            // returning an error.
            val labels =
                if (s0 != null) EValue.from(Tensor.fromBlob(longArrayOf(1L), labelShape))
                else EValue.from(Tensor.fromBlob(floatArrayOf(1f), labelShape))

            val start = System.nanoTime()
            val outputs =
                if (s0 != null && s1 != null) model.forward(embed, s0, s1, points, labels)
                else model.forward(embed, points, labels)
            val ms = (System.nanoTime() - start) / 1e6

            val logits = outputs[0].toTensor().dataAsFloatArray
            val iou = outputs[1].toTensor().dataAsFloatArray
            // Three candidate masks; the head's own IoU estimate picks the one to show.
            var best = 0
            for (i in 1 until 3) if (iou[i] > iou[best]) best = i
            val plane = 256 * 256
            val chosen = logits.copyOfRange(best * plane, (best + 1) * plane)

            // Logits, so the threshold is 0 — which is 0.5 once the sigmoid is applied.
            val mask =
                SegmentationDecoder(applySigmoid = true).decode(chosen, 256, 256, mapper)
            val covered = mask.values.count { it > 0.5f } * 100f / mask.values.size
            runOnUiThread { view.setImageBitmap(tintWithMask(photo, mask)) }
            setStatus(
                "$modelName · mask %d of 3 · iou %.2f · decoder %.0f ms · %.0f%% of the frame"
                    .format(best + 1, iou[best], ms, covered))
            Log.i(TAG, "tap ($sourceX, $sourceY) -> model ($mx, $my), iou ${iou[best]}, ${ms}ms")
          }
          .onFailure {
            Log.e(TAG, "segment failed", it)
            setStatus("segment failed: ${it.message}")
          }
      busy = false
    }
  }

  private fun buildUi() {
    val root =
        LinearLayout(this).apply {
          orientation = LinearLayout.VERTICAL
          setBackgroundColor(BACKGROUND)
          // Leave room for the system status bar, which this window draws under.
          setPadding(dp(14), dp(44), dp(14), dp(14))
        }
    // The action bar lands below this layout rather than above it, which pushed the status line
    // -- the part carrying the measurements -- under the system status bar. Own the whole header.
    supportActionBar?.hide()
    root.addView(
        TextView(this).apply {
          text = "Tap to segment"
          setTextColor(Color.WHITE)
          textSize = 21f
          setTypeface(typeface, Typeface.BOLD)
        })
    root.addView(
        TextView(this).apply {
          text = "MobileSAM / SAM 2.1 / EdgeTAM · encoder once, decoder per tap"
          setTextColor(MUTED)
          textSize = 13f
          setPadding(0, dp(2), 0, dp(4))
        })
    status =
        TextView(this).apply {
          text = "starting…"
          setTextColor(ACCENT)
          textSize = 15f
          setTypeface(typeface, Typeface.BOLD)
          setPadding(0, 0, 0, dp(10))
        }
    root.addView(status)

    view =
        ImageView(this).apply {
          adjustViewBounds = true
          scaleType = ImageView.ScaleType.FIT_CENTER
          layoutParams =
              LinearLayout.LayoutParams(
                  ViewGroup.LayoutParams.MATCH_PARENT,
                  ViewGroup.LayoutParams.WRAP_CONTENT,
              )
          setOnTouchListener { v, event ->
            if (event.action == MotionEvent.ACTION_DOWN) {
              // FIT_CENTER letterboxes the bitmap inside the view, so the tap has to come back
              // through that transform before it means anything in image pixels.
              val drawable = (v as ImageView).drawable
              if (drawable != null) {
                val scale =
                    minOf(
                        v.width.toFloat() / drawable.intrinsicWidth,
                        v.height.toFloat() / drawable.intrinsicHeight,
                    )
                val padX = (v.width - drawable.intrinsicWidth * scale) / 2f
                val padY = (v.height - drawable.intrinsicHeight * scale) / 2f
                val x = (event.x - padX) / scale
                val y = (event.y - padY) / scale
                if (x >= 0 && y >= 0 && x < photo.width && y < photo.height) segment(x, y)
              }
              v.performClick()
            }
            true
          }
        }
    root.addView(view)
    setContentView(root)
  }

  private fun setStatus(text: String) {
    Log.i(TAG, text)
    runOnUiThread { status.text = text }
  }

  private fun loadAsset(name: String): Bitmap =
      assets.open(name).use {
        BitmapFactory.decodeStream(
            it,
            null,
            BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 },
        )
      } ?: error("cannot decode $name")

  private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()
}
