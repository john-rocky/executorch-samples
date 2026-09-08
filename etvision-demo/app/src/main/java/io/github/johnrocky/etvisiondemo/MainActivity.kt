package io.github.johnrocky.etvisiondemo

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import android.graphics.Bitmap.createBitmap
import io.github.johnrocky.etvision.ClipTokenizer
import io.github.johnrocky.etvision.CoordinateMapper
import io.github.johnrocky.etvision.DepthDecoder
import io.github.johnrocky.etvision.DetrDecoder
import io.github.johnrocky.etvision.MultiClassSegmentationDecoder
import io.github.johnrocky.etvision.ResizeMode
import io.github.johnrocky.etvision.HeadPoseDecoder
import io.github.johnrocky.etvision.ImageDecoder
import io.github.johnrocky.etvision.SegmentationDecoder
import io.github.johnrocky.etvision.cosineSimilarity
import io.github.johnrocky.etvision.android.applyAlpha
import io.github.johnrocky.etvision.android.drawDetections
import io.github.johnrocky.etvision.android.overlayLabels
import io.github.johnrocky.etvision.android.rgbaToBitmap
import io.github.johnrocky.etvision.android.tintWithMask
import io.github.johnrocky.etvision.android.toColorMappedBitmap
import java.io.File
import kotlin.concurrent.thread
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import org.pytorch.executorch.extension.image.ImageProcessor
import org.pytorch.executorch.extension.image.ImageProcessorConfig
import org.pytorch.executorch.extension.image.Normalization

private const val TAG = "ETVisionDemo"

private const val BACKGROUND = 0xFF101014.toInt()
private const val CARD = 0xFF1C1C22.toInt()
private const val ACCENT = 0xFF6FE3B4.toInt()
private const val MUTED = 0xFF9AA0A6.toInt()

/** XNNPACK worker threads. 0 lets the runtime choose. */
private val THREADS = System.getProperty("etvision.threads")?.toIntOrNull() ?: 6

/**
 * Runs converted ExecuTorch models end to end on device: ExecuTorch's ImageProcessor for
 * preprocessing, the model, then the executorch-vision decoders, then the drawn result.
 *
 * Models are read from the app's external files directory rather than bundled, so they can be
 * swapped with `adb push` without rebuilding.
 */
class MainActivity : AppCompatActivity() {

  private lateinit var column: LinearLayout
  private lateinit var runButton: Button
  private lateinit var status: TextView
  private val cards = mutableMapOf<String, Card>()

  private class Card(val root: LinearLayout, val timing: TextView, val image: ImageView)

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    column =
        LinearLayout(this).apply {
          orientation = LinearLayout.VERTICAL
          setBackgroundColor(BACKGROUND)
          setPadding(dp(16), dp(16), dp(16), dp(48))
        }
    setContentView(ScrollView(this).apply {
      setBackgroundColor(BACKGROUND)
      addView(column)
    })

    header()
    cards["detect"] = card("Object detection", "RT-DETRv2-S · fp16 · 640×640 → 300 queries × 80")
    cards["segment"] = card("Semantic segmentation", "PIDNet-S · fp16 · 1024×1024 → 19 × 128×128")
    cards["depth"] = card("Monocular depth", "Depth Anything V2-S · fp16 · 518×518 → 518×518")
    cards["matte"] = card("Portrait matting", "MODNet · fp16 · 512×512 → 512×512 alpha")
    cards["saliency"] = card("Salient object", "U²-Net · fp32 · 320×320 → 320×320 mask")
    cards["superres"] = card("Super resolution", "Real-ESRGAN x4v3 · fp16 · 128×128 → 512×512")
    cards["pose"] = card("Head pose", "6DRepNet · fp16 · 224×224 → 6D rotation")
    cards["clip"] = card("Zero-shot labels", "CLIP ViT-B/32 · fp16 · image + text towers")

    runButton.setOnClickListener { start() }
    start()
  }

  private fun start() {
    runButton.isEnabled = false
    runButton.text = "Running…"
    // Hold a foreground service for the duration: without it, sending the activity off screen
    // drops the process to the little cluster mid-run.
    InferenceService.start(this)
    thread {
      android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
      runCatching { runAll() }
          .onFailure {
            Log.e(TAG, "pipeline failed", it)
            setStatus("failed: ${it.message}")
          }
      InferenceService.stop(this)
      runOnUiThread {
        runButton.isEnabled = true
        runButton.text = "Run again"
      }
    }
  }

  private fun runAll() {
    val dir = getExternalFilesDir(null) ?: error("no external files dir")
    val street = loadAsset("street.jpg")
    val portrait = loadAsset("portrait.jpg")
    setStatus("XNNPACK · ${Build.MODEL} · arm64-v8a")

    detect(File(dir, "rtdetrv2.pte"), street)
    segment(File(dir, "pidnet.pte"), street)
    depth(File(dir, "depth.pte"), street)
    matte(File(dir, "modnet.pte"), portrait)
    saliency(File(dir, "u2net.pte"), portrait)
    superResolution(File(dir, "esrgan.pte"), street)
    headPose(File(dir, "headpose.pte"), portrait)
    zeroShot(dir, street)

    setStatus("XNNPACK · ${Build.MODEL} · arm64-v8a · all models done")
  }

  /** RT-DETRv2: 640x640, RGB/255 with no mean/std, sigmoid logits plus normalized cxcywh boxes. */
  private fun detect(model: File, source: Bitmap) {
    val key = "detect"
    if (!ready(key, model)) return
    val config =
        ImageProcessorConfig(
            targetWidth = 640,
            targetHeight = 640,
            normalization = Normalization.zeroToOne(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, THREADS)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val logits = run.value[0].toTensor().dataAsFloatArray
      val boxes = run.value[1].toTensor().dataAsFloatArray
      val post =
          timed {
            val mapper = mapperFor(source, config)
            DetrDecoder(scoreThreshold = 0.5f).decode(logits, boxes, mapper)
          }
      module.destroy()
      val drawn = drawDetections(source, post.value, COCO_LABELS)
      val names = post.value.take(4).joinToString(", ") { COCO_LABELS[it.classIndex] }
      finish(key, pre.ms, run.ms, post.ms, "${post.value.size} objects · $names", drawn)
    }
  }

  /** PIDNet: 1024x1024 in, 19-class logits at 128x128 out, so the labels upsample by 8. */
  private fun segment(model: File, source: Bitmap) {
    val key = "segment"
    if (!ready(key, model)) return
    val config =
        ImageProcessorConfig(
            targetWidth = 1024,
            targetHeight = 1024,
            normalization = Normalization.imagenet(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, THREADS)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val decoder = MultiClassSegmentationDecoder(numClasses = CITYSCAPES_LABELS.size)
      val post =
          timed {
            val labels = decoder.argmax(raw, 128, 128)
            val scaled = decoder.resizeLabels(labels, 128, 128, source.width, source.height)
            decoder.colorize(scaled, CITYSCAPES_PALETTE)
          }
      module.destroy()
      val blended = overlayLabels(source, post.value, alpha = 0.55f)
      finish(key, pre.ms, run.ms, post.ms, "19 classes · Cityscapes palette", blended)
    }
  }

  /** Depth Anything V2: relative inverse depth, so nearer is larger. */
  private fun depth(model: File, source: Bitmap) {
    val key = "depth"
    if (!ready(key, model)) return
    val config =
        ImageProcessorConfig(
            targetWidth = 518,
            targetHeight = 518,
            normalization = Normalization.imagenet(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, THREADS)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val post = timed { DepthDecoder().decode(raw, 518, 518, mapperFor(source, config)) }
      module.destroy()
      finish(key, pre.ms, run.ms, post.ms, "${post.value.width}×${post.value.height} map",
          post.value.toColorMappedBitmap())
    }
  }

  /** MODNet: RGB in [-1, 1]; the head already emits probabilities, so no sigmoid. */
  private fun matte(model: File, source: Bitmap) {
    val key = "matte"
    if (!ready(key, model)) return
    val config =
        ImageProcessorConfig(
            targetWidth = 512,
            targetHeight = 512,
            normalization =
                Normalization(
                    1f / 255f,
                    floatArrayOf(0.5f, 0.5f, 0.5f),
                    floatArrayOf(0.5f, 0.5f, 0.5f),
                ),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, THREADS)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val post =
          timed {
            SegmentationDecoder(applySigmoid = false).decode(raw, 512, 512, mapperFor(source, config))
          }
      module.destroy()
      val coverage = post.value.values.count { it > 0.5f } * 100f / (post.value.width * post.value.height)
      finish(key, pre.ms, run.ms, post.ms, "foreground %.0f%%".format(coverage),
          applyAlpha(source, post.value))
    }
  }


  /** U²-Net: 320x320 in, a single saliency channel already through a sigmoid. */
  private fun saliency(model: File, source: Bitmap) {
    val key = "saliency"
    if (!ready(key, model)) return
    val config =
        ImageProcessorConfig(
            targetWidth = 320,
            targetHeight = 320,
            normalization = Normalization.imagenet(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val module = Module.load(model.absolutePath)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val post =
          timed {
            // U²-Net's sigmoid output sits in a narrow band -- a fixed 0.5 threshold finds
            // nothing. The published recipe min-max normalizes first, and that is what makes the
            // mask usable.
            SegmentationDecoder(applySigmoid = false)
                .decode(raw, 320, 320, mapperFor(source, config))
                .normalized()
          }
      module.destroy()
      val covered = post.value.values.count { it > 0.5f } * 100f / post.value.values.size
      finish(key, pre.ms, run.ms, post.ms, "%.0f%% of the frame is salient".format(covered),
          tintWithMask(source, post.value))
    }
  }

  /**
   * Real-ESRGAN x4v3: a 128x128 tile in, 512x512 out. The head overshoots [0, 1] on high-contrast
   * edges, so the output is clamped rather than rescaled — rescaling would dim the whole tile to
   * accommodate one bright pixel.
   */
  private fun superResolution(model: File, source: Bitmap) {
    val key = "superres"
    if (!ready(key, model)) return
    // A real 128px region, so the 512px output is a genuine 4x upscale rather than a round trip
    // through a downscale.
    val side = 128
    val tile =
        createBitmap(source, (source.width - side) / 2, (source.height - side) / 2, side, side)
    val config =
        ImageProcessorConfig(
            targetWidth = 128,
            targetHeight = 128,
            normalization = Normalization.zeroToOne(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(tile) }
      val module = Module.load(model.absolutePath)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val post = timed { ImageDecoder.toRgba(raw, 512, 512) }
      module.destroy()
      runOnUiThread { cards[key]?.image?.setImageBitmap(rgbaToBitmap(post.value, 512, 512)) }
      finish(key, pre.ms, run.ms, post.ms, "128px crop → 512px, 4x",
          rgbaToBitmap(post.value, 512, 512))
    }
  }

  /**
   * 6DRepNet: 224x224 face crop in, a 6D rotation out. The model expects a face, not a scene, so
   * this uses a fixed box over the bundled portrait rather than pretending to detect one.
   */
  private fun headPose(model: File, source: Bitmap) {
    val key = "pose"
    if (!ready(key, model)) return
    val faceW = source.width / 2
    val face = createBitmap(source, source.width / 5, source.height / 40, faceW, faceW)
    val config =
        ImageProcessorConfig(
            targetWidth = 224,
            targetHeight = 224,
            normalization = Normalization.imagenet(),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(face) }
      val module = Module.load(model.absolutePath)
      val run = timed { module.forward(EValue.from(pre.value)) }
      val raw = run.value[0].toTensor().dataAsFloatArray
      val post = timed { HeadPoseDecoder.decode(raw) }
      module.destroy()
      val pose = post.value
      finish(key, pre.ms, run.ms, post.ms,
          "pitch %.0f°  yaw %.0f°  roll %.0f°".format(pose.pitch, pose.yaw, pose.roll), face)
    }
  }

  /**
   * CLIP zero-shot: encode the photo once, encode each candidate label once, rank by cosine.
   *
   * The text tower needs CLIP's own byte-pair tokenizer, which is why executorch-vision carries
   * one — without it the label set has to be embedded ahead of time on a host.
   */
  private fun zeroShot(dir: File, source: Bitmap) {
    val key = "clip"
    val imageModel = File(dir, "clip_image.pte")
    val textModel = File(dir, "clip_text.pte")
    val vocab = File(dir, "vocab.json")
    val merges = File(dir, "merges.txt")
    if (!imageModel.exists() || !textModel.exists() || !vocab.exists() || !merges.exists()) {
      runOnUiThread { cards[key]?.timing?.text = "clip_image.pte, clip_text.pte, vocab.json and merges.txt not pushed" }
      return
    }
    val labels =
        listOf(
            "a photo of a city street",
            "a photo of a beach",
            "a photo of a plate of food",
            "a photo of a dog",
            "a photo of a mountain",
        )
    val config =
        ImageProcessorConfig(
            targetWidth = 224,
            targetHeight = 224,
            // CLIP's own normalization, which is not ImageNet's.
            normalization =
                Normalization(
                    1f / 255f,
                    floatArrayOf(0.481f, 0.458f, 0.408f),
                    floatArrayOf(0.269f, 0.261f, 0.276f),
                ),
        )
    ImageProcessor(config).use { processor ->
      val pre = timed { processor.process(source) }
      val imageTower = Module.load(imageModel.absolutePath)
      val run = timed { imageTower.forward(EValue.from(pre.value)) }
      val imageEmbedding = run.value[0].toTensor().dataAsFloatArray
      imageTower.destroy()

      val post =
          timed {
            val tokenizer = ClipTokenizer.from(vocab.readText(), merges.readText())
            val textTower = Module.load(textModel.absolutePath)
            val scored =
                labels.map { label ->
                  val ids = tokenizer.encode(label)
                  val mask = tokenizer.attentionMask(ids)
                  val shape = longArrayOf(1, ids.size.toLong())
                  val outputs =
                      textTower.forward(
                          EValue.from(Tensor.fromBlob(ids.map { it.toLong() }.toLongArray(), shape)),
                          EValue.from(Tensor.fromBlob(mask.map { it.toLong() }.toLongArray(), shape)),
                      )
                  label to cosineSimilarity(imageEmbedding, outputs[0].toTensor().dataAsFloatArray)
                }
            textTower.destroy()
            scored.sortedByDescending { it.second }
          }
      val ranking = post.value.joinToString("\n") { "%.3f  %s".format(it.second, it.first) }
      finish(key, pre.ms, run.ms, post.ms, ranking, source)
    }
  }

  // ─── plumbing ───────────────────────────────────────────────────────────────

  private class Timed<T>(val value: T, val ms: Double)

  private fun <T> timed(block: () -> T): Timed<T> {
    val start = System.nanoTime()
    val value = block()
    return Timed(value, (System.nanoTime() - start) / 1e6)
  }

  private fun mapperFor(source: Bitmap, config: ImageProcessorConfig): CoordinateMapper =
      CoordinateMapper.of(
          source.width,
          source.height,
          config.targetWidth,
          config.targetHeight,
          ResizeMode.STRETCH,
      )

  private fun ready(key: String, model: File): Boolean {
    if (model.exists()) return true
    runOnUiThread { cards[key]?.timing?.text = "${model.name} not pushed" }
    Log.i(TAG, "skip $key: ${model.name} missing")
    return false
  }

  private fun finish(
      key: String,
      preMs: Double,
      runMs: Double,
      postMs: Double,
      detail: String,
      bitmap: Bitmap,
  ) {
    val line = "pre %.0f ms · infer %.0f ms · post %.0f ms".format(preMs, runMs, postMs)
    Log.i(TAG, "$key  $line  $detail")
    save(key, bitmap)
    runOnUiThread {
      cards[key]?.timing?.text = "$line\n$detail"
      cards[key]?.image?.setImageBitmap(bitmap)
    }
  }

  private fun header() {
    column.addView(
        TextView(this).apply {
          text = "ExecuTorch on device"
          setTextColor(Color.WHITE)
          textSize = 24f
          setTypeface(typeface, android.graphics.Typeface.BOLD)
        })
    column.addView(
        TextView(this).apply {
          text = "ImageProcessor → .pte → executorch-vision decoders"
          setTextColor(MUTED)
          textSize = 13f
          setPadding(0, dp(4), 0, dp(2))
        })
    status =
        TextView(this).apply {
          text = "starting…"
          setTextColor(ACCENT)
          textSize = 13f
          setPadding(0, 0, 0, dp(12))
        }
    column.addView(status)
    runButton =
        Button(this).apply {
          text = "Run"
          isAllCaps = false
        }
    column.addView(runButton)
  }

  private fun card(title: String, spec: String): Card {
    val root =
        LinearLayout(this).apply {
          orientation = LinearLayout.VERTICAL
          setBackgroundColor(CARD)
          setPadding(dp(12), dp(12), dp(12), dp(12))
          layoutParams =
              LinearLayout.LayoutParams(
                      ViewGroup.LayoutParams.MATCH_PARENT,
                      ViewGroup.LayoutParams.WRAP_CONTENT,
                  )
                  .apply { topMargin = dp(14) }
        }
    root.addView(
        TextView(this).apply {
          text = title
          setTextColor(Color.WHITE)
          textSize = 17f
          setTypeface(typeface, android.graphics.Typeface.BOLD)
        })
    root.addView(
        TextView(this).apply {
          text = spec
          setTextColor(MUTED)
          textSize = 12f
          setPadding(0, dp(2), 0, dp(6))
        })
    val timing =
        TextView(this).apply {
          text = "waiting"
          setTextColor(ACCENT)
          textSize = 12f
          setPadding(0, 0, 0, dp(8))
        }
    root.addView(timing)
    val image =
        ImageView(this).apply {
          adjustViewBounds = true
          scaleType = ImageView.ScaleType.FIT_CENTER
          layoutParams =
              LinearLayout.LayoutParams(
                  ViewGroup.LayoutParams.MATCH_PARENT,
                  ViewGroup.LayoutParams.WRAP_CONTENT,
              )
        }
    root.addView(image)
    column.addView(root)
    return Card(root, timing, image)
  }

  private fun setStatus(text: String) {
    Log.i(TAG, text)
    runOnUiThread { status.text = text }
  }

  private fun save(name: String, bitmap: Bitmap) {
    val dir = getExternalFilesDir(null) ?: return
    File(dir, "$name.png").outputStream().use {
      bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
    }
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
