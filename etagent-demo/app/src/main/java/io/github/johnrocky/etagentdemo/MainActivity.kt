package io.github.johnrocky.etagentdemo

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import io.github.johnrocky.etvision.CoordinateMapper
import io.github.johnrocky.etvision.DepthDecoder
import io.github.johnrocky.etvision.DetrDecoder
import io.github.johnrocky.etvision.ResizeMode
import io.github.johnrocky.etvision.SegmentationDecoder
import io.github.johnrocky.etvision.android.drawDetections
import io.github.johnrocky.etvision.android.toColorMappedBitmap
import java.io.File
import kotlin.concurrent.thread
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.extension.image.ImageProcessor
import org.pytorch.executorch.extension.image.ImageProcessorConfig
import org.pytorch.executorch.extension.image.Normalization
import org.pytorch.executorch.extension.llm.LlmCallback
import org.pytorch.executorch.extension.llm.LlmGenerationConfig
import org.pytorch.executorch.extension.llm.LlmModule
import org.pytorch.executorch.extension.llm.LlmModuleConfig

private const val TAG = "ETAgentDemo"

private const val BACKGROUND = 0xFF101014.toInt()
private const val CARD = 0xFF1C1C22.toInt()
private const val TOOL_CARD = 0xFF172A24.toInt()
private const val ACCENT = 0xFF6FE3B4.toInt()
private const val MUTED = 0xFF9AA0A6.toInt()

/**
 * An on-device agent: a small language model decides which vision model to run, reads the result,
 * and answers. Everything runs locally through ExecuTorch — the LLM, the vision models, and the
 * pre- and post-processing around them.
 *
 * Models are read from the app's external files directory so they can be swapped with `adb push`.
 */
class MainActivity : AppCompatActivity() {

  private lateinit var column: LinearLayout
  private lateinit var scroll: ScrollView
  private lateinit var input: EditText
  private lateinit var send: Button
  private lateinit var status: TextView

  private var llm: LlmModule? = null
  private lateinit var photo: Bitmap
  private lateinit var dir: File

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
    llm?.close()
  }

  private fun load() {
    dir = getExternalFilesDir(null) ?: error("no external files dir")
    photo = loadAsset("street.jpg")
    runOnUiThread { addImage("the photo the agent can inspect", photo) }

    val model = File(dir, "model.pte")
    val tokenizer = File(dir, "tokenizer.json")
    if (!model.exists() || !tokenizer.exists()) {
      setStatus("push model.pte and tokenizer.json to ${dir.absolutePath}")
      return
    }
    setStatus("loading the language model…")
    llm =
        LlmModule(
            LlmModuleConfig.create()
                .modulePath(model.absolutePath)
                .tokenizerPath(tokenizer.absolutePath)
                .temperature(0.3f)
                // Defaults to "" upstream, which the runner then tries to open. Fixed in
                // pytorch/executorch#21835; passing null explicitly works on either version.
                .dataPath(null)
                .modelType(LlmModuleConfig.MODEL_TYPE_TEXT)
                .build())
    setStatus("ready · ${Build.MODEL} · ${tools().size} tools")
    runOnUiThread { send.isEnabled = true }

    val auto = File(dir, "autoprompt.txt")
    if (auto.exists()) {
      val prompt = auto.readText().trim()
      if (prompt.isNotEmpty()) ask(prompt)
    }
  }

  // ─── tools ──────────────────────────────────────────────────────────────────

  private fun tools(): List<Tool> =
      listOf(
          Tool("detect_objects", "lists the objects in the photo") { detectObjects() },
          Tool("estimate_depth", "reports how near or far the scene is") { estimateDepth() },
          Tool("find_people", "cuts people out of the photo and reports how much they cover") {
            findPeople()
          },
      )

  private fun detectObjects(): String {
    val model = File(dir, "rtdetrv2.pte")
    if (!model.exists()) return "the detector is not installed"
    val config =
        ImageProcessorConfig(
            targetWidth = 640,
            targetHeight = 640,
            normalization = Normalization.zeroToOne(),
        )
    ImageProcessor(config).use { processor ->
      val input = processor.process(photo)
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, 0)
      val outputs = module.forward(EValue.from(input))
      val detections =
          DetrDecoder(scoreThreshold = 0.5f)
              .decode(
                  outputs[0].toTensor().dataAsFloatArray,
                  outputs[1].toTensor().dataAsFloatArray,
                  mapperFor(config),
              )
      module.destroy()
      runOnUiThread { addImage("detect_objects", drawDetections(photo, detections, COCO_LABELS)) }
      if (detections.isEmpty()) return "nothing above the confidence threshold"
      val counts = detections.groupingBy { COCO_LABELS[it.classIndex] }.eachCount()
      return counts.entries.joinToString(", ") { "${it.value} ${it.key}" }
    }
  }

  private fun estimateDepth(): String {
    val model = File(dir, "depth.pte")
    if (!model.exists()) return "the depth model is not installed"
    val config =
        ImageProcessorConfig(
            targetWidth = 518,
            targetHeight = 518,
            normalization = Normalization.imagenet(),
        )
    ImageProcessor(config).use { processor ->
      val input = processor.process(photo)
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, 0)
      val outputs = module.forward(EValue.from(input))
      val depth =
          DepthDecoder().decode(outputs[0].toTensor().dataAsFloatArray, 518, 518, mapperFor(config))
      module.destroy()
      runOnUiThread { addImage("estimate_depth", depth.toColorMappedBitmap()) }
      // The model emits inverse depth, so a high mean means the scene sits close to the camera.
      val mean = depth.values.average()
      val near = depth.values.count { it > 0.7f } * 100f / depth.values.size
      return "the scene is %s, with %.0f%% of it in the near range"
          .format(if (mean > 0.5) "mostly close up" else "mostly distant", near)
    }
  }

  private fun findPeople(): String {
    val model = File(dir, "modnet.pte")
    if (!model.exists()) return "the matting model is not installed"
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
      val input = processor.process(photo)
      val module = Module.load(model.absolutePath, Module.LOAD_MODE_MMAP, 0)
      val outputs = module.forward(EValue.from(input))
      val matte =
          SegmentationDecoder(applySigmoid = false)
              .decode(outputs[0].toTensor().dataAsFloatArray, 512, 512, mapperFor(config))
      module.destroy()
      runOnUiThread { addImage("find_people", matte.toColorMappedBitmap()) }
      val coverage = matte.values.count { it > 0.5f } * 100f / matte.values.size
      return "the foreground subject covers %.0f%% of the frame".format(coverage)
    }
  }

  private fun mapperFor(config: ImageProcessorConfig): CoordinateMapper =
      CoordinateMapper.of(
          photo.width,
          photo.height,
          config.targetWidth,
          config.targetHeight,
          ResizeMode.STRETCH,
      )

  // ─── loop ───────────────────────────────────────────────────────────────────

  private fun ask(question: String) {
    val model = llm ?: return
    addCard("you asked", question, CARD)
    thread {
      android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
      val agent = Agent(tools())
      runCatching {
            agent.run(
                question,
                generate = { prompt -> generate(model, prompt) },
                onStep = { step ->
                  Log.i(TAG, "step $step")
                  when (step) {
                    is Step.Thought -> addCard("thinking", step.text, CARD)
                    is Step.Call -> addCard("ran ${step.tool}", step.observation, TOOL_CARD)
                    is Step.Answer -> addCard("answer", step.text, CARD)
                    is Step.Failure -> addCard("gave up", step.reason, CARD)
                  }
                },
            )
          }
          .onFailure { addCard("failed", it.message ?: "unknown", CARD) }
      runOnUiThread {
        send.isEnabled = true
        send.text = "Ask"
      }
    }
  }

  private fun generate(model: LlmModule, prompt: String): String {
    // Qwen3.5 is a reasoning model. Left to itself it opens <think> and can spend thousands of
    // tokens there, which for a tool-calling loop means the tool line never arrives. Pre-closing
    // an empty think block is what the reference template does for enable_thinking=false.
    val chat =
        "<|im_start|>user\n$prompt<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    val reply = StringBuilder()
    model.generate(
        chat,
        LlmGenerationConfig.create().maxNewTokens(64).temperature(0.3f).echo(false).build(),
        object : LlmCallback {
          override fun onResult(result: String) {
            // Strip the stop marker rather than dropping the chunk: a short reply arrives in one
            // piece that ends with it, and discarding the whole chunk loses the answer.
            reply.append(result)
          }
        },
    )
    val raw = reply.toString()
    Log.i(TAG, "raw reply: ${raw.take(300)}")
    return raw.substringBefore("<|im_end|>").trim()
  }

  // ─── ui ─────────────────────────────────────────────────────────────────────

  private fun buildUi() {
    column =
        LinearLayout(this).apply {
          orientation = LinearLayout.VERTICAL
          setBackgroundColor(BACKGROUND)
          setPadding(dp(14), dp(14), dp(14), dp(14))
        }
    column.addView(
        TextView(this).apply {
          text = "On-device vision agent"
          setTextColor(Color.WHITE)
          textSize = 21f
          setTypeface(typeface, Typeface.BOLD)
        })
    column.addView(
        TextView(this).apply {
          text = "Qwen3.5-0.8B picks a vision model, reads the result, answers"
          setTextColor(MUTED)
          textSize = 12f
          setPadding(0, dp(2), 0, dp(2))
        })
    status =
        TextView(this).apply {
          text = "starting…"
          setTextColor(ACCENT)
          textSize = 12f
          setPadding(0, 0, 0, dp(8))
        }
    column.addView(status)

    val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    input =
        EditText(this).apply {
          hint = "Ask about the photo"
          setTextColor(Color.WHITE)
          setHintTextColor(MUTED)
          textSize = 15f
          layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
    send =
        Button(this).apply {
          text = "Ask"
          isAllCaps = false
          isEnabled = false
          setOnClickListener {
            val question = input.text.toString().trim()
            if (question.isEmpty()) return@setOnClickListener
            input.setText("")
            isEnabled = false
            text = "…"
            ask(question)
          }
        }
    row.addView(input)
    row.addView(send)
    column.addView(row)

    // Keep the field from grabbing focus on launch, which pops the keyboard over the results.
    column.isFocusableInTouchMode = true
    scroll = ScrollView(this).apply {
      setBackgroundColor(BACKGROUND)
      addView(column)
    }
    setContentView(scroll)
  }

  private fun addCard(title: String, body: String, color: Int) {
    runOnUiThread {
      val card =
          LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(color)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            layoutParams =
                LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                    .apply { topMargin = dp(10) }
          }
      card.addView(
          TextView(this).apply {
            text = title
            setTextColor(ACCENT)
            textSize = 12f
            setTypeface(typeface, Typeface.BOLD)
          })
      card.addView(
          TextView(this).apply {
            text = body
            setTextColor(Color.WHITE)
            textSize = 15f
            setPadding(0, dp(4), 0, 0)
          })
      column.addView(card)
      scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }
  }

  private fun addImage(caption: String, bitmap: Bitmap) {
    runOnUiThread {
      column.addView(
          TextView(this).apply {
            text = caption
            setTextColor(MUTED)
            textSize = 12f
            setPadding(0, dp(10), 0, dp(2))
          })
      column.addView(
          ImageView(this).apply {
            setImageBitmap(bitmap)
            adjustViewBounds = true
            layoutParams =
                LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
          })
      scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }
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
