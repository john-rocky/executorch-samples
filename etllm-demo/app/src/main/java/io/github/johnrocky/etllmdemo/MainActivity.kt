package io.github.johnrocky.etllmdemo

import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import kotlin.concurrent.thread
import org.pytorch.executorch.extension.llm.LlmCallback
import org.pytorch.executorch.extension.llm.LlmGenerationConfig
import org.pytorch.executorch.extension.llm.LlmModule
import org.pytorch.executorch.extension.llm.LlmModuleConfig

private const val TAG = "ETLLMDemo"

private const val BACKGROUND = 0xFF101014.toInt()
private const val BUBBLE_USER = 0xFF23304A.toInt()
private const val BUBBLE_MODEL = 0xFF1C1C22.toInt()
private const val ACCENT = 0xFF6FE3B4.toInt()
private const val MUTED = 0xFF9AA0A6.toInt()

/**
 * A chat app over an ExecuTorch LLM, kept to the parts that decide whether it works:
 * the chat template, the streaming callback, and where the model comes from.
 *
 * The model and tokenizer are read from the app's external files directory rather than bundled, so
 * they can be swapped with `adb push` without rebuilding.
 */
class MainActivity : AppCompatActivity() {

  private lateinit var transcript: LinearLayout
  private lateinit var scroll: ScrollView
  private lateinit var input: EditText
  private lateinit var send: Button
  private lateinit var status: TextView

  private var module: LlmModule? = null
  private val history = StringBuilder()

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    buildUi()
    thread { load() }
  }

  override fun onDestroy() {
    super.onDestroy()
    module?.close()
  }

  private fun load() {
    val dir = getExternalFilesDir(null) ?: error("no external files dir")
    val model = File(dir, "model.pte")
    val tokenizer = File(dir, "tokenizer.json")
    if (!model.exists() || !tokenizer.exists()) {
      setStatus("push model.pte and tokenizer.json to ${dir.absolutePath}")
      return
    }
    setStatus("loading ${model.name} (${model.length() / 1024 / 1024} MB)…")
    val start = System.nanoTime()
    module =
        LlmModule(
            LlmModuleConfig.create()
                .modulePath(model.absolutePath)
                .tokenizerPath(tokenizer.absolutePath)
                .temperature(0.7f)
                // The builder defaults dataPath to "" rather than null, and the runner treats an
                // empty string as a real path — it then fails to mmap it and the whole load
                // aborts. Passing null explicitly is the workaround.
                .dataPath(null)
                .modelType(LlmModuleConfig.MODEL_TYPE_TEXT)
                .build())
    // The runner loads lazily on the first generate(). Calling load() here instead routes any
    // failure through a native exception path that aborts the process rather than returning.
    val ms = (System.nanoTime() - start) / 1e6
    setStatus("ready · ${Build.MODEL} · XNNPACK · loaded in %.0f ms".format(ms))
    runOnUiThread { send.isEnabled = true }

    // A prompt dropped next to the model runs itself, so the whole path can be exercised over
    // adb without touching the screen.
    val auto = File(dir, "autoprompt.txt")
    if (auto.exists()) {
      val prompt = auto.readText().trim()
      if (prompt.isNotEmpty()) runOnUiThread { ask(prompt) }
    }
  }

  private fun ask(prompt: String) {
    val llm = module ?: return
    addBubble(prompt, user = true)
    val answer = addBubble("", user = false)

    // LFM2.5 uses ChatML. Getting this wrong does not throw — the model just answers something
    // unrelated, which is a slow and confusing way to discover the bug.
    // Qwen3.5 is a reasoning model: left to itself it opens <think> and can spend thousands of
    // tokens there before answering. Pre-closing an empty think block is what the reference
    // template does for enable_thinking=false, and it is the difference between a 2-second answer
    // and a seven-minute one.
    history
        .append("<|im_start|>user\n")
        .append(prompt)
        .append("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    val turn = history.toString()

    thread {
      android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_DISPLAY)
      val reply = StringBuilder()
      val config =
          LlmGenerationConfig.create().maxNewTokens(256).temperature(0.7f).echo(false).build()
      llm.generate(
          turn,
          config,
          object : LlmCallback {
            override fun onResult(result: String) {
              // Strip the stop marker rather than dropping the chunk: a short reply can arrive in
              // one piece that ends with it, and discarding the whole chunk loses the answer.
              reply.append(result.substringBefore("<|im_end|>"))
              val shown = visible(reply.toString())
              runOnUiThread {
                answer.text = shown
                scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
              }
            }

            override fun onStats(stats: String) {
              Log.i(TAG, "stats $stats")
              setStatus(summarize(stats))
            }
          })
      Log.i(TAG, "reply: ${visible(reply.toString()).take(300)}")
      history.append(reply).append("<|im_end|>\n")
      runOnUiThread {
        send.isEnabled = true
        send.text = "Send"
      }
    }
  }

  /**
   * Qwen3.5 opens with a `<think>` block. Showing it raw buries the answer, and dropping the
   * partial block while it streams is what keeps the bubble from filling with reasoning the user
   * did not ask for.
   */
  private fun visible(text: String): String {
    val closed = text.substringAfter("</think>", missingDelimiterValue = "")
    if (closed.isNotEmpty()) return closed.trim()
    return if (text.contains("<think>")) "thinking…" else text
  }

  /** The runner reports JSON; the two numbers a viewer cares about are prefill and decode rate. */
  private fun summarize(stats: String): String {
    val prompt = number(stats, "prompt_eval_end_ms") - number(stats, "inference_start_ms")
    val total = number(stats, "inference_end_ms") - number(stats, "inference_start_ms")
    val generated = number(stats, "generated_token_count")
    if (total <= 0.0 || generated <= 0.0) return stats.take(90)
    val decode = generated / ((total - prompt) / 1000.0)
    return "prefill %.0f ms · %.0f tok/s decode · %.0f tokens".format(prompt, decode, generated)
  }

  private fun number(json: String, key: String): Double =
      Regex("\"$key\"\\s*:\\s*([0-9.]+)").find(json)?.groupValues?.get(1)?.toDoubleOrNull() ?: 0.0

  // ─── ui ─────────────────────────────────────────────────────────────────────

  private fun buildUi() {
    val root =
        LinearLayout(this).apply {
          orientation = LinearLayout.VERTICAL
          setBackgroundColor(BACKGROUND)
          setPadding(dp(12), dp(12), dp(12), dp(12))
        }
    root.addView(
        TextView(this).apply {
          text = "Qwen3.5-0.8B on device"
          setTextColor(Color.WHITE)
          textSize = 20f
          setTypeface(typeface, Typeface.BOLD)
        })
    status =
        TextView(this).apply {
          text = "starting…"
          setTextColor(ACCENT)
          textSize = 12f
          setPadding(0, dp(2), 0, dp(8))
        }
    root.addView(status)

    transcript = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    scroll =
        ScrollView(this).apply {
          addView(transcript)
          layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        }
    root.addView(scroll)

    val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    input =
        EditText(this).apply {
          hint = "Ask something"
          setTextColor(Color.WHITE)
          setHintTextColor(MUTED)
          textSize = 15f
          layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
    send =
        Button(this).apply {
          text = "Send"
          isAllCaps = false
          isEnabled = false
          setOnClickListener {
            val prompt = input.text.toString().trim()
            if (prompt.isEmpty()) return@setOnClickListener
            input.setText("")
            isEnabled = false
            text = "…"
            ask(prompt)
          }
        }
    row.addView(input)
    row.addView(send)
    root.addView(row)
    setContentView(root)
  }

  private fun addBubble(text: String, user: Boolean): TextView {
    val view =
        TextView(this).apply {
          this.text = text
          setTextColor(Color.WHITE)
          textSize = 15f
          setBackgroundColor(if (user) BUBBLE_USER else BUBBLE_MODEL)
          setPadding(dp(12), dp(10), dp(12), dp(10))
          layoutParams =
              LinearLayout.LayoutParams(
                      ViewGroup.LayoutParams.MATCH_PARENT,
                      ViewGroup.LayoutParams.WRAP_CONTENT,
                  )
                  .apply { topMargin = dp(8) }
        }
    runOnUiThread {
      transcript.addView(view)
      scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }
    return view
  }

  private fun setStatus(text: String) {
    Log.i(TAG, text)
    runOnUiThread { status.text = text }
  }

  private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()
}
