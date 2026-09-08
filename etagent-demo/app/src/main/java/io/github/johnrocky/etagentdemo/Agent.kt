package io.github.johnrocky.etagentdemo

/**
 * A tool the agent can call: a name the model can emit, a description it sees, and the work.
 *
 * @property name What the model writes after `TOOL:`.
 * @property description One line shown to the model in the system prompt.
 * @property run Produces the observation text fed back into the conversation.
 */
class Tool(val name: String, val description: String, val run: () -> String)

/** One step of the loop, kept so the UI can show what the agent actually did. */
sealed class Step {
  data class Thought(val text: String) : Step()

  data class Call(val tool: String, val observation: String) : Step()

  data class Answer(val text: String) : Step()

  data class Failure(val reason: String) : Step()
}

/**
 * A tool-calling loop small enough for a 350M model to follow.
 *
 * The protocol is one line — `TOOL: name` — rather than JSON. A model this size emits malformed
 * JSON often enough that parsing it becomes the bug, and a single token of tool name is something
 * it can get right. Everything the model writes before the tool line is kept as its reasoning.
 *
 * The loop stops on the first answer, when no tool is named, or after [maxSteps] calls. A model
 * that keeps calling the same tool is the common failure, so a tool is only run once per run.
 *
 * @property tools Available tools, keyed by the name the model writes.
 * @property maxSteps Cap on tool calls per question.
 */
class Agent(private val tools: List<Tool>, private val maxSteps: Int = 3) {

  /**
   * @param question What the user asked.
   * @param generate Runs the model on a full prompt and returns its completion.
   * @param onStep Called as each step resolves, so a UI can show progress.
   */
  fun run(question: String, generate: (String) -> String, onStep: (Step) -> Unit): String {
    val used = HashSet<String>()
    val transcript = StringBuilder()
    transcript.append(systemPrompt()).append("\n\nQuestion: ").append(question).append("\n")

    repeat(maxSteps) {
      val reply = generate(transcript.toString()).trim()
      val call = parseToolCall(reply)
      val prose = reply.substringBefore("TOOL:").trim()

      if (call == null) {
        val answer = prose.ifEmpty { reply }
        onStep(Step.Answer(answer))
        return answer
      }
      if (prose.isNotEmpty()) onStep(Step.Thought(prose))

      val tool = tools.firstOrNull { it.name.equals(call, ignoreCase = true) }
      if (tool == null) {
        val reason = "asked for an unknown tool: $call"
        onStep(Step.Failure(reason))
        return reason
      }
      if (!used.add(tool.name)) {
        val answer = prose.ifEmpty { "(repeated ${tool.name})" }
        onStep(Step.Answer(answer))
        return answer
      }

      val observation = runCatching { tool.run() }.getOrElse { "tool failed: ${it.message}" }
      onStep(Step.Call(tool.name, observation))
      transcript
          .append("TOOL: ")
          .append(tool.name)
          .append("\nRESULT: ")
          .append(observation)
          .append("\n")
    }

    val closing = generate(transcript.append("Answer the question now.\n").toString()).trim()
    onStep(Step.Answer(closing))
    return closing
  }

  /**
   * Reads the tool the model wants.
   *
   * The documented form is `TOOL: name`, but a small model that has understood the task often
   * just writes the name on its own. Accepting a bare line that exactly matches a known tool
   * costs nothing and is the difference between the loop running and the loop reporting the tool
   * name as its final answer.
   */
  internal fun parseToolCall(reply: String): String? {
    Regex("TOOL:\\s*([A-Za-z_][A-Za-z0-9_]*)").find(reply)?.let {
      return it.groupValues[1]
    }
    for (line in reply.lineSequence()) {
      val bare = line.trim().trimEnd('.', ':')
      if (tools.any { it.name.equals(bare, ignoreCase = true) }) return bare
    }
    return null
  }

  private fun systemPrompt(): String = buildString {
    append("You inspect a photo using tools. To use one, write a line:\n")
    append("TOOL: <name>\n")
    append("Write nothing else on that line. Available tools:\n")
    for (tool in tools) append("- ${tool.name}: ${tool.description}\n")
    append("After a RESULT line appears, either call another tool or answer in one sentence.\n")
  }
}
