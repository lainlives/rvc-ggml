package com.rvcggml.app.native

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext

/**
 * Runs one native tool at a time and exposes its streamed output as Compose
 * state: [log] lines, the latest [status] line, a parsed [progress] percentage
 * and the exit code of the last run.
 */
class ToolRunner {
  private val _log = MutableStateFlow<List<String>>(emptyList())
  val log: StateFlow<List<String>> = _log

  private val _status = MutableStateFlow("Idle")
  val status: StateFlow<String> = _status

  private val _running = MutableStateFlow(false)
  val running: StateFlow<Boolean> = _running

  private val _progress = MutableStateFlow<Int?>(null)
  val progress: StateFlow<Int?> = _progress

  private val _lastExit = MutableStateFlow<Int?>(null)
  val lastExit: StateFlow<Int?> = _lastExit

  suspend fun run(tool: String, args: List<String>): Int = withContext(Dispatchers.IO) {
    _log.value = emptyList()
    _progress.value = null
    _lastExit.value = null
    _running.value = true
    _status.value = "Starting…"
    val code = try {
      RvcNative.runTool(tool, args.toTypedArray()) { line ->
        _status.value = line.take(140)
        parsePercent(line)?.let { _progress.value = it }
        _log.value = (_log.value + line).takeLast(500)
      }
    } catch (t: Throwable) {
      _log.value = _log.value + "error: ${t.message}"
      -1
    }
    _running.value = false
    _lastExit.value = code
    _status.value = if (code == 0) "Done" else "Failed (exit $code)"
    code
  }

  fun clear() {
    _log.value = emptyList()
    _status.value = "Idle"
    _lastExit.value = null
    _progress.value = null
  }

  private fun parsePercent(line: String): Int? {
    val match = PERCENT.find(line) ?: return null
    return match.groupValues[1].toIntOrNull()?.coerceIn(0, 100)
  }

  private companion object {
    val PERCENT = Regex("""(\d{1,3})\s*%""")
  }
}
