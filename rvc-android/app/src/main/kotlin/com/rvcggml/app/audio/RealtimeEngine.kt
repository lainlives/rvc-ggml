package com.rvcggml.app.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import com.rvcggml.app.native.RvcRealtime
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.Closeable
import kotlin.math.max
import kotlin.math.min

/**
 * Real-time capture -> convert -> playback loop.
 *
 * Capture produces 16 kHz mono floats at a fixed small block size; a worker
 * thread collects `chunkMs` of audio, runs the native streaming converter and
 * writes the result to a streaming AudioTrack (blocking writes pace the loop).
 * If processing is slower than real time the input ring drops the oldest audio
 * and reports an overrun.
 */
class RealtimeEngine(private val context: Context) : Closeable {

  enum class Route(val label: String) {
    SPEAKER("Speaker"),
    EARPIECE("Earpiece / headphone"),
  }

  enum class InputSource(val label: String, val value: Int) {
    MIC("Microphone", MediaRecorder.AudioSource.MIC),
    VOICE_RECOGNITION("Voice recognition", MediaRecorder.AudioSource.VOICE_RECOGNITION),
    UNPROCESSED("Unprocessed", MediaRecorder.AudioSource.UNPROCESSED),
    CAMCORDER("Camcorder", MediaRecorder.AudioSource.CAMCORDER),
    VOICE_UPLINK("Voice uplink (call TX, priv-app)", MediaRecorder.AudioSource.VOICE_UPLINK),
    VOICE_CALL("Voice call (priv-app)", MediaRecorder.AudioSource.VOICE_CALL),
  }

  data class Config(
    val voicePath: String,
    val hubertPath: String,
    val rmvpePath: String,
    val indexPath: String?,
    val device: Int,
    val pitch: Int,
    val indexRate: Float,
    val protect: Float,
    val rmsMix: Float,
    val sid: Int,
    val autoPitch: Boolean,
    val targetHz: Float,
    val chunkMs: Int,
    val contextMs: Int,
    val crossfadeMs: Int,
    val source: Int,
    val route: Route,
    val bypass: Boolean,
  )

  data class Stats(
    val running: Boolean = false,
    val chunkMs: Int = 0,
    val sampleRate: Int = 0,
    val latencyMs: Int = 0,
    val rmsIn: Float = 0f,
    val rmsOut: Float = 0f,
    val overruns: Long = 0,
    val processMs: Float = 0f,
    val realtimeRatio: Float = 0f,
    val message: String = "Idle",
  )

  private val _stats = MutableStateFlow(Stats())
  val stats: StateFlow<Stats> = _stats

  private val _log = MutableStateFlow<List<String>>(emptyList())
  val log: StateFlow<List<String>> = _log

  private var handle = 0L
  private var config: Config? = null
  private var capture: AudioRecord? = null
  private var playback: AudioTrack? = null
  private var captureThread: Thread? = null
  private var workerThread: Thread? = null
  private val ring = FloatRing(16000 * 4) // 4 s of 16 kHz audio
  @Volatile private var running = false
  @Volatile private var overruns = 0L

  val isRunning: Boolean get() = running

  fun start(config: Config) {
    stop()
    this.config = config
    val inputRate = 16_000
    val blockSamples = inputRate / 100 // 10 ms blocks

    val chunkSamples = max(blockSamples, config.chunkMs * inputRate / 1000)

    // ---- native converter (skipped in bypass/monitor mode) -----------------
    var outputRate = inputRate
    if (!config.bypass) {
      val created = RvcRealtime.nativeCreate(
        config.voicePath,
        config.hubertPath,
        config.rmvpePath,
        config.indexPath ?: "",
        config.device,
        config.pitch,
        config.indexRate,
        config.protect,
        config.rmsMix,
        config.sid,
        config.autoPitch,
        config.targetHz,
        config.contextMs,
        config.crossfadeMs,
      )
      if (created == 0L) {
        fail("model load failed (see logcat: adb logcat -s rvc-jni)")
        return
      }
      handle = created
      outputRate = RvcRealtime.nativeSampleRate(created).takeIf { it > 0 } ?: 32000
      appendLog("converter ready: ${outputRate} Hz output, chunk ${config.chunkMs} ms, " +
        "context ${config.contextMs} ms, crossfade ${config.crossfadeMs} ms")
    } else {
      appendLog("bypass enabled: capture -> playback without conversion")
    }

    // ---- capture -----------------------------------------------------------
    val minRec = AudioRecord.getMinBufferSize(
      inputRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT,
    )
    if (minRec <= 0) {
      fail("16 kHz capture is not supported by this device")
      return
    }
    val recorder = try {
      AudioRecord(
        config.source,
        inputRate,
        AudioFormat.CHANNEL_IN_MONO,
        AudioFormat.ENCODING_PCM_FLOAT,
        max(minRec * 2, inputRate / 2),
      )
    } catch (t: Throwable) {
      fail("AudioRecord failed: ${t.message}")
      return
    }
    if (recorder.state != AudioRecord.STATE_INITIALIZED) {
      recorder.release()
      fail("capture source ${config.source} is not permitted on this build")
      return
    }

    // ---- playback ----------------------------------------------------------
    val minTrack = AudioTrack.getMinBufferSize(
      outputRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT,
    )
    val track = try {
      AudioTrack.Builder()
        .setAudioAttributes(
          AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build(),
        )
        .setAudioFormat(
          AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
            .setSampleRate(outputRate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .build(),
        )
        .setBufferSizeInBytes(max(minTrack * 2, outputRate * config.chunkMs / 1000 * 4))
        .setTransferMode(AudioTrack.MODE_STREAM)
        .build()
    } catch (t: Throwable) {
      recorder.release()
      fail("AudioTrack failed (${outputRate} Hz): ${t.message}")
      return
    }

    applyRoute(config.route)

    capture = recorder
    playback = track
    ring.clear()
    running = true
    recorder.startRecording()
    track.play()

    captureThread = Thread({ captureLoop(recorder, blockSamples) }, "rvc-capture").apply {
      priority = Thread.MAX_PRIORITY
      start()
    }
    workerThread = Thread({ workerLoop(chunkSamples, outputRate) }, "rvc-convert").apply {
      priority = Thread.NORM_PRIORITY + 2
      start()
    }
    _stats.value = Stats(
      running = true,
      chunkMs = config.chunkMs,
      sampleRate = outputRate,
      latencyMs = config.chunkMs + config.contextMs,
      message = if (config.bypass) "Monitoring (bypass)" else "Running",
    )
  }

  private fun captureLoop(recorder: AudioRecord, blockSamples: Int) {
    val block = FloatArray(blockSamples)
    while (running) {
      val read = try {
        recorder.read(block, 0, blockSamples, AudioRecord.READ_BLOCKING)
      } catch (t: Throwable) {
        appendLog("capture error: ${t.message}")
        break
      }
      if (read > 0) {
        overruns += ring.write(block, read)
      }
    }
  }

  private fun workerLoop(chunkSamples: Int, outputRate: Int) {
    val chunk = FloatArray(chunkSamples)
    var lastStats = 0L
    var processAccumMs = 0.0
    var chunkCount = 0
    while (running) {
      if (ring.available() < chunkSamples) {
        Thread.sleep(2)
        continue
      }
      ring.read(chunk, chunkSamples)

      val started = System.nanoTime()
      val output: FloatArray = if (config?.bypass == true) {
        chunk
      } else {
        try {
          RvcRealtime.nativeProcess(handle, chunk)
        } catch (t: Throwable) {
          appendLog("convert error: ${t.message}")
          FloatArray(0)
        }
      }
      val elapsedMs = (System.nanoTime() - started) / 1_000_000.0
      processAccumMs += elapsedMs
      chunkCount++

      if (output.isNotEmpty()) {
        // Bypass path is 16 kHz; converted audio is already at the model rate.
        try {
          playback?.write(output, 0, output.size, AudioTrack.WRITE_BLOCKING)
        } catch (t: Throwable) {
          appendLog("playback error: ${t.message}")
          break
        }
      }

      val now = System.currentTimeMillis()
      if (now - lastStats >= 200) {
        lastStats = now
        val cfg = config ?: continue
        val ratio = if (chunkCount > 0) {
          processAccumMs.toFloat() / (chunkCount * cfg.chunkMs)
        } else {
          0f
        }
        _stats.value = _stats.value.copy(
          rmsIn = rms(chunk),
          rmsOut = if (output.isNotEmpty()) rms(output) else 0f,
          overruns = overruns,
          processMs = (processAccumMs / max(1, chunkCount)).toFloat(),
          realtimeRatio = ratio,
          sampleRate = outputRate,
        )
        processAccumMs = 0.0
        chunkCount = 0
      }
    }
  }

  fun stop() {
    if (!running && capture == null && playback == null && handle == 0L) {
      return
    }
    running = false
    captureThread?.let { runCatching { it.join(500) } }
    workerThread?.let { runCatching { it.join(500) } }
    captureThread = null
    workerThread = null

    capture?.let { rec ->
      runCatching { rec.stop() }
      runCatching { rec.release() }
    }
    capture = null
    playback?.let { track ->
      runCatching { track.stop() }
      runCatching { track.release() }
    }
    playback = null

    if (handle != 0L) {
      runCatching { RvcRealtime.nativeDestroy(handle) }
      handle = 0L
    }
    ring.clear()
    _stats.value = _stats.value.copy(running = false, message = "Stopped")
  }

  /** Applies the output route (speaker vs earpiece/headset) in call mode. */
  private fun applyRoute(route: Route) {
    val manager = context.getSystemService(AudioManager::class.java) ?: return
    runCatching {
      // Communication mode makes the routing APIs effective and is also what the
      // call-capture sources expect.
      manager.mode = AudioManager.MODE_IN_COMMUNICATION
      @Suppress("DEPRECATION")
      manager.isSpeakerphoneOn = route == Route.SPEAKER
    }
  }

  private fun rms(samples: FloatArray): Float {
    if (samples.isEmpty()) {
      return 0f
    }
    var sum = 0.0
    for (s in samples) {
      sum += s.toDouble() * s
    }
    return kotlin.math.sqrt(sum / samples.size).toFloat()
  }

  private fun appendLog(line: String) {
    _log.value = (_log.value + line).takeLast(200)
  }

  private fun fail(message: String) {
    appendLog(message)
    _stats.value = _stats.value.copy(running = false, message = message)
    stop()
  }

  override fun close() = stop()

  /** Single-producer / single-consumer float ring buffer (drops oldest on overflow). */
  private class FloatRing(private val capacity: Int) {
    private val buffer = FloatArray(capacity)
    private var head = 0
    private var size = 0

    @Synchronized
    fun write(source: FloatArray, count: Int): Int {
      val n = min(count, source.size)
      var dropped = 0
      if (n > capacity) {
        // Keep only the newest `capacity` samples.
        System.arraycopy(source, n - capacity, buffer, 0, capacity)
        head = 0
        size = capacity
        return n - capacity
      }
      if (size + n > capacity) {
        dropped = size + n - capacity
        head = (head + dropped) % capacity
        size -= dropped
      }
      val tail = (head + size) % capacity
      val first = min(n, capacity - tail)
      System.arraycopy(source, 0, buffer, tail, first)
      if (first < n) {
        System.arraycopy(source, first, buffer, 0, n - first)
      }
      size += n
      return dropped
    }

    @Synchronized
    fun read(destination: FloatArray, count: Int): Int {
      val n = min(count, size)
      val first = min(n, capacity - head)
      System.arraycopy(buffer, head, destination, 0, first)
      if (first < n) {
        System.arraycopy(buffer, 0, destination, first, n - first)
      }
      head = (head + n) % capacity
      size -= n
      return n
    }

    @Synchronized
    fun available(): Int = size

    @Synchronized
    fun clear() {
      head = 0
      size = 0
    }
  }
}
