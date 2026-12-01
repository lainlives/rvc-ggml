package com.rvcggml.app.audio

import android.media.MediaPlayer
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File

/** Minimal MediaPlayer wrapper shared by the screens (one player at a time). */
class PlayerController(private val scope: CoroutineScope) : Closeable {
  private var player: MediaPlayer? = null
  private var generation = 0
  private var ticker: Job? = null

  private val _loadedPath = MutableStateFlow<String?>(null)
  val loadedPath: StateFlow<String?> = _loadedPath

  private val _playing = MutableStateFlow(false)
  val playing: StateFlow<Boolean> = _playing

  private val _durationMs = MutableStateFlow(0)
  val durationMs: StateFlow<Int> = _durationMs

  private val _positionMs = MutableStateFlow(0)
  val positionMs: StateFlow<Int> = _positionMs

  fun load(file: File) {
    release()
    val token = ++generation
    _loadedPath.value = file.absolutePath
    scope.launch(Dispatchers.IO) {
      try {
        val mp = MediaPlayer()
        mp.setDataSource(file.absolutePath)
        mp.prepare()
        if (token != generation) {
          mp.release()
          return@launch
        }
        mp.setOnCompletionListener {
          _playing.value = false
          _positionMs.value = 0
        }
        withContext(Dispatchers.Main) {
          player = mp
          _durationMs.value = mp.duration.coerceAtLeast(0)
          _positionMs.value = 0
          _playing.value = false
        }
        startTicker(token)
      } catch (t: Throwable) {
        if (token == generation) {
          _loadedPath.value = null
        }
      }
    }
  }

  fun toggle() {
    val mp = player ?: return
    runCatching {
      if (mp.isPlaying) {
        mp.pause()
      } else {
        mp.start()
      }
    }
    _playing.value = runCatching { mp.isPlaying }.getOrDefault(false)
  }

  fun stop() {
    player?.let { mp ->
      runCatching {
        mp.pause()
        mp.seekTo(0)
      }
    }
    _playing.value = false
    _positionMs.value = 0
  }

  fun seekTo(fraction: Float) {
    val mp = player ?: return
    val duration = runCatching { mp.duration }.getOrDefault(0)
    val target = (duration * fraction.coerceIn(0f, 1f)).toInt()
    runCatching { mp.seekTo(target) }
    _positionMs.value = target
  }

  private fun startTicker(token: Int) {
    ticker?.cancel()
    ticker = scope.launch {
      while (isActive && token == generation) {
        player?.let { mp ->
          _positionMs.value = runCatching { mp.currentPosition }.getOrDefault(0)
        }
        delay(250)
      }
    }
  }

  fun release() {
    generation++
    ticker?.cancel()
    ticker = null
    player?.let { runCatching { it.release() } }
    player = null
    _loadedPath.value = null
    _playing.value = false
    _durationMs.value = 0
    _positionMs.value = 0
  }

  override fun close() = release()
}
