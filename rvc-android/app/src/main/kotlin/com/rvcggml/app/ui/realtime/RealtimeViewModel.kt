package com.rvcggml.app.ui.realtime

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import com.rvcggml.app.audio.RealtimeEngine
import com.rvcggml.app.data.ModelCategory
import com.rvcggml.app.data.ModelStore
import java.io.File

/** Settings + lifecycle for the real-time streaming engine. */
class RealtimeViewModel(app: Application) : AndroidViewModel(app) {
  val engine = RealtimeEngine(app)

  // Models
  var voiceModel by mutableStateOf<File?>(null)
  var indexFile by mutableStateOf<File?>(null)
  var extractor by mutableStateOf<File?>(null)
  var f0Model by mutableStateOf<File?>(null)

  // RVC parameters
  var pitch by mutableFloatStateOf(0f)
  var indexRate by mutableFloatStateOf(0.75f)
  var protect by mutableFloatStateOf(0f)
  var rmsMix by mutableFloatStateOf(0f)
  var sid by mutableIntStateOf(0)
  var autoPitch by mutableStateOf(false)
  var targetHz by mutableFloatStateOf(255f)
  var useGpu by mutableStateOf(false) // CPU default: Adreno rejects ggml's matmul pipelines

  // Streaming parameters
  var chunkMs by mutableIntStateOf(200)
  var contextMs by mutableIntStateOf(500)
  var crossfadeMs by mutableIntStateOf(20)
  var source by mutableStateOf(RealtimeEngine.InputSource.MIC)
  var route by mutableStateOf(RealtimeEngine.Route.EARPIECE)
  var bypass by mutableStateOf(false)

  val running: Boolean get() = engine.isRunning

  private val context: Application get() = getApplication()

  fun refreshModels() {
    val voices = ModelStore.list(context, ModelCategory.VOICE)
    val indexes = ModelStore.list(context, ModelCategory.INDEX)
    val extractors = ModelStore.list(context, ModelCategory.EXTRACTORS)
    val f0s = ModelStore.list(context, ModelCategory.F0)
    if (voiceModel == null || voiceModel !in voices) voiceModel = voices.firstOrNull()
    if (indexFile == null || indexFile !in indexes) indexFile = indexes.firstOrNull()
    if (extractor == null || extractor !in extractors) extractor = extractors.firstOrNull()
    if (f0Model == null || f0Model !in f0s) f0Model = f0s.firstOrNull()
  }

  /** True when everything needed for the current mode is selected. */
  fun ready(): Boolean =
    bypass || (voiceModel != null && extractor != null && f0Model != null)

  fun start() {
    if (running || !ready()) {
      return
    }
    engine.start(
      RealtimeEngine.Config(
        voicePath = voiceModel?.absolutePath ?: "",
        hubertPath = extractor?.absolutePath ?: "",
        rmvpePath = f0Model?.absolutePath ?: "",
        indexPath = indexFile?.absolutePath,
        device = if (useGpu) 0 else 99,
        pitch = pitch.toInt(),
        indexRate = indexRate,
        protect = protect,
        rmsMix = rmsMix,
        sid = sid,
        autoPitch = autoPitch,
        targetHz = targetHz,
        chunkMs = chunkMs,
        contextMs = contextMs,
        crossfadeMs = crossfadeMs,
        source = source.value,
        route = route,
        bypass = bypass,
      ),
    )
  }

  fun stop() = engine.stop()

  fun toggle() {
    if (running) {
      stop()
    } else {
      start()
    }
  }

  override fun onCleared() {
    engine.close()
  }
}
