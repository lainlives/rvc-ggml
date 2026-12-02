package com.rvcggml.app.ui.convert

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.rvcggml.app.data.AppPaths
import com.rvcggml.app.data.ModelCategory
import com.rvcggml.app.data.ModelStore
import com.rvcggml.app.native.ToolRunner
import kotlinx.coroutines.launch
import java.io.File

/** State + command building for the one-shot "song cover" conversion. */
class ConvertViewModel(app: Application) : AndroidViewModel(app) {
  val runner = ToolRunner()

  var songFile by mutableStateOf<File?>(null)
  var voiceModel by mutableStateOf<File?>(null)
  var indexFile by mutableStateOf<File?>(null)
  var extractor by mutableStateOf<File?>(null)
  var f0Model by mutableStateOf<File?>(null)
  var outputFile by mutableStateOf<File?>(null)

  var pitch by mutableFloatStateOf(0f)
  var indexRate by mutableFloatStateOf(0.75f)
  var protect by mutableFloatStateOf(0f)
  var rmsMix by mutableFloatStateOf(0f)
  var autoPitch by mutableStateOf(false)
  var targetHz by mutableFloatStateOf(255f)
  var useGpu by mutableStateOf(false) // default CPU: ggml Vulkan crashes on some Android drivers (Adreno)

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

  fun run() {
    val song = songFile ?: return
    val voice = voiceModel ?: return
    val out = File(AppPaths.outputsDir(context), song.nameWithoutExtension + "_cover.wav")
    outputFile = out
    val args = buildList {
      add("--input"); add(song.absolutePath)
      add("--output"); add(out.absolutePath)
      add("--model"); add(voice.absolutePath)
      indexFile?.let {
        add("--index"); add(it.absolutePath)
        add("--index-rate"); add(indexRate.toString())
      }
      add("--pitch"); add(pitch.toInt().toString())
      add("--protect"); add(protect.toString())
      add("--rms-mix-rate"); add(rmsMix.toString())
      extractor?.let { add("--hubert"); add(it.absolutePath) }
      f0Model?.let { add("--rmvpe"); add(it.absolutePath) }
      add("--device"); add(if (useGpu) "0" else "99")
      if (autoPitch) {
        add("--proposed-pitch"); add("%.1f".format(targetHz))
      }
    }
    viewModelScope.launch { runner.run("infer", args) }
  }
}
