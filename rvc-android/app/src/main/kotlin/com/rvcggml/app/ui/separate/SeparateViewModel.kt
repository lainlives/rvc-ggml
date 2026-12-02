package com.rvcggml.app.ui.separate

import android.app.Application
import androidx.compose.runtime.getValue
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

/** State + command building for Roformer separation. */
class SeparateViewModel(app: Application) : AndroidViewModel(app) {
  val runner = ToolRunner()

  var inputFile by mutableStateOf<File?>(null)
  var model by mutableStateOf<File?>(null)
  var useGpu by mutableStateOf(false) // CPU default: Adreno rejects ggml's matmul pipelines
  var outputs by mutableStateOf<List<File>>(emptyList())

  private val context: Application get() = getApplication()

  fun refreshModels() {
    val models = ModelStore.list(context, ModelCategory.ROFORMERS)
    if (model == null || model !in models) {
      model = models.firstOrNull()
    }
  }

  fun run() {
    val input = inputFile ?: return
    val separator = model ?: return
    val base = File(AppPaths.outputsDir(context), input.nameWithoutExtension + "_sep.wav")
    deleteOutputs(base)
    outputs = emptyList()
    val args = listOf(
      separator.absolutePath,
      input.absolutePath,
      base.absolutePath,
      "--device", if (useGpu) "gpu" else "cpu",
    )
    viewModelScope.launch {
      val code = runner.run("sep", args)
      if (code == 0) {
        outputs = collectOutputs(base)
      }
    }
  }

  private fun deleteOutputs(base: File) {
    collectOutputs(base).forEach { it.delete() }
  }

  /** rvc-sep writes <base> for single-stem models and <base>_stem_N for multiple. */
  private fun collectOutputs(base: File): List<File> {
    val dir = base.parentFile ?: return emptyList()
    val name = base.nameWithoutExtension
    val candidates = listOf(
      File(dir, "${name}_stem_0.wav"),
      File(dir, "${name}_stem_1.wav"),
      base,
    )
    return candidates.filter { it.exists() }
  }
}
