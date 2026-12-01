package com.rvcggml.app.data

import android.content.Context
import java.io.File

/** App-private storage layout: models, generated outputs and scratch files. */
object AppPaths {
  fun modelsDir(context: Context): File = File(context.filesDir, "models").apply { mkdirs() }

  fun modelCategoryDir(context: Context, category: ModelCategory): File =
    File(modelsDir(context), category.folder).apply { mkdirs() }

  fun outputsDir(context: Context): File = File(context.filesDir, "outputs").apply { mkdirs() }

  fun scratchDir(context: Context): File = File(context.cacheDir, "rvc").apply { mkdirs() }
}

/** Model folders mirror the desktop layout (models/&lt;category&gt;/name.gguf). */
enum class ModelCategory(val folder: String, val label: String) {
  VOICE("voice", "Voice models"),
  INDEX("index", "Retrieval indexes"),
  EXTRACTORS("extractors", "Feature extractors"),
  F0("f0", "F0 extractors"),
  ROFORMERS("roformers", "Roformer separators"),
}
