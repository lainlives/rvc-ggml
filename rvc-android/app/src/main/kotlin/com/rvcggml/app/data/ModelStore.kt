package com.rvcggml.app.data

import android.content.Context
import android.net.Uri
import java.io.File

/** Imports model files (SAF) into the app-private model tree. */
object ModelStore {
  fun list(context: Context, category: ModelCategory): List<File> =
    AppPaths.modelCategoryDir(context, category)
      .listFiles { file -> file.isFile && file.name.endsWith(".gguf") }
      ?.sortedBy { it.name.lowercase() }
      ?: emptyList()

  /** Copies a picked document into the category folder; returns the stored file. */
  fun import(context: Context, category: ModelCategory, uri: Uri, displayName: String?): File {
    val name = sanitizeName(displayName ?: uri.lastPathSegment ?: "model.gguf")
    val target = File(AppPaths.modelCategoryDir(context, category), name)
    context.contentResolver.openInputStream(uri).use { input ->
      requireNotNull(input) { "cannot open $uri" }
      target.outputStream().use { output -> input.copyTo(output) }
    }
    return target
  }

  fun delete(file: File): Boolean = file.delete()

  /** Copies a user-picked audio file into the scratch dir so tools get a real path. */
  fun importScratch(context: Context, uri: Uri, displayName: String?): File {
    val name = sanitizeName(displayName ?: uri.lastPathSegment ?: "input.wav", fallbackExtension = true)
    val target = File(AppPaths.scratchDir(context), name)
    context.contentResolver.openInputStream(uri).use { input ->
      requireNotNull(input) { "cannot open $uri" }
      target.outputStream().use { output -> input.copyTo(output) }
    }
    return target
  }

  private fun sanitizeName(raw: String, fallbackExtension: Boolean = false): String {
    var name = raw.substringAfterLast('/').substringAfterLast(':')
    if (name.isBlank()) {
      name = "file"
    }
    if (fallbackExtension && !name.contains('.')) {
      name = "$name.wav"
    }
    return name
  }
}
