package com.rvcggml.app.data

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns

object FileUtils {
  /** DISPLAY_NAME for a SAF uri, or null when the provider does not expose one. */
  fun displayName(context: Context, uri: Uri): String? =
    context.contentResolver
      .query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
      ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }

  fun humanSize(bytes: Long): String = when {
    bytes >= 1L shl 30 -> "%.2f GiB".format(bytes.toDouble() / (1L shl 30))
    bytes >= 1L shl 20 -> "%.1f MiB".format(bytes.toDouble() / (1L shl 20))
    bytes >= 1L shl 10 -> "%.0f KiB".format(bytes.toDouble() / (1L shl 10))
    else -> "$bytes B"
  }

  fun formatTime(ms: Int): String {
    val totalSeconds = ms / 1000
    return "%d:%02d".format(totalSeconds / 60, totalSeconds % 60)
  }
}
