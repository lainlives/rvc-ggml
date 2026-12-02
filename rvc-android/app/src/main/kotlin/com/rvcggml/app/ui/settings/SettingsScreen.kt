package com.rvcggml.app.ui.settings

import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.rvcggml.app.data.AppPaths
import com.rvcggml.app.data.FileUtils
import com.rvcggml.app.data.ModelCategory
import com.rvcggml.app.data.ModelStore
import com.rvcggml.app.native.ToolRunner
import com.rvcggml.app.ui.components.LogConsole
import com.rvcggml.app.ui.components.RunningIndicator
import com.rvcggml.app.ui.components.SectionCard
import com.rvcggml.app.ui.components.rememberOpenDocuments
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun SettingsScreen(modifier: Modifier = Modifier) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val runner = remember { ToolRunner() }
  val running by runner.running.collectAsState()
  val status by runner.status.collectAsState()
  val progress by runner.progress.collectAsState()
  val log by runner.log.collectAsState()

  var refreshTick by remember { mutableIntStateOf(0) }
  var importCategory by remember { mutableStateOf<ModelCategory?>(null) }
  var manageCategory by remember { mutableStateOf<ModelCategory?>(null) }

  val pickModels = rememberOpenDocuments(arrayOf("*/*")) { uris ->
    val category = importCategory
    importCategory = null
    if (category != null && uris.isNotEmpty()) {
      scope.launch {
        withContext(Dispatchers.IO) {
          uris.forEach { ModelStore.import(context, category, it, FileUtils.displayName(context, it)) }
        }
        refreshTick++
      }
    }
  }

  Column(
    modifier = modifier.verticalScroll(rememberScrollState()),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    SectionCard("Model folders", Icons.Filled.FolderOpen) {
      refreshTick // re-read the folders when imports finish
      ModelCategory.entries.forEach { category ->
        val files = ModelStore.list(context, category)
        val bytes = files.sumOf { it.length() }
        Row(
          modifier = Modifier.fillMaxWidth(),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Column(Modifier.weight(1f)) {
            Text(category.label, style = MaterialTheme.typography.bodyMedium)
            Text(
              "${files.size} file(s) · ${FileUtils.humanSize(bytes)}",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          TextButton(onClick = { importCategory = category; pickModels() }) { Text("Import") }
          TextButton(
            onClick = { manageCategory = category },
            enabled = files.isNotEmpty(),
          ) { Text("Manage") }
        }
      }
      Text(
        "Stored under ${AppPaths.modelsDir(context)}",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }

    SectionCard("Native device check", Icons.Filled.Memory) {
      Button(
        onClick = { scope.launch { runner.run("infer", listOf("--list-devices")) } },
        enabled = !running,
        modifier = Modifier.fillMaxWidth(),
      ) { Text("Run device check") }
      RunningIndicator(status = status, progress = progress, running = running)
      LogConsole(lines = log, minHeight = 120)
    }

    SectionCard("Storage", Icons.Filled.Delete) {
      val outputs = AppPaths.outputsDir(context).listFiles()?.filter { it.isFile } ?: emptyList()
      Text(
        "Outputs: ${outputs.size} file(s) · ${FileUtils.humanSize(outputs.sumOf { it.length() })}",
        style = MaterialTheme.typography.bodyMedium,
      )
      TextButton(
        onClick = {
          outputs.forEach { it.delete() }
          refreshTick++
        },
        enabled = outputs.isNotEmpty(),
      ) { Text("Clear outputs") }
    }

    SectionCard("About", Icons.Filled.Info) {
      val versionName = remember {
        runCatching {
          context.packageManager.getPackageInfo(context.packageName, 0).versionName
        }.getOrNull() ?: "dev"
      }
      Text("RVC-GGML for Android $versionName", style = MaterialTheme.typography.bodyMedium)
      Text(
        "ABIs: ${Build.SUPPORTED_ABIS.joinToString()}",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      Text(
        "The native build compiles in Vulkan (real devices) and falls back to the CPU " +
          "backend when no Vulkan device is present (most emulators).",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }

  manageCategory?.let { category ->
    ModelManagerDialog(
      category = category,
      files = ModelStore.list(context, category),
      onDelete = { file ->
        scope.launch {
          withContext(Dispatchers.IO) { ModelStore.delete(file) }
          refreshTick++
        }
      },
      onImport = {
        importCategory = category
        pickModels()
      },
      onDismiss = { manageCategory = null },
    )
  }
}

/** Lists the imported files of one category with per-file delete actions. */
@Composable
private fun ModelManagerDialog(
  category: ModelCategory,
  files: List<java.io.File>,
  onDelete: (java.io.File) -> Unit,
  onImport: () -> Unit,
  onDismiss: () -> Unit,
) {
  AlertDialog(
    onDismissRequest = onDismiss,
    title = { Text(category.label) },
    text = {
      if (files.isEmpty()) {
        Text("No files imported yet.")
      } else {
        Column(
          modifier = Modifier
            .fillMaxWidth()
            .heightIn(max = 420.dp)
            .verticalScroll(rememberScrollState()),
          verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
          files.forEach { file ->
            Row(verticalAlignment = Alignment.CenterVertically) {
              Column(Modifier.weight(1f)) {
                Text(
                  file.name,
                  style = MaterialTheme.typography.bodyMedium,
                  maxLines = 1,
                  overflow = TextOverflow.Ellipsis,
                )
                Text(
                  FileUtils.humanSize(file.length()),
                  style = MaterialTheme.typography.bodySmall,
                  color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
              }
              IconButton(onClick = { onDelete(file) }) {
                Icon(
                  Icons.Filled.Delete,
                  contentDescription = "Delete ${file.name}",
                  tint = MaterialTheme.colorScheme.error,
                )
              }
            }
          }
        }
      }
    },
    confirmButton = { TextButton(onClick = onImport) { Text("Import…") } },
    dismissButton = { TextButton(onClick = onDismiss) { Text("Close") } },
  )
}
