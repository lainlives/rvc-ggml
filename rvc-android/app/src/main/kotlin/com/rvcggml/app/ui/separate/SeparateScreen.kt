package com.rvcggml.app.ui.separate

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.CallSplit
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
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
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.rvcggml.app.audio.PlayerController
import com.rvcggml.app.data.FileUtils
import com.rvcggml.app.data.ModelCategory
import com.rvcggml.app.data.ModelStore
import com.rvcggml.app.data.shareFile
import com.rvcggml.app.ui.components.DropdownField
import com.rvcggml.app.ui.components.LogConsole
import com.rvcggml.app.ui.components.PickedFileRow
import com.rvcggml.app.ui.components.PlaybackBar
import com.rvcggml.app.ui.components.RunningIndicator
import com.rvcggml.app.ui.components.SectionCard
import com.rvcggml.app.ui.components.rememberOpenDocument
import com.rvcggml.app.ui.components.rememberOpenDocuments
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun SeparateScreen(
  player: PlayerController,
  modifier: Modifier = Modifier,
  viewModel: SeparateViewModel = viewModel(),
) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val running by viewModel.runner.running.collectAsState()
  val status by viewModel.runner.status.collectAsState()
  val progress by viewModel.runner.progress.collectAsState()
  val log by viewModel.runner.log.collectAsState()
  val exit by viewModel.runner.lastExit.collectAsState()
  val loadedPath by player.loadedPath.collectAsState()

  var importCategory by remember { mutableStateOf<ModelCategory?>(null) }
  var refreshTick by remember { mutableIntStateOf(0) }

  LaunchedEffect(refreshTick) { viewModel.refreshModels() }

  val pickInput = rememberOpenDocument(arrayOf("audio/*")) { uri ->
    if (uri != null) {
      scope.launch {
        viewModel.inputFile = withContext(Dispatchers.IO) {
          ModelStore.importScratch(context, uri, FileUtils.displayName(context, uri))
        }
      }
    }
  }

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

  val models = ModelStore.list(context, ModelCategory.ROFORMERS)

  Column(
    modifier = modifier.verticalScroll(rememberScrollState()),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    SectionCard("Source", Icons.AutoMirrored.Filled.CallSplit) {
      PickedFileRow(
        label = "Mix (WAV / FLAC / MP3 / OGG)",
        fileName = viewModel.inputFile?.name,
        onPick = pickInput,
        pickLabel = "Choose",
      )
      DropdownField(
        label = "Roformer model (vocals / background / de-reverb)",
        options = models.map { it.name to it },
        selected = viewModel.model,
        onSelect = { viewModel.model = it },
      )
      TextButton(onClick = { importCategory = ModelCategory.ROFORMERS; pickModels() }) {
        Text("Import roformer model…")
      }
    }

    SectionCard("Run", Icons.Filled.PlayArrow) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(checked = viewModel.useGpu, onCheckedChange = { viewModel.useGpu = it })
        Text(if (viewModel.useGpu) "GPU (Vulkan)" else "CPU only", modifier = Modifier.weight(1f))
      }
      Button(
        onClick = { viewModel.run() },
        enabled = !running && viewModel.inputFile != null && viewModel.model != null,
        modifier = Modifier.fillMaxWidth(),
      ) { Text("Separate") }

      RunningIndicator(status = status, progress = progress, running = running)

      if (exit == 0 && viewModel.outputs.isNotEmpty()) {
        Text("Stems", style = MaterialTheme.typography.titleSmall)
        viewModel.outputs.forEach { file ->
          Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
              "${file.name} (${FileUtils.humanSize(file.length())})",
              style = MaterialTheme.typography.bodySmall,
              modifier = Modifier.weight(1f),
            )
            IconButton(onClick = { player.load(file) }) {
              Icon(Icons.Filled.PlayArrow, contentDescription = "Play")
            }
          }
        }
        if (loadedPath != null) {
          PlaybackBar(
            player = player,
            onShare = { loadedPath?.let { shareFile(context, File(it)) } },
          )
        }
      }

      LogConsole(lines = log, minHeight = 150)
    }
  }
}
