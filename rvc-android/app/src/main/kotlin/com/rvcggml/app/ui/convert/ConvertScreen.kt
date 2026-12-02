package com.rvcggml.app.ui.convert

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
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
import com.rvcggml.app.ui.components.ParamSlider
import com.rvcggml.app.ui.components.PickedFileRow
import com.rvcggml.app.ui.components.PlaybackBar
import com.rvcggml.app.ui.components.RunningIndicator
import com.rvcggml.app.ui.components.SectionCard
import com.rvcggml.app.ui.components.rememberOpenDocument
import com.rvcggml.app.ui.components.rememberOpenDocuments
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun ConvertScreen(
  player: PlayerController,
  modifier: Modifier = Modifier,
  viewModel: ConvertViewModel = viewModel(),
) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val running by viewModel.runner.running.collectAsState()
  val status by viewModel.runner.status.collectAsState()
  val progress by viewModel.runner.progress.collectAsState()
  val log by viewModel.runner.log.collectAsState()
  val exit by viewModel.runner.lastExit.collectAsState()

  var importCategory by remember { mutableStateOf<ModelCategory?>(null) }
  var refreshTick by remember { mutableIntStateOf(0) }

  LaunchedEffect(refreshTick) { viewModel.refreshModels() }

  val pickSong = rememberOpenDocument(arrayOf("audio/*")) { uri ->
    if (uri != null) {
      scope.launch {
        val file = withContext(Dispatchers.IO) {
          ModelStore.importScratch(context, uri, FileUtils.displayName(context, uri))
        }
        viewModel.songFile = file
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

  val voices = ModelStore.list(context, ModelCategory.VOICE)
  val indexes = ModelStore.list(context, ModelCategory.INDEX)
  val extractors = ModelStore.list(context, ModelCategory.EXTRACTORS)
  val f0s = ModelStore.list(context, ModelCategory.F0)

  Column(
    modifier = modifier.verticalScroll(rememberScrollState()),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    SectionCard("Source", Icons.Filled.MusicNote) {
      PickedFileRow(
        label = "Song (WAV / FLAC / MP3 / OGG)",
        fileName = viewModel.songFile?.name,
        onPick = pickSong,
        pickLabel = "Choose",
      )
    }

    SectionCard("Models", Icons.Filled.Memory) {
      DropdownField(
        label = "Voice model",
        options = voices.map { it.name to it },
        selected = viewModel.voiceModel,
        onSelect = { viewModel.voiceModel = it },
      )
      TextButton(onClick = { importCategory = ModelCategory.VOICE; pickModels() }) {
        Text("Import voice model…")
      }

      DropdownField(
        label = "Retrieval index (optional)",
        options = indexes.map { it.name to it },
        selected = viewModel.indexFile,
        onSelect = { viewModel.indexFile = it },
      )
      TextButton(onClick = { importCategory = ModelCategory.INDEX; pickModels() }) {
        Text("Import index…")
      }

      DropdownField(
        label = "Feature extractor",
        options = extractors.map { it.name to it },
        selected = viewModel.extractor,
        onSelect = { viewModel.extractor = it },
      )
      DropdownField(
        label = "F0 extractor",
        options = f0s.map { it.name to it },
        selected = viewModel.f0Model,
        onSelect = { viewModel.f0Model = it },
      )
      Row {
        TextButton(onClick = { importCategory = ModelCategory.EXTRACTORS; pickModels() }) {
          Text("Import extractor…")
        }
        TextButton(onClick = { importCategory = ModelCategory.F0; pickModels() }) {
          Text("Import F0 model…")
        }
      }
    }

    SectionCard("Parameters", Icons.Filled.Tune) {
      ParamSlider(
        label = "Pitch",
        value = viewModel.pitch,
        valueRange = -24f..24f,
        valueLabel = "${viewModel.pitch.toInt()} st",
        onValueChange = { viewModel.pitch = it },
      )
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(checked = viewModel.autoPitch, onCheckedChange = { viewModel.autoPitch = it })
        Text("Auto pitch (proposed median f0)", modifier = Modifier.weight(1f))
      }
      if (viewModel.autoPitch) {
        ParamSlider(
          label = "Target median f0",
          value = viewModel.targetHz,
          valueRange = 80f..400f,
          valueLabel = "${viewModel.targetHz.toInt()} Hz",
          onValueChange = { viewModel.targetHz = it },
        )
      }
      ParamSlider(
        label = "Index rate",
        value = viewModel.indexRate,
        valueRange = 0f..1f,
        valueLabel = "%.2f".format(viewModel.indexRate),
        onValueChange = { viewModel.indexRate = it },
      )
      ParamSlider(
        label = "Protect",
        value = viewModel.protect,
        valueRange = 0f..0.5f,
        valueLabel = "%.2f".format(viewModel.protect),
        onValueChange = { viewModel.protect = it },
      )
      ParamSlider(
        label = "RMS mix rate",
        value = viewModel.rmsMix,
        valueRange = 0f..1f,
        valueLabel = "%.2f".format(viewModel.rmsMix),
        onValueChange = { viewModel.rmsMix = it },
      )
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(checked = viewModel.useGpu, onCheckedChange = { viewModel.useGpu = it })
        Text(
          if (viewModel.useGpu) "GPU (Vulkan) — experimental on Android (may crash on some drivers)" else "CPU only",
          modifier = Modifier.weight(1f),
        )
      }
    }

    SectionCard("Run", Icons.Filled.PlayArrow) {
      Button(
        onClick = { viewModel.run() },
        enabled = !running && viewModel.songFile != null && viewModel.voiceModel != null,
        modifier = Modifier.fillMaxWidth(),
      ) { Text("Convert") }

      RunningIndicator(status = status, progress = progress, running = running)

      val output = viewModel.outputFile
      if (exit == 0 && output != null && output.exists() && output.length() > 0) {
        Text(
          "Output: ${output.name} (${FileUtils.humanSize(output.length())})",
          style = MaterialTheme.typography.bodySmall,
        )
        PlaybackBar(player = player, onShare = { shareFile(context, output) })
      }

      LogConsole(lines = log, minHeight = 150)
    }
  }
}
