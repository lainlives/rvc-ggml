package com.rvcggml.app.ui.realtime

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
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
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.rvcggml.app.audio.RealtimeEngine
import com.rvcggml.app.data.FileUtils
import com.rvcggml.app.data.ModelCategory
import com.rvcggml.app.data.ModelStore
import com.rvcggml.app.ui.components.DropdownField
import com.rvcggml.app.ui.components.LogConsole
import com.rvcggml.app.ui.components.ParamSlider
import com.rvcggml.app.ui.components.SectionCard
import com.rvcggml.app.ui.components.rememberOpenDocuments
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.roundToInt

private val CHUNK_PRESETS_MS = listOf(10, 20, 50, 100, 200, 500, 1000, 2000, 6400)

@Composable
fun RealtimeScreen(
  modifier: Modifier = Modifier,
  viewModel: RealtimeViewModel = viewModel(),
) {
  val context = LocalContext.current
  val scope = rememberCoroutineScope()
  val stats by viewModel.engine.stats.collectAsState()
  val log by viewModel.engine.log.collectAsState()

  var importCategory by remember { mutableStateOf<ModelCategory?>(null) }
  var refreshTick by remember { mutableIntStateOf(0) }
  var permissionDenied by remember { mutableStateOf(false) }

  LaunchedEffect(refreshTick) { viewModel.refreshModels() }

  val permissionLauncher =
    rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
      permissionDenied = !granted
      if (granted) {
        viewModel.start()
      }
    }

  fun startWithPermission() {
    val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
      PackageManager.PERMISSION_GRANTED
    if (granted) {
      viewModel.start()
    } else {
      permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
    }
  }

  // Keep the screen on while the engine runs (a foreground service is the next step).
  val view = LocalView.current
  DisposableEffect(stats.running) {
    view.keepScreenOn = stats.running
    onDispose { view.keepScreenOn = false }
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
    SectionCard("Transport", Icons.Filled.PlayArrow) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        if (stats.running) {
          Button(onClick = { viewModel.stop() }) {
            Icon(Icons.Filled.Stop, contentDescription = null)
            Text("  Stop")
          }
        } else {
          Button(
            onClick = { startWithPermission() },
            enabled = viewModel.ready(),
          ) {
            Icon(Icons.Filled.PlayArrow, contentDescription = null)
            Text("  Start")
          }
        }
        Column(Modifier.weight(1f)) {
          Text(stats.message, style = MaterialTheme.typography.bodyMedium)
          if (!viewModel.ready()) {
            Text(
              "Select a voice model, feature extractor and F0 model (or enable bypass)",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.error,
            )
          }
          if (permissionDenied) {
            Text(
              "Microphone permission is required for capture",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.error,
            )
          }
        }
      }

      if (stats.running) {
        StatGrid(stats)
        LevelBar("Input level", stats.rmsIn)
        LevelBar("Output level", stats.rmsOut)
      }
    }

    SectionCard("Routing", Icons.Filled.Mic) {
      DropdownField(
        label = "Input source",
        options = RealtimeEngine.InputSource.entries.map { it.label to it },
        selected = viewModel.source,
        onSelect = { viewModel.source = it },
        enabled = !stats.running,
      )
      Text(
        "Voice uplink / voice call capture only works on privileged (priv-app) builds; " +
          "other sources fall back to a normal permission error.",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
      DropdownField(
        label = "Output device",
        options = RealtimeEngine.Route.entries.map { it.label to it },
        selected = viewModel.route,
        onSelect = { viewModel.route = it },
        enabled = !stats.running,
      )
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(
          checked = viewModel.bypass,
          onCheckedChange = { viewModel.bypass = it },
          enabled = !stats.running,
        )
        Text(
          "Bypass model (monitor capture → playback)",
          modifier = Modifier.weight(1f),
        )
      }
    }

    SectionCard("Streaming", Icons.Filled.GraphicEq) {
      LogMsSlider(
        label = "Chunk size",
        valueMs = viewModel.chunkMs,
        minMs = 10,
        maxMs = 6400,
        onValueChange = { viewModel.chunkMs = it },
        extra = "${viewModel.chunkMs * 16} samples @16 kHz",
      )
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        CHUNK_PRESETS_MS.forEach { ms ->
          FilterChip(
            selected = viewModel.chunkMs == ms,
            onClick = { viewModel.chunkMs = ms },
            label = { Text(if (ms >= 1000) "${ms / 1000}s" else "${ms}ms") },
          )
        }
      }
      ParamSlider(
        label = "Context (recent audio fed with each chunk)",
        value = viewModel.contextMs.toFloat(),
        valueRange = 0f..2000f,
        valueLabel = "${viewModel.contextMs} ms",
        onValueChange = { viewModel.contextMs = it.roundToInt() },
      )
      ParamSlider(
        label = "Cross-fade between chunks",
        value = viewModel.crossfadeMs.toFloat(),
        valueRange = 0f..100f,
        valueLabel = "${viewModel.crossfadeMs} ms",
        onValueChange = { viewModel.crossfadeMs = it.roundToInt() },
      )
      Text(
        "Algorithmic latency ≈ chunk + context = ${viewModel.chunkMs + viewModel.contextMs} ms " +
          "(plus processing time; watch the real-time ratio below).",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }

    SectionCard("Models", Icons.Filled.Memory) {
      DropdownField(
        label = "Voice model",
        options = voices.map { it.name to it },
        selected = viewModel.voiceModel,
        onSelect = { viewModel.voiceModel = it },
        enabled = !stats.running,
      )
      TextButton(onClick = { importCategory = ModelCategory.VOICE; pickModels() }) {
        Text("Import voice model…")
      }
      DropdownField(
        label = "Retrieval index (optional)",
        options = indexes.map { it.name to it },
        selected = viewModel.indexFile,
        onSelect = { viewModel.indexFile = it },
        enabled = !stats.running,
      )
      DropdownField(
        label = "Feature extractor",
        options = extractors.map { it.name to it },
        selected = viewModel.extractor,
        onSelect = { viewModel.extractor = it },
        enabled = !stats.running,
      )
      DropdownField(
        label = "F0 extractor",
        options = f0s.map { it.name to it },
        selected = viewModel.f0Model,
        onSelect = { viewModel.f0Model = it },
        enabled = !stats.running,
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

    SectionCard("RVC parameters", Icons.Filled.Tune) {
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
      ParamSlider(
        label = "Speaker id",
        value = viewModel.sid.toFloat(),
        valueRange = 0f..40f,
        valueLabel = "${viewModel.sid}",
        onValueChange = { viewModel.sid = it.roundToInt() },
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

    SectionCard("Engine log", Icons.Filled.GraphicEq) {
      LogConsole(lines = log, minHeight = 120)
    }
  }
}

@Composable
private fun StatGrid(stats: RealtimeEngine.Stats) {
  Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
    StatRow("Chunk", "${stats.chunkMs} ms · ${stats.sampleRate} Hz output")
    StatRow("Latency (chunk + context)", "${stats.latencyMs} ms")
    StatRow(
      "Processing",
      "%.1f ms/chunk (%.2f× real time)".format(stats.processMs, stats.realtimeRatio),
    )
    StatRow("Ring overruns", "${stats.overruns} samples dropped")
  }
}

@Composable
private fun StatRow(label: String, value: String) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Text(label, style = MaterialTheme.typography.bodySmall)
    Text(
      value,
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.primary,
    )
  }
}

@Composable
private fun LevelBar(label: String, rms: Float) {
  Column {
    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(label, style = MaterialTheme.typography.labelSmall)
      Text("%.3f".format(rms), style = MaterialTheme.typography.labelSmall)
    }
    LinearProgressIndicator(
      progress = { (rms * 4f).coerceIn(0f, 1f) },
      modifier = Modifier
        .fillMaxWidth()
        .height(6.dp),
    )
  }
}

/** Slider with a logarithmic mapping (10 ms .. 6.4 s is unusable on a linear scale). */
@Composable
private fun LogMsSlider(
  label: String,
  valueMs: Int,
  minMs: Int,
  maxMs: Int,
  onValueChange: (Int) -> Unit,
  extra: String? = null,
) {
  val minLog = log10(minMs.toFloat())
  val maxLog = log10(maxMs.toFloat())
  val fraction = ((log10(valueMs.coerceAtLeast(1).toFloat()) - minLog) / (maxLog - minLog))
    .coerceIn(0f, 1f)
  Column(modifier = Modifier.fillMaxWidth()) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text(label, style = MaterialTheme.typography.bodyMedium)
      Text(
        buildString {
          append(if (valueMs >= 1000) "%.2f s".format(valueMs / 1000f) else "$valueMs ms")
          if (extra != null) {
            append(" · ")
            append(extra)
          }
        },
        style = MaterialTheme.typography.bodyMedium,
        color = MaterialTheme.colorScheme.primary,
      )
    }
    Slider(
      value = fraction,
      onValueChange = { t ->
        val ms = 10f.pow(minLog + t * (maxLog - minLog)).roundToInt()
        onValueChange(ms.coerceIn(minMs, maxMs))
      },
    )
    Row(
      modifier = Modifier.fillMaxWidth(),
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Text("${minMs} ms", style = MaterialTheme.typography.labelSmall)
      Text("${maxMs / 1000}s", style = MaterialTheme.typography.labelSmall)
    }
  }
}
