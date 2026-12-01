package com.rvcggml.app.ui.components

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.MenuAnchorType
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.rvcggml.app.audio.PlayerController
import com.rvcggml.app.data.FileUtils

/** Card with a title row (icon + label) and a column of content. */
@Composable
fun SectionCard(
  title: String,
  icon: ImageVector,
  modifier: Modifier = Modifier,
  content: @Composable ColumnScope.() -> Unit,
) {
  Card(modifier = modifier.fillMaxWidth()) {
    Column(
      modifier = Modifier.padding(16.dp),
      verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
      Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        Icon(icon, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
        Text(title, style = MaterialTheme.typography.titleMedium)
      }
      content()
    }
  }
}

@Composable
fun ParamSlider(
  label: String,
  value: Float,
  valueRange: ClosedFloatingPointRange<Float>,
  valueLabel: String,
  onValueChange: (Float) -> Unit,
  modifier: Modifier = Modifier,
) {
  Column(modifier) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
      Text(label, style = MaterialTheme.typography.bodyMedium)
      Text(
        valueLabel,
        style = MaterialTheme.typography.bodyMedium,
        color = MaterialTheme.colorScheme.primary,
      )
    }
    Slider(value = value, onValueChange = onValueChange, valueRange = valueRange)
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun <T> DropdownField(
  label: String,
  options: List<Pair<String, T>>,
  selected: T?,
  onSelect: (T) -> Unit,
  modifier: Modifier = Modifier,
  enabled: Boolean = true,
  placeholder: String = "None selected",
) {
  var expanded by remember { mutableStateOf(false) }
  val selectedLabel = options.firstOrNull { it.second == selected }?.first ?: placeholder
  ExposedDropdownMenuBox(
    expanded = expanded && enabled,
    onExpandedChange = { if (enabled) expanded = it },
    modifier = modifier,
  ) {
    OutlinedTextField(
      value = selectedLabel,
      onValueChange = {},
      readOnly = true,
      enabled = enabled,
      label = { Text(label) },
      trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded) },
      modifier = Modifier
        .fillMaxWidth()
        .menuAnchor(MenuAnchorType.PrimaryNotEditable, enabled),
    )
    ExposedDropdownMenu(expanded = expanded && enabled, onDismissRequest = { expanded = false }) {
      if (options.isEmpty()) {
        DropdownMenuItem(
          text = { Text("No files here yet — import one first") },
          onClick = { expanded = false },
          enabled = false,
        )
      }
      options.forEach { (text, value) ->
        DropdownMenuItem(
          text = { Text(text) },
          onClick = {
            onSelect(value)
            expanded = false
          },
        )
      }
    }
  }
}

@Composable
fun PickedFileRow(
  label: String,
  fileName: String?,
  onPick: () -> Unit,
  modifier: Modifier = Modifier,
  pickLabel: String = "Pick",
  onClear: (() -> Unit)? = null,
) {
  Row(
    modifier = modifier.fillMaxWidth(),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    Column(Modifier.weight(1f)) {
      Text(label, style = MaterialTheme.typography.bodyMedium)
      Text(
        fileName ?: "not selected",
        style = MaterialTheme.typography.bodySmall,
        color = if (fileName == null) {
          MaterialTheme.colorScheme.onSurfaceVariant
        } else {
          MaterialTheme.colorScheme.primary
        },
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
      )
    }
    TextButton(onClick = onPick) { Text(pickLabel) }
    if (onClear != null && fileName != null) {
      IconButton(onClick = onClear) { Icon(Icons.Filled.Close, contentDescription = "Clear") }
    }
  }
}

@Composable
fun RunningIndicator(
  status: String,
  progress: Int?,
  running: Boolean,
  modifier: Modifier = Modifier,
) {
  Column(modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
    if (running) {
      if (progress != null) {
        LinearProgressIndicator(progress = { progress / 100f }, modifier = Modifier.fillMaxWidth())
      } else {
        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
      }
    }
    Text(
      status,
      style = MaterialTheme.typography.bodySmall,
      maxLines = 2,
      overflow = TextOverflow.Ellipsis,
    )
  }
}

@Composable
fun LogConsole(lines: List<String>, modifier: Modifier = Modifier, minHeight: Int = 140) {
  val state = rememberLazyListState()
  LaunchedEffect(lines.size) {
    if (lines.isNotEmpty()) {
      state.scrollToItem(lines.size - 1)
    }
  }
  Surface(
    modifier = modifier
      .fillMaxWidth()
      .height(minHeight.dp),
    color = MaterialTheme.colorScheme.surfaceVariant,
    shape = MaterialTheme.shapes.small,
  ) {
    if (lines.isEmpty()) {
      Text(
        "Tool output appears here",
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(12.dp),
      )
    } else {
      LazyColumn(
        state = state,
        contentPadding = PaddingValues(8.dp),
        modifier = Modifier.fillMaxSize(),
      ) {
        items(lines.size) { index ->
          Text(
            lines[index],
            style = MaterialTheme.typography.bodySmall,
            fontFamily = FontFamily.Monospace,
          )
        }
      }
    }
  }
}

@Composable
fun PlaybackBar(
  player: PlayerController,
  onShare: (() -> Unit)? = null,
  modifier: Modifier = Modifier,
) {
  val path by player.loadedPath.collectAsStateWithLifecycle()
  val playing by player.playing.collectAsStateWithLifecycle()
  val duration by player.durationMs.collectAsStateWithLifecycle()
  val position by player.positionMs.collectAsStateWithLifecycle()

  Row(
    modifier = modifier.fillMaxWidth(),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    IconButton(onClick = { player.toggle() }, enabled = path != null) {
      Icon(
        if (playing) Icons.Filled.Pause else Icons.Filled.PlayArrow,
        contentDescription = if (playing) "Pause" else "Play",
      )
    }
    Slider(
      value = if (duration > 0) position.toFloat() / duration else 0f,
      onValueChange = { player.seekTo(it) },
      enabled = path != null,
      modifier = Modifier.weight(1f),
    )
    Text(
      "${FileUtils.formatTime(position)} / ${FileUtils.formatTime(duration)}",
      style = MaterialTheme.typography.labelSmall,
    )
    if (onShare != null) {
      IconButton(onClick = onShare, enabled = path != null) {
        Icon(Icons.Filled.Share, contentDescription = "Share")
      }
    }
  }
}

/** Launches the system picker for a single document. */
@Composable
fun rememberOpenDocument(
  mimeTypes: Array<String>,
  onPicked: (android.net.Uri?) -> Unit,
): () -> Unit {
  val launcher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
    onPicked(uri)
  }
  return remember { { launcher.launch(mimeTypes) } }
}

/** Launches the system picker for multiple documents. */
@Composable
fun rememberOpenDocuments(
  mimeTypes: Array<String>,
  onPicked: (List<android.net.Uri>) -> Unit,
): () -> Unit {
  val launcher =
    rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris ->
      onPicked(uris)
    }
  return remember { { launcher.launch(mimeTypes) } }
}
