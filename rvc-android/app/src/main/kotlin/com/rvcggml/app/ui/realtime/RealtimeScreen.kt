package com.rvcggml.app.ui.realtime

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.rvcggml.app.ui.components.DropdownField
import com.rvcggml.app.ui.components.SectionCard

/**
 * Placeholder for the streaming (real-time) conversion engine.
 *
 * The offline pipeline (Convert tab) is fully functional; this tab shows the
 * intended control surface so the engine can be dropped in later.
 */
@Composable
fun RealtimeScreen(modifier: Modifier = Modifier) {
  Column(
    modifier = modifier.verticalScroll(rememberScrollState()),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    SectionCard("Real-time voice conversion", Icons.Filled.Schedule) {
      Surface(
        color = MaterialTheme.colorScheme.tertiaryContainer,
        shape = MaterialTheme.shapes.small,
        modifier = Modifier.fillMaxWidth(),
      ) {
        Text(
          "Engine not implemented yet. This tab is the planned home for low-latency " +
            "streaming conversion.",
          style = MaterialTheme.typography.bodyMedium,
          color = MaterialTheme.colorScheme.onTertiaryContainer,
          modifier = Modifier.padding(12.dp),
        )
      }
      Text(
        "The offline pipeline in the Convert tab already runs the same models end-to-end. " +
          "Real-time conversion needs a streaming layer on top:",
        style = MaterialTheme.typography.bodyMedium,
      )
      Bullet("Microphone capture and low-latency I/O (AAudio/Oboe) with a ring buffer")
      Bullet("Block-wise inference (f0 → HuBERT features → VITS) with cross-faded overlap")
      Bullet("Latency/quality presets (block size, lookahead, retrieval rate)")
      Bullet("Input monitoring and a dry passthrough while the model warms up")
      Bullet("Headset/loopback routing and AEC considerations")
    }

    SectionCard("Planned controls", Icons.Filled.Tune) {
      DropdownField(
        label = "Voice model",
        options = emptyList(),
        selected = null,
        onSelect = {},
        enabled = false,
        placeholder = "same model folders as Convert",
      )
      Text("Block size", style = MaterialTheme.typography.bodyMedium)
      Slider(value = 0.4f, onValueChange = {}, enabled = false)
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(checked = false, onCheckedChange = null, enabled = false)
        Text("Input monitoring", modifier = Modifier.weight(1f))
      }
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
      ) {
        Switch(checked = true, onCheckedChange = null, enabled = false)
        Text("GPU (Vulkan)", modifier = Modifier.weight(1f))
      }
    }
  }
}

@Composable
private fun Bullet(text: String) {
  Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    Text("•", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary)
    Text(text, style = MaterialTheme.typography.bodyMedium)
  }
}
