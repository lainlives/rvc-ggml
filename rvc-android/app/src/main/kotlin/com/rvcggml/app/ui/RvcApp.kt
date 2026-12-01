package com.rvcggml.app.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.CallSplit
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import com.rvcggml.app.audio.PlayerController
import com.rvcggml.app.ui.convert.ConvertScreen
import com.rvcggml.app.ui.realtime.RealtimeScreen
import com.rvcggml.app.ui.separate.SeparateScreen
import com.rvcggml.app.ui.settings.SettingsScreen

private enum class Destination(val label: String, val title: String, val icon: ImageVector) {
  CONVERT("Convert", "Song cover", Icons.Filled.MusicNote),
  SEPARATE("Separate", "Stem separation", Icons.AutoMirrored.Filled.CallSplit),
  REALTIME("Realtime", "Real-time voice", Icons.Filled.Mic),
  SETTINGS("Settings", "Settings", Icons.Filled.Settings),
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RvcApp() {
  var destination by rememberSaveable { mutableStateOf(Destination.CONVERT) }
  val scope = rememberCoroutineScope()
  val player = remember { PlayerController(scope) }
  DisposableEffect(Unit) {
    onDispose { player.release() }
  }

  Scaffold(
    topBar = { TopAppBar(title = { Text(destination.title) }) },
    bottomBar = {
      NavigationBar {
        Destination.entries.forEach { entry ->
          NavigationBarItem(
            selected = destination == entry,
            onClick = { destination = entry },
            icon = { Icon(entry.icon, contentDescription = entry.label) },
            label = { Text(entry.label) },
          )
        }
      }
    },
  ) { insets ->
    Box(
      modifier = Modifier
        .fillMaxSize()
        .padding(insets)
        .padding(horizontal = 16.dp, vertical = 8.dp),
    ) {
      when (destination) {
        Destination.CONVERT -> ConvertScreen(player = player)
        Destination.SEPARATE -> SeparateScreen(player = player)
        Destination.REALTIME -> RealtimeScreen()
        Destination.SETTINGS -> SettingsScreen()
      }
    }
  }
}
