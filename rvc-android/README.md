# RVC-GGML for Android

Jetpack Compose app (Material You / dynamic colors) for the RVC-GGML toolchain.
The C++ tools run **in-process** through a JNI bridge; no server or PC needed.

## Status

| Tab | State |
|---|---|
| **Convert** | One-shot voice conversion (`RVC-GGML` inference): pick a song, a voice model (and optional index/extractor/F0 models), run, play/share the result. |
| **Separate** | Roformer stem separation (`rvc-sep`): vocals/instrumental or background splits. |
| **Realtime** | Streaming capture → convert → playback. Chunk size 10 ms – 6.4 s, context, cross-fade, input source (incl. `VOICE_UPLINK` / `VOICE_CALL` for priv-app builds), output route (speaker / earpiece+headphone), all RVC parameters, live stats. |
| **Settings** | Model folders (import via SAF), native device check, storage tools. |

### Real-time engine

`RealtimeEngine` (Kotlin) runs the audio loop; `rvc::realtime::RealtimeConverter`
(C++, `rvc-ggml/src/realtime/`) keeps every model resident and converts chunk by
chunk:

```
16 kHz capture ──► ring buffer ──► chunk (10 ms .. 6.4 s)
                                     │ + context (recent input)
                                     ▼
                        RvcPipeline::convert()  (cfg.x_pad = 0)
                                     │  drop context output, cross-fade,
                                     │  resync to the exact sample count
                                     ▼
                              AudioTrack (streaming, speaker/earpiece)
```

- Latency ≈ chunk + context (+ processing; the UI shows a real-time ratio).
- When processing is slower than real time the input ring drops the oldest audio
  and the UI reports the dropped sample count.
- `Bypass model` monitors capture → playback without conversion (audio-path test).
- The stream is intentionally *not* a foreground service yet: the screen stays on
  while running; a `microphone` FGS is the next step for background/call use.

### Device notes (measured on an Xperia 1 III, Snapdragon 888 / Adreno 660, Android 16)

- The engine runs end-to-end (capture → convert → playback) on the device, but
  **CPU inference is ~3 orders of magnitude slower than real time**
  (~250 s per 0.55 s chunk, ring overruns) — real-time use needs the GPU.
- **Vulkan**: two separate issues were found, both on the ggml side.
  1. *Fixed* — loading model weights crashed with SIGSEGV at address 0 because
     ggml trusted a Vulkan 1.2 feature (`bufferDeviceAddress`) on a driver that
     reports **1.1**; `vkGetBufferDeviceAddress` resolves to NULL there.
     `rvc-ggml/patches/ggml-vulkan-bda-1.2-only.patch` restricts BDA to real
     1.2+ devices. Models now load on Vulkan.
  2. *Open* — `vkCreateComputePipeline` returns `VK_ERROR_UNKNOWN` for ggml's
     `matmul_q8_0_f32_aligned_s` pipeline on this driver, so inference still
     cannot run on the GPU. Device limits: push constants 128 B, shared memory
     32 KB, 1024 invocations, Vulkan 1.1.128. A test probe accepts both
     vulkan1.1- and vulkan1.2-targeted SPIR-V, so the target version is not the
     cause; forcing the mat-vec path (`GGML_VK_FORCE_MMVQ=1`) does not avoid it.
- Native stdout/stderr are piped to logcat (`adb logcat -s rvc-native:*`), which
  is how the pipeline failure above was identified.
- Until the pipeline issue is resolved the app defaults to the **CPU** backend;
  `GPU (Vulkan)` is an experimental toggle (it now reports a clean error instead
  of crashing the process).

## Build

Requirements:

- JDK 17+ (Gradle uses the running JVM; Android Studio's JBR works)
- Android SDK with **NDK 28.2+** and **CMake 3.22.1** (SDK Manager)
- Vulkan build prerequisites: a host Vulkan SDK, or distro packages providing
  `vulkan/vulkan.hpp` and `spirv/unified1/spirv.hpp` (`vulkan-headers`,
  `spirv-headers`, `vulkan-tools` on Fedora)

```bash
cd rvc-android
./gradlew assembleDebug          # app/build/outputs/apk/debug/app-debug.apk
./gradlew installDebug           # to a connected device/emulator
```

The native build compiles the monorepo's C++ tools — `rvc-ggml` (inference /
`rvc_core`) and `rvc-sep-ggml` (`rvc_sep_core`) — into one `librvc_jni.so` per
ABI (`arm64-v8a` for devices, `x86_64` for emulators), using the same
`rvc_<tool>_cli_main` entry points as the desktop `rvc-tools` multicall binary.

- **ggml**: downloaded once into `.ggml-cache/ggml-0.23.0/` and patched with
  `rvc-ggml/patches/ggml-vulkan-matmul-n-split.patch`. Point at an existing
  checkout with `./gradlew -Prvc.ggmlDir=/path/to/ggml ...` to skip the
  download.
- **Vulkan** is always compiled in. Real devices use it; emulators usually have
  no Vulkan device, in which case ggml logs a warning and runs on the CPU
  backend (the app defaults to `--device 0`, which falls back automatically).
- **minSdk 28**: Vulkan 1.1 entry points used by ggml only exist in the API 28+
  linker stubs, and the Vulkan backend targets 1.2 hardware.

## Using the app

1. **Settings → Model folders → Import** the models you need:

   | Category | Files |
   |---|---|
   | Voice models | `<character>.gguf` |
   | Retrieval indexes | `<character>.index.gguf` |
   | Feature extractors | `contentvec.gguf`, `hubert.gguf`, `wavlm*.gguf`, … |
   | F0 extractors | `rmvpe.gguf` |
   | Roformer separators | vocal/background/de-reverb models |

   Convert them from the original RVC assets on a desktop with
   `rvc-ggml/scripts/export_gguf.py` (see the repository README).

2. **Convert**: choose the song (WAV/FLAC/MP3/OGG), the voice model and the
   extractors, tune pitch/index rate/protect, then run. Tool output streams into
   the log; the result plays in-app and can be shared.

3. **Separate**: choose a mix and a roformer model; stems appear next to the
   log and can be played/shared individually.

## Layout

```
app/src/main/
├── cpp/                  native build (JNI bridge + monorepo sources)
│   ├── CMakeLists.txt    NDK build, ggml fetch/patch, Vulkan header staging
│   └── rvc_jni.cpp       stdout capture → Kotlin NativeLogSink
└── kotlin/com/rvcggml/app/
    ├── MainActivity.kt   Material You theme entry point
    ├── native/           RvcNative (JNI) + ToolRunner (state)
    ├── data/             model store, app paths, sharing
    ├── audio/            MediaPlayer wrapper
    └── ui/               RvcApp scaffold + Convert / Separate / Realtime / Settings
```
