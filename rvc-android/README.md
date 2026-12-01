# RVC-GGML for Android

Jetpack Compose app (Material You / dynamic colors) for the RVC-GGML toolchain.
The C++ tools run **in-process** through a JNI bridge; no server or PC needed.

## Status

| Tab | State |
|---|---|
| **Convert** | One-shot voice conversion (`RVC-GGML` inference): pick a song, a voice model (and optional index/extractor/F0 models), run, play/share the result. |
| **Separate** | Roformer stem separation (`rvc-sep`): vocals/instrumental or background splits. |
| **Realtime** | **Placeholder** — control surface for the planned streaming engine (ring buffer, block-wise inference, AAudio I/O). |
| **Settings** | Model folders (import via SAF), native device check, storage tools. |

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
