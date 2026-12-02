package com.rvcggml.app.native

/**
 * Streaming conversion bridge: one native handle keeps every model loaded and
 * converts chunk by chunk (16 kHz mono float in, voice-model rate mono float out).
 */
object RvcRealtime {
  init {
    System.loadLibrary("rvc_jni")
  }

  /** @return a native handle, or 0 when loading failed (details in logcat). */
  external fun nativeCreate(
    voice: String,
    hubert: String,
    rmvpe: String,
    index: String,
    device: Int,
    pitch: Int,
    indexRate: Float,
    protect: Float,
    rmsMix: Float,
    sid: Int,
    autoPitch: Boolean,
    targetHz: Float,
    contextMs: Int,
    crossfadeMs: Int,
  ): Long

  /** Voice-model output sample rate; 0 when the handle is invalid. */
  external fun nativeSampleRate(handle: Long): Int

  /** Converts one chunk and returns the samples to play (mono float). */
  external fun nativeProcess(handle: Long, input: FloatArray): FloatArray

  /** Drops the stream state (context / cross-fade tail / counters). */
  external fun nativeReset(handle: Long)

  external fun nativeDestroy(handle: Long)
}
