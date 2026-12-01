package com.rvcggml.app.native

/** Receives streamed tool output; called on a native reader thread. */
fun interface NativeLogSink {
  fun onLine(line: String)
}

/**
 * Thin JNI bridge over the in-process RVC tools.
 *
 * [runTool] runs on the calling thread and blocks until the tool exits; call it
 * from a background dispatcher. stdout/stderr are streamed to [sink] line by
 * line. Only one run happens at a time (native side serializes them).
 */
object RvcNative {
  init {
    System.loadLibrary("rvc_jni")
  }

  /**
   * @param tool "infer" (RVC-GGML) or "sep" (rvc-sep)
   * @param args tool arguments, without the program name
   * @return the tool's process-style exit code
   */
  external fun runTool(tool: String, args: Array<String>, sink: NativeLogSink?): Int
}
