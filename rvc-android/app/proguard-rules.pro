# Keep JNI bindings (loaded via System.loadLibrary) reachable.
-keepclassmembers class com.rvcggml.app.native.** {
    native <methods>;
}
-keep class com.rvcggml.app.native.NativeLogSink { *; }
