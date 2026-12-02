// rvc_jni.cpp — JNI bridge for the RVC-GGML Android app.
//
// Runs the ggml-based tool entry points in-process and forwards their stdout /
// stderr to Kotlin line by line. stdout redirection is process-global, so tool
// runs are serialized with a mutex (and the UI only runs one job at a time).
//
// The entry points come from the per-tool main.cpp files linked into this
// library with -DRVC_MULTICALL_TOOLS (the desktop rvc-tools mechanism).

#include <jni.h>
#include <android/log.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "realtime/realtime.h"

#define RVC_LOG_TAG "rvc-jni"
#define RVC_LOGI(...) __android_log_print(ANDROID_LOG_INFO, RVC_LOG_TAG, __VA_ARGS__)
#define RVC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, RVC_LOG_TAG, __VA_ARGS__)

// Defined in rvc-ggml/src/main.cpp and rvc-sep-ggml/cli/main.cpp.
int rvc_ggml_cli_main(int argc, char** argv);
int rvc_sep_cli_main(int argc, char** argv);

namespace {

JavaVM* g_vm = nullptr;
std::mutex g_run_mutex;

// Everything the native code writes to stdout/stderr is forwarded to logcat
// (tag "rvc-native") by a permanent reader thread, so ggml / Vulkan diagnostics
// are never lost - not even for in-process calls that do not capture output
// (e.g. the real-time engine).
void logcat_reader_loop(int read_fd) {
    std::string pending;
    char buffer[4096];
    ssize_t n = 0;
    while ((n = read(read_fd, buffer, sizeof(buffer))) > 0) {
        pending.append(buffer, static_cast<size_t>(n));
        size_t start = 0;
        for (size_t i = 0; i < pending.size(); ++i) {
            if (pending[i] == '\n' || pending[i] == '\r') {
                if (i > start) {
                    __android_log_write(ANDROID_LOG_INFO, "rvc-native",
                                        pending.substr(start, i - start).c_str());
                }
                start = i + 1;
            }
        }
        pending.erase(0, start);
    }
}

std::string from_jstring(JNIEnv* env, jstring value) {
    if (value == nullptr) {
        return {};
    }
    const char* utf = env->GetStringUTFChars(value, nullptr);
    std::string out = utf != nullptr ? utf : "";
    if (utf != nullptr) {
        env->ReleaseStringUTFChars(value, utf);
    }
    return out;
}

void call_sink(JNIEnv* env, jobject sink, jmethodID on_line, const std::string& line) {
    jstring jline = env->NewStringUTF(line.c_str());
    if (jline != nullptr) {
        env->CallVoidMethod(sink, on_line, jline);
        env->DeleteLocalRef(jline);
    }
    if (env->ExceptionCheck()) {
        // Never let a Kotlin-side exception kill the reader thread.
        env->ExceptionDescribe();
        env->ExceptionClear();
    }
}

// Reads the pipe until EOF and forwards complete lines to the Kotlin sink.
void reader_loop(int read_fd, jobject sink_global) {
    JNIEnv* env = nullptr;
    if (g_vm == nullptr || g_vm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
        close(read_fd);
        return;
    }

    jmethodID on_line = nullptr;
    if (sink_global != nullptr) {
        jclass cls = env->GetObjectClass(sink_global);
        on_line = env->GetMethodID(cls, "onLine", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cls);
    }

    std::string pending;
    char buffer[4096];
    ssize_t n = 0;
    while ((n = read(read_fd, buffer, sizeof(buffer))) > 0) {
        pending.append(buffer, static_cast<size_t>(n));
        size_t start = 0;
        for (size_t i = 0; i < pending.size(); ++i) {
            if (pending[i] == '\n' || pending[i] == '\r') {
                if (i > start) {
                    const std::string line = pending.substr(start, i - start);
                    RVC_LOGI("%s", line.c_str());
                    if (on_line != nullptr) {
                        call_sink(env, sink_global, on_line, line);
                    }
                }
                start = i + 1;
            }
        }
        pending.erase(0, start);
    }
    if (!pending.empty() && on_line != nullptr) {
        call_sink(env, sink_global, on_line, pending);
    }
    if (sink_global != nullptr) {
        env->DeleteGlobalRef(sink_global);
    }
    close(read_fd);
    g_vm->DetachCurrentThread();
}

// Runs one tool entry point with stdout/stderr captured into a pipe.
int run_entry(int (*entry)(int, char**), const std::vector<std::string>& args, JNIEnv* env,
              jobject sink) {
    std::lock_guard<std::mutex> lock(g_run_mutex);

    int fds[2] = {-1, -1};
    if (pipe(fds) != 0) {
        RVC_LOGE("pipe() failed: %s", std::strerror(errno));
        return -1;
    }

    const int saved_out = dup(STDOUT_FILENO);
    const int saved_err = dup(STDERR_FILENO);
    if (saved_out < 0 || saved_err < 0) {
        RVC_LOGE("dup() failed: %s", std::strerror(errno));
        close(fds[0]);
        close(fds[1]);
        if (saved_out >= 0) {
            close(saved_out);
        }
        if (saved_err >= 0) {
            close(saved_err);
        }
        return -1;
    }

    jobject sink_global = sink != nullptr ? env->NewGlobalRef(sink) : nullptr;
    std::thread reader(reader_loop, fds[0], sink_global);

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& a : args) {
        argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);

    std::fflush(stdout);
    std::fflush(stderr);
    if (dup2(fds[1], STDOUT_FILENO) < 0 || dup2(fds[1], STDERR_FILENO) < 0) {
        RVC_LOGE("dup2() failed: %s", std::strerror(errno));
    }
    close(fds[1]);

    const int rc = entry(static_cast<int>(args.size()), argv.data());

    std::fflush(stdout);
    std::fflush(stderr);
    dup2(saved_out, STDOUT_FILENO);
    dup2(saved_err, STDERR_FILENO);
    close(saved_out);
    close(saved_err);

    reader.join();  // the write side is closed, so the reader drains and exits
    return rc;
}

}  // namespace

extern "C" jint JNI_OnLoad(JavaVM* vm, void*) {
    g_vm = vm;
    // Line-buffer stdout/stderr so progress output reaches the UI promptly.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);
    // Same Vulkan safety switches as the RVC-GGML CLI (see rvc-ggml/src/main.cpp):
    // the integer dot-product and fp16 paths are disabled unless explicitly
    // re-enabled, because they produce NaN/zero output or amplified error on some
    // drivers. Must happen before the Vulkan backend is initialised.
    if (std::getenv("RVC_VK_ENABLE_INTDOT") == nullptr) {
        setenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "1", 1);
    }
    if (std::getenv("RVC_VK_ENABLE_F16") == nullptr) {
        setenv("GGML_VK_DISABLE_F16", "1", 1);
    }
    // Adreno 660 (Android 16) rejects some of ggml's matmul compute pipelines with
    // VK_ERROR_UNKNOWN (observed: matmul_q8_0_f32_aligned_s). RVC inference is
    // batch-1, so the mat-vec path is the natural one anyway - force it unless the
    // user opts out with RVC_VK_ENABLE_EXPERIMENTAL=1.
    if (std::getenv("RVC_VK_ENABLE_EXPERIMENTAL") == nullptr) {
        setenv("GGML_VK_FORCE_MMVQ", "1", 1);
    }

    // Permanent stdout/stderr -> logcat bridge (see logcat_reader_loop).
    int fds[2] = {-1, -1};
    if (pipe(fds) == 0) {
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        std::thread(logcat_reader_loop, fds[0]).detach();
    }
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT jint JNICALL Java_com_rvcggml_app_native_RvcNative_runTool(
    JNIEnv* env, jobject /*thiz*/, jstring tool, jobjectArray jargs, jobject sink) {
    const std::string name = from_jstring(env, tool);

    std::vector<std::string> args;
    args.push_back(name == "sep" ? "rvc-sep" : "RVC-GGML");  // argv[0]
    if (jargs != nullptr) {
        const jsize count = env->GetArrayLength(jargs);
        for (jsize i = 0; i < count; ++i) {
            auto item = static_cast<jstring>(env->GetObjectArrayElement(jargs, i));
            args.push_back(from_jstring(env, item));
            env->DeleteLocalRef(item);
        }
    }

    if (name == "infer" || name == "RVC-GGML" || name == "ggml") {
        return run_entry(rvc_ggml_cli_main, args, env, sink);
    }
    if (name == "sep" || name == "rvc-sep") {
        return run_entry(rvc_sep_cli_main, args, env, sink);
    }
    RVC_LOGE("unknown tool '%s'", name.c_str());
    return 2;
}

// ---------------------------------------------------------------------------
// Real-time streaming converter (RvcRealtime.kt)
//
// One converter handle keeps every model loaded; the app feeds fixed-size
// 16 kHz chunks from the capture thread and plays back the returned audio.
// ---------------------------------------------------------------------------

namespace {

rvc::realtime::RealtimeConverter* as_converter(jlong handle) {
    return reinterpret_cast<rvc::realtime::RealtimeConverter*>(handle);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL Java_com_rvcggml_app_native_RvcRealtime_nativeCreate(
    JNIEnv* env, jobject /*thiz*/, jstring voice, jstring hubert, jstring rmvpe, jstring index,
    jint device, jint pitch, jfloat index_rate, jfloat protect, jfloat rms_mix, jint sid,
    jboolean auto_pitch, jfloat target_hz, jint context_ms, jint crossfade_ms) {
    rvc::realtime::RealtimeConfig config;
    config.voice_path = from_jstring(env, voice);
    config.hubert_path = from_jstring(env, hubert);
    config.rmvpe_path = from_jstring(env, rmvpe);
    config.index_path = from_jstring(env, index);
    config.device_id = device;
    config.opt.f0_up_key = pitch;
    config.opt.index_rate = index_rate;
    config.opt.protect = protect;
    config.opt.rms_mix_rate = rms_mix;
    config.opt.sid = sid;
    config.opt.proposed_pitch = auto_pitch == JNI_TRUE;
    config.opt.proposed_pitch_threshold = target_hz;
    config.opt.verbose = false;
    config.context_ms = context_ms;
    config.crossfade_ms = crossfade_ms;

    auto* converter = new (std::nothrow) rvc::realtime::RealtimeConverter();
    if (converter == nullptr) {
        RVC_LOGE("realtime: out of memory");
        return 0;
    }
    try {
        converter->load(config);
    } catch (const std::exception& e) {
        RVC_LOGE("realtime: load failed: %s", e.what());
        delete converter;
        return 0;
    }
    RVC_LOGI("realtime: converter ready (sr=%d)", converter->output_sample_rate());
    return reinterpret_cast<jlong>(converter);
}

extern "C" JNIEXPORT jint JNICALL Java_com_rvcggml_app_native_RvcRealtime_nativeSampleRate(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* converter = as_converter(handle);
    return converter != nullptr ? converter->output_sample_rate() : 0;
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_com_rvcggml_app_native_RvcRealtime_nativeProcess(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jfloatArray input) {
    auto* converter = as_converter(handle);
    if (converter == nullptr || input == nullptr) {
        return env->NewFloatArray(0);
    }
    const jsize count = env->GetArrayLength(input);
    if (count <= 0) {
        return env->NewFloatArray(0);
    }
    std::vector<float> in(static_cast<size_t>(count));
    env->GetFloatArrayRegion(input, 0, count, in.data());

    std::vector<float> out;
    try {
        converter->process(in.data(), in.size(), out);
    } catch (const std::exception& e) {
        RVC_LOGE("realtime: process failed: %s", e.what());
        return env->NewFloatArray(0);
    }
    jfloatArray result = env->NewFloatArray(static_cast<jsize>(out.size()));
    if (result != nullptr && !out.empty()) {
        env->SetFloatArrayRegion(result, 0, static_cast<jsize>(out.size()), out.data());
    }
    return result;
}

extern "C" JNIEXPORT void JNICALL Java_com_rvcggml_app_native_RvcRealtime_nativeReset(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* converter = as_converter(handle);
    if (converter != nullptr) {
        converter->reset();
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_rvcggml_app_native_RvcRealtime_nativeDestroy(
    JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    delete as_converter(handle);
}
