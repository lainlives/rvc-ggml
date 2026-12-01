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
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define RVC_LOG_TAG "rvc-jni"
#define RVC_LOGI(...) __android_log_print(ANDROID_LOG_INFO, RVC_LOG_TAG, __VA_ARGS__)
#define RVC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, RVC_LOG_TAG, __VA_ARGS__)

// Defined in rvc-ggml/src/main.cpp and rvc-sep-ggml/cli/main.cpp.
int rvc_ggml_cli_main(int argc, char** argv);
int rvc_sep_cli_main(int argc, char** argv);

namespace {

JavaVM* g_vm = nullptr;
std::mutex g_run_mutex;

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
