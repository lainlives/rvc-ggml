// rvc-tools — multicall binary for the ggml-based RVC tools.
//
// Built by the top-level CMakeLists when RVC_MULTICALL=ON (see the repository
// README). The binary contains the tool entry points and dispatches on the
// first argument:
//
//   infer   RVC-GGML   inference, GGUF model conversion, self-tests
//   sep     rvc-sep    Roformer source separation (vocals / instrumental)
//   prep    rvc-prep   training-data preprocessing (f0 / features / spectrogram cache)
//   train   rvc-train  training + inference-model export (separate process, see below)
//
// rvc-train is intentionally not linked into this binary: project rule R28 keeps
// the two Vulkan backends (ggml and traincpp) out of a single process, so
// "rvc-tools train ..." forwards to the rvc-train executable at run time.
//
// Busybox-style file-name routing is also supported: a copy (or symlink) named
// RVC-GGML / rvc-sep / rvc-prep / rvc-train behaves like that tool without a
// subcommand.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

// Entry points provided by the per-tool main.cpp files linked into this binary
// (their plain main() is compiled out with -DRVC_MULTICALL_TOOLS).
int rvc_ggml_cli_main(int argc, char** argv);
int rvc_sep_cli_main(int argc, char** argv);
#ifdef RVC_TOOLS_HAVE_PREP
int rvc_prep_cli_main(int argc, char** argv);
#endif

namespace {

namespace fs = std::filesystem;

enum class Tool { Infer, Sep, Prep, Train, Help, Unknown };

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

const char* canonical_subcommand(Tool tool) {
    switch (tool) {
        case Tool::Infer: return "infer";
        case Tool::Sep:   return "sep";
        case Tool::Prep:  return "prep";
        case Tool::Train: return "train";
        default:          return "";
    }
}

// Route from this process's file name (busybox style): "RVC-GGML" -> infer, ...
Tool tool_from_program_name(const std::string& argv0) {
    std::string name = lower(fs::path(argv0).filename().string());
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".exe") == 0) {
        name.resize(name.size() - 4);
    }
    if (name == "rvc-ggml") {
        return Tool::Infer;
    }
    if (name == "rvc-sep") {
        return Tool::Sep;
    }
    if (name == "rvc-prep") {
        return Tool::Prep;
    }
    if (name == "rvc-train") {
        return Tool::Train;
    }
    return Tool::Unknown;
}

Tool tool_from_subcommand(const std::string& arg) {
    const std::string s = lower(arg);
    if (s == "infer" || s == "inference" || s == "ggml" || s == "rvc-ggml") {
        return Tool::Infer;
    }
    if (s == "sep" || s == "separate" || s == "separator" || s == "rvc-sep") {
        return Tool::Sep;
    }
    if (s == "prep" || s == "preprocess" || s == "preprocessing" || s == "rvc-prep") {
        return Tool::Prep;
    }
    if (s == "train" || s == "training" || s == "rvc-train") {
        return Tool::Train;
    }
    if (s == "help" || s == "-h" || s == "--help") {
        return Tool::Help;
    }
    return Tool::Unknown;
}

void print_usage(const char* argv0) {
    std::printf(
        "rvc-tools — RVC-GGML tool multicall binary\n"
        "\n"
        "Usage: %s <tool> [arguments...]\n"
        "\n"
        "Tools:\n"
        "  infer   RVC-GGML   inference, GGUF model conversion, self-tests\n"
        "  sep     rvc-sep    Roformer source separation (vocals / instrumental)\n"
#ifdef RVC_TOOLS_HAVE_PREP
        "  prep    rvc-prep   training-data preprocessing (f0 / features / spectrogram cache)\n"
#endif
        "  train   rvc-train  training + inference-model export (separate process, rule R28)\n"
        "\n"
        "Examples:\n"
        "  %s infer --input song.wav --model models/<character>.gguf --output out.wav\n"
        "  %s sep models/roformers/<model>.gguf song.wav vocals.wav\n"
        "  %s prep --input dataset/ --exp work/cache --sr 48000 --version v2\n"
        "\n"
        "The binary also routes on its own file name: a copy or link named\n"
        "RVC-GGML / rvc-sep / rvc-prep / rvc-train behaves like that tool.\n",
        argv0, argv0, argv0, argv0);
}

// Directory of this executable (used to find the sibling rvc-train binary and
// to mirror the train wizard's search order).
std::string current_exe_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return {};
    }
    const fs::path p(buf);
#else
    std::error_code link_ec;
    const fs::path p = fs::read_symlink("/proc/self/exe", link_ec);
    if (link_ec || p.empty()) {
        return {};
    }
#endif
    std::error_code ec;
    const fs::path dir = p.parent_path();
    return fs::is_directory(dir, ec) ? dir.string() : std::string();
}

#ifndef _WIN32

// POSIX: replace this process with the tool (no shell, exact argv/exit code).
int forward_to(const std::string& exe_dir, const std::string& name,
               const std::vector<std::string>& args) {
    const std::string exe = exe_dir.empty() ? name : (fs::path(exe_dir) / name).string();
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    argv.push_back(const_cast<char*>(name.c_str()));
    for (const std::string& a : args) {
        argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);

    execv(exe.c_str(), argv.data());
    execvp(name.c_str(), argv.data());  // not next to us: fall back to PATH
    std::fprintf(stderr, "rvc-tools: cannot run %s: %s\n", name.c_str(), std::strerror(errno));
    return 1;
}

#else  // _WIN32

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) {
        return {};
    }
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    w.resize(static_cast<size_t>(n) - 1);
    return w;
}

// Quote one argument following the MSVCRT / CommandLineToArgvW rules.
std::wstring quote_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out = L"\"";
    for (auto it = arg.begin();; ++it) {
        size_t backslashes = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(backslashes * 2, L'\\');
            break;
        }
        if (*it == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(backslashes, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

// Start a child process and wait for it; returns the exit code or -1 when the
// process could not be started.
int spawn_windows(const std::string& exe, const std::vector<std::string>& args) {
    std::wstring cmd = quote_arg(utf8_to_wide(exe));
    for (const std::string& a : args) {
        cmd += L' ';
        cmd += quote_arg(utf8_to_wide(a));
    }
    std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr,
                        &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}

int forward_to(const std::string& exe_dir, const std::string& name,
               const std::vector<std::string>& args) {
    const std::string full = exe_dir.empty() ? name : (fs::path(exe_dir) / name).string();
    int rc = spawn_windows(full, args);
    if (rc < 0) {
        rc = spawn_windows(name, args);  // not next to us: let Windows search the PATH
    }
    if (rc < 0) {
        std::fprintf(stderr, "rvc-tools: cannot run %s (not found next to rvc-tools or on PATH)\n",
                     name.c_str());
        return 1;
    }
    return rc;
}

#endif  // _WIN32

} // namespace

int main(int argc, char** argv) {
    const char* argv0 = argc > 0 ? argv[0] : "rvc-tools";
    Tool tool = tool_from_program_name(argv0);
    int first_arg = 1;
    const bool via_program_name = tool != Tool::Unknown;

    if (tool == Tool::Unknown) {
        if (argc < 2) {
            print_usage(argv0);
            return 0;
        }
        const std::string arg1 = argv[1];
        tool = tool_from_subcommand(arg1);
        if (tool == Tool::Unknown) {
            if (!arg1.empty() && arg1[0] == '-') {
                std::fprintf(stderr,
                             "rvc-tools: '%s' looks like a tool argument.\n"
                             "           To run the inference CLI: rvc-tools infer %s ...\n",
                             arg1.c_str(), arg1.c_str());
            } else {
                std::fprintf(stderr, "rvc-tools: unknown tool '%s'\n", arg1.c_str());
            }
            print_usage(argv0);
            return 2;
        }
        first_arg = 2;
    }

    if (tool == Tool::Help) {
        print_usage(argv0);
        return 0;
    }

    if (tool == Tool::Train) {
        // R28: rvc-train stays a separate process; forward to the sibling binary.
        std::vector<std::string> tool_args;
        for (int i = first_arg; i < argc; ++i) {
            tool_args.push_back(argv[i]);
        }
#ifdef _WIN32
        return forward_to(current_exe_dir(), "rvc-train.exe", tool_args);
#else
        return forward_to(current_exe_dir(), "rvc-train", tool_args);
#endif
    }

    // Embedded tools: rebuild argv with a meaningful argv[0] so the tool's own
    // usage messages read "rvc-tools sep ..." (or just "rvc-sep" when invoked
    // through a file-name link).
    std::vector<std::string> storage;
    storage.reserve(static_cast<size_t>(argc - first_arg) + 1);
    const std::string self = fs::path(argv0).filename().string();
    storage.push_back(via_program_name ? self : self + " " + canonical_subcommand(tool));
    for (int i = first_arg; i < argc; ++i) {
        storage.push_back(argv[i]);
    }
    std::vector<char*> shifted;
    shifted.reserve(storage.size() + 1);
    for (std::string& s : storage) {
        shifted.push_back(s.data());
    }
    shifted.push_back(nullptr);
    const int shifted_argc = static_cast<int>(storage.size());

    switch (tool) {
        case Tool::Infer:
            return rvc_ggml_cli_main(shifted_argc, shifted.data());
        case Tool::Sep:
            return rvc_sep_cli_main(shifted_argc, shifted.data());
        case Tool::Prep:
#ifdef RVC_TOOLS_HAVE_PREP
            return rvc_prep_cli_main(shifted_argc, shifted.data());
#else
            std::fprintf(stderr,
                         "rvc-tools: this build does not include rvc-prep "
                         "(configured without the training project)\n");
            return 2;
#endif
        default:
            print_usage(argv0);
            return 2;
    }
}
