// tool_command_test.cpp — tool resolution regression test.
//
// Individual executables (RVC-GGML / rvc-sep / rvc-prep / rvc-train) must win;
// the multicall "rvc-tools" binary is the fallback and resolves to
// program = rvc-tools, prefix = <subcommand>.
#include "paths.h"

#include <QDir>
#include <QFile>

#include <cstdio>

namespace {

bool check(const char* label, bool ok) {
    std::printf("%-32s %s\n", label, ok ? "ok" : "FAIL");
    return ok;
}

bool write_stub(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly)) {
        return false;
    }
    file.write("#!/bin/sh\nexit 0\n");
    return true;
}

QString tool_file(const QString& dir, const QString& base) {
    return QDir(dir).filePath(paths::tool_name(base));
}

} // namespace

int main() {
    const QString dir = QDir::tempPath() + QStringLiteral("/rvc_ui_tool_command_test");
    QDir(dir).removeRecursively();
    QDir().mkpath(dir);
    qputenv("RVC_TOOLS_DIR", dir.toLocal8Bit());

    bool ok = true;

    // Nothing installed: every tool is missing.
    ok = check("missing tool", !paths::tool_command(QStringLiteral("rvc-sep")).ok()) && ok;

    // Multicall only: the ggml tools resolve to rvc-tools + subcommand.
    ok = write_stub(tool_file(dir, QStringLiteral("rvc-tools"))) && ok;
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("rvc-sep"));
        ok = check("rvc-sep -> rvc-tools sep",
                   t.ok() && QFileInfo(t.program).fileName() == paths::tool_name(QStringLiteral("rvc-tools")) &&
                       t.prefix == QStringList{QStringLiteral("sep")}) &&
             ok;
    }
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("RVC-GGML"));
        ok = check("RVC-GGML -> rvc-tools infer", t.ok() && t.prefix == QStringList{QStringLiteral("infer")}) && ok;
    }
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("rvc-prep"));
        ok = check("rvc-prep -> rvc-tools prep", t.ok() && t.prefix == QStringList{QStringLiteral("prep")}) && ok;
    }
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("rvc-train"));
        ok = check("rvc-train -> rvc-tools train", t.ok() && t.prefix == QStringList{QStringLiteral("train")}) && ok;
    }
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("rvc-not-a-tool"));
        ok = check("unknown name stays missing", !t.ok()) && ok;
    }

    // An individual executable wins over the multicall fallback.
    ok = write_stub(tool_file(dir, QStringLiteral("rvc-sep"))) && ok;
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("rvc-sep"));
        ok = check("individual executable wins",
                   t.ok() && t.prefix.isEmpty() &&
                       QFileInfo(t.program).fileName() == paths::tool_name(QStringLiteral("rvc-sep"))) &&
             ok;
    }
    {
        const paths::ToolCommand t = paths::tool_command(QStringLiteral("RVC-GGML"));
        ok = check("other tools keep the fallback", t.ok() && t.prefix == QStringList{QStringLiteral("infer")}) && ok;
    }

    QDir(dir).removeRecursively();
    return ok ? 0 : 1;
}
