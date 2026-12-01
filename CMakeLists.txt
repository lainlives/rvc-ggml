# RVC-GGML monorepo — top-level build (builds the complete project).
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#
# Targets (all binaries land in <build>/bin):
#   RVC-GGML    inference + GGUF model conversion CLI        (rvc-ggml)
#   rvc-sep     Roformer source separation CLI               (rvc-sep-ggml)
#   rvc-prep    training-data preprocessing CLI              (rvc-train-ggml)
#   rvc-train   training + inference-model export CLI        (rvc-train-ggml)
#   rvc-ui      Qt6 desktop UI                               (rvc-ui, skipped when Qt6 is missing)
#
# Options:
#   RVC_BUILD_TRAIN (ON)   include rvc-train-ggml; it cascade-adds rvc-ggml and
#                          rvc-sep-ggml. Set OFF for a lighter inference-only
#                          build (no train.cpp submodule needed).
#   RVC_BUILD_UI    (ON)   include the Qt6 UI (Qt6 Widgets; skipped with a
#                          warning when Qt6 is not installed).
#   RVC_MULTICALL   (OFF)  build a single "rvc-tools" binary that contains the
#                          ggml-based tools (RVC-GGML / rvc-sep / rvc-prep) as
#                          subcommands (infer / sep / prep) and skip the three
#                          individual executables. rvc-train stays a separate
#                          executable: project rule R28 forbids the ggml and
#                          traincpp Vulkan backends in one process, so
#                          "rvc-tools train ..." forwards to it as a subprocess.
#
# Vulkan / CUDA are configured through the rvc-ggml options (RVC_VULKAN, RVC_CUDA,
# TRC_VULKAN for train.cpp); a local ggml checkout can be selected with
# -DRVC_GGML_DIR=<path>.  See AGENTS.md for platform notes.

cmake_minimum_required(VERSION 3.20)

project(RVC VERSION 0.1.0 LANGUAGES C CXX)

# Unified output directories: every subproject puts its binaries in <top>/bin
# (subprojects keep their own defaults when configured standalone).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/bin)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/lib)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${_cfg} ${CMAKE_BINARY_DIR}/lib)
endforeach()

option(RVC_BUILD_TRAIN "Include rvc-train-ggml (preprocessing + training)" ON)
option(RVC_BUILD_UI    "Include the Qt6 UI (rvc-ui)" ON)
option(RVC_MULTICALL   "Build one rvc-tools multicall binary instead of the individual ggml CLIs" OFF)

# On MSVC the ggml-based targets use the static CRT (rvc_core forces it in
# rvc-ggml). rvc-sep-ggml and rvc-tools honour this flag so the separator
# objects match when the multicall binary links them; rvc-ui keeps the compiler
# default because Qt is built against the dynamic CRT. Standalone subproject
# builds never see this flag and keep their previous behaviour.
if(MSVC)
    set(RVC_MSVC_STATIC_CRT ON)
endif()

# The per-subproject CLI switches are managed by RVC_MULTICALL here (standalone
# subproject builds keep their own ON defaults). They are forced on every
# configure so flipping RVC_MULTICALL back off restores the individual
# executables instead of leaving cached OFF values behind.
if(RVC_MULTICALL)
    set(_rvc_individual_clis OFF)
    message(STATUS "[rvc] RVC_MULTICALL=ON: the individual RVC-GGML / rvc-sep / rvc-prep executables are replaced by rvc-tools")
else()
    set(_rvc_individual_clis ON)
endif()
set(RVC_BUILD_CLI       ${_rvc_individual_clis} CACHE BOOL "rvc-ggml: build the RVC-GGML executable (managed by RVC_MULTICALL in the top-level build)" FORCE)
set(RVC_SEP_BUILD_CLI   ${_rvc_individual_clis} CACHE BOOL "rvc-sep-ggml: build the rvc-sep executable (managed by RVC_MULTICALL in the top-level build)" FORCE)
set(RVCT_BUILD_PREP_CLI ${_rvc_individual_clis} CACHE BOOL "rvc-train-ggml: build the rvc-prep executable (managed by RVC_MULTICALL in the top-level build)" FORCE)

# ---------------------------------------------------------------- subprojects
if(RVC_BUILD_TRAIN)
    # rvc-train-ggml cascade-adds rvc-ggml (rvc_core + RVC-GGML) and
    # rvc-sep-ggml (rvc_sep_core + rvc-sep).
    add_subdirectory(rvc-train-ggml "${CMAKE_BINARY_DIR}/_deps/rvc-train")
else()
    add_subdirectory(rvc-ggml     "${CMAKE_BINARY_DIR}/_deps/rvc-ggml")
    add_subdirectory(rvc-sep-ggml "${CMAKE_BINARY_DIR}/_deps/rvc-sep")
endif()

if(RVC_MULTICALL)
    add_subdirectory(rvc-tools "${CMAKE_BINARY_DIR}/_deps/rvc-tools")
endif()

if(RVC_BUILD_UI)
    find_package(Qt6 QUIET COMPONENTS Widgets)
    if(Qt6_FOUND)
        add_subdirectory(rvc-ui "${CMAKE_BINARY_DIR}/_deps/rvc-ui")
    else()
        message(WARNING
            "[rvc] Qt6 Widgets was not found; skipping rvc-ui "
            "(install Qt6 or configure with -DRVC_BUILD_UI=OFF)")
    endif()
endif()

# Let `ctest --test-dir <build>` pick up the tests registered by the subprojects
# (rvc-ui registers resample/normalize/tool-command tests when built).
enable_testing()

message(STATUS "")
message(STATUS "[rvc] top-level build configuration")
message(STATUS "[rvc]   train project (rvc-train-ggml) : ${RVC_BUILD_TRAIN}")
message(STATUS "[rvc]   multicall binary (rvc-tools)  : ${RVC_MULTICALL}")
message(STATUS "[rvc]   Qt6 UI (rvc-ui)               : ${RVC_BUILD_UI}")
message(STATUS "[rvc]   binaries                       : ${CMAKE_BINARY_DIR}/bin")
