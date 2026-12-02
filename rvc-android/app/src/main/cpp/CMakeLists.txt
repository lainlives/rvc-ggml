# RVC-GGML Android — native JNI bridge.
#
# Builds one shared library per ABI containing the ggml-based RVC tools
# (inference + Roformer separation) plus the small JNI dispatcher in
# rvc_jni.cpp. The tool entry points rvc_ggml_cli_main / rvc_sep_cli_main come
# from the per-tool main.cpp files compiled with -DRVC_MULTICALL_TOOLS (the same
# mechanism as the desktop rvc-tools binary).
#
# Vulkan is ON: real devices use it; emulators without a Vulkan device fall back
# to the CPU backend at runtime (ggml device enumeration simply reports none).
#
# ggml: uses RVC_GGML_DIR when provided (-Prvc.ggmlDir=... from Gradle),
# otherwise downloads the official v0.23.0 tarball into rvc-android/.ggml-cache
# once and applies rvc-ggml/patches/ggml-vulkan-matmul-n-split.patch.

cmake_minimum_required(VERSION 3.22)
project(rvc_jni C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(RVC_MONOREPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
set(RVC_CACHE_DIR "${RVC_MONOREPO_ROOT}/rvc-android/.ggml-cache" CACHE PATH "Shared Android dependency cache")
set(RVC_VULKAN ON CACHE BOOL "ggml Vulkan backend")

# ---------------------------------------------------------------- ggml source
set(RVC_GGML_DIR "" CACHE PATH "Local patched ggml source (v0.23.0); fetched when empty")
if(NOT RVC_GGML_DIR)
    set(_rvc_ggml "${RVC_CACHE_DIR}/ggml-0.23.0")
    if(NOT EXISTS "${_rvc_ggml}/CMakeLists.txt")
        message(STATUS "[rvc-android] fetching ggml v0.23.0 into ${RVC_CACHE_DIR}")
        file(MAKE_DIRECTORY "${RVC_CACHE_DIR}/download" "${RVC_CACHE_DIR}/extract")
        file(DOWNLOAD "https://codeload.github.com/ggml-org/ggml/tar.gz/refs/tags/v0.23.0"
             "${RVC_CACHE_DIR}/download/ggml-v0.23.0.tar.gz" STATUS _dl TLS_VERIFY ON)
        list(GET _dl 0 _dl_code)
        if(NOT _dl_code EQUAL 0)
            message(FATAL_ERROR "[rvc-android] ggml download failed: ${_dl}")
        endif()
        file(ARCHIVE_EXTRACT INPUT "${RVC_CACHE_DIR}/download/ggml-v0.23.0.tar.gz"
             DESTINATION "${RVC_CACHE_DIR}/extract")
        file(GLOB _ggml_dirs "${RVC_CACHE_DIR}/extract/ggml-*")
        list(LENGTH _ggml_dirs _ggml_dir_count)
        if(NOT _ggml_dir_count EQUAL 1)
            message(FATAL_ERROR "[rvc-android] unexpected ggml archive layout: ${_ggml_dirs}")
        endif()
        file(RENAME "${_ggml_dirs}" "${_rvc_ggml}")

        find_program(_rvc_git git)
        if(_rvc_git)
            # Both RVC patches are required (see rvc-ggml/patches/README.md):
            # the N-split matmul fix and the Vulkan BDA 1.2-only guard.
            foreach(_rvc_patch_name ggml-vulkan-matmul-n-split ggml-vulkan-bda-1.2-only)
                execute_process(
                    COMMAND "${_rvc_git}" apply --whitespace=nowarn
                            "${RVC_MONOREPO_ROOT}/rvc-ggml/patches/${_rvc_patch_name}.patch"
                    WORKING_DIRECTORY "${_rvc_ggml}"
                    RESULT_VARIABLE _patch_rc
                    ERROR_VARIABLE _patch_err)
                if(NOT _patch_rc EQUAL 0)
                    message(FATAL_ERROR "[rvc-android] ${_rvc_patch_name}.patch failed: ${_patch_err}")
                endif()
                message(STATUS "[rvc-android] applied ${_rvc_patch_name}.patch")
            endforeach()
        else()
            message(WARNING
                "[rvc-android] git not found; apply rvc-ggml/patches/"
                "ggml-vulkan-matmul-n-split.patch to ${_rvc_ggml} manually")
        endif()
    endif()
    set(RVC_GGML_DIR "${_rvc_ggml}" CACHE PATH "patched ggml source" FORCE)
endif()

# ---------------------------------------------------------------- Vulkan-Hpp
# ggml's Vulkan backend includes <vulkan/vulkan.hpp>; the NDK ships only the C
# headers. Stage the host's Vulkan-Hpp headers next to the cache and expose them
# to the target (vulkan.h itself then also comes from the staged copy).
if(RVC_VULKAN)
    set(_rvc_vulkan_hpp "${RVC_CACHE_DIR}/vulkan-hpp/include")
    if(NOT EXISTS "${_rvc_vulkan_hpp}/vulkan/vulkan.hpp" OR
       NOT EXISTS "${_rvc_vulkan_hpp}/vk_video/vulkan_video_codec_av1std.h")
        foreach(_cand "$ENV{VULKAN_SDK}/include" "/usr/include" "/usr/local/include")
            if(EXISTS "${_cand}/vulkan/vulkan.hpp")
                file(COPY "${_cand}/vulkan" DESTINATION "${_rvc_vulkan_hpp}")
                # vulkan_core.h includes "vk_video/..." relative to the parent dir
                if(EXISTS "${_cand}/vk_video")
                    file(COPY "${_cand}/vk_video" DESTINATION "${_rvc_vulkan_hpp}")
                endif()
                message(STATUS "[rvc-android] staged Vulkan headers from ${_cand}")
                break()
            endif()
        endforeach()
    endif()
    if(NOT EXISTS "${_rvc_vulkan_hpp}/vulkan/vulkan.hpp")
        message(FATAL_ERROR
            "[rvc-android] vulkan.hpp not found. Install the Vulkan SDK or the "
            "vulkan-headers/vulkan-hpp package (checked VULKAN_SDK, /usr/include, "
            "/usr/local/include).")
    endif()

    # SPIR-V headers (spirv/unified1/*.hpp) come from the same host packages; the
    # config package adds /usr/include, which CMake drops as an implicit include
    # directory — in a cross build that path is not searched, so stage a copy.
    set(_rvc_spirv "${RVC_CACHE_DIR}/spirv-headers/include")
    if(NOT EXISTS "${_rvc_spirv}/spirv/unified1/spirv.hpp")
        foreach(_cand "$ENV{VULKAN_SDK}/include" "/usr/include" "/usr/local/include")
            if(EXISTS "${_cand}/spirv/unified1/spirv.hpp")
                file(COPY "${_cand}/spirv" DESTINATION "${_rvc_spirv}")
                message(STATUS "[rvc-android] staged SPIR-V headers from ${_cand}")
                break()
            endif()
        endforeach()
    endif()
    if(NOT EXISTS "${_rvc_spirv}/spirv/unified1/spirv.hpp")
        message(FATAL_ERROR
            "[rvc-android] spirv/unified1/spirv.hpp not found. Install the Vulkan SDK "
            "or the SPIRV-Headers package.")
    endif()
endif()

# SPIRV-Headers is a *host* package required by ggml's Vulkan backend. The NDK
# toolchain only searches inside the sysroot, so probe the usual host locations
# when the caller (or the Vulkan SDK environment) did not provide one.
if(NOT SPIRV-Headers_DIR)
    foreach(_spirv
            "$ENV{VULKAN_SDK}/Lib/cmake/SPIRV-Headers"
            "$ENV{VULKAN_SDK}/share/cmake/SPIRV-Headers"
            "/usr/share/cmake/SPIRV-Headers"
            "/usr/lib/cmake/SPIRV-Headers"
            "/usr/lib64/cmake/SPIRV-Headers"
            "/usr/local/share/cmake/SPIRV-Headers")
        if(EXISTS "${_spirv}/SPIRV-HeadersConfig.cmake")
            set(SPIRV-Headers_DIR "${_spirv}" CACHE PATH "SPIRV-Headers package (host)" FORCE)
            break()
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------- RVC projects
# SPIR-V target environment for the generated shaders. Leave empty for ggml's
# default (vulkan1.2); older drivers that reject SPIR-V 1.5 can be targeted with
# -DGGML_VULKAN_SPIRV_TARGET_ENV=vulkan1.1 (note: some ggml shaders need 1.4+).
set(GGML_VULKAN_SPIRV_TARGET_ENV "" CACHE STRING
    "glslc --target-env override for the Vulkan shaders (empty = ggml default)")

set(RVC_BUILD_CLI OFF CACHE BOOL "no standalone RVC-GGML CLI on Android" FORCE)
add_subdirectory("${RVC_MONOREPO_ROOT}/rvc-ggml" "${CMAKE_BINARY_DIR}/rvc-ggml")

if(RVC_VULKAN AND TARGET ggml-vulkan)
    target_include_directories(ggml-vulkan PRIVATE
        "${_rvc_vulkan_hpp}"
        "${_rvc_spirv}")
endif()

set(RVC_SEP_BUILD_CLI OFF CACHE BOOL "no standalone rvc-sep CLI on Android" FORCE)
add_subdirectory("${RVC_MONOREPO_ROOT}/rvc-sep-ggml" "${CMAKE_BINARY_DIR}/rvc-sep")

# ---------------------------------------------------------------- JNI bridge
add_library(rvc_jni SHARED
    rvc_jni.cpp
    "${RVC_MONOREPO_ROOT}/rvc-ggml/src/main.cpp"
    "${RVC_MONOREPO_ROOT}/rvc-sep-ggml/cli/main.cpp"
)
target_compile_definitions(rvc_jni PRIVATE RVC_MULTICALL_TOOLS)
target_link_libraries(rvc_jni PRIVATE rvc_core rvc_sep_core android log)
