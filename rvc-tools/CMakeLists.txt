# rvc-tools — multicall binary for the ggml-based RVC tools.
#
# Added by the top-level CMakeLists.txt when -DRVC_MULTICALL=ON. It links the
# already-configured rvc_core / rvc_sep_core / rvc_prep_core targets and the
# per-tool main.cpp files; those are compiled with RVC_MULTICALL_TOOLS so their
# plain main() is suppressed and the dispatcher in main.cpp calls their
# rvc_<tool>_cli_main entry points instead.
#
# rvc-train is intentionally not part of this binary: project rule R28 keeps the
# ggml and traincpp Vulkan backends in separate processes. "rvc-tools train"
# forwards to the rvc-train executable at run time (see main.cpp).

if(NOT TARGET rvc_core OR NOT TARGET rvc_sep_core)
    message(FATAL_ERROR
        "rvc-tools requires rvc_core and rvc_sep_core; configure the repository root "
        "with -DRVC_MULTICALL=ON instead of building this directory standalone")
endif()

set(RVC_TOOLS_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
    "${CMAKE_SOURCE_DIR}/rvc-ggml/src/main.cpp"
    "${CMAKE_SOURCE_DIR}/rvc-sep-ggml/cli/main.cpp"
)
set(RVC_TOOLS_LIBS rvc_core rvc_sep_core)

if(TARGET rvc_prep_core)
    list(APPEND RVC_TOOLS_SOURCES "${CMAKE_SOURCE_DIR}/rvc-train-ggml/src/main_prep.cpp")
    list(APPEND RVC_TOOLS_LIBS rvc_prep_core)
endif()

add_executable(rvc-tools ${RVC_TOOLS_SOURCES})
target_compile_definitions(rvc-tools PRIVATE RVC_MULTICALL_TOOLS)
target_link_libraries(rvc-tools PRIVATE ${RVC_TOOLS_LIBS})

if(TARGET rvc_prep_core)
    target_compile_definitions(rvc-tools PRIVATE RVC_TOOLS_HAVE_PREP)
endif()

if(MSVC)
    # /utf-8: the per-tool sources are UTF-8 (rvc-ggml/src/main.cpp carries a BOM,
    # main_prep.cpp / main.cpp do not); /W3 matches the individual CLIs.
    target_compile_options(rvc-tools PRIVATE /utf-8 /W3)
    set_property(TARGET rvc-tools PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
