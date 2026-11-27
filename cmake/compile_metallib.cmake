# compile_metallib.cmake
#
# Compile a set of .metal source files into a single default.metallib via
#     .metal --[xcrun metal]--> .air --[xcrun metallib]--> default.metallib
#
# This is the qgt-style precompiled path: zero runtime compile cost, and the
# resulting .metallib loads via [MTLDevice newDefaultLibraryWithBundle:] or
# [MTLDevice newLibraryWithURL:].
#
# Usage:
#   include(compile_metallib)
#   tc_compile_metallib(
#       TARGET    tensorcore_metallib
#       SOURCES   ${TC_METAL_SOURCES}
#       OUTPUT    ${CMAKE_CURRENT_BINARY_DIR}/default.metallib
#       FLAGS     -ffast-math -mmacosx-version-min=12.0
#       STD       metal3.0
#       STRICT_SOURCES ${TC_METAL_STRICT_SOURCES}   # optional
#   )
#
# STRICT_SOURCES are compiled with -fno-fast-math -ffp-contract=off appended
# to FLAGS and linked into the same metallib. They hold the bitwise
# (GeoRefine) kernels, whose FMA chains must not be reassociated or
# contracted; the default fast-math mode would break their CPU-reference
# equality (METAL_PORT_REFERENCE_20260925 s9).

find_program(TC_XCRUN_EXECUTABLE xcrun)

function(tc_compile_metallib)
    cmake_parse_arguments(TC_MLIB
        ""
        "TARGET;OUTPUT;STD"
        "SOURCES;FLAGS;STRICT_SOURCES"
        ${ARGN}
    )

    if(NOT APPLE)
        message(STATUS
            "runtime backend probe target=tc_compile_metallib "
            "backend_native_available=\"unavailable\" backend=metal reason=non_apple_platform")
        message(FATAL_ERROR "tc_compile_metallib requires Apple platform")
    endif()
    if(NOT TC_MLIB_TARGET)
        message(FATAL_ERROR "tc_compile_metallib: TARGET is required")
    endif()
    if(NOT TC_MLIB_OUTPUT)
        message(FATAL_ERROR "tc_compile_metallib: OUTPUT is required")
    endif()
    if(NOT TC_MLIB_SOURCES)
        message(FATAL_ERROR "tc_compile_metallib: SOURCES is required")
    endif()
    if(NOT TC_XCRUN_EXECUTABLE)
        message(STATUS
            "runtime backend probe target=tc_compile_metallib "
            "backend_native_available=\"unavailable\" backend=metal reason=xcrun_missing")
        message(FATAL_ERROR "tc_compile_metallib: xcrun was not found; install Xcode command line tools")
    endif()
    if(NOT TC_MLIB_STD)
        # Metal 3.0 = macOS 13+. Metal 3.1 = macOS 14+ (bf16). Metal 3.2 = macOS 15+.
        set(TC_MLIB_STD "metal3.1")
    endif()

    execute_process(
        COMMAND "${TC_XCRUN_EXECUTABLE}" -sdk macosx -find metal
        OUTPUT_VARIABLE _tc_metal_tool
        ERROR_VARIABLE _tc_metal_tool_error
        RESULT_VARIABLE _tc_metal_tool_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _tc_metal_tool_result EQUAL 0 OR NOT _tc_metal_tool)
        message(STATUS
            "runtime backend probe target=tc_compile_metallib "
            "backend_native_available=\"unavailable\" backend=metal reason=metal_compiler_missing")
        message(FATAL_ERROR
            "tc_compile_metallib: xcrun could not locate the Metal compiler "
            "(xcrun -sdk macosx -find metal failed: ${_tc_metal_tool_error})")
    endif()

    execute_process(
        COMMAND "${TC_XCRUN_EXECUTABLE}" -sdk macosx -find metallib
        OUTPUT_VARIABLE _tc_metallib_tool
        ERROR_VARIABLE _tc_metallib_tool_error
        RESULT_VARIABLE _tc_metallib_tool_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT _tc_metallib_tool_result EQUAL 0 OR NOT _tc_metallib_tool)
        message(STATUS
            "runtime backend probe target=tc_compile_metallib "
            "backend_native_available=\"unavailable\" backend=metal reason=metallib_linker_missing")
        message(FATAL_ERROR
            "tc_compile_metallib: xcrun could not locate the metallib linker "
            "(xcrun -sdk macosx -find metallib failed: ${_tc_metallib_tool_error})")
    endif()
    message(STATUS
        "runtime backend probe target=tc_compile_metallib "
        "backend_native_available=\"created\" backend=metal "
        "metal_tool=${_tc_metal_tool} metallib_tool=${_tc_metallib_tool}")

    string(MAKE_C_IDENTIFIER "${TC_MLIB_TARGET}" _target_stem)
    set(_air_dir "${CMAKE_CURRENT_BINARY_DIR}/metal_air/${_target_stem}")
    file(MAKE_DIRECTORY "${_air_dir}")

    set(_air_files "")
    set(_tc_strict_abs "")
    foreach(_strict_src IN LISTS TC_MLIB_STRICT_SOURCES)
        get_filename_component(_strict_abs "${_strict_src}" ABSOLUTE)
        list(APPEND _tc_strict_abs "${_strict_abs}")
    endforeach()
    foreach(_metal_src IN LISTS TC_MLIB_SOURCES TC_MLIB_STRICT_SOURCES)
        get_filename_component(_metal_abs "${_metal_src}" ABSOLUTE)
        get_filename_component(_metal_dir "${_metal_abs}" DIRECTORY)
        file(RELATIVE_PATH _rel_metal_src "${CMAKE_CURRENT_SOURCE_DIR}" "${_metal_abs}")
        if(_rel_metal_src MATCHES "^\\.\\.")
            set(_rel_metal_src "${_metal_abs}")
        endif()
        get_filename_component(_rel_metal_dir "${_rel_metal_src}" DIRECTORY)
        if(NOT _rel_metal_dir)
            set(_rel_metal_dir ".")
        endif()
        string(MAKE_C_IDENTIFIER "${_rel_metal_src}" _air_stem)
        set(_src_flags ${TC_MLIB_FLAGS})
        if("${_metal_abs}" IN_LIST _tc_strict_abs)
            list(APPEND _src_flags -fno-fast-math -ffp-contract=off)
        endif()
        set(_variant_key "${TC_MLIB_TARGET}|${TC_MLIB_STD}|${_src_flags}|${_metal_abs}")
        string(SHA1 _air_hash "${_variant_key}")
        string(SUBSTRING "${_air_hash}" 0 12 _air_hash_short)
        set(_air "${_air_dir}/${_air_stem}-${_air_hash_short}.air")
        set(_depfile "${_air_dir}/${_air_stem}-${_air_hash_short}.d")

        add_custom_command(
            OUTPUT  "${_air}"
            COMMAND "${TC_XCRUN_EXECUTABLE}" -sdk macosx metal
                        -std=${TC_MLIB_STD}
                        -I "${_rel_metal_dir}"
                        -MMD
                        -MP
                        -MF "${_depfile}"
                        -MT "${_air}"
                        "-fdebug-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
                        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
                        -fdebug-compilation-dir=.
                        -ffile-compilation-dir=.
                        -fdiagnostics-absolute-paths
                        -fdiagnostics-show-note-include-stack
                        ${_src_flags}
                        -c "${_rel_metal_src}"
                        -o "${_air}"
            DEPENDS "${_metal_abs}"
            DEPFILE "${_depfile}"
            BYPRODUCTS "${_depfile}"
            COMMENT "Compiling Metal kernel: ${_rel_metal_src} -> ${_air_stem}-${_air_hash_short}.air"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            VERBATIM
        )
        list(APPEND _air_files "${_air}")
    endforeach()

    list(LENGTH _air_files _air_count)
    add_custom_command(
        OUTPUT  "${TC_MLIB_OUTPUT}"
        COMMAND "${TC_XCRUN_EXECUTABLE}" -sdk macosx metallib
                    ${_air_files}
                    -o "${TC_MLIB_OUTPUT}"
        DEPENDS ${_air_files}
        COMMENT "Linking Metal library (${_air_count} AIR files): ${TC_MLIB_OUTPUT}"
        VERBATIM
    )

    add_custom_target(${TC_MLIB_TARGET} ALL DEPENDS "${TC_MLIB_OUTPUT}")
endfunction()
