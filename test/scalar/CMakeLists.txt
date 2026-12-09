############################################################################
# Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         #
# Martin Renou                                                             #
# Copyright (c) QuantStack                                                 #
#                                                                          #
# Distributed under the terms of the BSD 3-Clause License.                 *
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. *
############################################################################

# doctest based unit tests for xsimd scalar math functions
# (include/xsimd/arch/xsimd_scalar_math.hpp). doctest is provided by the
# parent test/ directory (downloaded doctest.h or a found doctest package).
#
# Three independent test binaries are produced:
#  * test_xsimd_scalar_math  : basic scalar math entry points
#  * test_xsimd_scalar_perf  : performance comparison scalar vs libm
#  * test_xsimd_scalar_libm  : scalar implementation vs libm (float accuracy)
#  * test_xsimd_scalar_batch : scalar implementation vs batch, bit-exact,
#                              linked WITHOUT libm and verified as such.

# Each binary compiles the header standalone; DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
# is defined in the sources, so no separate implementation unit is needed.
function(xsimd_add_scalar_test tgt)
    add_executable(${tgt} ${ARGN})
    target_link_libraries(${tgt} PRIVATE xsimd)
    target_compile_features(${tgt} PRIVATE cxx_std_17)
    # Same architecture setup as test_xsimd in the parent directory, so
    # cross builds pass the right -march/-mfpu flags to these targets too.
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(XSIMD_ARM64_BASELINE "armv8.0")
    else()
        set(XSIMD_ARM64_BASELINE "armv8-a")
    endif()
    xsimd_target_set_arch(
        ${tgt}
        PRIVATE
        ARCH "${TARGET_ARCH}"
        ARM32_BASELINE "armv7-a"
        ARM64_BASELINE "${XSIMD_ARM64_BASELINE}"
        LOONGARCH64_BASELINE "loongarch64"
        PPC64_BASELINE "power8"
        RISCV64_BASELINE "rv64gc"
        S390X_BASELINE "z14"
        X86_32_BASELINE "i386"
        X86_64_BASELINE "x86-64"
    )
    # The parent test/CMakeLists.txt already set up doctest for test_xsimd
    # (either the doctest::doctest imported target or the downloaded
    # doctest.h in the build tree); reuse exactly that setup.
    if (TARGET doctest::doctest)
        target_link_libraries(${tgt} PRIVATE doctest::doctest)
    else()
        target_include_directories(${tgt} PRIVATE "${CMAKE_BINARY_DIR}/test")
    endif()
    add_test(NAME ${tgt} COMMAND ${tgt})
endfunction()

# Performance knob: compile the scalar math kernels without NaN/Inf
# special-case handling. The batch bit-exactness checks are skipped in
# this configuration (see test_scalar_math_batch.cpp).
option(XSIMD_SCALAR_FAST_MATH "Skip NaN/Inf special-case handling in scalar math kernels (performance)" OFF)

# Binary 1: basic scalar math entry points (no libm comparison).
xsimd_add_scalar_test(test_xsimd_scalar_math test_scalar_math.cpp)

# Binary 2b: performance comparison scalar kernels vs libm.
xsimd_add_scalar_test(test_xsimd_scalar_perf test_scalar_perf.cpp)

# Binary 2: scalar implementation vs system libm (float accuracy).
xsimd_add_scalar_test(test_xsimd_scalar_libm test_scalar_math_libm.cpp)
if (XSIMD_SCALAR_FAST_MATH)
    target_compile_definitions(test_xsimd_scalar_libm PRIVATE XSIMD_SCALAR_FAST_MATH)
endif()

# Binary 3: scalar implementation vs batch, bit-exact, NO libm.
# To keep libm out of the runtime image entirely:
#  - doctest is a header-only library compiled straight into the binary
#    (no nextafter / ceilf references to satisfy: xsimd provides
#    libm-free scalar nextafter and ceil);
#  - libc++/libc++abi are linked statically so the shared libc++.so
#    (whose DT_NEEDED would pull in libm.so.6) is not used;
#  - static libgcc_eh (unwind) + compiler-rt builtins replace libgcc_s;
#  - -nostdlib++ -nodefaultlibs keep the driver from re-adding the
#    shared libraries after ours.
xsimd_add_scalar_test(test_xsimd_scalar_batch
    test_scalar_math_batch.cpp)
if (XSIMD_SCALAR_FAST_MATH)
    target_compile_definitions(test_xsimd_scalar_batch PRIVATE XSIMD_SCALAR_FAST_MATH)
endif()
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    # sanitizer builds need their runtime libraries, which -nodefaultlibs
    # would strip; gcc on 32-bit x86 compiles __builtin_fma(f) to a libm
    # call even with -mfma; the no-libm link setup is only for plain
    # native 64-bit Linux.
    string(FIND "${CMAKE_CXX_FLAGS}${CMAKE_EXE_LINKER_FLAGS}" "-fsanitize" _sanitizer_pos)
    if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CROSSCOMPILING OR NOT _sanitizer_pos EQUAL -1
        OR (CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86|i[3-6]86|x86_64|amd64)"))
        message(STATUS "test_xsimd_scalar_batch: the no-libm link setup is native-64-bit-Linux-only; building without it")
    else()
    # -nostdlib++ is clang-only (gcc gained it in 11 and some CI images
    # still run gcc 10); -nodefaultlibs covers both.
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_link_options(test_xsimd_scalar_batch PRIVATE
            -nostdlib++ -nodefaultlibs -no-pie)
    else()
        target_link_options(test_xsimd_scalar_batch PRIVATE
            -nodefaultlibs -no-pie)
    endif()
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Ask the driver which C++ standard library it compiles against:
        # preprocessor macros are authoritative. -print-file-name merely
        # reports where libc++.a would be installed and echoes the
        # argument back when it is not, which misclassifies a clang that
        # uses libstdc++ headers on a system where libc++ is also
        # installed (e.g. Ubuntu).
        execute_process(
            COMMAND bash -c "echo '#include <vector>' | ${CMAKE_CXX_COMPILER} -E -dM -x c++ - 2>/dev/null | grep -q _LIBCPP_VERSION && echo libcpp || echo libstdcpp"
            OUTPUT_VARIABLE _clang_stdlib OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (_clang_stdlib STREQUAL "libcpp")
            # libc++ flavour
            target_link_libraries(test_xsimd_scalar_batch PRIVATE
                "-Wl,--start-group"
                -Wl,-Bstatic c++ c++abi
                "-Wl,--end-group"
                -Wl,-Bdynamic c pthread dl)
        else()
            # libstdc++ flavour clang: static libstdc++ + libgcc_eh.
            target_link_libraries(test_xsimd_scalar_batch PRIVATE
                "-Wl,--start-group"
                -Wl,-Bstatic stdc++ gcc_eh gcc
                "-Wl,--end-group"
                -Wl,-Bdynamic c pthread dl)
        endif()
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir
            OUTPUT_VARIABLE _clang_resdir OUTPUT_STRIP_TRAILING_WHITESPACE)
        # Ubuntu/Debian clang packages do not always ship the compiler-rt
        # builtins archive at the resource-dir location; fall back to the
        # distribution's llvm directory, then to libgcc for the builtins.
        set(_clang_builtins "${_clang_resdir}/lib/linux/libclang_rt.builtins-${CMAKE_SYSTEM_PROCESSOR}.a")
        if (NOT EXISTS "${_clang_builtins}")
            file(GLOB _clang_builtins_glob
                "/usr/lib/llvm-*/lib/clang/*/lib/linux/libclang_rt.builtins-${CMAKE_SYSTEM_PROCESSOR}.a")
            if (_clang_builtins_glob)
                list(GET _clang_builtins_glob 0 _clang_builtins)
            endif()
        endif()
        if (EXISTS "${_clang_builtins}")
            target_link_libraries(test_xsimd_scalar_batch PRIVATE
                "-Wl,--start-group" gcc_eh
                "${_clang_builtins}" c
                "-Wl,--end-group")
        else()
            message(STATUS "test_xsimd_scalar_batch: libclang_rt.builtins not found; relying on -lgcc for the builtins")
            target_link_libraries(test_xsimd_scalar_batch PRIVATE
                "-Wl,--start-group" gcc_eh gcc
                "-Wl,--end-group")
        endif()
    else()
        # libstdc++ flavour (GCC): static libstdc++ + libgcc_eh; libgcc
        # provides the builtins, no compiler-rt needed.
        target_link_libraries(test_xsimd_scalar_batch PRIVATE
            "-Wl,--start-group"
            -Wl,-Bstatic stdc++ gcc_eh gcc
            "-Wl,--end-group"
            -Wl,-Bdynamic c pthread dl)
        endif()
    endif()
endif()

# Verify the bit-exactness binary references no libm symbol.
add_custom_target(check_no_libm
    COMMAND ${CMAKE_COMMAND}
        -DMODEL=$<TARGET_FILE:test_xsimd_scalar_batch>
        -DNM=${CMAKE_NM}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNoLibm.cmake
    DEPENDS test_xsimd_scalar_batch
    VERBATIM)
