############################################################################
# Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         #
# Martin Renou                                                             #
# Copyright (c) QuantStack                                                 #
#                                                                          #
# Distributed under the terms of the BSD 3-Clause License.                 *
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. *
############################################################################

# FAMILY C (scalar vs batch, bit-exact, no libm) and FAMILY D (theoretical
# baseline via higher-precision references) test matrix, wired up from the
# single include(CMakeLists_baseline.cmake) line at the end of
# test/scalar/CMakeLists.txt. This file must stay self-contained: it only
# relies on variables and functions already defined by the parent file
# (xsimd_add_scalar_test, xsimd_get_target, TARGET_ARCH, doctest setup).
#
#  * test_scalar_batch_<arch>[_fastmath] : FAMILY C, linked WITHOUT libm
#    (no-libm machinery copied - not moved - from the parent CMakeLists.txt
#    and factored into xsimd_scalar_no_libm_link below); each has a
#    check_no_libm_<arch>[_fastmath] verification target.
#  * test_scalar_baseline_<arch>[_fastmath] : FAMILY D, references computed
#    in __float128 via libquadmath when available (NOT libm), long double
#    otherwise; MAY link libm.
#
# Configuration matrix (mirrors the parent file):
#   * x86    : avx2, avx512f, each strict / fast-math -> 4 binaries
#   * aarch64: neon, sve, each strict / fast-math    -> 4 binaries
#   * other  : one strict "default" build

include(CheckCXXSourceCompiles) # check_cxx_source_compiles for quadmath probe

# ---------------------------------------------------------------------------
# xsimd_add_scalar_test: copied verbatim from test/scalar/CMakeLists.txt
# (the parent file is owned by another change; do not move the original).
# ---------------------------------------------------------------------------
function(xsimd_add_scalar_test tgt)
    set(options FASTMATH)
    set(one_value_args ARCH)
    cmake_parse_arguments(ARG "${options}" "${one_value_args}" "" ${ARGN})
    if(NOT ARG_ARCH)
        set(ARG_ARCH "${TARGET_ARCH}")
    endif()
    add_executable(${tgt} ${ARG_UNPARSED_ARGUMENTS})
    target_link_libraries(${tgt} PRIVATE xsimd)
    # 32-bit x86 with GCC/Clang: doctest (2.5.x) pulls in <atomic> and the
    # compiler emits __atomic_fetch_add_4 calls that are not satisfied by
    # libgcc on i386; link libatomic when it is available.
    if(CMAKE_SIZEOF_VOID_P EQUAL 4
       AND CMAKE_SYSTEM_PROCESSOR MATCHES "^([xX]86_64|[aA][mM][dD]64|i[3-6]86|[xX]86)$"
       AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"
       AND NOT EMSCRIPTEN
       AND NOT CMAKE_SYSTEM_NAME STREQUAL "WASI")
        find_library(XSIMD_ATOMIC_LIB_BASELINE atomic PATHS ${CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES} PATH_SUFFIXES 32)
        if(XSIMD_ATOMIC_LIB_BASELINE)
            target_link_libraries(${tgt} PRIVATE ${XSIMD_ATOMIC_LIB_BASELINE})
        else()
            target_link_libraries(${tgt} PRIVATE atomic)
        endif()
    endif()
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
        ARCH "${ARG_ARCH}"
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
    # GCC 15 dropped support for -mno-avx512er / -mno-avx512pf (the
    # Knights Landing-only extensions); Architecture.cmake (shared with
    # non-test code, out of scope here) still passes them for avx512f,
    # which is a hard error on GCC >= 15. Strip them per-target when the
    # compiler does not understand them so the avx512f matrix binaries
    # keep building.
    if(ARG_ARCH MATCHES "^avx512")
        foreach(_flag -mno-avx512er -mno-avx512pf)
            string(REPLACE "-" "" _name "${_flag}")
            check_cxx_compiler_flag("${_flag}" XSIMD_SCALAR_SUPPORTS_${_name})
            if(NOT XSIMD_SCALAR_SUPPORTS_${_flag})
                get_target_property(_opts ${tgt} COMPILE_OPTIONS)
                if(_opts)
                    list(REMOVE_ITEM _opts "${_flag}")
                    set_target_properties(${tgt} PROPERTIES COMPILE_OPTIONS "${_opts}")
                endif()
            endif()
        endforeach()
    endif()
    # avx2 / avx512f configurations imply FMA for the scalar kernels:
    # -mavx2 / -mav512f alone leave FMA off, so add -mfma explicitly
    # (mirrors xsimd_enable_fma3-style FMA3 enabling).
    if(ARG_ARCH MATCHES "^avx(2|512)" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        check_cxx_compiler_flag("-mfma" XSIMD_SCALAR_COMPILER_SUPPORTS_MFMA)
        if(XSIMD_SCALAR_COMPILER_SUPPORTS_MFMA)
            target_compile_options(${tgt} PRIVATE -mfma)
        else()
            message(STATUS "${tgt}: compiler does not support -mfma; building without FMA")
        endif()
    endif()
    if(ARG_FASTMATH)
        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            target_compile_options(${tgt} PRIVATE /fp:fast)
        else()
            target_compile_options(${tgt} PRIVATE -ffast-math)
        endif()
        target_compile_definitions(${tgt} PRIVATE XSIMD_SCALAR_FAST_MATH)
    endif()
    # Register the test, gated on the host actually having the required
    # CPU features (see xsimd_scalar_add_gated_test in the parent
    # CMakeLists.txt): avx512f matrix binaries build everywhere but only
    # run on hosts with AVX-512; the wrapper maps SIGILL to a SKIP line.
    if(COMMAND xsimd_scalar_add_gated_test)
        xsimd_scalar_add_gated_test(${tgt} "${ARG_ARCH}")
    else()
        add_test(NAME ${tgt} COMMAND ${tgt})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# xsimd_scalar_no_libm_link(<target>)
#
# The no-libm static link setup, factored out of the parent
# test/scala/r/CMakeLists.txt setup for test_xsimd_scalar_batch (copied,
# not moved: the parent targets keep their own inline copy):
#  - libc++/libc++abi are linked statically so the shared libc++.so
#    (whose DT_NEEDED would pull in libm.so.6) is not used;
#  - static libgcc_eh (unwind) + builtins replace libgcc_s;
#  - -nodefaultlibs keep the driver from re-adding the shared libraries
#    after ours;
#  - sanitizer, cross, and 32-bit x86 builds fall back to a normal link.
# ---------------------------------------------------------------------------
function(xsimd_scalar_no_libm_link tgt)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        # sanitizer builds need their runtime libraries, which -nodefaultlibs
        # would strip; gcc on 32-bit x86 compiles __builtin_fma(f) to a libm
        # call even with -mfma; the no-libm link setup is only for plain
        # native 64-bit Linux.
        string(FIND "${CMAKE_CXX_FLAGS}${CMAKE_EXE_LINKER_FLAGS}" "-fsanitize" _sanitizer_pos)
        if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_CROSSCOMPILING OR NOT _sanitizer_pos EQUAL -1
            OR (CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86|i[3-6]86|x86_64|amd64)"))
            message(STATUS "${tgt}: the no-libm link setup is native-64-bit-Linux-only; building without it")
        else()
            # -nostdlib++ is clang-only (gcc gained it in 11 and some CI images
            # still run gcc 10); -nodefaultlibs covers both.
            if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_link_options(${tgt} PRIVATE
                    -nostdlib++ -nodefaultlibs -no-pie)
            else()
                target_link_options(${tgt} PRIVATE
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
                    target_link_libraries(${tgt} PRIVATE
                        "-Wl,--start-group"
                        -Wl,-Bstatic c++ c++abi
                        "-Wl,--end-group"
                        -Wl,-Bdynamic c pthread dl)
                else()
                    # libstdc++ flavour clang: static libstdc++ + libgcc_eh.
                    target_link_libraries(${tgt} PRIVATE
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
                    target_link_libraries(${tgt} PRIVATE
                        "-Wl,--start-group" gcc_eh
                        "${_clang_builtins}" c
                        "-Wl,--end-group")
                else()
                    message(STATUS "${tgt}: libclang_rt.builtins not found; relying on -lgcc for the builtins")
                    target_link_libraries(${tgt} PRIVATE
                        "-Wl,--start-group" gcc_eh gcc
                        "-Wl,--end-group")
                endif()
            else()
                # libstdc++ flavour (GCC): static libstdc++ + libgcc_eh; libgcc
                # provides the builtins, no compiler-rt needed.
                target_link_libraries(${tgt} PRIVATE
                    "-Wl,--start-group"
                    -Wl,-Bstatic stdc++ gcc_eh gcc
                    "-Wl,--end-group"
                    -Wl,-Bdynamic c pthread dl)
            endif()
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# FAMILY C: scalar vs batch, bit-exact, no libm.
# ---------------------------------------------------------------------------
xsimd_get_target(XSIMD_BASELINE_HOST_ARCH)
if(XSIMD_BASELINE_HOST_ARCH STREQUAL "x86_64" OR XSIMD_BASELINE_HOST_ARCH STREQUAL "x86_32")
    set(XSIMD_BASELINE_ARCHES avx2 avx512f)
elseif(XSIMD_BASELINE_HOST_ARCH STREQUAL "arm64")
    if(APPLE OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        # Apple silicon CPUs (and Apple clang) have no SVE, and MSVC has
        # no SVE support at all.
        set(XSIMD_BASELINE_ARCHES neon)
    else()
        set(XSIMD_BASELINE_ARCHES neon sve)
    endif()
else()
    set(XSIMD_BASELINE_ARCHES "")
endif()

foreach(arch IN LISTS XSIMD_BASELINE_ARCHES)
    xsimd_add_scalar_test(test_scalar_batch_${arch} ARCH ${arch} test_scalar_math_batch.cpp)
    # __builtin_sqrt lowers to a libm call unless errno is dropped; the
    # hardware sqrt is numerically identical, so -fno-math-errno keeps the
    # binary libm-free without changing any result.
    if(NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(test_scalar_batch_${arch} PRIVATE -fno-math-errno)
    endif()
    xsimd_scalar_no_libm_link(test_scalar_batch_${arch})
    add_custom_target(check_no_libm_${arch}
        COMMAND ${CMAKE_COMMAND}
            -DMODEL=$<TARGET_FILE:test_scalar_batch_${arch}>
            -DNM=${CMAKE_NM}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNoLibm.cmake
        DEPENDS test_scalar_batch_${arch}
        VERBATIM)

    xsimd_add_scalar_test(test_scalar_batch_${arch}_fastmath ARCH ${arch} FASTMATH test_scalar_math_batch.cpp)
    if(NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(test_scalar_batch_${arch}_fastmath PRIVATE -fno-math-errno)
    endif()
    xsimd_scalar_no_libm_link(test_scalar_batch_${arch}_fastmath)
    add_custom_target(check_no_libm_${arch}_fastmath
        COMMAND ${CMAKE_COMMAND}
            -DMODEL=$<TARGET_FILE:test_scalar_batch_${arch}_fastmath>
            -DNM=${CMAKE_NM}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNoLibm.cmake
        DEPENDS test_scalar_batch_${arch}_fastmath
        VERBATIM)
endforeach()

# Other architectures (riscv64, ppc64, ...): one strict default variant.
if(NOT XSIMD_BASELINE_ARCHES)
    xsimd_add_scalar_test(test_scalar_batch_default ARCH generic test_scalar_math_batch.cpp)
    xsimd_scalar_no_libm_link(test_scalar_batch_default)
    add_custom_target(check_no_libm_default
        COMMAND ${CMAKE_COMMAND}
            -DMODEL=$<TARGET_FILE:test_scalar_batch_default>
            -DNM=${CMAKE_NM}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNoLibm.cmake
        DEPENDS test_scalar_batch_default
        VERBATIM)
endif()

# ---------------------------------------------------------------------------
# FAMILY D: theoretical baseline (higher-precision references).
#
# Reference precision: __float128 via libquadmath when the toolchain
# supports it (GCC/Clang on x86-64 Linux; libquadmath is a separate
# library, NOT libm), otherwise long double (x87 80-bit on x86) - see
# the header comment in test_scalar_baseline.cpp.
# ---------------------------------------------------------------------------
if(NOT DEFINED XSIMD_SCALAR_QUADMATH)
    set(XSIMD_SCALAR_QUADMATH ON)
endif()

set(XSIMD_BASELINE_HAS_QUADMATH OFF)
if(XSIMD_SCALAR_QUADMATH
   AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
   AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^([xX]86_64|[aA][mM][dD]64|i[3-6]86|[xX]86)$"
   AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # quadmath.h lives in the GCC internal include directory, which is not
    # on the default include path; find it first so the compile check can
    # see it. libquadmath is a separate library, NOT libm.
    execute_process(
        COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=include
        OUTPUT_VARIABLE _gcc_internal_include OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT EXISTS "${_gcc_internal_include}/quadmath.h")
        # -print-file-name may echo the argument back when not found;
        # fall back to the Debian/Ubuntu layout.
        file(GLOB _quadmath_include_glob
            "/usr/lib/gcc/*-linux-gnu/*/include/quadmath.h")
        if(_quadmath_include_glob)
            list(GET _quadmath_include_glob 0 _quadmath_header)
            get_filename_component(_gcc_internal_include "${_quadmath_header}" DIRECTORY)
        endif()
    endif()
    if(EXISTS "${_gcc_internal_include}/quadmath.h")
        set(XSIMD_BASELINE_QUADMATH_INCLUDE_DIR "${_gcc_internal_include}")
        set(CMAKE_REQUIRED_INCLUDES "${_gcc_internal_include}")
        set(CMAKE_REQUIRED_LIBRARIES quadmath)
        set(CMAKE_REQUIRED_QUIET ON)
        check_cxx_source_compiles("
#include <quadmath.h>
int main() { __float128 x = 1.0q; return sinq(x) > 0; }
" XSIMD_BASELINE_QUADMATH_COMPILES)
        unset(CMAKE_REQUIRED_QUIET)
        unset(CMAKE_REQUIRED_LIBRARIES)
        unset(CMAKE_REQUIRED_INCLUDES)
        if(XSIMD_BASELINE_QUADMATH_COMPILES)
            set(XSIMD_BASELINE_HAS_QUADMATH ON)
        endif()
    endif()
endif()

function(xsimd_add_baseline_test tgt)
    set(options FASTMATH)
    set(one_value_args ARCH)
    cmake_parse_arguments(ARG "${options}" "${one_value_args}" "" ${ARGN})
    if(ARG_FASTMATH)
        xsimd_add_scalar_test(${tgt} ARCH "${ARG_ARCH}" FASTMATH ${ARG_UNPARSED_ARGUMENTS})
    else()
        xsimd_add_scalar_test(${tgt} ARCH "${ARG_ARCH}" ${ARG_UNPARSED_ARGUMENTS})
    endif()
    if(XSIMD_BASELINE_HAS_QUADMATH)
        target_include_directories(${tgt} PRIVATE "${XSIMD_BASELINE_QUADMATH_INCLUDE_DIR}")
        target_compile_definitions(${tgt} PRIVATE XSIMD_UT_HAS_QUADMATH)
        target_link_libraries(${tgt} PRIVATE quadmath)
    else()
        message(STATUS "${tgt}: libquadmath not available, using long double references")
    endif()
endfunction()

foreach(arch IN LISTS XSIMD_BASELINE_ARCHES)
    xsimd_add_baseline_test(test_scalar_baseline_${arch} ARCH ${arch} test_scalar_baseline.cpp)
    xsimd_add_baseline_test(test_scalar_baseline_${arch}_fastmath ARCH ${arch} FASTMATH test_scalar_baseline.cpp)
endforeach()

# Other architectures (riscv64, ppc64, ...): one strict default variant.
if(NOT XSIMD_BASELINE_ARCHES)
    xsimd_add_baseline_test(test_scalar_baseline_default ARCH generic test_scalar_baseline.cpp)
endif()
