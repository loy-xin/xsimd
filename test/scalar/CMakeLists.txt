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
#
# xsimd_add_scalar_test(<target> [FASTMATH] [ARCH <arch>] <sources...>)
#   ARCH     : xsimd architecture to compile for (defaults to TARGET_ARCH,
#              i.e. the globally configured one, e.g. "native").
#   FASTMATH : compile with -ffast-math (strict IEEE by default) AND define
#              XSIMD_SCALAR_FAST_MATH (the legacy XSIMD_SCALAR_FAST_MATH
#              cache option only defines the macro, no -ffast-math).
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
        find_library(XSIMD_ATOMIC_LIB atomic PATHS ${CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES} PATH_SUFFIXES 32)
        if(NOT XSIMD_ATOMIC_LIB)
            # retry, ignoring the 64-bit-only system default
            find_library(XSIMD_ATOMIC_LIB atomic HINTS ${CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES} PATH_SUFFIXES 32)
        endif()
        if(XSIMD_ATOMIC_LIB)
            target_link_libraries(${tgt} PRIVATE ${XSIMD_ATOMIC_LIB})
        else()
            message(STATUS "${tgt}: libatomic not found; linking -latomic directly")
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
    # -mavx2 / -mavx512f alone leave FMA off, so add -mfma explicitly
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
    # CPU features: the avx512f / sve matrix binaries must build
    # everywhere, but running them on a lesser host (e.g. an AVX2-only
    # machine) SIGILLs. Gate them with a tiny runtime check instead so
    # ctest reports a clean skip rather than a hard failure.
    # Register the test, gated on the host actually having the required
    # CPU features: the avx512f matrix binaries must build everywhere,
    # but running them on a lesser host (e.g. an AVX2-only machine)
    # SIGILLs. When the host lacks the feature, run through a wrapper
    # that maps SIGILL to a SKIP line so ctest reports a skip.
    xsimd_scalar_add_gated_test(${tgt} "${ARG_ARCH}")
endfunction()

# xsimd_scalar_add_gated_test(<target> <arch>)
#
# Shared with CMakeLists_baseline.cmake (included at the end of this
# file): registers the test either as a plain command, or through a
# cmake -P wrapper when the host cannot run <arch> binaries, mapping
# SIGILL to a SKIP line matched by SKIP_REGULAR_EXPRESSION.
function(xsimd_scalar_add_gated_test tgt arch)
    if(NOT arch MATCHES "^avx512" OR CMAKE_CROSSCOMPILING
       OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
       OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|i[3-6]86|x86)$"
       OR CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        add_test(NAME ${tgt} COMMAND ${tgt})
        return()
    endif()
    if(NOT DEFINED XSIMD_SCALAR_HOST_HAS_AVX512F)
        include(CheckCXXSourceRuns)
        set(CMAKE_REQUIRED_FLAGS_SAVE "${CMAKE_REQUIRED_FLAGS}")
        set(CMAKE_REQUIRED_FLAGS "-O0")
        check_cxx_source_runs("
#include <cpuid.h>
int main()
{
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & bit_AVX512F))
        return 1;
    unsigned e, f, g, h;
    __get_cpuid(1, &e, &f, &g, &h);
    return ((g & bit_OSXSAVE) && ((_xgetbv(0) & 0xe6) == 0xe6)) ? 0 : 1;
}
" XSIMD_SCALAR_HOST_HAS_AVX512F)
        set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS_SAVE}")
    endif()
    if(XSIMD_SCALAR_HOST_HAS_AVX512F)
        add_test(NAME ${tgt} COMMAND ${tgt})
        return()
    endif()
    add_test(NAME ${tgt}
        COMMAND ${CMAKE_COMMAND}
            -DBINARY=$<TARGET_FILE:${tgt}>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunGated.cmake)
    set_tests_properties(${tgt} PROPERTIES
        SKIP_REGULAR_EXPRESSION "SKIP: host CPU lacks required features")
endfunction()

# xsimd_scalar_add_normal_number_perf_test(<target> <arch>)
#
# Performance variant compiled with the xsimd "normal numbers only"
# configuration: XSIMD_NO_INFINITIES + XSIMD_NO_NANS + XSIMD_NO_DENORMALS
# are defined explicitly, removing the NaN/Inf special-case handling from
# the kernels (the same set __FAST_MATH__ implies, see
# include/xsimd/config/xsimd_macros.hpp) without -ffast-math itself.
function(xsimd_scalar_add_normal_number_perf_test tgt arch)
    xsimd_add_scalar_test(${tgt} ARCH ${arch} test_scalar_perf.cpp)
    target_compile_definitions(${tgt} PRIVATE
        XSIMD_NO_INFINITIES XSIMD_NO_NANS XSIMD_NO_DENORMALS)
endfunction()

# Performance knob: compile the scalar math kernels without NaN/Inf
# special-case handling. The batch bit-exactness checks are skipped in
# this configuration (see test_scalar_math_batch.cpp).
option(XSIMD_SCALAR_FAST_MATH "Skip NaN/Inf special-case handling in scalar math kernels (performance)" OFF)

# Binary 1: basic scalar math entry points (no libm comparison).
xsimd_add_scalar_test(test_xsimd_scalar_math test_scalar_math.cpp)

# ---------------------------------------------------------------------------
# Configuration matrix for the "vs libm" families.
#
# Family A (perf) and family B (accuracy) are each compiled once per
# configuration so the matrix is exercised without duplicating sources:
#   * x86    : avx2, avx512f (both with -mfma, see xsimd_add_scalar_test),
#              each strict-IEEE and -ffast-math -> 4 binaries per family
#   * aarch64: neon, sve, each strict / fast-math -> 4 binaries per family
#   * other  : a single "default" strict build so cross builds keep working
#
# The legacy single binaries (test_xsimd_scalar_perf, test_xsimd_scalar_libm)
# are kept as the strict "TARGET_ARCH" variants of the same sources
# so existing CI scripts keep working; the legacy XSIMD_SCALAR_FAST_MATH
# option still only toggles the macro (no -ffast-math) on them.
# ---------------------------------------------------------------------------
xsimd_get_target(XSIMD_SCALAR_HOST_ARCH)
if(XSIMD_SCALAR_HOST_ARCH STREQUAL "x86_64" OR XSIMD_SCALAR_HOST_ARCH STREQUAL "x86_32")
    set(XSIMD_SCALAR_ARCHES avx2 avx512f)
elseif(XSIMD_SCALAR_HOST_ARCH STREQUAL "arm64")
    if(APPLE OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        # Apple silicon CPUs (and Apple clang) have no SVE, and MSVC has
        # no SVE support at all: native-only (neon) in both cases.
        set(XSIMD_SCALAR_ARCHES neon)
    else()
        set(XSIMD_SCALAR_ARCHES neon sve)
    endif()
else()
    set(XSIMD_SCALAR_ARCHES "") # "default" handled below
endif()

# Family A: performance comparison scalar kernels vs libm.
foreach(arch IN LISTS XSIMD_SCALAR_ARCHES)
    xsimd_add_scalar_test(test_scalar_perf_${arch} ARCH ${arch} test_scalar_perf.cpp)
    xsimd_add_scalar_test(test_scalar_perf_${arch}_fastmath ARCH ${arch} FASTMATH test_scalar_perf.cpp)
    xsimd_add_scalar_test(test_scalar_libm_${arch} ARCH ${arch} test_scalar_math_libm.cpp)
    xsimd_add_scalar_test(test_scalar_libm_${arch}_fastmath ARCH ${arch} FASTMATH test_scalar_math_libm.cpp)
endforeach()

# "Normal numbers only" perf variants, names as requested: the avx512 one
# is called ..._avx512_xsimd_normal_number even though the arch compiled
# for is avx512f (matching the matrix naming above). x86 hosts only.
if(XSIMD_SCALAR_HOST_ARCH STREQUAL "x86_64" OR XSIMD_SCALAR_HOST_ARCH STREQUAL "x86_32")
    xsimd_scalar_add_normal_number_perf_test(test_scalar_perf_avx2_xsimd_normal_number avx2)
    xsimd_scalar_add_normal_number_perf_test(test_scalar_perf_avx512_xsimd_normal_number avx512f)
endif()

# Other architectures (riscv64, ppc64, ...): single strict default variant
# per family so cross builds keep working.
if(NOT XSIMD_SCALAR_ARCHES)
    xsimd_add_scalar_test(test_scalar_perf_default ARCH generic test_scalar_perf.cpp)
    xsimd_add_scalar_test(test_scalar_libm_default ARCH generic test_scalar_math_libm.cpp)
    # alias-ish friendly names for the default arch on non-x86/non-arm hosts
    add_custom_target(test_scalar_perf)
    add_dependencies(test_scalar_perf test_scalar_perf_default)
endif()

# Legacy targets: strict build of the same sources for the globally
# configured architecture (TARGET_ARCH, "native" by default).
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
    # -fno-math-errno: with errno semantics enabled (the gcc/clang
    # default) __builtin_sqrt keeps a libm fallback call for negative
    # inputs even when the argument is provably non-negative, which
    # breaks the no-libm link below. The flag only drops the errno
    # side channel; results stay bit-identical.
    target_compile_options(test_xsimd_scalar_batch PRIVATE -fno-math-errno)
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

# FAMILY C (scalar vs batch matrix) and FAMILY D (theoretical baseline):
# keep all wiring in the separate file; it must be included last because
# it re-uses functions and variables defined above.
include(CMakeLists_baseline.cmake)
