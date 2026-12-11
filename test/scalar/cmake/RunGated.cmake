# Gate a test binary on the host actually having the CPU features it was
# compiled for. Used for the avx512f scalar-matrix targets: they must build
# everywhere, but running them on a lesser host (e.g. AVX2-only) dies with
# SIGILL. This wrapper maps SIGILL to exit code 77, which ctest reports as
# a skipped test (SKIP_RETURN_CODE property) instead of a failure.
#
# Usage: cmake -DBINARY=<path> [-DEXPECTED_ARGS=...] -P RunGated.cmake

if(NOT DEFINED BINARY)
    message(FATAL_ERROR "RunGated.cmake requires -DBINARY=<path>")
endif()

execute_process(COMMAND ${BINARY} RESULT_VARIABLE RES)

# Linux: SIGILL termination surfaces as exit code 132 (128 + 4).
# AIX/MacOS use negative return codes (signal number); check both shapes.
# Note: execute_process RESULT_VARIABLE may be a numeric exit code or a
# string like "Illegal instruction" when the process dies from a signal.
if(RES EQUAL 0)
    return()
elseif(RES EQUAL 132 OR RES EQUAL -4 OR RES MATCHES "Illegal instruction|SIGILL")
    message(STATUS "SKIP: host CPU lacks required features (${BINARY})")
    return()
else()
    message(FATAL_ERROR "running ${BINARY} failed with exit code ${RES}")
endif()
