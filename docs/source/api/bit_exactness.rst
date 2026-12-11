.. Copyright (c) 2016, Johan Mabille and Sylvain Corlay

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

Bit-exactness specification
===========================

Goal
----

``xsimd`` guarantees that, for a given input, the batch (SIMD) implementation
and the scalar implementation of a mathematical function produce
**bit-identical results** across all supported architectures. This is a
stronger guarantee than accuracy: it means that vectorized and scalar code
paths can be freely mixed, and results do not depend on the target
architecture or the compiler's floating-point settings.

Rules
-----

1. **No libm / standard library math functions.** Implementations must not
   call ``std::sqrt``, ``std::exp``, ``std::pow``, ``exp10`` from the platform
   libm, etc. All elementary functions are implemented by the scalar kernels
   in ``xsimd/arch/xsimd_scalar_math.hpp`` (namespace
   ``xsimd::scalar::detail``) and their batch counterparts in
   ``xsimd/arch/common/``. Non-math runtime functions such as ``std::memcpy``,
   ``std::max``, ``std::fabs`` (bitwise), or ``__builtin_memcpy`` are allowed.

   Accepted exceptions (compiler intrinsics that lower to a single exact
   instruction, not libm calls):

   - ``_mm_sqrt_ss`` / ``_mm_sqrt_sd`` (MSVC x86/x64);
   - ``std::sqrt`` on MSVC ARM64 (lowered to the SQRTD intrinsic);
   - ``__builtin_sqrt`` / ``__builtin_sqrtf`` (GCC/clang exact instruction
     selection);
   - ``__exp10f`` (Apple), ``::exp10`` (glibc), ``__builtin_exp10`` (GCC).

   Adding a new exception requires a written justification that the call is
   bit-exact on every supported platform.

2. **Scalar implementations are the reference.** The free functions in
   ``xsimd/arch/xsimd_scalar.hpp`` (namespace ``xsimd::scalar``) and the
   detail kernels in ``xsimd_scalar_math.hpp`` are the single source of
   truth. Any new scalar math function **must** be implemented in
   ``xsimd_scalar_math.hpp`` (or forward to a kernel that lives there), never
   by calling ``std::`` / libm equivalents.

3. **Batch kernels mirror scalar kernels.** Each batch implementation in
   ``xsimd/arch/common/`` and the architecture-specific headers must compute
   the same operation sequence with the same rounding behavior (e.g. use the
   same fused-multiply-add form, such as ``fnma``, in both the scalar and the
   batch kernel) so that results are bit-identical.

4. **No precision-drift approximations.** Accuracy-improving instructions
   such as ``vrsqrte`` (reciprocal-sqrt estimate) must not be used in the
   default paths; ``rsqrt`` and ``reciprocal`` use the exact division-based
   path on every architecture.

Verification
------------

- The test suite compares batch results against the scalar reference for
  every function (see ``test/``), and the scalar reference itself is checked
  against precomputed high-precision values.
- Manual bit-exactness checks can be run with the verification programs kept
  in ``/tmp/opencode`` (``fmci.cpp``, ``e2bs.cpp``, ``cexpm1c.cpp``) which
  compare ``xsimd::scalar::`` and batch outputs bit-for-bit under
  g++/clang, with and without fast-math.

.. note::
   A known clang 21 backend bug can miscompile user code that mixes a batch
   store and a scalar call in the same loop under ``-O2 -mfma``. This is a
   compiler issue (present with the upstream, unmodified headers) and does
   not affect the correctness of the kernels themselves.
