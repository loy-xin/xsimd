/***************************************************************************
 * Copyright (c) 2026, The xsimd contributors                           *
 *                                                                       *
 * This file is part of the xsimd library. xsimd is distributed under the *
 * University of Illinois Open Source License. See the LICENSE file for   *
 * the full license text.                                                *
 ****************************************************************************/

#ifndef XSIMD_CBRT_KERNEL_HPP
#define XSIMD_CBRT_KERNEL_HPP

// musl/FreeBSD __ieee754_cbrt(f) kernel, shared by the scalar entry
// points (xsimd_scalar_math.hpp) and the batch entry points
// (common/xsimd_common_math.hpp, lane-wise fallback). Sharing one
// implementation guarantees the strict-mode batch-vs-scalar bit-identity
// test by construction. Only depends on freestanding <cstdint>/<cstring>.
//
// The arithmetic is a literal transcription of musl's
// src/math/cbrt.c and src/math/cbrtf.c (MIT license), with the fp
// union replaced by memcpy-based bit casts. Statement boundaries are
// preserved verbatim so fp-contraction applies identically on the
// scalar and the batch side (both call this same kernel).

#include <cstdint>
#include <cstring>

namespace xsimd
{
    // Forward declaration (the definition lives in
    // xsimd_scalar_math.hpp, which includes this file first) so the
    // cbrt Newton finalize in xsimd::detail below can call the fused
    // multiply-add directly, mirroring the batch kernel's fma() call.
    namespace scalar
    {
        namespace detail
        {
            template <class T>
            XSIMD_INLINE T fma_scalar(T x, T y, T z) noexcept;
        }
    }

    namespace detail
    {
        // musl cbrt.c / cbrtf.c:
        // static const uint32_t B1 = 715094163; // (682-0.03306235651)*2**20
        // static const uint32_t B2 = 696219795; // (664-0.03306235651)*2**20
        //
        // cbrtf.c:
        // static const uint32_t B1f = 709958130; // (1023-0.03306235651)*2**23/3
        // static const uint32_t B2f = 642849266; // (294-0.03306235651)*2**23/3
        constexpr uint32_t cbrt_B1 = 715094163;
        constexpr uint32_t cbrt_B2 = 696219795;
        constexpr uint32_t cbrtf_B1 = 709958130;
        constexpr uint32_t cbrtf_B2 = 642849266;

        // musl cbrt.c:
        // /* |1/cbrt(x) - p(x)| < 2**-23.5 (~[-7.93e-8, 7.929e-8]). */
        // static const double
        // P0 =  1.87595182427177009643,  P1 = -1.88497979543377169875,
        // P2 =  1.621429720105354466140, P3 = -0.758397934778766047437,
        // P4 =  0.145996192886612446982;
        constexpr double cbrt_P0 = 1.87595182427177009643;
        constexpr double cbrt_P1 = -1.88497979543377169875;
        constexpr double cbrt_P2 = 1.621429720105354466140;
        constexpr double cbrt_P3 = -0.758397934778766047437;
        constexpr double cbrt_P4 = 0.145996192886612446982;

        XSIMD_INLINE uint32_t cbrt_asuint(float x) noexcept
        {
            uint32_t ix;
            std::memcpy(&ix, &x, 4);
            return ix;
        }

        XSIMD_INLINE float cbrt_asfloat(uint32_t i) noexcept
        {
            float x;
            std::memcpy(&x, &i, 4);
            return x;
        }

        XSIMD_INLINE uint64_t cbrt_asuint64(double x) noexcept
        {
            uint64_t ix;
            std::memcpy(&ix, &x, 8);
            return ix;
        }

        XSIMD_INLINE double cbrt_asdouble(uint64_t i) noexcept
        {
            double x;
            std::memcpy(&x, &i, 8);
            return x;
        }

        // musl src/math/cbrtf.c, __ieee754_cbrtf: all arithmetic in
        // double, two division-based Newton steps. Literal statement
        // transcription; the fp union is emulated with a local
        // uint32_t whose bit pattern is reinterpreted via memcpy.
        XSIMD_INLINE float cbrtf_scalar(float x) noexcept
        {
            double_t r, T;
            float uf = x;
            uint32_t hx = ::xsimd::detail::cbrt_asuint(uf) & 0x7fffffff;

            if (hx >= 0x7f800000) /* cbrt(NaN,INF) is itself */
                return x + x;

            /* rough cbrt to 5 bits */
            if (hx < 0x00800000)
            { /* zero or subnormal? */
                if (hx == 0)
                    return x; /* cbrt(+-0) is itself */
                uf = x * 0x1p24f;
                hx = ::xsimd::detail::cbrt_asuint(uf) & 0x7fffffff;
                hx = hx / 3 + ::xsimd::detail::cbrtf_B2;
            }
            else
                hx = hx / 3 + ::xsimd::detail::cbrtf_B1;
            {
                uint32_t ui = (::xsimd::detail::cbrt_asuint(uf) & 0x80000000) | hx;
                T = ::xsimd::detail::cbrt_asfloat(ui);
            }

            /*
             * First step Newton iteration (solving t*t-x/t == 0) to 16 bits.  In
             * double precision so that its terms can be arranged for efficiency
             * without causing overflow or underflow.
             */
            r = T * T * T;
            T = T * ((double_t)x + x + r) / (x + r + r);

            /*
             * Second step Newton iteration to 47 bits.  In double precision for
             * efficiency and accuracy.
             */
            r = T * T * T;
            T = T * ((double_t)x + x + r) / (x + r + r);

            /* rounding to 24 bits is perfect in round-to-nearest mode */
            return (float)T;
        }

        // musl src/math/cbrt.c, __ieee754_cbrt: bit-trick initial
        // estimate, 4th-degree polynomial refinement, 23-bit
        // round-away, one division-based Newton. Literal statement
        // transcription; the fp union is emulated with a local
        // uint64_t whose bit pattern is reinterpreted via memcpy.
        XSIMD_INLINE double cbrt_scalar(double x) noexcept
        {
            double_t r, s, t, w;
            double uf = x;
            uint32_t hx = (uint32_t)(::xsimd::detail::cbrt_asuint64(uf) >> 32) & 0x7fffffff;

            if (hx >= 0x7ff00000) /* cbrt(NaN,INF) is itself */
                return x + x;

            if (hx < 0x00100000)
            { /* zero or subnormal? */
                uf = x * 0x1p54;
                hx = (uint32_t)(::xsimd::detail::cbrt_asuint64(uf) >> 32) & 0x7fffffff;
                if (hx == 0)
                    return x; /* cbrt(0) is itself */
                hx = hx / 3 + ::xsimd::detail::cbrt_B2;
            }
            else
                hx = hx / 3 + ::xsimd::detail::cbrt_B1;
            t = ::xsimd::detail::cbrt_asdouble((::xsimd::detail::cbrt_asuint64(uf) & (1ULL << 63)) | (uint64_t)hx << 32);

            /* |1/cbrt(x) - p(x)| < 2**-23.5 (~[-7.93e-8, 7.929e-8]). */
            r = (t * t) * (t / x);
            t = t * ((::xsimd::detail::cbrt_P0 + r * (::xsimd::detail::cbrt_P1 + r * ::xsimd::detail::cbrt_P2)) + ((r * r) * r) * (::xsimd::detail::cbrt_P3 + r * ::xsimd::detail::cbrt_P4));

            /* Round t away from zero to 23 bits. */
            t = ::xsimd::detail::cbrt_asdouble((::xsimd::detail::cbrt_asuint64(t) + 0x80000000) & 0xffffffffc0000000ULL);

            /* one step Newton iteration to 53 bits with error < 0.667 ulps */
            s = t * t; /* t*t is exact */
            r = x / s; /* error <= 0.5 ulps; |r| < |t| */
            w = t + t; /* t+t is exact */
            r = (r - t) / (w + r); /* r-t is exact; w+r ~= 3*t */
            // Fuse the Newton finalize through the explicit FMA helper
            // (mirrors the batch kernel's fma call) so strict and
            // -ffast-math builds agree bit-for-bit.
            t = ::xsimd::scalar::detail::fma_scalar(t, r, t); /* error <= 0.5 + 0.5/3 + epsilon */
            return t;
        }
    }

    namespace scalar
    {
        inline float cbrt(float self) noexcept
        {
            return ::xsimd::detail::cbrtf_scalar(self);
        }

        inline double cbrt(double self) noexcept
        {
            return ::xsimd::detail::cbrt_scalar(self);
        }
    }
}

#endif
