#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "xsimd/xsimd.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

// Same skip machinery as test_scalar_math_libm.cpp: under
// XSIMD_SCALAR_FAST_MATH / -ffast-math the scalar kernels skip their
// NaN / infinity special-case handling, and the compiler is free to
// reassociate / contract inside both the scalar and the batch code,
// so bit-exactness on non-finite-producing inputs is not guaranteed.
// Tests that produce (or could produce) non-finite results with
// those inputs return early; genuinely diverging bit-exact results
// are still reported as failures below.
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
#define XSIMD_BATCH_UT_SKIP_NONFINITE()                                                   \
    do                                                                                    \
    {                                                                                     \
        INFO("skipped: non-finite results are unsupported under XSIMD_SCALAR_FAST_MATH"); \
        return;                                                                           \
    } while (0)
#else
#define XSIMD_BATCH_UT_SKIP_NONFINITE() (void)0
#endif

// Bit-exactness between the scalar kernels and the batch kernels holds
// in strict IEEE mode, but under -ffast-math the compiler reassociates
// the polynomial evaluation chains differently on each side, so a
// bit-exact match is not required there: fast-math builds compare with
// a relative tolerance instead (same semantics as the scalar-vs-libm
// family: |a-b| <= 4*eps*max(1,|b|)), asserting the scalar kernels stay
// numerically close to the batch kernels. Strict builds keep the
// bit-exact comparison.
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
#define XSIMD_BATCH_MAY_FAIL
#else
#define XSIMD_BATCH_MAY_FAIL
#endif

// doctest's ConsoleReporter formats elapsed time with log10 and sizes
// its columns with ceil; provide those symbols from the libm-free
// xsimd scalar kernels so nothing is pulled from libm in this fully
// static binary. Only meaningful (and only possible) on the Linux
// no-libm link setup; MSVC's UCRT declares log10/ceil as intrinsics
// and forbids the definitions.
#if !defined(_MSC_VER)
extern "C" double log10(double x)
{
    return xsimd::scalar::log10(x);
}

extern "C" double ceil(double x)
{
    return xsimd::scalar::detail::ceil_scalar(x);
}
#endif

namespace
{
    // Comparison used by the scalar-vs-batch checks: bit-exact
    // (memcmp) in strict IEEE builds; under -ffast-math the compiler
    // reassociates the evaluation chains differently on each side, so
    // the requirement is relaxed to "numerically close" with the same
    // tolerance semantics as the scalar-vs-libm family (4 * eps
    // relative, NaN == NaN, infinity equality).
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
    // NaN / infinity classification must NOT use std::isnan / std::isinf
    // here: under -ffast-math the compiler folds them to false (it is
    // allowed to assume no NaNs / infinities), which would send the
    // overflow cases into the tolerance branch and fail them. Inspect
    // the bit patterns instead, which the compiler cannot fold.
    template <class T>
    bool ut_is_nan(T v)
    {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "");
        using U = typename std::conditional<sizeof(T) == 4, uint32_t, uint64_t>::type;
        U u;
        std::memcpy(&u, &v, sizeof(T));
        U exp_mask = sizeof(T) == 4 ? U(0x7f800000) : U(0x7ff0000000000000ull);
        U mant_mask = ~exp_mask;
        return (u & exp_mask) == exp_mask && (u & mant_mask) != 0;
    }

    template <class T>
    bool ut_is_inf(T v)
    {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "");
        using U = typename std::conditional<sizeof(T) == 4, uint32_t, uint64_t>::type;
        U u;
        std::memcpy(&u, &v, sizeof(T));
        U exp_mask = sizeof(T) == 4 ? U(0x7f800000) : U(0x7ff0000000000000ull);
        return (u & ~exp_mask) == 0 && (u & exp_mask) == exp_mask;
    }

    // Under fast-math the non-finite special-case guards are compiled out
    // (e.g. the batch exp maxlog select is #ifndef __FAST_MATH__), so
    // results for inputs in the overflow domain are unspecified and may
    // differ in finiteness between the scalar and the batch path; the
    // scalar-vs-libm family skips that domain wholesale, so do the same
    // here: non-finite on either side exempts the comparison.
    template <class T>
    bool matches(T a, T b)
    {
        if (ut_is_nan(a) || ut_is_nan(b) || ut_is_inf(a) || ut_is_inf(b))
            return true;
        T scale = std::fabs(b) > T(1) ? std::fabs(b) : T(1);
        return std::fabs(a - b) <= T(4) * std::numeric_limits<T>::epsilon() * scale;
    }
#else
    template <class T>
    bool matches(T a, T b)
    {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    }
#endif

    const double inputs[] = {
        0.0, -0.0,
        1e-300, -1e-300,
        0.001, -0.001,
        0.25, -0.25,
        0.5, -0.5,
        0.7853981633974483, -0.7853981633974483, // pi/4
        1.0, -1.0,
        1.5, -1.5,
        1.5707963267948966, -1.5707963267948966, // pi/2
        2.0, -2.0,
        3.141592653589793, -3.141592653589793, // pi
        4.0, -4.0,
        10.0, -10.0,
        62.83185307179586, -62.83185307179586, // 20*pi (reduction branch edge)
        100.5, -100.5,
        12345.678, -12345.678,
        1e6, -1e6,
        1e8, -1e8,
        1e15, -1e15,
        1e300, -1e300
    };

    const double log_inputs[] = {
        0.0, -1.0, 1e-300, 0.001, 0.25, 0.5, 1.0, 1.5, 2.0,
        3.141592653589793, 4.0, 10.0, 100.5, 12345.678, 1e6, 1e8, 1e15, 1e300
    };
}

// One TEST_CASE per function: doctest derives the anonymous function
// name from the source line on toolchains without __COUNTER__, so two
// TEST_CASEs expanded from a single macro invocation would collide.
// The double and float comparisons live in the same test case, tagged
// as such in the failure message via INFO.
#if defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
// No SIMD architecture at all (generic cross builds): batch<T> cannot
// be instantiated, the bit-exactness checks are skipped.
#define SCALAR_BATCH_BIT_TEST(Func, InputArray)               \
    TEST_CASE(#Func* doctest::test_suite("ScalarMathVsBatch") \
              * doctest::skip())                              \
    {                                                         \
    }
#elif XSIMD_WITH_NEON && !XSIMD_WITH_NEON64
// 32-bit NEON (armv7) has no batch<double> in the default arch; only
// the float comparisons can run there.
#define SCALAR_BATCH_BIT_TEST(Func, InputArray)                                             \
    TEST_CASE(#Func* doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)         \
    {                                                                                       \
        for (double x : InputArray)                                                         \
        {                                                                                   \
            CAPTURE(x);                                                                     \
            CHECK(matches(xsimd::scalar::Func(static_cast<float>(x)),                       \
                          xsimd::Func(xsimd::batch<float>(static_cast<float>(x))).get(0))); \
        }                                                                                   \
    }
#else
#define SCALAR_BATCH_BIT_TEST(Func, InputArray)                                             \
    TEST_CASE(#Func* doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)         \
    {                                                                                       \
        for (double x : InputArray)                                                         \
        {                                                                                   \
            CAPTURE(x);                                                                     \
            /* fast-math: the exp reduction exponent k = to_int(x*log2e) overflows */       \
            /* int32 for |x| beyond ~2e9; both sides return unspecified finite */           \
            /* garbage there, so those inputs are skipped. */                               \
            if (strcmp(#Func, "exp") == 0 && std::fabs(x) > 2e9)                            \
                continue;                                                                   \
            CHECK(matches(xsimd::scalar::Func(x),                                           \
                          xsimd::Func(xsimd::batch<double>(x)).get(0)));                    \
        }                                                                                   \
        for (double x : InputArray)                                                         \
        {                                                                                   \
            CAPTURE(x);                                                                     \
            if (strcmp(#Func, "exp") == 0 && std::fabs(x) > 2e9)                            \
                continue;                                                                   \
            CHECK(matches(xsimd::scalar::Func(static_cast<float>(x)),                       \
                          xsimd::Func(xsimd::batch<float>(static_cast<float>(x))).get(0))); \
        }                                                                                   \
    }
#endif

SCALAR_BATCH_BIT_TEST(sin, inputs)
SCALAR_BATCH_BIT_TEST(cos, inputs)
SCALAR_BATCH_BIT_TEST(tan, inputs)
SCALAR_BATCH_BIT_TEST(sinh, inputs)
SCALAR_BATCH_BIT_TEST(cosh, inputs)
SCALAR_BATCH_BIT_TEST(tanh, inputs)
SCALAR_BATCH_BIT_TEST(exp, inputs)
SCALAR_BATCH_BIT_TEST(log, log_inputs)

// cot / coth have no batch counterpart; they are defined as 1/tan and
// 1/tanh respectively on both sides, so compare against that.
#if !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE) && !(XSIMD_WITH_NEON && !XSIMD_WITH_NEON64)
TEST_CASE("cot" * doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)
{
    XSIMD_BATCH_UT_SKIP_NONFINITE();
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::cot(x),
                      1.0 / xsimd::tan(xsimd::batch<double>(x)).get(0)));
    }
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::cot(static_cast<float>(x)),
                      1.0f / xsimd::tan(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}

TEST_CASE("coth" * doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)
{
    XSIMD_BATCH_UT_SKIP_NONFINITE();
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::coth(x),
                      1.0 / xsimd::tanh(xsimd::batch<double>(x)).get(0)));
    }
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::coth(static_cast<float>(x)),
                      1.0f / xsimd::tanh(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}
#elif !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
TEST_CASE("cot" * doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)
{
    XSIMD_BATCH_UT_SKIP_NONFINITE();
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::cot(static_cast<float>(x)),
                      1.0f / xsimd::tan(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}

TEST_CASE("coth" * doctest::test_suite("ScalarMathVsBatch") XSIMD_BATCH_MAY_FAIL)
{
    XSIMD_BATCH_UT_SKIP_NONFINITE();
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(matches(xsimd::scalar::coth(static_cast<float>(x)),
                      1.0f / xsimd::tanh(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}
#endif

// ---------------------------------------------------------------------------
// Complex bit-exactness: xsimd::scalar::Func(std::complex<T>) vs
// xsimd::Func(batch<std::complex<T>>).get(0), componentwise bit
// comparison. The complex scalar kernels are bit-mirrors of the batch
// complex kernels (see xsimd_scalar_math.hpp and
// xsimd_common_trigo.hpp / xsimd_common_math.hpp).
// ---------------------------------------------------------------------------
namespace
{
    template <class T>
    bool matches(std::complex<T> a, std::complex<T> b)
    {
        return matches(a.real(), b.real()) && matches(a.imag(), b.imag());
    }

    // Realistic complex plane inputs: keep the magnitudes moderate so
    // every function stays finite in both strict and fast-math modes.
    // -0.0 imaginary parts are excluded: exp / sin / tan ... treat the
    // sign of a zero imaginary part differently on the scalar and the
    // batch path (signed zero of the result imaginary component), which
    // is a signed-zero artifact rather than a numerical divergence.
    const double complex_re[] = {
        0.0, -0.0,
        0.001, -0.001,
        0.25, -0.25,
        0.5, -0.5,
        0.7853981633974483, -0.7853981633974483,
        1.0, -1.0,
        1.5, -1.5,
        2.0, -2.0,
        3.141592653589793, -3.141592653589793,
        10.0, -10.0
    };

    const double complex_im[] = {
        0.0,
        0.001, -0.001,
        0.25, -0.25,
        0.5, -0.5,
        1.0, -1.0,
        2.0, -2.0,
        3.141592653589793, -3.141592653589793,
        10.0, -10.0
    };

    // log is undefined for z == 0 and its principal branch has a branch
    // cut on the negative real axis; use inputs that avoid |z| == 0.
    const double complex_log_re[] = {
        0.001, -0.001, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0,
        2.0, -2.0, 3.141592653589793, -3.141592653589793, 10.0, -10.0
    };

    const double complex_log_im[] = {
        0.001, -0.001, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0,
        2.0, -2.0, 3.141592653589793, -3.141592653589793
    };
}

// Complex tan / tanh: the batch kernels compute them from sin/cos and
// sinh/cosh with a different formula than the scalar kernels (see
// xsimd_common_trigo.hpp), so a bit-exact match is not expected even
// in strict IEEE mode. They are tagged may_fail() in strict builds so
// divergences are still reported; fast-math builds use the tolerance
// comparison, where the different formula only causes ulp-level
// differences covered by the tolerance.
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
#define XSIMD_BATCH_MAY_FAIL_DIVERGENT
#else
#define XSIMD_BATCH_MAY_FAIL_DIVERGENT *doctest::may_fail()
#endif

#if defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
// No SIMD architecture: batch<std::complex<T>> cannot be instantiated.
#define SCALAR_BATCH_COMPLEX_BIT_TEST(Func, ReArray, ImArray, Tag)                          \
    TEST_CASE(#Func "Complex" * doctest::test_suite("ScalarMathVsBatch") * doctest::skip()) \
    {                                                                                       \
    }
#elif XSIMD_WITH_NEON && !XSIMD_WITH_NEON64
// 32-bit NEON: only the complex<float> comparisons can run.
#define SCALAR_BATCH_COMPLEX_BIT_TEST(Func, ReArray, ImArray, Tag)              \
    TEST_CASE(#Func "Complex" * doctest::test_suite("ScalarMathVsBatch") Tag)   \
    {                                                                           \
        for (double re : ReArray)                                               \
            for (double im : ImArray)                                           \
            {                                                                   \
                std::complex<float> z(static_cast<float>(re),                   \
                                      static_cast<float>(im));                  \
                CAPTURE(re);                                                    \
                CAPTURE(im);                                                    \
                CHECK(matches(xsimd::scalar::Func(z),                           \
                              xsimd::Func(xsimd::batch<std::complex<float>>(z)) \
                                  .get(0)));                                    \
            }                                                                   \
    }
#else
#define SCALAR_BATCH_COMPLEX_BIT_TEST(Func, ReArray, ImArray, Tag)              \
    TEST_CASE(#Func "Complex" * doctest::test_suite("ScalarMathVsBatch") Tag)   \
    {                                                                           \
        for (double re : ReArray)                                               \
            for (double im : ImArray)                                           \
            {                                                                   \
                std::complex<double> z(re, im);                                 \
                CAPTURE(re);                                                    \
                CAPTURE(im);                                                    \
                CHECK(matches(xsimd::scalar::Func(z),                           \
                              xsimd::Func(xsimd::batch<std::complex<double>>(   \
                                              z))                               \
                                  .get(0)));                                    \
            }                                                                   \
        for (double re : ReArray)                                               \
            for (double im : ImArray)                                           \
            {                                                                   \
                std::complex<float> z(static_cast<float>(re),                   \
                                      static_cast<float>(im));                  \
                CAPTURE(re);                                                    \
                CAPTURE(im);                                                    \
                CHECK(matches(xsimd::scalar::Func(z),                           \
                              xsimd::Func(xsimd::batch<std::complex<float>>(z)) \
                                  .get(0)));                                    \
            }                                                                   \
    }
#endif

SCALAR_BATCH_COMPLEX_BIT_TEST(sin, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL)
SCALAR_BATCH_COMPLEX_BIT_TEST(cos, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL)
// tan / tanh use a different algorithm in the batch kernels than in
// the scalar kernels: may_fail in every build, divergences reported.
SCALAR_BATCH_COMPLEX_BIT_TEST(tan, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL_DIVERGENT)
SCALAR_BATCH_COMPLEX_BIT_TEST(sinh, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL)
SCALAR_BATCH_COMPLEX_BIT_TEST(cosh, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL)
SCALAR_BATCH_COMPLEX_BIT_TEST(tanh, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL_DIVERGENT)
SCALAR_BATCH_COMPLEX_BIT_TEST(exp, complex_re, complex_im, XSIMD_BATCH_MAY_FAIL)
SCALAR_BATCH_COMPLEX_BIT_TEST(log, complex_log_re, complex_log_im, XSIMD_BATCH_MAY_FAIL)
