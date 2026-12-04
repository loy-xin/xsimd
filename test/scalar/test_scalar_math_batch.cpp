#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#if defined(XSIMD_SCALAR_FAST_MATH)
TEST_SUITE("ScalarMathVsBatch")
{
    TEST_CASE("SkippedUnderFastMath" * doctest::skip())
    {
    }
}
#else

#include "xsimd/xsimd.hpp"

#include <cstring>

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
    template <class T>
    bool same_bits(T a, T b)
    {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    }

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
#define SCALAR_BATCH_BIT_TEST(Func, InputArray)                                               \
    TEST_CASE(#Func* doctest::test_suite("ScalarMathVsBatch"))                                \
    {                                                                                         \
        for (double x : InputArray)                                                           \
        {                                                                                     \
            CAPTURE(x);                                                                       \
            CHECK(same_bits(xsimd::scalar::Func(static_cast<float>(x)),                       \
                            xsimd::Func(xsimd::batch<float>(static_cast<float>(x))).get(0))); \
        }                                                                                     \
    }
#else
#define SCALAR_BATCH_BIT_TEST(Func, InputArray)                                               \
    TEST_CASE(#Func* doctest::test_suite("ScalarMathVsBatch"))                                \
    {                                                                                         \
        for (double x : InputArray)                                                           \
        {                                                                                     \
            CAPTURE(x);                                                                       \
            CHECK(same_bits(xsimd::scalar::Func(x),                                           \
                            xsimd::Func(xsimd::batch<double>(x)).get(0)));                    \
        }                                                                                     \
        for (double x : InputArray)                                                           \
        {                                                                                     \
            CAPTURE(x);                                                                       \
            CHECK(same_bits(xsimd::scalar::Func(static_cast<float>(x)),                       \
                            xsimd::Func(xsimd::batch<float>(static_cast<float>(x))).get(0))); \
        }                                                                                     \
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
TEST_CASE("cot" * doctest::test_suite("ScalarMathVsBatch"))
{
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::cot(x),
                        1.0 / xsimd::tan(xsimd::batch<double>(x)).get(0)));
    }
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::cot(static_cast<float>(x)),
                        1.0f / xsimd::tan(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}

TEST_CASE("coth" * doctest::test_suite("ScalarMathVsBatch"))
{
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::coth(x),
                        1.0 / xsimd::tanh(xsimd::batch<double>(x)).get(0)));
    }
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::coth(static_cast<float>(x)),
                        1.0f / xsimd::tanh(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}
#elif !defined(XSIMD_NO_SUPPORTED_ARCHITECTURE)
TEST_CASE("cot" * doctest::test_suite("ScalarMathVsBatch"))
{
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::cot(static_cast<float>(x)),
                        1.0f / xsimd::tan(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}

TEST_CASE("coth" * doctest::test_suite("ScalarMathVsBatch"))
{
    for (double x : inputs)
    {
        CAPTURE(x);
        CHECK(same_bits(xsimd::scalar::coth(static_cast<float>(x)),
                        1.0f / xsimd::tanh(xsimd::batch<float>(static_cast<float>(x))).get(0)));
    }
}
#endif

#endif // XSIMD_SCALAR_FAST_MATH
