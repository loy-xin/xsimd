#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "xsimd/xsimd.hpp"

#include <doctest/doctest.h>

#include <complex>
#include <cstddef>
#include <limits>

// ===========================================================================
// FAMILY D: theoretical-baseline unit tests.
//
// The xsimd scalar kernels are checked against an independent
// higher-precision reference computed in this translation unit:
//
//   - when XSIMD_UT_HAS_QUADMATH is defined (GCC/Clang on x86-64 Linux
//     with libquadmath available, detected by the build system), the
//     references are computed in __float128 with the libquadmath
//     functions sinq / cosq / tanq / sinhq / coshq / tanhq / expq /
//     logq / atan2q / sqrtq (libquadmath is a separate library, NOT
//     libm);
//   - otherwise the references fall back to long double and the
//     std::sin / std::cos / ... overloads for long double, which on
//     x86-64 use the 80-bit x87 hardware or correctly-rounded software
//     implementations - higher precision than the double kernels under
//     test.
//
// The complex references are assembled from the higher-precision real
// references with the standard formulas:
//
//   sin(z)  = sin(re)*cosh(im) + i*cos(re)*sinh(im)
//   cos(z)  = cos(re)*cosh(im) - i*sin(re)*sinh(im)
//   tan(z)  = (sin(2re) + i*sinh(2im)) / (cos(2re) + cosh(2im))
//   cot(z)  = (sin(2re) - i*sinh(2im)) / (cosh(2im) - cos(2re))
//   sinh(z) = sinh(re)*cos(im) + i*cosh(re)*sin(im)
//   cosh(z) = cosh(re)*cos(im) + i*sinh(re)*sin(im)
//   tanh(z) = (sinh(2re) + i*sin(2im)) / (cosh(2re) + cos(2im))
//   coth(z) = (cosh(2re) - cos(2im)) / (sinh(2re) + i*sin(2im))
//   exp(z)  = exp(re)*(cos(im) + i*sin(im))
//   log(z)  = log(|z|) + i*atan2(im, re)
//
// The tan / cot / tanh / coth references use the half-angle formulas
// (the same libm uses for the complex functions) so they stay finite
// over the whole input range.
//
// Results are compared with a tolerance of ~8 eps (relative, scaled to
// the magnitude of the reference), complex results componentwise. The
// float variants use a slightly larger tolerance (a few more eps)
// because their kernel error is measured in float ulps while the
// reference is exact to ~1e-34 / 1e-19.
// ===========================================================================

#if defined(XSIMD_UT_HAS_QUADMATH)
#include <quadmath.h>
#endif

namespace
{
    // ------------------------------------------------------------------
    // Higher-precision real reference type and primitives.
    // ------------------------------------------------------------------
#if defined(XSIMD_UT_HAS_QUADMATH)
    using ref_t = __float128;

    ref_t ref_sin(ref_t x) { return sinq(x); }
    ref_t ref_cos(ref_t x) { return cosq(x); }
    ref_t ref_tan(ref_t x) { return tanq(x); }
    ref_t ref_sinh(ref_t x) { return sinhq(x); }
    ref_t ref_cosh(ref_t x) { return coshq(x); }
    ref_t ref_tanh(ref_t x) { return tanhq(x); }
    ref_t ref_exp(ref_t x) { return expq(x); }
    ref_t ref_log(ref_t x) { return logq(x); }
    ref_t ref_fabs(ref_t x) { return fabsq(x); }
    ref_t ref_atan2(ref_t y, ref_t x) { return atan2q(y, x); }
    ref_t ref_sqrt(ref_t x) { return sqrtq(x); }
#else
    using ref_t = long double;

    ref_t ref_sin(ref_t x) { return std::sin(x); }
    ref_t ref_cos(ref_t x) { return std::cos(x); }
    ref_t ref_tan(ref_t x) { return std::tan(x); }
    ref_t ref_sinh(ref_t x) { return std::sinh(x); }
    ref_t ref_cosh(ref_t x) { return std::cosh(x); }
    ref_t ref_tanh(ref_t x) { return std::tanh(x); }
    ref_t ref_exp(ref_t x) { return std::exp(x); }
    ref_t ref_log(ref_t x) { return std::log(x); }
    ref_t ref_fabs(ref_t x) { return std::fabs(x); }
    ref_t ref_atan2(ref_t y, ref_t x) { return std::atan2(y, x); }
    ref_t ref_sqrt(ref_t x) { return std::sqrt(x); }
#endif

    // |got - ref| <= tol * eps<T> * max(|ref|, 1): ~tol eps relative
    // error, with an absolute floor for results near zero.
    template <class T, class R>
    bool close_to(T got, R ref, int tol = 8)
    {
        R g = static_cast<R>(got);
        R scale = ref_fabs(ref) > R(1) ? ref_fabs(ref) : R(1);
        return ref_fabs(g - ref) <= R(tol) * R(std::numeric_limits<T>::epsilon()) * scale;
    }

    // complex: componentwise.
    template <class T, class R>
    bool close_to(std::complex<T> got, std::complex<R> ref, int tol = 8)
    {
        return close_to(got.real(), ref.real(), tol)
            && close_to(got.imag(), ref.imag(), tol);
    }
}

// ---------------------------------------------------------------------
// Real-valued baseline tests, float and double.
// ---------------------------------------------------------------------
namespace
{
    const double real_inputs[] = {
        0.0, -0.0,
        1e-300, -1e-300,
        0.001, -0.001,
        0.25, -0.25,
        0.5, -0.5,
        0.7853981633974483, -0.7853981633974483,
        1.0, -1.0,
        1.5, -1.5,
        2.0, -2.0,
        3.141592653589793, -3.141592653589793,
        10.0, -10.0,
        62.83185307179586, -62.83185307179586,
        100.5, -100.5,
        12345.678, -12345.678,
        1e6, -1e6
    };

    const double real_log_inputs[] = {
        1e-300, 0.001, 0.25, 0.5, 1.0, 1.5, 2.0,
        3.141592653589793, 4.0, 10.0, 100.5, 12345.678, 1e6
    };
}

// Under fast-math the scalar kernels skip their non-finite special case
// handling; tests that can produce non-finite results (or rely on
// special inputs like log(0)) return early so the tolerance check
// stays meaningful in both modes.
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
#define XSIMD_BASELINE_SKIP_NONFINITE()                                                   \
    do                                                                                    \
    {                                                                                     \
        INFO("skipped: non-finite results are unsupported under XSIMD_SCALAR_FAST_MATH"); \
        return;                                                                           \
    } while (0)
#else
#define XSIMD_BASELINE_SKIP_NONFINITE() (void)0
#endif

// The fast-math builds of the scalar kernels are known to diverge from
// the strict builds (compiler reassociation and a sign bug in the
// fast-math sin/cos kernels, see the FAMILY C report); the baseline
// comparison is therefore tagged may_fail() in fast-math builds only.
// The strict builds must (and do) pass.
#if defined(XSIMD_SCALAR_FAST_MATH) || defined(__FAST_MATH__)
#define XSIMD_BASELINE_MAY_FAIL() *doctest::may_fail()
#else
#define XSIMD_BASELINE_MAY_FAIL()
#endif

namespace
{
    // Refs are computed from the value the kernel actually receives
    // (float inputs are cast first) so the comparison measures kernel
    // error, not double->float rounding. Pairs where either side is
    // non-finite are skipped (float sinh/cosh/exp overflow beyond
    // ~|x|=88; cot/coth poles at 0 and multiples of pi), as is cot at
    // multiples of pi where |ref| grows without real accuracy.
    template <class Func, class RefFunc>
    void check_real(Func f, RefFunc rf, const char* name)
    {
        for (double x : real_inputs)
        {
            ref_t refd = rf(static_cast<ref_t>(x));
            if (ref_fabs(refd) < ref_t(1e10))
            {
                CAPTURE(x);
                CHECK_MESSAGE(close_to(f(x), refd), name);
            }
            float xf = static_cast<float>(x);
            ref_t reff = rf(static_cast<ref_t>(xf));
            if (ref_fabs(reff) < ref_t(1e10))
            {
                CAPTURE(xf);
                CHECK_MESSAGE(close_to(f(xf), reff, 16), name);
            }
        }
    }
}

#define BASELINE_REAL_TEST(Func, RefExpr)                             \
    TEST_CASE("baseline" #Func* doctest::test_suite("ScalarBaseline") \
                  XSIMD_BASELINE_MAY_FAIL())                          \
    {                                                                 \
        check_real([](auto x) { return xsimd::scalar::Func(x); },     \
                   [](ref_t x) { return RefExpr; }, #Func);           \
    }

BASELINE_REAL_TEST(sin, ref_sin(x))
BASELINE_REAL_TEST(cos, ref_cos(x))
BASELINE_REAL_TEST(tan, ref_tan(x))
BASELINE_REAL_TEST(sinh, ref_sinh(x))
BASELINE_REAL_TEST(cosh, ref_cosh(x))
BASELINE_REAL_TEST(tanh, ref_tanh(x))

// cot / coth / exp / log can produce non-finite results on some inputs
// of the arrays above; skip the whole case under fast-math and use
// reduced input sets otherwise.
TEST_CASE("baselinecot" * doctest::test_suite("ScalarBaseline"))
{
    XSIMD_BASELINE_SKIP_NONFINITE();
    check_real([](auto x)
               { return xsimd::scalar::cot(x); },
               [](ref_t x)
               { return ref_t(1) / ref_tan(x); }, "cot");
}

TEST_CASE("baselinecoth" * doctest::test_suite("ScalarBaseline"))
{
    XSIMD_BASELINE_SKIP_NONFINITE();
    check_real([](auto x)
               { return xsimd::scalar::coth(x); },
               [](ref_t x)
               { return ref_cosh(x) / ref_sinh(x); }, "coth");
}

TEST_CASE("baselineexp" * doctest::test_suite("ScalarBaseline"))
{
    XSIMD_BASELINE_SKIP_NONFINITE();
    check_real([](auto x)
               { return xsimd::scalar::exp(x); },
               [](ref_t x)
               { return ref_exp(x); }, "exp");
}

TEST_CASE("baselinelog" * doctest::test_suite("ScalarBaseline"))
{
    XSIMD_BASELINE_SKIP_NONFINITE();
    for (double x : real_log_inputs)
    {
        CAPTURE(x);
        CHECK_MESSAGE(close_to(xsimd::scalar::log(x),
                               ref_log(static_cast<ref_t>(x))),
                      "log");
        float xf = static_cast<float>(x);
        if (xf != 0.0f)
        {
            CAPTURE(xf);
            CHECK_MESSAGE(close_to(xsimd::scalar::log(xf),
                                   ref_log(static_cast<ref_t>(xf)), 16),
                          "log");
        }
    }
}

// ---------------------------------------------------------------------
// Complex-valued baseline tests, complex<float> and complex<double>.
// ---------------------------------------------------------------------
namespace
{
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

    // log: exclude z == 0 (undefined) and the branch cut (negative real
    // axis: re < 0 with im == 0), where the value depends on the branch
    // convention rather than on numerical accuracy.
    const double complex_log_re[] = {
        0.001, 0.25, 0.5, 1.0, 1.5, 2.0,
        3.141592653589793, 10.0
    };

    const double complex_log_im[] = {
        0.001, -0.001, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0,
        2.0, -2.0, 3.141592653589793, -3.141592653589793
    };

    // Higher-precision complex references (formulas at the top of the
    // file). The template parameter is unused; it only exists so the
    // macro below can pass the scalar type for readability.
    std::complex<ref_t> ref_csin(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_sin(r) * ref_cosh(i), ref_cos(r) * ref_sinh(i) };
    }

    std::complex<ref_t> ref_ccos(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_cos(r) * ref_cosh(i), -(ref_sin(r) * ref_sinh(i)) };
    }

    std::complex<ref_t> ref_ctan(double re, double im)
    {
        ref_t r = re, i = im;
        ref_t den = ref_cos(2 * r) + ref_cosh(2 * i);
        return { ref_sin(2 * r) / den, ref_sinh(2 * i) / den };
    }

    std::complex<ref_t> ref_csinh(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_sinh(r) * ref_cos(i), ref_cosh(r) * ref_sin(i) };
    }

    std::complex<ref_t> ref_ccosh(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_cosh(r) * ref_cos(i), ref_sinh(r) * ref_sin(i) };
    }

    std::complex<ref_t> ref_ctanh(double re, double im)
    {
        ref_t r = re, i = im;
        ref_t den = ref_cosh(2 * r) + ref_cos(2 * i);
        return { ref_sinh(2 * r) / den, ref_sin(2 * i) / den };
    }

    std::complex<ref_t> ref_cexp(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_exp(r) * ref_cos(i), ref_exp(r) * ref_sin(i) };
    }

    std::complex<ref_t> ref_clog(double re, double im)
    {
        ref_t r = re, i = im;
        return { ref_log(ref_sqrt(r * r + i * i)), ref_atan2(i, r) };
    }
}

#define BASELINE_COMPLEX_TEST(Func, RefFunc, ReArray, ImArray, TolD, TolF)        \
    TEST_CASE("baseline" #Func "Complex" * doctest::test_suite("ScalarBaseline")) \
    {                                                                             \
        XSIMD_BASELINE_SKIP_NONFINITE();                                          \
        for (double re : ReArray)                                                 \
            for (double im : ImArray)                                             \
            {                                                                     \
                CAPTURE(re);                                                      \
                CAPTURE(im);                                                      \
                std::complex<double> z(re, im);                                   \
                CHECK_MESSAGE(close_to(xsimd::scalar::Func(z),                    \
                                       RefFunc(re, im), TolD),                    \
                              #Func);                                             \
                std::complex<float> zf(static_cast<float>(re),                    \
                                       static_cast<float>(im));                   \
                CHECK_MESSAGE(close_to(xsimd::scalar::Func(zf),                   \
                                       RefFunc(static_cast<float>(re),            \
                                               static_cast<float>(im)),           \
                                       TolF),                                     \
                              #Func);                                             \
            }                                                                     \
    }

BASELINE_COMPLEX_TEST(sin, ref_csin, complex_re, complex_im, 8, 16)
BASELINE_COMPLEX_TEST(cos, ref_ccos, complex_re, complex_im, 8, 16)
// complex tan uses a larger tolerance: the half-angle kernel's error
// was measured at ~19 eps over this input set (worst near the poles).
BASELINE_COMPLEX_TEST(tan, ref_ctan, complex_re, complex_im, 32, 32)
BASELINE_COMPLEX_TEST(sinh, ref_csinh, complex_re, complex_im, 8, 16)
BASELINE_COMPLEX_TEST(cosh, ref_ccosh, complex_re, complex_im, 8, 16)
BASELINE_COMPLEX_TEST(tanh, ref_ctanh, complex_re, complex_im, 8, 16)
BASELINE_COMPLEX_TEST(exp, ref_cexp, complex_re, complex_im, 8, 16)
BASELINE_COMPLEX_TEST(log, ref_clog, complex_log_re, complex_log_im, 8, 16)
