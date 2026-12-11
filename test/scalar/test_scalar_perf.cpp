/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

// Performance comparison: xsimd::scalar kernels vs the system libm.
//
// The timing harness feeds each function a cycling sequence of input
// values so the compiler cannot constant-fold the calls, and accumulates
// the results into a sink that is printed at the end (so the calls
// cannot be dead-code eliminated). For every function we report
//
//   * xsimd   : ns/call of the xsimd::scalar kernel
//   * libm    : ns/call of the system libm function
//   * speedup : libm / xsimd (> 1 means xsimd is faster)
//
// Inputs are plain finite values in the "hot" range of each function;
// this is a throughput micro-benchmark, not a special-case study.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "xsimd/xsimd.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

namespace
{
    using clock_type = std::chrono::steady_clock;

    // Number of inner repetitions per measurement; the reported time is
    // the best of several rounds to damp scheduler noise.
    constexpr int reps = 200000;
    constexpr int rounds = 7;

    // Cheap pseudo-random but fully deterministic input generator
    // (xorshift32), so both sides are fed exactly the same values.
    struct input_sequence
    {
        uint32_t state;
        explicit input_sequence(uint32_t seed)
            : state(seed ? seed : 1u)
        {
        }
        double next(double lo, double hi)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return lo + (double(state) / double(0xffffffffu)) * (hi - lo);
        }
        float next(float lo, float hi)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return lo + (float(state) / float(0xffffffffu)) * (hi - lo);
        }
    };

    template <class F>
    double best_ns_per_call(F&& fn)
    {
        double best = 1e30;
        for (int r = 0; r < rounds; ++r)
        {
            auto t0 = clock_type::now();
            double sink = fn();
            auto t1 = clock_type::now();
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
            if (ns < best)
                best = ns;
            if (sink == 12345.678e300) // never true, keeps the sink alive
                std::printf("%f", sink);
        }
        return best;
    }

    // Sink printed once at the end so calls are not eliminated.
    double g_sink = 0.0;

    struct result_row
    {
        const char* name;
        double xsimd_ns;
        double libm_ns;
    };

    std::vector<result_row> g_rows;

    template <class T, class XS, class Libm>
    void benchmark(const char* name, T lo, T hi, XS&& xs, Libm&& lm)
    {
        // identical inputs for both sides
        std::vector<T> vals(reps);
        input_sequence seq(0x9e3779b9u);
        for (int i = 0; i < reps; ++i)
            vals[i] = seq.next(lo, hi);

        T acc_t = T();
        double sx = best_ns_per_call([&]
                                     {
            T acc = T();
            for (int i = 0; i < reps; ++i)
                acc += xs(vals[i]);
            g_sink += double(acc);
            acc_t = acc;
            return double(acc); });
        double sl = best_ns_per_call([&]
                                     {
            T acc = T();
            for (int i = 0; i < reps; ++i)
                acc += lm(vals[i]);
            g_sink += double(acc);
            acc_t = acc;
            return double(acc); });
        g_rows.push_back({ name, sx, sl });
    }
}

TEST_CASE("performance vs libm")
{
    // "hot" input range per function, mirroring typical benchmark suites
    // ---- float (primary target) ----
    benchmark("f:sin", -3.14159265f, 3.14159265f, [](float x)
              { return xsimd::scalar::sin(x); }, [](float x)
              { return std::sin(x); });
    benchmark("f:cos", -3.14159265f, 3.14159265f, [](float x)
              { return xsimd::scalar::cos(x); }, [](float x)
              { return std::cos(x); });
    benchmark("f:tan", -1.5f, 1.5f, [](float x)
              { return xsimd::scalar::tan(x); }, [](float x)
              { return std::tan(x); });
    benchmark("f:asin", -1.0f, 1.0f, [](float x)
              { return xsimd::scalar::asin(x); }, [](float x)
              { return std::asin(x); });
    benchmark("f:acos", -1.0f, 1.0f, [](float x)
              { return xsimd::scalar::acos(x); }, [](float x)
              { return std::acos(x); });
    benchmark("f:atan", -2.0f, 2.0f, [](float x)
              { return xsimd::scalar::atan(x); }, [](float x)
              { return std::atan(x); });
    benchmark("f:atan2", 0.0f, 1.0f, [](float x)
              { return xsimd::scalar::atan2(x, 0.7f); }, [](float x)
              { return std::atan2(x, 0.7f); });
    benchmark("f:sinh", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::sinh(x); }, [](float x)
              { return std::sinh(x); });
    benchmark("f:cosh", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::cosh(x); }, [](float x)
              { return std::cosh(x); });
    benchmark("f:tanh", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::tanh(x); }, [](float x)
              { return std::tanh(x); });
    benchmark("f:asinh", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::asinh(x); }, [](float x)
              { return std::asinh(x); });
    benchmark("f:acosh", 1.0f, 3.0f, [](float x)
              { return xsimd::scalar::acosh(x); }, [](float x)
              { return std::acosh(x); });
    benchmark("f:atanh", -0.9f, 0.9f, [](float x)
              { return xsimd::scalar::atanh(x); }, [](float x)
              { return std::atanh(x); });
    benchmark("f:exp", -20.0f, 20.0f, [](float x)
              { return xsimd::scalar::exp(x); }, [](float x)
              { return std::exp(x); });
    benchmark("f:exp2", -20.0f, 20.0f, [](float x)
              { return xsimd::scalar::exp2(x); }, [](float x)
              { return std::exp2(x); });
    benchmark("f:expm1", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::expm1(x); }, [](float x)
              { return std::expm1(x); });
    benchmark("f:log", 1e-10f, 100.0f, [](float x)
              { return xsimd::scalar::log(x); }, [](float x)
              { return std::log(x); });
    benchmark("f:log2", 1e-10f, 100.0f, [](float x)
              { return xsimd::scalar::log2(x); }, [](float x)
              { return std::log2(x); });
    benchmark("f:log10", 1e-10f, 100.0f, [](float x)
              { return xsimd::scalar::log10(x); }, [](float x)
              { return std::log10(x); });
    benchmark("f:log1p", -0.99f, 3.0f, [](float x)
              { return xsimd::scalar::log1p(x); }, [](float x)
              { return std::log1p(x); });
    benchmark("f:cbrt", 1e-3f, 1e3f, [](float x)
              { return xsimd::scalar::cbrt(x); }, [](float x)
              { return std::cbrt(x); });
    benchmark("f:hypot", 0.0f, 1.0f, [](float x)
              { return xsimd::scalar::hypot(x, 0.6f); }, [](float x)
              { return std::hypot(x, 0.6f); });
    benchmark("f:erf", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::erf(x); }, [](float x)
              { return std::erf(x); });
    benchmark("f:erfc", -3.0f, 3.0f, [](float x)
              { return xsimd::scalar::erfc(x); }, [](float x)
              { return std::erfc(x); });
    benchmark("f:lgamma", 0.1f, 20.0f, [](float x)
              { return xsimd::scalar::lgamma(x); }, [](float x)
              { return std::lgamma(x); });
    benchmark("f:tgamma", 0.1f, 20.0f, [](float x)
              { return xsimd::scalar::tgamma(x); }, [](float x)
              { return std::tgamma(x); });

    // ---- double ----
    benchmark("d:sin", -3.14159265, 3.14159265, [](double x)
              { return xsimd::scalar::sin(x); }, [](double x)
              { return std::sin(x); });
    benchmark("d:cos", -3.14159265, 3.14159265, [](double x)
              { return xsimd::scalar::cos(x); }, [](double x)
              { return std::cos(x); });
    benchmark("d:tan", -1.5, 1.5, [](double x)
              { return xsimd::scalar::tan(x); }, [](double x)
              { return std::tan(x); });
    benchmark("d:asin", -1.0, 1.0, [](double x)
              { return xsimd::scalar::asin(x); }, [](double x)
              { return std::asin(x); });
    benchmark("d:acos", -1.0, 1.0, [](double x)
              { return xsimd::scalar::acos(x); }, [](double x)
              { return std::acos(x); });
    benchmark("d:atan", -2.0, 2.0, [](double x)
              { return xsimd::scalar::atan(x); }, [](double x)
              { return std::atan(x); });
    benchmark("d:atan2", 0.0, 1.0, [](double x)
              { return xsimd::scalar::atan2(x, 0.7); }, [](double x)
              { return std::atan2(x, 0.7); });
    benchmark("d:sinh", -3.0, 3.0, [](double x)
              { return xsimd::scalar::sinh(x); }, [](double x)
              { return std::sinh(x); });
    benchmark("d:cosh", -3.0, 3.0, [](double x)
              { return xsimd::scalar::cosh(x); }, [](double x)
              { return std::cosh(x); });
    benchmark("d:tanh", -3.0, 3.0, [](double x)
              { return xsimd::scalar::tanh(x); }, [](double x)
              { return std::tanh(x); });
    benchmark("d:asinh", -3.0, 3.0, [](double x)
              { return xsimd::scalar::asinh(x); }, [](double x)
              { return std::asinh(x); });
    benchmark("d:acosh", 1.0, 3.0, [](double x)
              { return xsimd::scalar::acosh(x); }, [](double x)
              { return std::acosh(x); });
    benchmark("d:atanh", -0.9, 0.9, [](double x)
              { return xsimd::scalar::atanh(x); }, [](double x)
              { return std::atanh(x); });
    benchmark("d:exp", -20.0, 20.0, [](double x)
              { return xsimd::scalar::exp(x); }, [](double x)
              { return std::exp(x); });
    benchmark("d:exp2", -20.0, 20.0, [](double x)
              { return xsimd::scalar::exp2(x); }, [](double x)
              { return std::exp2(x); });
    benchmark("d:expm1", -3.0, 3.0, [](double x)
              { return xsimd::scalar::expm1(x); }, [](double x)
              { return std::expm1(x); });
    benchmark("d:log", 1e-10, 100.0, [](double x)
              { return xsimd::scalar::log(x); }, [](double x)
              { return std::log(x); });
    benchmark("d:log2", 1e-10, 100.0, [](double x)
              { return xsimd::scalar::log2(x); }, [](double x)
              { return std::log2(x); });
    benchmark("d:log10", 1e-10, 100.0, [](double x)
              { return xsimd::scalar::log10(x); }, [](double x)
              { return std::log10(x); });
    benchmark("d:log1p", -0.99, 3.0, [](double x)
              { return xsimd::scalar::log1p(x); }, [](double x)
              { return std::log1p(x); });
    benchmark("d:cbrt", 1e-3, 1e3, [](double x)
              { return xsimd::scalar::cbrt(x); }, [](double x)
              { return std::cbrt(x); });
    benchmark("d:hypot", 0.0, 1.0, [](double x)
              { return xsimd::scalar::hypot(x, 0.6); }, [](double x)
              { return std::hypot(x, 0.6); });
    benchmark("d:erf", -3.0, 3.0, [](double x)
              { return xsimd::scalar::erf(x); }, [](double x)
              { return std::erf(x); });
    benchmark("d:erfc", -3.0, 3.0, [](double x)
              { return xsimd::scalar::erfc(x); }, [](double x)
              { return std::erfc(x); });
    benchmark("d:lgamma", 0.1, 20.0, [](double x)
              { return xsimd::scalar::lgamma(x); }, [](double x)
              { return std::lgamma(x); });
    benchmark("d:tgamma", 0.1, 20.0, [](double x)
              { return xsimd::scalar::tgamma(x); }, [](double x)
              { return std::tgamma(x); });

    // ---- complex<float> (primary target) ----
    benchmark("cf:exp", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::exp(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::exp(std::complex<float>(x, 0.5f))); });
    benchmark("cf:log", 0.1f, 10.0f, [](float x)
              { return std::real(xsimd::scalar::log(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::log(std::complex<float>(x, 0.5f))); });
    benchmark("cf:sin", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::sin(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::sin(std::complex<float>(x, 0.5f))); });
    benchmark("cf:cos", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::cos(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::cos(std::complex<float>(x, 0.5f))); });
    benchmark("cf:tan", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::tan(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::tan(std::complex<float>(x, 0.5f))); });
    benchmark("cf:cot", -1.5f, 1.5f, [](float x)
              { return std::real(std::complex<float>(1.0f) / xsimd::scalar::tan(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::complex<float>(1.0f) / std::tan(std::complex<float>(x, 0.5f))); });
    benchmark("cf:sinh", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::sinh(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::sinh(std::complex<float>(x, 0.5f))); });
    benchmark("cf:cosh", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::cosh(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::cosh(std::complex<float>(x, 0.5f))); });
    benchmark("cf:tanh", -1.5f, 1.5f, [](float x)
              { return std::real(xsimd::scalar::tanh(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::tanh(std::complex<float>(x, 0.5f))); });
    benchmark("cf:coth", -1.5f, 1.5f, [](float x)
              { return std::real(std::complex<float>(1.0f) / xsimd::scalar::tanh(std::complex<float>(x, 0.5f))); }, [](float x)
              { return std::real(std::complex<float>(1.0f) / std::tanh(std::complex<float>(x, 0.5f))); });

    // ---- complex<double> (mirrors the complex<float> set) ----
    benchmark("cd:exp", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::exp(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::exp(std::complex<double>(x, 0.5))); });
    benchmark("cd:log", 0.1, 10.0, [](double x)
              { return std::real(xsimd::scalar::log(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::log(std::complex<double>(x, 0.5))); });
    benchmark("cd:sin", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::sin(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::sin(std::complex<double>(x, 0.5))); });
    benchmark("cd:cos", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::cos(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::cos(std::complex<double>(x, 0.5))); });
    benchmark("cd:tan", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::tan(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::tan(std::complex<double>(x, 0.5))); });
    benchmark("cd:cot", -1.5, 1.5, [](double x)
              { return std::real(std::complex<double>(1.0) / xsimd::scalar::tan(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::complex<double>(1.0) / std::tan(std::complex<double>(x, 0.5))); });
    benchmark("cd:sinh", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::sinh(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::sinh(std::complex<double>(x, 0.5))); });
    benchmark("cd:cosh", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::cosh(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::cosh(std::complex<double>(x, 0.5))); });
    benchmark("cd:tanh", -1.5, 1.5, [](double x)
              { return std::real(xsimd::scalar::tanh(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::tanh(std::complex<double>(x, 0.5))); });
    benchmark("cd:coth", -1.5, 1.5, [](double x)
              { return std::real(std::complex<double>(1.0) / xsimd::scalar::tanh(std::complex<double>(x, 0.5))); }, [](double x)
              { return std::real(std::complex<double>(1.0) / std::tanh(std::complex<double>(x, 0.5))); });

    // ---- report ----
    std::printf("\n%-10s %12s %12s %9s\n", "function", "xsimd[ns]", "libm[ns]", "speedup");
    std::printf("%-10s %12s %12s %9s\n", "--------", "---------", "--------", "-------");
    for (const auto& r : g_rows)
    {
        double speedup = r.xsimd_ns > 0.0 ? r.libm_ns / r.xsimd_ns : 0.0;
        std::printf("%-10s %12.2f %12.2f %9.2fx\n",
                    r.name, r.xsimd_ns, r.libm_ns, speedup);
    }
    std::printf("\n(sink = %.17g)\n", g_sink);
}
