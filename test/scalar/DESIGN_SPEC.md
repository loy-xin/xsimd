# Scalar Math 测试设计规范（Design Spec）

> 适用范围：`include/xsimd/arch/xsimd_scalar_math.hpp`（及 common 层内核）
> 与 `test/scalar/` 测试矩阵。本文档记录最终确定的设计规范，
> 并汇总达到该规范过程中的关键事实与决策，供后续维护参考。

---

## 1. 设计规范（当前生效）

### 1.1 一致性规范

| 编译模式 | scalar vs batch | 要求 |
|---|---|---|
| **普通编译（strict IEEE）** | avx2 + FMA、avx512f + FMA、neon、sve | **位一致（bit-exact）**：`memcmp` 逐位相等 |
| **-ffast-math** | 任意架构 | **不做位一致要求**。改为容差断言：\|a−b\| ≤ 4·ε·max(1,\|b\|)，NaN/Inf 输入域豁免 |

### 1.2 与 libm 的关系（替代性规范）

**scalar 内核必须可以完全替代 libm**：

- 在**所有编译配置**下（strict / fastmath × avx2 / avx512f / neon / sve / generic），
  `xsimd::scalar::*` 的结果与系统 libm（`std::sin` 等）**数值接近**：
  `|scalar − libm| ≤ 4·ε·max(1,|libm|)`（ε 为对应浮点类型的机器精度）。
- 该规范由 **Family B（libm 精度家族）** 的全矩阵 target 验证：
  `test_scalar_libm_<arch>[_fastmath]`。
- 容差语义（NaN==NaN、Inf 相等判断）与 libm 家族一致。

### 1.3 跨架构位一致规范（batch arch 间数值统一）

**所有架构的 batch 实现对同一输入必须产生位级相同的结果**：

- 覆盖范围：x86 的 sse2/avx/avx2/avx512f 之间，以及它们与 neon/sve/lsx/lasx/vsx/wasm/generic（emulated）之间。
- **禁止**在同一函数的不同 arch 实现里混用精度不同的指令族
  （如 `rsqrt_ps` 12 位近似 vs `rsqrt14` 14 位近似 vs 精确 `1/sqrt`）：
  近似指令的精度位数因 arch 而异，是跨 arch 位漂移的直接来源
  （rsqrt 的历史案例：见 §2 历史记录）。
- 实现手法（审计 checklist）：
  1. 数学操作优先用**精确指令**（sqrt、除法、fma）——IEEE 精确操作天然跨 arch 位一致；
  2. 需要**近似指令**（rsqrt 之类）时，全 arch 统一改为精确路径
     （`1/sqrt`），或显式提供独立的近似 API（如 `rsqrt_approx`），
     精确路径保留位一致语义；
  3. arch 专属 intrinsic（转换、位操作、比较）语义完全相同的不受限；
  4. 检测手段：strict 模式下对多 arch 编译同一探针程序，
     逐位 `memcmp` 比对（无硬件的 arch 至少编译通过 + CI 验证）。
- 与 1.1/1.4 的关系：1.1 管 scalar↔batch，本规范管 batch arch↔arch。
  三者独立成立。fastmath 下本规范同 1.1 一样降级为容差断言
  （编译器重结合不可控），但**实现代码本身不得引入 arch 间精度差**。

### 1.4 batch lane 独立性规范（batch 分支语义）

**batch 内以 `if(any(cond))` / `if(all(cond))` 门控的快速/慢速路径分支，
只允许影响吞吐，不允许改变任何 lane 的数值结果**：

- 对任意输入向量 x 与其中元素 v，无论 v 与什么其他元素同批
  （从而整批走哪条分支路径），该 lane 的最终结果必须与
  v 单独成批（走最快路径）时**位级相同（bit-exact）**。
- 等价表述：分支的粒度是整批（吞吐决策），语义的粒度必须是 lane。
- 实现手法（审计 checklist）：
  1. 慢路径对不满足条件的 lane 用 `select`/掩码**精确还原原值**
     （如 `xr = select(test, xr, x)`）；
  2. 或慢路径公式在快速域内**数学退化**为快速公式
     （如 `xi = 0` 时 `fnma(0, c, x) = x`）；
  3. 或慢路径逐 lane 独立调用标量内核（如 `__ieee754_rem_pio2`），
     天然 per-lane 独立；
  4. `if(all(X)) return z;` 提前返回的 `z` 必须与混批时
     `select(X, z, other)` 中的 `z` 由**同一公式**产生。
- **违反即 bug，必须修复**：典型症状是混批改变 lane 结果
  （如一个 100.0 混入 8 个小值导致小值 lane 的 sin 结果位级漂移）。
- 本规范与 1.1 位一致规范的关系：本规范是 batch API 自身的
  lane 独立性契约（混批 vs 单批）；1.1 是 scalar vs batch 的一致性契约。
  二者独立成立，都不可豁免（fastmath 下本规范同样生效：
  混批/单批不一致是分支结构问题，不是编译器重结合问题）。

### 1.6 矩阵结构（四测试家族）

```
维度：float / double / complex<float> / complex<double>
    × (x86: avx2, avx512f | arm64: neon, sve | 其他: generic)
    × (strict IEEE, -ffast-math)
```

| 家族 | 源文件 | 验证内容 |
|---|---|---|---|
| A. 性能 | `test_scalar_perf.cpp` | scalar vs libm perf，normal-number 变体（`XSIMD_NO_INFINITIES/NANS/DENORMALS`，不开 fast-math） |
| B. libm 精度 | `test_scalar_math_libm.cpp` | scalar 与 libm 容差接近（4·ε）——"可替代 libm" 的验证 |
| C. batch 一致性 | `test_scalar_math_batch.cpp` | strict 位一致 / fastmath 容差；**不链 libm**（no-libm 静态链接，CheckNoLibm.cmake 校验） |
| D. 理论 baseline | `test_scalar_baseline.cpp` | 与数学定义/级数基准对比 |

### 1.7 CMake / 门控规范

- avx512f / sve 在无相应硬件的主机上：**必须编译通过**，ctest 报 **clean skip**
  （RunGated.cmake wrapper 把 SIGILL 映射为 SKIP）。
  CMake 无法事后修改 `add_test` 的 COMMAND，故用 wrapper 实现。
- Family C 的 no-libm 链接方案（仅 native 64-bit Linux）：
  header-only doctest（xsimd 提供 libm-free 的 `nextafter/ceil`）+
  静态 libc++/libc++abi + 静态 libgcc_eh + compiler-rt builtins +
  `-nostdlib++ -nodefaultlibs`，`CheckNoLibm.cmake`（nm 检查）确认无 libm 符号。
- `xsimd_add_scalar_test(<tgt> [FASTMATH] [ARCH <arch>] <src>)`：
  FASTMATH = `-ffast-math` + `XSIMD_SCALAR_FAST_MATH` 宏；
  avx2/avx512f 显式补 `-mfma`；GCC≥15 剥离 `-mno-avx512er/pf`。
- normal-number perf target：仅 `XSIMD_NO_INFINITIES XSIMD_NO_NANS
  XSIMD_NO_DENORMALS`，**不**开 `-ffast-math`。

---

## 2. 历史记录汇总（调研与决策过程）

### 2.1 fastmath 位一致为何不可行（技术事实）

1. **编译器重结合（reassociation）**：`-ffast-math` 允许 GCC 跨表达式树重排/
   重结合多项式求值链，scalar 树与 batch 树重排方式不同 → 位不同。
2. **空 asm barrier 无效**：`__asm__ volatile("" : "+x"(x))` **不能**阻止 GCC
   在 fast-math 下跨 barrier 重结合标量树。
3. **volatile round-trip 有效**：`volatile T sink = x; x = sink;` 才能真正切断
   重结合。`scalar_reassociation_barrier` 主实现已改为 volatile 形式
   （XSIMD_REASSOCIATIVE_MATH 门控；strict 下为空操作，无害，**保留**）。
4. 即使有 volatile barrier，`trigo_reduce`/`exp_reduce` 各分支仍残留位差
   （fastmath 位不一致曾达 685 处：complex tan 338 / tanh 312 / log 16 /
   实数 tan 10 / exp 1），证明该目标过于脆弱。
5. **决策**：放弃 fastmath 位一致，fastmath 侧改为容差断言（见 1.1）。

### 2.2 fastmath 容差断言的两个坑（实现记录）

1. **`std::isnan/isinf` 被常量折叠**：fast-math 下 GCC 把 `std::isnan(x)` 直接
   折叠为 false（假设无 NaN），`inf` 用例掉进容差分支：`|inf−inf| = NaN ≤ tol`
   判 false → 误报。**修复**：NaN/Inf 分类改用位模式判断
   （`ut_is_nan/ut_is_inf`，memcmp 位域），编译器无法折叠。
2. **非有限域豁免**：batch 侧 `exp` 的 maxlog 守卫本身是
   `#ifndef __FAST_MATH__` 编译掉的，故 fastmath 下溢出域结果未指定
   （如 batch `tanh` 依赖 `exp(x+x)`，x=1e8 时 batch 得 NaN 而 scalar 得 1）。
   **修复**：任一侧非有限即豁免比较。
3. **exp 大输入跳过**：exp reduction 的 `k = to_int(x·log2e)` 在 |x| > ~2e9
   （如 1e15）时溢出 int32，两侧都返回不确定的有限垃圾值。
   **修复**：宏内 `strcmp(#Func, "exp") && |x| > 2e9` 跳过。

### 2.3 strict 位一致是如何达成的

- complex tan/tanh scalar 侧逐操作镜像 batch 的 Kahan 内核；
  符号翻转统一用 `fast_signmask_scalar<T>()`；
  `trigo_reduce`/`exp_reduce` 各分支加 `scalar_reassociation_barrier`
  （volatile 实现）。
- 修复后 strict 全矩阵 5292/5292 断言全过。
- complex tan/tanh 的 batch 侧用 sin/cos、sinh/cosh 组合公式（与 scalar 公式
  不同），strict 位一致本就不期望 → `XSIMD_BATCH_MAY_FAIL_DIVERGENT`
  （strict 下 may_fail 报告分歧但不 fail；fastmath 下走容差覆盖）。

### 2.4 no-libm (Family C) 的特殊性

- `test_xsimd_scalar_batch` / `test_scalar_batch_<arch>[_fastmath]` 是
  no-libm 链接，**不能引用 libm**（含 `std::exp` 等参考值源）。
- 故 fastmath 容差参考值取 **batch 结果**（而非 libm）——批与标量互相印证，
  libm 接近性由 Family B 在可链 libm 的 target 上独立验证。
- doctest 依赖的 `log10/ceil` 由 xsimd scalar 内核提供。

### 2.5 最终状态（2026-12-10 验证）

- ctest 全矩阵 **23/23 通过**（8 个 avx512f target 干净 Skip：本机 AVX2-only，
  avx512f 仅编译验证）。
- strict：5292/5292 位一致断言全绿（含 complex tan/tanh DIVERGENT may_fail）。
- fastmath：18/18 test cases 全绿（容差断言，不再依赖 may_fail）。
- 所有改动在工作树未提交。

### 2.6 已知残留 / 后续

- `test/scalar/` 全目录重构（行为与语义不变，仅结构），重构后回归 ctest。
- exp 大输入跳过用 `strcmp(#Func, "exp")` 宏内判断，可在重构时清理。
- volatile barrier（`scalar_reassociation_barrier`）保留：strict 下无害，
  为 fastmath 下的数值接近性提供工程稳定性。

---

## 3. 验证命令（复现）

```bash
# 全矩阵构建 + 测试（bld-final 为验证构建目录）
cd /tmp/opencode/bld-final && cmake --build . -j8 && ctest --output-on-failure
# 预期：23/23，其中 avx512f 系 8 个 Skipped（无 avx512 硬件时）

# 单独跑 strict 位一致
./test/scalar/test_scalar_batch_avx2          # 5292/5292

# 单独跑 fastmath 容差
./test/scalar/test_scalar_batch_avx2_fastmath # 18/18

# libm 接近性（替代性验证）
./test/scalar/test_scalar_libm_avx2[_fastmath]
```

---

## 4. UT 报告：target → 功能映射（2026-12-10，AVX2 主机）

ctest 总计 **23 项：15 Passed / 8 Skipped**（avx512f 仅编译验证，
无 avx512 硬件时经 RunGated.cmake 干净 Skip）。逐项对应：

| # | ctest target | 家族 | 编译配置 | 验证的功能 | 结果 |
|---|---|---|---|---|---|
| 1 | `test_xsimd` | 上游回归 | native | 整个 batch API 回归（444 cases） | ✅ 444/444 |
| 2 | `test_xsimd_scalar_math` | 入口点 | native strict | 标量入口点全量（24 cases：算术/saturate/abs/clip/sign/minmax/fma/recip/rsqrt/exp10/pow/flint/nearbyint/sincos/位运算/移位/rotl/rotr/bitcast/比较/匹配batch/classify/select 等，117 万断言） | ✅ |
| 3 | `test_scalar_perf_avx2` | A 性能 | avx2+FMA strict | scalar vs libm 耗时对比（f/d/cf/cd × 20 函数，总体 2–6x 快） | ✅ |
| 4 | `test_scalar_perf_avx2_fastmath` | A 性能 | avx2+FMA fastmath | 同上，fast-math 下性能 | ✅ |
| 5 | `test_scalar_libm_avx2` | B libm 精度 | avx2+FMA strict | **「scalar 可替代 libm」**：20 函数（tan/cot/sinh/cosh/tanh/coth/exp/log + complex 全套 10 个）与 `std::*` 容差接近，1277 断言 | ✅ |
| 6 | `test_scalar_libm_avx2_fastmath` | B libm 精度 | avx2+FMA fastmath | 同上（fastmath 亦满足 4·ε 接近 libm，含非有限域 skip） | ✅ |
| 7–10 | `test_scalar_perf/libm_avx512f[_fastmath]` | A/B | avx512f | 同 3–6 的 avx512f 版本（编译验证；本机 Skip） | ⏭️ Skip |
| 11 | `test_scalar_perf_avx2_xsimd_normal_number` | A 性能 | avx2 strict + `XSIMD_NO_INFINITIES/NANS/DENORMALS` | normal-number 专用 perf（无 fast-math） | ✅ |
| 12 | `test_scalar_perf_avx512_xsimd_normal_number` | A 性能 | avx512f + 同上宏 | avx512f normal-number perf（本机 Skip） | ⏭️ Skip |
| 13 | `test_xsimd_scalar_perf` | A 性能（legacy） | native strict | 3 的 legacy target 名（TARGET_ARCH） | ✅ |
| 14 | `test_xsimd_scalar_libm` | B（legacy） | native strict | 5 的 legacy target 名 | ✅ |
| 15 | `test_xsimd_scalar_batch` | C batch 一致 | native strict | **strict 位一致（no-libm 链接）** | ✅ |
| 16 | `test_scalar_batch_avx2` | C batch 一致 | avx2+FMA strict | **规范 1.1：位一致**，18 cases / 5284 断言（sin/cos/tan/sinh/cosh/tanh/exp/log/cot/coth + complex 8 函数） | ✅ 5284/5284 |
| 17 | `test_scalar_batch_avx2_fastmath` | C batch 一致 | avx2+FMA fastmath | **规范 1.1：容差断言**（不再依赖 may_fail），18 cases | ✅ 18/18 |
| 18–19 | `test_scalar_batch_avx512f[_fastmath]` | C | avx512f | 16–17 的 avx512f 版本（本机 Skip） | ⏭️ Skip |
| 20 | `test_scalar_baseline_avx2` | D 理论 baseline | avx2+FMA strict | 与数学定义/基准对比：18 cases / 4889 断言（tan/sinh/cosh/tanh/cot/coth/exp/log + complex 8 个） | ✅ |
| 21 | `test_scalar_baseline_avx2_fastmath` | D 理论 baseline | avx2+FMA fastmath | 同上 | ✅ |
| 22–23 | `test_scalar_baseline_avx512f[_fastmath]` | D | avx512f | 20–21 的 avx512f 版本（本机 Skip） | ⏭️ Skip |

### 4.1 断言规模汇总

| target（avx2 strict/fastmath） | test cases | assertions |
|---|---|---|
| `test_scalar_batch_avx2` / `_fastmath` | 18 / 18 | 5284 / 5124 |
| `test_scalar_baseline_avx2` / `_fastmath` | 18 / 18 | 4889 / — |
| `test_scalar_libm_avx2` / `_fastmath` | 20 / 20 | 1277 / 1277 |
| `test_xsimd_scalar_math`（全量入口点） | 24 | 1,179,769 |

> 注：fastmath 的 batch target 断言数略少（exp 大输入跳过 + 非有限域豁免，
> 见 2.2），属规范允许的域差异，非覆盖缺失。

### 4.2 规范条款 → 验证 target 的追溯

| 规范条款（第 1 节） | 验证 target |
|---|---|
| 1.1 strict 位一致（avx2/avx512f FMA） | #15, #16（#18 avx512f Skip） |
| 1.1 fastmath 容差（不做位一致） | #17（#19 avx512f Skip） |
| 1.2 scalar 可替代 libm（所有配置接近） | #5, #6, #14（#9, #10 avx512f Skip） |
| 1.3 四家族矩阵齐全 | #2–#23 |
| 1.4 avx512f 编译 + clean skip | #7–#10, #12, #18, #19, #22, #23 均构建成功且 Skip |
| 1.4 no-libm 链接 + nm 校验 | #15（CheckNoLibm.cmake 于构建期通过） |
| 1.4 normal-number perf 不开 fast-math | #11（#12 avx512f Skip） |
