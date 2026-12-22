# HPSR — High-Performance Symbolic Regression

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Platform](https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey.svg)]()
[![OpenMP](https://img.shields.io/badge/parallelism-OpenMP-orange.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**HPSR** (High-Performance Symbolic Regression) is a zero-dependency C++20 symbolic regression engine engineered for low-level numerical throughput. Its core innovation is a bespoke **runtime x86-64 SIMD/FMA Just-In-Time (JIT) compiler** that emits native machine code directly into thread-local executable arenas—eliminating interpreter dispatch overhead and external compiler dependencies (such as LLVM).

Designed for scientific discovery, physical law recovery, and drift-resilient surrogate modeling, HPSR pairs its JIT evaluator with an **L1d-cache-resident reverse-mode automatic differentiation engine (`TapeGrad`)**, hybrid **BFGS / L-BFGS / Nelder-Mead** nonlinear constant optimization, **Fused Probe** screening, **SkeletonCache** deduplication, and multi-island **Age-Fitness Pareto Optimization (AFPO)**.

---

## Key Features

- **Zero-Dependency Runtime x86-64 JIT Compiler**
  - Emits raw machine code directly into lock-free, thread-local executable arenas (`JITCodeArena`) in microseconds.
  - Automatic CPU dispatch across **SSE2**, **AVX2 + FMA** (256-bit VEX), and **AVX-512F + FMA** (512-bit EVEX) in both **FP64** and **FP32** precision.
  - **Fused Loss Kernels (`FUSED_SSE`)**: computes predictions, residuals, and sum-of-squared-errors directly in vector registers without intermediate memory writes.
  - **AST-Level Optimizations**: automatic FMA pattern matching (`FMADD`, `FMSUB`, `FNMADD`), Sethi–Ullman register pressure scheduling, and frequency-driven register pinning.
  - **Dynamic `libmvec` Linking**: resolves GNU vectorized math symbols (`_ZGVdN4v_*`, `_ZGVeN8v_*`, etc.) at runtime via `dlopen`/`dlsym` with ABI-compatible fallbacks for transcendental functions (including `erf`).
- **L1d-Resident Reverse-Mode AD (`TapeGrad`)**
  - Block-wise reverse-mode differentiation (`kBlock = 64`) keeping forward values and adjoints inside the L1 data cache.
  - Automatic hoisting of constant-independent subexpressions across optimizer iterations.
  - SIMD-accelerated forward and backward transcendental passes.
- **Fast Nonlinear Constant Optimization**
  - Supports dense **BFGS** (for $C \le 16$ constants) and limited-memory **L-BFGS**.
  - **Fused Probe Screening**: evaluates candidates on a 25% data subsample before promoting promising topologies to full optimization.
  - **Structural `SkeletonCache`**: canonicalizes simplified ASTs to avoid redundant optimization of duplicate expression skeletons.
- **Evolutionary Search & Regularization**
  - Multi-island **AFPO** parallelized with OpenMP, featuring ring migration, periodic restarts, and live Pareto archive tracking.
  - **BIC-based parsimony**, algebraic simplification, and optional nested transcendental constraints (preventing unphysical compositions like `sin(cos(x))` or `erf(erf(x))`).

---

## Supported Operators

| Class | Operators | Execution Path |
| :--- | :--- | :--- |
| **Binary (Algebraic)** | `+`, `-`, `*`, `/` | Inline SIMD / FMA |
| **Binary (Power)** | `^` (`pow`) | Dynamic `libmvec` / `libm` |
| **Unary (Group A — Hardware Inline)** | `square`, `cube`, `sqrt`, `neg`, `abs`, `inv`, `relu` | Inline SIMD (preserves register pinning) |
| **Unary (Group B — Transcendentals)** | `exp`, `log`, `sin`, `cos`, `tanh`, `erf` | Dynamic `libmvec` / `libm` |

---

## Requirements & Building

### Requirements
- Linux on **x86-64** (SSE2 minimum; AVX2+FMA or AVX-512F recommended)
- **GCC 11+** or **Clang 14+** with C++20 and OpenMP support
- Standard POSIX libraries (`-ldl`, `-lm`, `-fopenmp`)
- Optional: GNU `libmvec` (`glibc >= 2.22`) for vectorized transcendentals (detected automatically at runtime)

### Build
```bash
git clone https://github.com/your-org/HPSR.git
cd HPSR
make -j
```
*(Or compile directly with `g++ -O3 -march=native -std=c++20 -fopenmp ... -ldl -lm` depending on your `Makefile` / `CMakeLists.txt`.)*

---

## Quick Start

HPSR expects a standard comma-separated CSV file with a header row where the **last column** is the target variable (`y`).

### Basic Run (FP64 + L-BFGS + SkeletonCache)
```bash
HPSR_AD_GRAD=1 HPSR_FUSED_PROBE=1 OMP_PROC_BIND=close OMP_PLACES=cores \
./hpsr data.csv \
  --seed 2026 \
  --optimizer lbfgs \
  --precision f64 \
  --skeleton-cache \
  --islands 8 \
  --gens 400 \
  --patience 100 \
  --parsimony 4.0 \
  --binary-operators "+,-,*,/" \
  --unary-operators "square,sqrt,inv,log,erf" \
  --output-csv pareto_front.csv
```

### High-Throughput FP32 Run
```bash
HPSR_AD_GRAD=1 HPSR_FUSED_PROBE=1 \
./hpsr data.csv \
  --seed 2026 \
  --optimizer lbfgs \
  --precision f32 \
  --skeleton-cache \
  --gens 300 \
  --target-cost 1e-6 \
  --binary-operators "+,-,*,/" \
  --unary-operators "sin,cos,exp,log,erf" \
  --output-csv pareto_f32.csv
```

---

## CLI Options & Environment Variables

### Key CLI Flags
| Flag | Description |
| :--- | :--- |
| `--seed <int>` | Random seed for reproducibility and train/test split |
| `--optimizer <lbfgs\|bfgs>` | Nonlinear constant optimizer (`bfgs` for dense Hessian up to 16 constants, `lbfgs` for general use) |
| `--precision <f64\|f32>` | Floating-point precision for JIT kernels and `TapeGrad` |
| `--skeleton-cache` | Enable structural deduplication cache across generations |
| `--islands <int>` | Number of parallel OpenMP evolutionary islands |
| `--gens <int>` | Maximum number of generations |
| `--patience <int>` | Early-stopping patience (generations without improvement) |
| `--parsimony <float>` | BIC complexity penalty weight (higher values favor shorter expressions) |
| `--target-cost <float>` | Early-stop MSE threshold |
| `--binary-operators "<list>"` | Comma-separated binary operators (e.g., `"+,-,*,/,^"`) |
| `--unary-operators "<list>"` | Comma-separated unary operators (e.g., `"square,sqrt,inv,log,erf"`) |
| `--output-csv <path>` | Export the non-dominated Pareto front to CSV |

### Environment Variables
- `HPSR_AD_GRAD=1` — Enables `TapeGrad` L1d-resident reverse-mode AD (recommended).
- `HPSR_FUSED_PROBE=1` — Enables 25% subsampled probe screening prior to full constant optimization.
- `OMP_NUM_THREADS=<N>` — Controls the number of OpenMP threads.
- `OMP_PROC_BIND=close OMP_PLACES=cores` — Recommended thread pinning for optimal L1d/L2 cache locality.

---

## Output

During execution, HPSR displays a real-time terminal dashboard showing:
- Active ISA, precision, thread count, and generation throughput (`gen/s`);
- Current best expression, Train/Test MSE, RMSE, $R^2$, node count (`N`), depth (`D`), and constant count (`C`);
- Live non-dominated Pareto front;
- Detailed telemetry for BFGS/L-BFGS, JIT compilations, kernel throughput (`evals/s`), and `SkeletonCache` hit rate.

The full Pareto front is exported to the path specified by `--output-csv`.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
