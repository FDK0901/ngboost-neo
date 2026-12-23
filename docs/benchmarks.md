# Benchmarks

Fit time in seconds for `NGBRegressor` (Normal, LogScore, default depth-3
trees), 10 boosting iterations, on synthetic data; produced by
`bench/bench_matrix.py` on 2026-12-24. Each number is one run, or the best of
two for runs under 5 seconds. "reference" is the Python reference
implementation in the same environment. Predicting is not included.

These are measurements on three particular machines, not promises.

## Apple M5 Pro (18 threads), macOS, MLX 0.33

| n | p | reference | exact 1 thread | exact all threads | hist cpu | hist mlx |
|---|---|---|---|---|---|---|
| 10,000 | 10 | 0.30 | 0.13 | 0.05 | 0.01 | 0.02 |
| 10,000 | 100 | 2.64 | 0.84 | 0.09 | 0.02 | 0.03 |
| 100,000 | 10 | 3.53 | 2.02 | 0.47 | 0.05 | 0.06 |
| 100,000 | 100 | 33.62 | 19.77 | 4.60 | 0.10 | 0.16 |
| 1,000,000 | 10 | not run | 27.19 | 5.22 | 0.37 | 0.45 |
| 1,000,000 | 100 | not run | 236.22 | 43.28 | 0.77 | 0.86 |

- `exact` on one thread is 1.7 to 3 times faster than the reference and builds
  the identical model; on all threads it is 6 to 30 times faster. The exact
  mode has to reproduce scikit-learn's sorts, which bounds what it can gain.
- `hist` is two orders of magnitude faster than the reference at 100,000 rows
  (33.6 s against 0.10 s at 100 features).
- `hist` on the Apple GPU through MLX gives the same model as on the CPU and is
  slightly slower than the 18 CPU threads at every size measured.

## Intel i7-4790 (8 threads) with a GTX 1650 Super, Linux, CUDA 13.2

| n | p | exact 1 thread | exact all threads | hist cpu | hist cuda |
|---|---|---|---|---|---|
| 10,000 | 10 | 0.34 | 0.16 | 0.03 | 0.04 |
| 10,000 | 100 | 2.43 | 0.62 | 0.08 | 0.11 |
| 100,000 | 10 | 6.56 | 2.38 | 0.20 | 0.19 |
| 100,000 | 100 | 59.75 | 20.85 | 0.58 | 0.54 |
| 1,000,000 | 10 | not run | not run | 2.10 | 2.01 |
| 1,000,000 | 100 | not run | not run | 6.16 | 5.66 |

## Intel i9-9880H (16 threads) with a Radeon RX 5500M, Linux, ROCm 6.4

The load average of this (shared) laptop was 3.4 when the run started. The
larger `exact` runs were left out here to keep the run short.

| n | p | exact 1 thread | exact all threads | hist cpu | hist rocm |
|---|---|---|---|---|---|
| 10,000 | 10 | 0.34 | 0.45 | 0.03 | 0.08 |
| 10,000 | 100 | 3.16 | 0.40 | 0.07 | 0.15 |
| 100,000 | 10 | not run | not run | 0.17 | 0.23 |
| 100,000 | 100 | not run | not run | 0.40 | 0.67 |
| 1,000,000 | 10 | not run | not run | 1.94 | 2.35 |
| 1,000,000 | 100 | not run | not run | 7.64 | 11.29 |

## Reading the GPU columns

On a GPU only the histograms of the trees are built on the device. Scoring,
gradients, the line search and the row routing still run on the CPU, and the
fixed-point targets are sent to the device for every tree. On the first Linux
machine the phases of a 1,000,000 × 50 fit (20 iterations) were: trees 2.6 s on
the CPU against 2.1 s on the GPU, out of 6 s in total. So with these small GPUs the device does not buy much: the GTX 1650 Super is
up to 8 % faster than its machine's 8 CPU threads from 100,000 rows up, the
Radeon RX 5500M is 20 to 50 % slower than 16 CPU threads, and the Apple GPU is
10 to 60 % slower than 18 CPU threads. Moving the remaining phases onto the
device is what would make a GPU clearly faster; that has not been done.

What the GPU backends do guarantee is the result: the model built on CUDA, ROCm
or MLX is byte-identical to the CPU `hist` model (tested on each device).

## Distributed

`tools/lan_dask_test.py`, 400,000 × 30, 20 iterations, one Dask worker on each
of the two Linux machines above (CUDA and ROCm), scheduler and hub on the
first: 7.5 s, against 1.95 s for a single CPU process on the first machine. The
model was identical to the single-process one. At this size the cost is
dominated by shipping the data to the workers and by the hub round trips, so
distribution pays off only for data that does not fit one machine.

## SIMD and system libraries

Checked on the Apple M5 Pro (NEON, FP16, DotProd, SME and SME2 present; no SVE)
with the pinned wheels:

- **NEON** is the baseline of every arm64 binary involved. NumPy is built with
  NEON / ASIMD loops and dispatches ASIMDHP and ASIMDDP at run time. The core of
  ngboost-neo is compiled with `-O3` and auto-vectorised by the compiler (about
  3,200 NEON vector instructions in the extension); it has no hand-written
  intrinsics.
- **Accelerate** provides BLAS and LAPACK for NumPy and SciPy on macOS arm64,
  MLX links it, and the core calls the same Accelerate routines NumPy calls for
  the natural gradient (which is what makes the exact mode match).
- **AMX / SME**: Apple's matrix coprocessor is reachable only through
  Accelerate (and, on this chip, as SME). Nothing in NumPy, SciPy, scikit-learn
  or the core emits SME instructions. It does not matter for this workload: the
  only BLAS / LAPACK calls are solves of K × K systems with K of 1 to 5 per row.

Where SIMD is not used: the per-row `exp` / `log` of the distribution scores go
through scalar libm, because that is what reproduces NumPy's bits; `hist` mode
does not need those bits and could use vector maths (vForce, NEON, AVX2) there,
which has not been done. Histogram building is scatter-adds and the exact
mode's sorts are scalar by nature. On x86-64 the wheels of NumPy and SciPy and
the core target the baseline instruction set with run-time dispatch in NumPy;
AVX-512 machines are untested for bit parity because NumPy switches to its own
vector `exp` / `log` there.

## Reproducing

```sh
PYTHONPATH=python python bench/bench_matrix.py --devices cpu,mlx --reference --exact-max-n 1000000
PYTHONPATH=python python bench/bench_fit.py --n 1000000 --p 50 --methods hist --device cuda --breakdown
```
