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
| 10,000 | 10 | 0.34 | 0.16 | 0.03 | 0.02 |
| 10,000 | 100 | 2.43 | 0.62 | 0.08 | 0.09 |
| 100,000 | 10 | 6.56 | 2.38 | 0.19 | 0.07 |
| 100,000 | 100 | 59.75 | 20.85 | 0.58 | 0.43 |
| 1,000,000 | 10 | not run | not run | 2.09 | 0.60 |
| 1,000,000 | 100 | not run | not run | 6.56 | 3.92 |

From 100,000 rows up the GPU is 1.3 to 3.5 times faster than the 8 CPU threads.

## Intel i9-9880H (16 threads) with a Radeon RX 5500M, Linux, ROCm 6.4

The laptop is shared and was running other jobs (load average 5 to 12 during
the runs), so these numbers are noisy.

| n | p | exact 1 thread | exact all threads | hist cpu | hist rocm |
|---|---|---|---|---|---|
| 10,000 | 10 | 0.34 | 0.45 | 0.03 | 0.09 |
| 10,000 | 100 | 3.16 | 0.40 | 0.07 | 0.15 |
| 100,000 | 10 | not run | not run | 0.16 | 0.21 |
| 100,000 | 100 | not run | not run | 0.43 | 0.76 |
| 1,000,000 | 10 | not run | not run | 2.09 | 3.10 |
| 1,000,000 | 100 | not run | not run | 8.43 | 13.85 |

On this GPU the device run is 1.3 to 1.8 times slower than the 16 CPU threads.
Each device operation (a kernel launch or a small transfer) costs a few
milliseconds here, and a tree needs some fifty of them; the kernels themselves
are the ones that run fast on the NVIDIA card.

## Reading the GPU columns

What runs on the device depends on the configuration:

- **Normal with LogScore** (the default regressor), all rows in every
  iteration, one process, on CUDA or ROCm: the parameters of every row, their
  gradients, the line search, the update and the histograms all stay on the
  device; the host only chooses the splits. On the first Linux machine a
  1,000,000 x 50 fit of 20 iterations took 3.2 s on the GPU against 6.3 s on
  the CPU (trees 1.4 s against 2.7 s, line search 0.12 s against 1.45 s,
  gradients 0.02 s against 0.45 s).
- **Everything else** (other distributions or scores, `minibatch_frac` below 1,
  distributed fits, and MLX, which has no 64-bit floats on the device): only
  the histograms are built on the device, and scores, gradients and the line
  search run on the CPU. Then the GPU is close to the CPU in speed: the Apple
  GPU is 10 to 60 % slower than 18 CPU threads in the table above.

What the result is: with scores on the host, the model built on CUDA, ROCm or
MLX is byte-identical to the CPU `hist` model. With scores on the device it
has the same trees and step sizes in the tests and parameters equal to within
1e-9 (the device's `exp` and `log` differ from the host's in the last bit); a
fit on a given device is reproducible byte for byte.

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
