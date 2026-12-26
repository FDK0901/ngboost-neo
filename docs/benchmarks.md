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
| 10,000 | 10 | 0.30 | 0.13 | 0.05 | 0.02 | 0.05 |
| 10,000 | 100 | 2.64 | 0.84 | 0.09 | 0.03 | 0.07 |
| 100,000 | 10 | 3.53 | 2.02 | 0.47 | 0.06 | 0.08 |
| 100,000 | 100 | 33.62 | 19.77 | 4.60 | 0.20 | 0.14 |
| 1,000,000 | 10 | not run | 27.19 | 5.22 | 0.62 | 0.30 |
| 1,000,000 | 100 | not run | 236.22 | 43.28 | 0.89 | 0.94 |

- `exact` on one thread is 1.7 to 3 times faster than the reference and builds
  the identical model; on all threads it is 6 to 30 times faster. The exact
  mode has to reproduce scikit-learn's sorts, which bounds what it can gain.
- `hist` is two orders of magnitude faster than the reference at 100,000 rows
  (33.6 s against 0.10 s at 100 features).
- `hist` on the Apple GPU through MLX pays off for many rows and few features
  (twice as fast as 18 CPU threads at 1,000,000 x 10) and not below 100,000
  rows.

## Intel i7-4790 (8 threads) with a GTX 1650 Super, Linux, CUDA 13.2

| n | p | exact 1 thread | exact all threads | hist cpu | hist cuda |
|---|---|---|---|---|---|
| 10,000 | 10 | 0.34 | 0.16 | 0.03 | 0.02 |
| 10,000 | 100 | 2.43 | 0.62 | 0.07 | 0.08 |
| 100,000 | 10 | 6.56 | 2.38 | 0.17 | 0.07 |
| 100,000 | 100 | 59.75 | 20.85 | 0.50 | 0.40 |
| 1,000,000 | 10 | not run | not run | 1.81 | 0.59 |
| 1,000,000 | 100 | not run | not run | 5.29 | 3.77 |

From 100,000 rows up the GPU is 1.2 to 3 times faster than the 8 CPU threads.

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

The table was measured before the device work was queued instead of awaited
step by step, when each of some fifty operations per tree cost milliseconds.
Since then, with a load average of 25 to 40 and CPU and GPU runs interleaved
(`bench/ab_loop.py`, 5 iterations, seconds in the boosting loop, best of four),
the GPU is ahead: 1.76 against 2.41 at 1,000,000 x 10, and 2.41 against 4.58 at
1,000,000 x 50.

## Reading the GPU columns

The whole iteration runs on the device: the parameters of every row, the
scores, the gradients (with the small per-row solve of the natural gradient),
the histograms, the line search and the update. The host picks the splits from
the histograms. Everything is queued, and the host waits only where it needs a
result: twice per tree level.

On MLX, kernels that need more registers than the GPU has spill to stack
memory, and on the test machine (Apple M5 Pro, macOS 27.3) that memory was
corrupted at random, a SIMD group at a time, mostly when other programs used the
GPU. The kernels are therefore written so as not to need it: small sizes are
unrolled, and Categorical and MultivariateNormal compute one value per thread
from the device's buffers with closed-form natural gradients. The current
kernels showed no such case (`tools/mlx_soak.py`), and every score and gradient
is still computed twice and compared; `report["gpu_repeats"]` counts
disagreements.

`bench/bench_device.py` on the first Linux machine and on the Mac,
1,000,000 rows x 20 features, 10 iterations, best of two runs, CPU with all 8
threads:

| configuration | i7-4790 | GTX 1650 S | speed-up | M5 Pro CPU | M5 Pro GPU | speed-up |
|---|---|---|---|---|---|---|
| Normal, LogScore | 2.12 | 0.93 | 2.3x | 0.73 | 0.37 | 1.9x |
| Normal, CRPScore | 2.43 | 1.09 | 2.2x | 0.98 | 0.49 | 2.0x |
| Normal, LogScore, minibatch 0.5 | 2.61 | 0.96 | 2.7x | 1.02 | 0.40 | 2.5x |
| Laplace, LogScore | 2.33 | 0.99 | 2.4x | 0.95 | 0.51 | 1.9x |
| T, LogScore | 11.44 | 7.49 | 1.5x | 4.33 | 3.99 | 1.1x |
| LogNormal, LogScore | 3.10 | 1.19 | 2.6x | 1.36 | 0.84 | 1.6x |
| Gamma, LogScore | 3.17 | 1.08 | 2.9x | 1.13 | 0.74 | 1.5x |
| Poisson, LogScore | 2.15 | 1.28 | 1.7x | 1.15 | 0.72 | 1.6x |
| Bernoulli | 2.10 | 0.86 | 2.5x | 1.06 | 0.48 | 2.2x |
| 5 classes | 3.99 | 1.49 | 2.7x | 2.32 | 1.20 | 1.9x |
| MultivariateNormal(2) | 4.27 | 1.55 | 2.8x | 2.47 | 1.09 | 2.3x |
| MultivariateNormal(5) | 17.78 | 4.73 | 3.8x | 12.03 | 3.69 | 3.3x |
| LogNormal survival, 30% censored | 3.41 | 1.28 | 2.6x | 2.22 | 1.21 | 1.8x |

The rows for 5 classes, MultivariateNormal and survival on the Mac come from a
later session in which the Mac's CPU and GPU were both slower (Normal: 1.26 and
0.56); compare within a row. The exact mode fits MultivariateNormal(2) on
20,000 x 10 in 0.36 s against 2.33 s for the reference (10 iterations, Mac).

Fit time includes the starting fit of the distribution, which runs in SciPy on
the CPU in every case; for T that is a numerical optimisation over all rows and
takes most of the time in both columns.

What the result is: the model built on a GPU has the CPU model's trees
and step sizes in the tests, and parameters equal to it within 1e-7 relative
(the device's `exp`, `log`, `erfc` and `lgamma` differ from the CPU's in the
last bit; two of the reference's formulas, the Fisher information of T's
degrees of freedom and BetaBernoulli's metric, are badly conditioned and agree
to 1e-4). A fit on a given device is reproducible bit for bit.

## Distributed

`bench/scale_worker.py`, Normal / LogScore, 20 iterations, seconds in the
boosting loop.

### Four equal GPUs

One cloud machine with four Tesla T4 (16 GB each) and 16 CPU threads (Xeon at
2.3 GHz), CUDA 12.9, 2026-12-27. One worker per GPU.

`bench/multi_gpu.sh`, Python workers, trees of depth 3, 8,000,000 x 50:

| GPUs | 1 | 2 | 4 |
|---|---|---|---|
| seconds in the boosting loop | 9.07 | 4.80 | 2.73 |

The command-line program of libngboost, trees of depth 6, 30 iterations, seconds
in the fit (each worker with 4 CPU threads):

| | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| the same 8,000,000 x 50 rows | 29.6 | 17.7 | 13.2 |
| 4,000,000 x 50 rows on every GPU | 16.5 | 17.7 | 20.1 |

- Four GPUs with 500,000 rows each build the model one GPU builds from the
  2,000,000 rows: the predicted parameters are equal to the last bit.
- With deeper trees more of an iteration is spent on the host, finding splits
  in the histograms of 63 nodes on 4 threads, and that part does not shrink.
- One T4 against the machine's 16 CPU threads, 10,000,000 x 100, 20 iterations:
  37.3 s against 119.0 s.
- `tests/hist --device cuda` passes on these GPUs (117 tests).

### Two unequal GPUs

What the collective layer costs: two workers sharing one GTX 1650 Super on
4,000,000 x 10 take 2.54 s, one worker 2.37 s (7 % more for the same work).

Two different GPUs over 1 Gbit Ethernet: the GTX 1650 Super, and the RX 5500M of
the laptop, which was busy with other jobs (load average 15 to 30) and about ten
times slower:

| rows x features | GTX alone | RX alone | both, equal shares | both, 92 % on the GTX |
|---|---|---|---|---|
| 4,000,000 x 20 | 3.3 | 34.2 | 16.3 to 24.3 | not measured |
| 8,000,000 x 10 | 4.6 | 45.6 | 35.0 to 40.1 | 12.0 to 12.3 |

A group runs at the pace of its slowest worker. Adding this second GPU helps
the slow one and holds back the fast one; distribute over devices of similar
speed, or for data that does not fit one of them.

### Four cloud machines

`bench/cloud_cluster.sh` (2026-12-27): four spot VMs of 8 threads each (Xeon at
2.8 GHz, `n2-standard-8`), one worker of the command-line program on each, the
tracker on the first. Normal / LogScore, 50 features, trees of depth 6, 30
iterations, seconds in the fit.

| | 1 machine | 2 machines | 4 machines |
|---|---|---|---|
| the same 4,000,000 rows, shared out | 46.6 | 24.6 | 17.4 |
| 2,000,000 rows on every machine | 21.5 | 25.5 | 27.5 |

- Four workers with 250,000 rows each build the model that one process builds
  from the 1,000,000 rows: the predicted parameters are the same bytes.
- A worker killed in the middle of a fit: the others ended with an error within
  six seconds, and so did the tracker.
- What does not shrink with more machines is the work per tree that does not
  depend on the rows (finding splits in the histograms, and the exchanges
  between the workers), which is why 1,000,000 rows gain little: 9.3 s on one
  machine, 6.3 s on four.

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
on AVX-512 machines NumPy switches to its own vector `exp` / `log` (and Intel's
SVML for `log1p` and `power`), and the kernels then call those same loops, one
element at a time, to keep the reference's bits (see docs/parity.md).

## Reproducing

```sh
PYTHONPATH=python python bench/bench_matrix.py --devices cpu,mlx --reference --exact-max-n 1000000
PYTHONPATH=python python bench/bench_fit.py --n 1000000 --p 50 --methods hist --device cuda --breakdown
PYTHONPATH=python python bench/bench_device.py --device cuda --n 1000000 --p 20
bench/cloud_cluster.sh 4 n2-standard-8      # needs the gcloud CLI; creates and deletes four spot VMs
```
