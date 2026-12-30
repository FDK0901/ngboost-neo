# ngboost-neo

NGBoost — natural gradient boosting for probabilistic prediction
([Duan et al., 2019](https://arxiv.org/abs/1910.03225)) — with a C++ core. It keeps the
classes and behaviour of the [Python reference](https://github.com/stanfordmlgroup/ngboost)
and adds multi-core, GPU and distributed training with an XGBoost-style
`device` parameter.

```python
from ngboost_neo import NGBRegressor

model = NGBRegressor().fit(X, y)            # same model as the reference, bit for bit
dist = model.pred_dist(X_test)              # dist.loc, dist.scale, dist.logpdf(...)

fast = NGBRegressor(tree_method="hist").fit(X, y)                 # histogram trees, all cores
gpu = NGBRegressor(device="cuda").fit(X, y)                       # or "rocm", "mlx", "gpu"
```

## Two tree methods

| `tree_method` | Where | What it guarantees |
|---|---|---|
| `"exact"` (what `"auto"` means on `device="cpu"`) | CPU | The same model as the Python reference with the same `random_state`: identical trees, step sizes, losses and predictions, byte for byte, on the same machine and library versions. |
| `"hist"` (what `"auto"` means on any other device) | CPU, CUDA, ROCm, MLX, distributed | Statistically equivalent to the reference (held-out scores within one standard error over 10 seeds on the test datasets), and much faster. The model does not depend on the thread count or the number of workers. On a GPU the scores are computed by the GPU's own `exp` / `log`, so the model has the CPU model's trees and parameters equal to rounding. |

`device` is `"cpu"` (default), `"cuda"`, `"cuda:N"`, `"rocm"`, `"rocm:N"`, `"mlx"`,
or `"gpu"` for whichever GPU backend the build has. A device the build or the
machine does not have falls back to the CPU with a warning.

## What "bit for bit" covers

Verified by `tests/parity` (over 1500 tests) against the reference at commit `ad1293c` of its
master branch (release 0.7.1 and the six commits after it, which are not released yet),
with NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.10.0, on macOS arm64 and, in
containers on the Apple machine, on Linux aarch64 and on Linux x86-64 with AVX2
(emulated). Against the release 0.7.1 itself it was also verified on x86-64 hardware
(two AVX2 machines, and AVX-512 on a Sapphire Rapids cloud machine); the six commits
since change no formula of a score or gradient, only starting fits, `partial_fit` and
input checks. What is covered:

- every built-in distribution, for `LogScore` and,
  where the reference has it, `CRPScore`: Normal, NormalFixedVar,
  NormalFixedMean, LogNormal, Exponential (both with censoring), Laplace, T,
  TFixedDf, TFixedDfFixedVar, Cauchy, CauchyFixedVar, HalfNormal, Gamma,
  Weibull, Poisson, Bernoulli / k_categorical, MultivariateNormal, Beta,
  BetaBernoulli, BetaBinomial, BetaBinomialEstN, LogitNormal, NegativeBinomial;
- regression, classification and survival; `minibatch_frac`, `col_sample`,
  sample weights, validation sets, early stopping, the automatic validation
  split, `partial_fit`, missing values, sparse features, float32 targets, every option of
  `DecisionTreeRegressor` including categorical features, any `n_jobs`.

BetaBinomial, BetaBinomialEstN, LogitNormal and NegativeBinomial estimate their
metric by Monte Carlo from NumPy's *global* random state. The port makes the
same draws in the same order and leaves the state where the reference leaves
it, so call `np.random.seed` for a reproducible fit, as there. `tree_method="hist"`
does not sample: it takes the mean that the samples estimate exactly, on the
CPU and on a GPU, so such fits need no seed (but for counts beyond 1e9, see
`docs/parity.md`).

See [docs/parity.md](docs/parity.md) for how this is achieved and what it
depends on.

## What runs where

- The boosting loop, the tree builders and the scores and starting fits of the
  distributions listed above run in C++ (MultivariateNormal up to 64 dimensions in the exact
  mode and 16 in `hist` mode; its Python class serves more).
- Anything user-supplied — another scikit-learn regressor as `Base`, a custom
  or SymPy-built distribution, a custom score, a loss monitor — is called back
  from the same loop with the reference's semantics.
- On a GPU a fit stays on the GPU: the parameters of every row, the scores, the
  gradients (with the per-row solve or closed form of the natural gradient), the histograms,
  the line search and the update. The host picks the splits from the histograms
  and adds up per-chunk sums. This holds for every distribution listed above
  (up to 100 classes, and MultivariateNormal up to 16 dimensions),
  for both scores, for censored survival data, with row and column subsampling,
  and for distributed workers. The formulas are one source file
  (`src/dist/rows.h`) compiled for the CPU and the GPU and translated to Metal.
  `model._state().report["on_device"]` says whether a fit ran this way.
- With MLX three of them (BetaBinomial, BetaBinomialEstN, NegativeBinomial) are
  scored by the CPU, since their metric is a sum over hundreds of counts; the
  trees are grown on the GPU.
- Metal has no float64, so on MLX numbers are pairs of float32 (48 bits). Steps
  whose values leave float32's range are computed by the CPU. Every score and
  gradient is computed twice and compared (docs/benchmarks.md says why).
- User-supplied distributions and monitors are scored on the CPU on every
  device.

`model.base_models` holds real `sklearn.tree.DecisionTreeRegressor` objects
(created on first access), so SHAP's `TreeExplainer`, pickling, `skops` and
`feature_importances_` work as with the reference. `import ngboost` can be made
to resolve to this package with the optional `ngboost-neo-compat` package
(`python/ngboost_compat`). With it the classes also say `ngboost.api.NGBRegressor`
and so on in saved models, as the reference's do: a pickle or a skops file
written here loads with the reference, and the reference's load here. The
reference's unmodified tests pass through it. A file written with the alias
names `ngboost...`, so whatever reads it (a Dask worker, another machine) needs
the alias or the reference installed; without the alias the classes, and the
files, say `ngboost_neo...`.

## C, C++ and Rust

The core is also a library that needs no Python, **libngboost**, with a C
interface, a C++ header and a Rust crate: training, prediction, distribution
functions, custom distributions and base learners, CPU and GPU, and distributed
training over a tracker that any launcher can start (a command-line program,
`ngboost`, comes with it). A model trained in Python can be exported to it.

```sh
cmake -S . -B build-lib -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_LIB=ON && cmake --build build-lib
cd rust && cargo run --release --example quickstart
```

See [docs/libngboost.md](docs/libngboost.md).

## Distributed training

```python
from dask.distributed import Client
from ngboost_neo.dask import DaskNGBRegressor

client = Client(...)                                   # for example one worker per GPU
model = DaskNGBRegressor(device="gpu").fit(dX, dy)     # dask arrays or dataframes
```

One worker process per device, joined by XGBoost's collective layer (workers
exchange histograms and losses with each other directly). GPU workers keep their
share of the fit on their device. With `minibatch_frac=1.0` and up to 2**20
rows the distributed model equals the single-process `hist` model (exactly
with CPU scoring, to rounding with GPU scoring). `model.fit_report_` is the
first worker's account of the fit. See [docs/distributed.md](docs/distributed.md).

## Building

Requirements: a C++17 compiler, CMake ≥ 3.24, Python ≥ 3.12.

```sh
pip install .                                          # CPU
pip install . -C cmake.define.NGB_USE_CUDA=ON          # NVIDIA: needs the CUDA toolkit (nvcc)
pip install . -C cmake.define.NGB_USE_HIP=ON           # AMD: needs ROCm (hipcc)
# Apple silicon: MLX's C++ library comes inside the mlx Python package
pip install mlx
pip install . -C cmake.define.NGB_USE_MLX=ON \
    -C cmake.define.MLX_ROOT=$(python -c "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))")
```

A GPU build needs its runtime at import time: the CUDA or ROCm libraries on the
library path, or `mlx` installed in the same environment.

For development, `tools/refenv` is a locked environment (`uv sync`) that holds
the Python reference and the exact library versions the parity tests compare
against:

```sh
cd tools/refenv && uv sync && cd ../..
PATH=$PWD/tools/refenv/.venv/bin:$PATH cmake -S . -B build -G Ninja && cmake --build build
PYTHONPATH=python tools/refenv/.venv/bin/python -m pytest tests/parity        # bit-for-bit
cmake -S . -B build-lib -G Ninja -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_TESTS=ON && cmake --build build-lib && ctest --test-dir build-lib   # libngboost; tests/parity compares it with the reference once built
PYTHONPATH=python tools/refenv/.venv/bin/python -m pytest tests/hist          # hist, distributed, Dask
PYTHONPATH=python tools/refenv/.venv/bin/python -m pytest tests/hist --device mlx   # or cuda, rocm
(cd tests/python && PYTHONPATH=../../python ../../tools/refenv/.venv/bin/python -m pytest . -o addopts="")
```

`tests/python` is the reference's test suite at that commit with the import name
changed (`tools/port_reference_tests.py` derives it from a clone of the
reference). It gives what the reference gives for its own tests: 416 passed, 62
skipped (they need `--slow`), 8 expected failures. `tools/run_suites.sh` runs all
of the above in parts at the same time.

## Limits to know about

- `tree_method="exact"` exists on the CPU only, and its bit-for-bit promise is
  tied to the NumPy / SciPy / scikit-learn versions above; other NumPy and
  SciPy versions are expected to work but are not verified. scikit-learn has to
  be 1.10: trees are exchanged in its private memory layout. Windows has not been built or tested (no such
  machine was available).
- `tree_method="hist"` grows trees of at most 12 levels (`max_depth` between 1 and
  12, or `max_leaf_nodes`) and uses at most 255 bins per feature. It takes the
  tree options `splitter`, `max_features`, `max_leaf_nodes`, `ccp_alpha` and
  `monotonic_cst`, on every device and distributed, and bins sparse features
  column by column without a dense copy. `criterion` other than squared error
  and `categorical_features` belong to the exact mode; with `"hist"` such trees
  are fitted by scikit-learn, on the CPU.
- Distributed fits run natively only: built-in distributions with a native
  score, tree base learners, no Python callbacks. The targets (and the sample
  weights, if there are any) are brought to the client once to fit the starting
  parameters.
- `device="mlx"` supports up to 2**32 feature values (rows × columns).
- Known, and left as it is on purpose: the line search can stall. Seen with
  NegativeBinomial: rows whose size parameter is barely identified get natural
  gradients in the thousands and dominate the tree leaves they fall in. After
  some iterations (about 60 on the test problem) no step along the trees lowers
  the loss, the step scale (`scalings`) falls to about 4e-6 and the model stops
  improving. No error is raised and the model is valid. The line search is the
  reference's, kept line for line for parity, in both tree methods; upstream
  ngboost has the same one up to the commit this port follows (`ad1293c`, 2026-12-29). It was found here and not
  fixed, and it will not be fixed until upstream fixes it. Until then use early
  stopping or fewer iterations. See [docs/parity.md](docs/parity.md), "Known gaps",
  and [docs/line-search-stall.md](docs/line-search-stall.md) for what was measured:
  it is not special to one distribution, and stopping such fits changes the
  rankings of long fits.

Licence: Apache-2.0. See [NOTICE](NOTICE) for the works this builds on.
