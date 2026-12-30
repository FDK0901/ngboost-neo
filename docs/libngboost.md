# libngboost

The core of ngboost-neo as a library without Python: every built-in
distribution and score, the exact and the histogram trees, CPU and GPU, custom
distributions, scores and base learners. The interface is C
([include/ngboost.h](../include/ngboost.h), which documents every function and
option); [include/ngboost.hpp](../include/ngboost.hpp) wraps it for C++17 and
[rust/](../rust) for Rust.

## Building

```sh
cmake -S . -B build-lib -DNGB_BUILD_PYTHON=OFF -DNGB_BUILD_LIB=ON      # NGB_USE_CUDA / NGB_USE_HIP / NGB_USE_MLX as for Python
cmake --build build-lib
cmake --install build-lib --prefix /where/to
```

This gives a shared library that exports only `ngb_*` and depends on the C++
runtime (and Accelerate on macOS, the GPU runtime in a GPU build), and a static
one, `ngboost_static` (CPU). `-DNGB_BUILD_TESTS=ON` adds `examples/quickstart.c` and
`tests/capi`, run by `ctest`. Building with MLX needs a Python with the `mlx`
package, which carries MLX's C++ library; running does not need Python.

## C++

```cmake
find_package(ngboost REQUIRED)
target_link_libraries(app PRIVATE ngboost::ngboost)
```

```cpp
#include <ngboost.hpp>

ngboost::Dataset train(x, n_features);          // std::vector<double>, row by row
train.target(y);
auto model = ngboost::Model::train({{"distribution", "Normal"}, {"n_estimators", 200}}, train);

std::vector<double> params = model.predict_params(test);
std::vector<double> mean = model.predict(test);
std::vector<double> upper = model.distribution().quantile(params, 0.95);
model.save("model.ngb");
```

A custom distribution derives from `ngboost::Distribution` and a base learner from
`ngboost::Learner` (`tests/capi/test_hpp.cc` has both). An exception thrown inside them
arrives at the caller of `train`.

## Rust

```toml
[dependencies]
ngboost = { git = "…/ngboost-neo" }        # or path = "…/ngboost-neo/rust"
```

```rust
use ngboost::{Dataset, Model, Options};

let train = Dataset::dense(&x, n_features)?.with_target(&y)?;
let model = Model::train(&Options::new().set("distribution", "Normal")?.set("n_estimators", 200)?, &train)?;
let upper = model.distribution()?.quantile(&model.predict_params(&test)?, 0.95)?;
```

The crate has no Rust dependencies. Its build script runs CMake on the sources
around it and links them statically; the features `cuda`, `rocm` and `mlx` link the
shared library instead. `NGBOOST_LIB_DIR` names a library that is already built.
Custom code implements the traits `Distribution` and `Learner`; errors and panics
come back to the caller. `cargo run --release --example quickstart` in `rust/`.

## The command-line program

`cmake --build` also makes `ngboost`, a program over the same library:

```sh
ngboost train data.csv --target price --model model.ngb distribution=LogNormal n_estimators=300
ngboost predict new.csv --model model.ngb --what params > params.csv
```

It reads CSV files (a first line of names is recognised; empty fields are missing
values) and `.npy` arrays; `ngboost help` lists the rest.

## Distributed training

Several processes, on one machine or on many, each with a share of the rows and
its own GPU if it has one, build one model. One tracker introduces the workers
to each other; after that the data moves between the workers.

```sh
ngboost tracker --workers 4                      # prints port=N and waits
# then four times, anywhere that reaches the tracker, R = 0, 1, 2, 3:
ngboost train part-R.csv --model model.ngb n_workers=4 worker_rank=R tracker_host=10.0.0.5 tracker_port=N device=cuda:0
```

Every worker ends with the same model, so any of them can save it. The same from
a program: start the tracker (`ngb_tracker_start`, `ngboost::Tracker`, the Rust
`Tracker`) and let each worker call the ordinary training function with the four
options `n_workers`, `worker_rank`, `tracker_host` and `tracker_port`. Anything
that can start processes can run this: `mpirun`, a Kubernetes job, Slurm, ssh.

- Trees are histogram trees. With `minibatch_frac=1` the model is the one a single
  process builds with `tree_method=hist` from the same rows, bit for bit when the
  workers score on the CPU (`tests/capi`, `tests/parity/test_libngboost.py`).
  That includes the four distributions whose metric the exact mode samples:
  histogram mode computes it without random numbers.
- The options of worker 0 are used by all workers, except `n_threads`, `device`
  and `verbose`, which are each worker's own. Each worker draws its own row
  subsamples and its own validation split; columns are drawn once for all.
- Validation data, weights, censoring, progress callbacks (a callback that asks
  to stop stops all workers at the same iteration) and custom distributions work
  as in one process, if every worker is given the same kind of thing. Custom base
  learners do not.
- The starting fit is made by worker 0 from all targets, and from the weights of all
  rows if any worker has weights; they pass through the workers once. Set
  `init_params` to skip it.
- A worker that fails ends the session: the other workers and the tracker return
  an error instead of waiting. Workers that never show up make the tracker give
  up after its timeout (ten minutes unless set).

## Models from Python

```python
from ngboost_neo.export import export_model
export_model(model, "model.ngb")
```

writes a fitted Python model for the library: the predicted parameters are the same bits,
and the library can train it further. The file format is the library's own, checked
when it is read: damaged files give an error.

## Distributions and their parameters

`predict_params` returns the numbers the model boosts, in this order:

| Distribution | Parameters | Scores |
|---|---|---|
| Normal | mean, log sd | Log, CRPS |
| NormalFixedVar / NormalFixedMean | mean (sd 1) / log sd (mean 0) | Log, CRPS |
| LogNormal (censoring) | mean and log sd of log y | Log, CRPS |
| Exponential (censoring) | log mean | Log, CRPS |
| Laplace | location, log scale | Log, CRPS |
| HalfNormal | log scale | Log |
| Gamma | log shape, log rate | Log |
| Weibull | log shape, log scale | Log |
| Poisson | log mean | Log |
| T | location, log scale, log df (at most `max_df`) | Log |
| TFixedDf, Cauchy (df 1) | location, log scale | Log |
| TFixedDfFixedVar, CauchyFixedVar | location (scale 1) | Log |
| Bernoulli, Categorical | logits of classes 1, 2, … against class 0 | Log |
| Beta, BetaBernoulli | log alpha, log beta | Log |
| BetaBinomial (`size` trials) / BetaBinomialEstN | log alpha, log beta / and log trials | Log |
| NegativeBinomial | log mean, log dispersion | Log |
| LogitNormal | mean and log sd of logit y | Log |
| MultivariateNormal (`size` dimensions) | means, then the lower triangle of L row by row with a log diagonal; the precision matrix is L Lᵀ | Log |

Mean, sampling, distribution function and quantiles come with each (no distribution
function and quantiles for classification and MultivariateNormal).

## Against the Python reference

`tests/parity/test_libngboost.py` calls the shared library and compares it with
the reference: for every distribution, whole fits in the exact mode have the
same losses and parameters, bit for bit, given the same `random_state` (and
`sampling_seed` = the seed of NumPy's global state for the sampled metrics).
In histogram mode BetaBinomial, BetaBinomialEstN, LogitNormal and
NegativeBinomial take the metric those samples estimate exactly, on the CPU and
on a GPU, so `sampling_seed` has no effect there (docs/parity.md).
What to know:

- Beta, Poisson, NegativeBinomial and MultivariateNormal find their starting point by
  another search than SciPy's. It is the same optimum, to about 1e-8 (for
  NegativeBinomial: to the same likelihood), not the same bits. Pass the
  reference's as the option `init_params` to get its model exactly.
- On Linux the natural gradient of the reference comes from the OpenBLAS inside
  NumPy. The library uses its own solver unless `ngb_use_blas` names that file.
  The two agree to rounding.
- On x86-64 with AVX-512 NumPy has its own `exp`, `log`, `log1p` and `power`; the library
  uses the C library's, which differ in the last bit now and then.
  Measured on a Sapphire Rapids machine and under an emulator: 15 of the 24
  distributions ended with parameters that differ from the reference's in the last
  bits, and three with a visibly different (equally good) model, because a last-bit
  difference can decide between two equally good splits. The Python package is not
  affected: it calls NumPy's own loops there.
- On Linux aarch64 build with GCC 14 or later, or Clang: older GCC cannot compile
  SciPy's special functions the way SciPy's wheels are compiled.
- With weights, the starting fit is the reference's weighted one (its bits for every
  distribution but the four above; Poisson's weighted start is exact). Without
  weights it is the unweighted one, which is not the same thing as equal weights. A
  custom distribution's `fit` gets the rows of positive weight. Laplace with weights
  and equal targets: see docs/parity.md.
- A model that is continued (`ngb_model_continue`, `train_more`) keeps its starting
  parameters, as the reference's `partial_fit` does since its commit 6611bff.
- float32 targets are converted to double before anything is computed. NumPy keeps
  some steps in float32 (the logarithm of the targets in Gamma's gradient, the square
  in HalfNormal's), so with float32 targets these two differ from the reference in
  the last digits; the Python package hands such targets to the Python classes.
- `max_iter` in the prediction functions has the reference's meaning: 0 gives the
  starting distribution, a negative number (the default in C++ and `None` in
  Rust) all iterations.
- The Python package's distributed front end is Dask (docs/distributed.md); both use the same
  workers underneath.
