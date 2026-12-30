# How the exact mode reproduces the reference bit for bit

The Python reference is NumPy, SciPy and scikit-learn code. Its results depend
on the order of every floating-point operation and of every random draw, and on
the numerical libraries underneath. `tree_method="exact"` matches each of them.

| Ingredient | What the reference uses | How ngboost-neo matches it |
|---|---|---|
| Normal, gamma, beta, binomial, Poisson and negative binomial samples (sampled metrics) | NumPy's legacy generators on the global `RandomState` | `src/rng/legacy.*`, a port compiled with the contraction setting of the NumPy wheel. The state is fetched before each gradient and put back after it. |
| Starting fit | `Dist.fit`: SciPy's fits, some of them with Nelder-Mead, Brent's method or bisection | `src/dist/start.cc`, the same steps. Used for T, TFixedDf, TFixedDfFixedVar, Weibull and LogitNormal, where it saves time (a Student t fit of 200,000 rows takes 16 ms instead of 330 on the M5); the classes do the others. Where SciPy uses MINPACK, L-BFGS-B or LAPACK (Beta, Poisson, NegativeBinomial, MultivariateNormal) the native fit finds the same optimum but not the same bits, so only libngboost uses it. |
| Row / column subsamples, tree seeds | NumPy's legacy `RandomState` | `src/rng/mt19937.*`: MT19937, masked rejection for bounded integers, the legacy shuffle. The estimator's `RandomState` is handed to the core and written back, so `partial_fit` continues the same stream. |
| Trees | `sklearn.tree.DecisionTreeRegressor` | `src/tree/exact/`: a port of scikit-learn 1.10.0's builder, splitter, partitioner, criterion and its (unstable) introsort, with the same xorshift feature order. Features are visited in scikit-learn's random order and the first of two equal splits wins, as there. |
| Fused multiply-adds | Whatever the wheel's compiler emitted | Our code is compiled with `-ffp-contract=off`; `ngb::madd` fuses at exactly the places the macOS arm64 scikit-learn wheel does (found by disassembly) and nowhere on Linux, whose scikit-learn wheels (x86-64 and aarch64) do not fuse. SciPy's special functions are a separate case: its arm64 builds fuse on both systems, so the vendored copy is compiled to match. |
| Sums and means | NumPy's pairwise summation | `src/numerics/reduce.h`, a port. |
| `exp`, `log`, `log1p`, `power` | Whatever NumPy uses on the machine: the C library on arm64 and on x86-64 without AVX-512; its own vector code for `exp` and `log` and Intel's SVML for `log1p` and `power` on x86-64 with AVX-512, whose results differ from the C library's in the last bit for a few percent of the inputs | `src/numerics/npmath.h`. At import the kernels' functions are compared with NumPy's on a probe set (special values included) and set to the first that reproduces it: the C library; the C library with NumPy's NaN (glibc's `log` of a negative number has the sign bit set on x86-64, NumPy's has not); or NumPy's own inner loop, obtained through `ufunc._get_strided_loop` and called per element. `_native.ensure_numpy_backends()` reports the choice. |
| Special functions | SciPy's `xsf` | `third_party/xsf`, the same source, compiled with the contraction setting of the SciPy wheel. |
| `scipy.stats` densities | Python code in SciPy | `src/dist/rows.h`: the same formulas in the same order, including what SciPy returns outside a distribution's support. |
| Natural gradient | `np.linalg.solve`, falling back to `np.linalg.pinv` | The same LAPACK NumPy calls: Accelerate on macOS; on Linux the OpenBLAS inside the NumPy wheel, located and bound at import. A different LAPACK build differs in the last bit even for a 1×1 system. |

## Making it fast without changing the result

scikit-learn sorts every feature again at every node. Three observations let the
exact builder avoid most of that work and use all cores while producing the same
bytes:

1. The order in which features are drawn at a node depends only on which
   features are constant there, so it can be replayed up front.
2. A feature whose values are all different has one possible sorted order, so
   it can be scanned from an order computed once per data set, in parallel with
   the others.
3. A feature with repeated or missing values depends on the order left by the
   feature drawn before it. Those are sorted with scikit-learn's own algorithm,
   in chains that start from a known order; chains are independent and run in
   parallel, and the sort recurses on both sides of a partition at once.

`tests/parity/test_tree.py` checks every combination (with and without the
presorted orders, 1 and 8 threads) against scikit-learn.

## What the promise depends on

- The same versions of NumPy, SciPy and scikit-learn in both runs, and the same
  machine: the reference itself is not reproducible across CPU architectures.
- A base learner the native tree covers: `DecisionTreeRegressor` with any options, on
  dense or sparse features. With `categorical_features` the core does what
  scikit-learn's `OrdinalEncoder` does on the rows of each batch, and the trees in
  `base_models` carry a real, fitted encoder with the same categories; the cases
  scikit-learn refuses (column subsampling, more than 256 categories for the best
  splitter, sparse features) and categories that are not float32 numbers go to
  scikit-learn. Anything else is fitted
  by scikit-learn itself through the callback path, which is exact by
  construction. (The options beyond depth, leaf sizes and minimum decrease, and sparse
  features, go through `src/tree/exact/general_builder.cc`, a step-by-step port
  that uses one thread per tree.)
- An unmodified built-in distribution. A subclass, a patched method or a custom
  score sends the fit down the callback path (still exact, slower).

`estimator._state().report` says what a fit ran natively.

## Distributions built by the SymPy factory

Beta, BetaBernoulli, BetaBinomial, BetaBinomialEstN, NegativeBinomial and
LogitNormal are defined in the reference by symbolic expressions that
SymPy turns into NumPy code, so the order of operations is SymPy's choice. Their
native kernels (in `src/dist/rows.h` and `src/dist/monte_carlo.cc`) are transcriptions of the
code SymPy 1.14.0 generates. When the package is imported, each kernel is compared with
its Python class on 512 probe points; the kernel is used only if score, gradient
and metric agree bit for bit, and otherwise the Python class keeps doing the
work. For the four with a sampled metric the state the generator is left in is compared
as well, and the user's own state is restored. A different SymPy version can
therefore make these slower, never different. With float32 targets these classes
call NumPy's float32 `log`, so in the exact mode the Python class does the work.

MultivariateNormal's reference code multiplies and inverts stacks of matrices
with `np.matmul` and `np.linalg.inv`. Its exact kernel (`src/dist/mvn_exact.cc`)
makes the BLAS and LAPACK calls NumPy makes for them, in the same library and
with the same arguments. It is compared with the Python class in the same way
before its first use.

## One source for the CPU and the GPU

Every (distribution, score) pair is written once, as the score, gradient and
metric of one row (`src/dist/rows.h`), over a small set of functions supplied
by the caller. The CPU supplies NumPy's `exp` / `log` and SciPy's special
functions (`src/dist/scipy_compat.h`), which gives the reference's bits. A GPU
supplies the device's functions (`src/backend/gpu/dev_math.h`), which agree to
rounding. For Metal, `tools/gen_metal.py` translates the same file to pairs of
float32. So the exact mode and the GPU cannot drift apart in their formulas;
`tests/hist/test_on_device.py` compares the two for every pair.

## The four sampled metrics, without samples

BetaBinomial, BetaBinomialEstN, LogitNormal and NegativeBinomial have no closed
form for their metric in the reference, which averages the outer products of
100 sampled gradients. The exact mode does the same, draw for draw. Histogram
mode takes the mean those samples estimate (`src/dist/rows.h`):

- LogitNormal: on the logit scale the target is normal, so the metric is the
  normal distribution's, `diag(1 / sigma^2, 2)`. A histogram fit of LogitNormal
  to `y` is the histogram fit of Normal to `logit(y)` (tested).
- The others: the sum over the counts, weighted with the distribution the class
  samples from. Single counts are summed near the ends of their range, wider
  blocks (by a two-point Gauss rule) where the summand is smooth, so a few
  hundred terms serve from a Poisson-like negative binomial to one whose tail
  runs over millions of counts. The weights are exponentials of differences of
  `lgamma`, taken from Stirling's series for large arguments so that a size of
  1e60 loses no digits.
- Checked against the sum over every count (2e-5 of the scale of the entries),
  against the closed form two of the negative binomial's three entries have
  (2e-6, for means from 1e-3 to 3e8 and sizes from 1e-3 to 1e60), and against
  20,000 samples of the Python class (within their standard error):
  `tests/parity/test_monte_carlo.py`.
- Where more than 1e9 counts would have to be covered (a mean, or a mean times
  the overdispersion, beyond about 1e7 to 1e9), the metric is not summed and
  the step is sampled as in the exact mode; a GPU hands such a step to the CPU.

So a histogram fit of these distributions draws no random numbers and is the
same on any number of threads; a GPU computes the same metric. On one CPU core
a row costs from under a microsecond (LogitNormal, a few trials) to 10 to 60
microseconds (a negative binomial, thousands of trials).

This is a change of behaviour on the CPU too, not only on a GPU: a histogram
fit of these four no longer follows the reference's sampled metric. What that
does, measured on `tests/parity/test_monte_carlo.py`'s problems (2,000 training
rows, learning rate 0.05, held-out mean log-likelihood, higher is better; the
sampled column is the exact mode over several seeds, mean and deviation):

| | 40 iterations: exact metric | sampled | 300 iterations: exact metric | sampled |
|---|---|---|---|---|
| LogitNormal | 1.112 | 1.053 ± 0.011 | 0.679 | 0.824 ± 0.014 |
| BetaBinomial | -0.595 | -0.607 ± 0.024 | -0.613 | -0.657 ± 0.072 |
| BetaBinomialEstN | -2.512 | -2.543 ± 0.020 | -2.493 | one of three fits puts zero probability on a held-out count |
| NegativeBinomial | -1.873 | -1.884 ± 0.014 | -1.866 | one of six fits raises, another returns absurd parameters |

- After 40 iterations LogitNormal is clearly ahead with the exact metric; the
  other three are within the spread of the sampled fits.
- After 300 iterations both LogitNormal fits have overfitted (training data:
  1.470 and 1.491), the one with the exact metric more: 0.679 held-out against
  0.824. That is the behaviour of a closed-form metric: the Normal fit to
  `logit(y)` with exact trees, which is the same model, gives 0.680. Early
  stopping applies as for every other distribution.
- BetaBinomial with one trial (the Python class) identifies only
  `alpha / (alpha + beta)`: its metric has rank one. The exact metric adds 1e-8
  to the diagonal, as every metric here does, which leaves a solve with 8
  digits; a CPU and a GPU agree to that and not to 1e-10 as elsewhere.
- NegativeBinomial in histogram mode computes its score and gradient in other
  forms of the same functions (`NegativeBinomialLog` in `src/dist/rows.h`).
  The natural gradient drives rows that look like Poisson counts to ever larger
  sizes (`log n` beyond 100 within 40 iterations), and there the reference's
  forms have no correct digit left: the gradient by `log n` is `n` times a
  difference of terms of the size of `log n`, the score a difference of terms
  of the size of `n log n`. Against arithmetic with 700 digits the reference's
  gradient is off by 6 % at `n` = 1e4, by its whole size from 1e5, and by a
  factor of 1e7 at 1e11; its score by 2.4 at 1e15. The forms used here hold
  2e-8 of the gradient and 1e-9 of the score for every size up to 1e303
  (`test_negative_binomial_stable_forms`). With the reference's forms the
  histogram fit above ended with "The fit diverged" at iteration 114, as
  sampled fits do sooner or later (they raise, or go on with parameters beyond
  1e300); with these it runs 1,000 iterations (-1.860 held-out).
- What remains is the line search: after about 60 iterations of that fit no
  step along the trees lowers the loss any more, because a few rows whose size
  is barely identified have natural gradients in the thousands and dominate
  the leaves they are in. The step scale falls to 4e-6 and the fit stays where
  it is. This is left as it is: see "Known gaps". The exact mode keeps the
  reference's forms, bit for bit, and so its divergence.

## The tree options in histogram mode

`splitter`, `max_features`, `max_leaf_nodes`, `ccp_alpha` and `monotonic_cst`
keep their meaning when splits are searched over bins (`src/tree/hist/hist_builder.cc`):

- Monotonic constraints, feature subsets and random cuts are rules about which
  splits a node may take. The host applies them to the histograms, so the device
  that built the histograms does not matter.
- `max_leaf_nodes` is best-first growth. Trees are still grown level by level,
  but at every level only the nodes that best-first growth could still reach are
  split; when all gains are known, the nodes it would not have split are made
  leaves again. `ccp_alpha` prunes after that, with the exact mode's routine.
- The random choices come from a stream per tree and node, so they are the same
  on every worker of a distributed fit, on every device and for any number of
  threads.

Where bins lose nothing (at most 255 values per feature) these trees are the
exact mode's, with leaf limits, pruning and constraints
(`tests/hist/test_hist_options.py`). A random cut is drawn evenly between the
smallest and the largest cut that separates values of the node, where
scikit-learn draws between the smallest and the largest value: the same kind of
tree, not the same tree. Medians (`criterion="absolute_error"`) and sets of
categories cannot be read off these histograms.

## The reference is release 0.7.1

The port first followed commit `bfd2e22` of the reference (0.6.1 in
development). It now follows release 0.7.1 (tag `v0.7.1`, commit `e332ba6`,
13 commits later): `tools/refenv` installs that release as the oracle, and
`ngboost_neo.__reference_version__` says so. What changed in the reference,
and so here, in the Python classes, the native kernels (CPU and GPU), and
libngboost:

| Reference change | Here |
|---|---|
| `Gamma`: the gradient by `log(alpha)` takes `log(beta) + log(Y)`, not `log(1e-10 + beta * Y)` | `GammaLog` in `src/dist/rows.h`. NumPy takes `log(Y)` in the targets' own precision: float32 for float32 and 16-bit integer targets, float16 for float16 and 8-bit ones. The exact mode leaves such targets to the Python class. (Found with it, and older than 0.7.1: HalfNormal squares the targets, which wraps around for 8-bit integers above 11; those go to the class too.) |
| Censored `LogScore` of `Exponential` and `LogNormal`: `logsf` in place of `log(1 - cdf + eps)`; the LogNormal gradient from `exp(logpdf - logsf)` | `ExponLogsf`, `LognormLogsf`, `NormLogsf` transcribe SciPy's `logsf` with its masks. They need `scipy.special.log_ndtr`: SciPy's own code on the CPU, the same algorithm on the GPUs (within 1e-10 of it; 1e-13 but for arguments beyond 37, where the result is below 1e-300). |
| `NormalFixedMean.fit`: the scale around 0, returned as its logarithm, with an optional `sample_weight` | The class, and the library's starting fit (`src/dist/start.cc`). |
| `max_iter=0` gives the starting distribution; staged predictions return an empty list | `pred_param`, `pred_dist`, `predict`, `predict_proba`, the staged methods. In libngboost `max_iter` has the reference's meaning too: 0 is the starting distribution, a negative number all iterations (0 meant all before). |
| Staged predictions check their input as `predict` does (lists, DataFrames, sparse) | The same call to `check_array`. |
| `feature_importances_`: zeros, not NaN, for a parameter whose trees never split | The same division. libngboost did this already. |
| `load_ngboost_model` and the conversion of old pickles are removed | Removed. |

`tests/parity/test_reference_071.py` holds a test for each of these against the
reference, with the warnings each raises; `tests/python` is the reference's
0.7.1 test suite.

### After the release: commit `ad1293c`

The reference followed now is commit `ad1293c` of its master branch: 0.7.1 and
six commits that are not released yet (the version still says 0.7.1). Three of
them change behaviour:

| Reference change | Here |
|---|---|
| The starting fit uses `sample_weight` (`fit_marginal`). `Normal`, `NormalFixedVar`, `NormalFixedMean`, `LogNormal`, `Exponential`, `HalfNormal`, `Laplace`, `Poisson`, `Weibull`, `MultivariateNormal`, `Bernoulli` and `k_categorical` use the weights in full; any other `fit` gets the rows of positive weight. Weights without a positive entry are an error. | The classes, as in the reference. The natively fitted starts (the T family, Weibull, LogitNormal) run on the rows of positive weight. libngboost has the weighted fits in `src/dist/start.cc`, in `np.average`'s order of operations, with SciPy's Nelder-Mead for Weibull; its distributed fits and the Dask front end gather the weights with the targets. A fit without weights is not a fit with equal weights (Exponential, Laplace and Poisson take another route then), so weights are never filled in for the starting fit. |
| `partial_fit` on a fitted model keeps its starting parameters; `fit` starts again. (The reference lists this as a breaking change.) | The same, also in histogram mode; `ngb_model_continue` in libngboost. |
| `pred_param` checks its input once (float32, finite) when every base learner is a plain `DecisionTreeRegressor` or `ExtraTreeRegressor`, and the trees skip their own checks. The values do not change; which error is raised, and when, does (also with `max_iter=0` and for a model without trees). | The same check before the native prediction, so the same errors. Where a Python tree does predict, it is called with `check_input=False` as in the reference; if someone has replaced `DecisionTreeRegressor.predict`, that is the function called. |
| `Y_from_censored` accepts lists and refuses times and events of unequal length | The same code. |

The other three do not change the installed package (development tools, the
SHAP tests in the reference's CI). `tests/parity/test_reference_unreleased.py`
has the tests (220), with the warnings each case raises;
`tests/parity/test_libngboost.py` those of the library.

Three older differences turned up on the way and are gone: `init_params` of
`TFixedDfFixedVar` and `CauchyFixedVar` was an array of one value where the
reference has a number; a NumPy warning about the training loss was not
repeated when a fit had weights and used all rows; and an error that quotes
column numbers printed their type.

One known difference in libngboost only: Laplace's weighted median sorts the
targets, and which of two *equal* targets comes first is the sorting routine's
choice (NumPy's in the reference, the order of the rows here). That shows only
when half of the weight falls exactly at the end of a group of equal targets
whose weights do not add up exactly, or between `-0.0` and `0.0`.

Not from the reference, and unchanged by this: the histogram mode's exact
metrics for the four sampled distributions and its NegativeBinomial forms
(above), which are this port's own.

## Known gaps

- A user-supplied base learner whose `predict` returns float32 (XGBoost's
  scikit-learn wrapper does): the reference then scales its predictions in
  single precision, while the callback path here converts them to float64
  first. Such fits agree to float32 rounding, not bit for bit.
- Windows: not built or tested.
- The line search stalls on some fits. Found, and not fixed, on purpose.
  - What happens: seen with NegativeBinomial (2,000 rows, learning rate 0.05,
    `tests/parity/test_monte_carlo.py`'s problem, histogram mode). From about
    iteration 60 the step scale in `scalings` is near 4e-6, the training loss
    stays where it is (it rises by parts in 1e8 per iteration), and 300
    iterations give the model 100 give. No error is raised; the model is valid.
  - Why: the line search has one step scale for all rows. It doubles the scale
    while the loss falls, then halves it until the loss is below the starting
    loss or the mean step is shorter than `tol`, and in that second case it
    takes a step that did not lower the loss. Rows whose size is barely
    identified have a metric entry near the 1e-8 added to the diagonal, so
    natural gradients in the thousands; they dominate the leaves they fall in,
    and no scale above `tol` lowers the loss for the rest.
  - Why it stays: the loop is a line-for-line port of the reference's
    `line_search`, in both tree methods and in libngboost. Another rule would
    give other models than the reference for every distribution, which is what
    this port promises not to do.
  - Upstream: the reference at the commit this port follows (`ad1293c`,
    2026-12-29) has this `line_search`, and its release notes do not mention the
    stall. It will be fixed here when upstream fixes it, and not before.
  - What was measured since: how often it happens in the reference, why a
    search fails, what the paper says, three remedies, and what a rule that
    stops such fits does to rankings and segments. See
    [line-search-stall.md](line-search-stall.md). No change is proposed to the
    reference; that is to be decided after a real use case.
  - Until then: a validation set with `early_stopping_rounds`, or fewer
    iterations.

Verified platforms: macOS arm64 (Apple M5); Linux x86-64 with AVX2 (two machines)
and with AVX-512 (a Sapphire Rapids cloud machine, and Skylake-X under the
emulator); Linux aarch64 (a container on the Apple machine; a Neoverse N1 cloud
machine for the reference's earlier commit, not again for 0.7.1). On each the
whole of `tests/parity` passed for the reference of that time. For commit
`ad1293c` it was run on macOS arm64, on the two AVX2 machines (with the histogram
suite on their GPUs: CUDA and ROCm) and in two containers on the Apple machine,
Linux aarch64 and emulated Linux x86-64 (`tools/linux_container_selftest.sh`); not
on AVX-512 and not on the Neoverse N1. `tools/cloud_vm.sh` and
`tools/linux_selftest.sh` rerun it on cloud machines.

On Linux aarch64 the build needs GCC 14 or later, or Clang. Older GCC reads
`-ffp-contract=on` as `off` and cannot compile SciPy's special functions the way
SciPy's wheels are compiled. The build then says so, and the package checks at
first use whether the functions its distributions call still return SciPy's bits
(with GCC 13.3 they do, except `log_ndtr`); if not, the exact mode leaves the
affected distributions to their Python classes. `log_ndtr` is checked apart
from the others, since only LogNormal's log score calls it: with GCC 13.3 that
score goes to its Python class and everything else stays native.
