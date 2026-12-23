#include "boost/tree_learner.h"

#include <cmath>
#include <limits>
#include <vector>

#include "collective/communicator.h"
#include "core/parallel.h"
#include "numerics/reduce.h"
#include "rng/mt19937.h"

namespace ngb {

ExactTreeParams ResolveExactTreeParams(const ExactTreeSpec& spec, intp n_samples,
                                       const double* sample_weight) {
  ExactTreeParams p;
  p.max_depth = spec.has_max_depth ? spec.max_depth : std::numeric_limits<std::int32_t>::max();
  // min_samples_leaf = ceil(fraction * n_samples) for a float
  if (spec.min_samples_leaf_is_fraction) {
    p.min_samples_leaf = static_cast<intp>(
        std::ceil(spec.min_samples_leaf_fraction * static_cast<double>(n_samples)));
  } else {
    p.min_samples_leaf = spec.min_samples_leaf;
  }
  if (spec.min_samples_split_is_fraction) {
    intp v = static_cast<intp>(
        std::ceil(spec.min_samples_split_fraction * static_cast<double>(n_samples)));
    p.min_samples_split = v < 2 ? 2 : v;
  } else {
    p.min_samples_split = spec.min_samples_split;
  }
  if (p.min_samples_split < 2 * p.min_samples_leaf) p.min_samples_split = 2 * p.min_samples_leaf;
  if (sample_weight == nullptr) {
    p.min_weight_leaf = spec.min_weight_fraction_leaf * static_cast<double>(n_samples);
  } else {
    p.min_weight_leaf = spec.min_weight_fraction_leaf * NpSum(sample_weight, n_samples);
  }
  p.min_impurity_decrease = spec.min_impurity_decrease;
  return p;
}

void FittedTree::PredictBatch(const FitBatch& batch, double* out) const {
  tree_.Predict(batch.cols, batch.rows.n, out);
}

void FittedTree::PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                            double* out) const {
  const FeatureMatrix& fm = *data.features;
  std::vector<const float*> cols(static_cast<size_t>(n_cols));
  for (intp j = 0; j < n_cols; j++) cols[static_cast<size_t>(j)] = fm.cols[static_cast<size_t>(col_idx[j])];
  const float* const* cp = cols.data();
  ParallelFor(data.n, n_threads, 8192, [&](intp b, intp e) {
    for (intp i = b; i < e; i++) out[i] = tree_.value[static_cast<size_t>(tree_.Apply(cp, i))];
  });
}

std::unique_ptr<FittedLearner> ExactTreeLearner::Fit(const FitBatch& batch, const double* g,
                                                     const double* w, std::int64_t seed) {
  // check_random_state(random_state).randint(0, RAND_R_MAX) in Splitter.init
  std::uint32_t estimator_seed =
      spec_.has_random_state ? spec_.random_state : static_cast<std::uint32_t>(seed);
  MT19937 rs(estimator_seed);
  std::uint32_t rand_r_state = static_cast<std::uint32_t>(rs.RandInt(0, kSkRandRMax));
  ExactTreeParams params = ResolveExactTreeParams(spec_, batch.rows.n, w);
  Tree tree = BuildExactTree(batch.cols, batch.rows.n, batch.n_cols, g, w, batch.missing_mask,
                             batch.sorted, params, rand_r_state, batch.n_threads);
  return std::make_unique<FittedTree>(std::move(tree));
}

namespace {

void PredictTreeAll(const Tree& tree, const DataRef& data, const intp* col_idx, intp n_cols,
                    int n_threads, double* out) {
  const FeatureMatrix& fm = *data.features;
  std::vector<const float*> cols(static_cast<size_t>(n_cols));
  for (intp j = 0; j < n_cols; j++) cols[static_cast<size_t>(j)] = fm.cols[static_cast<size_t>(col_idx[j])];
  const float* const* cp = cols.data();
  ParallelFor(data.n, n_threads, 8192, [&](intp b, intp e) {
    for (intp i = b; i < e; i++) out[i] = tree.value[static_cast<size_t>(tree.Apply(cp, i))];
  });
}

}  // namespace

std::unique_ptr<FittedLearner> HistTreeLearner::Fit(const FitBatch& batch, const double* g,
                                                    const double* w, std::int64_t) {
  HistContext& ctx = *context_;
  ExactTreeParams resolved = ResolveExactTreeParams(spec_, batch.rows.n, w);
  if (ctx.comm != nullptr) {
    // fractions of the sample count / weight refer to all workers' rows
    std::int64_t n_all = batch.rows.n;
    ctx.comm->SumI64(&n_all, 1);
    double w_all = w == nullptr ? static_cast<double>(batch.rows.n) : (batch.rows.n > 0 ? NpSum(w, batch.rows.n) : 0.0);
    ctx.comm->SumF64(&w_all, 1);
    ExactTreeSpec spec = spec_;
    ExactTreeParams global = ResolveExactTreeParams(spec, static_cast<intp>(n_all), nullptr);
    global.min_weight_leaf = spec.min_weight_fraction_leaf * w_all;
    resolved = global;
  }
  HistTreeParams params;
  params.max_depth = resolved.max_depth;
  params.min_samples_split = resolved.min_samples_split;
  params.min_samples_leaf = resolved.min_samples_leaf;
  params.min_weight_leaf = resolved.min_weight_leaf;
  params.min_impurity_decrease = resolved.min_impurity_decrease;
  std::vector<std::int32_t> leaf_of;
  std::unique_lock<std::mutex> lock(ctx.mutex);
  if (ctx.batch_id != batch.batch_id) {
    ctx.device->SetBatch(batch.batch_id, batch.rows.idx, batch.rows.n, batch.col_idx, batch.n_cols);
    ctx.batch_id = batch.batch_id;
  }
  if (ctx.device->concurrent_sessions()) lock.unlock();
  Tree tree = BuildHistTree(*ctx.binned, ctx.device.get(), batch.rows.idx, batch.rows.n, batch.col_idx,
                            batch.n_cols, g, w, params, batch.n_threads, &leaf_of, ctx.comm);
  return std::make_unique<FittedHistTree>(std::move(tree), std::move(leaf_of));
}

void FittedHistTree::PredictBatch(const FitBatch& batch, double* out) const {
  const intp n = batch.rows.n;
  if (static_cast<intp>(leaf_of_.size()) == n) {
    for (intp i = 0; i < n; i++) out[i] = tree_.value[static_cast<size_t>(leaf_of_[static_cast<size_t>(i)])];
    std::vector<std::int32_t>().swap(leaf_of_);
    return;
  }
  // The leaves were already released: route the rows again.
  const FeatureMatrix& fm = *batch.data.features;
  std::vector<const float*> cols(static_cast<size_t>(batch.n_cols));
  for (intp j = 0; j < batch.n_cols; j++) cols[static_cast<size_t>(j)] = fm.cols[static_cast<size_t>(batch.col_idx[j])];
  for (intp i = 0; i < n; i++) {
    intp row = batch.rows.idx == nullptr ? i : batch.rows.idx[i];
    out[i] = tree_.value[static_cast<size_t>(tree_.Apply(cols.data(), row))];
  }
}

void FittedHistTree::PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                                double* out) const {
  PredictTreeAll(tree_, data, col_idx, n_cols, n_threads, out);
}

}  // namespace ngb
