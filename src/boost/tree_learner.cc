#include "boost/tree_learner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "collective/communicator.h"
#include "core/parallel.h"
#include "numerics/reduce.h"
#include "rng/mt19937.h"

namespace ngb {

intp ResolveMaxFeatures(const ExactTreeSpec& spec, intp p) {
  const double n = static_cast<double>(p);
  switch (spec.max_features) {
    case ExactTreeSpec::kSqrt: return std::max<intp>(1, static_cast<intp>(std::sqrt(n)));
    case ExactTreeSpec::kLog2: return std::max<intp>(1, static_cast<intp>(std::log2(n)));
    case ExactTreeSpec::kCount: return static_cast<intp>(spec.max_features_value);
    case ExactTreeSpec::kFraction: return std::max<intp>(1, static_cast<intp>(spec.max_features_value * n));
    default: return p;
  }
}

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

namespace {

// The value of the leaf each row reaches. Of sparse features, the columns the
// tree uses are made dense (absent entries are zeros).
void PredictTreeAll(const Tree& tree, const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                    double* out) {
  std::vector<const float*> cols(static_cast<size_t>(n_cols), nullptr);
  std::vector<std::vector<float>> dense;
  if (data.sparse != nullptr) {
    const SparseMatrix& x = *data.sparse;
    dense.reserve(tree.nodes.size());
    for (const TreeNode& node : tree.nodes) {
      if (node.left_child == kTreeLeaf || cols[static_cast<size_t>(node.feature)] != nullptr) continue;
      dense.emplace_back(static_cast<size_t>(x.n), 0.0f);
      const size_t c = static_cast<size_t>(col_idx == nullptr ? node.feature : col_idx[node.feature]);
      for (std::int32_t q = x.indptr[c]; q < x.indptr[c + 1]; q++)
        dense.back()[static_cast<size_t>(x.indices[static_cast<size_t>(q)])] = x.data[static_cast<size_t>(q)];
      cols[static_cast<size_t>(node.feature)] = dense.back().data();
    }
  } else {
    for (intp j = 0; j < n_cols; j++)
      cols[static_cast<size_t>(j)] = data.features->cols[static_cast<size_t>(col_idx[j])];
  }
  const float* const* cp = cols.data();
  ParallelFor(data.n, n_threads, 8192, [&](intp b, intp e) {
    for (intp i = b; i < e; i++) out[i] = tree.value[static_cast<size_t>(tree.Apply(cp, i))];
  });
}

}  // namespace

void FittedTree::PredictBatch(const FitBatch& batch, double* out) const {
  if (batch.sparse != nullptr) {
    DataRef ref;
    ref.n = batch.sparse->n;
    ref.p = batch.sparse->p;
    ref.sparse = batch.sparse;
    PredictTreeAll(tree_, ref, nullptr, ref.p, 1, out);
    return;
  }
  tree_.Predict(batch.cols, batch.rows.n, out);
}

void FittedTree::PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                            double* out) const {
  PredictTreeAll(tree_, data, col_idx, n_cols, n_threads, out);
}

std::unique_ptr<FittedLearner> ExactTreeLearner::Fit(const FitBatch& batch, const double* g,
                                                     const double* w, std::int64_t seed) {
  // check_random_state(random_state).randint(0, RAND_R_MAX) in Splitter.init
  std::uint32_t estimator_seed =
      spec_.has_random_state ? spec_.random_state : static_cast<std::uint32_t>(seed);
  MT19937 rs(estimator_seed);
  std::uint32_t rand_r_state = static_cast<std::uint32_t>(rs.RandInt(0, kSkRandRMax));
  ExactTreeParams params = ResolveExactTreeParams(spec_, batch.rows.n, w);
  if (spec_.general() || batch.sparse != nullptr) {
    if (!spec_.monotonic.empty() && static_cast<intp>(spec_.monotonic.size()) != batch.n_cols)
      throw std::invalid_argument("monotonic_cst has shape " + std::to_string(spec_.monotonic.size()) +
                                  " but the input data X has " + std::to_string(batch.n_cols) + " features.");
    GeneralTreeParams g_params;
    g_params.base = params;
    g_params.criterion = spec_.criterion;
    g_params.random_splitter = spec_.random_splitter;
    g_params.max_features = ResolveMaxFeatures(spec_, batch.n_cols);
    g_params.max_leaf_nodes = spec_.max_leaf_nodes;
    g_params.ccp_alpha = spec_.ccp_alpha;
    g_params.monotonic = spec_.monotonic.empty() ? nullptr : spec_.monotonic.data();
    if (!spec_.has_categorical())
      return std::make_unique<FittedTree>(BuildGeneralTree(batch.cols, batch.sparse, batch.rows.n, batch.n_cols, g, w,
                                                           batch.missing_mask, g_params, rand_r_state));
    // Categorical features: what scikit-learn's OrdinalEncoder does with the rows
    // of this batch. The categories of a feature are its distinct values in
    // ascending order, a value's code is its place among them.
    if (batch.sparse != nullptr) throw std::invalid_argument("Categorical features not supported with sparse inputs");
    const intp n = batch.rows.n;
    const size_t p = static_cast<size_t>(batch.n_cols);
    std::vector<std::vector<float>> categories(p), codes(p);
    std::vector<std::uint8_t> has_nan(p, 0);
    std::vector<const float*> cols(batch.cols, batch.cols + p);
    std::vector<intp> n_categories(p, -1);
    const intp limit = spec_.random_splitter ? (intp{1} << 24) : kMaxCategories;
    for (size_t j = 0; j < p; j++) {
      const size_t column = static_cast<size_t>(batch.col_idx == nullptr ? static_cast<intp>(j) : batch.col_idx[j]);
      if (column >= spec_.categorical.size() || !spec_.categorical[column]) continue;
      if (!spec_.monotonic.empty() && spec_.monotonic[j] != 0)
        throw std::invalid_argument("Categorical features cannot have monotonic constraints.");
      std::vector<float>& values = categories[j];
      values.assign(batch.cols[j], batch.cols[j] + n);
      const auto finite_end = std::partition(values.begin(), values.end(), [](float v) { return v == v; });
      has_nan[j] = finite_end != values.end();
      values.erase(finite_end, values.end());
      std::sort(values.begin(), values.end());
      values.erase(std::unique(values.begin(), values.end()), values.end());
      n_categories[j] = static_cast<intp>(values.size());
    }
    for (size_t j = 0; j < p; j++)
      if (n_categories[j] > limit)
        throw std::invalid_argument("Values for categorical features should be integers in [0, " +
                                    std::to_string(limit - 1) + "]. Found " + std::to_string(n_categories[j] - 1) + ".");
    if (spec_.criterion == TreeCriterion::kAbsoluteError)
      throw std::invalid_argument("Categorical features are not supported with criterion='absolute_error'.");
    Tree lookup;  // for CodeOf
    lookup.categories = categories;
    for (size_t j = 0; j < p; j++) {
      if (n_categories[j] < 0) continue;
      codes[j].resize(static_cast<size_t>(n));
      for (intp i = 0; i < n; i++) codes[j][static_cast<size_t>(i)] = lookup.CodeOf(static_cast<intp>(j), batch.cols[j][i]);
      cols[j] = codes[j].data();
    }
    g_params.n_categories = n_categories.data();
    Tree tree = BuildGeneralTree(cols.data(), nullptr, n, batch.n_cols, g, w, batch.missing_mask, g_params, rand_r_state);
    tree.categories = std::move(categories);
    tree.category_has_nan = std::move(has_nan);
    return std::make_unique<FittedTree>(std::move(tree));
  }
  Tree tree = BuildExactTree(batch.cols, batch.rows.n, batch.n_cols, g, w, batch.missing_mask,
                             batch.sorted, params, rand_r_state, batch.n_threads);
  return std::make_unique<FittedTree>(std::move(tree));
}

bool HistTreeNeedsSeed(const ExactTreeSpec& spec) {
  return !spec.has_random_state && (spec.random_splitter || spec.max_features != ExactTreeSpec::kAll);
}

HistTreeParams MakeHistTreeParams(const ExactTreeSpec& spec, const ExactTreeParams& resolved, const intp* col_idx,
                                  intp n_cols, intp p, std::int64_t seed, std::vector<std::int8_t>* monotonic) {
  HistTreeParams params;
  // (level-wise growth on a device: at most 12 levels)
  params.max_depth = std::min<intp>(resolved.max_depth, 12);
  params.min_samples_split = resolved.min_samples_split;
  params.min_samples_leaf = resolved.min_samples_leaf;
  params.min_weight_leaf = resolved.min_weight_leaf;
  params.min_impurity_decrease = resolved.min_impurity_decrease;
  params.random_splitter = spec.random_splitter;
  const intp max_features = ResolveMaxFeatures(spec, n_cols);
  params.max_features = max_features >= n_cols ? 0 : std::max<intp>(1, max_features);
  params.max_leaf_nodes = spec.max_leaf_nodes;
  params.ccp_alpha = spec.ccp_alpha;
  params.seed = spec.has_random_state ? spec.random_state : static_cast<std::uint64_t>(seed < 0 ? 0 : seed);
  if (!spec.monotonic.empty()) {
    if (static_cast<intp>(spec.monotonic.size()) != p)
      throw std::invalid_argument("monotonic_cst has shape " + std::to_string(spec.monotonic.size()) +
                                  " but the input data X has " + std::to_string(p) + " features.");
    monotonic->resize(static_cast<size_t>(n_cols));
    for (intp j = 0; j < n_cols; j++)
      (*monotonic)[static_cast<size_t>(j)] = spec.monotonic[static_cast<size_t>(col_idx == nullptr ? j : col_idx[j])];
    params.monotonic = monotonic->data();
  }
  return params;
}

std::unique_ptr<FittedLearner> HistTreeLearner::Fit(const FitBatch& batch, const double* g,
                                                    const double* w, std::int64_t seed) {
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
  std::vector<std::int8_t> monotonic;
  const HistTreeParams params =
      MakeHistTreeParams(spec_, resolved, batch.col_idx, batch.n_cols, batch.data.p, seed, &monotonic);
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
  if (batch.data.features == nullptr) {
    std::vector<double> all(static_cast<size_t>(batch.data.n));
    PredictTreeAll(tree_, batch.data, batch.col_idx, batch.n_cols, 1, all.data());
    for (intp i = 0; i < n; i++) out[i] = all[static_cast<size_t>(batch.rows.idx == nullptr ? i : batch.rows.idx[i])];
    return;
  }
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
