// Native exact-tree base learner: DecisionTreeRegressor(criterion="squared_error",
// splitter="best", max_features=None) with scikit-learn 1.10.0 semantics.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "boost/interfaces.h"
#include "tree/exact/exact_builder.h"
#include "tree/exact/general_builder.h"
#include "tree/hist/hist_builder.h"

namespace ngb {

// The estimator's own hyper-parameters, before they are resolved against a batch.
struct ExactTreeSpec {
  bool has_max_depth = true;
  intp max_depth = 3;
  // min_samples_split / min_samples_leaf are counts, or fractions of the batch.
  bool min_samples_split_is_fraction = false;
  intp min_samples_split = 2;
  double min_samples_split_fraction = 0.0;
  bool min_samples_leaf_is_fraction = false;
  intp min_samples_leaf = 1;
  double min_samples_leaf_fraction = 0.0;
  double min_weight_fraction_leaf = 0.0;
  double min_impurity_decrease = 0.0;
  bool has_random_state = false;   // False: random_state is None
  std::uint32_t random_state = 0;  // the integer seed otherwise
  // Options served by BuildGeneralTree.
  TreeCriterion criterion = TreeCriterion::kSquaredError;
  bool random_splitter = false;
  enum MaxFeatures { kAll = 0, kSqrt = 1, kLog2 = 2, kCount = 3, kFraction = 4 };
  MaxFeatures max_features = kAll;
  double max_features_value = 0.0;  // the count or the fraction
  intp max_leaf_nodes = -1;
  double ccp_alpha = 0.0;
  std::vector<std::int8_t> monotonic;  // empty: no constraints
  // Per feature of the data: 1 for a categorical one. Empty: none.
  std::vector<std::uint8_t> categorical;
  bool has_categorical() const {
    for (std::uint8_t c : categorical)
      if (c) return true;
    return false;
  }
  bool general() const {
    return criterion != TreeCriterion::kSquaredError || random_splitter || max_features != kAll ||
           max_leaf_nodes >= 0 || ccp_alpha != 0.0 || !monotonic.empty() || has_categorical();
  }
};

// Resolve the spec the way BaseDecisionTree._fit does for n_samples rows.
ExactTreeParams ResolveExactTreeParams(const ExactTreeSpec& spec, intp n_samples,
                                       const double* sample_weight);

// max_features as a count, for a batch of p columns.
intp ResolveMaxFeatures(const ExactTreeSpec& spec, intp p);

class FittedTree final : public FittedLearner {
 public:
  explicit FittedTree(Tree tree) : tree_(std::move(tree)) {}
  void PredictBatch(const FitBatch& batch, double* out) const override;
  void PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                  double* out) const override;
  const Tree* tree() const override { return &tree_; }

 private:
  Tree tree_;
};

class ExactTreeLearner final : public BaseLearner {
 public:
  explicit ExactTreeLearner(const ExactTreeSpec& spec) : spec_(spec) {}
  bool NeedsSeed() const override { return !spec_.has_random_state; }
  bool WantsNativeBatch() const override { return true; }
  std::unique_ptr<FittedLearner> Fit(const FitBatch& batch, const double* g, const double* w,
                                     std::int64_t seed) override;
  const ExactTreeSpec& spec() const { return spec_; }

 private:
  ExactTreeSpec spec_;
};

// What the histogram learners of one fit share: the binned data and the device
// that builds histograms from it.
struct HistContext {
  const BinnedMatrix* binned = nullptr;
  std::unique_ptr<HistDevice> device;
  Communicator* comm = nullptr;  // set in distributed runs
  std::mutex mutex;            // guards SetBatch and non-concurrent devices
  std::uint64_t batch_id = ~static_cast<std::uint64_t>(0);
};

// What a histogram tree of `spec` is grown with on a batch: the resolved sizes,
// and the options beyond them. col_idx: the columns of the batch among the `p`
// of the data; `seed`: the one drawn for this tree, or negative. `monotonic`
// holds the constraints of the batch columns for as long as the result is used.
HistTreeParams MakeHistTreeParams(const ExactTreeSpec& spec, const ExactTreeParams& resolved, const intp* col_idx,
                                  intp n_cols, intp p, std::int64_t seed, std::vector<std::int8_t>* monotonic);
// Whether such a tree draws random numbers and has no seed of its own.
bool HistTreeNeedsSeed(const ExactTreeSpec& spec);

// Histogram tree base learner (tree_method="hist"): the same hyper-parameters
// as the exact tree, splits searched over quantile bins, on any device.
class HistTreeLearner final : public BaseLearner {
 public:
  HistTreeLearner(const ExactTreeSpec& spec, std::shared_ptr<HistContext> context)
      : spec_(spec), context_(std::move(context)) {}
  bool NeedsSeed() const override { return HistTreeNeedsSeed(spec_); }
  bool WantsNativeBatch() const override { return true; }
  bool WantsRawColumns() const override { return false; }
  // Workers of a distributed run must make their collective calls in the same
  // order, so their trees are built one after another.
  bool Concurrent() const override {
    return context_->comm == nullptr && context_->device->concurrent_sessions();
  }
  std::unique_ptr<FittedLearner> Fit(const FitBatch& batch, const double* g, const double* w,
                                     std::int64_t seed) override;
  const ExactTreeSpec& spec() const { return spec_; }

 private:
  ExactTreeSpec spec_;
  std::shared_ptr<HistContext> context_;
};

// A tree together with the leaf of every row of the batch it was fitted on.
class FittedHistTree final : public FittedLearner {
 public:
  FittedHistTree(Tree tree, std::vector<std::int32_t> leaf_of)
      : tree_(std::move(tree)), leaf_of_(std::move(leaf_of)) {}
  void PredictBatch(const FitBatch& batch, double* out) const override;
  void PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                  double* out) const override;
  const Tree* tree() const override { return &tree_; }

 private:
  Tree tree_;
  mutable std::vector<std::int32_t> leaf_of_;  // released after the batch prediction
};

}  // namespace ngb
