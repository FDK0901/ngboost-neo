// The three seams of the boosting loop. Each has a native implementation and a
// Python-callback implementation (see src/python), so one loop serves built-in
// distributions and trees at full speed and user-supplied Python objects with
// reference semantics.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "data/sparse.h"
#include "data/features.h"
#include "ngb/config.h"
#include "tree/tree_model.h"

namespace ngb {

// Rows of a dataset. idx == nullptr means all rows [0, n).
struct RowSet {
  const intp* idx = nullptr;
  intp n = 0;
};

// Predictions of learners that live on the host side (Python objects).
class HostBridge {
 public:
  virtual ~HostBridge() = default;
  virtual void PredictHandle(std::int64_t handle, int token, const RowSet& rows,
                             const intp* col_idx, intp n_cols, double* out) const = 0;
};

// A dataset the loop can refer to: the training set or the validation set.
struct DataRef {
  int token = 0;                           // meaning is owned by the callback side
  intp n = 0;
  intp p = 0;
  const FeatureMatrix* features = nullptr; // native float32 columns, if prepared
  const HostBridge* host = nullptr;        // for learners that are host objects
  const SparseMatrix* sparse = nullptr;    // sparse float32 features, instead of `features`
};

// np.average() refuses weights that sum to zero.
struct ZeroWeightError : std::runtime_error {
  ZeroWeightError() : std::runtime_error("Weights sum to zero, can't be normalized") {}
};

// Distribution x scoring rule.
class Manifold {
 public:
  virtual ~Manifold() = default;
  virtual intp n_params() const = 0;
  // Manifold(params.T).total_score(Y[rows], weights): params is (rows.n x K)
  // row-major, weights is null or aligned with rows.
  virtual double TotalScore(const DataRef& data, const RowSet& rows, const double* params,
                            const double* weights) = 0;
  // The numerator and denominator of that average (sum of weight * score and
  // sum of weights; the row count when unweighted), for distributed runs.
  virtual void ScoreSums(const DataRef&, const RowSet&, const double*, const double*, double*, double*) {
    throw std::runtime_error("this distribution cannot be used in a distributed fit");
  }
  // Manifold(params.T).grad(Y[rows], natural): out is (rows.n x K).
  virtual void Grad(const DataRef& data, const RowSet& rows, const double* params, bool natural,
                    double* out) = 0;
  // Whether the calls since the last TakeFpError overflowed, divided by zero or
  // met an invalid value (what NumPy warns about); resets the answer.
  virtual bool TakeFpError() { return false; }
};

// One training batch: the rows and columns sampled for a boosting iteration.
struct FitBatch {
  DataRef data;
  RowSet rows;
  const intp* col_idx = nullptr;  // columns of `data` used this iteration
  intp n_cols = 0;
  // Native view, filled by the loop when a native learner asks for it:
  // n_cols column pointers, each rows.n long and aligned with rows.
  const float* const* cols = nullptr;
  const std::uint8_t* missing_mask = nullptr;  // per batch column, or null
  // Per batch column: null, or the batch row positions in ascending order of a
  // column whose values are all different (see tree/exact/exact_index.h).
  const std::uint32_t* const* sorted = nullptr;
  // The batch's rows and columns when the features are sparse (cols is null then).
  const SparseMatrix* sparse = nullptr;
  int n_threads = 1;
  std::uint64_t batch_id = 0;  // changes with every boosting iteration
};

class FittedLearner {
 public:
  virtual ~FittedLearner() = default;
  // model.predict(X_batch)
  virtual void PredictBatch(const FitBatch& batch, double* out) const = 0;
  // model.predict(X[:, col_idx]) for every row of `data`
  virtual void PredictAll(const DataRef& data, const intp* col_idx, intp n_cols, int n_threads,
                          double* out) const = 0;
  // Native tree behind this learner, or null.
  virtual const Tree* tree() const { return nullptr; }
  // Handle of the Python object behind this learner, or -1.
  virtual std::int64_t py_handle() const { return -1; }
};

class BaseLearner {
 public:
  virtual ~BaseLearner() = default;
  // True when the loop must draw a seed for it (random_state is None).
  virtual bool NeedsSeed() const = 0;
  // True for learners implemented in the core (they can be fitted concurrently).
  virtual bool WantsNativeBatch() const = 0;
  // True when the learner reads the raw float32 batch columns (FitBatch::cols,
  // missing_mask, sorted); the loop prepares them only then.
  virtual bool WantsRawColumns() const { return WantsNativeBatch(); }
  // False for learners that must be fitted one at a time (one device).
  virtual bool Concurrent() const { return true; }
  // clone(base).fit(X_batch, g, sample_weight=w); seed < 0 means "none drawn".
  virtual std::unique_ptr<FittedLearner> Fit(const FitBatch& batch, const double* g,
                                             const double* w, std::int64_t seed) = 0;
};

}  // namespace ngb
