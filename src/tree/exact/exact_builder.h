// Exact greedy regression tree, a port of scikit-learn 1.10.0's
// DepthFirstTreeBuilder + BestSplitter + DensePartitioner + MSE criterion
// (sklearn/tree/_tree.pyx, _splitter.pyx, _partitioner.pyx, _criterion.pyx and
// sklearn/utils/_sorting.pyx). BSD-3-Clause, the scikit-learn developers.
//
// It produces the same bytes as
//   DecisionTreeRegressor(criterion="squared_error", splitter="best",
//                         max_features=None, ...).fit(X, y, sample_weight)
// given the same float32 X, float64 y, weights and xorshift seed, for any
// number of threads. See exact_builder.cc for how it avoids scikit-learn's
// per-node sorts without changing the result.
#pragma once

#include <cstdint>

#include "tree/tree_model.h"

namespace ngb {

struct ExactTreeParams {
  intp max_depth = 3;                // np.iinfo(np.int32).max for None
  intp min_samples_split = 2;        // already resolved to a count
  intp min_samples_leaf = 1;         // already resolved to a count
  double min_weight_leaf = 0.0;      // already resolved from the fraction
  double min_impurity_decrease = 0.0;
};

// cols[f] points at feature f for the n_rows training rows (float32).
// y has n_rows entries; sample_weight is null or has n_rows entries.
// missing_mask is null when X holds no NaN, else one flag per feature.
// sorted is null, or one entry per feature: null, or the n_rows row positions
// in ascending order of that feature when all its values are different
// (ExactIndex); it only changes how fast the tree is built.
// rand_r_state is RandomState(seed).randint(0, 2**31 - 1), as the splitter draws it.
Tree BuildExactTree(const float* const* cols, intp n_rows, intp n_features, const double* y,
                    const double* sample_weight, const std::uint8_t* missing_mask,
                    const std::uint32_t* const* sorted, const ExactTreeParams& params,
                    std::uint32_t rand_r_state, int n_threads);

}  // namespace ngb
