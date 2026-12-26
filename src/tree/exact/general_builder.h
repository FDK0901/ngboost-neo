// The options of DecisionTreeRegressor that exact_builder.h does not have, and
// sparse input: a port of scikit-learn 1.10.0's splitters ("best", "random"),
// partitioners (dense, sparse), criteria (squared_error, absolute_error,
// poisson), depth-first and best-first builders, monotonic constraints and
// cost-complexity pruning (sklearn/tree/*.pyx, BSD-3-Clause, the scikit-learn
// developers). It follows the original step by step, on one thread, and
// produces the same bytes. Categorical features are split on sets of categories
// (best splitter) or on a hash of the category (random splitter); the caller
// encodes them first.
#pragma once

#include <cstdint>
#include <vector>

#include "data/sparse.h"
#include "tree/exact/exact_builder.h"
#include "tree/tree_model.h"

namespace ngb {

enum class TreeCriterion { kSquaredError = 0, kAbsoluteError = 1, kPoisson = 2 };

struct GeneralTreeParams {
  ExactTreeParams base;
  TreeCriterion criterion = TreeCriterion::kSquaredError;
  bool random_splitter = false;
  intp max_features = 0;     // resolved to a count
  intp max_leaf_nodes = -1;  // -1: grow depth first
  double ccp_alpha = 0.0;
  const std::int8_t* monotonic = nullptr;  // null, or one of -1, 0, 1 per feature
  // null, or per feature the number of its categories (0 or less: numeric). The
  // values of a categorical feature are category codes 0, 1, ... (or NaN).
  const intp* n_categories = nullptr;
};

// Either `cols` (as in BuildExactTree) or `sparse`.
Tree BuildGeneralTree(const float* const* cols, const SparseMatrix* sparse, intp n_rows, intp n_features,
                      const double* y, const double* sample_weight, const std::uint8_t* missing_mask,
                      const GeneralTreeParams& params, std::uint32_t rand_r_state);

// `tree` without the subtrees below the nodes marked in `make_leaf`, which become
// leaves. new_id, if given: for every node of `tree` its number in the result, or
// that of the node it was merged into.
Tree CollapseTree(const Tree& tree, const std::vector<std::uint8_t>& make_leaf, std::vector<intp>* new_id = nullptr);

// Minimal cost-complexity pruning: scikit-learn's ccp_alpha.
Tree PruneTree(const Tree& tree, double ccp_alpha, std::vector<intp>* new_id = nullptr);

}  // namespace ngb
