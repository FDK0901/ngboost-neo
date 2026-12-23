// Regression tree storage, layout-compatible with scikit-learn 1.10's Node.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "ngb/config.h"

namespace ngb {

constexpr intp kTreeLeaf = -1;
constexpr intp kTreeUndefined = -2;
constexpr std::int8_t kSplitLeaf = -1;
constexpr std::int8_t kSplitNumeric = 0;

// Mirrors `cdef struct Node` in sklearn/tree/_utils.pxd (1.10.0): 96 bytes with
// zeroed padding, so a vector of these can be copied straight into a NumPy
// structured array of sklearn.tree._tree.NODE_DTYPE.
struct TreeNode {
  intp left_child;
  intp right_child;
  intp feature;
  double threshold;
  std::uint32_t left_cat_bitset[8];
  double impurity;
  intp n_node_samples;
  double weighted_n_node_samples;
  std::uint8_t missing_go_to_left;
  std::int8_t split_kind;
  std::uint8_t pad_[6];
};
static_assert(sizeof(TreeNode) == 96, "TreeNode must match sklearn's Node");

struct Tree {
  std::vector<TreeNode> nodes;
  std::vector<double> value;  // one value per node (single output)
  // Histogram trees while a fit runs: the bin of each split (rows whose bin is
  // <= it go left), -1 for leaves. A device routes rows with it. Empty otherwise.
  std::vector<std::int32_t> hist_bin;
  intp max_depth = 0;
  intp n_features = 0;

  intp node_count() const { return static_cast<intp>(nodes.size()); }

  // sklearn's goes_left() for numeric splits: NaN follows missing_go_to_left,
  // otherwise float32 value <= float64 threshold goes left.
  static bool GoesLeft(const TreeNode& node, float v) {
    if (v != v) return node.missing_go_to_left != 0;
    return static_cast<double>(v) <= node.threshold;
  }

  // Leaf index for one row; `cols[f][row]` is feature f of that row.
  intp Apply(const float* const* cols, intp row) const {
    const TreeNode* node = nodes.data();
    while (node->left_child != kTreeLeaf) {
      float v = cols[node->feature][row];
      node = &nodes[static_cast<size_t>(GoesLeft(*node, v) ? node->left_child : node->right_child)];
    }
    return static_cast<intp>(node - nodes.data());
  }

  // out[i] = leaf value of row i, for rows [0, n).
  void Predict(const float* const* cols, intp n, double* out) const {
    for (intp i = 0; i < n; i++) out[i] = value[static_cast<size_t>(Apply(cols, i))];
  }
  // Same, for an explicit row list: out[i] = leaf value of row rows[i].
  void PredictRows(const float* const* cols, const intp* rows, intp n, double* out) const {
    for (intp i = 0; i < n; i++) out[i] = value[static_cast<size_t>(Apply(cols, rows[i]))];
  }
};

}  // namespace ngb
