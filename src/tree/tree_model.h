// Regression tree storage, layout-compatible with scikit-learn 1.10's Node.
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "ngb/config.h"

namespace ngb {

constexpr intp kTreeLeaf = -1;
constexpr intp kTreeUndefined = -2;
constexpr std::int8_t kSplitLeaf = -1;
constexpr std::int8_t kSplitNumeric = 0;
constexpr std::int8_t kSplitCategoricalBitset = 1;  // left_cat_bitset: the categories that go left
constexpr std::int8_t kSplitCategoricalHash = 2;    // left_cat_bitset[0]: the seed of a hash of the category
constexpr intp kMaxCategories = 256;                // what a bitset holds

// sklearn/tree/_utils.pxd: mix_uint32 ("lowbias32")
inline std::uint32_t MixU32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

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
  // Categorical features (scikit-learn's OrdinalEncoder, fitted on the rows the
  // tree was built from): for each feature of the tree its categories in
  // ascending order, empty for a numeric feature. A value's code is its position
  // in that list; any other value is unknown and goes where missing values go.
  // Empty when the tree has no categorical feature.
  std::vector<std::vector<float>> categories;
  // Whether missing values were among those rows (the encoder records it).
  std::vector<std::uint8_t> category_has_nan;

  intp node_count() const { return static_cast<intp>(nodes.size()); }

  // sklearn's goes_left() for numeric splits: NaN follows missing_go_to_left,
  // otherwise float32 value <= float64 threshold goes left.
  static bool GoesLeft(const TreeNode& node, float v) {
    if (v != v) return node.missing_go_to_left != 0;
    return static_cast<double>(v) <= node.threshold;
  }
  // goes_left() for a categorical split, given the category's code (NaN: none).
  static bool CodeGoesLeft(const TreeNode& node, float code) {
    if (code != code) return node.missing_go_to_left != 0;
    if (node.split_kind == kSplitCategoricalBitset) {
      const std::uint8_t c = static_cast<std::uint8_t>(code);
      return ((node.left_cat_bitset[c / 32] >> (c % 32)) & 1U) != 0;
    }
    return (MixU32(node.left_cat_bitset[0] ^ static_cast<std::uint32_t>(code)) & 1U) != 0;
  }
  // The code of a raw value of a categorical feature.
  float CodeOf(intp feature, float v) const {
    const std::vector<float>& c = categories[static_cast<size_t>(feature)];
    size_t lo = 0, hi = c.size();
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      if (c[mid] < v) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo < c.size() && c[lo] == v) return static_cast<float>(lo);
    return std::numeric_limits<float>::quiet_NaN();
  }

  // Leaf index for one row; `cols[f][row]` is feature f of that row.
  intp Apply(const float* const* cols, intp row) const {
    const TreeNode* node = nodes.data();
    while (node->left_child != kTreeLeaf) {
      float v = cols[node->feature][row];
      const bool left = node->split_kind <= kSplitNumeric ? GoesLeft(*node, v) : CodeGoesLeft(*node, CodeOf(node->feature, v));
      node = &nodes[static_cast<size_t>(left ? node->left_child : node->right_child)];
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
