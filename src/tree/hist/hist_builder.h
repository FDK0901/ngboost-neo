// Histogram regression tree for the fast ("hist") mode.
//
// Fits the same kind of tree as the exact builder (least squares, leaf = weighted
// mean of the targets, depth-limited) but searches splits over the bins of a
// BinnedMatrix. Trees are grown level by level; the histogram of the larger
// child is obtained by subtraction. Histograms are integer sums built by a
// HistDevice (hist_device.h), so the tree is the same on every device and for
// every thread count.
#pragma once

#include <cstdint>
#include <vector>

#include "tree/hist/binning.h"
#include "tree/hist/hist_device.h"
#include "tree/tree_model.h"

namespace ngb {

struct HistTreeParams {
  intp max_depth = 3;
  intp min_samples_split = 2;
  intp min_samples_leaf = 1;
  double min_weight_leaf = 0.0;
  double min_impurity_decrease = 0.0;
  // DecisionTreeRegressor's further options, with their meaning carried over to
  // bins. They are decided on the host from the histograms, so they work the same
  // on every device.
  bool random_splitter = false;            // one random cut per feature and node
  intp max_features = 0;                   // 0: all; else the number of features (with more than one value in the node) tried per node
  intp max_leaf_nodes = -1;                // -1: no limit; else the leaves of best-first growth
  double ccp_alpha = 0.0;                  // minimal cost-complexity pruning
  const std::int8_t* monotonic = nullptr;  // null, or -1, 0, 1 per feature of the batch
  std::uint64_t seed = 0;                  // for max_features and the random splitter
};

// binned: the training matrix. rows: null for all rows, else the n_rows row
// indices of the batch. cols: the n_cols features of the batch (tree feature j
// is cols[j]). g / w are the targets and weights of the batch rows (w may be
// null). The device must already hold this batch (HistDevice::SetBatch).
// leaf_of (optional): receives the node index of each batch row's leaf.
// With a communicator the batch is this worker's share of the data: statistics
// and histograms are summed over all workers and rank 0's split decisions are
// used everywhere, so every worker ends with the same tree.
Tree BuildHistTree(const BinnedMatrix& binned, HistDevice* device, const intp* rows, intp n_rows,
                   const intp* cols, intp n_cols, const double* g, const double* w,
                   const HistTreeParams& params, int n_threads, std::vector<std::int32_t>* leaf_of,
                   Communicator* comm = nullptr);

// The same for a session whose targets live on the device (see DeviceTrainer):
// the batch is the device's current one (n_rows rows), and nothing per-row
// passes through the host.
// session_tree, if given: left empty unless max_leaf_nodes or ccp_alpha removed
// nodes; then it is the tree as the session numbers its nodes (the nodes that were
// removed are leaves with the value of the leaf that replaced them), which is what
// the device needs to place the leaf values on its rows.
Tree BuildHistTreeOnDevice(const BinnedMatrix& binned, HistSession* session, intp n_rows, const intp* cols,
                           intp n_cols, const HistTreeParams& params, int n_threads, Communicator* comm = nullptr,
                           Tree* session_tree = nullptr);

}  // namespace ngb
