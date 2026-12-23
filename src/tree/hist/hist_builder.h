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
Tree BuildHistTreeOnDevice(const BinnedMatrix& binned, HistSession* session, intp n_rows, const intp* cols,
                           intp n_cols, const HistTreeParams& params, int n_threads, Communicator* comm = nullptr);

}  // namespace ngb
