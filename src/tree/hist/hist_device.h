// The part of histogram tree building that runs on a device.
//
// A tree is grown level by level. The host decides everything (which nodes to
// split, where, the leaf values); a device only (1) adds up, for every node,
// feature and bin, the targets and weights of the rows in it, and (2) moves
// rows to the children of the nodes that were split.
//
// Targets and weights are passed as 64-bit fixed-point integers. Integer sums
// do not depend on the order of addition, so every device and every thread
// count produces the same histograms, and therefore the same tree.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ngb/config.h"
#include "tree/hist/binning.h"

namespace ngb {

// Histograms of n_slots nodes: entry ((slot * n_cols + j) * kBinSlots + bin).
struct HistInts {
  std::vector<std::int64_t> g;  // sum of quantised weight * target
  std::vector<std::int64_t> w;  // sum of quantised weight (empty when unweighted)
  std::vector<std::int64_t> c;  // number of rows
};

// One node being split: rows whose bin of feature `col` (a position in the
// batch's column list) is <= `bin`, or missing when `missing_left`, go to
// `left_child`; the others to `left_child + 1`.
struct HistSplit {
  std::int32_t node;
  std::int32_t left_child;
  std::int32_t col;
  std::int32_t bin;
  std::int32_t missing_left;
};

// State of one tree under construction.
class HistSession {
 public:
  virtual ~HistSession() = default;
  // Quantised targets (and weights, or null) of the batch rows; every row
  // starts in node 0. Rows whose weight is zero are routed but never counted.
  // `node_of` is the host's array with the node of every batch row; the host
  // keeps it up to date, so a device that shares the host's memory may read it
  // instead of tracking the rows itself.
  virtual void Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) = 0;
  // Histograms for the nodes with slot_of_node[node] >= 0, added into `out`
  // (which the caller has zeroed).
  virtual void BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots,
                               HistInts* out) = 0;
  // The host has moved the rows of these nodes to their children; a device
  // that tracks rows itself does the same.
  virtual void ApplySplits(const HistSplit* splits, intp n_splits) = 0;
};

// A device holding the binned training data.
class HistDevice {
 public:
  virtual ~HistDevice() = default;
  virtual std::string name() const = 0;
  // True if several sessions may run at the same time.
  virtual bool concurrent_sessions() const = 0;
  // Rows (null: all) and columns of the current boosting iteration; `batch_id`
  // changes whenever they do.
  virtual void SetBatch(std::uint64_t batch_id, const intp* rows, intp n_rows, const intp* cols,
                        intp n_cols) = 0;
  virtual std::unique_ptr<HistSession> NewSession(int n_threads) = 0;
};

// The CPU device.
std::unique_ptr<HistDevice> MakeCpuHistDevice(const BinnedMatrix* binned);

#if defined(NGB_USE_CUDA) || defined(NGB_USE_HIP)
// GPU number `ordinal` (CUDA or ROCm/HIP, whichever this build has).
std::unique_ptr<HistDevice> MakeGpuHistDevice(int ordinal, const BinnedMatrix* binned);
#endif
#if defined(NGB_USE_MLX)
// The Apple GPU, through MLX.
std::unique_ptr<HistDevice> MakeMlxHistDevice(const BinnedMatrix* binned);
#endif

}  // namespace ngb
