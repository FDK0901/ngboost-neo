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
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "dist/kernel.h"
#include "ngb/config.h"
#include "tree/hist/binning.h"
#include "tree/tree_model.h"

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

  // ---- sessions whose targets already live on the device (DeviceTrainer) ----
  // The host then never touches per-row data: the session quantises the
  // targets itself and reports the totals the host needs.
  virtual bool device_targets() const { return false; }
  virtual bool device_weighted() const { return false; }
  // Largest |weight * target|, |weight| and |weight * target^2| over the rows.
  virtual void MaxAbs(double*, double*, double*) {}
  // Quantises with these binary exponents; every row starts in node 0.
  // Returns the totals over rows with non-zero weight.
  struct Totals {
    std::int64_t qg = 0, qw = 0, cnt = 0, q2 = 0;  // q2: quantised weight * target^2
  };
  virtual Totals Quantise(int, int, int) { return {}; }
  // ApplySplits, then the quantised sum of weight * target^2 of each new node
  // (node first_child + c for c in [0, n_children)).
  virtual void ApplySplitsSumSquares(const HistSplit*, intp, std::int32_t, intp, std::int64_t*) {}
};

// The host's gradients of some rows: (rows or null for all, their number, their
// n x K parameters, natural?, n x K out).
using HostGradient = std::function<void(const intp*, intp, const double*, bool, double*)>;
// The host's sum of weight * score over some rows: (rows or null for all, their
// number, their n x K parameters).
using HostScoreSum = std::function<double(const intp*, intp, const double*)>;

// Keeps the parameters of every row, their gradients and the line search on a
// device, so that a boosting iteration needs no per-row work on the host. It
// works on the rows of the device's current batch (HistDevice::SetBatch): the
// score, the gradients, the trees and the line search use those rows, and the
// update at the end of an iteration reaches every row of the data.
class DeviceTrainer {
 public:
  virtual ~DeviceTrainer() = default;
  virtual intp n_params() const = 0;
  // Sum over the batch rows of weight * score at (parameters - scale *
  // projection); scale == 0 is the score at the current parameters.
  virtual double ScoreSum(double scale) = 0;
  // Gradients (natural or plain) of the batch rows at the current parameters.
  // False if any is not finite.
  virtual bool Gradients(bool natural) = 0;
  // A session whose targets are gradient column j.
  virtual std::unique_ptr<HistSession> TreeSession(intp j) = 0;
  // projection[:, j] = value of the node of each batch row, after the tree of
  // that session has been grown.
  virtual void SetProjection(intp j, const Tree& tree) = 0;
  // Sum over the batch rows of the Euclidean norm of the gradient rows (0) or
  // projection rows (1).
  virtual double RowNormSum(int which) = 0;
  // parameters -= step * (the trees' predictions), for every row of the data.
  virtual void Step(double step) = 0;
  // How many gradient steps the host computed (exactly singular metrics, or
  // values outside the device's floating-point range).
  virtual intp host_gradient_steps() const { return 0; }
  // How often a result of the device failed its self-check and was recomputed.
  virtual intp gpu_repeats() const { return 0; }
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
  // A trainer for this distribution and score over the n rows of the data
  // (the targets, w and the n x K parameters are copied to the device), or
  // null when the device cannot run it: the caller then keeps those steps on
  // the host. `host_gradient` is the host's gradient routine; a trainer calls
  // it for the rare step in which a metric is exactly singular.
  virtual std::unique_ptr<DeviceTrainer> NewTrainer(const KernelSpec& /*spec*/, intp /*n*/,
                                                    const Targets& /*targets*/, const double* /*w*/,
                                                    const double* /*params*/, HostGradient /*host_gradient*/,
                                                    HostScoreSum /*host_score*/) {
    return nullptr;
  }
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
