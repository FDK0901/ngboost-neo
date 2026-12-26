// Quantile binning for the histogram tree builders.
//
// Every feature is cut into at most 255 value bins plus one bin for missing
// values, so a row needs one byte per feature. A cut is a float32 value c with
// the rule "x <= c goes left", which is also how a fitted tree routes raw
// values, so training on bins and predicting on raw data agree exactly.
#pragma once

#include <cstdint>
#include <vector>

#include "ngb/config.h"

namespace ngb {

class Communicator;
struct SparseMatrix;

constexpr int kMissingBin = 255;   // bin index of NaN
constexpr int kBinSlots = 256;     // histogram slots per feature

struct BinnedMatrix {
  intp n = 0;
  intp p = 0;
  std::vector<std::uint8_t> data;          // column-major, n * p
  std::vector<const std::uint8_t*> cols;   // p column pointers
  // cuts[f][b] is the upper edge of value bin b of feature f (ascending);
  // feature f has cuts[f].size() + 1 value bins.
  std::vector<std::vector<float>> cuts;

  int n_value_bins(intp f) const { return static_cast<int>(cuts[static_cast<size_t>(f)].size()) + 1; }

  // cols[f] are float32 feature columns of n rows; max_bin is the user's cap on
  // the number of bins per feature (values above 255 are treated as 255).
  // With a communicator the cuts are computed from the rows of all workers
  // (rank 0 merges every worker's sample and broadcasts the cuts), so all
  // workers bin alike; up to 2**20 rows in total the cuts equal those of a
  // single process holding all the data.
  static BinnedMatrix Build(const float* const* cols, intp n, intp p, int max_bin, int n_threads,
                            Communicator* comm = nullptr);
  // The same from sparse columns (entries that are not stored are zeros). The
  // values are never laid out as a dense matrix: one column at a time.
  static BinnedMatrix Build(const SparseMatrix& x, int max_bin, int n_threads, Communicator* comm = nullptr);
};

}  // namespace ngb
