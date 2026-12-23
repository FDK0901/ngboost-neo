// Feature storage shared by the tree builders: float32, column-major.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "ngb/config.h"
#include "tree/exact/exact_index.h"
#include "tree/hist/binning.h"

namespace ngb {

struct FeatureMatrix {
  intp n = 0;
  intp p = 0;
  std::vector<float> data;               // column-major, n * p
  std::vector<const float*> cols;        // p column pointers
  std::vector<std::uint8_t> col_has_nan; // per column
  bool any_nan = false;
  // False when the float64 input cannot take the native exact-tree path with
  // scikit-learn's semantics: a finite value overflows float32 (scikit-learn
  // raises), or magnitudes are so large that its float32 column sums could
  // overflow while it looks for NaN. Such inputs go to scikit-learn itself.
  bool exact_safe = true;

  // Build from a row-major float32 matrix (n x p).
  static FeatureMatrix FromRowMajor(const float* x, intp n, intp p, int n_threads);

  // Presorted orders for the exact tree builder, computed on first use.
  const ExactIndex& EnsureExactIndex(int n_threads) const;
  // Quantile bins for the histogram tree builders, computed on first use.
  const BinnedMatrix& EnsureBinned(int max_bin, int n_threads, Communicator* comm = nullptr) const;

 private:
  mutable std::shared_ptr<ExactIndex> exact_index_;
  mutable std::shared_ptr<BinnedMatrix> binned_;
  mutable int binned_max_bin_ = 0;
  mutable std::shared_ptr<std::mutex> exact_index_mutex_ = std::make_shared<std::mutex>();
};

}  // namespace ngb
