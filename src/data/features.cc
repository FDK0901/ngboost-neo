#include "data/features.h"

#include <cmath>

#include "core/parallel.h"

namespace ngb {

FeatureMatrix FeatureMatrix::FromRowMajor(const float* x, intp n, intp p, int n_threads) {
  FeatureMatrix m;
  m.n = n;
  m.p = p;
  m.data.resize(static_cast<size_t>(n * p));
  m.cols.resize(static_cast<size_t>(p));
  m.col_has_nan.assign(static_cast<size_t>(p), 0);
  std::vector<std::uint8_t> unsafe(static_cast<size_t>(p), 0);
  for (intp f = 0; f < p; f++) m.cols[static_cast<size_t>(f)] = m.data.data() + f * n;
  ParallelFor(p, n_threads, 1, [&](intp fb, intp fe) {
    for (intp f = fb; f < fe; f++) {
      float* dst = m.data.data() + f * n;
      bool has_nan = false, bad = false;
      for (intp i = 0; i < n; i++) {
        float v = x[i * p + f];
        dst[i] = v;
        if (v != v) {
          has_nan = true;
        } else if (std::fabs(v) > 1e25f) {
          bad = true;  // includes +-inf produced by overflow
        }
      }
      m.col_has_nan[static_cast<size_t>(f)] = has_nan ? 1 : 0;
      unsafe[static_cast<size_t>(f)] = bad ? 1 : 0;
    }
  });
  for (intp f = 0; f < p; f++) {
    if (m.col_has_nan[static_cast<size_t>(f)]) m.any_nan = true;
    if (unsafe[static_cast<size_t>(f)]) m.exact_safe = false;
  }
  return m;
}

const ExactIndex& FeatureMatrix::EnsureExactIndex(int n_threads) const {
  std::lock_guard<std::mutex> lock(*exact_index_mutex_);
  if (!exact_index_) {
    exact_index_ = std::make_shared<ExactIndex>(ExactIndex::Build(cols.data(), n, p, n_threads));
  }
  return *exact_index_;
}

const BinnedMatrix& FeatureMatrix::EnsureBinned(int max_bin, int n_threads, Communicator* comm) const {
  std::lock_guard<std::mutex> lock(*exact_index_mutex_);
  // In a distributed run the cuts depend on the other workers' data: rebuild.
  if (!binned_ || binned_max_bin_ != max_bin || comm != nullptr) {
    binned_ = std::make_shared<BinnedMatrix>(BinnedMatrix::Build(cols.data(), n, p, max_bin, n_threads, comm));
    binned_max_bin_ = max_bin;
  }
  return *binned_;
}

}  // namespace ngb
