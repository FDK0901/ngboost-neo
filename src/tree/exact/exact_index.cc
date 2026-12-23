#include "tree/exact/exact_index.h"

#include <algorithm>
#include <limits>
#include <numeric>

#include "core/parallel.h"

namespace ngb {

ExactIndex ExactIndex::Build(const float* const* cols, intp n, intp p, int n_threads) {
  ExactIndex index;
  index.n = n;
  index.p = p;
  index.distinct.assign(static_cast<size_t>(p), 0);
  index.order.resize(static_cast<size_t>(p));
  if (n < 2 || n > static_cast<intp>(std::numeric_limits<std::uint32_t>::max())) return index;
  ParallelTasks(p, n_threads, [&](intp f) {
    const float* col = cols[f];
    for (intp i = 0; i < n; i++)
      if (col[i] != col[i]) return;  // NaN: scikit-learn's own path handles it
    std::vector<std::uint32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0u);
    std::sort(idx.begin(), idx.end(),
              [col](std::uint32_t a, std::uint32_t b) { return col[a] < col[b]; });
    for (intp i = 1; i < n; i++)
      if (col[idx[static_cast<size_t>(i)]] == col[idx[static_cast<size_t>(i - 1)]]) return;
    index.distinct[static_cast<size_t>(f)] = 1;
    index.order[static_cast<size_t>(f)] = std::move(idx);
  });
  return index;
}

}  // namespace ngb
