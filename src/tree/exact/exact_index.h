// Per-dataset index used by the exact tree builder to avoid re-sorting.
//
// scikit-learn sorts every feature again at every node, with an unstable sort
// that starts from whatever order the previous feature left. For a feature
// whose values are all different (and not NaN) that sort has exactly one
// possible outcome, so it can be read off an order computed once. Such
// features are "distinct"; the builder scans them from this index, in parallel,
// and runs scikit-learn's own sort only for the others.
#pragma once

#include <cstdint>
#include <vector>

#include "ngb/config.h"

namespace ngb {

struct ExactIndex {
  intp n = 0;
  intp p = 0;
  // distinct[f] != 0: feature f has no NaN and no two equal float32 values.
  std::vector<std::uint8_t> distinct;
  // order[f]: row indices sorted by feature f (ascending); empty unless distinct.
  std::vector<std::vector<std::uint32_t>> order;

  static ExactIndex Build(const float* const* cols, intp n, intp p, int n_threads);
};

}  // namespace ngb
