// NumPy-compatible reductions.
//
// PairwiseSum is NumPy's DOUBLE_pairwise_sum (numpy/_core/src/umath/
// loops_utils.h.src, NumPy 2.5.5, BSD-3-Clause, Copyright (c) 2005-2025 NumPy
// Developers). np.add.reduce over a contiguous run of float64 calls it once for
// the whole run, so np.sum / np.mean / np.average are reproduced by these helpers.
#pragma once

#include "ngb/config.h"

namespace ngb {

constexpr intp kPairwiseBlock = 128;

inline double PairwiseSum(const double* a, intp n, intp stride = 1) {
  if (n < 8) {
    // Start with -0 so that summing only -0 returns -0.
    double res = -0.0;
    for (intp i = 0; i < n; i++) res += a[i * stride];
    return res;
  } else if (n <= kPairwiseBlock) {
    double r[8], res;
    r[0] = a[0 * stride];
    r[1] = a[1 * stride];
    r[2] = a[2 * stride];
    r[3] = a[3 * stride];
    r[4] = a[4 * stride];
    r[5] = a[5 * stride];
    r[6] = a[6 * stride];
    r[7] = a[7 * stride];
    intp i;
    for (i = 8; i < n - (n % 8); i += 8) {
      r[0] += a[(i + 0) * stride];
      r[1] += a[(i + 1) * stride];
      r[2] += a[(i + 2) * stride];
      r[3] += a[(i + 3) * stride];
      r[4] += a[(i + 4) * stride];
      r[5] += a[(i + 5) * stride];
      r[6] += a[(i + 6) * stride];
      r[7] += a[(i + 7) * stride];
    }
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i * stride];
    return res;
  } else {
    intp n2 = n / 2;
    n2 -= n2 % 8;
    return PairwiseSum(a, n2, stride) + PairwiseSum(a + n2 * stride, n - n2, stride);
  }
}

// np.sum(a) for a contiguous float64 vector: the reduction starts from 0.0.
inline double NpSum(const double* a, intp n) { return 0.0 + PairwiseSum(a, n); }

// np.mean(a)
inline double NpMean(const double* a, intp n) { return NpSum(a, n) / static_cast<double>(n); }

}  // namespace ngb
