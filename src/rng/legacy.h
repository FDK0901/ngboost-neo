// The random variates of NumPy's legacy RandomState (np.random.normal, beta,
// binomial, ...), from the same stream and with the same bits.
//
// Ported from NumPy 2.5.5 (numpy/random/src/legacy/legacy-distributions.c and
// numpy/random/src/distributions/distributions.c), BSD-3-Clause, Copyright (c)
// 2005-2025 NumPy Developers. legacy.cc is compiled with the floating-point
// contraction of the NumPy wheels, as src/numerics/special.cc is for SciPy.
#pragma once

#include <cstdint>

#include "rng/mt19937.h"

namespace ngb {

class LegacyRandom {
 public:
  LegacyRandom() = default;
  explicit LegacyRandom(std::uint32_t seed) : bits(seed) {}

  MT19937 bits;
  // The second normal of a pair, kept for the next call.
  bool has_gauss = false;
  double gauss = 0.0;

  double Uniform() { return bits.NextDouble(); }
  double Gauss();
  double StandardExponential();
  double StandardGamma(double shape);
  double Normal(double loc, double scale);
  double Beta(double a, double b);
  std::int64_t Binomial(std::int64_t n, double p);
  std::int64_t Poisson(double lam);
  std::int64_t NegativeBinomial(double n, double p);

 private:
  std::int64_t BinomialInversion(std::int64_t n, double p);
  std::int64_t BinomialBtpe(std::int64_t n, double p);
};

}  // namespace ngb
