// The distributions by name, for programs without Python: their parameters,
// mean, density, distribution function, quantiles and samples. The formulas are
// those of the scipy.stats distributions behind ngboost/distns/*.py.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "dist/kernel.h"
#include "rng/legacy.h"

namespace ngb {
namespace api {

// What identifies a built-in distribution.
struct DistSpec {
  std::string name = "Normal";      // as in ngboost.distns
  std::string score = "LogScore";   // or "CRPScore"
  intp size = 0;                    // classes, trials or dimensions, where they apply (0: from the targets)
  double fixed_df = 3.0;            // TFixedDf, TFixedDfFixedVar
  double max_df = 1000.0;           // T
  double init_df = 3.0;             // T
};

enum class TargetKind { kReal, kLabel, kVector };

TargetKind KindOf(const DistSpec& d);
intp Classes(const DistSpec& d);  // 0 for regression
bool Censored(const DistSpec& d);  // accepts right-censored targets
// Throws std::invalid_argument for an unknown name, score or size.
KernelSpec ToKernelSpec(const DistSpec& d, bool exact);
std::vector<std::string> DistributionNames();

// Functions of the internal parameters `p` (n x K, row-major). They throw
// std::invalid_argument where the distribution has no such function.
void Mean(const DistSpec& d, const double* p, intp n, double* out);             // n x dimensions
void ClassProbabilities(const DistSpec& d, const double* p, intp n, double* out);  // n x classes
void Cdf(const DistSpec& d, const double* p, const double* y, intp n, double* out);
void Quantile(const DistSpec& d, const double* p, const double* q, intp n, double* out);
void Sample(const DistSpec& d, const double* p, intp n, LegacyRandom* rng, double* out);  // n x dimensions

}  // namespace api
}  // namespace ngb
