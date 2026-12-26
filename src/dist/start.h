// The starting point of a fit: Dist.fit(Y) of every distribution, that is, the
// parameters that describe the targets without any features.
#pragma once

#include <vector>

#include "dist/kernel.h"

namespace ngb {

struct StartingFit {
  std::vector<double> params;  // the internal parameters, one per n_params
  // True when the numbers are the reference's bits. Beta, NegativeBinomial,
  // Poisson and MVN reach the same optimum by another route: the reference calls
  // MINPACK, L-BFGS-B and LAPACK for them, whose last digits differ.
  bool exact = true;
  // An overflow, a division by zero or an invalid operation happened on the way
  // (NumPy would have warned).
  bool fp_error = false;
};

// `spec` is the kernel's (for T, `param` is the class's max_df; `start_df` its
// init_df). Throws std::invalid_argument for targets the distribution cannot
// describe, or when the search fails.
StartingFit FitMarginal(const KernelSpec& spec, const Targets& t, intp n, int n_threads, double start_df = 3.0);

}  // namespace ngb
