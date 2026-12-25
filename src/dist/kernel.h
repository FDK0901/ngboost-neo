// Native distribution kernels.
//
// A kernel is one (distribution, scoring rule) pair: the "manifold" NGBoost
// optimises over. It evaluates, for n rows at a time, the per-row score, its
// gradient with respect to the K internal parameters and the Riemannian metric.
// Every formula keeps the operation order of the Python reference
// (ngboost/distns/*.py) and of the scipy.stats routines it calls, so that the
// results are bit-identical on platforms where libm matches NumPy.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "ngb/config.h"

namespace ngb {

// Targets for n rows, aligned with the parameter rows passed alongside.
struct Targets {
  const double* y = nullptr;           // regression value or survival time; n * y_dim
  const std::int64_t* label = nullptr; // class index (classification)
  const std::uint8_t* event = nullptr; // 1 = event observed, 0 = censored (survival)
  intp y_dim = 1;
};

class DistKernel {
 public:
  virtual ~DistKernel() = default;
  virtual intp n_params() const = 0;
  // params is row-major (n x K).
  virtual void Score(const double* params, const Targets& t, intp n, double* out) const = 0;
  virtual void DScore(const double* params, const Targets& t, intp n, double* out) const = 0;
  // out is (n x K x K), row-major.
  virtual void Metric(const double* params, intp n, double* out) const = 0;
  // The natural gradient by a closed form, where the metric has one. False when
  // there is none, or when a row's metric is singular: the caller then solves
  // DScore against Metric. Equal to that to rounding, so not for the exact mode.
  virtual bool Natural(const double* /*params*/, const Targets& /*t*/, intp /*n*/, double* /*out*/) const {
    return false;
  }
  // Whether the kernel calls the bound BLAS (see lapack::ParallelCallsScale).
  virtual bool uses_blas() const { return false; }
};

struct KernelSpec {
  std::string dist;    // e.g. "Normal"
  std::string score;   // "LogScore" or "CRPScore"
  bool censored = false;  // survival form of the score (uses Targets::event)
  intp size = 0;       // K for Categorical, p for MultivariateNormal
  double param = 0.0;  // a class constant: fixed_df (TFixedDf...), max_df (T)
};

// Returns null when there is no native kernel for the pair.
std::unique_ptr<DistKernel> MakeKernel(const KernelSpec& spec);

}  // namespace ngb
