// Manifold backed by a native DistKernel.
#pragma once

#include <memory>
#include <atomic>
#include <vector>

#include "boost/interfaces.h"
#include "dist/kernel.h"
#include "numerics/lapack.h"

namespace ngb {

// Targets of one dataset, for all its rows.
struct TargetStore {
  const double* y = nullptr;
  const std::int64_t* label = nullptr;
  const std::uint8_t* event = nullptr;
  intp y_dim = 1;
};

// The natural gradient step, shared with tests: solves metric[i] x = grad[i]
// row by row with the bound LAPACK, in place. Rows whose metric is exactly
// singular keep their gradient and are appended to `singular` (sorted).
// With exact == true the solves go through the BLAS / LAPACK that NumPy uses, so
// the result has NumPy's bits; otherwise through a self-contained solver that
// is faster and scales with threads.
void SolveRows(const double* metric, double* grad, intp n, intp k, int n_threads,
               std::vector<intp>* singular, bool exact = true);

// Score._natural_gradient: SolveRows, then np.linalg.pinv(metric) @ grad for the
// singular rows. Throws LinAlgError where NumPy does.
void NaturalGradient(const double* metric, double* grad, intp n, intp k, int n_threads,
                     bool exact = true);

class NativeManifold final : public Manifold {
 public:
  // exact: reproduce NumPy's linear algebra bit for bit (see SolveRows).
  NativeManifold(std::unique_ptr<DistKernel> kernel, int n_threads, bool exact = true)
      : kernel_(std::move(kernel)), n_threads_(n_threads), exact_(exact) {}

  void SetTargets(int token, const TargetStore& t);

  intp n_params() const override { return kernel_->n_params(); }
  double TotalScore(const DataRef& data, const RowSet& rows, const double* params,
                    const double* weights) override;
  void ScoreSums(const DataRef& data, const RowSet& rows, const double* params, const double* weights,
                 double* num, double* den) override;
  void Grad(const DataRef& data, const RowSet& rows, const double* params, bool natural,
            double* out) override;

  bool TakeFpError() override { return fp_error_.exchange(false); }

  const DistKernel& kernel() const { return *kernel_; }

 private:
  struct Gathered {
    Targets t;
    std::vector<double> y;
    std::vector<std::int64_t> label;
    std::vector<std::uint8_t> event;
  };
  // Targets aligned with `rows` (gathers when rows is a subset).
  void Gather(const DataRef& data, const RowSet& rows, Gathered* g) const;

  // OpenBLAS serialises concurrent small calls: kernels that make them run on
  // one thread there.
  int KernelThreads() const {
    return kernel_->uses_blas() && !lapack::ParallelCallsScale() ? 1 : n_threads_;
  }

  // Runs f(b, e) over the rows in parallel and notes floating-point errors.
  template <class F>
  void Rows(intp n, int threads, F&& f);

  std::unique_ptr<DistKernel> kernel_;
  std::atomic<bool> fp_error_{false};
  int n_threads_;
  bool exact_;
  std::vector<TargetStore> targets_;  // indexed by DataRef::token
};

}  // namespace ngb
