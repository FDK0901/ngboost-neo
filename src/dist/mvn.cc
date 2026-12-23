// Multivariate normal with a log score: ngboost/distns/multivariate_normal.py.
//
// The parameters are the p means followed by the lower triangle of L (in
// np.tril_indices order, the diagonal through exp(.) + 1e-6), where the
// precision matrix is L L^T. The reference evaluates these formulas with
// batched NumPy matrix products; this kernel evaluates the same formulas with
// its own arithmetic (dist/rows.h has the form for up to 5 dimensions that the
// GPU shares; this one serves more), so it agrees to rounding, not bit for bit. It is used by
// the histogram mode only; the exact mode keeps calling the Python class.
#include <cmath>
#include <vector>

#include "dist/kernel.h"
#include "dist/kernels_decl.h"
#include "dist/scipy_compat.h"
#include "numerics/npmath.h"

namespace ngb {
namespace {

class MvnLogScore final : public DistKernel {
 public:
  explicit MvnLogScore(intp p) : p_(p), k_(p * (p + 3) / 2) {
    for (intp r = 0; r < p; r++)
      for (intp c = 0; c <= r; c++) {
        row_.push_back(r);
        col_.push_back(c);
      }
    constant_ = -static_cast<double>(p) / 2 * npmath::Log(2 * sp::kPi);
  }
  intp n_params() const override { return k_; }

  void Score(const double* prm, const Targets& t, intp n, double* out) const override {
    const intp p = p_;
    std::vector<double> L(static_cast<size_t>(p * p)), diff(static_cast<size_t>(p)), eta(static_cast<size_t>(p));
    for (intp i = 0; i < n; i++) {
      Summaries(prm + i * k_, t.y + i * p, L.data(), diff.data(), eta.data());
      double s = 0.0, logdet = 0.0;
      for (intp j = 0; j < p; j++) {
        s += eta[static_cast<size_t>(j)] * eta[static_cast<size_t>(j)];
        logdet += npmath::Log(L[static_cast<size_t>(j * p + j)]);
      }
      out[i] = -(-0.5 * s + logdet + constant_);
    }
  }

  void DScore(const double* prm, const Targets& t, intp n, double* out) const override {
    const intp p = p_;
    std::vector<double> L(static_cast<size_t>(p * p)), diff(static_cast<size_t>(p)), eta(static_cast<size_t>(p));
    for (intp i = 0; i < n; i++) {
      double* g = out + i * k_;
      Summaries(prm + i * k_, t.y + i * p, L.data(), diff.data(), eta.data());
      for (intp a = 0; a < p; a++) {  // L eta
        double acc = 0.0;
        for (intp j = 0; j <= a; j++) acc += L[static_cast<size_t>(a * p + j)] * eta[static_cast<size_t>(j)];
        g[a] = acc;
      }
      for (size_t idx = 0; idx < row_.size(); idx++) {
        const intp r = row_[idx], c = col_[idx];
        if (r == c) {
          g[p + static_cast<intp>(idx)] = diff[static_cast<size_t>(r)] * eta[static_cast<size_t>(r)] * L[static_cast<size_t>(r * p + r)] - 1;
        } else {
          g[p + static_cast<intp>(idx)] = eta[static_cast<size_t>(c)] * diff[static_cast<size_t>(r)];
        }
      }
    }
  }

  void Metric(const double* prm, intp n, double* out) const override {
    const intp p = p_, k = k_;
    std::vector<double> L(static_cast<size_t>(p * p)), Li(static_cast<size_t>(p * p)), cov(static_cast<size_t>(p * p)),
        cov_sum_diag(static_cast<size_t>(p));
    for (intp i = 0; i < n; i++) {
      double* fi = out + i * k * k;
      BuildL(prm + i * k, L.data());
      for (intp a = 0; a < k * k; a++) fi[a] = 0.0;
      for (intp a = 0; a < k; a++) fi[a * k + a] = 1.0;
      // location block: L L^T
      for (intp a = 0; a < p; a++)
        for (intp b = 0; b < p; b++) {
          double acc = 0.0;
          const intp m = a < b ? a : b;
          for (intp j = 0; j <= m; j++) acc += L[static_cast<size_t>(a * p + j)] * L[static_cast<size_t>(b * p + j)];
          fi[a * k + b] = acc;
        }
      // cov = (L L^T)^-1 = L^-T L^-1
      for (intp a = 0; a < p * p; a++) Li[static_cast<size_t>(a)] = 0.0;
      for (intp c = 0; c < p; c++) {
        Li[static_cast<size_t>(c * p + c)] = 1.0 / L[static_cast<size_t>(c * p + c)];
        for (intp r = c + 1; r < p; r++) {
          double acc = 0.0;
          for (intp j = c; j < r; j++) acc += L[static_cast<size_t>(r * p + j)] * Li[static_cast<size_t>(j * p + c)];
          Li[static_cast<size_t>(r * p + c)] = -acc / L[static_cast<size_t>(r * p + r)];
        }
      }
      for (intp a = 0; a < p; a++)
        for (intp b = 0; b < p; b++) {
          double acc = 0.0;
          for (intp j = (a > b ? a : b); j < p; j++) acc += Li[static_cast<size_t>(j * p + a)] * Li[static_cast<size_t>(j * p + b)];
          cov[static_cast<size_t>(a * p + b)] = acc;
        }
      // diagonal of L^T cov
      for (intp a = 0; a < p; a++) {
        double acc = 0.0;
        for (intp m = a; m < p; m++) acc += L[static_cast<size_t>(m * p + a)] * cov[static_cast<size_t>(m * p + a)];
        cov_sum_diag[static_cast<size_t>(a)] = acc;
      }
      // scale block
      auto vc = [&](size_t a, size_t b) -> double& { return fi[(p + static_cast<intp>(a)) * k + p + static_cast<intp>(b)]; };
      for (size_t d = 0; d < row_.size(); d++) {
        if (row_[d] != col_[d]) continue;
        const intp ii = row_[d];
        const double lii = L[static_cast<size_t>(ii * p + ii)];
        vc(d, d) = lii * lii * cov[static_cast<size_t>(ii * p + ii)] + cov_sum_diag[static_cast<size_t>(ii)] * lii;
        for (size_t o = 0; o < row_.size(); o++) {
          if (row_[o] == col_[o]) continue;
          if (col_[o] == ii) {
            const double v = cov[static_cast<size_t>(row_[o] * p + ii)] * lii;
            vc(d, o) = v;
            vc(o, d) = v;
          }
        }
      }
      for (size_t o1 = 0; o1 < row_.size(); o1++) {
        if (row_[o1] == col_[o1]) continue;
        for (size_t o2 = 0; o2 < row_.size(); o2++) {
          if (row_[o2] == col_[o2]) continue;
          if (col_[o1] == col_[o2]) {
            const double v = cov[static_cast<size_t>(row_[o2] * p + row_[o1])];
            vc(o1, o2) = v;
            vc(o2, o1) = v;
          }
        }
      }
    }
  }

 private:
  void BuildL(const double* prm, double* L) const {
    const intp p = p_;
    for (intp a = 0; a < p * p; a++) L[a] = 0.0;
    for (size_t idx = 0; idx < row_.size(); idx++) {
      const double v = prm[p + static_cast<intp>(idx)];
      L[row_[idx] * p + col_[idx]] = row_[idx] == col_[idx] ? npmath::Exp(v) + 1e-6 : v;
    }
  }
  // diff = loc - y, eta = L^T diff
  void Summaries(const double* prm, const double* y, double* L, double* diff, double* eta) const {
    const intp p = p_;
    BuildL(prm, L);
    for (intp a = 0; a < p; a++) diff[a] = prm[a] - y[a];
    for (intp j = 0; j < p; j++) {
      double acc = 0.0;
      for (intp a = j; a < p; a++) acc += L[a * p + j] * diff[a];
      eta[j] = acc;
    }
  }

  intp p_, k_;
  std::vector<intp> row_, col_;
  double constant_;
};

}  // namespace

std::unique_ptr<DistKernel> MakeMvnKernel(const KernelSpec& spec) {
  if (spec.dist == "MVN" && spec.score == "LogScore" && !spec.censored && spec.size >= 1 && spec.size <= 16)
    return std::make_unique<MvnLogScore>(spec.size);
  return nullptr;
}

}  // namespace ngb
