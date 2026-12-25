// Multivariate normal with a log score, bit for bit as the reference computes
// it (ngboost/distns/multivariate_normal.py), for the exact mode.
//
// The reference works on stacks of p x p matrices with np.matmul and
// np.linalg.inv. NumPy hands each matrix of a stack to BLAS / LAPACK, and which
// routine it calls, with which arguments, follows from the operands' shapes and
// strides (numpy/_core/src/umath/matmul.c.src). Those calls, for C-ordered
// stacks L, diff and cov:
//     L @ L^T        syrk(RowMajor, Upper, NoTrans), upper triangle mirrored
//     L^T @ diff     gemv(RowMajor, Trans)
//     eta @ L^T      gemv(ColMajor, Trans)
//     L^T @ cov      gemm(RowMajor, Trans, NoTrans)
//     inv(A)         gesv(A, identity)
// and 0.0 + dot(...) for all products when p == 1. The kernel is used only
// after it has reproduced the Python class on probe rows
// (python/ngboost_neo/distns/_generated.py).
#include <cmath>
#include <vector>

#include "dist/kernel.h"
#include "dist/kernels_decl.h"
#include "dist/scipy_compat.h"
#include "numerics/lapack.h"
#include "numerics/npmath.h"
#include "numerics/reduce.h"

namespace ngb {
namespace {

class MvnExactLogScore final : public DistKernel {
 public:
  explicit MvnExactLogScore(intp p) : p_(p), k_(p * (p + 3) / 2) {
    for (intp r = 0; r < p; r++)
      for (intp c = 0; c <= r; c++) {
        row_.push_back(r);
        col_.push_back(c);
      }
  }
  intp n_params() const override { return k_; }
  bool uses_blas() const override { return true; }

  void Score(const double* prm, const Targets& t, intp n, double* out) const override {
    const size_t p = static_cast<size_t>(p_);
    const double pdf_constant = -static_cast<double>(p_) / 2 * npmath::Log(2 * sp::kPi);
    std::vector<double> L(p * p), diff(p), eta(p), a(p), b(p);
    for (intp i = 0; i < n; i++) {
      Summaries(prm + i * k_, t.y + i * p_, L.data(), diff.data(), eta.data());
      for (size_t j = 0; j < p; j++) {
        a[j] = eta[j] * eta[j];
        b[j] = npmath::Log(L[j * p + j]);
      }
      const double p1 = -0.5 * NpSum(a.data(), p_), p2 = NpSum(b.data(), p_);
      out[i] = -(p1 + p2 + pdf_constant);
    }
  }

  void DScore(const double* prm, const Targets& t, intp n, double* out) const override {
    const size_t p = static_cast<size_t>(p_);
    std::vector<double> L(p * p), diff(p), eta(p);
    for (intp i = 0; i < n; i++) {
      double* g = out + i * k_;
      Summaries(prm + i * k_, t.y + i * p_, L.data(), diff.data(), eta.data());
      if (p == 1) {
        g[0] = 0.0 + lapack::Dot(1, eta.data(), L.data());
      } else {
        lapack::GemvTrans(/*row_major=*/false, p_, L.data(), eta.data(), g);
      }
      for (size_t q = 0; q < row_.size(); q++) {
        const size_t r = static_cast<size_t>(row_[q]), c = static_cast<size_t>(col_[q]);
        g[p + q] = r == c ? diff[r] * eta[r] * L[r * p + r] - 1 : eta[c] * diff[r];
      }
    }
  }

  void Metric(const double* prm, intp n, double* out) const override {
    const size_t p = static_cast<size_t>(p_), k = static_cast<size_t>(k_);
    std::vector<double> L(p * p), prec(p * p), cov(p * p), cov_sum(p * p), lu(p * p), rhs(p * p);
    std::vector<intp> piv(p);
    for (intp i = 0; i < n; i++) {
      double* fi = out + static_cast<size_t>(i) * k * k;
      BuildL(prm + i * k_, L.data());
      if (p == 1) {
        prec[0] = 0.0 + lapack::Dot(1, L.data(), L.data());
      } else {
        lapack::SyrkMirrored(p_, L.data(), prec.data());
      }
      // np.linalg.inv: column-major copies in and out
      for (size_t r = 0; r < p; r++)
        for (size_t c = 0; c < p; c++) {
          lu[r + c * p] = prec[r * p + c];
          rhs[r + c * p] = r == c ? 1.0 : 0.0;
        }
      if (lapack::GesvMany(p_, p_, lu.data(), rhs.data(), piv.data()) != 0) throw LinAlgError("Singular matrix");
      for (size_t r = 0; r < p; r++)
        for (size_t c = 0; c < p; c++) cov[r * p + c] = rhs[r + c * p];
      if (p == 1) {
        cov_sum[0] = 0.0 + lapack::Dot(1, L.data(), cov.data());
      } else {
        lapack::GemmTransNo(p_, L.data(), cov.data(), cov_sum.data());
      }
      for (size_t a = 0; a < k * k; a++) fi[a] = 0.0;
      for (size_t r = 0; r < p; r++)
        for (size_t c = 0; c < p; c++) fi[r * k + c] = prec[r * p + c];
      for (size_t a = 0; a < row_.size(); a++) {
        const size_t ra = static_cast<size_t>(row_[a]), c = static_cast<size_t>(col_[a]);
        const double lcc = L[c * p + c];
        for (size_t b = a; b < row_.size(); b++) {
          if (col_[b] != col_[a]) continue;
          const size_t rb = static_cast<size_t>(row_[b]);
          double v;
          if (ra != c) {
            v = cov[ra * p + rb];  // the reference writes [k, j] last with the earlier row first
          } else if (a == b) {
            v = (lcc * lcc) * cov[c * p + c] + cov_sum[c * p + c] * lcc;
          } else {
            v = cov[rb * p + c] * lcc;
          }
          fi[(p + a) * k + p + b] = v;
          fi[(p + b) * k + p + a] = v;
        }
      }
    }
  }

 private:
  void BuildL(const double* prm, double* L) const {
    const intp p = p_;
    for (intp a = 0; a < p * p; a++) L[a] = 0.0;
    for (size_t q = 0; q < row_.size(); q++) {
      const double v = prm[p + static_cast<intp>(q)];
      L[row_[q] * p + col_[q]] = row_[q] == col_[q] ? npmath::Exp(v) + 1e-6 : v;
    }
  }
  // diff = loc - y, eta = L^T diff
  void Summaries(const double* prm, const double* y, double* L, double* diff, double* eta) const {
    BuildL(prm, L);
    for (intp a = 0; a < p_; a++) diff[a] = prm[a] - y[a];
    if (p_ == 1) {
      eta[0] = 0.0 + lapack::Dot(1, L, diff);
    } else {
      lapack::GemvTrans(/*row_major=*/true, p_, L, diff, eta);
    }
  }

  intp p_, k_;
  std::vector<intp> row_, col_;
};

}  // namespace

std::unique_ptr<DistKernel> MakeMvnExactKernel(const KernelSpec& spec) {
  if (spec.dist == "MVNExact" && spec.score == "LogScore" && !spec.censored && spec.size >= 1 && spec.size <= 64)
    return std::make_unique<MvnExactLogScore>(spec.size);
  return nullptr;
}

}  // namespace ngb
