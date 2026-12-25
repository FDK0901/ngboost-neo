#include "numerics/lapack.h"

#include <cmath>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace ngb {
namespace lapack {

namespace {

using GesvIlp64 = void (*)(const std::int64_t* n, const std::int64_t* nrhs, double* a,
                           const std::int64_t* lda, std::int64_t* ipiv, double* b,
                           const std::int64_t* ldb, std::int64_t* info);
using GesvLp64 = void (*)(const std::int32_t* n, const std::int32_t* nrhs, double* a,
                          const std::int32_t* lda, std::int32_t* ipiv, double* b,
                          const std::int32_t* ldb, std::int32_t* info);

#if defined(__APPLE__)
extern "C" void ngb_accelerate_dgesv(const std::int64_t* n, const std::int64_t* nrhs, double* a,
                                     const std::int64_t* lda, std::int64_t* ipiv, double* b,
                                     const std::int64_t* ldb, std::int64_t* info)
    __asm("_dgesv$NEWLAPACK$ILP64");
GesvIlp64 g_gesv64 = &ngb_accelerate_dgesv;
std::string g_name = "accelerate";
#else
GesvIlp64 g_gesv64 = nullptr;
std::string g_name = "generic";
#endif
GesvLp64 g_gesv32 = nullptr;

}  // namespace

intp GenericGesv(intp n, double* a, double* b, intp* ipiv) {
  // dgetf2-style LU with partial pivoting, then forward/back substitution.
  intp info = 0;
  for (intp j = 0; j < n; j++) {
    intp jp = j;
    double best = std::fabs(a[j + j * n]);
    for (intp i = j + 1; i < n; i++) {
      double v = std::fabs(a[i + j * n]);
      if (v > best) {
        best = v;
        jp = i;
      }
    }
    ipiv[j] = jp;
    if (a[jp + j * n] != 0.0) {
      if (jp != j) {
        for (intp c = 0; c < n; c++) {
          double t = a[j + c * n];
          a[j + c * n] = a[jp + c * n];
          a[jp + c * n] = t;
        }
      }
      double r = 1.0 / a[j + j * n];
      for (intp i = j + 1; i < n; i++) a[i + j * n] *= r;
    } else if (info == 0) {
      info = j + 1;
    }
    for (intp c = j + 1; c < n; c++) {
      double ajc = a[j + c * n];
      for (intp i = j + 1; i < n; i++) a[i + c * n] -= a[i + j * n] * ajc;
    }
  }
  if (info != 0) return info;
  for (intp j = 0; j < n; j++) {
    if (ipiv[j] != j) {
      double t = b[j];
      b[j] = b[ipiv[j]];
      b[ipiv[j]] = t;
    }
  }
  for (intp j = 0; j < n; j++) {
    for (intp i = j + 1; i < n; i++) b[i] -= b[j] * a[i + j * n];
  }
  for (intp j = n - 1; j >= 0; j--) {
    b[j] = b[j] / a[j + j * n];
    for (intp i = 0; i < j; i++) b[i] -= b[j] * a[i + j * n];
  }
  return 0;
}

intp GesvMany(intp n, intp n_rhs, double* a, double* b, intp* ipiv) {
  if (g_gesv64 != nullptr) {
    std::int64_t n64 = n, nrhs = n_rhs, lda = n > 1 ? n : 1, info = 0;
    g_gesv64(&n64, &nrhs, a, &lda, reinterpret_cast<std::int64_t*>(ipiv), b, &lda, &info);
    return static_cast<intp>(info);
  }
  if (g_gesv32 != nullptr) {
    std::int32_t n32 = static_cast<std::int32_t>(n), nrhs = static_cast<std::int32_t>(n_rhs), lda = n32 > 1 ? n32 : 1, info = 0;
    std::int32_t piv[64];
    std::vector<std::int32_t> big;
    std::int32_t* p = piv;
    if (n > 64) {
      big.resize(static_cast<size_t>(n));
      p = big.data();
    }
    g_gesv32(&n32, &nrhs, a, &lda, p, b, &lda, &info);
    return static_cast<intp>(info);
  }
  std::vector<double> lu(static_cast<size_t>(n * n));
  for (intp c = 0; c < n_rhs; c++) {
    lu.assign(a, a + n * n);
    const intp info = GenericGesv(n, lu.data(), b + c * n, ipiv);
    if (info != 0) return info;
  }
  return 0;
}

intp Gesv(intp n, double* a, double* b, intp* ipiv) { return GesvMany(n, 1, a, b, ipiv); }

namespace {

constexpr int kRowMajor = 101, kColMajor = 102, kNoTrans = 111, kTrans = 112, kUpper = 121;

#if defined(__APPLE__)
// Accelerate, ILP64 interface: the routines NumPy's macOS wheels call.
extern "C" {
void ngb_acc_dgesdd(const char* jobz, const std::int64_t* m, const std::int64_t* n, double* a,
                    const std::int64_t* lda, double* s, double* u, const std::int64_t* ldu,
                    double* vt, const std::int64_t* ldvt, double* work, const std::int64_t* lwork,
                    std::int64_t* iwork, std::int64_t* info) __asm("_dgesdd$NEWLAPACK$ILP64");
void ngb_acc_dgemm(int order, int transa, int transb, std::int64_t m, std::int64_t n,
                   std::int64_t k, double alpha, const double* a, std::int64_t lda,
                   const double* b, std::int64_t ldb, double beta, double* c, std::int64_t ldc)
    __asm("_cblas_dgemm$NEWLAPACK$ILP64");
void ngb_acc_dgemv(int order, int trans, std::int64_t m, std::int64_t n, double alpha,
                   const double* a, std::int64_t lda, const double* x, std::int64_t incx,
                   double beta, double* y, std::int64_t incy) __asm("_cblas_dgemv$NEWLAPACK$ILP64");
void ngb_acc_dsyrk(int order, int uplo, int trans, std::int64_t n, std::int64_t k, double alpha,
                   const double* a, std::int64_t lda, double beta, double* c, std::int64_t ldc)
    __asm("_cblas_dsyrk$NEWLAPACK$ILP64");
double ngb_acc_ddot(std::int64_t n, const double* x, std::int64_t incx, const double* y,
                    std::int64_t incy) __asm("_cblas_ddot$NEWLAPACK$ILP64");
}
#endif

// The other routines of the pseudo-inverse path, bound at run time to the
// library NumPy has loaded (ILP64 or LP64 integers).
template <class Int>
struct BoundApi {
  void (*gesdd)(const char*, const Int*, const Int*, double*, const Int*, double*, double*,
                const Int*, double*, const Int*, double*, const Int*, Int*, Int*) = nullptr;
  void (*gemm)(int, int, int, Int, Int, Int, double, const double*, Int, const double*, Int,
               double, double*, Int) = nullptr;
  void (*gemv)(int, int, Int, Int, double, const double*, Int, const double*, Int, double,
               double*, Int) = nullptr;
  double (*dot)(Int, const double*, Int, const double*, Int) = nullptr;
  void (*syrk)(int, int, int, Int, Int, double, const double*, Int, double, double*, Int) = nullptr;
  bool complete() const { return gesdd && gemm && gemv && dot && syrk; }
};
[[maybe_unused]] BoundApi<std::int64_t> g_api64;
[[maybe_unused]] BoundApi<std::int32_t> g_api32;

template <class Int>
intp BoundThinSvd(const BoundApi<Int>& api, intp k, double* a, double* s, double* u, double* vt) {
  Int n = static_cast<Int>(k), ld = n > 1 ? n : 1, info = 0, lwork = -1;
  char jobz = 'S';
  std::vector<Int> iwork(static_cast<size_t>(8 * k));
  double query = 0.0;
  api.gesdd(&jobz, &n, &n, a, &ld, s, u, &ld, vt, &ld, &query, &lwork, iwork.data(), &info);
  if (info != 0) return static_cast<intp>(info);
  lwork = static_cast<Int>(query);
  if (lwork == 0) lwork = 1;
  std::vector<double> work(static_cast<size_t>(lwork));
  api.gesdd(&jobz, &n, &n, a, &ld, s, u, &ld, vt, &ld, work.data(), &lwork, iwork.data(), &info);
  return static_cast<intp>(info);
}

// One-sided Jacobi SVD of a k*k column-major matrix: a reference implementation,
// used when no library is bound and by the fast (non-bit-exact) mode.
intp JacobiThinSvd(intp k, double* a_colmajor, double* s, double* u, double* vt) {
  for (intp i = 0; i < k * k; i++) u[i] = a_colmajor[i];
  for (intp i = 0; i < k; i++)
    for (intp j = 0; j < k; j++) vt[i + j * k] = (i == j) ? 1.0 : 0.0;  // holds V, column-major
  for (int sweep = 0; sweep < 60; sweep++) {
    double off = 0.0;
    for (intp p = 0; p < k - 1; p++) {
      for (intp q = p + 1; q < k; q++) {
        double alpha = 0, beta = 0, gamma = 0;
        for (intp i = 0; i < k; i++) {
          alpha += u[i + p * k] * u[i + p * k];
          beta += u[i + q * k] * u[i + q * k];
          gamma += u[i + p * k] * u[i + q * k];
        }
        if (gamma == 0.0 || alpha == 0.0 || beta == 0.0) continue;
        off = std::fmax(off, std::fabs(gamma) / std::sqrt(alpha * beta));
        double zeta = (beta - alpha) / (2.0 * gamma);
        double tt = (zeta >= 0 ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
        double cs = 1.0 / std::sqrt(1.0 + tt * tt), sn = cs * tt;
        for (intp i = 0; i < k; i++) {
          double up = u[i + p * k], uq = u[i + q * k];
          u[i + p * k] = cs * up - sn * uq;
          u[i + q * k] = sn * up + cs * uq;
          double vp = vt[i + p * k], vq = vt[i + q * k];
          vt[i + p * k] = cs * vp - sn * vq;
          vt[i + q * k] = sn * vp + cs * vq;
        }
      }
    }
    if (off < 1e-15) break;
  }
  for (intp j = 0; j < k; j++) {
    double nrm = 0.0;
    for (intp i = 0; i < k; i++) nrm += u[i + j * k] * u[i + j * k];
    s[j] = std::sqrt(nrm);
    if (s[j] > 0)
      for (intp i = 0; i < k; i++) u[i + j * k] /= s[j];
  }
  // vt currently holds V (column-major); turn it into V^T.
  for (intp i = 0; i < k; i++)
    for (intp j = i + 1; j < k; j++) {
      double tmp = vt[i + j * k];
      vt[i + j * k] = vt[j + i * k];
      vt[j + i * k] = tmp;
    }
  return 0;
}

// Thin SVD a = u * diag(s) * vt of a k*k column-major matrix, as dgesdd('S')
// returns it (u and vt column-major). Returns LAPACK's info.
intp ThinSvd(intp k, double* a_colmajor, double* s, double* u, double* vt) {
#if defined(__APPLE__)
  std::int64_t n = k, ld = k > 1 ? k : 1, info = 0, lwork = -1;
  char jobz = 'S';
  std::vector<std::int64_t> iwork(static_cast<size_t>(8 * k));
  double query = 0.0;
  // NumPy sizes the workspace with a query call first.
  ngb_acc_dgesdd(&jobz, &n, &n, a_colmajor, &ld, s, u, &ld, vt, &ld, &query, &lwork, iwork.data(), &info);
  if (info != 0) return static_cast<intp>(info);
  lwork = static_cast<std::int64_t>(query);
  if (lwork == 0) lwork = 1;
  std::vector<double> work(static_cast<size_t>(lwork));
  ngb_acc_dgesdd(&jobz, &n, &n, a_colmajor, &ld, s, u, &ld, vt, &ld, work.data(), &lwork, iwork.data(), &info);
  return static_cast<intp>(info);
#else
  if (g_api64.complete()) return BoundThinSvd(g_api64, k, a_colmajor, s, u, vt);
  if (g_api32.complete()) return BoundThinSvd(g_api32, k, a_colmajor, s, u, vt);
  return JacobiThinSvd(k, a_colmajor, s, u, vt);
#endif
}

}  // namespace

namespace {

// The bound routines, or a plain implementation when none is bound.
template <class Int>
void SyrkWith(const BoundApi<Int>& api, intp p, const double* a, double* c) {
  const Int n = static_cast<Int>(p);
  api.syrk(kRowMajor, kUpper, kNoTrans, n, n, 1.0, a, n, 0.0, c, n);
}
template <class Int>
void GemvWith(const BoundApi<Int>& api, int order, intp p, const double* a, const double* x, double* y) {
  const Int n = static_cast<Int>(p);
  api.gemv(order, kTrans, n, n, 1.0, a, n, x, 1, 0.0, y, 1);
}
template <class Int>
void GemmWith(const BoundApi<Int>& api, intp p, const double* a, const double* b, double* c) {
  const Int n = static_cast<Int>(p);
  api.gemm(kRowMajor, kTrans, kNoTrans, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
}
const BoundApi<std::int64_t>& Api64() {
#if defined(__APPLE__)
  static const BoundApi<std::int64_t> api = {ngb_acc_dgesdd, ngb_acc_dgemm, ngb_acc_dgemv, ngb_acc_ddot,
                                             ngb_acc_dsyrk};
  return api;
#else
  return g_api64;
#endif
}

}  // namespace

void SyrkMirrored(intp p, const double* a, double* c) {
  if (Api64().complete()) {
    SyrkWith(Api64(), p, a, c);
  } else if (g_api32.complete()) {
    SyrkWith(g_api32, p, a, c);
  } else {
    for (intp i = 0; i < p; i++)
      for (intp j = i; j < p; j++) {
        double acc = 0.0;
        for (intp l = 0; l < p; l++) acc += a[i * p + l] * a[j * p + l];
        c[i * p + j] = acc;
      }
  }
  for (intp i = 0; i < p; i++)
    for (intp j = i + 1; j < p; j++) c[j * p + i] = c[i * p + j];
}

void GemvTrans(bool row_major, intp p, const double* a, const double* x, double* y) {
  const int order = row_major ? kRowMajor : kColMajor;
  if (Api64().complete()) return GemvWith(Api64(), order, p, a, x, y);
  if (g_api32.complete()) return GemvWith(g_api32, order, p, a, x, y);
  for (intp i = 0; i < p; i++) {
    double acc = 0.0;
    for (intp j = 0; j < p; j++) acc += (row_major ? a[j * p + i] : a[i * p + j]) * x[j];
    y[i] = acc;
  }
}

void GemmTransNo(intp p, const double* a, const double* b, double* c) {
  if (Api64().complete()) return GemmWith(Api64(), p, a, b, c);
  if (g_api32.complete()) return GemmWith(g_api32, p, a, b, c);
  for (intp i = 0; i < p; i++)
    for (intp j = 0; j < p; j++) {
      double acc = 0.0;
      for (intp l = 0; l < p; l++) acc += a[l * p + i] * b[l * p + j];
      c[i * p + j] = acc;
    }
}

double Dot(intp n, const double* x, const double* y) {
  if (Api64().complete()) return Api64().dot(n, x, 1, y, 1);
  if (g_api32.complete()) return g_api32.dot(static_cast<std::int32_t>(n), x, 1, y, 1);
  double acc = 0.0;
  for (intp i = 0; i < n; i++) acc += x[i] * y[i];
  return acc;
}

intp PinvApply(intp k, const double* a, const double* g, double* out) {
  const size_t kk = static_cast<size_t>(k * k);
  std::vector<double> a_f(kk), u_f(kk), vt_f(kk), s(static_cast<size_t>(k));
  // svd_s: all_finite(A) is checked on the linearised (column-major) copy.
  for (intp r = 0; r < k; r++)
    for (intp c = 0; c < k; c++) {
      double v = a[r * k + c];
      if (!std::isfinite(v)) return -1;
      a_f[static_cast<size_t>(r + c * k)] = v;
    }
  intp info = ThinSvd(k, a_f.data(), s.data(), u_f.data(), vt_f.data());
  if (info != 0) return info;

  // u, vt as NumPy returns them (row-major).
  std::vector<double> vt(kk), b(kk), res(kk);
  for (intp r = 0; r < k; r++)
    for (intp c = 0; c < k; c++) vt[static_cast<size_t>(r * k + c)] = vt_f[static_cast<size_t>(r + c * k)];

  // cutoff = rcond * amax(s); s = 1 / s where s > cutoff, else 0
  double smax = s[0];
  for (intp i = 1; i < k; i++) {
    if (std::isnan(smax)) break;
    if (std::isnan(s[static_cast<size_t>(i)]) || s[static_cast<size_t>(i)] > smax) smax = s[static_cast<size_t>(i)];
  }
  const double cutoff = 1e-15 * smax;
  for (intp i = 0; i < k; i++) {
    double v = s[static_cast<size_t>(i)];
    s[static_cast<size_t>(i)] = (v > cutoff) ? 1 / v : 0.0;
  }
  // B = multiply(s[..., newaxis], transpose(u)), i.e. B[i][j] = s[i] * u[j][i].
  // NumPy allocates B in Fortran order (it follows transpose(u)), so the buffer
  // it hands to BLAS is, read row-major, B^T: b[r][c] = s[c] * u[r][c].
  for (intp r = 0; r < k; r++)
    for (intp cc = 0; cc < k; cc++)
      b[static_cast<size_t>(r * k + cc)] = s[static_cast<size_t>(cc)] * u_f[static_cast<size_t>(r + cc * k)];

  // NumPy's sequence: matmul(transpose(vt), B), then pinv @ g.
  //  - 1x1 operands go through DOUBLE_dot: 0.0 + ddot(...)
  //  - otherwise both operands of the first product reach BLAS as transposes of
  //    their buffers: gemm(RowMajor, Trans, Trans); the second is
  //    gemv(ColMajor, Trans) on the row-major result.
  auto apply = [&](auto&& dot, auto&& gemm, auto&& gemv) {
    if (k == 1) {
      double r0 = 0.0;
      r0 += dot(1, vt.data(), 1, b.data(), 1);
      double o = 0.0;
      o += dot(1, &r0, 1, g, 1);
      out[0] = o;
      return;
    }
    gemm(kRowMajor, kTrans, kTrans, k, k, k, 1.0, vt.data(), k, b.data(), k, 0.0, res.data(), k);
    gemv(kColMajor, kTrans, k, k, 1.0, res.data(), k, g, 1, 0.0, out, 1);
  };
#if defined(__APPLE__)
  apply(ngb_acc_ddot, ngb_acc_dgemm, ngb_acc_dgemv);
  return 0;
#else
  if (g_api64.complete()) {
    apply(
        [](intp n, const double* x, intp ix, const double* y, intp iy) {
          return g_api64.dot(n, x, ix, y, iy);
        },
        [](int o, int ta, int tb, intp m, intp n, intp kk, double al, const double* a_, intp lda,
           const double* b_, intp ldb, double be, double* c_, intp ldc) {
          g_api64.gemm(o, ta, tb, m, n, kk, al, a_, lda, b_, ldb, be, c_, ldc);
        },
        [](int o, int tr, intp m, intp n, double al, const double* a_, intp lda, const double* x,
           intp ix, double be, double* y, intp iy) {
          g_api64.gemv(o, tr, m, n, al, a_, lda, x, ix, be, y, iy);
        });
    return 0;
  }
  if (g_api32.complete()) {
    apply(
        [](intp n, const double* x, intp ix, const double* y, intp iy) {
          return g_api32.dot(static_cast<std::int32_t>(n), x, static_cast<std::int32_t>(ix), y,
                             static_cast<std::int32_t>(iy));
        },
        [](int o, int ta, int tb, intp m, intp n, intp kk, double al, const double* a_, intp lda,
           const double* b_, intp ldb, double be, double* c_, intp ldc) {
          g_api32.gemm(o, ta, tb, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n),
                       static_cast<std::int32_t>(kk), al, a_, static_cast<std::int32_t>(lda), b_,
                       static_cast<std::int32_t>(ldb), be, c_, static_cast<std::int32_t>(ldc));
        },
        [](int o, int tr, intp m, intp n, double al, const double* a_, intp lda, const double* x,
           intp ix, double be, double* y, intp iy) {
          g_api32.gemv(o, tr, static_cast<std::int32_t>(m), static_cast<std::int32_t>(n), al, a_,
                       static_cast<std::int32_t>(lda), x, static_cast<std::int32_t>(ix), be, y,
                       static_cast<std::int32_t>(iy));
        });
    return 0;
  }
  // Reference implementation (no library bound).
  for (intp i = 0; i < k; i++)
    for (intp j = 0; j < k; j++) {
      double acc = 0.0;
      for (intp l = 0; l < k; l++) acc += vt[static_cast<size_t>(l * k + i)] * b[static_cast<size_t>(j * k + l)];
      res[static_cast<size_t>(i * k + j)] = acc;
    }
  for (intp i = 0; i < k; i++) {
    double acc = 0.0;
    for (intp j = 0; j < k; j++) acc += res[static_cast<size_t>(i * k + j)] * g[j];
    out[i] = acc;
  }
  return 0;
#endif
}

intp GenericPinvApply(intp k, const double* a, const double* g, double* out) {
  const size_t kk = static_cast<size_t>(k * k);
  std::vector<double> a_f(kk), u(kk), vt(kk), s(static_cast<size_t>(k)), y(static_cast<size_t>(k));
  for (intp r = 0; r < k; r++)
    for (intp c = 0; c < k; c++) {
      double v = a[r * k + c];
      if (!std::isfinite(v)) return -1;
      a_f[static_cast<size_t>(r + c * k)] = v;
    }
  JacobiThinSvd(k, a_f.data(), s.data(), u.data(), vt.data());
  double smax = 0.0;
  for (intp i = 0; i < k; i++) smax = std::fmax(smax, s[static_cast<size_t>(i)]);
  const double cutoff = 1e-15 * smax;
  // x = V * diag(1/s) * U^T * g
  for (intp i = 0; i < k; i++) {
    double acc = 0.0;
    for (intp r = 0; r < k; r++) acc += u[static_cast<size_t>(r + i * k)] * g[r];
    y[static_cast<size_t>(i)] = s[static_cast<size_t>(i)] > cutoff ? acc / s[static_cast<size_t>(i)] : 0.0;
  }
  for (intp r = 0; r < k; r++) {
    double acc = 0.0;
    for (intp i = 0; i < k; i++) acc += vt[static_cast<size_t>(i + r * k)] * y[static_cast<size_t>(i)];
    out[r] = acc;
  }
  return 0;
}

bool ParallelCallsScale() {
#if defined(__APPLE__)
  return true;
#else
  // OpenBLAS serialises concurrent small calls: one thread is the fastest way
  // to make many of them.
  return g_gesv64 == nullptr && g_gesv32 == nullptr;
#endif
}

const char* BackendName() { return g_name.c_str(); }

bool BindLibrary(const char* library_path, const char* gesv, const char* gesdd, const char* gemm,
                 const char* gemv, const char* dot, bool ilp64) {
#if defined(_WIN32) || defined(__APPLE__)
  (void)library_path;
  (void)gesv;
  (void)gesdd;
  (void)gemm;
  (void)gemv;
  (void)dot;
  (void)ilp64;
  return false;  // macOS links Accelerate directly
#else
  void* handle = dlopen(library_path, RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) return false;
  void* s_gesv = dlsym(handle, gesv);
  void* s_gesdd = dlsym(handle, gesdd);
  void* s_gemm = dlsym(handle, gemm);
  void* s_gemv = dlsym(handle, gemv);
  void* s_dot = dlsym(handle, dot);
  // NumPy's library names its routines alike: cblas_dgemm -> cblas_dsyrk
  std::string syrk = gemm;
  const size_t at = syrk.find("gemm");
  if (at == std::string::npos) return false;
  syrk.replace(at, 4, "syrk");
  void* s_syrk = dlsym(handle, syrk.c_str());
  if (!s_syrk || !s_gesv || !s_gesdd || !s_gemm || !s_gemv || !s_dot) return false;
  if (ilp64) {
    g_gesv64 = reinterpret_cast<GesvIlp64>(s_gesv);
    g_gesv32 = nullptr;
    g_api64.gesdd = reinterpret_cast<decltype(g_api64.gesdd)>(s_gesdd);
    g_api64.gemm = reinterpret_cast<decltype(g_api64.gemm)>(s_gemm);
    g_api64.gemv = reinterpret_cast<decltype(g_api64.gemv)>(s_gemv);
    g_api64.dot = reinterpret_cast<decltype(g_api64.dot)>(s_dot);
    g_api64.syrk = reinterpret_cast<decltype(g_api64.syrk)>(s_syrk);
    g_api32 = BoundApi<std::int32_t>();
  } else {
    g_gesv32 = reinterpret_cast<GesvLp64>(s_gesv);
    g_gesv64 = nullptr;
    g_api32.gesdd = reinterpret_cast<decltype(g_api32.gesdd)>(s_gesdd);
    g_api32.gemm = reinterpret_cast<decltype(g_api32.gemm)>(s_gemm);
    g_api32.gemv = reinterpret_cast<decltype(g_api32.gemv)>(s_gemv);
    g_api32.dot = reinterpret_cast<decltype(g_api32.dot)>(s_dot);
    g_api32.syrk = reinterpret_cast<decltype(g_api32.syrk)>(s_syrk);
    g_api64 = BoundApi<std::int64_t>();
  }
  g_name = std::string("bound:") + gesv;
  return true;
#endif
}

}  // namespace lapack
}  // namespace ngb
