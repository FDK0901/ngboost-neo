// The distributions, one row at a time: score, gradient and metric of every
// (distribution, scoring rule) pair that has a native kernel, written once and
// compiled for the CPU and for the GPU.
//
// Every formula keeps the operation order of the Python reference
// (ngboost/distns/*.py) and of the scipy.stats routines it calls
// (scipy/stats/_distn_infrastructure.py and _continuous_distns.py, SciPy 1.18.1,
// BSD-3-Clause). The elementary and special functions come from a policy `M`:
//   - on the CPU (dist/scipy_compat.h: HostMath) they are NumPy's exp/log/power
//     and SciPy's own special functions, so the results are the reference's bits;
//   - on a GPU (backend/gpu/dev_math.h: DevMath) they are the device's functions,
//     which agree to rounding.
//
// rv_continuous.logpdf(x, *shapes, loc, scale) computes, element by element:
//     z     = (x - loc) / scale
//     cond0 = _argcheck(shapes) & (scale > 0)
//     cond1 = (a <= z) & (z <= b) & (scale > 0)        # closed support
//     out   = nan                          if not cond0 or isnan(z)
//           = -inf                         elif not cond1
//           = _logpdf(z, *shapes) - log(scale)   otherwise
// pdf() is the same with 0 outside the support and _pdf(z) / scale inside.
// cdf() uses the open support (a < z < b), returns 1 where z >= b, 0 below.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "dist/kernel.h"
#include "numerics/npmath.h"

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define NGB_HD __host__ __device__
#else
#define NGB_HD
#endif

namespace ngb {
namespace rows {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.141592653589793;

// The targets of one row.
struct RowT {
  double y;            // regression value or survival time
  std::int64_t label;  // class index
  int event;           // 1 = event observed, 0 = censored
  const double* yv;    // all values of the row, for multivariate targets
};

// Module-level constants of scipy.stats and of the reference.
struct ConstantValues {
  double norm_pdf_C;          // np.sqrt(2*np.pi)
  double norm_pdf_logC;       // np.log(_norm_pdf_C)
  double sqrt_pi;             // np.sqrt(np.pi)
  double inv_sqrt_pi;         // 1 / np.sqrt(np.pi)
  double two_sqrt_pi;         // 2 * np.sqrt(np.pi)
  double sqrt_2;              // np.sqrt(2)
  double log_pi;              // np.log(np.pi)
  double half_log_2_over_pi;  // 0.5 * np.log(2.0/np.pi)
  double sqrt_2pi;            // np.sqrt(2 * np.pi)
  double log_param_min;       // sympy_utils._LOG_PARAM_MIN = np.exp(-150)
  double log_param_max;       // sympy_utils._EXP_CLIP_VAL = np.exp(700)
};

NGB_HD inline bool IsNan(double x) { return x != x; }
NGB_HD inline bool IsFinite(double x) { return (x - x) == 0.0; }
NGB_HD inline double Abs(double x) { return fabs(x); }

// np.sign: 0 for +-0, nan for nan.
NGB_HD inline double Sign(double x) {
  if (x > 0) return 1.0;
  if (x < 0) return -1.0;
  if (x == 0) return 0.0;
  return x;
}

// Where the standardised value z falls. A density then reads
//   if (where != kInside) return <value outside>; return <formula at z>;
// (written out rather than passed as a closure: Metal has no closures).
enum Where { kInside = 0, kInvalid = 1, kOutside = 2, kAbove = 3, kBelow = 4 };

// `open_support` is for the distributions that alias _support_mask to
// _open_support_mask (lognorm does): their density is taken as 0 at a and b.
NGB_HD inline int DensityWhere(double z, double scale, bool argcheck, double a, double b, bool open_support) {
  bool cond0 = argcheck && (scale > 0);
  bool cond1 = (open_support ? ((a < z) && (z < b)) : ((a <= z) && (z <= b))) && (scale > 0);
  if (!cond0 || IsNan(z)) return kInvalid;
  return cond1 ? kInside : kOutside;
}
NGB_HD inline int CdfWhere(double z, double scale, bool argcheck, double a, double b) {
  bool cond0 = argcheck && (scale > 0);
  bool cond1 = (a < z) && (z < b) && (scale > 0);
  if (!cond0 || IsNan(z)) return kInvalid;
  if (z >= b) return kAbove;
  return cond1 ? kInside : kOutside;
}
NGB_HD inline double LogpdfOutside(int where) { return where == kInvalid ? kNaN : -kInf; }
NGB_HD inline double PdfOutside(int where) { return where == kInvalid ? kNaN : 0.0; }
NGB_HD inline double CdfOutside(int where) { return where == kInvalid ? kNaN : (where == kAbove ? 1.0 : 0.0); }
// rv_continuous.logsf: nan for invalid arguments, 0 at and below the lower end
// of the support (cond2 = cond0 & (x <= _a)), -inf at and above the upper end.
NGB_HD inline int LogsfWhere(double z, double scale, bool argcheck, double a, double b) {
  bool cond0 = argcheck && (scale > 0);
  bool cond1 = (a < z) && (z < b) && (scale > 0);
  if (!cond0 || IsNan(z)) return kInvalid;
  if (z <= a) return kBelow;
  return cond1 ? kInside : kOutside;
}
NGB_HD inline double LogsfOutside(int where) { return where == kInvalid ? kNaN : (where == kBelow ? 0.0 : -kInf); }

// _norm_logpdf(z) = -z**2 / 2.0 - _norm_pdf_logC
template <class M>
NGB_HD inline double NormLogpdfStd(double z) {
  return -(z * z) / 2.0 - M::C().norm_pdf_logC;
}
// _norm_pdf(z) = np.exp(-z**2/2.0) / _norm_pdf_C
template <class M>
NGB_HD inline double NormPdfStd(double z) {
  return M::Exp(-(z * z) / 2.0) / M::C().norm_pdf_C;
}

// norm.logpdf / pdf / cdf with loc and scale
template <class M>
NGB_HD inline double NormLogpdf(double x, double loc, double scale) {
  double z = (x - loc) / scale;
  int at = DensityWhere(z, scale, true, -kInf, kInf, false);
  if (at != kInside) return LogpdfOutside(at);
  return NormLogpdfStd<M>(z) - M::Log(scale);
}
template <class M>
NGB_HD inline double NormPdf(double x, double loc, double scale) {
  double z = (x - loc) / scale;
  int at = DensityWhere(z, scale, true, -kInf, kInf, false);
  if (at != kInside) return PdfOutside(at);
  return NormPdfStd<M>(z) / scale;
}
template <class M>
NGB_HD inline double NormCdf(double x, double loc, double scale) {
  double z = (x - loc) / scale;
  int at = CdfWhere(z, scale, true, -kInf, kInf);
  if (at != kInside) return CdfOutside(at);
  return M::ndtr(z);
}
// norm_gen._logsf: _norm_logsf(x) = _norm_logcdf(-x) = sc.log_ndtr(-x)
template <class M>
NGB_HD inline double NormLogsf(double x, double loc, double scale) {
  double z = (x - loc) / scale;
  int at = LogsfWhere(z, scale, true, -kInf, kInf);
  if (at != kInside) return LogsfOutside(at);
  return M::log_ndtr(-z);
}
// sp.stats.norm.pdf(z), sp.stats.norm.cdf(z): loc = 0, scale = 1
template <class M>
NGB_HD inline double NormPdf01(double z) {
  return NormPdf<M>(z, 0.0, 1.0);
}
template <class M>
NGB_HD inline double NormCdf01(double z) {
  return NormCdf<M>(z, 0.0, 1.0);
}

// =============================================================================
// Normal family: ngboost/distns/normal.py
// =============================================================================

// The CRPS of a normal with z = (y - loc) / scale:
//   scale * (z * (2 * cdf(z) - 1) + 2 * pdf(z) - 1 / sqrt(pi))
template <class M>
NGB_HD inline double NormalCrps(double y, double loc, double scale) {
  double z = (y - loc) / scale;
  return scale * (z * (2 * NormCdf01<M>(z) - 1) + 2 * NormPdf01<M>(z) - M::C().inv_sqrt_pi);
}

// ---- Normal: params = (loc, log scale) ------------------------------------
template <class M>
struct NormalLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    return -NormLogpdf<M>(t.y, loc, scale);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    double d = loc - t.y;
    out[0] = d / var;
    out[1] = 1 - (d * d) / var;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    m[0] = 1 / var;
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 2;
  }
};

template <class M>
struct NormalCrpsRow {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const { return NormalCrps<M>(t.y, p[0], M::Exp(p[1])); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double y = t.y;
    double z = (y - loc) / scale;
    double d0 = -(2 * NormCdf01<M>(z) - 1);
    out[0] = d0;
    out[1] = NormalCrps<M>(y, loc, scale) + (y - loc) * d0;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    double f = 1 / (M::C().two_sqrt_pi * scale);
    m[0] = f * 2.0;
    m[1] = f * 0.0;
    m[2] = f * 0.0;
    m[3] = f * var;
  }
};

// ---- NormalFixedVar: params = (loc); scale = 1 --------------------------------
template <class M>
struct NormalFixedVarLog {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const { return -NormLogpdf<M>(t.y, p[0], 1.0); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const { out[0] = (p[0] - t.y) / 1.0; }
  NGB_HD void Metric(const double*, double* m) const { m[0] = 1 / 1.0 + 1e-5; }
};

template <class M>
struct NormalFixedVarCrps {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const { return NormalCrps<M>(t.y, p[0], 1.0); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double z = (t.y - p[0]) / 1.0;
    out[0] = -(2 * NormCdf01<M>(z) - 1);
  }
  NGB_HD void Metric(const double*, double* m) const { m[0] = 1 / M::C().two_sqrt_pi * 2.0; }
};

// ---- NormalFixedMean: params = (log scale); loc = 0 ----------------------------
template <class M>
struct NormalFixedMeanLog {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const { return -NormLogpdf<M>(t.y, 0.0, M::Exp(p[0])); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double scale = M::Exp(p[0]);
    double var = scale * scale;
    double d = 0.0 - t.y;
    out[0] = 1 - (d * d) / var;
  }
  NGB_HD void Metric(const double*, double* m) const { m[0] = 2; }
};

template <class M>
struct NormalFixedMeanCrps {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const { return NormalCrps<M>(t.y, 0.0, M::Exp(p[0])); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double scale = M::Exp(p[0]);
    double y = t.y;
    double z = (y - 0.0) / scale;
    out[0] = NormalCrps<M>(y, 0.0, scale) + (y - 0.0) * -1 * (2 * NormCdf01<M>(z) - 1);
  }
  NGB_HD void Metric(const double* p, double* m) const { m[0] = 1 / M::C().two_sqrt_pi * M::Exp(p[0]); }
};

// =============================================================================
// Distributions whose scores handle right-censoring: ngboost/distns/lognormal.py
// and ngboost/distns/exponential.py. Targets carry (event, time); NGBRegressor
// passes event = 1 for every row.
// =============================================================================

// ---- LogNormal: params = (mu, log sigma); scipy lognorm(s=sigma, scale=exp(mu)) ----

constexpr double kLogNormalEps = 1e-5;

// lognorm(s, scale).logpdf(t)
template <class M>
NGB_HD inline double LognormLogpdf(double t, double s, double scale) {
  double z = (t - 0.0) / scale;
  int at = DensityWhere(z, scale, s > 0, 0.0, kInf, true);  // lognorm_gen._support_mask = _open_support_mask
  if (at != kInside) return LogpdfOutside(at);
  // _lognorm_logpdf: -inf at z == 0, else
  //   -log(z)**2 / (2 * s**2) - log(s * z * sqrt(2*pi))
  if (!(z != 0)) return -kInf - M::Log(scale);
  double lz = M::Log(z);
  return (-(lz * lz) / (2 * (s * s)) - M::Log(s * z * M::C().sqrt_2pi)) - M::Log(scale);
}
// lognorm(s, scale).cdf(t)
template <class M>
NGB_HD inline double LognormCdf(double t, double s, double scale) {
  double z = (t - 0.0) / scale;
  int at = CdfWhere(z, scale, s > 0, 0.0, kInf);
  if (at != kInside) return CdfOutside(at);
  return M::ndtr(M::Log(z) / s);
}

// lognorm_gen._logsf: _norm_logsf(np.log(x) / s), and _norm_logsf(x) is log_ndtr(-x)
template <class M>
NGB_HD inline double LognormLogsf(double t, double s, double scale) {
  double z = (t - 0.0) / scale;
  int at = LogsfWhere(z, scale, s > 0, 0.0, kInf);
  if (at != kInside) return LogsfOutside(at);
  return M::log_ndtr(-(M::Log(z) / s));
}

template <class M>
struct LogNormalLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double mu = p[0];
    double sigma = M::Exp(p[1]);
    double scale = M::Exp(mu);
    // -np.where(E, self.dist.logpdf(T), self.dist.logsf(T)): both are computed
    double T = t.y;
    double logpdf = LognormLogpdf<M>(T, sigma, scale);
    double logsf = LognormLogsf<M>(T, sigma, scale);
    return -(t.event ? logpdf : logsf);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double mu = p[0];
    double sigma = M::Exp(p[1]);
    double e = static_cast<double>(t.event);
    double one_minus_e = static_cast<double>(1 - t.event);
    double T = t.y;
    double lT = M::Log(T);
    double Z = (lT - mu) / sigma;
    double s2 = sigma * sigma;
    double du0 = (mu - lT) / s2;
    double du1 = 1 - ((mu - lT) * (mu - lT)) / s2;
    // hazard = np.exp(sp.stats.norm.logpdf(Z) - sp.stats.norm.logsf(Z))
    double hazard = M::Exp(NormLogpdf<M>(Z, 0.0, 1.0) - NormLogsf<M>(Z, 0.0, 1.0));
    double dc0 = -hazard / sigma;
    double dc1 = -Z * hazard;
    out[0] = one_minus_e * dc0 + e * du0;
    out[1] = one_minus_e * dc1 + e * du1;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double sigma = M::Exp(p[1]);
    m[0] = 1 / (sigma * sigma) + kLogNormalEps;
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 2;
  }
};

template <class M>
NGB_HD inline double LogNormalCrps(double T, bool event, double mu, double sigma) {
  double e = event ? 1.0 : 0.0;
  double one_minus_e = event ? 0.0 : 1.0;
  double lT = M::Log(T);
  double Z = (lT - mu) / sigma;
  double cdf = NormCdf01<M>(Z);
  double pdf = NormPdf01<M>(Z);
  double crps_uncens = sigma * (Z * (2 * cdf - 1) + 2 * pdf - M::C().inv_sqrt_pi);
  double crps_cens = sigma * (Z * (cdf * cdf) + 2 * cdf * pdf - NormCdf01<M>(M::C().sqrt_2 * Z) / M::C().sqrt_pi);
  return one_minus_e * crps_cens + e * crps_uncens;
}

template <class M>
struct LogNormalCrpsRow {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    return LogNormalCrps<M>(t.y, t.event != 0, p[0], M::Exp(p[1]));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double mu = p[0];
    double sigma = M::Exp(p[1]);
    bool ev = t.event != 0;
    double e = ev ? 1.0 : 0.0;
    double one_minus_e = ev ? 0.0 : 1.0;
    double T = t.y;
    double lT = M::Log(T);
    double Z = (lT - mu) / sigma;
    double cdf = NormCdf01<M>(Z);
    double d0 = e * -(2 * cdf - 1) + one_minus_e * -(cdf * cdf);
    out[0] = d0;
    out[1] = LogNormalCrps<M>(T, ev, mu, sigma) + (lT - mu) * d0;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double sigma = M::Exp(p[1]);
    double d = M::C().two_sqrt_pi * sigma;
    m[0] = 2.0 / d;
    m[1] = 0.0 / d;
    m[2] = 0.0 / d;
    m[3] = (sigma * sigma) / d;
  }
};

// ---- Exponential: params = (log scale); scipy expon(scale=scale) ---------------

template <class M>
NGB_HD inline double ExponLogpdf(double t, double scale) {
  double z = (t - 0.0) / scale;
  int at = DensityWhere(z, scale, true, 0.0, kInf, false);
  if (at != kInside) return LogpdfOutside(at);
  return -z - M::Log(scale);
}
template <class M>
NGB_HD inline double ExponCdf(double t, double scale) {
  double z = (t - 0.0) / scale;
  int at = CdfWhere(z, scale, true, 0.0, kInf);
  if (at != kInside) return CdfOutside(at);
  return -M::sp_expm1(-z);
}
// expon_gen._logsf: -x
template <class M>
NGB_HD inline double ExponLogsf(double t, double scale) {
  double z = (t - 0.0) / scale;
  int at = LogsfWhere(z, scale, true, 0.0, kInf);
  if (at != kInside) return LogsfOutside(at);
  return -z;
}

template <class M>
struct ExponentialLog {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    // -np.where(E, self.dist.logpdf(T), self.dist.logsf(T)): both are computed
    double scale = M::Exp(p[0]);
    double T = t.y;
    double logpdf = ExponLogpdf<M>(T, scale);
    double logsf = ExponLogsf<M>(T, scale);
    return -(t.event ? logpdf : logsf);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double scale = M::Exp(p[0]);
    double e = static_cast<double>(t.event);
    double one_minus_e = static_cast<double>(1 - t.event);
    double T = t.y;
    double cens = one_minus_e * T / scale;
    double uncens = e * (-1 + T / scale);
    out[0] = -(cens + uncens);
  }
  NGB_HD void Metric(const double*, double* m) const { m[0] = 1.0; }
};

template <class M>
struct ExponentialCrps {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double scale = M::Exp(p[0]);
    double T = t.y;
    double score = T + scale * (2 * M::Exp(-T / scale) - 1.5);
    if (t.event == 0) score -= 0.5 * scale * M::Exp(-2 * T / scale);
    return score;
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double scale = M::Exp(p[0]);
    double T = t.y;
    double deriv = 2 * M::Exp(-T / scale) * (scale + T) - 1.5 * scale;
    if (t.event == 0) deriv -= M::Exp(-2 * T / scale) * (0.5 * scale + T);
    out[0] = deriv;
  }
  NGB_HD void Metric(const double* p, double* m) const { m[0] = 0.5 * M::Exp(p[0]); }
};

// =============================================================================
// Laplace, HalfNormal, Gamma, Poisson, Weibull and the Student-t family:
// ngboost/distns/{laplace,halfnormal,gamma,poisson,weibull,t,cauchy}.py
// =============================================================================

// ---- Laplace: params = (loc, log scale) ----------------------------------------
template <class M>
struct LaplaceLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    // laplace has no _logpdf of its own: log(_pdf(z)) with _pdf = 0.5*exp(-abs(z))
    double z = (t.y - loc) / scale;
    int at = DensityWhere(z, scale, true, -kInf, kInf, false);
    if (at != kInside) return -LogpdfOutside(at);
    return -((M::Log(0.5 * M::Exp(-Abs(z)))) - M::Log(scale));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double d = loc - t.y;
    out[0] = Sign(d) / scale;
    out[1] = 1 - Abs(d) / scale;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double scale = M::Exp(p[1]);
    m[0] = 1 / (scale * scale);
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 1;
  }
};

template <class M>
struct LaplaceCrps {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double a = Abs(t.y - loc);
    return a + M::Exp(-a / scale) * scale - 0.75 * scale;
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double y = t.y;
    double a = Abs(y - loc);
    out[0] = Sign(loc - y) * (1 - M::Exp(-a / scale));
    out[1] = M::Exp(-a / scale) * (scale + a) - 0.75 * scale;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double scale = M::Exp(p[1]);
    m[0] = 0.5 / scale;
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 0.25 * scale;
  }
};

// ---- HalfNormal: params = (log scale); scipy halfnorm(loc=0, scale) --------------
template <class M>
struct HalfNormalLog {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double scale = M::Exp(p[0]);
    double z = (t.y - 0.0) / scale;
    int at = DensityWhere(z, scale, true, 0.0, kInf, false);
    if (at != kInside) return -LogpdfOutside(at);
    return -((M::C().half_log_2_over_pi - z * z / 2.0) - M::Log(scale));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double scale = M::Exp(p[0]);
    double y = t.y;
    out[0] = (scale * scale - y * y) / (scale * scale);
  }
  NGB_HD void Metric(const double*, double* m) const { m[0] = 2.0; }
};

// ---- Gamma: params = (log alpha, log beta); scipy gamma(a=alpha, loc=0, scale=1/beta)
template <class M>
struct GammaLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double alpha = M::Exp(p[0]);
    double beta = M::Exp(p[1]);
    double scale = 1 / beta;
    double z = (t.y - 0.0) / scale;
    int at = DensityWhere(z, scale, alpha > 0, 0.0, kInf, false);
    if (at != kInside) return -LogpdfOutside(at);
    return -((M::xlogy(alpha - 1.0, z) - z - M::gammaln(alpha)) - M::Log(scale));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double alpha = M::Exp(p[0]);
    double beta = M::Exp(p[1]);
    double y = t.y;
    out[0] = alpha * (M::digamma(alpha) - M::Log(beta) - M::Log(y));
    out[1] = (beta * y) - alpha;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double alpha = M::Exp(p[0]);
    // sp.special.polygamma(1, alpha) is zeta(2, alpha)
    m[0] = alpha * alpha * M::zeta2(alpha);
    m[1] = -alpha;
    m[2] = -alpha;
    m[3] = alpha;
  }
};

// ---- Poisson: params = (log mu); scipy poisson(mu) -------------------------------
template <class M>
struct PoissonLog {
  enum { kMaxK = 1 };
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double mu = M::Exp(p[0]);
    double k = t.y;
    // rv_discrete.logpmf with support [0, inf) and integer k
    bool cond0 = mu >= 0;
    bool cond1 = (k >= 0) && (k <= kInf) && (floor(k) == k);
    double v;
    if (!cond0 || IsNan(k)) {
      v = kNaN;
    } else if (!cond1) {
      v = -kInf;
    } else {
      v = M::xlogy(k, mu) - M::gammaln(k + 1) - mu;
    }
    return -v;
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const { out[0] = M::Exp(p[0]) - t.y; }
  NGB_HD void Metric(const double* p, double* m) const { m[0] = M::Exp(p[0]); }
};

// ---- Weibull: params = (log shape, log scale); scipy weibull_min(c, loc=0, scale) ---
template <class M>
struct WeibullLog {
  enum { kMaxK = 2 };
  WeibullLog() {
    // metric constants, evaluated as Python floats in the reference
    const double gamma = 0.5772156649;
    fi00_ = (std::pow(kPi, 2.0) / 6) + std::pow(1 - gamma, 2.0);
    one_minus_gamma_ = 1 - gamma;
  }
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double c = M::Exp(p[0]);
    double scale = M::Exp(p[1]);
    double z = (t.y - 0.0) / scale;
    int at = DensityWhere(z, scale, c > 0, 0.0, kInf, false);
    if (at != kInside) return -LogpdfOutside(at);
    return -((M::Log(c) + M::xlogy(c - 1, z) - M::Pow(z, c)) - M::Log(scale));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double shape = M::Exp(p[0]);
    double scale = M::Exp(p[1]);
    double r = t.y / scale;
    double shared = shape * (M::Pow(r, shape) - 1);
    out[0] = shared * M::Log(r) - 1;
    out[1] = -shared;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double shape = M::Exp(p[0]);
    m[0] = fi00_;
    m[1] = -shape * one_minus_gamma_;
    m[2] = m[1];
    m[3] = shape * shape;
  }
  double fi00_, one_minus_gamma_;
};

// ---- Student t --------------------------------------------------------------------

// t(df, loc, scale).logpdf(y)
template <class M>
NGB_HD inline double TLogpdf(double y, double loc, double scale, double df) {
  double x = (y - loc) / scale;
  int at = DensityWhere(x, scale, df > 0, -kInf, kInf, false);
  if (at != kInside) return LogpdfOutside(at);
  if (df == kInf) return NormLogpdfStd<M>(x) - M::Log(scale);
  return (M::Log(M::poch_half(0.5 * df)) - 0.5 * (M::Log(df) + M::C().log_pi) - (df + 1) / 2 * M::Log1p(x * x / df)) -
         M::Log(scale);
}

// T: params = (loc, log scale, log df), df capped at max_df.
template <class M>
struct TLog {
  enum { kMaxK = 3 };
  // log_max_df is np.log(max_df), computed on the host
  explicit TLog(double log_max_df) : log_max_df_(log_max_df) {}
  NGB_HD int n_params() const { return 3; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    return -TLogpdf<M>(t.y, loc, scale, Df(p[2]));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    bool at_max_df = p[2] >= log_max_df_;
    double df = Df(p[2]);
    double d = t.y - loc;
    double d2 = d * d;
    out[0] = -(((df + 1) * d) / ((df * var) + d2));
    out[1] = 1 - (((df + 1) * d2) / ((df * var) + d2));
    double term_1 = (df / 2) * M::digamma((df + 1) / 2);
    double term_2 = (-df / 2) * M::digamma(df / 2);
    double term_3 = -1.0 / 2;
    double term_4_1 = (-df / 2) * M::Log(1 + d2 / (df * var));
    double term_4_2_num = (df + 1) * d2;
    double term_4_2_den = 2 * (df * var) * (1 + d2 / (df * var));
    double d_df = -(term_1 + term_2 + term_3 + term_4_1 + term_4_2_num / term_4_2_den);
    if (at_max_df && d_df < 0) d_df = 0;
    out[2] = d_df;
  }
  NGB_HD void Metric(const double* p, double* m) const {
    double scale = M::Exp(p[1]);
    bool at_max_df = p[2] >= log_max_df_;
    double df = Df(p[2]);
    for (int j = 0; j < 9; j++) m[j] = 0.0;
    m[0] = (df + 1) / ((df + 3) * (scale * scale));
    m[4] = 2 * df / (df + 3);
    double off = at_max_df ? 0.0 : -2 * df / ((df + 1) * (df + 3));
    m[5] = off;
    m[7] = off;
    m[8] = df * df * ((M::zeta2(df / 2) - M::zeta2((df + 1) / 2)) / 4 - (df + 5) / (2 * df * (df + 1) * (df + 3)));
  }
  // np.exp(np.minimum(p, np.log(max_df)))
  NGB_HD double Df(double p) const {
    double m = (IsNan(p) || IsNan(log_max_df_)) ? kNaN : (p < log_max_df_ ? p : log_max_df_);
    return M::Exp(m);
  }
  double log_max_df_;
};

// TFixedDf / Cauchy: params = (loc, log scale), df fixed.
template <class M>
struct TFixedDfLog {
  enum { kMaxK = 2 };
  explicit TFixedDfLog(double fixed_df) : df_(1.0 * fixed_df) {}
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const { return -TLogpdf<M>(t.y, p[0], M::Exp(p[1]), df_); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double df = df_;
    double loc = p[0];
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    double d = t.y - loc;
    double d2 = d * d;
    out[0] = -(((df + 1) * d) / ((df * var) + d2));
    out[1] = 1 - (((df + 1) * d2) / ((df * var) + d2));
  }
  NGB_HD void Metric(const double* p, double* m) const {
    const double df = df_;
    double scale = M::Exp(p[1]);
    double var = scale * scale;
    m[0] = (df + 1) / ((df + 3) * var);
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 2 * df / (df + 3);
  }
  double df_;
};

// TFixedDfFixedVar / CauchyFixedVar: params = (loc), df fixed, scale = 1.
template <class M>
struct TFixedDfFixedVarLog {
  enum { kMaxK = 1 };
  explicit TFixedDfFixedVarLog(double fixed_df) : df_(1.0 * fixed_df) {}
  NGB_HD int n_params() const { return 1; }
  NGB_HD double Score(const double* p, const RowT& t) const { return -TLogpdf<M>(t.y, p[0], 1.0, df_); }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double df = df_, var = 1.0;
    double d = t.y - p[0];
    double num = (df + 1) * (2 / (df * var)) * d;
    double den = (2) * (1 + (1 / (df * var)) * (d * d));
    out[0] = -num / den;
  }
  NGB_HD void Metric(const double*, double* m) const {
    const double df = df_, var = 1.0;
    m[0] = (df + 1) / ((df + 3) * var);
  }
  double df_;
};

// =============================================================================
// K-class categorical distribution: ngboost/distns/categorical.py.
// params = logits of classes 1..K-1 (class 0 has logit 0). This form keeps the
// class probabilities on the stack and serves up to MaxC classes; the
// CPU has a second form without that limit (dist/categorical.cc).
// =============================================================================
template <class M, int MaxC>
struct CategoricalLog {
  enum { kMaxClasses = MaxC, kMaxK = kMaxClasses - 1 };
  explicit CategoricalLog(int n_classes) : k_(n_classes) {}
  NGB_HD int n_params() const { return k_ - 1; }

  // scipy.special.softmax over (0, p_1, ..., p_{K-1}):
  //   exp(x - max(x)) / sum(exp(x - max(x))), the sum taken class by class.
  NGB_HD void Probs(const double* p, double* probs) const {
    const int m = k_ - 1;
    double x_max = 0.0;
    bool nan = false;
    for (int j = 0; j < m; j++) {
      if (IsNan(p[j])) nan = true;
      if (p[j] > x_max) x_max = p[j];
    }
    if (nan) x_max = kNaN;
    probs[0] = M::Exp(0.0 - x_max);
    double s = probs[0];
    for (int j = 0; j < m; j++) {
      probs[j + 1] = M::Exp(p[j] - x_max);
      s = s + probs[j + 1];
    }
    for (int j = 0; j < k_; j++) probs[j] = probs[j] / s;
  }
  NGB_HD double Score(const double* p, const RowT& t) const {
    double probs[kMaxClasses];
    Probs(p, probs);
    return -M::Log(probs[t.label]);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const int m = k_ - 1;
    double probs[kMaxClasses];
    Probs(p, probs);
    for (int j = 0; j < m; j++) out[j] = probs[j + 1] - (t.label == j + 1 ? 1.0 : 0.0);
  }
  NGB_HD void Metric(const double* p, double* fi) const {
    const int m = k_ - 1;
    double probs[kMaxClasses];
    Probs(p, probs);
    for (int j = 0; j < m; j++)
      for (int l = 0; l < m; l++) fi[j * m + l] = -(probs[j + 1] * probs[l + 1]);
    for (int j = 0; j < m; j++) fi[j * m + j] += probs[j + 1];
  }
  // The metric is diag(q) - q q^T for the probabilities q of classes 1..K-1, so
  // its inverse is diag(1 / q) + 1 1^T / q_0; applied to q - onehot(label):
  //   [label == 0] / q_0 - [label == j] / q_j
  NGB_HD bool Natural(const double* p, const RowT& t, double* out) const {
    const int m = k_ - 1;
    double probs[kMaxClasses];
    Probs(p, probs);
    bool ok = true;
    for (int j = 0; j < k_; j++)
      if (!(probs[j] > 0.0)) ok = false;
    const double base = t.label == 0 ? 1 / probs[0] : 0.0;
    for (int j = 0; j < m; j++) out[j] = t.label == j + 1 ? base - 1 / probs[j + 1] : base;
    return ok;
  }
  int k_;
};

// =============================================================================
// Beta and BetaBernoulli: distributions the reference builds with its SymPy
// factory (ngboost/distns/sympy_utils.py, beta.py, beta_bernoulli.py).
//
// The factory turns symbolic expressions into NumPy code. These are
// transcriptions of the code SymPy 1.14.0 generates, operation by operation;
// the Python side uses them only while the expressions it generates are still
// these (python/ngboost_neo/distns/_generated.py), and otherwise keeps calling
// the Python classes.
// =============================================================================

// np.clip(x, lo, hi): NaN stays NaN.
NGB_HD inline double NpClip(double x, double lo, double hi) {
  if (x != x) return x;
  return x < lo ? lo : (x > hi ? hi : x);
}

// A log-link parameter as the factory's classes see it:
//   exp(clip(internal, -150, 700)), then clipped to [exp(-150), exp(700)].
template <class M>
NGB_HD inline double LogParam(double internal) {
  return NpClip(M::Exp(NpClip(internal, -150.0, 700.0)), M::C().log_param_min, M::C().log_param_max);
}

// score: np.where(np.isfinite(v), v, 1e8)
NGB_HD inline double FiniteScore(double v) { return IsFinite(v) ? v : 1e8; }
// d_score: np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
NGB_HD inline double FiniteGrad(double v) {
  if (v != v) return 0.0;
  if (!IsFinite(v)) return v > 0 ? 1e6 : -1e6;
  return v;
}
// metric: np.where(np.isfinite(v), v, 0.0)
NGB_HD inline double FiniteMetric(double v) { return IsFinite(v) ? v : 0.0; }

// ---- Beta: params = (log alpha, log beta), y in (0, 1) -------------------------
// scipy.special.polygamma(0, x) is digamma(x); polygamma(1, x) is zeta(2, x).
template <class M>
struct BetaLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]), y = t.y;
    // -(beta - 1)*log(1 - y) - (alpha - 1)*log(y) + gammaln(beta) + gammaln(alpha) - gammaln(beta + alpha)
    const double v =
        (-(b - 1)) * M::Log(1 - y) - (a - 1) * M::Log(y) + M::gammaln(b) + M::gammaln(a) - M::gammaln(b + a);
    return FiniteScore(v);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]), y = t.y;
    // alpha*(-log(y) + polygamma(0, alpha) - polygamma(0, beta + alpha))
    out[0] = FiniteGrad(a * (-M::Log(y) + M::digamma(a) - M::digamma(b + a)));
    // beta*(-log(1 - y) + polygamma(0, beta) - polygamma(0, beta + alpha))
    out[1] = FiniteGrad(b * (-M::Log(1 - y) + M::digamma(b) - M::digamma(b + a)));
  }
  NGB_HD void Metric(const double* p, double* m) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]);
    // alpha**2*(polygamma(1, alpha) - polygamma(1, beta + alpha))
    m[0] = FiniteMetric((a * a) * (M::zeta2(a) - M::zeta2(b + a)));
    // -beta*alpha*polygamma(1, beta + alpha)
    m[1] = FiniteMetric((-b) * a * M::zeta2(b + a));
    m[2] = m[1];
    // beta**2*(polygamma(1, beta) - polygamma(1, beta + alpha))
    m[3] = FiniteMetric((b * b) * (M::zeta2(b) - M::zeta2(b + a)));
    m[0] += 1e-8;
    m[3] += 1e-8;
  }
};

// ---- BetaBernoulli: params = (log alpha, log beta), y in {0, 1} ----------------
template <class M>
struct BetaBernoulliLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  // The label enters the generated code as an integer: -y and (1 - y) are
  // integer operations, converted to floating point afterwards.
  NGB_HD static double Neg(std::int64_t y) { return static_cast<double>(-y); }
  NGB_HD static double OneMinus(std::int64_t y) { return static_cast<double>(1 - y); }

  NGB_HD double Score(const double* p, const RowT& t) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]);
    const std::int64_t y = t.label;
    // -y*(log(alpha) - log(beta + alpha)) - (1 - y)*(log(beta) - log(beta + alpha))
    const double v = Neg(y) * (M::Log(a) - M::Log(b + a)) - OneMinus(y) * (M::Log(b) - M::Log(b + a));
    return FiniteScore(v);
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]);
    const std::int64_t y = t.label;
    // alpha*(-y*(-1/(beta + alpha) + alpha**(-1.0)) + (1 - y)/(beta + alpha))
    out[0] = FiniteGrad(a * (Neg(y) * (-1.0 / (b + a) + 1.0 / a) + OneMinus(y) / (b + a)));
    // beta*(y/(beta + alpha) - (1 - y)*(-1/(beta + alpha) + beta**(-1.0)))
    out[1] = FiniteGrad(b * (static_cast<double>(y) / (b + a) - OneMinus(y) * (-1.0 / (b + a) + 1.0 / b)));
  }
  NGB_HD void Metric(const double* p, double* m) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]);
    const double s = b + a;
    // beta*alpha/(beta + alpha)**2
    m[0] = FiniteMetric(b * a / (s * s));
    // -beta*alpha/(beta + alpha)**2
    m[1] = FiniteMetric((-b) * a / (s * s));
    m[2] = m[1];
    // beta*alpha/(beta**2 + 2*beta*alpha + alpha**2)
    m[3] = FiniteMetric(b * a / (b * b + 2 * b * a + a * a));
    m[0] += 1e-8;
    m[3] += 1e-8;
  }
};

// =============================================================================
// The distributions whose metric the reference estimates from 100 samples:
// ngboost/distns/logitnormal.py, betabinomial.py and negative_binomial.py. The
// metric here is what those samples estimate, the mean of the outer product of
// the gradient over the distribution the reference draws from, taken exactly: a
// closed form for LogitNormal, a sum over the counts for the others. It serves
// where bits do not have to match (histogram mode, and with it every GPU). The
// exact mode draws the samples, as the reference does (dist/monte_carlo.cc).
//
// A metric of zeros means "not computed here" (parameters beyond what the sums
// can take): whoever asked gets it another way.
// =============================================================================

// The parameter as the classes keep it for sampling: exp(clip(internal, -150, 700)).
template <class M>
NGB_HD inline double SampledParam(double internal) {
  return M::Exp(NpClip(internal, -150.0, 700.0));
}
// log(gamma(x)) as the generated code computes it for x >= 1: gamma overflows above 171.62.
template <class M>
NGB_HD inline double LogOfGamma(double x) {
  return x > 171.6243769563027 ? kInf : M::gammaln(x);
}
enum { kMaxMetricTerms = 8192 };

// The sums over counts are taken in blocks: single counts where the weights can
// change fast (the first 32 from an end of the range of counts), wider blocks,
// each represented by its middle, where the summand is smooth: at most a 32nd
// of the distance to that end and a quarter of `smooth`, the scale over which the
// weights change elsewhere. A few hundred blocks then cover any range. A block
// of more than one count is summed as the integral over it, by the two-point
// Gauss rule: MetricNodes gives the two places (the same one twice for a single
// count) and each has half the block's width as its weight.
NGB_HD inline double MetricBlock(double from_end, double smooth) {
  double h = floor(from_end / 32.0);
  const double cap = floor(smooth / 4.0);
  if (h > cap) h = cap;
  return h < 1.0 ? 1.0 : h;
}
// lgamma(x + d) - lgamma(x) for x > 0 and x + d > 0. A weight of a count is the
// exponential of a few of these, which nearly cancel: for large arguments the
// difference is taken from Stirling's series term by term, so that its error
// grows with d and not with x.
template <class M>
NGB_HD inline double LogGammaDiff(double x, double d) {
  const double z = x + d;
  if (x < 1e4 || z < 1e4) return M::gammaln(z) - M::gammaln(x);
  const double ix = 1 / x, iz = 1 / z;
  return (x - 0.5) * M::Log1p(d / x) + d * (M::Log(z) - 1) + (iz - ix) / 12 - (iz * iz * iz - ix * ix * ix) / 360;
}
// psi(x + d) - psi(x) for x > 0 and x + d > 0, from the asymptotic series term by
// term for large arguments. psi_x is psi(x), which is only read for x < 64.
template <class M>
NGB_HD inline double DigammaDiff(double x, double d, double psi_x) {
  const double z = x + d;
  if (x < 64.0) return M::digamma(z) - psi_x;
  if (z < 64.0) return M::digamma(z) - M::digamma(x);
  const double a = 1 / x, b = 1 / z;
  const double e1 = -d * a * b;          // 1/z - 1/x
  const double e2 = e1 * (a + b);        // 1/z^2 - 1/x^2
  const double e4 = e2 * (a * a + b * b);
  const double e6 = e2 * (a * a * a * a + a * a * b * b + b * b * b * b);
  return M::Log1p(d / x) - e1 / 2 - e2 / 12 + e4 / 120 - e6 / 252;
}
// Counts beyond this are not summed: the weights lose their digits.
NGB_HD inline double MaxMetricCount() { return 1e9; }
NGB_HD inline double MetricNode(double first, double h, int which) {
  const double middle = first + (h - 1) / 2;
  if (h == 1.0) return middle;
  return middle + (which == 0 ? -1.0 : 1.0) * h * 0.28867513459481287;  // h / (2 sqrt(3))
}

// ---- LogitNormal: params = (mu, log sigma), y in (0, 1) -------------------------
template <class M>
struct LogitNormalLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Score(const double* p, const RowT& t) const {
    const double mu = p[0], s = LogParam<M>(p[1]), y = t.y;
    const double d = -mu + M::Log(y / (1 - y));
    return FiniteScore(M::Log(y) + M::Log(s) + M::Log(1 - y) + 0.5 * M::Log(2 * kPi) + 0.5 * (d * d) / (s * s));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double mu = p[0], s = LogParam<M>(p[1]), y = t.y;
    const double d = -mu + M::Log(y / (1 - y));
    out[0] = FiniteGrad(0.5 * (2 * mu - 2 * M::Log(y / (1 - y))) / (s * s));
    out[1] = FiniteGrad(s * (1.0 / s - (d * d) / M::Pow(s, 3.0)));
  }
  // logit(y) = mu + sigma z with z standard normal: the gradient is (-z / sigma, 1 - z^2).
  NGB_HD void Metric(const double* p, double* m) const {
    const double s = LogParam<M>(p[1]);
    m[0] = FiniteMetric(1 / (s * s)) + 1e-8;
    m[1] = 0.0;
    m[2] = 0.0;
    m[3] = 2.0 + 1e-8;
  }
};

// ---- BetaBinomial: params = (log alpha, log beta) and, if the number of trials
// is estimated (trials == 0), log n ---------------------------------------------
template <class M>
struct BetaBinomialLog {
  enum { kMaxK = 3 };
  NGB_HD explicit BetaBinomialLog(int trials) : trials_(trials) {}
  NGB_HD int n_params() const { return trials_ == 0 ? 3 : 2; }
  NGB_HD double Trials(const double* p) const { return trials_ == 0 ? LogParam<M>(p[2]) : static_cast<double>(trials_); }
  NGB_HD double Score(const double* p, const RowT& t) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]), n = Trials(p), y = t.y;
    return FiniteScore(LogOfGamma<M>(y + 1) - LogOfGamma<M>(n + 1) + M::gammaln(b) + M::gammaln(a) - M::gammaln(y + a) -
                       M::gammaln(b + a) + M::gammaln(-y + n + 1) - M::gammaln(-y + n + b) + M::gammaln(n + b + a));
  }
  // The gradient at the count y, given the digammas that depend on y.
  NGB_HD void Gradient(double a, double b, double n, double psi_a, double psi_b, double psi_ab, double psi_nab,
                       double psi_n1, double psi_ya, double psi_nyb, double psi_ny1, double* g) const {
    g[0] = FiniteGrad(a * (psi_a - psi_ya - psi_ab + psi_nab));
    g[1] = FiniteGrad(b * (psi_b - psi_ab - psi_nyb + psi_nab));
    if (trials_ == 0) g[2] = FiniteGrad(n * (-psi_n1 + psi_ny1 - psi_nyb + psi_nab));
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]), n = Trials(p), y = t.y;
    Gradient(a, b, n, M::digamma(a), M::digamma(b), M::digamma(b + a), M::digamma(n + b + a), M::digamma(n + 1),
             M::digamma(y + a), M::digamma(-y + n + b), M::digamma(-y + n + 1), out);
  }
  // The counts 0 ... c have the weights of BetaBinomial(c, alpha, beta), with the
  // values the class samples with:
  //   log w(y) = -lgamma(y + 1) - lgamma(c - y + 1) + lgamma(y + alpha) + lgamma(c - y + beta) + const,
  // taken relative to the count nearest to the mean.
  NGB_HD double LogWeight(double c, double sa, double sb, double at, double y) const {
    const double d = y - at;
    return -LogGammaDiff<M>(at + 1, d) - LogGammaDiff<M>(c - at + 1, -d) + LogGammaDiff<M>(at + sa, d) +
           LogGammaDiff<M>(c - at + sb, -d);
  }
  NGB_HD void Metric(const double* p, double* m) const {
    const int k = n_params();
    for (int q = 0; q < k * k; q++) m[q] = 0.0;
    const double a = LogParam<M>(p[0]), b = LogParam<M>(p[1]), n = Trials(p);
    const double sa = SampledParam<M>(p[0]), sb = SampledParam<M>(p[1]);
    double c = trials_ == 0 ? floor(SampledParam<M>(p[2])) : static_cast<double>(trials_);
    if (c < 1) c = 1;
    if (!(c < MaxMetricCount()) || !(sa > 0) || !(sb > 0) || !IsFinite(sa + sb)) return;
    const double psi_a = M::digamma(a), psi_b = M::digamma(b), psi_ab = M::digamma(b + a);
    const double psi_nab = M::digamma(n + b + a), psi_n1 = M::digamma(n + 1);
    // where the weight is: 40 standard deviations around the mean
    const double share = sa / (sa + sb);
    const double mean = c * share;
    const double sigma = sqrt(c * share * (sb / (sa + sb)) * ((sa + sb + c) / (sa + sb + 1)));
    double lo = floor(mean - 40 * sigma), hi = ceil(mean + 40 * sigma);
    if (!(lo > 0)) lo = 0;
    if (!(hi < c)) hi = c;
    double at = floor(mean + 0.5);  // the weights are taken relative to this count
    if (at > c) at = c;
    double total = 0.0, g[3];
    int blocks = 0;
    for (double first = lo; first <= hi;) {
      if (++blocks > kMaxMetricTerms) {
        for (int q = 0; q < k * k; q++) m[q] = 0.0;
        return;
      }
      double h = MetricBlock(first < c - first ? first : c - first, sigma);
      if (first + h - 1 > hi) h = hi - first + 1;
      for (int node = 0; node < (h == 1.0 ? 1 : 2); node++) {
        const double y = MetricNode(first, h, node);
        const double w = (h == 1.0 ? 1.0 : h / 2) * M::Exp(LogWeight(c, sa, sb, at, y));
        Gradient(a, b, n, psi_a, psi_b, psi_ab, psi_nab, psi_n1, M::digamma(y + a), M::digamma(-y + n + b),
                 M::digamma(-y + n + 1), g);
        for (int r = 0; r < k; r++)
          for (int q = 0; q < k; q++) m[r * k + q] += w * g[r] * g[q];
        total += w;
      }
      first += h;
    }
    if (!(total > 0) || !IsFinite(total)) {
      for (int q = 0; q < k * k; q++) m[q] = 0.0;
      return;
    }
    for (int q = 0; q < k * k; q++) m[q] = FiniteMetric(m[q] / total);
    for (int r = 0; r < k; r++) m[r * k + r] += 1e-8;
  }
  int trials_;
};

// ---- NegativeBinomial: params = (log mu, log n) ---------------------------------
// The score and its gradient are the reference's functions, in other forms. The
// reference's own lose their digits as n grows:
//   score      -y log(mu / (n + mu)) - n log(n / (n + mu)) + log(gamma(y + 1)) + lgamma(n) - lgamma(y + n)
//   gradient   by log(n): n ((y - mu) / (n + mu) - log(n / (n + mu)) + psi(n) - psi(y + n))
// are differences of terms of the size of n log(n) and of log(n), whose result
// falls like 1 / n. Rows that look like Poisson counts are sent to large n by
// the natural gradient, and from there, with those forms, anywhere.
template <class M>
struct NegativeBinomialLog {
  enum { kMaxK = 2 };
  NGB_HD int n_params() const { return 2; }
  NGB_HD double Nll(double mu, double n, double y) const {
    const double rest = n * M::Log1p(mu / n) + LogOfGamma<M>(y + 1);
    if (n < 1e4) return -y * (M::Log(mu) - M::Log(n + mu)) + rest - (M::gammaln(y + n) - M::gammaln(n));
    // y log(n + mu) - (lgamma(n + y) - lgamma(n)), the difference from Stirling's series
    const double z = n + y, in = 1 / n, iz = 1 / z;
    return -y * M::Log(mu) + y * M::Log1p((mu - y) / z) + (y - (n - 0.5) * M::Log1p(y / n)) - (iz - in) / 12 +
           (iz * iz * iz - in * in * in) / 360 + rest;
  }
  NGB_HD double Score(const double* p, const RowT& t) const {
    return FiniteScore(Nll(LogParam<M>(p[0]), LogParam<M>(p[1]), t.y));
  }
  // The gradient at the count y; psi_n is psi(n), read for n < 64 only.
  NGB_HD void Gradient(double mu, double n, double psi_n, double y, double* g) const {
    g[0] = FiniteGrad((mu - y) / (1 + mu / n));
    const double larger = y > mu ? y : mu;
    if (n >= 1e5 * (larger > 1 ? larger : 1)) {
      // the first two terms of the expansion in 1 / n; the next is smaller by (larger / n)^2
      const double d = y - mu;
      const double c2 = (d * d - y) / 2;
      const double c3 = d * mu * mu + mu * mu * mu / 3 - y * y * y / 3 + y * y / 2 - y / 6;
      g[1] = FiniteGrad((c2 + c3 / n) / n);
    } else {
      g[1] = FiniteGrad(n * ((y - mu) / (n + mu) + M::Log1p(mu / n) - DigammaDiff<M>(n, y, psi_n)));
    }
  }
  NGB_HD void DScore(const double* p, const RowT& t, double* out) const {
    const double mu = LogParam<M>(p[0]), n = LogParam<M>(p[1]);
    Gradient(mu, n, n < 64.0 ? M::digamma(n) : 0.0, t.y, out);
  }
  // The counts have the weights of a negative binomial with the size and mean the
  // class samples with:
  //   log w(y) = lgamma(y + size) - lgamma(y + 1) + y log(mean / (size + mean)) + const,
  // taken relative to the count at the mean. (For a size beyond every count this
  // is the Poisson distribution, and the differences still come out right.)
  NGB_HD void Metric(const double* p, double* m) const {
    for (int q = 0; q < 4; q++) m[q] = 0.0;
    const double mu = LogParam<M>(p[0]), n = LogParam<M>(p[1]);
    const double mean = SampledParam<M>(p[0]), size = SampledParam<M>(p[1]);
    if (!(size > 0) || !(mean > 0) || !IsFinite(size) || !IsFinite(mean)) return;
    // where the weight is: 40 standard deviations around the mean, and 40 times the
    // length over which the tail falls to 1/e
    const double tail = 1 + mean / size;
    const double sigma = sqrt(mean * tail);
    const double smooth = sigma > tail ? sigma : tail;
    double lo = floor(mean - 40 * sigma);
    if (!(lo > 0)) lo = 0;
    const double hi = ceil(mean + 40 * smooth) + 40;
    if (!(hi < MaxMetricCount()) || !IsFinite(size + mean)) return;
    const double slope = M::Log(mean) - M::Log(size + mean);
    const double at = floor(mean);  // the weights are taken relative to this count
    const double psi_n = n < 64.0 ? M::digamma(n) : 0.0;
    double total = 0.0, g[2];
    int blocks = 0;
    for (double first = lo; first <= hi;) {
      if (++blocks > kMaxMetricTerms) {
        for (int q = 0; q < 4; q++) m[q] = 0.0;
        return;
      }
      double h = MetricBlock(first, smooth);
      if (first + h - 1 > hi) h = hi - first + 1;
      for (int node = 0; node < (h == 1.0 ? 1 : 2); node++) {
        const double y = MetricNode(first, h, node);
        const double d = y - at;
        const double w = (h == 1.0 ? 1.0 : h / 2) *
                         M::Exp(LogGammaDiff<M>(at + size, d) - LogGammaDiff<M>(at + 1, d) + d * slope);
        Gradient(mu, n, psi_n, y, g);
        m[0] += w * g[0] * g[0];
        m[1] += w * g[0] * g[1];
        m[3] += w * g[1] * g[1];
        total += w;
      }
      first += h;
    }
    if (!(total > 0) || !IsFinite(total) || !IsFinite(m[0]) || !IsFinite(m[1]) || !IsFinite(m[3])) {
      for (int q = 0; q < 4; q++) m[q] = 0.0;
      return;
    }
    m[0] = m[0] / total + 1e-8;
    m[1] = m[1] / total;
    m[2] = m[1];
    m[3] = m[3] / total + 1e-8;
  }
};

// =============================================================================
// Multivariate normal with a log score, for up to MaxP dimensions:
// ngboost/distns/multivariate_normal.py (dist/mvn_exact.cc has the form that
// reproduces the reference's bits).
//
// params = the p means, then the lower triangle of L row by row (the diagonal
// through exp(.) + 1e-6); the precision matrix is L L^T. The reference uses
// batched matrix products, so this agrees with it to rounding, not bit for bit.
// =============================================================================
template <class M, int MaxP>
struct MvnLog {
  enum { kMaxY = MaxP, kMaxK = MaxP * (MaxP + 3) / 2 };
  explicit MvnLog(int p) : p_(p) {}
  NGB_HD int n_params() const { return p_ * (p_ + 3) / 2; }
  // position of L[r][c] among the parameters, less p
  NGB_HD static int At(int r, int c) { return r * (r + 1) / 2 + c; }

  // d = diagonal of L, eta = L^T (loc - y)
  NGB_HD void Summaries(const double* prm, const RowT& t, double* d, double* eta) const {
    const int p = p_;
    for (int j = 0; j < p; j++) {
      d[j] = M::Exp(prm[p + At(j, j)]) + 1e-6;
      double acc = d[j] * (prm[j] - t.yv[j]);
      for (int a = j + 1; a < p; a++) acc += prm[p + At(a, j)] * (prm[a] - t.yv[a]);
      eta[j] = acc;
    }
  }
  NGB_HD double Score(const double* prm, const RowT& t) const {
    const int p = p_;
    double d[MaxP], eta[MaxP];
    Summaries(prm, t, d, eta);
    double s = 0.0, logdet = 0.0;
    for (int j = 0; j < p; j++) {
      s += eta[j] * eta[j];
      logdet += M::Log(d[j]);
    }
    return -(-0.5 * s + logdet - p * M::C().norm_pdf_logC);
  }
  // sum_{j = c..r} L[r][j] eta[j]
  NGB_HD double RowTimesEta(const double* prm, const double* d, const double* eta, int r, int c) const {
    double acc = 0.0;
    for (int j = c; j < r; j++) acc += prm[p_ + At(r, j)] * eta[j];
    return acc + d[r] * eta[r];
  }
  NGB_HD void DScore(const double* prm, const RowT& t, double* g) const {
    const int p = p_;
    double d[MaxP], eta[MaxP];
    Summaries(prm, t, d, eta);
    for (int r = 0; r < p; r++) {
      const double diff = prm[r] - t.yv[r];
      g[r] = RowTimesEta(prm, d, eta, r, 0);
      for (int c = 0; c < r; c++) g[p + At(r, c)] = eta[c] * diff;
      g[p + At(r, r)] = diff * eta[r] * d[r] - 1;
    }
  }
  // The metric falls into independent blocks. Means: L L^T, against a gradient
  // L L^T (loc - y). Column c of L, with D = diag(L_cc, 1, ..., 1) and T the
  // trailing block of L from c on: D (T T^T)^-1 D + e e^T with e = (1, 0, ...),
  // solved by the Sherman-Morrison formula. What remains after cancelling:
  //   mean r:   loc_r - y_r
  //   L_cc:     (eta_c^2 - 1) / 2
  //   L_rc:     eta_c sum_{j=c..r} L_rj eta_j - L_rc (eta_c^2 + 1) / 2
  NGB_HD bool Natural(const double* prm, const RowT& t, double* x) const {
    const int p = p_;
    double d[MaxP], eta[MaxP];
    Summaries(prm, t, d, eta);
    for (int r = 0; r < p; r++) {
      x[r] = prm[r] - t.yv[r];
      for (int c = 0; c < r; c++)
        x[p + At(r, c)] =
            eta[c] * RowTimesEta(prm, d, eta, r, c) - prm[p + At(r, c)] * ((eta[c] * eta[c] + 1) / 2);
      x[p + At(r, r)] = (eta[r] * eta[r] - 1) / 2;
    }
    return true;
  }
  NGB_HD void Metric(const double* prm, double* fi) const {
    const int p = p_, k = n_params();
    double L[MaxP * MaxP], Li[MaxP * MaxP], cov[MaxP * MaxP];
    for (int r = 0; r < p; r++)
      for (int c = 0; c < p; c++)
        L[r * p + c] = c > r ? 0.0 : (c < r ? prm[p + At(r, c)] : M::Exp(prm[p + At(r, c)]) + 1e-6);
    for (int a = 0; a < k * k; a++) fi[a] = 0.0;
    // location block: L L^T
    for (int a = 0; a < p; a++)
      for (int b = 0; b < p; b++) {
        double acc = 0.0;
        for (int j = 0; j <= (a < b ? a : b); j++) acc += L[a * p + j] * L[b * p + j];
        fi[a * k + b] = acc;
      }
    // cov = (L L^T)^-1 = L^-T L^-1
    for (int a = 0; a < p * p; a++) Li[a] = 0.0;
    for (int c = 0; c < p; c++) {
      Li[c * p + c] = 1.0 / L[c * p + c];
      for (int r = c + 1; r < p; r++) {
        double acc = 0.0;
        for (int j = c; j < r; j++) acc += L[r * p + j] * Li[j * p + c];
        Li[r * p + c] = -acc / L[r * p + r];
      }
    }
    for (int a = 0; a < p; a++)
      for (int b = 0; b < p; b++) {
        double acc = 0.0;
        for (int j = (a > b ? a : b); j < p; j++) acc += Li[j * p + a] * Li[j * p + b];
        cov[a * p + b] = acc;
      }
    // scale block: entries of L are coupled when they share a column
    for (int c = 0; c < p; c++) {
      const double lcc = L[c * p + c];
      double sum = 0.0;  // (L^T cov)[c][c]
      for (int m = c; m < p; m++) sum += L[m * p + c] * cov[m * p + c];
      const int d = p + At(c, c);
      fi[d * k + d] = lcc * lcc * cov[c * p + c] + sum * lcc;
      for (int r = c + 1; r < p; r++) {
        const int o = p + At(r, c);
        fi[d * k + o] = cov[r * p + c] * lcc;
        fi[o * k + d] = cov[r * p + c] * lcc;
        for (int r2 = c + 1; r2 < p; r2++) fi[o * k + p + At(r2, c)] = cov[r2 * p + r];
      }
    }
  }
  int p_;
};

// Whether a row formula has a closed-form natural gradient.
template <class Row>
struct HasNatural {
  enum { value = 0 };
};
template <class M, int N>
struct HasNatural<CategoricalLog<M, N> > {
  enum { value = 1 };
};
template <class M, int N>
struct HasNatural<MvnLog<M, N> > {
  enum { value = 1 };
};

// How many target values a row formula reads.
template <class Row>
struct TargetWidth {
  enum { kMax = 1 };
};
template <class M, int MaxP>
struct TargetWidth<MvnLog<M, MaxP> > {
  enum { kMax = MaxP };
};

// =============================================================================
// The table of kernels: calls f(row) with the row form of `spec` and returns
// true, or returns false when there is none. One table for the CPU and the GPU.
// =============================================================================
template <class M, class F>
bool VisitRow(const KernelSpec& spec, F&& f) {
  const bool log = spec.score == "LogScore", crps = spec.score == "CRPScore";
  const std::string& d = spec.dist;
  if (spec.censored) {
    if (d == "LogNormal") {
      if (log) return f(LogNormalLog<M>()), true;
      if (crps) return f(LogNormalCrpsRow<M>()), true;
    } else if (d == "Exponential") {
      if (log) return f(ExponentialLog<M>()), true;
      if (crps) return f(ExponentialCrps<M>()), true;
    }
    return false;
  }
  if (d == "Normal") {
    if (log) return f(NormalLog<M>()), true;
    if (crps) return f(NormalCrpsRow<M>()), true;
  } else if (d == "NormalFixedVar") {
    if (log) return f(NormalFixedVarLog<M>()), true;
    if (crps) return f(NormalFixedVarCrps<M>()), true;
  } else if (d == "NormalFixedMean") {
    if (log) return f(NormalFixedMeanLog<M>()), true;
    if (crps) return f(NormalFixedMeanCrps<M>()), true;
  } else if (d == "Laplace") {
    if (log) return f(LaplaceLog<M>()), true;
    if (crps) return f(LaplaceCrps<M>()), true;
  }
  if (!log) return false;
  if (d == "HalfNormal") return f(HalfNormalLog<M>()), true;
  if (d == "Gamma") return f(GammaLog<M>()), true;
  if (d == "Poisson") return f(PoissonLog<M>()), true;
  if (d == "Weibull") return f(WeibullLog<M>()), true;
  // np.log(max_df) is a NumPy call in the reference: the host's function
  if (d == "T") return f(TLog<M>(npmath::Log(spec.param))), true;
  if (d == "TFixedDf") return f(TFixedDfLog<M>(spec.param)), true;
  if (d == "TFixedDfFixedVar") return f(TFixedDfFixedVarLog<M>(spec.param)), true;
  if (d == "Categorical" && spec.size >= 2 && spec.size <= 16)
    return f(CategoricalLog<M, 16>(static_cast<int>(spec.size))), true;
  if (d == "Categorical" && spec.size > 16 && spec.size <= 100)
    return f(CategoricalLog<M, 100>(static_cast<int>(spec.size))), true;
  if (d == "Beta") return f(BetaLog<M>()), true;
  if (d == "BetaBernoulli" && spec.size == 2) return f(BetaBernoulliLog<M>()), true;
  if (d == "LogitNormal") return f(LogitNormalLog<M>()), true;
  if (d == "BetaBinomial" && spec.size >= 1 && spec.size <= kMaxMetricTerms)
    return f(BetaBinomialLog<M>(static_cast<int>(spec.size))), true;
  if (d == "BetaBinomialEstN") return f(BetaBinomialLog<M>(0)), true;
  if (d == "NegativeBinomial") return f(NegativeBinomialLog<M>()), true;
  if (d == "MVN" && spec.size >= 1 && spec.size <= 5) return f(MvnLog<M, 5>(static_cast<int>(spec.size))), true;
  if (d == "MVN" && spec.size >= 6 && spec.size <= 16) return f(MvnLog<M, 16>(static_cast<int>(spec.size))), true;
  return false;
}

}  // namespace rows
}  // namespace ngb
