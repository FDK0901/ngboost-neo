#include "api/distribution.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "dist/rows.h"
#include "dist/scipy_compat.h"
#include "numerics/lapack.h"
#include "numerics/special.h"

namespace ngb {
namespace api {
namespace {

using namespace special;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Entry {
  const char* name;
  const char* kernel;
  bool crps;
};
const Entry kTable[] = {
    {"Normal", "Normal", true},
    {"NormalFixedVar", "NormalFixedVar", true},
    {"NormalFixedMean", "NormalFixedMean", true},
    {"LogNormal", "LogNormal", true},
    {"Exponential", "Exponential", true},
    {"Laplace", "Laplace", true},
    {"HalfNormal", "HalfNormal", false},
    {"Gamma", "Gamma", false},
    {"Poisson", "Poisson", false},
    {"Weibull", "Weibull", false},
    {"T", "T", false},
    {"TFixedDf", "TFixedDf", false},
    {"TFixedDfFixedVar", "TFixedDfFixedVar", false},
    {"Cauchy", "TFixedDf", false},
    {"CauchyFixedVar", "TFixedDfFixedVar", false},
    {"Bernoulli", "Categorical", false},
    {"Categorical", "Categorical", false},
    {"Beta", "Beta", false},
    {"BetaBernoulli", "BetaBernoulli", false},
    {"BetaBinomial", "BetaBinomial", false},
    {"BetaBinomialEstN", "BetaBinomialEstN", false},
    {"NegativeBinomial", "NegativeBinomial", false},
    {"LogitNormal", "LogitNormal", false},
    {"MultivariateNormal", "MVN", false},
};

const Entry& Find(const std::string& name) {
  for (const Entry& e : kTable)
    if (name == e.name) return e;
  std::string all;
  for (const Entry& e : kTable) all += std::string(all.empty() ? "" : ", ") + e.name;
  throw std::invalid_argument("unknown distribution '" + name + "'; known: " + all);
}

double ClipExp(double v) { return std::exp(rows::NpClip(v, -150.0, 700.0)); }

double StudentCdf(double x, double df) {
  if (std::isnan(x) || std::isnan(df)) return kNaN;
  if (std::isinf(x)) return x > 0 ? 1.0 : 0.0;
  if (std::isinf(df)) return ndtr(x);
  const double x2 = x * x;
  const double tail = x2 < df ? 0.5 * (1.0 - incbet(0.5, 0.5 * df, x2 / (df + x2)))
                              : 0.5 * incbet(0.5 * df, 0.5, df / (df + x2));
  return x < 0 ? tail : 1.0 - tail;
}
double StudentQuantile(double q, double df) {
  if (!(q >= 0 && q <= 1)) return kNaN;
  if (q == 0 || q == 1) return q == 0 ? -kInf : kInf;
  if (q == 0.5) return 0.0;
  if (std::isinf(df)) return ndtri(q);
  const double lower = std::min(q, 1 - q);
  double t;
  if (lower > 0.25) {
    const double z = incbi(0.5, 0.5 * df, 1.0 - 2.0 * lower);
    t = std::sqrt(df * z / (1.0 - z));
  } else {
    const double z = incbi(0.5 * df, 0.5, 2.0 * lower);
    t = std::sqrt(df / z - df);
  }
  return q < 0.5 ? -t : t;
}

// E[expit(mu + s Z)]: trapezoidal rule, which converges geometrically here. For a
// large s the integral is taken over a logistic variable instead (see
// ngboost/distns/logitnormal.py).
double LogitNormalMean(double mu, double s) {
  double sum = 0.0;
  if (s <= 1) {
    const double h = 0.125;
    for (int i = -80; i <= 80; i++) {
      const double z = i * h;
      sum += h * std::exp(-0.5 * z * z) * expit(mu + s * z);
    }
    return sum / std::sqrt(2 * rows::kPi);
  }
  for (int i = -80; i <= 80; i++) {
    const double t = 0.5 * i;
    sum += 0.5 * expit(t) * expit(-t) * ndtr((mu - t) / s);
  }
  return sum;
}

double LogBeta(double a, double b) { return gammaln(a) + gammaln(b) - gammaln(a + b); }

double BetaBinomialPmf(double k, double n, double a, double b) {
  return std::exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + LogBeta(k + a, n - k + b) - LogBeta(a, b));
}

// One row of a univariate distribution, with named parameters.
struct Row {
  const DistSpec& d;
  const std::string& name;
  double loc = 0, scale = 1, df = 0, a = 0, b = 0;

  Row(const DistSpec& spec, const double* p) : d(spec), name(spec.name) {
    if (name == "Normal" || name == "Laplace" || name == "TFixedDf" || name == "Cauchy" || name == "LogNormal") {
      loc = p[0];
      scale = std::exp(p[1]);
    } else if (name == "NormalFixedVar" || name == "TFixedDfFixedVar" || name == "CauchyFixedVar") {
      loc = p[0];
    } else if (name == "NormalFixedMean" || name == "HalfNormal" || name == "Exponential" || name == "Poisson") {
      scale = std::exp(p[0]);
    } else if (name == "T") {
      loc = p[0];
      scale = std::exp(p[1]);
    } else if (name == "Gamma" || name == "Weibull") {
      a = std::exp(p[0]);
      b = std::exp(p[1]);
    } else if (name == "LogitNormal") {
      loc = p[0];
      scale = ClipExp(p[1]);
    } else if (name == "Beta" || name == "BetaBinomial" || name == "BetaBinomialEstN" || name == "BetaBernoulli" ||
               name == "NegativeBinomial") {
      a = ClipExp(p[0]);
      b = ClipExp(p[1]);
    } else {
      throw std::invalid_argument(name + " has no univariate distribution function");
    }
    if (name == "T") df = std::exp(std::min(p[2], std::log(d.max_df)));
    if (name == "TFixedDf" || name == "TFixedDfFixedVar") df = d.fixed_df;
    if (name == "Cauchy" || name == "CauchyFixedVar") df = 1.0;
    if (name == "BetaBinomial") scale = static_cast<double>(std::max<intp>(1, d.size));
    if (name == "BetaBinomialEstN") scale = ClipExp(p[2]);
  }
  bool student() const { return df > 0; }
  bool normal() const { return name.compare(0, 6, "Normal") == 0; }
  bool beta_binomial() const { return name.compare(0, 12, "BetaBinomial") == 0; }

  double Mean() const {
    if (student()) return df > 1 ? loc : (df == df ? kInf : kNaN);
    if (normal() || name == "Laplace") return loc;
    if (name == "LogNormal") return std::exp(loc + scale * scale / 2);
    if (name == "Exponential" || name == "Poisson") return scale;
    if (name == "HalfNormal") return scale * std::sqrt(2.0 / rows::kPi);
    if (name == "Gamma") return a / b;
    if (name == "Weibull") return b * gamma(1 + 1 / a);
    if (name == "LogitNormal") return LogitNormalMean(loc, scale);
    if (beta_binomial()) return scale * a / (a + b);
    if (name == "NegativeBinomial") return a;
    return a / (a + b);  // Beta, BetaBernoulli
  }

  double Cdf(double y) const {
    if (std::isnan(y)) return kNaN;
    if (student()) return StudentCdf((y - loc) / scale, df);
    if (normal()) return ndtr((y - loc) / scale);
    if (name == "Laplace") {
      const double z = (y - loc) / scale;
      return z > 0 ? 1.0 - 0.5 * std::exp(-z) : 0.5 * std::exp(z);
    }
    if (y < 0) return 0.0;
    if (name == "LogNormal") return y == 0 ? 0.0 : ndtr((std::log(y) - loc) / scale);
    if (name == "Exponential") return -std::expm1(-y / scale);
    if (name == "HalfNormal") return erf(y / scale / std::sqrt(2.0));
    if (name == "Weibull") return -std::expm1(-std::pow(y / b, a));
    if (std::isinf(y)) return 1.0;
    if (name == "Gamma") return igam(a, y * b);
    const double k = std::floor(y);
    if (name == "Poisson") return 1.0 - igam(k + 1, scale);
    if (name == "NegativeBinomial") return incbet(b, k + 1, b / (b + a));
    if (beta_binomial()) {
      const double n = std::floor(scale);
      if (k >= n) return 1.0;
      double sum = 0.0;
      for (double i = 0; i <= k; i++) sum += BetaBinomialPmf(i, n, a, b);
      return std::min(sum, 1.0);
    }
    if (name == "BetaBernoulli") return y < 1 ? b / (a + b) : 1.0;
    if (y >= 1) return 1.0;
    if (name == "LogitNormal") return y == 0 ? 0.0 : ndtr((std::log(y / (1 - y)) - loc) / scale);
    return incbet(a, b, y);  // Beta
  }

  bool discrete() const {
    return name == "Poisson" || name == "NegativeBinomial" || beta_binomial() || name == "BetaBernoulli";
  }

  double Quantile(double q) const {
    if (!(q >= 0 && q <= 1)) return kNaN;
    if (student()) return loc + scale * StudentQuantile(q, df);
    if (normal()) return loc + scale * ndtri(q);
    if (name == "Laplace") return loc + scale * (q > 0.5 ? -std::log(2 * (1 - q)) : std::log(2 * q));
    if (name == "LogNormal") return std::exp(loc + scale * ndtri(q));
    if (name == "Exponential") return -scale * std::log1p(-q);
    if (name == "HalfNormal") return scale * ndtri((1 + q) / 2);
    if (name == "Weibull") return b * std::pow(-std::log1p(-q), 1 / a);
    if (name == "Gamma") return igami(a, q) / b;
    if (name == "LogitNormal") return expit(loc + scale * ndtri(q));
    if (name == "Beta") return incbi(a, b, q);
    // discrete: the smallest k with cdf(k) >= q
    if (q == 0) return 0.0;
    double hi = 1;
    if (beta_binomial() || name == "BetaBernoulli") {
      hi = name == "BetaBernoulli" ? 1.0 : std::floor(scale);
    } else {
      if (q == 1) return kInf;
      while (Cdf(hi) < q && hi < 9e15) hi *= 2;
    }
    double lo = -1;  // cdf(lo) < q <= cdf(hi)
    while (hi - lo > 1) {
      const double mid = std::floor((lo + hi) / 2);
      (Cdf(mid) >= q ? hi : lo) = mid;
    }
    return hi;
  }

  double Draw(LegacyRandom* r) const {
    if (student()) {
      const double num = r->Gauss(), denom = r->StandardGamma(df / 2);
      return loc + scale * (std::sqrt(df / 2) * num / std::sqrt(denom));
    }
    if (normal()) return r->Normal(loc, scale);
    if (name == "Laplace") {
      double u;
      do u = r->Uniform();
      while (u == 0.0);
      return Quantile(u);
    }
    if (name == "LogNormal") return std::exp(r->Normal(loc, scale));
    if (name == "Exponential") return scale * r->StandardExponential();
    if (name == "HalfNormal") return std::fabs(scale * r->Gauss());
    if (name == "Weibull") return b * std::pow(r->StandardExponential(), 1 / a);
    if (name == "Gamma") return r->StandardGamma(a) / b;
    if (name == "LogitNormal") return expit(r->Normal(loc, scale));
    if (name == "Beta") return r->Beta(a, b);
    if (name == "Poisson") return static_cast<double>(r->Poisson(scale));
    if (name == "NegativeBinomial") return static_cast<double>(r->NegativeBinomial(b, b / (b + a)));
    if (name == "BetaBernoulli") return r->Uniform() < a / (a + b) ? 1.0 : 0.0;
    return static_cast<double>(r->Binomial(static_cast<std::int64_t>(std::max(1.0, std::floor(scale))), r->Beta(a, b)));
  }
};

intp KOf(const DistSpec& d) {
  auto kernel = MakeKernel(ToKernelSpec(d, false));
  if (!kernel) throw std::invalid_argument("no kernel for " + d.name);
  return kernel->n_params();
}

// The lower triangular L of the precision matrix L L^T, as the kernels build it.
void PrecisionFactor(const double* p, intp dim, std::vector<double>* l) {
  l->assign(static_cast<size_t>(dim * dim), 0.0);
  const double* q = p + dim;
  for (intp r = 0; r < dim; r++)
    for (intp c = 0; c <= r; c++, q++) (*l)[static_cast<size_t>(r * dim + c)] = r == c ? std::exp(*q) + 1e-6 : *q;
}

}  // namespace

std::vector<std::string> DistributionNames() {
  std::vector<std::string> out;
  for (const Entry& e : kTable) out.push_back(e.name);
  return out;
}

TargetKind KindOf(const DistSpec& d) {
  if (d.name == "Bernoulli" || d.name == "Categorical" || d.name == "BetaBernoulli") return TargetKind::kLabel;
  return d.name == "MultivariateNormal" ? TargetKind::kVector : TargetKind::kReal;
}

intp Classes(const DistSpec& d) {
  if (KindOf(d) != TargetKind::kLabel) return 0;
  return d.name == "Categorical" ? d.size : 2;
}

bool Censored(const DistSpec& d) { return d.name == "LogNormal" || d.name == "Exponential"; }

KernelSpec ToKernelSpec(const DistSpec& d, bool exact) {
  const Entry& e = Find(d.name);
  if (d.score != "LogScore" && d.score != "CRPScore")
    throw std::invalid_argument("unknown score '" + d.score + "'; known: LogScore, CRPScore");
  if (d.score == "CRPScore" && !e.crps) throw std::invalid_argument(d.name + " has no CRPScore");
  KernelSpec k;
  k.dist = e.kernel;
  k.score = d.score;
  k.censored = Censored(d);
  k.size = d.size;
  if (d.name == "Bernoulli" || d.name == "BetaBernoulli") k.size = 2;
  if (d.name == "BetaBinomial") k.size = std::max<intp>(1, d.size);
  if (d.name == "Categorical" && d.size < 2) throw std::invalid_argument("Categorical needs at least 2 classes");
  if (d.name == "MultivariateNormal") {
    if (d.size < 1) throw std::invalid_argument("MultivariateNormal needs its number of dimensions");
    // the form with NumPy's BLAS calls serves the exact mode and any size
    if (exact || d.size > 16) k.dist = "MVNExact";
  }
  if (k.dist == "T") k.param = d.max_df;
  if (k.dist == "TFixedDf" || k.dist == "TFixedDfFixedVar")
    k.param = d.name.compare(0, 6, "Cauchy") == 0 ? 1.0 : d.fixed_df;
  return k;
}

void Mean(const DistSpec& d, const double* p, intp n, double* out) {
  const intp k = KOf(d);
  if (d.name == "MultivariateNormal") {
    for (intp i = 0; i < n; i++) std::copy(p + i * k, p + i * k + d.size, out + i * d.size);
    return;
  }
  if (KindOf(d) == TargetKind::kLabel && d.name != "BetaBernoulli") throw std::invalid_argument(d.name + " has no mean");
  for (intp i = 0; i < n; i++) out[i] = Row(d, p + i * k).Mean();
}

void ClassProbabilities(const DistSpec& d, const double* p, intp n, double* out) {
  if (KindOf(d) != TargetKind::kLabel) throw std::invalid_argument(d.name + " is not a classification distribution");
  const intp k = KOf(d);
  if (d.name == "BetaBernoulli") {
    for (intp i = 0; i < n; i++) {
      const double a = ClipExp(p[i * 2]), b = ClipExp(p[i * 2 + 1]);
      out[i * 2] = b / (a + b);
      out[i * 2 + 1] = a / (a + b);
    }
    return;
  }
  for (intp i = 0; i < n; i++) {
    const double* row = p + i * k;
    double* o = out + i * (k + 1);
    double top = 0.0, sum = 0.0;
    for (intp j = 0; j < k; j++) top = std::max(top, row[j]);
    for (intp j = 0; j <= k; j++) sum += o[j] = std::exp((j == 0 ? 0.0 : row[j - 1]) - top);
    for (intp j = 0; j <= k; j++) o[j] /= sum;
  }
}

void Cdf(const DistSpec& d, const double* p, const double* y, intp n, double* out) {
  const intp k = KOf(d);
  for (intp i = 0; i < n; i++) out[i] = Row(d, p + i * k).Cdf(y[i]);
}

void Quantile(const DistSpec& d, const double* p, const double* q, intp n, double* out) {
  const intp k = KOf(d);
  for (intp i = 0; i < n; i++) out[i] = Row(d, p + i * k).Quantile(q[i]);
}

void Sample(const DistSpec& d, const double* p, intp n, LegacyRandom* rng, double* out) {
  const intp k = KOf(d);
  if (d.name == "MultivariateNormal") {
    const intp dim = d.size;
    std::vector<double> l, z(static_cast<size_t>(dim));
    for (intp i = 0; i < n; i++) {
      PrecisionFactor(p + i * k, dim, &l);
      for (double& v : z) v = rng->Gauss();
      // solve L^T x = z: x has covariance (L L^T)^-1
      for (intp r = dim - 1; r >= 0; r--) {
        double s = z[static_cast<size_t>(r)];
        for (intp c = r + 1; c < dim; c++) s -= l[static_cast<size_t>(c * dim + r)] * z[static_cast<size_t>(c)];
        z[static_cast<size_t>(r)] = s / l[static_cast<size_t>(r * dim + r)];
        out[i * dim + r] = p[i * k + r] + z[static_cast<size_t>(r)];
      }
    }
    return;
  }
  if (KindOf(d) == TargetKind::kLabel) {
    std::vector<double> prob(static_cast<size_t>(d.name == "Categorical" ? d.size : 2));
    for (intp i = 0; i < n; i++) {
      ClassProbabilities(d, p + i * k, 1, prob.data());
      const double u = rng->Uniform();
      double cum = 0.0;
      size_t c = 0;
      while (c + 1 < prob.size() && u >= (cum += prob[c])) c++;
      out[i] = static_cast<double>(c);
    }
    return;
  }
  for (intp i = 0; i < n; i++) out[i] = Row(d, p + i * k).Draw(rng);
}

}  // namespace api
}  // namespace ngb
