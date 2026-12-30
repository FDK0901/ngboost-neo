// See start.h. The classes are in ngboost/distns/*.py; what they call is in
// scipy/stats/_continuous_distns.py, _distn_infrastructure.py (rv_continuous.fit)
// and scipy/optimize/_optimize.py (Nelder-Mead), SciPy 1.18.1, BSD-3-Clause.
#include "dist/start.h"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include "core/parallel.h"
#include "dist/rows.h"
#include "dist/scipy_compat.h"
#include "numerics/lapack.h"
#include "numerics/npmath.h"
#include "numerics/reduce.h"
#include "numerics/roots.h"
#include "numerics/special.h"

namespace ngb {
namespace {

using npmath::Exp;
using npmath::Log;
using rows::kInf;
using rows::kNaN;
using rows::NpClip;
using Vec = std::vector<double>;

[[noreturn]] void Refuse(const std::string& why) { throw std::invalid_argument(why); }

// The targets of a univariate distribution and their elementwise transforms.
class Data {
 public:
  Data(const double* y, intp n, int threads) : y_(y), n_(n), threads_(threads), scratch_(static_cast<size_t>(n)) {}
  intp n() const { return n_; }
  double operator[](intp i) const { return y_[i]; }
  double Mean() const { return NpMean(y_, n_); }
  double Min() const { return *std::min_element(y_, y_ + n_); }
  double Max() const { return *std::max_element(y_, y_ + n_); }
  // The elements f(y); valid until the next call.
  template <class F>
  const Vec& Map(F&& f) {
    constexpr int kErrors = FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID;
    ParallelFor(n_, threads_, 4096, [&](intp b, intp e) {
      std::feclearexcept(kErrors);
      for (intp i = b; i < e; i++) scratch_[static_cast<size_t>(i)] = f(y_[i]);
      if (std::fetestexcept(kErrors) != 0) fp_error_ = true;
    });
    return scratch_;
  }
  template <class F>
  double Sum(F&& f) {
    return NpSum(Map(f).data(), n_);
  }
  template <class F>
  double MeanOf(F&& f) {
    return Sum(f) / static_cast<double>(n_);
  }
  bool fp_error() const { return fp_error_; }
  // np.var
  double Var() {
    const double m = Mean();
    return MeanOf([m](double v) { return (v - m) * (v - m); });
  }

 private:
  const double* y_;
  intp n_;
  int threads_;
  Vec scratch_;
  std::atomic<bool> fp_error_{false};
};

// ---- scipy.optimize: Nelder-Mead (_minimize_neldermead) -----------------------
// With its default settings, as rv_continuous.fit calls it through fmin: xatol
// and fatol of 1e-4, and N * 200 iterations and calls. minimize(...,
// options={"xatol", "fatol", "maxiter"}) gives the tolerances and the iterations
// and does not limit the calls.

struct TooManyCalls {};

Vec NelderMead(const std::function<double(const Vec&)>& f, const Vec& x0, double xatol = 1e-4, double fatol = 1e-4,
               int max_iterations = 0) {
  const size_t dim = x0.size();
  const bool limit_calls = max_iterations == 0;
  const int limit = limit_calls ? static_cast<int>(dim) * 200 : max_iterations;
  long long calls = 0;
  auto func = [&](const Vec& x) {
    if (limit_calls && calls >= limit) throw TooManyCalls();
    calls++;
    return f(x);
  };
  std::vector<Vec> sim(dim + 1, x0);
  for (size_t k = 0; k < dim; k++) sim[k + 1][k] = x0[k] != 0 ? (1 + 0.05) * x0[k] : 0.00025;
  Vec fsim(dim + 1, kInf);
  auto sort = [&]() {  // np.argsort: ascending, NaN last
    std::vector<size_t> order(dim + 1);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return fsim[a] < fsim[b] || (fsim[b] != fsim[b] && fsim[a] == fsim[a]);
    });
    std::vector<Vec> s;
    Vec fs;
    for (size_t o : order) {
      s.push_back(sim[o]);
      fs.push_back(fsim[o]);
    }
    sim = s;
    fsim = fs;
  };
  try {
    for (size_t k = 0; k <= dim; k++) fsim[k] = func(sim[k]);
  } catch (const TooManyCalls&) {
  }
  sort();
  // a * xbar + b * worst
  auto mix = [&](const Vec& xbar, double a, double b) {
    Vec x(dim);
    for (size_t j = 0; j < dim; j++) x[j] = a * xbar[j] + b * sim[dim][j];
    return x;
  };
  int iterations = 1;
  while ((!limit_calls || calls < limit) && iterations < limit) {
    try {
      double dx = 0.0, df = 0.0;
      for (size_t k = 1; k <= dim; k++) {
        for (size_t j = 0; j < dim; j++) {
          const double d = std::fabs(sim[k][j] - sim[0][j]);
          if (d > dx || d != d) dx = d;
        }
        const double d = std::fabs(fsim[0] - fsim[k]);
        if (d > df || d != d) df = d != d || df != df ? kNaN : d;
      }
      if (dx <= xatol && df <= fatol) break;
      Vec xbar(dim, 0.0);
      for (size_t j = 0; j < dim; j++) {
        double s = sim[0][j];
        for (size_t k = 1; k < dim; k++) s += sim[k][j];
        xbar[j] = s / static_cast<double>(dim);
      }
      const Vec xr = mix(xbar, 2, -1.0);
      const double fxr = func(xr);
      bool shrink = false;
      auto accept = [&](const Vec& x, double fx) {
        sim[dim] = x;
        fsim[dim] = fx;
      };
      if (fxr < fsim[0]) {
        const Vec xe = mix(xbar, 3, -2.0);
        const double fxe = func(xe);
        if (fxe < fxr) {
          accept(xe, fxe);
        } else {
          accept(xr, fxr);
        }
      } else if (fxr < fsim[dim - 1]) {
        accept(xr, fxr);
      } else if (fxr < fsim[dim]) {
        const Vec xc = mix(xbar, 1.5, -0.5);
        const double fxc = func(xc);
        if (fxc <= fxr) {
          accept(xc, fxc);
        } else {
          shrink = true;
        }
      } else {
        const Vec xcc = mix(xbar, 0.5, 0.5);
        const double fxcc = func(xcc);
        if (fxcc < fsim[dim]) {
          accept(xcc, fxcc);
        } else {
          shrink = true;
        }
      }
      if (shrink) {
        for (size_t k = 1; k <= dim; k++) {
          for (size_t j = 0; j < dim; j++) sim[k][j] = sim[0][j] + 0.5 * (sim[k][j] - sim[0][j]);
          fsim[k] = func(sim[k]);
        }
      }
      iterations++;
    } catch (const TooManyCalls&) {
    }
    sort();
  }
  return sim[0];
}

// rv_continuous._penalized_nnlf for data inside the support: `logpdf` is the
// density of the standardised value.
template <class F>
double PenalizedNnlf(Data* data, double loc, double scale, F&& logpdf) {
  if (!(scale > 0)) return kInf;
  const Vec& logf = data->Map([&](double y) { return logpdf((y - loc) / scale); });
  const double n_log_scale = static_cast<double>(data->n()) * Log(scale);
  intp bad = 0;
  for (double v : logf) bad += !std::isfinite(v);
  if (bad == 0) return -NpSum(logf.data(), data->n()) + n_log_scale;
  Vec finite;
  for (double v : logf)
    if (std::isfinite(v)) finite.push_back(v);
  const double penalty = static_cast<double>(bad) * Log(std::numeric_limits<double>::max()) * 100;
  return (-NpSum(finite.data(), static_cast<intp>(finite.size())) + penalty) + n_log_scale;
}

// x ** c for an array and a scalar: NumPy has shortcuts for some exponents.
double PowScalar(double x, double c) {
  if (c == 1.0) return x;
  if (c == 2.0) return x * x;
  if (c == 0.5) return std::sqrt(x);
  return npmath::Pow(x, c);
}

// ---- the distributions -----------------------------------------------------------

double NormalScale(Data* d, double loc) {
  return std::sqrt(d->MeanOf([loc](double v) { return (v - loc) * (v - loc); }));
}

Vec Laplace(Data* d) {
  const intp n = d->n();
  Vec s(static_cast<size_t>(n));
  for (intp i = 0; i < n; i++) s[static_cast<size_t>(i)] = (*d)[i];
  const auto mid = s.begin() + n / 2;
  std::nth_element(s.begin(), mid, s.end());
  double loc = *mid;
  if (n % 2 == 0) loc = (*std::max_element(s.begin(), mid) + loc) / 2.0;
  const double scale = d->Sum([loc](double v) { return std::fabs(v - loc); }) / static_cast<double>(n);
  return {loc, Log(scale)};
}

Vec Gamma(Data* d) {
  if (d->Min() <= 0) Refuse("the gamma distribution needs targets > 0");
  const double xbar = d->Mean();
  const double s = Log(xbar) - d->MeanOf([](double v) { return Log(v); });
  const double aest = (3 - s + std::sqrt((s - 3) * (s - 3) + 24 * s)) / (12 * s);
  bool ok;
  const double a = Brentq([s](double x) { return Log(x) - special::digamma(x) - s; }, aest * (1 - 0.4),
                          aest * (1 + 0.4), &ok);
  if (!ok) Refuse("the shape of the gamma distribution was not found");
  const double scale = xbar / a;
  return {Log(a), Log(1 / scale)};
}

double WeibullSkew(double c) {
  const double g1 = special::gamma(1 + 1 / c), g2 = special::gamma(1 + 2 / c), g3 = special::gamma(1 + 3 / c);
  const double num = 2 * std::pow(g1, 3.0) - 3 * g1 * g2 + g3;
  return num / std::pow(g2 - g1 * g1, 1.5);
}

Vec Weibull(Data* d) {
  if (d->Min() <= 0) Refuse("the Weibull distribution needs targets > 0");
  // stats.skew
  const double mean = d->Mean();
  const double m2 = d->MeanOf([mean](double v) { return (v - mean) * (v - mean); });
  const double m3 = d->MeanOf([mean](double v) { return npmath::Pow(v - mean, 3.0); });
  const double tiny = std::numeric_limits<double>::epsilon() * mean;
  const double skew = m2 <= tiny * tiny ? kNaN : m3 / std::pow(m2, 1.5);
  double c, scale;
  const double max_c = 1e4;
  if (skew < WeibullSkew(max_c)) {
    // no moment estimate: rv_continuous._fitstart, at c = 1 (mean 1, variance 1)
    c = 1.0;
    scale = std::sqrt(d->Var());
    if (!(std::isfinite(scale) && scale > 0)) scale = 1.0;
    if (!(mean - scale < d->Min())) scale = 1.0;
  } else {
    bool ok;
    c = Bisect([skew](double x) { return WeibullSkew(x) - skew; }, 0.02, max_c, &ok);
    if (!ok) Refuse("the shape of the Weibull distribution was not found");
    const double g1 = special::gamma(1 + 1 / c);
    scale = std::sqrt(d->Var() / (special::gamma(1 + 2 / c) - g1 * g1));
  }
  const Vec x = NelderMead(
      [d](const Vec& p) {
        const double shape = p[0];
        if (!(shape > 0)) return kInf;
        const double log_c = Log(shape);
        return PenalizedNnlf(d, 0.0, p[1], [=](double z) {
          return log_c + special::xlogy(shape - 1, z) - PowScalar(z, shape);
        });
      },
      {c, scale});
  if (!(x[0] > 0 && x[1] > 0)) Refuse("the Weibull fit did not converge");
  return {Log(x[0]), Log(x[1])};
}

// t.fit(Y, fdf=df) (and fscale=1): starts at loc 0, scale 1.
Vec StudentT(Data* d, double df, bool fixed_scale) {
  if (!(df > 0)) Refuse("the degrees of freedom must be positive");
  auto nll = [d, df](double loc, double scale) {
    if (df == kInf) return PenalizedNnlf(d, loc, scale, [](double z) { return rows::NormLogpdfStd<HostMath>(z); });
    const double head = Log(special::poch(0.5 * df, 0.5)) - 0.5 * (Log(df) + sp::C().log_pi);
    return PenalizedNnlf(d, loc, scale,
                         [=](double z) { return head - (df + 1) / 2 * npmath::Log1p(z * z / df); });
  };
  if (fixed_scale) return NelderMead([&](const Vec& p) { return nll(p[0], 1.0); }, {0.0});
  const Vec x = NelderMead([&](const Vec& p) { return nll(p[0], p[1]); }, {0.0, 1.0});
  if (!(x[1] > 0)) Refuse("the Student t fit did not converge");
  return x;
}

// The factory's default for a distribution without a SciPy class: Nelder-Mead on
// the mean of the generated score.
Vec LogitNormal(Data* d) {
  return NelderMead(
      [d](const Vec& p) {
        const double mu = p[0], s = Exp(NpClip(p[1], -150.0, 700.0));
        const double log_s = Log(s), half_log_2pi = 0.5 * Log(2 * rows::kPi);
        return d->MeanOf([=](double y) {
          const double e = -mu + Log(y / (1 - y));
          return Log(y) + log_s + Log(1 - y) + half_log_2pi + 0.5 * (e * e) / (s * s);
        });
      },
      {0.0, 0.0});
}

// Method of moments; trials == 0: estimated as well.
Vec BetaBinomial(Data* d, double trials) {
  const bool estimate = trials == 0;
  const double top = d->Max();
  if (estimate) trials = std::max(2 * top, top + 10);
  const double p = NpClip(d->Mean() / trials, 0.01, 0.99);
  const double var = d->Var();
  const double binom_var = trials * p * (1 - p);
  double rho = 0.5;
  if (binom_var > 0 && trials > 1) rho = NpClip((var / binom_var - 1) / (trials - 1), 0.01, 0.99);
  const double concentration = 1.0 / rho - 1;
  Vec out = {Log(NpClip(p * concentration, 1e-4, 1e4)), Log(NpClip((1 - p) * concentration, 1e-4, 1e4))};
  if (estimate) out.push_back(Log(trials));
  return out;
}

Vec BetaBernoulli(const std::int64_t* label, intp n, int threads) {
  Vec y(static_cast<size_t>(n));
  for (intp i = 0; i < n; i++) y[static_cast<size_t>(i)] = static_cast<double>(label[i]);
  Data d(y.data(), n, threads);
  const double p = NpClip(d.Mean(), 0.01, 0.99);
  double a = p * 2, b = (1 - p) * 2;
  using special::digamma;
  for (int i = 0; i < 100; i++) {
    const double psi_ab = digamma(a + b);
    const double a0 = digamma(0.0 + a), a1 = digamma(1.0 + a), b0 = digamma(0.0 + b), b1 = digamma(1.0 + b);
    a = NpClip(a * (d.MeanOf([=](double v) { return v != 0 ? a1 : a0; }) - psi_ab) / (digamma(a) - psi_ab + 1e-10),
               1e-4, 1e4);
    b = NpClip(b * (d.MeanOf([=](double v) { return v != 0 ? b0 : b1; }) - psi_ab) / (digamma(b) - psi_ab + 1e-10),
               1e-4, 1e4);
  }
  return {Log(a), Log(b)};
}

// (with weights: np.maximum(np.bincount(inverse, weights=w), eps) in place of the
// counts, so that a class without weight does not give an infinite parameter)
Vec Categorical(const std::int64_t* label, intp n, intp k, const double* weight = nullptr) {
  std::vector<intp> count(static_cast<size_t>(k), 0);
  for (intp i = 0; i < n; i++) count[static_cast<size_t>(label[i])]++;
  Vec out;
  if (weight != nullptr) {
    Vec mass(static_cast<size_t>(k), 0.0);
    for (intp i = 0; i < n; i++) mass[static_cast<size_t>(label[i])] += weight[i];
    for (intp j = 0; j < k; j++) {
      if (count[static_cast<size_t>(j)] == 0) Refuse("every class needs at least one row");
      mass[static_cast<size_t>(j)] = std::max(mass[static_cast<size_t>(j)], std::numeric_limits<double>::epsilon());
    }
    const double total = NpSum(mass.data(), k);
    const double log_first = Log(mass[0] / total);
    for (intp j = 1; j < k; j++) out.push_back(Log(mass[static_cast<size_t>(j)] / total) - log_first);
    return out;
  }
  const double log_p0 = Log(static_cast<double>(count[0]) / static_cast<double>(n));
  for (intp j = 0; j < k; j++) {
    if (count[static_cast<size_t>(j)] == 0) Refuse("every class needs at least one row");
    if (j > 0) out.push_back(Log(static_cast<double>(count[static_cast<size_t>(j)]) / static_cast<double>(n)) - log_p0);
  }
  return out;
}

// ---- same optimum as the reference, other route ------------------------------------

// Maximum likelihood for a and b: Newton's method on the two digamma equations,
// from the moment estimate.
Vec Beta(Data* d) {
  if (!(d->Min() > 0 && d->Max() < 1)) Refuse("the beta distribution needs targets in (0, 1)");
  const double mean = d->Mean(), var = d->Var();
  const double s1 = d->MeanOf([](double v) { return std::log(v); });
  const double s2 = d->MeanOf([](double v) { return std::log1p(-v); });
  const double fac = mean * (1 - mean) / var - 1;
  double a = mean * fac, b = (1 - mean) * fac;
  if (!(a > 0 && b > 0) || !std::isfinite(a + b)) Refuse("the beta distribution cannot describe constant targets");
  using special::digamma;
  using special::zeta;
  for (int i = 0; i < 200; i++) {
    const double pab = digamma(a + b), tab = zeta(2.0, a + b);
    const double f1 = digamma(a) - pab - s1, f2 = digamma(b) - pab - s2;
    const double j11 = zeta(2.0, a) - tab, j22 = zeta(2.0, b) - tab, det = j11 * j22 - tab * tab;
    double da = (f1 * j22 + f2 * tab) / det, db = (f2 * j11 + f1 * tab) / det;
    // stay positive
    while (a - da <= 0 || b - db <= 0) {
      da *= 0.5;
      db *= 0.5;
    }
    a -= da;
    b -= db;
    if (std::fabs(da) <= 1e-13 * a && std::fabs(db) <= 1e-13 * b) break;
  }
  if (!std::isfinite(a + b)) Refuse("the beta fit did not converge");
  return {std::log(a), std::log(b)};
}

// The likelihood is maximal at mu = mean for any n; what is left is a bounded
// search over log n.
Vec NegativeBinomial(Data* d) {
  for (intp i = 0; i < d->n(); i++)
    if (!((*d)[i] >= 0 && std::floor((*d)[i]) == (*d)[i]))
      Refuse("NegativeBinomial needs counts: integers that are >= 0.");
  const double mu = std::max(d->Mean(), 1e-3);
  auto nll = [&](double log_n) {
    const double n = std::exp(log_n), p = n / (n + mu), g = special::gammaln(n);
    return -d->MeanOf([=](double y) {
      return special::gammaln(n + y) - special::gammaln(y + 1) - g + n * std::log(p) + special::xlog1py(y, -p);
    });
  };
  const double lo = std::log(1e-4), hi = std::log(1e6);
  // a grid, then golden sections around its best point
  const int kGrid = 48;
  int best = 0;
  double best_f = kInf;
  for (int i = 0; i <= kGrid; i++) {
    const double f = nll(lo + (hi - lo) * i / kGrid);
    if (f < best_f) {
      best_f = f;
      best = i;
    }
  }
  double a = lo + (hi - lo) * std::max(best - 1, 0) / kGrid, b = lo + (hi - lo) * std::min(best + 1, kGrid) / kGrid;
  const double r = 0.6180339887498949;
  double x1 = b - r * (b - a), x2 = a + r * (b - a), f1 = nll(x1), f2 = nll(x2);
  while (b - a > 1e-8) {
    if (f1 <= f2) {
      b = x2;
      x2 = x1;
      f2 = f1;
      x1 = b - r * (b - a);
      f1 = nll(x1);
    } else {
      a = x1;
      x1 = x2;
      f1 = f2;
      x2 = a + r * (b - a);
      f2 = nll(x2);
    }
  }
  return {std::log(mu), 0.5 * (a + b)};
}

// Mean, and the Cholesky factor of the inverse covariance with a log diagonal.
// (with weights: the weighted mean and covariance)
Vec Mvn(const double* y, intp n, intp p, const double* weight = nullptr) {
  const size_t pp = static_cast<size_t>(p);
  Vec mean(pp, 0.0), cov(pp * pp, 0.0);
  double total = 0.0;
  for (intp i = 0; i < n; i++) {
    const double w = weight == nullptr ? 1.0 : weight[i];
    total += w;
    for (size_t j = 0; j < pp; j++) mean[j] += w * y[static_cast<size_t>(i) * pp + j];
  }
  for (double& m : mean) m /= total;
  for (intp i = 0; i < n; i++) {
    const double w = weight == nullptr ? 1.0 : weight[i];
    for (size_t r = 0; r < pp; r++)
      for (size_t c = 0; c <= r; c++)
        cov[r * pp + c] +=
            w * (y[static_cast<size_t>(i) * pp + r] - mean[r]) * (y[static_cast<size_t>(i) * pp + c] - mean[c]);
  }
  for (size_t r = 0; r < pp; r++)
    for (size_t c = 0; c <= r; c++) cov[c * pp + r] = cov[r * pp + c] /= total;
  // the inverse, column by column
  Vec inv(pp * pp);
  for (size_t c = 0; c < pp; c++) {
    Vec a = cov, e(pp, 0.0);
    std::vector<intp> pivots(pp);
    e[c] = 1.0;
    if (lapack::GenericGesv(p, a.data(), e.data(), pivots.data()) != 0)
      Refuse("the covariance matrix of the targets is singular");
    for (size_t r = 0; r < pp; r++) inv[r * pp + c] = e[r];
  }
  Vec out = mean;
  Vec l(pp * pp, 0.0);
  for (size_t r = 0; r < pp; r++)
    for (size_t c = 0; c <= r; c++) {
      double s = inv[r * pp + c];
      for (size_t q = 0; q < c; q++) s -= l[r * pp + q] * l[c * pp + q];
      if (r == c && !(s > 0)) Refuse("the covariance matrix of the targets is singular");
      l[r * pp + c] = r == c ? std::sqrt(s) : s / l[c * pp + c];
      out.push_back(r == c ? std::log(l[r * pp + c]) : l[r * pp + c]);
    }
  return out;
}

// ---- with sample weights ------------------------------------------------------------
// The fits of the classes whose `fit` takes sample_weight (ngboost/distns/*.py).

// np.average(a, weights=w): np.multiply(a, w).sum() / w.sum()
struct Weights {
  const double* w;
  intp n;
  double total;
  Weights(const double* weight, intp rows) : w(weight), n(rows), total(NpSum(weight, rows)) {}
  double Average(const double* a) const {
    Vec product(static_cast<size_t>(n));
    for (intp i = 0; i < n; i++) product[static_cast<size_t>(i)] = a[i] * w[i];
    return NpSum(product.data(), n) / total;
  }
  double Average(const Vec& a) const { return Average(a.data()); }
};

// laplace._weighted_median: the median of the sample in which row i appears w[i]
// times. (np.argsort leaves the order of equal targets to its sorting routine;
// here they keep the order of the rows. That can only matter when half of the
// weight falls exactly at the end of a group of equal targets whose weights do
// not add up exactly.)
double WeightedMedian(const double* y, const Weights& weights) {
  std::vector<intp> order;
  for (intp i = 0; i < weights.n; i++)
    if (weights.w[i] > 0) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [y](intp a, intp b) { return y[a] < y[b]; });
  Vec cum(order.size());
  double running = 0.0;
  for (size_t k = 0; k < order.size(); k++) cum[k] = running = running + weights.w[order[k]];  // np.cumsum
  const double half = cum.back() / 2;
  const size_t i = static_cast<size_t>(std::lower_bound(cum.begin(), cum.end(), half) - cum.begin());  // np.searchsorted
  // np.isclose(cum[i], half): |a - b| <= atol + rtol * |b|
  if (std::fabs(cum[i] - half) <= 1e-8 + 1e-5 * std::fabs(half) && i + 1 < order.size())
    return (y[order[i]] + y[order[i + 1]]) / 2;
  return y[order[i]];
}

// utils.weighted_mle for Weibull: the rows of positive weight; their unweighted
// fit; and from there, unless all the weights are equal, Nelder-Mead on the
// weighted mean of -logpdf with minimize's options xatol 1e-10, fatol 1e-14 and
// 10,000 iterations.
Vec WeibullWeighted(const double* y, const double* weight, intp n, int threads, bool* fp_error) {
  Vec ys, ws;
  for (intp i = 0; i < n; i++)
    if (weight[i] > 0) {
      ys.push_back(y[i]);
      ws.push_back(weight[i]);
    }
  const intp m = static_cast<intp>(ys.size());
  Data d(ys.data(), m, threads);
  const Vec start = Weibull(&d);
  *fp_error = d.fp_error();
  bool equal = true;
  for (double v : ws) equal = equal && v == ws[0];
  if (equal) return start;
  const Weights weights(ws.data(), m);
  const rows::WeibullLog<HostMath> row;  // its score is -Weibull(params).logpdf(y)
  Vec logpdf(static_cast<size_t>(m));
  auto negative_log_likelihood = [&](const Vec& params) {
    ParallelFor(m, threads, 4096, [&](intp b, intp e) {
      for (intp i = b; i < e; i++) {
        rows::RowT target{};
        target.y = ys[static_cast<size_t>(i)];
        target.event = 1;
        logpdf[static_cast<size_t>(i)] = -row.Score(params.data(), target);
      }
    });
    return -weights.Average(logpdf);
  };
  return NelderMead(negative_log_likelihood, start, 1e-10, 1e-14, 10000);
}

}  // namespace

StartingFit FitMarginal(const KernelSpec& spec, const Targets& t, intp n, const double* weight, int n_threads,
                        double start_df) {
  if (weight == nullptr) return FitMarginal(spec, t, n, n_threads, start_df);
  if (n < 1) Refuse("no targets");
  intp positive = 0;
  for (intp i = 0; i < n; i++) positive += weight[i] > 0;
  if (positive == 0) Refuse("the weights must have at least one positive value");
  const std::string& name = spec.dist;
  const bool takes_weights = name == "Normal" || name == "NormalFixedVar" || name == "NormalFixedMean" ||
                             name == "LogNormal" || name == "Exponential" || name == "HalfNormal" ||
                             name == "Laplace" || name == "Poisson" || name == "Weibull" || name == "MVN" ||
                             name == "MVNExact" || name == "Categorical";
  if (!takes_weights) {
    // Dist.fit(Y[sample_weight > 0])
    Vec y;
    std::vector<std::int64_t> label;
    std::vector<std::uint8_t> event;
    for (intp i = 0; i < n; i++) {
      if (!(weight[i] > 0)) continue;
      if (t.y != nullptr) y.insert(y.end(), t.y + i * t.y_dim, t.y + (i + 1) * t.y_dim);
      if (t.label != nullptr) label.push_back(t.label[i]);
      if (t.event != nullptr) event.push_back(t.event[i]);
    }
    Targets kept = t;
    kept.y = t.y != nullptr ? y.data() : nullptr;
    kept.label = t.label != nullptr ? label.data() : nullptr;
    kept.event = t.event != nullptr ? event.data() : nullptr;
    return FitMarginal(spec, kept, positive, n_threads, start_df);
  }

  StartingFit fit;
  Vec& out = fit.params;
  if (name == "Categorical") {
    if (t.label == nullptr) Refuse("this distribution needs class labels");
    out = Categorical(t.label, n, spec.size, weight);
    return fit;
  }
  if (t.y == nullptr) Refuse("this distribution needs numeric targets");
  for (intp i = 0; i < n * t.y_dim; i++)
    if (!std::isfinite(t.y[i])) Refuse("The data contains non-finite values.");
  if (name == "MVN" || name == "MVNExact") {
    fit.exact = false;
    out = Mvn(t.y, n, t.y_dim, weight);
    return fit;
  }
  const Weights weights(weight, n);
  Data d(t.y, n, n_threads);
  // np.sqrt(np.average((Y - m) ** 2, weights=w))
  auto spread = [&](Data* data, double m) {
    return std::sqrt(weights.Average(data->Map([m](double v) { return (v - m) * (v - m); })));
  };
  if (name == "Normal") {
    const double m = weights.Average(t.y);
    out = {m, Log(spread(&d, m))};
  } else if (name == "NormalFixedVar") {
    out = {weights.Average(t.y)};
  } else if (name == "NormalFixedMean") {
    out = {Log(std::sqrt(weights.Average(d.Map([](double v) { return v * v; }))))};
  } else if (name == "LogNormal") {
    if (d.Min() <= 0) Refuse("the log-normal distribution needs targets > 0");
    const Vec logs = d.Map([](double v) { return Log(v); });
    Data l(logs.data(), n, n_threads);
    const double m = weights.Average(logs);
    out = {m, Log(spread(&l, m))};
  } else if (name == "Exponential") {
    out = {Log(weights.Average(t.y))};
  } else if (name == "HalfNormal") {
    if (d.Min() < 0) Refuse("the half-normal distribution needs targets >= 0");
    out = {Log(std::sqrt(weights.Average(d.Map([](double v) { return v * v; }))))};
  } else if (name == "Laplace") {
    const double m = WeightedMedian(t.y, weights);
    out = {m, Log(weights.Average(d.Map([m](double v) { return std::fabs(v - m); })))};
  } else if (name == "Poisson") {
    for (intp i = 0; i < n; i++)
      if (!(t.y[i] >= 0 && std::floor(t.y[i]) == t.y[i])) Refuse("Poisson needs counts: integers that are >= 0.");
    out = {Log(weights.Average(t.y))};  // (with weights the reference takes the mean too)
  } else {  // Weibull
    bool fp_error = false;
    out = WeibullWeighted(t.y, weight, n, n_threads, &fp_error);
    fit.fp_error = fp_error;
  }
  fit.fp_error = fit.fp_error || d.fp_error();
  return fit;
}

StartingFit FitMarginal(const KernelSpec& spec, const Targets& t, intp n, int n_threads, double start_df) {
  if (n < 1) Refuse("no targets");
  StartingFit fit;
  Vec& out = fit.params;
  const std::string& name = spec.dist;
  if (name == "Categorical" || name == "BetaBernoulli") {
    if (t.label == nullptr) Refuse("this distribution needs class labels");
    out = name == "Categorical" ? Categorical(t.label, n, spec.size) : BetaBernoulli(t.label, n, n_threads);
    return fit;
  }
  if (t.y == nullptr) Refuse("this distribution needs numeric targets");
  for (intp i = 0; i < n * t.y_dim; i++)
    if (!std::isfinite(t.y[i])) Refuse("The data contains non-finite values.");
  if (name == "MVN" || name == "MVNExact") {
    fit.exact = false;
    out = Mvn(t.y, n, t.y_dim);
    return fit;
  }
  Data d(t.y, n, n_threads);
  if (name == "Normal") {
    const double m = d.Mean();
    out = {m, Log(NormalScale(&d, m))};
  } else if (name == "NormalFixedVar") {
    out = {d.Mean()};
  } else if (name == "NormalFixedMean") {
    out = {Log(NormalScale(&d, 0.0))};  // norm.fit(Y, floc=0): the mean is fixed at 0
  } else if (name == "LogNormal") {
    if (d.Min() <= 0) Refuse("the log-normal distribution needs targets > 0");
    const Vec logs = d.Map([](double v) { return Log(v); });
    Data l(logs.data(), n, n_threads);
    const double m = l.Mean();
    out = {m, Log(NormalScale(&l, m))};
  } else if (name == "Exponential") {
    const double m = d.Min(), s = d.Mean() - m;
    out = {Log(m + s)};
  } else if (name == "Laplace") {
    out = Laplace(&d);
  } else if (name == "HalfNormal") {
    if (d.Min() < 0) Refuse("the half-normal distribution needs targets >= 0");
    out = {Log(std::pow(d.MeanOf([](double v) { return (v - 0.0) * (v - 0.0); }), 0.5))};
  } else if (name == "Gamma") {
    out = Gamma(&d);
  } else if (name == "Weibull") {
    out = Weibull(&d);
  } else if (name == "T") {
    const Vec x = StudentT(&d, start_df, false);
    out = {x[0], Log(x[1]), Log(start_df)};
  } else if (name == "TFixedDf") {
    const Vec x = StudentT(&d, spec.param, false);
    out = {x[0], Log(x[1])};
  } else if (name == "TFixedDfFixedVar") {
    out = StudentT(&d, spec.param, true);
  } else if (name == "LogitNormal") {
    out = LogitNormal(&d);
  } else if (name == "BetaBinomial") {
    out = BetaBinomial(&d, static_cast<double>(spec.size));
  } else if (name == "BetaBinomialEstN") {
    out = BetaBinomial(&d, 0.0);
  } else if (name == "Beta") {
    fit.exact = false;
    out = Beta(&d);
  } else if (name == "Poisson") {
    for (intp i = 0; i < n; i++)
      if (!(t.y[i] >= 0 && std::floor(t.y[i]) == t.y[i])) Refuse("Poisson needs counts: integers that are >= 0.");
    fit.exact = false;  // L-BFGS-B moves away from the mean by about 1e-8
    out = {Log(d.Mean())};
  } else if (name == "NegativeBinomial") {
    fit.exact = false;
    out = NegativeBinomial(&d);
  } else {
    Refuse("no starting fit for the distribution " + name);
  }
  fit.fp_error = d.fp_error();
  return fit;
}

}  // namespace ngb
