// The distributions whose metric has no closed form: ngboost/distns/
// betabinomial.py, negative_binomial.py and logitnormal.py. The reference
// averages the outer products of 100 sampled gradients (LogScore.metric), drawing
// from NumPy's global random state; NativeManifold does the averaging, the kernels
// here supply the samples. The score formulas are transcriptions of the code
// SymPy 1.14.0 generates; ngboost_neo/distns/_generated.py compares them with it
// before they are used.
#include <cmath>
#include <limits>
#include <stdexcept>

#include "dist/kernel.h"
#include "dist/kernels_decl.h"
#include "dist/rows.h"
#include "dist/scipy_compat.h"
#include "numerics/npmath.h"
#include "numerics/special.h"

namespace ngb {
namespace {

using npmath::Exp;
using npmath::Log;
using special::digamma;
using special::gammaln;
using rows::FiniteGrad;
using rows::FiniteScore;
using rows::NpClip;

// The parameter as the class stores it, and as the generated code sees it.
double Stored(double internal) { return Exp(NpClip(internal, -150.0, 700.0)); }
double Param(double internal) { return rows::LogParam<HostMath>(internal); }

// The largest count that is exact in a double.
constexpr double kMaxCount = 9007199254740992.0;

class MonteCarloKernel : public DistKernel {
 public:
  explicit MonteCarloKernel(intp k) : k_(k) {}
  intp n_params() const override { return k_; }
  bool monte_carlo() const override { return true; }
  void Metric(const double*, intp, double*) const override {
    throw std::logic_error("this metric needs a random stream");
  }
  void Score(const double* p, const Targets& t, intp n, double* out) const override {
    for (intp i = 0; i < n; i++) out[i] = FiniteScore(ScoreRow(p + i * k_, t.y[i]));
  }
  void DScore(const double* p, const Targets& t, intp n, double* out) const override {
    for (intp i = 0; i < n; i++) {
      DScoreRow(p + i * k_, t.y[i], out + i * k_);
      for (intp j = 0; j < k_; j++) out[i * k_ + j] = FiniteGrad(out[i * k_ + j]);
    }
  }

 protected:
  virtual double ScoreRow(const double* p, double y) const = 0;
  virtual void DScoreRow(const double* p, double y, double* out) const = 0;
  // ExpectedMetric for a row form of dist/rows.h
  template <class Row>
  bool Expected(const Row& row, const double* p, intp n, double* out) const {
    bool ok = true;
    for (intp i = 0; i < n; i++) {
      row.Metric(p + i * k_, out + i * k_ * k_);
      ok = ok && out[i * k_ * k_] != 0.0;  // zeros: not computed
    }
    return ok;
  }
  intp k_;
};

// BetaBinomial(n fixed): params = (log alpha, log beta); BetaBinomialEstN adds log n.
class BetaBinomialKernel final : public MonteCarloKernel {
 public:
  // n = 0: estimated
  explicit BetaBinomialKernel(intp n) : MonteCarloKernel(n == 0 ? 3 : 2), n_(n) {}
  bool ExpectedMetric(const double* p, intp n, double* out) const override {
    if (n_ > rows::kMaxMetricTerms) return false;
    return Expected(rows::BetaBinomialLog<HostMath>(static_cast<int>(n_)), p, n, out);
  }
  bool Sample(const double* p, intp n, LegacyRandom* rng, double* out) const override {
    // all success probabilities first, then all counts
    for (intp i = 0; i < n; i++) {
      const double a = Stored(p[i * k_]), b = Stored(p[i * k_ + 1]);
      if (!(a > 0.0 && b > 0.0)) return false;
      out[i] = rng->Beta(a, b);
      if (!(out[i] >= 0.0 && out[i] <= 1.0)) return false;
    }
    for (intp i = 0; i < n; i++) {
      double trials = static_cast<double>(n_);
      if (n_ == 0) {
        trials = std::floor(Stored(p[i * k_ + 2]));
        if (!(trials < kMaxCount)) return false;
        if (trials < 1.0) trials = 1.0;
      }
      out[i] = static_cast<double>(rng->Binomial(static_cast<std::int64_t>(trials), out[i]));
    }
    return true;
  }

 protected:
  double Trials(const double* p) const { return n_ == 0 ? Param(p[2]) : static_cast<double>(n_); }
  double ScoreRow(const double* p, double y) const override {
    const double a = Param(p[0]), b = Param(p[1]), n = Trials(p);
    return Log(special::gamma(y + 1)) - Log(special::gamma(n + 1)) + gammaln(b) + gammaln(a) - gammaln(y + a) -
           gammaln(b + a) + gammaln(-y + n + 1) - gammaln(-y + n + b) + gammaln(n + b + a);
  }
  void DScoreRow(const double* p, double y, double* out) const override {
    const double a = Param(p[0]), b = Param(p[1]), n = Trials(p);
    out[0] = a * (digamma(a) - digamma(y + a) - digamma(b + a) + digamma(n + b + a));
    out[1] = b * (digamma(b) - digamma(b + a) - digamma(-y + n + b) + digamma(n + b + a));
    if (n_ == 0) out[2] = n * (-digamma(n + 1) + digamma(-y + n + 1) - digamma(-y + n + b) + digamma(n + b + a));
  }

 private:
  intp n_;
};

// params = (log mu, log n)
class NegativeBinomialKernel final : public MonteCarloKernel {
 public:
  NegativeBinomialKernel() : MonteCarloKernel(2) {}
  void UseStableForms() override { stable_ = true; }
  bool ExpectedMetric(const double* p, intp n, double* out) const override {
    return Expected(rows::NegativeBinomialLog<HostMath>(), p, n, out);
  }
  bool Sample(const double* p, intp n, LegacyRandom* rng, double* out) const override {
    // the frozen distribution refuses the whole array if one row is invalid
    for (intp i = 0; i < n; i++) {
      const double mu = Stored(p[i * 2]), size = Stored(p[i * 2 + 1]), prob = size / (size + mu);
      if (!(size > 0.0 && size <= rows::kInf && prob > 0.0 && prob <= 1.0)) return false;
    }
    for (intp i = 0; i < n; i++) {
      const double mu = Stored(p[i * 2]), size = Stored(p[i * 2 + 1]);
      const std::int64_t y = rng->NegativeBinomial(size, size / (size + mu));
      if (y < 0 || static_cast<double>(y) > kMaxCount) return false;
      out[i] = static_cast<double>(y);
    }
    return true;
  }

 protected:
  double ScoreRow(const double* p, double y) const override {
    const double mu = Param(p[0]), n = Param(p[1]);
    if (stable_) return rows::NegativeBinomialLog<HostMath>().Nll(mu, n, y);
    return -y * Log(mu / (n + mu)) - n * Log(n / (n + mu)) + Log(special::gamma(y + 1)) + gammaln(n) - gammaln(y + n);
  }
  void DScoreRow(const double* p, double y, double* out) const override {
    const double mu = Param(p[0]), n = Param(p[1]);
    if (stable_) {
      rows::NegativeBinomialLog<HostMath>().Gradient(mu, n, n < 64.0 ? digamma(n) : 0.0, y, out);
      return;
    }
    out[0] = mu * (-y * (n + mu) * (-mu / ((n + mu) * (n + mu)) + 1.0 / (n + mu)) / mu + n / (n + mu));
    out[1] = n * (y / (n + mu) - (n + mu) * (-n / ((n + mu) * (n + mu)) + 1.0 / (n + mu)) - Log(n / (n + mu)) +
                  digamma(n) - digamma(y + n));
  }

 private:
  bool stable_ = false;
};

// params = (mu, log sigma), y in (0, 1)
class LogitNormalKernel final : public MonteCarloKernel {
 public:
  LogitNormalKernel() : MonteCarloKernel(2) {}
  bool ExpectedMetric(const double* p, intp n, double* out) const override {
    return Expected(rows::LogitNormalLog<HostMath>(), p, n, out);
  }
  bool Sample(const double* p, intp n, LegacyRandom* rng, double* out) const override {
    for (intp i = 0; i < n; i++)
      if (!(Stored(p[i * 2 + 1]) >= 0.0)) return false;
    for (intp i = 0; i < n; i++) out[i] = 1.0 / (1.0 + Exp(-rng->Normal(p[i * 2], Stored(p[i * 2 + 1]))));
    return true;
  }

 protected:
  double ScoreRow(const double* p, double y) const override {
    const double mu = p[0], s = Param(p[1]);
    const double d = -mu + Log(y / (1 - y));
    return Log(y) + Log(s) + Log(1 - y) + 0.5 * Log(2 * rows::kPi) + 0.5 * (d * d) / (s * s);
  }
  void DScoreRow(const double* p, double y, double* out) const override {
    const double mu = p[0], s = Param(p[1]);
    const double d = -mu + Log(y / (1 - y));
    out[0] = 0.5 * (2 * mu - 2 * Log(y / (1 - y))) / (s * s);
    out[1] = s * (1.0 / s - (d * d) / npmath::Pow(s, 3.0));
  }
};

}  // namespace

std::unique_ptr<DistKernel> MakeMonteCarloKernel(const KernelSpec& spec) {
  if (spec.score != "LogScore" || spec.censored) return nullptr;
  if (spec.dist == "BetaBinomial" && spec.size >= 1) return std::make_unique<BetaBinomialKernel>(spec.size);
  if (spec.dist == "BetaBinomialEstN") return std::make_unique<BetaBinomialKernel>(0);
  if (spec.dist == "NegativeBinomial") return std::make_unique<NegativeBinomialKernel>();
  if (spec.dist == "LogitNormal") return std::make_unique<LogitNormalKernel>();
  return nullptr;
}

}  // namespace ngb
