// See legacy.h. The expressions are NumPy's, term by term.
#include "rng/legacy.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace ngb {

double LegacyRandom::Gauss() {
  if (has_gauss) {
    const double temp = gauss;
    has_gauss = false;
    gauss = 0.0;
    return temp;
  }
  double f, x1, x2, r2;
  do {
    x1 = 2.0 * Uniform() - 1.0;
    x2 = 2.0 * Uniform() - 1.0;
    r2 = x1 * x1 + x2 * x2;
  } while (r2 >= 1.0 || r2 == 0.0);
  f = std::sqrt(-2.0 * std::log(r2) / r2);
  gauss = f * x1;
  has_gauss = true;
  return f * x2;
}

double LegacyRandom::StandardExponential() { return -std::log(1.0 - Uniform()); }

double LegacyRandom::StandardGamma(double shape) {
  double b, c, U, V, X, Y;
  if (shape == 1.0) return StandardExponential();
  if (shape == 0.0) return 0.0;
  if (shape < 1.0) {
    for (;;) {
      U = Uniform();
      V = StandardExponential();
      if (U <= 1.0 - shape) {
        X = std::pow(U, 1. / shape);
        if (X <= V) return X;
      } else {
        Y = -std::log((1 - U) / shape);
        X = std::pow(1.0 - shape + shape * Y, 1. / shape);
        if (X <= (V + Y)) return X;
      }
    }
  }
  b = shape - 1. / 3.;
  c = 1. / std::sqrt(9 * b);
  for (;;) {
    do {
      X = Gauss();
      V = 1.0 + c * X;
    } while (V <= 0.0);
    V = V * V * V;
    U = Uniform();
    if (U < 1.0 - 0.0331 * (X * X) * (X * X)) return (b * V);
    if (std::log(U) < 0.5 * X * X + b * (1. - V + std::log(V))) return (b * V);
  }
}

double LegacyRandom::Normal(double loc, double scale) { return loc + scale * Gauss(); }

double LegacyRandom::Beta(double a, double b) {
  if ((a <= 1.0) && (b <= 1.0)) {
    while (true) {
      const double U = Uniform(), V = Uniform();
      const double X = std::pow(U, 1.0 / a), Y = std::pow(V, 1.0 / b);
      if ((X + Y) <= 1.0) {
        if (X + Y > 0) return X / (X + Y);
        double logX = std::log(U) / a, logY = std::log(V) / b;
        const double logM = logX > logY ? logX : logY;
        logX -= logM;
        logY -= logM;
        return std::exp(logX - std::log(std::exp(logX) + std::exp(logY)));
      }
    }
  }
  const double Ga = StandardGamma(a), Gb = StandardGamma(b);
  return Ga / (Ga + Gb);
}

std::int64_t LegacyRandom::BinomialInversion(std::int64_t n, double p) {
  const double q = 1.0 - p;
  const double qn = std::exp(n * std::log(q));
  const double np = n * p;
  const std::int64_t bound = static_cast<std::int64_t>(std::min<double>(n, np + 10.0 * std::sqrt(np * q + 1)));
  std::int64_t X = 0;
  double px = qn, U = Uniform();
  while (U > px) {
    X++;
    if (X > bound) {
      X = 0;
      px = qn;
      U = Uniform();
    } else {
      U -= px;
      px = ((n - X + 1) * p * px) / (X * q);
    }
  }
  return X;
}

std::int64_t LegacyRandom::BinomialBtpe(std::int64_t n, double p) {
  double a, u, v, s, F, rho, t, A, nrq, x1, x2, f1, f2, z, z2, w, w2, x;
  std::int64_t y, k, i;
  const double r = std::min(p, 1.0 - p);
  const double q = 1.0 - r;
  const double fm = n * r + r;
  const std::int64_t m = static_cast<std::int64_t>(std::floor(fm));
  const double p1 = std::floor(2.195 * std::sqrt(n * r * q) - 4.6 * q) + 0.5;
  const double xm = m + 0.5;
  const double xl = xm - p1;
  const double xr = xm + p1;
  const double c = 0.134 + 20.5 / (15.3 + m);
  a = (fm - xl) / (fm - xl * r);
  const double laml = a * (1.0 + a / 2.0);
  a = (xr - fm) / (xr * q);
  const double lamr = a * (1.0 + a / 2.0);
  const double p2 = p1 * (1.0 + 2.0 * c);
  const double p3 = p2 + c / laml;
  const double p4 = p3 + c / lamr;

  for (;;) {
    nrq = n * r * q;
    u = Uniform() * p4;
    v = Uniform();
    if (u <= p1) {
      y = static_cast<std::int64_t>(std::floor(xm - p1 * v + u));
      break;
    }
    if (u <= p2) {
      x = xl + (u - p1) / c;
      v = v * c + 1.0 - std::fabs(m - x + 0.5) / p1;
      if (v > 1.0) continue;
      y = static_cast<std::int64_t>(std::floor(x));
    } else if (u <= p3) {
      y = static_cast<std::int64_t>(std::floor(xl + std::log(v) / laml));
      if ((y < 0) || (v == 0.0)) continue;
      v = v * (u - p2) * laml;
    } else {
      y = static_cast<std::int64_t>(std::floor(xr - std::log(v) / lamr));
      if ((y > n) || (v == 0.0)) continue;
      v = v * (u - p3) * lamr;
    }
    k = std::llabs(y - m);
    if (!((k > 20) && (k < ((nrq) / 2.0 - 1)))) {
      s = r / q;
      a = s * (n + 1);
      F = 1.0;
      if (m < y) {
        for (i = m + 1; i <= y; i++) F *= (a / i - s);
      } else if (m > y) {
        for (i = y + 1; i <= m; i++) F /= (a / i - s);
      }
      if (v > F) continue;
      break;
    }
    rho = (k / (nrq)) * ((k * (k / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
    t = -k * k / (2 * nrq);
    A = std::log(v);
    if (A < (t - rho)) break;
    if (A > (t + rho)) continue;
    x1 = static_cast<double>(y) + 1;
    f1 = static_cast<double>(m) + 1;
    z = static_cast<double>(n) + 1 - static_cast<double>(m);
    w = static_cast<double>(n) - static_cast<double>(y) + 1;
    x2 = x1 * x1;
    f2 = f1 * f1;
    z2 = z * z;
    w2 = w * w;
    if (A > (xm * std::log(f1 / x1) + (n - m + 0.5) * std::log(z / w) + (y - m) * std::log(w * r / (x1 * q)) +
             (13680. - (462. - (132. - (99. - 140. / f2) / f2) / f2) / f2) / f1 / 166320. +
             (13680. - (462. - (132. - (99. - 140. / z2) / z2) / z2) / z2) / z / 166320. +
             (13680. - (462. - (132. - (99. - 140. / x2) / x2) / x2) / x2) / x1 / 166320. +
             (13680. - (462. - (132. - (99. - 140. / w2) / w2) / w2) / w2) / w / 166320.))
      continue;
    break;
  }
  if (p > 0.5) y = n - y;
  return y;
}

std::int64_t LegacyRandom::Binomial(std::int64_t n, double p) {
  if (p <= 0.5) return p * n <= 30.0 ? BinomialInversion(n, p) : BinomialBtpe(n, p);
  const double q = 1.0 - p;
  return n - (q * n <= 30.0 ? BinomialInversion(n, q) : BinomialBtpe(n, q));
}

namespace {

double LogGam(double x) {
  static const double a[10] = {8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04,
                               -5.952380952380952e-04, 8.417508417508418e-04, -1.917526917526918e-03,
                               6.410256410256410e-03, -2.955065359477124e-02, 1.796443723688307e-01,
                               -1.39243221690590e+00};
  std::int64_t n;
  if ((x == 1.0) || (x == 2.0)) return 0.0;
  if (x < 7.0) {
    n = static_cast<std::int64_t>(7 - x);
  } else {
    n = 0;
  }
  double x0 = x + n;
  const double x2 = (1.0 / x0) * (1.0 / x0);
  const double lg2pi = 1.8378770664093453e+00;
  double gl0 = a[9];
  for (int k = 8; k >= 0; k--) {
    gl0 *= x2;
    gl0 += a[k];
  }
  double gl = gl0 / x0 + 0.5 * lg2pi + (x0 - 0.5) * std::log(x0) - x0;
  if (x < 7.0) {
    for (std::int64_t k = 1; k <= n; k++) {
      gl -= std::log(x0 - 1.0);
      x0 -= 1.0;
    }
  }
  return gl;
}

}  // namespace

std::int64_t LegacyRandom::Poisson(double lam) {
  if (lam >= 10) {
    const double slam = std::sqrt(lam);
    const double loglam = std::log(lam);
    const double b = 0.931 + 2.53 * slam;
    const double a = -0.059 + 0.02483 * b;
    const double invalpha = 1.1239 + 1.1328 / (b - 3.4);
    const double vr = 0.9277 - 3.6224 / (b - 2);
    while (true) {
      const double U = Uniform() - 0.5;
      const double V = Uniform();
      const double us = 0.5 - std::fabs(U);
      const std::int64_t k = static_cast<std::int64_t>(std::floor((2 * a / us + b) * U + lam + 0.43));
      if ((us >= 0.07) && (V <= vr)) return k;
      if ((k < 0) || ((us < 0.013) && (V > us))) continue;
      if ((std::log(V) + std::log(invalpha) - std::log(a / (us * us) + b)) <=
          (-lam + static_cast<double>(k) * loglam - LogGam(static_cast<double>(k) + 1)))
        return k;
    }
  }
  if (lam == 0) return 0;
  const double enlam = std::exp(-lam);
  std::int64_t X = 0;
  double prod = 1.0;
  while (true) {
    prod *= Uniform();
    if (prod > enlam) {
      X += 1;
    } else {
      return X;
    }
  }
}

std::int64_t LegacyRandom::NegativeBinomial(double n, double p) {
  const double Y = ((1 - p) / p) * StandardGamma(n);
  return Poisson(Y);
}

}  // namespace ngb
