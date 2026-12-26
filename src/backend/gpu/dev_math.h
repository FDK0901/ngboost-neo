// The GPU's functions for the row formulas of dist/rows.h: the device's own
// exp / log / erfc / lgamma, and short implementations of the special functions
// the device has none for. They agree with the CPU's (dist/scipy_compat.h:
// HostMath) to rounding, not bit for bit; results on a GPU are compared with
// the CPU's to a tolerance.
#pragma once

#include <cmath>

#include "dist/rows.h"

namespace ngb {

struct DevMath {
  NGB_HD static double Exp(double x) { return exp(x); }
  NGB_HD static double Log(double x) { return log(x); }
  NGB_HD static double Log1p(double x) { return log1p(x); }
  NGB_HD static double Pow(double x, double y) { return pow(x, y); }

  // The constants of rows::ConstantValues, as NumPy evaluates them (printed
  // with repr, so these are the host's doubles).
  NGB_HD static rows::ConstantValues C() {
    rows::ConstantValues c;
    c.norm_pdf_C = 2.5066282746310002;
    c.norm_pdf_logC = 0.9189385332046727;
    c.sqrt_pi = 1.7724538509055159;
    c.inv_sqrt_pi = 0.5641895835477563;
    c.two_sqrt_pi = 3.5449077018110318;
    c.sqrt_2 = 1.4142135623730951;
    c.log_pi = 1.1447298858494002;
    c.half_log_2_over_pi = -0.2257913526447274;
    c.sqrt_2pi = 2.5066282746310002;
    c.log_param_min = 7.175095973164411e-66;
    c.log_param_max = 1.0142320547350045e+304;
    return c;
  }

  // scipy.special.ndtr (xsf: erf near zero, erfc in the tails)
  NGB_HD static double ndtr(double a) {
    if (a != a) return a;
    const double x = a * 0.70710678118654752440;
    const double z = fabs(x);
    if (z < 1.0) return 0.5 + 0.5 * erf(x);
    const double y = 0.5 * erfc(z);
    return x > 0 ? 1.0 - y : y;
  }
  // exp(u^2) erfc(u) for u > 0.7: the product while both factors are within a
  // float's range (Metal computes in pairs of floats), then the asymptotic series
  //   1 / (u sqrt(pi)) (1 - 1 / (2 u^2) + 3 / (2 u^2)^2 - 15 / (2 u^2)^3 + ...),
  // whose smallest term at u = 6 is below 1e-15.
  NGB_HD static double erfcx_tail(double u) {
    if (u < 6.0) return exp(u * u) * erfc(u);
    const double r = 1.0 / (2.0 * u * u);
    double term = 1.0, sum = 1.0, odd = 1.0;
    int n = 0;
    while (n < 40) {
      const double next = -term * odd * r;
      if (fabs(next) < 1e-17 || fabs(next) >= fabs(term)) break;
      term = next;
      sum = sum + term;
      odd = odd + 2.0;
      n = n + 1;
    }
    return sum / (u * 1.7724538509055160273);
  }
  // scipy.special.log_ndtr (xsf): log(erfcx(-t) / 2) - t^2 below -1, log1p(-erfc(t) / 2) from there
  NGB_HD static double log_ndtr(double x) {
    const double t = x * 0.70710678118654752440;
    if (x < -1.0) return log(erfcx_tail(-t) / 2.0) - t * t;
    return log1p(-erfc(t) / 2.0);
  }
  NGB_HD static double sp_expm1(double x) { return expm1(x); }
  // scipy.special.xlogy: 0 where x == 0 and y is not nan
  NGB_HD static double xlogy(double x, double y) { return (x == 0.0 && !(y != y)) ? 0.0 : x * log(y); }
  NGB_HD static double gammaln(double x) { return lgamma(x); }

  // digamma: recurrence up to x >= 10, then the asymptotic series.
  NGB_HD static double digamma(double x) {
    if (x != x) return x;
    if (x == rows::kInf) return x;
    if (x == -rows::kInf) return rows::kNaN;
    if (x == 0.0) return copysign(rows::kInf, -x);
    double result = 0.0;
    if (x < 0.0) {
      if (x == floor(x)) return rows::kNaN;
      // reflection: psi(x) = psi(1 - x) - pi / tan(pi x)
      result = -rows::kPi / tan(rows::kPi * x);
      x = 1.0 - x;
    }
    while (x < 10.0) {
      result -= 1.0 / x;
      x += 1.0;
    }
    const double z = 1.0 / (x * x);
    const double y =
        z * (8.33333333333333333333e-2 -
             z * (8.33333333333333333333e-3 -
                  z * (3.96825396825396825397e-3 -
                       z * (4.16666666666666666667e-3 -
                            z * (7.57575757575757575758e-3 -
                                 z * (2.10927960927960927961e-2 - z * 8.33333333333333333333e-2))))));
    return result + log(x) - 0.5 / x - y;
  }

  // polygamma(1, x) = zeta(2, x) for x > 0: recurrence up to x >= 10, then the
  // asymptotic series 1/x + 1/(2 x^2) + sum B_2k / x^(2k+1).
  NGB_HD static double zeta2(double x) {
    if (x != x) return x;
    if (x <= 0.0) return x == floor(x) ? rows::kInf : rows::kNaN;
    double result = 0.0;
    while (x < 10.0) {
      result += 1.0 / (x * x);
      x += 1.0;
    }
    const double z = 1.0 / (x * x);
    const double y =
        z * (1.0 / 6 -
             z * (1.0 / 30 -
                  z * (1.0 / 42 - z * (1.0 / 30 - z * (5.0 / 66 - z * (691.0 / 2730 - z * (7.0 / 6)))))));
    return result + (1.0 + 0.5 / x + y) / x;
  }

  // scipy.special.poch(a, 0.5) = Gamma(a + 1/2) / Gamma(a) for a > 0. For
  // large a the difference of two log-gammas loses digits, so the series
  //   log = log(a) / 2 - 1/(8a) + 1/(192 a^3) - 1/(640 a^5) + 17/(14336 a^7)
  // is used instead.
  NGB_HD static double poch_half(double a) {
    if (a != a) return a;
    if (a > 50.0) {
      const double r = 1.0 / a, r2 = r * r;
      return sqrt(a) * exp(r * (-0.125 + r2 * (1.0 / 192 - r2 * (1.0 / 640 - r2 * (17.0 / 14336)))));
    }
    return exp(lgamma(a + 0.5) - lgamma(a));
  }
};

}  // namespace ngb
