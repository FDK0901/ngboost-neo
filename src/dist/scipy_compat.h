// The CPU's functions for the row formulas of dist/rows.h: NumPy's exp, log,
// log1p and power (numerics/npmath.h), SciPy's special functions
// (numerics/special.h) and the module-level constants of scipy.stats, each
// evaluated the way NumPy evaluates it. With these the rows return the bits of
// the Python reference.
#pragma once

#include <cmath>

#include "dist/rows.h"
#include "numerics/npmath.h"
#include "numerics/special.h"

namespace ngb {
namespace sp {

using rows::kInf;
using rows::kNaN;
using rows::kPi;

inline rows::ConstantValues ComputeConstants() {
  rows::ConstantValues c;
  c.norm_pdf_C = std::sqrt(2 * kPi);                      // np.sqrt(2*np.pi)
  c.norm_pdf_logC = npmath::Log(std::sqrt(2 * kPi));      // np.log(_norm_pdf_C)
  c.sqrt_pi = std::sqrt(kPi);                             // np.sqrt(np.pi)
  c.inv_sqrt_pi = 1 / std::sqrt(kPi);                     // 1 / np.sqrt(np.pi)
  c.two_sqrt_pi = 2 * std::sqrt(kPi);                     // 2 * np.sqrt(np.pi)
  c.sqrt_2 = std::sqrt(2.0);                              // np.sqrt(2)
  c.log_pi = npmath::Log(kPi);                            // np.log(np.pi)
  c.half_log_2_over_pi = 0.5 * npmath::Log(2.0 / kPi);    // 0.5 * np.log(2.0/np.pi)
  c.sqrt_2pi = std::sqrt(2 * kPi);                        // np.sqrt(2 * np.pi)
  c.log_param_min = npmath::Exp(-150.0);                  // np.exp(-150)
  c.log_param_max = npmath::Exp(700.0);                   // np.exp(700)
  return c;
}
inline rows::ConstantValues& MutableConstants() {
  static rows::ConstantValues c = ComputeConstants();
  return c;
}
inline const rows::ConstantValues& C() { return MutableConstants(); }
// Called when the functions behind npmath change (numerics/npmath.cc: Bind).
inline void RefreshConstants() { MutableConstants() = ComputeConstants(); }

}  // namespace sp

struct HostMath {
  static double Exp(double x) { return npmath::Exp(x); }
  static double Log(double x) { return npmath::Log(x); }
  static double Log1p(double x) { return npmath::Log1p(x); }
  static double Pow(double x, double y) { return npmath::Pow(x, y); }
  static const rows::ConstantValues& C() { return sp::C(); }
  static double ndtr(double x) { return special::ndtr(x); }
  static double log_ndtr(double x) { return special::log_ndtr(x); }
  static double sp_expm1(double x) { return special::expm1(x); }  // scipy.special.expm1
  static double xlogy(double x, double y) { return special::xlogy(x, y); }
  static double gammaln(double x) { return special::gammaln(x); }
  static double digamma(double x) { return special::digamma(x); }
  static double zeta2(double x) { return special::zeta(2.0, x); }  // polygamma(1, x)
  static double poch_half(double a) { return special::poch(a, 0.5); }
};

}  // namespace ngb
