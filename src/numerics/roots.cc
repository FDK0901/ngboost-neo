#include "numerics/roots.h"

#include <cmath>

namespace ngb {
namespace {
constexpr double kXtol = 2e-12;
constexpr double kRtol = 4 * 2.220446049250313e-16;
constexpr int kIter = 100;
}  // namespace

double Brentq(const ScalarFunction& f, double xa, double xb, bool* ok) {
  double xpre = xa, xcur = xb;
  double xblk = 0., fpre, fcur, fblk = 0., spre = 0., scur = 0., sbis;
  double delta, stry, dpre, dblk;
  *ok = true;
  fpre = f(xpre);
  fcur = f(xcur);
  if (fpre == 0) return xpre;
  if (fcur == 0) return xcur;
  if (std::signbit(fpre) == std::signbit(fcur)) {
    *ok = false;
    return 0.;
  }
  for (int i = 0; i < kIter; i++) {
    if (fpre != 0 && fcur != 0 && (std::signbit(fpre) != std::signbit(fcur))) {
      xblk = xpre;
      fblk = fpre;
      spre = scur = xcur - xpre;
    }
    if (std::fabs(fblk) < std::fabs(fcur)) {
      xpre = xcur;
      xcur = xblk;
      xblk = xpre;
      fpre = fcur;
      fcur = fblk;
      fblk = fpre;
    }
    delta = (kXtol + kRtol * std::fabs(xcur)) / 2;
    sbis = (xblk - xcur) / 2;
    if (fcur == 0 || std::fabs(sbis) < delta) return xcur;
    if (std::fabs(spre) > delta && std::fabs(fcur) < std::fabs(fpre)) {
      if (xpre == xblk) {
        stry = -fcur * (xcur - xpre) / (fcur - fpre);
      } else {
        dpre = (fpre - fcur) / (xpre - xcur);
        dblk = (fblk - fcur) / (xblk - xcur);
        stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
      }
      const double x = std::fabs(spre), y = 3 * std::fabs(sbis) - delta;
      if (2 * std::fabs(stry) < (x < y ? x : y)) {
        spre = scur;
        scur = stry;
      } else {
        spre = sbis;
        scur = sbis;
      }
    } else {
      spre = sbis;
      scur = sbis;
    }
    xpre = xcur;
    fpre = fcur;
    if (std::fabs(scur) > delta) {
      xcur += scur;
    } else {
      xcur += (sbis > 0 ? delta : -delta);
    }
    fcur = f(xcur);
  }
  return xcur;
}

double Bisect(const ScalarFunction& f, double xa, double xb, bool* ok) {
  *ok = true;
  const double fa = f(xa), fb = f(xb);
  if (fa == 0) return xa;
  if (fb == 0) return xb;
  if (std::signbit(fa) == std::signbit(fb)) {
    *ok = false;
    return 0.;
  }
  double dm = xb - xa;
  for (int i = 0; i < kIter; i++) {
    dm *= .5;
    const double xm = xa + dm, fm = f(xm);
    if (std::signbit(fm) == std::signbit(fa)) xa = xm;
    if (fm == 0 || std::fabs(dm) < kXtol + kRtol * std::fabs(xm)) return xm;
  }
  return xa;
}

}  // namespace ngb
