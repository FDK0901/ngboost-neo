// scipy.special functions, evaluated by SciPy's own xsf library (vendored under
// third_party/xsf). This translation unit is compiled with the floating-point
// contraction setting of the SciPy wheels for the platform, so the results are
// the bits scipy.special returns.
#pragma once

namespace ngb {
namespace special {

double ndtr(double x);            // scipy.special.ndtr
double log_ndtr(double x);        // scipy.special.log_ndtr
double gamma(double x);           // scipy.special.gamma
double gammaln(double x);         // scipy.special.gammaln
double loggamma(double x);        // scipy.special.loggamma (real argument)
double digamma(double x);         // scipy.special.digamma / psi
double zeta(double x, double q);  // scipy.special.zeta(x, q) (Hurwitz)
double betaln(double a, double b);// scipy.special.betaln
double xlogy(double x, double y); // scipy.special.xlogy
double xlog1py(double x, double y);
double log1p(double x);           // scipy.special.log1p (cephes, not libm)
double expit(double x);
double log_expit(double x);
double erf(double x);
double expm1(double x);          // scipy.special.expm1 (cephes, not libm)
double poch(double a, double m);  // scipy.special.poch
double erfc(double x);

}  // namespace special
}  // namespace ngb
