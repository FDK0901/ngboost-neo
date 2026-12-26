#include "numerics/special.h"

#include <xsf/beta.h>
#include <xsf/digamma.h>
#include <xsf/cephes/igam.h>
#include <xsf/cephes/igami.h>
#include <xsf/cephes/incbet.h>
#include <xsf/cephes/incbi.h>
#include <xsf/cephes/ndtri.h>
#include <xsf/cephes/poch.h>
#include <xsf/erf.h>
#include <xsf/exp.h>
#include <xsf/gamma.h>
#include <xsf/log.h>
#include <xsf/log_exp.h>
#include <xsf/loggamma.h>
#include <xsf/stats.h>
#include <xsf/zeta.h>

namespace ngb {
namespace special {

double ndtr(double x) { return xsf::ndtr(x); }
double log_ndtr(double x) { return xsf::log_ndtr(x); }
double gamma(double x) { return xsf::gamma(x); }
double gammaln(double x) { return xsf::gammaln(x); }
double loggamma(double x) { return xsf::loggamma(x); }
double digamma(double x) { return xsf::digamma(x); }
double zeta(double x, double q) { return xsf::zeta(x, q); }
double betaln(double a, double b) { return xsf::betaln(a, b); }
double xlogy(double x, double y) { return xsf::xlogy(x, y); }
double xlog1py(double x, double y) { return xsf::xlog1py(x, y); }
double log1p(double x) { return xsf::log1p(x); }
double expit(double x) { return xsf::expit(x); }
double log_expit(double x) { return xsf::log_expit(x); }
double erf(double x) { return xsf::erf(x); }
double expm1(double x) { return xsf::expm1(x); }
double poch(double a, double m) { return xsf::cephes::poch(a, m); }
double erfc(double x) { return xsf::erfc(x); }
double ndtri(double p) { return xsf::cephes::ndtri(p); }
double igam(double a, double x) { return xsf::cephes::igam(a, x); }
double igami(double a, double p) { return xsf::cephes::igami(a, p); }
double incbet(double a, double b, double x) { return xsf::cephes::incbet(a, b, x); }
double incbi(double a, double b, double p) { return xsf::cephes::incbi(a, b, p); }

}  // namespace special
}  // namespace ngb
