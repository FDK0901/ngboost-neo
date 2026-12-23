// erf / erfc after Cephes (Stephen L. Moshier; the coefficients of
// third_party/xsf/include/xsf/cephes/ndtr.h) and lgamma by Stirling's series.
// Double literals here become pairs of floats (tools/gen_metal.py).
inline double dd_erf_small(double x) {
  double z = x * x;
  double p = 9.60497373987051638749E0;
  p = p * z + 9.00260197203842689217E1;
  p = p * z + 2.23200534594684319226E3;
  p = p * z + 7.00332514112805075473E3;
  p = p * z + 5.55923013010394962768E4;
  double q = z + 3.35617141647503099647E1;
  q = q * z + 5.21357949780152679795E2;
  q = q * z + 4.59432382970980127987E3;
  q = q * z + 2.26290000613890934246E4;
  q = q * z + 4.92673942608635921086E4;
  return x * p / q;
}
inline double dd_erfc(double a) {
  if (a.hi != a.hi) return a;
  double x = fabs(a);
  if (x < 1.0) return 1.0 - dd_erf_small(a);
  double p, q;
  if (x < 8.0) {
    p = 2.46196981473530512524E-10;
    p = p * x + 5.64189564831068821977E-1;
    p = p * x + 7.46321056442269912687E0;
    p = p * x + 4.86371970985681366614E1;
    p = p * x + 1.96520832956077098242E2;
    p = p * x + 5.26445194995477358631E2;
    p = p * x + 9.34528527171957607540E2;
    p = p * x + 1.02755188689515710272E3;
    p = p * x + 5.57535335369399327526E2;
    q = x + 1.32281951154744992508E1;
    q = q * x + 8.67072140885989742329E1;
    q = q * x + 3.54937778887819891062E2;
    q = q * x + 9.75708501743205489753E2;
    q = q * x + 1.82390916687909736289E3;
    q = q * x + 2.24633760818710981792E3;
    q = q * x + 1.65666309194161350182E3;
    q = q * x + 5.57535340817727675546E2;
  } else {
    p = 5.64189583547755073984E-1;
    p = p * x + 1.27536670759978104416E0;
    p = p * x + 5.01905042251180477414E0;
    p = p * x + 6.16021097993053585195E0;
    p = p * x + 7.40974269950448939160E0;
    p = p * x + 2.97886665372100240670E0;
    q = x + 2.26052863220117276590E0;
    q = q * x + 9.39603524938001434673E0;
    q = q * x + 1.20489539808096656605E1;
    q = q * x + 1.70814450747565897222E1;
    q = q * x + 9.60896809063285878198E0;
    q = q * x + 3.36907645100081516050E0;
  }
  double y = exp(-(x * x)) * p / q;
  return a.hi < 0.0f ? 2.0 - y : y;
}
inline double dd_erf(double x) { return fabs(x.hi) > 1.0f ? 1.0 - dd_erfc(x) : dd_erf_small(x); }
inline double dd_lgamma(double x) {
  if (!(x.hi > 0.0f)) return real(NAN);
  if (isinf(x.hi)) return x;
  double shift = 1.0;
  for (int i = 0; i < 13 && x.hi < 13.0f; i++) {
    shift = shift * x;
    x = x + 1.0;
  }
  double r = 1.0 / x, z = r * r;
  double s = r * (1.0 / 12.0 - z * (1.0 / 360.0 - z * (1.0 / 1260.0 - z * (1.0 / 1680.0 - z * (1.0 / 1188.0 -
             z * (691.0 / 360360.0 - z * (1.0 / 156.0)))))));
  return (x - 0.5) * log(x) - x + 0.91893853320467274178 + s - log(shift);
}
