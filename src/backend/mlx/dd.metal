// Double-single arithmetic: Metal has no float64, so a number is kept as the
// unevaluated sum of two float32 (about 48 bits of precision, float32's
// exponent range). Knuth's and Dekker's error-free transformations; they need
// IEEE semantics, hence the pragmas.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

#define NGB_UNROLL _Pragma("clang loop unroll(full)")

struct real {
  float hi, lo;
  real() thread : hi(0.0f), lo(0.0f) {}
  real(float h) thread : hi(h), lo(0.0f) {}
  real(float h, float l) thread : hi(h), lo(l) {}
  real(int v) thread { set((long)v); }
  real(long v) thread { set(v); }
  void set(long v) thread {
    hi = (float)v;
    lo = isfinite(hi) ? (float)(v - (long)hi) : 0.0f;
  }
};

inline real quick(float a, float b) {
  float s = a + b;
  return isfinite(s) ? real(s, b - (s - a)) : real(s, 0.0f);
}
inline real two_sum(float a, float b) {
  float s = a + b, bb = s - a;
  return real(s, (a - (s - bb)) + (b - bb));
}
inline real two_prod(float a, float b) {
  float p = a * b;
  return real(p, fma(a, b, -p));
}
inline real operator-(real a) { return real(-a.hi, -a.lo); }
inline real operator+(real a, real b) {
  real s = two_sum(a.hi, b.hi);
  if (!isfinite(s.hi)) return real(s.hi, 0.0f);
  real t = two_sum(a.lo, b.lo);
  s = quick(s.hi, s.lo + t.hi);
  return quick(s.hi, s.lo + t.lo);
}
inline real operator-(real a, real b) { return a + (-b); }
inline real operator*(real a, real b) {
  real p = two_prod(a.hi, b.hi);
  if (!isfinite(p.hi)) return real(p.hi, 0.0f);
  return quick(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}
inline real operator/(real a, real b) {
  float q1 = a.hi / b.hi;
  if (!isfinite(q1) || !isfinite(b.hi)) return real(q1, 0.0f);
  real r = a - b * real(q1);
  float q2 = r.hi / b.hi;
  r = r - b * real(q2);
  return quick(q1, q2) + real(r.hi / b.hi);
}
inline thread real& operator+=(thread real& a, real b) { a = a + b; return a; }
inline thread real& operator-=(thread real& a, real b) { a = a - b; return a; }
inline thread real& operator*=(thread real& a, real b) { a = a * b; return a; }
inline bool operator==(real a, real b) { return a.hi == b.hi && a.lo == b.lo; }
inline bool operator!=(real a, real b) { return !(a == b); }
inline bool operator<(real a, real b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
inline bool operator>(real a, real b) { return b < a; }
inline bool operator<=(real a, real b) { return a < b || a == b; }
inline bool operator>=(real a, real b) { return b < a || a == b; }

inline real dd_fabs(real a) { return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? -a : a; }
inline real dd_floor(real a) {
  float f = floor(a.hi);
  return f == a.hi ? quick(f, floor(a.lo)) : real(f);
}
inline real dd_sqrt(real a) {
  if (!(a.hi > 0.0f) || !isfinite(a.hi)) return real(sqrt(a.hi));
  float s = sqrt(a.hi);
  real r = a - two_prod(s, s);
  return quick(s, r.hi / (2.0f * s));
}
inline real dd_scale(real a, float p) { return real(a.hi * p, a.lo * p); }
// The nearest integer of a * 2^e as a 64-bit integer.
inline long dd_fixed(real a, int e) {
  float h = ldexp(a.hi, e), l = ldexp(a.lo, e), hr = rint(h);
  return (long)hr + (long)rint((h - hr) + l);
}

// exp(r) - 1 for |r| <= 0.5: Taylor series of r / 16, then four doublings of
// (1 + e)^2 - 1, which keeps the relative precision near 0.
inline real dd_expm1_core(real r) {
  real x = dd_scale(r, 0.0625f);
  real s = x / real(10);
  for (int i = 9; i >= 2; i--) s = (s + real(1)) * x / real(i);
  s = (s + real(1)) * x;
  for (int i = 0; i < 4; i++) s = dd_scale(s, 2.0f) + s * s;
  return s;
}
inline real dd_exp(real x) {
  if (x.hi != x.hi) return x;
  if (x.hi > 88.7f) return real(INFINITY);
  if (x.hi < -87.0f) return real(0.0f);  // below float32's normal range
  float k = rint(x.hi * 1.44269504f);
  // ln 2 in three pieces, so that k ln 2 is exact to about 72 bits
  real r = x - two_prod(k, 0.693147182f);
  r = r - two_prod(k, -1.90465421e-9f);
  r = r - two_prod(k, -8.78318374e-17f);
  real e = dd_expm1_core(r) + real(1);
  int n = (int)k;
  return dd_scale(dd_scale(e, ldexp(1.0f, n / 2)), ldexp(1.0f, n - n / 2));
}
inline real dd_expm1(real x) { return fabs(x.hi) <= 0.34f ? dd_expm1_core(x) : dd_exp(x) - real(1); }
inline real dd_log(real x) {
  if (x.hi != x.hi) return x;
  if (x.hi < 0.0f) return real(NAN);
  if (x.hi == 0.0f) return real(-INFINITY);
  if (isinf(x.hi)) return x;
  // x = m 2^e with m in [0.7, 1.42): the logarithm of m by one Newton step
  int e;
  float m = frexp(x.hi, e);
  if (m < 0.70710678f) { m *= 2.0f; e -= 1; }
  float p = ldexp(1.0f, -(e / 2)), q = ldexp(1.0f, -(e - e / 2));
  real y = dd_scale(dd_scale(x, p), q);
  float y0 = log(m);
  real r = y * dd_exp(real(-y0)) - real(1);
  real l = r - dd_scale(r * r, 0.5f) + r * r * r / real(3);
  real k = two_prod((float)e, 0.693147182f) + two_prod((float)e, -1.90465421e-9f);
  return k + (real(y0) + l);
}
inline real dd_log1p(real x) {
  if (!(fabs(x.hi) < 0.25f)) return dd_log(real(1) + x);
  float a = x.hi;
  real y = real(a * (1.0f - a * (0.5f - a * (0.33333333f - a * 0.25f))));
  for (int i = 0; i < 3; i++) y = y - (dd_expm1_core(y) - x) / (real(1) + x);
  return y;
}
inline real dd_pow(real x, real y) {
  if (y == real(0) || x == real(1)) return real(1);
  if (x.hi != x.hi || y.hi != y.hi || x.hi < 0.0f) return real(NAN);  // negative bases: left to the host
  if (x.hi == 0.0f) return y.hi > 0.0f ? real(0) : real(INFINITY);
  return dd_exp(y * dd_log(x));
}
// The remaining functions are only reached for arguments the formulas cannot
// produce; NaN sends the step to the host.
inline real dd_tan(real) { return real(NAN); }
inline real dd_copysign(real a, real b) { return b.hi < 0.0f ? -dd_fabs(a) : dd_fabs(a); }
