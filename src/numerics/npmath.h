// The elementwise functions NumPy applies to float64 values: exp, log, log1p
// and power.
//
// On most machines NumPy calls the C library for these, and so do we. On x86-64
// machines with AVX-512 NumPy uses vector code instead (its own for exp and
// log, Intel's SVML for log1p and power), and that code rounds a few percent of
// the results differently from the C library. Matching the Python reference bit
// for bit there means calling the very loops NumPy calls. The Python side finds
// out at import whether NumPy and the C library disagree, and if they do it
// hands us NumPy's loops (python/ngboost_neo/_native.py: bind_numpy_math).
//
// The kernels in src/dist call these wrappers wherever the reference calls
// NumPy. Places where the reference computes with Python floats (`**` on
// floats goes to the C library) keep calling <cmath>.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace ngb {
namespace npmath {

enum Fn { kExp = 0, kLog = 1, kLog1p = 2, kPow = 3, kCount = 4 };

// A NumPy strided loop (PyArrayMethod_StridedLoop) with its context.
struct Loop {
  int (*fn)(void* context, char* const* data, const std::intptr_t* dimensions, const std::intptr_t* strides,
            void* auxdata) = nullptr;
  void* context = nullptr;
  void* auxdata = nullptr;
};

extern Loop g_loops[kCount];   // fn == nullptr: the C library is NumPy's function
// With the C library: NumPy's NaN for an invalid argument. On x86-64 glibc
// returns the NaN of 0/0, whose sign bit is set, for log of a negative number;
// NumPy returns the plain NaN. Set where the import-time probe finds that.
extern bool g_plain_nan[kCount];

double CallUnary(const Loop& loop, double x);
double CallBinary(const Loop& loop, double x, double y);

// Use NumPy's loop for `fn` from now on (an empty Loop: the C library, with or
// without NumPy's NaN for invalid arguments).
void Bind(Fn fn, const Loop& loop, bool plain_nan = false);
bool Bound(Fn fn);

// A NaN that the function produced (no argument was one) becomes the plain NaN.
inline double PlainNan(double result, bool any_nan_argument) {
  if (result != result && !any_nan_argument) return std::numeric_limits<double>::quiet_NaN();
  return result;
}

inline double Exp(double x) {
  const Loop& l = g_loops[kExp];
  if (l.fn) return CallUnary(l, x);
  const double r = std::exp(x);
  return g_plain_nan[kExp] ? PlainNan(r, x != x) : r;
}
inline double Log(double x) {
  const Loop& l = g_loops[kLog];
  if (l.fn) return CallUnary(l, x);
  const double r = std::log(x);
  return g_plain_nan[kLog] ? PlainNan(r, x != x) : r;
}
inline double Log1p(double x) {
  const Loop& l = g_loops[kLog1p];
  if (l.fn) return CallUnary(l, x);
  const double r = std::log1p(x);
  return g_plain_nan[kLog1p] ? PlainNan(r, x != x) : r;
}
inline double Pow(double x, double y) {
  const Loop& l = g_loops[kPow];
  if (l.fn) return CallBinary(l, x, y);
  const double r = std::pow(x, y);
  return g_plain_nan[kPow] ? PlainNan(r, x != x || y != y) : r;
}

}  // namespace npmath
}  // namespace ngb
