#include "numerics/npmath.h"

#include "dist/scipy_compat.h"

namespace ngb {
namespace npmath {

Loop g_loops[kCount];
bool g_plain_nan[kCount] = {false, false, false, false};

// One element per call. NumPy's vector loops treat a single element the way
// they treat the last, partly filled vector of an array (a masked load), so
// the result is the one the element would get inside any array; the Python
// side checks that before it binds a loop.
double CallUnary(const Loop& loop, double x) {
  double in = x, out = 0.0;
  char* data[2] = {reinterpret_cast<char*>(&in), reinterpret_cast<char*>(&out)};
  const std::intptr_t dimensions[1] = {1};
  const std::intptr_t strides[2] = {sizeof(double), sizeof(double)};
  loop.fn(loop.context, data, dimensions, strides, loop.auxdata);
  return out;
}

double CallBinary(const Loop& loop, double x, double y) {
  double a = x, b = y, out = 0.0;
  char* data[3] = {reinterpret_cast<char*>(&a), reinterpret_cast<char*>(&b), reinterpret_cast<char*>(&out)};
  const std::intptr_t dimensions[1] = {1};
  const std::intptr_t strides[3] = {sizeof(double), sizeof(double), sizeof(double)};
  loop.fn(loop.context, data, dimensions, strides, loop.auxdata);
  return out;
}

void Bind(Fn fn, const Loop& loop, bool plain_nan) {
  g_loops[fn] = loop;
  g_plain_nan[fn] = plain_nan;
  // constants that SciPy and the reference compute once with these functions
  sp::RefreshConstants();
}

bool Bound(Fn fn) { return g_loops[fn].fn != nullptr; }

}  // namespace npmath
}  // namespace ngb
