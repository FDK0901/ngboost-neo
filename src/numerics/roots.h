// Scalar root finders of scipy.optimize (Zeros/brentq.c, bisect.c, SciPy 1.18.1,
// BSD-3-Clause, by Charles Harris), with the default tolerances of its Python
// functions. Compiled like the SciPy wheels (see special.h).
#pragma once

#include <functional>

namespace ngb {

using ScalarFunction = std::function<double(double)>;

// The root of f in [a, b]; *ok is false when f(a) and f(b) have the same sign.
double Brentq(const ScalarFunction& f, double a, double b, bool* ok);
double Bisect(const ScalarFunction& f, double a, double b, bool* ok);

}  // namespace ngb
