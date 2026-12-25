// The small set of LAPACK / BLAS routines the exact mode needs.
//
// Bit-for-bit parity with the Python reference requires calling the *same*
// LAPACK NumPy calls, not merely an equivalent algorithm: triangular solves may
// divide or multiply by a reciprocal, and that changes the last bit.
//  - macOS: NumPy links Accelerate's ILP64 "new LAPACK"; we link the same symbols.
//  - elsewhere: the Python layer binds these pointers at import time to the
//    library NumPy has loaded (its bundled OpenBLAS). Until bound, a plain
//    reference implementation is used.
#pragma once

#include <cstdint>
#include <stdexcept>

#include "ngb/config.h"

namespace ngb {

// NumPy raises numpy.linalg.LinAlgError for these.
struct LinAlgError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

namespace lapack {

// Solve A x = b in place for one small system. `a` is n*n column-major and is
// overwritten by its LU factors; `b` (n) is overwritten by the solution.
// Returns LAPACK's info: 0 on success, > 0 if U is exactly singular.
intp Gesv(intp n, double* a, double* b, intp* ipiv_scratch);

// The same for nrhs right-hand sides, the columns of b (np.linalg.inv: identity).
intp GesvMany(intp n, intp nrhs, double* a, double* b, intp* ipiv_scratch);

// Products of p x p row-major matrices with the calls np.matmul makes
// (dist/mvn_exact.cc lists them).
void SyrkMirrored(intp p, const double* a, double* out);                      // a @ a^T
void GemvTrans(bool row_major, intp p, const double* a, const double* x, double* out);
void GemmTransNo(intp p, const double* a, const double* b, double* out);      // a^T @ b
double Dot(intp n, const double* x, const double* y);

// np.linalg.pinv(a) @ g for one system: `a` is k*k row-major, `g` and `out` have k
// entries. This is what the reference falls back to when dgesv reports an exactly
// singular metric. It follows NumPy's own sequence of LAPACK / BLAS calls
// (dgesdd, then gemm and gemv, or dot for k == 1). Returns 0 on success and
// nonzero when NumPy would raise LinAlgError("SVD did not converge"): a
// non-finite matrix, or dgesdd failing.
intp PinvApply(intp k, const double* a, const double* g, double* out);

// The same quantity from a self-contained Jacobi SVD: for the fast mode, which
// does not have to match NumPy's bits. Returns nonzero for a non-finite matrix.
intp GenericPinvApply(intp k, const double* a, const double* g, double* out);

// False when calling the bound library from several threads at once is slower
// than calling it from one.
bool ParallelCallsScale();

// Name of the implementation in use: "accelerate", "bound:<symbol>" or "generic".
const char* BackendName();

// Bind the routines to those of an already loaded library (the BLAS / LAPACK
// NumPy uses). `ilp64` says whether its integer arguments are 64-bit. Returns
// false if a symbol is missing (nothing is changed then).
bool BindLibrary(const char* library_path, const char* gesv, const char* gesdd, const char* gemm,
                 const char* gemv, const char* dot, bool ilp64);

// Reference (unblocked, partial pivoting) implementation, always available.
intp GenericGesv(intp n, double* a, double* b, intp* ipiv_scratch);

}  // namespace lapack
}  // namespace ngb
