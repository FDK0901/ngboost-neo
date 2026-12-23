// ngboost-neo: common definitions.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ngb {

using intp = std::int64_t;

// Parity-critical multiply-add.
//
// The exact (bit-for-bit) mode has to reproduce where the reference wheels fuse
// a multiply and an add into one rounding. Checked by disassembling the
// scikit-learn 1.10.0 wheels: the macOS arm64 wheel (built by Apple clang, which
// contracts `a * b + c` inside one expression) does fuse; the Linux wheels for
// x86-64 and for aarch64 do not. All of our own translation units are compiled
// with -ffp-contract=off, so this helper is the only place a fused operation
// can come from.
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
inline double madd(double a, double b, double c) { return std::fma(a, b, c); }
#else
inline double madd(double a, double b, double c) { return a * b + c; }
#endif

}  // namespace ngb
