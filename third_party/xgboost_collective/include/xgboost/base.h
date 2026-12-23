// ngboost-neo: the few macros of xgboost/base.h the collective code uses.
#pragma once
#include <chrono>
#include <cstdint>
#define XGBOOST_DEVICE
#define XGBOOST_EXPECT(cond, ret) (cond)
#define XGBOOST_HOST_DEV_INLINE inline
#define XGBOOST_DEV_INLINE inline
namespace xgboost {
inline std::uint32_t TrailingZeroBits(std::uint32_t v) {
  std::uint32_t n = 0;
  while (n < 32 && ((v >> n) & 1u) == 0) n++;
  return n;
}
}  // namespace xgboost
