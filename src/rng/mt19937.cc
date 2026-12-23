// See mt19937.h for provenance and licence.
#include "rng/mt19937.h"

#include <cstring>

namespace ngb {

namespace {
constexpr int kM = 397;
constexpr std::uint32_t kMatrixA = 0x9908b0dfUL;
constexpr std::uint32_t kUpperMask = 0x80000000UL;
constexpr std::uint32_t kLowerMask = 0x7fffffffUL;
}  // namespace

void MT19937::Seed(std::uint32_t seed) {
  // mt19937_seed(): Knuth's PRNG as used in the reference implementation.
  for (int pos = 0; pos < kN; pos++) {
    key_[pos] = seed;
    seed = (1812433253UL * (seed ^ (seed >> 30)) + pos + 1) & 0xffffffffUL;
  }
  pos_ = kN;
}

void MT19937::SetState(const std::uint32_t* key, int pos) {
  std::memcpy(key_, key, sizeof(key_));
  pos_ = pos;
}

void MT19937::Generate() {
  std::uint32_t y;
  int i;
  for (i = 0; i < kN - kM; i++) {
    y = (key_[i] & kUpperMask) | (key_[i + 1] & kLowerMask);
    key_[i] = key_[i + kM] ^ (y >> 1) ^ (-(y & 1) & kMatrixA);
  }
  for (; i < kN - 1; i++) {
    y = (key_[i] & kUpperMask) | (key_[i + 1] & kLowerMask);
    key_[i] = key_[i + (kM - kN)] ^ (y >> 1) ^ (-(y & 1) & kMatrixA);
  }
  y = (key_[kN - 1] & kUpperMask) | (key_[0] & kLowerMask);
  key_[kN - 1] = key_[kM - 1] ^ (y >> 1) ^ (-(y & 1) & kMatrixA);
  pos_ = 0;
}

std::uint64_t MT19937::Interval(std::uint64_t max) {
  std::uint64_t mask, value;
  if (max == 0) return 0;
  mask = max;
  mask |= mask >> 1;
  mask |= mask >> 2;
  mask |= mask >> 4;
  mask |= mask >> 8;
  mask |= mask >> 16;
  mask |= mask >> 32;
  if (max <= 0xffffffffULL) {
    while ((value = (NextU32() & mask)) > max) {
    }
  } else {
    while ((value = (NextU64() & mask)) > max) {
    }
  }
  return value;
}

std::int64_t MT19937::RandInt(std::int64_t low, std::int64_t high) {
  // _rand_int64 with use_masked=True (legacy), scalar path:
  // random_bounded_uint64(state, off=low, rng=high-1-low, mask, use_masked).
  std::uint64_t off = static_cast<std::uint64_t>(low);
  std::uint64_t rng = static_cast<std::uint64_t>(high - 1) - static_cast<std::uint64_t>(low);
  if (rng == 0) return static_cast<std::int64_t>(off);
  std::uint64_t mask = rng;
  mask |= mask >> 1;
  mask |= mask >> 2;
  mask |= mask >> 4;
  mask |= mask >> 8;
  mask |= mask >> 16;
  mask |= mask >> 32;
  if (rng <= 0xFFFFFFFFULL) {
    if (rng == 0xFFFFFFFFULL) return static_cast<std::int64_t>(off + NextU32());
    std::uint32_t val;
    const std::uint32_t r32 = static_cast<std::uint32_t>(rng);
    const std::uint32_t m32 = static_cast<std::uint32_t>(mask);
    while ((val = (NextU32() & m32)) > r32) {
    }
    return static_cast<std::int64_t>(off + val);
  }
  if (rng == 0xFFFFFFFFFFFFFFFFULL) return static_cast<std::int64_t>(off + NextU64());
  std::uint64_t val;
  while ((val = (NextU64() & mask)) > rng) {
  }
  return static_cast<std::int64_t>(off + val);
}

void MT19937::Shuffle(std::int64_t* data, std::int64_t n) {
  // RandomState._shuffle_raw: for i in reversed(range(1, n)): swap(i, interval(i)).
  for (std::int64_t i = n - 1; i >= 1; i--) {
    std::int64_t j = static_cast<std::int64_t>(Interval(static_cast<std::uint64_t>(i)));
    std::int64_t tmp = data[j];
    data[j] = data[i];
    data[i] = tmp;
  }
}

std::vector<std::int64_t> MT19937::ChoiceNoReplace(std::int64_t n, std::int64_t size) {
  std::vector<std::int64_t> perm(static_cast<size_t>(n));
  for (std::int64_t i = 0; i < n; i++) perm[static_cast<size_t>(i)] = i;
  Shuffle(perm.data(), n);
  perm.resize(static_cast<size_t>(size));
  return perm;
}

}  // namespace ngb
