// MT19937 and the legacy NumPy RandomState operations that NGBoost relies on.
//
// Ported from NumPy 2.5.5 (numpy/random/src/mt19937/mt19937.{h,c},
// numpy/random/src/distributions/distributions.c, numpy/random/mtrand.pyx),
// BSD-3-Clause, Copyright (c) 2005-2025 NumPy Developers; the generator itself is
// Copyright (c) 1997-2002 Makoto Matsumoto and Takuji Nishimura. See NOTICE.
#pragma once

#include <cstdint>
#include <vector>

namespace ngb {

class MT19937 {
 public:
  static constexpr int kN = 624;

  MT19937() { Seed(0); }
  explicit MT19937(std::uint32_t seed) { Seed(seed); }

  // np.random.RandomState(seed) for an integer seed in [0, 2**32).
  void Seed(std::uint32_t seed);

  // RandomState.get_state() / set_state() exchange exactly these two fields.
  void SetState(const std::uint32_t* key, int pos);
  const std::uint32_t* key() const { return key_; }
  int pos() const { return pos_; }

  std::uint32_t NextU32() {
    if (pos_ == kN) Generate();
    std::uint32_t y = key_[pos_++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
  }
  std::uint64_t NextU64() {
    std::uint64_t hi = NextU32();
    std::uint64_t lo = NextU32();
    return hi << 32 | lo;
  }
  double NextDouble() {
    std::int32_t a = NextU32() >> 5, b = NextU32() >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
  }

  // random_interval(): uniform integer in [0, max], masked rejection.
  std::uint64_t Interval(std::uint64_t max);

  // RandomState.randint(low, high) for the default integer dtype (int64):
  // uniform in [low, high), masked rejection as the legacy generator does it.
  std::int64_t RandInt(std::int64_t low, std::int64_t high);

  // RandomState.shuffle() on a 1-D int64 array.
  void Shuffle(std::int64_t* data, std::int64_t n);

  // RandomState.choice(np.arange(n), size, replace=False):
  // permutation(n)[:size].
  std::vector<std::int64_t> ChoiceNoReplace(std::int64_t n, std::int64_t size);

 private:
  void Generate();
  std::uint32_t key_[kN];
  int pos_;
};

// scikit-learn's rand_r replacement (sklearn/utils/_random.pxd): a 32-bit
// xorshift generator. BSD-3-Clause, the scikit-learn developers.
inline std::uint32_t SkRandR(std::uint32_t* seed) {
  if (*seed == 0) *seed = 1;
  *seed ^= static_cast<std::uint32_t>(*seed << 13);
  *seed ^= static_cast<std::uint32_t>(*seed >> 17);
  *seed ^= static_cast<std::uint32_t>(*seed << 5);
  return *seed % (static_cast<std::uint32_t>(2147483647) + 1);
}
// sklearn/tree/_utils.pxd rand_int(): uniform-ish integer in [low, high).
inline std::int64_t SkRandInt(std::int64_t low, std::int64_t high, std::uint32_t* state) {
  return low + static_cast<std::int64_t>(SkRandR(state)) % (high - low);
}

constexpr std::int64_t kSkRandRMax = 2147483647;

}  // namespace ngb
