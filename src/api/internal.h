// Shared by the files of src/api.
#pragma once

#include "api/estimator.h"

// A random stream handed to C: its own, or a borrowed one (inside `sample`).
struct ngb_rng {
  explicit ngb_rng(ngb::LegacyRandom* borrowed) : stream(borrowed) {}
  explicit ngb_rng(std::uint32_t seed) : own(seed), stream(&own) {}
  ngb_rng(const ngb_rng&) = delete;
  ngb::LegacyRandom own;
  ngb::LegacyRandom* stream;
};

namespace ngb {
namespace api {
DistSpec DistFromOptions(const Options& options);
}  // namespace api
}  // namespace ngb
