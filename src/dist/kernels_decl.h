// Per-family kernel factories (internal).
#pragma once

#include <memory>

#include "dist/kernel.h"

namespace ngb {
// Every (distribution, score) pair written as a row formula in dist/rows.h.
std::unique_ptr<DistKernel> MakeRowKernel(const KernelSpec& spec);
// Categorical with more classes than the row form holds.
std::unique_ptr<DistKernel> MakeCategoricalKernel(const KernelSpec& spec);
std::unique_ptr<DistKernel> MakeMvnKernel(const KernelSpec& spec);
}  // namespace ngb
