#include "dist/kernel.h"
#include "dist/kernels_decl.h"

namespace ngb {

std::unique_ptr<DistKernel> MakeKernel(const KernelSpec& spec) {
  // (first: these also have a row form, which is the one a GPU uses)
  if (auto k = MakeMonteCarloKernel(spec)) return k;
  if (auto k = MakeRowKernel(spec)) return k;
  if (auto k = MakeCategoricalKernel(spec)) return k;
  if (auto k = MakeMvnExactKernel(spec)) return k;
  return nullptr;
}

}  // namespace ngb
