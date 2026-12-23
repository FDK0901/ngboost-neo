#include "core/device.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace ngb {

// Defined by the GPU backends when they are compiled in.
#if defined(NGB_USE_CUDA) || defined(NGB_USE_HIP)
int GpuDeviceCountImpl(std::string* problem);
#endif
#if defined(NGB_USE_MLX)
int MlxDeviceCountImpl(std::string* problem);
#endif

DeviceSpec ParseDevice(const std::string& text) {
  std::string s;
  for (char ch : text) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  std::string name = s, ordinal;
  size_t colon = s.find(':');
  if (colon != std::string::npos) {
    name = s.substr(0, colon);
    ordinal = s.substr(colon + 1);
  }
  DeviceSpec spec;
  if (name == "cpu") {
    spec.kind = DeviceKind::kCpu;
  } else if (name == "gpu") {
    // "the GPU backend this build has": lets one setting serve a cluster whose
    // workers have different GPUs
#if defined(NGB_USE_HIP)
    spec.kind = DeviceKind::kRocm;
#else
    spec.kind = DeviceKind::kCuda;
#endif
  } else if (name == "cuda") {
    spec.kind = DeviceKind::kCuda;
  } else if (name == "rocm" || name == "hip") {
    spec.kind = DeviceKind::kRocm;
  } else if (name == "mlx" || name == "mps") {
    spec.kind = DeviceKind::kMlx;
  } else {
    throw std::invalid_argument("unknown device '" + text +
                                "': expected 'cpu', 'cuda[:N]', 'rocm[:N]' or 'mlx'");
  }
  if (!ordinal.empty()) {
    if (!std::all_of(ordinal.begin(), ordinal.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); }) ||
        spec.kind == DeviceKind::kCpu || spec.kind == DeviceKind::kMlx) {
      throw std::invalid_argument("invalid device ordinal in '" + text + "'");
    }
    spec.ordinal = std::stoi(ordinal);
  }
  return spec;
}

std::string DeviceName(const DeviceSpec& spec) {
  switch (spec.kind) {
    case DeviceKind::kCpu:
      return "cpu";
    case DeviceKind::kCuda:
      return "cuda:" + std::to_string(spec.ordinal);
    case DeviceKind::kRocm:
      return "rocm:" + std::to_string(spec.ordinal);
    case DeviceKind::kMlx:
      return "mlx";
  }
  return "cpu";
}

bool DeviceCompiled(DeviceKind kind) {
  switch (kind) {
    case DeviceKind::kCpu:
      return true;
    case DeviceKind::kCuda:
#if defined(NGB_USE_CUDA)
      return true;
#else
      return false;
#endif
    case DeviceKind::kRocm:
#if defined(NGB_USE_HIP)
      return true;
#else
      return false;
#endif
    case DeviceKind::kMlx:
#if defined(NGB_USE_MLX)
      return true;
#else
      return false;
#endif
  }
  return false;
}

namespace {
int CountWithProblem(DeviceKind kind, std::string* problem) {
  if (kind == DeviceKind::kCpu) return 1;
  if (!DeviceCompiled(kind)) {
    *problem = "this build of ngboost_neo was compiled without that backend";
    return 0;
  }
#if defined(NGB_USE_CUDA)
  if (kind == DeviceKind::kCuda) return GpuDeviceCountImpl(problem);
#endif
#if defined(NGB_USE_HIP)
  if (kind == DeviceKind::kRocm) return GpuDeviceCountImpl(problem);
#endif
#if defined(NGB_USE_MLX)
  if (kind == DeviceKind::kMlx) return MlxDeviceCountImpl(problem);
#endif
  return 0;
}
}  // namespace

int DeviceCount(DeviceKind kind) {
  std::string problem;
  return CountWithProblem(kind, &problem);
}

std::string DeviceProblem(const DeviceSpec& spec) {
  std::string problem;
  int count = CountWithProblem(spec.kind, &problem);
  if (count <= 0) return problem.empty() ? "no such device was found" : problem;
  if (spec.ordinal >= count)
    return "device ordinal " + std::to_string(spec.ordinal) + " is out of range (" +
           std::to_string(count) + " found)";
  return "";
}

}  // namespace ngb
