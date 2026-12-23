// Device selection, modelled on XGBoost's `device` parameter.
//
//   "cpu"                 the default
//   "cuda", "cuda:N"      NVIDIA GPU N
//   "rocm", "rocm:N"      AMD GPU N through ROCm/HIP (also "hip", "hip:N")
//   "gpu", "gpu:N"        GPU N of whichever of the two this build was made for
//   "mlx"                 Apple GPU through MLX / Metal
#pragma once

#include <string>

namespace ngb {

enum class DeviceKind { kCpu, kCuda, kRocm, kMlx };

struct DeviceSpec {
  DeviceKind kind = DeviceKind::kCpu;
  int ordinal = 0;
};

// Parses a device string; throws std::invalid_argument for an unknown one.
DeviceSpec ParseDevice(const std::string& text);
std::string DeviceName(const DeviceSpec& spec);

// True if this build has the backend compiled in.
bool DeviceCompiled(DeviceKind kind);
// Number of usable devices of a kind (0 when not compiled in or none present).
int DeviceCount(DeviceKind kind);
// Why a device kind cannot be used ("" when it can).
std::string DeviceProblem(const DeviceSpec& spec);

}  // namespace ngb
