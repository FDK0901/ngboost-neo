// ngboost-neo: a stopwatch, and a profiler that does nothing.
#pragma once
#include <chrono>
#include <string>
namespace xgboost::common {
struct Timer {
  std::chrono::steady_clock::time_point start;
  void Start() { start = std::chrono::steady_clock::now(); }
  std::chrono::duration<double> Duration() const { return std::chrono::steady_clock::now() - start; }
};
struct Monitor {
  void Init(std::string const&) {}
  void Start(std::string const&) {}
  void Stop(std::string const&) {}
};
}  // namespace xgboost::common
