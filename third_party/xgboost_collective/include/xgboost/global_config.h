// ngboost-neo: XGBoost copies its thread-local configuration here; there is none.
#pragma once
namespace xgboost {
struct GlobalConfiguration {};
struct GlobalConfigThreadLocalStore {
  static GlobalConfiguration* Get() { static GlobalConfiguration c; return &c; }
};
struct InitNewThread { void operator()() const {} };
}  // namespace xgboost
