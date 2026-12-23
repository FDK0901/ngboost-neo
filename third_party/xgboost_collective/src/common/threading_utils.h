// ngboost-neo: threads are not named.
#pragma once
#include <thread>
namespace xgboost::common {
inline void NameThread(std::thread*, char const*) {}
}
