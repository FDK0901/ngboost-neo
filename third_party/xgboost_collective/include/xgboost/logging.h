// ngboost-neo: CHECK / LOG for the collective code. A failed CHECK and LOG(FATAL)
// throw; every other message is dropped (errors reach Python as exceptions).
#pragma once
#include <sstream>
#include <stdexcept>
#include <string>
#include "xgboost/base.h"
namespace xgboost::logging {
struct Null {
  template <class T> Null& operator<<(T const&) { return *this; }
  Null& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
};
struct Fatal {
  std::ostringstream os;
  template <class T> Fatal& operator<<(T const& v) { os << v; return *this; }
  Fatal& operator<<(std::ostream& (*f)(std::ostream&)) { os << f; return *this; }
  ~Fatal() noexcept(false) { throw std::runtime_error(os.str()); }
};
struct Voidify {
  template <class T> void operator&(T const&) const {}
};
}  // namespace xgboost::logging
#define NGB_LOG_FATAL ::xgboost::logging::Fatal{}
#define NGB_LOG_INFO ::xgboost::logging::Null{}
#define NGB_LOG_DEBUG ::xgboost::logging::Null{}
#define NGB_LOG_WARNING ::xgboost::logging::Null{}
#define NGB_LOG_CONSOLE ::xgboost::logging::Null{}
#define LOG(level) NGB_LOG_##level
#define CHECK(c) (c) ? (void)0 : ::xgboost::logging::Voidify{} & ::xgboost::logging::Fatal{} << "Check failed: " #c " "
#define CHECK_EQ(a, b) CHECK((a) == (b))
#define CHECK_NE(a, b) CHECK((a) != (b))
#define CHECK_LT(a, b) CHECK((a) < (b))
#define CHECK_LE(a, b) CHECK((a) <= (b))
#define CHECK_GT(a, b) CHECK((a) > (b))
#define CHECK_GE(a, b) CHECK((a) >= (b))
