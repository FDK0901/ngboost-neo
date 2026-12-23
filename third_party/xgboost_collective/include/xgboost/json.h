// ngboost-neo: a small stand-in for xgboost/json.h. The tracker protocol only
// exchanges flat objects of integers and strings.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <type_traits>
#include "xgboost/logging.h"
#include "xgboost/string_view.h"
namespace xgboost {
struct Integer {
  using Int = std::int64_t;
  Int v{0};
  Integer() = default;
  Integer(Int x) : v{x} {}  // NOLINT
};
struct String {
  std::string v;
  String() = default;
  String(std::string s) : v{std::move(s)} {}  // NOLINT
};
struct Object {};
class Json {
  enum Kind { kNull, kInt, kStr, kObj } kind_{kNull};
  std::int64_t i_{0};
  std::string s_;
  std::map<std::string, Json> o_;

 public:
  Json() = default;
  explicit Json(Object) : kind_{kObj} {}
  Json& operator=(Integer const& v) { kind_ = kInt; i_ = v.v; return *this; }
  Json& operator=(std::int32_t v) { return *this = Integer{v}; }
  Json& operator=(String const& v) { kind_ = kStr; s_ = v.v; return *this; }
  Json& operator[](std::string const& k) { return o_[k]; }
  Json const& operator[](std::string const& k) const {
    auto it = o_.find(k);
    if (it == o_.end()) LOG(FATAL) << "Missing field in a tracker message: " << k;
    return it->second;
  }
  [[nodiscard]] bool Has(std::string const& k) const { return o_.count(k) != 0; }
  [[nodiscard]] bool IsInt() const { return kind_ == kInt; }
  [[nodiscard]] bool IsStr() const { return kind_ == kStr; }
  [[nodiscard]] std::int64_t const& Int() const { CHECK(IsInt()); return i_; }
  [[nodiscard]] std::string const& Str() const { CHECK(IsStr()); return s_; }

  static void Dump(Json const& j, std::string* out) {
    std::string& r = *out;
    r = "{";
    for (auto const& kv : j.o_) {
      if (r.size() > 1) r += ",";
      Quote(kv.first, &r);
      r += ":";
      if (kv.second.IsInt()) r += std::to_string(kv.second.i_); else Quote(kv.second.Str(), &r);
    }
    r += "}";
  }
  static std::string Dump(Json const& j) { std::string s; Dump(j, &s); return s; }
  static Json Load(StringView in) {
    Json j{Object{}};
    std::string s{in.c_str(), in.size()};
    std::size_t p = 0;
    auto expect = [&](char c) { CHECK(p < s.size() && s[p] == c) << "malformed tracker message"; ++p; };
    expect('{');
    while (p < s.size() && s[p] != '}') {
      if (s[p] == ',') ++p;
      std::string key = Unquote(s, &p);
      expect(':');
      CHECK(p < s.size()) << "malformed tracker message";
      if (s[p] == '"') {
        j[key] = String{Unquote(s, &p)};
      } else {
        char* end = nullptr;
        std::int64_t v = std::strtoll(s.c_str() + p, &end, 10);
        CHECK(end != s.c_str() + p) << "malformed tracker message";
        p = static_cast<std::size_t>(end - s.c_str());
        j[key] = Integer{v};
      }
    }
    expect('}');
    return j;
  }

 private:
  static void Quote(std::string const& s, std::string* out) {
    *out += '"';
    for (char c : s) { if (c == '"' || c == '\\') *out += '\\'; *out += c; }
    *out += '"';
  }
  static std::string Unquote(std::string const& s, std::size_t* p) {
    CHECK(*p < s.size() && s[*p] == '"') << "malformed tracker message";
    std::string r;
    for (++*p; *p < s.size() && s[*p] != '"'; ++*p) {
      if (s[*p] == '\\' && *p + 1 < s.size()) ++*p;
      r += s[*p];
    }
    CHECK(*p < s.size()) << "malformed tracker message";
    ++*p;
    return r;
  }
};
template <class T>
auto const& get(Json const& j) {
  if constexpr (std::is_same_v<std::remove_const_t<T>, Integer>) return j.Int(); else return j.Str();
}
template <class T>
bool IsA(Json const& j) {
  if constexpr (std::is_same_v<std::remove_const_t<T>, Integer>) return j.IsInt(); else return j.IsStr();
}
template <class T>
auto RequiredArg(Json const& in, std::string const& key, char const*) { return get<T>(in[key]); }
template <class T, class D>
auto OptionalArg(Json const& in, std::string const& key, D const& dft) {
  using R = std::decay_t<decltype(get<T>(in))>;
  return in.Has(key) ? R{get<T>(in[key])} : R(dft);
}
}  // namespace xgboost
