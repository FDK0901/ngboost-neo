// The command-line program: train a model, predict with one, and run the
// tracker of a distributed fit. It uses the public interface only (ngboost.hpp).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ngboost.hpp"

namespace {

const char kUsage[] =
    "ngboost train DATA [--target COL] [--weight COL] [--event COL] [--rows A:B]\n"
    "              [--valid DATA] [--model FILE] [NAME=VALUE ...]\n"
    "ngboost predict DATA --model FILE [--what mean|params|proba] [--out FILE]\n"
    "              [--target COL] [--weight COL] [--event COL] [--rows A:B]\n"
    "ngboost tracker --workers N [--port P] [--timeout SECONDS]\n"
    "ngboost version\n"
    "\n"
    "DATA is a .csv file (numbers separated by commas, semicolons, tabs or spaces; a\n"
    "first line of names is recognised; an empty field, NA and NaN are missing values),\n"
    "a .npy file (float32 or float64), or synthetic:ROWS,FEATURES,SEED for trials.\n"
    "COL is a column number from 0, a negative number counted from the end, or a name.\n"
    "train: the target is the last column unless --target says otherwise; the columns\n"
    "that are not named are the features. --rows uses the rows A up to B only.\n"
    "predict: all columns are features unless some are named; with --target the mean\n"
    "score is printed as well.\n"
    "NAME=VALUE are the options of the library, such as distribution=Normal,\n"
    "n_estimators=500, learning_rate=0.01, tree_method=hist, device=cuda:0.\n"
    "\n"
    "A distributed fit: `ngboost tracker --workers N` prints its port and waits (for\n"
    "ten minutes, or --timeout, until all workers have shown up); then N\n"
    "times, anywhere that reaches it, `ngboost train ... n_workers=N worker_rank=R\n"
    "tracker_host=HOST tracker_port=PORT`, each on its own rows. Every worker ends with\n"
    "the same model.\n";

[[noreturn]] void Fail(const std::string& what) { throw std::runtime_error(what); }

// A table of numbers, row by row.
struct Table {
  std::vector<std::string> names;
  std::int64_t rows = 0, cols = 0;
  std::vector<double> values;
};

bool EndsWith(const std::string& s, const char* tail) {
  const size_t n = std::strlen(tail);
  return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Fail("cannot open " + path);
  std::ostringstream out;
  out << in.rdbuf();
  return out.str();
}

Table ReadNpy(const std::string& path) {
  const std::string b = ReadFile(path);
  if (b.size() < 12 || b.compare(0, 6, "\x93NUMPY") != 0) Fail(path + " is not a .npy file");
  const int major = b[6];
  size_t header_len, at;
  if (major == 1) {
    header_len = static_cast<unsigned char>(b[8]) | static_cast<unsigned char>(b[9]) << 8;
    at = 10;
  } else {
    std::uint32_t n;
    std::memcpy(&n, b.data() + 8, 4);
    header_len = n;
    at = 12;
  }
  if (at + header_len > b.size()) Fail(path + " is cut short");
  const std::string header = b.substr(at, header_len);
  const bool f8 = header.find("'<f8'") != std::string::npos, f4 = header.find("'<f4'") != std::string::npos;
  if (!f8 && !f4) Fail(path + ": only little-endian float32 and float64 arrays are read");
  if (header.find("'fortran_order': False") == std::string::npos) Fail(path + ": the array has to be in C order");
  const size_t open = header.find('(', header.find("'shape'")), close = header.find(')', open);
  if (open == std::string::npos || close == std::string::npos) Fail(path + ": no shape");
  std::vector<std::int64_t> shape;
  std::istringstream dims(header.substr(open + 1, close - open - 1));
  for (std::string part; std::getline(dims, part, ',');)
    if (part.find_first_of("0123456789") != std::string::npos) shape.push_back(std::atoll(part.c_str()));
  if (shape.empty() || shape.size() > 2) Fail(path + ": the array has to have one or two dimensions");
  Table t;
  t.rows = shape[0];
  t.cols = shape.size() == 2 ? shape[1] : 1;
  const size_t count = static_cast<size_t>(t.rows * t.cols), width = f8 ? 8 : 4;
  if (b.size() - at - header_len != count * width) Fail(path + ": the data does not have the size of its shape");
  t.values.resize(count);
  const char* data = b.data() + at + header_len;
  if (f8) {
    std::memcpy(t.values.data(), data, count * 8);
  } else {
    for (size_t i = 0; i < count; i++) {
      float v;
      std::memcpy(&v, data + i * 4, 4);
      t.values[i] = v;
    }
  }
  return t;
}

bool ParseNumber(const std::string& field, double* out) {
  size_t b = field.find_first_not_of(" \t\r\""), e = field.find_last_not_of(" \t\r\"");
  if (b == std::string::npos) {
    *out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  const std::string s = field.substr(b, e - b + 1);
  if (s == "NA" || s == "NaN" || s == "nan" || s == "?" || s == "null") {
    *out = std::numeric_limits<double>::quiet_NaN();
    return true;
  }
  char* end = nullptr;
  *out = std::strtod(s.c_str(), &end);
  return end == s.c_str() + s.size();
}

Table ReadCsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) Fail("cannot open " + path);
  Table t;
  char delimiter = 0;
  std::string line;
  std::vector<std::string> fields;
  for (std::int64_t number = 1; std::getline(in, line); number++) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    if (delimiter == 0) {
      delimiter = ' ';
      for (char c : {',', ';', '\t'})
        if (line.find(c) != std::string::npos) {
          delimiter = c;
          break;
        }
    }
    fields.clear();
    if (delimiter == ' ') {
      std::istringstream parts(line);
      for (std::string f; parts >> f;) fields.push_back(f);
    } else {
      size_t at = 0;
      while (true) {
        const size_t next = line.find(delimiter, at);
        fields.push_back(line.substr(at, next == std::string::npos ? next : next - at));
        if (next == std::string::npos) break;
        at = next + 1;
      }
    }
    std::vector<double> row(fields.size());
    bool numbers = true;
    for (size_t j = 0; j < fields.size(); j++) numbers = ParseNumber(fields[j], &row[j]) && numbers;
    if (t.cols == 0) {
      t.cols = static_cast<std::int64_t>(fields.size());
      if (!numbers) {  // the names
        for (std::string& f : fields) {
          const size_t b = f.find_first_not_of(" \t\r\""), e = f.find_last_not_of(" \t\r\"");
          t.names.push_back(b == std::string::npos ? "" : f.substr(b, e - b + 1));
        }
        continue;
      }
    }
    if (!numbers) Fail(path + ", line " + std::to_string(number) + ": not a number");
    if (static_cast<std::int64_t>(fields.size()) != t.cols)
      Fail(path + ", line " + std::to_string(number) + ": expected " + std::to_string(t.cols) + " fields");
    t.values.insert(t.values.end(), row.begin(), row.end());
    t.rows++;
  }
  return t;
}

// What a fit or a prediction is given.
struct Data {
  std::vector<float> x;  // row by row
  std::int64_t rows = 0, features = 0;
  std::vector<double> y, weight;
  std::vector<std::uint8_t> event;
  bool has_y = false;
};

struct Columns {
  std::string target, weight, event, rows;
  bool target_by_default = false;
};

// y = 2 x0 + sin(3 x1) + noise whose spread grows with x2
Data Synthetic(const std::string& spec, const Columns& c) {
  std::int64_t rows = 0, features = 0, seed = 0, a = 0, b = -1;
  if (std::sscanf(spec.c_str(), "%lld,%lld,%lld", static_cast<long long*>(&rows), static_cast<long long*>(&features),
                  static_cast<long long*>(&seed)) != 3 ||
      rows < 1 || features < 3)
    Fail("synthetic data is synthetic:ROWS,FEATURES,SEED with at least 3 features");
  if (!c.rows.empty() && std::sscanf(c.rows.c_str(), "%lld:%lld", static_cast<long long*>(&a), static_cast<long long*>(&b)) != 2)
    Fail("--rows is A:B");
  if (c.rows.empty()) b = rows;
  if (a < 0 || b > rows || a >= b) Fail("--rows is outside the data");
  Data d;
  d.rows = b - a;
  d.features = features;
  d.has_y = true;
  d.x.resize(static_cast<size_t>(d.rows * features));
  d.y.resize(static_cast<size_t>(d.rows));
  // every row has its own stream, so any range of rows can be made alone
  for (std::int64_t i = a; i < b; i++) {
    ngboost::Rng rng(static_cast<std::uint32_t>(seed * 1000003 + i));
    float* row = d.x.data() + (i - a) * features;
    for (std::int64_t j = 0; j < features; j++) row[j] = static_cast<float>(rng.normal());
    d.y[static_cast<size_t>(i - a)] = 2.0 * row[0] + std::sin(3.0 * row[1]) + std::exp(0.3 * row[2]) * rng.normal();
  }
  return d;
}

std::int64_t Column(const Table& t, const std::string& which) {
  char* end = nullptr;
  const long long index = std::strtoll(which.c_str(), &end, 10);
  if (end == which.c_str() + which.size() && !which.empty()) {
    const std::int64_t j = index < 0 ? t.cols + index : index;
    if (j < 0 || j >= t.cols) Fail("there is no column " + which);
    return j;
  }
  for (size_t j = 0; j < t.names.size(); j++)
    if (t.names[j] == which) return static_cast<std::int64_t>(j);
  Fail("there is no column named " + which);
}

Data Read(const std::string& source, const Columns& c) {
  if (source.compare(0, 10, "synthetic:") == 0) return Synthetic(source.substr(10), c);
  const Table t = EndsWith(source, ".npy") ? ReadNpy(source) : ReadCsv(source);
  if (t.rows < 1) Fail(source + " has no rows");
  std::int64_t a = 0, b = t.rows;
  if (!c.rows.empty() && (std::sscanf(c.rows.c_str(), "%lld:%lld", static_cast<long long*>(&a), static_cast<long long*>(&b)) != 2 ||
                          a < 0 || b > t.rows || a >= b))
    Fail("--rows is A:B, inside the data");
  const std::int64_t target = !c.target.empty() ? Column(t, c.target) : (c.target_by_default ? t.cols - 1 : -1);
  const std::int64_t weight = c.weight.empty() ? -1 : Column(t, c.weight);
  const std::int64_t event = c.event.empty() ? -1 : Column(t, c.event);
  Data d;
  d.rows = b - a;
  d.has_y = target >= 0;
  for (std::int64_t j = 0; j < t.cols; j++) d.features += j != target && j != weight && j != event;
  if (d.features < 1) Fail(source + " has no feature columns");
  d.x.reserve(static_cast<size_t>(d.rows * d.features));
  for (std::int64_t i = a; i < b; i++) {
    const double* row = t.values.data() + i * t.cols;
    for (std::int64_t j = 0; j < t.cols; j++) {
      if (j == target) {
        d.y.push_back(row[j]);
      } else if (j == weight) {
        d.weight.push_back(row[j]);
      } else if (j == event) {
        d.event.push_back(row[j] != 0);
      } else {
        d.x.push_back(static_cast<float>(row[j]));
      }
    }
  }
  return d;
}

ngboost::Dataset Wrap(const Data& d) {
  ngboost::Dataset out(d.x.data(), d.rows, d.features);
  if (d.has_y) out.target(d.y);
  if (!d.event.empty()) out.event(d.event);
  if (!d.weight.empty()) out.weight(d.weight);
  return out;
}

struct Args {
  std::vector<std::string> plain;            // DATA
  std::map<std::string, std::string> flags;  // --name value
  std::vector<std::pair<std::string, std::string>> options;  // NAME=VALUE
  std::string Flag(const char* name, const char* fallback = "") const {
    auto it = flags.find(name);
    return it == flags.end() ? fallback : it->second;
  }
};

Args Parse(int argc, char** argv) {
  Args a;
  for (int i = 2; i < argc; i++) {
    const std::string s = argv[i];
    if (s.compare(0, 2, "--") == 0) {
      if (i + 1 >= argc) Fail(s + " needs a value");
      a.flags[s.substr(2)] = argv[++i];
    } else if (s.find('=') != std::string::npos && s.compare(0, 10, "synthetic:") != 0 && a.plain.size() == 1) {
      a.options.emplace_back(s.substr(0, s.find('=')), s.substr(s.find('=') + 1));
    } else {
      a.plain.push_back(s);
    }
  }
  return a;
}

Columns ColumnsOf(const Args& a, bool target_by_default) {
  Columns c;
  c.target = a.Flag("target");
  c.weight = a.Flag("weight");
  c.event = a.Flag("event");
  c.rows = a.Flag("rows");
  c.target_by_default = target_by_default;
  return c;
}

double Seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

int Train(const Args& a) {
  if (a.plain.size() != 1) Fail("train takes one DATA");
  auto start = std::chrono::steady_clock::now();
  const Columns columns = ColumnsOf(a, true);
  const Data data = Read(a.plain[0], columns);
  const ngboost::Dataset train = Wrap(data);
  ngboost::Options options;
  for (const auto& kv : a.options) options.set(kv.first, kv.second);
  ngboost::Extras extras;
  std::unique_ptr<ngboost::Dataset> valid;
  if (!a.Flag("valid").empty()) {
    Columns c = columns;
    c.rows.clear();
    valid = std::make_unique<ngboost::Dataset>(Wrap(Read(a.Flag("valid"), c)));
    extras.validation = valid.get();
  }
  extras.log = [](const char* line) {
    std::printf("%s\n", line);
    std::fflush(stdout);
  };
  std::printf("rows=%lld features=%lld load_seconds=%.3f\n", static_cast<long long>(data.rows),
              static_cast<long long>(data.features), Seconds(start));
  std::fflush(stdout);
  start = std::chrono::steady_clock::now();
  const ngboost::Model model = ngboost::Model::train(options, train, extras);
  std::printf("iterations=%lld fit_seconds=%.3f on_device=%d\n", static_cast<long long>(model.n_iterations()),
              Seconds(start), model.on_device() ? 1 : 0);
  if (!model.train_loss().empty()) std::printf("train_loss=%.10g\n", model.train_loss().back());
  if (!model.val_loss().empty())
    std::printf("val_loss=%.10g best_iteration=%lld\n", model.val_loss().back(),
                static_cast<long long>(model.best_iteration()));
  if (!a.Flag("model").empty()) {
    model.save(a.Flag("model"));
    std::printf("model=%s\n", a.Flag("model").c_str());
  }
  return 0;
}

int Predict(const Args& a) {
  if (a.plain.size() != 1 || a.Flag("model").empty()) Fail("predict takes one DATA and --model FILE");
  const Data data = Read(a.plain[0], ColumnsOf(a, false));
  const ngboost::Dataset x = Wrap(data);
  const ngboost::Model model = ngboost::Model::load(a.Flag("model"));
  const std::string what = a.Flag("what", "mean");
  std::vector<double> out;
  if (what == "mean") {
    out = model.predict(x);
  } else if (what == "params") {
    out = model.predict_params(x);
  } else if (what == "proba") {
    out = model.predict_proba(x);
  } else {
    Fail("--what is mean, params or proba");
  }
  std::FILE* file = stdout;
  if (!a.Flag("out").empty() && (file = std::fopen(a.Flag("out").c_str(), "w")) == nullptr)
    Fail("cannot write " + a.Flag("out"));
  const size_t width = out.size() / static_cast<size_t>(data.rows);
  for (size_t i = 0; i < out.size(); i++)
    std::fprintf(file, "%.17g%c", out[i], (i + 1) % width == 0 ? '\n' : ',');
  if (file != stdout && std::fclose(file) != 0) Fail("cannot write " + a.Flag("out"));
  if (data.has_y) std::fprintf(stderr, "score=%.10g\n", model.score(x));
  return 0;
}

int Tracker(const Args& a) {
  const int workers = std::atoi(a.Flag("workers", "0").c_str());
  if (workers < 1) Fail("tracker takes --workers N");
  ngboost::Tracker tracker(workers, std::atoi(a.Flag("port", "0").c_str()), std::atoi(a.Flag("timeout", "0").c_str()));
  std::printf("port=%d\n", tracker.port());
  std::fflush(stdout);
  tracker.wait();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string command = argc > 1 ? argv[1] : "help";
  try {
    if (command == "train") return Train(Parse(argc, argv));
    if (command == "predict") return Predict(Parse(argc, argv));
    if (command == "tracker") return Tracker(Parse(argc, argv));
    if (command == "version") {
      std::printf("%s\n", ngboost::version().c_str());
      return 0;
    }
    std::fputs(kUsage, command == "help" || command == "--help" || command == "-h" ? stdout : stderr);
    return command == "help" || command == "--help" || command == "-h" ? 0 : 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ngboost: %s\n", e.what());
    return 1;
  }
}
