// Python extension module for ngboost-neo (nanobind).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "api/estimator.h"
#include "boost/booster.h"
#include "boost/native_manifold.h"
#include "boost/train.h"
#include "boost/tree_learner.h"
#include "collective/communicator.h"
#include "core/device.h"
#include "core/parallel.h"
#include "data/features.h"
#include "dist/start.h"
#include "dist/kernel.h"
#include "numerics/lapack.h"
#include "numerics/npmath.h"
#include "numerics/reduce.h"
#include "numerics/special.h"
#include "rng/mt19937.h"
#include "tree/exact/exact_builder.h"

namespace nb = nanobind;
using namespace nb::literals;
using ngb::intp;

namespace {

using F32Matrix = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F32Vector = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I32Vector = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F64Matrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using F64Vector = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using I64Vector = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8Vector = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U32Vector = nb::ndarray<const std::uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using NpF64 = nb::ndarray<nb::numpy, double>;
using NpI64 = nb::ndarray<nb::numpy, std::int64_t>;

// ---- NumPy array construction (always a fresh copy owned by Python) ----------

template <typename T>
nb::ndarray<nb::numpy, T> CopyToNumpy(const T* src, std::initializer_list<size_t> shape) {
  size_t total = 1;
  for (size_t s : shape) total *= s;
  T* data = new T[total > 0 ? total : 1];
  if (total > 0) std::memcpy(data, src, total * sizeof(T));
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

nb::object RowsObject(const ngb::RowSet& rows) {
  if (rows.idx == nullptr) return nb::none();
  return nb::cast(CopyToNumpy<std::int64_t>(rows.idx, {static_cast<size_t>(rows.n)}));
}

nb::bytes NodesBytes(const ngb::Tree& t) {
  return nb::bytes(reinterpret_cast<const char*>(t.nodes.data()),
                   t.nodes.size() * sizeof(ngb::TreeNode));
}
nb::bytes ValuesBytes(const ngb::Tree& t) {
  return nb::bytes(reinterpret_cast<const char*>(t.value.data()), t.value.size() * sizeof(double));
}

ngb::Tree TreeFromBytes(const nb::bytes& nodes, const nb::bytes& values, intp max_depth,
                        intp n_features) {
  ngb::Tree t;
  size_t count = nodes.size() / sizeof(ngb::TreeNode);
  if (nodes.size() != count * sizeof(ngb::TreeNode) || values.size() != count * sizeof(double))
    throw nb::value_error("tree buffers have inconsistent sizes");
  t.nodes.resize(count);
  t.value.resize(count);
  std::memcpy(t.nodes.data(), nodes.c_str(), nodes.size());
  std::memcpy(t.value.data(), values.c_str(), values.size());
  t.max_depth = max_depth;
  t.n_features = n_features;
  return t;
}

// The categories of a tree as Python sees them: None, or for every feature (the
// float32 values as bytes, whether missing values were seen).
nb::object CategoriesObject(const ngb::Tree& t) {
  if (t.categories.empty()) return nb::none();
  nb::list out;
  for (size_t j = 0; j < t.categories.size(); j++) {
    const std::vector<float>& c = t.categories[j];
    const bool has_nan = j < t.category_has_nan.size() && t.category_has_nan[j] != 0;
    out.append(nb::make_tuple(nb::bytes(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(float)), has_nan));
  }
  return out;
}
void SetCategories(ngb::Tree* t, nb::handle categories) {
  if (categories.is_none()) return;
  nb::list all = nb::cast<nb::list>(categories);
  if (static_cast<intp>(nb::len(all)) != t->n_features) throw nb::value_error("one entry per feature is needed");
  t->categories.resize(static_cast<size_t>(t->n_features));
  t->category_has_nan.assign(static_cast<size_t>(t->n_features), 0);
  size_t j = 0;
  for (nb::handle h : all) {
    nb::tuple entry = nb::cast<nb::tuple>(h);
    nb::bytes values = nb::cast<nb::bytes>(entry[0]);
    t->categories[j].resize(values.size() / sizeof(float));
    std::memcpy(t->categories[j].data(), values.c_str(), t->categories[j].size() * sizeof(float));
    t->category_has_nan[j] = nb::cast<bool>(entry[1]) ? 1 : 0;
    j++;
  }
  // a categorical split needs the categories of its feature
  for (const ngb::TreeNode& node : t->nodes)
    if (node.left_child != ngb::kTreeLeaf && node.split_kind > ngb::kSplitNumeric &&
        (node.feature < 0 || node.feature >= t->n_features))
      throw nb::value_error("a categorical split refers to a feature the tree does not have");
}

// ---- datasets ---------------------------------------------------------------

struct PyDataset {
  PyDataset() = default;
  PyDataset(const PyDataset&) = delete;
  PyDataset& operator=(const PyDataset&) = delete;
  PyDataset(PyDataset&&) = default;
  int token = 0;
  intp n = 0;
  intp p = 0;
  bool has_features = false;
  ngb::FeatureMatrix features;
  bool is_sparse = false;
  ngb::SparseMatrix sparse;

  ngb::DataRef Ref(const ngb::HostBridge* host) const {
    ngb::DataRef r;
    r.token = token;
    r.n = n;
    r.p = p;
    r.features = has_features && !is_sparse ? &features : nullptr;
    r.sparse = is_sparse ? &sparse : nullptr;
    r.host = host;
    return r;
  }
};

// ---- host (Python) side of the three interfaces -------------------------------

// Learners that are Python objects: the Python side keeps them in a list and
// hands out integer handles.
class PyBridge final : public ngb::HostBridge {
 public:
  explicit PyBridge(nb::object obj) : obj_(std::move(obj)) {}

  bool valid() const { return !obj_.is_none(); }

  std::int64_t Fit(intp k, int token, const ngb::RowSet& rows, const intp* col_idx, intp n_cols,
                   const double* g, const double* w, std::int64_t seed) const {
    nb::gil_scoped_acquire gil;
    nb::object wobj = w == nullptr ? nb::none()
                                   : nb::cast(CopyToNumpy<double>(w, {static_cast<size_t>(rows.n)}));
    nb::object sobj = seed < 0 ? nb::none() : nb::cast(seed);
    nb::object h = obj_.attr("fit")(k, token, RowsObject(rows),
                                    CopyToNumpy<std::int64_t>(col_idx, {static_cast<size_t>(n_cols)}),
                                    CopyToNumpy<double>(g, {static_cast<size_t>(rows.n)}), wobj, sobj);
    return nb::cast<std::int64_t>(h);
  }

  void PredictHandle(std::int64_t handle, int token, const ngb::RowSet& rows, const intp* col_idx,
                     intp n_cols, double* out) const override {
    nb::gil_scoped_acquire gil;
    nb::object r = obj_.attr("predict")(
        handle, token, RowsObject(rows),
        CopyToNumpy<std::int64_t>(col_idx, {static_cast<size_t>(n_cols)}));
    auto arr = nb::cast<F64Vector>(r);
    if (static_cast<intp>(arr.shape(0)) != rows.n)
      throw nb::value_error("base learner returned predictions of the wrong length");
    std::memcpy(out, arr.data(), sizeof(double) * static_cast<size_t>(rows.n));
  }

  bool NeedsSeed(intp k) const {
    nb::gil_scoped_acquire gil;
    return nb::cast<bool>(obj_.attr("needs_seed")(k));
  }

 private:
  nb::object obj_;
};

class PyFittedLearner final : public ngb::FittedLearner {
 public:
  explicit PyFittedLearner(std::int64_t handle) : handle_(handle) {}
  void PredictBatch(const ngb::FitBatch& batch, double* out) const override {
    batch.data.host->PredictHandle(handle_, batch.data.token, batch.rows, batch.col_idx, batch.n_cols, out);
  }
  void PredictAll(const ngb::DataRef& data, const intp* col_idx, intp n_cols, int,
                  double* out) const override {
    if (data.host == nullptr) throw std::runtime_error("this model holds Python base learners");
    ngb::RowSet rows;
    rows.n = data.n;
    data.host->PredictHandle(handle_, data.token, rows, col_idx, n_cols, out);
  }
  std::int64_t py_handle() const override { return handle_; }

 private:
  std::int64_t handle_;
};

class PyLearner final : public ngb::BaseLearner {
 public:
  PyLearner(const PyBridge* bridge, intp k, bool needs_seed)
      : bridge_(bridge), k_(k), needs_seed_(needs_seed) {}
  bool NeedsSeed() const override { return needs_seed_; }
  bool WantsNativeBatch() const override { return false; }
  std::unique_ptr<ngb::FittedLearner> Fit(const ngb::FitBatch& batch, const double* g,
                                          const double* w, std::int64_t seed) override {
    std::int64_t h = bridge_->Fit(k_, batch.data.token, batch.rows, batch.col_idx, batch.n_cols, g, w, seed);
    return std::make_unique<PyFittedLearner>(h);
  }

 private:
  const PyBridge* bridge_;
  intp k_;
  bool needs_seed_;
};

// A distribution / score implemented by Python objects.
class PyManifold final : public ngb::Manifold {
 public:
  PyManifold(nb::object obj, intp k) : obj_(std::move(obj)), k_(k) {}
  intp n_params() const override { return k_; }
  double TotalScore(const ngb::DataRef& data, const ngb::RowSet& rows, const double* params,
                    const double* weights) override {
    nb::gil_scoped_acquire gil;
    nb::object wobj = weights == nullptr
                          ? nb::none()
                          : nb::cast(CopyToNumpy<double>(weights, {static_cast<size_t>(rows.n)}));
    nb::object r = obj_.attr("total_score")(
        data.token, RowsObject(rows),
        CopyToNumpy<double>(params, {static_cast<size_t>(rows.n), static_cast<size_t>(k_)}), wobj);
    return nb::cast<double>(r);
  }
  void Grad(const ngb::DataRef& data, const ngb::RowSet& rows, const double* params, bool natural,
            double* out) override {
    nb::gil_scoped_acquire gil;
    nb::object r = obj_.attr("grad")(
        data.token, RowsObject(rows),
        CopyToNumpy<double>(params, {static_cast<size_t>(rows.n), static_cast<size_t>(k_)}), natural);
    auto arr = nb::cast<F64Matrix>(r);
    if (static_cast<intp>(arr.shape(0)) != rows.n || static_cast<intp>(arr.shape(1)) != k_)
      throw nb::value_error("grad() returned an array of the wrong shape");
    std::memcpy(out, arr.data(), sizeof(double) * static_cast<size_t>(rows.n * k_));
  }

 private:
  nb::object obj_;
  intp k_;
};

// ---- helpers to read keyword-style dicts ---------------------------------------

template <typename T>
T Get(const nb::dict& d, const char* key) {
  if (!d.contains(key)) throw nb::key_error(key);
  return nb::cast<T>(d[key]);
}
template <typename T>
T GetOr(const nb::dict& d, const char* key, T fallback) {
  if (!d.contains(key)) return fallback;
  nb::object o = d[key];
  if (o.is_none()) return fallback;
  return nb::cast<T>(o);
}

// RandomState.get_state(): ("MT19937", key, pos, has_gauss, cached_gaussian).
void LoadRandom(const nb::tuple& state, ngb::LegacyRandom* r) {
  if (nb::cast<std::string>(state[0]) != "MT19937") throw nb::value_error("the random state is not an MT19937");
  U32Vector key = nb::cast<U32Vector>(state[1]);
  if (key.shape(0) != ngb::MT19937::kN) throw nb::value_error("rng key must have 624 entries");
  r->bits.SetState(key.data(), nb::cast<int>(state[2]));
  r->has_gauss = nb::cast<int>(state[3]) != 0;
  r->gauss = nb::cast<double>(state[4]);
}
nb::tuple StoreRandom(const ngb::LegacyRandom& r) {
  return nb::make_tuple("MT19937", CopyToNumpy<std::uint32_t>(r.bits.key(), {static_cast<size_t>(ngb::MT19937::kN)}),
                        r.bits.pos(), r.has_gauss ? 1 : 0, r.gauss);
}

ngb::ExactTreeSpec TreeSpecFromDict(const nb::dict& d) {
  ngb::ExactTreeSpec s;
  nb::object md = d["max_depth"];
  s.has_max_depth = !md.is_none();
  if (s.has_max_depth) s.max_depth = nb::cast<intp>(md);
  s.min_samples_split_is_fraction = Get<bool>(d, "min_samples_split_is_fraction");
  if (s.min_samples_split_is_fraction) {
    s.min_samples_split_fraction = Get<double>(d, "min_samples_split");
  } else {
    s.min_samples_split = Get<intp>(d, "min_samples_split");
  }
  s.min_samples_leaf_is_fraction = Get<bool>(d, "min_samples_leaf_is_fraction");
  if (s.min_samples_leaf_is_fraction) {
    s.min_samples_leaf_fraction = Get<double>(d, "min_samples_leaf");
  } else {
    s.min_samples_leaf = Get<intp>(d, "min_samples_leaf");
  }
  s.min_weight_fraction_leaf = Get<double>(d, "min_weight_fraction_leaf");
  s.min_impurity_decrease = Get<double>(d, "min_impurity_decrease");
  nb::object rs = d["random_state"];
  s.has_random_state = !rs.is_none();
  if (s.has_random_state) s.random_state = nb::cast<std::uint32_t>(rs);
  s.criterion = static_cast<ngb::TreeCriterion>(GetOr<int>(d, "criterion", 0));
  s.random_splitter = GetOr<bool>(d, "random_splitter", false);
  s.max_features = static_cast<ngb::ExactTreeSpec::MaxFeatures>(GetOr<int>(d, "max_features_kind", 0));
  s.max_features_value = GetOr<double>(d, "max_features", 0.0);
  s.max_leaf_nodes = GetOr<intp>(d, "max_leaf_nodes", -1);
  s.ccp_alpha = GetOr<double>(d, "ccp_alpha", 0.0);
  if (d.contains("monotonic_cst"))
    for (nb::handle v : nb::list(d["monotonic_cst"])) s.monotonic.push_back(static_cast<std::int8_t>(nb::cast<int>(v)));
  if (d.contains("categorical"))
    for (nb::handle v : nb::list(d["categorical"])) s.categorical.push_back(nb::cast<bool>(v) ? 1 : 0);
  return s;
}

struct TargetArrays {
  std::optional<nb::ndarray<const double, nb::c_contig, nb::device::cpu>> y;
  std::optional<I64Vector> label;
  std::optional<U8Vector> event;
  ngb::TargetStore Store() const {
    ngb::TargetStore s;
    if (y.has_value()) {
      s.y = y->data();
      s.y_dim = y->ndim() == 2 ? static_cast<intp>(y->shape(1)) : 1;
    }
    if (label.has_value()) s.label = label->data();
    if (event.has_value()) s.event = event->data();
    return s;
  }
};

TargetArrays TargetsFromDict(const nb::dict& d) {
  TargetArrays t;
  if (d.contains("y") && !d["y"].is_none())
    t.y = nb::cast<nb::ndarray<const double, nb::c_contig, nb::device::cpu>>(d["y"]);
  if (d.contains("label") && !d["label"].is_none()) t.label = nb::cast<I64Vector>(d["label"]);
  if (d.contains("event") && !d["event"].is_none()) t.event = nb::cast<U8Vector>(d["event"]);
  return t;
}

// The model as Python sees it.
struct PyModel {
  PyModel() = default;
  PyModel(const PyModel&) = delete;
  PyModel& operator=(const PyModel&) = delete;
  PyModel(PyModel&&) = default;
  ngb::Model model;
  // The generator's state when a fit was left by an exception.
  std::vector<std::uint32_t> left_key;
  int left_pos = 0;
};

nb::list IterationLearners(const ngb::IterationRecord& it) {
  nb::list out;
  for (const auto& l : it.learners) {
    if (const ngb::Tree* t = l->tree()) {
      out.append(nb::make_tuple("tree", NodesBytes(*t), ValuesBytes(*t), t->max_depth, t->n_features, CategoriesObject(*t)));
    } else {
      out.append(nb::make_tuple("py", l->py_handle()));
    }
  }
  return out;
}

}  // namespace

namespace {
int NpmathIndex(const std::string& fn) {
  if (fn == "exp") return ngb::npmath::kExp;
  if (fn == "log") return ngb::npmath::kLog;
  if (fn == "log1p") return ngb::npmath::kLog1p;
  if (fn == "power") return ngb::npmath::kPow;
  throw nb::value_error("unknown function");
}
}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "ngboost-neo native core";

  // NumPy's exception types for the conditions the core reports.
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const ngb::LinAlgError& e) {
      nb::object cls = nb::module_::import_("numpy.linalg").attr("LinAlgError");
      PyErr_SetString(cls.ptr(), e.what());
    } catch (const ngb::ZeroWeightError& e) {
      PyErr_SetString(PyExc_ZeroDivisionError, e.what());
    } catch (const ngb::SampleError& e) {
      PyErr_SetString(PyExc_ValueError, e.what());
    }
  });

  m.def("hardware_threads", &ngb::HardwareThreads);
  // Parses a device string and says whether this build and machine can use it.
  m.def("device_info", [](const std::string& text) {
    ngb::DeviceSpec spec = ngb::ParseDevice(text);
    nb::dict d;
    const char* kinds[] = {"cpu", "cuda", "rocm", "mlx"};
    d["kind"] = kinds[static_cast<int>(spec.kind)];
    d["ordinal"] = spec.ordinal;
    d["name"] = ngb::DeviceName(spec);
    d["compiled"] = ngb::DeviceCompiled(spec.kind);
    d["problem"] = ngb::DeviceProblem(spec);
    return d;
  });
  m.def("has_kernel", [](const std::string& dist, const std::string& score, bool censored, intp size,
                         double param) {
    ngb::KernelSpec spec{dist, score, censored, size, param};
    return ngb::MakeKernel(spec) != nullptr;
  }, "dist"_a, "score"_a, "censored"_a, "size"_a, "param"_a = 0.0);

  // ---- distributed training: the hub all workers connect to ---------------------
  nb::class_<ngb::Hub>(m, "Hub")
      .def(nb::init<int>(), "n_workers"_a)
      .def_prop_ro("port", &ngb::Hub::port)
      .def("join", [](ngb::Hub& self) {
        nb::gil_scoped_release release;
        return self.Join();
      })
      .def("close", &ngb::Hub::Close);

  // ---- datasets ---------------------------------------------------------------
  nb::class_<PyDataset>(m, "Dataset")
      .def("__init__",
           [](PyDataset* self, int token, intp n, intp p, std::optional<F32Matrix> X, int n_threads) {
             new (self) PyDataset();
             self->token = token;
             self->n = n;
             self->p = p;
             if (X.has_value()) {
               if (static_cast<intp>(X->shape(0)) != n || static_cast<intp>(X->shape(1)) != p)
                 throw nb::value_error("X has the wrong shape");
               const float* x = X->data();
               nb::gil_scoped_release release;
               ngb::PoolScope pool(n_threads);
               self->features = ngb::FeatureMatrix::FromRowMajor(x, n, p, n_threads);
               self->has_features = true;
             }
           },
           "token"_a, "n"_a, "p"_a, "X"_a.none(), "n_threads"_a = 1)
      .def_prop_ro("has_features", [](const PyDataset& d) { return d.has_features; })
      // features compressed by column, row indices ascending and unique
      .def("set_sparse",
           [](PyDataset& d, I32Vector indptr, I32Vector indices, F32Vector data) {
             if (static_cast<intp>(indptr.shape(0)) != d.p + 1 || indices.shape(0) != data.shape(0))
               throw nb::value_error("the sparse matrix has the wrong shape");
             d.sparse.n = d.n;
             d.sparse.p = d.p;
             d.sparse.indptr.assign(indptr.data(), indptr.data() + indptr.shape(0));
             d.sparse.indices.assign(indices.data(), indices.data() + indices.shape(0));
             d.sparse.data.assign(data.data(), data.data() + data.shape(0));
             d.is_sparse = d.has_features = true;
           })
      .def_prop_ro("exact_safe",
                   [](const PyDataset& d) { return d.has_features && (d.is_sparse || d.features.exact_safe); })
      .def_prop_ro("n", [](const PyDataset& d) { return d.n; })
      .def_prop_ro("p", [](const PyDataset& d) { return d.p; });

  // ---- model --------------------------------------------------------------------
  nb::class_<PyModel>(m, "Model")
      .def(nb::init<>())
      .def("set_init_params",
           [](PyModel& self, F64Vector v) { self.model.init_params.assign(v.data(), v.data() + v.shape(0)); })
      .def_prop_ro("n_iterations", [](const PyModel& self) { return self.model.iterations.size(); })
      .def_prop_ro("n_params", [](const PyModel& self) { return self.model.n_params(); })
      .def("iteration",
           [](const PyModel& self, size_t i) {
             const ngb::IterationRecord& it = self.model.iterations.at(i);
             nb::dict d;
             d["scale"] = it.scale;
             d["scale_is_int"] = it.scale_is_int;
             d["col_idx"] = CopyToNumpy<std::int64_t>(it.col_idx.data(), {it.col_idx.size()});
             d["learners"] = IterationLearners(it);
             nb::list seeds;
             for (std::int64_t sd : it.seeds) {
               if (sd < 0) {
                 seeds.append(nb::none());
               } else {
                 seeds.append(nb::int_(sd));
               }
             }
             d["seeds"] = seeds;
             return d;
           })
      .def("scales",
           [](const PyModel& self) {
             nb::list out;
             for (const auto& it : self.model.iterations) {
               if (it.scale_is_int) {
                 out.append(nb::int_(static_cast<std::int64_t>(it.scale)));
               } else {
                 out.append(nb::float_(it.scale));
               }
             }
             return out;
           })
      .def("col_idxs",
           [](const PyModel& self, size_t first) {
             nb::list out;
             for (size_t i = first; i < self.model.iterations.size(); i++) {
               const auto& c = self.model.iterations[i].col_idx;
               out.append(CopyToNumpy<std::int64_t>(c.data(), {c.size()}));
             }
             return out;
           },
           "first"_a = 0)
      .def("interrupted_rng",
           [](PyModel& self, U32Vector key, int pos) {
             std::vector<std::uint32_t> k(key.data(), key.data() + key.shape(0));
             if (!self.left_key.empty()) {
               k.swap(self.left_key);
               pos = self.left_pos;
             }
             self.left_key.clear();
             return nb::make_tuple(CopyToNumpy<std::uint32_t>(k.data(), {k.size()}), pos);
           })
      .def("truncate",
           [](PyModel& self, size_t n) {
             if (n < self.model.iterations.size()) self.model.iterations.resize(n);
           })
      // The columns of the data that some tree treats as categorical.
      .def("categorical_columns",
           [](const PyModel& self) {
             std::vector<intp> out;
             for (const ngb::IterationRecord& it : self.model.iterations)
               for (const auto& l : it.learners) {
                 const ngb::Tree* t = l->tree();
                 if (t == nullptr) continue;
                 for (size_t j = 0; j < t->categories.size() && j < it.col_idx.size(); j++)
                   if (!t->categories[j].empty() || t->category_has_nan[j]) out.push_back(it.col_idx[j]);
               }
             std::sort(out.begin(), out.end());
             out.erase(std::unique(out.begin(), out.end()), out.end());
             return out;
           })
      .def("append_iteration",
           [](PyModel& self, double scale, bool scale_is_int, I64Vector col_idx, nb::list learners) {
             ngb::IterationRecord rec;
             rec.scale = scale;
             rec.scale_is_int = scale_is_int;
             rec.col_idx.assign(col_idx.data(), col_idx.data() + col_idx.shape(0));
             for (nb::handle h : learners) {
               nb::tuple t = nb::cast<nb::tuple>(h);
               std::string kind = nb::cast<std::string>(t[0]);
               if (kind == "tree") {
                 ngb::Tree tree = TreeFromBytes(nb::cast<nb::bytes>(t[1]), nb::cast<nb::bytes>(t[2]),
                                                nb::cast<intp>(t[3]), nb::cast<intp>(t[4]));
                 if (nb::len(t) > 5) SetCategories(&tree, t[5]);
                 for (const ngb::TreeNode& node : tree.nodes)
                   if (node.split_kind > ngb::kSplitNumeric && tree.categories.empty())
                     throw nb::value_error("a tree with categorical splits needs its categories");
                 rec.learners.push_back(std::make_unique<ngb::FittedTree>(std::move(tree)));
               } else {
                 rec.learners.push_back(std::make_unique<PyFittedLearner>(nb::cast<std::int64_t>(t[1])));
               }
             }
             self.model.iterations.push_back(std::move(rec));
           });

  // ---- prediction -----------------------------------------------------------------
  m.def(
      "pred_param",
      [](const PyModel& pm, double learning_rate, const PyDataset& data, intp max_iter, int n_threads,
         nb::object bridge, bool staged) -> nb::object {
        PyBridge host(bridge);
        ngb::DataRef ref = data.Ref(bridge.is_none() ? nullptr : &host);
        const intp n = data.n, k = pm.model.n_params();
        if (!staged) {
          std::vector<double> params(static_cast<size_t>(n * k));
          {
            nb::gil_scoped_release release;
            ngb::PredParam(pm.model, learning_rate, ref, max_iter, n_threads, params.data());
          }
          return nb::cast(CopyToNumpy<double>(params.data(), {static_cast<size_t>(n), static_cast<size_t>(k)}));
        }
        size_t stages = pm.model.iterations.size();
        if (max_iter != 0 && static_cast<size_t>(max_iter) < stages) stages = static_cast<size_t>(max_iter);
        std::vector<double> all(stages * static_cast<size_t>(n * k));
        std::vector<double> params(static_cast<size_t>(n * k));
        {
          nb::gil_scoped_release release;
          ngb::PredParam(pm.model, learning_rate, ref, max_iter, n_threads, params.data(),
                         [&](intp stage, const double* p) {
                           std::memcpy(all.data() + static_cast<size_t>(stage - 1) * static_cast<size_t>(n * k), p,
                                       sizeof(double) * static_cast<size_t>(n * k));
                         });
        }
        return nb::cast(CopyToNumpy<double>(all.data(), {stages, static_cast<size_t>(n), static_cast<size_t>(k)}));
      },
      "model"_a, "learning_rate"_a, "data"_a, "max_iter"_a, "n_threads"_a, "bridge"_a.none(), "staged"_a = false);

  // ---- fit --------------------------------------------------------------------------
  m.def(
      "fit",
      [](PyModel& pm, nb::dict cfg, nb::dict manifold_spec, nb::list learner_specs, const PyDataset& train,
         std::optional<F64Vector> sample_weight, std::optional<PyDataset*> val_opt,
         std::optional<F64Vector> val_weight, U32Vector rng_key, int rng_pos, nb::object bridge_obj,
         nb::dict hooks_spec) {
        ngb::BoosterConfig c;
        c.n_estimators = Get<intp>(cfg, "n_estimators");
        c.learning_rate = Get<double>(cfg, "learning_rate");
        c.minibatch_frac = Get<double>(cfg, "minibatch_frac");
        c.col_sample = Get<double>(cfg, "col_sample");
        c.tol = Get<double>(cfg, "tol");
        c.natural_gradient = Get<bool>(cfg, "natural_gradient");
        c.use_early_stopping = Get<bool>(cfg, "use_early_stopping");
        c.early_stopping_rounds = GetOr<intp>(cfg, "early_stopping_rounds", 0);
        c.verbose = Get<bool>(cfg, "verbose");
        c.verbose_eval = Get<intp>(cfg, "verbose_eval");
        c.n_threads = Get<int>(cfg, "n_threads");

        if (rng_key.shape(0) != ngb::MT19937::kN) throw nb::value_error("rng key must have 624 entries");
        ngb::MT19937 rng(0);
        rng.SetState(rng_key.data(), rng_pos);
        struct Leave {
          PyModel& pm;
          ngb::MT19937& rng;
          int before = std::uncaught_exceptions();
          ~Leave() {
            if (std::uncaught_exceptions() <= before) return;
            pm.left_key.assign(rng.key(), rng.key() + ngb::MT19937::kN);
            pm.left_pos = rng.pos();
          }
        } leave{pm, rng};
        pm.left_key.clear();

        // Distributed run: connect to the hub before anything else.
        std::unique_ptr<ngb::Communicator> comm;
        std::unique_ptr<ngb::MT19937> row_rng;
        if (cfg.contains("collective") && !cfg["collective"].is_none()) {
          nb::dict co = nb::cast<nb::dict>(cfg["collective"]);
          const std::string host = Get<std::string>(co, "host");
          const int port = Get<int>(co, "port"), rank = Get<int>(co, "rank"), size = Get<int>(co, "size");
          const std::uint32_t row_seed = Get<std::uint32_t>(co, "row_seed");
          {
            nb::gil_scoped_release release;
            comm = ngb::ConnectToHub(host, port, rank, size);
          }
          row_rng = std::make_unique<ngb::MT19937>(row_seed);
          c.comm = comm.get();
        }
        // An error on this worker ends the session for all of them.
        struct FailTogether {
          std::unique_ptr<ngb::Communicator>& comm;
          int before = std::uncaught_exceptions();
          ~FailTogether() {
            if (comm && std::uncaught_exceptions() > before) comm->Fail();
          }
        } fail_together{comm};

        PyBridge bridge(bridge_obj);
        const PyDataset* val = val_opt.has_value() ? *val_opt : nullptr;
        ngb::DataRef train_ref = train.Ref(&bridge);
        ngb::DataRef val_ref;
        if (val != nullptr) val_ref = val->Ref(&bridge);

        // manifold
        std::unique_ptr<ngb::Manifold> manifold;
        TargetArrays train_targets, val_targets;
        std::string mkind = Get<std::string>(manifold_spec, "kind");
        ngb::KernelSpec ks;
        if (mkind == "native") {
          ks.dist = Get<std::string>(manifold_spec, "dist");
          ks.score = Get<std::string>(manifold_spec, "score");
          ks.censored = GetOr<bool>(manifold_spec, "censored", false);
          ks.size = GetOr<intp>(manifold_spec, "size", 0);
          ks.param = GetOr<double>(manifold_spec, "param", 0.0);
          auto kernel = ngb::MakeKernel(ks);
          if (!kernel) throw nb::value_error("no native kernel for this distribution and score");
          auto nm = std::make_unique<ngb::NativeManifold>(std::move(kernel), c.n_threads,
                                                         GetOr<bool>(manifold_spec, "exact", true));
          if (nm->kernel().monte_carlo()) {
            // NumPy's global random state, fetched and put back around each use
            nb::object state = manifold_spec["random_state"];
            ngb::RandomSource source;
            source.load = [state](ngb::LegacyRandom* r) {
              nb::gil_scoped_acquire gil;
              LoadRandom(nb::cast<nb::tuple>(state.attr("get_state")()), r);
            };
            source.store = [state](const ngb::LegacyRandom& r) {
              nb::gil_scoped_acquire gil;
              state.attr("set_state")(StoreRandom(r));
            };
            if (manifold_spec.contains("fallback")) {
              auto python = std::make_shared<PyManifold>(manifold_spec["fallback"], nm->n_params());
              source.fallback = [python](const ngb::DataRef& d, const ngb::RowSet& rows, const double* params,
                                         bool natural, double* out) { python->Grad(d, rows, params, natural, out); };
            }
            nm->SetRandomSource(std::move(source));
          }
          train_targets = TargetsFromDict(nb::cast<nb::dict>(manifold_spec["train"]));
          nm->SetTargets(train.token, train_targets.Store());
          if (val != nullptr) {
            val_targets = TargetsFromDict(nb::cast<nb::dict>(manifold_spec["val"]));
            nm->SetTargets(val->token, val_targets.Store());
          }
          manifold = std::move(nm);
        } else {
          manifold = std::make_unique<PyManifold>(manifold_spec["object"], Get<intp>(manifold_spec, "n_params"));
        }
        const intp k = manifold->n_params();
        if (pm.model.n_params() != k) throw nb::value_error("init_params does not match the distribution");

        // learners
        if (static_cast<intp>(nb::len(learner_specs)) != k)
          throw nb::value_error("one base learner per distribution parameter is required");
        std::vector<std::unique_ptr<ngb::BaseLearner>> owned;
        std::vector<ngb::BaseLearner*> learners;
        std::shared_ptr<ngb::HistContext> hist_context;
        std::vector<ngb::ExactTreeSpec> hist_specs;
        intp idx = 0;
        for (nb::handle h : learner_specs) {
          nb::dict d = nb::cast<nb::dict>(h);
          std::string kind = Get<std::string>(d, "kind");
          if (kind == "exact_tree") {
            if (!train.has_features) throw nb::value_error("native trees need native features");
            owned.push_back(std::make_unique<ngb::ExactTreeLearner>(TreeSpecFromDict(d)));
          } else if (kind == "hist_tree") {
            if (!train.has_features) throw nb::value_error("native trees need native features");
            if (!hist_context) {
              const int max_bin = Get<int>(d, "max_bin");  // read before the GIL is released
              const ngb::DeviceSpec dev = ngb::ParseDevice(GetOr<std::string>(cfg, "device", "cpu"));
              nb::gil_scoped_release release;
              hist_context = ngb::MakeHistContext(train_ref, max_bin, dev, c.n_threads, c.comm);
            }
            owned.push_back(std::make_unique<ngb::HistTreeLearner>(TreeSpecFromDict(d), hist_context));
            hist_specs.push_back(TreeSpecFromDict(d));
          } else {
            owned.push_back(std::make_unique<PyLearner>(&bridge, idx, Get<bool>(d, "needs_seed")));
          }
          learners.push_back(owned.back().get());
          idx++;
        }

        // hooks
        ngb::FitHooks hooks;
        nb::object train_monitor = hooks_spec.contains("train_monitor") ? nb::object(hooks_spec["train_monitor"]) : nb::none();
        nb::object val_monitor = hooks_spec.contains("val_monitor") ? nb::object(hooks_spec["val_monitor"]) : nb::none();
        nb::object on_verbose = hooks_spec.contains("on_verbose") ? nb::object(hooks_spec["on_verbose"]) : nb::none();
        nb::object on_message = hooks_spec.contains("on_message") ? nb::object(hooks_spec["on_message"]) : nb::none();
        if (!train_monitor.is_none()) {
          hooks.train_monitor = [&](const ngb::RowSet& rows, const double* params, const double* w) {
            nb::gil_scoped_acquire gil;
            nb::object wobj = w == nullptr ? nb::none()
                                           : nb::cast(CopyToNumpy<double>(w, {static_cast<size_t>(rows.n)}));
            return nb::cast<double>(train_monitor(
                RowsObject(rows),
                CopyToNumpy<double>(params, {static_cast<size_t>(rows.n), static_cast<size_t>(k)}), wobj));
          };
        }
        if (!val_monitor.is_none()) {
          hooks.val_monitor = [&](const double* params) {
            nb::gil_scoped_acquire gil;
            return nb::cast<double>(val_monitor(
                CopyToNumpy<double>(params, {static_cast<size_t>(val->n), static_cast<size_t>(k)})));
          };
        }
        if (!on_verbose.is_none()) {
          hooks.on_verbose = [&](intp itr, double loss, double val_loss, double scale, double grad_norm) {
            nb::gil_scoped_acquire gil;
            on_verbose(itr, loss, val_loss, scale, grad_norm);
          };
        }
        if (!on_message.is_none()) {
          hooks.on_message = [&](int kind, intp itr, double value) {
            nb::gil_scoped_acquire gil;
            on_message(kind, itr, value);
          };
        }
        nb::object on_fp_error = hooks_spec.contains("on_fp_error") ? nb::object(hooks_spec["on_fp_error"]) : nb::none();
        if (!on_fp_error.is_none()) {
          hooks.on_fp_error = [&](const char* kind, const ngb::RowSet& rows, const double* params) {
            nb::gil_scoped_acquire gil;
            on_fp_error(kind, RowsObject(rows),
                        CopyToNumpy<double>(params, {static_cast<size_t>(rows.n), static_cast<size_t>(k)}));
          };
        }
        // Python base learners, several at a time when n_jobs asks for it.
        std::vector<intp> py_learners;
        for (intp j = 0; j < k; j++)
          if (dynamic_cast<PyLearner*>(learners[static_cast<size_t>(j)]) != nullptr) py_learners.push_back(j);
        if (py_learners.size() > 1 && !bridge_obj.is_none() && nb::cast<bool>(bridge_obj.attr("parallel"))) {
          hooks.fit_all = [&](const ngb::FitBatch& batch, const double* grads, intp kk, const double* w,
                              const std::vector<std::int64_t>& seeds) {
            std::vector<std::unique_ptr<ngb::FittedLearner>> out(static_cast<size_t>(kk));
            std::vector<double> g(static_cast<size_t>(batch.rows.n));
            auto column = [&](intp j) {
              for (intp i = 0; i < batch.rows.n; i++) g[static_cast<size_t>(i)] = grads[i * kk + j];
            };
            {
              nb::gil_scoped_acquire gil;
              nb::list ks, gs, ss;
              for (intp j : py_learners) {
                column(j);
                ks.append(j);
                gs.append(CopyToNumpy<double>(g.data(), {g.size()}));
                const std::int64_t seed = seeds[static_cast<size_t>(j)];
                ss.append(seed < 0 ? nb::none() : nb::object(nb::cast(seed)));
              }
              nb::object wobj = w == nullptr ? nb::none() : nb::cast(CopyToNumpy<double>(w, {g.size()}));
              nb::object handles = bridge_obj.attr("fit_many")(
                  ks, batch.data.token, RowsObject(batch.rows),
                  CopyToNumpy<std::int64_t>(batch.col_idx, {static_cast<size_t>(batch.n_cols)}), gs, wobj, ss);
              size_t q = 0;
              for (nb::handle h : handles)
                out[static_cast<size_t>(py_learners[q++])] = std::make_unique<PyFittedLearner>(nb::cast<std::int64_t>(h));
            }
            for (intp j = 0; j < kk; j++) {
              if (out[static_cast<size_t>(j)]) continue;
              column(j);
              out[static_cast<size_t>(j)] =
                  learners[static_cast<size_t>(j)]->Fit(batch, g.data(), w, seeds[static_cast<size_t>(j)]);
            }
            return out;
          };
        }
        hooks.on_iteration_end = []() {
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) throw nb::python_error();
        };

        const double* w = sample_weight.has_value() ? sample_weight->data() : nullptr;
        const double* vw = val_weight.has_value() ? val_weight->data() : nullptr;
        size_t first = pm.model.iterations.size();
        ngb::FitOutput out;
        ngb::TrainReport report;
        const ngb::TargetStore store = train_targets.Store();
        ngb::TrainJob job;
        job.model = &pm.model;
        job.config = c;
        job.manifold = manifold.get();
        job.kernel = mkind == "native" ? &ks : nullptr;
        job.targets = &store;
        job.learners = learners;
        job.hist = hist_context.get();
        job.hist_specs = hist_specs;
        job.train = train_ref;
        job.weight = w;
        job.val = val != nullptr ? &val_ref : nullptr;
        job.val_weight = vw;
        job.rng = &rng;
        job.row_rng = row_rng.get();
        {
          nb::gil_scoped_release release;
          out = ngb::Train(job, hooks, &report);
          comm.reset();  // leave the session cleanly before returning to Python
        }
        nb::dict r;
        r["status"] = static_cast<int>(out.status);
        r["status_itr"] = out.status_itr;
        r["failed_col_idx"] = CopyToNumpy<std::int64_t>(out.failed_col_idx.data(), {out.failed_col_idx.size()});
        r["loss_list"] = CopyToNumpy<double>(out.loss_list.data(), {out.loss_list.size()});
        r["val_loss_list"] = CopyToNumpy<double>(out.val_loss_list.data(), {out.val_loss_list.size()});
        r["has_best"] = out.has_best;
        r["best_val_loss_itr"] = out.best_val_loss_itr;
        r["first_new_iteration"] = first;
        r["on_device"] = report.on_device;
        r["host_gradient_steps"] = report.host_gradient_steps;
        r["gpu_repeats"] = report.gpu_repeats;
        nb::dict timing;
        timing["setup"] = out.t_setup;
        timing["loss"] = out.t_loss;
        timing["gradient"] = out.t_grad;
        timing["trees"] = out.t_trees;
        timing["line_search"] = out.t_line_search;
        timing["update"] = out.t_update;
        r["timing"] = timing;
        r["rng_key"] = CopyToNumpy<std::uint32_t>(rng.key(), {static_cast<size_t>(ngb::MT19937::kN)});
        r["rng_pos"] = rng.pos();
        return r;
      },
      "model"_a, "config"_a, "manifold"_a, "learners"_a, "train"_a, "sample_weight"_a.none(),
      "val"_a.none(), "val_weight"_a.none(), "rng_key"_a, "rng_pos"_a, "bridge"_a.none(), "hooks"_a);

  // A model of native trees in libngboost's file format (include/ngboost.h).
  m.def("library_bytes", [](const PyModel& pm, nb::dict dist, nb::dict options, double learning_rate, intp n_features,
                            intp y_dim, std::optional<intp> best_iteration, std::vector<double> train_loss,
                            std::vector<double> val_loss, nb::tuple rng_state) {
    ngb::api::Options o;
    for (auto [k, v] : options) o.Set(nb::cast<std::string>(k), nb::cast<std::string>(v));
    auto e = ngb::api::NewEstimator(o, nullptr, nullptr);
    e->dist.name = Get<std::string>(dist, "name");
    e->dist.score = Get<std::string>(dist, "score");
    e->dist.size = Get<intp>(dist, "size");
    e->dist.fixed_df = Get<double>(dist, "fixed_df");
    e->dist.max_df = Get<double>(dist, "max_df");
    e->learning_rate = learning_rate;
    e->n_features = n_features;
    e->y_dim = y_dim;
    e->has_best = best_iteration.has_value();
    e->best_iteration = best_iteration.value_or(-1);
    e->train_loss = std::move(train_loss);
    e->val_loss = std::move(val_loss);
    ngb::LegacyRandom rng;
    LoadRandom(rng_state, &rng);
    e->rng = rng.bits;
    e->model.init_params = pm.model.init_params;
    for (const ngb::IterationRecord& it : pm.model.iterations) {
      ngb::IterationRecord copy;
      copy.col_idx = it.col_idx;
      copy.seeds = it.seeds;
      copy.scale = it.scale;
      copy.scale_is_int = it.scale_is_int;
      for (const auto& l : it.learners) {
        if (l->tree() == nullptr) throw nb::value_error("only models made of regression trees can be exported");
        copy.learners.push_back(std::make_unique<ngb::FittedTree>(ngb::Tree(*l->tree())));
      }
      e->model.iterations.push_back(std::move(copy));
    }
    const std::string bytes = e->Save();
    return nb::bytes(bytes.data(), bytes.size());
  });
  // Dist.fit(Y): (params, whether they are the reference's bits, reached without
  // a floating-point error).
  m.def("fit_marginal", [](const std::string& dist, bool censored, intp size, double param, double start_df,
                           nb::dict targets, int n_threads) {
    TargetArrays ta = TargetsFromDict(targets);
    const ngb::TargetStore st = ta.Store();
    ngb::Targets t;
    t.y = st.y;
    t.label = st.label;
    t.y_dim = st.y_dim;
    const intp n = static_cast<intp>(ta.y.has_value() ? ta.y->shape(0) : ta.label->shape(0));
    ngb::StartingFit fit;
    {
      nb::gil_scoped_release release;
      ngb::PoolScope pool(n_threads);
      fit = ngb::FitMarginal(ngb::KernelSpec{dist, "LogScore", censored, size, param}, t, n, n_threads, start_df);
    }
    return nb::make_tuple(CopyToNumpy<double>(fit.params.data(), {fit.params.size()}), fit.exact && !fit.fp_error);
  }, "dist"_a, "censored"_a, "size"_a, "param"_a, "start_df"_a, "targets"_a, "n_threads"_a = 1);
  // LogScore.metric() of a kernel with a sampled metric, and the state it leaves.
  m.def("mc_metric", [](const std::string& dist, intp size, F64Matrix params, nb::tuple state, int n_threads,
                        bool exact) -> nb::object {
    auto kernel = ngb::MakeKernel(ngb::KernelSpec{dist, "LogScore", false, size, 0.0});
    if (!kernel || !kernel->monte_carlo()) throw nb::value_error("not a kernel with a sampled metric");
    ngb::LegacyRandom rng;
    LoadRandom(state, &rng);
    const size_t n = params.shape(0), k = static_cast<size_t>(kernel->n_params());
    if (params.shape(1) != k) throw nb::value_error("params has the wrong width");
    std::vector<double> out(n * k * k);
    ngb::PoolScope pool(n_threads);
    if (!ngb::MonteCarloMetric(*kernel, params.data(), static_cast<intp>(n), &rng, n_threads, exact, out.data()))
      return nb::none();
    return nb::make_tuple(CopyToNumpy<double>(out.data(), {n, k, k}), StoreRandom(rng));
  }, "dist"_a, "size"_a, "params"_a, "state"_a, "n_threads"_a = 1, "exact"_a = true);
  // Draws from NumPy's legacy distributions (tests).
  m.def("legacy_draw", [](const std::string& fn, double a, double b, intp size, nb::tuple state) {
    ngb::LegacyRandom r;
    LoadRandom(state, &r);
    std::vector<double> out(static_cast<size_t>(size));
    for (double& v : out) {
      if (fn == "normal") v = r.Normal(a, b);
      else if (fn == "beta") v = r.Beta(a, b);
      else if (fn == "standard_gamma") v = r.StandardGamma(a);
      else if (fn == "binomial") v = static_cast<double>(r.Binomial(static_cast<std::int64_t>(a), b));
      else if (fn == "poisson") v = static_cast<double>(r.Poisson(a));
      else if (fn == "negative_binomial") v = static_cast<double>(r.NegativeBinomial(a, b));
      else throw nb::value_error("unknown distribution");
    }
    return nb::make_tuple(CopyToNumpy<double>(out.data(), {out.size()}), StoreRandom(r));
  });

  // ---- test hooks: kernels -------------------------------------------------------
  m.def(
      "kernel_eval",
      [](const std::string& dist, const std::string& score, bool censored, intp size, double param,
         F64Matrix params, nb::dict targets, const std::string& what_in) -> nb::object {
        ngb::KernelSpec ks{dist, score, censored, size, param};
        auto kernel = ngb::MakeKernel(ks);
        if (!kernel) throw nb::value_error("no native kernel for this distribution and score");
        const intp n = static_cast<intp>(params.shape(0)), k = kernel->n_params();
        if (static_cast<intp>(params.shape(1)) != k) throw nb::value_error("params has the wrong width");
        TargetArrays ta = TargetsFromDict(targets);
        ngb::TargetStore st = ta.Store();
        ngb::Targets t;
        t.y = st.y;
        t.label = st.label;
        t.event = st.event;
        t.y_dim = st.y_dim;
        // "stable_score", "stable_d_score": what histogram mode computes
        std::string what = what_in;
        if (what.compare(0, 7, "stable_") == 0) {
          kernel->UseStableForms();
          what = what.substr(7);
        }
        if (what == "score") {
          std::vector<double> out(static_cast<size_t>(n));
          kernel->Score(params.data(), t, n, out.data());
          return nb::cast(CopyToNumpy<double>(out.data(), {static_cast<size_t>(n)}));
        }
        if (what == "d_score") {
          std::vector<double> out(static_cast<size_t>(n * k));
          kernel->DScore(params.data(), t, n, out.data());
          return nb::cast(CopyToNumpy<double>(out.data(), {static_cast<size_t>(n), static_cast<size_t>(k)}));
        }
        if (what == "metric") {
          std::vector<double> out(static_cast<size_t>(n * k * k));
          kernel->Metric(params.data(), n, out.data());
          return nb::cast(CopyToNumpy<double>(
              out.data(), {static_cast<size_t>(n), static_cast<size_t>(k), static_cast<size_t>(k)}));
        }
        if (what == "expected_metric") {
          std::vector<double> out(static_cast<size_t>(n * k * k));
          if (!kernel->ExpectedMetric(params.data(), n, out.data())) return nb::none();
          return nb::cast(CopyToNumpy<double>(
              out.data(), {static_cast<size_t>(n), static_cast<size_t>(k), static_cast<size_t>(k)}));
        }
        if (what == "natural_closed_form") {
          std::vector<double> out(static_cast<size_t>(n * k));
          if (!kernel->Natural(params.data(), t, n, out.data())) return nb::none();
          return nb::cast(CopyToNumpy<double>(out.data(), {static_cast<size_t>(n), static_cast<size_t>(k)}));
        }
        if (what == "natural_grad") {
          std::vector<double> out(static_cast<size_t>(n * k)), metric(static_cast<size_t>(n * k * k));
          kernel->DScore(params.data(), t, n, out.data());
          kernel->Metric(params.data(), n, metric.data());
          ngb::NaturalGradient(metric.data(), out.data(), n, k, 1);
          return nb::cast(CopyToNumpy<double>(out.data(), {static_cast<size_t>(n), static_cast<size_t>(k)}));
        }
        throw nb::value_error("unknown quantity");
      },
      "dist"_a, "score"_a, "censored"_a, "size"_a, "param"_a, "params"_a, "targets"_a, "what"_a);

  // ---- test hooks: RNG ----------------------------------------------------
  nb::class_<ngb::MT19937>(m, "MT19937")
      .def(nb::init<std::uint32_t>(), "seed"_a)
      .def("seed", &ngb::MT19937::Seed)
      .def("set_state",
           [](ngb::MT19937& self, U32Vector key, int pos) {
             if (key.shape(0) != ngb::MT19937::kN) throw nb::value_error("key must have 624 entries");
             self.SetState(key.data(), pos);
           })
      .def("get_state",
           [](const ngb::MT19937& self) {
             return nb::make_tuple(
                 nb::bytes(reinterpret_cast<const char*>(self.key()), sizeof(std::uint32_t) * ngb::MT19937::kN),
                 self.pos());
           })
      .def("randint", &ngb::MT19937::RandInt, "low"_a, "high"_a)
      .def("interval", &ngb::MT19937::Interval)
      .def("next_u32", &ngb::MT19937::NextU32)
      .def("choice_no_replace", &ngb::MT19937::ChoiceNoReplace, "n"_a, "size"_a);

  m.def("sk_rand_int", [](intp low, intp high, std::uint32_t state) {
    intp v = ngb::SkRandInt(low, high, &state);
    return nb::make_tuple(v, state);
  });

  // ---- test hooks: numerics -----------------------------------------------
  m.def("np_sum", [](F64Vector a) { return ngb::NpSum(a.data(), static_cast<intp>(a.shape(0))); });
  m.def("np_mean", [](F64Vector a) { return ngb::NpMean(a.data(), static_cast<intp>(a.shape(0))); });
  m.def("lapack_backend", []() { return std::string(ngb::lapack::BackendName()); });
  m.def("bind_lapack",
        [](const std::string& path, const std::string& gesv, const std::string& gesdd,
           const std::string& gemm, const std::string& gemv, const std::string& dot, bool ilp64) {
          return ngb::lapack::BindLibrary(path.c_str(), gesv.c_str(), gesdd.c_str(), gemm.c_str(),
                                          gemv.c_str(), dot.c_str(), ilp64);
        });
  // ---- NumPy's own elementwise loops (numerics/npmath.h) ----------------------
  // `info` is the capsule numpy.ufunc._get_strided_loop filled in, or None to go
  // back to the C library. The capsule is kept alive for the life of the process.
  m.def("bind_numpy_loop", [](const std::string& fn, nb::object info, bool plain_nan) {
    const int which = NpmathIndex(fn);
    if (info.is_none()) {
      // the C library; plain_nan: with NumPy's NaN for invalid arguments
      ngb::npmath::Bind(static_cast<ngb::npmath::Fn>(which), ngb::npmath::Loop(), plain_nan);
      return true;
    }
    struct CallInfo {  // numpy_1.24_ufunc_call_info
      void* strided_loop;
      void* context;
      void* auxdata;
      unsigned char requires_pyapi;
      unsigned char no_floatingpoint_errors;
    };
    auto* ci = static_cast<CallInfo*>(PyCapsule_GetPointer(info.ptr(), "numpy_1.24_ufunc_call_info"));
    if (ci == nullptr) {
      PyErr_Clear();
      return false;
    }
    if (ci->strided_loop == nullptr || ci->requires_pyapi) return false;
    ngb::npmath::Loop loop;
    loop.fn = reinterpret_cast<decltype(loop.fn)>(ci->strided_loop);
    loop.context = ci->context;
    loop.auxdata = ci->auxdata;
    info.inc_ref();  // NumPy ties the loop's data to the capsule
    ngb::npmath::Bind(static_cast<ngb::npmath::Fn>(which), loop);
    return true;
  }, nb::arg("fn"), nb::arg("info").none(), nb::arg("plain_nan") = false);
  m.def("numpy_loop_bound", [](const std::string& fn) {
    return ngb::npmath::Bound(static_cast<ngb::npmath::Fn>(NpmathIndex(fn)));
  });
  // What the kernels compute for NumPy's exp / log / log1p / power.
  m.def("npmath_apply", [](const std::string& fn, F64Vector a, std::optional<F64Vector> b) {
    size_t n = a.shape(0);
    std::vector<double> out(n);
    const double* x = a.data();
    const int which = NpmathIndex(fn);
    if (which == ngb::npmath::kPow && (!b.has_value() || b->shape(0) != n))
      throw nb::value_error("power needs two arrays of one length");
    const double* y = b.has_value() ? b->data() : nullptr;
    {
      nb::gil_scoped_release release;
      for (size_t i = 0; i < n; i++) {
        switch (which) {
          case ngb::npmath::kExp: out[i] = ngb::npmath::Exp(x[i]); break;
          case ngb::npmath::kLog: out[i] = ngb::npmath::Log(x[i]); break;
          case ngb::npmath::kLog1p: out[i] = ngb::npmath::Log1p(x[i]); break;
          default: out[i] = ngb::npmath::Pow(x[i], y[i]); break;
        }
      }
    }
    return nb::bytes(reinterpret_cast<const char*>(out.data()), n * sizeof(double));
  }, nb::arg("fn"), nb::arg("a"), nb::arg("b") = nb::none());

  m.def("libm_apply", [](const std::string& fn, F64Vector a) {
    size_t n = a.shape(0);
    std::vector<double> out(n);
    const double* x = a.data();
    for (size_t i = 0; i < n; i++) {
      if (fn == "exp") out[i] = std::exp(x[i]);
      else if (fn == "log") out[i] = std::log(x[i]);
      else if (fn == "sqrt") out[i] = std::sqrt(x[i]);
      else if (fn == "log1p") out[i] = std::log1p(x[i]);
      else if (fn == "pow") out[i] = std::pow(x[i], 2.5);
      else throw nb::value_error("unknown function");
    }
    return nb::bytes(reinterpret_cast<const char*>(out.data()), n * sizeof(double));
  });

  m.def("special_apply", [](const std::string& fn, F64Vector a, std::optional<F64Vector> b) {
    size_t n = a.shape(0);
    std::vector<double> out(n);
    const double* x = a.data();
    const double* y = b.has_value() ? b->data() : nullptr;
    namespace sf = ngb::special;
    for (size_t i = 0; i < n; i++) {
      if (fn == "ndtr") out[i] = sf::ndtr(x[i]);
      else if (fn == "log_ndtr") out[i] = sf::log_ndtr(x[i]);
      else if (fn == "gamma") out[i] = sf::gamma(x[i]);
      else if (fn == "gammaln") out[i] = sf::gammaln(x[i]);
      else if (fn == "loggamma") out[i] = sf::loggamma(x[i]);
      else if (fn == "digamma") out[i] = sf::digamma(x[i]);
      else if (fn == "log1p") out[i] = sf::log1p(x[i]);
      else if (fn == "expit") out[i] = sf::expit(x[i]);
      else if (fn == "log_expit") out[i] = sf::log_expit(x[i]);
      else if (fn == "erf") out[i] = sf::erf(x[i]);
      else if (fn == "erfc") out[i] = sf::erfc(x[i]);
      else if (fn == "expm1") out[i] = sf::expm1(x[i]);
      else if (fn == "poch") out[i] = sf::poch(x[i], y[i]);
      else if (fn == "zeta") out[i] = sf::zeta(x[i], y[i]);
      else if (fn == "betaln") out[i] = sf::betaln(x[i], y[i]);
      else if (fn == "xlogy") out[i] = sf::xlogy(x[i], y[i]);
      else if (fn == "xlog1py") out[i] = sf::xlog1py(x[i], y[i]);
      else throw nb::value_error("unknown function");
    }
    return CopyToNumpy<double>(out.data(), {n});
  }, "fn"_a, "a"_a, "b"_a.none());
  // Row-wise dgesv: metric (n,K,K) row-major, grad (n,K). Returns (solution bytes, n_failed).
  m.def("solve_rows", [](nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> metric,
                         F64Matrix grad, bool generic) {
    intp n = static_cast<intp>(grad.shape(0)), k = static_cast<intp>(grad.shape(1));
    std::vector<double> out(grad.data(), grad.data() + n * k);
    intp bad = 0;
    if (!generic) {
      std::vector<intp> singular;
      ngb::SolveRows(metric.data(), out.data(), n, k, 1, &singular);
      bad = static_cast<intp>(singular.size());
    } else {
      std::vector<double> a(static_cast<size_t>(k * k));
      std::vector<intp> ipiv(static_cast<size_t>(k));
      for (intp i = 0; i < n; i++) {
        const double* mi = metric.data() + i * k * k;
        for (intp r = 0; r < k; r++)
          for (intp cc = 0; cc < k; cc++) a[static_cast<size_t>(r + cc * k)] = mi[r * k + cc];
        if (ngb::lapack::GenericGesv(k, a.data(), out.data() + i * k, ipiv.data()) != 0) bad++;
      }
    }
    return nb::make_tuple(nb::bytes(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(double)), bad);
  });


  // Score._natural_gradient(grad, metric) as the native core computes it.
  m.def("natural_gradient", [](nb::ndarray<const double, nb::ndim<3>, nb::c_contig, nb::device::cpu> metric,
                               F64Matrix grad, int n_threads) {
    intp n = static_cast<intp>(grad.shape(0)), k = static_cast<intp>(grad.shape(1));
    std::vector<double> out(grad.data(), grad.data() + n * k);
    ngb::PoolScope pool(n_threads);
    ngb::NaturalGradient(metric.data(), out.data(), n, k, n_threads);
    return CopyToNumpy<double>(out.data(), {static_cast<size_t>(n), static_cast<size_t>(k)});
  }, "metric"_a, "grad"_a, "n_threads"_a = 1);

  // ---- test hook: one exact tree ------------------------------------------
  // One tree with any options (the dict of ngboost_neo._native.tree_spec).
  m.def("fit_tree", [](F32Matrix X, F64Vector y, std::optional<F64Vector> w, nb::dict spec, std::int64_t seed) {
    const intp n = static_cast<intp>(X.shape(0)), p = static_cast<intp>(X.shape(1));
    ngb::FeatureMatrix fm = ngb::FeatureMatrix::FromRowMajor(X.data(), n, p, 1);
    ngb::FitBatch batch;
    batch.rows.n = n;
    batch.n_cols = p;
    batch.cols = fm.cols.data();
    batch.missing_mask = fm.any_nan ? fm.col_has_nan.data() : nullptr;
    ngb::ExactTreeLearner learner(TreeSpecFromDict(spec));
    auto fitted = learner.Fit(batch, y.data(), w.has_value() ? w->data() : nullptr, seed);
    std::vector<double> pred(static_cast<size_t>(n));
    fitted->PredictBatch(batch, pred.data());
    return nb::make_tuple(NodesBytes(*fitted->tree()), ValuesBytes(*fitted->tree()), CategoriesObject(*fitted->tree()),
                          CopyToNumpy<double>(pred.data(), {pred.size()}));
  }, nb::arg("X"), nb::arg("y"), nb::arg("w").none(), nb::arg("spec"), nb::arg("seed"));

  m.def(
      "fit_exact_tree",
      [](F32Matrix X, F64Vector y, std::optional<F64Vector> sample_weight, intp max_depth,
         intp min_samples_split, intp min_samples_leaf, double min_weight_leaf,
         double min_impurity_decrease, std::uint32_t rand_r_state, int n_threads, bool use_index) {
        intp n = static_cast<intp>(X.shape(0)), p = static_cast<intp>(X.shape(1));
        if (static_cast<intp>(y.shape(0)) != n) throw nb::value_error("y has the wrong length");
        const double* w = nullptr;
        if (sample_weight.has_value()) {
          if (static_cast<intp>(sample_weight->shape(0)) != n)
            throw nb::value_error("sample_weight has the wrong length");
          w = sample_weight->data();
        }
        ngb::PoolScope pool(n_threads);
        ngb::FeatureMatrix fm = ngb::FeatureMatrix::FromRowMajor(X.data(), n, p, n_threads);
        std::vector<const std::uint32_t*> sorted(static_cast<size_t>(p), nullptr);
        intp n_distinct = 0;
        if (use_index) {
          const ngb::ExactIndex& index = fm.EnsureExactIndex(n_threads);
          for (intp f = 0; f < p; f++) {
            if (index.distinct[static_cast<size_t>(f)]) {
              sorted[static_cast<size_t>(f)] = index.order[static_cast<size_t>(f)].data();
              n_distinct++;
            }
          }
        }
        ngb::ExactTreeParams params;
        params.max_depth = max_depth;
        params.min_samples_split = min_samples_split;
        params.min_samples_leaf = min_samples_leaf;
        params.min_weight_leaf = min_weight_leaf;
        params.min_impurity_decrease = min_impurity_decrease;
        ngb::Tree tree;
        {
          nb::gil_scoped_release release;
          tree = ngb::BuildExactTree(fm.cols.data(), n, p, y.data(), w,
                                     fm.any_nan ? fm.col_has_nan.data() : nullptr,
                                     use_index ? sorted.data() : nullptr, params, rand_r_state,
                                     n_threads);
        }
        std::vector<double> pred(static_cast<size_t>(n));
        tree.Predict(fm.cols.data(), n, pred.data());
        return nb::make_tuple(NodesBytes(tree), ValuesBytes(tree), tree.max_depth,
                              nb::bytes(reinterpret_cast<const char*>(pred.data()), pred.size() * sizeof(double)),
                              n_distinct);
      },
      "X"_a, "y"_a, "sample_weight"_a.none(), "max_depth"_a, "min_samples_split"_a,
      "min_samples_leaf"_a, "min_weight_leaf"_a, "min_impurity_decrease"_a, "rand_r_state"_a,
      "n_threads"_a = 1, "use_index"_a = true);
}
