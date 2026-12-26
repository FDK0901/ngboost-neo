// Histogram device for Apple GPUs through MLX (a custom Metal kernel).
//
// Metal has no 64-bit atomics, so the 64-bit fixed-point targets cannot be
// summed directly. Each value is first made non-negative by adding a bias, then
// cut into limbs of B bits, with B small enough that the sum of one limb over
// all rows of the batch still fits 32 bits. The kernel adds the limbs with
// 32-bit atomics; the host puts the limb sums back together and removes the
// bias (count * bias). The result is the same integer histogram the CPU and the
// CUDA / ROCm devices produce, so the tree is the same too.
//
// The trainer below keeps parameters, scores, gradients, the line search and
// the update on the GPU as well. Metal has no float64: values are pairs of
// float32 (dd.metal, about 48 bits), and the formulas are those of dist/rows.h,
// translated by tools/gen_metal.py. A step whose values leave float32's
// exponent range shows up as NaN or infinity and is computed by the host.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include <mlx/backend/metal/metal.h>

#include "backend/gpu/dev_math.h"
#include "core/parallel.h"
#include "dist/rows.h"
#include "metal_rows.h"
#include "tree/hist/hist_device.h"

namespace ngb {

namespace mx = mlx::core;

namespace {

const char* kKernelSource = R"METAL(
    uint i = thread_position_in_grid.x;
    uint j = thread_position_in_grid.y;
    uint n_total = (uint)meta[0];
    uint n_cols = (uint)meta[1];
    uint limbs = (uint)meta[2];
    uint weighted = (uint)meta[3];
    uint width = (uint)meta[4];
    if (weighted != 0u && skip[i] != 0) {
        return;
    }
    int slot = slot_of_node[node_of[i]];
    if (slot < 0) {
        return;
    }
    uint bin = (uint)bins[(uint)cols[j] * n_total + rows[i]];
    uint o = (((uint)slot * n_cols + j) * 256u + bin) * width;
    for (uint l = 0; l < limbs; l++) {
        atomic_fetch_add_explicit(&hist[o + l], glimbs[i * limbs + l], memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&hist[o + limbs], 1u, memory_order_relaxed);
    if (weighted != 0u) {
        for (uint l = 0; l < limbs; l++) {
            atomic_fetch_add_explicit(&hist[o + limbs + 1u + l], wlimbs[i * limbs + l], memory_order_relaxed);
        }
    }
)METAL";

int BitLength(std::uint64_t v) {
  int b = 0;
  while (v != 0) {
    b++;
    v >>= 1;
  }
  return b;
}

// How the fixed-point targets of a tree are cut up, and the pieces.
struct Limbs {
  int bits = 16, count = 4;
  std::uint64_t bias_g = 0, bias_w = 0;
  bool weighted = false;
  std::unique_ptr<mx::array> g, w;
  std::unique_ptr<mx::array> skip;  // 1 for rows whose weight is zero

  // Chooses bias and limb size for n values of magnitude up to max_g and
  // max_w; returns the exponent of bias_g.
  int Plan(intp n, std::uint64_t max_g, std::uint64_t max_w) {
    const int bits_g = BitLength(max_g) + 1, bits_w = BitLength(max_w) + 1;
    bias_g = 1ull << (bits_g - 1);
    bias_w = 1ull << (bits_w - 1);
    // A limb sum over n rows must stay below 2**32.
    bits = std::max(1, std::min(16, 32 - BitLength(static_cast<std::uint64_t>(std::max<intp>(n, 1)))));
    count = (std::max(bits_g, weighted ? bits_w : 1) + bits - 1) / bits;
    return bits_g - 1;
  }
};

class MlxHistDevice;

class MlxHistSession final : public HistSession {
 public:
  explicit MlxHistSession(MlxHistDevice* device) : d_(device) {}
  void Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) override;
  void BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) override;
  void ApplySplits(const HistSplit*, intp) override {}  // the host's node array is uploaded per level

 private:
  MlxHistDevice* d_;
  const std::int32_t* node_of_ = nullptr;
  Limbs limbs_;
};

class MlxHistDevice final : public HistDevice {
 public:
  explicit MlxHistDevice(const BinnedMatrix* binned) : n_total_(binned->n) {
    if (!mlx::core::metal::is_available()) throw std::runtime_error("MLX: no Metal device is available");
    if (static_cast<std::uint64_t>(binned->n) * static_cast<std::uint64_t>(binned->p) >= (1ull << 32))
      throw std::runtime_error("device='mlx' supports up to 2**32 feature values (rows x columns)");
    bins_ = std::make_unique<mx::array>(binned->data.data(), mx::Shape{static_cast<int>(binned->data.size())}, mx::uint8);
    mx::eval({*bins_});
    kernel_ = mx::fast::metal_kernel(
        "ngb_hist", {"bins", "rows", "cols", "node_of", "slot_of_node", "skip", "glimbs", "wlimbs", "meta"}, {"hist"},
        kKernelSource, "", /*ensure_row_contiguous=*/true, /*atomic_outputs=*/true);
  }
  std::string name() const override { return "mlx"; }
  bool concurrent_sessions() const override { return false; }

  void SetBatch(std::uint64_t, const intp* rows, intp n_rows, const intp* cols, intp n_cols) override {
    n_rows_ = n_rows;
    n_cols_ = n_cols;
    host_rows_.clear();
    if (rows != nullptr) host_rows_.assign(rows, rows + n_rows);
    std::vector<std::uint32_t> r(static_cast<size_t>(std::max<intp>(n_rows, 1)), 0);
    for (intp i = 0; i < n_rows; i++) r[static_cast<size_t>(i)] = static_cast<std::uint32_t>(rows == nullptr ? i : rows[i]);
    rows_ = std::make_unique<mx::array>(r.data(), mx::Shape{static_cast<int>(r.size())}, mx::uint32);
    std::vector<std::int32_t> c(static_cast<size_t>(std::max<intp>(n_cols, 1)), 0);
    for (intp j = 0; j < n_cols; j++) c[static_cast<size_t>(j)] = static_cast<std::int32_t>(cols[j]);
    cols_ = std::make_unique<mx::array>(c.data(), mx::Shape{static_cast<int>(c.size())}, mx::int32);
  }
  std::unique_ptr<HistSession> NewSession(int) override { return std::make_unique<MlxHistSession>(this); }

  std::unique_ptr<DeviceTrainer> NewTrainer(const KernelSpec& spec, intp n, const Targets& targets, const double* w,
                                            const double* params, HostGradient host_gradient,
                                            HostScoreSum host_score) override;

  long long n_total_;
  intp n_rows_ = 0, n_cols_ = 0;
  std::vector<intp> host_rows_;  // the batch rows (empty: all rows)
  std::unique_ptr<mx::array> bins_, rows_, cols_;
  mx::fast::CustomKernelFunction kernel_;
};

void MlxHistSession::Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) {
  MlxHistDevice& d = *d_;
  const intp n = d.n_rows_;
  node_of_ = node_of;
  limbs_.weighted = qw != nullptr;
  std::vector<std::uint8_t> skip(static_cast<size_t>(std::max<intp>(n, 8)), 0);
  std::uint64_t max_g = 0, max_w = 0;
  for (intp i = 0; i < n; i++) {
    max_g = std::max(max_g, static_cast<std::uint64_t>(qg[i] < 0 ? -qg[i] : qg[i]));
    if (qw != nullptr) {
      max_w = std::max(max_w, static_cast<std::uint64_t>(qw[i] < 0 ? -qw[i] : qw[i]));
      if (qw[i] == 0) skip[static_cast<size_t>(i)] = 1;
    }
  }
  limbs_.Plan(n, max_g, max_w);
  const int count = limbs_.count, bits = limbs_.bits;
  const std::uint64_t mask = (1ull << bits) - 1;
  auto cut = [&](const std::int64_t* q, std::uint64_t bias) {
    std::vector<std::uint32_t> out(static_cast<size_t>(std::max<intp>(n, 8)) * static_cast<size_t>(count), 0);
    for (intp i = 0; q != nullptr && i < n; i++) {
      std::uint64_t v = static_cast<std::uint64_t>(q[i]) + bias;
      for (int l = 0; l < count; l++) {
        out[static_cast<size_t>(i) * static_cast<size_t>(count) + static_cast<size_t>(l)] = static_cast<std::uint32_t>(v & mask);
        v >>= bits;
      }
    }
    return std::make_unique<mx::array>(out.data(), mx::Shape{static_cast<int>(out.size())}, mx::uint32);
  };
  limbs_.g = cut(qg, limbs_.bias_g);
  limbs_.w = qw != nullptr ? cut(qw, limbs_.bias_w)
                           : std::make_unique<mx::array>(mx::zeros({8}, mx::uint32));
  limbs_.skip = std::make_unique<mx::array>(skip.data(), mx::Shape{static_cast<int>(skip.size())}, mx::uint8);
}

// Histograms of the limbs, put back together on the host.
void RunHistograms(MlxHistDevice& d, const Limbs& lb, const mx::array& nodes, const std::int32_t* slot_of_node,
                   intp n_nodes, int n_slots, HistInts* out) {
  const intp n = d.n_rows_, n_cols = d.n_cols_;
  if (n == 0 || n_cols == 0 || n_slots == 0) return;
  const int limbs = lb.count, bits = lb.bits;
  const bool weighted = lb.weighted;
  const int width = limbs + 1 + (weighted ? limbs : 0);
  const size_t cells = static_cast<size_t>(n_slots) * static_cast<size_t>(n_cols) * 256;
  if (cells * static_cast<size_t>(width) >= (1ull << 31))
    throw std::runtime_error("device='mlx': the histogram of this level is too large");
  mx::array a_slots(slot_of_node, mx::Shape{static_cast<int>(n_nodes)}, mx::int32);
  const std::int32_t meta[5] = {static_cast<std::int32_t>(d.n_total_), static_cast<std::int32_t>(n_cols), limbs,
                                weighted ? 1 : 0, width};
  mx::array a_meta(meta, mx::Shape{5}, mx::int32);
  std::vector<mx::array> outs = d.kernel_(
      {*d.bins_, *d.rows_, *d.cols_, nodes, a_slots, *lb.skip, *lb.g, *lb.w, a_meta},
      {mx::Shape{static_cast<int>(cells * static_cast<size_t>(width))}}, {mx::uint32},
      std::make_tuple(static_cast<int>(n), static_cast<int>(n_cols), 1), std::make_tuple(64, 1, 1), {}, 0.0f,
      false, mx::Device::gpu);
  mx::eval(outs);
  const std::uint32_t* h = outs[0].data<std::uint32_t>();

  // Put the limbs back together and remove the bias.
  for (size_t cell = 0; cell < cells; cell++) {
    const std::uint32_t* f = h + cell * static_cast<size_t>(width);
    const std::uint64_t count = f[limbs];
    if (count == 0) continue;
    std::uint64_t sg = 0, sw = 0;
    for (int l = limbs - 1; l >= 0; l--) sg = (sg << bits) + f[l];
    out->g[cell] = static_cast<std::int64_t>(sg - count * lb.bias_g);
    out->c[cell] = static_cast<std::int64_t>(count);
    if (weighted) {
      for (int l = limbs - 1; l >= 0; l--) sw = (sw << bits) + f[limbs + 1 + l];
      out->w[cell] = static_cast<std::int64_t>(sw - count * lb.bias_w);
    }
  }
}

void MlxHistSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) {
  const intp n = d_->n_rows_;
  if (n == 0) return;
  mx::array nodes(node_of_, mx::Shape{static_cast<int>(n)}, mx::int32);
  RunHistograms(*d_, limbs_, nodes, slot_of_node, n_nodes, n_slots, out);
}

// =============================================================================
// Trainer
// =============================================================================

// How a kernel builds the row formula it is compiled for. `arg` is the class
// constant of the distribution (T's log(max_df), a fixed df), passed at run time.
#define NGB_ROW(T) \
  template <class M> \
  std::string RowSource(const rows::T<M>&) { return "ngb::rows::" #T "<ngb::DevMath> row;"; }
NGB_ROW(NormalLog) NGB_ROW(NormalCrpsRow) NGB_ROW(NormalFixedVarLog) NGB_ROW(NormalFixedVarCrps)
NGB_ROW(NormalFixedMeanLog) NGB_ROW(NormalFixedMeanCrps) NGB_ROW(LogNormalLog) NGB_ROW(LogNormalCrpsRow)
NGB_ROW(ExponentialLog) NGB_ROW(ExponentialCrps) NGB_ROW(LaplaceLog) NGB_ROW(LaplaceCrps) NGB_ROW(HalfNormalLog)
NGB_ROW(GammaLog) NGB_ROW(PoissonLog) NGB_ROW(WeibullLog)
#undef NGB_ROW
#define NGB_ROW(T, FIELD) \
  template <class M> \
  std::string RowSource(const rows::T<M>&) { return "ngb::rows::" #T "<ngb::DevMath> row(arg);"; } \
  template <class M> \
  double RowArg(const rows::T<M>& r) { return r.FIELD; }
template <class Row>
double RowArg(const Row&) { return 0.0; }
NGB_ROW(TLog, log_max_df_) NGB_ROW(TFixedDfLog, df_) NGB_ROW(TFixedDfFixedVarLog, df_)
#undef NGB_ROW
template <class M>
std::string RowSource(const rows::BetaLog<M>&) { return "ngb::rows::BetaLog<ngb::DevMath> row;"; }
template <class M>
std::string RowSource(const rows::BetaBernoulliLog<M>&) {
  return "ngb::rows::BetaBernoulliLog<ngb::DevMath> row;";
}
template <class M>
std::string RowSource(const rows::LogitNormalLog<M>&) { return "ngb::rows::LogitNormalLog<ngb::DevMath> row;"; }
// These two are not translated to Metal (NewTrainer leaves them to the host).
template <class M>
std::string RowSource(const rows::BetaBinomialLog<M>&) { return ""; }
template <class M>
std::string RowSource(const rows::NegativeBinomialLog<M>&) { return ""; }
// These two have kernels of their own.
template <class M, int N>
std::string RowSource(const rows::CategoricalLog<M, N>&) { return ""; }
template <class M, int P>
std::string RowSource(const rows::MvnLog<M, P>&) { return ""; }

struct RowInfo {
  std::string source;
  double arg = 0.0;
  int k = 0, y_dim = 1;
  // Categorical and MultivariateNormal run in two passes: `aux` computes, per
  // row (and dimension), what the score and gradient kernels then read.
  enum Kind { kRow, kCategorical, kMvn } kind = kRow;
  int size = 1;  // the number of classes or dimensions
  // Beta and BetaBernoulli replace non-finite values by constants, which would
  // hide a parameter beyond float32's range: such steps go to the host.
  bool guarded = false;
};
struct Describe {
  RowInfo* out;
  template <class Row>
  void operator()(const Row& row) const {
    *out = {RowSource(row), RowArg(row), row.n_params()};
  }
};

// Reads batch row i: its data row r, parameters p, targets t, and the formula.
//
// Small arrays in a Metal kernel must only be indexed by loops the compiler can
// unroll. If the bound or the index is known at run time only, the array lives
// in stack memory, and such kernels were seen (macOS 27, Apple M5) to return
// different values from run to run, a SIMD group at a time, when the GPU was
// shared. So every size below is a literal, the loops of the row formulas are
// marked for full unrolling (tools/gen_metal.py), and the solver does not pivot.
// Large formulas still spill registers to that memory, so results are checked
// (MlxTrainer::Checked). tools/mlx_soak.py fits everything under contention.
std::string LoadRow(const RowInfo& info, bool with_projection) {
  const std::string mk = std::to_string(info.k);
  return R"METAL(
    uint i = thread_position_in_grid.x;
    const uint k = )METAL" + std::to_string(info.k) + "u, y_dim = " + std::to_string(info.y_dim) + R"METAL(u;
    uint r = rows[i];
    real arg(fmeta[0], fmeta[1]);
    float largest = 0.0f;
    real p[)METAL" + mk + R"METAL(], yv[)METAL" + std::to_string(info.y_dim) + R"METAL(];
    NGB_UNROLL for (uint q = 0; q < k; q++) {
        uint a = 2u * (r * k + q);
        real v(params[a], params[a + 1u]);
)METAL" + (with_projection ? R"METAL(
        if (meta[2] != 0) {
            uint b = 2u * (i * k + q);
            v = v - real(proj[b], proj[b + 1u]) * real(fmeta[2], fmeta[3]);
        }
)METAL" : "") + R"METAL(
        largest = max(largest, fabs(v.hi));
        p[q] = v;
    }
    bool out_of_range = )METAL" + (info.guarded ? "largest > 80.0f" : "false") + R"METAL(;
    NGB_UNROLL for (uint q = 0; q < y_dim; q++) yv[q] = real(y[2u * (r * y_dim + q)], y[2u * (r * y_dim + q) + 1u]);
    ngb::rows::RowT t;
    t.y = yv[0];
    t.yv = yv;
    t.label = meta[3] != 0 ? (long)label[r] : 0;
    t.event = meta[4] != 0 ? (int)event[r] : 1;
    )METAL" + info.source + "\n";
}

const char* const kScoreTail = R"METAL(
    real sc = out_of_range ? real(NAN) : row.Score(p, t);
    if (meta[5] != 0) sc = sc * real(w[2u * r], w[2u * r + 1u]);
    out[2u * i] = sc.hi;
    out[2u * i + 1u] = sc.lo;
)METAL";

std::string GradTail(const RowInfo& info) {
  const std::string mk = std::to_string(info.k);
  return R"METAL(
    real g[)METAL" + mk + R"METAL(];
    row.DScore(p, t, g);
    if (meta[6] != 0) {
        real m[)METAL" + mk + "*" + mk + R"METAL(];
        row.Metric(p, m);
        if (ngb_solve<)METAL" + mk + R"METAL(>(m, g) != 0) out_of_range = true;
    }
    NGB_UNROLL for (uint q = 0; q < k; q++) {
        if (out_of_range) g[q] = real(NAN);
        out[2u * (i * k + q)] = g[q].hi;
        out[2u * (i * k + q) + 1u] = g[q].lo;
    }
)METAL";
}

// ---- Categorical and MultivariateNormal -------------------------------------
// The formulas of dist/rows.h (CategoricalLog, MvnLog) with their closed-form
// natural gradients, one output value per thread. Nothing is kept in an array
// of the kernel: loops read the parameters from the device's buffers, and what
// several values share goes through a buffer (`aux`).

// P(q): parameter q of batch row i, moved along the projection in a line search.
const char* const kParam = R"METAL(
#define NGB_PAIR(a, at) real((a)[2u * (at)], (a)[2u * (at) + 1u])
#define P(q) (meta[2] != 0 ? NGB_PAIR(params, r * K + (q)) - NGB_PAIR(proj, i * K + (q)) * real(fmeta[2], fmeta[3]) \
                           : NGB_PAIR(params, r * K + (q)))
#define Y(q) NGB_PAIR(y, r * D + (q))
#define AT(r_, c_) (D + (r_) * ((r_) + 1u) / 2u + (c_))
)METAL";

// aux[i] = (max x, sum exp(x - max x)) over the logits x = (0, p_1, ...).
const char* const kCatAux = R"METAL(
    uint i = thread_position_in_grid.x, r = rows[i];
    real top(0.0f), sum(0.0f);
    bool bad = false;
    for (uint q = 0; q < K; q++) {
        real v = P(q);
        if (!isfinite(v.hi)) bad = true;
        if (v > top) top = v;
    }
    sum = dd_exp(-top);
    for (uint q = 0; q < K; q++) sum = sum + dd_exp(P(q) - top);
    if (bad) sum = real(NAN);
    out[4u * i] = top.hi; out[4u * i + 1u] = top.lo;
    out[4u * i + 2u] = sum.hi; out[4u * i + 3u] = sum.lo;
)METAL";
// -log(exp(x_label - max) / sum)
const char* const kCatScore = R"METAL(
    uint i = thread_position_in_grid.x, r = rows[i];
    int l = label[r];
    real x(0.0f);
    if (l > 0) x = P((uint)(l - 1));
    real sc = dd_log(NGB_PAIR(aux, 2u * i + 1u)) - (x - NGB_PAIR(aux, 2u * i));
    if (meta[5] != 0) sc = sc * NGB_PAIR(w, r);
    out[2u * i] = sc.hi;
    out[2u * i + 1u] = sc.lo;
)METAL";
// Natural: [label == 0] / q_0 - [label == j] / q_j. Plain: q_j - [label == j].
const char* const kCatGrad = R"METAL(
    uint t = thread_position_in_grid.x, i = t / K, q = t % K, r = rows[i];
    int l = label[r];
    real top = NGB_PAIR(aux, 2u * i), sum = NGB_PAIR(aux, 2u * i + 1u), g(0.0f);
    if (meta[6] != 0) {
        if (l == 0 || l == (int)q + 1) {
            real x(0.0f);
            if (l != 0) x = P(q);
            real e = dd_exp(x - top);
            g = e.hi > 1e-23f ? sum / e : real(NAN);  // out of float32's range: to the host
            if (l != 0) g = -g;
        }
        if (sum.hi != sum.hi) g = sum;
    } else {
        g = dd_exp(P(q) - top) / sum;
        if (l == (int)q + 1) g = g - real(1.0f);
    }
    out[2u * t] = g.hi;
    out[2u * t + 1u] = g.lo;
)METAL";

// aux[i, j] = (eta_j, L_jj) with eta = L^T (loc - y).
const char* const kMvnAux = R"METAL(
    uint t = thread_position_in_grid.x, i = t / D, j = t % D, r = rows[i];
    real d = dd_exp(P(AT(j, j))) + real(9.99999997e-07f, 2.52514726e-14f);
    real acc = d * (P(j) - Y(j));
    for (uint a = j + 1u; a < D; a++) acc = acc + P(AT(a, j)) * (P(a) - Y(a));
    out[4u * t] = acc.hi; out[4u * t + 1u] = acc.lo;
    out[4u * t + 2u] = d.hi; out[4u * t + 3u] = d.lo;
)METAL";
const char* const kMvnScore = R"METAL(
    uint i = thread_position_in_grid.x, r = rows[i];
    real sc(0.0f);
    for (uint j = 0; j < D; j++) {
        real eta = NGB_PAIR(aux, 2u * (i * D + j)), d = NGB_PAIR(aux, 2u * (i * D + j) + 1u);
        sc = sc + (dd_scale(eta * eta, 0.5f) - dd_log(d) + real(fmeta[4], fmeta[5]));
    }
    if (meta[5] != 0) sc = sc * NGB_PAIR(w, r);
    out[2u * i] = sc.hi;
    out[2u * i + 1u] = sc.lo;
)METAL";
const char* const kMvnGrad = R"METAL(
#define ETA(j) NGB_PAIR(aux, 2u * (i * D + (j)))
#define DIAG(j) NGB_PAIR(aux, 2u * (i * D + (j)) + 1u)
    uint t = thread_position_in_grid.x, i = t / K, q = t % K, r = rows[i];
    bool natural = meta[6] != 0, mean = q < D;
    uint a = q, c = 0u;  // the mean of dimension a, or L[a][c]
    if (!mean) {
        a = 0u;
        c = q - D;
        while (c > a) { c -= a + 1u; a += 1u; }
    }
    real g(0.0f);
    if (mean ? !natural : (natural && a != c)) {
        // sum_{j = c..a} L[a][j] eta_j
        g = DIAG(a) * ETA(a);
        for (uint j = c; j < a; j++) g = g + P(AT(a, j)) * ETA(j);
    }
    if (mean) {
        if (natural) g = P(a) - Y(a);
    } else {
        real e = ETA(c);
        if (natural) {
            if (a == c) g = dd_scale(e * e - real(1.0f), 0.5f);
            else g = e * g - P(AT(a, c)) * dd_scale(e * e + real(1.0f), 0.5f);
        } else {
            g = e * (P(a) - Y(a));
            if (a == c) g = g * DIAG(a) - real(1.0f);
        }
    }
    out[2u * t] = g.hi;
    out[2u * t + 1u] = g.lo;
)METAL";

// Solves the K x K metric against the gradient. A Fisher information matrix is
// symmetric positive definite, for which elimination in the given order is
// stable; anything else (a pivot that is not clearly positive) goes to the host.
const char* const kSolve = R"METAL(
template <int N>
inline int ngb_solve(thread real* a, thread real* b) {
  bool bad = false;
  NGB_UNROLL for (int j = 0; j < N; j++) {
    // singular, or so small that the low half of the pair has underflowed
    if (!(a[j * N + j].hi > 1e-23f) || !isfinite(a[j * N + j].hi)) bad = true;
    NGB_UNROLL for (int i = j + 1; i < N; i++) {
      real f = a[i * N + j] / a[j * N + j];
      NGB_UNROLL for (int c = j + 1; c < N; c++) a[i * N + c] = a[i * N + c] - f * a[j * N + c];
      b[i] = b[i] - f * b[j];
    }
  }
  NGB_UNROLL for (int j = N - 1; j >= 0; j--) {
    b[j] = b[j] / a[j * N + j];
    NGB_UNROLL for (int i = 0; i < j; i++) b[i] = b[i] - b[j] * a[i * N + j];
  }
  return bad ? 1 : 0;
}
)METAL";

// out[t] = sum of a over chunk t of 64 rows, in row order.
const char* const kChunkSum = R"METAL(
    uint t = thread_position_in_grid.x, n = (uint)meta[0];
    real s(0.0f);
    for (uint i = t * 64u; i < min(n, (t + 1u) * 64u); i++) s += real(a[2u * i], a[2u * i + 1u]);
    out[2u * t] = s.hi;
    out[2u * t + 1u] = s.lo;
)METAL";

const char* const kRowNorm = R"METAL(
    uint i = thread_position_in_grid.x, k = (uint)meta[0];
    real s(0.0f);
    for (uint q = 0; q < k; q++) {
        real v(a[2u * (i * k + q)], a[2u * (i * k + q) + 1u]);
        s += v * v;
    }
    s = dd_sqrt(s);
    out[2u * i] = s.hi;
    out[2u * i + 1u] = s.lo;
)METAL";

// Per chunk and gradient column: the largest |w g|, |w|, |w g^2|, and whether
// a value is not finite.
const char* const kMaxAbs = R"METAL(
    uint t = thread_position_in_grid.x, n = (uint)meta[0], k = (uint)meta[1];
    for (uint q = 0; q < k; q++) {
        real m0(0.0f), m1(0.0f), m2(0.0f);
        float bad = 0.0f;
        for (uint i = t * 64u; i < min(n, (t + 1u) * 64u); i++) {
            real g(grads[2u * (i * k + q)], grads[2u * (i * k + q) + 1u]);
            real wi(1.0f);
            if (meta[2] != 0) wi = real(w[2u * rows[i]], w[2u * rows[i] + 1u]);
            real a = dd_fabs(wi * g), c = dd_fabs(wi), s = dd_fabs(wi * g * g);
            if (!isfinite(a.hi) || !isfinite(s.hi)) bad = 1.0f;
            if (a > m0) m0 = a;
            if (c > m1) m1 = c;
            if (s > m2) m2 = s;
        }
        uint o = 7u * (t * k + q);
        out[o] = m0.hi; out[o + 1u] = m0.lo; out[o + 2u] = m1.hi; out[o + 3u] = m1.lo;
        out[o + 4u] = m2.hi; out[o + 5u] = m2.lo; out[o + 6u] = bad;
    }
)METAL";

// Fixed-point targets, cut into limbs for the histogram kernel.
const char* const kQuantise = R"METAL(
    uint i = thread_position_in_grid.x;
    uint k = (uint)meta[0], col = (uint)meta[1];
    int limbs = meta[3], bits = meta[4];
    real g(grads[2u * (i * k + col)], grads[2u * (i * k + col) + 1u]);
    real wi(1.0f);
    if (meta[2] != 0) wi = real(w[2u * rows[i]], w[2u * rows[i] + 1u]);
    real wg = wi * g;
    long q = dd_fixed(wg, meta[5]);
    long qw = wi.hi == 0.0f ? 0 : dd_fixed(wi, meta[6]);
    qg[i] = q;
    qweight[i] = qw;
    q2[i] = dd_fixed(wg * g, meta[7]);
    skip[i] = wi.hi == 0.0f ? 1 : 0;
    ulong mask = (1ul << (uint)bits) - 1ul;
    ulong u = (ulong)(q + (1l << (uint)meta[8]));
    for (int l = 0; l < limbs; l++) { glimbs[i * limbs + l] = (uint)(u & mask); u >>= (uint)bits; }
    if (meta[2] != 0) {
        ulong v = (ulong)(qw + (1l << (uint)meta[9]));
        for (int l = 0; l < limbs; l++) { wlimbs[i * limbs + l] = (uint)(v & mask); v >>= (uint)bits; }
    }
)METAL";

const char* const kTotals = R"METAL(
    uint t = thread_position_in_grid.x, n = (uint)meta[0];
    long a = 0, b = 0, c = 0, d = 0;
    for (uint i = t * 1024u; i < min(n, (t + 1u) * 1024u); i++) {
        if (skip[i] != 0) continue;
        a += qg[i]; b += qweight[i]; c += 1; d += q2[i];
    }
    out[4u * t] = a; out[4u * t + 1u] = b; out[4u * t + 2u] = c; out[4u * t + 3u] = d;
)METAL";

// Rows of split nodes move to their children.
const char* const kSplit = R"METAL(
    uint i = thread_position_in_grid.x;
    int m = meta[1], nd = node_of[i];
    int lc = nd < m ? splits[nd] : -1;
    if (lc >= 0) {
        uint bin = (uint)bins[(uint)cols[splits[m + nd]] * (uint)meta[0] + rows[i]];
        bool left = bin == 255u ? splits[3 * m + nd] != 0 : (int)bin <= splits[2 * m + nd];
        nd = lc + (left ? 0 : 1);
    }
    out[i] = nd;
)METAL";

// Per chunk: the sum of quantised w g^2 of every new node.
const char* const kChildSums = R"METAL(
    uint t = thread_position_in_grid.x, n = (uint)meta[0];
    int first = meta[1], nc = meta[2];
    for (int c = 0; c < nc; c++) out[t * nc + c] = 0;
    for (uint i = t * 1024u; i < min(n, (t + 1u) * 1024u); i++) {
        int c = node_of[i] - first;
        if (c >= 0 && skip[i] == 0) out[t * nc + c] += q2[i];
    }
)METAL";

// Per chunk of 64 values: their sum, and whether two runs differ in any bit.
const char* const kCompare = R"METAL(
    uint t = thread_position_in_grid.x, n = (uint)meta[0];
    real s(0.0f);
    uint differ = 0u;
    for (uint i = t * 64u; i < min(n, (t + 1u) * 64u); i++) {
        s += real(a[2u * i], a[2u * i + 1u]);
        differ |= (as_type<uint>(a[2u * i]) ^ as_type<uint>(b[2u * i])) |
                  (as_type<uint>(a[2u * i + 1u]) ^ as_type<uint>(b[2u * i + 1u]));
    }
    out[3u * t] = s.hi;
    out[3u * t + 1u] = s.lo;
    out[3u * t + 2u] = differ != 0u ? 1.0f : 0.0f;
)METAL";

// The value of the node of every batch row.
const char* const kLeafValue = R"METAL(
    uint i = thread_position_in_grid.x;
    int nd = node_of[i];
    out[2u * i] = values[2 * nd];
    out[2u * i + 1u] = values[2 * nd + 1];
)METAL";

const char* const kStep = R"METAL(
    uint i = thread_position_in_grid.x;
    real v = real(params[2u * i], params[2u * i + 1u]) -
             real(fmeta[0], fmeta[1]) * real(proj[2u * i], proj[2u * i + 1u]);
    out[2u * i] = v.hi;
    out[2u * i + 1u] = v.lo;
)METAL";

// The update of a minibatch iteration: every data row goes through every tree.
const char* const kTreeStep = R"METAL(
    uint r = thread_position_in_grid.x, k = (uint)meta[1];
    for (uint q = 0; q < k; q++) {
        int base = offsets[q], m = offsets[q + 1u] - base, nd = 0;
        device const int* tr = trees + 4 * base;
        while (tr[nd] >= 0) {
            uint bin = (uint)bins[(uint)cols[tr[m + nd]] * (uint)meta[0] + r];
            bool left = bin == 255u ? tr[3 * m + nd] != 0 : (int)bin <= tr[2 * m + nd];
            nd = tr[nd] + (left ? 0 : 1);
        }
        uint a = 2u * (r * k + q);
        real v = real(params[a], params[a + 1u]) -
                 real(fmeta[0], fmeta[1]) * real(values[2 * (base + nd)], values[2 * (base + nd) + 1]);
        out[a] = v.hi;
        out[a + 1u] = v.lo;
    }
)METAL";

mx::array IntArray(const std::vector<std::int32_t>& v) {
  return mx::array(v.data(), mx::Shape{static_cast<int>(v.size())}, mx::int32);
}
void Split(double v, float* out) {
  out[0] = static_cast<float>(v);
  const double rest = v - static_cast<double>(out[0]);
  out[1] = std::isfinite(out[0]) ? static_cast<float>(rest) : 0.0f;
}
double Join(const float* p) { return static_cast<double>(p[0]) + static_cast<double>(p[1]); }
mx::array PairArray(const double* v, size_t n) {
  std::vector<float> f(2 * std::max<size_t>(n, 4), 0.0f);
  ParallelFor(static_cast<intp>(n), 64, 65536, [&](intp b, intp e) {
    for (intp i = b; i < e; i++) Split(v[i], f.data() + 2 * i);
  });
  return mx::array(f.data(), mx::Shape{static_cast<int>(f.size())}, mx::float32);
}

// The sum of doubles the way the host adds them (pairwise, in blocks).
double SumPairs(const float* p, size_t n) {
  if (n <= 64) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += Join(p + 2 * i);
    return s;
  }
  return SumPairs(p, n / 2) + SumPairs(p + 2 * (n / 2), n - n / 2);
}

class MlxTrainer;

class MlxTrainerSession final : public HistSession {
 public:
  MlxTrainerSession(MlxTrainer* t, intp col) : t_(t), col_(col) {}
  void Begin(const std::int64_t*, const std::int64_t*, const std::int32_t*) override {
    throw std::runtime_error("a device-target session is not given host targets");
  }
  bool device_targets() const override { return true; }
  bool device_weighted() const override;
  void MaxAbs(double* max_wg, double* max_w, double* max_2) override;
  Totals Quantise(int eg, int ew, int e2) override;
  void BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) override;
  void ApplySplits(const HistSplit* splits, intp n_splits) override;
  void ApplySplitsSumSquares(const HistSplit* splits, intp n_splits, std::int32_t first_child, intp n_children,
                             std::int64_t* out) override;

 private:
  MlxTrainer* t_;
  intp col_;
  double max_wg_ = 0.0, max_w_ = 0.0;
};

class MlxTrainer final : public DeviceTrainer {
 public:
  MlxTrainer(MlxHistDevice* d, const RowInfo& info, intp n, const Targets& t, const double* w, const double* params,
             HostGradient host_gradient, HostScoreSum host_score)
      : d_(d), info_(info), k_(info.k), n_(n), y_dim_(static_cast<int>(t.y_dim)), weighted_(w != nullptr),
        has_label_(t.label != nullptr), has_event_(t.event != nullptr), host_gradient_(std::move(host_gradient)),
        host_score_(std::move(host_score)), none_(mx::zeros({8}, mx::float32)) {
    const size_t rows = static_cast<size_t>(n);
    const std::vector<double> zero(rows, 0.0);
    y_ = t.y != nullptr ? PairArray(t.y, rows * static_cast<size_t>(y_dim_)) : PairArray(zero.data(), rows);
    if (t.y == nullptr) y_dim_ = 1;
    w_ = weighted_ ? PairArray(w, rows) : none_;
    std::vector<std::int32_t> label(std::max<size_t>(rows, 8), 0);
    if (has_label_)
      for (size_t i = 0; i < rows; i++) label[i] = static_cast<std::int32_t>(t.label[i]);
    label_ = IntArray(label);
    std::vector<std::int32_t> event(std::max<size_t>(rows, 8), 1);
    if (has_event_)
      for (size_t i = 0; i < rows; i++) event[i] = t.event[i] != 0 ? 1 : 0;
    event_ = IntArray(event);
    params_ = PairArray(params, rows * static_cast<size_t>(k_));
    leaf_.assign(static_cast<size_t>(k_), none_);
    trees_.resize(static_cast<size_t>(k_));
    std::string id;
    for (char c : info.source + "_" + std::to_string(info.y_dim))
      if (std::isalnum(static_cast<unsigned char>(c))) id += c;
    if (info.kind == RowInfo::kRow) {
      const std::string header = std::string(kMetalRows) + kSolve;
      score_ = mx::fast::metal_kernel(
          "ngb_score_" + id, {"rows", "params", "proj", "y", "label", "event", "w", "meta", "fmeta"}, {"out"},
          LoadRow(info, true) + kScoreTail, header);
      grad_ = mx::fast::metal_kernel("ngb_grad_" + id, {"rows", "params", "y", "label", "event", "meta", "fmeta"},
                                     {"out"}, LoadRow(info, false) + GradTail(info), header);
    } else {
      const bool cat = info.kind == RowInfo::kCategorical;
      const std::string size = std::to_string(info.size);
      const std::string header = std::string(kMetalRows) + "\n#define K " + std::to_string(info.k) + "u\n#define D " +
                                 size + "u\n" + kParam;
      const std::string tag = (cat ? "cat" : "mvn") + size;
      // The generated kernel only declares the inputs its source names, and the
      // macros hide them: name them all.
      const std::string use =
          "(void)rows; (void)params; (void)proj; (void)y; (void)label; (void)w; (void)aux; (void)meta; (void)fmeta;\n";
      auto two_pass = [&](const char* what, const char* source) {
        return mx::fast::metal_kernel(std::string("ngb_") + what + "_" + tag,
                                      {"rows", "params", "proj", "y", "label", "w", "aux", "meta", "fmeta"}, {"out"},
                                      use + source, header);
      };
      aux_ = two_pass("aux", cat ? kCatAux : kMvnAux);
      score_ = two_pass("score", cat ? kCatScore : kMvnScore);
      grad_ = two_pass("grad", cat ? kCatGrad : kMvnGrad);
    }
    const std::string common = std::string(kMetalRows);  // the same for every distribution
    auto make = [&](const char* name, std::vector<std::string> in, std::vector<std::string> out, const char* src) {
      return mx::fast::metal_kernel(name, in, out, src, common);
    };
    sum_ = make("ngb_chunksum", {"a", "meta"}, {"out"}, kChunkSum);
    compare_ = make("ngb_compare", {"a", "b", "meta"}, {"out"}, kCompare);
    norm_ = make("ngb_rownorm", {"a", "meta"}, {"out"}, kRowNorm);
    max_ = make("ngb_maxabs", {"grads", "w", "rows", "meta"}, {"out"}, kMaxAbs);
    quant_ = make("ngb_quantise", {"grads", "w", "rows", "meta"},
                  {"qg", "qweight", "q2", "skip", "glimbs", "wlimbs"}, kQuantise);
    totals_ = make("ngb_totals", {"qg", "qweight", "q2", "skip", "meta"}, {"out"}, kTotals);
    split_ = make("ngb_split", {"bins", "rows", "cols", "node_of", "splits", "meta"}, {"out"}, kSplit);
    child_ = make("ngb_child", {"node_of", "q2", "skip", "meta"}, {"out"}, kChildSums);
    value_ = make("ngb_leafvalue", {"node_of", "values"}, {"out"}, kLeafValue);
    step_ = make("ngb_step", {"params", "proj", "fmeta"}, {"out"}, kStep);
    tree_step_ = make("ngb_treestep", {"bins", "cols", "params", "trees", "offsets", "values", "meta", "fmeta"},
                      {"out"}, kTreeStep);
  }

  intp n_params() const override { return k_; }
  intp host_gradient_steps() const override { return host_steps_; }
  intp gpu_repeats() const override { return repeats_; }
  intp nb() const { return d_->n_rows_; }

  static mx::array Run(mx::fast::CustomKernelFunction& f, const std::vector<mx::array>& in, size_t threads,
                       size_t out_size, mx::Dtype type = mx::float32) {
    return f(in, {mx::Shape{static_cast<int>(out_size)}}, {type}, std::make_tuple(static_cast<int>(threads), 1, 1),
             std::make_tuple(static_cast<int>(std::min<size_t>(threads, 256)), 1, 1), {}, std::nullopt, false,
             mx::Device::gpu)[0];
  }
  size_t Chunks(size_t size) const { return (static_cast<size_t>(nb()) + size - 1) / size; }

  double ScoreSum(double scale) override {
    const size_t n = static_cast<size_t>(nb());
    if (n == 0) return 0.0;
    const bool move = scale != 0.0;
    if (move) BuildProjection();
    float f[8] = {};
    Split(info_.arg, f);
    Split(scale, f + 2);
    Split(kLogSqrt2Pi, f + 4);
    const mx::array meta = IntArray(
        {static_cast<int>(k_), y_dim_, move ? 1 : 0, has_label_, has_event_, weighted_, 0, 0});
    const mx::array fm(f, mx::Shape{8}, mx::float32), moved = move ? proj_ : none_;
    auto score = [&] {
      if (info_.kind == RowInfo::kRow)
        return Run(score_, {*d_->rows_, params_, moved, y_, label_, event_, w_, meta, fm}, n, 2 * n);
      return Run(score_, {*d_->rows_, params_, moved, y_, label_, w_, Aux(moved, meta, fm), meta, fm}, n, 2 * n);
    };
    const double s = Checked([&] { return std::make_pair(score(), score()); });
    if (std::isfinite(s)) return s;
    // Outside the range of float32 (or truly not finite): the host decides.
    std::vector<double> p = BatchParams();
    if (move) {
      const float* pr = proj_.data<float>();
      for (size_t i = 0; i < p.size(); i++) p[i] = p[i] - Join(pr + 2 * i) * scale;
    }
    return host_score_(HostRows(), nb(), p.data());
  }

  bool Gradients(bool natural) override {
    const size_t n = static_cast<size_t>(nb()), k = static_cast<size_t>(k_);
    grad_exp_.assign(k, 0);
    if (n == 0) return true;
    float f[8] = {};
    Split(info_.arg, f);
    const mx::array meta =
        IntArray({static_cast<int>(k_), y_dim_, 0, has_label_, has_event_, weighted_, natural, 0});
    const mx::array fm(f, mx::Shape{8}, mx::float32);
    auto gradient = [&] {
      if (info_.kind == RowInfo::kRow)
        return Run(grad_, {*d_->rows_, params_, y_, label_, event_, meta, fm}, n, 2 * n * k);
      return Run(grad_, {*d_->rows_, params_, none_, y_, label_, w_, Aux(none_, meta, fm), meta, fm}, n * k,
                 2 * n * k);
    };
    const double sum = Checked([&] {
      grads_ = gradient();
      return std::make_pair(grads_, gradient());
    });
    if (std::isfinite(sum) && Maxima()) return true;
    // Runs that do not agree, a singular metric, or values outside the range of float32.
    std::vector<double> p = BatchParams(), g(n * k);
    host_gradient_(HostRows(), nb(), p.data(), natural, g.data());
    host_steps_++;
    for (double v : g)
      if (!std::isfinite(v)) return false;
    // Kept as g / 2^grad_exp_ (per column), so that neither g nor g^2 overflows a float32.
    for (size_t j = 0; j < k; j++) {
      double top = 0.0;
      for (size_t i = 0; i < n; i++) top = std::max(top, std::fabs(g[i * k + j]));
      if (top <= 1e15) continue;
      grad_exp_[j] = std::ilogb(top);
      for (size_t i = 0; i < n; i++) g[i * k + j] = std::ldexp(g[i * k + j], -grad_exp_[j]);
    }
    grads_ = PairArray(g.data(), g.size());
    if (!Maxima()) throw std::runtime_error("device='mlx': the weights are too large for 32-bit floats");
    return true;
  }

  std::unique_ptr<HistSession> TreeSession(intp j) override { return std::make_unique<MlxTrainerSession>(this, j); }

  void SetProjection(intp j, const Tree& tree) override {
    const size_t m = static_cast<size_t>(tree.node_count());
    HostTree& ht = trees_[static_cast<size_t>(j)];
    ht.nodes.assign(4 * m, 0);
    ht.values = tree.value;
    for (double v : tree.value)
      if (!(std::fabs(v) < 1e37))
        throw std::runtime_error("device='mlx': a leaf value is outside the range of 32-bit floats; use device='cpu'");
    for (size_t i = 0; i < m; i++) {
      const TreeNode& nd = tree.nodes[i];
      const bool leaf = nd.left_child == kTreeLeaf;
      ht.nodes[i] = leaf ? -1 : static_cast<std::int32_t>(nd.left_child);
      ht.nodes[m + i] = leaf ? 0 : static_cast<std::int32_t>(nd.feature);
      ht.nodes[2 * m + i] = tree.hist_bin[i];
      ht.nodes[3 * m + i] = nd.missing_go_to_left != 0 ? 1 : 0;
    }
    have_projection_ = false;
    const size_t n = static_cast<size_t>(nb());
    if (n == 0) return;
    leaf_[static_cast<size_t>(j)] = Run(value_, {node_of_, PairArray(tree.value.data(), m)}, n, 2 * n);
  }

  double RowNormSum(int which) override {
    const size_t n = static_cast<size_t>(nb());
    if (n == 0) return 0.0;
    if (which == 1) BuildProjection();
    const bool scaled = which == 0 && std::any_of(grad_exp_.begin(), grad_exp_.end(), [](int e) { return e != 0; });
    mx::array out = Run(norm_, {which == 0 ? grads_ : proj_, IntArray({static_cast<int>(k_)})}, n, 2 * n);
    const double s = ChunkSum(out);
    if (std::isfinite(s) && !scaled) return s;
    // squares overflow float32 long before the values do
    mx::array a = which == 0 ? grads_ : proj_;
    const float* p = a.data<float>();
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
      double q = 0.0;
      for (intp j = 0; j < k_; j++) {
        double v = Join(p + 2 * (i * static_cast<size_t>(k_) + static_cast<size_t>(j)));
        if (scaled) v = std::ldexp(v, grad_exp_[static_cast<size_t>(j)]);
        q += v * v;
      }
      total += std::sqrt(q);
    }
    return total;
  }

  void Step(double step) override {
    float f[8] = {};
    Split(step, f);
    mx::array fm(f, mx::Shape{8}, mx::float32);
    const size_t n = static_cast<size_t>(n_), k = static_cast<size_t>(k_);
    if (d_->host_rows_.empty()) {
      BuildProjection();
      params_ = Run(step_, {params_, proj_, fm}, n * k, params_.size());
    } else {
      std::vector<std::int32_t> nodes, offsets(std::max<size_t>(k + 1, 8), 0);
      std::vector<double> values;
      for (size_t j = 0; j < k; j++) {
        nodes.insert(nodes.end(), trees_[j].nodes.begin(), trees_[j].nodes.end());
        values.insert(values.end(), trees_[j].values.begin(), trees_[j].values.end());
        offsets[j + 1] = static_cast<std::int32_t>(values.size());
      }
      nodes.resize(std::max<size_t>(nodes.size(), 8), 0);  // small arrays would live in another address space
      params_ = Run(tree_step_, {*d_->bins_, *d_->cols_, params_, IntArray(nodes), IntArray(offsets),
                                 PairArray(values.data(), values.size()),
                                 IntArray({static_cast<int>(d_->n_total_), static_cast<int>(k_)}), fm},
                    n, params_.size());
    }
    mx::eval({params_});
  }

  // ---- shared with the sessions ----
  // proj_ = the leaf values of the k trees side by side, one row per batch row.
  void BuildProjection() {
    if (have_projection_) return;
    const int n = static_cast<int>(nb());
    std::vector<mx::array> cols;
    for (const mx::array& a : leaf_) cols.push_back(mx::reshape(a, {n, 1, 2}));
    proj_ = mx::contiguous(mx::reshape(mx::concatenate(cols, 1, mx::Device::gpu), {-1}));
    mx::eval({proj_});
    have_projection_ = true;
  }
  // The first pass of Categorical (4 floats per row) and MultivariateNormal
  // (4 floats per row and dimension).
  mx::array Aux(const mx::array& moved, const mx::array& meta, const mx::array& fm) {
    const size_t threads = static_cast<size_t>(nb()) * (info_.kind == RowInfo::kMvn ? static_cast<size_t>(info_.size) : 1);
    return Run(aux_, {*d_->rows_, params_, moved, y_, label_, w_, none_, meta, fm}, threads,
               std::max<size_t>(4 * threads, 8));
  }
  // Evaluates a row formula twice and returns the sum of the values once both
  // runs agree in every bit, or NaN (which sends the step to the host) if they
  // do not after a few attempts. The kernels of larger formulas spill to stack
  // memory, which was seen to be corrupted now and then on a shared GPU (see
  // LoadRow); the damage is random, so two equal runs are right.
  template <class F>
  double Checked(F&& run) {
    for (int attempt = 0; attempt < 4 && repeats_ < 20; attempt++) {
      std::pair<mx::array, mx::array> two = run();
      const size_t size = two.first.size(), c = (size + 127) / 128;
      mx::array out = Run(compare_, {two.first, two.second, IntArray({static_cast<int>(size / 2)})}, c, 3 * c);
      mx::eval({out, two.first});
      const float* p = out.data<float>();
      std::vector<float> sums(2 * c);
      bool same = true;
      for (size_t i = 0; i < c; i++) {
        same = same && p[3 * i + 2] == 0.0f;
        sums[2 * i] = p[3 * i];
        sums[2 * i + 1] = p[3 * i + 1];
      }
      if (same) return SumPairs(sums.data(), c);
      repeats_++;
    }
    return std::numeric_limits<double>::quiet_NaN();
  }
  double ChunkSum(const mx::array& a) {
    const size_t c = Chunks(64);
    mx::array out = Run(sum_, {a, IntArray({static_cast<int>(nb())})}, c, 2 * c);
    mx::eval({out});
    return SumPairs(out.data<float>(), c);
  }
  // maxima_[3 j ...] = largest |w g_j|, |w|, |w g_j^2|; false if a gradient is not finite.
  bool Maxima() {
    const size_t c = Chunks(64), k = static_cast<size_t>(k_);
    mx::array out = Run(max_, {grads_, w_, *d_->rows_,
                               IntArray({static_cast<int>(nb()), static_cast<int>(k_), weighted_})},
                        c, 7 * c * k);
    mx::eval({out, grads_});
    const float* p = out.data<float>();
    maxima_.assign(3 * k, 0.0);
    for (size_t t = 0; t < c; t++)
      for (size_t j = 0; j < k; j++) {
        const float* q = p + 7 * (t * k + j);
        if (q[6] != 0.0f) return false;
        for (size_t m = 0; m < 3; m++) maxima_[3 * j + m] = std::max(maxima_[3 * j + m], Join(q + 2 * m));
      }
    for (size_t j = 0; j < k; j++) {
      maxima_[3 * j] = std::ldexp(maxima_[3 * j], grad_exp_[j]);
      maxima_[3 * j + 2] = std::ldexp(maxima_[3 * j + 2], 2 * grad_exp_[j]);
    }
    return true;
  }
  const intp* HostRows() const { return d_->host_rows_.empty() ? nullptr : d_->host_rows_.data(); }
  std::vector<double> BatchParams() {
    mx::eval({params_});
    const float* p = params_.data<float>();
    const intp* rows = HostRows();
    const size_t n = static_cast<size_t>(nb()), k = static_cast<size_t>(k_);
    std::vector<double> out(n * k);
    for (size_t i = 0; i < n; i++) {
      const size_t r = rows != nullptr ? static_cast<size_t>(rows[i]) : i;
      for (size_t j = 0; j < k; j++) out[i * k + j] = Join(p + 2 * (r * k + j));
    }
    return out;
  }

  struct HostTree {
    std::vector<std::int32_t> nodes;  // left child, column, bin, missing-goes-left
    std::vector<double> values;
  };

  MlxHistDevice* d_;
  RowInfo info_;
  intp k_, n_;
  int y_dim_;
  bool weighted_, has_label_, has_event_;
  HostGradient host_gradient_;
  HostScoreSum host_score_;
  static constexpr double kLogSqrt2Pi = 0.9189385332046727;
  intp host_steps_ = 0, repeats_ = 0;
  std::vector<int> grad_exp_;  // grads_ holds the gradients divided by 2^grad_exp_, per column
  bool have_projection_ = false;
  mx::array none_;
  mx::array y_ = none_, w_ = none_, label_ = none_, event_ = none_, params_ = none_, grads_ = none_, proj_ = none_;
  mx::array node_of_ = none_, qg_ = none_, qweight_ = none_, q2_ = none_;
  std::vector<mx::array> leaf_;
  std::vector<HostTree> trees_;
  std::vector<double> maxima_;
  Limbs limbs_;
  mx::fast::CustomKernelFunction score_, grad_, aux_, compare_, sum_, norm_, max_, quant_, totals_, split_, child_, value_, step_,
      tree_step_;
};

bool MlxTrainerSession::device_weighted() const { return t_->weighted_; }

void MlxTrainerSession::MaxAbs(double* max_wg, double* max_w, double* max_2) {
  const bool any = t_->nb() > 0;
  *max_wg = max_wg_ = any ? t_->maxima_[3 * static_cast<size_t>(col_)] : 0.0;
  *max_w = max_w_ = any ? t_->maxima_[3 * static_cast<size_t>(col_) + 1] : 0.0;
  *max_2 = any ? t_->maxima_[3 * static_cast<size_t>(col_) + 2] : 0.0;
}

HistSession::Totals MlxTrainerSession::Quantise(int eg, int ew, int e2) {
  MlxTrainer& t = *t_;
  Totals totals;
  const intp n = t.nb();
  if (n == 0) return totals;
  auto top = [](double max, int e) {
    return static_cast<std::uint64_t>(std::llround(std::ldexp(max, e))) + 1;
  };
  Limbs& lb = t.limbs_;
  lb.weighted = t.weighted_;
  const int shift_g = lb.Plan(n, top(max_wg_, eg), t.weighted_ ? top(max_w_, ew) : 0);
  const int shift_w = BitLength(lb.bias_w) - 1;
  const int in = static_cast<int>(n), total = in * lb.count;
  std::vector<mx::array> out = t.quant_(
      {t.grads_, t.w_, *t.d_->rows_,
       IntArray({static_cast<int>(t.k_), static_cast<int>(col_), t.weighted_, lb.count, lb.bits, eg + t.grad_exp_[static_cast<size_t>(col_)],
                 ew, e2 + 2 * t.grad_exp_[static_cast<size_t>(col_)], shift_g,
                 shift_w})},
      {mx::Shape{in}, mx::Shape{in}, mx::Shape{in}, mx::Shape{in}, mx::Shape{total},
       mx::Shape{t.weighted_ ? total : 8}},
      {mx::int64, mx::int64, mx::int64, mx::uint8, mx::uint32, mx::uint32}, std::make_tuple(in, 1, 1),
      std::make_tuple(std::min(in, 256), 1, 1), {}, std::nullopt, false, mx::Device::gpu);
  t.qg_ = out[0];
  t.qweight_ = out[1];
  t.q2_ = out[2];
  lb.skip = std::make_unique<mx::array>(out[3]);
  lb.g = std::make_unique<mx::array>(out[4]);
  lb.w = std::make_unique<mx::array>(out[5]);
  t.node_of_ = mx::zeros({in}, mx::int32, mx::Device::gpu);
  const size_t c = t.Chunks(1024);
  mx::array sums = MlxTrainer::Run(t.totals_, {t.qg_, t.qweight_, t.q2_, out[3], IntArray({in})}, c, 4 * c, mx::int64);
  mx::eval({sums, t.node_of_});
  const std::int64_t* s = sums.data<std::int64_t>();
  for (size_t i = 0; i < c; i++) {
    totals.qg += s[4 * i];
    if (t.weighted_) totals.qw += s[4 * i + 1];
    totals.cnt += s[4 * i + 2];
    totals.q2 += s[4 * i + 3];
  }
  return totals;
}

void MlxTrainerSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) {
  RunHistograms(*t_->d_, t_->limbs_, t_->node_of_, slot_of_node, n_nodes, n_slots, out);
}

void MlxTrainerSession::ApplySplits(const HistSplit* splits, intp n_splits) {
  MlxTrainer& t = *t_;
  if (n_splits == 0 || t.nb() == 0) return;
  std::int32_t m = 0;
  for (intp s = 0; s < n_splits; s++) m = std::max(m, splits[s].node + 1);
  std::vector<std::int32_t> a(std::max<size_t>(4 * static_cast<size_t>(m), 8), 0);
  std::fill(a.begin(), a.begin() + m, -1);
  for (intp s = 0; s < n_splits; s++) {
    a[static_cast<size_t>(splits[s].node)] = splits[s].left_child;
    a[static_cast<size_t>(m + splits[s].node)] = splits[s].col;
    a[static_cast<size_t>(2 * m + splits[s].node)] = splits[s].bin;
    a[static_cast<size_t>(3 * m + splits[s].node)] = splits[s].missing_left;
  }
  const size_t n = static_cast<size_t>(t.nb());
  t.node_of_ = MlxTrainer::Run(t.split_, {*t.d_->bins_, *t.d_->rows_, *t.d_->cols_, t.node_of_, IntArray(a),
                                          IntArray({static_cast<int>(t.d_->n_total_), m})},
                               n, n, mx::int32);
}

void MlxTrainerSession::ApplySplitsSumSquares(const HistSplit* splits, intp n_splits, std::int32_t first_child,
                                              intp n_children, std::int64_t* out) {
  MlxTrainer& t = *t_;
  for (intp c = 0; c < n_children; c++) out[c] = 0;
  if (t.nb() == 0) return;
  ApplySplits(splits, n_splits);
  const size_t c = t.Chunks(1024), nc = static_cast<size_t>(n_children);
  mx::array sums = MlxTrainer::Run(t.child_, {t.node_of_, t.q2_, *t.limbs_.skip,
                                              IntArray({static_cast<int>(t.nb()), first_child, static_cast<int>(nc)})},
                                   c, c * nc, mx::int64);
  mx::eval({sums, t.node_of_});
  const std::int64_t* s = sums.data<std::int64_t>();
  for (size_t i = 0; i < c; i++)
    for (size_t j = 0; j < nc; j++) out[j] += s[i * nc + j];
}

std::unique_ptr<DeviceTrainer> MlxHistDevice::NewTrainer(const KernelSpec& spec, intp n, const Targets& targets,
                                                         const double* w, const double* params,
                                                         HostGradient host_gradient, HostScoreSum host_score) {
  if (n <= 0 || n != n_total_ || targets.y_dim != (spec.dist == "MVN" ? spec.size : 1)) return nullptr;
  // metrics that are sums over thousands of counts stay on the host (tools/gen_metal.py)
  if (spec.dist == "BetaBinomial" || spec.dist == "BetaBinomialEstN" || spec.dist == "NegativeBinomial") return nullptr;
  RowInfo info;
  if (!rows::VisitRow<DevMath>(spec, Describe{&info})) return nullptr;
  if (spec.dist == "Categorical") info.kind = RowInfo::kCategorical;
  if (spec.dist == "MVN") info.kind = RowInfo::kMvn;
  info.y_dim = static_cast<int>(targets.y_dim);
  info.size = std::max<int>(1, static_cast<int>(spec.size));
  info.guarded = spec.dist == "Beta" || spec.dist == "BetaBernoulli" || spec.dist == "LogitNormal";
  // the largest array (two floats per row and parameter) has to be indexable
  if (static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(info.k) * 2 >= (1ull << 31)) return nullptr;
  if (targets.y != nullptr)
    for (intp i = 0; i < n * targets.y_dim; i++)
      if (!(std::fabs(targets.y[i]) < 1e30)) return nullptr;
  return std::make_unique<MlxTrainer>(this, info, n, targets, w, params, std::move(host_gradient),
                                      std::move(host_score));
}

}  // namespace

int MlxDeviceCountImpl(std::string* problem) {
  if (mlx::core::metal::is_available()) return 1;
  if (problem != nullptr) *problem = "MLX reports that no Metal device is available";
  return 0;
}

std::unique_ptr<HistDevice> MakeMlxHistDevice(const BinnedMatrix* binned) {
  return std::make_unique<MlxHistDevice>(binned);
}

}  // namespace ngb
