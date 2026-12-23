// Histogram device for Apple GPUs through MLX (a custom Metal kernel).
//
// Metal has no 64-bit atomics, so the 64-bit fixed-point targets cannot be
// summed directly. Each value is first made non-negative by adding a bias, then
// cut into limbs of B bits, with B small enough that the sum of one limb over
// all rows of the batch still fits 32 bits. The kernel adds the limbs with
// 32-bit atomics; the host puts the limb sums back together and removes the
// bias (count * bias). The result is the same integer histogram the CPU and the
// CUDA / ROCm devices produce, so the tree is the same too.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <mlx/mlx.h>
#include <mlx/backend/metal/metal.h>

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
  bool weighted_ = false;
  int limb_bits_ = 16, limbs_ = 4;
  std::uint64_t bias_g_ = 0, bias_w_ = 0;
  std::vector<std::uint8_t> skip_;  // rows whose weight is zero
  std::unique_ptr<mx::array> glimbs_, wlimbs_;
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
        "ngb_hist", {"bins", "rows", "cols", "node_of", "slot_of_node", "glimbs", "wlimbs", "meta"}, {"hist"},
        kKernelSource, "", /*ensure_row_contiguous=*/true, /*atomic_outputs=*/true);
  }
  std::string name() const override { return "mlx"; }
  bool concurrent_sessions() const override { return false; }

  void SetBatch(std::uint64_t, const intp* rows, intp n_rows, const intp* cols, intp n_cols) override {
    n_rows_ = n_rows;
    n_cols_ = n_cols;
    std::vector<std::uint32_t> r(static_cast<size_t>(std::max<intp>(n_rows, 1)), 0);
    for (intp i = 0; i < n_rows; i++) r[static_cast<size_t>(i)] = static_cast<std::uint32_t>(rows == nullptr ? i : rows[i]);
    rows_ = std::make_unique<mx::array>(r.data(), mx::Shape{static_cast<int>(r.size())}, mx::uint32);
    std::vector<std::int32_t> c(static_cast<size_t>(std::max<intp>(n_cols, 1)), 0);
    for (intp j = 0; j < n_cols; j++) c[static_cast<size_t>(j)] = static_cast<std::int32_t>(cols[j]);
    cols_ = std::make_unique<mx::array>(c.data(), mx::Shape{static_cast<int>(c.size())}, mx::int32);
  }
  std::unique_ptr<HistSession> NewSession(int) override { return std::make_unique<MlxHistSession>(this); }

  long long n_total_;
  intp n_rows_ = 0, n_cols_ = 0;
  std::unique_ptr<mx::array> bins_, rows_, cols_;
  mx::fast::CustomKernelFunction kernel_;
};

void MlxHistSession::Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) {
  MlxHistDevice& d = *d_;
  const intp n = d.n_rows_;
  node_of_ = node_of;
  weighted_ = qw != nullptr;
  skip_.assign(static_cast<size_t>(n), 0);
  // Bias that makes every value non-negative, and the bits a biased value needs.
  std::uint64_t max_g = 0, max_w = 0;
  for (intp i = 0; i < n; i++) {
    const std::uint64_t a = static_cast<std::uint64_t>(qg[i] < 0 ? -qg[i] : qg[i]);
    if (a > max_g) max_g = a;
    if (weighted_) {
      const std::uint64_t b = static_cast<std::uint64_t>(qw[i] < 0 ? -qw[i] : qw[i]);
      if (b > max_w) max_w = b;
      if (qw[i] == 0) skip_[static_cast<size_t>(i)] = 1;
    }
  }
  const int bits_g = BitLength(max_g) + 1, bits_w = BitLength(max_w) + 1;
  bias_g_ = 1ull << (bits_g - 1);
  bias_w_ = 1ull << (bits_w - 1);
  // A limb sum over n rows must stay below 2**32.
  limb_bits_ = std::max(1, std::min(16, 32 - BitLength(static_cast<std::uint64_t>(std::max<intp>(n, 1)))));
  limbs_ = (std::max(bits_g, weighted_ ? bits_w : 1) + limb_bits_ - 1) / limb_bits_;
  const std::uint64_t mask = (1ull << limb_bits_) - 1;
  const size_t total = static_cast<size_t>(std::max<intp>(n, 1)) * static_cast<size_t>(limbs_);
  std::vector<std::uint32_t> gl(total, 0), wl(weighted_ ? total : 1, 0);
  for (intp i = 0; i < n; i++) {
    std::uint64_t v = static_cast<std::uint64_t>(qg[i]) + bias_g_;
    for (int l = 0; l < limbs_; l++) {
      gl[static_cast<size_t>(i) * static_cast<size_t>(limbs_) + static_cast<size_t>(l)] = static_cast<std::uint32_t>(v & mask);
      v >>= limb_bits_;
    }
    if (weighted_) {
      std::uint64_t u = static_cast<std::uint64_t>(qw[i]) + bias_w_;
      for (int l = 0; l < limbs_; l++) {
        wl[static_cast<size_t>(i) * static_cast<size_t>(limbs_) + static_cast<size_t>(l)] = static_cast<std::uint32_t>(u & mask);
        u >>= limb_bits_;
      }
    }
  }
  glimbs_ = std::make_unique<mx::array>(gl.data(), mx::Shape{static_cast<int>(gl.size())}, mx::uint32);
  wlimbs_ = std::make_unique<mx::array>(wl.data(), mx::Shape{static_cast<int>(wl.size())}, mx::uint32);
}

void MlxHistSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) {
  MlxHistDevice& d = *d_;
  const intp n = d.n_rows_, n_cols = d.n_cols_;
  if (n == 0 || n_cols == 0 || n_slots == 0) return;
  const int width = limbs_ + 1 + (weighted_ ? limbs_ : 0);
  const size_t cells = static_cast<size_t>(n_slots) * static_cast<size_t>(n_cols) * 256;
  if (cells * static_cast<size_t>(width) >= (1ull << 31))
    throw std::runtime_error("device='mlx': the histogram of this level is too large");

  // Nodes as the kernel sees them: one extra node, without a slot, for the rows
  // whose weight is zero.
  std::vector<std::int32_t> slots(slot_of_node, slot_of_node + n_nodes);
  slots.push_back(-1);
  std::vector<std::int32_t> nodes(static_cast<size_t>(n));
  for (intp i = 0; i < n; i++)
    nodes[static_cast<size_t>(i)] = skip_[static_cast<size_t>(i)] ? static_cast<std::int32_t>(n_nodes) : node_of_[i];
  mx::array a_nodes(nodes.data(), mx::Shape{static_cast<int>(nodes.size())}, mx::int32);
  mx::array a_slots(slots.data(), mx::Shape{static_cast<int>(slots.size())}, mx::int32);
  const std::int32_t meta[5] = {static_cast<std::int32_t>(d.n_total_), static_cast<std::int32_t>(n_cols), limbs_,
                                weighted_ ? 1 : 0, width};
  mx::array a_meta(meta, mx::Shape{5}, mx::int32);

  std::vector<mx::array> outs = d.kernel_(
      {*d.bins_, *d.rows_, *d.cols_, a_nodes, a_slots, *glimbs_, *wlimbs_, a_meta},
      {mx::Shape{static_cast<int>(cells * static_cast<size_t>(width))}}, {mx::uint32},
      std::make_tuple(static_cast<int>(n), static_cast<int>(n_cols), 1), std::make_tuple(64, 1, 1), {}, 0.0f,
      false, mx::Device::gpu);
  mx::eval(outs);
  const std::uint32_t* h = outs[0].data<std::uint32_t>();

  // Put the limbs back together and remove the bias.
  for (size_t cell = 0; cell < cells; cell++) {
    const std::uint32_t* f = h + cell * static_cast<size_t>(width);
    const std::uint64_t count = f[limbs_];
    if (count == 0) continue;
    std::uint64_t sg = 0, sw = 0;
    for (int l = limbs_ - 1; l >= 0; l--) sg = (sg << limb_bits_) + f[l];
    out->g[cell] = static_cast<std::int64_t>(sg - count * bias_g_);
    out->c[cell] = static_cast<std::int64_t>(count);
    if (weighted_) {
      for (int l = limbs_ - 1; l >= 0; l--) sw = (sw << limb_bits_) + f[limbs_ + 1 + l];
      out->w[cell] = static_cast<std::int64_t>(sw - count * bias_w_);
    }
  }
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
