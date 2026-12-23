// Histogram device for NVIDIA (CUDA) and AMD (ROCm/HIP) GPUs: one source, see
// gpu_compat.h. The binned training matrix lives on the device; per tree the
// host sends the fixed-point targets, and per level it gets back the integer
// histograms of the nodes it asked for (tree/hist/hist_device.h).
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/gpu/gpu_compat.h"
#include "tree/hist/hist_device.h"

namespace ngb {

namespace {

void Check(gpuError_t e, const char* what) {
  if (e != gpuSuccess)
    throw std::runtime_error(std::string(NGB_GPU_NAME) + " error in " + what + ": " + gpuGetErrorString(e));
}

template <class T>
struct DeviceArray {
  T* ptr = nullptr;
  size_t capacity = 0;
  ~DeviceArray() { Release(); }
  void Release() {
    if (ptr != nullptr) (void)gpuFree(ptr);
    ptr = nullptr;
    capacity = 0;
  }
  void Reserve(size_t n) {
    if (n <= capacity) return;
    Release();
    Check(gpuMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "allocation");
    capacity = n;
  }
  void Upload(const T* host, size_t n) {
    Reserve(n > 0 ? n : 1);
    if (n > 0) Check(gpuMemcpy(ptr, host, n * sizeof(T), gpuMemcpyHostToDevice), "upload");
  }
  void Zero(size_t n) {
    Reserve(n > 0 ? n : 1);
    if (n > 0) Check(gpuMemset(ptr, 0, n * sizeof(T)), "memset");
  }
  void Download(T* host, size_t n) const {
    if (n > 0) Check(gpuMemcpy(host, ptr, n * sizeof(T), gpuMemcpyDeviceToHost), "download");
  }
};

constexpr int kBlock = 256;

// One thread per (batch row, batch column): adds the row's fixed-point target,
// weight and a count to the slot of its node. Integer atomics make the result
// independent of the order in which threads run.
__global__ void HistKernel(const std::uint8_t* bins, long long n_total_rows, const std::uint32_t* rows,
                           int n_rows, const std::int32_t* cols, int n_cols, const std::int32_t* node_of,
                           const std::int32_t* slot_of_node, const long long* qg, const long long* qw,
                           unsigned long long* hg, unsigned long long* hw, unsigned long long* hc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = blockIdx.y;
  if (i >= n_rows) return;
  const int slot = slot_of_node[node_of[i]];
  if (slot < 0) return;
  if (qw != nullptr && qw[i] == 0) return;
  const long long row = rows != nullptr ? static_cast<long long>(rows[i]) : i;
  const int bin = bins[static_cast<long long>(cols[j]) * n_total_rows + row];
  const long long o = (static_cast<long long>(slot) * n_cols + j) * 256 + bin;
  atomicAdd(&hg[o], static_cast<unsigned long long>(qg[i]));
  atomicAdd(&hc[o], 1ull);
  if (qw != nullptr) atomicAdd(&hw[o], static_cast<unsigned long long>(qw[i]));
}

// One thread per batch row: moves rows of split nodes to their children.
__global__ void SplitKernel(const std::uint8_t* bins, long long n_total_rows, const std::uint32_t* rows,
                            int n_rows, const std::int32_t* cols, std::int32_t* node_of,
                            const std::int32_t* left_child, const std::int32_t* split_col,
                            const std::int32_t* split_bin, const std::int32_t* missing_left) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) return;
  const int nd = node_of[i];
  const int lc = left_child[nd];
  if (lc < 0) return;
  const long long row = rows != nullptr ? static_cast<long long>(rows[i]) : i;
  const int bin = bins[static_cast<long long>(cols[split_col[nd]]) * n_total_rows + row];
  const bool go_left = bin == 255 ? (missing_left[nd] != 0) : (bin <= split_bin[nd]);
  node_of[i] = lc + (go_left ? 0 : 1);
}

class GpuHistDevice;

class GpuHistSession final : public HistSession {
 public:
  explicit GpuHistSession(GpuHistDevice* device) : d_(device) {}
  void Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) override;
  void BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) override;
  void ApplySplits(const HistSplit* splits, intp n_splits) override;

 private:
  GpuHistDevice* d_;
  bool weighted_ = false;
};

class GpuHistDevice final : public HistDevice {
 public:
  GpuHistDevice(int ordinal, const BinnedMatrix* binned) : ordinal_(ordinal), n_total_(binned->n) {
    Check(gpuSetDevice(ordinal), "device selection");
    bins_.Upload(binned->data.data(), binned->data.size());
  }
  std::string name() const override { return std::string(NGB_GPU_NAME) + ":" + std::to_string(ordinal_); }
  bool concurrent_sessions() const override { return false; }  // one tree at a time per device

  void SetBatch(std::uint64_t, const intp* rows, intp n_rows, const intp* cols, intp n_cols) override {
    Check(gpuSetDevice(ordinal_), "device selection");
    n_rows_ = n_rows;
    n_cols_ = n_cols;
    has_rows_ = rows != nullptr;
    if (has_rows_) {
      std::vector<std::uint32_t> r(static_cast<size_t>(n_rows));
      for (intp i = 0; i < n_rows; i++) r[static_cast<size_t>(i)] = static_cast<std::uint32_t>(rows[i]);
      rows_.Upload(r.data(), r.size());
    }
    std::vector<std::int32_t> c(static_cast<size_t>(n_cols));
    for (intp j = 0; j < n_cols; j++) c[static_cast<size_t>(j)] = static_cast<std::int32_t>(cols[j]);
    cols_.Upload(c.data(), c.size());
  }
  std::unique_ptr<HistSession> NewSession(int) override { return std::make_unique<GpuHistSession>(this); }

  int ordinal_;
  long long n_total_;
  intp n_rows_ = 0, n_cols_ = 0;
  bool has_rows_ = false;
  DeviceArray<std::uint8_t> bins_;
  DeviceArray<std::uint32_t> rows_;
  DeviceArray<std::int32_t> cols_;
  // per-tree state, reused from tree to tree
  DeviceArray<long long> qg_, qw_;
  DeviceArray<std::int32_t> node_of_, slot_of_node_, left_child_, split_col_, split_bin_, missing_left_;
  DeviceArray<unsigned long long> hg_, hw_, hc_;
};

void GpuHistSession::Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t*) {
  GpuHistDevice& d = *d_;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t n = static_cast<size_t>(d.n_rows_);
  d.qg_.Upload(reinterpret_cast<const long long*>(qg), n);
  weighted_ = qw != nullptr;
  if (weighted_) d.qw_.Upload(reinterpret_cast<const long long*>(qw), n);
  d.node_of_.Zero(n);
}

void GpuHistSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots,
                                     HistInts* out) {
  GpuHistDevice& d = *d_;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t total = static_cast<size_t>(n_slots) * static_cast<size_t>(d.n_cols_) * 256;
  d.slot_of_node_.Upload(slot_of_node, static_cast<size_t>(n_nodes));
  d.hg_.Zero(total);
  d.hc_.Zero(total);
  if (weighted_) d.hw_.Zero(total);
  if (d.n_rows_ > 0 && d.n_cols_ > 0 && total > 0) {
    dim3 grid(static_cast<unsigned>((d.n_rows_ + kBlock - 1) / kBlock), static_cast<unsigned>(d.n_cols_));
    HistKernel<<<grid, dim3(kBlock)>>>(d.bins_.ptr, d.n_total_, d.has_rows_ ? d.rows_.ptr : nullptr,
                                       static_cast<int>(d.n_rows_), d.cols_.ptr, static_cast<int>(d.n_cols_),
                                       d.node_of_.ptr, d.slot_of_node_.ptr, d.qg_.ptr,
                                       weighted_ ? d.qw_.ptr : nullptr, d.hg_.ptr,
                                       weighted_ ? d.hw_.ptr : nullptr, d.hc_.ptr);
    Check(gpuGetLastError(), "histogram kernel launch");
    Check(gpuDeviceSynchronize(), "histogram kernel");
  }
  // The caller zeroed `out`; the device histograms replace it.
  d.hg_.Download(reinterpret_cast<unsigned long long*>(out->g.data()), total);
  d.hc_.Download(reinterpret_cast<unsigned long long*>(out->c.data()), total);
  if (weighted_) d.hw_.Download(reinterpret_cast<unsigned long long*>(out->w.data()), total);
}

void GpuHistSession::ApplySplits(const HistSplit* splits, intp n_splits) {
  if (n_splits == 0) return;
  GpuHistDevice& d = *d_;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  std::int32_t n_nodes = 0;
  for (intp s = 0; s < n_splits; s++)
    if (splits[s].node + 1 > n_nodes) n_nodes = splits[s].node + 1;
  std::vector<std::int32_t> left(static_cast<size_t>(n_nodes), -1), col(static_cast<size_t>(n_nodes), 0),
      bin(static_cast<size_t>(n_nodes), 0), miss(static_cast<size_t>(n_nodes), 0);
  for (intp s = 0; s < n_splits; s++) {
    const size_t nd = static_cast<size_t>(splits[s].node);
    left[nd] = splits[s].left_child;
    col[nd] = splits[s].col;
    bin[nd] = splits[s].bin;
    miss[nd] = splits[s].missing_left;
  }
  d.left_child_.Upload(left.data(), left.size());
  d.split_col_.Upload(col.data(), col.size());
  d.split_bin_.Upload(bin.data(), bin.size());
  d.missing_left_.Upload(miss.data(), miss.size());
  dim3 grid(static_cast<unsigned>((d.n_rows_ + kBlock - 1) / kBlock));
  SplitKernel<<<grid, dim3(kBlock)>>>(d.bins_.ptr, d.n_total_, d.has_rows_ ? d.rows_.ptr : nullptr,
                                      static_cast<int>(d.n_rows_), d.cols_.ptr, d.node_of_.ptr,
                                      d.left_child_.ptr, d.split_col_.ptr, d.split_bin_.ptr,
                                      d.missing_left_.ptr);
  Check(gpuGetLastError(), "split kernel launch");
  Check(gpuDeviceSynchronize(), "split kernel");
}

}  // namespace

int GpuDeviceCountImpl(std::string* problem) {
  int count = 0;
  gpuError_t e = gpuGetDeviceCount(&count);
  if (e != gpuSuccess) {
    if (problem != nullptr) *problem = std::string(NGB_GPU_NAME) + " runtime: " + gpuGetErrorString(e);
    return 0;
  }
  return count;
}

std::unique_ptr<HistDevice> MakeGpuHistDevice(int ordinal, const BinnedMatrix* binned) {
  return std::make_unique<GpuHistDevice>(ordinal, binned);
}

}  // namespace ngb
