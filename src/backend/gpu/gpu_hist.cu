// Histogram device for NVIDIA (CUDA) and AMD (ROCm/HIP) GPUs: one source, see
// gpu_compat.h. The binned training matrix lives on the device; per tree the
// host sends the fixed-point targets, and per level it gets back the integer
// histograms of the nodes it asked for (tree/hist/hist_device.h).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/gpu/dev_math.h"
#include "backend/gpu/gpu_compat.h"
#include "dist/rows.h"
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
    if (n > 0) Check(gpuMemset(ptr, 0, n * sizeof(T), 0), "memset");
  }
  void Download(T* host, size_t n) const {
    if (n > 0) Check(gpuMemcpy(host, ptr, n * sizeof(T), gpuMemcpyDeviceToHost), "download");
  }
};

// Page-locked host memory. Everything the device does is queued on its default
// stream, in order; the host waits only where it needs a result. Small uploads
// are copied here first, so that they can be queued too instead of blocking,
// and results come back through it at the full speed of the bus. This matters
// on devices where every blocking operation costs milliseconds.
class PinnedBuffer {
 public:
  ~PinnedBuffer() {
    if (ptr_ != nullptr) (void)gpuHostFree(ptr_);
  }
  char* Reserve(size_t bytes) {
    if (bytes > capacity_) {
      if (ptr_ != nullptr) {
        Check(gpuDeviceSynchronize(), "synchronisation");
        (void)gpuHostFree(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
      }
      Check(gpuHostAlloc(&ptr_, bytes), "host allocation");
      capacity_ = bytes;
    }
    return static_cast<char*>(ptr_);
  }
  size_t capacity() const { return capacity_; }

 private:
  void* ptr_ = nullptr;
  size_t capacity_ = 0;
};

class Staging {
 public:
  // Queues a copy of host[0, n) into dst; `host` may be reused at once.
  template <class T>
  void Upload(DeviceArray<T>* dst, const T* host, size_t n) {
    dst->Reserve(n > 0 ? n : 1);
    if (n == 0) return;
    const size_t bytes = n * sizeof(T);
    if (bytes > kRing / 4) return dst->Upload(host, n);
    char* base = ring_.Reserve(kRing);
    if (used_ + bytes > kRing) {
      Check(gpuDeviceSynchronize(), "synchronisation");  // everything staged has been read
      used_ = 0;
    }
    std::memcpy(base + used_, host, bytes);
    Check(gpuMemcpyAsync(dst->ptr, base + used_, bytes, gpuMemcpyHostToDevice, 0), "upload");
    used_ += (bytes + 63) / 64 * 64;
  }
  // Copies n elements to page-locked memory and waits for them (and so for all
  // work queued before). The pointer is valid until the next Fetch.
  template <class T>
  const T* Fetch(const T* device, size_t n) {
    char* out = result_.Reserve(n * sizeof(T) > 65536 ? n * sizeof(T) : 65536);
    if (n > 0) Check(gpuMemcpyAsync(out, device, n * sizeof(T), gpuMemcpyDeviceToHost, 0), "download");
    Check(gpuDeviceSynchronize(), "device work");
    used_ = 0;
    return reinterpret_cast<const T*>(out);
  }

 private:
  static constexpr size_t kRing = 4u << 20;
  PinnedBuffer ring_, result_;
  size_t used_ = 0;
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
                            const std::int32_t* split_bin, const std::int32_t* missing_left, int n_split_nodes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_rows) return;
  const int nd = node_of[i];
  if (nd >= n_split_nodes) return;  // a node beyond the last one being split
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
    host_rows_.clear();
    if (has_rows_) {
      host_rows_.assign(rows, rows + n_rows);
      std::vector<std::uint32_t> r(static_cast<size_t>(n_rows));
      for (intp i = 0; i < n_rows; i++) r[static_cast<size_t>(i)] = static_cast<std::uint32_t>(rows[i]);
      rows_.Upload(r.data(), r.size());
    }
    std::vector<std::int32_t> c(static_cast<size_t>(n_cols));
    for (intp j = 0; j < n_cols; j++) c[static_cast<size_t>(j)] = static_cast<std::int32_t>(cols[j]);
    staging_.Upload(&cols_, c.data(), c.size());
  }
  std::unique_ptr<HistSession> NewSession(int) override { return std::make_unique<GpuHistSession>(this); }
  std::unique_ptr<DeviceTrainer> NewTrainer(const KernelSpec& spec, intp n, const Targets& targets, const double* w,
                                            const double* params, HostGradient host_gradient,
                                            HostScoreSum) override;

  int ordinal_;
  long long n_total_;
  intp n_rows_ = 0, n_cols_ = 0;
  bool has_rows_ = false;
  std::vector<intp> host_rows_;  // the batch rows (empty: all rows)
  DeviceArray<std::uint8_t> bins_;
  DeviceArray<std::uint32_t> rows_;
  DeviceArray<std::int32_t> cols_;
  // per-tree state, reused from tree to tree
  DeviceArray<long long> qg_, qw_;
  DeviceArray<std::int32_t> node_of_, slot_of_node_, splits_;
  DeviceArray<unsigned long long> hist_;  // sums of targets, counts, sums of weights: one after another
  Staging staging_;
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

void RunHistKernel(GpuHistDevice& d, bool weighted, const std::int32_t* slot_of_node, intp n_nodes,
                   int n_slots, HistInts* out) {
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t total = static_cast<size_t>(n_slots) * static_cast<size_t>(d.n_cols_) * 256;
  if (total == 0) return;
  const size_t parts = weighted ? 3 : 2;
  d.staging_.Upload(&d.slot_of_node_, slot_of_node, static_cast<size_t>(n_nodes));
  d.hist_.Zero(total * parts);
  unsigned long long* hg = d.hist_.ptr;
  if (d.n_rows_ > 0) {
    dim3 grid(static_cast<unsigned>((d.n_rows_ + kBlock - 1) / kBlock), static_cast<unsigned>(d.n_cols_));
    HistKernel<<<grid, dim3(kBlock)>>>(d.bins_.ptr, d.n_total_, d.has_rows_ ? d.rows_.ptr : nullptr,
                                       static_cast<int>(d.n_rows_), d.cols_.ptr, static_cast<int>(d.n_cols_),
                                       d.node_of_.ptr, d.slot_of_node_.ptr, d.qg_.ptr,
                                       weighted ? d.qw_.ptr : nullptr, hg, weighted ? hg + 2 * total : nullptr,
                                       hg + total);
    Check(gpuGetLastError(), "histogram kernel launch");
  }
  // The caller zeroed `out`; the device histograms replace it.
  const unsigned long long* h = d.staging_.Fetch(d.hist_.ptr, total * parts);
  std::memcpy(out->g.data(), h, total * 8);
  std::memcpy(out->c.data(), h + total, total * 8);
  if (weighted) std::memcpy(out->w.data(), h + 2 * total, total * 8);
}

void RunSplitKernel(GpuHistDevice& d, const HistSplit* splits, intp n_splits) {
  if (n_splits == 0) return;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  std::int32_t n_nodes = 0;
  for (intp s = 0; s < n_splits; s++)
    if (splits[s].node + 1 > n_nodes) n_nodes = splits[s].node + 1;
  // left child (or -1), column, bin, missing-goes-left: four arrays in one
  const size_t m = static_cast<size_t>(n_nodes);
  std::vector<std::int32_t> a(4 * m, 0);
  std::fill(a.begin(), a.begin() + n_nodes, -1);
  for (intp s = 0; s < n_splits; s++) {
    const size_t nd = static_cast<size_t>(splits[s].node);
    a[nd] = splits[s].left_child;
    a[m + nd] = splits[s].col;
    a[2 * m + nd] = splits[s].bin;
    a[3 * m + nd] = splits[s].missing_left;
  }
  d.staging_.Upload(&d.splits_, a.data(), a.size());
  if (d.n_rows_ == 0) return;
  const std::int32_t* sp = d.splits_.ptr;
  dim3 grid(static_cast<unsigned>((d.n_rows_ + kBlock - 1) / kBlock));
  SplitKernel<<<grid, dim3(kBlock)>>>(d.bins_.ptr, d.n_total_, d.has_rows_ ? d.rows_.ptr : nullptr,
                                      static_cast<int>(d.n_rows_), d.cols_.ptr, d.node_of_.ptr, sp, sp + m,
                                      sp + 2 * m, sp + 3 * m, n_nodes);
  Check(gpuGetLastError(), "split kernel launch");
}

void GpuHistSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots,
                                     HistInts* out) {
  RunHistKernel(*d_, weighted_, slot_of_node, n_nodes, n_slots, out);
}

void GpuHistSession::ApplySplits(const HistSplit* splits, intp n_splits) { RunSplitKernel(*d_, splits, n_splits); }

// =============================================================================
// Trainer: the parameters of every row, their gradients, the line search and
// the update stay on the device. Sums over rows are taken per chunk of rows, in
// row order, and the chunk totals are added on the host in a fixed order, so a
// fit is reproducible on a given device.
// =============================================================================

constexpr int kChunk = 64;

inline unsigned Blocks(long long count) { return static_cast<unsigned>((count + kBlock - 1) / kBlock); }
inline long long Chunks(long long n) { return (n + kChunk - 1) / kChunk; }

// Batch position i is data row r = rows[i] (or i when the batch is all rows).
// Parameters, targets and weights are stored by data row; gradients,
// projections and the per-tree state by batch position.
__device__ inline long long DataRow(long long i, const std::uint32_t* rows) {
  return rows != nullptr ? static_cast<long long>(rows[i]) : i;
}

// The parameters of data row r, moved along the projection of batch position i
// for a line-search trial.
__device__ inline void LoadParams(long long r, long long i, int k, const double* params, const double* proj,
                                  double scale, double* p) {
  for (int j = 0; j < k; j++) {
    double v = params[r * k + j];
    if (proj != nullptr) v = v - proj[i * k + j] * scale;
    p[j] = v;
  }
}

// `yv` receives the y_dim values of the row and has to outlive the result.
__device__ inline rows::RowT LoadTarget(long long r, const double* y, int y_dim, const long long* label,
                                        const unsigned char* event, double* yv) {
  rows::RowT t;
  yv[0] = 0.0;
  if (y != nullptr)
    for (int j = 0; j < y_dim; j++) yv[j] = y[r * y_dim + j];
  t.yv = yv;
  t.y = yv[0];
  t.label = label != nullptr ? label[r] : 0;
  t.event = event != nullptr ? static_cast<int>(event[r]) : 1;
  return t;
}

// out[i] = weight * score of batch row i at (params - scale * proj). One thread
// per row: the transcendental work is spread over the whole device. `Row` is
// one of the row formulas of dist/rows.h, the same source the CPU kernels use.
template <class Row>
__global__ void RowScoreKernel(Row row, long long nb, int k, const std::uint32_t* rows, const double* params,
                               const double* proj, double scale, const double* y, int y_dim,
                               const long long* label, const unsigned char* event, const double* w, double* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nb) return;
  const long long r = DataRow(i, rows);
  double p[Row::kMaxK], yv[rows::TargetWidth<Row>::kMax];
  LoadParams(r, i, k, params, proj, scale, p);
  const double sc = row.Score(p, LoadTarget(r, y, y_dim, label, event, yv));
  out[i] = w != nullptr ? sc * w[r] : sc;
}

// partial[t] = sum of a over chunk t, in row order.
__global__ void ChunkSumKernel(long long n, const double* a, double* partial) {
  const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long b = t * kChunk;
  if (b >= n) return;
  const long long e = b + kChunk < n ? b + kChunk : n;
  double acc = 0.0;
  for (long long i = b; i < e; i++) acc += a[i];
  partial[t] = acc;
}

// The solver of the host's histogram mode for one row (numerics/lapack.cc:
// GenericGesv): LU with partial pivoting on a column-major matrix, the same
// operations in the same order. Returns non-zero for an exactly singular matrix
// and then leaves b alone.
__device__ inline int SmallGesv(int n, double* a, double* b, int* ipiv) {
  int info = 0;
  for (int j = 0; j < n; j++) {
    int jp = j;
    double best = fabs(a[j + j * n]);
    for (int i = j + 1; i < n; i++) {
      const double v = fabs(a[i + j * n]);
      if (v > best) {
        best = v;
        jp = i;
      }
    }
    ipiv[j] = jp;
    if (a[jp + j * n] != 0.0) {
      if (jp != j) {
        for (int c = 0; c < n; c++) {
          const double t = a[j + c * n];
          a[j + c * n] = a[jp + c * n];
          a[jp + c * n] = t;
        }
      }
      const double r = 1.0 / a[j + j * n];
      for (int i = j + 1; i < n; i++) a[i + j * n] *= r;
    } else if (info == 0) {
      info = j + 1;
    }
    for (int c = j + 1; c < n; c++) {
      const double ajc = a[j + c * n];
      for (int i = j + 1; i < n; i++) a[i + c * n] -= a[i + j * n] * ajc;
    }
  }
  if (info != 0) return info;
  for (int j = 0; j < n; j++) {
    if (ipiv[j] != j) {
      const double t = b[j];
      b[j] = b[ipiv[j]];
      b[ipiv[j]] = t;
    }
  }
  for (int j = 0; j < n; j++) {
    for (int i = j + 1; i < n; i++) b[i] -= b[j] * a[i + j * n];
  }
  for (int j = n - 1; j >= 0; j--) {
    b[j] = b[j] / a[j + j * n];
    for (int i = 0; i < j; i++) b[i] -= b[j] * a[i + j * n];
  }
  return 0;
}

// Gradient of the score of every row, and its natural form: the metric of the
// row solved against the gradient as the host does it. flags[0]: a gradient is
// not finite; flags[1]: a metric is exactly singular (the host then computes
// this step, with its pseudo-inverse).
template <class Row>
__global__ void RowGradKernel(Row row, long long nb, int k, const std::uint32_t* rows, const double* params,
                              const double* y, int y_dim, const long long* label, const unsigned char* event,
                              int natural,
                              double* grads, int* flags) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nb) return;
  const long long r = DataRow(i, rows);
  double p[Row::kMaxK], g[Row::kMaxK], yv[rows::TargetWidth<Row>::kMax];
  LoadParams(r, i, k, params, nullptr, 0.0, p);
  const rows::RowT t = LoadTarget(r, y, y_dim, label, event, yv);
  if constexpr (rows::HasNatural<Row>::value) {
    if (natural) {
      if (!row.Natural(p, t, g)) flags[1] = 1;
    } else {
      row.DScore(p, t, g);
    }
  } else {
    row.DScore(p, t, g);
    if (natural) {
      double m[Row::kMaxK * Row::kMaxK];
      int ipiv[Row::kMaxK];
      row.Metric(p, m);
      for (int rr = 0; rr < k; rr++)  // to column-major
        for (int c = 0; c < rr; c++) {
          const double v = m[rr * k + c];
          m[rr * k + c] = m[c * k + rr];
          m[c * k + rr] = v;
        }
      if (SmallGesv(k, m, g, ipiv) != 0) flags[1] = 1;
    }
  }
  bool bad = false;
  for (int j = 0; j < k; j++) {
    grads[i * k + j] = g[j];
    if (!rows::IsFinite(g[j])) bad = true;
  }
  if (bad) flags[0] = 1;
}

// Per chunk: the largest |w g|, |w| and |w g^2| of gradient column `col`.
__global__ void MaxAbsKernel(long long n, const double* grads, int k, int col, const double* w,
                             const std::uint32_t* rows, double* partial) {
  const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long b = t * kChunk;
  if (b >= n) return;
  const long long e = b + kChunk < n ? b + kChunk : n;
  double m0 = 0.0, m1 = 0.0, m2 = 0.0;
  for (long long i = b; i < e; i++) {
    const double g = grads[i * k + col];
    const double wi = w != nullptr ? w[DataRow(i, rows)] : 1.0;
    const double a = fabs(wi * g), c = fabs(wi), q = fabs(wi * g * g);
    if (a > m0) m0 = a;
    if (c > m1) m1 = c;
    if (q > m2) m2 = q;
  }
  partial[3 * t] = m0;
  partial[3 * t + 1] = m1;
  partial[3 * t + 2] = m2;
}

// Fixed-point targets for the histogram kernel; every row back in node 0.
__global__ void QuantiseKernel(long long n, const double* grads, int k, int col, const double* w,
                               const std::uint32_t* rows, int eg, int ew, int e2, long long* qg, long long* qw,
                               long long* q2, std::int32_t* node_of) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double g = grads[i * k + col];
  const double wi = w != nullptr ? w[DataRow(i, rows)] : 1.0;
  const double wg = wi * g;
  qg[i] = llround(ldexp(wg, eg));
  q2[i] = llround(ldexp(wg * g, e2));
  if (w != nullptr) qw[i] = wi == 0.0 ? 0 : llround(ldexp(wi, ew));
  node_of[i] = 0;
}

// Per chunk: the totals over rows with non-zero weight.
__global__ void QuantTotalsKernel(long long n, const double* w, const std::uint32_t* rows, const long long* qg,
                                  const long long* qw, const long long* q2, long long* partial) {
  const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long b = t * kChunk;
  if (b >= n) return;
  const long long e = b + kChunk < n ? b + kChunk : n;
  long long sg = 0, sw = 0, cnt = 0, s2 = 0;
  for (long long i = b; i < e; i++) {
    if (w != nullptr && w[DataRow(i, rows)] == 0.0) continue;
    sg += qg[i];
    if (w != nullptr) sw += qw[i];
    cnt += 1;
    s2 += q2[i];
  }
  partial[4 * t] = sg;
  partial[4 * t + 1] = sw;
  partial[4 * t + 2] = cnt;
  partial[4 * t + 3] = s2;
}

// out[node - first_child] += quantised w g^2 of the row (integer, so exact).
__global__ void ChildSquaresKernel(long long n, const long long* q2, const long long* qw, const std::int32_t* node_of,
                                   int first_child, unsigned long long* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = node_of[i] - first_child;
  if (c < 0) return;
  if (qw != nullptr && qw[i] == 0) return;
  atomicAdd(&out[c], static_cast<unsigned long long>(q2[i]));
}

__global__ void ProjectionKernel(long long n, int k, int col, const std::int32_t* node_of, const double* values,
                                 double* proj) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  proj[i * k + col] = values[node_of[i]];
}

__global__ void StepKernel(long long count, double step, const double* proj, double* params) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  params[i] -= step * proj[i];
}

// params[r, col] -= step * (value of the leaf row r reaches), for every row of
// the data: the update of an iteration that was fitted on a subset of the
// rows. A row goes left when its bin is <= the split's, as in SplitKernel.
__global__ void TreeStepKernel(const std::uint8_t* bins, long long n_total_rows, const std::int32_t* cols,
                               const std::int32_t* left_child, const std::int32_t* split_col,
                               const std::int32_t* split_bin, const std::int32_t* missing_left,
                               const double* values, double step, int k, int col, double* params) {
  const long long r = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= n_total_rows) return;
  int node = 0;
  while (left_child[node] >= 0) {
    const int bin = bins[static_cast<long long>(cols[split_col[node]]) * n_total_rows + r];
    const bool go_left = bin == 255 ? (missing_left[node] != 0) : (bin <= split_bin[node]);
    node = left_child[node] + (go_left ? 0 : 1);
  }
  params[r * k + col] -= step * values[node];
}

// out[i] = Euclidean norm of row i of a (n x k).
__global__ void RowNormKernel(long long n, int k, const double* a, double* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double s = 0.0;
  for (int j = 0; j < k; j++) s += a[i * k + j] * a[i * k + j];
  out[i] = sqrt(s);
}

// Adds numbers the way the host does (pairwise in blocks, like numerics/reduce.h).
double SumPartials(const double* a, long long n) {
  if (n < 8) {
    double r = -0.0;
    for (long long i = 0; i < n; i++) r += a[i];
    return r;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    long long i;
    for (i = 8; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; j++) r[j] += a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
  }
  long long n2 = n / 2;
  n2 -= n2 % 8;
  return SumPartials(a, n2) + SumPartials(a + n2, n - n2);
}

class GpuTrainer;

class GpuTrainerSession final : public HistSession {
 public:
  GpuTrainerSession(GpuTrainer* trainer, intp col) : t_(trainer), col_(col) {}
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
  GpuTrainer* t_;
  intp col_;
};

// Everything of the trainer that does not depend on the distribution.
class GpuTrainer : public DeviceTrainer {
 public:
  GpuTrainer(GpuHistDevice* device, int k, intp n, const Targets& targets, const double* w, const double* params,
             HostGradient host_gradient)
      : d_(device), k_(k), n_(n), weighted_(w != nullptr), host_gradient_(std::move(host_gradient)) {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const size_t rows = static_cast<size_t>(n);
    y_dim_ = static_cast<int>(targets.y_dim);
    if (targets.y != nullptr) y_.Upload(targets.y, rows * static_cast<size_t>(y_dim_));
    if (targets.label != nullptr) {
      std::vector<long long> label(targets.label, targets.label + n);
      label_.Upload(label.data(), rows);
    }
    if (targets.event != nullptr) event_.Upload(targets.event, rows);
    has_y_ = targets.y != nullptr;
    has_label_ = targets.label != nullptr;
    has_event_ = targets.event != nullptr;
    if (weighted_) w_.Upload(w, rows);
    params_.Upload(params, rows * k_);
    grads_.Zero(rows * k_);
    proj_.Zero(rows * k_);
    rows_d_.Reserve(rows);
    partial_d_.Reserve(static_cast<size_t>(Chunks(n)) * 3);
    partial_i_.Reserve(static_cast<size_t>(Chunks(n)) * 4);
    flags_.Reserve(2);
    trees_.resize(static_cast<size_t>(k_));
  }

  intp n_params() const override { return k_; }
  intp host_gradient_steps() const override { return host_steps_; }

  // The device's current batch: its size and its rows (null: all rows).
  long long nb() const { return d_->n_rows_; }
  const std::uint32_t* batch_rows() const { return d_->has_rows_ ? d_->rows_.ptr : nullptr; }

  double ScoreSum(double scale) override {
    if (nb() == 0) return 0.0;
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const long long chunks = Chunks(nb());
    LaunchScore(scale == 0.0 ? nullptr : proj_.ptr, scale);
    Check(gpuGetLastError(), "score kernel launch");
    ChunkSumKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(nb(), rows_d_.ptr, partial_d_.ptr);
    Check(gpuGetLastError(), "sum kernel launch");
    return SumPartials(d_->staging_.Fetch(partial_d_.ptr, static_cast<size_t>(chunks)), chunks);
  }

  bool Gradients(bool natural) override {
    if (nb() == 0) return true;
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    flags_.Zero(2);
    LaunchGradients(natural ? 1 : 0);
    Check(gpuGetLastError(), "gradient kernel launch");
    const int* fetched = d_->staging_.Fetch(flags_.ptr, 2);
    const int flags[2] = {fetched[0], fetched[1]};
    if (flags[1] == 0) return flags[0] == 0;
    // A metric was exactly singular. The host has the pseudo-inverse for that:
    // it computes the gradients of this step from the device's parameters.
    const size_t all = static_cast<size_t>(n_) * k_, count = static_cast<size_t>(nb()) * k_;
    std::vector<double> params(all), grads(count);
    params_.Download(params.data(), all);
    const intp* rows = nullptr;
    if (d_->has_rows_) {
      rows = d_->host_rows_.data();
      std::vector<double> batch(count);
      for (long long i = 0; i < nb(); i++)
        for (int j = 0; j < k_; j++)
          batch[static_cast<size_t>(i * k_ + j)] = params[static_cast<size_t>(rows[i] * k_ + j)];
      params.swap(batch);
    }
    host_gradient_(rows, static_cast<intp>(nb()), params.data(), natural, grads.data());
    host_steps_++;
    grads_.Upload(grads.data(), count);
    for (double g : grads)
      if (!std::isfinite(g)) return false;
    return true;
  }

  std::unique_ptr<HistSession> TreeSession(intp j) override {
    return std::make_unique<GpuTrainerSession>(this, j);
  }

  void SetProjection(intp j, const Tree& tree) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const size_t n_nodes = static_cast<size_t>(tree.node_count());
    DeviceTree& dt = trees_[static_cast<size_t>(j)];
    d_->staging_.Upload(&dt.values, tree.value.data(), n_nodes);
    if (d_->has_rows_) {
      // the update will have to route every row of the data through this tree
      std::vector<std::int32_t> left(n_nodes), col(n_nodes), bin(n_nodes), missing(n_nodes);
      for (size_t i = 0; i < n_nodes; i++) {
        const TreeNode& node = tree.nodes[i];
        left[i] = static_cast<std::int32_t>(node.left_child);
        col[i] = node.left_child == kTreeLeaf ? 0 : static_cast<std::int32_t>(node.feature);
        bin[i] = tree.hist_bin[i];
        missing[i] = node.missing_go_to_left != 0 ? 1 : 0;
      }
      d_->staging_.Upload(&dt.left, left.data(), n_nodes);
      d_->staging_.Upload(&dt.col, col.data(), n_nodes);
      d_->staging_.Upload(&dt.bin, bin.data(), n_nodes);
      d_->staging_.Upload(&dt.missing, missing.data(), n_nodes);
    }
    if (nb() == 0) return;
    ProjectionKernel<<<dim3(Blocks(nb())), dim3(kBlock)>>>(nb(), k_, static_cast<int>(j), d_->node_of_.ptr,
                                                           dt.values.ptr, proj_.ptr);
    Check(gpuGetLastError(), "projection kernel launch");
  }

  double RowNormSum(int which) override {
    if (nb() == 0) return 0.0;
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const long long chunks = Chunks(nb());
    RowNormKernel<<<dim3(Blocks(nb())), dim3(kBlock)>>>(nb(), k_, which == 0 ? grads_.ptr : proj_.ptr, rows_d_.ptr);
    Check(gpuGetLastError(), "norm kernel launch");
    ChunkSumKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(nb(), rows_d_.ptr, partial_d_.ptr);
    Check(gpuGetLastError(), "sum kernel launch");
    return SumPartials(d_->staging_.Fetch(partial_d_.ptr, static_cast<size_t>(chunks)), chunks);
  }

  void Step(double step) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    if (!d_->has_rows_) {
      // every row was in the batch: the projection is the prediction
      const long long count = static_cast<long long>(n_) * k_;
      StepKernel<<<dim3(Blocks(count)), dim3(kBlock)>>>(count, step, proj_.ptr, params_.ptr);
      Check(gpuGetLastError(), "step kernel launch");
    } else {
      for (int j = 0; j < k_; j++) {
        const DeviceTree& dt = trees_[static_cast<size_t>(j)];
        TreeStepKernel<<<dim3(Blocks(n_)), dim3(kBlock)>>>(d_->bins_.ptr, d_->n_total_, d_->cols_.ptr, dt.left.ptr,
                                                          dt.col.ptr, dt.bin.ptr, dt.missing.ptr, dt.values.ptr,
                                                          step, k_, j, params_.ptr);
        Check(gpuGetLastError(), "tree step kernel launch");
      }
    }
  }

  // rows_d_[i] = weight * score of batch row i at (params - scale * proj)
  virtual void LaunchScore(const double* proj, double scale) = 0;
  // grads_ = gradient (natural or plain) of every batch row; flags_ as RowGradKernel sets them
  virtual void LaunchGradients(int natural) = 0;

  // One tree of the current iteration, as the device routes rows through it.
  struct DeviceTree {
    DeviceArray<double> values;
    DeviceArray<std::int32_t> left, col, bin, missing;
  };

  GpuHistDevice* d_;
  int k_, y_dim_ = 1;
  long long n_;
  bool weighted_;
  bool has_y_ = false, has_label_ = false, has_event_ = false;
  HostGradient host_gradient_;
  intp host_steps_ = 0;
  DeviceArray<double> y_, w_, params_, grads_, proj_, rows_d_, partial_d_;
  DeviceArray<long long> label_, partial_i_, q2_;
  DeviceArray<unsigned char> event_;
  DeviceArray<unsigned long long> child_;
  DeviceArray<int> flags_;
  std::vector<DeviceTree> trees_;
};

// The trainer of one (distribution, score) pair.
template <class Row>
class GpuRowTrainer final : public GpuTrainer {
 public:
  GpuRowTrainer(const Row& row, GpuHistDevice* device, intp n, const Targets& targets, const double* w,
                const double* params, HostGradient host_gradient)
      : GpuTrainer(device, row.n_params(), n, targets, w, params, std::move(host_gradient)), row_(row) {}

  void LaunchScore(const double* proj, double scale) override {
    RowScoreKernel<Row><<<dim3(Blocks(nb())), dim3(kBlock)>>>(
        row_, nb(), k_, batch_rows(), params_.ptr, proj, scale, has_y_ ? y_.ptr : nullptr, y_dim_,
        has_label_ ? label_.ptr : nullptr, has_event_ ? event_.ptr : nullptr, weighted_ ? w_.ptr : nullptr,
        rows_d_.ptr);
  }
  void LaunchGradients(int natural) override {
    RowGradKernel<Row><<<dim3(Blocks(nb())), dim3(kBlock)>>>(
        row_, nb(), k_, batch_rows(), params_.ptr, has_y_ ? y_.ptr : nullptr, y_dim_, has_label_ ? label_.ptr : nullptr,
        has_event_ ? event_.ptr : nullptr, natural, grads_.ptr, flags_.ptr);
  }

 private:
  Row row_;
};

bool GpuTrainerSession::device_weighted() const { return t_->weighted_; }

void GpuTrainerSession::MaxAbs(double* max_wg, double* max_w, double* max_2) {
  GpuTrainer& t = *t_;
  *max_wg = 0.0;
  *max_w = 0.0;
  *max_2 = 0.0;
  if (t.nb() == 0) return;
  Check(gpuSetDevice(t.d_->ordinal_), "device selection");
  const long long chunks = Chunks(t.nb());
  MaxAbsKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(t.nb(), t.grads_.ptr, t.k_, static_cast<int>(col_),
                                                      t.weighted_ ? t.w_.ptr : nullptr, t.batch_rows(),
                                                      t.partial_d_.ptr);
  Check(gpuGetLastError(), "max kernel launch");
  const double* part = t.d_->staging_.Fetch(t.partial_d_.ptr, static_cast<size_t>(chunks) * 3);
  double m0 = 0.0, m1 = 0.0, m2 = 0.0;
  for (long long c = 0; c < chunks; c++) {
    if (part[3 * c] > m0) m0 = part[3 * c];
    if (part[3 * c + 1] > m1) m1 = part[3 * c + 1];
    if (part[3 * c + 2] > m2) m2 = part[3 * c + 2];
  }
  *max_wg = m0;
  *max_w = m1;
  *max_2 = m2;
}

HistSession::Totals GpuTrainerSession::Quantise(int eg, int ew, int e2) {
  GpuTrainer& t = *t_;
  GpuHistDevice& d = *t.d_;
  Totals totals;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t n = static_cast<size_t>(t.nb());
  d.qg_.Reserve(n > 0 ? n : 1);
  if (t.weighted_) d.qw_.Reserve(n > 0 ? n : 1);
  d.node_of_.Reserve(n > 0 ? n : 1);
  t.q2_.Reserve(n > 0 ? n : 1);
  if (n == 0) return totals;
  const long long chunks = Chunks(t.nb());
  QuantiseKernel<<<dim3(Blocks(t.nb())), dim3(kBlock)>>>(t.nb(), t.grads_.ptr, t.k_, static_cast<int>(col_),
                                                        t.weighted_ ? t.w_.ptr : nullptr, t.batch_rows(), eg, ew,
                                                        e2, d.qg_.ptr, t.weighted_ ? d.qw_.ptr : nullptr,
                                                        t.q2_.ptr, d.node_of_.ptr);
  Check(gpuGetLastError(), "quantise kernel launch");
  QuantTotalsKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(t.nb(), t.weighted_ ? t.w_.ptr : nullptr,
                                                           t.batch_rows(), d.qg_.ptr,
                                                           t.weighted_ ? d.qw_.ptr : nullptr, t.q2_.ptr,
                                                           t.partial_i_.ptr);
  Check(gpuGetLastError(), "totals kernel launch");
  const long long* part = d.staging_.Fetch(t.partial_i_.ptr, static_cast<size_t>(chunks) * 4);
  for (long long c = 0; c < chunks; c++) {
    totals.qg += part[4 * c];
    totals.qw += part[4 * c + 1];
    totals.cnt += part[4 * c + 2];
    totals.q2 += part[4 * c + 3];
  }
  return totals;
}

void GpuTrainerSession::BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) {
  RunHistKernel(*t_->d_, t_->weighted_, slot_of_node, n_nodes, n_slots, out);
}

void GpuTrainerSession::ApplySplits(const HistSplit* splits, intp n_splits) {
  RunSplitKernel(*t_->d_, splits, n_splits);
}

void GpuTrainerSession::ApplySplitsSumSquares(const HistSplit* splits, intp n_splits, std::int32_t first_child,
                                              intp n_children, std::int64_t* out) {
  GpuTrainer& t = *t_;
  GpuHistDevice& d = *t.d_;
  for (intp c = 0; c < n_children; c++) out[c] = 0;
  if (t.nb() == 0) return;
  RunSplitKernel(d, splits, n_splits);
  t.child_.Zero(static_cast<size_t>(n_children));
  ChildSquaresKernel<<<dim3(Blocks(t.nb())), dim3(kBlock)>>>(t.nb(), t.q2_.ptr, t.weighted_ ? d.qw_.ptr : nullptr,
                                                            d.node_of_.ptr, first_child, t.child_.ptr);
  Check(gpuGetLastError(), "child sum kernel launch");
  std::memcpy(out, d.staging_.Fetch(t.child_.ptr, static_cast<size_t>(n_children)),
              static_cast<size_t>(n_children) * sizeof(std::int64_t));
}

struct MakeGpuTrainer {
  std::unique_ptr<DeviceTrainer>* out;
  GpuHistDevice* device;
  intp n;
  const Targets* targets;
  const double* w;
  const double* params;
  HostGradient host_gradient;
  template <class Row>
  void operator()(const Row& row) {
    *out = std::make_unique<GpuRowTrainer<Row>>(row, device, n, *targets, w, params, std::move(host_gradient));
  }
};

// Every pair in the table of dist/rows.h runs on the device.
std::unique_ptr<DeviceTrainer> GpuHistDevice::NewTrainer(const KernelSpec& spec, intp n, const Targets& targets,
                                                         const double* w, const double* params,
                                                         HostGradient host_gradient, HostScoreSum) {
  if (n <= 0 || n != n_total_ || n >= (1ll << 31)) return nullptr;
  if (targets.y_dim != (spec.dist == "MVN" ? spec.size : 1)) return nullptr;
  std::unique_ptr<DeviceTrainer> trainer;
  MakeGpuTrainer make{&trainer, this, n, &targets, w, params, std::move(host_gradient)};
  rows::VisitRow<DevMath>(spec, make);
  return trainer;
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
