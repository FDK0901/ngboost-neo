// Histogram device for NVIDIA (CUDA) and AMD (ROCm/HIP) GPUs: one source, see
// gpu_compat.h. The binned training matrix lives on the device; per tree the
// host sends the fixed-point targets, and per level it gets back the integer
// histograms of the nodes it asked for (tree/hist/hist_device.h).
#include <cmath>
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
  std::unique_ptr<DeviceTrainer> NewTrainer(const std::string& dist, const std::string& score, intp n,
                                            const double* y, const double* w, const double* params) override;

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

void RunHistKernel(GpuHistDevice& d, bool weighted, const std::int32_t* slot_of_node, intp n_nodes,
                   int n_slots, HistInts* out) {
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t total = static_cast<size_t>(n_slots) * static_cast<size_t>(d.n_cols_) * 256;
  d.slot_of_node_.Upload(slot_of_node, static_cast<size_t>(n_nodes));
  d.hg_.Zero(total);
  d.hc_.Zero(total);
  if (weighted) d.hw_.Zero(total);
  if (d.n_rows_ > 0 && d.n_cols_ > 0 && total > 0) {
    dim3 grid(static_cast<unsigned>((d.n_rows_ + kBlock - 1) / kBlock), static_cast<unsigned>(d.n_cols_));
    HistKernel<<<grid, dim3(kBlock)>>>(d.bins_.ptr, d.n_total_, d.has_rows_ ? d.rows_.ptr : nullptr,
                                       static_cast<int>(d.n_rows_), d.cols_.ptr, static_cast<int>(d.n_cols_),
                                       d.node_of_.ptr, d.slot_of_node_.ptr, d.qg_.ptr,
                                       weighted ? d.qw_.ptr : nullptr, d.hg_.ptr,
                                       weighted ? d.hw_.ptr : nullptr, d.hc_.ptr);
    Check(gpuGetLastError(), "histogram kernel launch");
    Check(gpuDeviceSynchronize(), "histogram kernel");
  }
  // The caller zeroed `out`; the device histograms replace it.
  d.hg_.Download(reinterpret_cast<unsigned long long*>(out->g.data()), total);
  d.hc_.Download(reinterpret_cast<unsigned long long*>(out->c.data()), total);
  if (weighted) d.hw_.Download(reinterpret_cast<unsigned long long*>(out->w.data()), total);
}

void RunSplitKernel(GpuHistDevice& d, const HistSplit* splits, intp n_splits) {
  if (n_splits == 0) return;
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
                                      d.missing_left_.ptr, n_nodes);
  Check(gpuGetLastError(), "split kernel launch");
  Check(gpuDeviceSynchronize(), "split kernel");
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

// -log pdf of Normal(loc, exp(log_scale)) at y, with scipy.stats' conventions
// for invalid arguments (the same expression as src/dist/scipy_compat.h).
__device__ inline double NormalNegLogpdf(double y, double loc, double log_scale, double log_c) {
  const double scale = exp(log_scale);
  const double z = (y - loc) / scale;
  if (!(scale > 0.0) || z != z) return nan("");
  if (isinf(z)) return HUGE_VAL;
  return -((-(z * z) / 2.0 - log_c) - log(scale));
}

// out[i] = weight * score of row i at (params - scale * proj). One thread per
// row: the transcendental work is spread over the whole device.
__global__ void NormalScoreKernel(long long n, const double* params, const double* proj, double scale,
                                  const double* y, const double* w, double log_c, double* out) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double loc = params[2 * i], ls = params[2 * i + 1];
  if (proj != nullptr) {
    loc = loc - proj[2 * i] * scale;
    ls = ls - proj[2 * i + 1] * scale;
  }
  const double sc = NormalNegLogpdf(y[i], loc, ls, log_c);
  out[i] = w != nullptr ? sc * w[i] : sc;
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

// Gradient of the log score for (loc, log scale), and its natural form: the
// metric is diag(1 / var, 2), solved as the host's solver does it.
__global__ void NormalGradKernel(long long n, const double* params, const double* y, int natural,
                                 double* grads, int* bad) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double loc = params[2 * i];
  const double scale = exp(params[2 * i + 1]);
  const double var = scale * scale;
  const double d = loc - y[i];
  double g0 = d / var;
  double g1 = 1 - (d * d) / var;
  if (natural) {
    const double a00 = 1 / var;
    if (a00 == 0.0) {
      // singular metric: the pseudo-inverse drops the first direction
      g0 = 0.0;
      g1 = g1 / 2.0;
    } else {
      g1 = g1 - g0 * 0.0;
      g1 = g1 / 2.0;
      g0 = g0 - g1 * 0.0;
      g0 = g0 / a00;
    }
  }
  grads[2 * i] = g0;
  grads[2 * i + 1] = g1;
  if (!isfinite(g0) || !isfinite(g1)) bad[0] = 1;
}

// Per chunk: the largest |w g|, |w| and |w g^2| of gradient column `col`.
__global__ void MaxAbsKernel(long long n, const double* grads, int k, int col, const double* w, double* partial) {
  const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long b = t * kChunk;
  if (b >= n) return;
  const long long e = b + kChunk < n ? b + kChunk : n;
  double m0 = 0.0, m1 = 0.0, m2 = 0.0;
  for (long long i = b; i < e; i++) {
    const double g = grads[i * k + col];
    const double wi = w != nullptr ? w[i] : 1.0;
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
__global__ void QuantiseKernel(long long n, const double* grads, int k, int col, const double* w, int eg, int ew,
                               int e2, long long* qg, long long* qw, long long* q2, std::int32_t* node_of) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double g = grads[i * k + col];
  const double wi = w != nullptr ? w[i] : 1.0;
  const double wg = wi * g;
  qg[i] = llround(ldexp(wg, eg));
  q2[i] = llround(ldexp(wg * g, e2));
  if (w != nullptr) qw[i] = wi == 0.0 ? 0 : llround(ldexp(wi, ew));
  node_of[i] = 0;
}

// Per chunk: the totals over rows with non-zero weight.
__global__ void QuantTotalsKernel(long long n, const double* w, const long long* qg, const long long* qw,
                                  const long long* q2, long long* partial) {
  const long long t = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long b = t * kChunk;
  if (b >= n) return;
  const long long e = b + kChunk < n ? b + kChunk : n;
  long long sg = 0, sw = 0, cnt = 0, s2 = 0;
  for (long long i = b; i < e; i++) {
    if (w != nullptr && w[i] == 0.0) continue;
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

class GpuTrainer final : public DeviceTrainer {
 public:
  GpuTrainer(GpuHistDevice* device, intp n, const double* y, const double* w, const double* params)
      : d_(device), n_(n), weighted_(w != nullptr) {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    y_.Upload(y, static_cast<size_t>(n));
    if (weighted_) w_.Upload(w, static_cast<size_t>(n));
    params_.Upload(params, static_cast<size_t>(n) * kK);
    grads_.Zero(static_cast<size_t>(n) * kK);
    proj_.Zero(static_cast<size_t>(n) * kK);
    rows_d_.Reserve(static_cast<size_t>(n));
    partial_d_.Reserve(static_cast<size_t>(Chunks(n)) * 3);
    partial_i_.Reserve(static_cast<size_t>(Chunks(n)) * 4);
    bad_.Reserve(1);
    host_d_.resize(static_cast<size_t>(Chunks(n)) * 3);
    host_i_.resize(static_cast<size_t>(Chunks(n)) * 4);
    if (weighted_) {
      sum_w_ = SumPartials(w, n);  // the host's np.sum(weights)
    } else {
      sum_w_ = static_cast<double>(n);
    }
    log_c_ = std::log(std::sqrt(2 * 3.141592653589793));
  }

  intp n_params() const override { return kK; }

  double TotalScore(double scale) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    if (sum_w_ == 0.0) throw std::runtime_error("Weights sum to zero, can't be normalized");
    const long long chunks = Chunks(n_);
    NormalScoreKernel<<<dim3(Blocks(n_)), dim3(kBlock)>>>(n_, params_.ptr, scale == 0.0 ? nullptr : proj_.ptr, scale,
                                                         y_.ptr, weighted_ ? w_.ptr : nullptr, log_c_, rows_d_.ptr);
    Check(gpuGetLastError(), "score kernel launch");
    ChunkSumKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(n_, rows_d_.ptr, partial_d_.ptr);
    Check(gpuGetLastError(), "sum kernel launch");
    partial_d_.Download(host_d_.data(), static_cast<size_t>(chunks));
    return SumPartials(host_d_.data(), chunks) / sum_w_;
  }

  bool Gradients(bool natural) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    bad_.Zero(1);
    NormalGradKernel<<<dim3(Blocks(n_)), dim3(kBlock)>>>(n_, params_.ptr, y_.ptr, natural ? 1 : 0, grads_.ptr,
                                                         bad_.ptr);
    Check(gpuGetLastError(), "gradient kernel launch");
    int bad = 0;
    bad_.Download(&bad, 1);
    return bad == 0;
  }

  std::unique_ptr<HistSession> TreeSession(intp j) override {
    return std::make_unique<GpuTrainerSession>(this, j);
  }

  void SetProjection(intp j, const double* node_values, intp n_nodes) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    values_.Upload(node_values, static_cast<size_t>(n_nodes));
    ProjectionKernel<<<dim3(Blocks(n_)), dim3(kBlock)>>>(n_, kK, static_cast<int>(j), d_->node_of_.ptr, values_.ptr,
                                                         proj_.ptr);
    Check(gpuGetLastError(), "projection kernel launch");
    Check(gpuDeviceSynchronize(), "projection kernel");
  }

  double MeanRowNorm(int which) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const long long chunks = Chunks(n_);
    RowNormKernel<<<dim3(Blocks(n_)), dim3(kBlock)>>>(n_, kK, which == 0 ? grads_.ptr : proj_.ptr, rows_d_.ptr);
    Check(gpuGetLastError(), "norm kernel launch");
    ChunkSumKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(n_, rows_d_.ptr, partial_d_.ptr);
    Check(gpuGetLastError(), "sum kernel launch");
    partial_d_.Download(host_d_.data(), static_cast<size_t>(chunks));
    return SumPartials(host_d_.data(), chunks) / static_cast<double>(n_);
  }

  void Step(double step) override {
    Check(gpuSetDevice(d_->ordinal_), "device selection");
    const long long count = static_cast<long long>(n_) * kK;
    StepKernel<<<dim3(Blocks(count)), dim3(kBlock)>>>(count, step, proj_.ptr, params_.ptr);
    Check(gpuGetLastError(), "step kernel launch");
    Check(gpuDeviceSynchronize(), "step kernel");
  }

  static constexpr int kK = 2;  // Normal: loc and log scale
  GpuHistDevice* d_;
  long long n_;
  bool weighted_;
  double sum_w_ = 0.0, log_c_ = 0.0;
  DeviceArray<double> y_, w_, params_, grads_, proj_, rows_d_, partial_d_, values_;
  DeviceArray<long long> partial_i_, q2_;
  DeviceArray<unsigned long long> child_;
  DeviceArray<int> bad_;
  std::vector<double> host_d_;
  std::vector<long long> host_i_;
};

bool GpuTrainerSession::device_weighted() const { return t_->weighted_; }

void GpuTrainerSession::MaxAbs(double* max_wg, double* max_w, double* max_2) {
  GpuTrainer& t = *t_;
  Check(gpuSetDevice(t.d_->ordinal_), "device selection");
  const long long chunks = Chunks(t.n_);
  MaxAbsKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(t.n_, t.grads_.ptr, GpuTrainer::kK, static_cast<int>(col_),
                                                      t.weighted_ ? t.w_.ptr : nullptr, t.partial_d_.ptr);
  Check(gpuGetLastError(), "max kernel launch");
  t.partial_d_.Download(t.host_d_.data(), static_cast<size_t>(chunks) * 3);
  double m0 = 0.0, m1 = 0.0, m2 = 0.0;
  for (long long c = 0; c < chunks; c++) {
    if (t.host_d_[3 * c] > m0) m0 = t.host_d_[3 * c];
    if (t.host_d_[3 * c + 1] > m1) m1 = t.host_d_[3 * c + 1];
    if (t.host_d_[3 * c + 2] > m2) m2 = t.host_d_[3 * c + 2];
  }
  *max_wg = m0;
  *max_w = m1;
  *max_2 = m2;
}

HistSession::Totals GpuTrainerSession::Quantise(int eg, int ew, int e2) {
  GpuTrainer& t = *t_;
  GpuHistDevice& d = *t.d_;
  Check(gpuSetDevice(d.ordinal_), "device selection");
  const size_t n = static_cast<size_t>(t.n_);
  d.qg_.Reserve(n);
  if (t.weighted_) d.qw_.Reserve(n);
  d.node_of_.Reserve(n);
  t.q2_.Reserve(n);
  const long long chunks = Chunks(t.n_);
  QuantiseKernel<<<dim3(Blocks(t.n_)), dim3(kBlock)>>>(t.n_, t.grads_.ptr, GpuTrainer::kK, static_cast<int>(col_),
                                                      t.weighted_ ? t.w_.ptr : nullptr, eg, ew, e2, d.qg_.ptr,
                                                      t.weighted_ ? d.qw_.ptr : nullptr, t.q2_.ptr, d.node_of_.ptr);
  Check(gpuGetLastError(), "quantise kernel launch");
  QuantTotalsKernel<<<dim3(Blocks(chunks)), dim3(kBlock)>>>(t.n_, t.weighted_ ? t.w_.ptr : nullptr, d.qg_.ptr,
                                                           t.weighted_ ? d.qw_.ptr : nullptr, t.q2_.ptr,
                                                           t.partial_i_.ptr);
  Check(gpuGetLastError(), "totals kernel launch");
  t.partial_i_.Download(t.host_i_.data(), static_cast<size_t>(chunks) * 4);
  Totals totals;
  for (long long c = 0; c < chunks; c++) {
    totals.qg += t.host_i_[4 * c];
    totals.qw += t.host_i_[4 * c + 1];
    totals.cnt += t.host_i_[4 * c + 2];
    totals.q2 += t.host_i_[4 * c + 3];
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
  RunSplitKernel(d, splits, n_splits);
  t.child_.Zero(static_cast<size_t>(n_children));
  ChildSquaresKernel<<<dim3(Blocks(t.n_)), dim3(kBlock)>>>(t.n_, t.q2_.ptr, t.weighted_ ? d.qw_.ptr : nullptr,
                                                          d.node_of_.ptr, first_child, t.child_.ptr);
  Check(gpuGetLastError(), "child sum kernel launch");
  t.child_.Download(reinterpret_cast<unsigned long long*>(out), static_cast<size_t>(n_children));
}

std::unique_ptr<DeviceTrainer> GpuHistDevice::NewTrainer(const std::string& dist, const std::string& score, intp n,
                                                         const double* y, const double* w, const double* params) {
  if (dist != "Normal" || score != "LogScore") return nullptr;  // other scores stay on the host
  if (n <= 0 || n != n_total_ || n >= (1ll << 31)) return nullptr;
  return std::make_unique<GpuTrainer>(this, n, y, w, params);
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
