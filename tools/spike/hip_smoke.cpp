// Phase 0 hardware check: can this GPU run a HIP kernel with atomic adds?
// Builds a histogram of 1e6 bytes on the device and compares with the host.
// Build: /opt/rocm/bin/hipcc -O2 hip_smoke.cpp -o hip_smoke
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void hist_kernel(const unsigned char* bins, const float* grad, int n, float* hist_sum,
                            unsigned int* hist_cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    atomicAdd(&hist_sum[bins[i]], grad[i]);
    atomicAdd(&hist_cnt[bins[i]], 1u);
  }
}

__global__ void double_kernel(const double* x, int n, double* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = exp(x[i]) * 0.5 + log(x[i] + 2.0);
}

#define CHECK(call)                                                        \
  do {                                                                     \
    hipError_t e = (call);                                                 \
    if (e != hipSuccess) {                                                 \
      std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); \
      return 1;                                                            \
    }                                                                      \
  } while (0)

int main() {
  int count = 0;
  CHECK(hipGetDeviceCount(&count));
  std::printf("devices: %d\n", count);
  if (count == 0) return 2;
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device 0: %s, %zu MiB, arch %s\n", prop.name, prop.totalGlobalMem >> 20, prop.gcnArchName);

  const int n = 1000000;
  std::vector<unsigned char> bins(n);
  std::vector<float> grad(n);
  std::vector<double> xs(n), expect(n);
  unsigned s = 12345;
  for (int i = 0; i < n; i++) {
    s = s * 1664525u + 1013904223u;
    bins[i] = static_cast<unsigned char>(s >> 24);
    grad[i] = static_cast<float>((s >> 8) & 0xff) / 16.0f;  // exactly representable sums
    xs[i] = static_cast<double>((s >> 4) & 0xfff) / 4096.0;
  }
  std::vector<double> host_sum(256, 0.0);
  std::vector<unsigned> host_cnt(256, 0);
  for (int i = 0; i < n; i++) {
    host_sum[bins[i]] += grad[i];
    host_cnt[bins[i]]++;
  }

  unsigned char* d_bins;
  float *d_grad, *d_sum;
  unsigned int* d_cnt;
  double *d_x, *d_out;
  CHECK(hipMalloc(&d_bins, n));
  CHECK(hipMalloc(&d_grad, n * sizeof(float)));
  CHECK(hipMalloc(&d_sum, 256 * sizeof(float)));
  CHECK(hipMalloc(&d_cnt, 256 * sizeof(unsigned)));
  CHECK(hipMalloc(&d_x, n * sizeof(double)));
  CHECK(hipMalloc(&d_out, n * sizeof(double)));
  CHECK(hipMemcpy(d_bins, bins.data(), n, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(d_grad, grad.data(), n * sizeof(float), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(d_x, xs.data(), n * sizeof(double), hipMemcpyHostToDevice));
  CHECK(hipMemset(d_sum, 0, 256 * sizeof(float)));
  CHECK(hipMemset(d_cnt, 0, 256 * sizeof(unsigned)));

  const int block = 256;
  hipLaunchKernelGGL(hist_kernel, dim3((n + block - 1) / block), dim3(block), 0, 0, d_bins, d_grad, n, d_sum, d_cnt);
  CHECK(hipGetLastError());
  hipLaunchKernelGGL(double_kernel, dim3((n + block - 1) / block), dim3(block), 0, 0, d_x, n, d_out);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());

  std::vector<float> sum(256);
  std::vector<unsigned> cnt(256);
  std::vector<double> out(n);
  CHECK(hipMemcpy(sum.data(), d_sum, 256 * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(cnt.data(), d_cnt, 256 * sizeof(unsigned), hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(out.data(), d_out, n * sizeof(double), hipMemcpyDeviceToHost));

  int bad_cnt = 0, bad_sum = 0, bad_dbl = 0;
  for (int b = 0; b < 256; b++) {
    if (cnt[b] != host_cnt[b]) bad_cnt++;
    if (static_cast<double>(sum[b]) != host_sum[b]) bad_sum++;
  }
  double max_rel = 0.0;
  for (int i = 0; i < n; i++) {
    double e = std::exp(xs[i]) * 0.5 + std::log(xs[i] + 2.0);
    double rel = std::fabs(out[i] - e) / std::fabs(e);
    if (rel > max_rel) max_rel = rel;
    if (rel > 1e-12) bad_dbl++;
  }
  std::printf("histogram: %d bins with wrong count, %d with wrong sum (of 256)\n", bad_cnt, bad_sum);
  std::printf("float64 kernel: %d of %d values off by more than 1e-12 (max rel err %.3g)\n", bad_dbl, n, max_rel);
  std::printf(bad_cnt == 0 && bad_sum == 0 && bad_dbl == 0 ? "HIP SMOKE TEST PASSED\n" : "HIP SMOKE TEST FAILED\n");
  return (bad_cnt == 0 && bad_sum == 0 && bad_dbl == 0) ? 0 : 3;
}
