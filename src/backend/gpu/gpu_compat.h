// One source for CUDA and ROCm/HIP: the few runtime calls the GPU backend makes,
// under names that do not depend on the vendor.
#pragma once

#if defined(NGB_USE_HIP)
#include <hip/hip_runtime.h>
#define NGB_GPU_NAME "rocm"
using gpuError_t = hipError_t;
#define gpuSuccess hipSuccess
#define gpuGetErrorString hipGetErrorString
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuSetDevice hipSetDevice
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
#define gpuMemset hipMemsetAsync
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuHostAlloc(p, n) hipHostMalloc(p, n, 0)
#define gpuHostFree hipHostFree
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuGetLastError hipGetLastError
#elif defined(NGB_USE_CUDA)
#include <cuda_runtime.h>
#define NGB_GPU_NAME "cuda"
using gpuError_t = cudaError_t;
#define gpuSuccess cudaSuccess
#define gpuGetErrorString cudaGetErrorString
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuSetDevice cudaSetDevice
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
#define gpuMemset cudaMemsetAsync
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuHostAlloc(p, n) cudaMallocHost(p, n)
#define gpuHostFree cudaFreeHost
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuGetLastError cudaGetLastError
#else
#error "gpu_compat.h needs NGB_USE_CUDA or NGB_USE_HIP"
#endif
