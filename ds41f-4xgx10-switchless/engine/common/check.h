// Error checks shared by every part of the engine.
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#ifndef DSGB10_NO_CUDA  // defined by the weight-tools-only build (CMakeLists.txt), which has no CUDA
#include <cuda_runtime.h>
#endif

[[noreturn]] inline void die(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
  std::abort();
}

#ifndef DSGB10_NO_CUDA
#define CUDA_CHECK(x)                                                                     \
  do {                                                                                    \
    cudaError_t e_ = (x);                                                                 \
    if (e_ != cudaSuccess) die("%s:%d: %s: %s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
  } while (0)
#endif
