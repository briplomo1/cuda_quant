// P1's one-thread CPU baseline, T(1): the whole algorithm from calib_common.h on one
// thread, every output kept for the checks, each step timed (median ms of `runs` runs after
// one warm-up, caches flushed before each). Defined in calib_cpu.cpp, compiled by the host
// compiler: built through nvcc, the same loops ran up to 2x slower, which made T(1) unfair.
#pragma once

#include "calib_common.h"

struct CpuResult {
    float max = 0.0f;
    std::vector<unsigned> hist;
    std::vector<float> smooth, mse, kl;
    int best_mse = 0, best_kl = 0;
    std::vector<int> pbins;
    double ms[8] = {}; // absmax, histogram, smooth, mse, argmin_mse, kl, argmin_kl, percentile
};
CpuResult cpu_pipeline(const float* x, size_t n, const std::vector<float>& weights,
                       const std::vector<double>& qs, int runs);
