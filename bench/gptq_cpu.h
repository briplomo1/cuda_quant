// P3's one-thread CPU baseline, T(1): the four steps of gptq_common.h on one thread, each
// timed (median ms of `runs` runs after one warm-up, caches flushed before each).
// Defined in gptq_cpu.cpp so the host compiler builds it, as with calib_cpu.cpp.
#pragma once

#include "gptq_common.h"

constexpr int GPTQ_STEPS = 4;
inline const char* GPTQ_STEP_NAMES[GPTQ_STEPS] = {"hessian", "prepare", "factorize", "sweep"};

// Runs g's steps; g is left holding the last run's results. H_orig gets the full Hessian
// before dead inputs and damping (for output_error), copied outside the timed part.
void gptq_cpu_pipeline(Gptq& g, int runs, std::vector<float>& H_orig, double ms[GPTQ_STEPS]);
