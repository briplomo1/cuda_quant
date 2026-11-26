// P1's one-thread baseline, T(1). Compiled by the host compiler, not nvcc, so it gets the
// same code as P2 with one rank.
#include "bench.h"
#include "calib_cpu.h"

CpuResult cpu_pipeline(const float* x, size_t n, const std::vector<float>& weights,
                       const std::vector<double>& qs, int runs) {
    CpuResult r;
    std::vector<double> step_ms[8]; // one entry per timed run
    const size_t flush_bytes = 2 * cpu_cache_bytes(3); // twice the L3, as on the GPU
    for (int run = 0; run <= runs; ++run) { // run 0 is a warm-up, as on the GPU
        flush_cpu_caches(flush_bytes);       // start cold, outside the timed part
        double t = now();
        auto lap = [&](int s) {
            const double t2 = now();
            if (run > 0) step_ms[s].push_back((t2 - t) * 1e3);
            t = t2;
        };
        r.max = cpu_absmax(x, n);                                lap(0);
        r.hist = cpu_histogram(x, n, NBINS / r.max);             lap(1);
        r.smooth = cpu_smooth(r.hist, weights);                  lap(2);
        r.mse = cpu_mse(r.smooth, r.max / NBINS, n);             lap(3);
        r.best_mse = cpu_argmin(r.mse);                          lap(4);
        r.kl = cpu_kl(r.smooth);                                 lap(5);
        r.best_kl = cpu_argmin(r.kl);                            lap(6);
        r.pbins = cpu_percentile(r.hist, n, qs);                 lap(7);
    }
    for (int s = 0; s < 8; ++s) r.ms[s] = median(step_ms[s]);
    return r;
}
