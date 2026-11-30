// P3's one-thread baseline, T(1). Compiled by the host compiler, not nvcc, so it gets the
// same code as P4 with one rank.
#include "bench.h"
#include "gptq_cpu.h"

void gptq_cpu_pipeline(Gptq& g, int runs, std::vector<float>& H_orig, double ms[GPTQ_STEPS]) {
    static void (*const steps[GPTQ_STEPS])(Gptq&) = {step_hessian, step_prepare, step_factorize, step_sweep};
    std::vector<double> step_ms[GPTQ_STEPS]; // one entry per timed run
    const size_t flush_bytes = 2 * cpu_cache_bytes(3); // twice the L3, as on the GPU
    for (int run = 0; run <= runs; ++run) { // run 0 is a warm-up
        flush_cpu_caches(flush_bytes);       // start cold, outside the timed part
        for (int s = 0; s < GPTQ_STEPS; ++s) {
            const double t = now();
            steps[s](g);
            if (run > 0) step_ms[s].push_back((now() - t) * 1e3);
            if (s == 0 && run == runs) { // untimed: the Hessian the output error is measured with
                H_orig = g.H;
                cpu_symmetrize(H_orig.data(), g.L.d);
            }
        }
    }
    for (int s = 0; s < GPTQ_STEPS; ++s) ms[s] = median(step_ms[s]);
}
