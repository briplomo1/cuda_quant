// Benchmark and checks for Algorithm 1, P1 (CUDA). The algorithm itself is in
// cuda/calib_kernels.cuh; this file times its steps, times the histogram variants, runs the
// one-thread baseline and checks every GPU result against it. Run from the project folder:
//   ./cmake-build-release/calib data/layer01_act.bin [--radius R] [--first K] [--images N]
//                                                     [--grid G] [--no-cpu] [--pageable]
// --radius: smoothing, 0 = off (default). --first, --images: calibrate on images K .. K + N - 1.
// --grid: blocks for absmax and histogram (default: fill every SM once).
// --no-cpu: skip the one-thread version and the checks.
#include <cstring>

#include "bench.h"
#include "calib_cpu.h"
#include "calib_kernels.cuh"

int main(int argc, char** argv) {
    const char* usage = "usage: calib FILE [--radius R] [--first K] [--images N] [--grid G] [--no-cpu] [--pageable]\n";
    if (argc < 2) { std::fprintf(stderr, "%s", usage); return 2; }
    bool pinned = true;
    bool run_cpu = true;              // the one-thread version: T(1) and the checks
    int radius = 0;                   // smoothing, 0 = off
    int grid = 0;                     // blocks for absmax and histogram, 0 = fill every SM once
    size_t first = 0, images = 0;     // images = 0: every image from first on
    for (int a = 2; a < argc; ++a) {
        if (std::strcmp(argv[a], "--pageable") == 0) pinned = false;
        else if (std::strcmp(argv[a], "--no-cpu") == 0) run_cpu = false;
        else if (std::strcmp(argv[a], "--grid") == 0 && a + 1 < argc) grid = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--radius") == 0 && a + 1 < argc) radius = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--first") == 0 && a + 1 < argc) first = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--images") == 0 && a + 1 < argc) images = std::strtoull(argv[++a], nullptr, 10);
        else { std::fprintf(stderr, "%s", usage); return 2; }
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("%s: %d SMs, shared memory %zu KB (opt-in %zu KB)\n", prop.name,
                prop.multiProcessorCount, prop.sharedMemPerBlock / 1024,
                prop.sharedMemPerBlockOptin / 1024);

    // Read activations tensors from file
    size_t file_images = 0;
    std::vector<float> act = read_tensor(argv[1], first, images, file_images);
    const size_t n = act.size();
    const size_t bytes = n * sizeof(float);
    const size_t used = images ? images : file_images - first;
    std::printf("%s: images %zu .. %zu of %zu, %zu values, smoothing radius %d\n", argv[1], first,
                first + used - 1, file_images, n, radius);

    // Settings
    if (grid <= 0) grid = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 256); // fills every SM once, 660 here
    std::printf("grid %d blocks of 256 for absmax and histogram\n", grid);
    const std::vector<float> weights = gaussian_weights(radius);
    const std::vector<double>& qs = PERCENTILES;
    constexpr int GPU_RUNS = TIMED_RUNS; // timed runs after one warm-up; the median is reported
    const int CPU_RUNS = run_cpu ? TIMED_RUNS : 0;

    // GPU memory is set up before timing
    float* d_tensor = nullptr;
    unsigned* d_hist_global = nullptr; // variant: global atomics only
    unsigned* d_hist_plain = nullptr;  // variant: shared, no zero trick
    cudaMalloc(&d_tensor, bytes);
    GpuCalib c = gpu_calib_alloc(d_tensor, n, grid, radius, weights, qs);
    // Keep this order: the global-atomics time depends on where its 2,048 counters land
    // (which L2 slices serve them). Allocated before c's buffers, it ran 1.93 ms instead of 1.61.
    cudaMalloc(&d_hist_global, NBINS * sizeof(unsigned));
    cudaMalloc(&d_hist_plain, NBINS * sizeof(unsigned));
    // Writing a buffer twice the L2 size before each run pushes the tensor out of the
    // cache. Without it, runs after the first read x from L2 and look faster than memory allows.
    const size_t flush_bytes = 2 * static_cast<size_t>(prop.l2CacheSize);
    void* d_flush = nullptr;
    cudaMalloc(&d_flush, flush_bytes);
    cuda_check("cudaMalloc");
    std::printf("caches flushed before every run: GPU L2 %d MB, CPU L3 %zu MB\n", prop.l2CacheSize >> 20,
                cpu_cache_bytes(3) >> 20);

    // Pin act in place so the GPU copies straight from it. Pinning costs time once;
    // compare pin + copy against a --pageable run to see whether it pays off.
    double start = now();
    if (pinned) cudaHostRegister(act.data(), bytes, cudaHostRegisterDefault);
    const double pin_time = now() - start;

    // Copy tensor to gpu
    start = now();
    cudaMemcpy(d_tensor, act.data(), bytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    const double copy_time = now() - start;
    cuda_check("move tensors");
    std::printf("upload %.1f MB %s: pin %.6f s, copy %.6f s (%.1f GB/s)\n", bytes / 1e6,
                pinned ? "pinned" : "pageable", pin_time, copy_time, bytes / copy_time / 1e9);

    // GPU pipeline. Events are timestamps the GPU records itself, so ev[s] to ev[s + 1]
    // is the GPU time of step s with no CPU overhead mixed in.
    constexpr int NSTEPS = 8;
    const char* step_names[NSTEPS] = {"absmax", "histogram", "smooth", "mse", "argmin_mse",
                                      "kl", "argmin_kl", "percentile"};
    cudaEvent_t ev[NSTEPS + 1];
    for (cudaEvent_t& e : ev) cudaEventCreate(&e);
    std::vector<double> gpu_runs[NSTEPS]; // one entry per timed run
    void (*steps[NSTEPS])(GpuCalib&) = {step_absmax, step_histogram, step_smooth, step_mse,
                                        step_argmin_mse, step_kl, step_argmin_kl, step_percentile};

    for (int run = 0; run <= GPU_RUNS; ++run) { // run 0 is for warmup only
        cudaMemset(d_flush, run, flush_bytes);  // start cold, outside the timed part
        cudaEventRecord(ev[0]);
        for (int s = 0; s < NSTEPS; ++s) {
            steps[s](c);
            cudaEventRecord(ev[s + 1]);
        }

        // Wait for the last event, then read the gaps between events
        cudaEventSynchronize(ev[NSTEPS]);
        cuda_check("GPU pipeline");
        if (run == 0) continue;
        for (int s = 0; s < NSTEPS; ++s) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[s], ev[s + 1]);
            gpu_runs[s].push_back(ms);
        }
    }
    double gpu_ms[NSTEPS];
    for (int s = 0; s < NSTEPS; ++s) gpu_ms[s] = median(gpu_runs[s]);

    // Histogram variants for the contention comparison, timed the same way but not part
    // of the pipeline. Each includes clearing its output.
    std::vector<double> variant_runs[3]; // global atomics, shared, shared + zero trick
    for (int run = 0; run <= GPU_RUNS; ++run) {
        // Variant v is timed from ev[2v] to ev[2v + 1]; the flushes between pairs aren't timed
        cudaMemset(d_flush, run, flush_bytes);
        cudaEventRecord(ev[0]);
        cudaMemset(d_hist_global, 0, NBINS * sizeof(unsigned));
        hist_global_kernel<<<grid, 256>>>(d_tensor, n, c.bins_per_unit, d_hist_global);
        cudaEventRecord(ev[1]);
        cudaMemset(d_flush, run, flush_bytes);
        cudaEventRecord(ev[2]);
        cudaMemset(d_hist_plain, 0, NBINS * sizeof(unsigned));
        hist_kernel<false><<<grid, 256>>>(d_tensor, n, c.bins_per_unit, d_hist_plain);
        cudaEventRecord(ev[3]);
        cudaMemset(d_flush, run, flush_bytes);
        cudaEventRecord(ev[4]);
        step_histogram(c); // the pipeline's own step, same counts as before
        cudaEventRecord(ev[5]);

        cudaEventSynchronize(ev[5]);
        cuda_check("histogram variants");
        if (run == 0) continue;
        for (int v = 0; v < 3; ++v) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev[2 * v], ev[2 * v + 1]);
            variant_runs[v].push_back(ms);
        }
    }
    double variant_ms[3];
    for (int v = 0; v < 3; ++v) variant_ms[v] = median(variant_runs[v]);

    // CPU pipeline: the whole algorithm on one thread, timed per step. It lives in
    // bench/calib_cpu.cpp so the host compiler builds it exactly as it builds P2.
    const CpuResult cpu = run_cpu ? cpu_pipeline(act.data(), n, weights, qs, CPU_RUNS) : CpuResult{};
    const double* cpu_ms = cpu.ms;
    const float cpu_max = cpu.max;
    const std::vector<unsigned>& cpu_hist = cpu.hist;
    const std::vector<float>& cpu_sm = cpu.smooth;
    const std::vector<float>& cpu_mse_score = cpu.mse;
    const std::vector<float>& cpu_kl_score = cpu.kl;
    const int cpu_best_mse = cpu.best_mse, cpu_best_kl = cpu.best_kl;
    const std::vector<int>& cpu_pbins = cpu.pbins;

    // Copy the GPU results back
    std::vector<unsigned> hist(NBINS), hist_global(NBINS), hist_plain(NBINS);
    std::vector<float> smooth(NBINS), mse(NCANDIDATES), kl(NCANDIDATES);
    int best[2] = {};
    std::vector<int> pbins(c.nq);
    cudaMemcpy(hist.data(), c.d_hist, NBINS * sizeof(unsigned), cudaMemcpyDeviceToHost);
    cudaMemcpy(hist_global.data(), d_hist_global, NBINS * sizeof(unsigned), cudaMemcpyDeviceToHost);
    cudaMemcpy(hist_plain.data(), d_hist_plain, NBINS * sizeof(unsigned), cudaMemcpyDeviceToHost);
    cudaMemcpy(smooth.data(), c.d_smooth, NBINS * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(mse.data(), c.d_mse, NCANDIDATES * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(kl.data(), c.d_kl, NCANDIDATES * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(best, c.d_best, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(pbins.data(), c.d_pbins, c.nq * sizeof(int), cudaMemcpyDeviceToHost);
    cuda_check("copy results");

    // Number of entries where GPU and CPU differ by more than abs_tol + rel * |cpu|.
    // Counts must match exactly; float sums are added in a different order, so allow a little.
    auto count_differ = [](const auto& gpu, const auto& cpu, double rel, double abs_tol) {
        int wrong = 0;
        for (size_t k = 0; k < gpu.size(); ++k) {
            const double g = gpu[k], c = cpu[k];
            if (std::fabs(g - c) > abs_tol + rel * std::fabs(c)) wrong++;
        }
        return wrong;
    };
    if (run_cpu) {
        std::printf("\nchecks against the CPU:\n");
        std::printf("  max: GPU %f, CPU %f\n", c.max, cpu_max);
        std::printf("  histogram: %d / %d / %d buckets differ (global / shared / zero trick)\n",
                    count_differ(hist_global, cpu_hist, 0, 0), count_differ(hist_plain, cpu_hist, 0, 0),
                    count_differ(hist, cpu_hist, 0, 0));
        std::printf("  smooth: %d buckets differ\n", count_differ(smooth, cpu_sm, 1e-3, 1e-3));
        std::printf("  mse: %d candidates differ\n", count_differ(mse, cpu_mse_score, 1e-3, 0));
        std::printf("  kl: %d candidates differ\n", count_differ(kl, cpu_kl_score, 1e-3, 1e-5));
        // argmin is checked on the GPU's own scores, since near-ties can rank differently on the CPU's
        std::printf("  argmin: MSE bucket %d (expected %d), KL bucket %d (expected %d)\n",
                    LEVELS + best[0], LEVELS + cpu_argmin(mse), LEVELS + best[1], LEVELS + cpu_argmin(kl));
        std::printf("  percentile: %d of %d buckets differ\n", count_differ(pbins, cpu_pbins, 0, 0), c.nq);
    }

    std::printf("\ncutoffs:\n");
    std::printf("  max: T = %f\n", c.max);
    std::printf("  MSE: bucket %d, T = %f\n", LEVELS + best[0], static_cast<float>(LEVELS + best[0]) * c.width);
    std::printf("  KL: bucket %d, T = %f\n", LEVELS + best[1], (static_cast<float>(LEVELS + best[1]) + 0.5f) * c.width);
    if (run_cpu)
        std::printf("  CPU scores pick: MSE bucket %d, KL bucket %d\n", LEVELS + cpu_best_mse, LEVELS + cpu_best_kl);
    for (int k = 0; k < c.nq; ++k)
        std::printf("  percentile %.4f%%: bucket %d, T = %f\n", qs[k] * 100, pbins[k],
                    static_cast<float>(pbins[k] + 1) * c.width);
    print_result(radius, first, used, c.max, c.width, LEVELS + best[0], LEVELS + best[1], pbins);

    if (run_cpu)
        std::printf("\ntiming: median of %d GPU and %d CPU runs, each after 1 warm-up, caches flushed before each run\n",
                    GPU_RUNS, CPU_RUNS);
    else
        std::printf("\ntiming: median of %d GPU runs after 1 warm-up, caches flushed before each run; CPU skipped (--no-cpu)\n", GPU_RUNS);
    std::printf("  %-12s %10s %10s %9s\n", "step", "GPU ms", "CPU ms", "speedup");
    double gpu_total = 0, cpu_total = 0;
    for (int s = 0; s < NSTEPS; ++s) {
        std::printf("  %-12s %10.4f %10.3f %8.1fx\n", step_names[s], gpu_ms[s], cpu_ms[s],
                    cpu_ms[s] / gpu_ms[s]);
        gpu_total += gpu_ms[s];
        cpu_total += cpu_ms[s];
    }
    std::printf("  %-12s %10.4f %10.3f %8.1fx\n", "total", gpu_total, cpu_total, cpu_total / gpu_total);
    // One line for scripts: GPU ms per step, then the total
    std::printf("gpu_ms:");
    for (int s = 0; s < NSTEPS; ++s) std::printf(" %s %.5f", step_names[s], gpu_ms[s]);
    std::printf(" total %.5f\n", gpu_total);
    if (run_cpu) {
        std::printf("cpu_ms:");
        for (int s = 0; s < NSTEPS; ++s) std::printf(" %s %.4f", step_names[s], cpu_ms[s]);
        std::printf(" total %.4f\n", cpu_total);
    }
    std::printf("  histogram variants (GPU ms): global atomics %.4f, shared %.4f, shared + zero trick %.4f\n",
                variant_ms[0], variant_ms[1], variant_ms[2]);
    std::printf("hist_ms: global %.5f shared %.5f zero_trick %.5f\n", variant_ms[0], variant_ms[1], variant_ms[2]);

    for (cudaEvent_t& e : ev) cudaEventDestroy(e);
    cudaFree(d_tensor);
    cudaFree(d_hist_global);
    cudaFree(d_hist_plain);
    gpu_calib_free(c);
    cudaFree(d_flush);
    if (pinned) cudaHostUnregister(act.data());
    return 0;
}
