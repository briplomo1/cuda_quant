// Benchmark for Algorithm 2's one-thread version: GPTQ on one layer, compared with plain
// rounding (RTN), each step timed. This is T(1) for P3 and P4. Run from the project folder:
//   ./cmake-build-release/gptq_cpu data/layer14_act.bin [--first K] [--images N]
//                                  [--stride S] [--act-order] [--runs R] [--out FILE]
//   ./cmake-build-release/gptq_cpu --synthetic D_ROW D N_ROWS [--act-order] [--runs R]
// The weights come from the matching layerNN_w.bin. --stride: 0 = ResNet-20's (default).
// --synthetic: random X and W of that shape, for the scaling runs. --out: the quantized
// weights (Q * scale) in layerNN_w.bin's format. --runs: default TIMED_RUNS (20).
#include <cstring>
#include <string>

#include "bench.h"
#include "gptq_cpu.h"

// Part 0's worked example: H = [[2, 1], [1, 2]], w = [0.6, 0.6], step 1. GPTQ must give
// [1, 0] with output error 0.56, against RTN's [1, 1] and 0.96.
static bool worked_example() {
    std::vector<float> H = {2, 1, 1, 2}, U = H, W = {0.6f, 0.6f}, E(BLOCK);
    const float scale = 1.0f;
    int8_t Q[2], R[2];
    cpu_factorize(U.data(), 2);
    std::vector<float> w = W;
    cpu_gptq(w.data(), 1, 2, U.data(), &scale, Q, E.data());
    cpu_rtn(W.data(), 1, 2, &scale, R);
    const double eg = output_error(H.data(), 2, W.data(), Q, &scale, 1);
    const double er = output_error(H.data(), 2, W.data(), R, &scale, 1);
    std::printf("check: worked example GPTQ [%d, %d] error %.2f, RTN [%d, %d] error %.2f\n",
                Q[0], Q[1], eg, R[0], R[1], er);
    return Q[0] == 1 && Q[1] == 0 && std::fabs(eg - 0.56) < 1e-4 && std::fabs(er - 0.96) < 1e-4;
}

int main(int argc, char** argv) {
    const char* usage = "usage: gptq_cpu (FILE_act.bin | --synthetic D_ROW D N_ROWS) [--first K] [--images N] "
                        "[--stride S] [--act-order] [--runs R] [--out FILE]\n";
    if (argc < 2) { std::fprintf(stderr, "%s", usage); return 2; }
    size_t first = 0, images = 0;
    int stride = 0, runs = TIMED_RUNS;
    bool act_order = false, synthetic = false;
    int syn_rows = 0, syn_d = 0;
    size_t syn_n = 0;
    const char* out = nullptr;
    int a = 1;
    if (std::strcmp(argv[1], "--synthetic") == 0 && argc >= 5) {
        synthetic = true;
        syn_rows = std::atoi(argv[2]);
        syn_d = std::atoi(argv[3]);
        syn_n = std::strtoull(argv[4], nullptr, 10);
        a = 5;
    } else {
        a = 2;
    }
    bool ok = !synthetic || (syn_rows > 0 && syn_d > 0 && syn_n > 0);
    for (; ok && a < argc; ++a) {
        if (std::strcmp(argv[a], "--act-order") == 0) act_order = true;
        else if (std::strcmp(argv[a], "--first") == 0 && a + 1 < argc) first = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--images") == 0 && a + 1 < argc) images = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--stride") == 0 && a + 1 < argc) stride = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--runs") == 0 && a + 1 < argc) runs = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--out") == 0 && a + 1 < argc) out = argv[++a];
        else ok = false;
    }
    if (!ok || runs < 1) { std::fprintf(stderr, "%s", usage); return 2; }

    if (!worked_example()) { std::fprintf(stderr, "worked example failed\n"); return 1; }

    // The layer
    Gptq g;
    std::vector<float> act, W;
    std::vector<int> w_dims;
    if (synthetic) {
        g.L = synthetic_layer(syn_rows, syn_d);
        W = synthetic_w(syn_rows, syn_d);
        w_dims = {syn_rows, syn_d};
        g.images = syn_n;
        std::printf("synthetic: %d x %d weights, %zu rows of X\n", syn_rows, syn_d, syn_n);
    } else {
        std::string w_path = argv[1];
        const std::string suffix = "_act.bin";
        if (w_path.size() < suffix.size() || w_path.compare(w_path.size() - suffix.size(), suffix.size(), suffix) != 0) {
            std::fprintf(stderr, "FILE must end in _act.bin\n");
            return 2;
        }
        w_path.replace(w_path.size() - suffix.size(), suffix.size(), "_w.bin");
        w_dims = read_dims(w_path.c_str());
        g.L = layer_shape(read_dims(argv[1]), w_dims, stride);
        size_t file_images = 0, w_count = 0;
        act = read_tensor(argv[1], first, images, file_images);
        W = read_tensor(w_path.c_str(), 0, 0, w_count);
        g.act = act.data();
        g.images = act.size() / g.L.per_image();
        std::printf("%s: images %zu .. %zu of %zu, %d x %d weights (stride %d), %zu rows of X\n", argv[1], first,
                    first + g.images - 1, file_images, g.L.d_row, g.L.d, g.L.stride,
                    g.images * g.L.rows_per_image());
    }
    g.W0 = W.data();
    g.rows = g.L.d_row;
    g.act_order = act_order;
    const int d = g.L.d, rows = g.rows;
    const size_t n_rows = g.images * g.L.rows_per_image();

    // GPTQ, timed
    std::vector<float> H_orig;
    double ms[GPTQ_STEPS];
    gptq_cpu_pipeline(g, runs, H_orig, ms);

    // RTN with the same scales, and how much each changes the layer's outputs
    std::vector<int8_t> R(g.Q.size());
    cpu_rtn(W.data(), rows, d, g.scale.data(), R.data());
    const double eg = output_error(H_orig.data(), d, W.data(), g.Q.data(), g.scale.data(), rows);
    const double er = output_error(H_orig.data(), d, W.data(), R.data(), g.scale.data(), rows);
    size_t dead = 0, differ = 0;
    for (const char x : g.dead) dead += x;
    for (size_t i = 0; i < R.size(); ++i) differ += R[i] != g.Q[i];
    // Per output value: e^T H e = 2 ||X e||^2, so divide by 2 n_rows d_row
    const double per = 2.0 * static_cast<double>(n_rows) * rows;
    std::printf("dead inputs: %zu of %d; GPTQ rounds %zu of %zu weights differently from RTN\n", dead, d, differ,
                R.size());
    std::printf("output MSE: GPTQ %.6g, RTN %.6g (GPTQ %.1f%% lower)\n", eg / per, er / per, 100 * (1 - eg / er));
    std::printf("result: d_row %d d %d n_rows %zu act_order %d err_gptq %.6g err_rtn %.6g\n", rows, d, n_rows,
                act_order, eg / per, er / per);

    std::printf("\ntiming: median of %d runs after 1 warm-up, caches flushed before each run\n", runs);
    double total = 0;
    for (int s = 0; s < GPTQ_STEPS; ++s) {
        std::printf("  %-10s %10.3f ms\n", GPTQ_STEP_NAMES[s], ms[s]);
        total += ms[s];
    }
    std::printf("  %-10s %10.3f ms\n", "total", total);
    std::printf("cpu_ms:");
    for (int s = 0; s < GPTQ_STEPS; ++s) std::printf(" %s %.4f", GPTQ_STEP_NAMES[s], ms[s]);
    std::printf(" total %.4f\n", total);

    if (out) {
        const std::vector<float> wq = dequantize(g.Q.data(), g.scale.data(), rows, d);
        write_tensor(out, w_dims, wq.data());
        std::printf("wrote %s\n", out);
    }
    return 0;
}
