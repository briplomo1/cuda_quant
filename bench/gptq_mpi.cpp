// Benchmark for Algorithm 2, P4 (MPI). The algorithm itself is in mpi/gptq_mpi.h; this
// file times each step between barriers and reports the slowest and fastest rank. Run from
// the project folder:
//   mpirun -np P ./cmake-build-release/gptq_mpi data/layer14_act.bin [--first K] [--images N]
//              [--stride S] [--act-order] [--design A|B] [--runs R] [--check] [--out FILE]
//   mpirun -np P ./cmake-build-release/gptq_mpi --synthetic D_ROW D N_ROWS [...]
// --design: A = allreduce H and every rank factorizes (default), B = reduce to rank 0,
// rank 0 factorizes and broadcasts U. --check: rank 0 also runs the one-thread version and
// compares. The other options are gptq_cpu's.
#include <cstring>
#include <string>

#include "bench.h"
#include "gptq_mpi.h"

enum Phase { LOCAL_HESSIAN, HESSIAN_COMM, PREPARE, FACTORIZE, SHARE_U, SWEEP, GATHER, NPHASES };
static const char* PHASE_NAMES[NPHASES] = {"local hessian", "hessian comm", "prepare", "factorize",
                                           "share U", "sweep", "gather"};
static const bool IS_COMM[NPHASES] = {false, true, false, false, true, false, true};
static void (*const STEPS[NPHASES])(MpiGptq&) = {step_local_hessian, step_hessian_comm, step_prepare_mpi,
                                                  step_factorize_mpi, step_share_u, step_sweep_mpi,
                                                  step_gather};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, p = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    const char* usage = "usage: gptq_mpi (FILE_act.bin | --synthetic D_ROW D N_ROWS) [--first K] [--images N] "
                        "[--stride S] [--act-order] [--design A|B] [--runs R] [--check] [--out FILE]\n";
    size_t first = 0, images = 0;
    int stride = 0, runs = TIMED_RUNS;
    bool act_order = false, design_b = false, check = false, synthetic = false;
    int syn_rows = 0, syn_d = 0;
    size_t syn_n = 0;
    const char* out = nullptr;
    bool ok = argc >= 2;
    int a = 2;
    if (ok && std::strcmp(argv[1], "--synthetic") == 0) {
        ok = argc >= 5;
        if (ok) {
            synthetic = true;
            syn_rows = std::atoi(argv[2]);
            syn_d = std::atoi(argv[3]);
            syn_n = std::strtoull(argv[4], nullptr, 10);
            ok = syn_rows > 0 && syn_d > 0 && syn_n > 0;
        }
        a = 5;
    }
    for (; ok && a < argc; ++a) {
        if (std::strcmp(argv[a], "--act-order") == 0) act_order = true;
        else if (std::strcmp(argv[a], "--check") == 0) check = true;
        else if (std::strcmp(argv[a], "--design") == 0 && a + 1 < argc) {
            const std::string v = argv[++a];
            ok = v == "A" || v == "B";
            design_b = v == "B";
        }
        else if (std::strcmp(argv[a], "--first") == 0 && a + 1 < argc) first = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--images") == 0 && a + 1 < argc) images = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--stride") == 0 && a + 1 < argc) stride = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--runs") == 0 && a + 1 < argc) runs = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--out") == 0 && a + 1 < argc) out = argv[++a];
        else ok = false;
    }
    if (!ok || runs < 1) {
        if (rank == 0) std::fprintf(stderr, "%s", usage);
        MPI_Finalize();
        return 2;
    }

    // 1. Read my images and all the weights (at most 64 x 576 floats). I/O is timed
    // separately from the algorithm.
    MpiGptq c;
    c.rank = rank;
    c.p = p;
    c.design_b = design_b;
    Gptq& g = c.g;
    Slice slice;
    std::vector<float> W;
    std::vector<int> w_dims;
    std::string w_path;
    size_t n_images = 0; // all ranks together
    MPI_Barrier(MPI_COMM_WORLD);
    double t_read = MPI_Wtime();
    if (synthetic) {
        g.L = synthetic_layer(syn_rows, syn_d);
        W = synthetic_w(syn_rows, syn_d);
        w_dims = {syn_rows, syn_d};
        n_images = syn_n;
        share(syn_n, rank, p, g.first_row, g.images);
    } else {
        w_path = argv[1];
        const std::string suffix = "_act.bin";
        if (w_path.size() < suffix.size() || w_path.compare(w_path.size() - suffix.size(), suffix.size(), suffix) != 0) {
            if (rank == 0) std::fprintf(stderr, "FILE must end in _act.bin\n");
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
        w_path.replace(w_path.size() - suffix.size(), suffix.size(), "_w.bin");
        w_dims = read_dims(w_path.c_str());
        g.L = layer_shape(read_dims(argv[1]), w_dims, stride);
        slice = read_slice(argv[1], first, images, rank, p);
        size_t w_count = 0;
        W = read_tensor(w_path.c_str(), 0, 0, w_count);
        g.act = slice.x.data();
        g.images = slice.my_images;
        n_images = slice.images;
    }
    t_read = MPI_Wtime() - t_read;
    MPI_Allreduce(MPI_IN_PLACE, &t_read, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    const int d = g.L.d;
    c.d_row = g.L.d_row;
    size_t my_rows = 0;
    share(c.d_row, rank, p, c.row0, my_rows);
    g.rows = static_cast<int>(my_rows);
    g.W0 = W.data() + c.row0 * d;
    g.act_order = act_order;
    const size_t n_rows = n_images * g.L.rows_per_image();
    if (rank == 0) {
        if (synthetic) std::printf("synthetic: ");
        else std::printf("%s: images %zu .. %zu of %zu, ", argv[1], first, first + n_images - 1, slice.file_images);
        std::printf("%d x %d weights (stride %d), %zu rows of X; %d ranks, design %c%s, "
                    "%zu to %zu weight rows per rank\n", c.d_row, d, g.L.stride, n_rows, p, design_b ? 'B' : 'A',
                    act_order ? ", act-order" : "", c.d_row / static_cast<size_t>(p),
                    (c.d_row + static_cast<size_t>(p) - 1) / p);
    }

    // Per phase: the slowest and fastest rank's time in each timed run, reduced to the
    // median over runs like every other program (see TIMED_RUNS)
    std::vector<double> run_max[NPHASES], run_min[NPHASES];
    std::vector<float> H_orig; // rank 0: the summed Hessian before dead inputs and damping

    // Cold start for every run. The ranks share one L3, so together they write twice its
    // size; each also writes at least twice its own core's L2.
    const size_t flush_bytes = std::max(2 * cpu_cache_bytes(3) / p, 2 * cpu_cache_bytes(2));

    for (int run = 0; run <= runs; ++run) { // run 0 is the warm-up and isn't counted
        flush_cpu_caches(flush_bytes);      // outside the timed part; the first barrier waits for every rank
        double t[NPHASES] = {};
        for (int ph = 0; ph < NPHASES; ++ph) {
            MPI_Barrier(MPI_COMM_WORLD);
            const double start = MPI_Wtime();
            STEPS[ph](c);
            t[ph] = MPI_Wtime() - start;
            if (ph == HESSIAN_COMM && run == runs && rank == 0) { // untimed, for the output error
                H_orig = g.H;
                cpu_symmetrize(H_orig.data(), d);
            }
        }
        double tmax[NPHASES], tmin[NPHASES];
        MPI_Reduce(t, tmax, NPHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(t, tmin, NPHASES, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        if (run == 0) continue;
        for (int ph = 0; ph < NPHASES; ++ph) {
            run_max[ph].push_back(tmax[ph] * 1e3);
            run_min[ph].push_back(tmin[ph] * 1e3);
        }
    }

    if (rank == 0) {
        // RTN with the same scales, and how much each changes the layer's outputs
        const int rows = c.d_row;
        std::vector<int8_t> R(c.Q_all.size());
        cpu_rtn(W.data(), rows, d, c.scale_all.data(), R.data());
        const double eg = output_error(H_orig.data(), d, W.data(), c.Q_all.data(), c.scale_all.data(), rows);
        const double er = output_error(H_orig.data(), d, W.data(), R.data(), c.scale_all.data(), rows);
        const double per = 2.0 * static_cast<double>(n_rows) * rows;
        std::printf("output MSE: GPTQ %.6g, RTN %.6g (GPTQ %.1f%% lower)\n", eg / per, er / per, 100 * (1 - eg / er));

        if (check) {
            // The one-thread version on all the images
            Gptq ref;
            ref.L = g.L;
            ref.W0 = W.data();
            ref.rows = rows;
            ref.act_order = act_order;
            std::vector<float> act;
            if (synthetic) {
                ref.images = syn_n;
            } else {
                size_t file_images = 0;
                act = read_tensor(argv[1], first, n_images, file_images);
                ref.act = act.data();
                ref.images = n_images;
            }
            step_hessian(ref);
            std::vector<float> H_ref = ref.H;
            cpu_symmetrize(H_ref.data(), d);
            step_prepare(ref);
            step_factorize(ref);
            step_sweep(ref);
            size_t differ = 0;
            for (size_t i = 0; i < ref.Q.size(); ++i) differ += ref.Q[i] != c.Q_all[i];
            float h_diff = 0, h_max = 0;
            for (size_t i = 0; i < H_ref.size(); ++i) {
                h_diff = std::max(h_diff, std::fabs(H_ref[i] - H_orig[i]));
                h_max = std::max(h_max, std::fabs(H_ref[i]));
            }
            const double e1 = output_error(H_ref.data(), d, W.data(), ref.Q.data(), ref.scale.data(), rows);
            std::printf("check: H differs from the one-thread H by at most %.3g of its largest value\n",
                        h_max > 0 ? h_diff / h_max : 0.0);
            std::printf("check: Q differs from the one-thread Q in %zu of %zu weights; one-thread output MSE %.6g\n",
                        differ, ref.Q.size(), e1 / per);
        }
        std::printf("result: d_row %d d %d n_rows %zu act_order %d err_gptq %.6g err_rtn %.6g\n", rows, d, n_rows,
                    act_order, eg / per, er / per);

        double phase_max[NPHASES], phase_min[NPHASES];
        for (int ph = 0; ph < NPHASES; ++ph) {
            phase_max[ph] = median(run_max[ph]);
            phase_min[ph] = median(run_min[ph]);
        }
        std::printf("\ntiming: median of %d runs after 1 warm-up, caches flushed before each (%zu KB per rank); "
                    "read %.3f ms (I/O, not counted)\n", runs, flush_bytes >> 10, t_read * 1e3);
        std::printf("  %-14s %-6s %11s %11s\n", "phase", "kind", "slowest ms", "fastest ms");
        double comp = 0, comm = 0;
        for (int ph = 0; ph < NPHASES; ++ph) {
            std::printf("  %-14s %-6s %11.4f %11.4f\n", PHASE_NAMES[ph], IS_COMM[ph] ? "comm" : "comp",
                        phase_max[ph], phase_min[ph]);
            (IS_COMM[ph] ? comm : comp) += phase_max[ph];
        }
        std::printf("  computation %.4f ms, communication %.4f ms, total %.4f ms\n", comp, comm, comp + comm);
        // One line for scripts: ranks, design (0 = A, 1 = B), then the slowest rank's ms per phase
        std::printf("mpi_ms: p %d design_b %d", p, design_b);
        for (int ph = 0; ph < NPHASES; ++ph) {
            std::string name = PHASE_NAMES[ph];
            for (char& ch : name) if (ch == ' ') ch = '_';
            std::printf(" %s %.5f", name.c_str(), phase_max[ph]);
        }
        std::printf(" comp %.5f comm %.5f total %.5f\n", comp, comm, comp + comm);

        if (out) {
            const std::vector<float> wq = dequantize(c.Q_all.data(), c.scale_all.data(), rows, d);
            write_tensor(out, w_dims, wq.data());
            std::printf("wrote %s\n", out);
        }
    }
    MPI_Finalize();
    return 0;
}
