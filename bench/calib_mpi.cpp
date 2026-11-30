// Benchmark for Algorithm 1, P2 (MPI). The algorithm itself is in mpi/calib_mpi.h; this
// file times each step between barriers and reports the slowest and fastest rank. Run from
// the project folder:
//   mpirun -np P ./cmake-build-release/calib_mpi data/layer01_act.bin [--radius R]
//                                                [--first K] [--images N] [--runs R]
// --radius: smoothing, 0 = off (default). --first, --images: calibrate on images K .. K + N - 1.
// --runs: timed runs after one warm-up (default TIMED_RUNS, 20); the median is reported.
// --method mse|kl|both: which search to run (default both), to time each method on its own.
#include <cstring>
#include <string>

#include "bench.h"
#include "calib_mpi.h"

// The steps timed separately, in calib_mpi.h's order. The report splits time into
// computation and communication.
enum Phase { LOCAL_MAX, MAX_ALLREDUCE, LOCAL_HIST, HIST_ALLREDUCE, SMOOTH_PERCENTILE, SEARCH, MINLOC_ALLREDUCE, NPHASES };
static const char* PHASE_NAMES[NPHASES] = {"local max", "max allreduce", "local histogram",
                                           "hist allreduce", "smooth+percentile", "search",
                                           "minloc allreduce"};
static const bool IS_COMM[NPHASES] = {false, true, false, true, false, false, true};
static void (*const STEPS[NPHASES])(MpiCalib&) = {step_local_max, step_max_allreduce, step_local_hist,
                                                   step_hist_allreduce, step_smooth_percentile,
                                                   step_search, step_minloc_allreduce};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, p = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    const char* usage = "usage: calib_mpi FILE [--radius R] [--first K] [--images N] [--runs R] [--method mse|kl|both]\n";
    int radius = 0;               // smoothing, 0 = off
    int runs = TIMED_RUNS;        // timed runs after one warm-up; the median is reported
    size_t first = 0, images = 0; // images = 0: every image from first on
    bool do_mse = true, do_kl = true;
    bool ok = argc >= 2;
    for (int a = 2; ok && a < argc; ++a) {
        if (std::strcmp(argv[a], "--radius") == 0 && a + 1 < argc) radius = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--runs") == 0 && a + 1 < argc) runs = std::atoi(argv[++a]);
        else if (std::strcmp(argv[a], "--first") == 0 && a + 1 < argc) first = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--images") == 0 && a + 1 < argc) images = std::strtoull(argv[++a], nullptr, 10);
        else if (std::strcmp(argv[a], "--method") == 0 && a + 1 < argc) {
            const std::string m = argv[++a];
            ok = m == "mse" || m == "kl" || m == "both";
            do_mse = m != "kl";
            do_kl = m != "mse";
        }
        else ok = false;
    }
    if (!ok || runs < 1) {
        if (rank == 0) std::fprintf(stderr, "%s", usage);
        MPI_Finalize();
        return 2;
    }

    // 1. Read my slice. I/O is timed separately from the algorithm.
    MPI_Barrier(MPI_COMM_WORLD);
    double t_read = MPI_Wtime();
    const Slice slice = read_slice(argv[1], first, images, rank, p);
    t_read = MPI_Wtime() - t_read;
    MPI_Allreduce(MPI_IN_PLACE, &t_read, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MpiCalib c;
    c.slice = &slice;
    c.n = slice.images * slice.per_image;
    c.rank = rank;
    c.p = p;
    c.weights = gaussian_weights(radius);
    c.do_mse = do_mse;
    c.do_kl = do_kl;
    const size_t n = c.n;
    if (rank == 0)
        std::printf("%s: %d ranks, images %zu .. %zu of %zu, %zu values (%zu to %zu images per rank), "
                    "smoothing radius %d\n", argv[1], p, first, first + slice.images - 1, slice.file_images, n,
                    slice.images / p, (slice.images + p - 1) / p, radius);

    // Per phase: the slowest rank's time and the fastest rank's in each timed run, reduced to
    // the median over runs like every other program (see TIMED_RUNS)
    std::vector<double> run_max[NPHASES], run_min[NPHASES];

    // Cold start for every run. The ranks share one L3, so together they write twice its
    // size; each also writes at least twice its own core's L2.
    const size_t flush_bytes = std::max(2 * cpu_cache_bytes(3) / p, 2 * cpu_cache_bytes(2));

    for (int run = 0; run <= runs; ++run) { // run 0 is the warm-up and isn't counted
        flush_cpu_caches(flush_bytes);      // outside the timed part; the first barrier waits for every rank
        // Each step starts when every rank is ready, so the clock measures this step only and
        // a slow rank's lateness doesn't show up as communication time in the next one
        double t[NPHASES] = {};
        for (int ph = 0; ph < NPHASES; ++ph) {
            MPI_Barrier(MPI_COMM_WORLD);
            const double start = MPI_Wtime();
            STEPS[ph](c);
            t[ph] = MPI_Wtime() - start;
        }

        // Slowest and fastest rank per phase, outside the timed part
        double tmax[NPHASES], tmin[NPHASES];
        MPI_Reduce(t, tmax, NPHASES, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(t, tmin, NPHASES, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
        if (run == 0) continue;
        for (int ph = 0; ph < NPHASES; ++ph) {
            run_max[ph].push_back(tmax[ph] * 1e3);
            run_min[ph].push_back(tmin[ph] * 1e3);
        }
    }
    double phase_max[NPHASES] = {}, phase_min[NPHASES] = {};
    if (rank == 0)
        for (int ph = 0; ph < NPHASES; ++ph) {
            phase_max[ph] = median(run_max[ph]);
            phase_min[ph] = median(run_min[ph]);
        }

    if (rank == 0) {
        // The histogram must count every value exactly once
        unsigned long long counted = 0;
        for (const unsigned count : c.ghist) counted += count;
        std::printf("check: histogram counts %llu of %zu values\n", counted, n);

        std::printf("\ncutoffs:\n");
        std::printf("  max: T = %f\n", c.m);
        std::printf("  MSE: bucket %d, T = %f\n", LEVELS + c.best[0].index, static_cast<float>(LEVELS + c.best[0].index) * c.width);
        std::printf("  KL: bucket %d, T = %f\n", LEVELS + c.best[1].index,
                    (static_cast<float>(LEVELS + c.best[1].index) + 0.5f) * c.width);
        for (size_t k = 0; k < c.pbins.size(); ++k)
            std::printf("  percentile %.4f%%: bucket %d, T = %f\n", PERCENTILES[k] * 100, c.pbins[k],
                        static_cast<float>(c.pbins[k] + 1) * c.width);
        print_result(radius, first, slice.images, c.m, c.width, LEVELS + c.best[0].index, LEVELS + c.best[1].index, c.pbins);

        std::printf("\ntiming: median of %d runs after 1 warm-up, caches flushed before each (%zu KB per rank); "
                    "read %.3f ms (I/O, not counted)\n", runs, flush_bytes >> 10, t_read * 1e3);
        std::printf("  %-18s %-6s %11s %11s\n", "phase", "kind", "slowest ms", "fastest ms");
        double comp = 0, comm = 0;
        for (int ph = 0; ph < NPHASES; ++ph) {
            std::printf("  %-18s %-6s %11.4f %11.4f\n", PHASE_NAMES[ph], IS_COMM[ph] ? "comm" : "comp",
                        phase_max[ph], phase_min[ph]);
            (IS_COMM[ph] ? comm : comp) += phase_max[ph];
        }
        std::printf("  computation %.4f ms, communication %.4f ms, total %.4f ms\n", comp, comm, comp + comm);
        // One line for scripts: ranks, then the slowest rank's ms per phase
        std::printf("mpi_ms: p %d", p);
        for (int ph = 0; ph < NPHASES; ++ph) {
            std::string name = PHASE_NAMES[ph];
            for (char& ch : name) if (ch == ' ' || ch == '+') ch = '_';
            std::printf(" %s %.5f", name.c_str(), phase_max[ph]);
        }
        std::printf(" search_fastest %.5f comp %.5f comm %.5f total %.5f\n", phase_min[SEARCH], comp, comm, comp + comm);
    }
    MPI_Finalize();
    return 0;
}
