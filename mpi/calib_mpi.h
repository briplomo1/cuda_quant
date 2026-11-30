// Algorithm 1 in MPI (P2): data distribution and one function per step. No timing here;
// bench/calib_mpi.cpp times these steps between barriers.
//
// Every rank reads its own slice of the images, then the ranks combine with three
// allreduces: the max, the histogram and the two winners. Steps per layer, with the
// matching CUDA kernel in brackets:
//   1. read my slice of the images          MPI_File_read_at, no communication
//   2. local max            [absmax]       -> MPI_Allreduce MAX: every rank gets m
//   3. local histogram      [hist]         -> MPI_Allreduce SUM: every rank gets the full histogram
//   4. smooth, percentile   [smooth, percentile]  every rank on its own copy, no communication
//   5. search my candidates [mse, kl]      cyclic: candidate c belongs to rank c mod p
//   6. winners              [argmin]       -> MPI_Allreduce MINLOC, both methods in one message
// The math in every step is the one-thread version from calib_common.h, the same code
// that checks P1, so P2 gives identical thresholds for every p.
#pragma once

#include "calib_common.h"
#include "mpi_common.h" // Slice, read_slice (step 1)

// A (score, candidate) pair laid out the way MPI_FLOAT_INT expects
struct ScoreIndex {
    float score;
    int index;
};

// One rank's state for one layer: its slice, and what each step leaves for the next.
struct MpiCalib {
    const Slice* slice = nullptr;
    size_t n = 0;             // values across all ranks
    int rank = 0, p = 1;
    std::vector<float> weights; // smoothing, {1} = off
    float local_max = 0.0f, m = 0.0f, bins_per_unit = 0.0f, width = 0.0f;
    std::vector<unsigned> hist, ghist = std::vector<unsigned>(NBINS); // mine, everyone's
    std::vector<float> smooth, h; // smoothed histogram, and KL's version of it
    std::vector<int> pbins;
    ScoreIndex best[2] = {};  // [0] = MSE, [1] = KL
    bool do_mse = true, do_kl = true; // which searches to run; a skipped one keeps INFINITY
};

// 2. Global max
inline void step_local_max(MpiCalib& c) { c.local_max = cpu_absmax(c.slice->x.data(), c.slice->x.size()); }

inline void step_max_allreduce(MpiCalib& c) {
    MPI_Allreduce(&c.local_max, &c.m, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
    // Every rank computes the same floats from the same m, so bins match across ranks
    c.bins_per_unit = NBINS / c.m;
    c.width = c.m / NBINS;
}

// 3. Global histogram. Each rank counts into its own private array: no contention.
inline void step_local_hist(MpiCalib& c) {
    c.hist = cpu_histogram(c.slice->x.data(), c.slice->x.size(), c.bins_per_unit);
}

inline void step_hist_allreduce(MpiCalib& c) {
    MPI_Allreduce(c.hist.data(), c.ghist.data(), NBINS, MPI_UNSIGNED, MPI_SUM, MPI_COMM_WORLD);
}

// 4. Smoothing and percentile on every rank. 2,048 bins cost less than a message.
inline void step_smooth_percentile(MpiCalib& c) {
    c.smooth = cpu_smooth(c.ghist, c.weights);
    c.h = kl_hist(c.smooth);
    c.pbins = cpu_percentile(c.ghist, c.n, PERCENTILES);
}

// 5. My candidates, cyclic. KL's cost grows with i, so a block split would give the last
//    rank the most expensive ones. i only grows, so "<" keeps the first on a tie.
inline void step_search(MpiCalib& c) {
    c.best[0] = c.best[1] = {INFINITY, NCANDIDATES};
    for (int i = c.rank; i < NCANDIDATES; i += c.p) {
        if (c.do_mse) {
            const float mse = mse_score(c.smooth, c.width, c.n, LEVELS + i);
            if (mse < c.best[0].score) c.best[0] = {mse, i};
        }
        if (c.do_kl) {
            const float kl = kl_score(c.h, LEVELS + i);
            if (kl < c.best[1].score) c.best[1] = {kl, i};
        }
    }
}

// 6. Winners. MINLOC keeps the lowest score and, on a tie, the lowest index, the same
//    first-index rule as argmin_kernel. A count of 2 sends both methods at once.
inline void step_minloc_allreduce(MpiCalib& c) {
    MPI_Allreduce(MPI_IN_PLACE, c.best, 2, MPI_FLOAT_INT, MPI_MINLOC, MPI_COMM_WORLD);
}
