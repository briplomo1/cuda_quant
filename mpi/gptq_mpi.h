// Algorithm 2 in MPI (P4): data distribution and one function per step. No timing here;
// bench/gptq_mpi.cpp times these steps between barriers.
//
// Split the images to build H (partial Hessians just add), then split the weight rows for
// the sweep (rows are independent, so the sequential column loop needs no messages).
// Steps per layer, with the matching CUDA kernel in brackets:
//   1. read my images and all the weights    MPI_File_read_at, no communication
//   2. local Hessian      [im2col, hessian]  H_r = 2 X_r^T X_r over my images
//   3. combine            A: MPI_Allreduce SUM, every rank gets H
//                         B: MPI_Reduce SUM to rank 0
//   4. prepare            [symmetrize, dead inputs, damping, act-order]  A: every rank, B: rank 0
//   5. factorize          [cuSOLVER]         A: every rank, B: rank 0
//   6. share U            A: nothing to do.  B: MPI_Bcast of U, the permutation and the dead inputs
//   7. sweep my rows      [row_scales, gptq_sweep, GEMM]  no communication
//   8. gather             MPI_Gatherv of Q and the scales to rank 0
// The math in every step is the one-thread version from gptq_common.h. Only the order in
// which the partial Hessians are summed depends on p, so Q can differ from the one-thread
// result in a few weights that sit right between two levels.
#pragma once

#include "gptq_common.h"
#include "mpi_common.h" // Slice, read_slice (step 1)

// Rank r's share of n things: first .. first + count - 1, shares differing by at most one.
// The same split as read_slice's.
inline void share(size_t n, int rank, int p, size_t& first, size_t& count) {
    first = rank * n / p;
    count = (rank + 1) * n / p - first;
}

// One rank's state for one layer.
struct MpiGptq {
    int rank = 0, p = 1;
    bool design_b = false;        // false: design A
    Gptq g;                       // my share: g.images are my images, g.rows my weight rows
    int d_row = 0;                // weight rows across all ranks
    size_t row0 = 0;              // my first weight row
    std::vector<int> colinfo;     // design B: perm, then dead, as one message
    std::vector<int8_t> Q_all;    // rank 0, after step_gather: every row's INT4 values
    std::vector<float> scale_all; // rank 0, after step_gather
};

// Whether this rank does the steps design B leaves to rank 0
inline bool factorizes(const MpiGptq& c) { return !c.design_b || c.rank == 0; }

// 2. Local Hessian of my images, upper triangle
inline void step_local_hessian(MpiGptq& c) { step_hessian(c.g); }

// 3. Partial Hessians add up. d^2 floats: 1.3 MB at d = 576, 85 MB at d = 4,608.
inline void step_hessian_comm(MpiGptq& c) {
    const int count = c.g.L.d * c.g.L.d;
    float* H = c.g.H.data();
    if (!c.design_b)
        MPI_Allreduce(MPI_IN_PLACE, H, count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    else if (c.rank == 0)
        MPI_Reduce(MPI_IN_PLACE, H, count, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
    else
        MPI_Reduce(H, nullptr, count, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);
}

// 4. Design A: every rank on its own identical copy, so no messages. Design B: rank 0 only.
inline void step_prepare_mpi(MpiGptq& c) {
    if (factorizes(c)) step_prepare(c.g);
}

// 5. The O(d^3) part. In design A it is repeated on every rank instead of being split:
//    the serial fraction that caps P4's speedup.
inline void step_factorize_mpi(MpiGptq& c) {
    if (factorizes(c)) step_factorize(c.g);
}

// 6. Design B: rank 0 sends U (d^2 floats) and what step_prepare found (2d ints).
inline void step_share_u(MpiGptq& c) {
    if (!c.design_b) return;
    Gptq& g = c.g;
    const int d = g.L.d;
    MPI_Bcast(g.H.data(), d * d, MPI_FLOAT, 0, MPI_COMM_WORLD);
    c.colinfo.resize(2 * d);
    if (c.rank == 0)
        for (int j = 0; j < d; ++j) {
            c.colinfo[j] = g.perm[j];
            c.colinfo[d + j] = g.dead[j];
        }
    MPI_Bcast(c.colinfo.data(), 2 * d, MPI_INT, 0, MPI_COMM_WORLD);
    if (c.rank != 0) {
        g.perm.assign(c.colinfo.begin(), c.colinfo.begin() + d);
        g.dead.assign(c.colinfo.begin() + d, c.colinfo.end());
    }
}

// 7. My rows, no messages: every row's sweep reads only that row and U.
inline void step_sweep_mpi(MpiGptq& c) { step_sweep(c.g); }

// 8. Rank 0 collects every rank's rows. Counts differ when p doesn't divide d_row.
inline void step_gather(MpiGptq& c) {
    const int d = c.g.L.d;
    std::vector<int> q_counts(c.p), q_displs(c.p), s_counts(c.p), s_displs(c.p);
    for (int r = 0; r < c.p; ++r) {
        size_t first, count;
        share(c.d_row, r, c.p, first, count);
        s_counts[r] = static_cast<int>(count);
        s_displs[r] = static_cast<int>(first);
        q_counts[r] = static_cast<int>(count) * d;
        q_displs[r] = static_cast<int>(first) * d;
    }
    if (c.rank == 0) {
        c.Q_all.resize(static_cast<size_t>(c.d_row) * d);
        c.scale_all.resize(c.d_row);
    }
    MPI_Gatherv(c.g.Q.data(), c.g.rows * d, MPI_INT8_T, c.Q_all.data(), q_counts.data(), q_displs.data(),
                MPI_INT8_T, 0, MPI_COMM_WORLD);
    MPI_Gatherv(c.g.scale.data(), c.g.rows, MPI_FLOAT, c.scale_all.data(), s_counts.data(), s_displs.data(),
                MPI_FLOAT, 0, MPI_COMM_WORLD);
}
