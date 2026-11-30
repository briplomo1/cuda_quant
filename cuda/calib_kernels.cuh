// Algorithm 1 on the GPU (P1): the kernels, and one host function per step that launches
// them. No timing or checking here; bench/calib_gpu.cu times these steps and checks them
// against the one-thread version.
#pragma once

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

#include "calib_common.h" // NBINS, NCANDIDATES, LEVELS, CALIB_QMAX

// Order for one layer:
//   absmax -> histogram -> smooth (optional) -> KL, MSE -> argmin for each
//                       -> percentile (raw histogram)
// The step functions at the end of this file launch them in that order.

// Sums value across a block using warp shuffles, then s_red[32 warps].
// KL and MSE need this to total one number from every thread.
//   1. Add the warp's 32 values with shuffles. Only lane 0 gets the right sum.
//   2. Lane 0 of each warp writes its sum to s_red.
//   3. __syncthreads.
//   4. Every thread adds up s_red and returns the block total.
__device__ float block_reduce_sum(float value, float* s_red) {
    // Sum by warp using shuffling
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }

    // One thread per warp sums
    const unsigned warp_t_id = threadIdx.x % 32;
    const unsigned warp_id = threadIdx.x / 32;
    // Oth thread per ward writes to shared memory
    if (warp_t_id == 0) s_red[warp_id] = value;
    __syncthreads();
    // Add up all warp sums
    float total = 0.0f;
    for (int t = 0; t < blockDim.x/32; ++t) total += s_red[t];
    __syncthreads();
    return total;
}

// max |x| over one layer, stored as float bits. Launch: <<<grid, 256>>>
// The histogram covers 0 .. m, so m is needed first.
//   1. Walk x by grid-stride, keeping the largest |x|.
//   2. Reduce the warp to one maximum with shuffles.
//   3. Lane 0 does atomicMax on d_max_bits. Comparing float bits as ints is safe
//      because m >= 0.
// Then on the host: read m and set inv_width = NBINS / m.
__global__ void absmax_kernel(const float* x, size_t n, int* d_max_bits) {
    float m = 0.0f;
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n_workers = blockDim.x * gridDim.x;

    // Get max of nums assigned to worker. Coalesce by getting ever n_workers number
    for (size_t i = idx; i < n; i += n_workers) {
        m = fmaxf(m, fabsf(x[i]));
    }
    // Get warp max with shuffles
    for (int offset = 16; offset > 0; offset /= 2) {
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, offset));
    }

    // Set max atomically from the accumulated maxes per warp
    if (threadIdx.x%32 == 0) {
        atomicMax(d_max_bits, __float_as_int(m));
    }
}

// Baseline: every increment is a global atomic. Launch: <<<grid, 256>>>
// Only for timing, to show what contention costs.
//   1. Walk x by grid-stride.
//   2. bin = min(int(|x| * inv_width), NBINS - 1).
//   3. atomicAdd on d_hist[bin].
__global__ void hist_global_kernel(const float* x, size_t n, float inv_width, unsigned* d_hist) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n_workers = blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += n_workers) {
        int bin = min((int)fabsf(x[i] * inv_width), NBINS - 1);
        atomicAdd(&d_hist[bin], 1u);
    }
}

// Per-block shared histogram, then merge. Launch: <<<grid, 256>>>
// A private copy per block avoids most of the fighting over global memory.
//   1. Zero s_hist.
//   2. __syncthreads.
//   3. Walk x by grid-stride and compute the bin.
//   4. atomicAdd on s_hist[bin].
//      AGGREGATE_ZEROS: a warp gets its zero lanes from
//      __ballot_sync(__activemask(), a == 0), and one zero lane adds the whole
//      count. This replaces up to 32 atomics on bin 0 with one.
//   5. __syncthreads.
//   6. atomicAdd each non-empty s_hist bin into d_hist.
template <bool AGGREGATE_ZEROS>
__global__ void hist_kernel(const float* tensor, size_t n, float bins_per_unit, unsigned* d_hist) {
    // Per warp private counters. Lower contention at global memory
    __shared__ unsigned s_hist[NBINS];

    // Every thread clear memory of every 256th bin
    for (unsigned b = threadIdx.x; b < NBINS; b += blockDim.x) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    // Count into shared memory to create histogram
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n_workers = blockDim.x * gridDim.x;
    for (size_t i = idx; i < n; i += n_workers) {
        const int bin = min((int)fabsf(tensor[i] * bins_per_unit), NBINS - 1);
        if (AGGREGATE_ZEROS) {
            // Count how many threads value falls into 0 bin
            const unsigned zeros = __ballot_sync(__activemask(), bin == 0);
            if (bin != 0) {
                // Threads that don't have zero do regular atomic add
                atomicAdd(&s_hist[bin], 1u);
                // First thread who got zero adds all zeros into histogram for all zero value threads
            } else if (threadIdx.x%32 == __ffs(static_cast<int>(zeros)) - 1) {
                atomicAdd(&s_hist[0], static_cast<unsigned>(__popc(zeros)));
            }
        } else {
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    // Sum warp histograms together into global histogram
    for (unsigned t = threadIdx.x; t < NBINS; t += blockDim.x) {
        if (s_hist[t] != 0u) {
            atomicAdd(&d_hist[t], s_hist[t]);
        }
    }
}

// Optional, 2 * radius + 1 symmetric weights summing to 1, over bins 1 .. 2047 only.
// Bin 0 is copied. An index j off the end reads bin 1 - j or 4095 - j, which keeps
// the total. radius = 0 with weight 1 is the unsmoothed run. Launch: <<<2, 1024>>>
// Turns random spikes and gaps in the sparse tail into a slope.
//   1. One thread per bin: b = blockIdx.x * 1024 + threadIdx.x.
//   2. Bin 0: copy it and stop.
//   3. Otherwise take the weighted sum of bins b - radius .. b + radius, reflecting
//      at the ends as above.
//   4. Write d_smooth[b].
__global__ void smooth_kernel(const unsigned* d_hist, const float* d_weights, int radius, float* d_smooth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NBINS) {
        return;
    }
    // Copy bucket 0 dont modify
    if (idx == 0) {
        d_smooth[0] = (float)d_hist[0];
        return;
    }
    float sum = 0.0f;
    // Sum all weighted sums to get smoothed bin values
    for (int k = -radius; k <=radius; ++k) {
        int j = idx + k;
        if (j < 1) j= 1- j;
        if (j >= NBINS) j = 2 * NBINS - 1 - j;
        sum += d_weights[k+radius] * static_cast<float>(d_hist[j]);
    }
    d_smooth[idx] = sum;
}

// One block per candidate; treat bin 0 as bin 1 and only q == 0 as eps.
// total = outliers + in-range sum after that fix. Launch: <<<NCANDIDATES, 256>>>
// Measures the information lost by clipping at bin i and using LEVELS levels.
// Candidate: i = LEVELS + blockIdx.x.
//   1. outliers = sum of bins i .. 2047, using block_reduce_sum.
//   2. Threads 0 .. LEVELS - 1 each own one group. Bin j is in group j * LEVELS / i. Sum the
//      group's bins into s_gsum and count its non-empty bins into s_gnz.
//   3. __syncthreads.
//   4. q_total = block sum of s_gsum, then total = outliers + q_total.
//   5. For each bin j < i:
//        p = bin j / total, and bin i - 1 also gets the outliers. Skip if p == 0.
//        q = 0 for an empty bin, else s_gsum[g] / s_gnz[g] / q_total.
//        If q == 0, use eps. Add p * log(p / q).
//   6. block_reduce_sum, then thread 0 writes d_score[blockIdx.x].
// Threads LEVELS .. 255 have no group in step 2 but must still reach every barrier.

// Bucket j for KL: bucket 0 reads bucket 1's count (the zero fix).
__device__ float kl_bin(const float* h, int j) { return h[j == 0 ? 1 : j]; }

__global__ void kl_kernel(const float* d_smooth, float* d_score) {
    __shared__ float s_gsum[LEVELS];
    __shared__ int s_gnz[LEVELS];
    __shared__ float s_red[32];
    const int i = LEVELS + blockIdx.x; // histogram bucket to cut off at, LEVELS .. 2048

    // 1. Values past the cut
    float part = 0.0f;
    for (int j = i + threadIdx.x; j < NBINS; j += blockDim.x) part += d_smooth[j];
    const float outliers = block_reduce_sum(part, s_red);

    // 2. Thread g sums group g. The + CALIB_QMAX rounds up, so bucket j lands in group j * LEVELS / i
    if (threadIdx.x < LEVELS) {
        const int g = threadIdx.x;
        const int lo = (g * i + CALIB_QMAX) / LEVELS;       // first bucket in group g
        const int hi = ((g + 1) * i + CALIB_QMAX) / LEVELS; // one past the last
        float sum = 0.0f;
        int nz = 0;
        for (int j = lo; j < hi; ++j) {
            const float h = kl_bin(d_smooth, j);
            sum += h;
            nz += (h != 0.0f);
        }
        s_gsum[g] = sum;
        s_gnz[g] = nz;
    }
    // 3. Wait for every group before reading s_gsum
    __syncthreads();

    // 4. Totals. Threads without a group add 0
    const float q_total = block_reduce_sum(threadIdx.x < LEVELS ? s_gsum[threadIdx.x] : 0.0f, s_red);
    const float total = outliers + q_total;

    // 5. KL terms for my share of buckets 0 .. i - 1
    const float eps = 1e-4f;
    float kl = 0.0f;
    for (int j = threadIdx.x; j < i; j += blockDim.x) {
        const float h = kl_bin(d_smooth, j);
        const float p = (h + (j == i - 1 ? outliers : 0.0f)) / total; // last bucket gets the clipped values
        if (p == 0.0f) continue;                                      // empty in P adds nothing
        const int g = j * LEVELS / i;
        float q = (h != 0.0f) ? s_gsum[g] / s_gnz[g] / q_total : 0.0f; // group count spread evenly
        if (q == 0.0f) q = eps;
        kl += p * logf(p / q);
    }

    // 6. Block total
    kl = block_reduce_sum(kl, s_red);
    if (threadIdx.x == 0) d_score[blockIdx.x] = kl;
}

// One block per candidate, T = i * width. Launch: <<<NCANDIDATES, 256>>>
// Measures the average squared error from rounding and clipping at T.
//   1. s = T / CALIB_QMAX.
//   2. Each thread loops over its share of all NBINS bins:
//        c = (j + 0.5) * width, the bin center.
//        qv = s * min(round(c / s), CALIB_QMAX).
//        err += bin j * (c - qv)^2.
//   3. block_reduce_sum, then divide by total.
//   4. Thread 0 writes d_score[blockIdx.x].
__global__ void mse_kernel(const float* d_smooth, const float width, const float total, float* d_score) {
    __shared__ float s_red[32];
    // Each block does one cutoff candidate
    const unsigned i = LEVELS + blockIdx.x; // histogram bucket num to cutoff at from LEVELS-2048
    const float T = static_cast<float>(i) * width; // The cutoff value
    const float s = T / CALIB_QMAX; // Gap between quantize levels

    float err = 0.0f; // The error for thread
    // Split 2048 histogram buckets amongst threads per block
    for (unsigned bucket = threadIdx.x; bucket < NBINS; bucket += blockDim.x) {
        const float c = (static_cast<float>(bucket)+0.5f) * width; // middle of bucket
        const float qv = s * fminf(roundf(c/s), static_cast<float>(CALIB_QMAX)); // nearest quant level
        const float d = c - qv; // error bucket - nearest quant level
        err += d_smooth[bucket] * d * d; // Count per histogram bucket * error^2 for total squared error for this candidate
    }
    // Error for full block aka the entire candidate
    err = block_reduce_sum(err, s_red);
    // Write out error per candidate to global memory
    if (threadIdx.x == 0) d_score[blockIdx.x] = err / total; // sq error / total = MSE
}

// Prefix sum, then the first bin reaching each q[]. Launch: <<<1, 1024>>>
// Finds the bin where a fixed fraction of values has been counted.
//   1. Load the bins. Thread t owns bins 2t and 2t + 1.
//   2. Build the running total with cub::BlockScan.
//   3. __syncthreads.
//   4. For each q, target = q * total.
//   5. The thread holding the first bin with cum[b] >= target and
//      cum[b - 1] < target writes d_bin. Only one bin can match.
// Then on the host: T = (bin + 1) * width.
// Uses the raw histogram, and needs exactly 1024 threads (2 bins each).
__global__ void percentile_kernel(const unsigned* d_hist, unsigned total, const double* q, int nq, int* d_bin) {
    using BlockScan = cub::BlockScan<unsigned, 1024>;
    __shared__ typename BlockScan::TempStorage s_scan; // CUB's scratch space
    __shared__ unsigned s_cum[NBINS];                  // running total up to and including each bin

    // 1. My two bins
    const int b0 = 2 * threadIdx.x;
    const unsigned h0 = d_hist[b0];
    const unsigned h1 = d_hist[b0 + 1];

    // 2. before = sum of every bin before b0, from all the threads with a lower number
    unsigned before = 0;
    BlockScan(s_scan).ExclusiveSum(h0 + h1, before);
    s_cum[b0] = before + h0;
    s_cum[b0 + 1] = before + h0 + h1;
    // 3. Wait for the whole running total, since step 5 reads a neighbor's bin
    __syncthreads();

    // 4, 5. The bin where the running total first reaches the target
    for (int k = 0; k < nq; ++k) {
        const double target = q[k] * total;
        for (int b = threadIdx.x; b < NBINS; b += blockDim.x) {
            const unsigned prev = (b == 0) ? 0u : s_cum[b - 1];
            if (s_cum[b] >= target && prev < target) d_bin[k] = b;
        }
    }
}

// Index of the smallest score, first index on a tie. Launch: <<<1, 1024>>>
// Run once for KL and once for MSE.
//   1. Each thread scans its share, keeping the best score and index.
//   2. Reduce each warp to one pair with shuffles, keeping the lower index on a tie.
//   3. Lane 0 writes the warp's pair to shared memory.
//   4. __syncthreads.
//   5. One thread picks the best pair and writes d_best.
// Then on the host: i = LEVELS + d_best, T = (i + 0.5) * width for KL, i * width for MSE.
__global__ void argmin_kernel(const float* d_score, int count, int* d_best) {
    __shared__ float s_score[32];
    __shared__ int s_pos[32];

    float min_err = INFINITY;
    int min_pos = count;
    // Each thread gets min error for errors assigned to it
    for (unsigned c = threadIdx.x; c < count; c += blockDim.x) {
        if (d_score[c] < min_err) {
            min_err = d_score[c];
            min_pos = static_cast<int>(c);
        }
    }

    // Reduce find min MSE and position
    for (int offset = 16; offset > 0; offset /= 2) {
        const float other_err = __shfl_down_sync(0xffffffff, min_err, offset);
        const int other_pos = __shfl_down_sync(0xffffffff, min_pos, offset);
        // if other thread has lower MSE or has same but lower position
        if (other_err < min_err || (other_err == min_err && other_pos < min_pos)) {
            min_err = other_err;
            min_pos = other_pos;
        }
    }

    const unsigned warp_th_idx = threadIdx.x % 32;
    const unsigned warp_idx = threadIdx.x / 32;
    // Thread 0 per warp writes to shared memory for each warp
    if (warp_th_idx == 0) {
        s_score[warp_idx] = min_err;
        s_pos[warp_idx] = min_pos;
    }
    __syncthreads();

    // Thread 0 get min from shared scores
    if (threadIdx.x == 0) {
        for (int t = 1; t < blockDim.x/32; ++t) {
            if (s_score[t] < min_err || (s_score[t] == min_err && s_pos[t] < min_pos)) {
                min_err = s_score[t];
                min_pos = s_pos[t];
            }
        }
        *d_best = min_pos;
    }

}

inline void cuda_check(const char* what) {
    if (cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// One layer's device buffers and results. The activations x are uploaded by the caller.
struct GpuCalib {
    const float* x = nullptr; // n activations on the GPU
    size_t n = 0;
    int grid = 0;             // blocks for absmax and histogram
    int radius = 0;           // smoothing, 0 = off
    int nq = 0;               // percentiles
    int* d_max = nullptr;     // m as float bits, for atomicMax
    unsigned* d_hist = nullptr;
    float* d_weights = nullptr;
    float* d_smooth = nullptr;
    float* d_mse = nullptr;
    float* d_kl = nullptr;
    int* d_best = nullptr;    // [0] MSE, [1] KL, candidate index
    double* d_q = nullptr;
    int* d_pbins = nullptr;
    float max = 0.0f, bins_per_unit = 0.0f, width = 0.0f; // from step 1, on the host
};

inline GpuCalib gpu_calib_alloc(const float* d_x, size_t n, int grid, int radius,
                                const std::vector<float>& weights, const std::vector<double>& qs) {
    GpuCalib c;
    c.x = d_x;
    c.n = n;
    c.grid = grid;
    c.radius = radius;
    c.nq = static_cast<int>(qs.size());
    cudaMalloc(&c.d_max, sizeof(int));
    cudaMalloc(&c.d_hist, NBINS * sizeof(unsigned));
    cudaMalloc(&c.d_weights, weights.size() * sizeof(float));
    cudaMalloc(&c.d_smooth, NBINS * sizeof(float));
    cudaMalloc(&c.d_mse, NCANDIDATES * sizeof(float));
    cudaMalloc(&c.d_kl, NCANDIDATES * sizeof(float));
    cudaMalloc(&c.d_best, 2 * sizeof(int));
    cudaMalloc(&c.d_q, c.nq * sizeof(double));
    cudaMalloc(&c.d_pbins, c.nq * sizeof(int));
    cudaMemcpy(c.d_weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(c.d_q, qs.data(), c.nq * sizeof(double), cudaMemcpyHostToDevice);
    cuda_check("gpu_calib_alloc");
    return c;
}

inline void gpu_calib_free(GpuCalib& c) {
    cudaFree(c.d_max);
    cudaFree(c.d_hist);
    cudaFree(c.d_weights);
    cudaFree(c.d_smooth);
    cudaFree(c.d_mse);
    cudaFree(c.d_kl);
    cudaFree(c.d_best);
    cudaFree(c.d_q);
    cudaFree(c.d_pbins);
}

// The steps, in order. Each only launches work, except absmax, which waits for m.

// 1. m = max |x|. The host needs m for the bin math, so this copy is part of the algorithm.
inline void step_absmax(GpuCalib& c) {
    cudaMemset(c.d_max, 0, sizeof(int));
    absmax_kernel<<<c.grid, 256>>>(c.x, c.n, c.d_max);
    cudaMemcpy(&c.max, c.d_max, sizeof(float), cudaMemcpyDeviceToHost);
    c.bins_per_unit = NBINS / c.max;
    c.width = c.max / NBINS;
}

// 2. Histogram of |x|: shared memory per block, zeros warp-aggregated
inline void step_histogram(GpuCalib& c) {
    cudaMemset(c.d_hist, 0, NBINS * sizeof(unsigned));
    hist_kernel<true><<<c.grid, 256>>>(c.x, c.n, c.bins_per_unit, c.d_hist);
}

// 3. Smoothed copy for KL and MSE (a plain copy at radius 0)
inline void step_smooth(GpuCalib& c) {
    smooth_kernel<<<2, 1024>>>(c.d_hist, c.d_weights, c.radius, c.d_smooth);
}

// 4. MSE score per candidate, one block each
inline void step_mse(GpuCalib& c) {
    mse_kernel<<<NCANDIDATES, 256>>>(c.d_smooth, c.width, static_cast<float>(c.n), c.d_mse);
}

inline void step_argmin_mse(GpuCalib& c) { argmin_kernel<<<1, 1024>>>(c.d_mse, NCANDIDATES, c.d_best); }

// 5. KL score per candidate, one block each
inline void step_kl(GpuCalib& c) { kl_kernel<<<NCANDIDATES, 256>>>(c.d_smooth, c.d_kl); }

inline void step_argmin_kl(GpuCalib& c) { argmin_kernel<<<1, 1024>>>(c.d_kl, NCANDIDATES, c.d_best + 1); }

// 6. Percentile bins from the raw histogram
inline void step_percentile(GpuCalib& c) {
    percentile_kernel<<<1, 1024>>>(c.d_hist, static_cast<unsigned>(c.n), c.d_q, c.nq, c.d_pbins);
}
