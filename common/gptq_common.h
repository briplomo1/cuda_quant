// Algorithm 2 (GPTQ) host code shared by P3 and P4: the layer files and shapes, and the
// one-thread version of every step. No timing here (that is in bench/).
// P3's benchmark uses it to check the kernels and as T(1). P4 runs the same functions on
// its share (its images for the Hessian, its rows for the sweep).
//
// Steps for one layer, with the matching kernel from cuda/gptq_kernels.cuh in brackets:
//   step_hessian    for each chunk of images: X = im2col [im2col], H += 2 X^T X [hessian]
//   step_prepare    symmetrize [symmetrize], dead inputs [dead_inputs], damping
//                   [diag_mean, damp], act-order [CUB sort, gather_hessian]
//   step_factorize  U, the upper Cholesky factor of H^-1 [cuSOLVER potrf, potri, potrf]
//   step_sweep      scales [row_scales], then per block of BLOCK columns: sweep [gptq_sweep]
//                   and the trailing update [cuBLAS GEMM]; act-order [gather_columns]
// Matrices are row-major. H and U share one d x d buffer, as on the GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "calib_common.h" // read_tensor and the file format

constexpr int QMAX = 7;                  // INT4 levels: -7 .. 7
constexpr int BLOCK = 128;               // columns per lazy batch
constexpr float DAMP = 0.01f;            // lambda = DAMP * mean(diag H)
constexpr size_t CHUNK_BYTES = 4u << 20; // X for one chunk of images, small enough for the L3

// ---------------------------------------------------------------------------------------
// Files and shapes

// The dims from a tensor file's header (int32 ndim, then ndim int32 dims).
inline std::vector<int> read_dims(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); std::exit(1); }
    int32_t ndim = 0;
    bool ok = std::fread(&ndim, sizeof(ndim), 1, f) == 1 && ndim >= 1 && ndim <= 8;
    std::vector<int> dims(ok ? ndim : 0);
    for (int& v : dims) {
        int32_t dim = 0;
        ok = ok && std::fread(&dim, sizeof(dim), 1, f) == 1;
        v = dim;
    }
    std::fclose(f);
    if (!ok) { std::fprintf(stderr, "bad header: %s\n", path); std::exit(1); }
    return dims;
}

// Writes a tensor in the same format, for example the quantized weights for prepare.py.
inline void write_tensor(const char* path, const std::vector<int>& dims, const float* data) {
    std::FILE* f = std::fopen(path, "wb");
    if (!f) { std::perror(path); std::exit(1); }
    const int32_t ndim = static_cast<int32_t>(dims.size());
    std::fwrite(&ndim, sizeof(ndim), 1, f);
    size_t count = 1;
    for (const int v : dims) {
        const int32_t dim = v;
        std::fwrite(&dim, sizeof(dim), 1, f);
        count *= v;
    }
    std::fwrite(data, sizeof(float), count, f);
    std::fclose(f);
}

// One layer as a matrix problem: d_row weight rows of d columns, and X with one row per
// output position. A conv's row of X is one k x k patch across all input channels; the FC
// layer is the k = 1 case on a 1 x 1 "image", so its im2col is a plain copy.
struct Layer {
    int c_in = 0, height = 1, width = 1; // input of one image
    int k = 1, stride = 1, pad = 0;
    int out_h = 1, out_w = 1;            // output positions per image
    int d_row = 0, d = 0;                // weights: d_row x d, d = c_in * k * k
    bool synthetic = false;              // X from synthetic_x, not from images
    size_t rows_per_image() const { return static_cast<size_t>(out_h) * out_w; }
    size_t per_image() const { return static_cast<size_t>(c_in) * height * width; }
};

// From the two files' headers: act N x C x H x W (or N x C for the FC layer), weights
// c_out x c_in x k x k (or c_out x c_in). stride 0 picks ResNet-20's: 2 where the channels
// double (layers 07 and 13), else 1. Padding is k / 2, as in every ResNet-20 conv.
inline Layer layer_shape(const std::vector<int>& act, const std::vector<int>& w, int stride) {
    Layer L;
    const bool conv = w.size() == 4;
    if (!(conv ? act.size() == 4 && w[2] == w[3] : act.size() == 2 && w.size() == 2) || act[1] != w[1]) {
        std::fprintf(stderr, "act and weight shapes don't match\n");
        std::exit(1);
    }
    L.c_in = act[1];
    L.d_row = w[0];
    if (conv) {
        L.height = act[2];
        L.width = act[3];
        L.k = w[2];
        L.pad = L.k / 2;
        L.stride = stride > 0 ? stride : (w[0] == 2 * w[1] ? 2 : 1);
        L.out_h = (L.height + 2 * L.pad - L.k) / L.stride + 1;
        L.out_w = (L.width + 2 * L.pad - L.k) / L.stride + 1;
    }
    L.d = L.c_in * L.k * L.k;
    return L;
}

// Synthetic shapes for the scaling runs (ResNet-20 has at most 64 rows and d = 576).
// Each "image" is one row of X.
inline Layer synthetic_layer(int d_row, int d) {
    Layer L;
    L.c_in = L.d = d;
    L.d_row = d_row;
    L.synthetic = true;
    return L;
}

// A fixed pseudo-random number in [0, 1) for each index, so every rank and every p
// generates the same data without sending it.
inline float hash_uniform(uint64_t i) {
    i += 0x9E3779B97F4A7C15ull; // splitmix64
    i = (i ^ (i >> 30)) * 0xBF58476D1CE4E5B9ull;
    i = (i ^ (i >> 27)) * 0x94D049BB133111EBull;
    i ^= i >> 31;
    return static_cast<float>(i >> 40) * (1.0f / 16777216.0f);
}

// Rows first_row .. first_row + rows - 1 of a synthetic X: ReLU of a value in [-1, 1), so
// about half the inputs are 0 like real activations.
inline void synthetic_x(size_t first_row, size_t rows, int d, float* X) {
    for (size_t r = 0; r < rows; ++r)
        for (int c = 0; c < d; ++c)
            X[r * d + c] = std::max(0.0f, 2.0f * hash_uniform((first_row + r) * d + c) - 1.0f);
}

// Synthetic weights in [-0.1, 0.1), a typical size for conv weights.
inline std::vector<float> synthetic_w(int d_row, int d) {
    std::vector<float> w(static_cast<size_t>(d_row) * d);
    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.2f * hash_uniform(~i) - 0.1f;
    return w;
}

// Images per chunk, so one chunk of X is about CHUNK_BYTES
inline size_t chunk_images(const Layer& L) {
    const size_t row_bytes = static_cast<size_t>(L.d) * sizeof(float);
    return std::max<size_t>(1, CHUNK_BYTES / (L.rows_per_image() * row_bytes));
}

// ---------------------------------------------------------------------------------------
// One-thread version of each kernel

// [im2col_kernel] Images first_image .. first_image + n_images - 1 of act to X, one row per
// output position (image, y, x) and one column per (channel, ky, kx), the order of a weight
// row. Reads 0 in the padding.
inline void cpu_im2col(const float* act, size_t first_image, size_t n_images, const Layer& L, float* X) {
    const int d = L.d;
    float* xr = X;
    for (size_t img = first_image; img < first_image + n_images; ++img) {
        const float* a = act + img * L.per_image();
        for (int oy = 0; oy < L.out_h; ++oy)
            for (int ox = 0; ox < L.out_w; ++ox, xr += d) {
                int col = 0;
                for (int c = 0; c < L.c_in; ++c)
                    for (int ky = 0; ky < L.k; ++ky) {
                        const int iy = oy * L.stride + ky - L.pad;
                        for (int kx = 0; kx < L.k; ++kx, ++col) {
                            const int ix = ox * L.stride + kx - L.pad;
                            const bool inside = iy >= 0 && iy < L.height && ix >= 0 && ix < L.width;
                            xr[col] = inside ? a[(static_cast<size_t>(c) * L.height + iy) * L.width + ix] : 0.0f;
                        }
                    }
            }
    }
}

// [hessian_kernel] H += 2 X^T X, on and above the diagonal only. Same tiling idea as the
// kernel: a T x T tile of sums stays in L1 (16 KB) while every row of X goes past it, and
// tiles below the diagonal are skipped.
inline void cpu_hessian_add(const float* X, size_t n_rows, int d, float* H) {
    constexpr int T = 64;
    static thread_local float acc[T][T];
    for (int i0 = 0; i0 < d; i0 += T)
        for (int j0 = i0; j0 < d; j0 += T) {
            const int ni = std::min(T, d - i0), nj = std::min(T, d - j0);
            std::memset(acc, 0, sizeof(acc));
            for (size_t r = 0; r < n_rows; ++r) {
                const float* xi = X + r * d + i0;
                const float* xj = X + r * d + j0;
                for (int ii = 0; ii < ni; ++ii) {
                    const float a = xi[ii];
                    float* row = acc[ii];
                    for (int jj = 0; jj < nj; ++jj) row[jj] += a * xj[jj];
                }
            }
            for (int ii = 0; ii < ni; ++ii)
                for (int jj = std::max(0, i0 + ii - j0); jj < nj; ++jj)
                    H[static_cast<size_t>(i0 + ii) * d + j0 + jj] += 2.0f * acc[ii][jj];
        }
}

// [symmetrize_kernel] Copies the upper triangle onto the lower one.
inline void cpu_symmetrize(float* H, int d) {
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < i; ++j) H[static_cast<size_t>(i) * d + j] = H[static_cast<size_t>(j) * d + i];
}

// [dead_inputs_kernel, first half] Inputs that are always 0 have H[j][j] == 0, which would
// break the factorization. Sets those diagonal entries to 1 and returns which they were.
inline std::vector<char> cpu_dead_inputs(float* H, int d) {
    std::vector<char> dead(d);
    for (int j = 0; j < d; ++j) {
        float& h = H[static_cast<size_t>(j) * d + j];
        dead[j] = h == 0.0f;
        if (dead[j]) h = 1.0f;
    }
    return dead;
}

// [dead_inputs_kernel, second half] Zeroes those weight columns. Their inputs are always 0,
// so the value doesn't change the output.
inline void cpu_zero_columns(float* W, int rows, int d, const std::vector<char>& dead) {
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < d; ++j)
            if (dead[j]) W[static_cast<size_t>(r) * d + j] = 0.0f;
}

// [diag_mean_kernel]
inline float cpu_diag_mean(const float* H, int d) {
    double sum = 0;
    for (int j = 0; j < d; ++j) sum += H[static_cast<size_t>(j) * d + j];
    return static_cast<float>(sum / d);
}

// [damp_kernel]
inline void cpu_damp(float* H, int d, float lambda) {
    for (int j = 0; j < d; ++j) H[static_cast<size_t>(j) * d + j] += lambda;
}

// Act-order: columns by decreasing H[j][j], the most-used inputs first. Ties keep index
// order, like CUB's radix sort, which is stable.
inline std::vector<int> act_order_perm(const float* H, int d) {
    std::vector<int> perm(d);
    std::iota(perm.begin(), perm.end(), 0);
    std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) {
        return H[static_cast<size_t>(a) * d + a] > H[static_cast<size_t>(b) * d + b];
    });
    return perm;
}

inline std::vector<int> inverse_perm(const std::vector<int>& perm) {
    std::vector<int> inv(perm.size());
    for (size_t j = 0; j < perm.size(); ++j) inv[perm[j]] = static_cast<int>(j);
    return inv;
}

// [gather_columns_kernel] out[r][j] = in[r][perm[j]]
template <typename T>
void cpu_gather_columns(const T* in, T* out, const int* perm, int rows, int d) {
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < d; ++j) out[static_cast<size_t>(r) * d + j] = in[static_cast<size_t>(r) * d + perm[j]];
}

// [gather_hessian_kernel] out[i][j] = in[perm[i]][perm[j]]
inline void cpu_gather_hessian(const float* in, float* out, const int* perm, int d) {
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j)
            out[static_cast<size_t>(i) * d + j] = in[static_cast<size_t>(perm[i]) * d + perm[j]];
}

// [potrf] In place: A = U^T U, with U written over A's upper triangle. The lower triangle
// is left as it was. Returns false if A isn't positive definite (raise the damping).
// Right-looking: once row j of U is known, it is subtracted from the rows below, so every
// inner loop walks along a row.
inline bool cpu_cholesky(float* A, int d) {
    for (int j = 0; j < d; ++j) {
        float* rj = A + static_cast<size_t>(j) * d;
        if (!(rj[j] > 0.0f)) return false;
        rj[j] = std::sqrt(rj[j]);
        const float inv = 1.0f / rj[j];
        for (int i = j + 1; i < d; ++i) rj[i] *= inv;
        for (int k = j + 1; k < d; ++k) {
            const float a = rj[k];
            float* rk = A + static_cast<size_t>(k) * d;
            for (int i = k; i < d; ++i) rk[i] -= a * rj[i];
        }
    }
    return true;
}

// [potri] From U in A's upper triangle (A = U^T U), writes A^-1 = V V^T over the upper
// triangle, where V = U^-1. Like potri, the lower triangle is not filled in.
inline void cpu_cholesky_inverse(float* A, int d) {
    // V = U^-1, upper triangular, from the bottom row up: U V = I gives
    // V[i][j] = (delta_ij - sum_{k > i} U[i][k] V[k][j]) / U[i][i]
    std::vector<float> V(static_cast<size_t>(d) * d, 0.0f);
    for (int i = d - 1; i >= 0; --i) {
        const float* ui = A + static_cast<size_t>(i) * d;
        float* vi = V.data() + static_cast<size_t>(i) * d;
        for (int k = i + 1; k < d; ++k) {
            const float a = ui[k];
            const float* vk = V.data() + static_cast<size_t>(k) * d;
            for (int j = k; j < d; ++j) vi[j] += a * vk[j];
        }
        const float inv = 1.0f / ui[i];
        for (int j = i + 1; j < d; ++j) vi[j] *= -inv;
        vi[i] = inv;
    }
    // (V V^T)[i][j] = sum_k V[i][k] Vt[k][j] for j >= i, where Vt = V^T is lower
    // triangular, so only k >= j counts. Written as row updates (row i += V[i][k] * row k
    // of Vt) rather than dot products: the compiler vectorizes those without fast-math.
    std::vector<float> Vt(static_cast<size_t>(d) * d);
    for (int i = 0; i < d; ++i)
        for (int k = 0; k < d; ++k) Vt[static_cast<size_t>(k) * d + i] = V[static_cast<size_t>(i) * d + k];
    for (int i = 0; i < d; ++i) {
        float* ai = A + static_cast<size_t>(i) * d;
        std::fill(ai + i, ai + d, 0.0f);
        const float* vi = V.data() + static_cast<size_t>(i) * d;
        for (int k = i; k < d; ++k) {
            const float a = vi[k];
            const float* tk = Vt.data() + static_cast<size_t>(k) * d;
            for (int j = i; j <= k; ++j) ai[j] += a * tk[j];
        }
    }
}

// [potrf, potri, symmetrize, potrf] H -> U in H's upper triangle, with H^-1 = U^T U.
// The sweep needs row j of U at column j. The lower triangle is left holding H^-1.
inline bool cpu_factorize(float* H, int d) {
    if (!cpu_cholesky(H, d)) return false;
    cpu_cholesky_inverse(H, d);
    cpu_symmetrize(H, d);
    return cpu_cholesky(H, d);
}

// [row_scales_kernel] scale[r] = max|W[r]| / QMAX, or 1 for an all-zero row
inline void cpu_row_scales(const float* W, int rows, int d, float* scale) {
    for (int r = 0; r < rows; ++r) {
        const float m = cpu_absmax(W + static_cast<size_t>(r) * d, d);
        scale[r] = m > 0.0f ? m / QMAX : 1.0f;
    }
}

// The INT4 level for w. The kernel must round the same way: w / s with a real division
// (not __fdividef) and roundf, which rounds halves away from zero.
inline int quantize(float w, float s) {
    const float q = std::round(w / s);
    return static_cast<int>(std::min(std::max(q, static_cast<float>(-QMAX)), static_cast<float>(QMAX)));
}

// [gptq_sweep] Columns col0 .. col0 + ncols - 1 of every row, in order. Each column is
// rounded, and its scaled error is saved in E (stride BLOCK) and taken off the later
// columns of the block. W changes in place inside the block only.
inline void cpu_gptq_sweep(float* W, int rows, int d, int col0, int ncols, const float* U,
                           const float* scale, int8_t* Q, float* E) {
    for (int r = 0; r < rows; ++r) {
        float* w = W + static_cast<size_t>(r) * d + col0;
        float* e = E + static_cast<size_t>(r) * BLOCK;
        const float s = scale[r];
        for (int j = 0; j < ncols; ++j) {
            const int c = col0 + j;
            const int q = quantize(w[j], s);
            Q[static_cast<size_t>(r) * d + c] = static_cast<int8_t>(q);
            const float err = (w[j] - static_cast<float>(q) * s) / U[static_cast<size_t>(c) * d + c];
            e[j] = err;
            const float* u = U + static_cast<size_t>(c) * d + col0;
            for (int k = j + 1; k < ncols; ++k) w[k] -= err * u[k];
        }
    }
}

// [cuBLAS GEMM] W[:, after ..] -= E * U[block, after ..], every error of the block applied
// to the columns still to quantize.
inline void cpu_trailing_update(float* W, int rows, int d, int col0, int ncols, const float* U, const float* E) {
    const int after = col0 + ncols;
    for (int r = 0; r < rows; ++r) {
        float* w = W + static_cast<size_t>(r) * d;
        const float* e = E + static_cast<size_t>(r) * BLOCK;
        for (int j = 0; j < ncols; ++j) {
            const float a = e[j];
            const float* u = U + static_cast<size_t>(col0 + j) * d;
            for (int k = after; k < d; ++k) w[k] -= a * u[k];
        }
    }
}

// The whole sweep: one block of columns at a time, then its trailing update. E holds
// rows x BLOCK floats.
inline void cpu_gptq(float* W, int rows, int d, const float* U, const float* scale, int8_t* Q, float* E) {
    for (int col0 = 0; col0 < d; col0 += BLOCK) {
        const int ncols = std::min(BLOCK, d - col0);
        cpu_gptq_sweep(W, rows, d, col0, ncols, U, scale, Q, E);
        cpu_trailing_update(W, rows, d, col0, ncols, U, E);
    }
}

// Plain rounding with the same scales, for comparison
inline void cpu_rtn(const float* W, int rows, int d, const float* scale, int8_t* Q) {
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < d; ++j)
            Q[static_cast<size_t>(r) * d + j] = static_cast<int8_t>(quantize(W[static_cast<size_t>(r) * d + j], scale[r]));
}

// sum over rows of e^T H e with e = w - Q * scale, which is 2 ||X e||^2: how much the
// layer's outputs change. H is the full symmetric Hessian before dead inputs and damping.
inline double output_error(const float* H, int d, const float* W, const int8_t* Q, const float* scale, int rows) {
    std::vector<double> e(d);
    double total = 0;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < d; ++j) {
            const size_t at = static_cast<size_t>(r) * d + j;
            e[j] = static_cast<double>(W[at]) - static_cast<double>(Q[at]) * scale[r];
        }
        for (int i = 0; i < d; ++i) {
            double hi = 0;
            for (int j = 0; j < d; ++j) hi += H[static_cast<size_t>(i) * d + j] * e[j];
            total += e[i] * hi;
        }
    }
    return total;
}

// Q * scale, the weights the quantized layer actually uses
inline std::vector<float> dequantize(const int8_t* Q, const float* scale, int rows, int d) {
    std::vector<float> w(static_cast<size_t>(rows) * d);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < d; ++j) w[static_cast<size_t>(r) * d + j] = Q[static_cast<size_t>(r) * d + j] * scale[r];
    return w;
}

// ---------------------------------------------------------------------------------------
// The steps, on one worker's share. The one-thread version runs all four on everything;
// P4 runs step_hessian on its images and step_sweep on its rows.

struct Gptq {
    // Input
    Layer L;
    const float* act = nullptr; // images, N x per_image (unused when L.synthetic)
    size_t images = 0;          // images (or synthetic rows) to build H from
    size_t first_row = 0;       // synthetic only: global index of my first row of X
    const float* W0 = nullptr;  // my rows of the original weights, rows x d
    int rows = 0;
    bool act_order = false;

    // Left by each step for the next
    std::vector<float> X;      // one chunk of X
    std::vector<float> H;      // d x d: H, then U in the upper triangle
    std::vector<char> dead;    // d, from step_prepare
    std::vector<int> perm;     // d, act-order (identity without it)
    std::vector<float> W, Wp;  // working copy of my rows, and the act-order version
    std::vector<float> scale;  // rows
    std::vector<float> E;      // rows x BLOCK
    std::vector<int8_t> Q, Qp; // rows x d, in the original column order (Qp: act-order)
};

// H = 2 X^T X over my images, built one chunk at a time so X stays small. Upper triangle only.
inline void step_hessian(Gptq& g) {
    const Layer& L = g.L;
    g.H.assign(static_cast<size_t>(L.d) * L.d, 0.0f);
    const size_t chunk = std::min(chunk_images(L), std::max<size_t>(g.images, 1));
    g.X.resize(chunk * L.rows_per_image() * L.d);
    for (size_t first = 0; first < g.images; first += chunk) {
        const size_t n = std::min(chunk, g.images - first);
        if (L.synthetic) synthetic_x(g.first_row + first, n, L.d, g.X.data());
        else cpu_im2col(g.act, first, n, L, g.X.data());
        cpu_hessian_add(g.X.data(), n * L.rows_per_image(), L.d, g.H.data());
    }
}

// Full H, dead inputs, damping and the act-order permutation, on the summed H.
inline void step_prepare(Gptq& g) {
    const int d = g.L.d;
    cpu_symmetrize(g.H.data(), d);
    g.dead = cpu_dead_inputs(g.H.data(), d);
    cpu_damp(g.H.data(), d, DAMP * cpu_diag_mean(g.H.data(), d));
    g.perm.resize(d);
    std::iota(g.perm.begin(), g.perm.end(), 0);
    if (g.act_order) {
        g.perm = act_order_perm(g.H.data(), d);
        std::vector<float> Hp(g.H.size());
        cpu_gather_hessian(g.H.data(), Hp.data(), g.perm.data(), d);
        g.H.swap(Hp);
    }
}

inline void step_factorize(Gptq& g) {
    if (!cpu_factorize(g.H.data(), g.L.d)) {
        std::fprintf(stderr, "H is not positive definite; raise DAMP\n");
        std::exit(1);
    }
}

// Quantizes my rows. Scales come from the original weights, as in the reference GPTQ.
inline void step_sweep(Gptq& g) {
    const int d = g.L.d, rows = g.rows;
    const size_t size = static_cast<size_t>(rows) * d;
    g.scale.resize(rows);
    cpu_row_scales(g.W0, rows, d, g.scale.data());
    g.W.assign(g.W0, g.W0 + size);
    cpu_zero_columns(g.W.data(), rows, d, g.dead);
    g.E.resize(static_cast<size_t>(rows) * BLOCK);
    g.Q.resize(size);
    if (!g.act_order) {
        cpu_gptq(g.W.data(), rows, d, g.H.data(), g.scale.data(), g.Q.data(), g.E.data());
        return;
    }
    g.Wp.resize(size);
    g.Qp.resize(size);
    cpu_gather_columns(g.W.data(), g.Wp.data(), g.perm.data(), rows, d);
    cpu_gptq(g.Wp.data(), rows, d, g.H.data(), g.scale.data(), g.Qp.data(), g.E.data());
    const std::vector<int> inv = inverse_perm(g.perm);
    cpu_gather_columns(g.Qp.data(), g.Q.data(), inv.data(), rows, d);
}
