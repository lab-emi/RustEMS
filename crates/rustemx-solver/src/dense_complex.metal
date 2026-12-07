// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors
//
// Apple Silicon Metal Shading Language (MSL) kernels for complex dense linear algebra:
// 1. `cgemm_sub_f32`: Tiled 16x16 threadgroup-memory in-place Schur-complement update
//    A[row_off + r, col_off + c] -= sum_{k=0..K-1} A[row_off + r, k_off + k] * A[k_off + k, col_off + c]
//    used in blocked right-looking complex LU factorization with exact f64 iterative refinement.
// 2. `cgemm_df_mul`: Emulated double-float (Dekker TwoProd/TwoSum, ~48-bit mantissa) complex
//    matrix-matrix product C = A * B for Ozaki-II / high-precision complex ZGEMM on Metal GPU.

#include <metal_stdlib>
using namespace metal;

constant uint TILE = 16;

struct SchurParams {
    uint ld;       // Leading dimension N of square row-major matrix A
    uint k_off;    // Panel column/row start offset
    uint k_len;    // Panel width nb
    uint row_off;  // Trailing submatrix start row (= k_off + k_len)
    uint col_off;  // Trailing submatrix start col (= k_off + k_len)
    uint m_rows;   // Trailing rows (= N - row_off)
    uint n_cols;   // Trailing cols (= N - col_off)
    uint _pad;
};

struct ZgemmParams {
    uint m;
    uint k;
    uint n;
    uint _pad;
};

// In-place complex Schur complement update on row-major float2 buffer A:
// A[row_off + r, col_off + c] -= sum_{p=0..k_len-1} L[r, p] * U[p, c]
kernel void cgemm_sub_f32(
    device float2* A [[buffer(0)]],
    constant SchurParams& prm [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float2 sL[TILE][TILE];
    threadgroup float2 sU[TILE][TILE];

    uint row = tgid.y * TILE + tid.y;
    uint col = tgid.x * TILE + tid.x;

    float acc_re = 0.0f;
    float acc_im = 0.0f;

    uint n_tiles = (prm.k_len + TILE - 1) / TILE;
    for (uint t = 0; t < n_tiles; ++t) {
        uint pk_col = t * TILE + tid.x;
        uint pk_row = t * TILE + tid.y;

        if (row < prm.m_rows && pk_col < prm.k_len) {
            sL[tid.y][tid.x] = A[(prm.row_off + row) * prm.ld + (prm.k_off + pk_col)];
        } else {
            sL[tid.y][tid.x] = float2(0.0f, 0.0f);
        }

        if (pk_row < prm.k_len && col < prm.n_cols) {
            sU[tid.y][tid.x] = A[(prm.k_off + pk_row) * prm.ld + (prm.col_off + col)];
        } else {
            sU[tid.y][tid.x] = float2(0.0f, 0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0; p < TILE; ++p) {
            float2 lv = sL[tid.y][p];
            float2 uv = sU[p][tid.x];
            acc_re = fma(lv.x, uv.x, acc_re);
            acc_re = fma(-lv.y, uv.y, acc_re);
            acc_im = fma(lv.x, uv.y, acc_im);
            acc_im = fma(lv.y, uv.x, acc_im);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < prm.m_rows && col < prm.n_cols) {
        uint idx = (prm.row_off + row) * prm.ld + (prm.col_off + col);
        float2 cur = A[idx];
        A[idx] = float2(cur.x - acc_re, cur.y - acc_im);
    }
}

// Exact 48-bit fixed-point Ozaki-split complex ZGEMM on Metal GPU using 64-bit integer
// accumulators (`long`), immune to MSL `-ffast-math` reassociation.
// Each normalized complex entry in [-1, 1] is encoded as int4(re_hi, re_lo, im_hi, im_lo)
// where value = (hi * 2^-24 + lo * 2^-48). Output stores long4(re_hi_sum, re_mid_sum,
// im_hi_sum, im_mid_sum) so host reconstructs exact f64: hi * 2^-48 + mid * 2^-72.
kernel void cgemm_ozaki_i64(
    device const int4* A [[buffer(0)]],
    device const int4* B [[buffer(1)]],
    device long4* C [[buffer(2)]],
    constant ZgemmParams& prm [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup int4 sA[TILE][TILE];
    threadgroup int4 sB[TILE][TILE];

    uint row = tgid.y * TILE + tid.y;
    uint col = tgid.x * TILE + tid.x;

    long re_hi = 0;
    long re_mid = 0;
    long im_hi = 0;
    long im_mid = 0;

    uint n_tiles = (prm.k + TILE - 1) / TILE;
    for (uint t = 0; t < n_tiles; ++t) {
        uint ak = t * TILE + tid.x;
        uint bk = t * TILE + tid.y;

        if (row < prm.m && ak < prm.k) {
            sA[tid.y][tid.x] = A[row * prm.k + ak];
        } else {
            sA[tid.y][tid.x] = int4(0);
        }

        if (bk < prm.k && col < prm.n) {
            sB[tid.y][tid.x] = B[bk * prm.n + col];
        } else {
            sB[tid.y][tid.x] = int4(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0; p < TILE; ++p) {
            int4 av = sA[tid.y][p];
            int4 bv = sB[p][tid.x];

            long ar_h = long(av.x);
            long ar_l = long(av.y);
            long ai_h = long(av.z);
            long ai_l = long(av.w);

            long br_h = long(bv.x);
            long br_l = long(bv.y);
            long bi_h = long(bv.z);
            long bi_l = long(bv.w);

            re_hi  += ar_h * br_h - ai_h * bi_h;
            re_mid += ar_h * br_l + ar_l * br_h - ai_h * bi_l - ai_l * bi_h;

            im_hi  += ar_h * bi_h + ai_h * br_h;
            im_mid += ar_h * bi_l + ar_l * bi_h + ai_h * br_l + ai_l * br_h;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < prm.m && col < prm.n) {
        C[row * prm.n + col] = long4(re_hi, re_mid, im_hi, im_mid);
    }
}
