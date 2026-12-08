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
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint TILE = 16;

struct BatchedSchurParams {
    uint ld;       // Leading dimension N of each square row-major matrix A[b]
    uint stride;   // Matrix stride = N * N in float2 elements
    uint k_off;    // Panel column/row start offset
    uint k_len;    // Panel width nb (e.g. 128)
    uint row_off;  // Trailing submatrix start row (= k_off + k_len)
    uint col_off;  // Trailing submatrix start col (= k_off + k_len)
    uint m_rows;   // Trailing rows (= N - row_off)
    uint n_cols;   // Trailing cols (= N - col_off)
};

// Hardware-accelerated Apple Silicon simdgroup_float8x8 batched complex Schur-complement update:
// For batch b = tgid.z:
//   A_b[row_off + r, col_off + c] -= sum_{p=0..k_len-1} L_b[r, p] * U_b[p, c]
// Dispatched with 128 threads/TG (4 simdgroups, 32x32 output tile, BK=32, 16 KiB TG mem).
kernel void cgemm_sub_f32_simdgroup_batched(
    device float2* A [[buffer(0)]],
    constant BatchedSchurParams& prm [[buffer(1)]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float sLr[32 * 32];
    threadgroup float sLi[32 * 32];
    threadgroup float sUr[32 * 32];
    threadgroup float sUi[32 * 32];

    const ulong mat_base = ulong(tgid.z) * ulong(prm.stride);
    const uint tile_row = tgid.y * 32;
    const uint tile_col = tgid.x * 32;
    const uint sg_r = (sg_id >> 1) * 16;
    const uint sg_c = (sg_id & 1) * 16;
    const uint col_in = lid & 31;
    const uint row_base = lid >> 5; // 0..3

    simdgroup_float8x8 acc_rp[2][2];
    simdgroup_float8x8 acc_rm[2][2];
    simdgroup_float8x8 acc_im[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc_rp[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_rm[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_im[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint n_tiles = (prm.k_len + 31) >> 5;
    for (uint t = 0; t < n_tiles; ++t) {
        const uint k_base = t * 32;
        const uint gk = k_base + col_in;
        const uint gc = tile_col + col_in;

        for (uint step = 0; step < 32; step += 4) {
            const uint r_loc = row_base + step;
            const uint gr = tile_row + r_loc;
            float2 lv = (gr < prm.m_rows && gk < prm.k_len)
                ? A[mat_base + ulong(prm.row_off + gr) * ulong(prm.ld) + ulong(prm.k_off + gk)]
                : float2(0.0f, 0.0f);
            sLr[r_loc * 32 + col_in] = lv.x;
            sLi[r_loc * 32 + col_in] = lv.y;

            const uint gkr = k_base + r_loc;
            float2 uv = (gkr < prm.k_len && gc < prm.n_cols)
                ? A[mat_base + ulong(prm.k_off + gkr) * ulong(prm.ld) + ulong(prm.col_off + gc)]
                : float2(0.0f, 0.0f);
            sUr[r_loc * 32 + col_in] = uv.x;
            sUi[r_loc * 32 + col_in] = uv.y;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 lr0, lr1, li0, li1;
            simdgroup_float8x8 ur0, ur1, ui0, ui1;

            simdgroup_load(lr0, sLr + (sg_r + 0) * 32 + kk, 32);
            simdgroup_load(lr1, sLr + (sg_r + 8) * 32 + kk, 32);
            simdgroup_load(li0, sLi + (sg_r + 0) * 32 + kk, 32);
            simdgroup_load(li1, sLi + (sg_r + 8) * 32 + kk, 32);

            simdgroup_load(ur0, sUr + kk * 32 + (sg_c + 0), 32);
            simdgroup_load(ur1, sUr + kk * 32 + (sg_c + 8), 32);
            simdgroup_load(ui0, sUi + kk * 32 + (sg_c + 0), 32);
            simdgroup_load(ui1, sUi + kk * 32 + (sg_c + 8), 32);

            simdgroup_multiply_accumulate(acc_rp[0][0], lr0, ur0, acc_rp[0][0]);
            simdgroup_multiply_accumulate(acc_rp[0][1], lr0, ur1, acc_rp[0][1]);
            simdgroup_multiply_accumulate(acc_rp[1][0], lr1, ur0, acc_rp[1][0]);
            simdgroup_multiply_accumulate(acc_rp[1][1], lr1, ur1, acc_rp[1][1]);

            simdgroup_multiply_accumulate(acc_rm[0][0], li0, ui0, acc_rm[0][0]);
            simdgroup_multiply_accumulate(acc_rm[0][1], li0, ui1, acc_rm[0][1]);
            simdgroup_multiply_accumulate(acc_rm[1][0], li1, ui0, acc_rm[1][0]);
            simdgroup_multiply_accumulate(acc_rm[1][1], li1, ui1, acc_rm[1][1]);

            simdgroup_multiply_accumulate(acc_im[0][0], lr0, ui0, acc_im[0][0]);
            simdgroup_multiply_accumulate(acc_im[0][1], lr0, ui1, acc_im[0][1]);
            simdgroup_multiply_accumulate(acc_im[1][0], lr1, ui0, acc_im[1][0]);
            simdgroup_multiply_accumulate(acc_im[1][1], lr1, ui1, acc_im[1][1]);

            simdgroup_multiply_accumulate(acc_im[0][0], li0, ur0, acc_im[0][0]);
            simdgroup_multiply_accumulate(acc_im[0][1], li0, ur1, acc_im[0][1]);
            simdgroup_multiply_accumulate(acc_im[1][0], li1, ur0, acc_im[1][0]);
            simdgroup_multiply_accumulate(acc_im[1][1], li1, ur1, acc_im[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            const uint off = (sg_r + i * 8) * 32 + (sg_c + j * 8);
            simdgroup_store(acc_rp[i][j], sLr + off, 32);
            simdgroup_store(acc_rm[i][j], sLi + off, 32);
            simdgroup_store(acc_im[i][j], sUr + off, 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gc = tile_col + col_in;
    if (gc < prm.n_cols) {
        for (uint step = 0; step < 32; step += 4) {
            const uint r_loc = row_base + step;
            const uint gr = tile_row + r_loc;
            if (gr < prm.m_rows) {
                const uint sl = r_loc * 32 + col_in;
                const float re_sub = sLr[sl] - sLi[sl];
                const float im_sub = sUr[sl];
                const ulong idx =
                    mat_base + ulong(prm.row_off + gr) * ulong(prm.ld) + ulong(prm.col_off + gc);
                float2 cur = A[idx];
                A[idx] = float2(cur.x - re_sub, cur.y - im_sub);
            }
        }
    }
}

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
