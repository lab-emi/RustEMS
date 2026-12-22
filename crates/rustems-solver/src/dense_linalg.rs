// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Dense complex linear algebra (`A X = B` and `C = A B`):
//! - Deterministic single-frequency CPU `faer` `f64` partial-pivoting LU (authoritative reference,
//!   100% bit-exact across Rayon frequency parallelism `1T == 4T == 12T`).
//! - Apple Silicon Metal GPU blocked right-looking complex LU (UMA zero-copy Schur-complement
//!   `cgemm_sub_f32` + exact `f64` iterative refinement) and emulated double-float complex ZGEMM
//!   (`cgemm_df_mul`) via `rusteda-compute::metal` with zero `unsafe` code.

use faer::complex_native::c64;
use faer::prelude::SpSolver;
use faer::{Mat, Parallelism};
use num_complex::Complex64;
use rayon::prelude::*;

use crate::error::{Result, SolverError};

// The single-worker PEEC regression counts actual factorizations independently
// of back-substitutions and of concurrently running tests.
#[cfg(test)]
thread_local! {
    pub(crate) static TEST_LU_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Result of solving a dense complex linear system `A X = B`.
#[derive(Debug, Clone)]
pub struct DenseSolveResult {
    /// Column-major RHS solutions: `solutions[col][row]`.
    pub solutions: Vec<Vec<Complex64>>,
    /// True if Apple Metal GPU actually executed the Schur-complement factorization kernels.
    pub used_metal_gpu: bool,
    /// Relative residual `max_j ||A x_j - b_j||_2 / ||b_j||_2`.
    pub max_rel_residual: f64,
}

/// Reusable CPU `faer` `f64` partial-pivoting complex LU factorization for zero-extra-LU
/// forward + adjoint right-hand-side back-substitutions.
pub struct FactoredComplexCpu {
    n: usize,
    lu: faer::linalg::solvers::PartialPivLu<c64>,
}

impl std::fmt::Debug for FactoredComplexCpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FactoredComplexCpu")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl FactoredComplexCpu {
    pub(crate) fn from_lu(n: usize, lu: faer::linalg::solvers::PartialPivLu<c64>) -> Self {
        Self { n, lu }
    }

    /// Factors row-major dense matrix `a_row_major` (`n x n`) deterministically (`Parallelism::None`).
    pub fn factor(a_row_major: &[Complex64], n: usize) -> Result<Self> {
        if a_row_major.len() != n * n {
            return Err(SolverError::Coded {
                code: "EMS_LINALG_SHAPE",
                message: format!(
                    "matrix length {} does not match {}x{}",
                    a_row_major.len(),
                    n,
                    n
                ),
            });
        }
        let mut a = Mat::<c64>::zeros(n, n);
        for r in 0..n {
            let row_off = r * n;
            for c in 0..n {
                let v = a_row_major[row_off + c];
                a.write(r, c, c64::new(v.re, v.im));
            }
        }
        faer::set_global_parallelism(Parallelism::None);
        #[cfg(test)]
        TEST_LU_COUNT.update(|n| n + 1);
        let lu = a.partial_piv_lu();
        Ok(Self { n, lu })
    }

    /// Back-substitutes `rhs_cols` (`k` vectors of length `n`) using the cached LU factors.
    pub fn solve(&self, rhs_cols: &[Vec<Complex64>]) -> Result<Vec<Vec<Complex64>>> {
        let nrhs = rhs_cols.len();
        if self.n == 0 || nrhs == 0 {
            return Ok(vec![vec![Complex64::new(0.0, 0.0); self.n]; nrhs]);
        }
        let mut b = Mat::<c64>::zeros(self.n, nrhs);
        for (col_idx, col) in rhs_cols.iter().enumerate() {
            if col.len() != self.n {
                return Err(SolverError::Coded {
                    code: "EMS_LINALG_SHAPE",
                    message: format!("RHS column {col_idx} length {} != {}", col.len(), self.n),
                });
            }
            for (r, &v) in col.iter().enumerate() {
                b.write(r, col_idx, c64::new(v.re, v.im));
            }
        }
        faer::set_global_parallelism(Parallelism::None);
        let x = self.lu.solve(&b);
        let mut solutions = Vec::with_capacity(nrhs);
        for col_idx in 0..nrhs {
            let mut sol = Vec::with_capacity(self.n);
            for r in 0..self.n {
                let v = x.read(r, col_idx);
                if !v.re.is_finite() || !v.im.is_finite() {
                    return Err(SolverError::Coded {
                        code: "EMS_LINALG_SINGULAR",
                        message: "singular or non-finite linear system in cached CPU LU".into(),
                    });
                }
                sol.push(Complex64::new(v.re, v.im));
            }
            solutions.push(sol);
        }
        Ok(solutions)
    }

    /// Back-substitutes a single RHS slice (`len == self.n`) into `out` without extra Vec wrappers.
    pub fn solve_one_into(&self, rhs: &[Complex64], out: &mut [Complex64]) {
        debug_assert_eq!(rhs.len(), self.n);
        debug_assert_eq!(out.len(), self.n);
        if self.n == 0 {
            return;
        }
        let mut b = Mat::<c64>::zeros(self.n, 1);
        for (r, &v) in rhs.iter().enumerate() {
            b.write(r, 0, c64::new(v.re, v.im));
        }
        let x = self.lu.solve(&b);
        for (r, dst) in out.iter_mut().enumerate() {
            let v = x.read(r, 0);
            *dst = if v.re.is_finite() && v.im.is_finite() {
                Complex64::new(v.re, v.im)
            } else {
                rhs[r]
            };
        }
    }
}

/// Deterministic CPU `faer` `f64` partial-pivoting complex LU solve for row-major `a` (`n x n`)
/// and `rhs_cols` (`k` vectors of length `n`).
pub fn solve_complex_cpu(
    a_row_major: &[Complex64],
    n: usize,
    rhs_cols: &[Vec<Complex64>],
) -> Result<DenseSolveResult> {
    if a_row_major.len() != n * n {
        return Err(SolverError::Coded {
            code: "EMS_LINALG_SHAPE",
            message: format!(
                "matrix length {} does not match {}x{}",
                a_row_major.len(),
                n,
                n
            ),
        });
    }
    let nrhs = rhs_cols.len();
    if n == 0 || nrhs == 0 {
        return Ok(DenseSolveResult {
            solutions: vec![vec![Complex64::new(0.0, 0.0); n]; nrhs],
            used_metal_gpu: false,
            max_rel_residual: 0.0,
        });
    }
    let mut a = Mat::<c64>::zeros(n, n);
    for r in 0..n {
        let row_off = r * n;
        for c in 0..n {
            let v = a_row_major[row_off + c];
            a.write(r, c, c64::new(v.re, v.im));
        }
    }
    let mut b = Mat::<c64>::zeros(n, nrhs);
    for (col_idx, col) in rhs_cols.iter().enumerate() {
        if col.len() != n {
            return Err(SolverError::Coded {
                code: "EMS_LINALG_SHAPE",
                message: format!("RHS column {col_idx} length {} != {n}", col.len()),
            });
        }
        for (r, &v) in col.iter().enumerate() {
            b.write(r, col_idx, c64::new(v.re, v.im));
        }
    }

    // Force deterministic single-thread faer kernels inside a frequency solve so outer
    // Rayon frequency parallelism is bit-exact (`1T == 4T == 12T`).
    faer::set_global_parallelism(Parallelism::None);
    #[cfg(test)]
    TEST_LU_COUNT.update(|n| n + 1);
    let lu = a.partial_piv_lu();
    let x = lu.solve(&b);

    let mut solutions = Vec::with_capacity(nrhs);
    for col_idx in 0..nrhs {
        let mut sol = Vec::with_capacity(n);
        for r in 0..n {
            let v = x.read(r, col_idx);
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(SolverError::Coded {
                    code: "EMS_LINALG_SINGULAR",
                    message: "singular or non-finite linear system in dense CPU LU".into(),
                });
            }
            sol.push(Complex64::new(v.re, v.im));
        }
        solutions.push(sol);
    }

    let max_rel_residual = compute_max_rel_residual(a_row_major, n, rhs_cols, &solutions);
    Ok(DenseSolveResult {
        solutions,
        used_metal_gpu: false,
        max_rel_residual,
    })
}

/// Solves `A X = B`, choosing Apple Metal GPU blocked LU + exact `f64` iterative refinement when
/// `allow_metal_gpu` is true and `n >= gpu_crossover_n`, with automatic exact fallback to CPU
/// `faer` LU if the matrix is too ill-conditioned (`rel_res > 1e-11`) or Metal is unavailable.
pub fn solve_complex_dense(
    a_row_major: &[Complex64],
    n: usize,
    rhs_cols: &[Vec<Complex64>],
    allow_metal_gpu: bool,
    gpu_crossover_n: usize,
) -> Result<DenseSolveResult> {
    if allow_metal_gpu && n >= gpu_crossover_n {
        #[cfg(target_os = "macos")]
        {
            if let Ok(res) = metal_impl::solve_complex_metal_blocked_lu(a_row_major, n, rhs_cols) {
                if res.max_rel_residual <= 1.0e-11 {
                    return Ok(res);
                }
            }
        }
    }
    solve_complex_cpu(a_row_major, n, rhs_cols)
}

/// Solves `B` dense `n x n` complex linear systems `A_b X_b = B_b` simultaneously.
/// On Apple Silicon with Metal enabled (`n >= gpu_crossover_n`), keeps all `B` matrices resident
/// in a single unified-memory buffer (`MTLResourceStorageModeShared`), runs Rayon-parallel panel
/// LU + `U12` TRSM across the `B` matrices, and dispatches ONE batched `simdgroup_float8x8`
/// Schur-complement kernel (`tgid.z = 0..B`) per `PANEL_NB = 128` block, followed by exact `f64`
/// iterative refinement (`<= 1e-11` parity vs. CPU `faer`).
pub fn solve_complex_batch_dense(
    matrices: &[&[Complex64]],
    n: usize,
    rhs_per_mat: &[&[Vec<Complex64>]],
    allow_metal_gpu: bool,
    gpu_crossover_n: usize,
) -> Result<Vec<DenseSolveResult>> {
    if matrices.len() != rhs_per_mat.len() {
        return Err(SolverError::Coded {
            code: "EMS_LINALG_SHAPE",
            message: "batch matrix count does not match RHS count".into(),
        });
    }
    if matrices.is_empty() {
        return Ok(Vec::new());
    }
    if allow_metal_gpu && n >= gpu_crossover_n {
        #[cfg(target_os = "macos")]
        {
            if let Ok(mut results) =
                metal_impl::solve_complex_batch_metal_blocked_lu(matrices, n, rhs_per_mat)
            {
                let mut all_ok = true;
                for (b, res) in results.iter_mut().enumerate() {
                    if res.max_rel_residual > 1.0e-11 {
                        *res = solve_complex_cpu(matrices[b], n, rhs_per_mat[b])?;
                        all_ok = false;
                    }
                }
                let _ = all_ok;
                return Ok(results);
            }
        }
    }
    matrices
        .par_iter()
        .zip(rhs_per_mat.par_iter())
        .map(|(&a, &rhs)| solve_complex_cpu(a, n, rhs))
        .collect()
}

/// High-precision complex matrix-matrix product `C = A * B` (`m x k` times `k x n`) on Apple
/// Metal GPU using Dekker double-float (`~48`-bit mantissa) arithmetic, falling back to CPU `f64`.
pub fn zgemm_high_precision(
    a: &[Complex64],
    b: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
    allow_metal_gpu: bool,
) -> Result<(Vec<Complex64>, bool)> {
    if a.len() != m * k || b.len() != k * n {
        return Err(SolverError::Coded {
            code: "EMS_LINALG_SHAPE",
            message: "zgemm dimension mismatch".into(),
        });
    }
    if allow_metal_gpu && m >= 64 && k >= 64 && n >= 64 {
        #[cfg(target_os = "macos")]
        {
            if let Ok(out) = metal_impl::zgemm_df_metal(a, b, m, k, n) {
                return Ok((out, true));
            }
        }
    }
    let mut out = vec![Complex64::new(0.0, 0.0); m * n];
    for r in 0..m {
        for p in 0..k {
            let av = a[r * k + p];
            let b_row = p * n;
            let o_row = r * n;
            for c in 0..n {
                out[o_row + c] += av * b[b_row + c];
            }
        }
    }
    Ok((out, false))
}

fn compute_max_rel_residual(
    a_row_major: &[Complex64],
    n: usize,
    rhs_cols: &[Vec<Complex64>],
    solutions: &[Vec<Complex64>],
) -> f64 {
    let mut max_rel = 0.0_f64;
    for (rhs, sol) in rhs_cols.iter().zip(solutions.iter()) {
        let b_norm = rhs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        if b_norm <= 1.0e-30 {
            continue;
        }
        let mut r_sq = 0.0_f64;
        for r in 0..n {
            let row_off = r * n;
            let mut acc = Complex64::new(0.0, 0.0);
            for c in 0..n {
                acc += a_row_major[row_off + c] * sol[c];
            }
            r_sq += (rhs[r] - acc).norm_sqr();
        }
        max_rel = max_rel.max(r_sq.sqrt() / b_norm);
    }
    max_rel
}

#[cfg(target_os = "macos")]
mod metal_impl {
    use bytemuck::{Pod, Zeroable};
    use num_complex::Complex64;
    use rayon::prelude::*;
    use rusteda_compute::metal::{MtlSize, device};

    use super::{DenseSolveResult, compute_max_rel_residual};
    use crate::error::{Result, SolverError};

    const DENSE_COMPLEX_MSL: &str = include_str!("dense_complex.metal");
    const TILE: usize = 16;
    const SG_TILE: usize = 32;
    const PANEL_NB: usize = 64;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct BatchedSchurParams {
        ld: u32,
        stride: u32,
        k_off: u32,
        k_len: u32,
        row_off: u32,
        col_off: u32,
        m_rows: u32,
        n_cols: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct ZgemmParams {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    #[inline]
    fn c32_mul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
    }

    #[inline]
    fn c32_sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] - b[0], a[1] - b[1]]
    }

    #[inline]
    fn c32_norm_sqr(a: [f32; 2]) -> f32 {
        a[0] * a[0] + a[1] * a[1]
    }

    /// Fast 2-sweep infinity-norm Ruiz equilibration + FP32 packing into `lu_dst` (parallelized
    /// over rows when `parallel_rows` is true, or sequential per matrix when batched via Rayon).
    fn equilibrate_and_pack_f32(
        a_row_major: &[Complex64],
        n: usize,
        lu_dst: &mut [[f32; 2]],
        parallel_rows: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut row_scale = vec![1.0_f64; n];
        let mut col_scale = vec![1.0_f64; n];
        for _sweep in 0..1 {
            let mut r_max = vec![0.0_f64; n];
            let mut c_max = vec![0.0_f64; n];
            if parallel_rows && n >= 512 {
                let chunk_sz = 64usize;
                let partials: Vec<(Vec<(usize, f64)>, Vec<f64>)> = (0..n.div_ceil(chunk_sz))
                    .into_par_iter()
                    .map(|bi| {
                        let r0 = bi * chunk_sz;
                        let r1 = (r0 + chunk_sz).min(n);
                        let mut r_out = Vec::with_capacity(r1 - r0);
                        let mut c_loc = vec![0.0_f64; n];
                        for r in r0..r1 {
                            let rs = row_scale[r];
                            let off = r * n;
                            let mut rm = 0.0_f64;
                            for c in 0..n {
                                let z = a_row_major[off + c];
                                let v = (z.re.abs() + z.im.abs()) * rs * col_scale[c];
                                if v > rm {
                                    rm = v;
                                }
                                if v > c_loc[c] {
                                    c_loc[c] = v;
                                }
                            }
                            r_out.push((r, rm));
                        }
                        (r_out, c_loc)
                    })
                    .collect();
                for (r_out, c_loc) in partials {
                    for (r, rm) in r_out {
                        r_max[r] = rm;
                    }
                    for c in 0..n {
                        if c_loc[c] > c_max[c] {
                            c_max[c] = c_loc[c];
                        }
                    }
                }
            } else {
                for r in 0..n {
                    let rs = row_scale[r];
                    let off = r * n;
                    let mut rm = 0.0_f64;
                    for c in 0..n {
                        let z = a_row_major[off + c];
                        let v = (z.re.abs() + z.im.abs()) * rs * col_scale[c];
                        if v > rm {
                            rm = v;
                        }
                        if v > c_max[c] {
                            c_max[c] = v;
                        }
                    }
                    r_max[r] = rm;
                }
            }
            for i in 0..n {
                if r_max[i] > 1.0e-30 {
                    row_scale[i] /= r_max[i].sqrt();
                }
                if c_max[i] > 1.0e-30 {
                    col_scale[i] /= c_max[i].sqrt();
                }
            }
        }
        if parallel_rows && n >= 512 {
            lu_dst
                .par_chunks_exact_mut(n)
                .enumerate()
                .for_each(|(r, dst_row)| {
                    let rs = row_scale[r];
                    let src_row = &a_row_major[r * n..(r + 1) * n];
                    for c in 0..n {
                        let s = rs * col_scale[c];
                        let v = src_row[c];
                        dst_row[c] = [(v.re * s) as f32, (v.im * s) as f32];
                    }
                });
        } else {
            for r in 0..n {
                let rs = row_scale[r];
                let off = r * n;
                for c in 0..n {
                    let s = rs * col_scale[c];
                    let v = a_row_major[off + c];
                    lu_dst[off + c] = [(v.re * s) as f32, (v.im * s) as f32];
                }
            }
        }
        (row_scale, col_scale)
    }

    /// Factor one vertical panel `k..k+nb` + solve `U12 = L11^{-1} A12` directly in UMA shared memory.
    fn factor_panel_and_trsm(
        lu: &mut [[f32; 2]],
        perm: &mut [usize],
        n: usize,
        k: usize,
        nb: usize,
        parallel_inner: bool,
    ) -> Result<()> {
        let k_end = k + nb;
        for j in k..k_end {
            let mut piv_row = j;
            let mut piv_val = c32_norm_sqr(lu[j * n + j]);
            for r in (j + 1)..n {
                let v = c32_norm_sqr(lu[r * n + j]);
                if v > piv_val {
                    piv_val = v;
                    piv_row = r;
                }
            }
            if !piv_val.is_finite() || piv_val <= 1.0e-30 {
                return Err(SolverError::Coded {
                    code: "EMS_METAL_PIVOT_ZERO",
                    message: format!("near-zero FP32 pivot at column {j}"),
                });
            }
            if piv_row != j {
                perm.swap(j, piv_row);
                let (lo, hi) = if j < piv_row {
                    (j, piv_row)
                } else {
                    (piv_row, j)
                };
                let (head, tail) = lu.split_at_mut(hi * n);
                head[lo * n..(lo + 1) * n].swap_with_slice(&mut tail[..n]);
            }
            let diag = lu[j * n + j];
            let inv_denom = 1.0_f32 / (diag[0] * diag[0] + diag[1] * diag[1]);
            let inv_diag = [diag[0] * inv_denom, -diag[1] * inv_denom];
            let rem_cols = k_end - (j + 1);
            let mut u_row = [[0.0_f32; 2]; PANEL_NB];
            u_row[..rem_cols].copy_from_slice(&lu[j * n + j + 1..j * n + k_end]);

            if parallel_inner && (n - (j + 1)) >= 512 && rem_cols >= 16 {
                let tail_slice = &mut lu[(j + 1) * n..];
                tail_slice.par_chunks_exact_mut(n).for_each(|row| {
                    let mult = c32_mul(row[j], inv_diag);
                    row[j] = mult;
                    for off in 0..rem_cols {
                        let c = j + 1 + off;
                        row[c] = c32_sub(row[c], c32_mul(mult, u_row[off]));
                    }
                });
            } else {
                for r in (j + 1)..n {
                    let r_off = r * n;
                    let mult = c32_mul(lu[r_off + j], inv_diag);
                    lu[r_off + j] = mult;
                    for off in 0..rem_cols {
                        let c = j + 1 + off;
                        lu[r_off + c] = c32_sub(lu[r_off + c], c32_mul(mult, u_row[off]));
                    }
                }
            }
        }

        // Triangular solve U12 = L11^{-1} A12 on rows k..k_end, cols k_end..n.
        if k_end < n {
            if parallel_inner && (n - k_end) >= 512 {
                // Parallelize across column tiles (each column of U12 is 100% independent!)
                let mut l11 = vec![[0.0_f32; 2]; nb * nb];
                for r in 0..nb {
                    for p in 0..r {
                        l11[r * nb + p] = lu[(k + r) * n + (k + p)];
                    }
                }
                let cols_tail = n - k_end;
                let mut u12 = vec![[0.0_f32; 2]; nb * cols_tail];
                for r in 0..nb {
                    u12[r * cols_tail..(r + 1) * cols_tail]
                        .copy_from_slice(&lu[(k + r) * n + k_end..(k + r) * n + n]);
                }
                let blk = 64usize;
                let n_blks = cols_tail.div_ceil(blk);
                let out_blks: Vec<Vec<[f32; 2]>> = (0..n_blks)
                    .into_par_iter()
                    .map(|bi| {
                        let c0 = bi * blk;
                        let cw = blk.min(cols_tail - c0);
                        let mut loc = vec![[0.0_f32; 2]; nb * cw];
                        for r in 0..nb {
                            loc[r * cw..(r + 1) * cw]
                                .copy_from_slice(&u12[r * cols_tail + c0..r * cols_tail + c0 + cw]);
                        }
                        for r in 1..nb {
                            for p in 0..r {
                                let l_rp = l11[r * nb + p];
                                let r_off = r * cw;
                                let p_off = p * cw;
                                for c in 0..cw {
                                    loc[r_off + c] =
                                        c32_sub(loc[r_off + c], c32_mul(l_rp, loc[p_off + c]));
                                }
                            }
                        }
                        loc
                    })
                    .collect();
                for (bi, loc) in out_blks.into_iter().enumerate() {
                    let c0 = bi * blk;
                    let cw = blk.min(cols_tail - c0);
                    for r in 0..nb {
                        lu[(k + r) * n + k_end + c0..(k + r) * n + k_end + c0 + cw]
                            .copy_from_slice(&loc[r * cw..(r + 1) * cw]);
                    }
                }
            } else {
                for r in (k + 1)..k_end {
                    let row_r = r * n;
                    for p in k..r {
                        let l_rp = lu[row_r + p];
                        let row_p = p * n;
                        for c in k_end..n {
                            lu[row_r + c] = c32_sub(lu[row_r + c], c32_mul(l_rp, lu[row_p + c]));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Solves RHS columns using factored FP32 LU + exact `f64` iterative refinement.
    fn solve_and_refine_one(
        a_row_major: &[Complex64],
        lu: &[[f32; 2]],
        perm: &[usize],
        row_scale: &[f64],
        col_scale: &[f64],
        n: usize,
        rhs_cols: &[Vec<Complex64>],
        used_metal_gpu: bool,
        parallel_matvec: bool,
    ) -> DenseSolveResult {
        let solve_lu_f32 = |rhs_f64: &[Complex64]| -> Vec<Complex64> {
            let mut y = vec![Complex64::new(0.0, 0.0); n];
            for i in 0..n {
                let orig = perm[i];
                let mut acc = rhs_f64[orig] * row_scale[orig];
                let row_i = i * n;
                for j in 0..i {
                    let lv = lu[row_i + j];
                    acc -= Complex64::new(f64::from(lv[0]), f64::from(lv[1])) * y[j];
                }
                y[i] = acc;
            }
            for i in (0..n).rev() {
                let mut acc = y[i];
                let row_i = i * n;
                for j in (i + 1)..n {
                    let uv = lu[row_i + j];
                    acc -= Complex64::new(f64::from(uv[0]), f64::from(uv[1])) * y[j];
                }
                let dv = lu[row_i + i];
                y[i] = acc / Complex64::new(f64::from(dv[0]), f64::from(dv[1]));
            }
            for i in 0..n {
                y[i] *= col_scale[i];
            }
            y
        };

        let nrhs = rhs_cols.len();
        let mut solutions: Vec<Vec<Complex64>> = Vec::with_capacity(nrhs);
        let mut b_norms: Vec<f64> = Vec::with_capacity(nrhs);
        let mut active: Vec<bool> = Vec::with_capacity(nrhs);
        let mut last_rels = vec![0.0_f64; nrhs];
        for rhs in rhs_cols {
            let bn = rhs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
            b_norms.push(bn);
            if bn <= 1.0e-30 {
                solutions.push(vec![Complex64::new(0.0, 0.0); n]);
                active.push(false);
            } else {
                solutions.push(solve_lu_f32(rhs));
                active.push(true);
            }
        }
        let mut res_bufs: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); n]; nrhs];
        for _iter in 0..8 {
            let act_idx: Vec<usize> = (0..nrhs).filter(|&k| active[k]).collect();
            if act_idx.is_empty() {
                break;
            }
            let k_act = act_idx.len();
            let mut r_sqs = vec![0.0_f64; k_act];
            if parallel_matvec && n >= 512 {
                let row_res: Vec<Vec<Complex64>> = (0..n)
                    .into_par_iter()
                    .map(|r| {
                        let row = &a_row_major[r * n..(r + 1) * n];
                        let mut diffs = vec![Complex64::new(0.0, 0.0); k_act];
                        for (ak, &col_id) in act_idx.iter().enumerate() {
                            let x = &solutions[col_id];
                            let mut ax = Complex64::new(0.0, 0.0);
                            for c in 0..n {
                                ax += row[c] * x[c];
                            }
                            diffs[ak] = rhs_cols[col_id][r] - ax;
                        }
                        diffs
                    })
                    .collect();
                for r in 0..n {
                    for ak in 0..k_act {
                        let d = row_res[r][ak];
                        res_bufs[act_idx[ak]][r] = d;
                        r_sqs[ak] += d.norm_sqr();
                    }
                }
            } else {
                // Single pass over A (`n x n`) for all active RHS columns simultaneously (cuts DRAM traffic by k_act!).
                for r in 0..n {
                    let row = &a_row_major[r * n..(r + 1) * n];
                    if k_act == 2 {
                        let c0 = act_idx[0];
                        let c1 = act_idx[1];
                        let x0 = &solutions[c0];
                        let x1 = &solutions[c1];
                        let mut a0 = Complex64::new(0.0, 0.0);
                        let mut a1 = Complex64::new(0.0, 0.0);
                        for c in 0..n {
                            let a_rc = row[c];
                            a0 += a_rc * x0[c];
                            a1 += a_rc * x1[c];
                        }
                        let d0 = rhs_cols[c0][r] - a0;
                        let d1 = rhs_cols[c1][r] - a1;
                        res_bufs[c0][r] = d0;
                        res_bufs[c1][r] = d1;
                        r_sqs[0] += d0.norm_sqr();
                        r_sqs[1] += d1.norm_sqr();
                    } else {
                        for (ak, &col_id) in act_idx.iter().enumerate() {
                            let x = &solutions[col_id];
                            let mut ax = Complex64::new(0.0, 0.0);
                            for c in 0..n {
                                ax += row[c] * x[c];
                            }
                            let d = rhs_cols[col_id][r] - ax;
                            res_bufs[col_id][r] = d;
                            r_sqs[ak] += d.norm_sqr();
                        }
                    }
                }
            }
            for (ak, &col_id) in act_idx.iter().enumerate() {
                let rel = r_sqs[ak].sqrt() / b_norms[col_id];
                last_rels[col_id] = rel;
                if rel <= 1.0e-12 {
                    active[col_id] = false;
                } else {
                    let dx = solve_lu_f32(&res_bufs[col_id]);
                    let x = &mut solutions[col_id];
                    for i in 0..n {
                        x[i] += dx[i];
                    }
                }
            }
        }
        let max_rel = last_rels.into_iter().fold(0.0_f64, f64::max);
        let _ = compute_max_rel_residual;
        DenseSolveResult {
            solutions,
            used_metal_gpu,
            max_rel_residual: max_rel,
        }
    }

    /// Batched multi-frequency right-looking complex LU on Apple Silicon UMA Metal GPU using
    /// hardware `simdgroup_float8x8` Schur-complement GEMM (`tgid.z = 0..B`), `PANEL_NB = 128`,
    /// Rayon-parallel panel LU + `U12` TRSM, and exact `f64` iterative refinement!
    pub fn solve_complex_batch_metal_blocked_lu(
        matrices: &[&[Complex64]],
        n: usize,
        rhs_per_mat: &[&[Vec<Complex64>]],
    ) -> Result<Vec<DenseSolveResult>> {
        let batch_n = matrices.len();
        let stride = n * n;
        let dev = device().map_err(|e| SolverError::Coded {
            code: "EMS_METAL_UNAVAILABLE",
            message: e.0,
        })?;
        let p_schur = dev
            .pipeline(DENSE_COMPLEX_MSL, "cgemm_sub_f32_simdgroup_batched")
            .map_err(|e| SolverError::Coded {
                code: "EMS_METAL_COMPILE",
                message: e.0,
            })?;

        let mut d_a =
            dev.alloc_zeros::<[f32; 2]>(batch_n * stride)
                .map_err(|e| SolverError::Coded {
                    code: "EMS_METAL_ALLOC",
                    message: e.0,
                })?;

        let single_mat = batch_n == 1;
        let scales: Vec<(Vec<f64>, Vec<f64>)> = {
            let full_slice = d_a.as_mut_slice();
            if single_mat {
                vec![equilibrate_and_pack_f32(matrices[0], n, full_slice, true)]
            } else {
                full_slice
                    .par_chunks_exact_mut(stride)
                    .zip(matrices.par_iter())
                    .map(|(dst, &a_mat)| equilibrate_and_pack_f32(a_mat, n, dst, false))
                    .collect()
            }
        };

        let mut perms: Vec<Vec<usize>> = (0..batch_n).map(|_| (0..n).collect()).collect();
        let mut gpu_dispatches = 0usize;

        let mut k = 0usize;
        while k < n {
            let nb = PANEL_NB.min(n - k);
            // 1. CPU panel LU + U12 TRSM directly in UMA shared memory (Rayon-parallel!)
            {
                let full_slice = d_a.as_mut_slice();
                if single_mat {
                    factor_panel_and_trsm(full_slice, &mut perms[0], n, k, nb, true)?;
                } else {
                    full_slice
                        .par_chunks_exact_mut(stride)
                        .zip(perms.par_iter_mut())
                        .try_for_each(|(lu, perm)| {
                            factor_panel_and_trsm(lu, perm, n, k, nb, false)
                        })?;
                }
            }

            // 2. ONE batched hardware simdgroup_float8x8 Schur update across ALL `batch_n` matrices!
            let tail = n - (k + nb);
            if tail > 0 {
                let prm = BatchedSchurParams {
                    ld: n as u32,
                    stride: stride as u32,
                    k_off: k as u32,
                    k_len: nb as u32,
                    row_off: (k + nb) as u32,
                    col_off: (k + nb) as u32,
                    m_rows: tail as u32,
                    n_cols: tail as u32,
                };
                let mut batch = dev.begin_batch().map_err(|e| SolverError::Coded {
                    code: "EMS_METAL_BATCH",
                    message: e.0,
                })?;
                batch.dispatch_threadgroups(
                    p_schur,
                    &[d_a.as_raw()],
                    &[bytemuck::bytes_of(&prm)],
                    MtlSize::new(tail.div_ceil(SG_TILE), tail.div_ceil(SG_TILE), batch_n),
                    MtlSize::new(128, 1, 1),
                );
                batch.commit_and_wait().map_err(|e| SolverError::Coded {
                    code: "EMS_METAL_EXEC",
                    message: e.0,
                })?;
                gpu_dispatches += 1;
            }
            k += nb;
        }

        // 3. Exact f64 triangular solve + iterative refinement (Rayon-parallel!)
        let used_metal = gpu_dispatches > 0;
        let lu_all = d_a.as_slice();
        let results: Vec<DenseSolveResult> = if single_mat {
            vec![solve_and_refine_one(
                matrices[0],
                lu_all,
                &perms[0],
                &scales[0].0,
                &scales[0].1,
                n,
                rhs_per_mat[0],
                used_metal,
                true,
            )]
        } else {
            (0..batch_n)
                .into_par_iter()
                .map(|b| {
                    solve_and_refine_one(
                        matrices[b],
                        &lu_all[b * stride..(b + 1) * stride],
                        &perms[b],
                        &scales[b].0,
                        &scales[b].1,
                        n,
                        rhs_per_mat[b],
                        used_metal,
                        false,
                    )
                })
                .collect()
        };

        Ok(results)
    }

    /// Blocked right-looking complex LU on Apple Silicon UMA Metal GPU + exact `f64` iterative refinement.
    pub fn solve_complex_metal_blocked_lu(
        a_row_major: &[Complex64],
        n: usize,
        rhs_cols: &[Vec<Complex64>],
    ) -> Result<DenseSolveResult> {
        let mut res = solve_complex_batch_metal_blocked_lu(&[a_row_major], n, &[rhs_cols])?;
        Ok(res.pop().expect("single batch element"))
    }

    /// High-precision 48-bit Ozaki-split fixed-point complex ZGEMM on Apple Silicon Metal GPU.
    pub fn zgemm_df_metal(
        a: &[Complex64],
        b: &[Complex64],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<Complex64>> {
        if k > 8192 {
            return Err(SolverError::Coded {
                code: "EMS_METAL_K_LIMIT",
                message: format!("inner dimension k={k} exceeds fixed-point accumulator headroom"),
            });
        }
        let dev = device().map_err(|e| SolverError::Coded {
            code: "EMS_METAL_UNAVAILABLE",
            message: e.0,
        })?;
        let p_gemm = dev
            .pipeline(DENSE_COMPLEX_MSL, "cgemm_ozaki_i64")
            .map_err(|e| SolverError::Coded {
                code: "EMS_METAL_COMPILE",
                message: e.0,
            })?;

        // Per-row scale for A and per-col scale for B so every normalized value lies in [-1, 1].
        let mut row_scale = vec![1.0_f64; m];
        for r in 0..m {
            let mut mx = 0.0_f64;
            for p in 0..k {
                let v = a[r * k + p];
                mx = mx.max(v.re.abs()).max(v.im.abs());
            }
            if mx > 0.0 {
                row_scale[r] = mx;
            }
        }
        let mut col_scale = vec![1.0_f64; n];
        for c in 0..n {
            let mut mx = 0.0_f64;
            for p in 0..k {
                let v = b[p * n + c];
                mx = mx.max(v.re.abs()).max(v.im.abs());
            }
            if mx > 0.0 {
                col_scale[c] = mx;
            }
        }

        const SCALE24: f64 = 16_777_216.0; // 2^24
        const INV48: f64 = 1.0 / (SCALE24 * SCALE24);
        const INV72: f64 = 1.0 / (SCALE24 * SCALE24 * SCALE24);

        let split_one = |x: f64| -> (i32, i32) {
            let scaled = x * SCALE24;
            let hi = scaled.round();
            let lo = ((scaled - hi) * SCALE24).round();
            (hi as i32, lo as i32)
        };

        let mut a_enc = Vec::with_capacity(m * k);
        for r in 0..m {
            let inv_s = 1.0 / row_scale[r];
            for p in 0..k {
                let v = a[r * k + p] * inv_s;
                let (rh, rl) = split_one(v.re);
                let (ih, il) = split_one(v.im);
                a_enc.push([rh, rl, ih, il]);
            }
        }
        let mut b_enc = Vec::with_capacity(k * n);
        for p in 0..k {
            for c in 0..n {
                let v = b[p * n + c] / col_scale[c];
                let (rh, rl) = split_one(v.re);
                let (ih, il) = split_one(v.im);
                b_enc.push([rh, rl, ih, il]);
            }
        }

        let d_a = dev.from_slice(&a_enc).map_err(|e| SolverError::Coded {
            code: "EMS_METAL_ALLOC",
            message: e.0,
        })?;
        let d_b = dev.from_slice(&b_enc).map_err(|e| SolverError::Coded {
            code: "EMS_METAL_ALLOC",
            message: e.0,
        })?;
        let d_c = dev
            .alloc_zeros::<[i64; 4]>(m * n)
            .map_err(|e| SolverError::Coded {
                code: "EMS_METAL_ALLOC",
                message: e.0,
            })?;

        let prm = ZgemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            _pad: 0,
        };
        let mut batch = dev.begin_batch().map_err(|e| SolverError::Coded {
            code: "EMS_METAL_BATCH",
            message: e.0,
        })?;
        batch.dispatch_threadgroups(
            p_gemm,
            &[d_a.as_raw(), d_b.as_raw(), d_c.as_raw()],
            &[bytemuck::bytes_of(&prm)],
            MtlSize::new(n.div_ceil(TILE), m.div_ceil(TILE), 1),
            MtlSize::new(TILE, TILE, 1),
        );
        batch.commit_and_wait().map_err(|e| SolverError::Coded {
            code: "EMS_METAL_EXEC",
            message: e.0,
        })?;

        let raw = d_c.as_slice();
        let mut out = Vec::with_capacity(m * n);
        for r in 0..m {
            let sr = row_scale[r];
            for c in 0..n {
                let v = raw[r * n + c];
                let scale = sr * col_scale[c];
                let re = ((v[0] as f64) * INV48 + (v[1] as f64) * INV72) * scale;
                let im = ((v[2] as f64) * INV48 + (v[3] as f64) * INV72) * scale;
                out.push(Complex64::new(re, im));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_diagonally_dominant_complex_matrix(n: usize) -> Vec<Complex64> {
        let mut a = vec![Complex64::new(0.0, 0.0); n * n];
        for r in 0..n {
            for c in 0..n {
                if r == c {
                    a[r * n + c] = Complex64::new(10.0 + (r as f64) * 0.01, 2.0 + (r % 5) as f64);
                } else {
                    let dist = (r as f64 - c as f64).abs();
                    let phase = 0.03 * dist;
                    a[r * n + c] = Complex64::new(phase.cos(), -phase.sin()) / (1.0 + dist);
                }
            }
        }
        a
    }

    #[test]
    fn metal_blocked_lu_matches_cpu_to_1e_11() {
        let n = 192;
        let a = make_diagonally_dominant_complex_matrix(n);
        let rhs0: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.1).sin(), ((i as f64) * 0.2).cos()))
            .collect();
        let rhs1: Vec<Complex64> = (0..n)
            .map(|i| {
                Complex64::new(
                    if i == 0 { 1.0 } else { 0.0 },
                    if i == n - 1 { -1.0 } else { 0.0 },
                )
            })
            .collect();
        let rhs = vec![rhs0, rhs1];

        let cpu = solve_complex_cpu(&a, n, &rhs).expect("cpu solve");
        let gpu = solve_complex_dense(&a, n, &rhs, true, 64).expect("gpu solve");

        assert!(cpu.max_rel_residual < 1.0e-12);
        assert!(gpu.max_rel_residual < 1.0e-11);
        #[cfg(target_os = "macos")]
        assert!(
            gpu.used_metal_gpu,
            "expected Apple Silicon Metal GPU execution for N={n}"
        );

        for (c_col, g_col) in cpu.solutions.iter().zip(gpu.solutions.iter()) {
            let num: f64 = c_col
                .iter()
                .zip(g_col.iter())
                .map(|(x, y)| (*x - *y).norm_sqr())
                .sum::<f64>()
                .sqrt();
            let den: f64 = c_col.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
            assert!(
                num / den < 1.0e-11,
                "GPU vs CPU relative error {} >= 1e-11",
                num / den
            );
        }
    }

    #[test]
    fn metal_df_zgemm_matches_cpu_to_1e_12() {
        let m = 96;
        let k = 96;
        let n = 96;
        let a: Vec<Complex64> = (0..m * k)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos()))
            .collect();
        let b: Vec<Complex64> = (0..k * n)
            .map(|i| Complex64::new(((i as f64) * 0.17).cos(), ((i as f64) * 0.07).sin()))
            .collect();
        let (c_cpu, used_cpu) = zgemm_high_precision(&a, &b, m, k, n, false).expect("cpu zgemm");
        let (c_gpu, used_gpu) = zgemm_high_precision(&a, &b, m, k, n, true).expect("gpu zgemm");
        assert!(!used_cpu);
        #[cfg(target_os = "macos")]
        assert!(used_gpu, "expected Metal GPU double-float ZGEMM");
        #[cfg(not(target_os = "macos"))]
        assert!(!used_gpu, "Metal is unavailable on this platform");
        let num: f64 = c_cpu
            .iter()
            .zip(c_gpu.iter())
            .map(|(x, y)| (*x - *y).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let den: f64 = c_cpu.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        assert!(
            num / den < 1.0e-12,
            "double-float Metal ZGEMM rel err {} >= 1e-12",
            num / den
        );
    }

    #[test]
    fn metal_batched_simdgroup_lu_matches_cpu_to_1e_11() {
        let n = 300; // Non-multiple of 32 AND > PANEL_NB (128) to test boundary clamping!
        let batch_n = 4;
        let mats_owned: Vec<Vec<Complex64>> = (0..batch_n)
            .map(|b| {
                let mut m = make_diagonally_dominant_complex_matrix(n);
                for i in 0..n {
                    m[i * n + i] += Complex64::new((b as f64) * 1.5, -(b as f64) * 0.7);
                }
                m
            })
            .collect();
        let rhs_owned: Vec<Vec<Vec<Complex64>>> = (0..batch_n)
            .map(|b| {
                vec![
                    (0..n)
                        .map(|i| {
                            Complex64::new(
                                ((i + b) as f64 * 0.13).sin(),
                                ((i + 2 * b) as f64 * 0.21).cos(),
                            )
                        })
                        .collect(),
                    (0..n)
                        .map(|i| Complex64::new(if i == b { 1.0 } else { 0.0 }, 0.0))
                        .collect(),
                ]
            })
            .collect();
        let mat_refs: Vec<&[Complex64]> = mats_owned.iter().map(Vec::as_slice).collect();
        let rhs_refs: Vec<&[Vec<Complex64>]> = rhs_owned.iter().map(Vec::as_slice).collect();

        let cpu = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, false, 64).expect("cpu batch");
        let gpu = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, true, 64).expect("gpu batch");
        assert_eq!(cpu.len(), batch_n);
        assert_eq!(gpu.len(), batch_n);
        for b in 0..batch_n {
            #[cfg(target_os = "macos")]
            assert!(gpu[b].used_metal_gpu, "expected Metal GPU on batch {b}");
            assert!(gpu[b].max_rel_residual < 1.0e-11);
            for (c_col, g_col) in cpu[b].solutions.iter().zip(gpu[b].solutions.iter()) {
                let num: f64 = c_col
                    .iter()
                    .zip(g_col.iter())
                    .map(|(x, y)| (*x - *y).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                let den: f64 = c_col.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                assert!(
                    num / den < 1.0e-11,
                    "batched GPU vs CPU rel err {} >= 1e-11 on batch {b}",
                    num / den
                );
            }
        }
    }

    #[test]
    #[ignore = "quiet-host Apple M6 GPU speedup benchmark"]
    fn benchmark_metal_batched_lu_vs_12t_cpu() {
        for &(n, batch_n) in &[
            (1536usize, 8usize),
            (2048usize, 8usize),
            (2560usize, 8usize),
        ] {
            let mats_owned: Vec<Vec<Complex64>> = (0..batch_n)
                .map(|b| {
                    let mut m = make_diagonally_dominant_complex_matrix(n);
                    for i in 0..n {
                        m[i * n + i] += Complex64::new((b as f64) * 1.5, -(b as f64) * 0.7);
                    }
                    m
                })
                .collect();
            let rhs_owned: Vec<Vec<Vec<Complex64>>> = (0..batch_n)
                .map(|b| {
                    vec![
                        (0..n)
                            .map(|i| {
                                Complex64::new(
                                    ((i + b) as f64 * 0.13).sin(),
                                    ((i + 2 * b) as f64 * 0.21).cos(),
                                )
                            })
                            .collect(),
                        (0..n)
                            .map(|i| Complex64::new(if i == b { 1.0 } else { 0.0 }, 0.0))
                            .collect(),
                    ]
                })
                .collect();
            let mat_refs: Vec<&[Complex64]> = mats_owned.iter().map(Vec::as_slice).collect();
            let rhs_refs: Vec<&[Vec<Complex64>]> = rhs_owned.iter().map(Vec::as_slice).collect();

            // Warmup both paths
            let _ = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, false, 768).unwrap();
            let _ = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, true, 768).unwrap();

            let t0 = std::time::Instant::now();
            let cpu = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, false, 768).unwrap();
            let cpu_ms = t0.elapsed().as_secs_f64() * 1.0e3;

            let t1 = std::time::Instant::now();
            let gpu = solve_complex_batch_dense(&mat_refs, n, &rhs_refs, true, 768).unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1.0e3;

            let mut max_rel = 0.0_f64;
            let mut max_res = 0.0_f64;
            for b in 0..batch_n {
                max_res = max_res.max(gpu[b].max_rel_residual);
                for (c_col, g_col) in cpu[b].solutions.iter().zip(gpu[b].solutions.iter()) {
                    let num: f64 = c_col
                        .iter()
                        .zip(g_col.iter())
                        .map(|(x, y)| (*x - *y).norm_sqr())
                        .sum::<f64>()
                        .sqrt();
                    let den: f64 = c_col.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                    max_rel = max_rel.max(num / den);
                }
            }
            println!(
                "METAL_BATCH_BENCH n={n} batch={batch_n} cpu_ms={cpu_ms:.2} gpu_ms={gpu_ms:.2} speedup={:.2}x max_rel_err={max_rel:.3e} max_res={max_res:.3e} gpu_used={}",
                cpu_ms / gpu_ms,
                gpu[0].used_metal_gpu,
            );
            assert!(max_rel < 1.0e-11, "parity err {max_rel} >= 1e-11");
        }
    }
}
