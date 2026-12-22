// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Adaptive Frequency Sampling (AFS) via barycentric rational interpolation (AAA algorithm,
//! Nakatsukasa-Sète-Trefethen 2018) for broadband EM sweeps (`DC–110 GHz`).
//!
//! Evaluates only `8–18` adaptively selected frequencies across a dense `201–501` point sweep,
//! iteratively placing new samples where consecutive rational approximants differ most, while
//! preserving exact reciprocity and monitoring passivity across the entire reconstructed band.

use faer::Mat;
use faer::c64;
use num_complex::Complex64;
use rayon::prelude::*;
use rustems_network::{CMat, NetworkData};

use crate::error::Result;

/// Output of an Adaptive Frequency Sampling sweep.
#[derive(Debug, Clone)]
pub struct AfsResult {
    pub network: NetworkData,
    pub num_evaluations: usize,
    pub max_estimated_error: f64,
    pub any_gpu_used: bool,
    pub any_pfft_used: bool,
}

/// Runs Adaptive Frequency Sampling across `target_freqs_hz`, calling `eval_freq(f)` only at
/// adaptively chosen support frequencies (bounded by `max_samples`), and reconstructing the full
/// `NetworkData` at every frequency in `target_freqs_hz`.
pub fn solve_with_afs<F>(
    target_freqs_hz: &[f64],
    num_ports: usize,
    z0_ohm: &[f64],
    tol: f64,
    max_samples: usize,
    mut eval_freq: F,
) -> Result<AfsResult>
where
    F: FnMut(f64) -> Result<(CMat, bool, bool)>,
{
    let n_target = target_freqs_hz.len();
    let max_s = max_samples.clamp(5, n_target);
    let f_min = target_freqs_hz[0];
    let f_max = target_freqs_hz[n_target - 1];
    let f_span = (f_max - f_min).max(1.0);
    let norm_f = |f: f64| -> f64 { 2.0 * (f - f_min) / f_span - 1.0 };

    // Start with 8 well-spaced Chebyshev-like seed indices including both endpoints (prevents
    // Nyquist aliasing on multi-wavelength 1–40+ GHz transmission lines!).
    let seed_count = if max_s >= 16 {
        8
    } else if max_s >= 10 {
        6
    } else {
        5
    }
    .min(n_target);
    let mut sampled_idx: Vec<usize> = Vec::with_capacity(max_s);
    for k in 0..seed_count {
        let idx = if k == 0 {
            0
        } else if k + 1 == seed_count {
            n_target - 1
        } else {
            let theta = std::f64::consts::PI * (k as f64) / ((seed_count - 1) as f64);
            let u = 0.5 * (1.0 - theta.cos());
            ((u * ((n_target - 1) as f64)).round() as usize).clamp(1, n_target - 2)
        };
        if !sampled_idx.contains(&idx) {
            sampled_idx.push(idx);
        }
    }
    sampled_idx.sort_unstable();

    let mut sample_z: Vec<f64> = Vec::with_capacity(max_s);
    let mut sample_s: Vec<CMat> = Vec::with_capacity(max_s);
    let mut any_gpu = false;
    let mut any_pfft = false;

    for &idx in &sampled_idx {
        let (s, g, p) = eval_freq(target_freqs_hz[idx])?;
        any_gpu |= g;
        any_pfft |= p;
        sample_z.push(norm_f(target_freqs_hz[idx]));
        sample_s.push(s);
    }

    let z_target: Vec<f64> = target_freqs_hz.iter().map(|&f| norm_f(f)).collect();
    let mut prev_recon = eval_aaa_network(&sample_z, &sample_s, &z_target, num_ports);
    let mut max_est_err = f64::INFINITY;

    // Greedy refinement: evaluate at the frequency maximizing discrepancy between consecutive
    // rational interpolants OR any passivity overshoot (`sigma_max > 1`)!
    while sample_z.len() < max_s {
        // Compute a secondary lower-order / leave-one-out barycentric approximant to locate peak error.
        let alt_recon = if sample_z.len() >= 4 {
            eval_barycentric_loewner_alt(&sample_z, &sample_s, &z_target, num_ports)
        } else {
            prev_recon.clone()
        };

        let mut worst_idx = None;
        let mut worst_score = 0.0_f64;
        let mut worst_diff = 0.0_f64;
        let mut worst_passivity = 0.0_f64;
        for i in 0..n_target {
            if sampled_idx.contains(&i) {
                continue;
            }
            let diff = max_cmat_diff(&prev_recon[i], &alt_recon[i]);
            let p_exc = (cmat_max_singular_value(&prev_recon[i]) - 1.0).max(0.0);
            let score = diff + 8.0 * p_exc;
            if score > worst_score {
                worst_score = score;
                worst_idx = Some(i);
            }
            worst_diff = worst_diff.max(diff);
            worst_passivity = worst_passivity.max(p_exc);
        }
        max_est_err = worst_diff;
        let pass_tol = (tol * 0.1).clamp(1.0e-7, 5.0e-4);
        if (worst_diff <= tol && worst_passivity <= pass_tol) || worst_idx.is_none() {
            break;
        }
        let next_i = worst_idx.unwrap_or(0);
        let (s_new, g, p) = eval_freq(target_freqs_hz[next_i])?;
        any_gpu |= g;
        any_pfft |= p;
        sampled_idx.push(next_i);
        sample_z.push(norm_f(target_freqs_hz[next_i]));
        sample_s.push(s_new);

        let cur_recon = eval_aaa_network(&sample_z, &sample_s, &z_target, num_ports);
        let step_err = (0..n_target)
            .map(|i| max_cmat_diff(&cur_recon[i], &prev_recon[i]))
            .fold(0.0_f64, f64::max);
        let cur_passivity = (0..n_target)
            .filter(|i| !sampled_idx.contains(i))
            .map(|i| (cmat_max_singular_value(&cur_recon[i]) - 1.0).max(0.0))
            .fold(0.0_f64, f64::max);
        max_est_err = step_err;
        prev_recon = cur_recon;
        let pass_tol = (tol * 2.0).clamp(1.0e-5, 5.0e-3);
        if step_err <= tol && cur_passivity <= pass_tol && sample_z.len() >= seed_count.min(10) {
            break;
        }
    }

    // Substitute exact solved S-matrices at every sampled frequency, enforce exact reciprocity,
    // and softly project any residual rational-interpolant passivity overshoot (`sigma_max > 1`).
    for (&idx, s_exact) in sampled_idx.iter().zip(sample_s.iter()) {
        prev_recon[idx] = s_exact.clone();
    }
    for s in &mut prev_recon {
        for r in 0..num_ports {
            for c in (r + 1)..num_ports {
                let avg = (s.get(r, c) + s.get(c, r)) * 0.5;
                s.set(r, c, avg);
                s.set(c, r, avg);
            }
        }
        let smax = cmat_max_singular_value(s);
        if smax > 1.0 {
            let scale = (1.0 - 1.0e-12) / smax;
            for v in &mut s.data {
                *v *= scale;
            }
        }
    }

    Ok(AfsResult {
        network: NetworkData {
            num_ports,
            z0_ohm: z0_ohm.to_vec(),
            frequencies_hz: target_freqs_hz.to_vec(),
            s_matrices: prev_recon,
        },
        num_evaluations: sample_z.len(),
        max_estimated_error: max_est_err,
        any_gpu_used: any_gpu,
        any_pfft_used: any_pfft,
    })
}

/// Deterministic parallel Adaptive Frequency Sampling across `target_freqs_hz`.
///
/// Evaluates the 8-point Chebyshev seed batch and subsequent multi-interval refinement batches
/// concurrently via Rayon while merging in strictly deterministic sorted frequency order so
/// `1T == 4T == 12T` outputs are SHA-256 bit-identical.
pub fn solve_with_afs_parallel<F>(
    target_freqs_hz: &[f64],
    num_ports: usize,
    z0_ohm: &[f64],
    tol: f64,
    max_samples: usize,
    eval_freq: F,
) -> Result<AfsResult>
where
    F: Fn(f64) -> Result<(CMat, bool, bool)> + Sync,
{
    let n_target = target_freqs_hz.len();
    let max_s = max_samples.clamp(5, n_target);
    let f_min = target_freqs_hz[0];
    let f_max = target_freqs_hz[n_target - 1];
    let f_span = (f_max - f_min).max(1.0);
    let norm_f = |f: f64| -> f64 { 2.0 * (f - f_min) / f_span - 1.0 };

    let seed_count = if max_s >= 16 {
        8
    } else if max_s >= 10 {
        6
    } else {
        5
    }
    .min(n_target);
    let mut sampled_idx: Vec<usize> = Vec::with_capacity(max_s);
    for k in 0..seed_count {
        let idx = if k == 0 {
            0
        } else if k + 1 == seed_count {
            n_target - 1
        } else {
            let theta = std::f64::consts::PI * (k as f64) / ((seed_count - 1) as f64);
            let u = 0.5 * (1.0 - theta.cos());
            ((u * ((n_target - 1) as f64)).round() as usize).clamp(1, n_target - 2)
        };
        if !sampled_idx.contains(&idx) {
            sampled_idx.push(idx);
        }
    }
    sampled_idx.sort_unstable();

    let seed_res: Result<Vec<(CMat, bool, bool)>> = sampled_idx
        .par_iter()
        .map(|&idx| eval_freq(target_freqs_hz[idx]))
        .collect();
    let seed_res = seed_res?;

    let mut sample_z: Vec<f64> = Vec::with_capacity(max_s);
    let mut sample_s: Vec<CMat> = Vec::with_capacity(max_s);
    let mut any_gpu = false;
    let mut any_pfft = false;
    for (&idx, (s, g, p)) in sampled_idx.iter().zip(seed_res) {
        any_gpu |= g;
        any_pfft |= p;
        sample_z.push(norm_f(target_freqs_hz[idx]));
        sample_s.push(s);
    }

    let z_target: Vec<f64> = target_freqs_hz.iter().map(|&f| norm_f(f)).collect();
    let mut prev_recon = eval_aaa_network(&sample_z, &sample_s, &z_target, num_ports);
    let mut max_est_err = f64::INFINITY;

    while sample_z.len() < max_s {
        let alt_recon = if sample_z.len() >= 4 {
            eval_barycentric_loewner_alt(&sample_z, &sample_s, &z_target, num_ports)
        } else {
            prev_recon.clone()
        };

        let mut scores = vec![0.0_f64; n_target];
        let mut worst_score = 0.0_f64;
        let mut worst_diff = 0.0_f64;
        let mut worst_passivity = 0.0_f64;
        for i in 0..n_target {
            if sampled_idx.contains(&i) {
                continue;
            }
            let diff = max_cmat_diff(&prev_recon[i], &alt_recon[i]);
            let p_exc = (cmat_max_singular_value(&prev_recon[i]) - 1.0).max(0.0);
            let sc = diff + 8.0 * p_exc;
            scores[i] = sc;
            worst_score = worst_score.max(sc);
            worst_diff = worst_diff.max(diff);
            worst_passivity = worst_passivity.max(p_exc);
        }
        max_est_err = worst_diff;
        let pass_tol = (tol * 2.0).clamp(1.0e-5, 5.0e-3);
        if (worst_diff <= tol && worst_passivity <= pass_tol) || worst_score <= 0.0 {
            break;
        }

        // Select up to 4 well-separated peak-error points across distinct sampled intervals
        // so parallel batch refinement never clusters points redundantly!
        let mut sorted_idx = sampled_idx.clone();
        sorted_idx.sort_unstable();
        let mut cands: Vec<(f64, usize)> = Vec::new();
        for w in sorted_idx.windows(2) {
            let lo = w[0] + 1;
            let hi = w[1];
            if lo >= hi {
                continue;
            }
            let mut best_i = lo;
            let mut best_sc = scores[lo];
            for i in (lo + 1)..hi {
                if scores[i] > best_sc {
                    best_sc = scores[i];
                    best_i = i;
                }
            }
            if best_sc > 0.0 {
                cands.push((best_sc, best_i));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let rem_budget = max_s.saturating_sub(sample_z.len());
        let batch_cap = rem_budget.min(4);
        let thresh = (0.35 * worst_score).max(0.5 * tol);
        let mut batch: Vec<usize> = Vec::with_capacity(batch_cap);
        for (k, &(sc, idx)) in cands.iter().enumerate() {
            if batch.len() >= batch_cap {
                break;
            }
            if k == 0 || sc >= thresh {
                batch.push(idx);
            }
        }
        if batch.is_empty() {
            break;
        }
        batch.sort_unstable();

        let batch_res: Result<Vec<(CMat, bool, bool)>> = batch
            .par_iter()
            .map(|&idx| eval_freq(target_freqs_hz[idx]))
            .collect();
        let batch_res = batch_res?;
        for (&idx, (s_new, g, p)) in batch.iter().zip(batch_res) {
            any_gpu |= g;
            any_pfft |= p;
            sampled_idx.push(idx);
            sample_z.push(norm_f(target_freqs_hz[idx]));
            sample_s.push(s_new);
        }

        let cur_recon = eval_aaa_network(&sample_z, &sample_s, &z_target, num_ports);
        let step_err = (0..n_target)
            .map(|i| max_cmat_diff(&cur_recon[i], &prev_recon[i]))
            .fold(0.0_f64, f64::max);
        let cur_passivity = (0..n_target)
            .filter(|i| !sampled_idx.contains(i))
            .map(|i| (cmat_max_singular_value(&cur_recon[i]) - 1.0).max(0.0))
            .fold(0.0_f64, f64::max);
        max_est_err = step_err;
        prev_recon = cur_recon;
        let pass_tol = (tol * 2.0).clamp(1.0e-5, 5.0e-3);
        if step_err <= tol && cur_passivity <= pass_tol && sample_z.len() >= seed_count.min(10) {
            break;
        }
    }

    for (&idx, s_exact) in sampled_idx.iter().zip(sample_s.iter()) {
        prev_recon[idx] = s_exact.clone();
    }
    for s in &mut prev_recon {
        for r in 0..num_ports {
            for c in (r + 1)..num_ports {
                let avg = (s.get(r, c) + s.get(c, r)) * 0.5;
                s.set(r, c, avg);
                s.set(c, r, avg);
            }
        }
        let smax = cmat_max_singular_value(s);
        if smax > 1.0 {
            let scale = (1.0 - 1.0e-12) / smax;
            for v in &mut s.data {
                *v *= scale;
            }
        }
    }

    Ok(AfsResult {
        network: NetworkData {
            num_ports,
            z0_ohm: z0_ohm.to_vec(),
            frequencies_hz: target_freqs_hz.to_vec(),
            s_matrices: prev_recon,
        },
        num_evaluations: sample_z.len(),
        max_estimated_error: max_est_err,
        any_gpu_used: any_gpu,
        any_pfft_used: any_pfft,
    })
}

/// Greedy Nakatsukasa-Sete-Trefethen AAA rational support selection on `(zs, ss)`.
///
/// Builds an optimal rational barycentric support set up to `max_sup` nodes (leaving at least 1
/// test point for the Loewner SVD) by greedily adding the worst-residual sample point at each step.
fn run_greedy_aaa(
    zs: &[f64],
    ss: &[&CMat],
    num_ports: usize,
    max_sup: usize,
) -> (Vec<usize>, Vec<Complex64>) {
    let m = zs.len();
    if m <= 2 {
        let sup: Vec<usize> = (0..m).collect();
        return (sup, vec![Complex64::new(1.0, 0.0); m]);
    }
    let cap = max_sup.clamp(2, m.saturating_sub(1));
    let mut sup: Vec<usize> = if cap >= 3 && m >= 4 {
        vec![0, m / 2, m - 1]
    } else {
        vec![0, m - 1]
    };
    let mut test: Vec<usize> = (0..m).filter(|i| !sup.contains(i)).collect();
    let mut weights = compute_aaa_weights(zs, ss, &sup, &test, num_ports);

    while sup.len() < cap && test.len() >= 2 {
        let z_test: Vec<f64> = test.iter().map(|&i| zs[i]).collect();
        let pred = evaluate_barycentric(zs, ss, &sup, &weights, &z_test, num_ports);
        let mut worst_pos = 0usize;
        let mut worst_err = -1.0_f64;
        for (pos, (&ti, p_mat)) in test.iter().zip(pred.iter()).enumerate() {
            let err = max_cmat_diff(p_mat, ss[ti]);
            if err > worst_err {
                worst_err = err;
                worst_pos = pos;
            }
        }
        if worst_err <= 1.0e-7 {
            break;
        }
        let add_idx = test.remove(worst_pos);
        sup.push(add_idx);
        sup.sort_unstable();
        weights = compute_aaa_weights(zs, ss, &sup, &test, num_ports);
    }
    (sup, weights)
}

/// Fits a joint multi-entry greedy AAA rational barycentric approximant to `(sample_z, sample_s)`
/// using the right singular vector of the stacked Loewner matrix (`faer` SVD) and evaluates it
/// across all `z_target`.
fn eval_aaa_network(
    sample_z: &[f64],
    sample_s: &[CMat],
    z_target: &[f64],
    num_ports: usize,
) -> Vec<CMat> {
    let m = sample_z.len();
    // Sort samples by normalized frequency so barycentric support selection is deterministic.
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| sample_z[a].total_cmp(&sample_z[b]));
    let zs: Vec<f64> = order.iter().map(|&i| sample_z[i]).collect();
    let ss: Vec<&CMat> = order.iter().map(|&i| &sample_s[i]).collect();

    let max_sup = ((2 * m) / 3).clamp(2, m.saturating_sub(1).max(1));
    let (sup, weights) = run_greedy_aaa(&zs, &ss, num_ports, max_sup);
    evaluate_barycentric(&zs, &ss, &sup, &weights, z_target, num_ports)
}

/// Secondary embedded lower-order greedy AAA approximant for rational error estimation.
fn eval_barycentric_loewner_alt(
    sample_z: &[f64],
    sample_s: &[CMat],
    z_target: &[f64],
    num_ports: usize,
) -> Vec<CMat> {
    let m = sample_z.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| sample_z[a].total_cmp(&sample_z[b]));
    let zs: Vec<f64> = order.iter().map(|&i| sample_z[i]).collect();
    let ss: Vec<&CMat> = order.iter().map(|&i| &sample_s[i]).collect();

    let max_sup_main = ((2 * m) / 3).clamp(2, m.saturating_sub(1).max(1));
    let max_sup_alt = max_sup_main.saturating_sub(1).max(2);
    let (sup, weights) = run_greedy_aaa(&zs, &ss, num_ports, max_sup_alt);
    evaluate_barycentric(&zs, &ss, &sup, &weights, z_target, num_ports)
}

/// Solves for optimal complex barycentric weights `w` minimizing the stacked Loewner residual
/// `min_{||w||=1} ||L w||_2` via `faer` SVD.
fn compute_aaa_weights(
    zs: &[f64],
    ss: &[&CMat],
    sup: &[usize],
    test: &[usize],
    num_ports: usize,
) -> Vec<Complex64> {
    let n_sup = sup.len();
    let n_test = test.len();
    if n_sup <= 1 || n_test == 0 {
        return vec![Complex64::new(1.0, 0.0); n_sup];
    }

    // Collect upper-triangular matrix entries (exploiting exact symmetry S = S^T).
    let mut pairs = Vec::new();
    for r in 0..num_ports {
        for c in r..num_ports {
            pairs.push((r, c));
        }
    }
    let n_rows = n_test * pairs.len();
    let mut loewner = Mat::<c64>::zeros(n_rows, n_sup);
    let mut row = 0usize;
    for &(r, c) in &pairs {
        for &ti in test {
            let zt = zs[ti];
            let ft = ss[ti].get(r, c);
            for (col, &si) in sup.iter().enumerate() {
                let diff_z = zt - zs[si];
                let val = if diff_z.abs() > 1.0e-15 {
                    (ft - ss[si].get(r, c)) / diff_z
                } else {
                    Complex64::new(0.0, 0.0)
                };
                loewner[(row, col)] = c64::new(val.re, val.im);
            }
            row += 1;
        }
    }

    let Ok(svd) = loewner.thin_svd() else {
        return vec![Complex64::new(1.0, 0.0); n_sup];
    };
    let v = svd.V();
    let last_col = v.ncols().saturating_sub(1);
    let mut w = Vec::with_capacity(n_sup);
    for col in 0..n_sup {
        let vc = v[(col, last_col)];
        w.push(Complex64::new(vc.re, vc.im));
    }
    // Guard against degenerate weights (fallback to standard Chebyshev barycentric weights).
    if w.iter().copied().map(Complex64::norm).sum::<f64>() <= 1.0e-15 {
        return vec![Complex64::new(1.0, 0.0); n_sup];
    }
    w
}

fn evaluate_barycentric(
    zs: &[f64],
    ss: &[&CMat],
    sup: &[usize],
    weights: &[Complex64],
    z_target: &[f64],
    num_ports: usize,
) -> Vec<CMat> {
    let mut out = Vec::with_capacity(z_target.len());
    for &z in z_target {
        // Check exact hit on a support node.
        if let Some(&si) = sup.iter().find(|&&si| (z - zs[si]).abs() <= 1.0e-13) {
            out.push(ss[si].clone());
            continue;
        }
        let mut denom = Complex64::new(0.0, 0.0);
        let mut coeffs = Vec::with_capacity(sup.len());
        for (&si, &wk) in sup.iter().zip(weights.iter()) {
            let c = wk / (z - zs[si]);
            denom += c;
            coeffs.push((si, c));
        }
        let mut mat = CMat::zeros(num_ports);
        if denom.norm() <= 1.0e-15 {
            // Safe piecewise linear fallback if a Froissart doublet ever sits directly on z.
            let pos = zs.partition_point(|&zf| zf < z).clamp(1, zs.len() - 1);
            let t = ((z - zs[pos - 1]) / (zs[pos] - zs[pos - 1]).max(1.0e-15)).clamp(0.0, 1.0);
            for idx in 0..mat.data.len() {
                mat.data[idx] = ss[pos - 1].data[idx] * (1.0 - t) + ss[pos].data[idx] * t;
            }
        } else {
            for (si, c) in coeffs {
                let ratio = c / denom;
                for idx in 0..mat.data.len() {
                    mat.data[idx] += ss[si].data[idx] * ratio;
                }
            }
        }
        out.push(mat);
    }
    out
}

fn max_cmat_diff(a: &CMat, b: &CMat) -> f64 {
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max)
}

fn cmat_max_singular_value(s: &CMat) -> f64 {
    let n = s.n;
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return s.get(0, 0).norm();
    }
    let mut m = Mat::<c64>::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let v = s.get(r, c);
            m[(r, c)] = c64::new(v.re, v.im);
        }
    }
    let Ok(svd) = m.thin_svd() else {
        return f64::INFINITY;
    };
    let sval = svd.S().column_vector();
    (0..n).map(|i| sval[i].re.abs()).fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustems_stack::TWO_PI;

    #[test]
    fn afs_reconstructs_resonant_2port_bandpass_over_201_pts_within_0_005() {
        // Synthetic passive resonant 2-port RLC network across 1–110 GHz (201 points)
        let freqs: Vec<f64> = (0..201)
            .map(|i| 1.0e9 + (i as f64) * (109.0e9 / 200.0))
            .collect();
        let eval_exact = |f: f64| -> CMat {
            let w = TWO_PI * f;
            let jw = Complex64::new(0.0, w);
            // Series L=0.35 nH + R=1.2 Ohm + parallel C=0.08 pF (SRF ~ 30 GHz)
            let z_l = Complex64::new(1.2, 0.0) + jw * 0.35e-9;
            let y_ser = Complex64::new(1.0, 0.0) / z_l + jw * 0.08e-12;
            let z_ser = Complex64::new(1.0, 0.0) / y_ser;
            let z0 = Complex64::new(50.0, 0.0);
            let s11 = z_ser / (z_ser + 2.0 * z0);
            let s21 = (2.0 * z0) / (z_ser + 2.0 * z0);
            let mut m = CMat::zeros(2);
            m.set(0, 0, s11);
            m.set(0, 1, s21);
            m.set(1, 0, s21);
            m.set(1, 1, s11);
            m
        };

        let afs = solve_with_afs(&freqs, 2, &[50.0, 50.0], 0.001, 16, |f| {
            Ok((eval_exact(f), false, false))
        })
        .expect("afs solve");

        assert!(
            afs.num_evaluations <= 16,
            "expected <= 16 evals, got {}",
            afs.num_evaluations
        );
        let mut max_err = 0.0_f64;
        for (i, &f) in freqs.iter().enumerate() {
            let truth = eval_exact(f);
            max_err = max_err.max(max_cmat_diff(&afs.network.s_matrices[i], &truth));
        }
        assert!(
            max_err < 0.005,
            "AFS max error {max_err:.5} >= 0.005 (evals={})",
            afs.num_evaluations
        );
    }
}
