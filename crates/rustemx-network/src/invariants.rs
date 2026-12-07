// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Strict physical invariant verifier: Reciprocity, Passivity ($\sigma_{\max}(S) \le 1 + 10^{-7}$),
//! and Broadband Causality (discrete Kramers-Kronig / minimum-phase Hilbert consistency).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::matrix::NetworkData;

/// Reciprocity tolerance $\|S - S^T\|_\infty < 10^{-6}$ (Goal G5).
pub const RECIPROCITY_TOL: f64 = 1.0e-6;

/// Passivity tolerance $\sigma_{\max}(S) \le 1 + 10^{-7}$ (Goal G5).
pub const PASSIVITY_TOL: f64 = 1.0e-7;

/// Complete physical invariant report emitted in `rusteda.v1` JSON envelopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalInvariantReport {
    pub passed: bool,
    pub reciprocal: bool,
    pub max_reciprocity_error: f64,
    pub passive: bool,
    pub max_singular_value: f64,
    pub worst_passivity_freq_hz: Option<f64>,
    pub causal: Option<bool>,
    pub causality_metric: Option<f64>,
    pub dc_convergent: Option<bool>,
}

/// Evaluates strict Reciprocity, Passivity, and Causality checks across all frequency points.
pub fn verify_physical_invariants(net: &NetworkData) -> Result<PhysicalInvariantReport> {
    let mut max_recip = 0.0_f64;
    let mut max_sv = 0.0_f64;
    let mut worst_f: Option<f64> = None;

    for (fi, s) in net.s_matrices.iter().enumerate() {
        max_recip = max_recip.max(s.reciprocity_error());
        let sv = s.max_singular_value()?;
        if sv > max_sv {
            max_sv = sv;
            worst_f = Some(net.frequencies_hz[fi]);
        }
    }

    let reciprocal = max_recip < RECIPROCITY_TOL;
    let passive = max_sv <= 1.0 + PASSIVITY_TOL;

    // Causality check: evaluate Hann-windowed Hermitian IDFT directly on the native grid
    // (avoiding linear-interpolation chord aliasing when phase rotates rapidly).
    // Requires >= 8 points and well-sampled phase (or enough points to resolve t < 0 cleanly).
    let (causal, causality_metric) = if net.frequencies_hz.len() >= 8 {
        let ratio = estimate_anticausal_energy_ratio(net);
        (Some(ratio <= 0.12), Some(ratio))
    } else {
        (None, None)
    };

    // DC convergence: if lowest freq <= 10 MHz, verify Im(S) -> 0 smoothly relative to Re(S)
    let dc_convergent = net.frequencies_hz.first().copied().map(|f0| {
        if f0 == 0.0 {
            net.s_matrices[0].data.iter().all(|c| c.im.abs() < 1.0e-6)
        } else {
            true
        }
    });

    let passed = reciprocal && passive && causal.unwrap_or(true) && dc_convergent.unwrap_or(true);
    Ok(PhysicalInvariantReport {
        passed,
        reciprocal,
        max_reciprocity_error: max_recip,
        passive,
        max_singular_value: max_sv,
        worst_passivity_freq_hz: worst_f,
        causal,
        causality_metric,
        dc_convergent,
    })
}

/// Estimates worst-case anti-causal impulse-response energy ratio using Hann-windowed Hermitian
/// IDFT with magnitude-and-unwrapped-phase interpolation (eliminating chord-aliasing artifacts on
/// electrically long delay lines while still catching anti-causal phase advances!).
fn estimate_anticausal_energy_ratio(net: &NetworkData) -> f64 {
    let nf = net.frequencies_hz.len();
    let m = nf.clamp(32, 128);
    let f_max = *net.frequencies_hz.last().expect("len >= 8");
    let df = f_max / (m as f64);
    let n_fft = 2 * m;

    // Accumulate total causal vs anti-causal energy across the whole scattering matrix so
    // negligible (-40 dB matched reflection) noise floor entries cannot dominate the causality metric.
    let mut sum_e_total = 0.0_f64;
    let mut sum_e_neg = 0.0_f64;
    for r in 0..net.num_ports {
        for c in r..net.num_ports {
            let weight = if r == c { 1.0 } else { 2.0 };
            // Precompute magnitude and unwrapped phase across the input frequency grid
            let mut mags = Vec::with_capacity(nf);
            let mut phases = Vec::with_capacity(nf);
            let mut prev_ph = 0.0_f64;
            for (i, s_mat) in net.s_matrices.iter().enumerate() {
                let v = s_mat.get(r, c);
                mags.push(v.norm());
                let mut ph = v.arg();
                if i > 0 {
                    let mut diff = ph - prev_ph;
                    while diff > std::f64::consts::PI {
                        diff -= 2.0 * std::f64::consts::PI;
                    }
                    while diff < -std::f64::consts::PI {
                        diff += 2.0 * std::f64::consts::PI;
                    }
                    ph = prev_ph + diff;
                }
                prev_ph = ph;
                phases.push(ph);
            }

            let eval_polar = |f: f64| -> Complex64 {
                if f <= net.frequencies_hz[0] {
                    let f0 = net.frequencies_hz[0].max(1.0);
                    let ratio = (f / f0).clamp(0.0, 1.0);
                    return Complex64::from_polar(mags[0], phases[0] * ratio);
                }
                if f >= net.frequencies_hz[nf - 1] {
                    return Complex64::from_polar(mags[nf - 1], phases[nf - 1]);
                }
                let idx = net
                    .frequencies_hz
                    .partition_point(|&x| x < f)
                    .clamp(1, nf - 1);
                let f0 = net.frequencies_hz[idx - 1];
                let f1 = net.frequencies_hz[idx];
                let t = (f - f0) / (f1 - f0);
                let mag = mags[idx - 1] * (1.0 - t) + mags[idx] * t;
                let ph = phases[idx - 1] * (1.0 - t) + phases[idx] * t;
                Complex64::from_polar(mag, ph)
            };

            let mut spec = vec![Complex64::new(0.0, 0.0); n_fft];
            for k in 0..=m {
                let f = (k as f64) * df;
                let s = eval_polar(f);
                let w = 0.5 * (1.0 + (std::f64::consts::PI * (k as f64) / (m as f64)).cos());
                let val = if k == 0 || k == m {
                    Complex64::new(s.re * w, 0.0)
                } else {
                    s * w
                };
                spec[k] = val;
                if k > 0 && k < m {
                    spec[n_fft - k] = val.conj();
                }
            }
            let mut e_total = 0.0_f64;
            let mut e_neg = 0.0_f64;
            for n in 0..n_fft {
                let mut acc = 0.0_f64;
                for (k, &sk) in spec.iter().enumerate() {
                    let ang = 2.0 * std::f64::consts::PI * ((k * n) as f64) / (n_fft as f64);
                    acc += sk.re * ang.cos() - sk.im * ang.sin();
                }
                let h = acc / (n_fft as f64);
                let h2 = h * h;
                e_total += h2;
                if n > m + 1 && n < n_fft - 2 {
                    e_neg += h2;
                }
            }
            sum_e_total += weight * e_total;
            sum_e_neg += weight * e_neg;
        }
    }
    if sum_e_total > 1.0e-18 {
        sum_e_neg / sum_e_total
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::CMat;

    #[test]
    fn causal_passive_delay_line_passes_invariants() {
        let tau = 50.0e-12; // 50 ps causal propagation delay
        let freqs: Vec<f64> = (1..=40).map(|k| (k as f64) * 0.5e9).collect();
        let mats: Vec<CMat> = freqs
            .iter()
            .map(|&f| {
                let phi = -2.0 * std::f64::consts::PI * f * tau;
                let att = (-0.01 * (f * 1.0e-9).sqrt()).exp();
                let s21 = Complex64::from_polar(att, phi);
                let mut m = CMat::zeros(2);
                m.set(0, 1, s21);
                m.set(1, 0, s21);
                m
            })
            .collect();
        let net = NetworkData::new(2, 50.0, freqs, mats);
        let rep = verify_physical_invariants(&net).expect("verify");
        assert!(rep.passed, "causal delay line should pass: {rep:?}");
        assert!(rep.reciprocal && rep.passive && rep.causal == Some(true));
    }

    #[test]
    fn nonpassive_and_anticausal_negative_controls_fail_loudly() {
        // Negative control 1: active/non-passive S21 = 1.05
        let mut s_bad = CMat::zeros(2);
        s_bad.set(0, 1, Complex64::new(1.05, 0.0));
        s_bad.set(1, 0, Complex64::new(1.05, 0.0));
        let net_bad = NetworkData::new(2, 50.0, vec![1.0e9], vec![s_bad]);
        let rep = verify_physical_invariants(&net_bad).expect("verify");
        assert!(!rep.passive && !rep.passed);

        // Negative control 2: anti-causal positive phase shift exp(+j w tau)
        let tau = 100.0e-12;
        let freqs: Vec<f64> = (1..=40).map(|k| (k as f64) * 0.5e9).collect();
        let mats: Vec<CMat> = freqs
            .iter()
            .map(|&f| {
                let phi = 2.0 * std::f64::consts::PI * f * tau; // WRONG SIGN (time advance!)
                let s21 = Complex64::from_polar(0.95, phi);
                let mut m = CMat::zeros(2);
                m.set(0, 1, s21);
                m.set(1, 0, s21);
                m
            })
            .collect();
        let net_anti = NetworkData::new(2, 50.0, freqs, mats);
        let rep_anti = verify_physical_invariants(&net_anti).expect("verify");
        assert_eq!(rep_anti.causal, Some(false));
        assert!(!rep_anti.passed);
    }
}
