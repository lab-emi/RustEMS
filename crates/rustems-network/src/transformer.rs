// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors
#![deny(unsafe_code)]

//! Transformer and balun metrics. P1–P2 is the primary, P3–P4 is the
//! secondary. P5/P6 (optional center taps) are open for Z measurements
//! and reference-terminated for S measurements.

use num_complex::Complex64;
use serde::Serialize;
use std::f64::consts::{PI, SQRT_2};

use crate::{CMat, NetworkData, s_to_z};

/// Values at the first positive sample, except for the first inductive to
/// capacitive zero crossing of each winding, interpolated over the whole sweep.
/// Undefined ratios and unobserved self-resonances serialize as null.
#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct TransformerMetrics {
    pub transformer_freq_ghz: f64,
    pub lp_nh: Option<f64>,
    pub ls_nh: Option<f64>,
    pub qp: Option<f64>,
    pub qs: Option<f64>,
    pub k_coupling: Option<f64>,
    pub turns_ratio_eff: Option<f64>,
    pub sdd21_db: Option<f64>,
    pub il_balun_db: Option<f64>,
    pub amp_imbalance_db: Option<f64>,
    pub phase_imbalance_deg: Option<f64>,
    pub cmrr_db: Option<f64>,
    pub isolation_db: Option<f64>,
    pub srf_p_ghz: Option<f64>,
    pub srf_s_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qp_peak: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qp_peak_freq_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qs_peak: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qs_peak_freq_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sdd21_peak_db: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sdd21_peak_freq_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_il_balun_db: Option<f64>,
}

fn diff(z: &CMat, r: usize, c: usize) -> Complex64 {
    z.get(r, c) - z.get(r, c + 1) - z.get(r + 1, c) + z.get(r + 1, c + 1)
}

fn ratio(a: f64, b: f64) -> Option<f64> {
    let x = a / b;
    x.is_finite().then_some(x)
}

fn db(x: f64) -> Option<f64> {
    let value = 20.0 * x.log10();
    value.is_finite().then_some(value)
}

impl NetworkData {
    /// Differential Z uses equal and opposite currents, with all other
    /// terminals open. The balun is driven from P1 with P2 matched. CMRR
    /// compares differential to common output and isolation is -|Scc21| dB.
    pub fn transformer_metrics(&self) -> Option<TransformerMetrics> {
        if self.num_ports < 4 {
            return None;
        }
        let first = self.frequencies_hz.iter().position(|&f| f > 0.0)?;
        let freq = self.frequencies_hz[first];
        let s = &self.s_matrices[first];
        let mut result = TransformerMetrics {
            transformer_freq_ghz: freq * 1e-9,
            ..Default::default()
        };
        if self.z0_ohm[0] == self.z0_ohm[1] && self.z0_ohm[2] == self.z0_ohm[3] {
            let a = s.get(2, 0);
            let b = s.get(3, 0);
            result.sdd21_db = db(diff(s, 2, 0).norm() / 2.0);
            result.il_balun_db = db((a - b).norm() / SQRT_2).map(|d| -d);
            result.amp_imbalance_db = db(a.norm() / b.norm()).map(f64::abs);
            if a.norm() > 0.0 && b.norm() > 0.0 {
                result.phase_imbalance_deg = Some((-a * b.conj()).arg().to_degrees().abs());
            }
            result.cmrr_db = db((a - b).norm() / (a + b).norm());
            result.isolation_db = db((a + b + s.get(2, 1) + s.get(3, 1)).norm() / 2.0).map(|d| -d);
        }
        let mut prev = None;
        for i in first..self.frequencies_hz.len() {
            let f = self.frequencies_hz[i];
            let Ok(z) = s_to_z(&self.s_matrices[i], &self.z0_ohm) else {
                prev = None;
                continue;
            };
            let p = diff(&z, 0, 0);
            let q = diff(&z, 2, 2);
            if i == first {
                result.lp_nh = ratio(p.im * 1e9, 2.0 * PI * f);
                result.ls_nh = ratio(q.im * 1e9, 2.0 * PI * f);
                result.qp = ratio(p.im, p.re);
                result.qs = ratio(q.im, q.re);
                if p.im > 0.0 && q.im > 0.0 {
                    result.k_coupling = ratio(diff(&z, 0, 2).im.abs(), (p.im * q.im).sqrt());
                    result.turns_ratio_eff = Some((q.im / p.im).sqrt());
                }
            }
            if let Some(qp_i) = ratio(p.im, p.re)
                && qp_i > 0.0
                && result.qp_peak.is_none_or(|best| qp_i > best)
            {
                result.qp_peak = Some(qp_i);
                result.qp_peak_freq_ghz = Some(f * 1e-9);
            }
            if let Some(qs_i) = ratio(q.im, q.re)
                && qs_i > 0.0
                && result.qs_peak.is_none_or(|best| qs_i > best)
            {
                result.qs_peak = Some(qs_i);
                result.qs_peak_freq_ghz = Some(f * 1e-9);
            }
            if self.z0_ohm[0] == self.z0_ohm[1] && self.z0_ohm[2] == self.z0_ohm[3] {
                let si = &self.s_matrices[i];
                if let Some(sdd_i) = db(diff(si, 2, 0).norm() / 2.0)
                    && result.sdd21_peak_db.is_none_or(|best| sdd_i > best)
                {
                    result.sdd21_peak_db = Some(sdd_i);
                    result.sdd21_peak_freq_ghz = Some(f * 1e-9);
                }
                let il_i = db((si.get(2, 0) - si.get(3, 0)).norm() / SQRT_2).map(|d| -d);
                if let Some(il_v) = il_i
                    && result.min_il_balun_db.is_none_or(|best| il_v < best)
                {
                    result.min_il_balun_db = Some(il_v);
                }
            }
            if let Some((f0, p0, q0)) = prev {
                let crossing = |a: f64, b: f64| {
                    (a > 0.0 && b <= 0.0).then(|| (f0 + (f - f0) * a / (a - b)) * 1e-9)
                };
                result.srf_p_ghz = result.srf_p_ghz.or_else(|| crossing(p0, p.im));
                result.srf_s_ghz = result.srf_s_ghz.or_else(|| crossing(q0, q.im));
            }
            prev = Some((f, p.im, q.im));
        }
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::z_to_s;
    #[test]
    fn coupled_windings_with_and_without_center_taps() {
        for n in 4..=6 {
            let mut z = CMat::identity(n);
            for (r, c, l) in [(0, 0, 1.0), (2, 2, 4.0), (0, 2, 1.5), (2, 0, 1.5)] {
                for (i, j, sign) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -1.0), (1, 0, -1.0)] {
                    z.set(
                        r + i,
                        c + j,
                        z.get(r + i, c + j) + Complex64::new(0.0, sign * PI * l / 2.0),
                    );
                }
            }
            let s = z_to_s(&z, &vec![50.0; n]).unwrap();
            let net = NetworkData::new(n, 50.0, vec![1e9], vec![s]);
            let metrics = net.transformer_metrics().unwrap();
            for (actual, expected) in [
                (metrics.lp_nh, 1.0),
                (metrics.ls_nh, 4.0),
                (metrics.qp, PI),
                (metrics.qs, 4.0 * PI),
                (metrics.k_coupling, 0.75),
                (metrics.turns_ratio_eff, 2.0),
                (metrics.phase_imbalance_deg, 0.0),
            ] {
                assert!((actual.unwrap() - expected).abs() < 1e-11);
            }
            assert!(metrics.srf_p_ghz.is_none());
        }
        assert!(
            NetworkData::new(2, 50.0, vec![1e9], vec![CMat::zeros(2)])
                .transformer_metrics()
                .is_none()
        );
    }
}
