// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Dense complex N-port matrix representations (`S`, `Y`, `Z`, `ABCD`) and RF passive metrics.

use std::f64::consts::PI;

use faer::Mat;
use faer::c64;
use faer::prelude::Solve;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::error::{NetworkError, Result};

/// A dense row-major $N \times N$ complex matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CMat {
    pub n: usize,
    pub data: Vec<Complex64>,
}

impl CMat {
    /// Creates an $n \times n$ zero matrix.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![Complex64::new(0.0, 0.0); n * n],
        }
    }

    /// Creates an $n \times n$ identity matrix.
    #[must_use]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.set(i, i, Complex64::new(1.0, 0.0));
        }
        m
    }

    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Complex64 {
        self.data[r * self.n + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: Complex64) {
        self.data[r * self.n + c] = val;
    }

    /// Matrix-matrix product $A B$.
    #[must_use]
    pub fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.n, rhs.n, "CMat dimension mismatch");
        let n = self.n;
        let mut out = Self::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let aik = self.get(i, k);
                for j in 0..n {
                    let cur = out.get(i, j);
                    out.set(i, j, cur + aik * rhs.get(k, j));
                }
            }
        }
        out
    }

    /// Matrix inverse $A^{-1}$ via `faer` partial-pivoting complex LU.
    pub fn invert(&self) -> Result<Self> {
        let n = self.n;
        if n == 0 {
            return Ok(Self::zeros(0));
        }
        let mut a = Mat::<c64>::zeros(n, n);
        let mut eye = Mat::<c64>::zeros(n, n);
        for i in 0..n {
            eye[(i, i)] = c64::new(1.0, 0.0);
            for j in 0..n {
                let v = self.get(i, j);
                a[(i, j)] = c64::new(v.re, v.im);
            }
        }
        let lu = a.partial_piv_lu();
        let inv = lu.solve(&eye);
        let mut out = Self::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let v = inv[(i, j)];
                if !v.re.is_finite() || !v.im.is_finite() {
                    return Err(NetworkError::Coded {
                        code: "EMS_NET_SINGULAR",
                        message: "singular network matrix during inversion".into(),
                    });
                }
                out.set(i, j, Complex64::new(v.re, v.im));
            }
        }
        Ok(out)
    }

    /// Largest singular value $\sigma_{\max}(A)$ via `faer` complex SVD.
    pub fn max_singular_value(&self) -> Result<f64> {
        let n = self.n;
        if n == 0 {
            return Ok(0.0);
        }
        let mut a = Mat::<c64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let v = self.get(i, j);
                a[(i, j)] = c64::new(v.re, v.im);
            }
        }
        let svd = a.svd().map_err(|_| NetworkError::Coded {
            code: "EMS_NET_DECOMPOSITION",
            message: "svd did not converge".into(),
        })?;
        let s_col = svd.S().column_vector();
        let mut smax = 0.0_f64;
        for i in 0..n {
            let v = s_col[i].re.abs();
            if !v.is_finite() {
                return Err(NetworkError::Coded {
                    code: "EMS_NET_NONFINITE",
                    message: "non-finite singular value in S-parameter matrix".into(),
                });
            }
            smax = smax.max(v);
        }
        Ok(smax)
    }

    /// Reciprocity error $\|A - A^T\|_\infty$.
    #[must_use]
    pub fn reciprocity_error(&self) -> f64 {
        let mut max_err = 0.0_f64;
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                let d = (self.get(i, j) - self.get(j, i)).norm();
                max_err = max_err.max(d);
            }
        }
        max_err
    }
}

/// Converts admittance matrix $Y$ to scattering matrix $S$ with per-port positive real
/// reference impedances `z0` (Kurokawa power-wave definition):
/// $S = (I + G_0^{-1/2} Y G_0^{-1/2})^{-1} (I - G_0^{-1/2} Y G_0^{-1/2})$
/// where $G_0 = \text{diag}(1 / z_{0,i})$.
pub fn y_to_s(y: &CMat, z0: &[f64]) -> Result<CMat> {
    let n = y.n;
    if z0.len() != n {
        return Err(NetworkError::Coded {
            code: "EMS_NET_PORT_MISMATCH",
            message: format!("y_to_s dimension mismatch: n={n}, z0.len={}", z0.len()),
        });
    }
    let mut yn = CMat::zeros(n);
    for i in 0..n {
        let si = z0[i].sqrt();
        for j in 0..n {
            let sj = z0[j].sqrt();
            yn.set(i, j, y.get(i, j) * (si * sj));
        }
    }
    let mut lhs = CMat::identity(n);
    let mut rhs = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            let v = yn.get(i, j);
            lhs.set(i, j, lhs.get(i, j) + v);
            rhs.set(i, j, rhs.get(i, j) - v);
        }
    }
    Ok(lhs.invert()?.mul(&rhs))
}

/// Converts impedance matrix $Z$ to scattering matrix $S$:
/// $S = (Z_n + I)^{-1} (Z_n - I)$ where $Z_{n,ij} = Z_{ij} / \sqrt{z_{0,i} z_{0,j}}$.
pub fn z_to_s(z: &CMat, z0: &[f64]) -> Result<CMat> {
    let n = z.n;
    if z0.len() != n {
        return Err(NetworkError::Coded {
            code: "EMS_NET_PORT_MISMATCH",
            message: format!("z_to_s dimension mismatch: n={n}, z0.len={}", z0.len()),
        });
    }
    let mut lhs = CMat::identity(n);
    let mut rhs = CMat::zeros(n);
    for i in 0..n {
        let si = z0[i].sqrt();
        for j in 0..n {
            let sj = z0[j].sqrt();
            let zn = z.get(i, j) / (si * sj);
            lhs.set(i, j, lhs.get(i, j) + zn);
            let id = if i == j {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            rhs.set(i, j, zn - id);
        }
    }
    Ok(lhs.invert()?.mul(&rhs))
}

/// Converts scattering matrix $S$ to admittance matrix $Y$:
/// $Y = G_0^{1/2} (I + S)^{-1} (I - S) G_0^{1/2}$.
pub fn s_to_y(s: &CMat, z0: &[f64]) -> Result<CMat> {
    let n = s.n;
    let mut lhs = CMat::identity(n);
    let mut rhs = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            let v = s.get(i, j);
            lhs.set(i, j, lhs.get(i, j) + v);
            rhs.set(i, j, rhs.get(i, j) - v);
        }
    }
    let yn = lhs.invert()?.mul(&rhs);
    let mut y = CMat::zeros(n);
    for i in 0..n {
        let si = 1.0 / z0[i].sqrt();
        for j in 0..n {
            let sj = 1.0 / z0[j].sqrt();
            y.set(i, j, yn.get(i, j) * (si * sj));
        }
    }
    Ok(y)
}

/// Converts scattering matrix $S$ to impedance matrix $Z$:
/// $Z = Z_0^{1/2} (I - S)^{-1} (I + S) Z_0^{1/2}$.
pub fn s_to_z(s: &CMat, z0: &[f64]) -> Result<CMat> {
    let n = s.n;
    let mut lhs = CMat::identity(n);
    let mut rhs = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            let v = s.get(i, j);
            lhs.set(i, j, lhs.get(i, j) - v);
            rhs.set(i, j, rhs.get(i, j) + v);
        }
    }
    let zn = lhs.invert()?.mul(&rhs);
    let mut z = CMat::zeros(n);
    for i in 0..n {
        let si = z0[i].sqrt();
        for j in 0..n {
            let sj = z0[j].sqrt();
            z.set(i, j, zn.get(i, j) * (si * sj));
        }
    }
    Ok(z)
}

/// Complete multi-port frequency-domain scattering network.
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkData {
    pub num_ports: usize,
    /// Per-port real reference impedances (Ohm).
    pub z0_ohm: Vec<f64>,
    /// Frequencies in Hz (monotonically increasing).
    pub frequencies_hz: Vec<f64>,
    /// S-parameter matrices at each frequency point.
    pub s_matrices: Vec<CMat>,
}

impl NetworkData {
    /// Creates a new `NetworkData` with uniform reference impedance `z0`.
    #[must_use]
    pub fn new(num_ports: usize, z0: f64, frequencies_hz: Vec<f64>, s_matrices: Vec<CMat>) -> Self {
        Self {
            num_ports,
            z0_ohm: vec![z0; num_ports],
            frequencies_hz,
            s_matrices,
        }
    }

    /// Interpolates $S(f)$ linearly at `freq_hz` (clamping at band endpoints).
    #[must_use]
    pub fn interpolate_s(&self, freq_hz: f64) -> CMat {
        if self.frequencies_hz.is_empty() {
            return CMat::zeros(self.num_ports);
        }
        if freq_hz <= self.frequencies_hz[0] || self.frequencies_hz.len() == 1 {
            return self.s_matrices[0].clone();
        }
        let last = self.frequencies_hz.len() - 1;
        if freq_hz >= self.frequencies_hz[last] {
            return self.s_matrices[last].clone();
        }
        let idx = self
            .frequencies_hz
            .partition_point(|&f| f < freq_hz)
            .clamp(1, last);
        let f0 = self.frequencies_hz[idx - 1];
        let f1 = self.frequencies_hz[idx];
        let t = (freq_hz - f0) / (f1 - f0);
        let s0 = &self.s_matrices[idx - 1];
        let s1 = &self.s_matrices[idx];
        let mut out = CMat::zeros(self.num_ports);
        for k in 0..out.data.len() {
            out.data[k] = s0.data[k] * (1.0 - t) + s1.data[k] * t;
        }
        out
    }

    /// Extracts differential (for 2-port) or single-ended (for 1-port) RF inductor metrics:
    /// $L(f)$, $Q(f)$, $R_{\text{eff}}(f)$, and Self-Resonant Frequency $\text{SRF}$.
    pub fn extract_passive_metrics(&self) -> Result<PassiveMetrics> {
        let mut points = Vec::with_capacity(self.frequencies_hz.len());
        let mut srf_hz: Option<f64> = None;
        let mut q_peak = 0.0_f64;
        let mut q_peak_freq_hz: Option<f64> = None;
        let mut prev_im: Option<(f64, f64)> = None;

        for (fi, &f) in self.frequencies_hz.iter().enumerate() {
            let omega = 2.0 * PI * f;
            let s = &self.s_matrices[fi];
            let (z_eff, k_coupling) = if self.num_ports == 1 {
                let z = s_to_z(s, &self.z0_ohm)?;
                (z.get(0, 0), None)
            } else if self.num_ports == 2 || self.num_ports == 3 {
                // Differential series impedance Z_diff = Z11 + Z22 - Z12 - Z21
                // (for 3-port center-tapped symmetric inductors, port 3 is the center tap).
                let z = s_to_z(s, &self.z0_ohm)?;
                let z_diff = z.get(0, 0) + z.get(1, 1) - z.get(0, 1) - z.get(1, 0);
                let l11 = z.get(0, 0).im;
                let l22 = z.get(1, 1).im;
                let l12 = z.get(0, 1).im;
                let k = if l11 * l22 > 0.0 {
                    Some((l12.abs() / (l11 * l22).sqrt()).min(1.0))
                } else {
                    None
                };
                (z_diff, k)
            } else {
                // >= 4-port transformer: primary differential (ports 1-2), secondary differential (ports 3-4)
                let z = s_to_z(s, &self.z0_ohm)?;
                let z_p = z.get(0, 0) + z.get(1, 1) - z.get(0, 1) - z.get(1, 0);
                let z_s = z.get(2, 2) + z.get(3, 3) - z.get(2, 3) - z.get(3, 2);
                let z_m = z.get(0, 2) - z.get(0, 3) - z.get(1, 2) + z.get(1, 3);
                let k = if z_p.im * z_s.im > 0.0 {
                    Some((z_m.im.abs() / (z_p.im * z_s.im).sqrt()).min(1.0))
                } else {
                    None
                };
                (z_p, k)
            };

            let r_eff = z_eff.re;
            let l_h = if omega > 0.0 { z_eff.im / omega } else { 0.0 };
            let q = if r_eff.abs() > 1.0e-18 {
                z_eff.im / r_eff
            } else {
                0.0
            };
            if q > q_peak {
                q_peak = q;
                q_peak_freq_hz = Some(f);
            }
            if let Some((f_prev, im_prev)) = prev_im {
                if srf_hz.is_none() && im_prev > 0.0 && z_eff.im <= 0.0 {
                    let frac = im_prev / (im_prev - z_eff.im);
                    srf_hz = Some(f_prev + frac * (f - f_prev));
                }
            }
            prev_im = Some((f, z_eff.im));

            // Effective characteristic impedance Z0 from 2-port ABCD/S for transmission lines
            let z0_eff = if self.num_ports == 2 {
                let s11 = s.get(0, 0);
                let s21 = s.get(1, 0);
                let one = Complex64::new(1.0, 0.0);
                let num = (one + s11) * (one + s11) - s21 * s21;
                let den = (one - s11) * (one - s11) - s21 * s21;
                if den.norm() > 1.0e-15 {
                    let z_c = (num / den).sqrt() * self.z0_ohm[0];
                    if z_c.re.is_finite() && z_c.re > 0.0 {
                        Some(z_c.re)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            points.push(PassiveFreqPoint {
                freq_hz: f,
                r_eff_ohm: r_eff,
                l_nh: l_h * 1.0e9,
                q,
                k_coupling,
                z0_eff_ohm: z0_eff,
            });
        }

        Ok(PassiveMetrics {
            l_low_freq_nh: points.first().map(|p| p.l_nh),
            r_dc_ohm: points.first().map(|p| p.r_eff_ohm),
            q_peak: if q_peak > 0.0 { Some(q_peak) } else { None },
            q_peak_freq_hz,
            srf_hz,
            points,
        })
    }
}

/// Per-frequency passive RF metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassiveFreqPoint {
    pub freq_hz: f64,
    pub r_eff_ohm: f64,
    pub l_nh: f64,
    pub q: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k_coupling: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z0_eff_ohm: Option<f64>,
}

/// Summary RF passive figures of merit across a sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassiveMetrics {
    pub l_low_freq_nh: Option<f64>,
    pub r_dc_ohm: Option<f64>,
    pub q_peak: Option<f64>,
    pub q_peak_freq_hz: Option<f64>,
    pub srf_hz: Option<f64>,
    pub points: Vec<PassiveFreqPoint>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn y_z_s_conversions_roundtrip_to_machine_precision() {
        let mut y = CMat::zeros(2);
        y.set(0, 0, Complex64::new(0.025, -0.015));
        y.set(0, 1, Complex64::new(-0.018, 0.011));
        y.set(1, 0, Complex64::new(-0.018, 0.011));
        y.set(1, 1, Complex64::new(0.025, -0.015));
        let z0 = [50.0, 50.0];

        let s = y_to_s(&y, &z0).expect("y_to_s");
        let y_back = s_to_y(&s, &z0).expect("s_to_y");
        let z = s_to_z(&s, &z0).expect("s_to_z");
        let s_back = z_to_s(&z, &z0).expect("z_to_s");

        for i in 0..2 {
            for j in 0..2 {
                assert!((y.get(i, j) - y_back.get(i, j)).norm() < 1.0e-13);
                assert!((s.get(i, j) - s_back.get(i, j)).norm() < 1.0e-13);
            }
        }
    }
}
