// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Gustavsen Vector Fitting (1999/2006) rational macromodeling with strict broadband
//! passivity verification/enforcement and SPICE `.subckt` netlist synthesis.

use std::f64::consts::PI;
use std::fmt::Write as _;

use faer::Mat;
use faer::c64;
use faer::linalg::solvers::DenseSolveCore;
use faer::prelude::SolveLstsq;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::error::{NetworkError, Result};
use crate::matrix::{CMat, NetworkData, s_to_y, y_to_s};

/// Configuration for Vector Fitting macromodel synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VectorFitConfig {
    /// Maximum rational order. Odd orders include a real starting pole.
    pub num_poles: usize,
    /// Number of pole-relocation iterations (typically `6..=12`).
    pub iterations: usize,
    /// Target RMS error in linear S-parameter units (e.g. `5.6e-3` for `-45 dB`).
    pub target_rms: f64,
    /// Whether to enforce strict broadband passivity ($\sigma_{\max}(S(\omega)) \le 1$).
    pub enforce_passivity: bool,
}

impl Default for VectorFitConfig {
    fn default() -> Self {
        Self {
            num_poles: 12,
            iterations: 10,
            target_rms: 1.0e-3,
            enforce_passivity: true,
        }
    }
}

/// Exact algebraic Hamiltonian passivity verification certificate across all $\omega \in [0, \infty)$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HamiltonianPassivityReport {
    /// `true` iff $\sigma_{\max}(D) < 1$, $\sigma_{\max}(S(0)) \le 1$, and the $2M \times 2M$
    /// real Hamiltonian matrix $\mathcal{M}$ has ZERO purely imaginary eigenvalues.
    pub passive: bool,
    /// Number of purely imaginary eigenvalues of $\mathcal{M}$ (`0` guarantees passivity on $[0, \infty)$).
    pub imag_eig_count: usize,
    /// Exact peak passivity-violation frequencies (Hz) located strictly between consecutive
    /// imaginary Hamiltonian eigenvalues (empty when `passive == true`).
    pub violation_freqs_hz: Vec<f64>,
    /// Worst singular value observed across all detected violation intervals (or $\max(\sigma(D), \sigma(S(0)))$).
    pub max_violation_sv: f64,
    /// Asymptotic feedthrough singular value $\sigma_{\max}(D)$.
    pub d_max_sv: f64,
    /// DC singular value $\sigma_{\max}(S(0))$.
    pub dc_max_sv: f64,
}

/// Fitted pole-residue scattering macromodel $S(s) = D + \sum_{m=1}^{M} \frac{R_m}{s - p_m}$.
#[derive(Debug, Clone, PartialEq)]
pub struct RationalModel {
    pub num_ports: usize,
    pub z0_ohm: Vec<f64>,
    /// Stable poles $p_m$ with $\text{Re}(p_m) < 0$ (rad/s).
    pub poles: Vec<Complex64>,
    /// Residue matrices $R_m$ ($N \times N$) for each pole.
    pub residues: Vec<CMat>,
    /// Direct feedthrough matrix $D$ ($N \times N$, real symmetric).
    pub d_matrix: CMat,
    /// RMS S-parameter fitting error across training frequencies.
    pub rms_error: f64,
    /// Worst singular value verified across $[0, \infty)$ (Hamiltonian + broadband audit).
    pub max_broadband_sv: f64,
    /// Hamiltonian passivity certificate, excluding unit-reflection DC endpoint roots.
    pub hamiltonian_passive: bool,
    /// Count of purely imaginary eigenvalues of the $2M \times 2M$ Hamiltonian matrix $\mathcal{M}$.
    pub imag_eig_count: usize,
    /// Coded diagnostic (`EMS_VF_SPARSE_GRID`) when `num_freqs < 2 * requested_poles`.
    pub sparse_grid_warning: Option<String>,
}

// A weak cross-port residue can still be many decades below the
// capacitive stamp of the slowest state at the high end of an RF sweep.
// Factor the gain through unity-ohm algebraic nodes. Powers of two leave
// the product exact, add no poles and keep each stage near unit scale.
fn wave_gain(out: &mut String, name: &str, port: usize, control: &str, mut gain: f64) {
    if gain == 0.0 {
        return;
    }
    let mut source = control.to_owned();
    let mut stage = 0;
    while gain.abs() < 1.0 / 1024.0 {
        stage += 1;
        let node = format!("att_{name}_{stage}");
        let _ = writeln!(out, "R{node} {node} gnd 1.0");
        let _ = writeln!(out, "G{node} gnd {node} {source} gnd 9.765625e-4");
        gain *= 1024.0;
        source = node;
    }
    let _ = writeln!(out, "G{name} gnd b_{port} {source} gnd {gain:.16e}");
}

impl RationalModel {
    /// Evaluates the fitted scattering matrix $S(j\omega)$ at `freq_hz`.
    #[must_use]
    pub fn eval_s(&self, freq_hz: f64) -> CMat {
        let s = Complex64::new(0.0, 2.0 * PI * freq_hz);
        let mut out = self.dynamic_response(s);
        for (v, d) in out.data.iter_mut().zip(&self.d_matrix.data) {
            *v += d;
        }
        out
    }

    // Sum the strictly proper part before adding D. Use the same order
    // when eliminating D so that a zero DC transfer cancels bit-for-bit.
    fn dynamic_response(&self, s: Complex64) -> CMat {
        let n = self.num_ports;
        let mut out = CMat::zeros(n);
        for (m, &p) in self.poles.iter().enumerate() {
            let inv = Complex64::new(1.0, 0.0) / (s - p);
            let rm = &self.residues[m];
            for i in 0..n {
                for j in 0..n {
                    out.set(i, j, out.get(i, j) + rm.get(i, j) * inv);
                }
            }
        }
        out
    }

    fn constrain_dc(&mut self, target: &CMat) {
        let dynamic = self.dynamic_response(Complex64::default());
        for (k, d) in self.d_matrix.data.iter_mut().enumerate() {
            *d = Complex64::new(target.data[k].re - dynamic.data[k].re, 0.0);
        }
    }

    /// Exports a strictly passive broadband SPICE `.subckt` macromodel consumable by
    /// `RustSpice` `.ac` and `.tran` using admittance-domain real-pole RC / complex-pair
    /// state-space synthesis with frequency-normalized state variables.
    pub fn to_spice_subckt(&self, subckt_name: &str) -> Result<String> {
        let n = self.num_ports;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "* Passive broadband macromodel generated by RustEMS Vector Fitting"
        );
        let _ = writeln!(
            out,
            "* Poles: {}, RMS fit error: {:.3e} ({:.2} dB), max broadband sigma(S): {:.9}, hamiltonian_passive: {}, imag_eig_count: {}",
            self.poles.len(),
            self.rms_error,
            20.0 * self.rms_error.max(1.0e-15).log10(),
            self.max_broadband_sv,
            self.hamiltonian_passive,
            self.imag_eig_count
        );
        let _ = write!(out, ".subckt {subckt_name}");
        for p in 1..=n {
            let _ = write!(out, " p{p}");
        }
        let _ = writeln!(out, " gnd");

        // Use scattering-to-port-wave state-space realization in SPICE:
        // Port i has voltage v_i and reference impedance Z0_i:
        //   Incident wave: a_i = (v_i + Z0_i * i_i) / (2 sqrt(Z0_i)) -> realized cleanly via
        //   exact Norton admittance form Y(s) or direct port-impedance Norton synthesis.
        // Convert direct feedthrough D and residues cleanly via port-wave internal nodes `a_i`, `b_i`:
        //   v_i - Z0_i * i_i = 2*sqrt(Z0_i)*b_i  =>  i_i = (v_i - 2*sqrt(Z0_i)*b_i) / Z0_i
        //   a_i = v_i / sqrt(Z0_i) - b_i
        //   b(s) = D * a(s) + sum_m (R_m / (s - p_m)) * a(s)
        // Check: V(p_i) = sqrt(Z0_i)*(a_i + b_i), I(p_i) = (a_i - b_i)/sqrt(Z0_i).
        // Therefore:
        //   1. Resistor R_port_i = Z0_i from p_i to node `vb_i`, where V(vb_i) = 2*sqrt(Z0_i)*b_i.
        //      Then current entering p_i is (v_i - 2*sqrt(Z0_i)*b_i)/Z0_i = (a_i - b_i)/sqrt(Z0_i). EXACT!
        //   2. Node `a_i` has 1 Ohm resistor to gnd and VCCS driving a_i = v_i/sqrt(Z0_i) - b_i!
        //   3. Normalize each pole by k = |p|. For a real pole x = k*a/(s+alpha).
        //      For a conjugate pair, (s+alpha)*xr + beta*xi = k*a and
        //      (s+alpha)*xi - beta*xr = 0. Output 2*(Re(R)*xr-Im(R)*xi)/k.
        //      Divide both state equations by k so no conductance scales with Hz.
        for i in 0..n {
            let p = i + 1;
            let z0 = self.z0_ohm[i];
            let sq = z0.sqrt();
            // Port Norton interface
            let _ = writeln!(out, "Rport_{p} p{p} vb_{p} {z0:.16e}");
            let _ = writeln!(out, "Eb_{p} vb_{p} gnd b_{p} gnd {:.16e}", 2.0 * sq);
            // Incident wave node a_p = v_p / sqrt(Z0) - b_p (1 Ohm shunt -> V = I)
            let _ = writeln!(out, "Ra_{p} a_{p} gnd 1.0");
            let _ = writeln!(out, "Gav_{p} gnd a_{p} p{p} gnd {:.16e}", 1.0 / sq);
            let _ = writeln!(out, "Gab_{p} a_{p} gnd b_{p} gnd 1.0");
            // Reflected wave node b_p (1 Ohm shunt -> V = I_b)
            let _ = writeln!(out, "Rb_{p} b_{p} gnd 1.0");
            for j in 0..n {
                let d_ij = self.d_matrix.get(i, j).re;
                // Suppress feedthrough at the least-squares roundoff floor.
                if d_ij.abs() > 1e-13 {
                    wave_gain(
                        &mut out,
                        &format!("d_{p}_{}", j + 1),
                        p,
                        &format!("a_{}", j + 1),
                        d_ij,
                    );
                }
            }
        }

        // State-space realization of real and conjugate pole pairs
        let mut m = 0usize;
        let mut state_id = 0usize;
        while m < self.poles.len() {
            let p = self.poles[m];
            let alpha = -p.re;
            let scale = p.norm();
            if p.im == 0.0 {
                // Real pole p = -alpha
                state_id += 1;
                for j in 0..n {
                    let jp = j + 1;
                    let node = format!("xr_{state_id}_{jp}");
                    let _ = writeln!(out, "Cx_{state_id}_{jp} {node} gnd {:.16e}", 1.0 / scale);
                    let _ = writeln!(out, "Rx_{state_id}_{jp} {node} gnd {:.16e}", scale / alpha);
                    let _ = writeln!(out, "Gin_{state_id}_{jp} gnd {node} a_{jp} gnd 1.0");
                    for i in 0..n {
                        let r_ij = self.residues[m].get(i, j).re / scale;
                        wave_gain(
                            &mut out,
                            &format!("out_{state_id}_{}_{jp}", i + 1),
                            i + 1,
                            &node,
                            r_ij,
                        );
                    }
                }
                m += 1;
            } else {
                // Complex conjugate pair (m, m+1) with p = -alpha + j*w
                let w = p.im / scale;
                state_id += 1;
                for j in 0..n {
                    let jp = j + 1;
                    let nr = format!("xcr_{state_id}_{jp}");
                    let ni = format!("xci_{state_id}_{jp}");
                    let _ = writeln!(out, "Ccr_{state_id}_{jp} {nr} gnd {:.16e}", 1.0 / scale);
                    let _ = writeln!(out, "Rcr_{state_id}_{jp} {nr} gnd {:.16e}", scale / alpha);
                    let _ = writeln!(out, "Gcr_in_{state_id}_{jp} gnd {nr} a_{jp} gnd 1.0");
                    let _ = writeln!(out, "Gcr_cp_{state_id}_{jp} {nr} gnd {ni} gnd {w:.16e}");
                    let _ = writeln!(out, "Cci_{state_id}_{jp} {ni} gnd {:.16e}", 1.0 / scale);
                    let _ = writeln!(out, "Rci_{state_id}_{jp} {ni} gnd {:.16e}", scale / alpha);
                    let _ = writeln!(out, "Gci_cp_{state_id}_{jp} gnd {ni} {nr} gnd {w:.16e}");

                    for i in 0..n {
                        let r_ij = self.residues[m].get(i, j) / scale;
                        let c_re = 2.0 * r_ij.re;
                        let c_im = -2.0 * r_ij.im;
                        wave_gain(
                            &mut out,
                            &format!("cout_r_{state_id}_{}_{jp}", i + 1),
                            i + 1,
                            &nr,
                            c_re,
                        );
                        wave_gain(
                            &mut out,
                            &format!("cout_i_{state_id}_{}_{jp}", i + 1),
                            i + 1,
                            &ni,
                            c_im,
                        );
                    }
                }
                m += 2;
            }
        }

        let _ = writeln!(out, ".ends {subckt_name}");
        Ok(out)
    }
}

/// Extrapolate the even real part in f². A nearly quadrature transfer
/// whose real intercept vanishes is reactive, not a DC path. Use a measured
/// DC matrix instead when topology or very weak conductive paths are known.
pub fn infer_dc(net: &NetworkData) -> Result<CMat> {
    let n = net.num_ports;
    validate_samples(net)?;
    let f0 = net.frequencies_hz[0];
    let f1 = net.frequencies_hz[1];
    let ratio = if f1 > f0 {
        f0 * f0 / (f1 * f1 - f0 * f0)
    } else {
        0.0
    };
    let mut dc = CMat::zeros(n);
    for i in 0..n {
        for j in i..n {
            let v = net.s_matrices[0].get(i, j);
            let mut r = v.re + ratio * (v.re - net.s_matrices[1].get(i, j).re);
            if i != j && f0 > 0.0 && v.re.abs() < 0.1 * v.im.abs() && r.abs() < 0.05 * v.im.abs() {
                r = 0.0;
            }
            dc.set(i, j, r.into());
            dc.set(j, i, r.into());
        }
    }
    let sv = dc.max_singular_value()?;
    if sv > 1.0 {
        // A uniform projection cannot reconnect disconnected islands.
        for value in &mut dc.data {
            *value /= sv;
        }
    }
    Ok(dc)
}

/// Fits a multi-port [`NetworkData`] scattering sweep with Gustavsen Vector Fitting and
/// broadband passivity enforcement, automatically selecting the cleanest minimal pole order
/// up to `cfg.num_poles` so smooth passives never suffer out-of-band Froissart doublets.
pub fn vector_fit_network(net: &NetworkData, cfg: &VectorFitConfig) -> Result<RationalModel> {
    // Extrapolate only when samples extend close to DC. A narrow-band trace
    // does not determine the DC topology. Callers with a mesh use the explicit API.
    let dc = if net.frequencies_hz.len() >= 2
        && net.frequencies_hz[0] <= 0.01 * net.frequencies_hz[net.frequencies_hz.len() - 1]
    {
        Some(infer_dc(net)?)
    } else {
        None
    };
    fit_orders(net, cfg, dc.as_ref())
}

/// Fit a reciprocal network subject to an exact real, passive S(0) constraint.
pub fn vector_fit_with_dc(
    net: &NetworkData,
    cfg: &VectorFitConfig,
    dc: &CMat,
) -> Result<RationalModel> {
    if dc.n != net.num_ports
        || dc.data.len() != dc.n * dc.n
        || dc.data.iter().any(|v| !v.re.is_finite() || v.im != 0.0)
        || dc.reciprocity_error() > 1e-12
        || dc.max_singular_value()? > 1.0 + 1e-12
    {
        return Err(NetworkError::Coded {
            code: "EMS_VF_DC",
            message: "expected a real, reciprocal, passive DC S matrix with matching ports".into(),
        });
    }
    fit_orders(net, cfg, Some(dc))
}

fn validate_samples(net: &NetworkData) -> Result<()> {
    let n = net.num_ports;
    if n == 0
        || net.frequencies_hz.len() < 2
        || net.s_matrices.len() != net.frequencies_hz.len()
        || net.z0_ohm.len() != n
        || net.z0_ohm.iter().any(|z| !z.is_finite() || *z <= 0.0)
        || net
            .frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f < 0.0)
        || net.frequencies_hz.windows(2).any(|w| w[0] >= w[1])
        || net.s_matrices.iter().any(|s| {
            s.n != n || s.data.len() != n.saturating_mul(n) || s.data.iter().any(|v| !v.is_finite())
        })
    {
        return Err(NetworkError::Coded {
            code: "EMS_VF_INPUT",
            message: "expected at least two increasing frequencies and finite, complete S matrices with positive reference impedances".into(),
        });
    }
    Ok(())
}

fn fit_orders(
    net: &NetworkData,
    cfg: &VectorFitConfig,
    dc: Option<&CMat>,
) -> Result<RationalModel> {
    let nf = net.frequencies_hz.len();
    validate_samples(net)?;
    if cfg.num_poles == 0 {
        return Err(NetworkError::Coded {
            code: "EMS_VF_INPUT",
            message: "the pole budget must be positive".into(),
        });
    }
    let sparse_grid_warning = if nf < cfg.num_poles.saturating_mul(2) {
        Some(format!(
            "EMS_VF_SPARSE_GRID: frequency grid has {nf} samples (< 2 * {} requested poles); auto-capping pole order to prevent inter-sample overfitting",
            cfg.num_poles
        ))
    } else {
        None
    };
    let safe_max_poles = if nf < cfg.num_poles.saturating_mul(2) {
        (nf.saturating_sub(1)).max(2).min(cfg.num_poles)
    } else {
        cfg.num_poles
    };
    let max_m = safe_max_poles.min((2 * nf).saturating_sub(1));
    let mut best: Option<RationalModel> = None;
    for m_poles in 1..=max_m {
        let mut model = match vector_fit_fixed_order(net, cfg, m_poles, dc) {
            Ok(model) => model,
            // A rank deficient order must not discard a valid earlier fit.
            Err(NetworkError::Coded {
                code: "EMS_NET_NONFINITE",
                ..
            }) => continue,
            Err(e) => return Err(e),
        };
        model.sparse_grid_warning.clone_from(&sparse_grid_warning);
        let passive_ok = !cfg.enforce_passivity
            || (model.hamiltonian_passive && model.max_broadband_sv <= 1.0 + 1.0e-9);
        if !passive_ok || !model.rms_error.is_finite() {
            continue;
        }
        if model.rms_error <= cfg.target_rms {
            return Ok(model);
        }
        if best
            .as_ref()
            .is_none_or(|prev| model.rms_error < prev.rms_error)
        {
            best = Some(model);
        }
    }
    best.ok_or_else(|| NetworkError::Coded {
        code: "EMS_VF_PASSIVITY",
        message: "no stable passive candidate within the requested pole budget".into(),
    })
}

fn vector_fit_fixed_order(
    net: &NetworkData,
    cfg: &VectorFitConfig,
    m_poles: usize,
    dc: Option<&CMat>,
) -> Result<RationalModel> {
    let n = net.num_ports;
    let n_pairs = m_poles / 2;
    let f_min = net.frequencies_hz[0].max(1.0e6);
    let f_max = *net.frequencies_hz.last().expect("nf >= 2");
    let w_scale = (2.0 * PI * f_max).max(1.0);
    let w_min_n = (2.0 * PI * f_min) / w_scale;
    let w_max_n = 1.0_f64;

    // Initialize moderately damped complex-conjugate starting poles linearly spaced across [w_min_n, 1.0]
    // in normalized O(1) frequency coordinates so the QR/LS matrices stay O(1) conditioned!
    let mut poles_n: Vec<Complex64> = Vec::with_capacity(m_poles);
    if !m_poles.is_multiple_of(2) {
        poles_n.push(Complex64::new(-1.0, 0.0));
    }
    for k in 0..n_pairs {
        let frac = if n_pairs == 1 {
            0.5
        } else {
            (k as f64 + 0.5) / (n_pairs as f64)
        };
        let beta = w_min_n + frac * (w_max_n - w_min_n);
        let alpha = 0.08 * beta.max(0.1);
        poles_n.push(Complex64::new(-alpha, beta));
        poles_n.push(Complex64::new(-alpha, -beta));
    }

    // Collect upper-triangular reciprocal entries (i <= j) to fit simultaneously with shared poles.
    let mut pairs = Vec::new();
    for i in 0..n {
        for j in i..n {
            pairs.push((i, j));
        }
    }
    let s_vals_n: Vec<Complex64> = net
        .frequencies_hz
        .iter()
        .map(|&f| Complex64::new(0.0, (2.0 * PI * f) / w_scale))
        .collect();

    // Pole-relocation loop (Gustavsen Sanathanan-Koerner relaxed VF in O(1) normalized units).
    for _iter in 0..cfg.iterations {
        let new_poles = vf_pole_relocation_step(&s_vals_n, net, &pairs, &poles_n)?;
        poles_n = new_poles;
    }

    let (mut residues, d_matrix) = fit_residues_and_d(&s_vals_n, net, &pairs, &poles_n, dc)?;
    for rm in &mut residues {
        for v in &mut rm.data {
            *v *= w_scale;
        }
    }
    let mut model = RationalModel {
        num_ports: n,
        z0_ohm: net.z0_ohm.clone(),
        poles: poles_n.iter().map(|&p| p * w_scale).collect(),
        residues,
        d_matrix,
        rms_error: 0.0,
        max_broadband_sv: 0.0,
        hamiltonian_passive: false,
        imag_eig_count: 0,
        sparse_grid_warning: None,
    };
    if let Some(target) = dc {
        model.constrain_dc(target);
    }
    let report = if cfg.enforce_passivity {
        enforce_hamiltonian_passivity(&mut model, &s_vals_n, &pairs, w_scale, dc)?
    } else {
        check_hamiltonian_passivity(&model)?
    };
    model.hamiltonian_passive = report.passive;
    model.imag_eig_count = report.imag_eig_count;
    model.max_broadband_sv = evaluate_broadband_max_sv_loc(&model, f_max)?
        .0
        .max(report.max_violation_sv);

    // Compute final RMS error across training points
    let mut sq_err = 0.0_f64;
    let mut count = 0usize;
    for (fi, &f) in net.frequencies_hz.iter().enumerate() {
        let s_fit = model.eval_s(f);
        let s_ref = &net.s_matrices[fi];
        for &(i, j) in &pairs {
            sq_err += (s_fit.get(i, j) - s_ref.get(i, j)).norm_sqr();
            count += 1;
        }
    }
    model.rms_error = (sq_err / (count.max(1) as f64)).sqrt();
    Ok(model)
}

/// Builds the exact real state-space realization `(A, B, C, D)` of `model` in normalized
/// frequency coordinates `w_scale` so `C (j w_n I - A)^{-1} B + D == model.eval_s(w_n * w_scale / 2pi)`.
fn build_real_state_space(
    model: &RationalModel,
    w_scale: f64,
) -> (Mat<f64>, Mat<f64>, Mat<f64>, Mat<f64>) {
    let n = model.num_ports;
    let m = model.poles.len();
    let ns = m * n;
    let inv_w = 1.0 / w_scale.max(1.0);
    let mut a = Mat::<f64>::zeros(ns, ns);
    let mut b = Mat::<f64>::zeros(ns, n);
    let mut c = Mat::<f64>::zeros(n, ns);
    let mut d = Mat::<f64>::zeros(n, n);
    for r in 0..n {
        for col in 0..n {
            d[(r, col)] = model.d_matrix.get(r, col).re;
        }
    }
    let mut s_off = 0usize;
    let mut idx = 0usize;
    while idx < m {
        let p = model.poles[idx] * inv_w;
        if p.im.abs() < 1.0e-6 * p.re.abs().max(1.0e-6) || idx + 1 >= m {
            for j in 0..n {
                a[(s_off, s_off)] = p.re;
                b[(s_off, j)] = 1.0;
                for i in 0..n {
                    c[(i, s_off)] = model.residues[idx].get(i, j).re * inv_w;
                }
                s_off += 1;
            }
            idx += 1;
        } else {
            let alpha = -p.re;
            let beta = p.im;
            for j in 0..n {
                let s0 = s_off;
                let s1 = s_off + 1;
                a[(s0, s0)] = -alpha;
                a[(s0, s1)] = beta;
                a[(s1, s0)] = -beta;
                a[(s1, s1)] = -alpha;
                b[(s0, j)] = 2.0;
                b[(s1, j)] = 0.0;
                for i in 0..n {
                    let r_ij = model.residues[idx].get(i, j) * inv_w;
                    c[(i, s0)] = r_ij.re;
                    c[(i, s1)] = r_ij.im;
                }
                s_off += 2;
            }
            idx += 2;
        }
    }
    (a, b, c, d)
}

/// Exact algebraic passivity test over the ENTIRE continuous frequency axis $\omega \in [0, \infty)$
/// via the real $2(MN) \times 2(MN)$ scattering Hamiltonian matrix
/// $\mathcal{M} = \begin{bmatrix} A - B R^{-1} D^T C & -B R^{-1} B^T \\ C^T S_D^{-1} C & -(A - B R^{-1} D^T C)^T \end{bmatrix}$
/// with $R = D^T D - I$, $S_D = D D^T - I$ (Grivet-Talocia IEEE TADVP 2004).
pub fn check_hamiltonian_passivity(model: &RationalModel) -> Result<HamiltonianPassivityReport> {
    let n = model.num_ports;
    let m = model.poles.len();
    let d_max_sv = model.d_matrix.max_singular_value()?;
    let dc = model.eval_s(0.0);
    let dc_max_sv = dc.max_singular_value()?;
    if d_max_sv >= 1.0 - 1.0e-7 {
        return Ok(HamiltonianPassivityReport {
            passive: false,
            imag_eig_count: 1,
            violation_freqs_hz: vec![f64::INFINITY],
            max_violation_sv: d_max_sv.max(dc_max_sv),
            d_max_sv,
            dc_max_sv,
        });
    }
    if m == 0 {
        return Ok(HamiltonianPassivityReport {
            passive: d_max_sv < 1.0 && dc_max_sv <= 1.0 + 1.0e-9,
            imag_eig_count: 0,
            violation_freqs_hz: Vec::new(),
            max_violation_sv: d_max_sv.max(dc_max_sv),
            d_max_sv,
            dc_max_sv,
        });
    }

    let w_scale = model.poles.iter().map(|p| p.norm()).fold(1.0_f64, f64::max);
    let (a, b, c, d) = build_real_state_space(model, w_scale);
    let ns = a.nrows();

    // R = D^T D - I, S_D = D D^T - I (both strictly negative definite since sigma_max(D) < 1)
    let dt = d.transpose();
    let mut r_mat = dt * &d;
    let mut s_mat = &d * dt;
    for i in 0..n {
        r_mat[(i, i)] -= 1.0;
        s_mat[(i, i)] -= 1.0;
    }
    let r_inv = r_mat.partial_piv_lu().inverse();
    let s_inv = s_mat.partial_piv_lu().inverse();

    let br_inv = &b * &r_inv;
    let m11 = &a - &br_inv * (dt * &c);
    let m12 = -(&br_inv * b.transpose());
    let m21 = c.transpose() * (&s_inv * &c);

    let mut ham = Mat::<f64>::zeros(2 * ns, 2 * ns);
    for r in 0..ns {
        for col in 0..ns {
            let v11 = m11[(r, col)];
            ham[(r, col)] = v11;
            ham[(r, ns + col)] = m12[(r, col)];
            ham[(ns + r, col)] = m21[(r, col)];
            ham[(ns + r, ns + col)] = -m11[(col, r)];
        }
    }

    let mut eigs = ham.eigenvalues().map_err(|_| NetworkError::Coded {
        code: "EMS_NET_DECOMPOSITION",
        message: "eigenvalues did not converge".into(),
    })?;
    // A floating island reflects its common mode perfectly at DC. Each
    // unit singular value at zero contributes a double root of det(I-S*S)
    // there. Deflate only those endpoint roots, leaving the Hamiltonian
    // and every nonzero-frequency crossing at the original gain.
    let mut endpoint_roots = 0;
    if (dc_max_sv - 1.0).abs() <= 1e-12 {
        let s0 = Mat::from_fn(n, n, |i, j| dc.get(i, j).re);
        let svd = s0.thin_svd().map_err(|_| NetworkError::Coded {
            code: "EMS_NET_DECOMPOSITION",
            message: "thin_svd did not converge".into(),
        })?;
        endpoint_roots = 2
            * (0..n)
                .filter(|&i| (svd.S().column_vector()[i] - 1.0).abs() <= 1e-12)
                .count();
        eigs.sort_by(|x, y| x.re.hypot(x.im).total_cmp(&y.re.hypot(y.im)));
    }
    let mut imag_eig_count = 0usize;
    let mut cross_freqs_hz: Vec<f64> = Vec::new();
    for (index, ev) in eigs.iter().enumerate() {
        // A double root can split by O(sqrt(epsilon)) under rounding.
        // Confirm that the interval down to DC has no measurable gain.
        if index < endpoint_roots && ev.re.hypot(ev.im) < 1e-5 {
            let f = ev.re.hypot(ev.im) * w_scale / (2.0 * PI);
            if model.eval_s(0.5 * f).max_singular_value()? <= 1.0 + 1e-12
                && model.eval_s(f).max_singular_value()? <= 1.0 + 1e-12
            {
                continue;
            }
        }
        let re_abs = ev.re.abs();
        let im_abs = ev.im.abs();
        if re_abs <= 1.0e-7 * im_abs.max(1.0e-3) {
            imag_eig_count += 1;
            if ev.im >= -1.0e-9 {
                let f_hz = (ev.im.max(0.0) * w_scale) / (2.0 * PI);
                cross_freqs_hz.push(f_hz);
            }
        }
    }
    cross_freqs_hz.sort_by(f64::total_cmp);
    // Deduplicate nearly-identical crossover frequencies
    let mut uniq_cross: Vec<f64> = Vec::new();
    for f in cross_freqs_hz {
        if uniq_cross
            .last()
            .is_none_or(|&prev| (f - prev).abs() > 1.0e-6 * f.max(1.0))
        {
            uniq_cross.push(f);
        }
    }

    let mut violation_freqs_hz: Vec<f64> = Vec::new();
    let mut max_sv = d_max_sv.max(dc_max_sv);
    if dc_max_sv > 1.0 + 1.0e-9 {
        violation_freqs_hz.push(0.0);
    }

    if !uniq_cross.is_empty() {
        let mut bounds: Vec<f64> = Vec::with_capacity(uniq_cross.len() + 2);
        if uniq_cross[0] > 1.0e-3 {
            bounds.push(0.0);
        }
        bounds.extend_from_slice(&uniq_cross);
        bounds.push(uniq_cross.last().copied().unwrap_or(1.0).max(1.0) * 1.5 + 1.0e6);

        let golden = 0.618_033_988_749_894_9_f64;
        for win in bounds.windows(2) {
            let mut lo = win[0];
            let mut hi = win[1];
            let mid = 0.5 * (lo + hi);
            let sv_mid = model.eval_s(mid).max_singular_value()?;
            if sv_mid > 1.0 - 1.0e-7 {
                // Refine exact peak inside (lo, hi) with golden-section search
                let mut x1 = hi - golden * (hi - lo);
                let mut x2 = lo + golden * (hi - lo);
                let mut f1 = model.eval_s(x1).max_singular_value()?;
                let mut f2 = model.eval_s(x2).max_singular_value()?;
                for _ in 0..10 {
                    if f1 < f2 {
                        lo = x1;
                        x1 = x2;
                        f1 = f2;
                        x2 = lo + golden * (hi - lo);
                        f2 = model.eval_s(x2).max_singular_value()?;
                    } else {
                        hi = x2;
                        x2 = x1;
                        f2 = f1;
                        x1 = hi - golden * (hi - lo);
                        f1 = model.eval_s(x1).max_singular_value()?;
                    }
                }
                let (fp, sp) = if f1 >= f2 { (x1, f1) } else { (x2, f2) };
                if sp > max_sv {
                    max_sv = sp;
                }
                if sp > 1.0 - 1.0e-7 {
                    violation_freqs_hz.push(fp);
                }
            }
        }
        // Fallback for double-root grazing tangency (sv == 1.0 exactly at crossing point)
        if violation_freqs_hz.is_empty() {
            for &fc in &uniq_cross {
                let sv = model.eval_s(fc).max_singular_value()?;
                if sv > max_sv {
                    max_sv = sv;
                }
                if sv > 1.0 - 1.0e-5 {
                    violation_freqs_hz.push(fc);
                }
            }
        }
    }

    let passive = imag_eig_count == 0 && d_max_sv < 1.0 && dc_max_sv <= 1.0 + 1.0e-9;
    Ok(HamiltonianPassivityReport {
        passive,
        imag_eig_count,
        violation_freqs_hz,
        max_violation_sv: max_sv,
        d_max_sv,
        dc_max_sv,
    })
}

/// Iteratively perturbs residues via first-order singular-value sensitivity (Grivet-Talocia 2004 /
/// Gustavsen 2006) weighted by the training least-squares Gram metric until the exact $2(MN)\times 2(MN)$
/// Hamiltonian matrix has no remaining positive-frequency crossings.
fn enforce_hamiltonian_passivity(
    model: &mut RationalModel,
    s_vals_n: &[Complex64],
    pairs: &[(usize, usize)],
    w_scale: f64,
    target: Option<&CMat>,
) -> Result<HamiltonianPassivityReport> {
    let n = model.num_ports;
    let m = model.poles.len();
    let n_chan = pairs.len();
    let inv_w = 1.0 / w_scale.max(1.0);
    if target.is_none() && model.d_matrix.max_singular_value()? > 0.99999 {
        // An exactly lossless mode can touch the unit circle at *every*
        // frequency. Shrinking just D displaces that circle and creates a
        // new violation over half the band. Scale only the unconstrained
        // case when the entire response is already passive to roundoff.
        let (peak, _) = evaluate_broadband_max_sv_loc(model, w_scale / (2.0 * PI))?;
        if peak <= 1.0 + 1e-7 {
            for matrix in std::iter::once(&mut model.d_matrix).chain(&mut model.residues) {
                for x in &mut matrix.data {
                    *x *= 0.999_999 / peak;
                }
            }
        } else {
            model.d_matrix = project_cmat_passive(&model.d_matrix, 0.99999)?;
        }
    }
    let poles_n: Vec<Complex64> = model.poles.iter().map(|&p| p * inv_w).collect();
    let zero = if target.is_some() {
        build_real_pole_basis(&[Complex64::default()], &poles_n)
    } else {
        vec![Complex64::default(); m]
    };
    let mut phi_train = build_real_pole_basis(s_vals_n, &poles_n);
    for (i, p) in phi_train.iter_mut().enumerate() {
        *p -= zero[i % m];
    }
    let nf = s_vals_n.len();
    let mut gram = Mat::<f64>::zeros(m, m);
    for c1 in 0..m {
        for c2 in c1..m {
            let mut acc = 0.0_f64;
            for fi in 0..nf {
                let v1 = phi_train[fi * m + c1];
                let v2 = phi_train[fi * m + c2];
                acc += v1.re * v2.re + v1.im * v2.im;
            }
            gram[(c1, c2)] = acc;
            gram[(c2, c1)] = acc;
        }
    }
    let tr_avg = (0..m).map(|i| gram[(i, i)]).sum::<f64>() / (m.max(1) as f64);
    let reg = (1.0e-12 * tr_avg).max(1.0e-12);
    for i in 0..m {
        gram[(i, i)] += reg;
    }
    let gram_inv = gram.partial_piv_lu().inverse();

    let n_vars = n_chan * m;
    for _iter in 0..48 {
        let rep = check_hamiltonian_passivity(model)?;
        if rep.passive {
            return Ok(rep);
        }

        // Collect all violating (freq, singular_value, u_vec, v_vec) constraints
        let mut h_rows: Vec<Vec<f64>> = Vec::new();
        let mut rhs_vals: Vec<f64> = Vec::new();
        for &fv in &rep.violation_freqs_hz {
            let s_mat = if fv.is_finite() {
                model.eval_s(fv)
            } else {
                model.d_matrix.clone()
            };
            let mut fm = Mat::<c64>::zeros(n, n);
            for r in 0..n {
                for col in 0..n {
                    let v = s_mat.get(r, col);
                    fm[(r, col)] = c64::new(v.re, v.im);
                }
            }
            let svd = fm.thin_svd().map_err(|_| NetworkError::Coded {
                code: "EMS_NET_DECOMPOSITION",
                message: "thin_svd did not converge".into(),
            })?;
            let u = svd.U();
            let sval = svd.S().column_vector();
            let v = svd.V();
            let s_norm = Complex64::new(0.0, (2.0 * PI * fv) * inv_w);
            let mut phi_v = if fv.is_finite() {
                build_real_pole_basis(&[s_norm], &poles_n)
            } else {
                vec![Complex64::default(); m]
            };
            for (p, z) in phi_v.iter_mut().zip(&zero) {
                *p -= z;
            }
            let cap = if fv.is_infinite() {
                0.99999
            } else if target.is_some() {
                1.0 - 1e-6 * (s_norm.im * 20.0).powi(2).min(1.0)
            } else {
                0.99999
            };
            for k in 0..n {
                let sig = sval[k].re.abs();
                if sig <= cap {
                    continue;
                }
                let mut h_row = vec![0.0_f64; n_vars];
                for (q, &(pi, pj)) in pairs.iter().enumerate() {
                    let ui = Complex64::new(u[(pi, k)].re, u[(pi, k)].im);
                    let vj = Complex64::new(v[(pj, k)].re, v[(pj, k)].im);
                    let mut weight_c = ui.conj() * vj;
                    if pi != pj {
                        let uj = Complex64::new(u[(pj, k)].re, u[(pj, k)].im);
                        let vi = Complex64::new(v[(pi, k)].re, v[(pi, k)].im);
                        weight_c += uj.conj() * vi;
                    }
                    let base = q * m;
                    for col in 0..m {
                        h_row[base + col] = (weight_c * phi_v[col]).re;
                    }
                }
                h_rows.push(h_row);
                rhs_vals.push(cap - sig);
            }
        }
        if h_rows.is_empty() {
            break;
        }

        // Compute W^{-1} H^T where W^{-1} is block-diagonal with blocks `gram_inv`!
        let k_c = h_rows.len();
        let mut winv_ht = vec![vec![0.0_f64; n_vars]; k_c];
        for ci in 0..k_c {
            for q in 0..n_chan {
                let base = q * m;
                for r in 0..m {
                    let mut acc = 0.0_f64;
                    for col in 0..m {
                        acc += gram_inv[(r, col)] * h_rows[ci][base + col];
                    }
                    winv_ht[ci][base + r] = acc;
                }
            }
        }

        // Successive minimum-norm projections onto the linearized half spaces.
        // Forcing all inequalities to equality produced enormous corrections for
        // nearly parallel constraints (e.g. adjacent common-mode crossings).
        let mut dc = vec![0.0_f64; n_vars];
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        for _ in 0..8 {
            for ci in 0..k_c {
                let residual = rhs_vals[ci] - dot(&h_rows[ci], &dc);
                let denom = dot(&h_rows[ci], &winv_ht[ci]);
                if residual < 0.0 && denom > 1e-24 {
                    for (step, dir) in dc.iter_mut().zip(&winv_ht[ci]) {
                        *step += dir * residual / denom;
                    }
                }
            }
        }

        // Apply symmetric normalized residue perturbation dc * w_scale back to model.residues
        for (q, &(pi, pj)) in pairs.iter().enumerate() {
            let base = q * m;
            let mut idx = 0usize;
            while idx < m {
                let p = poles_n[idx];
                if p.im.abs() < 1.0e-6 * p.re.abs().max(1.0e-6) || idx + 1 >= m {
                    let dr = Complex64::new(dc[base + idx] * w_scale, 0.0);
                    let cur = model.residues[idx].get(pi, pj) + dr;
                    model.residues[idx].set(pi, pj, cur);
                    model.residues[idx].set(pj, pi, cur);
                    idx += 1;
                } else {
                    let dr_p =
                        Complex64::new(dc[base + idx] * w_scale, dc[base + idx + 1] * w_scale);
                    let dr_m = dr_p.conj();
                    let cur_p = model.residues[idx].get(pi, pj) + dr_p;
                    let cur_m = model.residues[idx + 1].get(pi, pj) + dr_m;
                    model.residues[idx].set(pi, pj, cur_p);
                    model.residues[idx].set(pj, pi, cur_p);
                    model.residues[idx + 1].set(pi, pj, cur_m);
                    model.residues[idx + 1].set(pj, pi, cur_m);
                    idx += 2;
                }
            }
        }
        if let Some(dc) = target {
            // Recover D from the original target each time to avoid drift.
            model.constrain_dc(dc);
        }
    }
    // Never scale a DC-constrained macromodel. An unsuccessful order is
    // discarded by the adaptive search.
    if target.is_none() {
        for _ in 0..6 {
            let rep = check_hamiltonian_passivity(model)?;
            if rep.passive {
                return Ok(rep);
            }
            let scale = 0.999_5 / rep.max_violation_sv.max(1.0);
            for v in &mut model.d_matrix.data {
                *v *= scale;
            }
            for rm in &mut model.residues {
                for v in &mut rm.data {
                    *v *= scale;
                }
            }
        }
    }
    check_hamiltonian_passivity(model)
}

/// Evaluates $\max_{\omega \in [0, 3\omega_{\max}] \cup \{\infty\}} \sigma_{\max}(S(j\omega))$
/// and returns `(max_sv, Some(worst_freq_hz))` (or `None` if worst is at $\infty$, i.e. $D$).
fn evaluate_broadband_max_sv_loc(model: &RationalModel, f_max: f64) -> Result<(f64, Option<f64>)> {
    let mut max_sv = model.d_matrix.max_singular_value()?;
    let mut worst_f: Option<f64> = None;
    let samples = 300usize;
    for k in 0..=samples {
        let f = (k as f64 / samples as f64) * (3.0 * f_max);
        let sv = model.eval_s(f).max_singular_value()?;
        if sv > max_sv {
            max_sv = sv;
            worst_f = Some(f);
        }
    }
    // Also probe right near every pole's imaginary frequency where peaks occur
    for &p in &model.poles {
        if p.im >= 0.0 {
            let fp = p.im / (2.0 * PI);
            let sv = model.eval_s(fp).max_singular_value()?;
            if sv > max_sv {
                max_sv = sv;
                worst_f = Some(fp);
            }
        }
    }
    Ok((max_sv, worst_f))
}

/// Projects a complex symmetric scattering matrix onto the passive ball `sigma_max(S) <= cap`.
fn project_cmat_passive(s: &CMat, cap: f64) -> Result<CMat> {
    let n = s.n;
    let mut m = Mat::<c64>::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let v = s.get(r, c);
            m[(r, c)] = c64::new(v.re, v.im);
        }
    }
    let svd = m.thin_svd().map_err(|_| NetworkError::Coded {
        code: "EMS_NET_DECOMPOSITION",
        message: "thin_svd did not converge".into(),
    })?;
    let u = svd.U();
    let sval = svd.S().column_vector();
    let v = svd.V();
    let mut out = CMat::zeros(n);
    for r in 0..n {
        for c in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                let sk = sval[k].re.abs().min(cap);
                let urk = u[(r, k)];
                let vck = v[(c, k)];
                let uk = Complex64::new(urk.re, urk.im);
                let vkc = Complex64::new(vck.re, -vck.im);
                acc += uk * sk * vkc;
            }
            out.set(r, c, acc);
        }
    }
    // Re-symmetrize cleanly
    for r in 0..n {
        for c in (r + 1)..n {
            let avg = (out.get(r, c) + out.get(c, r)) * 0.5;
            out.set(r, c, avg);
            out.set(c, r, avg);
        }
    }
    Ok(out)
}

/// One Gustavsen relaxed Vector Fitting pole-relocation step:
/// Solves for weighting function $\sigma(s) = d_\sigma + \sum_m \frac{\tilde{c}_m}{s - p_m}$
/// using QR least squares, then computes new poles as eigenvalues of $A - b \tilde{c}^T / d_\sigma$
/// (via companion matrix QR / power iteration) and reflects any unstable pole into the LHP.
fn vf_pole_relocation_step(
    s_vals: &[Complex64],
    net: &NetworkData,
    pairs: &[(usize, usize)],
    poles: &[Complex64],
) -> Result<Vec<Complex64>> {
    let m = poles.len();
    let nf = s_vals.len();
    // Aggregate weighted trace channel f_agg(s) = sum_k w_k S_k(s) for compact shared-pole relocation
    // plus individual channel rows in stacked real LS problem.
    let n_rows = 2 * nf * pairs.len() + 1;
    let n_cols = m + 1; // [tilde_c_0..tilde_c_{m-1}, d_sigma]

    // Build real-basis matrix for sigma(s) after projecting out per-channel (c_k, d_k) via QR!
    // Per channel k, [A_k | B_k] [x_k; x_sigma] = 0 where A_k has (m+1) cols and B_k has (m+1) cols.
    // Using QR of A_k, the orthogonal complement rows R22 * x_sigma = 0 give the exact Gustavsen fast VF!
    let mut ls_rows: Vec<Vec<f64>> = Vec::with_capacity(n_rows);

    // Precompute real basis phi_k(s) for complex-conjugate pairs / real poles
    let phi = build_real_pole_basis(s_vals, poles);
    // Construct real (2*nf) x (m+1) matrix A_base for [r_0..r_{m-1}, d]
    let mut a_base = Mat::<f64>::zeros(2 * nf, m + 1);
    for fi in 0..nf {
        for col in 0..m {
            let v = phi[fi * m + col];
            a_base[(2 * fi, col)] = v.re;
            a_base[(2 * fi + 1, col)] = v.im;
        }
        a_base[(2 * fi, m)] = 1.0;
        a_base[(2 * fi + 1, m)] = 0.0;
    }
    let qr_a = a_base.qr();
    let q_mat = qr_a.compute_Q();

    // For each channel, compute B_k = -F_k * [phi, 1], project onto Q2 = Q[:, (m+1)..]
    let q2_cols = (2 * nf).saturating_sub(m + 1);
    if q2_cols == 0 {
        return Ok(poles.to_vec());
    }

    for &(pi, pj) in pairs {
        let mut b_k = Mat::<f64>::zeros(2 * nf, m + 1);
        for fi in 0..nf {
            let f_val = net.s_matrices[fi].get(pi, pj);
            for col in 0..m {
                let v = -f_val * phi[fi * m + col];
                b_k[(2 * fi, col)] = v.re;
                b_k[(2 * fi + 1, col)] = v.im;
            }
            b_k[(2 * fi, m)] = -f_val.re;
            b_k[(2 * fi + 1, m)] = -f_val.im;
        }
        // Projected matrix P = Q2^T * B_k (q2_cols x (m+1))
        for r in 0..q2_cols {
            let q_col = m + 1 + r;
            let mut row = vec![0.0_f64; n_cols];
            for col in 0..n_cols {
                let mut acc = 0.0_f64;
                for t in 0..(2 * nf) {
                    acc += q_mat[(t, q_col)] * b_k[(t, col)];
                }
                row[col] = acc;
            }
            ls_rows.push(row);
        }
    }

    // Relaxed normalization constraint (Gustavsen 2006): sum_fi Re[sigma(s_fi)] = nf
    let mut norm_row = vec![0.0_f64; n_cols];
    for fi in 0..nf {
        for col in 0..m {
            norm_row[col] += phi[fi * m + col].re;
        }
        norm_row[m] += 1.0;
    }
    let scale_w = (nf as f64).sqrt();
    for v in &mut norm_row {
        *v *= scale_w / (nf as f64);
    }
    ls_rows.push(norm_row);

    let total_rows = ls_rows.len();
    if total_rows < n_cols {
        return Ok(poles.to_vec());
    }
    let mut mat = Mat::<f64>::zeros(total_rows, n_cols);
    let mut rhs = Mat::<f64>::zeros(total_rows, 1);
    for (r, row) in ls_rows.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            mat[(r, c)] = val;
        }
    }
    rhs[(total_rows - 1, 0)] = scale_w;

    let sol = mat.qr().solve_lstsq(&rhs);
    let mut c_tilde = vec![0.0_f64; m];
    for i in 0..m {
        c_tilde[i] = sol[(i, 0)];
        if !c_tilde[i].is_finite() {
            return Ok(poles.to_vec());
        }
    }
    let mut d_sigma = sol[(m, 0)];
    if !d_sigma.is_finite() || d_sigma.abs() < 1.0e-3 {
        d_sigma = if d_sigma < 0.0 { -1.0e-3 } else { 1.0e-3 };
    }

    // Build real state-space matrix H = A_real - b_real * (c_tilde^T / d_sigma)
    let mut h_mat = Mat::<f64>::zeros(m, m);
    let mut b_vec = vec![0.0_f64; m];
    let mut idx = 0usize;
    while idx < m {
        let p = poles[idx];
        if p.im.abs() < 1.0e-6 * p.re.abs().max(1.0e-6) {
            h_mat[(idx, idx)] = p.re;
            b_vec[idx] = 1.0;
            idx += 1;
        } else {
            h_mat[(idx, idx)] = p.re;
            h_mat[(idx, idx + 1)] = p.im;
            h_mat[(idx + 1, idx)] = -p.im;
            h_mat[(idx + 1, idx + 1)] = p.re;
            b_vec[idx] = 2.0;
            b_vec[idx + 1] = 0.0;
            idx += 2;
        }
    }
    for i in 0..m {
        for j in 0..m {
            h_mat[(i, j)] -= b_vec[i] * c_tilde[j] / d_sigma;
        }
    }

    // Compute eigenvalues of real matrix H via faer eigendecomposition!
    let eigs = h_mat.eigenvalues().map_err(|_| NetworkError::Coded {
        code: "EMS_NET_DECOMPOSITION",
        message: "eigenvalues did not converge".into(),
    })?;
    let mut new_poles: Vec<Complex64> = Vec::with_capacity(m);
    // A real matrix has conjugate pairs, but the eigensolver need not
    // return them next to each other. Never truncate a pair at odd order.
    for ev in eigs {
        if !ev.re.is_finite() || !ev.im.is_finite() {
            return Ok(poles.to_vec());
        }
        let re = -ev.re.abs().max(1.0e-5);
        if ev.im.abs() <= 1.0e-3 * re.abs() {
            new_poles.push(Complex64::new(re, 0.0));
        } else if ev.im > 0.0 {
            new_poles.push(Complex64::new(re, ev.im));
            new_poles.push(Complex64::new(re, -ev.im));
        }
    }
    if new_poles.len() != m {
        return Ok(poles.to_vec());
    }
    Ok(new_poles)
}

// Eliminate D analytically: S(s) = S(0) + sum r_k [phi_k(s) - phi_k(0)].
// The *same* basis is used for every passivity correction, including at infinity.
fn fit_residues_and_d(
    s_vals: &[Complex64],
    net: &NetworkData,
    pairs: &[(usize, usize)],
    poles: &[Complex64],
    dc: Option<&CMat>,
) -> Result<(Vec<CMat>, CMat)> {
    let m = poles.len();
    let nf = s_vals.len();
    let n = net.num_ports;
    let phi = build_real_pole_basis(s_vals, poles);
    let at_zero = build_real_pole_basis(&[Complex64::default()], poles);
    let cols = m + usize::from(dc.is_none());
    let a = Mat::from_fn(2 * nf, cols, |r, col| {
        if col == m {
            return f64::from(r % 2 == 0);
        }
        let v = phi[(r / 2) * m + col];
        if r % 2 == 0 {
            v.re - if dc.is_some() { at_zero[col].re } else { 0.0 }
        } else {
            v.im
        }
    });
    let qr = a.qr();
    let mut residues: Vec<CMat> = (0..m).map(|_| CMat::zeros(n)).collect();
    let mut d_matrix = CMat::zeros(n);
    for &(pi, pj) in pairs {
        let target = dc.map_or(0.0, |s| s.get(pi, pj).re);
        let rhs = Mat::from_fn(2 * nf, 1, |r, _| {
            let f = net.s_matrices[r / 2].get(pi, pj);
            if r % 2 == 0 { f.re - target } else { f.im }
        });
        let x = qr.solve_lstsq(&rhs);
        if (0..cols).any(|k| !x[(k, 0)].is_finite()) {
            return Err(NetworkError::Coded {
                code: "EMS_NET_NONFINITE",
                message: "rank deficient residue fit".into(),
            });
        }
        if dc.is_none() {
            let d_val = Complex64::new(x[(m, 0)], 0.0);
            d_matrix.set(pi, pj, d_val);
            d_matrix.set(pj, pi, d_val);
        }

        let mut idx = 0usize;
        while idx < m {
            let p = poles[idx];
            if p.im.abs() < 1.0e-6 * p.re.abs().max(1.0e-6) {
                let r = Complex64::new(x[(idx, 0)], 0.0);
                residues[idx].set(pi, pj, r);
                residues[idx].set(pj, pi, r);
                idx += 1;
            } else {
                // Real basis was phi_1 = 1/(s-p) + 1/(s-p*), phi_2 = j/(s-p) - j/(s-p*)
                // So x1*phi_1 + x2*phi_2 = (x1 + j*x2)/(s-p) + (x1 - j*x2)/(s-p*)!
                let r_pos = Complex64::new(x[(idx, 0)], x[(idx + 1, 0)]);
                let r_neg = r_pos.conj();
                residues[idx].set(pi, pj, r_pos);
                residues[idx].set(pj, pi, r_pos);
                residues[idx + 1].set(pi, pj, r_neg);
                residues[idx + 1].set(pj, pi, r_neg);
                idx += 2;
            }
        }
    }

    let _ = (s_to_y, y_to_s, c64::new(0.0, 0.0));
    Ok((residues, d_matrix))
}

fn build_real_pole_basis(s_vals: &[Complex64], poles: &[Complex64]) -> Vec<Complex64> {
    let nf = s_vals.len();
    let m = poles.len();
    let mut phi = vec![Complex64::new(0.0, 0.0); nf * m];
    for (fi, &s) in s_vals.iter().enumerate() {
        let mut idx = 0usize;
        while idx < m {
            let p = poles[idx];
            if p.im.abs() < 1.0e-6 * p.re.abs().max(1.0e-6) {
                phi[fi * m + idx] = Complex64::new(1.0, 0.0) / (s - p);
                idx += 1;
            } else {
                let t1 = Complex64::new(1.0, 0.0) / (s - p);
                let t2 = Complex64::new(1.0, 0.0) / (s - p.conj());
                phi[fi * m + idx] = t1 + t2;
                phi[fi * m + idx + 1] = Complex64::new(0.0, 1.0) * (t1 - t2);
                idx += 2;
            }
        }
    }
    phi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_order_and_best_passive_fallback_preserve_dc() {
        let freqs: Vec<_> = (1..=20).map(|k| f64::from(k) * 1e9).collect();
        let data = freqs
            .iter()
            .map(|&f| {
                let mut s = CMat::zeros(1);
                s.set(0, 0, 1.0 / Complex64::new(1.0, f / 3e9));
                s
            })
            .collect();
        let net = NetworkData::new(1, 50.0, freqs, data);
        let dc = CMat::identity(1);
        let one = vector_fit_with_dc(&net, &VectorFitConfig::default(), &dc).unwrap();
        assert_eq!(one.poles.len(), 1);
        assert!(one.hamiltonian_passive && one.rms_error < 1e-12);
        let best = vector_fit_with_dc(
            &net,
            &VectorFitConfig {
                num_poles: 5,
                target_rms: 0.0,
                ..Default::default()
            },
            &dc,
        )
        .unwrap();
        assert!(best.rms_error <= one.rms_error && best.hamiltonian_passive);
        assert!((best.eval_s(0.0).get(0, 0).re - 1.0).abs() < 1e-14);
        let mut active = dc;
        active.set(0, 0, 1.01.into());
        assert!(vector_fit_with_dc(&net, &VectorFitConfig::default(), &active).is_err());
    }

    #[test]
    fn a_lossless_dc_endpoint_does_not_hide_an_active_band() {
        // S(s) = (1+4s)/((1+s)(1+s/2)) has S(0)=1 and a finite band of gain.
        let mut r1 = CMat::zeros(1);
        let mut r2 = CMat::zeros(1);
        r1.set(0, 0, (-6.0).into());
        r2.set(0, 0, 14.0.into());
        let model = RationalModel {
            num_ports: 1,
            z0_ohm: vec![50.0],
            poles: vec![(-1.0).into(), (-2.0).into()],
            residues: vec![r1, r2],
            d_matrix: CMat::zeros(1),
            rms_error: 0.0,
            max_broadband_sv: 0.0,
            hamiltonian_passive: false,
            imag_eig_count: 0,
            sparse_grid_warning: None,
        };
        let report = check_hamiltonian_passivity(&model).unwrap();
        assert!(!report.passive && report.max_violation_sv > 1.5);
    }

    #[test]
    fn vector_fit_reconstructs_rlc_resonator_below_minus_45db_and_is_passive() {
        // Synthetic passive series-RL + shunt-C 2-port inductor network (L=1 nH, R=2 Ohm, C=0.2 pF)
        let l = 1.0e-9_f64;
        let r = 2.0_f64;
        let c = 0.2e-12_f64;
        let freqs: Vec<f64> = (1..=60).map(|k| (k as f64) * 0.5e9).collect();
        let mats: Vec<CMat> = freqs
            .iter()
            .map(|&f| {
                let jw = Complex64::new(0.0, 2.0 * PI * f);
                let y_ser = Complex64::new(1.0, 0.0) / (Complex64::new(r, 0.0) + jw * l);
                let y_sh = jw * (0.5 * c);
                let mut y = CMat::zeros(2);
                y.set(0, 0, y_ser + y_sh);
                y.set(1, 1, y_ser + y_sh);
                y.set(0, 1, -y_ser);
                y.set(1, 0, -y_ser);
                y_to_s(&y, &[50.0, 50.0]).expect("y_to_s")
            })
            .collect();
        let net = NetworkData::new(2, 50.0, freqs, mats);
        let model = vector_fit_network(
            &net,
            &VectorFitConfig {
                num_poles: 6,
                iterations: 10,
                target_rms: 5.0e-3,
                enforce_passivity: true,
            },
        )
        .expect("vf fit");

        let rms_db = 20.0 * model.rms_error.max(1.0e-15).log10();
        assert!(
            rms_db < -45.0,
            "expected VF RMS < -45 dB, got {rms_db:.2} dB (rms={:.3e})",
            model.rms_error
        );
        assert!(
            model.max_broadband_sv <= 1.0 + 1.0e-7,
            "VF model must be passive: max_sv={}",
            model.max_broadband_sv
        );
        let subckt = model.to_spice_subckt("ind_1nh").expect("spice export");
        assert!(subckt.contains(".subckt ind_1nh p1 p2 gnd"));
        assert!(subckt.contains(".ends ind_1nh"));
    }

    #[test]
    fn vector_fit_handles_sparse_frequency_grids_without_panicking() {
        let l = 0.5e-9_f64;
        let r = 1.5_f64;
        for freqs in [vec![1.0e9, 28.0e9], vec![1.0e9, 28.0e9, 55.0e9]] {
            let mats: Vec<CMat> = freqs
                .iter()
                .map(|&f| {
                    let jw = Complex64::new(0.0, 2.0 * PI * f);
                    let y_ser = Complex64::new(1.0, 0.0) / (Complex64::new(r, 0.0) + jw * l);
                    let mut y = CMat::zeros(2);
                    y.set(0, 0, y_ser);
                    y.set(1, 1, y_ser);
                    y.set(0, 1, -y_ser);
                    y.set(1, 0, -y_ser);
                    y_to_s(&y, &[50.0, 50.0]).expect("y_to_s")
                })
                .collect();
            let net = NetworkData::new(2, 50.0, freqs, mats);
            let model = vector_fit_network(
                &net,
                &VectorFitConfig {
                    num_poles: 8,
                    iterations: 8,
                    target_rms: 1.0e-3,
                    enforce_passivity: true,
                },
            )
            .expect("sparse vf fit");
            assert!(model.max_broadband_sv <= 1.0 + 1.0e-9);
            assert!(model.hamiltonian_passive);
            assert_eq!(model.imag_eig_count, 0);
            assert!(
                model
                    .sparse_grid_warning
                    .as_deref()
                    .is_some_and(|w| w.contains("EMS_VF_SPARSE_GRID"))
            );
        }
    }

    #[test]
    fn hamiltonian_state_space_matches_eval_s_and_catches_strictly_inter_grid_violation() {
        // Construct a 2-port rational model whose singular value is strictly <= 0.995 on EVERY
        // integer-GHz grid point 0, 1, 2, ..., 40 GHz, yet has a narrow high-Q active bump
        // centered at f_bump = 15.500 GHz (strictly BETWEEN 15 GHz and 16 GHz grid samples!)
        // peaking at sigma_max = 1.06!
        let f_bump = 15.5e9_f64;
        let w_bump = 2.0 * PI * f_bump;
        let alpha_bump = 2.0 * PI * 0.08e9_f64; // narrow 80 MHz half-bandwidth (Q ~ 100)
        let p_pos = Complex64::new(-alpha_bump, w_bump);
        let p_neg = p_pos.conj();
        let mut r_bump = CMat::zeros(2);
        // At s = j*w_bump, R/(s - p_pos) + R*/(s - p_neg) ~= R/alpha_bump -> add +0.16 to S11
        let r_val = Complex64::new(0.16 * alpha_bump, 0.0);
        r_bump.set(0, 0, r_val);
        let mut d = CMat::zeros(2);
        d.set(0, 0, Complex64::new(0.90, 0.0));
        d.set(1, 1, Complex64::new(0.90, 0.0));

        let mut model = RationalModel {
            num_ports: 2,
            z0_ohm: vec![50.0, 50.0],
            poles: vec![p_pos, p_neg],
            residues: vec![r_bump.clone(), r_bump],
            d_matrix: d,
            rms_error: 0.0,
            max_broadband_sv: 0.0,
            hamiltonian_passive: false,
            imag_eig_count: 0,
            sparse_grid_warning: None,
        };

        // 1. Verify state-space (A, B, C, D) reproduces model.eval_s(f) to machine precision!
        let w_scale = w_bump;
        let (a, b, c, dm) = build_real_state_space(&model, w_scale);
        let ns = a.nrows();
        let f_test = 15.5e9;
        let w_n = (2.0 * PI * f_test) / w_scale;
        let mut jw_minus_a = Mat::<c64>::zeros(ns, ns);
        for r in 0..ns {
            for col in 0..ns {
                jw_minus_a[(r, col)] = c64::new(-a[(r, col)], if r == col { w_n } else { 0.0 });
            }
        }
        let inv_jw_a = jw_minus_a.partial_piv_lu().inverse();
        let mut b_c = Mat::<c64>::zeros(ns, 2);
        let mut c_c = Mat::<c64>::zeros(2, ns);
        for r in 0..ns {
            for col in 0..2 {
                b_c[(r, col)] = c64::new(b[(r, col)], 0.0);
                c_c[(col, r)] = c64::new(c[(col, r)], 0.0);
            }
        }
        let tf = &c_c * (&inv_jw_a * &b_c);
        let s_ref = model.eval_s(f_test);
        for r in 0..2 {
            for col in 0..2 {
                let v_ss = Complex64::new(tf[(r, col)].re + dm[(r, col)], tf[(r, col)].im);
                assert!(
                    (v_ss - s_ref.get(r, col)).norm() < 1.0e-12,
                    "state-space mismatch at ({r},{col}): {v_ss} vs {}",
                    s_ref.get(r, col)
                );
            }
        }

        // 2. Confirm a discrete 1-GHz sample grid completely MISSES the violation (all <= 0.995)!
        let mut max_grid_sv = 0.0_f64;
        for g in 0..=40 {
            let sv = model
                .eval_s((g as f64) * 1.0e9)
                .max_singular_value()
                .expect("sv");
            max_grid_sv = max_grid_sv.max(sv);
        }
        assert!(
            max_grid_sv < 0.995,
            "coarse 1-GHz grid should miss inter-grid bump, got {max_grid_sv}"
        );

        // 3. Exact Hamiltonian matrix test MUST catch the inter-grid violation!
        let rep = check_hamiltonian_passivity(&model).expect("hamiltonian check");
        assert!(
            !rep.passive,
            "Hamiltonian test MUST detect inter-grid passivity violation"
        );
        assert!(
            rep.imag_eig_count >= 2,
            "expected >= 2 purely imaginary Hamiltonian eigs, got {}",
            rep.imag_eig_count
        );
        assert!(
            rep.violation_freqs_hz
                .iter()
                .any(|&f| (f - f_bump).abs() / f_bump < 2.0e-3),
            "expected violation near 15.5 GHz, got {:?}",
            rep.violation_freqs_hz
        );
        assert!(rep.max_violation_sv > 1.05);

        // 4. First-order Hamiltonian perturbation MUST eliminate ALL imaginary eigs!
        let s_vals_n: Vec<Complex64> = (1..=40)
            .map(|g| Complex64::new(0.0, (2.0 * PI * (g as f64) * 1.0e9) / w_scale))
            .collect();
        let pairs = vec![(0, 0), (0, 1), (1, 1)];
        let rep_after = enforce_hamiltonian_passivity(&mut model, &s_vals_n, &pairs, w_scale, None)
            .expect("enforce");
        assert!(
            rep_after.passive && rep_after.imag_eig_count == 0,
            "Hamiltonian passivity enforcement failed: {rep_after:?}"
        );
        assert!(
            model.eval_s(f_bump).max_singular_value().expect("sv") <= 1.0,
            "inter-grid peak must now be strictly passive"
        );
    }

    #[test]
    fn vector_fit_broadband_achieves_minus_50db_and_zero_hamiltonian_imag_eigs() {
        let l = 1.0e-9_f64;
        let r = 2.0_f64;
        let c = 0.2e-12_f64;
        let freqs: Vec<f64> = (1..=60).map(|k| (k as f64) * 0.5e9).collect();
        let mats: Vec<CMat> = freqs
            .iter()
            .map(|&f| {
                let jw = Complex64::new(0.0, 2.0 * PI * f);
                let y_ser = Complex64::new(1.0, 0.0) / (Complex64::new(r, 0.0) + jw * l);
                let y_sh = jw * (0.5 * c);
                let mut y = CMat::zeros(2);
                y.set(0, 0, y_ser + y_sh);
                y.set(1, 1, y_ser + y_sh);
                y.set(0, 1, -y_ser);
                y.set(1, 0, -y_ser);
                y_to_s(&y, &[50.0, 50.0]).expect("y_to_s")
            })
            .collect();
        let net = NetworkData::new(2, 50.0, freqs, mats);
        let model = vector_fit_network(&net, &VectorFitConfig::default()).expect("vf fit");
        let rms_db = 20.0 * model.rms_error.max(1.0e-15).log10();
        assert!(
            rms_db < -50.0,
            "expected VF RMS < -50 dB, got {rms_db:.2} dB"
        );
        assert!(
            model.hamiltonian_passive,
            "expected hamiltonian_passive == true"
        );
        assert_eq!(model.imag_eig_count, 0);
        assert!(model.sparse_grid_warning.is_none());
    }
}
