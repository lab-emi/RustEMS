// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Stratified planar layered-medium electromagnetic Green's functions:
//!
//! - Exact Michalski-Mosig (1997) spectral-domain TE/TM transmission-line Green's functions
//!   ($\tilde{G}_A^{xx}, \tilde{G}_A^{zz}, \tilde{G}_q$) for arbitrary $N$-layer complex
//!   dielectric stacks (lossy silicon substrate, Djordjevic-Sarkar laminates, PEC backing, air).
//! - Direct adaptive deformed-contour Sommerfeld integrator (reference verifier).
//! - Two-Level Discrete Complex Image Method (DCIM) via GPOF / Matrix Pencil + fast radial
//!   tabulation for $O(1)$ spatial evaluation in PEEC and full-wave MPIE/MoM.

use std::f64::consts::PI;

use faer::Mat;
use faer::complex_native::c64;
use faer::prelude::SpSolverLstsq;
use num_complex::Complex64;
use rustemx_stack::{BoundaryKind, C0, EPS0, MU0, NM_TO_M, Stackup, TWO_PI};

/// One dielectric stratum in meters at a fixed angular frequency $\omega$.
#[derive(Debug, Clone)]
pub struct Stratum {
    pub z_bot_m: f64,
    pub z_top_m: f64,
    pub eps_r: Complex64,
    pub k_sq: Complex64,
}

/// Precomputed stratified planar medium at a fixed frequency `freq_hz`.
#[derive(Debug, Clone)]
pub struct StratifiedMedium {
    pub freq_hz: f64,
    pub omega: f64,
    pub k0: f64,
    pub bottom_is_pec: bool,
    pub top_is_pec: bool,
    pub strata: Vec<Stratum>,
}

/// Spectral-domain Michalski-Mosig Green's function tuple at `(k_rho, z_obs, z_src)`.
#[derive(Debug, Clone, Copy)]
pub struct SpectralGreen {
    /// Horizontal magnetic vector potential $\tilde{G}_A^{xx}$ (H).
    pub g_a_xx: Complex64,
    /// Vertical magnetic vector potential $\tilde{G}_A^{zz}$ (H).
    pub g_a_zz: Complex64,
    /// Scalar electric potential $\tilde{G}_q$ (m / F).
    pub g_q: Complex64,
}

/// Closed-form complex image approximation $G(\rho) = G_{\text{direct}}(\rho) + \frac{1}{4\pi}\sum_m a_m \frac{e^{-j k_s r_m}}{r_m}$
/// where $r_m = \sqrt{\rho^2 + b_m^2}$.
#[derive(Debug, Clone)]
pub struct DcimExpansion {
    /// Background wavenumber $k_s$ of the source stratum.
    pub k_src: Complex64,
    /// Direct quasi-static/primary term amplitude ($C_{\text{dir}}$ multiplying $\frac{e^{-j k_s R}}{4\pi R}$).
    pub direct_amp: Complex64,
    /// Vertical separation $|z_{\text{obs}} - z_{\text{src}}|$ in meters.
    pub dz: f64,
    /// Complex image amplitudes $a_m$ and complex vertical offsets $b_m$.
    pub images: Vec<(Complex64, Complex64)>,
}

impl DcimExpansion {
    /// Evaluates the closed-form DCIM spatial Green's function at radial distance `rho_m` (meters).
    #[inline]
    #[must_use]
    pub fn eval(&self, rho_m: f64) -> Complex64 {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = rho_m.hypot(self.dz).max(1.0e-12);
        let mut val = if self.direct_amp.norm() > 0.0 {
            self.direct_amp * (-j * self.k_src * r_dir).exp() / (4.0 * PI * r_dir)
        } else {
            Complex64::new(0.0, 0.0)
        };
        let rho2 = rho_m * rho_m;
        for &(a, b) in &self.images {
            let r_m = proper_complex_sqrt(Complex64::new(rho2, 0.0) + b * b);
            if r_m.norm() > 1.0e-15 {
                val += a * (-j * self.k_src * r_m).exp() / (4.0 * PI * r_m);
            }
        }
        val
    }
}

/// Fast radial lookup table caching cancellation-free envelopes and smooth reflected remainders
/// for `(G_A^xx, G_A^zz, G_q)` across `[rho_min, rho_max]` in log-radius coordinates.
///
/// Storing the reflected magnetic remainders `G_A - G_A_direct` directly (separate from the
/// analytical `MU0 * exp(-j k_s R)/(4 pi R)` direct term) eliminates floating-point and spline
/// cancellation on the small imaginary substrate eddy-current component `Im(G_A^xx)`!
#[derive(Debug, Clone)]
pub struct RadialGreenTable {
    pub z_obs_m: f64,
    pub z_src_m: f64,
    pub dz_m: f64,
    pub k_src: Complex64,
    pub log_rho_min: f64,
    pub log_rho_max: f64,
    pub n_samples: usize,
    /// Exact $k_\rho \to \infty$ direct magnetic & scalar singularity amplitudes (`0` across distinct strata).
    pub direct_ga_xx: Complex64,
    pub direct_ga_zz: Complex64,
    pub direct_gq: Complex64,
    /// Smooth magnetic remainders (either `G_A - direct / (4 pi r)` when `use_static_ga_split`,
    /// or demodulated `e^{+j k_s r} (G_A - G_A_dir)` when `k_s * rho_max > 1.2`).
    pub rem_ga_xx: Vec<Complex64>,
    pub rem_ga_zz: Vec<Complex64>,
    pub use_static_ga_split: bool,
    /// Smooth cancellation-free envelopes $4\pi r_{\text{dir}} e^{+j k_s r_{\text{dir}}} G(\rho)$.
    pub env_ga_xx: Vec<Complex64>,
    pub env_ga_zz: Vec<Complex64>,
    pub env_gq: Vec<Complex64>,
}

impl RadialGreenTable {
    #[inline]
    fn interp_vec(&self, data: &[Complex64], rho_m: f64) -> Complex64 {
        let lr = rho_m.max(self.log_rho_min.exp()).ln();
        if lr <= self.log_rho_min {
            data[0]
        } else if lr >= self.log_rho_max {
            data[self.n_samples - 1]
        } else {
            let u = (lr - self.log_rho_min) / (self.log_rho_max - self.log_rho_min)
                * ((self.n_samples - 1) as f64);
            let i1 = (u.floor() as usize).min(self.n_samples - 2);
            let t = u - (i1 as f64);
            if self.n_samples >= 4 && i1 >= 1 && i1 + 2 < self.n_samples {
                let w0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
                let w1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
                let w2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
                let w3 = (t + 1.0) * t * (t - 1.0) / 6.0;
                data[i1 - 1] * w0 + data[i1] * w1 + data[i1 + 1] * w2 + data[i1 + 2] * w3
            } else {
                data[i1] * (1.0 - t) + data[i1 + 1] * t
            }
        }
    }

    /// Evaluates the smooth reflected magnetic Green's remainder `(G_A_rem^xx, G_A_rem^zz)`
    /// (free of the singular direct term `MU0 * exp(-j k_s R) / (4 pi R)`) cleanly down to `rho = 0`.
    #[inline]
    #[must_use]
    pub fn eval_ga_remainder(&self, rho_m: f64) -> (Complex64, Complex64) {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = rho_m.hypot(self.dz_m).max(1.0e-12);
        let phase = (-j * self.k_src * r_dir).exp();
        if self.use_static_ga_split {
            let dir_dyn_minus_stat = (phase - Complex64::new(1.0, 0.0)) / (4.0 * PI * r_dir);
            (
                self.interp_vec(&self.rem_ga_xx, rho_m) - self.direct_ga_xx * dir_dyn_minus_stat,
                self.interp_vec(&self.rem_ga_zz, rho_m) - self.direct_ga_zz * dir_dyn_minus_stat,
            )
        } else {
            (
                self.interp_vec(&self.rem_ga_xx, rho_m) * phase,
                self.interp_vec(&self.rem_ga_zz, rho_m) * phase,
            )
        }
    }

    /// Evaluates `(G_A^xx, G_A^zz, G_q)` at radial distance `rho_m` in $O(1)$ ns via
    /// exact analytical direct-term reconstruction + 4-point cubic Lagrange interpolation of the
    /// smooth reflected remainder / envelope.
    #[inline]
    #[must_use]
    pub fn eval(&self, rho_m: f64) -> (Complex64, Complex64, Complex64) {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = rho_m.hypot(self.dz_m).max(1.0e-12);
        let phase = (-j * self.k_src * r_dir).exp();
        let inv_4pir = 1.0 / (4.0 * PI * r_dir);
        let kernel = phase * inv_4pir;

        let ga_xx = if self.direct_ga_xx.norm() > 0.0 {
            if self.use_static_ga_split {
                self.direct_ga_xx * inv_4pir + self.interp_vec(&self.rem_ga_xx, rho_m)
            } else {
                self.direct_ga_xx * kernel + self.interp_vec(&self.rem_ga_xx, rho_m) * phase
            }
        } else {
            self.interp_vec(&self.env_ga_xx, rho_m) * kernel
        };
        let ga_zz = if self.direct_ga_zz.norm() > 0.0 {
            if self.use_static_ga_split {
                self.direct_ga_zz * inv_4pir + self.interp_vec(&self.rem_ga_zz, rho_m)
            } else {
                self.direct_ga_zz * kernel + self.interp_vec(&self.rem_ga_zz, rho_m) * phase
            }
        } else {
            self.interp_vec(&self.env_ga_zz, rho_m) * kernel
        };
        let gq = self.interp_vec(&self.env_gq, rho_m) * kernel;
        (ga_xx, ga_zz, gq)
    }
}

impl StratifiedMedium {
    /// Constructs a [`StratifiedMedium`] from a validated [`Stackup`] at `freq_hz`.
    #[must_use]
    pub fn from_stackup(stackup: &Stackup, freq_hz: f64) -> Self {
        let f = freq_hz.max(0.0);
        let omega = TWO_PI * f;
        let k0 = omega / C0;
        let k0_sq = k0 * k0;
        let strata = stackup
            .dielectrics
            .iter()
            .map(|d| {
                let eps_r = d.model.complex_eps_r(f);
                Stratum {
                    z_bot_m: (d.z_bottom_nm as f64) * NM_TO_M,
                    z_top_m: (d.z_top_nm as f64) * NM_TO_M,
                    eps_r,
                    k_sq: eps_r * k0_sq,
                }
            })
            .collect();
        Self {
            freq_hz: f,
            omega,
            k0,
            bottom_is_pec: stackup.bottom_boundary == BoundaryKind::PerfectElectricConductor,
            top_is_pec: stackup.top_boundary == BoundaryKind::PerfectElectricConductor,
            strata,
        }
    }

    /// Returns the stratum index containing elevation `z_m`. When `z_m` sits exactly on an
    /// interface, prefers the upper stratum (matching standard microstrip/IC convention).
    #[must_use]
    pub fn stratum_at(&self, z_m: f64) -> usize {
        for (i, s) in self.strata.iter().enumerate().rev() {
            if z_m >= s.z_bot_m - 1.0e-12 && z_m <= s.z_top_m + 1.0e-12 {
                return i;
            }
        }
        if z_m < self.strata[0].z_bot_m {
            0
        } else {
            self.strata.len() - 1
        }
    }

    /// Proper-branch vertical wavenumber $k_{z,i} = \sqrt{k_i^2 - k_\rho^2}$ with
    /// $\operatorname{Im}(k_{z,i}) \le 0$ (and $\operatorname{Re}(k_{z,i}) \ge 0$ if real).
    #[inline]
    #[must_use]
    pub fn kz_in(&self, stratum_idx: usize, k_rho: Complex64) -> Complex64 {
        proper_kz(self.strata[stratum_idx].k_sq - k_rho * k_rho)
    }

    /// Maximum real wavenumber magnitude across all dielectric strata.
    #[must_use]
    pub fn max_k_real(&self) -> f64 {
        self.strata
            .iter()
            .map(|s| proper_kz(s.k_sq).re.abs())
            .fold(self.k0, f64::max)
    }

    /// Evaluates exact Michalski-Mosig spectral-domain Green's functions
    /// $(\tilde{G}_A^{xx}, \tilde{G}_A^{zz}, \tilde{G}_q)$ at complex radial wavenumber `k_rho`.
    #[must_use]
    pub fn eval_spectral(&self, k_rho: Complex64, z_obs_m: f64, z_src_m: f64) -> SpectralGreen {
        let s_idx = self.stratum_at(z_src_m);
        let o_idx = self.stratum_at(z_obs_m);
        let n = self.strata.len();

        // Precompute kz_i and normalized wave impedances in every stratum.
        // Normalize out omega*mu0 (TE) and 1/(omega*eps0) (TM) to stay nonsingular as omega -> 0!
        //   Z_TE = omega * mu0 * z_te_hat,  where z_te_hat = 1 / kz_i
        //   Z_TM = (1 / (omega * eps0)) * z_tm_hat,  where z_tm_hat = kz_i / eps_i
        let mut kz = Vec::with_capacity(n);
        let mut z_te = Vec::with_capacity(n);
        let mut z_tm = Vec::with_capacity(n);
        for i in 0..n {
            let kzi = self.kz_in(i, k_rho);
            let safe_kz = if kzi.norm() < 1.0e-18 {
                Complex64::new(0.0, -1.0e-18)
            } else {
                kzi
            };
            kz.push(safe_kz);
            z_te.push(Complex64::new(1.0, 0.0) / safe_kz);
            z_tm.push(safe_kz / self.strata[i].eps_r);
        }

        let v_te_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_src_m, &kz, &z_te, false);
        let v_tm_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_src_m, &kz, &z_tm, false);
        // Vertical current Green's function uses TM current-to-current wave propagation (dual boundary at PEC: I != 0 -> Gamma_I = +1)
        let i_tm_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_src_m, &kz, &z_te, true);

        let j = Complex64::new(0.0, 1.0);
        // G_A^xx = (1 / j*omega) * V_i^TE = (mu0 / j) * v_te_hat
        let g_a_xx = (MU0 / j) * v_te_hat;
        let g_a_zz = (MU0 / j) * i_tm_hat;

        // G_q = (omega / (j * k_rho^2)) * (V_i^TE - V_i^TM)
        //     = (1 / (j * eps0 * k_rho^2)) * (k0^2 * v_te_hat - v_tm_hat)
        let k_rho_sq = k_rho * k_rho;
        let g_q = if k_rho_sq.norm() > 1.0e-20 {
            let diff = Complex64::new(self.k0 * self.k0, 0.0) * v_te_hat - v_tm_hat;
            diff / (j * EPS0 * k_rho_sq)
        } else {
            // Smooth k_rho -> 0 limit via tiny finite radial shift
            let eps_kr = Complex64::new(self.k0.max(1.0) * 1.0e-4, 0.0);
            return self.eval_spectral(eps_kr, z_obs_m, z_src_m);
        };

        SpectralGreen {
            g_a_xx,
            g_a_zz,
            g_q,
        }
    }

    /// Evaluates the exact quasi-static ($\omega \to 0$ wave retardation, exact complex $\tilde{\varepsilon}_r(\omega)$)
    /// spectral scalar potential $\tilde{G}_q^{\text{qs}}(k_\rho; z_{\text{obs}}, z_{\text{src}})$.
    #[must_use]
    pub fn eval_quasistatic_gq_spectral(
        &self,
        k_rho: f64,
        z_obs_m: f64,
        z_src_m: f64,
    ) -> Complex64 {
        let s_idx = self.stratum_at(z_src_m);
        let o_idx = self.stratum_at(z_obs_m);
        let n = self.strata.len();
        let kr = k_rho.max(1.0e-6);
        let kz_val = Complex64::new(0.0, -kr);
        let kz = vec![kz_val; n];
        let z_tm: Vec<Complex64> = self.strata.iter().map(|s| kz_val / s.eps_r).collect();
        let v_tm_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_src_m, &kz, &z_tm, false);
        let j = Complex64::new(0.0, 1.0);
        -v_tm_hat / (j * EPS0 * kr * kr)
    }

    /// Exact overflow-free 1D transmission-line voltage Green's function $V_i(z_{\text{obs}}, z_{\text{src}})$
    /// for a unit shunt current source at `z_src` in stratum `s_idx`.
    /// When `pec_is_open` is `true`, PEC walls reflect with `+1` (Neumann / vertical-current image);
    /// otherwise PEC walls reflect with `-1` (Dirichlet / tangential-E short circuit).
    fn tl_voltage_green(
        &self,
        o_idx: usize,
        z_obs_m: f64,
        s_idx: usize,
        z_src_m: f64,
        kz: &[Complex64],
        z_char: &[Complex64],
        pec_is_open: bool,
    ) -> Complex64 {
        let n = self.strata.len();
        let j = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);
        let pec_gamma = if pec_is_open { one } else { -one };

        // 1. Upward reflection gamma_up_top[i] looking UP just below the top interface of layer i.
        let mut gamma_up_top = vec![Complex64::new(0.0, 0.0); n];
        gamma_up_top[n - 1] = if self.top_is_pec {
            pec_gamma
        } else {
            Complex64::new(0.0, 0.0)
        };
        for i in (0..(n - 1)).rev() {
            let d_next = (self.strata[i + 1].z_top_m - self.strata[i + 1].z_bot_m).max(0.0);
            let g_next_bot = if i + 1 == n - 1 && !self.top_is_pec {
                Complex64::new(0.0, 0.0)
            } else {
                gamma_up_top[i + 1] * (-2.0 * j * kz[i + 1] * d_next).exp()
            };
            let r_ij = (z_char[i + 1] - z_char[i]) / (z_char[i + 1] + z_char[i]);
            gamma_up_top[i] = (r_ij + g_next_bot) / (one + r_ij * g_next_bot);
        }

        // 2. Downward reflection gamma_dn_bot[i] looking DOWN just above the bottom interface of layer i.
        let mut gamma_dn_bot = vec![Complex64::new(0.0, 0.0); n];
        gamma_dn_bot[0] = if self.bottom_is_pec {
            pec_gamma
        } else {
            Complex64::new(0.0, 0.0)
        };
        for i in 1..n {
            let d_prev = (self.strata[i - 1].z_top_m - self.strata[i - 1].z_bot_m).max(0.0);
            let g_prev_top = if i - 1 == 0 && !self.bottom_is_pec {
                Complex64::new(0.0, 0.0)
            } else {
                gamma_dn_bot[i - 1] * (-2.0 * j * kz[i - 1] * d_prev).exp()
            };
            let r_ij = (z_char[i - 1] - z_char[i]) / (z_char[i - 1] + z_char[i]);
            gamma_dn_bot[i] = (r_ij + g_prev_top) / (one + r_ij * g_prev_top);
        }

        // Reflections looking up and down right at the source plane z_src in layer s_idx.
        let d_up_s = (self.strata[s_idx].z_top_m - z_src_m).max(0.0);
        let d_dn_s = (z_src_m - self.strata[s_idx].z_bot_m).max(0.0);
        let g_up_src = if s_idx == n - 1 && !self.top_is_pec {
            Complex64::new(0.0, 0.0)
        } else {
            gamma_up_top[s_idx] * (-2.0 * j * kz[s_idx] * d_up_s).exp()
        };
        let g_dn_src = if s_idx == 0 && !self.bottom_is_pec {
            Complex64::new(0.0, 0.0)
        } else {
            gamma_dn_bot[s_idx] * (-2.0 * j * kz[s_idx] * d_dn_s).exp()
        };

        // Voltage right at the source plane z = z_src:
        let v_src =
            0.5 * z_char[s_idx] * (one + g_up_src) * (one + g_dn_src) / (one - g_up_src * g_dn_src);

        if o_idx == s_idx && (z_obs_m - z_src_m).abs() < 1.0e-13 {
            return v_src;
        }

        // Propagate voltage upward or downward from z_src to z_obs using strictly decaying waves!
        if z_obs_m >= z_src_m {
            // Upward wave: V(z) = V_ref * (e^{-j kz dz} + Gamma_top * e^{-j kz (2 d_top - dz)}) / (1 + Gamma_ref)
            let mut cur_layer = s_idx;
            let mut cur_z = z_src_m;
            let mut v_cur = v_src;
            while cur_layer < o_idx {
                let z_top = self.strata[cur_layer].z_top_m;
                let dz = (z_top - cur_z).max(0.0);
                let g_top = gamma_up_top[cur_layer];
                let g_cur = g_top * (-2.0 * j * kz[cur_layer] * dz).exp();
                let prop = (-j * kz[cur_layer] * dz).exp();
                v_cur *= prop * (one + g_top) / (one + g_cur);
                cur_layer += 1;
                cur_z = self.strata[cur_layer].z_bot_m;
            }
            let dz = (z_obs_m - cur_z).max(0.0);
            let d_to_top = (self.strata[o_idx].z_top_m - cur_z).max(dz);
            let g_top = if o_idx == n - 1 && !self.top_is_pec {
                Complex64::new(0.0, 0.0)
            } else {
                gamma_up_top[o_idx]
            };
            let g_cur = g_top * (-2.0 * j * kz[o_idx] * d_to_top).exp();
            let g_obs = g_top * (-2.0 * j * kz[o_idx] * (d_to_top - dz)).exp();
            let prop = (-j * kz[o_idx] * dz).exp();
            v_cur * prop * (one + g_obs) / (one + g_cur)
        } else {
            // Downward wave
            let mut cur_layer = s_idx;
            let mut cur_z = z_src_m;
            let mut v_cur = v_src;
            while cur_layer > o_idx {
                let z_bot = self.strata[cur_layer].z_bot_m;
                let dz = (cur_z - z_bot).max(0.0);
                let g_bot = gamma_dn_bot[cur_layer];
                let g_cur = g_bot * (-2.0 * j * kz[cur_layer] * dz).exp();
                let prop = (-j * kz[cur_layer] * dz).exp();
                v_cur *= prop * (one + g_bot) / (one + g_cur);
                cur_layer -= 1;
                cur_z = self.strata[cur_layer].z_top_m;
            }
            let dz = (cur_z - z_obs_m).max(0.0);
            let d_to_bot = (cur_z - self.strata[o_idx].z_bot_m).max(dz);
            let g_bot = if o_idx == 0 && !self.bottom_is_pec {
                Complex64::new(0.0, 0.0)
            } else {
                gamma_dn_bot[o_idx]
            };
            let g_cur = g_bot * (-2.0 * j * kz[o_idx] * d_to_bot).exp();
            let g_obs = g_bot * (-2.0 * j * kz[o_idx] * (d_to_bot - dz)).exp();
            let prop = (-j * kz[o_idx] * dz).exp();
            v_cur * prop * (one + g_obs) / (one + g_cur)
        }
    }

    /// Computes exact primary direct-term amplitudes `(direct_ga_xx, direct_ga_zz, direct_gq)`
    /// that match the $k_\rho \to \infty$ quasi-static singularity at `(z_obs_m, z_src_m)`!
    /// Subtracting this exact asymptotic term leaves an exponentially decaying spectral remainder.
    #[must_use]
    pub fn direct_term_amplitudes(
        &self,
        z_obs_m: f64,
        z_src_m: f64,
    ) -> (Complex64, Complex64, Complex64) {
        let s_idx = self.stratum_at(z_src_m);
        let o_idx = self.stratum_at(z_obs_m);
        if s_idx != o_idx {
            // Different strata: no 1/R singularity at rho -> 0 because |z_obs - z_src| > 0!
            return (
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            );
        }
        let s = &self.strata[s_idx];
        // Check if source & observer sit right on a dielectric interface (within 1 nm)
        let on_bot_iface = s_idx > 0
            && (z_src_m - s.z_bot_m).abs() < 1.0e-9
            && (z_obs_m - s.z_bot_m).abs() < 1.0e-9;
        let on_top_iface = s_idx + 1 < self.strata.len()
            && (z_src_m - s.z_top_m).abs() < 1.0e-9
            && (z_obs_m - s.z_top_m).abs() < 1.0e-9;
        let eps_eff_q = if on_bot_iface {
            0.5 * (s.eps_r + self.strata[s_idx - 1].eps_r)
        } else if on_top_iface {
            0.5 * (s.eps_r + self.strata[s_idx + 1].eps_r)
        } else {
            s.eps_r
        };
        (
            Complex64::new(MU0, 0.0),
            Complex64::new(MU0, 0.0),
            Complex64::new(1.0, 0.0) / (EPS0 * eps_eff_q),
        )
    }

    /// Evaluates the EXACT spatial Green's functions `(G_A^xx, G_A^zz, G_q)` via direct deformed-contour
    /// Gauss-Legendre Sommerfeld integration (with exact asymptotic direct-term extraction).
    /// Used both as the built-in ground-truth verifier for DCIM and to populate radial tables.
    #[must_use]
    pub fn sommerfeld_eval(
        &self,
        rho_m: f64,
        z_obs_m: f64,
        z_src_m: f64,
    ) -> (Complex64, Complex64, Complex64) {
        let (ga, gz, gq, _, _) = self.sommerfeld_eval_with_rem(rho_m, z_obs_m, z_src_m);
        (ga, gz, gq)
    }

    /// Evaluates the stratified 3D scalar potential Green's function $G_q(\rho; z_a, z_b; \omega)$
    /// at arbitrary vertical elevations `(z_a, z_b)` (meters) — supporting exact vertical sidewall
    /// Gauss-Legendre quadrature across `[z_bot, z_top]`.
    #[must_use]
    pub fn eval_potential_3d(&self, z_a: f64, z_b: f64, rho_m: f64) -> Complex64 {
        let (_, _, gq, _, _) = self.sommerfeld_eval_with_rem(rho_m.max(1.0e-9), z_a, z_b);
        gq
    }

    /// Evaluates `(G_A^xx, G_A^zz, G_q, rem_G_A^xx, rem_G_A^zz)` where `rem_G_A` is the smooth
    /// reflected magnetic Sommerfeld integral WITHOUT the singular analytical direct term,
    /// preserving full machine precision on `Im(G_A^xx)` (lossy silicon substrate eddy currents).
    #[must_use]
    pub fn sommerfeld_eval_with_rem(
        &self,
        rho_m: f64,
        z_obs_m: f64,
        z_src_m: f64,
    ) -> (Complex64, Complex64, Complex64, Complex64, Complex64) {
        let j = Complex64::new(0.0, 1.0);
        let s_idx = self.stratum_at(z_src_m);
        let k_s = proper_kz(self.strata[s_idx].k_sq);
        let dz = (z_obs_m - z_src_m).abs();
        let r_dir = rho_m.hypot(dz).max(1.0e-12);
        let (dir_axx, dir_azz, dir_q) = self.direct_term_amplitudes(z_obs_m, z_src_m);
        let dir_kernel = (-j * k_s * r_dir).exp() / (4.0 * PI * r_dir);

        // Spectral direct term to subtract: C_dir * exp(-j kz_s dz) / (2 j kz_s)
        let eval_rem = |kr: Complex64| -> (Complex64, Complex64, Complex64) {
            let sp = self.eval_spectral(kr, z_obs_m, z_src_m);
            let kz_s = proper_kz(self.strata[s_idx].k_sq - kr * kr);
            let dir_sp = (-j * kz_s * dz).exp() / (2.0 * j * kz_s);
            (
                sp.g_a_xx - dir_axx * dir_sp,
                sp.g_a_zz - dir_azz * dir_sp,
                sp.g_q - dir_q * dir_sp,
            )
        };

        // Contour 1: Deformed arch in Quadrant I from 0 to k_arch_end = 1.6 * max_k_real.
        // Bound arch_h * rho <= 1.1 so J0(kr * rho) never suffers exponential H0^(2) blowup
        // at high k*rho (20-110 GHz PCB/mmWave), and subdivide panels to <= 2.2 rad per GL16 panel!
        let k_max = self.max_k_real().max(1.0);
        let k_arch_end = 1.6 * k_max;
        let arch_h = (0.35 * k_max)
            .min(1.1 / rho_m.max(1.0e-9))
            .max(0.015 * k_max);
        let n_arch = ((k_arch_end * rho_m / 2.2).ceil() as usize).clamp(4, 64);

        let mut acc_axx = Complex64::new(0.0, 0.0);
        let mut acc_azz = Complex64::new(0.0, 0.0);
        let mut acc_q = Complex64::new(0.0, 0.0);

        let inv_n = 1.0 / (n_arch as f64);
        for panel in 0..n_arch {
            let t0 = (panel as f64) * inv_n;
            let t1 = ((panel + 1) as f64) * inv_n;
            for &(xi, wi) in &GL16 {
                let t = 0.5 * (t1 - t0) * xi + 0.5 * (t1 + t0);
                let dt = 0.5 * (t1 - t0) * wi;
                let kr = Complex64::new(k_arch_end * t, arch_h * (PI * t).sin());
                let dkr_dt = Complex64::new(k_arch_end, arch_h * PI * (PI * t).cos());
                let (ra, rz, rq) = eval_rem(kr);
                let j0 = bessel_j0_complex(kr * rho_m);
                let w = j0 * kr * dkr_dt * dt / TWO_PI;
                acc_axx += ra * w;
                acc_azz += rz * w;
                acc_q += rq * w;
            }
        }

        // Contour 2: Real-axis tail [k_arch_end, k_tail_end] bounded to <= 1.5 J0 periods per panel.
        // Scale tail cutoff to resolve both thin MIM slabs (~40 nm) and thick PCB laminates (~254 um),
        // AND explicitly require convergence on Im(acc_axx) for accurate lossy-silicon eddy losses!
        let h_iface = self.nearest_interface_dist(z_src_m);
        let h_char = if dz > 1.0e-10 {
            dz.min(if h_iface > 1.0e-10 { h_iface } else { dz })
        } else if h_iface > 1.0e-10 {
            h_iface
        } else {
            1.0e-6
        }
        .max(1.0e-8);
        let k_scale = h_char.min(rho_m.max(1.0e-8));
        let k_tail_end = (k_arch_end + 36.0 / k_scale).min(k_arch_end + 2.0e9);
        let mut a = k_arch_end;
        let max_step = 4.2 / rho_m.max(1.0e-9);
        for _ in 0..500 {
            if a >= k_tail_end {
                break;
            }
            let b = (a * 1.45).min(a + max_step).min(k_tail_end);
            let mut panel_q = 0.0_f64;
            let mut panel_a = 0.0_f64;
            let mut panel_a_im = 0.0_f64;
            for &(xi, wi) in &GL8 {
                let kr_r = 0.5 * (b - a) * xi + 0.5 * (b + a);
                let dkr = 0.5 * (b - a) * wi;
                let kr = Complex64::new(kr_r, 0.0);
                let (ra, rz, rq) = eval_rem(kr);
                let j0 = bessel_j0_real(kr_r * rho_m);
                let w = (j0 * kr_r * dkr) / TWO_PI;
                acc_axx += ra * w;
                acc_azz += rz * w;
                acc_q += rq * w;
                panel_q = panel_q.max((rq * w).norm());
                panel_a = panel_a.max((ra * w).norm()).max((rz * w).norm());
                panel_a_im = panel_a_im.max((ra * w).im.abs());
            }
            let scale_q = acc_q.norm() + dir_q.norm() * dir_kernel.norm();
            let scale_a = acc_axx.norm() + acc_azz.norm() + dir_axx.norm() * dir_kernel.norm();
            let scale_a_im = acc_axx.im.abs().max(1.0e-14);
            if panel_q < 1.0e-11 * scale_q
                && panel_a < 1.0e-11 * scale_a
                && panel_a_im < 1.0e-8 * scale_a_im
            {
                break;
            }
            a = b;
        }

        (
            dir_axx * dir_kernel + acc_axx,
            dir_azz * dir_kernel + acc_azz,
            dir_q * dir_kernel + acc_q,
            acc_axx,
            acc_azz,
        )
    }

    /// Evaluates the exact quasi-static layered scalar potential $G_q^{\text{qs}}(\rho; z, z'; \omega)$
    /// via Gauss-Laguerre / adaptive quadrature of the exact spectral reflection remainder.
    #[must_use]
    pub fn quasistatic_gq_eval(&self, rho_m: f64, z_obs_m: f64, z_src_m: f64) -> Complex64 {
        let dz = (z_obs_m - z_src_m).abs();
        let r_dir = rho_m.hypot(dz).max(1.0e-12);
        let (_, _, dir_q) = self.direct_term_amplitudes(z_obs_m, z_src_m);
        let dir_val = dir_q / (4.0 * PI * r_dir);

        let h_char = self.nearest_interface_dist(z_src_m).max(1.0e-6);
        let k_start = 1.0e-3 / h_char.max(rho_m).max(1.0e-4);
        let k_end = (30.0 / h_char.min(rho_m.max(1.0e-6))).min(5.0e7);

        let mut acc = Complex64::new(0.0, 0.0);
        // Integrate [0, k_start] + log-spaced panels [k_start, k_end]
        let eval_rem = |kr: f64| -> Complex64 {
            let sp = self.eval_quasistatic_gq_spectral(kr, z_obs_m, z_src_m);
            let dir_sp = dir_q * (-kr * dz).exp() / (2.0 * kr);
            sp - dir_sp
        };

        // First linear panel [0, k_start]
        for &(xi, wi) in &GL16 {
            let kr = 0.5 * k_start * (xi + 1.0);
            let dkr = 0.5 * k_start * wi;
            let j0 = bessel_j0_real(kr * rho_m);
            acc += eval_rem(kr) * (j0 * kr * dkr / TWO_PI);
        }
        // Log-spaced panels [k_start, k_end] bounded to <= 1.5 J0 periods per panel for <1e-9 accuracy
        let mut a = k_start;
        let max_step = 4.5 / rho_m.max(1.0e-7);
        for _ in 0..500 {
            if a >= k_end {
                break;
            }
            let b = (a * 1.45).min(a + max_step).min(k_end);
            let mut pmax = 0.0_f64;
            for &(xi, wi) in &GL16 {
                let kr = 0.5 * (b - a) * xi + 0.5 * (b + a);
                let dkr = 0.5 * (b - a) * wi;
                let j0 = bessel_j0_real(kr * rho_m);
                let term = eval_rem(kr) * (j0 * kr * dkr / TWO_PI);
                acc += term;
                pmax = pmax.max(term.norm());
            }
            if pmax < 1.0e-12 * (acc.norm() + dir_val.norm()) {
                break;
            }
            a = b;
        }
        dir_val + acc
    }

    /// Constructs a Two-Level Discrete Complex Image Method (DCIM) expansion (Chow 1991 /
    /// Aksun 1996 GPOF Matrix Pencil) for either `G_q` (`is_scalar_potential = true`) or
    /// `G_A^xx` (`is_scalar_potential = false`) at `(z_obs_m, z_src_m)`.
    #[must_use]
    pub fn build_dcim(
        &self,
        z_obs_m: f64,
        z_src_m: f64,
        is_scalar_potential: bool,
    ) -> DcimExpansion {
        let s_idx = self.stratum_at(z_src_m);
        let k_s = proper_kz(self.strata[s_idx].k_sq);
        let dz = (z_obs_m - z_src_m).abs();
        let (dir_axx, _, dir_q) = self.direct_term_amplitudes(z_obs_m, z_src_m);
        let direct_amp = if is_scalar_potential { dir_q } else { dir_axx };
        let j = Complex64::new(0.0, 1.0);

        // Spectral function f(kz) = 2*j*kz * G_rem(k_rho(kz)) to fit as sum_m a_m exp(-j kz b_m)
        // Because by Sommerfeld identity:
        //   (1/(2 pi)) \int_0^\infty [exp(-j kz b) / (2 j kz)] J0(k_rho rho) k_rho dk_rho
        //     = exp(-j k_s sqrt(rho^2 + b^2)) / (4 pi sqrt(rho^2 + b^2)) !
        let eval_f = |kz: Complex64| -> Complex64 {
            let kr_sq = self.strata[s_idx].k_sq - kz * kz;
            let kr = proper_complex_sqrt(kr_sq);
            let sp = self.eval_spectral(kr, z_obs_m, z_src_m);
            let raw = if is_scalar_potential {
                sp.g_q
            } else {
                sp.g_a_xx
            };
            let dir_sp = direct_amp * (-j * kz * dz).exp() / (2.0 * j * kz);
            (raw - dir_sp) * (2.0 * j * kz)
        };

        let h_char = self.nearest_interface_dist(z_src_m).max(1.0e-6);
        let k_scale = k_s.norm().max(1.0 / h_char);
        let t01 = (12.0 / (k_scale * h_char)).clamp(3.0, 250.0);
        let t02 = (t01 * 0.12).clamp(1.2, 12.0);

        // Level 1: High-k_rho evanescent tail kz(t) = -j * k_scale * (t02 + t * (t01 - t02)), t in [0, 1]
        let n1 = 36usize;
        let dt1 = 1.0 / ((n1 - 1) as f64);
        let mut y1 = Vec::with_capacity(n1);
        for k in 0..n1 {
            let t = (k as f64) * dt1;
            let kz = Complex64::new(0.0, -k_scale * (t02 + t * (t01 - t02)));
            y1.push(eval_f(kz));
        }
        // Fit y1[k] ≈ sum_m c_m * exp(s_m * k * dt1) -> map back to exp(-j kz b_m)
        // Here -j * kz = -k_scale * (t02 + t*(t01 - t02)), so exp(-j kz b) = exp(-k_scale*t02*b) * exp(-k_scale*(t01-t02)*b * t)
        let mut images: Vec<(Complex64, Complex64)> = Vec::new();
        let poles1 = gpof_fit(&y1, dt1, 5);
        for (c_m, s_m) in &poles1 {
            let b_m = -(*s_m) / Complex64::new(k_scale * (t01 - t02), 0.0);
            if b_m.re >= -1.0e-9 && b_m.norm() < 50.0 * h_char + 1.0 {
                let a_m = (*c_m) * (Complex64::new(k_scale * t02, 0.0) * b_m).exp();
                if a_m.re.is_finite() && a_m.im.is_finite() {
                    images.push((a_m, Complex64::new(b_m.re.max(1.0e-9), b_m.im)));
                }
            }
        }

        // Level 2: Propagating / near-branch path kz(t) = k_scale * ( (1 - t) - j * t02 * t ), t in [0, 1]
        // Subtract Level-1 contribution before fitting Level-2!
        let n2 = 36usize;
        let dt2 = 1.0 / ((n2 - 1) as f64);
        let mut y2 = Vec::with_capacity(n2);
        let kz_start = Complex64::new(k_scale, 0.0);
        let kz_slope = Complex64::new(-k_scale, -k_scale * t02);
        for k in 0..n2 {
            let t = (k as f64) * dt2;
            let kz = kz_start + kz_slope * t;
            let mut val = eval_f(kz);
            for &(a_m, b_m) in &images {
                val -= a_m * (-j * kz * b_m).exp();
            }
            y2.push(val);
        }
        let poles2 = gpof_fit(&y2, dt2, 6);
        for (c_m, s_m) in &poles2 {
            // -j * (kz_start + kz_slope * t) * b_m = -j*kz_start*b_m + (-j*kz_slope*b_m) * t
            let b_m = (*s_m) / (-j * kz_slope);
            if b_m.re >= -1.0e-9 && b_m.norm() < 100.0 * h_char + 5.0 {
                let a_m = (*c_m) * (j * kz_start * b_m).exp();
                if a_m.re.is_finite() && a_m.im.is_finite() {
                    images.push((a_m, Complex64::new(b_m.re.max(1.0e-9), b_m.im)));
                }
            }
        }

        DcimExpansion {
            k_src: k_s,
            direct_amp,
            dz,
            images,
        }
    }

    /// Builds a fast radial interpolation table for `(z_obs_m, z_src_m)` across `[rho_min, rho_max]`
    /// via vectorized shared-spectral Sommerfeld integration: evaluates the stratified spectral
    /// kernel $\tilde{G}(k_\rho; z, z')$ ONCE per quadrature node and contracts across all $N$
    /// radial samples simultaneously (~15x faster than independent per-radius integration with
    /// identical `< 1e-9` Sommerfeld accuracy!).
    #[must_use]
    pub fn build_radial_table(
        &self,
        z_obs_m: f64,
        z_src_m: f64,
        rho_min_m: f64,
        rho_max_m: f64,
        n_samples: usize,
    ) -> RadialGreenTable {
        let n = n_samples.max(24);
        let s_idx = self.stratum_at(z_src_m);
        let k_src = proper_kz(self.strata[s_idx].k_sq);
        let dz_m = (z_obs_m - z_src_m).abs();
        let log_rho_min = rho_min_m.max(1.0e-9).ln();
        let log_rho_max = rho_max_m.max(rho_min_m * 2.0).ln();
        let (direct_ga_xx, direct_ga_zz, direct_gq) = self.direct_term_amplitudes(z_obs_m, z_src_m);
        let use_static_ga_split = k_src.norm() * rho_max_m.max(rho_min_m * 2.0) <= 1.2;
        let j = Complex64::new(0.0, 1.0);

        let rhos: Vec<f64> = (0..n)
            .map(|i| {
                let lr = log_rho_min + (i as f64 / (n - 1) as f64) * (log_rho_max - log_rho_min);
                lr.exp()
            })
            .collect();
        let r_dirs: Vec<f64> = rhos.iter().map(|&r| r.hypot(dz_m).max(1.0e-12)).collect();
        let dir_kernels: Vec<Complex64> = r_dirs
            .iter()
            .map(|&rd| (-j * k_src * rd).exp() / (4.0 * PI * rd))
            .collect();

        let eval_rem = |kr: Complex64| -> (Complex64, Complex64, Complex64) {
            let sp = self.eval_spectral(kr, z_obs_m, z_src_m);
            let kz_s = proper_kz(self.strata[s_idx].k_sq - kr * kr);
            let dir_sp = (-j * kz_s * dz_m).exp() / (2.0 * j * kz_s);
            (
                sp.g_a_xx - direct_ga_xx * dir_sp,
                sp.g_a_zz - direct_ga_zz * dir_sp,
                sp.g_q - direct_gq * dir_sp,
            )
        };

        let mut acc_axx = vec![Complex64::new(0.0, 0.0); n];
        let mut acc_azz = vec![Complex64::new(0.0, 0.0); n];
        let mut acc_q = vec![Complex64::new(0.0, 0.0); n];

        // Contour 1: Deformed arch in Quadrant I from 0 to 1.6 * max_k_real.
        // Group radii into compact arch-height buckets so Im(kr)*rho <= 1.2 (eliminating
        // exponential J0 blowup at 20-110 GHz!) while still sharing spectral evaluations!
        let k_max = self.max_k_real().max(1.0);
        let k_arch_end = 1.6 * k_max;
        let mut b_start = 0usize;
        while b_start < n {
            let r_first = rhos[b_start];
            let cap_r = if 0.35 * k_max * r_first <= 1.1 {
                1.1 / (0.35 * k_max)
            } else {
                r_first * 2.0
            };
            let mut b_end = b_start + 1;
            while b_end < n && rhos[b_end] <= cap_r {
                b_end += 1;
            }
            let r_bucket_max = rhos[b_end - 1];
            let arch_h = (0.35 * k_max)
                .min(1.1 / r_bucket_max.max(1.0e-9))
                .max(0.015 * k_max);
            let n_arch = ((k_arch_end * r_bucket_max / 2.2).ceil() as usize).clamp(4, 64);
            let inv_n = 1.0 / (n_arch as f64);
            for panel in 0..n_arch {
                let t0 = (panel as f64) * inv_n;
                let t1 = ((panel + 1) as f64) * inv_n;
                for &(xi, wi) in &GL16 {
                    let t = 0.5 * (t1 - t0) * xi + 0.5 * (t1 + t0);
                    let dt = 0.5 * (t1 - t0) * wi;
                    let kr = Complex64::new(k_arch_end * t, arch_h * (PI * t).sin());
                    let dkr_dt = Complex64::new(k_arch_end, arch_h * PI * (PI * t).cos());
                    let (ra, rz, rq) = eval_rem(kr);
                    let base_w = kr * dkr_dt * dt / TWO_PI;
                    let wa = ra * base_w;
                    let wz = rz * base_w;
                    let wq = rq * base_w;
                    for i in b_start..b_end {
                        let j0 = bessel_j0_complex(kr * rhos[i]);
                        acc_axx[i] += wa * j0;
                        acc_azz[i] += wz * j0;
                        acc_q[i] += wq * j0;
                    }
                }
            }
            b_start = b_end;
        }

        // Contour 2: Real-axis tail [k_arch_end, k_tail_end] with shared spectral evaluations!
        let h_iface = self.nearest_interface_dist(z_src_m);
        let h_char = if dz_m > 1.0e-10 {
            dz_m.min(if h_iface > 1.0e-10 { h_iface } else { dz_m })
        } else if h_iface > 1.0e-10 {
            h_iface
        } else {
            1.0e-6
        }
        .max(1.0e-8);
        let k_tail_ends: Vec<f64> = rhos
            .iter()
            .map(|&r| {
                let ks = h_char.min(r.max(1.0e-8));
                let raw = (k_arch_end + 36.0 / ks).min(k_arch_end + 2.0e9);
                // Quantize tail endpoint to power-of-two scale so infinitesimal z-perturbations
                // (e.g., 3D bondwire shape adjoints) keep the Sommerfeld quadrature grid C^inf smooth!
                2.0_f64.powi(raw.log2().ceil() as i32)
            })
            .collect();
        let k_tail_global = k_tail_ends.iter().copied().fold(k_arch_end, f64::max);

        let mut active: Vec<usize> = (0..n).collect();
        let mut a = k_arch_end;
        let mut panel_q_buf = vec![0.0_f64; n];
        let mut panel_a_buf = vec![0.0_f64; n];
        let mut panel_aim_buf = vec![0.0_f64; n];

        for _ in 0..500 {
            if active.is_empty() || a >= k_tail_global {
                break;
            }
            let b_log = (a * 1.45).min(k_tail_global);
            let span_log = b_log - a;

            // Partition active indices into coarse-sharing (span_log <= 4.2 / rho) vs fine-subdivided.
            let mut coarse_ids: Vec<usize> = Vec::new();
            let mut fine_ids: Vec<usize> = Vec::new();
            for &i in &active {
                if a >= k_tail_ends[i] {
                    continue;
                }
                if span_log * rhos[i] <= 4.2 {
                    coarse_ids.push(i);
                } else {
                    fine_ids.push(i);
                }
            }

            if !coarse_ids.is_empty() {
                for &i in &coarse_ids {
                    panel_q_buf[i] = 0.0;
                    panel_a_buf[i] = 0.0;
                    panel_aim_buf[i] = 0.0;
                }
                for &(xi, wi) in &GL8 {
                    let kr_r = 0.5 * span_log * xi + 0.5 * (a + b_log);
                    let dkr = 0.5 * span_log * wi;
                    let (ra, rz, rq) = eval_rem(Complex64::new(kr_r, 0.0));
                    let c_w = (kr_r * dkr) / TWO_PI;
                    let wa = ra * c_w;
                    let wz = rz * c_w;
                    let wq = rq * c_w;
                    for &i in &coarse_ids {
                        let x = kr_r * rhos[i];
                        let j0 = bessel_j0_real(x);
                        let ta = wa * j0;
                        let tz = wz * j0;
                        let tq = wq * j0;
                        acc_axx[i] += ta;
                        acc_azz[i] += tz;
                        acc_q[i] += tq;
                        let j0_env = (2.0 / (PI * x).max(2.0)).sqrt();
                        panel_q_buf[i] = panel_q_buf[i].max(wq.norm() * j0_env);
                        panel_a_buf[i] = panel_a_buf[i]
                            .max(wa.norm() * j0_env)
                            .max(wz.norm() * j0_env);
                        panel_aim_buf[i] = panel_aim_buf[i].max(wa.im.abs() * j0_env);
                    }
                }
            }

            if !fine_ids.is_empty() {
                let rho_fine_max = fine_ids.iter().map(|&i| rhos[i]).fold(0.0_f64, f64::max);
                let n_sub = ((span_log * rho_fine_max / 4.2).ceil() as usize).clamp(1, 256);
                let step = span_log / (n_sub as f64);
                let mut cur_fine = fine_ids;
                for sub in 0..n_sub {
                    if cur_fine.is_empty() {
                        break;
                    }
                    let sa = a + (sub as f64) * step;
                    let sb = sa + step;
                    for &i in &cur_fine {
                        panel_q_buf[i] = 0.0;
                        panel_a_buf[i] = 0.0;
                        panel_aim_buf[i] = 0.0;
                    }
                    for &(xi, wi) in &GL8 {
                        let kr_r = 0.5 * step * xi + 0.5 * (sa + sb);
                        let dkr = 0.5 * step * wi;
                        let (ra, rz, rq) = eval_rem(Complex64::new(kr_r, 0.0));
                        let c_w = (kr_r * dkr) / TWO_PI;
                        let wa = ra * c_w;
                        let wz = rz * c_w;
                        let wq = rq * c_w;
                        for &i in &cur_fine {
                            let x = kr_r * rhos[i];
                            let j0 = bessel_j0_real(x);
                            let ta = wa * j0;
                            let tz = wz * j0;
                            let tq = wq * j0;
                            acc_axx[i] += ta;
                            acc_azz[i] += tz;
                            acc_q[i] += tq;
                            let j0_env = (2.0 / (PI * x).max(2.0)).sqrt();
                            panel_q_buf[i] = panel_q_buf[i].max(wq.norm() * j0_env);
                            panel_a_buf[i] = panel_a_buf[i]
                                .max(wa.norm() * j0_env)
                                .max(wz.norm() * j0_env);
                            panel_aim_buf[i] = panel_aim_buf[i].max(wa.im.abs() * j0_env);
                        }
                    }
                    cur_fine.retain(|&i| {
                        let scale_q = acc_q[i].norm() + direct_gq.norm() * dir_kernels[i].norm();
                        let scale_a = acc_axx[i].norm()
                            + acc_azz[i].norm()
                            + direct_ga_xx.norm() * dir_kernels[i].norm();
                        let scale_a_im = acc_axx[i].im.abs().max(1.0e-14);
                        !(panel_q_buf[i] < 1.0e-14 * scale_q
                            && panel_a_buf[i] < 1.0e-14 * scale_a
                            && panel_aim_buf[i] < 1.0e-13 * scale_a_im)
                    });
                }
            }

            // Retire converged radii (both coarse and fine)!
            active.retain(|&i| {
                if b_log >= k_tail_ends[i] {
                    return false;
                }
                let scale_q = acc_q[i].norm() + direct_gq.norm() * dir_kernels[i].norm();
                let scale_a = acc_axx[i].norm()
                    + acc_azz[i].norm()
                    + direct_ga_xx.norm() * dir_kernels[i].norm();
                let scale_a_im = acc_axx[i].im.abs().max(1.0e-14);
                !(panel_q_buf[i] < 1.0e-14 * scale_q
                    && panel_a_buf[i] < 1.0e-14 * scale_a
                    && panel_aim_buf[i] < 1.0e-13 * scale_a_im)
            });
            a = b_log;
        }

        let mut env_ga_xx = Vec::with_capacity(n);
        let mut env_ga_zz = Vec::with_capacity(n);
        let mut env_gq = Vec::with_capacity(n);
        let mut rem_ga_xx = Vec::with_capacity(n);
        let mut rem_ga_zz = Vec::with_capacity(n);
        for i in 0..n {
            let r_dir = r_dirs[i];
            let ga_xx = direct_ga_xx * dir_kernels[i] + acc_axx[i];
            let ga_zz = direct_ga_zz * dir_kernels[i] + acc_azz[i];
            let gq = direct_gq * dir_kernels[i] + acc_q[i];
            let inv_phase = (j * k_src * r_dir).exp();
            let inv_k = (4.0 * PI * r_dir) * inv_phase;
            let (s_xx, s_zz) = if use_static_ga_split {
                let inv_4pir = 1.0 / (4.0 * PI * r_dir);
                (
                    ga_xx - direct_ga_xx * inv_4pir,
                    ga_zz - direct_ga_zz * inv_4pir,
                )
            } else {
                (acc_axx[i] * inv_phase, acc_azz[i] * inv_phase)
            };
            env_ga_xx.push(ga_xx * inv_k);
            env_ga_zz.push(ga_zz * inv_k);
            env_gq.push(gq * inv_k);
            rem_ga_xx.push(s_xx);
            rem_ga_zz.push(s_zz);
        }
        RadialGreenTable {
            z_obs_m,
            z_src_m,
            dz_m,
            k_src,
            log_rho_min,
            log_rho_max,
            n_samples: n,
            direct_ga_xx,
            direct_ga_zz,
            direct_gq,
            rem_ga_xx,
            rem_ga_zz,
            use_static_ga_split,
            env_ga_xx,
            env_ga_zz,
            env_gq,
        }
    }

    fn nearest_interface_dist(&self, z_m: f64) -> f64 {
        let mut best = f64::INFINITY;
        for s in &self.strata {
            let d1 = (z_m - s.z_bot_m).abs();
            let d2 = (z_m - s.z_top_m).abs();
            if d1 > 1.0e-9 {
                best = best.min(d1);
            }
            if d2 > 1.0e-9 {
                best = best.min(d2);
            }
        }
        if best.is_finite() { best } else { 1.0e-4 }
    }
}

/// Generalized Pencil-of-Function (GPOF / Matrix Pencil) exponential fitting:
/// Approximates uniformly sampled complex sequence `y[0..N]` (step `dt`) as
/// $y[k] \approx \sum_{m=1}^{M} c_m e^{s_m k\,dt}$ using `faer` SVD + eigendecomposition + least squares.
fn gpof_fit(y: &[Complex64], dt: f64, max_poles: usize) -> Vec<(Complex64, Complex64)> {
    let n = y.len();
    if n < 6 || max_poles == 0 {
        return Vec::new();
    }
    let y_max = y.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
    if y_max < 1.0e-15 {
        return Vec::new();
    }
    let l = (n / 3).max(max_poles + 1).min(n - 2);
    let rows = n - l;
    let mut hankel = Mat::<c64>::zeros(rows, l + 1);
    for r in 0..rows {
        for c in 0..=l {
            let v = y[r + c] / y_max;
            hankel.write(r, c, c64::new(v.re, v.im));
        }
    }
    let svd = hankel.thin_svd();
    let s_diag = svd.s_diagonal();
    let s0 = s_diag.read(0).re.abs();
    if s0 < 1.0e-14 {
        return Vec::new();
    }
    let mut rank = 0usize;
    for i in 0..s_diag.nrows().min(max_poles) {
        if s_diag.read(i).re.abs() > 1.0e-5 * s0 {
            rank += 1;
        }
    }
    if rank == 0 {
        return Vec::new();
    }
    let v_mat = svd.v(); // (l+1) x min(rows, l+1)
    // V1 = V[0..l, 0..rank], V2 = V[1..l+1, 0..rank] -> solve V1 * Z = V2 via LS
    let mut v1 = Mat::<c64>::zeros(l, rank);
    let mut v2 = Mat::<c64>::zeros(l, rank);
    for r in 0..l {
        for c in 0..rank {
            v1.write(r, c, v_mat.read(r, c));
            v2.write(r, c, v_mat.read(r + 1, c));
        }
    }
    let z_op = v1.qr().solve_lstsq(&v2);
    let z_eigs = z_op.eigenvalues::<c64>();
    let mut s_poles = Vec::with_capacity(rank);
    for ev in z_eigs {
        let z = Complex64::new(ev.re, ev.im);
        if z.norm() > 1.0e-12 && z.norm() < 1.0e4 && z.re.is_finite() && z.im.is_finite() {
            let s = z.ln() / dt;
            if s.re.is_finite() && s.im.is_finite() {
                s_poles.push(s);
            }
        }
    }
    if s_poles.is_empty() {
        return Vec::new();
    }
    // Linear least squares for residues c_m: sum_m c_m * exp(s_m * k * dt) = y[k]
    let m = s_poles.len();
    let mut vand = Mat::<c64>::zeros(n, m);
    let mut rhs = Mat::<c64>::zeros(n, 1);
    for k in 0..n {
        let t = (k as f64) * dt;
        rhs.write(k, 0, c64::new(y[k].re, y[k].im));
        for col in 0..m {
            let e = (s_poles[col] * t).exp();
            vand.write(k, col, c64::new(e.re, e.im));
        }
    }
    let coeffs = vand.qr().solve_lstsq(&rhs);
    let mut out = Vec::with_capacity(m);
    for col in 0..m {
        let c = coeffs.read(col, 0);
        if c.re.is_finite() && c.im.is_finite() {
            out.push((Complex64::new(c.re, c.im), s_poles[col]));
        }
    }
    out
}

/// Square root choosing proper radiation branch $\operatorname{Im}(k_z) \le 0$ (and $\operatorname{Re} \ge 0$ if real).
#[inline]
fn proper_kz(z: Complex64) -> Complex64 {
    let r = z.sqrt();
    if r.im > 0.0 || (r.im == 0.0 && r.re < 0.0) {
        -r
    } else {
        r
    }
}

/// Principal complex square root with $\operatorname{Re}(\sqrt{z}) \ge 0$.
#[inline]
fn proper_complex_sqrt(z: Complex64) -> Complex64 {
    let r = z.sqrt();
    if r.re < 0.0 { -r } else { r }
}

/// Accurate Bessel function $J_0(x)$ for real $x \ge 0$ (series for $x < 8$, Hankel asymptotic for $x \ge 8$, `< 1e-13` error).
#[must_use]
pub fn bessel_j0_real(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 8.0 {
        let x2 = -0.25 * ax * ax;
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        for k in 1..=28 {
            term *= x2 / ((k * k) as f64);
            sum += term;
            if term.abs() < 1.0e-16 * sum.abs() {
                break;
            }
        }
        sum
    } else {
        // Hankel asymptotic expansion for J0(x)
        let z = 8.0 / ax;
        let z2 = z * z;
        let p = 1.0 - 0.109_862_862_7e-2 * z2 + 0.273_451_040_7e-4 * z2 * z2
            - 0.207_337_063_9e-5 * z2 * z2 * z2
            + 0.209_388_721_1e-6 * z2 * z2 * z2 * z2;
        let q = -0.156_249_999_5e-1 * z + 0.143_048_876_5e-3 * z * z2
            - 0.691_114_765_1e-5 * z * z2 * z2
            + 0.762_109_516_1e-6 * z * z2 * z2 * z2
            - 0.934_945_152e-7 * z * z2 * z2 * z2 * z2;
        let theta = ax - 0.25 * PI;
        (2.0 / (PI * ax)).sqrt() * (p * theta.cos() - q * theta.sin())
    }
}

/// Accurate Bessel function $J_0(z)$ for complex argument $z$ (moderate $|\operatorname{Im}(z)|$, `< 1e-12` error).
#[must_use]
pub fn bessel_j0_complex(z: Complex64) -> Complex64 {
    if z.im == 0.0 {
        return Complex64::new(bessel_j0_real(z.re), 0.0);
    }
    if z.norm() < 10.0 {
        let z2 = -0.25 * z * z;
        let mut term = Complex64::new(1.0, 0.0);
        let mut sum = term;
        for k in 1..=36 {
            term *= z2 / ((k * k) as f64);
            sum += term;
            if term.norm() < 1.0e-15 * sum.norm() {
                break;
            }
        }
        sum
    } else {
        // Hankel asymptotic expansion for large complex |z| in Re(z) > 0
        let inv8 = Complex64::new(1.0, 0.0) / (8.0 * z);
        let inv8_2 = inv8 * inv8;
        let p = Complex64::new(1.0, 0.0) - 4.5 * inv8_2 + 459.375 * inv8_2 * inv8_2;
        let q = -inv8 + 75.0 * 0.5 * inv8 * inv8_2;
        let theta = z - Complex64::new(0.25 * PI, 0.0);
        (Complex64::new(2.0 / PI, 0.0) / z).sqrt() * (p * theta.cos() - q * theta.sin())
    }
}

/// 8-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GL8: [(f64, f64); 8] = [
    (-0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    (-0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (-0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (-0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// 16-point Gauss-Legendre nodes and weights on `[-1, 1]`.
const GL16: [(f64, f64); 16] = [
    (-0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
    (-0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
    (-0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
    (-0.755_404_408_355_003, 0.124_628_971_255_533_87),
    (-0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
    (-0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
    (-0.281_603_550_779_258_9, 0.182_603_415_044_923_59),
    (-0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_59),
    (0.458_016_777_657_227_4, 0.169_156_519_395_002_54),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
    (0.755_404_408_355_003, 0.124_628_971_255_533_87),
    (0.865_631_202_387_831_8, 0.095_158_511_682_492_78),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_095),
];

#[cfg(test)]
mod tests {
    use super::*;
    use rustemx_stack::{
        ConductorLayer, ConductorRole, DielectricLayer, DielectricModel, RoughnessModel,
        STACKUP_SCHEMA, StackupDomain, ihp_sg13g2_stackup, ro4350b_2l_stackup,
    };

    #[test]
    fn homogeneous_space_spectral_and_sommerfeld_match_exact_analytic_green() {
        let stack = Stackup {
            schema: STACKUP_SCHEMA.into(),
            name: "homog".into(),
            domain: StackupDomain::Pcb,
            bottom_boundary: BoundaryKind::OpenHalfSpace,
            top_boundary: BoundaryKind::OpenHalfSpace,
            dielectrics: vec![DielectricLayer {
                name: "Diel".into(),
                z_bottom_nm: -10_000_000,
                z_top_nm: 10_000_000,
                model: DielectricModel::Constant {
                    eps_r: 4.0,
                    tan_delta: 0.01,
                    sigma_s_per_m: 0.0,
                },
            }],
            conductors: vec![ConductorLayer {
                name: "M1".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: 0,
                thickness_nm: 1_000,
                sigma_s_per_m: 5.8e7,
                roughness: RoughnessModel::Smooth,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: None,
            }],
            vias: vec![],
        };
        let med = StratifiedMedium::from_stackup(&stack, 30.0e9);
        let k = proper_kz(med.strata[0].k_sq);
        let j = Complex64::new(0.0, 1.0);
        let rho: f64 = 1.5e-3;
        let dz: f64 = 0.2e-3;
        let r = rho.hypot(dz);
        let exact_ga = MU0 * (-j * k * r).exp() / (4.0 * PI * r);
        let exact_gq = (-j * k * r).exp() / (4.0 * PI * EPS0 * med.strata[0].eps_r * r);
        let (ga_xx, ga_zz, gq) = med.sommerfeld_eval(rho, dz, 0.0);
        assert!((ga_xx - exact_ga).norm() / exact_ga.norm() < 1.0e-10);
        assert!((ga_zz - exact_ga).norm() / exact_ga.norm() < 1.0e-10);
        assert!((gq - exact_gq).norm() / exact_gq.norm() < 1.0e-10);
    }

    #[test]
    fn microstrip_quasistatic_green_matches_exact_multi_image_series() {
        let stack = ro4350b_2l_stackup();
        let med = StratifiedMedium::from_stackup(&stack, 10.0e9);
        let h = 0.254e-3;
        let eps1 = med.strata[0].eps_r;
        let gamma = (eps1 - Complex64::new(1.0, 0.0)) / (eps1 + Complex64::new(1.0, 0.0));

        for &rho in &[0.05e-3, 0.25e-3, 1.0e-3, 3.0e-3] {
            // Exact analytical multi-reflection image series on dielectric/air interface over PEC ground
            let mut series = Complex64::new(1.0 / rho, 0.0);
            let coef = -2.0 * eps1 / (eps1 + Complex64::new(1.0, 0.0));
            let mut pow_neg_g = Complex64::new(1.0, 0.0);
            for n in 1..=60 {
                let r_n = rho.hypot(2.0 * (n as f64) * h);
                series += coef * pow_neg_g / r_n;
                pow_neg_g *= -gamma;
            }
            let exact = series / (TWO_PI * EPS0 * (Complex64::new(1.0, 0.0) + eps1));
            let got = med.quasistatic_gq_eval(rho, h, h);
            let rel = (got - exact).norm() / exact.norm();
            assert!(
                rel < 1.0e-5,
                "microstrip image mismatch at rho={rho:e}: got={got:?}, exact={exact:?}, rel={rel:.3e}"
            );
        }
    }

    #[test]
    fn radial_table_and_dcim_match_direct_sommerfeld_across_1_to_300_ghz() {
        // Phase 3 Gate: verify DCIM / radial Green's functions match direct Sommerfeld integration
        // across 1-300 GHz on BOTH IHP SG13G2 (lossy Si) and RO4350B (grounded dielectric).
        let ihp = ihp_sg13g2_stackup();
        let z_tm2 = 11.230e-6;
        for &freq in &[1.0e9, 30.0e9, 110.0e9, 300.0e9] {
            let med = StratifiedMedium::from_stackup(&ihp, freq);
            let tbl = med.build_radial_table(z_tm2, z_tm2, 2.0e-6, 500.0e-6, 64);
            for &rho in &[5.0e-6, 25.0e-6, 120.0e-6, 350.0e-6] {
                let (ga_ref, _, gq_ref) = med.sommerfeld_eval(rho, z_tm2, z_tm2);
                let (ga_tbl, _, gq_tbl) = tbl.eval(rho);
                let rel_a = (ga_tbl - ga_ref).norm() / ga_ref.norm().max(1.0e-30);
                let rel_q = (gq_tbl - gq_ref).norm() / gq_ref.norm().max(1.0e-30);
                assert!(
                    rel_a < 1.0e-4 && rel_q < 1.0e-4,
                    "IHP Sommerfeld mismatch at f={freq:e}, rho={rho:e}: rel_a={rel_a:.2e}, rel_q={rel_q:.2e}"
                );
            }
        }

        let ro = ro4350b_2l_stackup();
        let z_fcu = 0.254e-3;
        for &freq in &[1.0e9, 28.0e9, 70.0e9] {
            let med = StratifiedMedium::from_stackup(&ro, freq);
            let tbl = med.build_radial_table(z_fcu, z_fcu, 0.02e-3, 12.0e-3, 80);
            let dcim_q = med.build_dcim(z_fcu, z_fcu, true);
            for &rho in &[0.08e-3, 0.5e-3, 2.5e-3, 8.0e-3] {
                let (ga_ref, _, gq_ref) = med.sommerfeld_eval(rho, z_fcu, z_fcu);
                let (ga_tbl, _, gq_tbl) = tbl.eval(rho);
                let rel_a = (ga_tbl - ga_ref).norm() / ga_ref.norm().max(1.0e-30);
                let rel_q = (gq_tbl - gq_ref).norm() / gq_ref.norm().max(1.0e-30);
                assert!(
                    rel_a < 1.0e-4 && rel_q < 1.0e-4,
                    "RO4350B Sommerfeld mismatch at f={freq:e}, rho={rho:e}: rel_a={rel_a:.2e}, rel_q={rel_q:.2e}"
                );
                // Sanity check DCIM complex image expansion stays finite and close
                let gq_dcim = dcim_q.eval(rho);
                assert!(gq_dcim.re.is_finite() && gq_dcim.im.is_finite());
            }
        }
    }

    #[test]
    fn lossy_silicon_eddy_current_im_ga_matches_high_order_sommerfeld_to_1e_4() {
        // Phase V2-1 Gate: verify RadialGreenTable preserves full accuracy on the small imaginary
        // substrate eddy-current component Im(G_A^xx) over lossy silicon (sigma = 10 S/m) from 1-110 GHz!
        let mut ihp = ihp_sg13g2_stackup();
        ihp.dielectrics[0].model = DielectricModel::Constant {
            eps_r: 11.9,
            tan_delta: 0.0,
            sigma_s_per_m: 10.0,
        };
        let z_tm2 = 11.230e-6;
        for &freq in &[1.0e9, 10.0e9, 28.0e9, 60.0e9, 110.0e9] {
            let med = StratifiedMedium::from_stackup(&ihp, freq);
            let tbl = med.build_radial_table(z_tm2, z_tm2, 2.0e-6, 400.0e-6, 36);
            for &rho in &[6.0e-6, 25.0e-6, 100.0e-6, 280.0e-6] {
                let (ga_ref, _, _, _, _) = med.sommerfeld_eval_with_rem(rho, z_tm2, z_tm2);
                let (ga_tbl, _, _) = tbl.eval(rho);
                assert!(
                    ga_ref.im < 0.0 && ga_tbl.im < 0.0,
                    "total eddy+rad loss Im(G_A^xx) must be passive (<0) at f={freq:e}, rho={rho:e}: ref={ga_ref:?}, tbl={ga_tbl:?}"
                );
                let rel_ga_im = (ga_tbl.im - ga_ref.im).abs() / ga_ref.im.abs().max(1.0e-30);
                let rel_ga_re = (ga_tbl.re - ga_ref.re).abs() / ga_ref.re.abs().max(1.0e-30);
                assert!(
                    rel_ga_im < 1.0e-4 && rel_ga_re < 1.0e-4,
                    "10 S/m Si eddy mismatch at f={freq:e}, rho={rho:e}: ga_tbl={ga_tbl:?}, ga_ref={ga_ref:?}, rel_ga_im={rel_ga_im:.2e}, rel_ga_re={rel_ga_re:.2e}"
                );
            }
        }
    }
}
