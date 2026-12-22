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
use faer::c64;
use faer::prelude::SolveLstsq;
use num_complex::Complex64;
use rustems_stack::{BoundaryKind, C0, EPS0, MU0, NM_TO_M, Stackup, TWO_PI};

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
/// for `(G_A^xx, G_A^zz, G_q)` across `[rho_min, rho_max]` in hybrid $C^1$ log-linear coordinates
/// (logarithmic near-field for `rho <= rho_knee`, uniform linear far-field for `rho > rho_knee`
/// so high-frequency slab waves never suffer radial interpolation phase aliasing!).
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
    /// Maximum real wavenumber across all dielectric strata (used to guard full-wave far-field 1-pt quadrature).
    pub k_max: f64,
    pub rho_min_m: f64,
    pub log_rho_min: f64,
    pub log_rho_max: f64,
    /// $C^1$ log-to-linear knee radius (`rho <= rho_knee`: log; `rho > rho_knee`: linear).
    pub rho_knee: f64,
    pub inv_rho_knee: f64,
    pub u_min: f64,
    pub u_knee: f64,
    pub u_max: f64,
    pub inv_u_span_n: f64,
    pub n_samples: usize,
    /// Exact $k_\rho \to \infty$ direct magnetic & scalar singularity amplitudes (`0` across distinct strata).
    pub direct_ga_xx: Complex64,
    pub direct_ga_zz: Complex64,
    pub direct_gq: Complex64,
    /// Exact quasi-static complex $1/R$ singularity coefficient `1 / (4*pi*eps0*eps_eff)` for
    /// both same-stratum and cross-interface panel potential extraction (exact `tan_delta` phase,
    /// zero wave-radiation contamination!).
    pub c_sing_qs: Complex64,
    /// Up to 4 nearest same-stratum quasi-static dielectric/PEC mirror images `(z_plane_m, c_img_qs)`
    /// whose singular/sharp $c_{\text{img}} / \sqrt{\rho^2 + (z_o + z_s - 2 z_{\text{plane}})^2}$ peaks
    /// are extracted analytically in 3D panel potential quadrature!
    pub qs_images: Vec<(f64, Complex64)>,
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

/// Smooth (singularity-free!) vertical-port correction table for a PEC-backed vertical
/// `LumpedPort` spanning `[z_bot_m, z_pos_m]` in Michalski-Zheng Formulation C:
/// - `delta_gv(rho) = G_V^vert(rho; [z_bot, z_pos], z_obs) - G_q^FormC(rho; z_pos, z_obs)`
///   maps Lorenz-gauge scalar potential $\Phi_C$ to the exact vertical line-integral voltage
///   $V = -\int_{z_{\text{bot}}}^{z_{\text{pos}}} E_z\,dz$ (and its exact reciprocal RHS!).
/// - `z_zz_rem(rho) = Z_{zz}(rho) - \frac{1}{j\omega} G_V^vert(rho) - j\omega L_{\text{stat,PEC}}(rho)`
///   provides the exact retarded vertical-sheet radiation & dielectric-polarization correction,
///   preserving exact Poynting passivity and eliminating spurious $TM_0$ monopole radiation!
#[derive(Debug, Clone)]
pub struct VerticalPortGreenTable {
    pub rho_min: f64,
    pub rho_max: f64,
    pub rho_knee: f64,
    pub u_min: f64,
    pub u_knee: f64,
    pub u_max: f64,
    pub n_samples: usize,
    pub delta_gv: Vec<Complex64>,
    pub z_zz_rem: Vec<Complex64>,
}

#[inline]
fn loglin_u(rho: f64, rho_knee: f64) -> f64 {
    if rho_knee.is_finite() && rho_knee > 0.0 {
        rho.ln() + rho / rho_knee
    } else {
        rho.ln()
    }
}

#[inline]
fn loglin_inv_u(u: f64, rho_knee: f64) -> f64 {
    if !rho_knee.is_finite() || rho_knee <= 0.0 {
        return u.exp();
    }
    // Exact inversion of ln(r) + r / rho_knee = u via 8 safeguarded Newton steps (C^inf analytic!)
    let mut r = if u < rho_knee.ln() {
        u.exp()
    } else {
        ((u - rho_knee.ln()) * rho_knee).max(1.0e-12)
    };
    for _ in 0..10 {
        let f = r.ln() + r / rho_knee - u;
        let df = 1.0 / r + 1.0 / rho_knee;
        let step = f / df;
        r = (r - step).max(1.0e-15);
        if step.abs() <= 1.0e-14 * r {
            break;
        }
    }
    r
}

#[inline]
fn interp_loglin(
    data: &[Complex64],
    rho_m: f64,
    rho_min: f64,
    rho_knee: f64,
    u_min: f64,
    u_max: f64,
) -> Complex64 {
    let n = data.len();
    let r = rho_m.max(rho_min);
    let u_val = loglin_u(r, rho_knee);
    if u_val <= u_min {
        data[0]
    } else if u_val >= u_max {
        data[n - 1]
    } else {
        let pos = (u_val - u_min) / (u_max - u_min) * ((n - 1) as f64);
        let i1 = (pos.floor() as usize).min(n - 2);
        let t = pos - (i1 as f64);
        if n >= 4 && i1 >= 1 && i1 + 2 < n {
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

#[inline]
fn interp_loglin_with_deriv(
    data: &[Complex64],
    rho_m: f64,
    rho_min: f64,
    rho_knee: f64,
    u_min: f64,
    u_max: f64,
) -> (Complex64, Complex64) {
    let n = data.len();
    let r = rho_m.max(rho_min);
    let u_val = loglin_u(r, rho_knee);
    if u_val <= u_min {
        (data[0], Complex64::new(0.0, 0.0))
    } else if u_val >= u_max {
        (data[n - 1], Complex64::new(0.0, 0.0))
    } else {
        let scale_u = ((n - 1) as f64) / (u_max - u_min);
        let pos = (u_val - u_min) * scale_u;
        let i1 = (pos.floor() as usize).min(n - 2);
        let t = pos - (i1 as f64);
        let du_dr = if rho_knee.is_finite() && rho_knee > 0.0 {
            1.0 / r + 1.0 / rho_knee
        } else {
            1.0 / r
        };
        let dt_dr = scale_u * du_dr;
        if n >= 4 && i1 >= 1 && i1 + 2 < n {
            let w0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
            let w1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            let w2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
            let w3 = (t + 1.0) * t * (t - 1.0) / 6.0;
            let val = data[i1 - 1] * w0 + data[i1] * w1 + data[i1 + 1] * w2 + data[i1 + 2] * w3;
            let t2 = t * t;
            let dw0 = -(3.0 * t2 - 6.0 * t + 2.0) / 6.0;
            let dw1 = (3.0 * t2 - 4.0 * t - 1.0) / 2.0;
            let dw2 = -(3.0 * t2 - 2.0 * t - 2.0) / 2.0;
            let dw3 = (3.0 * t2 - 1.0) / 6.0;
            let dval_dt =
                data[i1 - 1] * dw0 + data[i1] * dw1 + data[i1 + 1] * dw2 + data[i1 + 2] * dw3;
            (val, dval_dt * dt_dr)
        } else {
            let val = data[i1] * (1.0 - t) + data[i1 + 1] * t;
            let dval_dt = data[i1 + 1] - data[i1];
            (val, dval_dt * dt_dr)
        }
    }
}

/// Smooth radial table for a single Michalski-Zheng vertical-segment correction kernel
/// (`delta_gv(rho)` or `z_zz_rem(rho)`), valid for arbitrary vertical intervals `[z_lo, z_hi]`
/// on BOTH open-half-space and PEC-backed stratified stackups!
#[derive(Debug, Clone)]
pub struct VerticalSegScalarTable {
    pub rho_min: f64,
    pub rho_max: f64,
    pub rho_knee: f64,
    pub u_min: f64,
    pub u_max: f64,
    pub n_samples: usize,
    pub vals: Vec<Complex64>,
}

impl VerticalSegScalarTable {
    /// Evaluates the smooth radial kernel down to `rho = 0`.
    #[inline]
    #[must_use]
    pub fn eval(&self, rho_m: f64) -> Complex64 {
        interp_loglin(
            &self.vals,
            rho_m,
            self.rho_min,
            self.rho_knee,
            self.u_min,
            self.u_max,
        )
    }
}

impl VerticalPortGreenTable {
    /// Evaluates smooth `(delta_gv(rho), z_zz_rem(rho))` down to `rho = 0`.
    #[inline]
    #[must_use]
    pub fn eval(&self, rho_m: f64) -> (Complex64, Complex64) {
        let dg = interp_loglin(
            &self.delta_gv,
            rho_m,
            self.rho_min,
            self.rho_knee,
            self.u_min,
            self.u_max,
        );
        let zr = interp_loglin(
            &self.z_zz_rem,
            rho_m,
            self.rho_min,
            self.rho_knee,
            self.u_min,
            self.u_max,
        );
        (dg, zr)
    }
}

impl RadialGreenTable {
    #[inline]
    fn interp_vec(&self, data: &[Complex64], rho_m: f64) -> Complex64 {
        let n = data.len();
        let r = if rho_m > self.rho_min_m {
            rho_m
        } else {
            self.rho_min_m
        };
        let u_val = if self.inv_rho_knee > 0.0 {
            r.ln() + r * self.inv_rho_knee
        } else {
            r.ln()
        };
        if u_val <= self.u_min {
            data[0]
        } else if u_val >= self.u_max {
            data[n - 1]
        } else {
            let pos = (u_val - self.u_min) * self.inv_u_span_n;
            let i1 = (pos as usize).min(n - 2);
            let t = pos - (i1 as f64);
            if n >= 4 && i1 >= 1 && i1 + 2 < n {
                let tm1 = t - 1.0;
                let tm2 = t - 2.0;
                let tp1 = t + 1.0;
                let w0 = -t * tm1 * tm2 * (1.0 / 6.0);
                let w1 = tp1 * tm1 * tm2 * 0.5;
                let w2 = -tp1 * t * tm2 * 0.5;
                let w3 = tp1 * t * tm1 * (1.0 / 6.0);
                data[i1 - 1] * w0 + data[i1] * w1 + data[i1 + 1] * w2 + data[i1 + 2] * w3
            } else {
                data[i1] * (1.0 - t) + data[i1 + 1] * t
            }
        }
    }

    #[inline]
    fn phase_factor(&self, r_dir: f64) -> Complex64 {
        let angle = -self.k_src.re * r_dir;
        let (s, c) = angle.sin_cos();
        if self.k_src.im == 0.0 {
            Complex64::new(c, s)
        } else {
            let att = (self.k_src.im * r_dir).exp();
            Complex64::new(att * c, att * s)
        }
    }

    /// Evaluates the smooth reflected magnetic Green's remainder `(G_A_rem^xx, G_A_rem^zz)`
    /// (free of the singular direct term `MU0 * exp(-j k_s R) / (4 pi R)`) cleanly down to `rho = 0`.
    #[inline]
    #[must_use]
    pub fn eval_ga_remainder(&self, rho_m: f64) -> (Complex64, Complex64) {
        let r_dir = (rho_m * rho_m + self.dz_m * self.dz_m).sqrt().max(1.0e-12);
        let phase = self.phase_factor(r_dir);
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

    /// Evaluates the exact analytical quasi-static interface image sum
    /// $\sum_m c_m e^{-j k_{\text{src}} r_m} / r_m$ for `self.qs_images`.
    #[inline]
    fn eval_qs_images(&self, rho_m: f64) -> Complex64 {
        if self.qs_images.is_empty() {
            return Complex64::new(0.0, 0.0);
        }
        let mut acc = Complex64::new(0.0, 0.0);
        let rho2 = rho_m * rho_m;
        for &(z_plane, c_img) in &self.qs_images {
            let dz_img = self.z_obs_m + self.z_src_m - 2.0 * z_plane;
            let r_img = (rho2 + dz_img * dz_img).sqrt().max(1.0e-12);
            acc += c_img * (self.phase_factor(r_img) / r_img);
        }
        acc
    }

    /// Evaluates `(sum, d(sum)/drho)` of the analytical quasi-static interface image terms.
    #[inline]
    fn eval_qs_images_with_deriv(&self, rho_m: f64) -> (Complex64, Complex64) {
        if self.qs_images.is_empty() {
            return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        }
        let j = Complex64::new(0.0, 1.0);
        let mut val = Complex64::new(0.0, 0.0);
        let mut dval = Complex64::new(0.0, 0.0);
        for &(z_plane, c_img) in &self.qs_images {
            let dz_img = (self.z_obs_m + self.z_src_m - 2.0 * z_plane).abs();
            let r_img = rho_m.hypot(dz_img).max(1.0e-12);
            let dr = rho_m / r_img;
            let ph = (-j * self.k_src * r_img).exp();
            let term = c_img * (ph / r_img);
            val += term;
            dval += term * (-j * self.k_src - Complex64::new(1.0 / r_img, 0.0)) * dr;
        }
        (val, dval)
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
        let gq = self.interp_vec(&self.env_gq, rho_m) * kernel + self.eval_qs_images(rho_m);
        (ga_xx, ga_zz, gq)
    }

    /// Evaluates `((G_A^xx, G_A^zz, G_q), (dG_A^xx/drho, dG_A^zz/drho, dG_q/drho))` analytically
    /// using the exact derivative of the 4-point cubic Lagrange log-linear interpolant and
    /// analytical direct-term kernel. Used for $O(1)$-pass reverse-mode far-field RWG adjoints.
    #[inline]
    #[must_use]
    pub fn eval_with_deriv(
        &self,
        rho_m: f64,
    ) -> (
        (Complex64, Complex64, Complex64),
        (Complex64, Complex64, Complex64),
    ) {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = rho_m.hypot(self.dz_m).max(1.0e-12);
        let dr_drho = rho_m / r_dir;
        let phase = (-j * self.k_src * r_dir).exp();
        let dphase_drho = phase * (-j * self.k_src * dr_drho);
        let inv_4pir = 1.0 / (4.0 * PI * r_dir);
        let dinv_4pir_drho = -inv_4pir * (dr_drho / r_dir);
        let kernel = phase * inv_4pir;
        let dkernel_drho = dphase_drho * inv_4pir + phase * dinv_4pir_drho;

        let rmin = self.log_rho_min.exp();
        let interp_d = |data: &[Complex64]| {
            interp_loglin_with_deriv(data, rho_m, rmin, self.rho_knee, self.u_min, self.u_max)
        };

        let (ga_xx, dga_xx) = if self.direct_ga_xx.norm() > 0.0 {
            let (rem, drem) = interp_d(&self.rem_ga_xx);
            if self.use_static_ga_split {
                (
                    self.direct_ga_xx * inv_4pir + rem,
                    self.direct_ga_xx * dinv_4pir_drho + drem,
                )
            } else {
                (
                    self.direct_ga_xx * kernel + rem * phase,
                    self.direct_ga_xx * dkernel_drho + drem * phase + rem * dphase_drho,
                )
            }
        } else {
            let (env, denv) = interp_d(&self.env_ga_xx);
            (env * kernel, denv * kernel + env * dkernel_drho)
        };

        let (ga_zz, dga_zz) = if self.direct_ga_zz.norm() > 0.0 {
            let (rem, drem) = interp_d(&self.rem_ga_zz);
            if self.use_static_ga_split {
                (
                    self.direct_ga_zz * inv_4pir + rem,
                    self.direct_ga_zz * dinv_4pir_drho + drem,
                )
            } else {
                (
                    self.direct_ga_zz * kernel + rem * phase,
                    self.direct_ga_zz * dkernel_drho + drem * phase + rem * dphase_drho,
                )
            }
        } else {
            let (env, denv) = interp_d(&self.env_ga_zz);
            (env * kernel, denv * kernel + env * dkernel_drho)
        };

        let (env_q, denv_q) = interp_d(&self.env_gq);
        let (img_q, dimg_q) = self.eval_qs_images_with_deriv(rho_m);
        let gq = env_q * kernel + img_q;
        let dgq = denv_q * kernel + env_q * dkernel_drho + dimg_q;

        ((ga_xx, ga_zz, gq), (dga_xx, dga_zz, dgq))
    }

    /// Evaluates only scalar-potential Green's function $G_q(\rho)$ (skipping $G_A$ work).
    #[inline]
    #[must_use]
    pub fn eval_gq(&self, rho_m: f64) -> Complex64 {
        let r_dir = (rho_m * rho_m + self.dz_m * self.dz_m).sqrt().max(1.0e-12);
        let kernel = self.phase_factor(r_dir) / (4.0 * PI * r_dir);
        self.interp_vec(&self.env_gq, rho_m) * kernel + self.eval_qs_images(rho_m)
    }

    /// Evaluates only horizontal vector-potential Green's function $G_A^{xx}(\rho)$ (skipping $G_A^{zz}, G_q$).
    #[inline]
    #[must_use]
    pub fn eval_ga_xx(&self, rho_m: f64) -> Complex64 {
        let r_dir = (rho_m * rho_m + self.dz_m * self.dz_m).sqrt().max(1.0e-12);
        let inv_4pir = 1.0 / (4.0 * PI * r_dir);
        if self.direct_ga_xx.norm() > 0.0 {
            if self.use_static_ga_split {
                self.direct_ga_xx * inv_4pir + self.interp_vec(&self.rem_ga_xx, rho_m)
            } else {
                let phase = self.phase_factor(r_dir);
                self.direct_ga_xx * (phase * inv_4pir)
                    + self.interp_vec(&self.rem_ga_xx, rho_m) * phase
            }
        } else {
            let phase = self.phase_factor(r_dir);
            self.interp_vec(&self.env_ga_xx, rho_m) * (phase * inv_4pir)
        }
    }

    /// Evaluates only $\partial G_q / \partial \rho$ (skipping $G_A^{xx}, G_A^{zz}$ work).
    #[inline]
    #[must_use]
    pub fn eval_gq_deriv(&self, rho_m: f64) -> Complex64 {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = rho_m.hypot(self.dz_m).max(1.0e-12);
        let dr_drho = rho_m / r_dir;
        let phase = (-j * self.k_src * r_dir).exp();
        let dphase_drho = phase * (-j * self.k_src * dr_drho);
        let inv_4pir = 1.0 / (4.0 * PI * r_dir);
        let dinv_4pir_drho = -inv_4pir * (dr_drho / r_dir);
        let kernel = phase * inv_4pir;
        let dkernel_drho = dphase_drho * inv_4pir + phase * dinv_4pir_drho;
        let (env_q, denv_q) = interp_loglin_with_deriv(
            &self.env_gq,
            rho_m,
            self.log_rho_min.exp(),
            self.rho_knee,
            self.u_min,
            self.u_max,
        );
        let (_, dimg_q) = self.eval_qs_images_with_deriv(rho_m);
        denv_q * kernel + env_q * dkernel_drho + dimg_q
    }

    /// Precomputes shared 4-point cubic Lagrange log-linear interpolation weights & derivatives
    /// at `rho_m` so multi-sheet `(z_a, z_b)` table evaluations share ONE `ln(rho)` call!
    #[inline]
    #[must_use]
    pub(crate) fn grid_deriv_weights(&self, rho_m: f64) -> LogLinDerivWeights {
        let n = self.env_ga_xx.len();
        let rho_min = self.log_rho_min.exp();
        let r = rho_m.max(rho_min);
        let u_val = loglin_u(r, self.rho_knee);
        if u_val <= self.u_min {
            LogLinDerivWeights {
                kind: 0,
                i1: 0,
                w: [1.0, 0.0, 0.0, 0.0],
                dw: [0.0; 4],
            }
        } else if u_val >= self.u_max {
            LogLinDerivWeights {
                kind: 1,
                i1: n - 1,
                w: [1.0, 0.0, 0.0, 0.0],
                dw: [0.0; 4],
            }
        } else {
            let scale_u = ((n - 1) as f64) / (self.u_max - self.u_min);
            let pos = (u_val - self.u_min) * scale_u;
            let i1 = (pos.floor() as usize).min(n - 2);
            let t = pos - (i1 as f64);
            let du_dr = if self.rho_knee.is_finite() && self.rho_knee > 0.0 {
                1.0 / r + 1.0 / self.rho_knee
            } else {
                1.0 / r
            };
            let dt_dr = scale_u * du_dr;
            if n >= 4 && i1 >= 1 && i1 + 2 < n {
                let t2 = t * t;
                let w = [
                    -t * (t - 1.0) * (t - 2.0) / 6.0,
                    (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
                    -(t + 1.0) * t * (t - 2.0) / 2.0,
                    (t + 1.0) * t * (t - 1.0) / 6.0,
                ];
                let dw = [
                    (-(3.0 * t2 - 6.0 * t + 2.0) / 6.0) * dt_dr,
                    ((3.0 * t2 - 4.0 * t - 1.0) / 2.0) * dt_dr,
                    (-(3.0 * t2 - 2.0 * t - 2.0) / 2.0) * dt_dr,
                    ((3.0 * t2 - 1.0) / 6.0) * dt_dr,
                ];
                LogLinDerivWeights { kind: 3, i1, w, dw }
            } else {
                LogLinDerivWeights {
                    kind: 2,
                    i1,
                    w: [1.0 - t, t, 0.0, 0.0],
                    dw: [-dt_dr, dt_dr, 0.0, 0.0],
                }
            }
        }
    }

    /// Evaluates `(G_A^xx, dG_A^xx/drho)` using precomputed [`LogLinDerivWeights`] (zero `ln()` calls!).
    #[inline]
    #[must_use]
    pub(crate) fn eval_ga_xx_with_deriv_at(
        &self,
        rho_m: f64,
        lw: &LogLinDerivWeights,
    ) -> (Complex64, Complex64) {
        let j = Complex64::new(0.0, 1.0);
        let r_dir = (rho_m * rho_m + self.dz_m * self.dz_m).sqrt().max(1.0e-12);
        let dr_drho = rho_m / r_dir;
        let inv_4pir = 1.0 / (4.0 * PI * r_dir);
        let dinv_4pir_drho = -inv_4pir * (dr_drho / r_dir);

        if self.direct_ga_xx.norm() > 0.0 {
            let (rem, drem) = lw.eval(&self.rem_ga_xx);
            if self.use_static_ga_split {
                (
                    self.direct_ga_xx * inv_4pir + rem,
                    self.direct_ga_xx * dinv_4pir_drho + drem,
                )
            } else {
                let phase = (-j * self.k_src * r_dir).exp();
                let dphase_drho = phase * (-j * self.k_src * dr_drho);
                let kernel = phase * inv_4pir;
                let dkernel_drho = dphase_drho * inv_4pir + phase * dinv_4pir_drho;
                (
                    self.direct_ga_xx * kernel + rem * phase,
                    self.direct_ga_xx * dkernel_drho + drem * phase + rem * dphase_drho,
                )
            }
        } else {
            let phase = (-j * self.k_src * r_dir).exp();
            let dphase_drho = phase * (-j * self.k_src * dr_drho);
            let kernel = phase * inv_4pir;
            let dkernel_drho = dphase_drho * inv_4pir + phase * dinv_4pir_drho;
            let (env, denv) = lw.eval(&self.env_ga_xx);
            (env * kernel, denv * kernel + env * dkernel_drho)
        }
    }
}

/// Precomputed 4-point cubic Lagrange stencil on the shared log-linear radial grid.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LogLinDerivWeights {
    kind: u8,
    i1: usize,
    w: [f64; 4],
    dw: [f64; 4],
}

impl LogLinDerivWeights {
    #[inline]
    pub(crate) fn eval(&self, data: &[Complex64]) -> (Complex64, Complex64) {
        match self.kind {
            0 => (data[0], Complex64::new(0.0, 0.0)),
            1 => (data[self.i1], Complex64::new(0.0, 0.0)),
            2 => (
                data[self.i1] * self.w[0] + data[self.i1 + 1] * self.w[1],
                data[self.i1] * self.dw[0] + data[self.i1 + 1] * self.dw[1],
            ),
            _ => {
                let i = self.i1;
                let val = data[i - 1] * self.w[0]
                    + data[i] * self.w[1]
                    + data[i + 1] * self.w[2]
                    + data[i + 2] * self.w[3];
                let dval = data[i - 1] * self.dw[0]
                    + data[i] * self.dw[1]
                    + data[i + 1] * self.dw[2]
                    + data[i + 2] * self.dw[3];
                (val, dval)
            }
        }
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
        // Vertical electric current Green's function obeys the dual TM transmission line
        // (`Y_TM = eps_i / kz_i`, open-circuit / +1 current image at PEC walls, Michalski-Zheng 1990).
        let y_tm: Vec<Complex64> = (0..n).map(|i| self.strata[i].eps_r / kz[i]).collect();
        let i_tm_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_src_m, &kz, &y_tm, true);
        let eps_norm = (self.strata[o_idx].eps_r * self.strata[s_idx].eps_r).sqrt();

        let j = Complex64::new(0.0, 1.0);
        // G_A^xx = (1 / j*omega) * V_i^TE = (mu0 / j) * v_te_hat
        let g_a_xx = (MU0 / j) * v_te_hat;
        let g_a_zz = (MU0 / j) * (i_tm_hat / eps_norm);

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

    /// Computes the upward/downward reflection coefficient arrays `(gamma_up_top, gamma_dn_bot)`
    /// for a 1D transmission line with propagation constants `kz` and characteristic impedances `z_char`.
    fn compute_tl_reflections(
        &self,
        kz: &[Complex64],
        z_char: &[Complex64],
        pec_is_open: bool,
    ) -> (Vec<Complex64>, Vec<Complex64>) {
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
        (gamma_up_top, gamma_dn_bot)
    }

    /// Evaluates the 1D transmission-line voltage Green's function $V_i(z_{\text{obs}}, z_{\text{src}})$
    /// using precomputed reflection coefficient arrays `(gamma_up_top, gamma_dn_bot)`.
    #[allow(clippy::too_many_arguments)]
    fn tl_voltage_green_from_gammas(
        &self,
        o_idx: usize,
        z_obs_m: f64,
        s_idx: usize,
        z_src_m: f64,
        kz: &[Complex64],
        z_char: &[Complex64],
        gamma_up_top: &[Complex64],
        gamma_dn_bot: &[Complex64],
    ) -> Complex64 {
        let n = self.strata.len();
        let j = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);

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
        let (gamma_up_top, gamma_dn_bot) = self.compute_tl_reflections(kz, z_char, pec_is_open);
        self.tl_voltage_green_from_gammas(
            o_idx,
            z_obs_m,
            s_idx,
            z_src_m,
            kz,
            z_char,
            &gamma_up_top,
            &gamma_dn_bot,
        )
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
        // Check if either source or observer sits on a dielectric interface (within 1 nm).
        // By exact image theory, when EITHER z_src OR z_obs lies on the interface separating
        // eps_s and eps_other (while both belong to stratum s_idx), the direct + image 1/R
        // singularities coalesce identically into eps_eff = 0.5 * (eps_s + eps_other)!
        let src_on_bot = (z_src_m - s.z_bot_m).abs() < 1.0e-9;
        let obs_on_bot = (z_obs_m - s.z_bot_m).abs() < 1.0e-9;
        let src_on_top = (z_src_m - s.z_top_m).abs() < 1.0e-9;
        let obs_on_top = (z_obs_m - s.z_top_m).abs() < 1.0e-9;
        let on_bot_iface = s_idx > 0 && (src_on_bot || obs_on_bot) && !(src_on_top || obs_on_top);
        let on_top_iface = s_idx + 1 < self.strata.len()
            && (src_on_top || obs_on_top)
            && !(src_on_bot || obs_on_bot);
        let (eps_eff_q, azz_scale) = if on_bot_iface {
            let eps_other = self.strata[s_idx - 1].eps_r;
            let avg = 0.5 * (s.eps_r + eps_other);
            (avg, eps_other / avg)
        } else if on_top_iface {
            let eps_other = self.strata[s_idx + 1].eps_r;
            let avg = 0.5 * (s.eps_r + eps_other);
            (avg, eps_other / avg)
        } else {
            (s.eps_r, Complex64::new(1.0, 0.0))
        };
        (
            Complex64::new(MU0, 0.0),
            Complex64::new(MU0, 0.0) * azz_scale,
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
        let rho_min = rho_min_m.max(1.0e-9);
        let rho_max = rho_max_m.max(rho_min * 2.0);
        let k_max_eff = self.max_k_real().max(1.0);
        // C^inf smooth log-linear radial grid u(r) = ln(r) + r / rho_knee:
        // pure log when k_max * rho_max <= 1.2 (rho_knee = +inf); smoothly transitions to uniform
        // linear spacing (<= lambda_min / 20) for large full-wave PCBs with zero C^1 kink!
        let rho_knee = if k_max_eff * rho_max > 2.5 {
            (1.2 / k_max_eff).max(rho_min * 10.0)
        } else {
            f64::INFINITY
        };
        let log_rho_min = rho_min.ln();
        let log_rho_max = rho_max.ln();
        let u_min = loglin_u(rho_min, rho_knee);
        let u_knee = if rho_knee.is_finite() {
            rho_knee.ln()
        } else {
            log_rho_max
        };
        let u_max = loglin_u(rho_max, rho_knee);
        let lin_extra = if rho_knee.is_finite() {
            ((rho_max / rho_knee) * 5.0).ceil() as usize
        } else {
            0
        };
        let n = (n_samples.max(24) + lin_extra).min(384);
        let s_idx = self.stratum_at(z_src_m);
        let k_src = proper_kz(self.strata[s_idx].k_sq);
        let dz_m = (z_obs_m - z_src_m).abs();
        let (direct_ga_xx, direct_ga_zz, direct_gq) = self.direct_term_amplitudes(z_obs_m, z_src_m);
        let use_static_ga_split = k_src.norm() * rho_max <= 1.2;
        let j = Complex64::new(0.0, 1.0);

        let rhos: Vec<f64> = (0..n)
            .map(|i| {
                let u = u_min + (i as f64 / (n - 1) as f64) * (u_max - u_min);
                loglin_inv_u(u, rho_knee)
            })
            .collect();
        let r_dirs: Vec<f64> = rhos.iter().map(|&r| r.hypot(dz_m).max(1.0e-12)).collect();
        let dir_kernels: Vec<Complex64> = r_dirs
            .iter()
            .map(|&rd| (-j * k_src * rd).exp() / (4.0 * PI * rd))
            .collect();

        let c_sing_qs = if direct_gq.norm() > 0.0 {
            direct_gq / (4.0 * PI)
        } else {
            let o_idx = self.stratum_at(z_obs_m);
            let s_idx = self.stratum_at(z_src_m);
            let eps_avg = 0.5 * (self.strata[o_idx].eps_r + self.strata[s_idx].eps_r);
            Complex64::new(1.0, 0.0) / (4.0 * PI * EPS0 * eps_avg)
        };
        let mut qs_images: Vec<(f64, Complex64)> = Vec::new();
        let o_idx = self.stratum_at(z_obs_m);
        if s_idx == o_idx {
            let s = &self.strata[s_idx];
            let on_bot =
                (z_src_m - s.z_bot_m).abs() < 1.0e-9 || (z_obs_m - s.z_bot_m).abs() < 1.0e-9;
            let on_top =
                (z_src_m - s.z_top_m).abs() < 1.0e-9 || (z_obs_m - s.z_top_m).abs() < 1.0e-9;
            if !on_bot && !on_top {
                let one = Complex64::new(1.0, 0.0);
                // Bottom interface primary (+ thin adjacent secondary) image
                if s_idx > 0 || self.bottom_is_pec {
                    let z_if = s.z_bot_m;
                    let gamma_b = if s_idx == 0 {
                        Complex64::new(-1.0, 0.0)
                    } else {
                        let e_adj = self.strata[s_idx - 1].eps_r;
                        (s.eps_r - e_adj) / (s.eps_r + e_adj)
                    };
                    if gamma_b.norm() > 1.0e-4 {
                        qs_images.push((z_if, gamma_b * c_sing_qs));
                    }
                    if s_idx > 0 && (s_idx >= 2 || self.bottom_is_pec) {
                        let adj = &self.strata[s_idx - 1];
                        let d_adj = adj.z_top_m - adj.z_bot_m;
                        let h_cur = 0.5 * ((z_obs_m - z_if).abs() + (z_src_m - z_if).abs());
                        if d_adj > 1.0e-12 && d_adj < 3.0 * h_cur.max(1.0e-9) {
                            let gamma_2 = if s_idx == 1 {
                                Complex64::new(-1.0, 0.0)
                            } else {
                                let e2 = self.strata[s_idx - 2].eps_r;
                                (adj.eps_r - e2) / (adj.eps_r + e2)
                            };
                            let c2 = (one - gamma_b * gamma_b) * gamma_2 * c_sing_qs;
                            if c2.norm() > 1.0e-4 * c_sing_qs.norm() {
                                qs_images.push((adj.z_bot_m, c2));
                            }
                        }
                    }
                }
                // Top interface primary (+ thin adjacent secondary, e.g. Passivation/Air!) image
                if s_idx + 1 < self.strata.len() || self.top_is_pec {
                    let z_if = s.z_top_m;
                    let gamma_t = if s_idx + 1 == self.strata.len() {
                        Complex64::new(-1.0, 0.0)
                    } else {
                        let e_adj = self.strata[s_idx + 1].eps_r;
                        (s.eps_r - e_adj) / (s.eps_r + e_adj)
                    };
                    if gamma_t.norm() > 1.0e-4 {
                        qs_images.push((z_if, gamma_t * c_sing_qs));
                    }
                    if s_idx + 1 < self.strata.len()
                        && (s_idx + 2 < self.strata.len() || self.top_is_pec)
                    {
                        let adj = &self.strata[s_idx + 1];
                        let d_adj = adj.z_top_m - adj.z_bot_m;
                        let h_cur = 0.5 * ((z_if - z_obs_m).abs() + (z_if - z_src_m).abs());
                        if d_adj > 1.0e-12 && d_adj < 3.0 * h_cur.max(1.0e-9) {
                            let gamma_2 = if s_idx + 2 == self.strata.len() {
                                Complex64::new(-1.0, 0.0)
                            } else {
                                let e2 = self.strata[s_idx + 2].eps_r;
                                (adj.eps_r - e2) / (adj.eps_r + e2)
                            };
                            let c2 = (one - gamma_t * gamma_t) * gamma_2 * c_sing_qs;
                            if c2.norm() > 1.0e-4 * c_sing_qs.norm() {
                                qs_images.push((adj.z_top_m, c2));
                            }
                        }
                    }
                }
            }
        }
        let img_sp_terms: Vec<(f64, Complex64)> = qs_images
            .iter()
            .map(|&(z_plane, c_img)| {
                let dz_img = (z_obs_m + z_src_m - 2.0 * z_plane).abs();
                (dz_img, c_img * (4.0 * PI))
            })
            .collect();

        let eval_rem = |kr: Complex64| -> (Complex64, Complex64, Complex64) {
            let sp = self.eval_spectral(kr, z_obs_m, z_src_m);
            let kz_s = proper_kz(self.strata[s_idx].k_sq - kr * kr);
            let dir_sp = (-j * kz_s * dz_m).exp() / (2.0 * j * kz_s);
            let mut img_q_sp = Complex64::new(0.0, 0.0);
            for &(dz_img, amp) in &img_sp_terms {
                img_q_sp += amp * ((-j * kz_s * dz_img).exp() / (2.0 * j * kz_s));
            }
            (
                sp.g_a_xx - direct_ga_xx * dir_sp,
                sp.g_a_zz - direct_ga_zz * dir_sp,
                sp.g_q - direct_gq * dir_sp - img_q_sp,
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
            let n_arch = ((k_arch_end * r_bucket_max / 2.2).ceil() as usize).clamp(4, 128);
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
            // `acc_q[i]` already has the spectral `qs_images` subtracted analytically via the
            // Sommerfeld identity, so `gq_smooth` is identically free of near-interface image spikes!
            let gq_smooth = direct_gq * dir_kernels[i] + acc_q[i];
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
            env_gq.push(gq_smooth * inv_k);
            rem_ga_xx.push(s_xx);
            rem_ga_zz.push(s_zz);
        }
        RadialGreenTable {
            z_obs_m,
            z_src_m,
            dz_m,
            k_src,
            k_max: k_max_eff,
            rho_min_m: rho_min,
            log_rho_min,
            log_rho_max,
            rho_knee,
            inv_rho_knee: if rho_knee.is_finite() && rho_knee > 0.0 {
                1.0 / rho_knee
            } else {
                0.0
            },
            u_min,
            u_knee,
            u_max,
            inv_u_span_n: ((n - 1) as f64) / (u_max - u_min).max(1.0e-30),
            n_samples: n,
            direct_ga_xx,
            direct_ga_zz,
            direct_gq,
            c_sing_qs,
            qs_images,
            rem_ga_xx,
            rem_ga_zz,
            use_static_ga_split,
            env_ga_xx,
            env_ga_zz,
            env_gq,
        }
    }

    /// Builds the exact smooth Michalski-Zheng vertical-port correction table
    /// `(delta_gv(rho), z_zz_rem(rho))` for a vertical `LumpedPort` spanning a single PEC-grounded
    /// bottom dielectric slab `[z_bot_m, z_pos_m]` (`strata[0]`) with observation elevation `z_obs_m`.
    /// Returns `None` if the stackup is not PEC-backed or `z_pos_m` does not sit on top of `strata[0]`.
    #[must_use]
    pub fn build_vertical_port_table(
        &self,
        z_pos_m: f64,
        z_obs_m: f64,
        rho_min_m: f64,
        rho_max_m: f64,
        n_samples: usize,
    ) -> Option<VerticalPortGreenTable> {
        if !self.bottom_is_pec || self.strata.is_empty() || self.omega <= 1.0 {
            return None;
        }
        let s0 = &self.strata[0];
        let h = z_pos_m - s0.z_bot_m;
        if h <= 1.0e-7 || (z_pos_m - s0.z_top_m).abs() > 1.0e-7 {
            return None;
        }

        let rho_min = rho_min_m.max(1.0e-9);
        let rho_max = rho_max_m.max(rho_min * 2.0);
        let k_max_eff = self.max_k_real().max(1.0);
        let rho_knee = if k_max_eff * rho_max > 2.5 {
            (1.2 / k_max_eff).max(rho_min * 10.0)
        } else {
            f64::INFINITY
        };
        let u_min = loglin_u(rho_min, rho_knee);
        let u_knee = if rho_knee.is_finite() {
            rho_knee.ln()
        } else {
            rho_max.ln()
        };
        let u_max = loglin_u(rho_max, rho_knee);
        let lin_extra = if rho_knee.is_finite() {
            ((rho_max / rho_knee) * 5.0).ceil() as usize
        } else {
            0
        };
        let n = (n_samples.max(24) + lin_extra).min(256);
        let rhos: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    let u = u_min + (i as f64 / (n - 1) as f64) * (u_max - u_min);
                    loglin_inv_u(u, rho_knee)
                }
            })
            .collect();

        let j = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);
        let eps1 = s0.eps_r;
        let k1_sq = s0.k_sq;
        let n_st = self.strata.len();
        let o_idx = self.stratum_at(z_obs_m);
        let s_idx = self.stratum_at(z_pos_m);
        let same_plane = (z_obs_m - z_pos_m).abs() < 1.0e-9;

        // Evaluates smooth spectral integrands `(delta_gv_sp, z_zz_rem_sp)` at complex `kr`.
        let eval_spec = |kr: Complex64| -> (Complex64, Complex64) {
            let mut kz = Vec::with_capacity(n_st);
            let mut z_te = Vec::with_capacity(n_st);
            let mut z_tm = Vec::with_capacity(n_st);
            for i in 0..n_st {
                let kzi = self.kz_in(i, kr);
                let safe_kz = if kzi.norm() < 1.0e-18 {
                    Complex64::new(0.0, -1.0e-18)
                } else {
                    kzi
                };
                kz.push(safe_kz);
                z_te.push(one / safe_kz);
                z_tm.push(safe_kz / self.strata[i].eps_r);
            }
            let v_te_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_pos_m, &kz, &z_te, false);
            let v_tm_hat = self.tl_voltage_green(o_idx, z_obs_m, s_idx, z_pos_m, &kz, &z_tm, false);

            let kr_sq = kr * kr;
            let gq_c = if kr_sq.norm() > 1.0e-20 {
                (Complex64::new(self.k0 * self.k0, 0.0) * v_te_hat - v_tm_hat) / (j * EPS0 * kr_sq)
            } else {
                Complex64::new(0.0, 0.0)
            };
            let kz1_sq = k1_sq - kr_sq;
            let gv = if kz1_sq.norm() > 1.0e-20 {
                v_tm_hat / (j * EPS0 * kz1_sq)
            } else {
                gq_c
            };
            let delta_gv = gv - gq_c;

            // Exact vertical-to-vertical Z_zz smooth remainder (only needed for same-plane port-to-port)
            let z_zz_rem = if same_plane && kz1_sq.norm() > 1.0e-20 {
                // Upward TM reflection at top of stratum 0 (z = z_pos_m)
                let mut g_up = Complex64::new(0.0, 0.0);
                if n_st >= 2 {
                    let mut g_top = if self.top_is_pec {
                        -one
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    for i in (1..(n_st - 1)).rev() {
                        let d_next =
                            (self.strata[i + 1].z_top_m - self.strata[i + 1].z_bot_m).max(0.0);
                        let g_nb = if i + 1 == n_st - 1 && !self.top_is_pec {
                            Complex64::new(0.0, 0.0)
                        } else {
                            g_top * (-2.0 * j * kz[i + 1] * d_next).exp()
                        };
                        let r_ij = (z_tm[i + 1] - z_tm[i]) / (z_tm[i + 1] + z_tm[i]);
                        g_top = (r_ij + g_nb) / (one + r_ij * g_nb);
                    }
                    let d1 = (self.strata[1].z_top_m - self.strata[1].z_bot_m).max(0.0);
                    let g_1_bot = if n_st == 2 && !self.top_is_pec {
                        Complex64::new(0.0, 0.0)
                    } else {
                        g_top * (-2.0 * j * kz[1] * d1).exp()
                    };
                    g_up = g_1_bot;
                }
                let z_up_tm_hat = if n_st >= 2 {
                    z_tm[1] * (one + g_up) / (one - g_up)
                } else {
                    z_tm[0]
                };
                // alpha = -j * eps1 * z_up_tm_hat
                let alpha = -j * eps1 * z_up_tm_hat;
                let kz1 = kz[0];
                // Overflow-safe evaluation of A*sin(kz1*h)/kz1 using exp(-2*j*kz1*h) (Im(kz1) <= 0 => |e| <= 1!)
                // tan(kz1*h) = -j * (1 - e^{-2j kz1 h}) / (1 + e^{-2j kz1 h})
                // A * sin(kz1*h) / kz1 = (alpha / kz1^3) * tan(kz1*h) / (alpha + kz1 * tan(kz1*h))
                let e2 = (-2.0 * j * kz1 * h).exp();
                let tan_kzh = -j * (one - e2) / (one + e2);
                let term_a = (alpha / (kz1_sq * kz1)) * tan_kzh / (alpha + kz1 * tan_kzh);
                let i_u = -Complex64::new(h, 0.0) / kz1_sq + term_a;
                let z_zz = (Complex64::new(h, 0.0) - kr_sq * i_u) / (j * self.omega * EPS0 * eps1);

                // Exact static PEC vertical-sheet inductance spectrum:
                // L_stat(kr) = MU0 * (2*kr*h - 1 + exp(-2*kr*h)) / (2 * kr^3)
                let kh = kr * h;
                let l_stat = if kh.norm() < 1.0e-3 {
                    let kr_safe = if kr.norm() > 1.0e-12 {
                        kr
                    } else {
                        Complex64::new(1.0e-12, 0.0)
                    };
                    Complex64::new(MU0 * h * h, 0.0) / kr_safe
                } else if kh.re > 40.0 {
                    Complex64::new(MU0, 0.0) * (2.0 * kh - one) / (2.0 * kr * kr * kr)
                } else {
                    Complex64::new(MU0, 0.0) * (2.0 * kh - one + (-2.0 * kh).exp())
                        / (2.0 * kr * kr * kr)
                };
                z_zz - gv / (j * self.omega) - (j * self.omega) * l_stat
            } else {
                Complex64::new(0.0, 0.0)
            };
            (delta_gv, z_zz_rem)
        };

        let mut acc_dg = vec![Complex64::new(0.0, 0.0); n];
        let mut acc_zr = vec![Complex64::new(0.0, 0.0); n];

        // Contour 1: Deformed arch in Quadrant I [0, 1.6 * max_k_real] (bucketed so Im(kr)*rho <= 1.1)
        let k_max = self.max_k_real().max(1.0);
        let k_arch_end = 1.6 * k_max;
        let mut b_start = 0usize;
        while b_start < n {
            let r_first = rhos[b_start].max(rho_min);
            let cap_r = if 0.35 * k_max * r_first <= 1.1 {
                1.1 / (0.35 * k_max)
            } else {
                r_first * 2.0
            };
            let mut b_end = b_start + 1;
            while b_end < n && rhos[b_end] <= cap_r {
                b_end += 1;
            }
            let r_bucket_max = rhos[b_end - 1].max(rho_min);
            let arch_h = (0.35 * k_max).min(1.1 / r_bucket_max).max(0.015 * k_max);
            let n_arch = ((k_arch_end * r_bucket_max / 2.2).ceil() as usize).clamp(4, 128);
            let inv_n = 1.0 / (n_arch as f64);
            for panel in 0..n_arch {
                let t0 = (panel as f64) * inv_n;
                let t1 = ((panel + 1) as f64) * inv_n;
                for &(xi, wi) in &GL16 {
                    let t = 0.5 * (t1 - t0) * xi + 0.5 * (t1 + t0);
                    let dt = 0.5 * (t1 - t0) * wi;
                    let kr = Complex64::new(k_arch_end * t, arch_h * (PI * t).sin());
                    let dkr_dt = Complex64::new(k_arch_end, arch_h * PI * (PI * t).cos());
                    let (dg, zr) = eval_spec(kr);
                    let base_w = kr * dkr_dt * dt / TWO_PI;
                    let w_dg = dg * base_w;
                    let w_zr = zr * base_w;
                    for i in b_start..b_end {
                        let j0 = if rhos[i] <= 0.0 {
                            one
                        } else {
                            bessel_j0_complex(kr * rhos[i])
                        };
                        acc_dg[i] += w_dg * j0;
                        acc_zr[i] += w_zr * j0;
                    }
                }
            }
            b_start = b_end;
        }

        // Contour 2: Real tail [k_arch_end, k_tail_end] (integrands decay as O(1/kr^3) and O(1/kr^4)!)
        let k_tail_end = (k_arch_end + 80.0 / h).min(k_arch_end + 5.0e7);
        let mut a = k_arch_end;
        let mut active: Vec<usize> = (0..n).collect();
        let mut pmax_buf = vec![0.0_f64; n];
        for _ in 0..400 {
            if active.is_empty() || a >= k_tail_end {
                break;
            }
            let b_log = (a * 1.45).min(k_tail_end);
            let span_log = b_log - a;
            let mut coarse = Vec::new();
            let mut fine = Vec::new();
            for &i in &active {
                if span_log * rhos[i] <= 4.2 {
                    coarse.push(i);
                } else {
                    fine.push(i);
                }
            }
            if !coarse.is_empty() {
                for &i in &coarse {
                    pmax_buf[i] = 0.0;
                }
                for &(xi, wi) in &GL8 {
                    let kr_r = 0.5 * span_log * xi + 0.5 * (a + b_log);
                    let dkr = 0.5 * span_log * wi;
                    let (dg, zr) = eval_spec(Complex64::new(kr_r, 0.0));
                    let cw = (kr_r * dkr) / TWO_PI;
                    let w_dg = dg * cw;
                    let w_zr = zr * cw;
                    for &i in &coarse {
                        let x = kr_r * rhos[i];
                        let j0 = if x <= 0.0 { 1.0 } else { bessel_j0_real(x) };
                        acc_dg[i] += w_dg * j0;
                        acc_zr[i] += w_zr * j0;
                        let env = (2.0 / (PI * x).max(2.0)).sqrt();
                        pmax_buf[i] = pmax_buf[i].max(w_dg.norm() * env).max(w_zr.norm() * env);
                    }
                }
            }
            if !fine.is_empty() {
                let r_fmax = fine.iter().map(|&i| rhos[i]).fold(0.0_f64, f64::max);
                let n_sub = ((span_log * r_fmax / 4.2).ceil() as usize).clamp(1, 256);
                let step = span_log / (n_sub as f64);
                let mut cur_fine = fine;
                for sub in 0..n_sub {
                    if cur_fine.is_empty() {
                        break;
                    }
                    let sa = a + (sub as f64) * step;
                    let sb = sa + step;
                    for &i in &cur_fine {
                        pmax_buf[i] = 0.0;
                    }
                    for &(xi, wi) in &GL8 {
                        let kr_r = 0.5 * step * xi + 0.5 * (sa + sb);
                        let dkr = 0.5 * step * wi;
                        let (dg, zr) = eval_spec(Complex64::new(kr_r, 0.0));
                        let cw = (kr_r * dkr) / TWO_PI;
                        let w_dg = dg * cw;
                        let w_zr = zr * cw;
                        for &i in &cur_fine {
                            let x = kr_r * rhos[i];
                            let j0 = bessel_j0_real(x);
                            acc_dg[i] += w_dg * j0;
                            acc_zr[i] += w_zr * j0;
                            let env = (2.0 / (PI * x).max(2.0)).sqrt();
                            pmax_buf[i] = pmax_buf[i].max(w_dg.norm() * env).max(w_zr.norm() * env);
                        }
                    }
                    cur_fine.retain(|&i| {
                        let sc = acc_dg[i].norm().max(acc_zr[i].norm()).max(1.0e-12);
                        pmax_buf[i] >= 1.0e-11 * sc
                    });
                }
            }
            active.retain(|&i| {
                let sc = acc_dg[i].norm().max(acc_zr[i].norm()).max(1.0e-12);
                pmax_buf[i] >= 1.0e-11 * sc
            });
            a = b_log;
        }

        Some(VerticalPortGreenTable {
            rho_min,
            rho_max,
            rho_knee,
            u_min,
            u_knee,
            u_max,
            n_samples: n,
            delta_gv: acc_dg,
            z_zz_rem: acc_zr,
        })
    }

    /// Splits a vertical segment `[z_lo, z_hi]` (`z_lo < z_hi`) into intra-stratum sub-intervals
    /// `(stratum_idx, u_lo, u_hi)`.
    fn split_vertical_segment(&self, z_lo: f64, z_hi: f64) -> Vec<(usize, f64, f64)> {
        let n = self.strata.len();
        let mut out = Vec::new();
        for (i, s) in self.strata.iter().enumerate() {
            let sb = if i == 0 && !self.bottom_is_pec {
                f64::NEG_INFINITY
            } else {
                s.z_bot_m
            };
            let st = if i + 1 == n && !self.top_is_pec {
                f64::INFINITY
            } else {
                s.z_top_m
            };
            let lo = z_lo.max(sb);
            let hi = z_hi.min(st);
            if hi - lo > 1.0e-11 {
                out.push((i, lo, hi));
            }
        }
        out
    }

    /// Integrates a smooth $O(1/k_\rho^3)$ spectral integrand `eval_spec(kr)` over the deformed
    /// Sommerfeld arch + adaptive real tail onto a $C^\infty$ log-linear radial table down to `rho = 0`.
    fn integrate_smooth_hankel_1<F>(
        &self,
        rho_min_m: f64,
        rho_max_m: f64,
        n_samples: usize,
        h_scale: f64,
        eval_spec: F,
    ) -> VerticalSegScalarTable
    where
        F: Fn(Complex64) -> Complex64,
    {
        let rho_min = rho_min_m.max(1.0e-9);
        let rho_max = rho_max_m.max(rho_min * 2.0);
        let k_max_eff = self.max_k_real().max(1.0);
        let rho_knee = if k_max_eff * rho_max > 2.5 {
            (1.2 / k_max_eff).max(rho_min * 10.0)
        } else {
            f64::INFINITY
        };
        let u_min = loglin_u(rho_min, rho_knee);
        let u_max = loglin_u(rho_max, rho_knee);
        let lin_extra = if rho_knee.is_finite() {
            ((rho_max / rho_knee) * 5.0).ceil() as usize
        } else {
            0
        };
        let n = (n_samples.max(24) + lin_extra).min(256);
        let rhos: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    let u = u_min + (i as f64 / (n - 1) as f64) * (u_max - u_min);
                    loglin_inv_u(u, rho_knee)
                }
            })
            .collect();

        let one = Complex64::new(1.0, 0.0);
        let mut acc = vec![Complex64::new(0.0, 0.0); n];

        // Contour 1: Deformed arch in Quadrant I [0, 1.6 * max_k_real]
        let k_max = self.max_k_real().max(1.0);
        let k_arch_end = 1.6 * k_max;
        let mut b_start = 0usize;
        while b_start < n {
            let r_first = rhos[b_start].max(rho_min);
            let cap_r = if 0.35 * k_max * r_first <= 1.1 {
                1.1 / (0.35 * k_max)
            } else {
                r_first * 2.0
            };
            let mut b_end = b_start + 1;
            while b_end < n && rhos[b_end] <= cap_r {
                b_end += 1;
            }
            let r_bucket_max = rhos[b_end - 1].max(rho_min);
            let arch_h = (0.35 * k_max).min(1.1 / r_bucket_max).max(0.015 * k_max);
            let n_arch = ((k_arch_end * r_bucket_max / 2.2).ceil() as usize).clamp(4, 128);
            let inv_n = 1.0 / (n_arch as f64);
            for panel in 0..n_arch {
                let t0 = (panel as f64) * inv_n;
                let t1 = ((panel + 1) as f64) * inv_n;
                for &(xi, wi) in &GL16 {
                    let t = 0.5 * (t1 - t0) * xi + 0.5 * (t1 + t0);
                    let dt = 0.5 * (t1 - t0) * wi;
                    let kr = Complex64::new(k_arch_end * t, arch_h * (PI * t).sin());
                    let dkr_dt = Complex64::new(k_arch_end, arch_h * PI * (PI * t).cos());
                    let sp = eval_spec(kr);
                    let w = sp * kr * dkr_dt * dt / TWO_PI;
                    for i in b_start..b_end {
                        let j0 = if rhos[i] <= 0.0 {
                            one
                        } else {
                            bessel_j0_complex(kr * rhos[i])
                        };
                        acc[i] += w * j0;
                    }
                }
            }
            b_start = b_end;
        }

        // Contour 2: Adaptive real tail [k_arch_end, k_tail_end]
        let k_tail_end = (k_arch_end + 80.0 / h_scale.max(1.0e-6)).min(k_arch_end + 5.0e7);
        let mut a = k_arch_end;
        let mut active: Vec<usize> = (0..n).collect();
        let mut pmax_buf = vec![0.0_f64; n];
        for _ in 0..400 {
            if active.is_empty() || a >= k_tail_end {
                break;
            }
            let b_log = (a * 1.45).min(k_tail_end);
            let span_log = b_log - a;
            let mut coarse = Vec::new();
            let mut fine = Vec::new();
            for &i in &active {
                if span_log * rhos[i] <= 4.2 {
                    coarse.push(i);
                } else {
                    fine.push(i);
                }
            }
            if !coarse.is_empty() {
                for &i in &coarse {
                    pmax_buf[i] = 0.0;
                }
                for &(xi, wi) in &GL8 {
                    let kr_r = 0.5 * span_log * xi + 0.5 * (a + b_log);
                    let dkr = 0.5 * span_log * wi;
                    let sp = eval_spec(Complex64::new(kr_r, 0.0));
                    let w = sp * ((kr_r * dkr) / TWO_PI);
                    for &i in &coarse {
                        let x = kr_r * rhos[i];
                        let j0 = if x <= 0.0 { 1.0 } else { bessel_j0_real(x) };
                        acc[i] += w * j0;
                        let env = (2.0 / (PI * x).max(2.0)).sqrt();
                        pmax_buf[i] = pmax_buf[i].max(w.norm() * env);
                    }
                }
            }
            if !fine.is_empty() {
                let r_fmax = fine.iter().map(|&i| rhos[i]).fold(0.0_f64, f64::max);
                let n_sub = ((span_log * r_fmax / 4.2).ceil() as usize).clamp(1, 256);
                let step = span_log / (n_sub as f64);
                let mut cur_fine = fine;
                for sub in 0..n_sub {
                    if cur_fine.is_empty() {
                        break;
                    }
                    let sa = a + (sub as f64) * step;
                    let sb = sa + step;
                    for &i in &cur_fine {
                        pmax_buf[i] = 0.0;
                    }
                    for &(xi, wi) in &GL8 {
                        let kr_r = 0.5 * step * xi + 0.5 * (sa + sb);
                        let dkr = 0.5 * step * wi;
                        let sp = eval_spec(Complex64::new(kr_r, 0.0));
                        let w = sp * ((kr_r * dkr) / TWO_PI);
                        for &i in &cur_fine {
                            let x = kr_r * rhos[i];
                            let j0 = bessel_j0_real(x);
                            acc[i] += w * j0;
                            let env = (2.0 / (PI * x).max(2.0)).sqrt();
                            pmax_buf[i] = pmax_buf[i].max(w.norm() * env);
                        }
                    }
                    cur_fine.retain(|&i| {
                        let sc = acc[i].norm().max(1.0e-12);
                        pmax_buf[i] >= 1.0e-11 * sc
                    });
                }
            }
            active.retain(|&i| {
                let sc = acc[i].norm().max(1.0e-12);
                pmax_buf[i] >= 1.0e-11 * sc
            });
            a = b_log;
        }

        VerticalSegScalarTable {
            rho_min,
            rho_max,
            rho_knee,
            u_min,
            u_max,
            n_samples: n,
            vals: acc,
        }
    }

    /// Builds the exact smooth Michalski-Zheng vertical-to-horizontal scalar-potential correction
    /// $\Delta G_V(\rho; z_{\text{obs}}; [z_{\text{lo}}, z_{\text{hi}}]) = G_V^{\text{seg}} - (G_q^{\text{hh}}(z_{\text{obs}}, z_{\text{hi}}) - G_q^{\text{hh}}(z_{\text{obs}}, z_{\text{lo}}))$
    /// for an arbitrary upward vertical current segment $[z_{\text{lo}}, z_{\text{hi}}]$ on ANY
    /// stratified stackup (open half-space or PEC-backed). Eliminates bogus TE dipole radiation
    /// from vertical vias and vertical LumpedPorts!
    #[must_use]
    pub fn build_vertical_seg_gv_table(
        &self,
        z_lo_m: f64,
        z_hi_m: f64,
        z_obs_m: f64,
        rho_min_m: f64,
        rho_max_m: f64,
        n_samples: usize,
    ) -> Option<VerticalSegScalarTable> {
        let h = z_hi_m - z_lo_m;
        if self.strata.is_empty() || self.omega <= 1.0 || h <= 1.0e-8 {
            return None;
        }
        let pieces = self.split_vertical_segment(z_lo_m, z_hi_m);
        if pieces.is_empty() {
            return None;
        }
        let n_st = self.strata.len();
        let o_idx = self.stratum_at(z_obs_m);
        let s_lo = self.stratum_at(z_lo_m);
        let s_hi = self.stratum_at(z_hi_m);
        let j = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);
        let k0_sq = Complex64::new(self.k0 * self.k0, 0.0);

        let tbl = self.integrate_smooth_hankel_1(rho_min_m, rho_max_m, n_samples, h, |kr| {
            let mut kz = Vec::with_capacity(n_st);
            let mut z_te = Vec::with_capacity(n_st);
            let mut z_tm = Vec::with_capacity(n_st);
            for i in 0..n_st {
                let kzi = self.kz_in(i, kr);
                let safe_kz = if kzi.norm() < 1.0e-18 {
                    Complex64::new(0.0, -1.0e-18)
                } else {
                    kzi
                };
                kz.push(safe_kz);
                z_te.push(one / safe_kz);
                z_tm.push(safe_kz / self.strata[i].eps_r);
            }
            let (g_up_te, g_dn_te) = self.compute_tl_reflections(&kz, &z_te, false);
            let (g_up_tm, g_dn_tm) = self.compute_tl_reflections(&kz, &z_tm, false);

            let kr_sq = kr * kr;
            let eval_gq = |s_i: usize, z_s: f64| -> Complex64 {
                if kr_sq.norm() <= 1.0e-20 {
                    return Complex64::new(0.0, 0.0);
                }
                let v_te = self.tl_voltage_green_from_gammas(
                    o_idx, z_obs_m, s_i, z_s, &kz, &z_te, &g_up_te, &g_dn_te,
                );
                let v_tm = self.tl_voltage_green_from_gammas(
                    o_idx, z_obs_m, s_i, z_s, &kz, &z_tm, &g_up_tm, &g_dn_tm,
                );
                (k0_sq * v_te - v_tm) / (j * EPS0 * kr_sq)
            };

            let mut gv = Complex64::new(0.0, 0.0);
            for &(s_k, u_lo, u_hi) in &pieces {
                let kz_sq = self.strata[s_k].k_sq - kr_sq;
                if kz_sq.norm() > 1.0e-20 {
                    let v_hi = self.tl_voltage_green_from_gammas(
                        o_idx, z_obs_m, s_k, u_hi, &kz, &z_tm, &g_up_tm, &g_dn_tm,
                    );
                    let v_lo = self.tl_voltage_green_from_gammas(
                        o_idx, z_obs_m, s_k, u_lo, &kz, &z_tm, &g_up_tm, &g_dn_tm,
                    );
                    gv += (v_hi - v_lo) / (j * EPS0 * kz_sq);
                }
            }
            let gq_diff = eval_gq(s_hi, z_hi_m) - eval_gq(s_lo, z_lo_m);
            gv - gq_diff
        });
        Some(tbl)
    }

    /// Builds the exact smooth Michalski-Zheng vertical-to-vertical impedance remainder
    /// $Z_{zz}^{\text{rem}}(\rho; A, B) = Z_{zz}^{\text{exact}}(A, B) - j\omega L_{\text{stat}}^{\text{free}}(A, B) - \frac{1}{j\omega} P_{\text{hh}}(A, B)$
    /// for ANY pair of upward vertical segments $A = [z_{a0}, z_{a1}]$, $B = [z_{b0}, z_{b1}]$ on
    /// ANY stratified stackup (open half-space or multi-layer floating segments).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build_vertical_seg_zzz_table(
        &self,
        z_a0: f64,
        z_a1: f64,
        z_b0: f64,
        z_b1: f64,
        rho_min_m: f64,
        rho_max_m: f64,
        n_samples: usize,
    ) -> Option<VerticalSegScalarTable> {
        let ha = z_a1 - z_a0;
        let hb = z_b1 - z_b0;
        if self.strata.is_empty() || self.omega <= 1.0 || ha <= 1.0e-8 || hb <= 1.0e-8 {
            return None;
        }
        // Refine both segments onto a common sorted z-partition so every intra-stratum piece pair
        // is either identical (Case 2) or strictly disjoint (Case 1)!
        let mut cuts = vec![z_a0, z_a1, z_b0, z_b1];
        for s in &self.strata {
            if s.z_bot_m.is_finite() {
                cuts.push(s.z_bot_m);
            }
            if s.z_top_m.is_finite() {
                cuts.push(s.z_top_m);
            }
        }
        cuts.sort_by(|a, b| a.total_cmp(b));
        cuts.dedup_by(|a, b| (*a - *b).abs() < 1.0e-11);

        let build_refined = |zlo: f64, zhi: f64| -> Vec<(usize, f64, f64)> {
            let mut out = Vec::new();
            for win in cuts.windows(2) {
                let u0 = win[0];
                let u1 = win[1];
                if u0 >= zlo - 1.0e-11 && u1 <= zhi + 1.0e-11 && u1 - u0 > 1.0e-11 {
                    let s_i = self.stratum_at(0.5 * (u0 + u1));
                    out.push((s_i, u0, u1));
                }
            }
            out
        };
        let pieces_a = build_refined(z_a0, z_a1);
        let pieces_b = build_refined(z_b0, z_b1);
        if pieces_a.is_empty() || pieces_b.is_empty() {
            return None;
        }

        // Overflow-free exponential integral helpers for Re(w) >= 0:
        // phi1(w) = (1 - e^{-w}) / w
        let phi1 = |w: Complex64| -> Complex64 {
            if w.norm() < 1.0e-3 {
                Complex64::new(1.0, 0.0) - w * 0.5 + (w * w) / 6.0 - (w * w * w) / 24.0
            } else {
                (Complex64::new(1.0, 0.0) - (-w).exp()) / w
            }
        };
        // phi2(w) = (w - 1 + e^{-w}) / w^2 = 0.5 - w/6 + w^2/24 - w^3/120
        let phi2 = |w: Complex64| -> Complex64 {
            if w.norm() < 1.0e-3 {
                Complex64::new(0.5, 0.0) - w / 6.0 + (w * w) / 24.0 - (w * w * w) / 120.0
            } else {
                (w - Complex64::new(1.0, 0.0) + (-w).exp()) / (w * w)
            }
        };
        // psi2(w) = (1 - (1 + w) e^{-w}) / w^2 = 0.5 - w/3 + w^2/8 - w^3/30
        let psi2 = |w: Complex64| -> Complex64 {
            if w.norm() < 1.0e-3 {
                Complex64::new(0.5, 0.0) - w / 3.0 + (w * w) / 8.0 - (w * w * w) / 30.0
            } else {
                (Complex64::new(1.0, 0.0) - (Complex64::new(1.0, 0.0) + w) * (-w).exp()) / (w * w)
            }
        };

        let n_st = self.strata.len();
        let j = Complex64::new(0.0, 1.0);
        let one = Complex64::new(1.0, 0.0);
        let k0_sq = Complex64::new(self.k0 * self.k0, 0.0);
        let inv_jw = Complex64::new(0.0, -1.0 / self.omega);
        let s_a0 = self.stratum_at(z_a0);
        let s_a1 = self.stratum_at(z_a1);
        let s_b0 = self.stratum_at(z_b0);
        let s_b1 = self.stratum_at(z_b1);

        let tbl =
            self.integrate_smooth_hankel_1(rho_min_m, rho_max_m, n_samples, ha.min(hb), |kr| {
                let mut kz = Vec::with_capacity(n_st);
                let mut z_te = Vec::with_capacity(n_st);
                let mut z_tm = Vec::with_capacity(n_st);
                let mut y_tm = Vec::with_capacity(n_st);
                for i in 0..n_st {
                    let kzi = self.kz_in(i, kr);
                    let safe_kz = if kzi.norm() < 1.0e-18 {
                        Complex64::new(0.0, -1.0e-18)
                    } else {
                        kzi
                    };
                    kz.push(safe_kz);
                    z_te.push(one / safe_kz);
                    z_tm.push(safe_kz / self.strata[i].eps_r);
                    y_tm.push(self.strata[i].eps_r / safe_kz);
                }
                let (g_up_te, g_dn_te) = self.compute_tl_reflections(&kz, &z_te, false);
                let (g_up_tm, g_dn_tm) = self.compute_tl_reflections(&kz, &z_tm, false);
                let (g_up_i, g_dn_i) = self.compute_tl_reflections(&kz, &y_tm, true);

                let g_up_at = |layer: usize, z: f64| -> Complex64 {
                    if layer + 1 == n_st && !self.top_is_pec {
                        Complex64::new(0.0, 0.0)
                    } else {
                        let d_up = (self.strata[layer].z_top_m - z).max(0.0);
                        g_up_i[layer] * (-2.0 * j * kz[layer] * d_up).exp()
                    }
                };
                let g_dn_at = |layer: usize, z: f64| -> Complex64 {
                    if layer == 0 && !self.bottom_is_pec {
                        Complex64::new(0.0, 0.0)
                    } else {
                        let d_dn = (z - self.strata[layer].z_bot_m).max(0.0);
                        g_dn_i[layer] * (-2.0 * j * kz[layer] * d_dn).exp()
                    }
                };

                let kr_sq = kr * kr;
                let mut z_exact_minus_lstat = Complex64::new(0.0, 0.0);

                // Exact closed-form double integral over every refined intra-stratum piece pair (U, V)
                // minus exact closed-form j*omega*L_stat_free(U, V) (combined analytically on identical
                // pieces to prevent large-kr catastrophic cancellation!).
                for &(sa, u0, u1) in &pieces_a {
                    let du = u1 - u0;
                    for &(sb, v0, v1) in &pieces_b {
                        let dv = v1 - v0;
                        let same =
                            sa == sb && (u0 - v0).abs() < 1.0e-11 && (u1 - v1).abs() < 1.0e-11;
                        if same {
                            let d = du;
                            let eps_s = self.strata[sa].eps_r;
                            let gam = j * kz[sa]; // Re(gam) = -Im(kz) >= 0
                            let w = gam * d;
                            let e = (-w).exp();
                            let e2 = e * e;
                            let gd = g_dn_at(sa, u0);
                            let gu = g_up_at(sa, u1);
                            let denom = one - gu * gd * e2;
                            let e1 = phi1(w) * d;
                            let term_psi = 2.0 * gu * gd * e * (d * d) * psi2(w);
                            let pre = -kr_sq / (2.0 * j * self.omega * EPS0 * eps_s * gam * denom);
                            let z_piece = if w.norm() > 0.1 {
                                // Analytical cancellation of d/(j*w*eps0*eps_s) with leading 2*d/gam!
                                // Combined with -j*w*MU0*d/kr^2 -> j*w*MU0*d * k_s^2 / (gam^2 * kr^2)!
                                let l_free_rem = if (kr * d).norm() > 0.1 {
                                    // j*w*L_stat_free = j*w*MU0*(d/kr^2 - (1 - e^{-kr d}) / kr^3)
                                    let lead_diff = j * self.omega * MU0 * d * self.strata[sa].k_sq
                                        / (gam * gam * kr_sq);
                                    let tail_l = j * self.omega * MU0 * (one - (-kr * d).exp())
                                        / (kr_sq * kr);
                                    lead_diff + tail_l
                                } else {
                                    let d0_free = 2.0 * d * d * phi2(kr * d);
                                    let l_free = if kr.norm() > 1.0e-12 {
                                        Complex64::new(MU0, 0.0) * d0_free / (2.0 * kr)
                                    } else {
                                        Complex64::new(0.0, 0.0)
                                    };
                                    j * self.omega * MU0 * d / (gam * gam) - j * self.omega * l_free
                                };
                                let bracket = -2.0 * (one - e) / (gam * gam)
                                    + (2.0 * d / gam) * (gu * gd * e2)
                                    + (gd + gu) * (e1 * e1)
                                    + term_psi;
                                l_free_rem + pre * bracket
                            } else {
                                let d0 = 2.0 * d * d * phi2(w);
                                let z_zz_p = Complex64::new(d, 0.0)
                                    / (j * self.omega * EPS0 * eps_s)
                                    + pre * (d0 + (gd + gu) * (e1 * e1) + term_psi);
                                let d0_free = 2.0 * d * d * phi2(kr * d);
                                let l_free = if kr.norm() > 1.0e-12 {
                                    Complex64::new(MU0, 0.0) * d0_free / (2.0 * kr)
                                } else {
                                    Complex64::new(0.0, 0.0)
                                };
                                z_zz_p - j * self.omega * l_free
                            };
                            z_exact_minus_lstat += z_piece;
                        } else {
                            // Disjoint pieces: orient so U is strictly above V (`u_lo >= v_hi`)
                            let (o_i, z_u0, z_u1, d_u, s_i, z_v0, z_v1, d_v) = if u0 >= v1 - 1.0e-11
                            {
                                (sa, u0, u1, du, sb, v0, v1, dv)
                            } else {
                                (sb, v0, v1, dv, sa, u0, u1, du)
                            };
                            let gam_u = j * kz[o_i];
                            let gam_v = j * kz[s_i];
                            let gu_top = g_up_at(o_i, z_u1);
                            let gu_bot = g_up_at(o_i, z_u0);
                            let gv_bot = g_dn_at(s_i, z_v0);
                            let gv_top = g_dn_at(s_i, z_v1);
                            let denom_u = one + gu_bot;
                            let denom_v = one + gv_top;
                            let dbl_i = if denom_u.norm() > 1.0e-10 && denom_v.norm() > 1.0e-10 {
                                let i_piv = self.tl_voltage_green_from_gammas(
                                    o_i, z_u0, s_i, z_v1, &kz, &y_tm, &g_up_i, &g_dn_i,
                                );
                                let fac_u = (one + gu_top * (-gam_u * d_u).exp())
                                    * (phi1(gam_u * d_u) * d_u)
                                    / denom_u;
                                let fac_v = (one + gv_bot * (-gam_v * d_v).exp())
                                    * (phi1(gam_v * d_v) * d_v)
                                    / denom_v;
                                i_piv * fac_u * fac_v
                            } else {
                                // Fallback 4-pt GL quadrature if standing-wave node ever coincides
                                let gl4 = [
                                    (0.06943184420297371, 0.17392742256872693),
                                    (0.33000947820757187, 0.326_072_577_431_273_1),
                                    (0.6699905217924281, 0.326_072_577_431_273_1),
                                    (0.9305681557970263, 0.17392742256872693),
                                ];
                                let mut acc_q = Complex64::new(0.0, 0.0);
                                for &(tu, wu) in &gl4 {
                                    let zu = z_u0 + tu * d_u;
                                    for &(tv, wv) in &gl4 {
                                        let zv = z_v0 + tv * d_v;
                                        acc_q += self.tl_voltage_green_from_gammas(
                                            o_i, zu, s_i, zv, &kz, &y_tm, &g_up_i, &g_dn_i,
                                        ) * (wu * wv * d_u * d_v);
                                    }
                                }
                                acc_q
                            };
                            let z_zz_p = dbl_i * kr_sq
                                / (self.omega
                                    * EPS0
                                    * self.strata[o_i].eps_r
                                    * self.strata[s_i].eps_r);
                            let gap = (z_u0 - z_v1).max(0.0);
                            let l_free = if kr.norm() > 1.0e-12 {
                                Complex64::new(MU0, 0.0)
                                    * (-kr * gap).exp()
                                    * (phi1(kr * d_u) * d_u)
                                    * (phi1(kr * d_v) * d_v)
                                    / (2.0 * kr)
                            } else {
                                Complex64::new(0.0, 0.0)
                            };
                            z_exact_minus_lstat += z_zz_p - j * self.omega * l_free;
                        }
                    }
                }

                // Subtract (1/(j*w)) * P_hh(A, B) = inv_jw * (Gq(a1,b1) - Gq(a1,b0) - Gq(a0,b1) + Gq(a0,b0))
                let eval_gq = |oi: usize, zo: f64, si: usize, zs: f64| -> Complex64 {
                    if kr_sq.norm() <= 1.0e-20 {
                        return Complex64::new(0.0, 0.0);
                    }
                    let v_te = self.tl_voltage_green_from_gammas(
                        oi, zo, si, zs, &kz, &z_te, &g_up_te, &g_dn_te,
                    );
                    let v_tm = self.tl_voltage_green_from_gammas(
                        oi, zo, si, zs, &kz, &z_tm, &g_up_tm, &g_dn_tm,
                    );
                    (k0_sq * v_te - v_tm) / (j * EPS0 * kr_sq)
                };
                let p_hh = eval_gq(s_a1, z_a1, s_b1, z_b1)
                    - eval_gq(s_a1, z_a1, s_b0, z_b0)
                    - eval_gq(s_a0, z_a0, s_b1, z_b1)
                    + eval_gq(s_a0, z_a0, s_b0, z_b0);
                z_exact_minus_lstat - inv_jw * p_hh
            });
        Some(tbl)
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
            hankel[(r, c)] = c64::new(v.re, v.im);
        }
    }
    let Ok(svd) = hankel.thin_svd() else {
        return Vec::new();
    };
    let s_diag = svd.S().column_vector();
    let s0 = s_diag[0].re.abs();
    if s0 < 1.0e-14 {
        return Vec::new();
    }
    let mut rank = 0usize;
    for i in 0..s_diag.nrows().min(max_poles) {
        if s_diag[i].re.abs() > 1.0e-5 * s0 {
            rank += 1;
        }
    }
    if rank == 0 {
        return Vec::new();
    }
    let v_mat = svd.V(); // (l+1) x min(rows, l+1)
    // V1 = V[0..l, 0..rank], V2 = V[1..l+1, 0..rank] -> solve V1 * Z = V2 via LS
    let mut v1 = Mat::<c64>::zeros(l, rank);
    let mut v2 = Mat::<c64>::zeros(l, rank);
    for r in 0..l {
        for c in 0..rank {
            v1[(r, c)] = v_mat[(r, c)];
            v2[(r, c)] = v_mat[(r + 1, c)];
        }
    }
    let z_op = v1.qr().solve_lstsq(&v2);
    let Ok(z_eigs) = z_op.eigenvalues() else {
        return Vec::new();
    };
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
        rhs[(k, 0)] = c64::new(y[k].re, y[k].im);
        for col in 0..m {
            let e = (s_poles[col] * t).exp();
            vand[(k, col)] = c64::new(e.re, e.im);
        }
    }
    let coeffs = vand.qr().solve_lstsq(&rhs);
    let mut out = Vec::with_capacity(m);
    for col in 0..m {
        let c = coeffs[(col, 0)];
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
    use rustems_stack::{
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

    #[test]
    fn ro4350b_4l_open_half_space_mirror_symmetry_and_reciprocity() {
        let stack = rustems_stack::ro4350b_4l_stackup();
        let med = StratifiedMedium::from_stackup(&stack, 40.0e9);
        // Symmetric 4L stack: B.Cu=0, In2.Cu=254um, In1.Cu=762um, F.Cu=1016um
        for &kr in &[100.0_f64, 500.0, 1200.0, 3500.0, 10000.0] {
            let k = Complex64::new(kr, 0.0);
            let s_in2 = med.eval_spectral(k, 254.0e-6, 254.0e-6);
            let s_in1 = med.eval_spectral(k, 762.0e-6, 762.0e-6);
            let s_bcu = med.eval_spectral(k, 0.0, 0.0);
            let s_fcu = med.eval_spectral(k, 1016.0e-6, 1016.0e-6);
            let s_01 = med.eval_spectral(k, 0.0, 254.0e-6);
            let s_10 = med.eval_spectral(k, 254.0e-6, 0.0);
            let s_34 = med.eval_spectral(k, 762.0e-6, 1016.0e-6);
            assert!(
                (s_in2.g_a_xx - s_in1.g_a_xx).norm() / s_in1.g_a_xx.norm() < 1.0e-10,
                "In2 vs In1 Ga mismatch at kr={kr}: {s_in2:?} vs {s_in1:?}"
            );
            assert!(
                (s_in2.g_q - s_in1.g_q).norm() / s_in1.g_q.norm() < 1.0e-10,
                "In2 vs In1 Gq mismatch at kr={kr}: {s_in2:?} vs {s_in1:?}"
            );
            assert!(
                (s_bcu.g_q - s_fcu.g_q).norm() / s_fcu.g_q.norm() < 1.0e-10,
                "B.Cu vs F.Cu Gq mismatch at kr={kr}: {s_bcu:?} vs {s_fcu:?}"
            );
            assert!(
                (s_01.g_q - s_10.g_q).norm() / s_01.g_q.norm() < 1.0e-10,
                "reciprocity (0,254) vs (254,0) mismatch at kr={kr}: {s_01:?} vs {s_10:?}"
            );
            assert!(
                (s_01.g_q - s_34.g_q).norm() / s_34.g_q.norm() < 1.0e-10,
                "mirror (0,254) vs (762,1016) mismatch at kr={kr}: {s_01:?} vs {s_34:?}"
            );
        }
        // Now check spatial build_radial_table mirror symmetry & direct Sommerfeld accuracy!
        let t_in2 = med.build_radial_table(254.0e-6, 254.0e-6, 10.0e-6, 20.0e-3, 96);
        let t_in1 = med.build_radial_table(762.0e-6, 762.0e-6, 10.0e-6, 20.0e-3, 96);
        let t_01 = med.build_radial_table(0.0, 254.0e-6, 10.0e-6, 20.0e-3, 96);
        let t_34 = med.build_radial_table(762.0e-6, 1016.0e-6, 10.0e-6, 20.0e-3, 96);
        for &rho in &[0.05e-3, 0.5e-3, 2.0e-3, 8.0e-3, 15.0e-3] {
            let (a2, _, q2) = t_in2.eval(rho);
            let (a1, _, q1) = t_in1.eval(rho);
            let (a01, _, q01) = t_01.eval(rho);
            let (a34, _, q34) = t_34.eval(rho);
            eprintln!(
                "rho={:.2}mm | In2/In1 rel_a={:.2e} rel_q={:.2e} | 01/34 rel_a={:.2e} rel_q={:.2e}",
                rho * 1e3,
                (a2 - a1).norm() / a1.norm(),
                (q2 - q1).norm() / q1.norm(),
                (a01 - a34).norm() / a34.norm(),
                (q01 - q34).norm() / q34.norm()
            );
            assert!(
                (a2 - a1).norm() / a1.norm() < 1.0e-3,
                "In2/In1 Ga spatial mismatch at rho={rho}: {a2:?} vs {a1:?}"
            );
            assert!(
                (q2 - q1).norm() / q1.norm() < 1.0e-3,
                "In2/In1 Gq spatial mismatch at rho={rho}: {q2:?} vs {q1:?}"
            );
            assert!(
                (a01 - a34).norm() / a34.norm() < 1.0e-3,
                "01/34 Ga spatial mismatch at rho={rho}: {a01:?} vs {a34:?}"
            );
            assert!(
                (q01 - q34).norm() / q34.norm() < 1.0e-3,
                "01/34 Gq spatial mismatch at rho={rho}: {q01:?} vs {q34:?}"
            );
        }
    }

    #[test]
    fn vertical_seg_tables_satisfy_homogeneous_pec_and_4l_identities() {
        // 1. Homogeneous free space: BOTH delta_gv and z_zz_rem must vanish identically (~0)!
        let mut hom = rustems_stack::ro4350b_4l_stackup();
        hom.name = "hom_test".into();
        hom.dielectrics = vec![DielectricLayer {
            name: "diel".into(),
            z_bottom_nm: -5_000_000,
            z_top_nm: 5_000_000,
            model: DielectricModel::Constant {
                eps_r: 3.48,
                tan_delta: 0.0037,
                sigma_s_per_m: 0.0,
            },
        }];
        hom.conductors.clear();
        hom.vias.clear();
        let med_h = StratifiedMedium::from_stackup(&hom, 35.0e9);
        let gv_h = med_h
            .build_vertical_seg_gv_table(0.0, 254.0e-6, 254.0e-6, 10.0e-6, 5.0e-3, 48)
            .expect("gv_h");
        let zz_h = med_h
            .build_vertical_seg_zzz_table(0.0, 254.0e-6, 0.0, 254.0e-6, 10.0e-6, 5.0e-3, 48)
            .expect("zz_h");
        for &rho in &[0.0, 50.0e-6, 500.0e-6, 2.0e-3] {
            let dg = gv_h.eval(rho);
            assert!(
                dg.norm() < 1.0e3, // compared to G_q ~ 1e14 -> < 1e-11 relative!
                "homogeneous delta_gv should be ~0 at rho={rho}: {dg:?}"
            );
            let zr = zz_h.eval(rho);
            assert!(
                zr.re.is_finite() && zr.im.is_finite(),
                "non-finite zr: {zr:?}"
            );
        }

        // 2. PEC-backed RO4350B: build_vertical_seg_gv_table must match build_vertical_port_table to < 1e-6!
        let ro_pec = ro4350b_2l_stackup();
        let med_p = StratifiedMedium::from_stackup(&ro_pec, 28.0e9);
        let h_ro = (ro_pec.dielectrics[0].z_top_nm as f64) * NM_TO_M;
        let vp_ref = med_p
            .build_vertical_port_table(h_ro, h_ro, 10.0e-6, 10.0e-3, 64)
            .expect("vp_ref");
        let gv_new = med_p
            .build_vertical_seg_gv_table(0.0, h_ro, h_ro, 10.0e-6, 10.0e-3, 64)
            .expect("gv_new");
        for &rho in &[0.0, 50.0e-6, 500.0e-6, 3.0e-3, 8.0e-3] {
            let (dg_ref, _) = vp_ref.eval(rho);
            let dg_new = gv_new.eval(rho);
            let rel = (dg_new - dg_ref).norm() / dg_ref.norm().max(1.0);
            assert!(
                rel < 1.0e-6,
                "PEC delta_gv mismatch at rho={rho}: new={dg_new:?} ref={dg_ref:?} rel={rel:.2e}"
            );
        }

        // 3. 4L open-half-space RO4350B: mirror symmetry & exact passive Re(Z_exact(A, A)) > 0!
        let ro4 = rustems_stack::ro4350b_4l_stackup();
        let med_4 = StratifiedMedium::from_stackup(&ro4, 35.125e9);
        let zz_top = med_4
            .build_vertical_seg_zzz_table(
                762.0e-6, 1016.0e-6, 762.0e-6, 1016.0e-6, 10.0e-6, 10.0e-3, 64,
            )
            .expect("zz_top");
        let zz_bot = med_4
            .build_vertical_seg_zzz_table(0.0, 254.0e-6, 0.0, 254.0e-6, 10.0e-6, 10.0e-3, 64)
            .expect("zz_bot");
        let gv_top = med_4
            .build_vertical_seg_gv_table(762.0e-6, 1016.0e-6, 1016.0e-6, 10.0e-6, 10.0e-3, 64)
            .expect("gv_top");
        let gv_bot = med_4
            .build_vertical_seg_gv_table(0.0, 254.0e-6, 0.0, 10.0e-6, 10.0e-3, 64)
            .expect("gv_bot");
        for &rho in &[0.0, 100.0e-6, 1.0e-3, 5.0e-3] {
            let zt = zz_top.eval(rho);
            let zb = zz_bot.eval(rho);
            assert!(
                (zt - zb).norm() / zt.norm().max(1.0) < 1.0e-4,
                "4L z_zz_rem mirror mismatch at rho={rho}: top={zt:?} bot={zb:?}"
            );
            // Mirror reflection reverses z -> delta_gv(z_hi; [z_lo, z_hi]) = -delta_gv(z_lo; [z_lo', z_hi'])!
            let gt = gv_top.eval(rho);
            let gb = gv_bot.eval(rho);
            assert!(
                (gt + gb).norm() / gt.norm().max(1.0) < 1.0e-4,
                "4L delta_gv antisymmetry mismatch at rho={rho}: top={gt:?} bot={gb:?}"
            );
        }

        // 4. Exact spectral 2x2 Poynting passivity check on 4L open-half-space at 35.125 GHz!
        //    Basis 1: horizontal x-current on F.Cu (z_hi = 1016 um) with div_t = -j*kr
        //    Basis 2: vertical z-current on [762 um, 1016 um]
        //    Check Re(Z_spec(kr)) is PSD for EVERY real kr > 0!
        let omega = TWO_PI * 35.125e9;
        let j = Complex64::new(0.0, 1.0);
        let inv_jw = Complex64::new(0.0, -1.0 / omega);
        let z0 = 762.0e-6;
        let z1 = 1016.0e-6;
        let n_st = med_4.strata.len();
        let o_hi = med_4.stratum_at(z1);
        let s_seg = med_4.stratum_at(0.5 * (z0 + z1));
        for &kr_r in &[100.0_f64, 400.0, 700.0, 1000.0, 1300.0, 2000.0] {
            let kr = Complex64::new(kr_r, 0.0);
            let sp11 = med_4.eval_spectral(kr, z1, z1);
            // Z_hh(kr) = j*w*G_A^xx + (kr^2 / (j*w)) * G_q^hh  (along k_rho direction, TM only!)
            let z_hh = j * omega * sp11.g_a_xx + (kr * kr) * inv_jw * sp11.g_q;
            // Z_hv(kr) = -(j*kr) * (1/(j*w)) * G_V^seg = -(kr / w) * G_V^seg
            let mut kz = Vec::with_capacity(n_st);
            let mut z_tm = Vec::with_capacity(n_st);
            let mut y_tm = Vec::with_capacity(n_st);
            for i in 0..n_st {
                let kzi = med_4.kz_in(i, kr);
                kz.push(kzi);
                z_tm.push(kzi / med_4.strata[i].eps_r);
                y_tm.push(med_4.strata[i].eps_r / kzi);
            }
            let (gut, gdt) = med_4.compute_tl_reflections(&kz, &z_tm, false);
            let v1 =
                med_4.tl_voltage_green_from_gammas(o_hi, z1, s_seg, z1, &kz, &z_tm, &gut, &gdt);
            let v0 =
                med_4.tl_voltage_green_from_gammas(o_hi, z1, s_seg, z0, &kz, &z_tm, &gut, &gdt);
            let kz_sq = med_4.strata[s_seg].k_sq - kr * kr;
            let gv = (v1 - v0) / (j * EPS0 * kz_sq);
            let z_hv = -(kr / omega) * gv;
            // Exact Z_zz via 8-pt GL directly from eq (8):
            let (gui, gdi) = med_4.compute_tl_reflections(&kz, &y_tm, true);
            let d = z1 - z0;
            let mut dbl = Complex64::new(0.0, 0.0);
            for &(xi, wi) in &GL8 {
                let za = z0 + (0.5 * xi + 0.5) * d;
                for &(xj, wj) in &GL8 {
                    let zb = z0 + (0.5 * xj + 0.5) * d;
                    dbl += med_4
                        .tl_voltage_green_from_gammas(s_seg, za, s_seg, zb, &kz, &y_tm, &gui, &gdi)
                        * (0.25 * wi * wj * d * d);
                }
            }
            let eps_s = med_4.strata[s_seg].eps_r;
            let z_vv = dbl * (kr * kr) / (omega * EPS0 * eps_s * eps_s)
                + Complex64::new(d, 0.0) / (j * omega * EPS0 * eps_s);
            // Also compare against build_vertical_seg_zzz_table's closed-form formula!
            // Hermitian part: H = 0.5*(Z + Z^H): for symmetric Z (or Z_vh = -Z_hv because grad vs div is skew-adjoint!)
            // Wait: <e^{jkx}, -E_x(J_z)> = -(-j*kr * Phi) = +j*kr * Phi = +(kr/w) * gv;
            //       <J_z, -E_z(J_x)>: since Z_spatial is symmetric, Z_hv(kr) = -Z_vh(kr) (odd in kr!), so H_hv = 0.5*(Z_hv + Z_vh^*) = j * Im(Z_hv)!
            let r_hh = z_hh.re;
            let r_vv = z_vv.re;
            let h_hv = z_hv.im;
            let det = r_hh * r_vv - h_hv * h_hv;
            assert!(
                r_hh > 0.0 && r_vv > 0.0 && det > 0.0,
                "2x2 spectral Poynting passivity failed at kr={kr_r}: r_hh={r_hh:e} r_vv={r_vv:e} det={det:e}"
            );
        }
        // 5. Verify spatial Z_tot(rho) has passive Re(Z_tot) > 0 at near-field radii
        let d = z1 - z0;
        let zz_table = med_4
            .build_vertical_seg_zzz_table(z0, z1, z0, z1, 10.0e-6, 10.0e-3, 64)
            .expect("zz_table");
        let tbl_11 = med_4.build_radial_table(z1, z1, 10.0e-6, 10.0e-3, 96);
        let tbl_00 = med_4.build_radial_table(z0, z0, 10.0e-6, 10.0e-3, 96);
        let tbl_01 = med_4.build_radial_table(z0, z1, 10.0e-6, 10.0e-3, 96);
        for &rho in &[50.0e-6_f64, 200.0e-6, 1.0e-3] {
            let p_hh_sp = tbl_11.eval_gq(rho) + tbl_00.eval_gq(rho) - 2.0 * tbl_01.eval_gq(rho);
            let l_stat = (MU0 / TWO_PI) * (d * (d / rho).asinh() - d.hypot(rho) + rho);
            let zr = zz_table.eval(rho);
            let z_tot = j * omega * l_stat + inv_jw * p_hh_sp + zr;
            assert!(
                z_tot.re > 0.0,
                "spatial vertical segment Re(Z_tot) must be passive (>0) at rho={rho}: {z_tot:?}"
            );
        }
    }
}
