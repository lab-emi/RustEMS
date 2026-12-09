// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Causal broadband dielectric permittivity and substrate conductivity models.
//!
//! Uses engineering harmonic time dependence $e^{+j\omega t}$, so a passive dielectric
//! has $\tilde{\varepsilon}_r(\omega) = \varepsilon'(\omega) - j\varepsilon''(\omega)$
//! with $\varepsilon''(\omega) \ge 0$ for $\omega > 0$.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::constants::{EPS0, TWO_PI};
use crate::error::{Result, StackError};

/// Broadband complex relative permittivity model for a dielectric stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DielectricModel {
    /// Frequency-independent permittivity with optional constant loss tangent and DC conductivity
    /// (for air, SiO2, or lossy doped silicon substrates).
    Constant {
        /// Real relative permittivity $\varepsilon_r \ge 1$.
        eps_r: f64,
        /// Dielectric loss tangent $\tan\delta \ge 0$.
        #[serde(default)]
        tan_delta: f64,
        /// Bulk electrical conductivity $\sigma$ in S/m ($\ge 0$, e.g. `2.0` for 50 Ohm-cm Si).
        #[serde(default)]
        sigma_s_per_m: f64,
    },

    /// Causal wide-band Djordjevic-Sarkar (2001) multi-pole logarithmic dispersion model.
    ///
    /// Exactly hits `(eps_r_ref, tan_delta_ref)` at `f_ref_hz` and satisfies the
    /// Kramers-Kronig relations across $[0, \infty)$.
    DjordjevicSarkar {
        /// Real relative permittivity at `f_ref_hz`.
        eps_r_ref: f64,
        /// Loss tangent at `f_ref_hz` ($\ge 0$).
        tan_delta_ref: f64,
        /// Reference measurement frequency in Hz (e.g. `10e9` for Rogers RO4350B).
        f_ref_hz: f64,
        /// Lower relaxation corner frequency in Hz (default `1e4`).
        #[serde(default = "default_ds_f_low")]
        f_low_hz: f64,
        /// Upper relaxation corner frequency in Hz (default `1e12`).
        #[serde(default = "default_ds_f_high")]
        f_high_hz: f64,
        /// Optional DC leakage conductivity in S/m.
        #[serde(default)]
        sigma_s_per_m: f64,
    },
}

const fn default_ds_f_low() -> f64 {
    1.0e4
}

const fn default_ds_f_high() -> f64 {
    1.0e12
}

impl DielectricModel {
    /// Validates physical parameter ranges.
    pub fn validate(&self, layer_name: &str) -> Result<()> {
        match *self {
            Self::Constant {
                eps_r,
                tan_delta,
                sigma_s_per_m,
            } => {
                if !eps_r.is_finite() || eps_r < 1.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_EPS_R",
                        message: format!(
                            "dielectric '{layer_name}' has invalid eps_r={eps_r} (must be >= 1.0)"
                        ),
                    });
                }
                if !tan_delta.is_finite() || tan_delta < 0.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_TAN_DELTA",
                        message: format!(
                            "dielectric '{layer_name}' has invalid tan_delta={tan_delta}"
                        ),
                    });
                }
                if !sigma_s_per_m.is_finite() || sigma_s_per_m < 0.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_SIGMA",
                        message: format!(
                            "dielectric '{layer_name}' has invalid sigma={sigma_s_per_m}"
                        ),
                    });
                }
            }
            Self::DjordjevicSarkar {
                eps_r_ref,
                tan_delta_ref,
                f_ref_hz,
                f_low_hz,
                f_high_hz,
                sigma_s_per_m,
            } => {
                if !eps_r_ref.is_finite() || eps_r_ref < 1.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_EPS_R",
                        message: format!(
                            "dielectric '{layer_name}' has invalid eps_r_ref={eps_r_ref}"
                        ),
                    });
                }
                if !tan_delta_ref.is_finite() || tan_delta_ref < 0.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_TAN_DELTA",
                        message: format!(
                            "dielectric '{layer_name}' has invalid tan_delta_ref={tan_delta_ref}"
                        ),
                    });
                }
                if !f_ref_hz.is_finite()
                    || !f_low_hz.is_finite()
                    || !f_high_hz.is_finite()
                    || f_low_hz <= 0.0
                    || f_high_hz <= f_low_hz
                    || f_ref_hz <= 0.0
                {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_DISPERSION_BAND",
                        message: format!(
                            "dielectric '{layer_name}' has invalid dispersion band f_low={f_low_hz}, f_ref={f_ref_hz}, f_high={f_high_hz}"
                        ),
                    });
                }
                if !sigma_s_per_m.is_finite() || sigma_s_per_m < 0.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_SIGMA",
                        message: format!(
                            "dielectric '{layer_name}' has invalid sigma={sigma_s_per_m}"
                        ),
                    });
                }
                let (eps_inf, _) =
                    ds_coefficients(eps_r_ref, tan_delta_ref, f_ref_hz, f_low_hz, f_high_hz);
                if eps_inf < 1.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_CAUSAL_EPS_INF",
                        message: format!(
                            "dielectric '{layer_name}' produces non-physical eps_inf={eps_inf:.4} < 1.0"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Evaluates complex relative permittivity $\tilde{\varepsilon}_r(f) = \varepsilon' - j\varepsilon''$
    /// including bulk conductivity contribution $-j\sigma/(\omega\varepsilon_0)$ when $f > 0$.
    #[must_use]
    pub fn complex_eps_r(&self, freq_hz: f64) -> Complex64 {
        let omega = TWO_PI * freq_hz.max(0.0);
        match *self {
            Self::Constant {
                eps_r,
                tan_delta,
                sigma_s_per_m,
            } => {
                let cond_im = if omega > 0.0 && sigma_s_per_m > 0.0 {
                    sigma_s_per_m / (omega * EPS0)
                } else {
                    0.0
                };
                let diel_im = if omega > 0.0 { eps_r * tan_delta } else { 0.0 };
                Complex64::new(eps_r, -(diel_im + cond_im))
            }
            Self::DjordjevicSarkar {
                eps_r_ref,
                tan_delta_ref,
                f_ref_hz,
                f_low_hz,
                f_high_hz,
                sigma_s_per_m,
            } => {
                let (eps_inf, delta_eps) =
                    ds_coefficients(eps_r_ref, tan_delta_ref, f_ref_hz, f_low_hz, f_high_hz);
                let l_val = ds_log_kernel(freq_hz.max(0.0), f_low_hz, f_high_hz);
                let mut eps = Complex64::new(eps_inf, 0.0) + l_val * delta_eps;
                if omega > 0.0 && sigma_s_per_m > 0.0 {
                    eps.im -= sigma_s_per_m / (omega * EPS0);
                }
                eps
            }
        }
    }

    /// Real relative permittivity $\varepsilon'(f)$ at `freq_hz`.
    #[must_use]
    pub fn eps_r_real(&self, freq_hz: f64) -> f64 {
        self.complex_eps_r(freq_hz).re
    }

    /// Effective dielectric loss tangent $\varepsilon''(f) / \varepsilon'(f)$ at `freq_hz`.
    #[must_use]
    pub fn effective_tan_delta(&self, freq_hz: f64) -> f64 {
        let eps = self.complex_eps_r(freq_hz);
        if eps.re > 0.0 {
            (-eps.im).max(0.0) / eps.re
        } else {
            0.0
        }
    }

    /// Bulk conductivity $\sigma$ (S/m).
    #[must_use]
    pub fn sigma_s_per_m(&self) -> f64 {
        match *self {
            Self::Constant { sigma_s_per_m, .. } | Self::DjordjevicSarkar { sigma_s_per_m, .. } => {
                sigma_s_per_m
            }
        }
    }

    /// Exact analytical derivative $\partial\tilde{\varepsilon}_r(f) / \partial\varepsilon_{r,\text{ref}}$.
    #[must_use]
    pub fn d_complex_eps_r_d_eps_r(&self, freq_hz: f64) -> Complex64 {
        let f = freq_hz.max(0.0);
        match *self {
            Self::Constant { tan_delta, .. } => {
                let im = if f > 0.0 { -tan_delta } else { 0.0 };
                Complex64::new(1.0, im)
            }
            Self::DjordjevicSarkar {
                tan_delta_ref,
                f_ref_hz,
                f_low_hz,
                f_high_hz,
                ..
            } => {
                let l_ref = ds_log_kernel(f_ref_hz, f_low_hz, f_high_hz);
                let l_i = (-l_ref.im).max(1.0e-30);
                let d_delta_eps = tan_delta_ref / l_i;
                let d_eps_inf = 1.0 - d_delta_eps * l_ref.re;
                let l_val = ds_log_kernel(f, f_low_hz, f_high_hz);
                Complex64::new(d_eps_inf, 0.0) + l_val * d_delta_eps
            }
        }
    }

    /// Exact analytical derivative $\partial\tilde{\varepsilon}_r(f) / \partial\tan\delta_{\text{ref}}$.
    #[must_use]
    pub fn d_complex_eps_r_d_tan_delta(&self, freq_hz: f64) -> Complex64 {
        let f = freq_hz.max(0.0);
        match *self {
            Self::Constant { eps_r, .. } => {
                let im = if f > 0.0 { -eps_r } else { 0.0 };
                Complex64::new(0.0, im)
            }
            Self::DjordjevicSarkar {
                eps_r_ref,
                f_ref_hz,
                f_low_hz,
                f_high_hz,
                ..
            } => {
                let l_ref = ds_log_kernel(f_ref_hz, f_low_hz, f_high_hz);
                let l_i = (-l_ref.im).max(1.0e-30);
                let d_delta_eps = eps_r_ref / l_i;
                let d_eps_inf = -d_delta_eps * l_ref.re;
                let l_val = ds_log_kernel(f, f_low_hz, f_high_hz);
                Complex64::new(d_eps_inf, 0.0) + l_val * d_delta_eps
            }
        }
    }

    /// Exact analytical derivative $\partial\tilde{\varepsilon}_r(f) / \partial\sigma$.
    #[must_use]
    pub fn d_complex_eps_r_d_sigma(&self, freq_hz: f64) -> Complex64 {
        let omega = TWO_PI * freq_hz.max(0.0);
        if omega > 0.0 {
            Complex64::new(0.0, -1.0 / (omega * EPS0))
        } else {
            Complex64::new(0.0, 0.0)
        }
    }
}

/// Evaluates the normalized Djordjevic-Sarkar logarithmic kernel
/// $L(f) = \frac{1}{\ln(f_{\text{high}} / f_{\text{low}})} \ln\left(\frac{f_{\text{high}} + j f}{f_{\text{low}} + j f}\right)$.
#[inline]
fn ds_log_kernel(f_hz: f64, f_low_hz: f64, f_high_hz: f64) -> Complex64 {
    let denom = (f_high_hz / f_low_hz).ln();
    let re =
        0.5 * ((f_high_hz * f_high_hz + f_hz * f_hz) / (f_low_hz * f_low_hz + f_hz * f_hz)).ln();
    let im = (f_hz / f_high_hz).atan() - (f_hz / f_low_hz).atan();
    Complex64::new(re / denom, im / denom)
}

#[inline]
fn ds_coefficients(
    eps_r_ref: f64,
    tan_delta_ref: f64,
    f_ref_hz: f64,
    f_low_hz: f64,
    f_high_hz: f64,
) -> (f64, f64) {
    if tan_delta_ref == 0.0 {
        return (eps_r_ref, 0.0);
    }
    let l_ref = ds_log_kernel(f_ref_hz, f_low_hz, f_high_hz);
    let l_i = (-l_ref.im).max(1.0e-30);
    let delta_eps = (eps_r_ref * tan_delta_ref) / l_i;
    let eps_inf = eps_r_ref - delta_eps * l_ref.re;
    (eps_inf, delta_eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn djordjevic_sarkar_hits_reference_point_and_is_passive() {
        let model = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66,
            tan_delta_ref: 0.0037,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 0.0,
        };
        model.validate("ro4350b").expect("valid RO4350B model");
        let eps_ref = model.complex_eps_r(10.0e9);
        assert!((eps_ref.re - 3.66).abs() < 1.0e-12);
        assert!(((-eps_ref.im / eps_ref.re) - 0.0037).abs() < 1.0e-12);
        // Monotonically decreasing real permittivity with frequency (normal dispersion).
        let eps_1g = model.complex_eps_r(1.0e9);
        let eps_40g = model.complex_eps_r(40.0e9);
        assert!(eps_1g.re > eps_ref.re && eps_ref.re > eps_40g.re);
        assert!(eps_1g.im < 0.0 && eps_40g.im < 0.0);
    }

    #[test]
    fn djordjevic_sarkar_satisfies_kramers_kronig_causality() {
        // Exact Kramers-Kronig identity for a causal susceptibility chi(w) = eps(w) - eps_inf:
        //   Re[chi(w0)] = (2 / pi) * P.V. \int_0^\infty [w * Im_pos(w) / (w^2 - w0^2)] dw
        // where Im_pos(w) = -Im[eps(w)] > 0.
        // Using the subtraction trick (subtracting Im_pos(w0) removes the Cauchy singularity
        // identically since P.V. \int_0^\infty dw / (w^2 - w0^2) = 0):
        //   Re[chi(w0)] = (2 / pi) * \int_0^\infty [ (w * Im_pos(w) - w0 * Im_pos(w0)) / (w^2 - w0^2) ] dw
        // Evaluate via log-substitution w = w0 * exp(u) to achieve < 1e-10 accuracy!
        let f_low = 1.0e4;
        let f_high = 1.0e12;
        let model = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 4.3,
            tan_delta_ref: 0.02,
            f_ref_hz: 1.0e9,
            f_low_hz: f_low,
            f_high_hz: f_high,
            sigma_s_per_m: 0.0,
        };
        let (eps_inf, _) = ds_coefficients(4.3, 0.02, 1.0e9, f_low, f_high);
        let f0 = 10.0e9;
        let eps0 = model.complex_eps_r(f0);
        let chi_re_exact = eps0.re - eps_inf;
        let im0 = -eps0.im;

        // Integrate u in [-40, 40] with composite midpoint rule (smooth, exponentially decaying integrand).
        let n = 40_000usize;
        let u_min = -40.0_f64;
        let u_max = 40.0_f64;
        let du = (u_max - u_min) / (n as f64);
        let mut integral = 0.0_f64;
        for i in 0..n {
            let u = u_min + (i as f64 + 0.5) * du;
            let f = f0 * u.exp();
            let im = -model.complex_eps_r(f).im;
            let num = f * im - f0 * im0;
            let den = f * f - f0 * f0;
            // Jacobian df = f * du
            let integrand = if u.abs() < 1.0e-7 {
                // Smooth limit at f = f0 via central derivative
                let df = f0 * 1.0e-6;
                let im_p = -model.complex_eps_r(f0 + df).im;
                let im_m = -model.complex_eps_r(f0 - df).im;
                let d_fim = ((f0 + df) * im_p - (f0 - df) * im_m) / (2.0 * df);
                (d_fim / (2.0 * f0)) * f0
            } else {
                (num / den) * f
            };
            integral += integrand * du;
        }
        let chi_re_kk = (2.0 / PI) * integral;
        let err = (chi_re_kk - chi_re_exact).abs();
        assert!(
            err < 1.0e-9,
            "Kramers-Kronig residual too large: kk={chi_re_kk:.12}, exact={chi_re_exact:.12}, err={err:.3e}"
        );
    }

    #[test]
    fn djordjevic_sarkar_derivatives_match_finite_difference() {
        let model = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66,
            tan_delta_ref: 0.0037,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 1.5,
        };
        let f = 28.0e9;
        let h = 1.0e-5;

        let m_ep = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66 + h,
            tan_delta_ref: 0.0037,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 1.5,
        };
        let m_em = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66 - h,
            tan_delta_ref: 0.0037,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 1.5,
        };
        let fd_eps = (m_ep.complex_eps_r(f) - m_em.complex_eps_r(f)) / (2.0 * h);
        let ana_eps = model.d_complex_eps_r_d_eps_r(f);
        assert!((fd_eps - ana_eps).norm() < 1.0e-9);

        let m_tp = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66,
            tan_delta_ref: 0.0037 + h,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 1.5,
        };
        let m_tm = DielectricModel::DjordjevicSarkar {
            eps_r_ref: 3.66,
            tan_delta_ref: 0.0037 - h,
            f_ref_hz: 10.0e9,
            f_low_hz: 1.0e4,
            f_high_hz: 1.0e12,
            sigma_s_per_m: 1.5,
        };
        let fd_td = (m_tp.complex_eps_r(f) - m_tm.complex_eps_r(f)) / (2.0 * h);
        let ana_td = model.d_complex_eps_r_d_tan_delta(f);
        assert!((fd_td - ana_td).norm() < 1.0e-9);
    }
}
