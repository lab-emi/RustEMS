// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Conductor skin-effect internal surface impedance and copper surface roughness models.
//!
//! Supports smooth finite-thickness metal sheets transitioning analytically from DC
//! ($R_{\text{dc}} = 1/(\sigma t)$) to high-frequency skin effect ($\sqrt{j\omega\mu/\sigma}$),
//! plus Hammerstad-Jensen, Groisse, and Huray Snowball surface roughness corrections.

use std::f64::consts::PI;

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::constants::{MU0, TWO_PI};
use crate::error::{Result, StackError};

/// Excitation symmetry for finite-thickness conductor sheet surface impedance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SheetExcitation {
    /// Current enters symmetrically from both top and bottom faces (strip/trace sheet model).
    Symmetric,
    /// Current enters from one face only (thick ground plane or single-sided boundary).
    OneSided,
}

/// Conductor surface roughness loss-multiplier model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RoughnessModel {
    /// Perfectly smooth conductor ($K_{\text{rough}} = 1$).
    #[default]
    Smooth,

    /// Hammerstad-Jensen (1980) empirical roughness factor:
    /// $K(\omega) = 1 + \frac{2}{\pi} \arctan\!\left(1.4 (R_q / \delta(\omega))^2\right)$.
    HammerstadJensen {
        /// RMS surface roughness $R_q$ in micrometers.
        rq_um: f64,
    },

    /// Groisse (1998) roughness factor:
    /// $K(\omega) = 1 + \exp\!\left(-(\delta(\omega) / (2 R_q))^{1.6}\right)$.
    Groisse {
        /// RMS surface roughness $R_q$ in micrometers.
        rq_um: f64,
    },

    /// Huray Snowball (2010) physical nodule scattering model:
    /// $K(\omega) = 1 + \frac{3}{2} \cdot \text{hall\_huray\_ratio} \cdot \left(1 + \frac{\delta}{a} + \frac{\delta^2}{2a^2}\right)^{-1}$,
    /// where $\text{hall\_huray\_ratio} = \frac{N \cdot 4\pi a^2}{A_{\text{flat}}}$ is the
    /// nodule surface-area-to-flat-tile ratio (Hall-Huray surface ratio, typically `0.5`–`4.0`).
    HuraySnowball {
        /// Snowball nodule radius $a$ in micrometers.
        snowball_radius_um: f64,
        /// Hall-Huray nodule area ratio $N \cdot 4\pi a^2 / A_{\text{flat}} \ge 0$.
        surface_ratio: f64,
    },
}

impl RoughnessModel {
    /// Constructs a standard Huray Snowball model calibrated from RMS roughness $R_q$ ($\mu\text{m}$)
    /// using the canonical Cannonball-Huray matte-copper mapping ($a = 0.5\,R_q$,
    /// surface ratio $= 1.5$ for moderate-roughness ED copper).
    #[must_use]
    pub fn huray_from_rq_um(rq_um: f64) -> Self {
        Self::HuraySnowball {
            snowball_radius_um: 0.5 * rq_um.max(0.0),
            surface_ratio: if rq_um > 0.0 { 1.5 } else { 0.0 },
        }
    }

    /// Validates roughness parameters.
    pub fn validate(&self, layer_name: &str) -> Result<()> {
        match *self {
            Self::Smooth => Ok(()),
            Self::HammerstadJensen { rq_um } | Self::Groisse { rq_um } => {
                if !rq_um.is_finite() || rq_um < 0.0 {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_ROUGHNESS",
                        message: format!(
                            "conductor '{layer_name}' has invalid roughness rq_um={rq_um}"
                        ),
                    });
                }
                Ok(())
            }
            Self::HuraySnowball {
                snowball_radius_um,
                surface_ratio,
            } => {
                if !snowball_radius_um.is_finite()
                    || snowball_radius_um < 0.0
                    || !surface_ratio.is_finite()
                    || surface_ratio < 0.0
                {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_ROUGHNESS",
                        message: format!(
                            "conductor '{layer_name}' has invalid Huray parameters radius={snowball_radius_um}, ratio={surface_ratio}"
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    /// Evaluates the dimensionless surface-resistance roughness multiplier $K(\omega) \ge 1$
    /// for skin depth `skin_depth_m`. At DC (`skin_depth_m` infinite), returns `1.0`.
    #[must_use]
    pub fn factor(&self, skin_depth_m: f64) -> f64 {
        if !skin_depth_m.is_finite() || skin_depth_m <= 0.0 {
            return 1.0;
        }
        match *self {
            Self::Smooth => 1.0,
            Self::HammerstadJensen { rq_um } => {
                if rq_um <= 0.0 {
                    return 1.0;
                }
                let ratio = (rq_um * 1.0e-6) / skin_depth_m;
                1.0 + (2.0 / PI) * (1.4 * ratio * ratio).atan()
            }
            Self::Groisse { rq_um } => {
                if rq_um <= 0.0 {
                    return 1.0;
                }
                let x = skin_depth_m / (2.0 * rq_um * 1.0e-6);
                let arg = -x.powf(1.6);
                if arg < -700.0 { 1.0 } else { 1.0 + arg.exp() }
            }
            Self::HuraySnowball {
                snowball_radius_um,
                surface_ratio,
            } => {
                if snowball_radius_um <= 0.0 || surface_ratio <= 0.0 {
                    return 1.0;
                }
                let a = snowball_radius_um * 1.0e-6;
                let u = skin_depth_m / a;
                let denom = 1.0 + u + 0.5 * u * u;
                1.0 + 1.5 * surface_ratio / denom
            }
        }
    }

    /// Analytical derivative $\partial K / \partial R_q$ (per micrometer) for Hammerstad/Groisse,
    /// or $\partial K / \partial a$ (per micrometer) for Huray Snowball.
    #[must_use]
    pub fn d_factor_d_rq_um(&self, skin_depth_m: f64) -> f64 {
        if !skin_depth_m.is_finite() || skin_depth_m <= 0.0 {
            return 0.0;
        }
        match *self {
            Self::Smooth => 0.0,
            Self::HammerstadJensen { rq_um } => {
                if rq_um <= 0.0 {
                    return 0.0;
                }
                let rq_m = rq_um * 1.0e-6;
                let ratio = rq_m / skin_depth_m;
                let x = 1.4 * ratio * ratio;
                let dx_drq_um = 2.8 * ratio * (1.0e-6 / skin_depth_m);
                (2.0 / PI) * dx_drq_um / (1.0 + x * x)
            }
            Self::Groisse { rq_um } => {
                if rq_um <= 0.0 {
                    return 0.0;
                }
                let x = skin_depth_m / (2.0 * rq_um * 1.0e-6);
                let xp = x.powf(1.6);
                if xp > 700.0 {
                    return 0.0;
                }
                // d/drq [exp(-x^1.6)] = exp(-x^1.6) * (-1.6 * x^0.6) * (-x / rq_um)
                (-xp).exp() * 1.6 * xp / rq_um
            }
            Self::HuraySnowball {
                snowball_radius_um,
                surface_ratio,
            } => {
                if snowball_radius_um <= 0.0 || surface_ratio <= 0.0 {
                    return 0.0;
                }
                let a = snowball_radius_um * 1.0e-6;
                let u = skin_depth_m / a;
                let denom = 1.0 + u + 0.5 * u * u;
                // d(denom)/da = -(u + u^2) / a
                // dK/da_um = 1.5 * surface_ratio * (u + u^2) / (snowball_radius_um * denom^2)
                1.5 * surface_ratio * (u + u * u) / (snowball_radius_um * denom * denom)
            }
        }
    }
}

/// Classical electromagnetic skin depth $\delta(f) = \sqrt{2 / (\omega \mu_0 \sigma)}$ in meters.
/// Returns `f64::INFINITY` when `freq_hz <= 0.0` or `sigma_s_per_m <= 0.0`.
#[must_use]
pub fn skin_depth_m(freq_hz: f64, sigma_s_per_m: f64) -> f64 {
    if freq_hz <= 0.0 || sigma_s_per_m <= 0.0 {
        return f64::INFINITY;
    }
    let omega = TWO_PI * freq_hz;
    (2.0 / (omega * MU0 * sigma_s_per_m)).sqrt()
}

/// Evaluates complex internal surface impedance $Z_s(\omega)$ ($\Omega/\square$) of a planar
/// conductor of thickness `thickness_m` and conductivity `sigma_s_per_m`, including surface
/// roughness.
///
/// Uses the exact 1D eddy-current diffusion formula:
/// - `Symmetric`: $Z_s(\omega) = \frac{\gamma}{2\sigma}\coth(\gamma t / 2)$, with DC limit
///   $1/(\sigma t) + j\omega \mu_0 t / 12$ and high-frequency limit $\frac{1+j}{2\sigma\delta}$.
/// - `OneSided`: $Z_s(\omega) = \frac{\gamma}{\sigma}\coth(\gamma t)$, with DC limit
///   $1/(\sigma t) + j\omega \mu_0 t / 3$ and high-frequency limit $\frac{1+j}{\sigma\delta}$.
#[must_use]
pub fn surface_impedance(
    freq_hz: f64,
    sigma_s_per_m: f64,
    thickness_m: f64,
    roughness: RoughnessModel,
    excitation: SheetExcitation,
) -> Complex64 {
    if sigma_s_per_m <= 0.0 || thickness_m <= 0.0 {
        return Complex64::new(0.0, 0.0);
    }
    let r_dc = 1.0 / (sigma_s_per_m * thickness_m);
    if freq_hz <= 0.0 {
        return Complex64::new(r_dc, 0.0);
    }
    let delta = skin_depth_m(freq_hz, sigma_s_per_m);
    let omega = TWO_PI * freq_hz;
    let z_smooth = match excitation {
        SheetExcitation::Symmetric => {
            let half_ratio = 0.5 * thickness_m / delta;
            if half_ratio < 1.0e-3 {
                // Exact Taylor series: (z/2) coth(z/2) = 1 + z^2/12 - z^4/720
                // where z = (1+j)*t/delta, so z^2 = 2j*(t/delta)^2 = j*omega*mu0*sigma*t^2.
                let x = omega * MU0 * sigma_s_per_m * thickness_m * thickness_m;
                let re = r_dc * (1.0 + (x * x) / 720.0);
                let im = r_dc * (x / 12.0);
                Complex64::new(re, im)
            } else if half_ratio > 30.0 {
                // coth(half_ratio*(1+j)) == 1 to machine precision.
                let rs = 1.0 / (2.0 * sigma_s_per_m * delta);
                Complex64::new(rs, rs)
            } else {
                let u = Complex64::new(half_ratio, half_ratio);
                let coth_u = u.cosh() / u.sinh();
                Complex64::new(r_dc, 0.0) * u * coth_u
            }
        }
        SheetExcitation::OneSided => {
            let ratio = thickness_m / delta;
            if ratio < 1.0e-3 {
                let x = omega * MU0 * sigma_s_per_m * thickness_m * thickness_m;
                let re = r_dc * (1.0 + (x * x) / 45.0);
                let im = r_dc * (x / 3.0);
                Complex64::new(re, im)
            } else if ratio > 30.0 {
                let rs = 1.0 / (sigma_s_per_m * delta);
                Complex64::new(rs, rs)
            } else {
                let u = Complex64::new(ratio, ratio);
                let coth_u = u.cosh() / u.sinh();
                Complex64::new(r_dc, 0.0) * u * coth_u
            }
        }
    };

    let k_rough = roughness.factor(delta);
    // Causal surface roughness multiplies complex skin-effect impedance Z_s = R_s + j X_s
    // (equivalent to sigma_eff = sigma / K^2 in the skin-depth regime; approaches 1.0 at DC).
    z_smooth * k_rough
}

/// Exact analytical derivative $\partial Z_s / \partial R_q$ (Ohm/sq per micrometer).
#[must_use]
pub fn d_surface_impedance_d_rq_um(
    freq_hz: f64,
    sigma_s_per_m: f64,
    thickness_m: f64,
    roughness: RoughnessModel,
    excitation: SheetExcitation,
) -> Complex64 {
    if freq_hz <= 0.0 || sigma_s_per_m <= 0.0 || thickness_m <= 0.0 {
        return Complex64::new(0.0, 0.0);
    }
    let delta = skin_depth_m(freq_hz, sigma_s_per_m);
    let z_smooth = surface_impedance(
        freq_hz,
        sigma_s_per_m,
        thickness_m,
        RoughnessModel::Smooth,
        excitation,
    );
    let dk = roughness.d_factor_d_rq_um(delta);
    z_smooth * dk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_impedance_matches_dc_and_high_frequency_asymptotes() {
        let sigma = 5.8e7; // copper S/m
        let t = 35.0e-6; // 1 oz copper
        let r_dc = 1.0 / (sigma * t);

        // DC limit
        let z_dc = surface_impedance(
            0.0,
            sigma,
            t,
            RoughnessModel::Smooth,
            SheetExcitation::Symmetric,
        );
        assert!((z_dc.re - r_dc).abs() < 1.0e-15);
        assert_eq!(z_dc.im, 0.0);

        // Low-frequency Taylor limit (1 kHz, delta >> t)
        let f_lo = 1.0e3;
        let z_lo = surface_impedance(
            f_lo,
            sigma,
            t,
            RoughnessModel::Smooth,
            SheetExcitation::Symmetric,
        );
        assert!((z_lo.re - r_dc).abs() / r_dc < 1.0e-9);
        let l_int_dc = MU0 * t / 12.0;
        let im_expected = TWO_PI * f_lo * l_int_dc;
        assert!((z_lo.im - im_expected).abs() / im_expected < 1.0e-6);

        // High-frequency skin limit (100 GHz, delta << t)
        let f_hi = 100.0e9;
        let delta = skin_depth_m(f_hi, sigma);
        let z_hi = surface_impedance(
            f_hi,
            sigma,
            t,
            RoughnessModel::Smooth,
            SheetExcitation::Symmetric,
        );
        let rs_sym = 1.0 / (2.0 * sigma * delta);
        assert!((z_hi.re - rs_sym).abs() / rs_sym < 1.0e-9);
        assert!((z_hi.im - rs_sym).abs() / rs_sym < 1.0e-9);
    }

    #[test]
    fn huray_and_hammerstad_roughness_asymptotes_and_derivatives() {
        let huray = RoughnessModel::HuraySnowball {
            snowball_radius_um: 0.5,
            surface_ratio: 2.0,
        };
        // DC asymptote: K -> 1.0
        assert!((huray.factor(f64::INFINITY) - 1.0).abs() < 1.0e-15);
        assert!((huray.factor(1.0) - 1.0).abs() < 1.0e-9);
        // High-frequency asymptote (delta -> 0): K -> 1 + 1.5 * surface_ratio = 4.0
        assert!((huray.factor(1.0e-12) - 4.0).abs() < 1.0e-5);

        let hj = RoughnessModel::HammerstadJensen { rq_um: 1.0 };
        // DC asymptote: K -> 1.0
        assert!((hj.factor(1.0) - 1.0).abs() < 1.0e-9);
        // High-frequency asymptote: K -> 2.0
        assert!((hj.factor(1.0e-12) - 2.0).abs() < 1.0e-9);

        // Derivative accuracy vs central FD
        let sigma = 5.8e7;
        let t = 35.0e-6;
        let f = 28.0e9;
        // A central difference balances O(h²) truncation and O(epsilon/h)
        // cancellation at a step near the cube root of machine epsilon.
        let h = f64::EPSILON.cbrt();

        let zp = surface_impedance(
            f,
            sigma,
            t,
            RoughnessModel::HuraySnowball {
                snowball_radius_um: 0.5 + h,
                surface_ratio: 2.0,
            },
            SheetExcitation::Symmetric,
        );
        let zm = surface_impedance(
            f,
            sigma,
            t,
            RoughnessModel::HuraySnowball {
                snowball_radius_um: 0.5 - h,
                surface_ratio: 2.0,
            },
            SheetExcitation::Symmetric,
        );
        let fd = (zp - zm) / (2.0 * h);
        let ana = d_surface_impedance_d_rq_um(f, sigma, t, huray, SheetExcitation::Symmetric);
        assert!((fd - ana).norm() / ana.norm() < 1.0e-8);

        let z_hjp = surface_impedance(
            f,
            sigma,
            t,
            RoughnessModel::HammerstadJensen { rq_um: 1.0 + h },
            SheetExcitation::Symmetric,
        );
        let z_hjm = surface_impedance(
            f,
            sigma,
            t,
            RoughnessModel::HammerstadJensen { rq_um: 1.0 - h },
            SheetExcitation::Symmetric,
        );
        let fd_hj = (z_hjp - z_hjm) / (2.0 * h);
        let ana_hj = d_surface_impedance_d_rq_um(f, sigma, t, hj, SheetExcitation::Symmetric);
        assert!((fd_hj - ana_hj).norm() / ana_hj.norm() < 1.0e-8);
    }
}
