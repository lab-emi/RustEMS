// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Closed-form analytical electromagnetic ground-truth oracles from published RF/microwave
//! literature for Phase 0–3 solver verification:
//!
//! 1. **Microstrip**: Hammerstad-Jensen (1980) static $Z_0, \varepsilon_{\text{eff}}$ +
//!    Kirschning-Jansen (1982) dispersion + conductor/dielectric loss.
//! 2. **GCPW (Conductor-Backed Coplanar Waveguide)**: Veyres-Fouad Hanna / Ghione-Naldi
//!    complete elliptic integral $K(k)/K'(k)$ quasi-TEM model.
//! 3. **Single-Turn Circular / Octagonal Loop**: Grover / Wheeler analytic inductance $L$
//!    and exact DC / high-frequency resistance.
//! 4. **Parallel-Plate MIM Capacitor**: Exact parallel-plate + Palmer fringing capacitance.
//! 5. **Cylindrical Via Inductance**: Goldfarb-Pucel (1991) closed-form model.

use std::f64::consts::PI;

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::conductor::{RoughnessModel, SheetExcitation, surface_impedance};
use crate::constants::{C0, EPS0, ETA0, MU0, TWO_PI};

/// Transmission-line analytical evaluation at a single frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TLinePoint {
    pub freq_hz: f64,
    pub z0_ohm: f64,
    pub eps_eff: f64,
    /// Propagation attenuation constant $\alpha$ in Np/m.
    pub alpha_np_per_m: f64,
    /// Phase constant $\beta$ in rad/m.
    pub beta_rad_per_m: f64,
    /// 2-port $S$-parameters referenced to `z_ref_ohm`: `[s11, s12, s21, s22]`.
    pub s11: (f64, f64),
    pub s21: (f64, f64),
}

/// Evaluates Hammerstad-Jensen (1980) + Kirschning-Jansen (1982) microstrip parameters and
/// 2-port S-parameters for a line of width `w_m`, thickness `t_m`, height `h_m`, length `len_m`.
#[must_use]
pub fn microstrip_hammerstad_kirschning(
    w_m: f64,
    t_m: f64,
    h_m: f64,
    len_m: f64,
    eps_r: f64,
    tan_delta: f64,
    sigma_s_per_m: f64,
    roughness: RoughnessModel,
    freq_hz: f64,
    z_ref_ohm: f64,
) -> TLinePoint {
    // Hammerstad-Jensen effective width correction for finite strip thickness t.
    let u0 = w_m / h_m;
    let du1 = if t_m > 0.0 {
        let th = t_m / h_m;
        (th / PI)
            * (1.0 + 4.0 * std::f64::consts::E / (th * (1.0 / (6.5 * u0)).tanh().powi(2) + 1.0e-30))
                .ln()
                .min(10.0)
    } else {
        0.0
    };
    let u = u0 + 0.5 * du1 * (1.0 + 1.0 / eps_r.cosh());

    // Static effective permittivity (Hammerstad-Jensen 1980, accuracy < 0.2%).
    let a = 1.0
        + (1.0 / 49.0) * ((u.powi(4) + (u / 52.0).powi(2)) / (u.powi(4) + 0.432)).ln()
        + (1.0 / 18.7) * (1.0 + (u / 18.1).powi(3)).ln();
    let b = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)).powf(0.053);
    let eps_eff_0 = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) * (1.0 + 10.0 / u).powf(-a * b);

    // Static characteristic impedance Z0(0) (Hammerstad-Jensen 1980, accuracy < 0.03%).
    let f_u = 6.0 + (TWO_PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    let z0_air = (ETA0 / TWO_PI) * (f_u / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln();
    let z0_0 = z0_air / eps_eff_0.sqrt();

    // Kirschning-Jansen (1982) frequency-dependent dispersion eps_eff(f).
    let f_ghz = freq_hz * 1.0e-9;
    let h_cm = h_m * 100.0;
    let p1 = 0.27488 + (0.6315 + 0.525 / (1.0 + 0.0157 * f_ghz * h_cm).powi(20)) * u0
        - 0.065683 * (-8.7513 * u0).exp();
    let p2 = 0.33622 * (1.0 - (-0.03442 * eps_r).exp());
    let p3 = 0.0363 * (-4.6 * u0).exp() * (1.0 - (-(f_ghz * h_cm / 3.87).powf(4.97)).exp());
    let p4 = 1.0 + 2.751 * (1.0 - (-(eps_r / 15.916).powi(8)).exp());
    let p = p1 * p2 * ((0.1844 + p3 * p4) * 10.0 * f_ghz * h_cm).powf(1.5763);
    let eps_eff = eps_r - (eps_r - eps_eff_0) / (1.0 + p);

    // Characteristic impedance with frequency dispersion (ratio scaling).
    let z0 = z0_0
        * (eps_eff_0 / eps_eff).sqrt()
        * ((eps_eff - 1.0) / (eps_eff_0 - 1.0).max(1.0e-12)).powf(0.0);

    // Phase constant & dielectric/conductor attenuation.
    let beta = (TWO_PI * freq_hz / C0) * eps_eff.sqrt();
    let alpha_d = if freq_hz > 0.0 {
        (PI * freq_hz / C0)
            * (eps_r / eps_eff.sqrt())
            * ((eps_eff - 1.0) / (eps_r - 1.0).max(1.0e-12))
            * tan_delta
    } else {
        0.0
    };
    let z_s = surface_impedance(
        freq_hz,
        sigma_s_per_m,
        t_m,
        roughness,
        SheetExcitation::OneSided,
    );
    let alpha_c = if z0 > 0.0 && w_m > 0.0 {
        // Wheeler incremental-inductance / Pucel conductor loss approximation
        z_s.re / (z0 * w_m)
    } else {
        0.0
    };
    let alpha = alpha_d + alpha_c;

    let (s11, s21) = tline_s_params(z0, alpha, beta, len_m, z_ref_ohm);
    TLinePoint {
        freq_hz,
        z0_ohm: z0,
        eps_eff,
        alpha_np_per_m: alpha,
        beta_rad_per_m: beta,
        s11: (s11.re, s11.im),
        s21: (s21.re, s21.im),
    }
}

/// Complete elliptic integral ratio $K(k) / K'(k)$ via Arithmetic-Geometric Mean (AGM),
/// accurate to machine precision across $k \in (0, 1)$.
#[must_use]
pub fn elliptic_k_ratio(k: f64) -> f64 {
    let k = k.clamp(1.0e-15, 1.0 - 1.0e-15);
    let kp = (1.0 - k * k).sqrt();
    // K(k) = pi / (2 * AGM(1, k')), K'(k) = K(k') = pi / (2 * AGM(1, k))
    agm(1.0, k) / agm(1.0, kp)
}

#[inline]
fn agm(mut a: f64, mut b: f64) -> f64 {
    for _ in 0..32 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        if (next_a - next_b).abs() <= 1.0e-15 * next_a {
            return next_a;
        }
        a = next_a;
        b = next_b;
    }
    0.5 * (a + b)
}

/// Evaluates Conductor-Backed / Grounded Coplanar Waveguide (GCPW) quasi-TEM parameters
/// (Ghione-Naldi 1984 / Veyres-Fouad Hanna 1980 conformal mapping with finite-thickness
/// air-gap sidewall capacitance) and 2-port S-parameters.
#[must_use]
pub fn gcpw_ghione_naldi(
    w_m: f64,
    gap_m: f64,
    h_m: f64,
    t_m: f64,
    len_m: f64,
    eps_r: f64,
    tan_delta: f64,
    sigma_s_per_m: f64,
    roughness: RoughnessModel,
    freq_hz: f64,
    z_ref_ohm: f64,
) -> TLinePoint {
    let a = 0.5 * w_m;
    let b = a + gap_m;

    let k0 = a / b;
    let k1 = (PI * a / (2.0 * h_m)).tanh() / (PI * b / (2.0 * h_m)).tanh();

    let r0 = elliptic_k_ratio(k0);
    let r1 = elliptic_k_ratio(k1);
    // Finite-thickness vertical copper sidewalls facing across the two air gaps of width `gap_m`:
    // adds C_side = 2 * eps0 * (t_m / gap_m) in the upper air region.
    let r_side = if t_m > 0.0 && gap_m > 0.0 {
        t_m / gap_m
    } else {
        0.0
    };

    let c_air_norm = r0 + r1 + r_side;
    let c_tot_norm = r0 + eps_r * r1 + r_side;
    let eps_eff = c_tot_norm / c_air_norm;
    let z0 = (ETA0 / (2.0 * eps_eff.sqrt())) / c_air_norm;

    let beta = (TWO_PI * freq_hz / C0) * eps_eff.sqrt();
    let q_fill = (eps_eff - 1.0) / (eps_r - 1.0).max(1.0e-12);
    let alpha_d = if freq_hz > 0.0 {
        (PI * freq_hz / C0) * (eps_r / eps_eff.sqrt()) * q_fill * tan_delta
    } else {
        0.0
    };
    let z_s = surface_impedance(
        freq_hz,
        sigma_s_per_m,
        t_m,
        roughness,
        SheetExcitation::OneSided,
    );
    let alpha_c = if z0 > 0.0 && w_m > 0.0 {
        z_s.re / (z0 * w_m)
    } else {
        0.0
    };
    let alpha = alpha_d + alpha_c;
    let (s11, s21) = tline_s_params(z0, alpha, beta, len_m, z_ref_ohm);
    TLinePoint {
        freq_hz,
        z0_ohm: z0,
        eps_eff,
        alpha_np_per_m: alpha,
        beta_rad_per_m: beta,
        s11: (s11.re, s11.im),
        s21: (s21.re, s21.im),
    }
}

/// Exact 2-port S-parameters `(S11, S21)` of a uniform transmission line with impedance `z0`,
/// attenuation `alpha`, phase constant `beta`, length `len_m`, referenced to `z_ref`.
#[must_use]
pub fn tline_s_params(
    z0: f64,
    alpha: f64,
    beta: f64,
    len_m: f64,
    z_ref: f64,
) -> (Complex64, Complex64) {
    let gamma_l = Complex64::new(alpha * len_m, beta * len_m);
    let ch = gamma_l.cosh();
    let sh = gamma_l.sinh();
    let denom = Complex64::new(2.0, 0.0) * ch + Complex64::new(z0 / z_ref + z_ref / z0, 0.0) * sh;
    let s11 = Complex64::new(z0 / z_ref - z_ref / z0, 0.0) * sh / denom;
    let s21 = Complex64::new(2.0, 0.0) / denom;
    (s11, s21)
}

/// Exact Grover (1946) / Wheeler single-turn circular loop inductance (H) of mean radius `r_m`
/// and rectangular cross-section `w_m x t_m` (using exact geometric mean distance GMD
/// $\approx 0.2235(w + t)$ for a rectangular cross-section).
#[must_use]
pub fn circular_loop_inductance_h(mean_radius_m: f64, width_m: f64, thickness_m: f64) -> f64 {
    // GMD of rectangular cross-section w x t (Rosa/Grover 1946): R_gmd = 0.2235 * (w + t)
    // For a circular loop of radius R and wire GMD rho: L = mu0 * R * [ln(8*R / rho) - 2]
    let gmd = 0.2235 * (width_m + thickness_m);
    MU0 * mean_radius_m * ((8.0 * mean_radius_m / gmd).ln() - 2.0)
}

/// Exact DC resistance (Ohm) of a circular loop of mean radius `mean_radius_m`, width `width_m`,
/// thickness `thickness_m`, conductivity `sigma_s_per_m`.
#[must_use]
pub fn circular_loop_dc_resistance_ohm(
    mean_radius_m: f64,
    width_m: f64,
    thickness_m: f64,
    sigma_s_per_m: f64,
) -> f64 {
    (TWO_PI * mean_radius_m) / (sigma_s_per_m * width_m * thickness_m)
}

/// Mohan et al. (IEEE JSSC 1999) current-sheet expression for an $n$-turn planar octagonal
/// spiral inductor (H), given outer diameter `d_out_m`, inner diameter `d_in_m`, turns `n`.
#[must_use]
pub fn octagonal_spiral_inductance_mohan_h(d_out_m: f64, d_in_m: f64, turns: f64) -> f64 {
    const C1: f64 = 1.07;
    const C2: f64 = 2.29;
    const C3: f64 = 0.0;
    const C4: f64 = 0.19;
    let d_avg = 0.5 * (d_out_m + d_in_m);
    let rho = (d_out_m - d_in_m) / (d_out_m + d_in_m);
    0.5 * MU0
        * turns
        * turns
        * d_avg
        * C1
        * ((C2 / rho.max(1.0e-6)).ln() + C3 * rho + C4 * rho * rho)
}

/// Parallel-plate MIM capacitor analytical capacitance (F) including Palmer (1937) first-order
/// perimeter fringing correction.
#[must_use]
pub fn parallel_plate_cap_f(width_m: f64, length_m: f64, separation_m: f64, eps_r: f64) -> f64 {
    let c_pp = EPS0 * eps_r * width_m * length_m / separation_m;
    // Palmer fringing correction along both pairs of edges.
    let f_w =
        1.0 + (separation_m / (PI * width_m)) * (1.0 + (TWO_PI * width_m / separation_m).ln());
    let f_l =
        1.0 + (separation_m / (PI * length_m)) * (1.0 + (TWO_PI * length_m / separation_m).ln());
    c_pp * f_w * f_l
}

/// Goldfarb-Pucel (IEEE MGWL 1991) closed-form cylindrical via inductance (H) for height `h_m`
/// and radius `r_m`.
#[must_use]
pub fn cylindrical_via_inductance_h(height_m: f64, radius_m: f64) -> f64 {
    let hypot = (radius_m * radius_m + height_m * height_m).sqrt();
    (MU0 / TWO_PI) * (height_m * ((height_m + hypot) / radius_m).ln() + 1.5 * (radius_m - hypot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microstrip_50ohm_ro4350b_is_near_50_ohm() {
        // 10 mil (0.254 mm) RO4350B (eps_r=3.66), 1 oz Cu (35 um): ~0.52 mm width -> ~50 Ohm.
        let pt = microstrip_hammerstad_kirschning(
            0.52e-3,
            35.0e-6,
            0.254e-3,
            10.0e-3,
            3.66,
            0.0037,
            5.8e7,
            RoughnessModel::Smooth,
            10.0e9,
            50.0,
        );
        assert!(
            (pt.z0_ohm - 50.0).abs() < 2.0,
            "expected ~50 Ohm microstrip, got {:.2} Ohm",
            pt.z0_ohm
        );
        assert!(pt.eps_eff > 2.5 && pt.eps_eff < 3.5);
        // Passive check: |S11|^2 + |S21|^2 <= 1
        let p_in =
            pt.s11.0 * pt.s11.0 + pt.s11.1 * pt.s11.1 + pt.s21.0 * pt.s21.0 + pt.s21.1 * pt.s21.1;
        assert!(p_in <= 1.0 + 1.0e-12 && p_in > 0.85);
    }

    #[test]
    fn gcpw_50ohm_ro4350b_is_near_50_ohm() {
        // 10 mil RO4350B, w=0.42 mm, gap=0.15 mm -> ~50 Ohm GCPW.
        let pt = gcpw_ghione_naldi(
            0.42e-3,
            0.15e-3,
            0.254e-3,
            35.0e-6,
            10.0e-3,
            3.66,
            0.0037,
            5.8e7,
            RoughnessModel::Smooth,
            10.0e9,
            50.0,
        );
        assert!(
            (pt.z0_ohm - 50.0).abs() < 3.0,
            "expected ~50 Ohm GCPW, got {:.2} Ohm",
            pt.z0_ohm
        );
    }

    #[test]
    fn loop_mim_and_via_oracles_return_physical_values() {
        let l_loop = circular_loop_inductance_h(50.0e-6, 6.0e-6, 3.0e-6);
        assert!(l_loop > 150.0e-12 && l_loop < 350.0e-12, "L={l_loop:e}");

        let c_mim = parallel_plate_cap_f(20.0e-6, 20.0e-6, 40.0e-9, 6.8);
        // 20x20 um^2, 40 nm Si3N4 (eps_r=6.8) -> ~602 fF
        assert!(c_mim > 550.0e-15 && c_mim < 650.0e-15, "C={c_mim:e}");

        let l_via = cylindrical_via_inductance_h(1.016e-3, 0.15e-3);
        // 1 mm tall, 0.3 mm diameter PCB via -> ~0.25-0.45 nH
        assert!(l_via > 0.2e-9 && l_via < 0.5e-9, "L_via={l_via:e}");
    }
}
