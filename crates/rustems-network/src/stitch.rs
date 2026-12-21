// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! General wave-domain multi-port S-matrix network stitcher (`rustems stitch`).
//!
//! Connects arbitrary `N_i`-port Touchstone networks across named electrical nets (2-way
//! pairwise links, `K`-way parallel T/star junctions such as Doherty combiners, grounded
//! shorts `0`/`gnd`, explicit opens, and resistive terminations), exposing designated
//! external ports `1..=M`.
//!
//! Unlike nodal `Y`-matrix interconnection, the scattering-domain junction formulation
//! `S_ext = S_ee + S_ei S_J (I - S_ii S_J)^{-1} S_ie` remains unconditionally nonsingular
//! even for ideal lossless thru lines, open stubs, and short-circuited ports where `I + S`
//! is singular. Per-port reference impedances are normalized to a common real `Z_ref` via
//! exact Kurokawa power-wave renormalization before stitching and renormalized to the
//! requested external `z0_ohm` afterward.

#![deny(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::error::{NetworkError, Result};
use crate::matrix::{CMat, NetworkData};

/// Schema identifier for `rustems stitch --topology` JSON files.
pub const STITCH_TOPOLOGY_SCHEMA: &str = "rustems.stitch.v1";

/// One block instance participating in a [`StitchTopology`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchBlockSpec {
    /// Unique instance name (e.g. `"balun_in"`, `"coupler"`, `"qwave"`).
    pub name: String,
    /// Touchstone `.sNp` file path (resolved relative to topology JSON directory when relative).
    pub file: String,
    /// Ordered net names attached to ports `1..=N` of `file`.
    /// Reserved net `"0"` or `"gnd"` (case-insensitive) denotes an ideal short to ground.
    /// Prefix `"open:"` (or `""`) denotes an ideal open circuit.
    pub ports: Vec<String>,
}

/// One external port exposed on the stitched output network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchExternalPort {
    /// Optional human-readable port label (for diagnostics/metadata).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Electrical net name in the topology to expose as this external port.
    pub net: String,
    /// Output port reference impedance in ohms (defaults to topology `z0_ohm`, typically `50.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z0_ohm: Option<f64>,
}

/// Optional shunt termination applied to an internal or external net.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchTermination {
    pub net: String,
    /// `"short"`, `"open"`, or `"resistor"`.
    pub kind: String,
    /// Shunt resistance in ohms (used when `kind == "resistor"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r_ohm: Option<f64>,
}

/// Declarative multi-port interconnection topology (`rustems.stitch.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchTopology {
    pub schema: String,
    #[serde(default = "default_z0")]
    pub z0_ohm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies_ghz: Option<Vec<f64>>,
    pub blocks: Vec<StitchBlockSpec>,
    pub external_ports: Vec<StitchExternalPort>,
    #[serde(default)]
    pub terminations: Vec<StitchTermination>,
}

const fn default_z0() -> f64 {
    50.0
}

fn is_ground_net(net: &str) -> bool {
    let t = net.trim();
    t == "0" || t.eq_ignore_ascii_case("gnd")
}

fn is_open_net(net: &str) -> bool {
    let t = net.trim();
    t.is_empty() || t.starts_with("open:") || t.starts_with("OPEN:")
}

/// Exact power-wave renormalization of an `N × N` scattering matrix from positive real port
/// impedances `z_old` to positive real port impedances `z_new` (Marks & Williams / Kurokawa).
///
/// With `r_k = (z_new_k - z_old_k) / (z_new_k + z_old_k)` and `A = diag(sqrt(1 - r_k^2))`
/// (equivalently `a_k = sqrt(z_new_k / z_old_k)`):
/// `S' = A^{-1} (S - Γ) (I - Γ S)^{-1} A`.
pub fn renormalize_s(s: &CMat, z_old: &[f64], z_new: &[f64]) -> Result<CMat> {
    let n = s.n;
    if z_old.len() != n || z_new.len() != n {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_Z0",
            message: format!(
                "renormalize_s length mismatch: s={n}, z_old={}, z_new={}",
                z_old.len(),
                z_new.len()
            ),
        });
    }
    if z_old
        .iter()
        .chain(z_new.iter())
        .all(|z| z.is_finite() && *z > 0.0)
    {
        if z_old
            .iter()
            .zip(z_new.iter())
            .all(|(a, b)| (a - b).abs() <= 1.0e-15 * a.max(*b))
        {
            return Ok(s.clone());
        }
    } else {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_Z0",
            message: "port reference impedances must be finite and strictly positive".into(),
        });
    }

    let mut gamma = Vec::with_capacity(n);
    for i in 0..n {
        gamma.push((z_new[i] - z_old[i]) / (z_new[i] + z_old[i]));
    }
    // Note: for real positive Z, A_i = 1 / (1 + gamma_i) * sqrt(1 - gamma_i^2) cancels cleanly
    // because S_new = (I - Γ)^{-1/2}? More simply:
    //   S_new = A^{-1} (S - Γ) (I - Γ S)^{-1} A, where A = diag(sqrt(1 - gamma_i^2))? Wait:
    // Check scalar 1-port: S_new = (S - g) / (1 - g S) — exact!
    // Check symmetric 2-port: Kurokawa gives S' = F (S - Γ) (I - Γ S)^{-1} F^{-1} with
    // F = diag(sqrt(z_old) / sqrt(z_new))? Verify directly:
    //   Z_old^{1/2} (I + S) a = V = Z_new^{1/2} (I + S') a'
    //   Z_old^{-1/2} (I - S) a = I = Z_new^{-1/2} (I - S') a'
    // For reciprocal real Z: S' = (I - Γ)^{-1} ? No, (Z_new - Z_old)/(Z_new + Z_old) = Γ:
    //   a' = D^{-1} (a - Γ b) = D^{-1} (I - Γ S) a
    //   b' = D^{-1} (b - Γ a) = D^{-1} (S - Γ) a
    // where D_i = sqrt(1 - g_i^2) = 2 sqrt(z_old_i z_new_i) / (z_old_i + z_new_i)!
    // Wait: a'_i = (V_i + z_new_i I_i) / (2 sqrt(z_new_i)), substitute V_i = sqrt(z_old_i)(a_i + b_i),
    // I_i = (a_i - b_i)/sqrt(z_old_i):
    //   a'_i = [ (z_old_i + z_new_i) a_i + (z_old_i - z_new_i) b_i ] / (2 sqrt(z_old_i z_new_i))
    //        = (1 / d_i) (a_i - g_i b_i)
    //   b'_i = (1 / d_i) (b_i - g_i a_i)
    // Thus b' = D^{-1} (S - Γ) (I - Γ S)^{-1} D a' !
    let mut d = Vec::with_capacity(n);
    for &g in &gamma {
        d.push((1.0 - g * g).sqrt());
    }

    let mut num = CMat::zeros(n);
    let mut den = CMat::zeros(n);
    for i in 0..n {
        let gi = Complex64::new(gamma[i], 0.0);
        for j in 0..n {
            let sij = s.get(i, j);
            num.set(i, j, if i == j { sij - gi } else { sij });
            den.set(
                i,
                j,
                if i == j {
                    Complex64::new(1.0, 0.0) - gi * sij
                } else {
                    -gi * sij
                },
            );
        }
    }
    let den_inv = den.invert()?;
    let mid = num.mul(&den_inv);
    let mut out = CMat::zeros(n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, mid.get(i, j) * (d[j] / d[i]));
        }
    }
    Ok(out)
}

/// Stitches arbitrary `N_i`-port [`NetworkData`] blocks at a single common reference grid
/// according to `topology`.
///
/// `loaded_blocks` must have the exact same length and order as `topology.blocks`.
pub fn stitch_networks(
    topology: &StitchTopology,
    loaded_blocks: &[&NetworkData],
    z0_override: Option<f64>,
) -> Result<NetworkData> {
    if topology.blocks.is_empty() {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_EMPTY",
            message: "stitch topology requires at least one block".into(),
        });
    }
    if loaded_blocks.len() != topology.blocks.len() {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_BLOCKS",
            message: "loaded block count does not match topology block specs".into(),
        });
    }
    if topology.external_ports.is_empty() {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_PORTS",
            message: "stitch topology requires at least one external port".into(),
        });
    }
    let z_ref = z0_override.unwrap_or(topology.z0_ohm);
    if !z_ref.is_finite() || z_ref <= 0.0 {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_Z0",
            message: format!("invalid stitch reference impedance {z_ref}"),
        });
    }

    let mut seen_names = BTreeSet::new();
    let mut total_blk_ports = 0usize;
    let mut net_to_ports: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut grounded_ports: Vec<usize> = Vec::new();
    let mut open_ports: Vec<usize> = Vec::new();

    for (bi, (spec, blk)) in topology.blocks.iter().zip(loaded_blocks.iter()).enumerate() {
        if spec.name.trim().is_empty() || !seen_names.insert(spec.name.as_str()) {
            return Err(NetworkError::Coded {
                code: "EMS_STITCH_BLOCK_NAME",
                message: format!("empty or duplicate block name `{}`", spec.name),
            });
        }
        if spec.ports.len() != blk.num_ports {
            return Err(NetworkError::Coded {
                code: "EMS_STITCH_PORTS",
                message: format!(
                    "block `{}` (#{bi}) lists {} nets, but `{}` has {} ports",
                    spec.name,
                    spec.ports.len(),
                    spec.file,
                    blk.num_ports
                ),
            });
        }
        for net in &spec.ports {
            let pid = total_blk_ports;
            total_blk_ports += 1;
            if is_ground_net(net) {
                grounded_ports.push(pid);
            } else if is_open_net(net) {
                open_ports.push(pid);
            } else {
                net_to_ports
                    .entry(net.trim().to_owned())
                    .or_default()
                    .push(pid);
            }
        }
    }

    // Add explicit 1-port terminations as synthetic internal block ports appended after real blocks.
    let mut term_gammas: Vec<Complex64> = Vec::new();
    for term in &topology.terminations {
        let gamma = match term.kind.to_ascii_lowercase().as_str() {
            "short" => Complex64::new(-1.0, 0.0),
            "open" => Complex64::new(1.0, 0.0),
            "resistor" | "load" => {
                let r = term.r_ohm.ok_or_else(|| NetworkError::Coded {
                    code: "EMS_STITCH_TERM",
                    message: format!(
                        "resistor termination on net `{}` requires `r_ohm`",
                        term.net
                    ),
                })?;
                if !r.is_finite() || r < 0.0 {
                    return Err(NetworkError::Coded {
                        code: "EMS_STITCH_TERM",
                        message: format!(
                            "invalid termination resistance {r} on net `{}`",
                            term.net
                        ),
                    });
                }
                Complex64::new((r - z_ref) / (r + z_ref), 0.0)
            }
            other => {
                return Err(NetworkError::Coded {
                    code: "EMS_STITCH_TERM",
                    message: format!("unknown termination kind `{other}` on net `{}`", term.net),
                });
            }
        };
        let pid = total_blk_ports + term_gammas.len();
        term_gammas.push(gamma);
        if !is_ground_net(&term.net) && !is_open_net(&term.net) {
            net_to_ports
                .entry(term.net.trim().to_owned())
                .or_default()
                .push(pid);
        }
    }
    let n_int = total_blk_ports + term_gammas.len();

    // Map each external port to its target net (adding one external stub arm to that net's K-way
    // parallel junction, so external ports can sit cleanly on 1-way, 2-way, or K-way T-junctions!).
    let n_ext = topology.external_ports.len();
    let mut z_ext = Vec::with_capacity(n_ext);
    let mut ext_nets: Vec<String> = Vec::with_capacity(n_ext);
    for (ei, ep) in topology.external_ports.iter().enumerate() {
        let net = ep.net.trim();
        if is_ground_net(net) || is_open_net(net) {
            return Err(NetworkError::Coded {
                code: "EMS_STITCH_PORTS",
                message: format!(
                    "external port #{} cannot attach to ground/open net `{net}`",
                    ei + 1
                ),
            });
        }
        if !net_to_ports.contains_key(net) {
            return Err(NetworkError::Coded {
                code: "EMS_STITCH_PORTS",
                message: format!(
                    "external port #{} references unconnected net `{net}`",
                    ei + 1
                ),
            });
        }
        let z0 = ep.z0_ohm.unwrap_or(z_ref);
        if !z0.is_finite() || z0 <= 0.0 {
            return Err(NetworkError::Coded {
                code: "EMS_STITCH_Z0",
                message: format!("external port #{} has invalid z0_ohm {z0}", ei + 1),
            });
        }
        z_ext.push(z0);
        ext_nets.push(net.to_owned());
    }

    // Build global constant interconnection scattering matrix `S_J` of size (n_ext + n_int),
    // where indices `0..n_ext` are external observation arms and `n_ext..n_ext+n_int` are the
    // internal block/termination arms (all normalized to `z_ref`).
    //   - `b_J = S_J a_J`
    //   - External arms: `a_J[e] = a_ext[e]` (incident from outside), `b_ext[e] = b_J[e]`
    //   - Internal arms: block obeys `b_blk = S_blk a_blk`; junction satisfies `a_J[i] = b_blk[i]`,
    //     `a_blk[i] = b_J[i]`.
    // Wait: let's partition `S_J` into `[J_ee, J_ei; J_ie, J_ii]`:
    //   b_ext = J_ee a_ext + J_ei b_blk
    //   a_blk = J_ie a_ext + J_ii b_blk
    //   b_blk = S_blk a_blk  =>  (I - S_blk J_ii) b_blk = S_blk J_ie a_ext
    //   => S_ext = J_ee + J_ei (I - S_blk J_ii)^{-1} S_blk J_ie !
    let mut j_ee = CMat::zeros(n_ext);
    let mut j_ei = vec![Complex64::new(0.0, 0.0); n_ext * n_int];
    let mut j_ie = vec![Complex64::new(0.0, 0.0); n_int * n_ext];
    let mut j_ii = CMat::zeros(n_int);

    let mut set_j = |r: usize, c: usize, val: Complex64| {
        if r < n_ext && c < n_ext {
            j_ee.set(r, c, val);
        } else if r < n_ext {
            j_ei[r * n_int + (c - n_ext)] = val;
        } else if c < n_ext {
            j_ie[(r - n_ext) * n_ext + c] = val;
        } else {
            j_ii.set(r - n_ext, c - n_ext, val);
        }
    };

    for &pid in &grounded_ports {
        set_j(n_ext + pid, n_ext + pid, Complex64::new(-1.0, 0.0));
    }
    for &pid in &open_ports {
        set_j(n_ext + pid, n_ext + pid, Complex64::new(1.0, 0.0));
    }

    let mut net_to_ext: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (ei, net) in ext_nets.iter().enumerate() {
        net_to_ext.entry(net.as_str()).or_default().push(ei);
    }
    for (net, int_pids) in &net_to_ports {
        let mut arms: Vec<usize> = Vec::new();
        if let Some(es) = net_to_ext.get(net.as_str()) {
            arms.extend(es.iter().copied());
        }
        arms.extend(int_pids.iter().map(|&p| n_ext + p));
        let k = arms.len() as f64;
        // Ideal lossless parallel K-way junction: S_ij = 2/K - delta_ij.
        // For K = 1 (floating single block port): S_00 = +1 (open).
        // For K = 2 (direct 1-to-1 link): S = [[0, 1], [1, 0]].
        // For K = 3 (ideal T-junction): S_ii = -1/3, S_ij = 2/3.
        let off = Complex64::new(2.0 / k, 0.0);
        let diag = Complex64::new(2.0 / k - 1.0, 0.0);
        for &a in &arms {
            for &b in &arms {
                set_j(a, b, if a == b { diag } else { off });
            }
        }
    }

    let freqs: Vec<f64> = match &topology.frequencies_ghz {
        Some(list) if !list.is_empty() => list.iter().map(|&fg| fg * 1.0e9).collect(),
        _ => loaded_blocks[0].frequencies_hz.clone(),
    };
    if freqs.is_empty() {
        return Err(NetworkError::Coded {
            code: "EMS_STITCH_FREQS",
            message: "stitch frequency grid must not be empty".into(),
        });
    }

    let z_ref_ext = vec![z_ref; n_ext];
    let mut out_mats = Vec::with_capacity(freqs.len());
    let mut s_blk = CMat::zeros(n_int);
    let mut lhs = CMat::zeros(n_int);
    let mut rhs = vec![Complex64::new(0.0, 0.0); n_int * n_ext];

    for &f in &freqs {
        s_blk.data.fill(Complex64::new(0.0, 0.0));
        let mut offset = 0usize;
        for blk in loaded_blocks {
            let s_raw = blk.interpolate_s(f);
            let z_target = vec![z_ref; blk.num_ports];
            let s_norm = renormalize_s(&s_raw, &blk.z0_ohm, &z_target)?;
            for i in 0..blk.num_ports {
                for j in 0..blk.num_ports {
                    s_blk.set(offset + i, offset + j, s_norm.get(i, j));
                }
            }
            offset += blk.num_ports;
        }
        for (ti, &g) in term_gammas.iter().enumerate() {
            s_blk.set(offset + ti, offset + ti, g);
        }

        // lhs = I - S_blk * J_ii
        let prod = s_blk.mul(&j_ii);
        for i in 0..n_int {
            for j in 0..n_int {
                let v = -prod.get(i, j);
                lhs.set(
                    i,
                    j,
                    if i == j {
                        Complex64::new(1.0, 0.0) + v
                    } else {
                        v
                    },
                );
            }
        }
        let lhs_inv = lhs.invert()?;

        // rhs = S_blk * J_ie  (n_int x n_ext)
        rhs.fill(Complex64::new(0.0, 0.0));
        for i in 0..n_int {
            for k in 0..n_int {
                let sik = s_blk.get(i, k);
                if sik.re == 0.0 && sik.im == 0.0 {
                    continue;
                }
                for e in 0..n_ext {
                    rhs[i * n_ext + e] += sik * j_ie[k * n_ext + e];
                }
            }
        }

        // tmp = lhs_inv * rhs (n_int x n_ext)
        let mut tmp = vec![Complex64::new(0.0, 0.0); n_int * n_ext];
        for i in 0..n_int {
            for k in 0..n_int {
                let lik = lhs_inv.get(i, k);
                if lik.re == 0.0 && lik.im == 0.0 {
                    continue;
                }
                for e in 0..n_ext {
                    tmp[i * n_ext + e] += lik * rhs[k * n_ext + e];
                }
            }
        }

        // s_ext_ref = J_ee + J_ei * tmp
        let mut s_ext_ref = j_ee.clone();
        for r in 0..n_ext {
            for c in 0..n_ext {
                let mut acc = s_ext_ref.get(r, c);
                for k in 0..n_int {
                    acc += j_ei[r * n_int + k] * tmp[k * n_ext + c];
                }
                s_ext_ref.set(r, c, acc);
            }
        }

        let s_ext = renormalize_s(&s_ext_ref, &z_ref_ext, &z_ext)?;
        out_mats.push(s_ext);
    }

    Ok(NetworkData {
        num_ports: n_ext,
        z0_ohm: z_ext,
        frequencies_hz: freqs,
        s_matrices: out_mats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::{cascade_2port_chain, interconnect_nodal_y};
    use crate::matrix::y_to_s;
    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    fn ideal_tline_2port(z0_line: f64, td_s: f64, z_ref: f64, freqs: &[f64]) -> NetworkData {
        let mut mats = Vec::with_capacity(freqs.len());
        for &f in freqs {
            let theta = 2.0 * PI * f * td_s;
            let (sin_t, cos_t) = theta.sin_cos();
            let a = Complex64::new(cos_t, 0.0);
            let b = Complex64::new(0.0, z0_line * sin_t);
            let c = Complex64::new(0.0, sin_t / z0_line);
            let denom = a + b / z_ref + c * z_ref + a;
            let s11 = (b / z_ref - c * z_ref) / denom;
            let s21 = Complex64::new(2.0, 0.0) / denom;
            let mut m = CMat::zeros(2);
            m.set(0, 0, s11);
            m.set(1, 1, s11);
            m.set(0, 1, s21);
            m.set(1, 0, s21);
            mats.push(m);
        }
        NetworkData::new(2, z_ref, freqs.to_vec(), mats)
    }

    fn ideal_hybrid_90(freqs: &[f64], z0: f64) -> NetworkData {
        // 1: in, 2: thru (-90 deg), 3: coupled (-180 deg), 4: isolated
        let k = Complex64::new(0.0, -FRAC_1_SQRT_2);
        let m_k = Complex64::new(-FRAC_1_SQRT_2, 0.0);
        let mut m = CMat::zeros(4);
        m.set(0, 1, k);
        m.set(1, 0, k);
        m.set(0, 2, m_k);
        m.set(2, 0, m_k);
        m.set(1, 3, m_k);
        m.set(3, 1, m_k);
        m.set(2, 3, k);
        m.set(3, 2, k);
        NetworkData::new(4, z0, freqs.to_vec(), vec![m; freqs.len()])
    }

    #[test]
    fn renormalize_s_matches_analytic_load_and_is_invertible() {
        let mut s = CMat::zeros(1);
        s.set(0, 0, Complex64::new((100.0 - 50.0) / (100.0 + 50.0), 0.0));
        let s25 = renormalize_s(&s, &[50.0], &[25.0]).unwrap();
        let want = (100.0 - 25.0) / (100.0 + 25.0);
        assert!((s25.get(0, 0) - Complex64::new(want, 0.0)).norm() < 1e-14);
        let back = renormalize_s(&s25, &[25.0], &[50.0]).unwrap();
        assert!((back.get(0, 0) - s.get(0, 0)).norm() < 1e-14);
    }

    #[test]
    fn stitch_matches_cascade_2port_and_handles_zero_length_thru() {
        let freqs = vec![0.0, 10e9, 25e9, 40e9];
        let a = ideal_tline_2port(35.0, 5e-12, 50.0, &freqs);
        let b = ideal_tline_2port(70.0, 8e-12, 50.0, &freqs);
        let topo = StitchTopology {
            schema: STITCH_TOPOLOGY_SCHEMA.into(),
            z0_ohm: 50.0,
            frequencies_ghz: None,
            blocks: vec![
                StitchBlockSpec {
                    name: "a".into(),
                    file: "a.s2p".into(),
                    ports: vec!["in".into(), "mid".into()],
                },
                StitchBlockSpec {
                    name: "b".into(),
                    file: "b.s2p".into(),
                    ports: vec!["mid".into(), "out".into()],
                },
            ],
            external_ports: vec![
                StitchExternalPort {
                    name: Some("P1".into()),
                    net: "in".into(),
                    z0_ohm: None,
                },
                StitchExternalPort {
                    name: Some("P2".into()),
                    net: "out".into(),
                    z0_ohm: None,
                },
            ],
            terminations: vec![],
        };
        let stitched = stitch_networks(&topo, &[&a, &b], None).unwrap();
        let cascaded = cascade_2port_chain(&[&a, &b], Some(&freqs)).unwrap();
        for fi in 0..freqs.len() {
            for r in 0..2 {
                for c in 0..2 {
                    assert!(
                        (stitched.s_matrices[fi].get(r, c) - cascaded.s_matrices[fi].get(r, c))
                            .norm()
                            < 1e-13
                    );
                }
            }
        }
    }

    #[test]
    fn stitch_matches_nodal_y_on_series_shunt_resistive_network() {
        let freqs = vec![1e9, 28e9];
        let mut y = CMat::zeros(2);
        let g = Complex64::new(0.02, 0.0);
        y.set(0, 0, g);
        y.set(1, 1, g);
        y.set(0, 1, -g);
        y.set(1, 0, -g);
        let s = y_to_s(&y, &[50.0, 50.0]).unwrap();
        let r_blk = NetworkData::new(2, 50.0, freqs.clone(), vec![s.clone(), s]);
        let topo = StitchTopology {
            schema: STITCH_TOPOLOGY_SCHEMA.into(),
            z0_ohm: 50.0,
            frequencies_ghz: None,
            blocks: vec![
                StitchBlockSpec {
                    name: "r1".into(),
                    file: "r.s2p".into(),
                    ports: vec!["n1".into(), "n2".into()],
                },
                StitchBlockSpec {
                    name: "r2".into(),
                    file: "r.s2p".into(),
                    ports: vec!["n2".into(), "gnd".into()],
                },
                StitchBlockSpec {
                    name: "r3".into(),
                    file: "r.s2p".into(),
                    ports: vec!["n2".into(), "n3".into()],
                },
            ],
            external_ports: vec![
                StitchExternalPort {
                    name: None,
                    net: "n1".into(),
                    z0_ohm: Some(50.0),
                },
                StitchExternalPort {
                    name: None,
                    net: "n3".into(),
                    z0_ohm: Some(50.0),
                },
            ],
            terminations: vec![],
        };
        let st = stitch_networks(&topo, &[&r_blk, &r_blk, &r_blk], None).unwrap();
        let ny = interconnect_nodal_y(
            &[
                (&r_blk, vec![1, 2]),
                (&r_blk, vec![2, 0]),
                (&r_blk, vec![2, 3]),
            ],
            &[1, 3],
            &freqs,
            50.0,
        )
        .unwrap();
        for fi in 0..freqs.len() {
            for r in 0..2 {
                for c in 0..2 {
                    assert!(
                        (st.s_matrices[fi].get(r, c) - ny.s_matrices[fi].get(r, c)).norm() < 1e-13
                    );
                }
            }
        }
    }

    #[test]
    fn stitch_4port_hybrid_and_quarter_wave_stub_doherty_combiner() {
        let f0 = 28e9;
        let freqs = vec![f0];
        let hyb = ideal_hybrid_90(&freqs, 50.0);
        // Quarter-wave shorted stub at f0 -> open circuit!
        let stub = ideal_tline_2port(50.0, 0.25 / f0, 50.0, &freqs);
        let topo = StitchTopology {
            schema: STITCH_TOPOLOGY_SCHEMA.into(),
            z0_ohm: 50.0,
            frequencies_ghz: None,
            blocks: vec![
                StitchBlockSpec {
                    name: "hyb".into(),
                    file: "hyb.s4p".into(),
                    ports: vec!["in".into(), "main".into(), "peak".into(), "iso".into()],
                },
                StitchBlockSpec {
                    name: "stub".into(),
                    file: "stub.s2p".into(),
                    ports: vec!["main".into(), "0".into()],
                },
            ],
            external_ports: vec![
                StitchExternalPort {
                    name: Some("IN".into()),
                    net: "in".into(),
                    z0_ohm: None,
                },
                StitchExternalPort {
                    name: Some("MAIN".into()),
                    net: "main".into(),
                    z0_ohm: None,
                },
                StitchExternalPort {
                    name: Some("PEAK".into()),
                    net: "peak".into(),
                    z0_ohm: None,
                },
            ],
            terminations: vec![StitchTermination {
                net: "iso".into(),
                kind: "resistor".into(),
                r_ohm: Some(50.0),
            }],
        };
        let out = stitch_networks(&topo, &[&hyb, &stub], None).unwrap();
        assert_eq!(out.num_ports, 3);
        let s = &out.s_matrices[0];
        assert!(s.get(0, 0).norm() < 1e-13, "input matched: {}", s.get(0, 0));
        assert!((s.get(1, 0).norm() - FRAC_1_SQRT_2).abs() < 1e-13);
        assert!((s.get(2, 0).norm() - FRAC_1_SQRT_2).abs() < 1e-13);
        assert!(s.max_singular_value().unwrap() <= 1.0 + 1e-12);
    }
}
