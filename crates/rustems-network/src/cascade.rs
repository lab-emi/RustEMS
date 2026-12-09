// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Multi-port Redheffer star-product and nodal Y-matrix cascading engine (`rustems cascade`).
//!
//! Combines pre-characterized 3D Palace connector `.s2p` blocks, KiCad PCB `.sNp`,
//! 3D bondwire `.sNp`, and on-chip IC passive `.sNp` blocks with exact frequency alignment.

use num_complex::Complex64;

use crate::error::{NetworkError, Result};
use crate::matrix::{CMat, NetworkData, s_to_y, y_to_s};

/// Cascades two 2-port scattering matrices via the exact Redheffer star product
/// (`A.port2` connected to `B.port1`, assuming equal interface reference impedance).
pub fn redheffer_star_2port(a: &CMat, b: &CMat) -> Result<CMat> {
    if a.n != 2 || b.n != 2 {
        return Err(NetworkError::Coded {
            code: "EMS_CASCADE_PORTS",
            message: format!(
                "redheffer_star_2port requires 2-port matrices, got {} and {}",
                a.n, b.n
            ),
        });
    }
    let one = Complex64::new(1.0, 0.0);
    let denom = one - a.get(1, 1) * b.get(0, 0);
    if denom.norm() < 1.0e-15 {
        return Err(NetworkError::Coded {
            code: "EMS_CASCADE_SINGULAR",
            message: "singular interface reflection in Redheffer star product".into(),
        });
    }
    let inv = one / denom;
    let mut out = CMat::zeros(2);
    out.set(
        0,
        0,
        a.get(0, 0) + a.get(0, 1) * b.get(0, 0) * a.get(1, 0) * inv,
    );
    out.set(0, 1, a.get(0, 1) * b.get(0, 1) * inv);
    out.set(1, 0, b.get(1, 0) * a.get(1, 0) * inv);
    out.set(
        1,
        1,
        b.get(1, 1) + b.get(1, 0) * a.get(1, 1) * b.get(0, 1) * inv,
    );
    Ok(out)
}

/// Cascades a sequence of 2-port [`NetworkData`] blocks (e.g. Connector -> KiCad GCPW ->
/// Bondwire -> IC Passive -> Bondwire -> Connector) on the first block's frequency grid
/// (or an explicit frequency grid).
pub fn cascade_2port_chain(
    blocks: &[&NetworkData],
    frequencies_hz: Option<&[f64]>,
) -> Result<NetworkData> {
    if blocks.is_empty() {
        return Err(NetworkError::Coded {
            code: "EMS_CASCADE_EMPTY",
            message: "cascade requires at least one 2-port block".into(),
        });
    }
    for (i, b) in blocks.iter().enumerate() {
        if b.num_ports != 2 {
            return Err(NetworkError::Coded {
                code: "EMS_CASCADE_PORTS",
                message: format!(
                    "block {i} has {} ports; cascade_2port_chain requires 2-port blocks",
                    b.num_ports
                ),
            });
        }
    }
    let freqs: Vec<f64> = match frequencies_hz {
        Some(f) => f.to_vec(),
        None => blocks[0].frequencies_hz.clone(),
    };
    let z0_in = blocks[0].z0_ohm[0];
    let z0_out = blocks.last().expect("non-empty").z0_ohm[1];

    let mut out_mats = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let mut cur = blocks[0].interpolate_s(f);
        for blk in &blocks[1..] {
            let next = blk.interpolate_s(f);
            cur = redheffer_star_2port(&cur, &next)?;
        }
        out_mats.push(cur);
    }

    Ok(NetworkData {
        num_ports: 2,
        z0_ohm: vec![z0_in, z0_out],
        frequencies_hz: freqs,
        s_matrices: out_mats,
    })
}

/// General multi-port nodal Y-matrix Schur-complement interconnection:
/// connects arbitrary N-port blocks on shared electrical nodes (0 = ground, `1..=K` = nodes),
/// exposing the designated `external_nodes` as output ports `1..=M`.
pub fn interconnect_nodal_y(
    blocks: &[(&NetworkData, Vec<usize>)],
    external_nodes: &[usize],
    frequencies_hz: &[f64],
    z0_ext: f64,
) -> Result<NetworkData> {
    let max_node = blocks
        .iter()
        .flat_map(|(_, nodes)| nodes.iter().copied())
        .chain(external_nodes.iter().copied())
        .max()
        .unwrap_or(0);
    if max_node == 0 || external_nodes.is_empty() {
        return Err(NetworkError::Coded {
            code: "EMS_CASCADE_NODES",
            message: "nodal interconnect requires at least one non-ground external node".into(),
        });
    }

    // Partition active nodes [1..=max_node] into external (first) and internal (Schur eliminated).
    let mut ext_set = vec![false; max_node + 1];
    for &n in external_nodes {
        if n == 0 || n > max_node {
            return Err(NetworkError::Coded {
                code: "EMS_CASCADE_NODES",
                message: format!("invalid external node index {n}"),
            });
        }
        ext_set[n] = true;
    }
    let mut order: Vec<usize> = external_nodes.to_vec();
    for node in 1..=max_node {
        if !ext_set[node] {
            order.push(node);
        }
    }
    let mut node_to_idx = vec![usize::MAX; max_node + 1];
    for (idx, &node) in order.iter().enumerate() {
        node_to_idx[node] = idx;
    }

    let n_tot = order.len();
    let n_ext = external_nodes.len();
    let n_int = n_tot - n_ext;
    let z0_vec = vec![z0_ext; n_ext];

    let mut out_mats = Vec::with_capacity(frequencies_hz.len());
    for &f in frequencies_hz {
        let mut y_tot = CMat::zeros(n_tot);
        for &(blk, ref port_nodes) in blocks {
            if port_nodes.len() != blk.num_ports {
                return Err(NetworkError::Coded {
                    code: "EMS_CASCADE_PORTS",
                    message: "block port count mismatch in nodal interconnect".into(),
                });
            }
            let s = blk.interpolate_s(f);
            let y = s_to_y(&s, &blk.z0_ohm)?;
            for i in 0..blk.num_ports {
                let ni = port_nodes[i];
                if ni == 0 {
                    continue;
                }
                let ri = node_to_idx[ni];
                for j in 0..blk.num_ports {
                    let nj = port_nodes[j];
                    if nj == 0 {
                        continue;
                    }
                    let cj = node_to_idx[nj];
                    y_tot.set(ri, cj, y_tot.get(ri, cj) + y.get(i, j));
                }
            }
        }

        // Schur complement: Y_ext = Y_ee - Y_ei * Y_ii^{-1} * Y_ie
        let y_ext = if n_int == 0 {
            y_tot
        } else {
            let mut y_ii = CMat::zeros(n_int);
            for i in 0..n_int {
                for j in 0..n_int {
                    y_ii.set(i, j, y_tot.get(n_ext + i, n_ext + j));
                }
            }
            let y_ii_inv = y_ii.invert()?;
            let mut y_e = CMat::zeros(n_ext);
            for i in 0..n_ext {
                for j in 0..n_ext {
                    let mut corr = Complex64::new(0.0, 0.0);
                    for a in 0..n_int {
                        let yei = y_tot.get(i, n_ext + a);
                        for b in 0..n_int {
                            corr += yei * y_ii_inv.get(a, b) * y_tot.get(n_ext + b, j);
                        }
                    }
                    y_e.set(i, j, y_tot.get(i, j) - corr);
                }
            }
            y_e
        };
        out_mats.push(y_to_s(&y_ext, &z0_vec)?);
    }

    Ok(NetworkData {
        num_ports: n_ext,
        z0_ohm: z0_vec,
        frequencies_hz: frequencies_hz.to_vec(),
        s_matrices: out_mats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redheffer_and_nodal_y_cascades_agree_on_two_tline_halves() {
        let tau = 25.0e-12;
        let freqs = vec![1.0e9, 10.0e9, 28.0e9];
        let half_mats: Vec<CMat> = freqs
            .iter()
            .map(|&f| {
                let s21 = Complex64::from_polar(0.97, -2.0 * std::f64::consts::PI * f * tau);
                let mut m = CMat::zeros(2);
                m.set(0, 0, Complex64::new(0.05, -0.02));
                m.set(1, 1, Complex64::new(0.05, -0.02));
                m.set(0, 1, s21);
                m.set(1, 0, s21);
                m
            })
            .collect();
        let half = NetworkData::new(2, 50.0, freqs.clone(), half_mats);
        let c_star = cascade_2port_chain(&[&half, &half], None).expect("redheffer");
        let c_nodal = interconnect_nodal_y(
            &[(&half, vec![1, 2]), (&half, vec![2, 3])],
            &[1, 3],
            &freqs,
            50.0,
        )
        .expect("nodal Y");
        for fi in 0..freqs.len() {
            for i in 0..2 {
                for j in 0..2 {
                    assert!(
                        (c_star.s_matrices[fi].get(i, j) - c_nodal.s_matrices[fi].get(i, j)).norm()
                            < 1.0e-11
                    );
                }
            }
        }
    }
}
