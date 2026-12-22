// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors
#![deny(unsafe_code)]

//! Galvanic constraints for the zero-frequency limit of an EM sweep.

use rusteda_compute::device::DeviceChoice;
use rustems_geom::Scene;
use rustems_network::{CMat, NetworkData};

use crate::{Result, SolveConfig, SolverTier, build_peec_model, build_rwg_mpie_mesh, solve_scene};

/// Keep the same tier, conductors and mesh sizing as the RF sweep. Only the
/// explicit sample grid changes. A low-frequency solve avoids dividing by zero
/// in the potential kernel. Project out displacement current exactly below.
pub fn solve_dc_scattering(
    scene: &Scene,
    cfg: &SolveConfig,
    tier: SolverTier,
    device: DeviceChoice,
) -> Result<CMat> {
    let mut low = cfg.clone();
    low.tier = tier;
    low.sweep.adaptive_afs = false;
    low.sweep.explicit_freqs_hz = Some(vec![cfg.sweep.f_start_hz.clamp(1.0, 1e6)]);
    let network = solve_scene(scene, &low, device)?.network;
    let ports: Vec<_> = if tier == SolverTier::Peec || !scene.bondwires.is_empty() {
        let mesh = build_peec_model(scene, cfg)?;
        let ground = mesh.nodes.len();
        let mut islands = Islands::new(ground + 1);
        for b in &mesh.branches {
            islands.join(b.n_start, b.n_end.unwrap_or(ground));
        }
        let terminals = mesh
            .ports
            .iter()
            .map(|p| {
                (
                    islands.terminal(&p.pos_nodes, ground),
                    islands.terminal(&p.neg_nodes, ground),
                )
            })
            .collect::<Vec<_>>();
        islands.resolve(terminals)
    } else {
        let mesh = build_rwg_mpie_mesh(scene, cfg)?;
        let ground = mesh.cells.len();
        let mut islands = Islands::new(ground + 1);
        for b in &mesh.bases {
            islands.join(b.cell_plus, b.cell_minus);
        }
        for w in &mesh.wire_attachments {
            let a = islands.terminal(&w.cells_start, ground);
            let b = islands.terminal(&w.cells_end, ground);
            islands.join(a, b);
        }
        let terminals = mesh
            .ports
            .iter()
            .map(|p| {
                (
                    islands.terminal(&p.pos_cells, ground),
                    islands.terminal(&p.neg_cells, ground),
                )
            })
            .collect::<Vec<_>>();
        islands.resolve(terminals)
    };
    Ok(project_dc(&network, &ports))
}

/// Groups of nodes that metal joins.
pub(crate) struct Islands(Vec<usize>);
impl Islands {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    pub(crate) fn root(&mut self, mut a: usize) -> usize {
        while self.0[a] != a {
            self.0[a] = self.0[self.0[a]];
            a = self.0[a];
        }
        a
    }
    pub(crate) fn join(&mut self, a: usize, b: usize) {
        let a = self.root(a);
        let b = self.root(b);
        self.0[a.max(b)] = a.min(b);
    }
    // A later multi-cell contact can join components seen by earlier ports.
    fn resolve(&mut self, terminals: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        terminals
            .into_iter()
            .map(|(a, b)| (self.root(a), self.root(b)))
            .collect()
    }
    fn terminal(&mut self, ids: &[(usize, f64)], ground: usize) -> usize {
        let Some(&(a, _)) = ids.first() else {
            return ground;
        };
        for &(b, _) in &ids[1..] {
            self.join(a, b);
        }
        self.root(a)
    }
}

// A disconnected winding cannot source common-mode DC current. If C is the
// island/port incidence matrix, C Z0^(-1/2) (a-b) = 0. Project both sides
// of I-S onto its nullspace, preserving reciprocity and passivity. Do not
// couple separate signal islands merely because they share a reference.
fn project_dc(net: &NetworkData, ports: &[(usize, usize)]) -> CMat {
    let n = net.num_ports;
    let mut p = CMat::identity(n);
    let mut ids = ports.iter().flat_map(|&(a, b)| [a, b]).collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    for id in ids {
        let row: Vec<_> = ports
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| (f64::from(a == id) - f64::from(b == id)) / net.z0_ohm[i].sqrt())
            .collect();
        let v: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| p.get(i, j).re * row[j]).sum())
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>();
        if norm < 1e-24 {
            continue;
        }
        for i in 0..n {
            for j in 0..n {
                p.set(i, j, p.get(i, j) - v[i] * v[j] / norm);
            }
        }
    }
    let s = &net.s_matrices[0];
    let mut delta = CMat::identity(n);
    for i in 0..n {
        for j in 0..n {
            if ports[i].0 == ports[j].0 || ports[i].0 == ports[j].1 || ports[i].1 == ports[j].0 {
                delta.set(
                    i,
                    j,
                    delta.get(i, j) - 0.5 * (s.get(i, j).re + s.get(j, i).re),
                );
            }
        }
    }
    let mut dc = CMat::identity(n);
    let projected = p.mul(&delta).mul(&p);
    for i in 0..n {
        for j in i..n {
            let mut v = dc.get(i, j) - 0.5 * (projected.get(i, j) + projected.get(j, i));
            if v.re.abs() < 1e-14 {
                v.re = 0.0;
            }
            dc.set(i, j, v);
            dc.set(j, i, v);
        }
    }
    dc
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_windings_are_floating_even_with_a_shared_reference() {
        let mut s = CMat::zeros(4);
        for i in 0..4 {
            s.set(i, i, 0.01.into());
            s.set(i, i ^ 1, 0.989.into());
            s.set(i, i ^ 2, 0.0001.into());
        }
        let net = NetworkData::new(4, 50.0, vec![1e6], vec![s]);
        let dc = project_dc(&net, &[(1, 0), (1, 0), (2, 0), (2, 0)]);
        for i in 0..4 {
            assert_eq!(dc.get(i, i ^ 2).re, 0.0);
            assert!((dc.get(i, i).re + dc.get(i, i ^ 1).re - 1.0).abs() < 1e-14);
        }
    }
}
