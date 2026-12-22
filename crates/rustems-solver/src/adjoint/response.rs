// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Reciprocal PEEC response to a finite change of geometry with fixed incidence.
//!
//! The first term is the usual nominal adjoint contraction. For a finite polygon
//! step the next terms can be significant, especially at a stitched max(width)
//! or a near-field quadrature boundary. Apply corrections by back-substitution
//! through the original system and surface factors. Never factor a trial matrix.

use super::*;

struct Trial {
    model: PeecModel,
    z: Vec<u64>,
    min: f64,
    max: f64,
}

impl Trial {
    fn new(model: PeecModel) -> Self {
        let (_, min, max) = compute_model_radial_bounds(&model);
        let z = collect_z_bits(&model);
        Self { model, z, min, max }
    }
}

pub(super) struct Pair {
    plus: Trial,
    minus: Trial,
    h: f64,
}

pub(super) struct Factors {
    pub branch_lu: Option<FactoredComplexCpu>,
    pub surface: Option<(Vec<Complex64>, FactoredComplexCpu)>,
}

fn dot(x: &[Complex64], y: &[Complex64]) -> Complex64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn mul(a: &[Complex64], x: &[Complex64]) -> Vec<Complex64> {
    a.chunks_exact(x.len().max(1)).map(|r| dot(r, x)).collect()
}

fn transpose_mul(a: &[Complex64], x: &[Complex64], n: usize) -> Vec<Complex64> {
    let mut y = vec![Complex64::default(); n];
    for (row, v) in a.chunks_exact(n.max(1)).zip(x) {
        for (z, w) in y.iter_mut().zip(row) {
            *z += v * w;
        }
    }
    y
}

/// At low frequency open-circuit port potentials contain a large common mode.
/// Recover S from the stationary form in wave coordinates so roundoff in that
/// common mode is second order. With `U=R0^-1 (I-S)`, the identity is
/// `S = ((I+S)^T (I+S) + U^T Z_port U)/2 - I`. Evaluate the energy on the
/// branch and charge fields after applying U. All products use plain transpose.
pub(super) fn stationary_s(
    s: &CMat,
    z0: &[f64],
    zb: &[Complex64],
    p: &[Complex64],
    lp: &[f64],
    i_b: &[Vec<Complex64>],
    q_node: &[Vec<Complex64>],
    inv_jw: Complex64,
    omega: f64,
) -> CMat {
    let np = s.n;
    let mut out = CMat::zeros(np);
    let mut currents = Vec::with_capacity(np);
    let mut charges = Vec::with_capacity(np);
    let mut ports = Vec::with_capacity(np);
    let mut voltages = Vec::with_capacity(np);
    for j in 0..np {
        let mut u = Vec::with_capacity(np);
        let mut v = Vec::with_capacity(np);
        for (k, z) in z0.iter().enumerate() {
            let id = Complex64::new(f64::from(j == k), 0.);
            u.push((id - s.get(k, j)) / z.sqrt());
            v.push(id + s.get(k, j));
        }
        let combine = |cols: &[Vec<Complex64>]| {
            let mut field = vec![Complex64::default(); cols[0].len()];
            for (col, w) in cols.iter().zip(&u) {
                for (f, c) in field.iter_mut().zip(col) {
                    *f += w * c;
                }
            }
            field
        };
        currents.push(combine(i_b));
        charges.push(combine(q_node));
        ports.push(u);
        voltages.push(v);
    }
    for j in 0..np {
        let zi = mul(zb, &currents[j]);
        let pq = mul(p, &charges[j]);
        let lu: Vec<Complex64> = lp
            .chunks_exact(np)
            .map(|row| row.iter().zip(&ports[j]).map(|(l, w)| w * l).sum())
            .collect();
        for k in j..np {
            let energy = dot(&currents[k], &zi)
                + inv_jw * dot(&charges[k], &pq)
                + Complex64::new(0., omega) * dot(&ports[k], &lu);
            let val = 0.5 * (dot(&voltages[k], &voltages[j]) + energy) - f64::from(k == j);
            out.set(j, k, val);
            out.set(k, j, val);
        }
    }
    out
}

/// Upper triangle of a symmetric matrix change. Keep the ordering used by
/// the forward kernels even when only the larger index moved.
struct Change(Vec<(usize, usize, Complex64)>);

impl Change {
    fn build<T: PartialEq>(
        base: &[T],
        trial: &[T],
        all: bool,
        entry: impl Fn(usize, usize) -> Complex64,
    ) -> Self {
        let active: Vec<_> = base.iter().zip(trial).map(|(a, b)| all || a != b).collect();
        let mut terms = Vec::new();
        for (i, &changed) in active.iter().enumerate() {
            if !changed {
                continue;
            }
            for (k, &other) in active.iter().enumerate() {
                if k < i && other {
                    continue;
                }
                let (r, c) = (i.min(k), i.max(k));
                let d = entry(r, c);
                if d != Complex64::default() {
                    terms.push((r, c, d));
                }
            }
        }
        Self(terms)
    }

    fn apply(&self, x: &[Complex64]) -> Vec<Complex64> {
        let mut y = vec![Complex64::default(); x.len()];
        for &(i, j, d) in &self.0 {
            y[i] += d * x[j];
            if i != j {
                y[j] += d * x[i];
            }
        }
        y
    }
}

struct Kernels<'a> {
    m: &'a PeecModel,
    tables: &'a Tables,
    h_scale: f64,
}

impl Kernels<'_> {
    fn table(&self, a: f64, b: f64) -> &RadialGreenTable {
        let (a, b) = (a.to_bits(), b.to_bits());
        &self.tables[&(a.min(b), a.max(b))]
    }
    fn potential(&self, i: usize, k: usize) -> Complex64 {
        if let Some(cache) = &self.m.panel_cache {
            let a = &cache.panels[i];
            let b = &cache.panels[k];
            if i == k {
                return surface_panel_self_potential(
                    a,
                    self.table(a.z_eval, a.z_eval),
                    self.h_scale,
                );
            }
            let row = &cache.near_inv_r_4pi[i];
            let inv_r = row
                .binary_search_by_key(&k, |v| v.0)
                .ok()
                .map(|pos| row[pos].1);
            surface_panel_mutual_potential_cached(
                a,
                b,
                inv_r,
                &|x, y| self.table(x, y),
                self.h_scale,
            )
        } else {
            let a = &self.m.nodes[i];
            let b = &self.m.nodes[k];
            let tbl = self.table(a.pos[2], b.pos[2]);
            if i == k {
                panel_self_potential(a, tbl, self.h_scale)
            } else {
                panel_mutual_potential(a, b, tbl, self.h_scale)
            }
        }
    }

    fn branch(&self, i: usize, k: usize, f: f64) -> Complex64 {
        branch_entry(self.m, i, k, f, false, &|x, y| self.table(x, y))
    }
}

fn unconverged() -> SolverError {
    SolverError::Coded {
        code: "EMS_ADJOINT_STEP",
        message: "PEEC field correction did not converge. Use a smaller perturbation.".into(),
    }
}

const MAX_TERMS: usize = 32;
const TOL: f64 = 2.0e-14;
fn norm(v: &[Complex64]) -> f64 {
    v.iter().map(|x| x.norm()).fold(0., f64::max)
}

impl Factors {
    // At fixed port excitation, A di = -B^T dq. For panel forcing g=dP q and
    // branch forcing f=dZ i, eliminate the surface unknowns with L=P^-1 B P_eff:
    //   Z_sys di = A^T L^T g / jw - f
    //   dq = -L A di + P^-1 (B L^T g - g).
    // For thin conductors B=L=I and the second term vanishes.
    fn correction(
        &self,
        model: &PeecModel,
        inv_jw: Complex64,
        mut f: Vec<Complex64>,
        g: Vec<Complex64>,
    ) -> Result<(Vec<Complex64>, Vec<Complex64>)> {
        let nn = model.nodes.len();
        let v = if let Some((lift, _)) = &self.surface {
            transpose_mul(lift, &g, nn)
        } else {
            g.clone()
        };
        for (b, rhs) in model.branches.iter().zip(&mut f) {
            *rhs = inv_jw * (v[b.n_start] - b.n_end.map_or(Complex64::default(), |k| v[k])) - *rhs;
        }
        let di = if let Some(lu) = &self.branch_lu {
            lu.solve(&[f])?.remove(0)
        } else {
            vec![]
        };
        let mut dq = vec![Complex64::default(); nn];
        for (b, i) in model.branches.iter().zip(&di) {
            dq[b.n_start] -= i;
            if let Some(end) = b.n_end {
                dq[end] += i;
            }
        }
        if let Some((lift, lu)) = &self.surface {
            let panels = &model.panel_cache.as_ref().expect("thick panels").panels;
            let rhs = panels
                .iter()
                .zip(g)
                .map(|(p, g)| v[p.node_idx] - g)
                .collect();
            let extra = lu.solve(&[rhs])?.remove(0);
            dq = mul(lift, &dq);
            for (q, w) in dq.iter_mut().zip(extra) {
                *q += w;
            }
        }
        Ok((di, dq))
    }
}

fn port_change(
    model: &PeecModel,
    trial: &PeecModel,
    st: &ForwardFreqState,
    base: &Kernels<'_>,
    other: &Kernels<'_>,
    all: bool,
) -> Result<CMat> {
    let factors = st.factors.as_ref().expect("nominal PEEC factors");
    let dz = Change::build(&model.branches, &trial.branches, all, |i, k| {
        other.branch(i, k, st.freq_hz) - base.branch(i, k, st.freq_hz)
    });
    let entry = |i, k| other.potential(i, k) - base.potential(i, k);
    let dp = match (&model.panel_cache, &trial.panel_cache) {
        (Some(a), Some(b)) => Change::build(&a.panels, &b.panels, all, entry),
        _ => Change::build(&model.nodes, &trial.nodes, all, entry),
    };
    let lp = compute_vertical_port_inductance(&trial.ports, &trial.nodes);
    let l0 = compute_vertical_port_inductance(&model.ports, &model.nodes);
    let q0 = st.q_panel.as_ref().unwrap_or(&st.q_node);
    let np = model.ports.len();
    let mut out = CMat::zeros(np);
    for p in 0..np {
        let mut i = st.i_b[p].clone();
        let mut q = q0[p].clone();
        let scale = norm(&i).max(norm(&q));
        for n in 0..MAX_TERMS {
            let f = dz.apply(&i);
            let g = dp.apply(&q);
            // Reciprocal identity with the nominal test field. n=0 is the
            // linear adjoint. Higher terms account for a finite scene step.
            for k in p..np {
                let v = out.get(k, p) + dot(&st.i_b[k], &f) + st.inv_jw * dot(&q0[k], &g);
                out.set(k, p, v);
            }
            (i, q) = factors.correction(model, st.inv_jw, f, g)?;
            if norm(&i).max(norm(&q)) <= TOL * scale {
                break;
            }
            if n + 1 == MAX_TERMS {
                return Err(unconverged());
            }
        }
        for k in p..np {
            let val =
                out.get(k, p) + Complex64::new(0., st.omega * (lp[k * np + p] - l0[k * np + p]));
            out.set(k, p, val);
            out.set(p, k, val);
        }
    }
    Ok(out)
}

// Finite change dS = (I-S) R^-1 dZ R^-1 (I-S-dS)/2. Reuse nominal S
// for the small port correction as well, avoiding any per-parameter inverse.
fn scattering_change(s: &CMat, dz: &CMat, z0: &[f64]) -> Result<CMat> {
    let mut ds = chain_rule_ds_from_dz(s, dz, z0);
    let scale = norm(&ds.data);
    let mut t = CMat::zeros(s.n);
    for i in 0..s.n {
        for k in 0..s.n {
            let w = (s.get(i, k) - f64::from(i == k)) * 0.5 / z0[k].sqrt();
            for j in 0..s.n {
                t.set(i, j, t.get(i, j) + w * dz.get(k, j) / z0[j].sqrt());
            }
        }
    }
    let mut term = ds.clone();
    for _ in 0..MAX_TERMS {
        term = t.mul(&term);
        for (x, y) in ds.data.iter_mut().zip(&term.data) {
            *x += y;
        }
        if norm(&term.data) <= TOL * scale {
            return Ok(ds);
        }
    }
    Err(unconverged())
}

/// Sum of the responses to `pairs`, which each move some of one parameter's shapes.
pub(super) fn gradient(
    pairs: &[Pair],
    scene: &Scene,
    m: &PeecModel,
    st: &ForwardFreqState,
    lo: f64,
    hi: f64,
) -> Result<(CMat, CMat)> {
    let np = m.ports.len();
    let mut total = (CMat::zeros(np), CMat::zeros(np));
    for pair in pairs {
        let (dz, ds) = pair.gradient(scene, m, st, lo, hi)?;
        for (sum, d) in total
            .0
            .data
            .iter_mut()
            .zip(dz.data)
            .chain(total.1.data.iter_mut().zip(ds.data))
        {
            *sum += d;
        }
    }
    Ok(total)
}

impl Pair {
    pub(super) fn new(plus: PeecModel, minus: PeecModel, h: f64) -> Self {
        Self {
            plus: Trial::new(plus),
            minus: Trial::new(minus),
            h,
        }
    }

    fn gradient(
        &self,
        scene: &Scene,
        m: &PeecModel,
        st: &ForwardFreqState,
        lo: f64,
        hi: f64,
    ) -> Result<(CMat, CMat)> {
        let base = Kernels {
            m,
            tables: &st.tables,
            h_scale: (lo * 20.).max(1e-8),
        };
        let z0: Vec<_> = m.ports.iter().map(|p| p.z0_ohm).collect();
        let change = |sample: &Trial| {
            let trial = &sample.model;
            let (min, max, z) = (sample.min, sample.max, &sample.z);
            // Ordinarily the power-of-two range is identical. If a standalone
            // run changes its grid, differentiate the actual lookup tables too.
            let all = min != lo || max != hi || z.iter().any(|&v| !st.tables.contains_key(&(v, v)));
            let tables = all.then(|| build_tables(scene, st.freq_hz, z, min, max, 28));
            let other = Kernels {
                m: trial,
                tables: tables.as_ref().unwrap_or(&st.tables),
                h_scale: (min * 20.).max(1e-8),
            };
            let dz = port_change(m, trial, st, &base, &other, all)?;
            let ds = scattering_change(&st.s_mat, &dz, &z0)?;
            Ok::<_, SolverError>((dz, ds))
        };
        let (mut dz, mut ds) = change(&self.plus)?;
        let (zm, sm) = change(&self.minus)?;
        for (a, b) in dz
            .data
            .iter_mut()
            .zip(zm.data)
            .chain(ds.data.iter_mut().zip(sm.data))
        {
            *a = (*a - b) * (0.5 / self.h);
        }
        Ok((dz, ds))
    }
}
