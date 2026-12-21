// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Build layout perturbations before miter trimming, filament placement and node stitching.
//! The representative node of a stitch no longer knows the areas or frames of its members.

use std::mem::discriminant;

use rustems_geom::ConductorShape;

use super::*;
use crate::peec::oriented_quad_frame;

pub(super) fn uses_remesh(kind: &AdjointParamKind) -> bool {
    matches!(
        kind,
        AdjointParamKind::ScenePair { .. }
            | AdjointParamKind::ShapeWidth { .. }
            | AdjointParamKind::ShapeShift { .. }
            | AdjointParamKind::RadialScale { .. }
    )
}

fn topology(message: impl Into<String>) -> SolverError {
    SolverError::Coded {
        code: "EMS_ADJOINT_TOPOLOGY_CHANGED",
        message: message.into(),
    }
}

fn check_topology(model: &PeecModel, trial: &PeecModel, side: &str) -> Result<()> {
    let sizes = |m: &PeecModel| (m.nodes.len(), m.branches.len(), m.ports.len());
    if sizes(model) != sizes(trial) {
        return Err(topology(format!(
            "{side} mesh (nodes, branches, ports) {:?} differs from nominal {:?}",
            sizes(trial),
            sizes(model)
        )));
    }
    for (i, (a, b)) in model.nodes.iter().zip(&trial.nodes).enumerate() {
        if a.layer_idx != b.layer_idx
            || a.shape_idx != b.shape_idx
            || a.bondwire_id != b.bondwire_id
            || a.bondwire_pt_idx != b.bondwire_pt_idx
            || a.is_thick_3d != b.is_thick_3d
            || a.exposed_sidewalls != b.exposed_sidewalls
        {
            return Err(topology(format!(
                "{side} node {i} changed ownership or surface-panel topology"
            )));
        }
    }
    for (i, (a, b)) in model.branches.iter().zip(&trial.branches).enumerate() {
        if a.n_start != b.n_start
            || a.n_end != b.n_end
            || discriminant(&a.kind) != discriminant(&b.kind)
            || a.is_port_tie != b.is_port_tie
            || a.is_thin_sheet != b.is_thin_sheet
            || a.layer_idx != b.layer_idx
            || a.shape_idx != b.shape_idx
            || a.via_id != b.via_id
            || a.bondwire_id != b.bondwire_id
            || a.exposed_perim_m.is_some() != b.exposed_perim_m.is_some()
        {
            return Err(topology(format!(
                "{side} branch {i} changed endpoints, kind or ownership"
            )));
        }
    }
    // e_p is fixed. Sorting by transverse distance can reorder equidistant strips.
    let same_terminal = |a: &[(usize, f64)], b: &[(usize, f64)]| {
        a.len() == b.len()
            && a.iter()
                .all(|&(i, w)| b.iter().any(|&(j, v)| i == j && (v - w).abs() <= 1e-13))
    };
    for (a, b) in model.ports.iter().zip(&trial.ports) {
        if a.index != b.index
            || a.z0_ohm != b.z0_ohm
            || a.is_explicit_lumped != b.is_explicit_lumped
            || !same_terminal(&a.pos_nodes, &b.pos_nodes)
            || !same_terminal(&a.neg_nodes, &b.neg_nodes)
        {
            return Err(topology(format!(
                "{side} port {} changed reference or terminal assignments",
                a.index
            )));
        }
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> SolverError {
    SolverError::Coded {
        code: "EMS_ADJOINT_PARAM",
        message: message.into(),
    }
}

fn width_direction(shape: &ConductorShape, axis: WidthAxis) -> [f64; 2] {
    match axis {
        WidthAxis::X => [1., 0.],
        WidthAxis::Y => [0., 1.],
        WidthAxis::Transverse => {
            if let Some((_, _, v, _, _)) = oriented_quad_frame(shape) {
                v
            } else if shape
                .polygon
                .bbox()
                .is_some_and(|b| b.width_nm() > b.height_nm())
            {
                [0., 1.]
            } else {
                [1., 0.]
            }
        }
    }
}

// Normalize by the displacement after snapping both coordinates. GDS rounding
// can make a nominally 45-degree side slightly asymmetric.
fn grid_step(v: [f64; 2], span: f64) -> f64 {
    let max = v[0].abs().max(v[1].abs());
    let dx = (v[0] / max * span).round();
    let dy = (v[1] / max * span).round();
    dx.hypot(dy) * NM_TO_M
}

// Use a symmetric, representable displacement on the scene's nm grid. For e.g. a
// 45-degree bar the two edges each move (±2, ∓2) nm, a width step of 4 sqrt(2) nm.
fn shape_scenes(scene: &Scene, kind: &AdjointParamKind) -> Result<(Scene, Scene, f64)> {
    let mut plus = scene.clone();
    let mut minus = scene.clone();
    let ids = match kind {
        AdjointParamKind::ShapeWidth { shape_ids, .. }
        | AdjointParamKind::ShapeShift { shape_ids, .. }
        | AdjointParamKind::RadialScale { shape_ids, .. } => shape_ids,
        _ => return Err(invalid("expected a polygon parameter")),
    };
    let selected = shape_index_set(scene, ids);
    let matched: BTreeSet<_> = selected.iter().map(|&i| scene.conductors[i].id).collect();
    if selected.is_empty() || ids.iter().any(|id| !matched.contains(id)) {
        return Err(SolverError::Coded {
            code: "EMS_ADJOINT_SHAPE",
            message: format!("unknown or missing shape_ids {ids:?}"),
        });
    }
    let h = match kind {
        AdjointParamKind::ShapeWidth { axis, .. } => selected
            .iter()
            .map(|&i| {
                let v = width_direction(&scene.conductors[i], *axis);
                2.0 * grid_step(v, 2.)
            })
            .fold(f64::INFINITY, f64::min),
        AdjointParamKind::ShapeShift { dir_xy, .. } => {
            let norm = dir_xy[0].hypot(dir_xy[1]);
            if !norm.is_finite() || norm == 0. {
                return Err(invalid("dir_xy must be finite and nonzero"));
            }
            grid_step(*dir_xy, 4.)
        }
        AdjointParamKind::RadialScale { center_xy_m, .. } => {
            if !center_xy_m.iter().all(|x| x.is_finite()) {
                return Err(invalid("center_xy_m must be finite"));
            }
            1.0e-3
        }
        _ => unreachable!(),
    };
    let mut moved = false;
    for i in selected {
        let shape = &scene.conductors[i];
        let axis = if let AdjointParamKind::ShapeWidth { axis, .. } = kind {
            let v = width_direction(shape, *axis);
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for pt in &shape.polygon.outer {
                let t = pt.x as f64 * v[0] + pt.y as f64 * v[1];
                lo = lo.min(t);
                hi = hi.max(t);
            }
            if (hi - lo) * NM_TO_M <= h {
                return Err(invalid("width step would collapse the polygon"));
            }
            Some((v, 0.5 * (lo + hi), hi - lo))
        } else {
            None
        };
        let p = &mut plus.conductors[i].polygon;
        let m = &mut minus.conductors[i].polygon;
        for (a, b) in p
            .outer
            .iter_mut()
            .chain(p.holes.iter_mut().flatten())
            .zip(m.outer.iter_mut().chain(m.holes.iter_mut().flatten()))
        {
            let x = a.x as f64;
            let y = a.y as f64;
            let d = match kind {
                AdjointParamKind::ShapeWidth { .. } => {
                    let (v, mid, w) = axis.unwrap();
                    let push = (x * v[0] + y * v[1] - mid) / w * h / NM_TO_M;
                    [v[0] * push, v[1] * push]
                }
                AdjointParamKind::ShapeShift { dir_xy, .. } => {
                    let max = dir_xy[0].abs().max(dir_xy[1].abs());
                    [dir_xy[0] / max * 4., dir_xy[1] / max * 4.]
                }
                AdjointParamKind::RadialScale { center_xy_m, .. } => [
                    (x - center_xy_m[0] / NM_TO_M) * h,
                    (y - center_xy_m[1] / NM_TO_M) * h,
                ],
                _ => unreachable!(),
            };
            for (p, m, delta) in [(&mut a.x, &mut b.x, d[0]), (&mut a.y, &mut b.y, d[1])] {
                let step = delta.round() as i64;
                moved |= step != 0;
                *p = p
                    .checked_add(step)
                    .ok_or_else(|| invalid("polygon coordinate overflow"))?;
                *m = m
                    .checked_sub(step)
                    .ok_or_else(|| invalid("polygon coordinate overflow"))?;
            }
        }
    }
    if !moved {
        return Err(invalid("perturbation is below the scene's nm grid"));
    }
    Ok((plus, minus, h))
}

pub(super) fn build_pair(
    scene: &Scene,
    cfg: &SolveConfig,
    model: &PeecModel,
    kind: &AdjointParamKind,
) -> Result<(Scene, Scene, PeecModel, PeecModel, f64)> {
    let (plus, minus, h) = if let AdjointParamKind::ScenePair {
        plus_scene,
        minus_scene,
        delta,
    } = kind
    {
        if !delta.is_finite() || *delta <= 0.0 {
            return Err(invalid("scene_pair delta must be finite and positive"));
        }
        (
            Scene::load_json(plus_scene, &cfg.limits)?,
            Scene::load_json(minus_scene, &cfg.limits)?,
            *delta,
        )
    } else {
        shape_scenes(scene, kind)?
    };
    let build = |s: &Scene, side: &str| {
        if s.stackup != scene.stackup {
            return Err(invalid(format!(
                "{side} scene must use the nominal stackup"
            )));
        }
        if !s
            .conductors
            .iter()
            .map(|c| c.id)
            .eq(scene.conductors.iter().map(|c| c.id))
            || !s
                .ports
                .iter()
                .map(|p| (&p.name, p.kind))
                .eq(scene.ports.iter().map(|p| (&p.name, p.kind)))
        {
            return Err(topology(format!(
                "{side} changed shape IDs or port identities"
            )));
        }
        let m = build_peec_model(s, cfg).map_err(|e| match e.code() {
            "EMS_PORT_UNATTACHED" | "EMS_PEEC_EMPTY" => topology(format!("{side}: {e}")),
            _ => e,
        })?;
        check_topology(model, &m, side)?;
        Ok(m)
    };
    let p = build(&plus, "plus")?;
    let m = build(&minus, "minus")?;
    Ok((plus, minus, p, m, h))
}
