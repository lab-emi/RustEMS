// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors
#![deny(unsafe_code)]

//! Compare against independently edited polygons and full forward solves.

use super::*;

fn loop_scene() -> (Scene, SolveConfig) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/analytical/loop_1turn_octagonal.scene.json");
    let mut cfg = SolveConfig {
        tier: SolverTier::Peec,
        ..Default::default()
    };
    cfg.sweep.f_start_hz = 28e9;
    cfg.sweep.f_stop_hz = 196e9;
    cfg.sweep.num_points = 2;
    (Scene::load_json(path, &cfg.limits).unwrap(), cfg)
}

fn widened(s: &Scene, edge_nm: i64) -> Scene {
    let mut changed = s.clone();
    let bar = &mut changed.conductors[1];
    assert_eq!(bar.id, 2);
    for p in &mut bar.polygon.outer {
        p.x += if p.x > 46_194 { edge_nm } else { -edge_nm };
    }
    changed
}

fn single_pair(
    scene: &Scene,
    cfg: &SolveConfig,
    model: &PeecModel,
    kind: &AdjointParamKind,
) -> PerturbedPair {
    let mut pairs = remesh::build_pairs(scene, cfg, model, kind).unwrap();
    assert_eq!(pairs.len(), 1);
    pairs.remove(0)
}

fn assert_fd(
    out: &AdjointSolveOutput,
    k: usize,
    cfg: &SolveConfig,
    plus: &Scene,
    minus: &Scene,
    h: f64,
) {
    let solve = |s| {
        solve_with_adjoint(s, cfg, &[], DeviceChoice::Cpu)
            .unwrap()
            .network
    };
    let a = solve(plus);
    let b = solve(minus);
    for (fi, grad) in out.gradients[k].per_freq.iter().enumerate() {
        for (i, entry) in grad.ds_dp.iter().enumerate() {
            let fd = (a.s_matrices[fi].data[i] - b.s_matrices[fi].data[i]) / (2. * h);
            let adj = Complex64::new(entry.re, entry.im);
            let err = (fd - adj).norm() / fd.norm().max(1e-14);
            assert!(
                err < 1e-8,
                "f={} entry {i}, adj {adj} fd {fd}, relative {err}",
                grad.freq_hz
            );
        }
    }
}

#[test]
fn peec_width_rebuilds_stitched_panels_and_mitered_volume_filaments() {
    let (scene, cfg) = loop_scene();
    let kind = AdjointParamKind::ShapeWidth {
        shape_ids: vec![2],
        axis: WidthAxis::Transverse,
    };
    let nominal = build_peec_model(&scene, &cfg).unwrap();
    let plus = widened(&scene, 2);
    let minus = widened(&scene, -2);
    let reference = build_peec_model(&plus, &cfg).unwrap();
    let (_, _, p, _, h) = single_pair(&scene, &cfg, &nominal, &kind);
    assert_eq!(h, 4e-9);
    assert_eq!(p.nodes, reference.nodes);
    assert_eq!(p.branches, reference.branches);
    assert!(
        p.nodes
            .iter()
            .zip(&nominal.nodes)
            .any(|(a, b)| a.is_thick_3d
                && a.shape_idx != Some(1)
                && (a.area - b.area).abs() > 1e-18)
    );
    assert!(p.branches.iter().zip(&nominal.branches).any(|(a, b)| {
        a.shape_idx == Some(1)
            && a.exposed_perim_m.is_some()
            && (a.width - b.width).abs() > 1e-11
            && (a.offset_start[1] - b.offset_start[1]).abs() > 1e-11
            && (bundle_common_mode_reactance(a, a, 196e9)
                - bundle_common_mode_reactance(b, b, 196e9))
            .abs()
                > 1e-10
    }));
    let out = solve_with_adjoint(
        &scene,
        &cfg,
        &[AdjointParam {
            name: "width".into(),
            kind,
        }],
        DeviceChoice::Cpu,
    )
    .unwrap();
    assert_fd(&out, 0, &cfg, &plus, &minus, h);
}

/// Moves each long edge of shape 1, a 45-degree bar, by `(edge_nm, -edge_nm)` outwards.
fn widened_diagonal(s: &Scene, edge_nm: i64) -> Scene {
    let mut changed = s.clone();
    let bar = &mut changed.conductors[0];
    assert_eq!(bar.id, 1);
    let mid = bar.polygon.outer.iter().map(|p| p.x - p.y).sum::<i64>() / 4;
    for p in &mut bar.polygon.outer {
        let push = if p.x - p.y > mid { edge_nm } else { -edge_nm };
        p.x += push;
        p.y -= push;
    }
    changed
}

#[test]
fn width_of_axis_aligned_and_diagonal_bars_is_one_parameter() {
    let (scene, cfg) = loop_scene();
    let width = |name: &str, shape_ids: Vec<u32>| AdjointParam {
        name: name.into(),
        kind: AdjointParamKind::ShapeWidth {
            shape_ids,
            axis: WidthAxis::Transverse,
        },
    };
    let params = [
        width("both", vec![1, 2]),
        width("diagonal", vec![1]),
        width("vertical", vec![2]),
    ];
    let out = solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).unwrap();
    for entry in verify_adjoint_vs_fd(&scene, &cfg, &params, &out, 1e-8).unwrap() {
        assert!(entry.passed, "{entry:?}");
    }
    let solve = |s: &Scene| {
        solve_with_adjoint(s, &cfg, &[], DeviceChoice::Cpu)
            .unwrap()
            .network
    };
    let difference = |plus: &Scene, minus: &Scene, h: f64| {
        let (a, b) = (solve(plus), solve(minus));
        a.s_matrices
            .iter()
            .zip(&b.s_matrices)
            .map(|(a, b)| {
                let entries = a.data.iter().zip(&b.data);
                entries.map(|(a, b)| (a - b) / (2. * h)).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    // Independently edited polygons, each with the width change its own vertices make.
    let vertical = difference(&widened(&scene, 2), &widened(&scene, -2), 4e-9);
    let diagonal = difference(
        &widened_diagonal(&scene, 2),
        &widened_diagonal(&scene, -2),
        4e-9 * 2f64.sqrt(),
    );
    // Both bars at once: 17 nm per edge, and 12 sqrt(2) = 16.97 nm per diagonal edge. Such a
    // step crosses near-field quadrature boundaries, so it agrees to about 1.3 %.
    let together = difference(
        &widened_diagonal(&widened(&scene, 17), 12),
        &widened_diagonal(&widened(&scene, -17), -12),
        34e-9,
    );
    for (fi, grad) in out.gradients[0].per_freq.iter().enumerate() {
        for (i, entry) in grad.ds_dp.iter().enumerate() {
            let adj = Complex64::new(entry.re, entry.im);
            let separate = vertical[fi][i] + diagonal[fi][i];
            let relative = |fd: Complex64| (fd - adj).norm() / fd.norm();
            assert!(relative(separate) < 1e-8, "{i}: {adj} and {separate}");
            let joint = together[fi][i];
            assert!(relative(joint) < 0.02, "{i}: {adj} and {joint}");
            // One shared 4 nm step would count the diagonal bar 1 / sqrt(2) times.
            let shared = vertical[fi][i] + diagonal[fi][i] / 2f64.sqrt();
            assert!(relative(shared) > 0.05, "{i}: {adj} and {shared}");
        }
    }
}

#[test]
fn diagonal_and_axis_aligned_width_steps_get_separate_pairs() {
    let (scene, cfg) = loop_scene();
    let model = build_peec_model(&scene, &cfg).unwrap();
    let kind = AdjointParamKind::ShapeWidth {
        shape_ids: (1..=9).collect(),
        axis: WidthAxis::Transverse,
    };
    let pairs = remesh::build_pairs(&scene, &cfg, &model, &kind).unwrap();
    let steps: Vec<f64> = pairs.iter().map(|pair| pair.4).collect();
    assert_eq!(steps, [4e-9 * 2f64.sqrt(), 4e-9]);
    for (si, shape) in scene.conductors.iter().enumerate() {
        let moved: Vec<bool> = pairs
            .iter()
            .map(|pair| pair.0.conductors[si] != *shape)
            .collect();
        let diagonal = matches!(shape.id, 1 | 3 | 5 | 7);
        assert_eq!(moved, [diagonal, !diagonal], "shape {}", shape.id);
    }
}

#[test]
fn scene_pair_matches_two_remeshed_forwards_and_rejects_bad_inputs() {
    let (scene, cfg) = loop_scene();
    let dir = tempfile::tempdir().unwrap();
    let plus_scene = dir.path().join("plus.scene.json");
    let minus_scene = dir.path().join("minus.scene.json");
    let plus = widened(&scene, 10);
    let minus = widened(&scene, -10);
    plus.save_json(&plus_scene).unwrap();
    minus.save_json(&minus_scene).unwrap();
    let param = |delta| AdjointParam {
        name: "d_out".into(),
        kind: AdjointParamKind::ScenePair {
            plus_scene: plus_scene.clone(),
            minus_scene: minus_scene.clone(),
            delta,
        },
    };
    let h = 2e-8;
    let params = [param(h)];
    let out = solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).unwrap();
    assert_fd(&out, 0, &cfg, &plus, &minus, h);
    assert!(verify_adjoint_vs_fd(&scene, &cfg, &params, &out, 1e-8).unwrap()[0].passed);
    let model = build_peec_model(&scene, &cfg).unwrap();
    for invalid in [0., -h, f64::INFINITY, f64::NAN] {
        assert_eq!(
            remesh::build_pairs(&scene, &cfg, &model, &param(invalid).kind)
                .unwrap_err()
                .code(),
            "EMS_ADJOINT_PARAM"
        );
    }
    let mut changed = minus;
    changed.ports[0].positive = changed.ports[1].positive.clone();
    changed.save_json(&minus_scene).unwrap();
    let err = solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).unwrap_err();
    assert_eq!(err.code(), "EMS_ADJOINT_TOPOLOGY_CHANGED");
    changed = scene.clone();
    changed.conductors.remove(1);
    changed.save_json(&minus_scene).unwrap();
    let err = solve_with_adjoint(&scene, &cfg, &params, DeviceChoice::Cpu).unwrap_err();
    assert_eq!(err.code(), "EMS_ADJOINT_TOPOLOGY_CHANGED");
}

#[test]
fn peec_scene_pairs_reuse_nominal_surface_node_and_branch_lu() {
    use crate::dense_linalg::TEST_LU_COUNT;
    let (scene, mut cfg) = loop_scene();
    cfg.sweep.num_points = 1;
    let dir = tempfile::tempdir().unwrap();
    let plus_scene = dir.path().join("plus.scene.json");
    let minus_scene = dir.path().join("minus.scene.json");
    widened(&scene, 2).save_json(&plus_scene).unwrap();
    widened(&scene, -2).save_json(&minus_scene).unwrap();
    let width = AdjointParam {
        name: "width".into(),
        kind: AdjointParamKind::ShapeWidth {
            shape_ids: vec![2],
            axis: WidthAxis::X,
        },
    };
    let pair = AdjointParam {
        name: "pair".into(),
        kind: AdjointParamKind::ScenePair {
            plus_scene,
            minus_scene,
            delta: 4e-9,
        },
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let solve = |params: &[AdjointParam]| {
        pool.install(|| {
            TEST_LU_COUNT.set(0);
            let out = solve_with_adjoint(&scene, &cfg, params, DeviceChoice::Cpu).unwrap();
            assert_eq!(TEST_LU_COUNT.get(), 3);
            out
        })
    };
    let base = solve(&[]);
    let one = solve(std::slice::from_ref(&pair));
    let many = solve(&[
        width,
        pair.clone(),
        AdjointParam {
            name: "pair2".into(),
            ..pair
        },
    ]);
    assert_eq!(base.network, many.network);
    for grad in many.gradients {
        assert_eq!(one.gradients[0].per_freq, grad.per_freq);
    }
}

#[test]
fn peec_diagonal_width_shift_and_radial_scale_move_polygon_vertices() {
    let (scene, cfg) = loop_scene();
    let model = build_peec_model(&scene, &cfg).unwrap();
    let pair = |kind| single_pair(&scene, &cfg, &model, &kind);
    let (p, m, _, _, h) = pair(AdjointParamKind::ShapeWidth {
        shape_ids: vec![1],
        axis: WidthAxis::Transverse,
    });
    assert_eq!(h, 4e-9 * 2f64.sqrt());
    for (plus, minus) in p.conductors[0]
        .polygon
        .outer
        .iter()
        .zip(&m.conductors[0].polygon.outer)
    {
        assert_eq!((plus.x - minus.x).abs(), 4);
        assert_eq!(plus.x - minus.x, minus.y - plus.y);
    }
    let (p, m, _, _, h) = pair(AdjointParamKind::ShapeShift {
        shape_ids: vec![2],
        dir_xy: [2., 0.],
    });
    assert_eq!(h, 4e-9);
    for (a, b) in p.conductors[1]
        .polygon
        .outer
        .iter()
        .zip(&m.conductors[1].polygon.outer)
    {
        assert_eq!((a.x - b.x, a.y - b.y), (8, 0));
    }
    let (p, m, _, _, h) = pair(AdjointParamKind::RadialScale {
        shape_ids: (1..=9).collect(),
        center_xy_m: [0., 0.],
    });
    for ((a, b), c) in p
        .conductors
        .iter()
        .zip(&m.conductors)
        .zip(&scene.conductors)
    {
        for ((u, v), w) in a
            .polygon
            .outer
            .iter()
            .zip(&b.polygon.outer)
            .zip(&c.polygon.outer)
        {
            assert_eq!(u.x - v.x, 2 * (w.x as f64 * h).round() as i64);
            assert_eq!(u.y - v.y, 2 * (w.y as f64 * h).round() as i64);
        }
    }
}
