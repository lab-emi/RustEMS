//! The PEEC mesh must conduct wherever the drawn metal does.

use super::*;
use crate::config::SolverTier;
use crate::solve_scene;
use rustems_geom::{Port, PortKind, PortTerminal, SCENE_SCHEMA, SceneSource};
use rustems_stack::presets::ihp_sg13g2_stackup;

fn ring(points: &[(i64, i64)]) -> Polygon2Nm {
    Polygon2Nm {
        outer: points.iter().map(|&(x, y)| Point2Nm::new(x, y)).collect(),
        holes: Vec::new(),
    }
}

/// TopMetal2 shapes with ports `(x, y, width, direction)`, all in nm.
fn scene(shapes: &[Polygon2Nm], ports: &[(i64, i64, i64, f64)]) -> Scene {
    Scene {
        schema: SCENE_SCHEMA.into(),
        name: "continuity".into(),
        source: SceneSource::Synthetic,
        stackup: ihp_sg13g2_stackup(),
        conductors: (1..)
            .zip(shapes)
            .map(|(id, polygon)| ConductorShape {
                id,
                net: "RF".into(),
                layer: "TopMetal2".into(),
                polygon: polygon.clone(),
                role_override: None,
                param_tag: None,
            })
            .collect(),
        vias: Vec::new(),
        bondwires: Vec::new(),
        ports: (1..)
            .zip(ports)
            .map(|(index, &(x, y, width_nm, direction_deg))| Port {
                index,
                name: format!("P{index}"),
                kind: PortKind::Edge,
                z0_ohm: 50.0,
                positive: PortTerminal {
                    layer: "TopMetal2".into(),
                    center_nm: Point2Nm::new(x, y),
                    width_nm,
                    direction_deg,
                    net: Some("RF".into()),
                },
                negative: None,
            })
            .collect(),
    }
}

fn config(tier: SolverTier, frequencies: &[f64]) -> SolveConfig {
    let mut cfg = SolveConfig {
        tier,
        ..SolveConfig::default()
    };
    cfg.sweep.f_start_hz = frequencies[0];
    cfg.sweep.f_stop_hz = frequencies[frequencies.len() - 1];
    cfg.sweep.explicit_freqs_hz = Some(frequencies.to_vec());
    cfg
}

fn mesh(scene: &Scene) -> Result<PeecModel> {
    build_peec_model(scene, &config(SolverTier::Peec, &[1.0e9, 30.0e9]))
}

/// Error that rejects the mesh of a scene.
fn rejection(scene: &Scene) -> String {
    let e = mesh(scene).expect_err("the mesh leaves metal open");
    assert_eq!(e.code(), "EMS_PEEC_DISCONNECTED", "{e}");
    e.to_string()
}

/// 90 degree bend, 8 um wide, whose outer side alone is cut.
fn bend() -> Polygon2Nm {
    ring(&[
        (-80_000, -4_000),
        (-4_000, -4_000),
        (4_000, 4_000),
        (4_000, 80_000),
        (-4_000, 80_000),
        (-4_000, 4_000),
        (-80_000, 4_000),
    ])
}

/// Signal trace of a CPW delay line: 8 um wide, two detours, four bends cut on their outer side.
fn meander() -> Polygon2Nm {
    ring(&[
        (-145_000, -4_000),
        (-91_000, -4_000),
        (-83_000, 4_000),
        (-83_000, 36_000),
        (-33_000, 36_000),
        (-33_000, 4_000),
        (-25_000, -4_000),
        (145_000, -4_000),
        (145_000, 4_000),
        (-25_000, 4_000),
        (-25_000, 36_000),
        (-33_000, 44_000),
        (-83_000, 44_000),
        (-91_000, 36_000),
        (-91_000, 4_000),
        (-145_000, 4_000),
    ])
}

/// Line with an open stub, drawn as one polygon or as two bars.
fn stub(as_one: bool) -> Vec<Polygon2Nm> {
    if as_one {
        vec![ring(&[
            (0, -4_000),
            (300_000, -4_000),
            (300_000, 4_000),
            (114_000, 4_000),
            (114_000, 104_000),
            (106_000, 104_000),
            (106_000, 4_000),
            (0, 4_000),
        ])]
    } else {
        vec![
            Polygon2Nm::rect(0, -4_000, 300_000, 4_000),
            Polygon2Nm::rect(106_000, 0, 114_000, 104_000),
        ]
    }
}

const LINE_PORTS: [(i64, i64, i64, f64); 2] = [(0, 0, 8_000, 180.0), (300_000, 0, 8_000, 0.0)];

/// Two pads joined by a neck that is narrower than the grid pitch and lies between its lines.
fn dumbbell() -> Polygon2Nm {
    ring(&[
        (0, 0),
        (60_000, 0),
        (60_000, 21_000),
        (180_000, 21_000),
        (180_000, 0),
        (240_000, 0),
        (240_000, 60_000),
        (180_000, 60_000),
        (180_000, 23_000),
        (60_000, 23_000),
        (60_000, 60_000),
        (0, 60_000),
    ])
}

#[test]
fn a_chamfer_on_one_side_becomes_a_corner_cell_of_the_same_area() {
    for (polygon, arms, corners) in [(bend(), 2, 1), (meander(), 5, 4)] {
        let cells = try_decompose_ribbon_rects(&polygon).expect("constant-width ribbon");
        assert_eq!(cells.iter().filter(|c| !c.corner).count(), arms);
        assert_eq!(cells.iter().filter(|c| c.corner).count(), corners);

        // The cells hold all the metal, and each starts where the previous one ends.
        let area = |outer: &[Point2Nm]| 0.5 * Polygon2Nm::ring_signed_area2(outer) as f64;
        let sum: f64 = cells.iter().map(|c| area(&c.rect)).sum();
        assert!((sum / area(&polygon.outer) - 1.0).abs() < 1.0e-4, "{sum}");
        for pair in cells.windows(2) {
            let [_, a, b, _] = pair[0].rect;
            let [d, _, _, c] = pair[1].rect;
            let gap = [a.x + b.x - c.x - d.x, a.y + b.y - c.y - d.y];
            assert!(gap.iter().all(|g| g.abs() <= 4), "{pair:?}");
        }

        // Neither the winding nor the first vertex matters.
        for start in 0..polygon.outer.len() {
            let mut same = polygon.clone();
            same.outer.rotate_left(start);
            assert_eq!(try_decompose_ribbon_rects(&same).as_ref(), Some(&cells));
            same.outer.reverse();
            assert_eq!(try_decompose_ribbon_rects(&same).as_ref(), Some(&cells));
        }
    }
}

#[test]
fn shapes_that_are_not_ribbons_get_no_corner_cells() {
    let house = ring(&[
        (0, 0),
        (60_000, 0),
        (60_000, 60_000),
        (30_000, 90_000),
        (0, 60_000),
    ]);
    let cut_plate = ring(&[
        (0, 0),
        (90_000, 0),
        (90_000, 60_000),
        (60_000, 90_000),
        (30_000, 90_000),
        (0, 60_000),
    ]);
    for polygon in [
        house,
        cut_plate,
        dumbbell(),
        stub(true).remove(0),
        rustems_geom::circle_polygon(Point2Nm::new(0, 0), 40_000, 8),
    ] {
        assert_eq!(try_decompose_ribbon_rects(&polygon), None, "{polygon:?}");
    }
}

#[test]
fn a_meander_with_chamfered_bends_conducts_like_the_full_wave_solution() {
    let grounds = [
        Polygon2Nm::rect(-145_000, -34_000, 145_000, -14_000),
        Polygon2Nm::rect(-145_000, 54_000, 145_000, 74_000),
    ];
    let mut scene = scene(
        &[&[meander()][..], &grounds].concat(),
        &[(-145_000, 0, 8_000, 180.0), (145_000, 0, 8_000, 0.0)],
    );
    for ground in &mut scene.conductors[1..] {
        ground.net = "GND".into();
    }
    for port in &mut scene.ports {
        port.negative = Some(PortTerminal {
            center_nm: Point2Nm::new(port.positive.center_nm.x, -24_000),
            width_nm: 20_000,
            net: Some("GND".into()),
            ..port.positive.clone()
        });
    }
    let frequencies = [2.0e9, 56.0e9];
    let s21 = |tier| {
        let cfg = config(tier, &frequencies);
        let out = solve_scene(&scene, &cfg, DeviceChoice::Cpu).expect("solve");
        assert_eq!(out.resolved_tier, tier);
        [0, 1].map(|i| out.network.s_matrices[i].get(1, 0))
    };
    let (peec, full_wave) = (s21(SolverTier::Peec), s21(SolverTier::FullWave));
    assert!(full_wave[0].norm() > 0.99, "{full_wave:?}");
    for (a, b) in peec.iter().zip(&full_wave) {
        let ratio = a / b;
        let (db, degrees) = (20.0 * ratio.norm().log10(), ratio.arg().to_degrees());
        assert!(
            db.abs() < 0.1 && degrees.abs() < 1.0,
            "{db} dB, {degrees} degrees"
        );
    }
}

#[test]
fn a_branch_that_the_grid_misses_is_an_error() {
    let message = rejection(&scene(&stub(true), &LINE_PORTS));
    assert!(
        message.contains("conductor 1 (net 'RF') on layer 'TopMetal2'"),
        "{message}"
    );
    assert!(message.contains("near (114000, 104000) nm"), "{message}");
    // Drawn as two bars, the branch is meshed and joined.
    let model = mesh(&scene(&stub(false), &LINE_PORTS)).unwrap();
    assert!(model.nodes.iter().any(|n| n.pos[1] > 100.0e-6));
}

#[test]
fn a_neck_that_the_grid_misses_is_an_error() {
    let ports = [(0, 30_000, 60_000, 180.0), (240_000, 30_000, 60_000, 0.0)];
    let mut dumbbell = scene(&[dumbbell()], &ports);
    assert!(rejection(&dumbbell).contains("splits it into separate parts"));

    // The grid of a plane is coarse by design, but its ports must stay joined.
    dumbbell.conductors[0].role_override = Some(ConductorRole::Plane);
    assert!(rejection(&dumbbell).contains("leaves its ports apart"));
    dumbbell.ports.truncate(1);
    mesh(&dumbbell).unwrap();
}

#[test]
fn bars_that_cross_between_mesh_stations_are_an_error() {
    let line = Polygon2Nm::rect(0, -4_000, 300_000, 4_000);
    let crossing = Polygon2Nm::rect(106_000, -61_000, 114_000, 120_000);
    let message = rejection(&scene(&[line.clone(), crossing], &LINE_PORTS));
    assert!(
        message.contains("does not join it to conductor 1"),
        "{message}"
    );
    // Two arms that end on the line join it, and a bar beside the line need not.
    let arms = [
        line.clone(),
        Polygon2Nm::rect(106_000, -61_000, 114_000, 0),
        Polygon2Nm::rect(106_000, 0, 114_000, 120_000),
    ];
    mesh(&scene(&arms, &LINE_PORTS)).unwrap();
    let beside = Polygon2Nm::rect(0, 9_000, 300_000, 17_000);
    mesh(&scene(&[line, beside], &LINE_PORTS)).unwrap();
}

#[test]
fn cells_on_both_sides_of_a_slit_are_not_joined() {
    // The slit is narrower than the pitch and lies between two grid lines.
    let slotted = ring(&[
        (0, 0),
        (120_000, 0),
        (120_000, 120_000),
        (66_000, 120_000),
        (66_000, 30_000),
        (64_000, 30_000),
        (64_000, 120_000),
        (0, 120_000),
    ]);
    let ports = [(0, 60_000, 40_000, 180.0), (120_000, 60_000, 40_000, 0.0)];
    let mut scene = scene(&[slotted], &ports);
    let across = |scene: &Scene| {
        let model = mesh(scene).unwrap();
        let (slit, bottom) = (65.0e-6, 30.0e-6);
        model
            .branches
            .iter()
            .filter(|b| (b.p_start[0] - slit) * (b.p_end[0] - slit) < 0.0)
            .map(|b| b.mid[1])
            .partition::<Vec<f64>, _>(|&y| y < bottom)
    };
    let (below, over) = across(&scene);
    assert!(!below.is_empty() && over.is_empty(), "{below:?} {over:?}");
    scene.conductors[0].role_override = Some(ConductorRole::Plane);
    assert!(!across(&scene).1.is_empty());
}

#[test]
fn the_automatic_tier_solves_what_peec_cannot_mesh() {
    // The line is far shorter than a twentieth of the wavelength.
    let cfg = config(SolverTier::Auto, &[1.0e9]);
    let tier = |as_one| {
        solve_scene(&scene(&stub(as_one), &LINE_PORTS), &cfg, DeviceChoice::Cpu)
            .expect("solve")
            .resolved_tier
    };
    assert_eq!(tier(false), SolverTier::Peec);
    assert_eq!(tier(true), SolverTier::FullWave);
}
