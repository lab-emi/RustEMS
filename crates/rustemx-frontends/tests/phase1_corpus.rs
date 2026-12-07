// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Phase 1 golden corpus & hostile negative-control integration tests covering:
//! - All 6 IHP SG13G2 GDSII RF passive fixtures + 3D bondwire scene
//! - All 4 valid KiCad 10 `.kicad_pcb` RF fixtures
//! - All 4 hostile KiCad negative controls (coded diagnostics, zero panics)
//! - Round-trip `apply_kicad_edits` trace-width, zone-clearance, and via-fence edits

use std::path::PathBuf;

use rustemx_frontends::{
    KicadEditOp, KicadImportOptions, PortMap, UnfilledZonePolicy, apply_kicad_edits,
    import_gds_scene, import_kicad_pcb,
};
use rustemx_geom::{MeshConfig, ResourceLimits, Scene, build_rwg_mesh, crop_scene_to_roi};
use rustemx_stack::ihp_sg13g2_stackup;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

#[test]
fn all_ic_gds_fixtures_parse_crop_and_mesh_cleanly() {
    let ic_dir = fixtures_dir().join("ic");
    let limits = ResourceLimits::default();
    let gds_files = [
        ("ihp_ind_1turn_oct.gds", 2),
        ("ihp_ind_3turn_oct.gds", 2),
        ("ihp_ind_3turn_pgs.gds", 2),
        ("ihp_xfmr_1to1_balun.gds", 4),
        ("ihp_cpw_50ohm_tm2.gds", 2),
        ("ihp_rfcmim_cap.gds", 2),
    ];
    for (fname, expected_ports) in gds_files {
        let path = ic_dir.join(fname);
        let scene = import_gds_scene(&path, None, ihp_sg13g2_stackup(), None, &limits)
            .unwrap_or_else(|e| panic!("failed to import {fname}: {e}"));
        assert_eq!(scene.ports.len(), expected_ports, "{fname} port count");
        let cropped = crop_scene_to_roi(&scene, &[], 50_000);
        let mesh = build_rwg_mesh(&cropped, &MeshConfig::default(), &limits)
            .unwrap_or_else(|e| panic!("failed to mesh {fname}: {e}"));
        assert!(mesh.triangles.len() >= 10, "{fname} triangles");
        assert!(mesh.edges.len() >= 10, "{fname} edges");
        assert_eq!(mesh.port_attachments.len(), expected_ports);
    }

    // Also verify 3D bondwire scene
    let bw = Scene::load_json(ic_dir.join("ihp_bondwire_pad.scene.json"), &limits)
        .expect("bondwire scene");
    let bw_mesh = build_rwg_mesh(&bw, &MeshConfig::default(), &limits).expect("bondwire mesh");
    assert_eq!(bw_mesh.wire_segments.len(), 8);
    assert_eq!(bw_mesh.port_attachments.len(), 2);
}

#[test]
fn all_valid_kicad_pcb_fixtures_parse_and_mesh_cleanly() {
    let pcb_dir = fixtures_dir().join("pcb");
    let limits = ResourceLimits::default();
    let cases = [
        ("ro4350b_2l_microstrip_gcpw", 2),
        ("ro4350b_4l_via_transition", 2),
        ("ro4350b_2l_diff_coupler", 4),
        ("ro4350b_4l_28ghz_cob_launch", 3),
    ];
    for (stem, expected_ports) in cases {
        let pcb = pcb_dir.join(format!("{stem}.kicad_pcb"));
        let pm = PortMap::load_json(pcb_dir.join(format!("{stem}.ports.json")))
            .unwrap_or_else(|e| panic!("port map for {stem}: {e}"));
        let opts = KicadImportOptions {
            port_map: Some(pm),
            unfilled_zone_policy: UnfilledZonePolicy::StrictError,
            ..KicadImportOptions::default()
        };
        let scene = import_kicad_pcb(&pcb, &opts, &limits)
            .unwrap_or_else(|e| panic!("failed to import {stem}: {e}"));
        assert_eq!(scene.ports.len(), expected_ports, "{stem} ports");
        let mesh = build_rwg_mesh(&scene, &MeshConfig::default(), &limits)
            .unwrap_or_else(|e| panic!("failed to mesh {stem}: {e}"));
        assert!(mesh.triangles.len() >= 50, "{stem} tris");
        assert_eq!(mesh.port_attachments.len(), expected_ports);
    }
}

#[test]
fn hostile_kicad_controls_fail_loudly_with_coded_diagnostics() {
    let hostile = fixtures_dir().join("pcb/hostile");
    let limits = ResourceLimits::default();
    let opts = KicadImportOptions::default();

    let expected = [
        ("unfilled_zone.kicad_pcb", "EMX_KICAD_UNFILLED_ZONE"),
        ("missing_eps_r.kicad_pcb", "EMX_KICAD_MISSING_EPSILON_R"),
        ("malformed_sexpr.kicad_pcb", "EMX_KICAD_PARSE_ERROR"),
        ("unknown_primitive.kicad_pcb", "EMX_KICAD_UNKNOWN_PRIMITIVE"),
    ];
    for (fname, code) in expected {
        let err = import_kicad_pcb(hostile.join(fname), &opts, &limits)
            .expect_err(&format!("{fname} must be rejected"));
        assert_eq!(err.code(), code, "wrong diagnostic code for {fname}: {err}");
    }

    // Resource cap negative control
    let tight_limits = ResourceLimits {
        max_polygons: 2,
        ..ResourceLimits::default()
    };
    let pcb = fixtures_dir().join("pcb/ro4350b_2l_microstrip_gcpw.kicad_pcb");
    let err = import_kicad_pcb(&pcb, &opts, &tight_limits).expect_err("must hit polygon cap");
    assert_eq!(err.code(), "EMX_LIMIT_POLYGONS");
}

#[test]
fn kicad_back_annotation_roundtrips_cleanly() {
    let pcb = fixtures_dir().join("pcb/ro4350b_2l_microstrip_gcpw.kicad_pcb");
    let src = std::fs::read_to_string(&pcb).expect("read pcb");
    let ops = vec![
        KicadEditOp::SetTraceWidth {
            net: "RF_GCPW".into(),
            layer: Some("F.Cu".into()),
            width_mm: 0.44,
        },
        KicadEditOp::SetZoneClearance {
            net: "GND".into(),
            layer: Some("F.Cu".into()),
            clearance_mm: 0.22,
        },
        KicadEditOp::SetViaFenceOffset {
            net: "GND".into(),
            center_y_mm: 3.0,
            half_spacing_mm: 1.15,
        },
    ];
    let (edited, receipt) = apply_kicad_edits(&src, &ops).expect("apply edits");
    assert_eq!(receipt.edits_applied, 20);
    assert!(edited.contains("0.440000"));
    assert!(edited.contains("0.220000"));
}
