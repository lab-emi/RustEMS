// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Embedded foundry RFIC (`ihp-sg13g2`, `sky130A`, `gf180mcuD`) and RF PCB
//! (`ro4350b-2l`, `ro4350b-4l`, `fr4-4l`) stackup presets.

use crate::conductor::RoughnessModel;
use crate::dispersion::DielectricModel;
use crate::error::{Result, StackError};
use crate::stackup::{
    BoundaryKind, ConductorLayer, ConductorRole, DielectricLayer, GdsLayerPair, STACKUP_SCHEMA,
    Stackup, StackupDomain, ViaLayer,
};

/// Returns an embedded stackup preset by name (case-insensitive aliases supported).
pub fn preset_stackup(name: &str) -> Result<Stackup> {
    let key = name.trim().to_ascii_lowercase();
    let stack = match key.as_str() {
        "ihp-sg13g2" | "sg13g2" | "ihp" => ihp_sg13g2_stackup(),
        "sky130a" | "sky130" => sky130a_stackup(),
        "gf180mcud" | "gf180mcu" | "gf180" => gf180mcud_stackup(),
        "ro4350b-2l" | "ro4350b_2l" | "ro4350b" => ro4350b_2l_stackup(),
        "ro4350b-4l" | "ro4350b_4l" => ro4350b_4l_stackup(),
        "fr4-4l" | "fr4_4l" | "fr4" => fr4_4l_stackup(),
        _ => return Err(StackError::UnknownPreset(name.to_owned())),
    };
    stack.validate()?;
    Ok(stack)
}

/// Lists canonical preset names.
#[must_use]
pub const fn preset_names() -> &'static [&'static str] {
    &[
        "ihp-sg13g2",
        "sky130A",
        "gf180mcuD",
        "ro4350b-2l",
        "ro4350b-4l",
        "fr4-4l",
    ]
}

/// IHP SG13G2 BiCMOS 130 nm RF stackup (aligned with `RustRCX` metal heights, sheet
/// resistances, and GDSII layer numbers, plus 200 µm lossy 50 Ohm-cm silicon substrate).
#[must_use]
pub fn ihp_sg13g2_stackup() -> Stackup {
    // z = 0 nm is the top of the silicon substrate (matching RustRCX / SG13G2_nosub.xml).
    // Silicon substrate occupies [-200_000 nm, 0 nm] over backside PEC wafer chuck.
    let dielectrics = vec![
        DielectricLayer {
            name: "SiSubstrate".into(),
            z_bottom_nm: -200_000,
            z_top_nm: 0,
            model: DielectricModel::Constant {
                eps_r: 11.9,
                tan_delta: 0.0,
                // Standard IHP SG13G2 50 Ohm-cm p-type RF substrate -> 2.0 S/m.
                sigma_s_per_m: 2.0,
            },
        },
        DielectricLayer {
            name: "SiO2".into(),
            z_bottom_nm: 0,
            z_top_nm: 15_730,
            model: DielectricModel::Constant {
                eps_r: 4.1,
                tan_delta: 0.0005,
                sigma_s_per_m: 0.0,
            },
        },
        DielectricLayer {
            name: "Passivation".into(),
            z_bottom_nm: 15_730,
            z_top_nm: 16_130,
            model: DielectricModel::Constant {
                eps_r: 6.6,
                tan_delta: 0.001,
                sigma_s_per_m: 0.0,
            },
        },
        DielectricLayer {
            name: "Air".into(),
            z_bottom_nm: 16_130,
            z_top_nm: 500_000,
            model: DielectricModel::Constant {
                eps_r: 1.0,
                tan_delta: 0.0,
                sigma_s_per_m: 0.0,
            },
        },
    ];

    // Conductivities matched to nominal sheet resistance R_sq = 1 / (sigma * t):
    // Metal1: t=0.42 um, R_sq=0.110 -> sigma = 2.1645e7 S/m
    // Metal2..5: t=0.49 um, R_sq=0.088 -> sigma = 2.3191e7 S/m
    // TopMetal1: t=2.00 um, R_sq=0.018 -> sigma = 2.7778e7 S/m
    // TopMetal2: t=3.00 um, R_sq=0.011 -> sigma = 3.0303e7 S/m
    let conductors = vec![
        ConductorLayer {
            name: "GatPoly".into(),
            role: ConductorRole::PolyOrDiff,
            z_bottom_nm: 400,
            thickness_nm: 160,
            sigma_s_per_m: 8.928_571e5, // 7.0 Ohm/sq
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(5, 0)],
            gds_label: vec![GdsLayerPair::new(5, 1), GdsLayerPair::new(5, 2)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal1".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 1_040,
            thickness_nm: 420,
            sigma_s_per_m: 2.164_502e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(8, 0)],
            gds_label: vec![
                GdsLayerPair::new(8, 1),
                GdsLayerPair::new(8, 2),
                GdsLayerPair::new(8, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal2".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 2_000,
            thickness_nm: 490,
            sigma_s_per_m: 2.319_109e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(10, 0)],
            gds_label: vec![
                GdsLayerPair::new(10, 1),
                GdsLayerPair::new(10, 2),
                GdsLayerPair::new(10, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal3".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 3_030,
            thickness_nm: 490,
            sigma_s_per_m: 2.319_109e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(30, 0)],
            gds_label: vec![
                GdsLayerPair::new(30, 1),
                GdsLayerPair::new(30, 2),
                GdsLayerPair::new(30, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal4".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 4_060,
            thickness_nm: 490,
            sigma_s_per_m: 2.319_109e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(50, 0)],
            gds_label: vec![
                GdsLayerPair::new(50, 1),
                GdsLayerPair::new(50, 2),
                GdsLayerPair::new(50, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal5".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 5_090,
            thickness_nm: 490,
            sigma_s_per_m: 2.319_109e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(67, 0)],
            gds_label: vec![
                GdsLayerPair::new(67, 1),
                GdsLayerPair::new(67, 2),
                GdsLayerPair::new(67, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "MIM".into(),
            role: ConductorRole::MimPlate,
            z_bottom_nm: 5_604,
            thickness_nm: 150,
            sigma_s_per_m: 6.666_667e6,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(36, 0)],
            gds_label: vec![],
            kicad_name: None,
        },
        ConductorLayer {
            name: "TopMetal1".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 6_430,
            thickness_nm: 2_000,
            sigma_s_per_m: 2.777_778e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(126, 0)],
            gds_label: vec![
                GdsLayerPair::new(126, 1),
                GdsLayerPair::new(126, 2),
                GdsLayerPair::new(126, 25),
            ],
            kicad_name: None,
        },
        ConductorLayer {
            name: "TopMetal2".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 11_230,
            thickness_nm: 3_000,
            sigma_s_per_m: 3.030_303e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(134, 0)],
            gds_label: vec![
                GdsLayerPair::new(134, 1),
                GdsLayerPair::new(134, 2),
                GdsLayerPair::new(134, 25),
            ],
            kicad_name: None,
        },
    ];

    let vias = vec![
        ViaLayer {
            name: "Via1".into(),
            lower_layer: "Metal1".into(),
            upper_layer: "Metal2".into(),
            z_bottom_nm: 1_460,
            thickness_nm: 540,
            sigma_s_per_m: 1.66e6,
            resistance_ohm_per_cut: Some(9.0),
            gds_cut: vec![GdsLayerPair::new(19, 0)],
        },
        ViaLayer {
            name: "Via2".into(),
            lower_layer: "Metal2".into(),
            upper_layer: "Metal3".into(),
            z_bottom_nm: 2_490,
            thickness_nm: 540,
            sigma_s_per_m: 1.66e6,
            resistance_ohm_per_cut: Some(9.0),
            gds_cut: vec![GdsLayerPair::new(29, 0)],
        },
        ViaLayer {
            name: "Via3".into(),
            lower_layer: "Metal3".into(),
            upper_layer: "Metal4".into(),
            z_bottom_nm: 3_520,
            thickness_nm: 540,
            sigma_s_per_m: 1.66e6,
            resistance_ohm_per_cut: Some(9.0),
            gds_cut: vec![GdsLayerPair::new(49, 0)],
        },
        ViaLayer {
            name: "Via4".into(),
            lower_layer: "Metal4".into(),
            upper_layer: "Metal5".into(),
            z_bottom_nm: 4_550,
            thickness_nm: 540,
            sigma_s_per_m: 1.66e6,
            resistance_ohm_per_cut: Some(9.0),
            gds_cut: vec![GdsLayerPair::new(66, 0)],
        },
        ViaLayer {
            name: "Vmim".into(),
            lower_layer: "MIM".into(),
            upper_layer: "TopMetal1".into(),
            z_bottom_nm: 5_754,
            thickness_nm: 676,
            sigma_s_per_m: 1.74e6,
            resistance_ohm_per_cut: Some(2.2),
            gds_cut: vec![GdsLayerPair::new(129, 0)],
        },
        ViaLayer {
            name: "TopVia1".into(),
            lower_layer: "Metal5".into(),
            upper_layer: "TopMetal1".into(),
            z_bottom_nm: 5_580,
            thickness_nm: 850,
            sigma_s_per_m: 2.19e6,
            resistance_ohm_per_cut: Some(2.2),
            gds_cut: vec![GdsLayerPair::new(125, 0)],
        },
        ViaLayer {
            name: "TopVia2".into(),
            lower_layer: "TopMetal1".into(),
            upper_layer: "TopMetal2".into(),
            z_bottom_nm: 8_430,
            thickness_nm: 2_800,
            sigma_s_per_m: 3.14e6,
            resistance_ohm_per_cut: Some(1.1),
            gds_cut: vec![GdsLayerPair::new(133, 0)],
        },
    ];

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "ihp-sg13g2".into(),
        domain: StackupDomain::Ic,
        bottom_boundary: BoundaryKind::PerfectElectricConductor,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics,
        conductors,
        vias,
    }
}

/// SkyWater SKY130A 130 nm CMOS stackup (aligned with `RustRCX`).
#[must_use]
pub fn sky130a_stackup() -> Stackup {
    let dielectrics = vec![
        DielectricLayer {
            name: "SiSubstrate".into(),
            z_bottom_nm: -200_000,
            z_top_nm: 0,
            model: DielectricModel::Constant {
                eps_r: 11.9,
                tan_delta: 0.0,
                sigma_s_per_m: 10.0, // ~10 Ohm-cm substrate
            },
        },
        DielectricLayer {
            name: "ILD".into(),
            z_bottom_nm: 0,
            z_top_nm: 7_231,
            model: DielectricModel::Constant {
                eps_r: 4.1,
                tan_delta: 0.0005,
                sigma_s_per_m: 0.0,
            },
        },
        DielectricLayer {
            name: "Nitride".into(),
            z_bottom_nm: 7_231,
            z_top_nm: 7_831,
            model: DielectricModel::Constant {
                eps_r: 7.5,
                tan_delta: 0.001,
                sigma_s_per_m: 0.0,
            },
        },
        DielectricLayer {
            name: "Air".into(),
            z_bottom_nm: 7_831,
            z_top_nm: 500_000,
            model: DielectricModel::Constant {
                eps_r: 1.0,
                tan_delta: 0.0,
                sigma_s_per_m: 0.0,
            },
        },
    ];

    let conductors = vec![
        ConductorLayer {
            name: "met1".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 1_376,
            thickness_nm: 360,
            sigma_s_per_m: 2.222_222e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(68, 20)],
            gds_label: vec![GdsLayerPair::new(68, 5), GdsLayerPair::new(68, 16)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "met2".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 2_006,
            thickness_nm: 360,
            sigma_s_per_m: 2.222_222e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(69, 20)],
            gds_label: vec![GdsLayerPair::new(69, 5), GdsLayerPair::new(69, 16)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "met3".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 2_786,
            thickness_nm: 845,
            sigma_s_per_m: 2.517_940e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(70, 20)],
            gds_label: vec![GdsLayerPair::new(70, 5), GdsLayerPair::new(70, 16)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "met4".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 4_021,
            thickness_nm: 845,
            sigma_s_per_m: 2.517_940e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(71, 20)],
            gds_label: vec![GdsLayerPair::new(71, 5), GdsLayerPair::new(71, 16)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "met5".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 5_371,
            thickness_nm: 1_260,
            sigma_s_per_m: 2.736_727e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(72, 20)],
            gds_label: vec![GdsLayerPair::new(72, 5), GdsLayerPair::new(72, 16)],
            kicad_name: None,
        },
    ];

    let vias = vec![
        ViaLayer {
            name: "via".into(),
            lower_layer: "met1".into(),
            upper_layer: "met2".into(),
            z_bottom_nm: 1_736,
            thickness_nm: 270,
            sigma_s_per_m: 2.67e6,
            resistance_ohm_per_cut: Some(4.5),
            gds_cut: vec![GdsLayerPair::new(68, 44)],
        },
        ViaLayer {
            name: "via2".into(),
            lower_layer: "met2".into(),
            upper_layer: "met3".into(),
            z_bottom_nm: 2_366,
            thickness_nm: 420,
            sigma_s_per_m: 3.08e6,
            resistance_ohm_per_cut: Some(3.41),
            gds_cut: vec![GdsLayerPair::new(69, 44)],
        },
        ViaLayer {
            name: "via3".into(),
            lower_layer: "met3".into(),
            upper_layer: "met4".into(),
            z_bottom_nm: 3_631,
            thickness_nm: 390,
            sigma_s_per_m: 2.86e6,
            resistance_ohm_per_cut: Some(3.41),
            gds_cut: vec![GdsLayerPair::new(70, 44)],
        },
        ViaLayer {
            name: "via4".into(),
            lower_layer: "met4".into(),
            upper_layer: "met5".into(),
            z_bottom_nm: 4_866,
            thickness_nm: 505,
            sigma_s_per_m: 2.08e6,
            resistance_ohm_per_cut: Some(0.38),
            gds_cut: vec![GdsLayerPair::new(71, 44)],
        },
    ];

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "sky130A".into(),
        domain: StackupDomain::Ic,
        bottom_boundary: BoundaryKind::PerfectElectricConductor,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics,
        conductors,
        vias,
    }
}

/// GlobalFoundries GF180MCU D 180 nm CMOS stackup (aligned with `RustRCX`).
#[must_use]
pub fn gf180mcud_stackup() -> Stackup {
    let dielectrics = vec![
        DielectricLayer {
            name: "SiSubstrate".into(),
            z_bottom_nm: -200_000,
            z_top_nm: 0,
            model: DielectricModel::Constant {
                eps_r: 11.9,
                tan_delta: 0.0,
                sigma_s_per_m: 10.0,
            },
        },
        DielectricLayer {
            name: "ILD".into(),
            z_bottom_nm: 0,
            z_top_nm: 9_000,
            model: DielectricModel::Constant {
                eps_r: 4.1,
                tan_delta: 0.0005,
                sigma_s_per_m: 0.0,
            },
        },
        DielectricLayer {
            name: "Air".into(),
            z_bottom_nm: 9_000,
            z_top_nm: 500_000,
            model: DielectricModel::Constant {
                eps_r: 1.0,
                tan_delta: 0.0,
                sigma_s_per_m: 0.0,
            },
        },
    ];

    let conductors = vec![
        ConductorLayer {
            name: "Metal1".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 1_230,
            thickness_nm: 550,
            sigma_s_per_m: 2.020_202e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(34, 0)],
            gds_label: vec![GdsLayerPair::new(34, 10)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal2".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 2_380,
            thickness_nm: 550,
            sigma_s_per_m: 2.020_202e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(36, 0)],
            gds_label: vec![GdsLayerPair::new(36, 10)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal3".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 3_530,
            thickness_nm: 550,
            sigma_s_per_m: 2.020_202e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(42, 0)],
            gds_label: vec![GdsLayerPair::new(42, 10)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal4".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 4_680,
            thickness_nm: 550,
            sigma_s_per_m: 2.020_202e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(46, 0)],
            gds_label: vec![GdsLayerPair::new(46, 10)],
            kicad_name: None,
        },
        ConductorLayer {
            name: "Metal5".into(),
            role: ConductorRole::Signal,
            z_bottom_nm: 5_830,
            thickness_nm: 1_100,
            sigma_s_per_m: 2.272_727e7,
            roughness: RoughnessModel::Smooth,
            gds_drawing: vec![GdsLayerPair::new(81, 0)],
            gds_label: vec![GdsLayerPair::new(81, 10)],
            kicad_name: None,
        },
    ];

    let vias = vec![
        ViaLayer {
            name: "Via1".into(),
            lower_layer: "Metal1".into(),
            upper_layer: "Metal2".into(),
            z_bottom_nm: 1_780,
            thickness_nm: 600,
            sigma_s_per_m: 2.0e6,
            resistance_ohm_per_cut: Some(4.5),
            gds_cut: vec![GdsLayerPair::new(35, 0)],
        },
        ViaLayer {
            name: "Via2".into(),
            lower_layer: "Metal2".into(),
            upper_layer: "Metal3".into(),
            z_bottom_nm: 2_930,
            thickness_nm: 600,
            sigma_s_per_m: 2.0e6,
            resistance_ohm_per_cut: Some(4.5),
            gds_cut: vec![GdsLayerPair::new(38, 0)],
        },
        ViaLayer {
            name: "Via3".into(),
            lower_layer: "Metal3".into(),
            upper_layer: "Metal4".into(),
            z_bottom_nm: 4_080,
            thickness_nm: 600,
            sigma_s_per_m: 2.0e6,
            resistance_ohm_per_cut: Some(4.5),
            gds_cut: vec![GdsLayerPair::new(40, 0)],
        },
        ViaLayer {
            name: "Via4".into(),
            lower_layer: "Metal4".into(),
            upper_layer: "Metal5".into(),
            z_bottom_nm: 5_230,
            thickness_nm: 600,
            sigma_s_per_m: 2.0e6,
            resistance_ohm_per_cut: Some(4.5),
            gds_cut: vec![GdsLayerPair::new(41, 0)],
        },
    ];

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "gf180mcuD".into(),
        domain: StackupDomain::Ic,
        bottom_boundary: BoundaryKind::PerfectElectricConductor,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics,
        conductors,
        vias,
    }
}

/// 2-layer Rogers RO4350B (`0.254 mm` / 10 mil core, `1 oz` / 35 µm Cu, Djordjevic-Sarkar
/// dispersion $\varepsilon_r=3.66, \tan\delta=0.0037$ at 10 GHz, Huray copper roughness).
#[must_use]
pub fn ro4350b_2l_stackup() -> Stackup {
    let ro4350b = DielectricModel::DjordjevicSarkar {
        eps_r_ref: 3.66,
        tan_delta_ref: 0.0037,
        f_ref_hz: 10.0e9,
        f_low_hz: 1.0e4,
        f_high_hz: 1.0e12,
        sigma_s_per_m: 0.0,
    };
    let cu_rough = RoughnessModel::HuraySnowball {
        snowball_radius_um: 0.5,
        surface_ratio: 1.5,
    };

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "ro4350b-2l".into(),
        domain: StackupDomain::Pcb,
        bottom_boundary: BoundaryKind::PerfectElectricConductor,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics: vec![
            DielectricLayer {
                name: "RO4350B_Core".into(),
                z_bottom_nm: 0,
                z_top_nm: 254_000,
                model: ro4350b,
            },
            DielectricLayer {
                name: "Air".into(),
                z_bottom_nm: 254_000,
                z_top_nm: 5_000_000,
                model: DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
        ],
        conductors: vec![
            ConductorLayer {
                name: "B.Cu".into(),
                role: ConductorRole::Plane,
                z_bottom_nm: -35_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("B.Cu".into()),
            },
            ConductorLayer {
                name: "F.Cu".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: 254_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("F.Cu".into()),
            },
        ],
        vias: vec![ViaLayer {
            name: "ThruVia".into(),
            lower_layer: "B.Cu".into(),
            upper_layer: "F.Cu".into(),
            z_bottom_nm: 0,
            thickness_nm: 254_000,
            sigma_s_per_m: 5.8e7,
            resistance_ohm_per_cut: None,
            gds_cut: vec![],
        }],
    }
}

/// 4-layer Rogers RO4350B / RO4450F hybrid RF stackup (`0.254 mm` top core, `0.508 mm` middle
/// prepreg, `0.254 mm` bottom core, `35 µm` Cu on `F.Cu`, `In1.Cu`, `In2.Cu`, `B.Cu`).
#[must_use]
pub fn ro4350b_4l_stackup() -> Stackup {
    let ro4350b = DielectricModel::DjordjevicSarkar {
        eps_r_ref: 3.66,
        tan_delta_ref: 0.0037,
        f_ref_hz: 10.0e9,
        f_low_hz: 1.0e4,
        f_high_hz: 1.0e12,
        sigma_s_per_m: 0.0,
    };
    let ro4450f = DielectricModel::DjordjevicSarkar {
        eps_r_ref: 3.52,
        tan_delta_ref: 0.0040,
        f_ref_hz: 10.0e9,
        f_low_hz: 1.0e4,
        f_high_hz: 1.0e12,
        sigma_s_per_m: 0.0,
    };
    let cu_rough = RoughnessModel::HuraySnowball {
        snowball_radius_um: 0.5,
        surface_ratio: 1.5,
    };

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "ro4350b-4l".into(),
        domain: StackupDomain::Pcb,
        bottom_boundary: BoundaryKind::OpenHalfSpace,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics: vec![
            DielectricLayer {
                name: "AirBottom".into(),
                z_bottom_nm: -5_000_000,
                z_top_nm: 0,
                model: DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
            DielectricLayer {
                name: "RO4350B_Bot".into(),
                z_bottom_nm: 0,
                z_top_nm: 254_000,
                model: ro4350b.clone(),
            },
            DielectricLayer {
                name: "RO4450F_Mid".into(),
                z_bottom_nm: 254_000,
                z_top_nm: 762_000,
                model: ro4450f,
            },
            DielectricLayer {
                name: "RO4350B_Top".into(),
                z_bottom_nm: 762_000,
                z_top_nm: 1_016_000,
                model: ro4350b,
            },
            DielectricLayer {
                name: "AirTop".into(),
                z_bottom_nm: 1_016_000,
                z_top_nm: 6_000_000,
                model: DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
        ],
        conductors: vec![
            ConductorLayer {
                name: "B.Cu".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: -35_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("B.Cu".into()),
            },
            ConductorLayer {
                name: "In2.Cu".into(),
                role: ConductorRole::Plane,
                z_bottom_nm: 254_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("In2.Cu".into()),
            },
            ConductorLayer {
                name: "In1.Cu".into(),
                role: ConductorRole::Plane,
                z_bottom_nm: 727_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("In1.Cu".into()),
            },
            ConductorLayer {
                name: "F.Cu".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: 1_016_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("F.Cu".into()),
            },
        ],
        vias: vec![ViaLayer {
            name: "ThruVia".into(),
            lower_layer: "B.Cu".into(),
            upper_layer: "F.Cu".into(),
            z_bottom_nm: 0,
            thickness_nm: 1_016_000,
            sigma_s_per_m: 5.8e7,
            resistance_ohm_per_cut: None,
            gds_cut: vec![],
        }],
    }
}

/// 4-layer standard FR4 stackup (`0.20 mm` outer prepregs, `1.00 mm` core, `35 µm` Cu,
/// Djordjevic-Sarkar $\varepsilon_r=4.3, \tan\delta=0.018$ at 1 GHz).
#[must_use]
pub fn fr4_4l_stackup() -> Stackup {
    let fr4 = DielectricModel::DjordjevicSarkar {
        eps_r_ref: 4.3,
        tan_delta_ref: 0.018,
        f_ref_hz: 1.0e9,
        f_low_hz: 1.0e4,
        f_high_hz: 1.0e12,
        sigma_s_per_m: 0.0,
    };
    let cu_rough = RoughnessModel::HammerstadJensen { rq_um: 1.2 };

    Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "fr4-4l".into(),
        domain: StackupDomain::Pcb,
        bottom_boundary: BoundaryKind::OpenHalfSpace,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics: vec![
            DielectricLayer {
                name: "AirBottom".into(),
                z_bottom_nm: -5_000_000,
                z_top_nm: 0,
                model: DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
            DielectricLayer {
                name: "FR4_Bot".into(),
                z_bottom_nm: 0,
                z_top_nm: 200_000,
                model: fr4.clone(),
            },
            DielectricLayer {
                name: "FR4_Core".into(),
                z_bottom_nm: 200_000,
                z_top_nm: 1_200_000,
                model: fr4.clone(),
            },
            DielectricLayer {
                name: "FR4_Top".into(),
                z_bottom_nm: 1_200_000,
                z_top_nm: 1_400_000,
                model: fr4,
            },
            DielectricLayer {
                name: "AirTop".into(),
                z_bottom_nm: 1_400_000,
                z_top_nm: 6_000_000,
                model: DielectricModel::Constant {
                    eps_r: 1.0,
                    tan_delta: 0.0,
                    sigma_s_per_m: 0.0,
                },
            },
        ],
        conductors: vec![
            ConductorLayer {
                name: "B.Cu".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: -35_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("B.Cu".into()),
            },
            ConductorLayer {
                name: "In2.Cu".into(),
                role: ConductorRole::Plane,
                z_bottom_nm: 200_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("In2.Cu".into()),
            },
            ConductorLayer {
                name: "In1.Cu".into(),
                role: ConductorRole::Plane,
                z_bottom_nm: 1_165_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("In1.Cu".into()),
            },
            ConductorLayer {
                name: "F.Cu".into(),
                role: ConductorRole::Signal,
                z_bottom_nm: 1_400_000,
                thickness_nm: 35_000,
                sigma_s_per_m: 5.8e7,
                roughness: cu_rough,
                gds_drawing: vec![],
                gds_label: vec![],
                kicad_name: Some("F.Cu".into()),
            },
        ],
        vias: vec![ViaLayer {
            name: "ThruVia".into(),
            lower_layer: "B.Cu".into(),
            upper_layer: "F.Cu".into(),
            z_bottom_nm: 0,
            thickness_nm: 1_400_000,
            sigma_s_per_m: 5.8e7,
            resistance_ohm_per_cut: None,
            gds_cut: vec![],
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_validate_cleanly() {
        for &name in preset_names() {
            let stack = preset_stackup(name).expect("preset must validate");
            assert_eq!(stack.schema, STACKUP_SCHEMA);
            let json = serde_json::to_string(&stack).expect("serialize");
            let parsed: Stackup = serde_json::from_str(&json).expect("deserialize");
            parsed.validate().expect("round-trip valid");
            assert_eq!(parsed, stack);
        }
        assert!(preset_stackup("nonexistent-pdk").is_err());
    }
}
