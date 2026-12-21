// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Pure-Rust KiCad 7/8/9/10 `.kicad_pcb` frontend with strict no-silent-drop validation,
//! stackup extraction, segment/arc/via/pad/zone parsing, and User.1 / pad port extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use rustems_geom::{
    ConductorShape, Point2Nm, Polygon2Nm, Port, PortKind, PortTerminal, ResourceLimits,
    SCENE_SCHEMA, Scene, SceneSource, ViaBarrel, circle_polygon, polyline_to_polygon,
    tessellate_arc_3pt,
};
use rustems_stack::{
    BoundaryKind, ConductorLayer, ConductorRole, DielectricLayer, DielectricModel, RoughnessModel,
    STACKUP_SCHEMA, Stackup, StackupDomain, ViaLayer,
};

use crate::error::{FrontendError, Result};
use crate::port_map::{PortMap, PortTerminalSpec};
use crate::sexpr::{SExpr, parse_sexpr};

/// Policy for copper zones lacking `(filled_polygon ...)` in `.kicad_pcb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnfilledZonePolicy {
    /// Strict error `EMS_KICAD_UNFILLED_ZONE` (default: never silently drop unfilled zones).
    #[default]
    StrictError,
    /// Allow unfilled zones to fall back to their outline polygon with a diagnostic note.
    UseOutline,
}

/// Options governing `.kicad_pcb` import.
#[derive(Debug, Clone, Default)]
pub struct KicadImportOptions {
    /// Optional explicit stackup override (otherwise derived from `(setup (stackup ...))`).
    pub stackup_override: Option<Stackup>,
    /// Optional explicit port map referencing KiCad pad designators (`J1.1`, `C3.1`, etc.).
    pub port_map: Option<PortMap>,
    /// Policy for unfilled copper zones (default: `StrictError`).
    pub unfilled_zone_policy: UnfilledZonePolicy,
    /// Maximum chord tolerance in nm when tessellating circular arcs (default `5_000` nm = 5 µm).
    pub arc_chord_tol_nm: Option<i64>,
    /// Default copper surface roughness applied when KiCad stackup omits roughness metadata.
    pub default_roughness: Option<RoughnessModel>,
}

/// Parsed pad coordinate and layer record for port-map resolution.
#[derive(Debug, Clone)]
struct PadRecord {
    footprint: String,
    pad_num: String,
    center_nm: Point2Nm,
    size_nm: (i64, i64),
    layers: Vec<String>,
    net: String,
}

/// Imports a `.kicad_pcb` file into a validated canonical [`Scene`].
pub fn import_kicad_pcb(
    path: impl AsRef<Path>,
    options: &KicadImportOptions,
    limits: &ResourceLimits,
) -> Result<Scene> {
    let path_ref = path.as_ref();
    let text = fs::read_to_string(path_ref).map_err(|source| FrontendError::Io {
        path: path_ref.display().to_string(),
        source,
    })?;
    let name = path_ref
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kicad_pcb");
    import_kicad_pcb_str(&text, name, options, limits)
}

/// Parses a `.kicad_pcb` string into a validated canonical [`Scene`].
pub fn import_kicad_pcb_str(
    text: &str,
    board_name: &str,
    options: &KicadImportOptions,
    limits: &ResourceLimits,
) -> Result<Scene> {
    let root = parse_sexpr(text)?;
    let (head, items) = root.head_and_tail().ok_or_else(|| FrontendError::Coded {
        code: "EMS_KICAD_PARSE_ERROR",
        message: "root S-expression is not a list".into(),
    })?;
    if head != "kicad_pcb" {
        return Err(FrontendError::Coded {
            code: "EMS_KICAD_INVALID_ROOT",
            message: format!("expected '(kicad_pcb ...)', found '({head} ...)'"),
        });
    }

    // 1. Collect declared copper layer names and nets
    let mut copper_layers: BTreeSet<String> = BTreeSet::new();
    let mut nets: BTreeMap<i64, String> = BTreeMap::new();
    if let Some(layers_node) = root.find_child("layers") {
        for entry in layers_node.as_list().unwrap_or(&[]).iter().skip(1) {
            if let Some(parts) = entry.as_list() {
                if parts.len() >= 3 {
                    let lname = parts[1].as_atom().unwrap_or("");
                    let lkind = parts[2].as_atom().unwrap_or("");
                    if matches!(lkind, "signal" | "power" | "mixed" | "jumper")
                        || lname.ends_with(".Cu")
                    {
                        copper_layers.insert(lname.to_owned());
                    }
                }
            }
        }
    }
    for net_node in root.children_with_tag("net") {
        if let Some(parts) = net_node.as_list() {
            if parts.len() >= 3 {
                if let (Some(id), Some(name)) = (parts[1].as_i64(), parts[2].as_atom()) {
                    nets.insert(id, name.to_owned());
                }
            }
        }
    }

    // 2. Build or override stackup
    let stackup = if let Some(ov) = &options.stackup_override {
        ov.validate()?;
        ov.clone()
    } else {
        parse_kicad_stackup(&root, &copper_layers, options.default_roughness)?
    };

    let known_copper: BTreeSet<String> =
        stackup.conductors.iter().map(|c| c.name.clone()).collect();
    let chord_tol_nm = options.arc_chord_tol_nm.unwrap_or(5_000);

    // 3. Walk top-level primitives with strict no-silent-drop enforcement!
    let mut conductors: Vec<ConductorShape> = Vec::new();
    let mut vias: Vec<ViaBarrel> = Vec::new();
    let mut pad_records: Vec<PadRecord> = Vec::new();
    let mut user1_markers: Vec<(Point2Nm, Point2Nm)> = Vec::new();
    let mut next_cond_id = 1u32;
    let mut next_via_id = 1u32;

    for item in items {
        let Some((tag, _)) = item.head_and_tail() else {
            continue;
        };
        match tag {
            "version" | "generator" | "generator_version" | "general" | "paper" | "layers"
            | "setup" | "net" | "title_block" | "property" | "embedded_fonts" | "uuid"
            | "tstamp" | "gr_text" | "gr_rect" | "gr_poly" | "gr_circle" | "gr_arc"
            | "dimension" | "target" | "group" | "net_class" => {
                // Verify non-copper graphics are not accidentally placed on a copper layer!
                if matches!(tag, "gr_rect" | "gr_poly" | "gr_circle" | "gr_arc") {
                    if let Some(layer) = child_atom(item, "layer") {
                        if known_copper.contains(layer) || layer.ends_with(".Cu") {
                            return Err(FrontendError::Coded {
                                code: "EMS_KICAD_UNKNOWN_PRIMITIVE",
                                message: format!(
                                    "unsupported graphic primitive '({tag} ...)' on copper layer '{layer}'"
                                ),
                            });
                        }
                    }
                }
            }
            "gr_line" => {
                let layer = child_atom(item, "layer").unwrap_or("");
                if layer == "User.1" {
                    if let (Some(s), Some(e)) =
                        (child_xy_nm(item, "start"), child_xy_nm(item, "end"))
                    {
                        user1_markers.push((s, e));
                    }
                } else if known_copper.contains(layer) || layer.ends_with(".Cu") {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_UNKNOWN_PRIMITIVE",
                        message: format!(
                            "unsupported graphic line '(gr_line ...)' on copper layer '{layer}'"
                        ),
                    });
                }
            }
            "segment" => {
                let start = child_xy_nm(item, "start").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_SEGMENT_MALFORMED",
                    message: "segment missing '(start x y)'".into(),
                })?;
                let end = child_xy_nm(item, "end").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_SEGMENT_MALFORMED",
                    message: "segment missing '(end x y)'".into(),
                })?;
                let width_nm =
                    mm_to_nm(
                        child_f64(item, "width").ok_or_else(|| FrontendError::Coded {
                            code: "EMS_KICAD_SEGMENT_MALFORMED",
                            message: "segment missing '(width w)'".into(),
                        })?,
                    );
                let layer = child_atom(item, "layer").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_SEGMENT_MALFORMED",
                    message: "segment missing '(layer ...)'".into(),
                })?;
                ensure_known_layer(&known_copper, layer, "segment")?;
                let net_name = resolve_net(item, &nets);
                if let Some(poly) = polyline_to_polygon(&[start, end], width_nm, false) {
                    conductors.push(ConductorShape {
                        id: next_cond_id,
                        net: net_name,
                        layer: layer.to_owned(),
                        polygon: poly,
                        role_override: None,
                        param_tag: Some("kicad_segment".into()),
                    });
                    next_cond_id += 1;
                }
            }
            "arc" => {
                let start = child_xy_nm(item, "start").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_ARC_MALFORMED",
                    message: "arc missing '(start x y)'".into(),
                })?;
                let mid = child_xy_nm(item, "mid").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_ARC_MALFORMED",
                    message: "arc missing '(mid x y)'".into(),
                })?;
                let end = child_xy_nm(item, "end").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_ARC_MALFORMED",
                    message: "arc missing '(end x y)'".into(),
                })?;
                let width_nm =
                    mm_to_nm(
                        child_f64(item, "width").ok_or_else(|| FrontendError::Coded {
                            code: "EMS_KICAD_ARC_MALFORMED",
                            message: "arc missing '(width w)'".into(),
                        })?,
                    );
                let layer = child_atom(item, "layer").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_ARC_MALFORMED",
                    message: "arc missing '(layer ...)'".into(),
                })?;
                ensure_known_layer(&known_copper, layer, "arc")?;
                let net_name = resolve_net(item, &nets);
                let pts = tessellate_arc_3pt(start, mid, end, chord_tol_nm);
                if let Some(poly) = polyline_to_polygon(&pts, width_nm, false) {
                    conductors.push(ConductorShape {
                        id: next_cond_id,
                        net: net_name,
                        layer: layer.to_owned(),
                        polygon: poly,
                        role_override: None,
                        param_tag: Some("kicad_arc".into()),
                    });
                    next_cond_id += 1;
                }
            }
            "via" => {
                let center = child_xy_nm(item, "at").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_VIA_MALFORMED",
                    message: "via missing '(at x y)'".into(),
                })?;
                let size_mm = child_f64(item, "size").ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_VIA_MALFORMED",
                    message: "via missing '(size d)'".into(),
                })?;
                let drill_mm = child_f64(item, "drill").unwrap_or(size_mm * 0.5);
                let (l1, l2) =
                    child_two_atoms(item, "layers").ok_or_else(|| FrontendError::Coded {
                        code: "EMS_KICAD_VIA_MALFORMED",
                        message: "via missing '(layers l1 l2)'".into(),
                    })?;
                ensure_known_layer(&known_copper, l1, "via")?;
                ensure_known_layer(&known_copper, l2, "via")?;
                let z1 = stackup.conductor_by_name(l1).map_or(0, |c| c.z_bottom_nm);
                let z2 = stackup.conductor_by_name(l2).map_or(0, |c| c.z_bottom_nm);
                let (lower_layer, upper_layer) = if z1 <= z2 {
                    (l1.to_owned(), l2.to_owned())
                } else {
                    (l2.to_owned(), l1.to_owned())
                };
                let net_name = resolve_net(item, &nets);
                let barrel_radius_nm = mm_to_nm(0.5 * drill_mm.max(0.05));
                let pad_radius_nm = mm_to_nm(0.5 * size_mm.max(drill_mm));
                vias.push(ViaBarrel {
                    id: next_via_id,
                    net: net_name.clone(),
                    center_nm: center,
                    radius_nm: barrel_radius_nm.max(10_000),
                    lower_layer: lower_layer.clone(),
                    upper_layer: upper_layer.clone(),
                    resistance_override_ohm: None,
                });
                next_via_id += 1;
                // Add annular pad discs on both end layers
                for pad_layer in [lower_layer, upper_layer] {
                    conductors.push(ConductorShape {
                        id: next_cond_id,
                        net: net_name.clone(),
                        layer: pad_layer,
                        polygon: circle_polygon(center, pad_radius_nm, 12),
                        role_override: None,
                        param_tag: Some("kicad_via_pad".into()),
                    });
                    next_cond_id += 1;
                }
            }
            "footprint" | "module" => {
                parse_footprint(
                    item,
                    &known_copper,
                    &nets,
                    &mut conductors,
                    &mut vias,
                    &mut pad_records,
                    &mut next_cond_id,
                    &mut next_via_id,
                )?;
            }
            "zone" => {
                parse_zone(
                    item,
                    &known_copper,
                    &nets,
                    options.unfilled_zone_policy,
                    &mut conductors,
                    &mut next_cond_id,
                )?;
            }
            other => {
                return Err(FrontendError::Coded {
                    code: "EMS_KICAD_UNKNOWN_PRIMITIVE",
                    message: format!("unrecognized top-level KiCad PCB primitive '({other} ...)'"),
                });
            }
        }
        if conductors.len() > limits.max_polygons {
            return Err(FrontendError::Geom(
                rustems_geom::GeomError::ResourceLimit {
                    code: "EMS_LIMIT_POLYGONS",
                    resource: "polygons",
                    observed: conductors.len(),
                    limit: limits.max_polygons,
                },
            ));
        }
    }

    // 4. Extract ports from explicit PortMap OR User.1 markers
    let ports = resolve_kicad_ports(
        options.port_map.as_ref(),
        &pad_records,
        &user1_markers,
        &conductors,
        &stackup,
    )?;

    // 5. Drop redundant via/footprint pads that are 100% geometrically enclosed inside a larger
    // same-layer, same-net conductor (trace or ground zone) so surface meshing never double-counts
    // coplanar copper sheets.
    dedup_enclosed_pads(&mut conductors);

    let mut scene = Scene {
        schema: SCENE_SCHEMA.into(),
        name: board_name.to_owned(),
        source: SceneSource::KicadPcb,
        stackup,
        conductors,
        vias,
        bondwires: Vec::new(),
        ports,
    };
    scene.normalize_and_validate(limits)?;
    Ok(scene)
}

fn point_in_ring_inclusive(pt: Point2Nm, ring: &[Point2Nm]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    let px = pt.x as f64;
    let py = pt.y as f64;
    let mut inside = false;
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let ax = a.x as f64;
        let ay = a.y as f64;
        let bx = b.x as f64;
        let by = b.y as f64;
        // On-segment check (within 10 nm grid tolerance)
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        if len2 > 0.0 {
            let t = ((px - ax) * dx + (py - ay) * dy) / len2;
            if (-1e-6..=1.0 + 1e-6).contains(&t) {
                let cx = ax + t.clamp(0.0, 1.0) * dx;
                let cy = ay + t.clamp(0.0, 1.0) * dy;
                if (px - cx).hypot(py - cy) <= 10.0 {
                    return true;
                }
            }
        }
        let cond = (ay > py) != (by > py);
        if cond {
            let x_int = ax + (py - ay) * (bx - ax) / (by - ay);
            if px < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn ring_area_abs(ring: &[Point2Nm]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        s += (a.x as f64) * (b.y as f64) - (b.x as f64) * (a.y as f64);
    }
    0.5 * s.abs()
}

fn dedup_enclosed_pads(conductors: &mut Vec<ConductorShape>) {
    let n = conductors.len();
    let bboxes: Vec<Option<rustems_geom::BBox2Nm>> =
        conductors.iter().map(|c| c.polygon.bbox()).collect();
    let areas: Vec<f64> = conductors
        .iter()
        .map(|c| ring_area_abs(&c.polygon.outer))
        .collect();
    let mut keep = vec![true; n];
    for i in 0..n {
        let is_pad = conductors[i]
            .param_tag
            .as_deref()
            .is_some_and(|t| t == "kicad_via_pad" || t.starts_with("pad:"));
        if !is_pad || !conductors[i].polygon.holes.is_empty() {
            continue;
        }
        let Some(bi) = bboxes[i] else { continue };
        let area_i = areas[i];
        for j in 0..n {
            if i == j || !keep[j] {
                continue;
            }
            if conductors[i].layer != conductors[j].layer || conductors[i].net != conductors[j].net
            {
                continue;
            }
            if !conductors[j].polygon.holes.is_empty() {
                continue;
            }
            let Some(bj) = bboxes[j] else { continue };
            if bi.min_x < bj.min_x - 10
                || bi.max_x > bj.max_x + 10
                || bi.min_y < bj.min_y - 10
                || bi.max_y > bj.max_y + 10
            {
                continue;
            }
            if areas[j] <= area_i {
                continue;
            }
            if conductors[i]
                .polygon
                .outer
                .iter()
                .all(|&pt| point_in_ring_inclusive(pt, &conductors[j].polygon.outer))
            {
                keep[i] = false;
                break;
            }
        }
    }
    let mut idx = 0usize;
    conductors.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

fn ensure_known_layer(known: &BTreeSet<String>, layer: &str, kind: &str) -> Result<()> {
    if !known.contains(layer) {
        return Err(FrontendError::Coded {
            code: "EMS_KICAD_UNKNOWN_LAYER",
            message: format!("{kind} references copper layer '{layer}' not present in stackup"),
        });
    }
    Ok(())
}

fn parse_kicad_stackup(
    root: &SExpr,
    declared_copper: &BTreeSet<String>,
    default_roughness: Option<RoughnessModel>,
) -> Result<Stackup> {
    let setup = root
        .find_child("setup")
        .ok_or_else(|| FrontendError::Coded {
            code: "EMS_KICAD_MISSING_STACKUP",
            message: "KiCad PCB missing '(setup (stackup ...))' and no --stackup override provided"
                .into(),
        })?;
    let su = setup
        .find_child("stackup")
        .ok_or_else(|| FrontendError::Coded {
            code: "EMS_KICAD_MISSING_STACKUP",
            message: "KiCad PCB missing '(stackup ...)' inside '(setup ...)'".into(),
        })?;

    // Collect top-to-bottom KiCad physical layers, then reverse to bottom-to-top +Z coordinates.
    struct RawLayer {
        name: String,
        kind: String,
        thickness_nm: i64,
        eps_r: Option<f64>,
        tan_delta: f64,
    }
    let mut raw_layers: Vec<RawLayer> = Vec::new();
    for lnode in su.children_with_tag("layer") {
        let items = lnode.as_list().unwrap_or(&[]);
        if items.len() < 2 {
            continue;
        }
        let lname = items[1].as_atom().unwrap_or("").to_owned();
        let ltype = child_atom(lnode, "type").unwrap_or("").to_owned();
        let thick_mm = child_f64(lnode, "thickness").unwrap_or(0.0);
        let eps_r = child_f64(lnode, "epsilon_r");
        let tan_delta = child_f64(lnode, "loss_tangent").unwrap_or(0.0);
        if matches!(
            ltype.as_str(),
            "copper" | "core" | "prepreg" | "Top Solder Mask" | "Bottom Solder Mask"
        ) {
            if matches!(ltype.as_str(), "core" | "prepreg") && eps_r.is_none() {
                return Err(FrontendError::Coded {
                    code: "EMS_KICAD_MISSING_EPSILON_R",
                    message: format!(
                        "KiCad dielectric stackup layer '{lname}' ({ltype}) is missing '(epsilon_r ...)'"
                    ),
                });
            }
            if thick_mm <= 0.0 && matches!(ltype.as_str(), "copper" | "core" | "prepreg") {
                return Err(FrontendError::Coded {
                    code: "EMS_KICAD_INVALID_THICKNESS",
                    message: format!(
                        "KiCad stackup layer '{lname}' has non-positive thickness {thick_mm} mm"
                    ),
                });
            }
            raw_layers.push(RawLayer {
                name: lname,
                kind: ltype,
                thickness_nm: mm_to_nm(thick_mm),
                eps_r,
                tan_delta,
            });
        }
    }

    if raw_layers.is_empty() {
        return Err(FrontendError::Coded {
            code: "EMS_KICAD_MISSING_STACKUP",
            message: "KiCad '(stackup ...)' declared zero copper/dielectric layers".into(),
        });
    }

    // KiCad lists layers top-to-bottom (F.Mask -> F.Cu -> dielectric -> ... -> B.Cu -> B.Mask).
    // Reverse to bottom-to-top, placing B.Cu top (bottom of first dielectric) at z = 0 nm.
    raw_layers.reverse();

    let roughness = default_roughness.unwrap_or(RoughnessModel::HuraySnowball {
        snowball_radius_um: 0.5,
        surface_ratio: 1.5,
    });

    let mut dielectrics: Vec<DielectricLayer> = Vec::new();
    let mut conductors: Vec<ConductorLayer> = Vec::new();
    let mut z_cursor = 0i64;

    // Add bottom air half-space if >2 copper layers, or PEC backing if 2-layer?
    // Keep open air below and above so finite GND planes on B.Cu / In1.Cu are modeled explicitly!
    let mut bottom_air_end = 0i64;
    let mut seen_first_diel = false;

    // First pass: position B.Cu below z=0, dielectrics upward from z=0, inner/top copper at interfaces.
    for rl in &raw_layers {
        match rl.kind.as_str() {
            "copper" => {
                let role = if rl.name == "In1.Cu" || rl.name == "In2.Cu" || rl.name == "B.Cu" {
                    ConductorRole::Plane
                } else {
                    ConductorRole::Signal
                };
                let z_bot = if !seen_first_diel {
                    -rl.thickness_nm
                } else {
                    z_cursor
                };
                conductors.push(ConductorLayer {
                    name: rl.name.clone(),
                    role,
                    z_bottom_nm: z_bot,
                    thickness_nm: rl.thickness_nm,
                    sigma_s_per_m: 5.8e7,
                    roughness,
                    gds_drawing: vec![],
                    gds_label: vec![],
                    kicad_name: Some(rl.name.clone()),
                });
            }
            "core" | "prepreg" => {
                if !seen_first_diel {
                    seen_first_diel = true;
                    bottom_air_end = z_cursor;
                }
                let eps_r = rl.eps_r.expect("validated above");
                let model = if rl.tan_delta > 0.0 {
                    DielectricModel::DjordjevicSarkar {
                        eps_r_ref: eps_r,
                        tan_delta_ref: rl.tan_delta,
                        f_ref_hz: 10.0e9,
                        f_low_hz: 1.0e4,
                        f_high_hz: 1.0e12,
                        sigma_s_per_m: 0.0,
                    }
                } else {
                    DielectricModel::Constant {
                        eps_r,
                        tan_delta: 0.0,
                        sigma_s_per_m: 0.0,
                    }
                };
                dielectrics.push(DielectricLayer {
                    name: rl.name.clone(),
                    z_bottom_nm: z_cursor,
                    z_top_nm: z_cursor + rl.thickness_nm,
                    model,
                });
                z_cursor += rl.thickness_nm;
            }
            "Top Solder Mask" | "Bottom Solder Mask"
                if rl.thickness_nm > 0 && seen_first_diel && rl.kind == "Top Solder Mask" =>
            {
                let eps_r = rl.eps_r.unwrap_or(3.3);
                dielectrics.push(DielectricLayer {
                    name: rl.name.clone(),
                    z_bottom_nm: z_cursor,
                    z_top_nm: z_cursor + rl.thickness_nm,
                    model: DielectricModel::Constant {
                        eps_r,
                        tan_delta: rl.tan_delta,
                        sigma_s_per_m: 0.0,
                    },
                });
                z_cursor += rl.thickness_nm;
            }
            _ => {}
        }
    }

    // Wrap with AirBottom and AirTop strata
    let mut full_diels = Vec::with_capacity(dielectrics.len() + 2);
    full_diels.push(DielectricLayer {
        name: "AirBottom".into(),
        z_bottom_nm: bottom_air_end - 5_000_000,
        z_top_nm: bottom_air_end,
        model: DielectricModel::Constant {
            eps_r: 1.0,
            tan_delta: 0.0,
            sigma_s_per_m: 0.0,
        },
    });
    full_diels.extend(dielectrics);
    full_diels.push(DielectricLayer {
        name: "AirTop".into(),
        z_bottom_nm: z_cursor,
        z_top_nm: z_cursor + 5_000_000,
        model: DielectricModel::Constant {
            eps_r: 1.0,
            tan_delta: 0.0,
            sigma_s_per_m: 0.0,
        },
    });

    // Ensure every declared copper layer exists in stackup
    for c in declared_copper {
        if !conductors.iter().any(|l| l.name == *c) {
            return Err(FrontendError::Coded {
                code: "EMS_KICAD_STACKUP_MISMATCH",
                message: format!(
                    "declared copper layer '{c}' missing from '(setup (stackup ...))'"
                ),
            });
        }
    }

    let vias = if conductors.len() >= 2 {
        let low = conductors[0].name.clone();
        let high = conductors.last().expect("non-empty").name.clone();
        let thickness_nm = (conductors.last().expect("non-empty").z_bottom_nm
            - conductors[0].z_top_nm())
        .max(10_000);
        vec![ViaLayer {
            name: "ThruVia".into(),
            lower_layer: low,
            upper_layer: high,
            z_bottom_nm: conductors[0].z_top_nm(),
            thickness_nm,
            sigma_s_per_m: 5.8e7,
            resistance_ohm_per_cut: None,
            gds_cut: vec![],
        }]
    } else {
        vec![]
    };

    let stack = Stackup {
        schema: STACKUP_SCHEMA.into(),
        name: "kicad-inline".into(),
        domain: StackupDomain::Pcb,
        bottom_boundary: BoundaryKind::OpenHalfSpace,
        top_boundary: BoundaryKind::OpenHalfSpace,
        dielectrics: full_diels,
        conductors,
        vias,
    };
    stack.validate()?;
    Ok(stack)
}

fn parse_footprint(
    fp: &SExpr,
    known_copper: &BTreeSet<String>,
    nets: &BTreeMap<i64, String>,
    conductors: &mut Vec<ConductorShape>,
    vias: &mut Vec<ViaBarrel>,
    pad_records: &mut Vec<PadRecord>,
    next_cond_id: &mut u32,
    next_via_id: &mut u32,
) -> Result<()> {
    let (fx_nm, fy_nm, f_rot_deg) = child_at_nm_rot(fp).unwrap_or((0, 0, 0.0));
    let mut ref_des = String::new();
    for prop in fp.children_with_tag("property") {
        if let Some(parts) = prop.as_list() {
            if parts.len() >= 3 && parts[1].as_atom() == Some("Reference") {
                ref_des = parts[2].as_atom().unwrap_or("").to_owned();
            }
        }
    }
    if ref_des.is_empty() {
        for ft in fp.children_with_tag("fp_text") {
            if let Some(parts) = ft.as_list() {
                if parts.len() >= 3 && parts[1].as_atom() == Some("reference") {
                    ref_des = parts[2].as_atom().unwrap_or("").to_owned();
                }
            }
        }
    }

    let rad = f_rot_deg.to_radians();
    let cos_r = rad.cos();
    let sin_r = rad.sin();

    for pad in fp.children_with_tag("pad") {
        let parts = pad.as_list().unwrap_or(&[]);
        if parts.len() < 4 {
            continue;
        }
        let pad_num = parts[1].as_atom().unwrap_or("").to_owned();
        let pad_type = parts[2].as_atom().unwrap_or("");
        let pad_shape = parts[3].as_atom().unwrap_or("rect");
        let (px_loc, py_loc, p_rot_deg) = child_at_nm_rot(pad).unwrap_or((0, 0, 0.0));
        let (sx_nm, sy_nm) = child_size_nm(pad).unwrap_or((200_000, 200_000));
        // KiCad footprint rotation: board_x = fx + px*cos(r) + py*sin(r) or standard CCW?
        // KiCad rotates CCW in screen coords (Y down), i.e. standard 2D rotation (x cos + y sin, -x sin + y cos).
        let gx = fx_nm + (px_loc as f64 * cos_r + py_loc as f64 * sin_r).round() as i64;
        let gy = fy_nm + (-px_loc as f64 * sin_r + py_loc as f64 * cos_r).round() as i64;
        let center = Point2Nm::new(gx, gy);

        let pad_layers = expand_pad_layers(pad, known_copper);
        let net_name = resolve_net(pad, nets);

        // Build pad polygon
        let poly = match pad_shape {
            "circle" => circle_polygon(center, (sx_nm.max(sy_nm)) / 2, 12),
            "rect" | "roundrect" | "oval" | "trapezoid" => {
                let half_x = sx_nm as f64 * 0.5;
                let half_y = sy_nm as f64 * 0.5;
                let pr = p_rot_deg.to_radians();
                let cp = pr.cos();
                let sp = pr.sin();
                let corners = [
                    (-half_x, -half_y),
                    (half_x, -half_y),
                    (half_x, half_y),
                    (-half_x, half_y),
                ];
                let outer = corners
                    .into_iter()
                    .map(|(lx, ly)| {
                        Point2Nm::new(
                            gx + (lx * cp + ly * sp).round() as i64,
                            gy + (-lx * sp + ly * cp).round() as i64,
                        )
                    })
                    .collect();
                let mut p = Polygon2Nm {
                    outer,
                    holes: Vec::new(),
                };
                p.normalize();
                p
            }
            other => {
                return Err(FrontendError::Coded {
                    code: "EMS_KICAD_UNKNOWN_PAD_SHAPE",
                    message: format!("unsupported pad shape '{other}' in footprint '{ref_des}'"),
                });
            }
        };

        for layer in &pad_layers {
            conductors.push(ConductorShape {
                id: *next_cond_id,
                net: net_name.clone(),
                layer: layer.clone(),
                polygon: poly.clone(),
                role_override: None,
                param_tag: Some(format!("pad:{ref_des}.{pad_num}")),
            });
            *next_cond_id += 1;
        }

        if pad_type == "thru_hole" && pad_layers.len() >= 2 {
            let drill_mm = child_f64(pad, "drill").unwrap_or(0.3);
            vias.push(ViaBarrel {
                id: *next_via_id,
                net: net_name.clone(),
                center_nm: center,
                radius_nm: mm_to_nm(0.5 * drill_mm).max(25_000),
                lower_layer: pad_layers[0].clone(),
                upper_layer: pad_layers.last().expect("len >= 2").clone(),
                resistance_override_ohm: None,
            });
            *next_via_id += 1;
        }

        if !pad_layers.is_empty() {
            pad_records.push(PadRecord {
                footprint: ref_des.clone(),
                pad_num,
                center_nm: center,
                size_nm: (sx_nm, sy_nm),
                layers: pad_layers,
                net: net_name,
            });
        }
    }
    Ok(())
}

fn expand_pad_layers(pad: &SExpr, known_copper: &BTreeSet<String>) -> Vec<String> {
    let Some(lnode) = pad.find_child("layers") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for tok in lnode.as_list().unwrap_or(&[]).iter().skip(1) {
        let Some(name) = tok.as_atom() else {
            continue;
        };
        if name == "*.Cu" {
            for c in known_copper {
                if !out.contains(c) {
                    out.push(c.clone());
                }
            }
        } else if known_copper.contains(name) && !out.contains(&name.to_owned()) {
            out.push(name.to_owned());
        }
    }
    out
}

fn parse_zone(
    zone: &SExpr,
    known_copper: &BTreeSet<String>,
    nets: &BTreeMap<i64, String>,
    policy: UnfilledZonePolicy,
    conductors: &mut Vec<ConductorShape>,
    next_cond_id: &mut u32,
) -> Result<()> {
    // Collect zone layers (single `(layer "F.Cu")` or `(layers "F.Cu" "B.Cu")`)
    let mut zlayers: Vec<String> = Vec::new();
    if let Some(l) = child_atom(zone, "layer") {
        zlayers.push(l.to_owned());
    }
    if let Some(lnode) = zone.find_child("layers") {
        for tok in lnode.as_list().unwrap_or(&[]).iter().skip(1) {
            if let Some(a) = tok.as_atom() {
                zlayers.push(a.to_owned());
            }
        }
    }
    let copper_targets: Vec<String> = zlayers
        .into_iter()
        .filter(|l| known_copper.contains(l) || l.ends_with(".Cu"))
        .collect();
    if copper_targets.is_empty() {
        // Non-copper keepout/silkscreen zone: safe to ignore
        return Ok(());
    }
    for l in &copper_targets {
        ensure_known_layer(known_copper, l, "zone")?;
    }

    let net_name = child_atom(zone, "net_name")
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| resolve_net(zone, nets));

    let filled_polys: Vec<&SExpr> = zone.children_with_tag("filled_polygon").collect();
    if filled_polys.is_empty() {
        match policy {
            UnfilledZonePolicy::StrictError => {
                return Err(FrontendError::Coded {
                    code: "EMS_KICAD_UNFILLED_ZONE",
                    message: format!(
                        "copper zone on net '{net_name}' (layers {:?}) has no '(filled_polygon ...)'; run KiCad zone fill (`kicad-cli`) before EM extraction",
                        copper_targets
                    ),
                });
            }
            UnfilledZonePolicy::UseOutline => {
                if let Some(poly_node) = zone.find_child("polygon") {
                    let pts = parse_pts_list(poly_node);
                    if pts.len() >= 3 {
                        for layer in copper_targets {
                            let mut poly = Polygon2Nm {
                                outer: pts.clone(),
                                holes: Vec::new(),
                            };
                            poly.normalize();
                            conductors.push(ConductorShape {
                                id: *next_cond_id,
                                net: net_name.clone(),
                                layer,
                                polygon: poly,
                                role_override: Some(ConductorRole::Plane),
                                param_tag: Some("kicad_zone_outline".into()),
                            });
                            *next_cond_id += 1;
                        }
                    }
                }
                return Ok(());
            }
        }
    }

    for fp in filled_polys {
        let layer = child_atom(fp, "layer")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| copper_targets[0].clone());
        ensure_known_layer(known_copper, &layer, "filled_polygon")?;
        let pts = parse_pts_list(fp);
        if pts.len() >= 3 {
            let mut poly = decompose_keyhole_ring(pts);
            poly.normalize();
            if Polygon2Nm::ring_signed_area2(&poly.outer).abs() > 0 {
                conductors.push(ConductorShape {
                    id: *next_cond_id,
                    net: net_name.clone(),
                    layer,
                    polygon: poly,
                    role_override: Some(ConductorRole::Plane),
                    param_tag: Some("kicad_zone".into()),
                });
                *next_cond_id += 1;
            }
        }
    }
    Ok(())
}

/// Splits KiCad zone keyhole-slit polygons (where an interior antipad hole is joined to the outer
/// boundary by a pair of coincident opposite edges or a pinch vertex) into clean `(outer, holes)`.
fn decompose_keyhole_ring(raw_pts: Vec<Point2Nm>) -> Polygon2Nm {
    fn clean_ring(pts: Vec<Point2Nm>) -> Vec<Point2Nm> {
        let mut out: Vec<Point2Nm> = Vec::with_capacity(pts.len());
        for p in pts {
            if out.last().copied() != Some(p) {
                out.push(p);
            }
        }
        while out.len() > 1 && out.first() == out.last() {
            out.pop();
        }
        out
    }

    fn split_recursive(ring: Vec<Point2Nm>, acc: &mut Vec<Vec<Point2Nm>>) {
        let v = clean_ring(ring);
        let m = v.len();
        if m < 3 {
            return;
        }
        // 1. Exact opposite-edge keyhole slit: v[a] == v[b+1] and v[a+1] == v[b]
        for a in 0..m {
            let a1 = (a + 1) % m;
            for b in (a + 2)..m {
                let b1 = (b + 1) % m;
                if b1 == a {
                    continue;
                }
                if v[a] == v[b1] && v[a1] == v[b] {
                    let mut r1 = Vec::with_capacity(m);
                    r1.extend_from_slice(&v[..=a]);
                    if b + 2 <= m {
                        r1.extend_from_slice(&v[(b + 2)..]);
                    }
                    let r2 = v[(a + 1)..b].to_vec();
                    split_recursive(r1, acc);
                    split_recursive(r2, acc);
                    return;
                }
            }
        }
        // 2. Repeated pinch vertex: v[a] == v[b]
        for a in 0..m {
            for b in (a + 2)..m {
                if v[a] == v[b] && (m - (b - a)) >= 3 && (b - a) >= 3 {
                    let mut r1 = Vec::with_capacity(m - (b - a));
                    r1.extend_from_slice(&v[..a]);
                    r1.extend_from_slice(&v[b..]);
                    let r2 = v[a..b].to_vec();
                    split_recursive(r1, acc);
                    split_recursive(r2, acc);
                    return;
                }
            }
        }
        if Polygon2Nm::ring_signed_area2(&v).abs() > 0 {
            acc.push(v);
        }
    }

    let mut rings = Vec::new();
    split_recursive(raw_pts, &mut rings);
    if rings.is_empty() {
        return Polygon2Nm {
            outer: Vec::new(),
            holes: Vec::new(),
        };
    }
    let mut best_idx = 0usize;
    let mut best_area = 0i128;
    for (i, r) in rings.iter().enumerate() {
        let a = Polygon2Nm::ring_signed_area2(r).abs();
        if a > best_area {
            best_area = a;
            best_idx = i;
        }
    }
    let outer = rings.swap_remove(best_idx);
    Polygon2Nm {
        outer,
        holes: rings,
    }
}

fn resolve_kicad_ports(
    port_map: Option<&PortMap>,
    pads: &[PadRecord],
    user1_markers: &[(Point2Nm, Point2Nm)],
    conductors: &[ConductorShape],
    stackup: &Stackup,
) -> Result<Vec<Port>> {
    if let Some(pm) = port_map {
        let mut ports = Vec::with_capacity(pm.ports.len());
        for (idx, entry) in pm.ports.iter().enumerate() {
            let positive = resolve_terminal_spec(&entry.positive, pads)?;
            let negative = entry
                .negative
                .as_ref()
                .map(|n| resolve_terminal_spec(n, pads))
                .transpose()?;
            ports.push(Port {
                index: idx + 1,
                name: entry.name.clone(),
                kind: entry.kind,
                z0_ohm: entry.z0_ohm,
                positive,
                negative,
            });
        }
        return Ok(ports);
    }

    // Fallback: extract ports from KiCad `User.1` port-marker lines
    let mut ports = Vec::new();
    let default_sig_layer = stackup
        .conductors
        .iter()
        .rev()
        .find(|c| c.role == ConductorRole::Signal)
        .or_else(|| stackup.conductors.last())
        .map(|c| c.name.clone())
        .unwrap_or_else(|| "F.Cu".into());

    for (idx, &(s, e)) in user1_markers.iter().enumerate() {
        let center = Point2Nm::new((s.x + e.x) / 2, (s.y + e.y) / 2);
        let width_nm = ((e.x - s.x) as f64).hypot((e.y - s.y) as f64).round() as i64;
        let dx = (e.x - s.x) as f64;
        let dy = (e.y - s.y) as f64;
        // Feed normal is perpendicular to the User.1 marker bar
        let dir_deg = (-dx).atan2(dy).to_degrees();
        // Find matching conductor shape under center
        let hit = conductors
            .iter()
            .find(|c| c.layer == default_sig_layer && c.polygon.contains_point(center));
        let net = hit.map(|c| c.net.clone());
        ports.push(Port {
            index: idx + 1,
            name: format!("P{}", idx + 1),
            kind: PortKind::Edge,
            z0_ohm: 50.0,
            positive: PortTerminal {
                layer: default_sig_layer.clone(),
                center_nm: center,
                width_nm: width_nm.max(50_000),
                direction_deg: dir_deg,
                net,
            },
            negative: None,
        });
    }
    Ok(ports)
}

fn resolve_terminal_spec(spec: &PortTerminalSpec, pads: &[PadRecord]) -> Result<PortTerminal> {
    match spec {
        PortTerminalSpec::KicadPad {
            footprint,
            pad,
            direction_deg,
        } => {
            let rec = pads
                .iter()
                .find(|p| p.footprint == *footprint && p.pad_num == *pad)
                .ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_PAD_NOT_FOUND",
                    message: format!("port map references missing KiCad pad '{footprint}.{pad}'"),
                })?;
            let layer = rec
                .layers
                .first()
                .cloned()
                .ok_or_else(|| FrontendError::Coded {
                    code: "EMS_KICAD_PAD_NO_COPPER",
                    message: format!("KiCad pad '{footprint}.{pad}' has no copper layer"),
                })?;
            Ok(PortTerminal {
                layer,
                center_nm: rec.center_nm,
                width_nm: rec.size_nm.0.min(rec.size_nm.1).max(50_000),
                direction_deg: *direction_deg,
                net: Some(rec.net.clone()),
            })
        }
        PortTerminalSpec::Coordinate {
            layer,
            x_mm,
            y_mm,
            width_mm,
            edge_nm,
            direction_deg,
            net,
        } => {
            let (center_nm, width_nm) = if let Some([x0, y0, x1, y1]) = edge_nm {
                (
                    Point2Nm::new(x0.midpoint(*x1), y0.midpoint(*y1)),
                    (((*x1 - *x0) as f64).hypot((*y1 - *y0) as f64)).round() as i64,
                )
            } else {
                (
                    Point2Nm::new(mm_to_nm(*x_mm), mm_to_nm(*y_mm)),
                    mm_to_nm(*width_mm),
                )
            };
            Ok(PortTerminal {
                layer: layer.clone(),
                center_nm,
                width_nm: width_nm.max(1_000),
                direction_deg: *direction_deg,
                net: net.clone(),
            })
        }
    }
}

fn parse_pts_list(parent: &SExpr) -> Vec<Point2Nm> {
    let Some(pts_node) = parent.find_child("pts") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for xy in pts_node.children_with_tag("xy") {
        if let Some(parts) = xy.as_list() {
            if parts.len() >= 3 {
                if let (Some(x), Some(y)) = (parts[1].as_f64(), parts[2].as_f64()) {
                    out.push(Point2Nm::new(mm_to_nm(x), mm_to_nm(y)));
                }
            }
        }
    }
    out
}

fn resolve_net(node: &SExpr, nets: &BTreeMap<i64, String>) -> String {
    if let Some(net_node) = node.find_child("net") {
        if let Some(parts) = net_node.as_list() {
            if parts.len() >= 3 {
                if let Some(name) = parts[2].as_atom() {
                    return name.to_owned();
                }
            }
            if parts.len() >= 2 {
                if let Some(id) = parts[1].as_i64() {
                    if let Some(name) = nets.get(&id) {
                        return name.clone();
                    }
                    return format!("NET_{id}");
                }
                // KiCad 10+ uses `(net "NET_NAME")` directly without numeric net IDs.
                if let Some(name) = parts[1].as_atom() {
                    return name.to_owned();
                }
            }
        }
    }
    "UNCONNECTED".into()
}

fn child_atom<'a>(node: &'a SExpr, tag: &str) -> Option<&'a str> {
    node.find_child(tag)?.as_list()?.get(1)?.as_atom()
}

fn child_two_atoms<'a>(node: &'a SExpr, tag: &str) -> Option<(&'a str, &'a str)> {
    let items = node.find_child(tag)?.as_list()?;
    Some((items.get(1)?.as_atom()?, items.get(2)?.as_atom()?))
}

fn child_f64(node: &SExpr, tag: &str) -> Option<f64> {
    node.find_child(tag)?.as_list()?.get(1)?.as_f64()
}

fn child_xy_nm(node: &SExpr, tag: &str) -> Option<Point2Nm> {
    let items = node.find_child(tag)?.as_list()?;
    let x = items.get(1)?.as_f64()?;
    let y = items.get(2)?.as_f64()?;
    Some(Point2Nm::new(mm_to_nm(x), mm_to_nm(y)))
}

fn child_at_nm_rot(node: &SExpr) -> Option<(i64, i64, f64)> {
    let items = node.find_child("at")?.as_list()?;
    let x = items.get(1)?.as_f64()?;
    let y = items.get(2)?.as_f64()?;
    let rot = items.get(3).and_then(SExpr::as_f64).unwrap_or(0.0);
    Some((mm_to_nm(x), mm_to_nm(y), rot))
}

fn child_size_nm(node: &SExpr) -> Option<(i64, i64)> {
    let items = node.find_child("size")?.as_list()?;
    let x = items.get(1)?.as_f64()?;
    let y = items.get(2)?.as_f64()?;
    Some((mm_to_nm(x), mm_to_nm(y)))
}

#[inline]
fn mm_to_nm(mm: f64) -> i64 {
    (mm * 1_000_000.0).round() as i64
}
