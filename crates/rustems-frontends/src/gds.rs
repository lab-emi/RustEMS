// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Clean-room pure-Rust GDSII (`.gds` / `.gds.gz`) reader, hierarchical flattener,
//! and binary GDSII writer for IC RF passive layouts.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use flate2::read::GzDecoder;
use rustems_geom::{
    ConductorShape, Point2Nm, Polygon2Nm, Port, PortKind, PortTerminal, ResourceLimits,
    SCENE_SCHEMA, Scene, SceneSource, ViaBarrel, polyline_to_polygon,
};
use rustems_stack::Stackup;

use crate::error::{FrontendError, Result};

const MAX_GDS_BYTES: usize = 512 * 1024 * 1024;
const MAX_HIERARCHY_DEPTH: usize = 128;

// Standard GDSII stream record header codes (type << 8 | datatype).
const REC_HEADER: u16 = 0x0002;
const REC_BGNLIB: u16 = 0x0102;
const REC_LIBNAME: u16 = 0x0206;
const REC_UNITS: u16 = 0x0305;
const REC_ENDLIB: u16 = 0x0400;
const REC_BGNSTR: u16 = 0x0502;
const REC_STRNAME: u16 = 0x0606;
const REC_ENDSTR: u16 = 0x0700;
const REC_BOUNDARY: u16 = 0x0800;
const REC_PATH: u16 = 0x0900;
const REC_SREF: u16 = 0x0A00;
const REC_AREF: u16 = 0x0B00;
const REC_TEXT: u16 = 0x0C00;
const REC_LAYER: u16 = 0x0D02;
const REC_DATATYPE: u16 = 0x0E02;
const REC_WIDTH: u16 = 0x0F03;
const REC_XY: u16 = 0x1003;
const REC_ENDEL: u16 = 0x1100;
const REC_SNAME: u16 = 0x1206;
const REC_COLROW: u16 = 0x1302;
const REC_TEXTTYPE: u16 = 0x1602;
const REC_STRING: u16 = 0x1906;
const REC_STRANS: u16 = 0x1A01;
const REC_MAG: u16 = 0x1B05;
const REC_ANGLE: u16 = 0x1C05;
const REC_BOX: u16 = 0x2D00;
const REC_BOXTYPE: u16 = 0x2E02;

/// A single GDSII boundary polygon or box in raw DBU coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdsPolygon {
    pub layer: i16,
    pub datatype: i16,
    pub points: Vec<[i64; 2]>,
}

/// A GDSII text label in raw DBU coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdsText {
    pub layer: i16,
    pub texttype: i16,
    pub pos: [i64; 2],
    pub text: String,
}

#[derive(Debug, Clone)]
struct GdsRef {
    sname: String,
    pos: [i64; 2],
    reflect_x: bool,
    angle_deg: f64,
    mag: f64,
    col_row: Option<(i16, i16, [i64; 2], [i64; 2])>,
}

#[derive(Debug, Clone, Default)]
struct GdsCell {
    polygons: Vec<GdsPolygon>,
    texts: Vec<GdsText>,
    refs: Vec<GdsRef>,
}

/// Parsed GDSII library with units and cell hierarchy.
#[derive(Debug, Clone)]
pub struct GdsLibrary {
    pub name: String,
    /// Meters per database unit (typically `1e-9` for 1 nm DBU).
    pub meters_per_dbu: f64,
    pub cells: BTreeMap<String, Vec<GdsPolygon>>,
    pub texts: BTreeMap<String, Vec<GdsText>>,
    refs: BTreeMap<String, Vec<GdsRef>>,
}

impl GdsLibrary {
    /// Returns candidate top-level cell names (cells not referenced by any other cell).
    #[must_use]
    pub fn top_cells(&self) -> Vec<String> {
        let mut referenced = BTreeSet::new();
        for list in self.refs.values() {
            for r in list {
                referenced.insert(r.sname.as_str());
            }
        }
        self.cells
            .keys()
            .filter(|name| !referenced.contains(name.as_str()))
            .cloned()
            .collect()
    }
}

/// Reads a `.gds` or `.gds.gz` file from disk.
pub fn read_gds_file(path: impl AsRef<Path>) -> Result<GdsLibrary> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref).map_err(|source| FrontendError::Io {
        path: path_ref.display().to_string(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut head = [0u8; 2];
    let n = reader.read(&mut head).map_err(|source| FrontendError::Io {
        path: path_ref.display().to_string(),
        source,
    })?;
    let is_gzip = n == 2 && head == [0x1F, 0x8B];
    let mut data = Vec::new();
    if is_gzip {
        let file2 = File::open(path_ref).map_err(|source| FrontendError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let dec = GzDecoder::new(BufReader::new(file2));
        dec.take((MAX_GDS_BYTES + 1) as u64)
            .read_to_end(&mut data)
            .map_err(|source| FrontendError::Io {
                path: path_ref.display().to_string(),
                source,
            })?;
    } else {
        data.extend_from_slice(&head[..n]);
        reader
            .take((MAX_GDS_BYTES + 1 - n) as u64)
            .read_to_end(&mut data)
            .map_err(|source| FrontendError::Io {
                path: path_ref.display().to_string(),
                source,
            })?;
    }
    if data.len() > MAX_GDS_BYTES {
        return Err(FrontendError::Coded {
            code: "EMS_GDS_SIZE_LIMIT",
            message: format!(
                "GDSII stream exceeds {} MiB limit",
                MAX_GDS_BYTES / (1024 * 1024)
            ),
        });
    }
    parse_gds_bytes(&data)
}

/// Parses raw GDSII stream bytes into a [`GdsLibrary`].
pub fn parse_gds_bytes(data: &[u8]) -> Result<GdsLibrary> {
    // Detect OASIS magic header ("%SEMI-OASIS\r\n") and report clearly if unsupported compressed OASIS
    if data.starts_with(b"%SEMI-OASIS") {
        return Err(FrontendError::Coded {
            code: "EMS_OASIS_UNSUPPORTED",
            message: "OASIS binary input detected; convert to GDSII or pass canonical scene JSON"
                .into(),
        });
    }
    if data.len() < 4 {
        return Err(FrontendError::Coded {
            code: "EMS_GDS_TRUNCATED",
            message: "GDSII file is shorter than a 4-byte record header".into(),
        });
    }

    let mut lib_name = String::from("LIB");
    let mut meters_per_dbu = 1.0e-9_f64;
    let mut cells: BTreeMap<String, GdsCell> = BTreeMap::new();
    let mut cur_cell_name: Option<String> = None;
    let mut cur_cell = GdsCell::default();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ElemKind {
        None,
        Boundary,
        Path,
        Box,
        Text,
        Sref,
        Aref,
    }
    let mut elem = ElemKind::None;
    let mut layer: i16 = 0;
    let mut datatype: i16 = 0;
    let mut width: i32 = 0;
    let mut xy: Vec<[i64; 2]> = Vec::new();
    let mut text_str = String::new();
    let mut sname = String::new();
    let mut reflect_x = false;
    let mut angle_deg = 0.0_f64;
    let mut mag = 1.0_f64;
    let mut col_row: Option<(i16, i16)> = None;

    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let rec_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        let rec_code = u16::from_be_bytes([data[pos + 2], data[pos + 3]]);
        if rec_len < 4 || pos + rec_len > data.len() {
            return Err(FrontendError::Coded {
                code: "EMS_GDS_CORRUPT_RECORD",
                message: format!("invalid GDSII record length {rec_len} at offset {pos}"),
            });
        }
        let payload = &data[pos + 4..pos + rec_len];
        pos += rec_len;

        match rec_code {
            REC_LIBNAME => lib_name = decode_gds_ascii(payload),
            REC_UNITS => {
                if payload.len() >= 16 {
                    let _user_per_dbu = decode_gds_real8(&payload[0..8]);
                    let m_per_dbu = decode_gds_real8(&payload[8..16]);
                    if m_per_dbu.is_finite() && m_per_dbu > 0.0 {
                        meters_per_dbu = m_per_dbu;
                    }
                }
            }
            REC_BGNSTR => {
                cur_cell = GdsCell::default();
                cur_cell_name = None;
            }
            REC_STRNAME => {
                cur_cell_name = Some(decode_gds_ascii(payload));
            }
            REC_ENDSTR => {
                if let Some(name) = cur_cell_name.take() {
                    cells.insert(name, std::mem::take(&mut cur_cell));
                }
            }
            REC_ENDLIB => break,
            REC_BOUNDARY => {
                elem = ElemKind::Boundary;
                layer = 0;
                datatype = 0;
                xy.clear();
            }
            REC_PATH => {
                elem = ElemKind::Path;
                layer = 0;
                datatype = 0;
                width = 0;
                xy.clear();
            }
            REC_BOX => {
                elem = ElemKind::Box;
                layer = 0;
                datatype = 0;
                xy.clear();
            }
            REC_TEXT => {
                elem = ElemKind::Text;
                layer = 0;
                datatype = 0;
                xy.clear();
                text_str.clear();
            }
            REC_SREF => {
                elem = ElemKind::Sref;
                sname.clear();
                xy.clear();
                reflect_x = false;
                angle_deg = 0.0;
                mag = 1.0;
                col_row = None;
            }
            REC_AREF => {
                elem = ElemKind::Aref;
                sname.clear();
                xy.clear();
                reflect_x = false;
                angle_deg = 0.0;
                mag = 1.0;
                col_row = None;
            }
            REC_LAYER => {
                if payload.len() >= 2 {
                    layer = i16::from_be_bytes([payload[0], payload[1]]);
                }
            }
            REC_DATATYPE | REC_TEXTTYPE | REC_BOXTYPE => {
                if payload.len() >= 2 {
                    datatype = i16::from_be_bytes([payload[0], payload[1]]);
                }
            }
            REC_WIDTH => {
                if payload.len() >= 4 {
                    width = i32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                }
            }
            REC_XY => {
                for chunk in payload.as_chunks::<8>().0 {
                    let x = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let y = i32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    xy.push([i64::from(x), i64::from(y)]);
                }
            }
            REC_STRING => text_str = decode_gds_ascii(payload),
            REC_SNAME => sname = decode_gds_ascii(payload),
            REC_STRANS => {
                if payload.len() >= 2 {
                    let bits = u16::from_be_bytes([payload[0], payload[1]]);
                    reflect_x = (bits & 0x8000) != 0;
                }
            }
            REC_MAG => {
                if payload.len() >= 8 {
                    mag = decode_gds_real8(&payload[0..8]);
                }
            }
            REC_ANGLE => {
                if payload.len() >= 8 {
                    angle_deg = decode_gds_real8(&payload[0..8]);
                }
            }
            REC_COLROW => {
                if payload.len() >= 4 {
                    let cols = i16::from_be_bytes([payload[0], payload[1]]);
                    let rows = i16::from_be_bytes([payload[2], payload[3]]);
                    col_row = Some((cols, rows));
                }
            }
            REC_ENDEL => {
                match elem {
                    ElemKind::Boundary | ElemKind::Box => {
                        if xy.len() >= 3 {
                            cur_cell.polygons.push(GdsPolygon {
                                layer,
                                datatype,
                                points: xy.clone(),
                            });
                        }
                    }
                    ElemKind::Path => {
                        if xy.len() >= 2 && width > 0 {
                            let pts: Vec<Point2Nm> =
                                xy.iter().map(|&[x, y]| Point2Nm::new(x, y)).collect();
                            if let Some(poly) = polyline_to_polygon(&pts, i64::from(width), false) {
                                cur_cell.polygons.push(GdsPolygon {
                                    layer,
                                    datatype,
                                    points: poly.outer.into_iter().map(|p| [p.x, p.y]).collect(),
                                });
                            }
                        }
                    }
                    ElemKind::Text => {
                        if let Some(&pos_xy) = xy.first() {
                            cur_cell.texts.push(GdsText {
                                layer,
                                texttype: datatype,
                                pos: pos_xy,
                                text: text_str.clone(),
                            });
                        }
                    }
                    ElemKind::Sref => {
                        if let Some(&pos_xy) = xy.first() {
                            cur_cell.refs.push(GdsRef {
                                sname: sname.clone(),
                                pos: pos_xy,
                                reflect_x,
                                angle_deg,
                                mag,
                                col_row: None,
                            });
                        }
                    }
                    ElemKind::Aref => {
                        if xy.len() >= 3 {
                            if let Some((cols, rows)) = col_row {
                                cur_cell.refs.push(GdsRef {
                                    sname: sname.clone(),
                                    pos: xy[0],
                                    reflect_x,
                                    angle_deg,
                                    mag,
                                    col_row: Some((cols, rows, xy[1], xy[2])),
                                });
                            }
                        }
                    }
                    ElemKind::None => {}
                }
                elem = ElemKind::None;
            }
            _ => {}
        }
    }

    let mut out_cells = BTreeMap::new();
    let mut out_texts = BTreeMap::new();
    let mut out_refs = BTreeMap::new();
    for (k, v) in cells {
        out_cells.insert(k.clone(), v.polygons);
        out_texts.insert(k.clone(), v.texts);
        out_refs.insert(k, v.refs);
    }
    Ok(GdsLibrary {
        name: lib_name,
        meters_per_dbu,
        cells: out_cells,
        texts: out_texts,
        refs: out_refs,
    })
}

/// Imports a GDSII file into a canonical [`Scene`] using `stackup`, flattening `top_cell`
/// (or auto-selecting the unique top cell) and extracting ports from text labels (format
/// `P1`, `P2`, `PORT1`, `RF_IN`, etc. or explicit overrides).
pub fn import_gds_scene(
    path: impl AsRef<Path>,
    top_cell: Option<&str>,
    stackup: Stackup,
    explicit_ports: Option<Vec<Port>>,
    limits: &ResourceLimits,
) -> Result<Scene> {
    let lib = read_gds_file(path.as_ref())?;
    let top_name = match top_cell {
        Some(c) => {
            if !lib.cells.contains_key(c) {
                return Err(FrontendError::Coded {
                    code: "EMS_GDS_CELL_NOT_FOUND",
                    message: format!("top cell '{c}' not found in GDSII library"),
                });
            }
            c.to_owned()
        }
        None => {
            let tops = lib.top_cells();
            tops.into_iter()
                .next()
                .ok_or_else(|| FrontendError::Coded {
                    code: "EMS_GDS_EMPTY",
                    message: "GDSII library contains no cells".into(),
                })?
        }
    };

    let dbu_to_nm = lib.meters_per_dbu * 1.0e9;
    let mut flat_polys: Vec<GdsPolygon> = Vec::new();
    let mut flat_texts: Vec<GdsText> = Vec::new();
    let mut stack_guard = BTreeSet::new();
    flatten_cell(
        &lib,
        &top_name,
        Affine2d::IDENTITY,
        0,
        &mut stack_guard,
        &mut flat_polys,
        &mut flat_texts,
        limits.max_polygons,
    )?;

    let mut conductors = Vec::new();
    let mut vias = Vec::new();
    let mut next_cond_id = 1u32;
    let mut next_via_id = 1u32;

    for poly in flat_polys {
        let pts_nm: Vec<Point2Nm> = poly
            .points
            .iter()
            .map(|&[x, y]| {
                Point2Nm::new(
                    (x as f64 * dbu_to_nm).round() as i64,
                    (y as f64 * dbu_to_nm).round() as i64,
                )
            })
            .collect();
        let mut p2 = Polygon2Nm {
            outer: pts_nm,
            holes: Vec::new(),
        };
        p2.normalize();
        if p2.outer.len() < 3 || Polygon2Nm::ring_signed_area2(&p2.outer).abs() == 0 {
            continue;
        }
        if let Some(c_idx) = stackup.conductor_by_gds(poly.layer, poly.datatype) {
            let cname = stackup.conductors[c_idx].name.clone();
            conductors.push(ConductorShape {
                id: next_cond_id,
                net: format!("NET_{cname}_{next_cond_id}"),
                layer: cname,
                polygon: p2,
                role_override: None,
                param_tag: None,
            });
            next_cond_id += 1;
        } else if let Some(v_idx) = stackup.via_by_gds(poly.layer, poly.datatype) {
            let vlayer = &stackup.vias[v_idx];
            if let Some(bb) = p2.bbox() {
                let cx = (bb.min_x + bb.max_x) / 2;
                let cy = (bb.min_y + bb.max_y) / 2;
                let area = p2.net_area_nm2();
                let radius = (area / std::f64::consts::PI).sqrt().round() as i64;
                // Only apply single-cut resistance_ohm_per_cut to single-cut polygons; large
                // merged via pillars/bars (area >> 1 cut) use exact physical pillar conductivity!
                let r_override = vlayer.resistance_ohm_per_cut.and_then(|r_cut| {
                    let h_m = (vlayer.thickness_nm as f64) * 1.0e-9;
                    let a_m2 = area * 1.0e-18;
                    let r_geom = h_m / (vlayer.sigma_s_per_m * a_m2).max(1.0e-30);
                    if r_geom < 0.5 * r_cut {
                        None
                    } else {
                        Some(r_cut)
                    }
                });
                vias.push(ViaBarrel {
                    id: next_via_id,
                    net: format!("VIA_{next_via_id}"),
                    center_nm: Point2Nm::new(cx, cy),
                    radius_nm: radius.max(50),
                    lower_layer: vlayer.lower_layer.clone(),
                    upper_layer: vlayer.upper_layer.clone(),
                    resistance_override_ohm: r_override,
                });
                next_via_id += 1;
            }
        }
    }

    // Extract ports either from explicit overrides or GDS text labels (sorted deterministically)
    let ports = if let Some(explicit) = explicit_ports {
        explicit
    } else {
        let mut labeled: Vec<(String, String, Point2Nm)> = Vec::new();
        for t in &flat_texts {
            if let Some(c_idx) = stackup.conductor_by_gds_label(t.layer, t.texttype) {
                let name = t.text.trim().to_owned();
                if name.is_empty() {
                    continue;
                }
                // Skip ground net labels when auto-generating signal ports
                let upper = name.to_ascii_uppercase();
                if matches!(upper.as_str(), "GND" | "VSS" | "SUB" | "VGND") {
                    continue;
                }
                let pt = Point2Nm::new(
                    (t.pos[0] as f64 * dbu_to_nm).round() as i64,
                    (t.pos[1] as f64 * dbu_to_nm).round() as i64,
                );
                labeled.push((name, stackup.conductors[c_idx].name.clone(), pt));
            }
        }
        labeled.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)));
        labeled
            .into_iter()
            .enumerate()
            .map(|(i, (name, layer, center_nm))| {
                // Estimate local metal width from containing polygon bbox
                let width_nm = conductors
                    .iter()
                    .find(|c| c.layer == layer && c.polygon.contains_point(center_nm))
                    .and_then(|c| c.polygon.bbox())
                    .map_or(5_000, |b| b.width_nm().min(b.height_nm()).max(1_000));
                Port {
                    index: i + 1,
                    name: name.clone(),
                    kind: PortKind::Edge,
                    z0_ohm: 50.0,
                    positive: PortTerminal {
                        layer,
                        center_nm,
                        width_nm,
                        direction_deg: 0.0,
                        net: Some(name),
                    },
                    negative: None,
                }
            })
            .collect()
    };

    let mut scene = Scene {
        schema: SCENE_SCHEMA.into(),
        name: top_name,
        source: SceneSource::IcGds,
        stackup,
        conductors,
        vias,
        bondwires: Vec::new(),
        ports,
    };
    scene.normalize_and_validate(limits)?;
    Ok(scene)
}

#[derive(Debug, Clone, Copy)]
struct Affine2d {
    a00: f64,
    a01: f64,
    a10: f64,
    a11: f64,
    tx: f64,
    ty: f64,
}

impl Affine2d {
    const IDENTITY: Self = Self {
        a00: 1.0,
        a01: 0.0,
        a10: 0.0,
        a11: 1.0,
        tx: 0.0,
        ty: 0.0,
    };

    fn from_gds(reflect_x: bool, angle_deg: f64, mag: f64, pos: [i64; 2]) -> Self {
        let rad = angle_deg.to_radians();
        let c = rad.cos() * mag;
        let s = rad.sin() * mag;
        let sy = if reflect_x { -1.0 } else { 1.0 };
        Self {
            a00: c,
            a01: -s * sy,
            a10: s,
            a11: c * sy,
            tx: pos[0] as f64,
            ty: pos[1] as f64,
        }
    }

    fn compose(self, child: Self) -> Self {
        Self {
            a00: self.a00 * child.a00 + self.a01 * child.a10,
            a01: self.a00 * child.a01 + self.a01 * child.a11,
            a10: self.a10 * child.a00 + self.a11 * child.a10,
            a11: self.a10 * child.a01 + self.a11 * child.a11,
            tx: self.a00 * child.tx + self.a01 * child.ty + self.tx,
            ty: self.a10 * child.tx + self.a11 * child.ty + self.ty,
        }
    }

    fn apply(self, p: [i64; 2]) -> [i64; 2] {
        let x = p[0] as f64;
        let y = p[1] as f64;
        [
            (self.a00 * x + self.a01 * y + self.tx).round() as i64,
            (self.a10 * x + self.a11 * y + self.ty).round() as i64,
        ]
    }
}

fn flatten_cell(
    lib: &GdsLibrary,
    name: &str,
    xf: Affine2d,
    depth: usize,
    active: &mut BTreeSet<String>,
    out_polys: &mut Vec<GdsPolygon>,
    out_texts: &mut Vec<GdsText>,
    max_polys: usize,
) -> Result<()> {
    if depth > MAX_HIERARCHY_DEPTH {
        return Err(FrontendError::Coded {
            code: "EMS_GDS_HIERARCHY_DEPTH",
            message: format!("GDSII hierarchy depth exceeded {MAX_HIERARCHY_DEPTH}"),
        });
    }
    if !active.insert(name.to_owned()) {
        return Err(FrontendError::Coded {
            code: "EMS_GDS_HIERARCHY_CYCLE",
            message: format!("cyclic GDSII cell reference detected at '{name}'"),
        });
    }
    if let Some(polys) = lib.cells.get(name) {
        if out_polys.len() + polys.len() > max_polys {
            return Err(FrontendError::Coded {
                code: "EMS_LIMIT_POLYGONS",
                message: format!("flattened GDSII polygons exceed limit {max_polys}"),
            });
        }
        for p in polys {
            out_polys.push(GdsPolygon {
                layer: p.layer,
                datatype: p.datatype,
                points: p.points.iter().map(|&pt| xf.apply(pt)).collect(),
            });
        }
    }
    if let Some(texts) = lib.texts.get(name) {
        for t in texts {
            out_texts.push(GdsText {
                layer: t.layer,
                texttype: t.texttype,
                pos: xf.apply(t.pos),
                text: t.text.clone(),
            });
        }
    }
    if let Some(refs) = lib.refs.get(name) {
        for r in refs {
            if let Some((cols, rows, p_col, p_row)) = r.col_row {
                let c = cols.max(1) as usize;
                let rw = rows.max(1) as usize;
                let dcx = (p_col[0] - r.pos[0]) as f64 / (c as f64);
                let dcy = (p_col[1] - r.pos[1]) as f64 / (c as f64);
                let drx = (p_row[0] - r.pos[0]) as f64 / (rw as f64);
                let dry = (p_row[1] - r.pos[1]) as f64 / (rw as f64);
                for ic in 0..c {
                    for ir in 0..rw {
                        let px = r.pos[0] + (ic as f64 * dcx + ir as f64 * drx).round() as i64;
                        let py = r.pos[1] + (ic as f64 * dcy + ir as f64 * dry).round() as i64;
                        let child_xf = xf.compose(Affine2d::from_gds(
                            r.reflect_x,
                            r.angle_deg,
                            r.mag,
                            [px, py],
                        ));
                        flatten_cell(
                            lib,
                            &r.sname,
                            child_xf,
                            depth + 1,
                            active,
                            out_polys,
                            out_texts,
                            max_polys,
                        )?;
                    }
                }
            } else {
                let child_xf =
                    xf.compose(Affine2d::from_gds(r.reflect_x, r.angle_deg, r.mag, r.pos));
                flatten_cell(
                    lib,
                    &r.sname,
                    child_xf,
                    depth + 1,
                    active,
                    out_polys,
                    out_texts,
                    max_polys,
                )?;
            }
        }
    }
    active.remove(name);
    Ok(())
}

/// Clean-room binary GDSII stream encoder (1 nm DBU, 0.001 µm user unit) for writing
/// DRC-clean RFIC passive test fixtures and evolved RSI layouts.
pub fn write_gds_file(
    path: impl AsRef<Path>,
    cell_name: &str,
    polygons: &[GdsPolygon],
    texts: &[GdsText],
) -> Result<()> {
    let bytes = encode_gds_bytes(cell_name, polygons, texts);
    let path_ref = path.as_ref();
    fs::write(path_ref, bytes).map_err(|source| FrontendError::Io {
        path: path_ref.display().to_string(),
        source,
    })
}

/// Encodes a single-cell GDSII stream (`1 nm` DBU = `1e-9 m`, `0.001` user units/DBU).
#[must_use]
pub fn encode_gds_bytes(cell_name: &str, polygons: &[GdsPolygon], texts: &[GdsText]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    push_rec(&mut out, REC_HEADER, &600_i16.to_be_bytes());
    let zero_ts = [0u8; 24];
    push_rec(&mut out, REC_BGNLIB, &zero_ts);
    push_ascii_rec(&mut out, REC_LIBNAME, cell_name);
    let mut units = [0u8; 16];
    units[0..8].copy_from_slice(&encode_gds_real8(1.0e-3)); // 0.001 um/DBU
    units[8..16].copy_from_slice(&encode_gds_real8(1.0e-9)); // 1 nm/DBU
    push_rec(&mut out, REC_UNITS, &units);

    push_rec(&mut out, REC_BGNSTR, &zero_ts);
    push_ascii_rec(&mut out, REC_STRNAME, cell_name);

    for p in polygons {
        if p.points.len() < 3 {
            continue;
        }
        push_rec(&mut out, REC_BOUNDARY, &[]);
        push_rec(&mut out, REC_LAYER, &p.layer.to_be_bytes());
        push_rec(&mut out, REC_DATATYPE, &p.datatype.to_be_bytes());
        let mut xy_bytes = Vec::with_capacity((p.points.len() + 1) * 8);
        for &[x, y] in &p.points {
            xy_bytes.extend_from_slice(&(x as i32).to_be_bytes());
            xy_bytes.extend_from_slice(&(y as i32).to_be_bytes());
        }
        if p.points.first() != p.points.last() {
            let [x0, y0] = p.points[0];
            xy_bytes.extend_from_slice(&(x0 as i32).to_be_bytes());
            xy_bytes.extend_from_slice(&(y0 as i32).to_be_bytes());
        }
        push_rec(&mut out, REC_XY, &xy_bytes);
        push_rec(&mut out, REC_ENDEL, &[]);
    }

    for t in texts {
        push_rec(&mut out, REC_TEXT, &[]);
        push_rec(&mut out, REC_LAYER, &t.layer.to_be_bytes());
        push_rec(&mut out, REC_TEXTTYPE, &t.texttype.to_be_bytes());
        let mut xy_bytes = [0u8; 8];
        xy_bytes[0..4].copy_from_slice(&(t.pos[0] as i32).to_be_bytes());
        xy_bytes[4..8].copy_from_slice(&(t.pos[1] as i32).to_be_bytes());
        push_rec(&mut out, REC_XY, &xy_bytes);
        push_ascii_rec(&mut out, REC_STRING, &t.text);
        push_rec(&mut out, REC_ENDEL, &[]);
    }

    push_rec(&mut out, REC_ENDSTR, &[]);
    push_rec(&mut out, REC_ENDLIB, &[]);
    out
}

fn push_rec(out: &mut Vec<u8>, code: u16, payload: &[u8]) {
    let len = (4 + payload.len()) as u16;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&code.to_be_bytes());
    out.extend_from_slice(payload);
}

fn push_ascii_rec(out: &mut Vec<u8>, code: u16, s: &str) {
    let mut b = s.as_bytes().to_vec();
    if b.len() % 2 == 1 {
        b.push(0);
    }
    push_rec(out, code, &b);
}

fn decode_gds_ascii(payload: &[u8]) -> String {
    let trimmed = match payload.last() {
        Some(0) => &payload[..payload.len() - 1],
        _ => payload,
    };
    String::from_utf8_lossy(trimmed).into_owned()
}

/// Decodes IBM System/360 8-byte excess-64 hexadecimal floating-point (GDSII REAL8).
fn decode_gds_real8(b: &[u8]) -> f64 {
    let neg = (b[0] & 0x80) != 0;
    let exp = i32::from(b[0] & 0x7F) - 64;
    let mut mant: u64 = 0;
    for &byte in &b[1..8] {
        mant = (mant << 8) | u64::from(byte);
    }
    if mant == 0 {
        return 0.0;
    }
    let frac = (mant as f64) / ((1u64 << 56) as f64);
    let val = frac * 16.0_f64.powi(exp);
    if neg { -val } else { val }
}

/// Encodes an IEEE `f64` into IBM System/360 8-byte GDSII REAL8.
fn encode_gds_real8(v: f64) -> [u8; 8] {
    if v == 0.0 || !v.is_finite() {
        return [0u8; 8];
    }
    let neg = v < 0.0;
    let mut abs_v = v.abs();
    let mut exp: i32 = 0;
    while abs_v >= 1.0 {
        abs_v /= 16.0;
        exp += 1;
    }
    while abs_v < 1.0 / 16.0 {
        abs_v *= 16.0;
        exp -= 1;
    }
    let mant = (abs_v * ((1u64 << 56) as f64)).round() as u64;
    let mut out = [0u8; 8];
    out[0] = ((exp + 64).clamp(0, 127) as u8) | if neg { 0x80 } else { 0 };
    for i in 0..7 {
        out[7 - i] = ((mant >> (8 * i)) & 0xFF) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustems_stack::ihp_sg13g2_stackup;

    #[test]
    fn gds_roundtrip_encodes_and_imports_ihp_scene() {
        let polys = vec![GdsPolygon {
            layer: 134,
            datatype: 0,
            points: vec![[0, 0], [100_000, 0], [100_000, 10_000], [0, 10_000]],
        }];
        let texts = vec![
            GdsText {
                layer: 134,
                texttype: 1,
                pos: [0, 5_000],
                text: "P1".into(),
            },
            GdsText {
                layer: 134,
                texttype: 1,
                pos: [100_000, 5_000],
                text: "P2".into(),
            },
        ];
        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        write_gds_file(tmp.path(), "TEST_LINE", &polys, &texts).expect("write gds");
        let scene = import_gds_scene(
            tmp.path(),
            None,
            ihp_sg13g2_stackup(),
            None,
            &ResourceLimits::default(),
        )
        .expect("import gds");
        assert_eq!(scene.name, "TEST_LINE");
        assert_eq!(scene.conductors.len(), 1);
        assert_eq!(scene.conductors[0].layer, "TopMetal2");
        assert_eq!(scene.ports.len(), 2);
    }
}
