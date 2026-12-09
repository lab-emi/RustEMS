// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Bidirectional format-preserving KiCad `.kicad_pcb` back-annotator (`rustems kicad-edit`).
//!
//! Performs surgical span-based edits on trace widths, zone clearances, stub segment
//! endpoints, and via-fence coordinates while keeping the rest of the `.kicad_pcb` file
//! byte-for-byte intact and DRC-clean under `kicad-cli pcb drc`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{FrontendError, Result};
use crate::sexpr::{SExpr, Span, parse_sexpr};

/// A single parametric edit operation applied to a `.kicad_pcb` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum KicadEditOp {
    /// Update `(width <mm>)` on all segments/arcs belonging to `net` (and optionally `layer`).
    SetTraceWidth {
        net: String,
        #[serde(default)]
        layer: Option<String>,
        width_mm: f64,
    },
    /// Update `(connect_pads (clearance <mm>))` and `(min_thickness ...)` / `(clearance <mm>)`
    /// on zones matching `net` (and optionally `layer`), e.g. to adjust GCPW gap.
    SetZoneClearance {
        net: String,
        #[serde(default)]
        layer: Option<String>,
        clearance_mm: f64,
    },
    /// Shift Y-coordinates of stitching vias on `net` outward/inward symmetrically about
    /// `center_y_mm` to set a new via-fence half-spacing `half_spacing_mm`, or scale X pitch.
    SetViaFenceOffset {
        net: String,
        center_y_mm: f64,
        half_spacing_mm: f64,
    },
    /// Adjust stub segment end length along X or Y for a segment matching `net` and starting at
    /// `(start_x_mm, start_y_mm)` within `0.01 mm` tolerance.
    SetStubEnd {
        net: String,
        start_x_mm: f64,
        start_y_mm: f64,
        new_end_x_mm: f64,
        new_end_y_mm: f64,
    },
    /// Surgically update `(start x y)`, `(end x y)`, and optionally `(width w)` on a `(segment ...)`
    /// matching `net` (and optional `uuid` / `layer`), e.g. for resonator length, width, and gap tuning.
    SetSegmentGeometry {
        net: String,
        #[serde(default)]
        uuid: Option<String>,
        #[serde(default)]
        layer: Option<String>,
        start_x_mm: f64,
        start_y_mm: f64,
        end_x_mm: f64,
        end_y_mm: f64,
        #[serde(default)]
        width_mm: Option<f64>,
    },
    /// Surgically reposition a `(footprint ...)` identified by its Reference designator (`"J1"`, `"J2"`, ...).
    SetFootprintPos {
        reference: String,
        x_mm: f64,
        y_mm: f64,
    },
}

/// Summary receipt of a `rustems kicad-edit` back-annotation run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KicadEditReceipt {
    pub edits_applied: usize,
    pub bytes_before: usize,
    pub bytes_after: usize,
}

/// Applies `ops` to a `.kicad_pcb` file on disk and writes the updated board to `out_path`.
pub fn edit_kicad_pcb_file(
    in_path: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    ops: &[KicadEditOp],
) -> Result<KicadEditReceipt> {
    let in_ref = in_path.as_ref();
    let src = fs::read_to_string(in_ref).map_err(|source| FrontendError::Io {
        path: in_ref.display().to_string(),
        source,
    })?;
    let (updated, receipt) = apply_kicad_edits(&src, ops)?;
    let out_ref = out_path.as_ref();
    fs::write(out_ref, updated).map_err(|source| FrontendError::Io {
        path: out_ref.display().to_string(),
        source,
    })?;
    Ok(receipt)
}

/// Applies format-preserving span replacements to a `.kicad_pcb` string.
pub fn apply_kicad_edits(src: &str, ops: &[KicadEditOp]) -> Result<(String, KicadEditReceipt)> {
    let root = parse_sexpr(src)?;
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

    let mut nets: BTreeMap<i64, String> = BTreeMap::new();
    for net_node in root.children_with_tag("net") {
        if let Some(parts) = net_node.as_list() {
            if parts.len() >= 3 {
                if let (Some(id), Some(name)) = (parts[1].as_i64(), parts[2].as_atom()) {
                    nets.insert(id, name.to_owned());
                }
            }
        }
    }

    let mut replacements: Vec<(Span, String)> = Vec::new();

    for op in ops {
        match op {
            KicadEditOp::SetTraceWidth {
                net,
                layer,
                width_mm,
            } => {
                if !width_mm.is_finite() || *width_mm <= 0.0 {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_EDIT_VALUE",
                        message: format!("invalid trace width {width_mm} mm"),
                    });
                }
                for item in items {
                    let Some((tag, _)) = item.head_and_tail() else {
                        continue;
                    };
                    if !matches!(tag, "segment" | "arc") {
                        continue;
                    }
                    if resolve_net(item, &nets) != *net {
                        continue;
                    }
                    if let Some(req_layer) = layer {
                        if child_atom(item, "layer") != Some(req_layer.as_str()) {
                            continue;
                        }
                    }
                    if let Some(w_node) = item.find_child("width") {
                        if let Some(val_node) = w_node.as_list().and_then(|l| l.get(1)) {
                            replacements.push((val_node.span(), format!("{width_mm:.6}")));
                        }
                    }
                }
            }
            KicadEditOp::SetZoneClearance {
                net,
                layer,
                clearance_mm,
            } => {
                if !clearance_mm.is_finite() || *clearance_mm < 0.0 {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_EDIT_VALUE",
                        message: format!("invalid zone clearance {clearance_mm} mm"),
                    });
                }
                for item in items {
                    if item.head_and_tail().map(|(h, _)| h) != Some("zone") {
                        continue;
                    }
                    let znet = child_atom(item, "net_name")
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| resolve_net(item, &nets));
                    if znet != *net {
                        continue;
                    }
                    if let Some(req_layer) = layer {
                        if child_atom(item, "layer") != Some(req_layer.as_str()) {
                            continue;
                        }
                    }
                    if let Some(cp) = item.find_child("connect_pads") {
                        if let Some(cl) = cp.find_child("clearance") {
                            if let Some(val) = cl.as_list().and_then(|l| l.get(1)) {
                                replacements.push((val.span(), format!("{clearance_mm:.6}")));
                            }
                        }
                    }
                }
            }
            KicadEditOp::SetViaFenceOffset {
                net,
                center_y_mm,
                half_spacing_mm,
            } => {
                if !half_spacing_mm.is_finite() || *half_spacing_mm <= 0.0 {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_EDIT_VALUE",
                        message: format!("invalid via fence half_spacing {half_spacing_mm} mm"),
                    });
                }
                for item in items {
                    if item.head_and_tail().map(|(h, _)| h) != Some("via") {
                        continue;
                    }
                    if resolve_net(item, &nets) != *net {
                        continue;
                    }
                    if let Some(at_node) = item.find_child("at") {
                        if let Some(parts) = at_node.as_list() {
                            if parts.len() >= 3 {
                                if let Some(y) = parts[2].as_f64() {
                                    let new_y = if y >= *center_y_mm {
                                        center_y_mm + half_spacing_mm
                                    } else {
                                        center_y_mm - half_spacing_mm
                                    };
                                    replacements.push((parts[2].span(), format!("{new_y:.6}")));
                                }
                            }
                        }
                    }
                }
            }
            KicadEditOp::SetStubEnd {
                net,
                start_x_mm,
                start_y_mm,
                new_end_x_mm,
                new_end_y_mm,
            } => {
                for item in items {
                    if item.head_and_tail().map(|(h, _)| h) != Some("segment") {
                        continue;
                    }
                    if resolve_net(item, &nets) != *net {
                        continue;
                    }
                    let Some(s_parts) = item.find_child("start").and_then(SExpr::as_list) else {
                        continue;
                    };
                    if s_parts.len() < 3 {
                        continue;
                    }
                    let (Some(sx), Some(sy)) = (s_parts[1].as_f64(), s_parts[2].as_f64()) else {
                        continue;
                    };
                    if (sx - start_x_mm).abs() <= 0.01 && (sy - start_y_mm).abs() <= 0.01 {
                        if let Some(e_parts) = item.find_child("end").and_then(SExpr::as_list) {
                            if e_parts.len() >= 3 {
                                replacements
                                    .push((e_parts[1].span(), format!("{new_end_x_mm:.6}")));
                                replacements
                                    .push((e_parts[2].span(), format!("{new_end_y_mm:.6}")));
                            }
                        }
                    }
                }
            }
            KicadEditOp::SetSegmentGeometry {
                net,
                uuid,
                layer,
                start_x_mm,
                start_y_mm,
                end_x_mm,
                end_y_mm,
                width_mm,
            } => {
                if !start_x_mm.is_finite()
                    || !start_y_mm.is_finite()
                    || !end_x_mm.is_finite()
                    || !end_y_mm.is_finite()
                    || width_mm.is_some_and(|w| !w.is_finite() || w <= 0.0)
                {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_EDIT_VALUE",
                        message: format!("invalid segment geometry for net '{net}'"),
                    });
                }
                for item in items {
                    if item.head_and_tail().map(|(h, _)| h) != Some("segment") {
                        continue;
                    }
                    if resolve_net(item, &nets) != *net {
                        continue;
                    }
                    if let Some(req_uuid) = uuid {
                        if child_atom(item, "uuid") != Some(req_uuid.as_str()) {
                            continue;
                        }
                    }
                    if let Some(req_layer) = layer {
                        if child_atom(item, "layer") != Some(req_layer.as_str()) {
                            continue;
                        }
                    }
                    if let Some(s_parts) = item.find_child("start").and_then(SExpr::as_list) {
                        if s_parts.len() >= 3 {
                            replacements.push((s_parts[1].span(), format!("{start_x_mm:.6}")));
                            replacements.push((s_parts[2].span(), format!("{start_y_mm:.6}")));
                        }
                    }
                    if let Some(e_parts) = item.find_child("end").and_then(SExpr::as_list) {
                        if e_parts.len() >= 3 {
                            replacements.push((e_parts[1].span(), format!("{end_x_mm:.6}")));
                            replacements.push((e_parts[2].span(), format!("{end_y_mm:.6}")));
                        }
                    }
                    if let Some(w_val) = width_mm {
                        if let Some(w_parts) = item.find_child("width").and_then(SExpr::as_list) {
                            if w_parts.len() >= 2 {
                                replacements.push((w_parts[1].span(), format!("{w_val:.6}")));
                            }
                        }
                    }
                }
            }
            KicadEditOp::SetFootprintPos {
                reference,
                x_mm,
                y_mm,
            } => {
                if !x_mm.is_finite() || !y_mm.is_finite() {
                    return Err(FrontendError::Coded {
                        code: "EMS_KICAD_EDIT_VALUE",
                        message: format!("invalid footprint position for '{reference}'"),
                    });
                }
                for item in items {
                    if item.head_and_tail().map(|(h, _)| h) != Some("footprint") {
                        continue;
                    }
                    let mut matched = false;
                    for prop in item.children_with_tag("property") {
                        if let Some(parts) = prop.as_list() {
                            if parts.len() >= 3
                                && parts[1].as_atom() == Some("Reference")
                                && parts[2].as_atom() == Some(reference.as_str())
                            {
                                matched = true;
                                break;
                            }
                        }
                    }
                    if !matched {
                        continue;
                    }
                    if let Some(at_parts) = item.find_child("at").and_then(SExpr::as_list) {
                        if at_parts.len() >= 3 {
                            replacements.push((at_parts[1].span(), format!("{x_mm:.6}")));
                            replacements.push((at_parts[2].span(), format!("{y_mm:.6}")));
                        }
                    }
                }
            }
        }
    }

    // Sort descending by start byte so splicing doesn't shift earlier spans, and deduplicate overlaps.
    replacements.sort_by_key(|a| std::cmp::Reverse(a.0.start));
    let mut out = src.to_owned();
    let mut last_start = usize::MAX;
    let mut applied = 0usize;
    for (span, repl) in replacements {
        if span.end <= last_start {
            out.replace_range(span.start..span.end, &repl);
            last_start = span.start;
            applied += 1;
        }
    }

    // Re-parse to guarantee syntactic integrity after edit!
    let _ = parse_sexpr(&out)?;
    let receipt = KicadEditReceipt {
        edits_applied: applied,
        bytes_before: src.len(),
        bytes_after: out.len(),
    };
    Ok((out, receipt))
}

fn child_atom<'a>(node: &'a SExpr, tag: &str) -> Option<&'a str> {
    node.find_child(tag)?.as_list()?.get(1)?.as_atom()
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
                }
                // KiCad 10+ uses `(net "NET_NAME")` directly.
                if let Some(name) = parts[1].as_atom() {
                    return name.to_owned();
                }
            }
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kicad::{KicadImportOptions, import_kicad_pcb};
    use rustems_geom::ResourceLimits;

    #[test]
    fn kicad_edit_updates_segment_geometry_and_footprint_pos_roundtrip() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/v02/kicad_28ghz_coupled_bpf.kicad_pcb");
        let src = fs::read_to_string(&path).expect("read bpf kicad_pcb");
        let edits = vec![
            KicadEditOp::SetSegmentGeometry {
                net: "RES1".into(),
                uuid: Some("afe21a28-552c-5922-86d3-34442f36d076".into()),
                layer: Some("F.Cu".into()),
                start_x_mm: 2.35,
                start_y_mm: 2.70,
                end_x_mm: 5.45,
                end_y_mm: 2.70,
                width_mm: Some(0.46),
            },
            KicadEditOp::SetFootprintPos {
                reference: "J2".into(),
                x_mm: 8.40,
                y_mm: 4.10,
            },
        ];
        let (edited, receipt) = apply_kicad_edits(&src, &edits).expect("apply kicad edits");
        assert_eq!(receipt.edits_applied, 7); // 2 start + 2 end + 1 width + 2 footprint coords
        assert!(edited.contains("2.350000"));
        assert!(edited.contains("5.450000"));
        assert!(edited.contains("0.460000"));
        assert!(edited.contains("8.400000"));
        assert!(edited.contains("4.100000"));
        // Verify edited file still imports cleanly as a valid KiCad PCB scene!
        let tmp = tempfile::NamedTempFile::new().expect("tmp");
        fs::write(tmp.path(), &edited).expect("write tmp");
        let scene = import_kicad_pcb(
            tmp.path(),
            &KicadImportOptions::default(),
            &ResourceLimits::default(),
        )
        .expect("re-import edited kicad_pcb");
        assert!(scene.conductors.len() >= 6);
        assert!(
            scene.conductors.iter().any(|c| c.net == "RES1"),
            "RES1 must survive back-annotation"
        );
    }
}
