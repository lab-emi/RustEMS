// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Pure-Rust GDSII and KiCad `.kicad_pcb` frontends, port-map extraction,
//! and format-preserving KiCad back-annotation.

pub mod error;
pub mod gds;
pub mod kicad;
pub mod kicad_edit;
pub mod port_map;
pub mod sexpr;

pub use error::{FrontendError, Result};
pub use gds::{
    GdsLibrary, GdsPolygon, GdsText, encode_gds_bytes, import_gds_scene, parse_gds_bytes,
    read_gds_file, write_gds_file,
};
pub use kicad::{KicadImportOptions, UnfilledZonePolicy, import_kicad_pcb, import_kicad_pcb_str};
pub use kicad_edit::{KicadEditOp, KicadEditReceipt, apply_kicad_edits, edit_kicad_pcb_file};
pub use port_map::{PORT_MAP_SCHEMA, PortMap, PortMapEntry, PortTerminalSpec};
pub use sexpr::{SExpr, Span, parse_sexpr};
