// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! The tracked `KiCad` boards of `fixtures/v02` as scenes for solver tests, so that no test needs
//! files from an earlier benchmark run.

use rustems_frontends::{KicadImportOptions, PortMap, import_kicad_pcb};
use rustems_geom::{ResourceLimits, Scene};
use rustems_stack::Stackup;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/v02");

/// Imports the board `name` with its port map, as the `rustems` command line does.
pub(crate) fn board(name: &str, stackup: Stackup) -> Scene {
    let ports = PortMap::load_json(format!("{FIXTURES}/{name}.ports.json"))
        .unwrap_or_else(|e| panic!("port map of {name}: {e}"));
    let options = KicadImportOptions {
        stackup_override: Some(stackup),
        port_map: Some(ports),
        ..KicadImportOptions::default()
    };
    import_kicad_pcb(
        format!("{FIXTURES}/{name}.kicad_pcb"),
        &options,
        &ResourceLimits::default(),
    )
    .unwrap_or_else(|e| panic!("board {name}: {e}"))
}
