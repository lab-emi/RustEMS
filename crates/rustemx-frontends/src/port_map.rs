// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Explicit port-map specification for KiCad `.kicad_pcb` and GDSII imports.

use std::fs;
use std::path::Path;

use rustemx_geom::PortKind;
use serde::{Deserialize, Serialize};

use crate::error::{FrontendError, Result};

/// Schema identifier for port-map JSON files.
pub const PORT_MAP_SCHEMA: &str = "rustemx.ports.v1";

/// Terminal reference inside a port map (either a KiCad `Ref.Pad` designator or explicit coordinates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PortTerminalSpec {
    /// Reference a KiCad footprint pad by reference designator and pad number (e.g. `"J1"`, `"1"`).
    KicadPad {
        footprint: String,
        pad: String,
        #[serde(default)]
        direction_deg: f64,
    },
    /// Explicit layer + coordinate in mm (PCB) or um (IC).
    Coordinate {
        layer: String,
        x_mm: f64,
        y_mm: f64,
        width_mm: f64,
        #[serde(default)]
        direction_deg: f64,
        #[serde(default)]
        net: Option<String>,
    },
}

/// One port definition in a [`PortMap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortMapEntry {
    pub name: String,
    #[serde(default = "default_port_kind")]
    pub kind: PortKind,
    #[serde(default = "default_z0")]
    pub z0_ohm: f64,
    pub positive: PortTerminalSpec,
    #[serde(default)]
    pub negative: Option<PortTerminalSpec>,
}

const fn default_port_kind() -> PortKind {
    PortKind::Edge
}

const fn default_z0() -> f64 {
    50.0
}

/// External JSON port-map file attaching EM ports to KiCad pads or coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortMap {
    pub schema: String,
    pub ports: Vec<PortMapEntry>,
}

impl PortMap {
    /// Loads and validates a `rustemx.ports.v1` JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let text = fs::read_to_string(path_ref).map_err(|source| FrontendError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let map: Self = serde_json::from_str(&text)?;
        if map.schema != PORT_MAP_SCHEMA {
            return Err(FrontendError::Coded {
                code: "EMX_PORT_MAP_SCHEMA",
                message: format!(
                    "expected port map schema '{PORT_MAP_SCHEMA}', got '{}'",
                    map.schema
                ),
            });
        }
        Ok(map)
    }
}
