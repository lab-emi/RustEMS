// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Explicit port-map specification for KiCad `.kicad_pcb` and GDSII imports.

use std::fs;
use std::path::Path;

use rustems_geom::{Point2Nm, Port, PortKind, PortTerminal};
use serde::{Deserialize, Serialize};

use crate::error::{FrontendError, Result};

/// Schema identifier for port-map JSON files.
pub const PORT_MAP_SCHEMA: &str = "rustems.ports.v1";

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
    /// Loads and validates a `rustems.ports.v1` JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let text = fs::read_to_string(path_ref).map_err(|source| FrontendError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let map: Self = serde_json::from_str(&text)?;
        if map.schema != PORT_MAP_SCHEMA {
            return Err(FrontendError::Coded {
                code: "EMS_PORT_MAP_SCHEMA",
                message: format!(
                    "expected port map schema '{PORT_MAP_SCHEMA}', got '{}'",
                    map.schema
                ),
            });
        }
        Ok(map)
    }

    /// Resolves coordinate-based port entries into canonical [`Port`]s for GDSII/scene import.
    pub fn to_coordinate_ports(&self) -> Result<Vec<Port>> {
        let mut out = Vec::with_capacity(self.ports.len());
        let to_term = |spec: &PortTerminalSpec, port_name: &str| -> Result<PortTerminal> {
            match spec {
                PortTerminalSpec::Coordinate {
                    layer,
                    x_mm,
                    y_mm,
                    width_mm,
                    direction_deg,
                    net,
                } => Ok(PortTerminal {
                    layer: layer.clone(),
                    center_nm: Point2Nm::new(
                        (x_mm * 1.0e6).round() as i64,
                        (y_mm * 1.0e6).round() as i64,
                    ),
                    width_nm: (width_mm * 1.0e6).round() as i64,
                    direction_deg: *direction_deg,
                    net: net.clone(),
                }),
                PortTerminalSpec::KicadPad { .. } => Err(FrontendError::Coded {
                    code: "EMS_PORT_MAP_MODE",
                    message: format!(
                        "port '{port_name}' uses kicad_pad mode which is invalid for GDSII import"
                    ),
                }),
            }
        };
        for (idx, entry) in self.ports.iter().enumerate() {
            let positive = to_term(&entry.positive, &entry.name)?;
            let negative = match &entry.negative {
                Some(neg) => Some(to_term(neg, &entry.name)?),
                None => None,
            };
            out.push(Port {
                index: idx + 1,
                name: entry.name.clone(),
                kind: entry.kind,
                z0_ohm: entry.z0_ohm,
                positive,
                negative,
            });
        }
        Ok(out)
    }
}
