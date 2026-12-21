// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Explicit port-map specification for KiCad `.kicad_pcb` and GDSII imports.

use std::collections::BTreeSet;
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
    /// Explicit layer + coordinate in mm (PCB/IC) or exact integer-nm edge segment (`edge_nm`).
    Coordinate {
        layer: String,
        #[serde(default)]
        x_mm: f64,
        #[serde(default)]
        y_mm: f64,
        #[serde(default)]
        width_mm: f64,
        /// Optional exact integer-nanometer edge endpoints `[x0, y0, x1, y1]`; when present,
        /// supersedes `x_mm`/`y_mm`/`width_mm` to avoid floating-point rounding drift.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edge_nm: Option<[i64; 4]>,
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
    /// Optional complex port reference impedance `[re, im]` in ohms (emitted by `rusteda.em-port.v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z0_complex_ohm: Option<[f64; 2]>,
    pub positive: PortTerminalSpec,
    #[serde(default)]
    pub negative: Option<PortTerminalSpec>,
    /// Optional partner port name for `differential` ports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_port: Option<String>,
    /// Optional schematic pin name for bijection verification in `rusteda flow rf-extract`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schematic_pin: Option<String>,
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
                    edge_nm,
                    direction_deg,
                    net,
                } => {
                    let (center_nm, width_nm) = if let Some([x0, y0, x1, y1]) = edge_nm {
                        if x0 == x1 && y0 == y1 {
                            return Err(FrontendError::Coded {
                                code: "EMS_PORT_MAP_EDGE",
                                message: format!("port '{port_name}' has zero-length edge_nm"),
                            });
                        }
                        let cx = x0.midpoint(*x1);
                        let cy = y0.midpoint(*y1);
                        let w = (((*x1 - *x0) as f64).hypot((*y1 - *y0) as f64)).round() as i64;
                        (Point2Nm::new(cx, cy), w)
                    } else {
                        (
                            Point2Nm::new(
                                (x_mm * 1.0e6).round() as i64,
                                (y_mm * 1.0e6).round() as i64,
                            ),
                            (width_mm * 1.0e6).round() as i64,
                        )
                    };
                    Ok(PortTerminal {
                        layer: layer.clone(),
                        center_nm,
                        width_nm,
                        direction_deg: *direction_deg,
                        net: net.clone(),
                    })
                }
                PortTerminalSpec::KicadPad { .. } => Err(FrontendError::Coded {
                    code: "EMS_PORT_MAP_MODE",
                    message: format!(
                        "port '{port_name}' uses kicad_pad mode which is invalid for GDSII import"
                    ),
                }),
            }
        };
        let known_names: BTreeSet<&str> = self.ports.iter().map(|e| e.name.as_str()).collect();
        for (idx, entry) in self.ports.iter().enumerate() {
            if let Some([_, im]) = entry.z0_complex_ohm
                && !im.is_finite()
            {
                return Err(FrontendError::Coded {
                    code: "EMS_PORT_MAP_Z0",
                    message: format!("port '{}' has non-finite Im(z0) = {im}", entry.name),
                });
            }
            let z0_eff = entry.z0_complex_ohm.map_or(entry.z0_ohm, |[re, _]| re);
            if !z0_eff.is_finite() || z0_eff <= 0.0 {
                return Err(FrontendError::Coded {
                    code: "EMS_PORT_MAP_Z0",
                    message: format!("port '{}' has invalid Re(z0) = {z0_eff}", entry.name),
                });
            }
            if let Some(partner) = &entry.pair_port {
                if partner == &entry.name {
                    return Err(FrontendError::Coded {
                        code: "EMS_PORT_MAP_PAIR",
                        message: format!("port '{}' cannot pair with itself", entry.name),
                    });
                }
                if !known_names.contains(partner.as_str()) {
                    return Err(FrontendError::Coded {
                        code: "EMS_PORT_MAP_PAIR",
                        message: format!(
                            "port '{}' references unknown pair_port '{partner}'",
                            entry.name
                        ),
                    });
                }
            }
            let positive = to_term(&entry.positive, &entry.name)?;
            let negative = match &entry.negative {
                Some(neg) => Some(to_term(neg, &entry.name)?),
                None => None,
            };
            out.push(Port {
                index: idx + 1,
                name: entry.name.clone(),
                kind: entry.kind,
                z0_ohm: z0_eff,
                positive,
                negative,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_exact_edge_nm_and_rf_port_kinds() {
        let json = r#"{
            "schema": "rustems.ports.v1",
            "ports": [
                {
                    "name": "P_p",
                    "kind": "differential",
                    "z0_ohm": 50.0,
                    "z0_complex_ohm": [50.0, 12.5],
                    "pair_port": "P_n",
                    "schematic_pin": "INP",
                    "positive": { "mode": "coordinate", "layer": "TopMetal2", "edge_nm": [1000, 2000, 1000, 7000], "direction_deg": 180.0 },
                    "negative": { "mode": "coordinate", "layer": "TopMetal1", "edge_nm": [1000, 2000, 1000, 7000], "direction_deg": 180.0 }
                },
                {
                    "name": "P_n",
                    "kind": "differential",
                    "pair_port": "P_p",
                    "positive": { "mode": "coordinate", "layer": "TopMetal2", "edge_nm": [1000, 12000, 1000, 17000] }
                },
                {
                    "name": "P_int",
                    "kind": "co_calibrated_internal",
                    "positive": { "mode": "coordinate", "layer": "Metal5", "edge_nm": [0, 0, 4000, 0] }
                },
                {
                    "name": "P_gap",
                    "kind": "lumped_gap",
                    "positive": { "mode": "coordinate", "layer": "TopMetal2", "x_mm": 0.01, "y_mm": 0.02, "width_mm": 0.005 }
                }
            ]
        }"#;
        let map: PortMap = serde_json::from_str(json).expect("valid port map");
        let ports = map.to_coordinate_ports().expect("resolves cleanly");
        assert_eq!(ports.len(), 4);
        assert_eq!(ports[0].kind, PortKind::Differential);
        assert_eq!(ports[0].positive.center_nm, Point2Nm::new(1000, 4500));
        assert_eq!(ports[0].positive.width_nm, 5000);
        assert!(ports[0].negative.is_some());
        assert_eq!(ports[2].kind, PortKind::CoCalibratedInternal);
        assert_eq!(ports[3].kind, PortKind::DeltaGap);
    }

    #[test]
    fn rejects_invalid_edge_z0_and_pair_port() {
        let zero_edge: PortMap = serde_json::from_str(
            r#"{"schema":"rustems.ports.v1","ports":[{"name":"P1","positive":{"mode":"coordinate","layer":"M1","edge_nm":[5,5,5,5]}}]}"#,
        )
        .unwrap();
        assert!(zero_edge.to_coordinate_ports().is_err());

        let bad_z0: PortMap = serde_json::from_str(
            r#"{"schema":"rustems.ports.v1","ports":[{"name":"P1","z0_ohm":0.0,"positive":{"mode":"coordinate","layer":"M1","edge_nm":[0,0,10,0]}}]}"#,
        )
        .unwrap();
        assert!(bad_z0.to_coordinate_ports().is_err());

        let mut nan_im: PortMap = serde_json::from_str(
            r#"{"schema":"rustems.ports.v1","ports":[{"name":"P1","positive":{"mode":"coordinate","layer":"M1","edge_nm":[0,0,10,0]}}]}"#,
        )
        .unwrap();
        nan_im.ports[0].z0_complex_ohm = Some([50.0, f64::NAN]);
        assert!(nan_im.to_coordinate_ports().is_err());

        let self_pair: PortMap = serde_json::from_str(
            r#"{"schema":"rustems.ports.v1","ports":[{"name":"P1","pair_port":"P1","positive":{"mode":"coordinate","layer":"M1","edge_nm":[0,0,10,0]}}]}"#,
        )
        .unwrap();
        assert!(self_pair.to_coordinate_ports().is_err());

        let missing_pair: PortMap = serde_json::from_str(
            r#"{"schema":"rustems.ports.v1","ports":[{"name":"P1","pair_port":"P_missing","positive":{"mode":"coordinate","layer":"M1","edge_nm":[0,0,10,0]}}]}"#,
        )
        .unwrap();
        assert!(missing_pair.to_coordinate_ports().is_err());
    }
}
