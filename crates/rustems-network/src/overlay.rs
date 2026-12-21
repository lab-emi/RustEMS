// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! `rustlayout.overlay.v1` current-density and EM hotspot overlay exporter compatible
//! with `RustLayout`.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{NetworkError, Result};

/// Exact schema string validated by `RustLayout`'s `LayoutOverlay::from_json`.
pub const RUSTLAYOUT_OVERLAY_SCHEMA: &str = "rustlayout.overlay.v1";

/// One rectangular heatmap sample in integer DBU coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OverlayTile {
    pub bbox_dbu: [i64; 4],
    pub value: f64,
}

/// Scalar heatmap field for `RustLayout`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayHeatmap {
    pub unit: String,
    pub min_value: f64,
    pub max_value: f64,
    pub tiles: Vec<OverlayTile>,
}

/// Point/region hotspot marker for `RustLayout`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayMarker {
    pub bbox_dbu: [i64; 4],
    pub severity: String,
    pub category: String,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// One frequency/layer snapshot inside a multi-frequency [`EmLayoutOverlay`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayFrame {
    pub freq_ghz: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heatmap: Option<OverlayHeatmap>,
    #[serde(default)]
    pub markers: Vec<OverlayMarker>,
}

/// Complete `rustlayout.overlay.v1` document emitted by `RustEMS`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmLayoutOverlay {
    pub schema: String,
    pub kind: String,
    pub title: String,
    pub dbu_per_micron: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heatmap: Option<OverlayHeatmap>,
    pub markers: Vec<OverlayMarker>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<OverlayFrame>,
}

impl EmLayoutOverlay {
    /// Builds a current-density (`A/m`) heatmap overlay on a `1000 DBU/um` (`1 nm`) grid.
    #[must_use]
    pub fn from_current_tiles(
        title: impl Into<String>,
        unit: impl Into<String>,
        tiles: Vec<OverlayTile>,
        markers: Vec<OverlayMarker>,
    ) -> Self {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for t in &tiles {
            if t.value.is_finite() {
                min_v = min_v.min(t.value);
                max_v = max_v.max(t.value);
            }
        }
        let heatmap = if tiles.is_empty() || !min_v.is_finite() {
            None
        } else {
            Some(OverlayHeatmap {
                unit: unit.into(),
                min_value: min_v,
                max_value: max_v.max(min_v),
                tiles,
            })
        };
        Self {
            schema: RUSTLAYOUT_OVERLAY_SCHEMA.into(),
            kind: "generic".into(),
            title: title.into(),
            dbu_per_micron: 1000.0,
            heatmap,
            markers,
            frames: Vec::new(),
        }
    }

    /// Writes the overlay JSON deterministically to `path`.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        let path_ref = path.as_ref();
        fs::write(path_ref, text).map_err(|source| NetworkError::Io {
            path: path_ref.display().to_string(),
            source,
        })
    }
}
