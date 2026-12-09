// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Stratified dielectric and conductor stackup intermediate representation.

use std::fs;
use std::path::Path;

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::conductor::{RoughnessModel, SheetExcitation, surface_impedance};
use crate::constants::NM_TO_M;
use crate::dispersion::DielectricModel;
use crate::error::{Result, StackError};

/// Schema identifier for serialized `RustEMS` stackup JSON files.
pub const STACKUP_SCHEMA: &str = "rustems.stackup.v1";

/// Physical application domain of the stackup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackupDomain {
    /// Silicon / compound-semiconductor RFIC / MMIC stackup.
    Ic,
    /// Printed circuit board (PCB) / organic laminate stackup.
    Pcb,
}

/// Vertical termination boundary condition above the top or below the bottom stratum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    /// Infinite open air / radiating half-space (Sommerfeld radiation condition).
    OpenHalfSpace,
    /// Ideal infinite PEC ground plane (e.g. backside wafer chuck / ground backing).
    PerfectElectricConductor,
}

/// GDSII `(layer, datatype)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GdsLayerPair {
    pub layer: i16,
    pub datatype: i16,
}

impl GdsLayerPair {
    #[must_use]
    pub const fn new(layer: i16, datatype: i16) -> Self {
        Self { layer, datatype }
    }
}

/// Role of a conductor layer in EM extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConductorRole {
    /// General signal/routing metal layer.
    Signal,
    /// Dedicated ground/reference plane layer.
    Plane,
    /// MIM capacitor plate.
    MimPlate,
    /// Polysilicon / diffusion / patterned ground shield layer.
    PolyOrDiff,
}

/// A planar dielectric stratum spanning `[z_bottom_nm, z_top_nm]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DielectricLayer {
    pub name: String,
    /// Bottom elevation in integer nanometers (exact).
    pub z_bottom_nm: i64,
    /// Top elevation in integer nanometers (`z_top_nm > z_bottom_nm`).
    pub z_top_nm: i64,
    /// Complex permittivity / dispersion model.
    pub model: DielectricModel,
}

impl DielectricLayer {
    /// Thickness of this stratum in nanometers.
    #[must_use]
    pub const fn thickness_nm(&self) -> i64 {
        self.z_top_nm - self.z_bottom_nm
    }

    /// Thickness of this stratum in meters.
    #[must_use]
    pub fn thickness_m(&self) -> f64 {
        (self.thickness_nm() as f64) * NM_TO_M
    }
}

/// A planar metallic/conductor layer in the stackup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConductorLayer {
    pub name: String,
    pub role: ConductorRole,
    /// Bottom elevation in integer nanometers.
    pub z_bottom_nm: i64,
    /// Conductor thickness in integer nanometers (`> 0`).
    pub thickness_nm: i64,
    /// Bulk conductivity $\sigma$ in S/m.
    pub sigma_s_per_m: f64,
    /// Surface roughness model.
    #[serde(default)]
    pub roughness: RoughnessModel,
    /// Associated GDSII drawing `(layer, datatype)` pairs (IC domain).
    #[serde(default)]
    pub gds_drawing: Vec<GdsLayerPair>,
    /// Associated GDSII pin/label `(layer, datatype)` pairs (IC domain).
    #[serde(default)]
    pub gds_label: Vec<GdsLayerPair>,
    /// Associated KiCad canonical copper layer name (e.g. `"F.Cu"`, `"In1.Cu"`, `"B.Cu"`).
    #[serde(default)]
    pub kicad_name: Option<String>,
}

impl ConductorLayer {
    /// Top elevation in integer nanometers.
    #[must_use]
    pub const fn z_top_nm(&self) -> i64 {
        self.z_bottom_nm + self.thickness_nm
    }

    /// Center elevation in meters.
    #[must_use]
    pub fn z_mid_m(&self) -> f64 {
        (self.z_bottom_nm as f64 + 0.5 * self.thickness_nm as f64) * NM_TO_M
    }

    /// Thickness in meters.
    #[must_use]
    pub fn thickness_m(&self) -> f64 {
        (self.thickness_nm as f64) * NM_TO_M
    }

    /// DC sheet resistance $R_\square = 1 / (\sigma t)$ in Ohm/sq.
    #[must_use]
    pub fn sheet_ohm_per_sq(&self) -> f64 {
        1.0 / (self.sigma_s_per_m * self.thickness_m())
    }

    /// Evaluates complex internal surface impedance $Z_s(f)$ in Ohm/sq.
    #[must_use]
    pub fn surface_impedance(&self, freq_hz: f64, excitation: SheetExcitation) -> Complex64 {
        surface_impedance(
            freq_hz,
            self.sigma_s_per_m,
            self.thickness_m(),
            self.roughness,
            excitation,
        )
    }
}

/// Vertical via layer connecting two conductor layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViaLayer {
    pub name: String,
    /// Name of lower conductor layer.
    pub lower_layer: String,
    /// Name of upper conductor layer.
    pub upper_layer: String,
    /// Bottom elevation in integer nanometers.
    pub z_bottom_nm: i64,
    /// Via height in integer nanometers.
    pub thickness_nm: i64,
    /// Bulk conductivity $\sigma$ in S/m of via fill/plating.
    pub sigma_s_per_m: f64,
    /// Nominal per-cut DC resistance (Ohm) for IC contact arrays (optional override).
    #[serde(default)]
    pub resistance_ohm_per_cut: Option<f64>,
    /// Associated GDSII cut `(layer, datatype)` pairs.
    #[serde(default)]
    pub gds_cut: Vec<GdsLayerPair>,
}

/// Complete stratified planar EM stackup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stackup {
    pub schema: String,
    pub name: String,
    pub domain: StackupDomain,
    pub bottom_boundary: BoundaryKind,
    pub top_boundary: BoundaryKind,
    /// Dielectric strata ordered from lowest $z$ to highest $z$.
    pub dielectrics: Vec<DielectricLayer>,
    /// Conductor layers.
    pub conductors: Vec<ConductorLayer>,
    /// Via layers.
    #[serde(default)]
    pub vias: Vec<ViaLayer>,
}

impl Stackup {
    /// Loads and validates a stackup from a JSON file.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let text = fs::read_to_string(path_ref).map_err(|source| StackError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        let stack: Self = serde_json::from_str(&text)?;
        stack.validate()?;
        Ok(stack)
    }

    /// Validates all strata, conductivities, layer names, and ordering invariants.
    pub fn validate(&self) -> Result<()> {
        if self.schema != STACKUP_SCHEMA {
            return Err(StackError::Invalid {
                code: "EMS_STACK_SCHEMA",
                message: format!("expected schema '{STACKUP_SCHEMA}', got '{}'", self.schema),
            });
        }
        if self.dielectrics.is_empty() {
            return Err(StackError::Invalid {
                code: "EMS_STACK_EMPTY_DIELECTRICS",
                message: "stackup must define at least one dielectric layer".into(),
            });
        }
        if self.conductors.is_empty() {
            return Err(StackError::Invalid {
                code: "EMS_STACK_EMPTY_CONDUCTORS",
                message: "stackup must define at least one conductor layer".into(),
            });
        }
        for (i, d) in self.dielectrics.iter().enumerate() {
            if d.z_top_nm <= d.z_bottom_nm {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_THICKNESS",
                    message: format!(
                        "dielectric '{}' has non-positive thickness ({}..{} nm)",
                        d.name, d.z_bottom_nm, d.z_top_nm
                    ),
                });
            }
            d.model.validate(&d.name)?;
            if i > 0 {
                let prev = &self.dielectrics[i - 1];
                if d.z_bottom_nm != prev.z_top_nm {
                    return Err(StackError::Invalid {
                        code: "EMS_STACK_DISCONTINUITY",
                        message: format!(
                            "dielectric gap/overlap between '{}' (top={} nm) and '{}' (bottom={} nm)",
                            prev.name, prev.z_top_nm, d.name, d.z_bottom_nm
                        ),
                    });
                }
            }
        }
        for c in &self.conductors {
            if c.thickness_nm <= 0 {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_COND_THICKNESS",
                    message: format!("conductor '{}' has non-positive thickness", c.name),
                });
            }
            if !c.sigma_s_per_m.is_finite() || c.sigma_s_per_m <= 0.0 {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_COND_SIGMA",
                    message: format!(
                        "conductor '{}' has invalid conductivity {}",
                        c.name, c.sigma_s_per_m
                    ),
                });
            }
            c.roughness.validate(&c.name)?;
        }
        for v in &self.vias {
            if v.thickness_nm <= 0 {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_VIA_THICKNESS",
                    message: format!("via '{}' has non-positive thickness", v.name),
                });
            }
            if !v.sigma_s_per_m.is_finite() || v.sigma_s_per_m <= 0.0 {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_VIA_SIGMA",
                    message: format!(
                        "via '{}' has invalid conductivity {}",
                        v.name, v.sigma_s_per_m
                    ),
                });
            }
            if self.conductor_by_name(&v.lower_layer).is_none()
                || self.conductor_by_name(&v.upper_layer).is_none()
            {
                return Err(StackError::Invalid {
                    code: "EMS_STACK_VIA_ENDPOINT",
                    message: format!(
                        "via '{}' references unknown conductor layer ('{}' -> '{}')",
                        v.name, v.lower_layer, v.upper_layer
                    ),
                });
            }
        }
        Ok(())
    }

    /// Finds a conductor layer index by canonical name or KiCad layer name (case-insensitive).
    #[must_use]
    pub fn conductor_index(&self, name: &str) -> Option<usize> {
        self.conductors.iter().position(|c| {
            c.name.eq_ignore_ascii_case(name)
                || c.kicad_name
                    .as_deref()
                    .is_some_and(|k| k.eq_ignore_ascii_case(name))
        })
    }

    /// Finds a conductor layer by canonical name or KiCad layer name.
    #[must_use]
    pub fn conductor_by_name(&self, name: &str) -> Option<&ConductorLayer> {
        self.conductor_index(name).map(|i| &self.conductors[i])
    }

    /// Finds a conductor layer index matching a GDSII `(layer, datatype)` drawing pair.
    #[must_use]
    pub fn conductor_by_gds(&self, layer: i16, datatype: i16) -> Option<usize> {
        let pair = GdsLayerPair::new(layer, datatype);
        self.conductors
            .iter()
            .position(|c| c.gds_drawing.contains(&pair))
    }

    /// Finds a conductor layer index matching a GDSII label/pin `(layer, datatype)` pair.
    #[must_use]
    pub fn conductor_by_gds_label(&self, layer: i16, datatype: i16) -> Option<usize> {
        let pair = GdsLayerPair::new(layer, datatype);
        self.conductors
            .iter()
            .position(|c| c.gds_label.contains(&pair) || c.gds_drawing.contains(&pair))
    }

    /// Finds a via layer index matching a GDSII cut `(layer, datatype)` pair.
    #[must_use]
    pub fn via_by_gds(&self, layer: i16, datatype: i16) -> Option<usize> {
        let pair = GdsLayerPair::new(layer, datatype);
        self.vias.iter().position(|v| v.gds_cut.contains(&pair))
    }

    /// Returns the dielectric stratum containing elevation `z_nm` (clamped to outermost strata).
    #[must_use]
    pub fn dielectric_at_nm(&self, z_nm: i64) -> &DielectricLayer {
        for d in &self.dielectrics {
            if z_nm >= d.z_bottom_nm && z_nm <= d.z_top_nm {
                return d;
            }
        }
        if z_nm < self.dielectrics[0].z_bottom_nm {
            &self.dielectrics[0]
        } else {
            self.dielectrics
                .last()
                .expect("validated stackup has non-empty dielectrics")
        }
    }

    /// Evaluates complex relative permittivity $\tilde{\varepsilon}_r(z, f)$ at elevation `z_nm`.
    #[must_use]
    pub fn complex_eps_r_at(&self, z_nm: i64, freq_hz: f64) -> Complex64 {
        self.dielectric_at_nm(z_nm).model.complex_eps_r(freq_hz)
    }

    /// Effective harmonic-mean complex permittivity across `[z_lo_nm, z_hi_nm]` for vertical
    /// parallel-plate electric flux (exact series-capacitor average across stratified layers).
    #[must_use]
    pub fn series_effective_eps_r(&self, z_lo_nm: i64, z_hi_nm: i64, freq_hz: f64) -> Complex64 {
        let lo = z_lo_nm.min(z_hi_nm);
        let hi = z_lo_nm.max(z_hi_nm);
        if hi == lo {
            return self.complex_eps_r_at(lo, freq_hz);
        }
        let total = (hi - lo) as f64;
        let mut inv_acc = Complex64::new(0.0, 0.0);
        let mut covered = 0.0_f64;
        for d in &self.dielectrics {
            let seg_lo = lo.max(d.z_bottom_nm);
            let seg_hi = hi.min(d.z_top_nm);
            if seg_hi > seg_lo {
                let w = (seg_hi - seg_lo) as f64;
                let eps = d.model.complex_eps_r(freq_hz);
                inv_acc += Complex64::new(w, 0.0) / eps;
                covered += w;
            }
        }
        if covered < total {
            let rem = total - covered;
            inv_acc += Complex64::new(rem, 0.0); // air outside stack
        }
        Complex64::new(total, 0.0) / inv_acc
    }

    /// Returns the lowest elevation of the dielectric stack in nanometers.
    #[must_use]
    pub fn z_min_nm(&self) -> i64 {
        self.dielectrics.first().map_or(0, |d| d.z_bottom_nm)
    }

    /// Returns the highest elevation of the dielectric stack in nanometers.
    #[must_use]
    pub fn z_max_nm(&self) -> i64 {
        self.dielectrics.last().map_or(0, |d| d.z_top_nm)
    }
}
