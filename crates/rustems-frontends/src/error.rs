// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Coded error types for `rustems-frontends` (GDSII/OASIS and KiCad `.kicad_pcb`).

use thiserror::Error;

/// Coded frontend parsing and validation errors. Every error carries a stable machine-readable
/// diagnostic code (`EMS_*`).
#[derive(Debug, Error)]
pub enum FrontendError {
    /// Coded frontend diagnostic (no silent drops).
    #[error("{code}: {message}")]
    Coded { code: &'static str, message: String },

    /// File I/O failure.
    #[error("EMS_IO_ERROR: failed to access '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// JSON error while reading a port map or edit spec.
    #[error("EMS_JSON_ERROR: {0}")]
    Json(#[from] serde_json::Error),

    /// Geometry validation or resource cap error.
    #[error(transparent)]
    Geom(#[from] rustems_geom::GeomError),

    /// Stackup error.
    #[error(transparent)]
    Stack(#[from] rustems_stack::StackError),
}

impl FrontendError {
    /// Stable diagnostic code (`EMS_*`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Coded { code, .. } => code,
            Self::Io { .. } => "EMS_IO_ERROR",
            Self::Json(_) => "EMS_JSON_ERROR",
            Self::Geom(g) => match g {
                rustems_geom::GeomError::Invalid { code, .. }
                | rustems_geom::GeomError::ResourceLimit { code, .. }
                | rustems_geom::GeomError::PortAttachment { code, .. } => code,
                rustems_geom::GeomError::Stack(_) => "EMS_STACK_ERROR",
                rustems_geom::GeomError::Json(_) => "EMS_JSON_ERROR",
                rustems_geom::GeomError::Io { .. } => "EMS_IO_ERROR",
            },
            Self::Stack(_) => "EMS_STACK_ERROR",
        }
    }
}

/// Convenience result alias for `rustems-frontends`.
pub type Result<T> = std::result::Result<T, FrontendError>;
