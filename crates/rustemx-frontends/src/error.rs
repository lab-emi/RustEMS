// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Coded error types for `rustemx-frontends` (GDSII/OASIS and KiCad `.kicad_pcb`).

use thiserror::Error;

/// Coded frontend parsing and validation errors. Every error carries a stable machine-readable
/// diagnostic code (`EMX_*`).
#[derive(Debug, Error)]
pub enum FrontendError {
    /// Coded frontend diagnostic (no silent drops).
    #[error("{code}: {message}")]
    Coded { code: &'static str, message: String },

    /// File I/O failure.
    #[error("EMX_IO_ERROR: failed to access '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// JSON error while reading a port map or edit spec.
    #[error("EMX_JSON_ERROR: {0}")]
    Json(#[from] serde_json::Error),

    /// Geometry validation or resource cap error.
    #[error(transparent)]
    Geom(#[from] rustemx_geom::GeomError),

    /// Stackup error.
    #[error(transparent)]
    Stack(#[from] rustemx_stack::StackError),
}

impl FrontendError {
    /// Stable diagnostic code (`EMX_*`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Coded { code, .. } => code,
            Self::Io { .. } => "EMX_IO_ERROR",
            Self::Json(_) => "EMX_JSON_ERROR",
            Self::Geom(g) => match g {
                rustemx_geom::GeomError::Invalid { code, .. }
                | rustemx_geom::GeomError::ResourceLimit { code, .. }
                | rustemx_geom::GeomError::PortAttachment { code, .. } => code,
                rustemx_geom::GeomError::Stack(_) => "EMX_STACK_ERROR",
                rustemx_geom::GeomError::Json(_) => "EMX_JSON_ERROR",
                rustemx_geom::GeomError::Io { .. } => "EMX_IO_ERROR",
            },
            Self::Stack(_) => "EMX_STACK_ERROR",
        }
    }
}

/// Convenience result alias for `rustemx-frontends`.
pub type Result<T> = std::result::Result<T, FrontendError>;
