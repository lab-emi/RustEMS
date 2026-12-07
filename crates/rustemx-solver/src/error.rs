// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Error types for `rustemx-solver`.

use thiserror::Error;

/// Errors raised during EM solve, DCIM construction, pFFT/H-Matrix iteration, or adjoint evaluation.
#[derive(Debug, Error)]
pub enum SolverError {
    /// Coded solver error.
    #[error("{code}: {message}")]
    Coded { code: &'static str, message: String },

    /// Geometry or meshing error.
    #[error(transparent)]
    Geom(#[from] rustemx_geom::GeomError),

    /// Network/invariant error.
    #[error(transparent)]
    Network(#[from] rustemx_network::NetworkError),

    /// Stackup error.
    #[error(transparent)]
    Stack(#[from] rustemx_stack::StackError),

    /// Compute / GPU backend error.
    #[error("EMX_COMPUTE_ERROR: {0}")]
    Compute(#[from] rusteda_compute::ComputeError),
}

impl SolverError {
    /// Stable diagnostic code (`EMX_*`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::Coded { code, .. } => code,
            Self::Geom(g) => match g {
                rustemx_geom::GeomError::Invalid { code, .. }
                | rustemx_geom::GeomError::ResourceLimit { code, .. }
                | rustemx_geom::GeomError::PortAttachment { code, .. } => code,
                _ => "EMX_GEOM_ERROR",
            },
            Self::Network(_) => "EMX_NET_ERROR",
            Self::Stack(_) => "EMX_STACK_ERROR",
            Self::Compute(_) => "EMX_COMPUTE_ERROR",
        }
    }
}

/// Convenience result alias for `rustemx-solver`.
pub type Result<T> = std::result::Result<T, SolverError>;
