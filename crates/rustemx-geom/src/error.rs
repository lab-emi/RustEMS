// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Error types for `rustemx-geom`.

use thiserror::Error;

/// Errors raised when constructing, validating, cropping, or meshing geometry.
#[derive(Debug, Error)]
pub enum GeomError {
    /// Invalid geometry primitive (degenerate polygon, zero-area shape, non-finite value).
    #[error("invalid geometry ({code}): {message}")]
    Invalid { code: &'static str, message: String },

    /// Resource budget exceeded.
    #[error("resource limit exceeded ({code}): {resource} = {observed} exceeds limit {limit}")]
    ResourceLimit {
        code: &'static str,
        resource: &'static str,
        observed: usize,
        limit: usize,
    },

    /// Port failed to attach to any valid conductor geometry.
    #[error("port attachment failed ({code}): {message}")]
    PortAttachment { code: &'static str, message: String },

    /// Underlying stackup validation error.
    #[error(transparent)]
    Stack(#[from] rustemx_stack::StackError),

    /// JSON serialization/deserialization failure.
    #[error("invalid scene JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// File I/O failure.
    #[error("geometry I/O error on '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

/// Result alias for `rustemx-geom`.
pub type Result<T> = std::result::Result<T, GeomError>;
