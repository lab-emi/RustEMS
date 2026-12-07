// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Error types for `rustemx-network`.

use thiserror::Error;

/// Errors raised during Touchstone I/O, matrix conversion, cascading, invariant checks, or fitting.
#[derive(Debug, Error)]
pub enum NetworkError {
    /// Coded network / physical error.
    #[error("{code}: {message}")]
    Coded { code: &'static str, message: String },

    /// I/O error.
    #[error("EMX_NET_IO: failed to access '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// JSON error.
    #[error("EMX_NET_JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Result alias for `rustemx-network`.
pub type Result<T> = std::result::Result<T, NetworkError>;
