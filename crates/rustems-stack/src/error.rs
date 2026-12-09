// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Error types for `rustems-stack`.

use thiserror::Error;

/// Errors raised when constructing, loading, or validating a stratified stackup.
#[derive(Debug, Error)]
pub enum StackError {
    /// Failed to read a stackup file from disk.
    #[error("failed to read stackup file '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// Failed to parse a JSON stackup description.
    #[error("invalid stackup JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// Unknown built-in preset name.
    #[error(
        "unknown stackup preset '{0}' (expected one of: ihp-sg13g2, sky130A, gf180mcuD, ro4350b-2l, ro4350b-4l, fr4-4l)"
    )]
    UnknownPreset(String),

    /// Physical or geometric validity check failed.
    #[error("invalid stackup ({code}): {message}")]
    Invalid { code: &'static str, message: String },
}

/// Convenience result alias for `rustems-stack`.
pub type Result<T> = std::result::Result<T, StackError>;
