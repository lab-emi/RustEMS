// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Touchstone v1.1 and v2.0 (`.sNp`) reader and deterministic writer.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use num_complex::Complex64;

use crate::error::{NetworkError, Result};
use crate::matrix::{CMat, NetworkData, y_to_s, z_to_s};

/// Touchstone complex number format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TouchstoneFormat {
    /// Real / Imaginary pairs.
    #[default]
    Ri,
    /// Magnitude / Angle (degrees).
    Ma,
    /// Decibels (`20 log10 |x|`) / Angle (degrees).
    Db,
}

/// Reads a Touchstone v1.1 or v2.0 `.sNp` file from disk.
pub fn read_touchstone_file(path: impl AsRef<Path>) -> Result<NetworkData> {
    let path_ref = path.as_ref();
    let text = fs::read_to_string(path_ref).map_err(|source| NetworkError::Io {
        path: path_ref.display().to_string(),
        source,
    })?;
    let inferred_ports = infer_ports_from_ext(path_ref);
    parse_touchstone_str(&text, inferred_ports)
}

/// Parses a Touchstone v1.1 or v2.0 string into [`NetworkData`].
pub fn parse_touchstone_str(text: &str, inferred_ports: Option<usize>) -> Result<NetworkData> {
    let mut freq_scale = 1.0e9_f64; // Touchstone default is GHz
    let mut param_kind = 'S';
    let mut fmt = TouchstoneFormat::Ma; // Touchstone default is MA
    let mut z0_default = 50.0_f64;
    let mut num_ports = inferred_ports;
    let mut z0_vec: Option<Vec<f64>> = None;
    let mut in_data = true;
    let mut is_v2 = false;
    let mut tokens: Vec<f64> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.split('!').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(opt_line) = line.strip_prefix('#') {
            let parts: Vec<&str> = opt_line.split_whitespace().collect();
            let mut i = 0usize;
            while i < parts.len() {
                match parts[i].to_ascii_uppercase().as_str() {
                    "HZ" => freq_scale = 1.0,
                    "KHZ" => freq_scale = 1.0e3,
                    "MHZ" => freq_scale = 1.0e6,
                    "GHZ" => freq_scale = 1.0e9,
                    "S" => param_kind = 'S',
                    "Y" => param_kind = 'Y',
                    "Z" => param_kind = 'Z',
                    "RI" => fmt = TouchstoneFormat::Ri,
                    "MA" => fmt = TouchstoneFormat::Ma,
                    "DB" => fmt = TouchstoneFormat::Db,
                    "R" => {
                        if let Some(val) = parts.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                            z0_default = val;
                            i += 1;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            continue;
        }
        if line.starts_with('[') {
            let upper = line.to_ascii_uppercase();
            if upper.starts_with("[VERSION]") {
                is_v2 = true;
                in_data = false;
            } else if upper.starts_with("[NUMBER OF PORTS]") {
                if let Some(n) = line
                    .split(']')
                    .nth(1)
                    .and_then(|s| s.trim().parse::<usize>().ok())
                {
                    num_ports = Some(n);
                }
            } else if upper.starts_with("[REFERENCE]") {
                let vals: Vec<f64> = line
                    .split(']')
                    .nth(1)
                    .unwrap_or("")
                    .split_whitespace()
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
                if !vals.is_empty() {
                    z0_vec = Some(vals);
                }
            } else if upper.starts_with("[NETWORK DATA]") {
                in_data = true;
            } else if upper.starts_with("[END]") {
                break;
            }
            continue;
        }
        if !in_data && is_v2 {
            continue;
        }
        for tok in line.split_whitespace() {
            let v = tok.parse::<f64>().map_err(|_| NetworkError::Coded {
                code: "EMS_TOUCHSTONE_PARSE",
                message: format!("invalid numeric token '{tok}' in Touchstone data"),
            })?;
            tokens.push(v);
        }
    }

    let n = num_ports.ok_or_else(|| NetworkError::Coded {
        code: "EMS_TOUCHSTONE_PORTS",
        message: "unable to determine port count from filename or [Number of Ports] header".into(),
    })?;
    if n == 0 {
        return Err(NetworkError::Coded {
            code: "EMS_TOUCHSTONE_PORTS",
            message: "Touchstone network must have >= 1 port".into(),
        });
    }
    let vals_per_freq = 1 + 2 * n * n;
    if tokens.is_empty() || !tokens.len().is_multiple_of(vals_per_freq) {
        return Err(NetworkError::Coded {
            code: "EMS_TOUCHSTONE_TRUNCATED",
            message: format!(
                "expected multiple of {vals_per_freq} numbers for {n}-port Touchstone, got {}",
                tokens.len()
            ),
        });
    }

    let z0 = z0_vec.unwrap_or_else(|| vec![z0_default; n]);
    let n_freqs = tokens.len() / vals_per_freq;
    let mut frequencies_hz = Vec::with_capacity(n_freqs);
    let mut s_matrices = Vec::with_capacity(n_freqs);

    for f_idx in 0..n_freqs {
        let base = f_idx * vals_per_freq;
        let freq_hz = tokens[base] * freq_scale;
        frequencies_hz.push(freq_hz);
        let mut mat = CMat::zeros(n);
        if n == 2 {
            // Touchstone 2-port order: S11 S21 S12 S22
            let pairs = [(0, 0), (1, 0), (0, 1), (1, 1)];
            for (k, &(r, c)) in pairs.iter().enumerate() {
                let a = tokens[base + 1 + 2 * k];
                let b = tokens[base + 2 + 2 * k];
                mat.set(r, c, decode_pair(a, b, fmt));
            }
        } else {
            for r in 0..n {
                for c in 0..n {
                    let k = r * n + c;
                    let a = tokens[base + 1 + 2 * k];
                    let b = tokens[base + 2 + 2 * k];
                    mat.set(r, c, decode_pair(a, b, fmt));
                }
            }
        }
        let s_mat = match param_kind {
            'S' => mat,
            'Y' => y_to_s(&mat, &z0)?,
            'Z' => z_to_s(&mat, &z0)?,
            _ => mat,
        };
        s_matrices.push(s_mat);
    }

    Ok(NetworkData {
        num_ports: n,
        z0_ohm: z0,
        frequencies_hz,
        s_matrices,
    })
}

/// Formats a [`NetworkData`] as deterministic Touchstone v1.1 (or v2.0 when `v2 == true`).
#[must_use]
pub fn format_touchstone(net: &NetworkData, fmt: TouchstoneFormat, v2: bool) -> String {
    format_with_precision(net, fmt, v2, 12)
}

/// Preserve all binary64 RI digits when differencing nearby forward samples.
#[must_use]
pub fn format_touchstone_precise_ri(net: &NetworkData) -> String {
    format_with_precision(net, TouchstoneFormat::Ri, false, 16)
}

fn format_with_precision(
    net: &NetworkData,
    fmt: TouchstoneFormat,
    v2: bool,
    digits: usize,
) -> String {
    let mut out = String::new();
    let fmt_str = match fmt {
        TouchstoneFormat::Ri => "RI",
        TouchstoneFormat::Ma => "MA",
        TouchstoneFormat::Db => "DB",
    };
    let z0_hdr = net.z0_ohm.first().copied().unwrap_or(50.0);
    let _ = writeln!(out, "! Generated by RustEMS (deterministic Touchstone)");
    if v2 {
        let _ = writeln!(out, "[Version] 2.0");
        let _ = writeln!(out, "# GHZ S {fmt_str} R {z0_hdr:.6}");
        let _ = writeln!(out, "[Number of Ports] {}", net.num_ports);
        let _ = writeln!(out, "[Number of Frequencies] {}", net.frequencies_hz.len());
        let _ = write!(out, "[Reference]");
        for &z in &net.z0_ohm {
            let _ = write!(out, " {z:.6}");
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "[Network Data]");
    } else {
        let _ = writeln!(out, "# GHZ S {fmt_str} R {z0_hdr:.6}");
    }

    let n = net.num_ports;
    for (fi, &freq_hz) in net.frequencies_hz.iter().enumerate() {
        let f_ghz = freq_hz * 1.0e-9;
        let s = &net.s_matrices[fi];
        let _ = write!(out, "{f_ghz:.9}");
        if n == 2 {
            // Standard 2-port ordering: S11 S21 S12 S22
            for &(r, c) in &[(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (a, b) = encode_pair(s.get(r, c), fmt);
                let _ = write!(out, " {a:.digits$e} {b:.digits$e}");
            }
            let _ = writeln!(out);
        } else {
            for r in 0..n {
                if r > 0 {
                    let _ = write!(out, "             ");
                }
                for c in 0..n {
                    let (a, b) = encode_pair(s.get(r, c), fmt);
                    let _ = write!(out, " {a:.digits$e} {b:.digits$e}");
                }
                let _ = writeln!(out);
            }
        }
    }
    if v2 {
        let _ = writeln!(out, "[End]");
    }
    out
}

/// Writes [`NetworkData`] to a Touchstone `.sNp` file.
pub fn write_touchstone_file(
    path: impl AsRef<Path>,
    net: &NetworkData,
    fmt: TouchstoneFormat,
    v2: bool,
) -> Result<()> {
    let text = format_touchstone(net, fmt, v2);
    let path_ref = path.as_ref();
    fs::write(path_ref, text).map_err(|source| NetworkError::Io {
        path: path_ref.display().to_string(),
        source,
    })
}

fn infer_ports_from_ext(path: &Path) -> Option<usize> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if ext.starts_with('s') && ext.ends_with('p') && ext.len() >= 3 {
        ext[1..ext.len() - 1].parse::<usize>().ok()
    } else {
        None
    }
}

fn decode_pair(a: f64, b: f64, fmt: TouchstoneFormat) -> Complex64 {
    match fmt {
        TouchstoneFormat::Ri => Complex64::new(a, b),
        TouchstoneFormat::Ma => {
            let rad = b.to_radians();
            Complex64::new(a * rad.cos(), a * rad.sin())
        }
        TouchstoneFormat::Db => {
            let mag = 10.0_f64.powf(a / 20.0);
            let rad = b.to_radians();
            Complex64::new(mag * rad.cos(), mag * rad.sin())
        }
    }
}

fn encode_pair(c: Complex64, fmt: TouchstoneFormat) -> (f64, f64) {
    match fmt {
        TouchstoneFormat::Ri => (c.re, c.im),
        TouchstoneFormat::Ma => (c.norm(), c.arg().to_degrees()),
        TouchstoneFormat::Db => (20.0 * c.norm().max(1.0e-30).log10(), c.arg().to_degrees()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touchstone_v1_and_v2_roundtrip() {
        let mut s = CMat::zeros(2);
        s.set(0, 0, Complex64::new(-0.05, 0.02));
        s.set(0, 1, Complex64::new(0.85, -0.35));
        s.set(1, 0, Complex64::new(0.85, -0.35));
        s.set(1, 1, Complex64::new(-0.05, 0.02));
        let net = NetworkData::new(2, 50.0, vec![1.0e9, 10.0e9], vec![s.clone(), s]);

        for v2 in [false, true] {
            for fmt in [
                TouchstoneFormat::Ri,
                TouchstoneFormat::Ma,
                TouchstoneFormat::Db,
            ] {
                let txt = format_touchstone(&net, fmt, v2);
                let parsed = parse_touchstone_str(&txt, Some(2)).expect("parse");
                assert_eq!(parsed.num_ports, 2);
                assert_eq!(parsed.frequencies_hz.len(), 2);
                for fi in 0..2 {
                    for i in 0..2 {
                        for j in 0..2 {
                            assert!(
                                (parsed.s_matrices[fi].get(i, j) - net.s_matrices[fi].get(i, j))
                                    .norm()
                                    < 1.0e-9
                            );
                        }
                    }
                }
            }
        }
    }
}
