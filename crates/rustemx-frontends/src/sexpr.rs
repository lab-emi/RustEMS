// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Span-preserving pure-Rust S-expression parser for KiCad `.kicad_pcb` files.
//!
//! Records exact byte spans `(start, end)` on every atom and list so the KiCad
//! back-annotator can perform surgical format-preserving edits.

use crate::error::{FrontendError, Result};

/// Maximum nesting depth to guard against hostile stack-overflow inputs.
const MAX_SEXPR_DEPTH: usize = 128;

/// Byte span in the original UTF-8 input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// A parsed S-expression node with exact source byte span.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SExpr {
    Atom {
        value: String,
        quoted: bool,
        span: Span,
    },
    List {
        items: Vec<SExpr>,
        span: Span,
    },
}

impl SExpr {
    /// Returns the source byte span of this node.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Atom { span, .. } | Self::List { span, .. } => *span,
        }
    }

    /// Returns the atom text if this node is an atom.
    #[must_use]
    pub fn as_atom(&self) -> Option<&str> {
        match self {
            Self::Atom { value, .. } => Some(value.as_str()),
            Self::List { .. } => None,
        }
    }

    /// Parses this atom as an `f64`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        self.as_atom()?
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
    }

    /// Parses this atom as an `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_atom()?.parse::<i64>().ok()
    }

    /// Returns list items if this node is a list.
    #[must_use]
    pub fn as_list(&self) -> Option<&[SExpr]> {
        match self {
            Self::List { items, .. } => Some(items.as_slice()),
            Self::Atom { .. } => None,
        }
    }

    /// If this node is a non-empty list whose head is an atom, returns `(head, tail)`.
    #[must_use]
    pub fn head_and_tail(&self) -> Option<(&str, &[SExpr])> {
        let items = self.as_list()?;
        let head = items.first()?.as_atom()?;
        Some((head, &items[1..]))
    }

    /// Finds the first direct child list with head `tag`.
    #[must_use]
    pub fn find_child(&self, tag: &str) -> Option<&SExpr> {
        self.as_list()?
            .iter()
            .find(|child| child.head_and_tail().is_some_and(|(h, _)| h == tag))
    }

    /// Iterates over all direct child lists with head `tag`.
    pub fn children_with_tag<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a SExpr> {
        let slice = self.as_list().unwrap_or(&[]);
        slice
            .iter()
            .filter(move |child| child.head_and_tail().is_some_and(|(h, _)| h == tag))
    }
}

/// Parses a single top-level S-expression document with strict trailing-garbage and balance checks.
pub fn parse_sexpr(input: &str) -> Result<SExpr> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    skip_ws(bytes, &mut pos);
    if pos >= bytes.len() {
        return Err(FrontendError::Coded {
            code: "EMX_KICAD_PARSE_ERROR",
            message: "empty KiCad S-expression input".into(),
        });
    }
    let root = parse_node(input, bytes, &mut pos, 0)?;
    skip_ws(bytes, &mut pos);
    if pos < bytes.len() {
        return Err(FrontendError::Coded {
            code: "EMX_KICAD_PARSE_ERROR",
            message: format!("unexpected trailing content at byte offset {pos}"),
        });
    }
    Ok(root)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_node(input: &str, bytes: &[u8], pos: &mut usize, depth: usize) -> Result<SExpr> {
    if depth > MAX_SEXPR_DEPTH {
        return Err(FrontendError::Coded {
            code: "EMX_KICAD_DEPTH_LIMIT",
            message: format!("S-expression nesting exceeded limit {MAX_SEXPR_DEPTH}"),
        });
    }
    skip_ws(bytes, pos);
    if *pos >= bytes.len() {
        return Err(FrontendError::Coded {
            code: "EMX_KICAD_PARSE_ERROR",
            message: "unexpected end of input while parsing S-expression".into(),
        });
    }
    match bytes[*pos] {
        b'(' => {
            let start = *pos;
            *pos += 1;
            let mut items = Vec::new();
            loop {
                skip_ws(bytes, pos);
                if *pos >= bytes.len() {
                    return Err(FrontendError::Coded {
                        code: "EMX_KICAD_PARSE_ERROR",
                        message: format!("unclosed '(' starting at byte offset {start}"),
                    });
                }
                if bytes[*pos] == b')' {
                    *pos += 1;
                    return Ok(SExpr::List {
                        items,
                        span: Span { start, end: *pos },
                    });
                }
                items.push(parse_node(input, bytes, pos, depth + 1)?);
            }
        }
        b')' => Err(FrontendError::Coded {
            code: "EMX_KICAD_PARSE_ERROR",
            message: format!("unexpected ')' at byte offset {}", *pos),
        }),
        b'"' => {
            let start = *pos;
            *pos += 1;
            let mut value = String::new();
            let mut closed = false;
            while *pos < bytes.len() {
                let b = bytes[*pos];
                if b == b'\\' {
                    *pos += 1;
                    if *pos >= bytes.len() {
                        break;
                    }
                    let esc = bytes[*pos];
                    match esc {
                        b'n' => value.push('\n'),
                        b'r' => value.push('\r'),
                        b't' => value.push('\t'),
                        b'"' => value.push('"'),
                        b'\\' => value.push('\\'),
                        other => value.push(other as char),
                    }
                    *pos += 1;
                } else if b == b'"' {
                    *pos += 1;
                    closed = true;
                    break;
                } else {
                    // Advance by full UTF-8 char
                    let ch = input[*pos..].chars().next().expect("valid utf8 boundary");
                    value.push(ch);
                    *pos += ch.len_utf8();
                }
            }
            if !closed {
                return Err(FrontendError::Coded {
                    code: "EMX_KICAD_PARSE_ERROR",
                    message: format!("unterminated string literal starting at byte offset {start}"),
                });
            }
            Ok(SExpr::Atom {
                value,
                quoted: true,
                span: Span { start, end: *pos },
            })
        }
        _ => {
            let start = *pos;
            while *pos < bytes.len()
                && !bytes[*pos].is_ascii_whitespace()
                && bytes[*pos] != b'('
                && bytes[*pos] != b')'
                && bytes[*pos] != b'"'
            {
                *pos += 1;
            }
            let value = input[start..*pos].to_owned();
            Ok(SExpr::Atom {
                value,
                quoted: false,
                span: Span { start, end: *pos },
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_kicad_sexpr_with_exact_spans() {
        let src = r#"(kicad_pcb (version 20240108) (segment (start 1.25 -0.5) (width 0.52) (layer "F.Cu")))"#;
        let root = parse_sexpr(src).expect("valid sexpr");
        assert_eq!(root.head_and_tail().expect("list").0, "kicad_pcb");
        let seg = root.find_child("segment").expect("segment");
        let w_node = seg.find_child("width").expect("width");
        let w_val = &w_node.as_list().expect("list")[1];
        assert_eq!(&src[w_val.span().start..w_val.span().end], "0.52");
    }

    #[test]
    fn rejects_malformed_sexprs() {
        assert!(parse_sexpr("").is_err());
        assert!(parse_sexpr("(kicad_pcb (version 1)").is_err());
        assert!(parse_sexpr("(kicad_pcb) extra").is_err());
        assert!(parse_sexpr("(kicad_pcb \"unterminated)").is_err());
    }
}
