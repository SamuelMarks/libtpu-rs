//! `StableHLO` MLIR and XLA HLO lexer, recursive-descent parser, and Mosaic metadata extractor.
#![allow(unused_imports)]

use super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{ElementType, MemoryLayout, Shape};
use winnow::Parser;
use winnow::ascii::{digit1, multispace0};
use winnow::combinator::{alt, delimited, opt, preceded, repeat};
use winnow::error::ContextError;
use winnow::token::{any, take_till, take_while};

/// Lowered module components: `(name, root_opcode, parameter_shapes, output_shapes, instruction_bundles, output_slots)`.
pub type LoweredModuleTuple = (
    String,
    TpuOpCode,
    Vec<Shape>,
    Vec<Shape>,
    Vec<TpuInstructionBundle>,
    Vec<usize>,
);

/// 1-based line, column, and byte offset span of a lexed [`HloToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenSpan {
    /// 1-based starting source line number.
    pub line: usize,
    /// 1-based starting source column number.
    pub column: usize,
    /// 0-based byte offset in the input source string.
    pub offset: usize,
    /// 1-based ending source line number.
    pub end_line: usize,
    /// 1-based ending source column number.
    pub end_column: usize,
    /// Byte length of the lexed token in the input source string.
    pub length: usize,
}

impl TokenSpan {
    /// Constructs a new [`TokenSpan`] from start coordinates, end coordinates, byte offset, and byte length.
    ///
    /// # Arguments
    ///
    /// * `line` - 1-based starting line number.
    /// * `column` - 1-based starting column number.
    /// * `offset` - 0-based byte offset in the source string.
    /// * `end_line` - 1-based ending line number.
    /// * `end_column` - 1-based ending column number.
    /// * `length` - Byte length of the token.
    #[must_use]
    pub const fn new(
        line: usize,
        column: usize,
        offset: usize,
        end_line: usize,
        end_column: usize,
        length: usize,
    ) -> Self {
        Self {
            line,
            column,
            offset,
            end_line,
            end_column,
            length,
        }
    }
}

/// A lexed [`HloToken`] paired with its source [`TokenSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpannedToken {
    /// Lexed token payload.
    pub token: HloToken,
    /// Source location span.
    pub span: TokenSpan,
}

/// Token produced by [`HloLexer`] when lexing `StableHLO` MLIR, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic, or XLA HLO text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HloToken {
    /// Identifier, keyword, or dotted mnemonic (e.g., `module`, `func.func`, `stablehlo.add`, `true`, `false`, `nan`, `inf`).
    Ident(String),
    /// SSA value identifier starting with `%`, including optional multi-result `#idx` or `:count` suffix (e.g., `%arg0`, `%0#1`, `%res:2`).
    SsaValue(String),
    /// Module, function, or mesh symbol starting with `@` (e.g., `@main`, `@mesh`).
    Symbol(String),
    /// MLIR attribute alias or dialect attribute prefix starting with `#` (e.g., `#stablehlo`, `#sdy`, `#tpu`, `#loc0`).
    AttrAlias(String),
    /// MLIR type alias or dialect type prefix starting with `!` (e.g., `!stablehlo.token`, `!tpu.semaphore`, `!quant.uniform`).
    TypeAlias(String),
    /// MLIR basic block caret identifier starting with `^` (e.g., `^bb0`, `^entry`).
    CaretId(String),
    /// Unquoted numeric literal token, supporting integers, floats, scientific notation (`1.0e-5`), hex (`0xFF`, `0x1.8p+1`), and negative values.
    Number(String),
    /// Decoded string literal enclosed in double quotes (`"..."`), with escape sequences resolved.
    StringLiteral(String),
    /// Decoded zero-copy ref-counted binary slab from an MLIR hex literal (`"0x0000803F..."`).
    HexBlob(super::ast::AlignedTensorSlab),
    /// Single-character delimiter or punctuation character (`=`, `:`, `,`, `(`, `)`, `{`, `}`, `[`, `]`, `<`, `>`, `?`, `*`, `+`, `-`, `/`).
    Punct(char),
    /// Arrow token (`->`).
    Arrow,
    /// Ellipsis token (`...`).
    Ellipsis,
    /// Nested symbol scope separator (`::`).
    DoubleColon,
    /// Less-than-or-equal comparison operator (`<=`).
    Le,
    /// Greater-than-or-equal comparison operator (`>=`).
    Ge,
    /// Equality comparison operator (`==`).
    EqEq,
    /// Inequality comparison operator (`!=`).
    NotEq,
}

/// Lexer for `StableHLO` MLIR (`stablehlo`, `mhlo`, `chlo`, `sdy`, `tpu` Mosaic) and XLA HLO textual modules powered by `winnow`.
#[derive(Debug, Clone, Default)]
pub struct HloLexer;

/// Skips leading whitespace, `//` single-line comments, and `/* ... */` block comments in `input`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference.
///
/// # Errors
///
/// Infallible (`Ok(())`), conforming to `winnow` parser signature.
#[allow(clippy::unnecessary_wraps)]
pub fn skip_whitespace_and_comments(input: &mut &str) -> Result<(), ContextError> {
    loop {
        *input = input.trim_start();
        if let Some(after_line_comment) = input.strip_prefix("//") {
            if let Some(nl_pos) = after_line_comment.find('\n') {
                *input = after_line_comment.get(nl_pos + 1..).unwrap_or("");
            } else {
                *input = "";
                return Ok(());
            }
        } else if let Some(after_block_start) = input.strip_prefix("/*") {
            if let Some(end_pos) = after_block_start.find("*/") {
                *input = after_block_start.get(end_pos + 2..).unwrap_or("");
            } else {
                *input = "";
                return Ok(());
            }
        } else {
            return Ok(());
        }
    }
}

/// Parses a signed, unsigned, scientific, or hexadecimal numeric literal (stopping before `->`) from `input`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` does not begin with a valid numeric literal.
pub fn winnow_lex_number(input: &mut &str) -> Result<HloToken, ContextError> {
    if let Some(rest) = input.strip_prefix("-inf")
        && !rest
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
    {
        *input = rest;
        return Ok(HloToken::Number(String::from("-inf")));
    }
    if let Some(rest) = input.strip_prefix("+inf")
        && !rest
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
    {
        *input = rest;
        return Ok(HloToken::Number(String::from("inf")));
    }
    let bytes = input.as_bytes();
    let mut idx = 0_usize;
    let mut has_leading_plus = false;
    let b0 = bytes.first().copied().unwrap_or(0);
    if b0 == b'-' || b0 == b'+' {
        if !bytes.get(1).is_some_and(u8::is_ascii_digit) {
            return Err(ContextError::new());
        }
        has_leading_plus = b0 == b'+';
        idx = 1;
    } else if !b0.is_ascii_digit() {
        return Err(ContextError::new());
    }

    let is_hex = bytes.get(idx).copied() == Some(b'0')
        && matches!(bytes.get(idx + 1).copied(), Some(b'x' | b'X'));
    if is_hex {
        idx += 2;
    }
    while idx < bytes.len() {
        let b = bytes.get(idx).copied().unwrap_or(0);
        let is_num_char = b.is_ascii_digit()
            || b == b'.'
            || (is_hex && (b.is_ascii_hexdigit() || matches!(b, b'p' | b'P')))
            || (!is_hex && matches!(b, b'e' | b'E'))
            || ((b == b'+' || b == b'-')
                && matches!(
                    bytes.get(idx.saturating_sub(1)).copied(),
                    Some(b'e' | b'E' | b'p' | b'P')
                )
                && bytes.get(idx + 1).copied() != Some(b'>'));
        if is_num_char {
            idx += 1;
        } else {
            break;
        }
    }
    let slice = input.get(..idx).unwrap_or("");
    *input = input.get(idx..).unwrap_or("");
    let cleaned = if has_leading_plus {
        slice.strip_prefix('+').unwrap_or(slice)
    } else {
        slice
    };
    Ok(HloToken::Number(String::from(cleaned)))
}

/// Parses an identifier or hyphenated HLO opcode (stopping before `->`) from `input`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` does not begin with an ASCII letter or `_`.
pub fn winnow_lex_ident(input: &mut &str) -> Result<HloToken, ContextError> {
    let bytes = input.as_bytes();
    let first = bytes.first().copied().unwrap_or(0);
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(ContextError::new());
    }
    let mut len = 1_usize;
    while len < bytes.len() {
        let b = bytes.get(len).copied().unwrap_or(0);
        if b == b'-' && bytes.get(len + 1).copied() == Some(b'>') {
            break;
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-') {
            len += 1;
        } else {
            break;
        }
    }
    let ident_str = input.get(..len).unwrap_or("");
    *input = input.get(len..).unwrap_or("");
    Ok(HloToken::Ident(String::from(ident_str)))
}

/// Output byte threshold (`64 KiB`) above which `"0x..."` hex literals decode in parallel across `execute_scoped_parallel_items`.
pub const PARALLEL_HEX_DECODE_MIN_BYTES: usize = 65_536;

/// Converts a single ASCII byte into its 4-bit hex nibble (`0..=15`) or `0xFF` when non-hex.
///
/// # Arguments
///
/// * `b` - Input ASCII byte.
#[must_use]
pub const fn ascii_hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0xFF,
    }
}

/// Rounds `idx` down to the nearest UTF-8 character boundary in `s` (`<= s.len()`, MSRV `1.85`-compatible).
///
/// # Arguments
///
/// * `s` - UTF-8 string slice.
/// * `idx` - Candidate byte index.
#[must_use]
pub fn floor_utf8_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Decodes a contiguous even-length `hex_chunk` into `dst_chunk`, returning `false` on any non-hex byte.
///
/// # Arguments
///
/// * `hex_chunk` - Even-length ASCII hex byte slice (`2 * dst_chunk.len()`).
/// * `dst_chunk` - Destination output byte slice.
pub fn decode_hex_pair_chunk(hex_chunk: &[u8], dst_chunk: &mut [u8]) -> bool {
    for (pair, slot) in hex_chunk.chunks_exact(2).zip(dst_chunk.iter_mut()) {
        let b0 = pair.first().copied().unwrap_or(0);
        let b1 = pair.get(1).copied().unwrap_or(0);
        let hi = ascii_hex_nibble(b0);
        let lo = ascii_hex_nibble(b1);
        if ((hi | lo) & 0xF0) != 0 {
            return false;
        }
        *slot = (hi << 4) | lo;
    }
    true
}

/// Decodes an ASCII hex nibble slice (`hex_ascii`, without `"0x"` prefix) directly into a zero-copy [`crate::ast::AlignedTensorSlab`],
///
/// parallelizing `>= 64 KiB` blobs across `execute_scoped_parallel_items`.
///
/// # Arguments
///
/// * `hex_ascii` - Raw ASCII hex byte slice after `"0x"` / `"0X"`.
#[must_use]
pub fn decode_hex_nibble_slice_parallel(hex_ascii: &[u8]) -> Option<super::ast::AlignedTensorSlab> {
    if hex_ascii.is_empty() || (hex_ascii.len() & 1) != 0 {
        return None;
    }
    let out_len = hex_ascii.len() / 2;
    let mut out = vec![0_u8; out_len];
    if out_len < PARALLEL_HEX_DECODE_MIN_BYTES {
        if !decode_hex_pair_chunk(hex_ascii, &mut out) {
            return None;
        }
        return Some(super::ast::AlignedTensorSlab::from_vec(out));
    }
    let chunk_out_bytes = 16_384_usize;
    let num_chunks = out_len.div_ceil(chunk_out_bytes);
    let out_base_addr = out.as_mut_ptr() as usize;
    let invalid = std::sync::atomic::AtomicBool::new(false);
    libtpu_hal::parallel_hash::execute_scoped_parallel_items(
        num_chunks,
        1,
        |start_chunk, count| {
            if invalid.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            let out_start = start_chunk.saturating_mul(chunk_out_bytes);
            let out_end = start_chunk
                .saturating_add(count)
                .saturating_mul(chunk_out_bytes)
                .min(out_len);
            let sub_out_len = out_end.saturating_sub(out_start);
            let src_sub = hex_ascii.get(out_start * 2..out_end * 2).unwrap_or(&[]);
            // SAFETY: Each worker owns a strictly disjoint `[out_start .. out_end)` sub-slice of
            // `out`, and `execute_parallel_items` joins all workers synchronously before `out` is read.
            let dst_sub = unsafe {
                std::slice::from_raw_parts_mut((out_base_addr + out_start) as *mut u8, sub_out_len)
            };
            if !decode_hex_pair_chunk(src_sub, dst_sub) {
                invalid.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        },
    );
    if invalid.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    Some(super::ast::AlignedTensorSlab::from_vec(out))
}

/// Decodes a hex digit character (`0..=9`, `a..=f`, `A..=F`) into its `0..=15` numeric value.
///
/// # Arguments
///
/// * `ch` - ASCII hex digit character.
#[must_use]
pub const fn hex_char_to_nibble(ch: char) -> Option<u8> {
    match ch {
        '0'..='9' => Some((ch as u8) - b'0'),
        'a'..='f' => Some((ch as u8) - b'a' + 10),
        'A'..='F' => Some((ch as u8) - b'A' + 10),
        _ => None,
    }
}

/// Parses a quoted string literal `"..."` (or hex blob `"0x..."`) from `input`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference starting with `"`.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` does not start with a valid double-quoted literal.
pub fn winnow_lex_string_or_hex(input: &mut &str) -> Result<HloToken, ContextError> {
    let Some(after_open) = input.strip_prefix('"') else {
        return Err(ContextError::new());
    };
    let raw_after = after_open.as_bytes();
    if let Some(hex_tail) = raw_after
        .strip_prefix(b"0x")
        .or_else(|| raw_after.strip_prefix(b"0X"))
        && let Some(rel_quote) = hex_tail.iter().position(|&b| b == b'"' || b == b'\\')
        && hex_tail.get(rel_quote) == Some(&b'"')
    {
        let hex_slice = hex_tail.get(..rel_quote).unwrap_or(&[]);
        if let Some(slab) = decode_hex_nibble_slice_parallel(hex_slice) {
            *input = after_open.get(2 + rel_quote + 1..).unwrap_or("");
            return Ok(HloToken::HexBlob(slab));
        }
    }
    let mut chars = after_open.char_indices();
    let mut decoded = String::new();
    let mut end_byte_idx = None;
    while let Some((idx, ch)) = chars.next() {
        if ch == '"' {
            end_byte_idx = Some(idx);
            break;
        }
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                match esc {
                    '"' => decoded.push('"'),
                    '\\' => decoded.push('\\'),
                    'n' => decoded.push('\n'),
                    't' => decoded.push('\t'),
                    'r' => decoded.push('\r'),
                    '0' => decoded.push('\0'),
                    'x' => {
                        let hi = chars.next().and_then(|(_, c)| hex_char_to_nibble(c));
                        let lo = chars.next().and_then(|(_, c)| hex_char_to_nibble(c));
                        if let (Some(h), Some(l)) = (hi, lo) {
                            decoded.push(char::from((h << 4) | l));
                        } else {
                            return Err(ContextError::new());
                        }
                    }
                    other => decoded.push(other),
                }
            } else {
                return Err(ContextError::new());
            }
        } else {
            decoded.push(ch);
        }
    }
    let Some(close_idx) = end_byte_idx else {
        return Err(ContextError::new());
    };
    *input = after_open.get(close_idx + 1..).unwrap_or("");
    Ok(HloToken::StringLiteral(decoded))
}

/// Parses a single [`HloToken`] from the front of `input` using `winnow` combinators.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference for `winnow`.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` is empty after skipping whitespace and comments.
#[allow(clippy::too_many_lines)]
pub fn winnow_lex_one_token(input: &mut &str) -> Result<HloToken, ContextError> {
    let _ = skip_whitespace_and_comments(input);
    if input.is_empty() {
        return Err(ContextError::new());
    }
    alt((
        alt((
            winnow_lex_string_or_hex,
            "->".value(HloToken::Arrow),
            "...".value(HloToken::Ellipsis),
            "::".value(HloToken::DoubleColon),
            "<=".value(HloToken::Le),
            ">=".value(HloToken::Ge),
            "==".value(HloToken::EqEq),
            "!=".value(HloToken::NotEq),
        )),
        winnow_lex_number,
        alt((
            preceded(
                '%',
                take_while(
                    0..,
                    |c: char| matches!(c, '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' | '.' | '#' | '-'),
                ),
            )
            .map(|name: &str| HloToken::SsaValue(format!("%{name}"))),
            preceded(
                '@',
                take_while(
                    0..,
                    |c: char| matches!(c, '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' | '.' | '-'),
                ),
            )
            .map(|name: &str| HloToken::Symbol(String::from(name))),
            preceded(
                '#',
                take_while(
                    1..,
                    |c: char| matches!(c, '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' | '.' | '-'),
                ),
            )
            .map(|name: &str| HloToken::AttrAlias(format!("#{name}"))),
            preceded(
                '!',
                take_while(
                    1..,
                    |c: char| matches!(c, '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' | '.' | '-'),
                ),
            )
            .map(|name: &str| HloToken::TypeAlias(format!("!{name}"))),
            preceded(
                '^',
                take_while(
                    1..,
                    |c: char| matches!(c, '0'..='9' | 'a'..='z' | 'A'..='Z' | '_' | '.' | '-'),
                ),
            )
            .map(|name: &str| HloToken::CaretId(format!("^{name}"))),
            winnow_lex_ident,
            any.map(HloToken::Punct),
        )),
    ))
    .parse_next(input)
}

/// Extracts the inner body of a `tensor<...>` specification using `winnow`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference for `winnow`.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` does not begin with `tensor<...>`.
pub fn winnow_extract_tensor_body<'a>(input: &mut &'a str) -> Result<&'a str, ContextError> {
    *input = input.trim_start();
    let body = delimited("tensor<", take_till(1.., |c: char| c == '>'), '>').parse_next(input)?;
    *input = "";
    Ok(body.trim())
}

/// Parses an XLA HLO `<dtype>[<dims>]` shape specification using `winnow`.
///
/// # Arguments
///
/// * `input` - Mutable input string slice reference for `winnow`.
///
/// # Errors
///
/// Returns [`ContextError`] if `input` is not a valid `<dtype>[<dims>]` specification.
pub fn winnow_parse_hlo_shape_parts<'a>(
    input: &mut &'a str,
) -> Result<(&'a str, Vec<i64>), ContextError> {
    *input = input.trim_start();
    let dtype = take_till(1.., |c: char| c == '[').parse_next(input)?;
    let dims: Vec<i64> = delimited(
        '[',
        opt((
            delimited(multispace0, digit1.try_map(str::parse::<i64>), multispace0),
            repeat(
                0..,
                preceded(
                    ',',
                    delimited(multispace0, digit1.try_map(str::parse::<i64>), multispace0),
                ),
            )
            .fold(Vec::new, |mut acc, dim| {
                acc.push(dim);
                acc
            }),
        ))
        .map(|parsed| match parsed {
            Some((first, mut rest)) => {
                rest.insert(0, first);
                rest
            }
            None => Vec::new(),
        }),
        ']',
    )
    .parse_next(input)?;
    *input = "";
    Ok((dtype.trim(), dims))
}

/// Advances 1-based `(line, col)` coordinates across `bytes[from..to]` in $O(to - from)$ time.
///
/// # Arguments
///
/// * `bytes` - Full UTF-8 source byte slice.
/// * `from` - Previous 0-based byte offset.
/// * `to` - Target 0-based byte offset (`>= from`).
/// * `line` - Mutable 1-based line counter.
/// * `col` - Mutable 1-based byte column counter.
#[inline]
pub fn advance_line_col(bytes: &[u8], from: usize, to: usize, line: &mut usize, col: &mut usize) {
    for &b in bytes.get(from..to).unwrap_or(&[]) {
        if b == b'\n' {
            *line += 1;
            *col = 1;
        } else {
            *col += 1;
        }
    }
}

impl HloLexer {
    /// Validates `src` for non-emptiness, closed block comments, closed string quotes, and valid `\xHH` escapes.
    ///
    /// # Arguments
    ///
    /// * `src` - Source text to validate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HloLexerError`] if `src` is empty, contains an unclosed `/* ... */` block
    /// comment, contains an unclosed string literal, or has a malformed `\xHH` escape sequence.
    #[allow(clippy::too_many_lines)]
    pub fn validate_syntax(src: &str) -> LibTpuResult<()> {
        let trimmed = src.trim();
        if trimmed.is_empty() {
            return Err(LibTpuError::HloLexerError {
                offset: 0,
                snippet: String::new(),
                reason: String::from("Cannot lex empty HLO/StableHLO source string"),
            });
        }
        // Scan for unclosed comments, unclosed quotes, and invalid \xHH escapes while respecting // and /* */
        let bytes = src.as_bytes();
        let mut idx = 0_usize;
        while idx < bytes.len() {
            let b = bytes.get(idx).copied().unwrap_or(0);
            let next_b = bytes.get(idx + 1).copied().unwrap_or(0);
            if b == b'/' && next_b == b'/' {
                idx += 2;
                while idx < bytes.len() && bytes.get(idx).copied() != Some(b'\n') {
                    idx += 1;
                }
            } else if b == b'/' && next_b == b'*' {
                let comment_start = idx;
                idx += 2;
                let mut closed = false;
                while idx + 1 < bytes.len() {
                    if bytes.get(idx).copied() == Some(b'*')
                        && bytes.get(idx + 1).copied() == Some(b'/')
                    {
                        idx += 2;
                        closed = true;
                        break;
                    }
                    idx += 1;
                }
                if !closed {
                    return Err(LibTpuError::HloLexerError {
                        offset: comment_start,
                        snippet: String::from(src.get(comment_start..).unwrap_or(src)),
                        reason: String::from("Unclosed block comment '/*' in HLO/StableHLO source"),
                    });
                }
            } else if b == b'"' {
                let quote_start = idx;
                idx += 1;
                let mut closed = false;
                while idx < bytes.len() {
                    let ch = bytes.get(idx).copied().unwrap_or(0);
                    if ch == b'"' {
                        idx += 1;
                        closed = true;
                        break;
                    }
                    if ch == b'\\' {
                        idx += 1;
                        if idx >= bytes.len() {
                            break;
                        }
                        if bytes.get(idx).copied() == Some(b'x') {
                            let h1 = bytes
                                .get(idx + 1)
                                .copied()
                                .and_then(|c| hex_char_to_nibble(char::from(c)));
                            let h2 = bytes
                                .get(idx + 2)
                                .copied()
                                .and_then(|c| hex_char_to_nibble(char::from(c)));
                            if h1.is_none() || h2.is_none() {
                                return Err(LibTpuError::HloLexerError {
                                    offset: quote_start,
                                    snippet: String::from(src.get(quote_start..).unwrap_or(src)),
                                    reason: String::from(
                                        "Malformed '\\xHH' hex escape in string literal",
                                    ),
                                });
                            }
                            idx += 2;
                        }
                    }
                    idx += 1;
                }
                if !closed {
                    return Err(LibTpuError::HloLexerError {
                        offset: quote_start,
                        snippet: String::from(src.get(quote_start..).unwrap_or(src)),
                        reason: String::from("Unclosed string quote in HLO/StableHLO source"),
                    });
                }
            } else {
                idx += 1;
            }
        }
        Ok(())
    }

    /// Strictly tokenizes a `StableHLO` MLIR or XLA HLO source string into [`HloToken`]s using `winnow`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source text to tokenize.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HloLexerError`] if [`Self::validate_syntax`] rejects `src`.
    pub fn tokenize_checked(src: &str) -> LibTpuResult<Vec<HloToken>> {
        Self::validate_syntax(src)?;
        Ok(Self::tokenize(src))
    }

    /// Tokenizes a `StableHLO` MLIR or XLA HLO source string into a sequence of [`HloToken`]s using `winnow`.
    ///
    /// # Arguments
    ///
    /// * `src` - Source text to tokenize.
    #[must_use]
    pub fn tokenize(src: &str) -> Vec<HloToken> {
        let mut parser = terminated_token_stream();
        parser.parse(src).unwrap_or_default()
    }

    /// Tokenizes a `StableHLO` MLIR or XLA HLO source string into [`SpannedToken`]s with 1-based line, column, end-line, end-column, byte offset,
    ///
    /// and byte length spans using safe slice arithmetic.
    ///
    /// # Arguments
    ///
    /// * `src` - Source text to tokenize.
    #[must_use]
    pub fn tokenize_spanned(src: &str) -> Vec<SpannedToken> {
        let bytes = src.as_bytes();
        let total_len = src.len();
        let mut rem = src;
        let mut out = Vec::with_capacity(total_len / 6);
        let mut prev_offset = 0_usize;
        let mut cur_line = 1_usize;
        let mut cur_col = 1_usize;
        loop {
            let _ = skip_whitespace_and_comments(&mut rem);
            let start_offset = total_len.saturating_sub(rem.len());
            advance_line_col(
                bytes,
                prev_offset,
                start_offset,
                &mut cur_line,
                &mut cur_col,
            );
            prev_offset = start_offset;
            let line = cur_line;
            let column = cur_col;
            if let Ok(token) = winnow_lex_one_token(&mut rem) {
                let end_offset = total_len.saturating_sub(rem.len());
                let length = end_offset.saturating_sub(start_offset);
                advance_line_col(bytes, prev_offset, end_offset, &mut cur_line, &mut cur_col);
                prev_offset = end_offset;
                out.push(SpannedToken {
                    token,
                    span: TokenSpan::new(line, column, start_offset, cur_line, cur_col, length),
                });
            } else {
                break;
            }
        }
        out
    }
}

/// Builds a `winnow` parser that collects all [`HloToken`]s and consumes trailing whitespace and comments.
pub fn terminated_token_stream<'a>() -> impl Parser<&'a str, Vec<HloToken>, ContextError> {
    (
        repeat(0.., winnow_lex_one_token).fold(Vec::new, |mut acc, tok| {
            acc.push(tok);
            acc
        }),
        skip_whitespace_and_comments,
    )
        .map(|(tokens, ())| tokens)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    #[test]
    fn test_lexer_utf8_boundary_parallel_hex_error_and_string_escapes() {
        assert_eq!(floor_utf8_char_boundary("", 0), 0);
        assert_eq!(floor_utf8_char_boundary("é", 1), 0);
        assert_eq!(floor_utf8_char_boundary("aé", 2), 1);

        let ok_large_hex = vec![b'a'; 262_144];
        assert!(decode_hex_nibble_slice_parallel(&ok_large_hex).is_some());
        let mut mixed_large_hex = vec![b'a'; 131_072];
        mixed_large_hex.extend(std::iter::repeat_n(b'Z', 131_072));
        assert!(decode_hex_nibble_slice_parallel(&mixed_large_hex).is_none());

        let upper_esc = HloLexer::tokenize("\"\\x4A\"");
        assert_eq!(upper_esc, vec![HloToken::StringLiteral(String::from("J"))]);

        let unterm_hex = HloLexer::tokenize("\"0x1234");
        assert_eq!(unterm_hex.len(), 2);

        let escaped_hex_prefix = HloLexer::tokenize("\"0x12\\x3334\"");
        assert_eq!(
            escaped_hex_prefix,
            vec![HloToken::StringLiteral(String::from("0x12334"))]
        );
    }
}
