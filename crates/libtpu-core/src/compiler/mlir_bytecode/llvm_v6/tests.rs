//! Unit tests for the upstream LLVM MLIR v5/v6 binary bitstream disassembler.

#![allow(clippy::cognitive_complexity, clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::mlir_bytecode::encode_mlir_prefix_varint;

/// Encodes an unsigned 64-bit integer as an MLIR `PrefixVarInt`.
///
/// # Arguments
///
/// * `v` - Unsigned integer value to encode.
pub(super) fn uv(v: u64) -> Vec<u8> {
    encode_mlir_prefix_varint(v)
}

/// Encodes a signed 64-bit integer using MLIR zigzag `PrefixVarInt` encoding.
///
/// # Arguments
///
/// * `v` - Signed integer value to encode.
#[allow(clippy::cast_sign_loss)]
pub(super) fn sv(v: i64) -> Vec<u8> {
    let zz = ((v << 1) ^ (v >> 63)) as u64;
    encode_mlir_prefix_varint(zz)
}

/// Encodes a length-prefixed list of unsigned `PrefixVarInt` values.
///
/// # Arguments
///
/// * `vals` - Slice of unsigned integers.
pub(super) fn ulist(vals: &[u64]) -> Vec<u8> {
    let mut out = uv(vals.len() as u64);
    for &x in vals {
        out.extend(uv(x));
    }
    out
}

/// Encodes a length-prefixed list of zigzag signed `PrefixVarInt` values.
///
/// # Arguments
///
/// * `vals` - Slice of signed integers.
pub(super) fn slist(vals: &[i64]) -> Vec<u8> {
    let mut out = uv(vals.len() as u64);
    for &x in vals {
        out.extend(sv(x));
    }
    out
}

/// Encodes `raw` bytes as standard RFC 4648 Base64 ASCII text.
///
/// # Arguments
///
/// * `raw` - Raw byte slice to encode.
pub(super) fn b64_encode(raw: &[u8]) -> String {
    const ALPH: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in raw.chunks(3) {
        let b0 = chunk.first().copied().unwrap_or(0);
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(ALPH.get(((n >> 18) & 63) as usize).copied().unwrap_or(b'A') as char);
        out.push(ALPH.get(((n >> 12) & 63) as usize).copied().unwrap_or(b'A') as char);
        if chunk.len() > 1 {
            out.push(ALPH.get(((n >> 6) & 63) as usize).copied().unwrap_or(b'A') as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPH.get((n & 63) as usize).copied().unwrap_or(b'A') as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Builds a binary MLIR bytecode section framing `data` with optional alignment `align`.
///
/// # Arguments
///
/// * `id` - 7-bit MLIR section identifier (`0..=8`).
/// * `data` - Raw section payload bytes.
/// * `align` - Optional section alignment byte count.
pub(super) fn build_section(id: u8, data: &[u8], align: Option<u64>) -> Vec<u8> {
    let mut out = Vec::new();
    if let Some(a) = align {
        out.push(id | 0x80);
        out.extend(uv(data.len() as u64));
        out.extend(uv(a));
    } else {
        out.push(id);
        out.extend(uv(data.len() as u64));
    }
    out.extend_from_slice(data);
    out
}

/// Unit tests for MLIR v6 containers, Mosaic v0 kernels, and dense header branches.
///
mod container_dense_mosaic_tests;
/// Regression tests for JAX `0.12.2` 5-property `stablehlo.dot_general`, `vhlo.dot_general_v3`, and structured v6 layouts.
///
mod jax_0122_dot_v3_layout_tests;
/// Unit tests for precision configs, Mosaic/Pallas/Shardy ops, and `TorchTPU` shapes.
///
mod precision_replica_torchtpu_tests;
/// Unit tests for Shardy (`sdy`) meshes, `MLIR24` 6-property funcs, and exhaustive attrs.
///
mod shardy_mlir24_attr_tests;
/// Unit tests for MLIR v6 varints, types, attributes, IR parser, and Mosaic lowering.
///
mod varint_type_ir_tests;
/// Unit tests for zero-copy `AlignedTensorSlab` borrowing and Section 5 resources.
///
mod zero_copy_slab_resource_tests;

use self::varint_type_ir_tests::{AttrTestSpec, DialectTestSpec, build_container};
