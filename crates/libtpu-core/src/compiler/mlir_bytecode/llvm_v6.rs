//! Upstream LLVM MLIR v5/v6 (`MLIR19`+) binary bitstream disassembler into canonical `StableHLO` MLIR.
//!
//! Decodes real `jax` / `jaxlib` (`mlir::writeBytecodeToFile`) `ML\xefR` v5/v6 containers where
//! Section `0` (`kString`) and Section `8` (`kProperties`) appear after Section `4` (`kIR`),
//! Section `3` (`kAttrTypeOffset`) encodes `(byte_len << 1) | has_custom_encoding`, and
//! Section `4` (`kIR`) encodes isolated vs inline region sub-sections.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::{MLIR_ALIGNMENT_BYTE, MLIR_BYTECODE_MAGIC, decode_mlir_prefix_varint};
use crate::compiler::ast::{AlignedTensorSlab, ZERO_COPY_DENSE_SLAB_MIN_BYTES};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::DenseResourceBlobOffset;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Decoded upstream `builtin` type entry from Section `2` (`kAttrType`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawV6Type {
    /// Signless/signed/unsigned integer (`width`, `signedness`).
    Int(u32, u8),
    /// Index scalar (`index`).
    Index,
    /// Ordering token (`!stablehlo.token`).
    Token,
    /// Function signature (`input_type_indices`, `result_type_indices`).
    Func(Vec<usize>, Vec<usize>),
    /// Scalar floating-point mnemonic (`"bf16"`, `"f16"`, `"f32"`, `"f64"`).
    Float(&'static str),
    /// Complex scalar (`element_type_idx`).
    Complex(usize),
    /// Ranked tensor, vector, or memref (`dims`, `element_type_idx`).
    Tensor(Vec<i64>, usize),
    /// Tuple (`element_type_indices`).
    Tuple(Vec<usize>),
}

/// Decoded upstream `builtin` / `stablehlo` attribute entry from Section `2` (`kAttrType`).
#[derive(Debug, Clone)]
pub(super) enum RawV6Attr {
    /// Array of attribute indices.
    Array(Vec<usize>),
    /// Dictionary of `(name_attr_idx, value_attr_idx)` pairs.
    Dict(Vec<(usize, usize)>),
    /// String value.
    Str(String),
    /// Flat symbol reference (`@sym`).
    SymRef(String),
    /// Unresolved `FlatSymbolRefAttr` pointing to a `StringAttr` index in `attrs`.
    SymRefAttrIdx(usize),
    /// Type reference (`ty_idx`).
    TypeRef(usize),
    /// Unit attribute.
    Unit,
    /// Signed 64-bit integer attribute (`val`).
    Int(i64),
    /// Scalar floating-point attribute (`type_idx`, `raw_apfloat_bits`).
    FloatBits(usize, u64),
    /// Channel handle `(handle, channel_type)` for `send` / `recv` / collectives.
    Channel(i64),
    /// Raw dense integer/bool array (`count`, `raw_bytes`).
    DenseArray(usize, Vec<u8>),
    /// Raw dense tensor literal (`shaped_ty_idx`, `raw_bytes`).
    DenseElements(usize, Vec<u8>),
    /// Zero-copy ref-counted dense tensor or `asm_resource_blob` slab (`>= 4 KiB`) (`shaped_ty_idx`, `slab`).
    DenseSlab(usize, AlignedTensorSlab),
    /// Unresolved `builtin::DenseResourceElementsAttr` (`shaped_ty_idx`, `resource_handle_idx`).
    DenseResourceRef(usize, usize),
    /// `stablehlo` comparison direction (`"EQ"`, `"NE"`, `"GE"`, `"GT"`, `"LE"`, `"LT"`).
    CmpDir(&'static str),
    /// `stablehlo` / `vhlo` contraction operand precision (`"DEFAULT"`, `"HIGH"`, `"HIGHEST"`).
    Precision(&'static str),
    /// `stablehlo` / `vhlo` FFT kind (`"FFT"`, `"IFFT"`, `"RFFT"`, `"IRFFT"`).
    FftType(&'static str),
    /// `stablehlo` dot dimension numbers (`(lhs_batch, rhs_batch, lhs_contract, rhs_contract)`).
    DotDims(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>),
    /// `stablehlo` convolution dimension numbers (`#stablehlo.conv<...>`).
    ConvDims {
        /// Input batch dimension index.
        in_batch: i64,
        /// Input feature dimension index.
        in_feature: i64,
        /// Input spatial dimension indices.
        in_spatial: Vec<i64>,
        /// Kernel input-feature dimension index.
        ker_in_feature: i64,
        /// Kernel output-feature dimension index.
        ker_out_feature: i64,
        /// Kernel spatial dimension indices.
        ker_spatial: Vec<i64>,
        /// Output batch dimension index.
        out_batch: i64,
        /// Output feature dimension index.
        out_feature: i64,
        /// Output spatial dimension indices.
        out_spatial: Vec<i64>,
    },
    /// `stablehlo` gather dimension numbers (`(offset_dims, collapsed_slice_dims, operand_batching_dims, start_indices_batching_dims, start_index_map, index_vector_dim)`).
    GatherDims(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, i64),
    /// `stablehlo` scatter dimension numbers
    ///
    /// (`(update_window_dims, inserted_window_dims, input_batching_dims, scatter_indices_batching_dims, scatter_dims_to_operand_dims, index_vector_dim)`).
    ScatterDims(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, i64),
    /// Shardy `sdy::MeshAxisAttr` (`axis_name`, `size`).
    SdyMeshAxis(String, i64),
    /// Shardy `sdy::MeshAttr` (`axis_attr_indices`).
    SdyMesh(Vec<usize>),
    /// Shardy `sdy::AxisRefAttr` (`axis_name`).
    SdyAxisRef(String),
    /// Shardy `sdy::DimensionShardingAttr` (`axis_ref_attr_indices`).
    SdyDimSharding(Vec<usize>),
    /// Shardy `sdy::TensorShardingAttr` (`mesh_ref_attr_idx`, `dim_sharding_attr_indices`).
    SdyTensorSharding(usize, Vec<usize>),
    /// Shardy `sdy::TensorShardingPerValueAttr` (`tensor_sharding_attr_indices`).
    SdyShardingPerValue(Vec<usize>),
    /// `VHLO` `AxisRefV1Attr` (`name_attr_idx`).
    AxisRef {
        /// Attribute index of the axis name `StringV1Attr`.
        name_attr_idx: usize,
    },
    /// `VHLO` `ReplicaGroupMeshAxesV1Attr` (`mesh_attr_idx`, `axes_attr_idx`).
    ReplicaGroupMeshAxes {
        /// Attribute index of the target mesh symbol name `StringV1Attr`.
        mesh_attr_idx: usize,
        /// Attribute index of the `ArrayV1Attr` of [`Self::AxisRef`] entries.
        axes_attr_idx: usize,
    },
    /// Ignored location or opaque metadata attribute.
    Opaque,
}

/// Parsed operation node inside an LLVM MLIR v5/v6 `kIR` region block.
#[derive(Debug, Clone)]
pub(super) struct V6OpNode {
    /// Qualified `<dialect>.<mnemonic>` operation name.
    pub(super) name: String,
    /// Optional Section-2 dictionary attribute index (`mask & 0x01`).
    pub(super) dict_attr_idx: Option<usize>,
    /// Optional Section-8 property table index.
    pub(super) prop_idx: Option<usize>,
    /// Result type table indices.
    pub(super) result_types: Vec<usize>,
    /// Input operand SSA value numbers in the enclosing scope.
    pub(super) operands: Vec<usize>,
    /// Nested child regions (`Vec<V6Region>`).
    pub(super) regions: Vec<V6Region>,
}

/// Parsed region containing blocks with typed block arguments and operations.
#[derive(Debug, Clone)]
pub(super) struct V6Region {
    /// Whether this region is `IsolatedFromAbove` (`nri & 1 != 0` in Section `4`).
    pub(super) is_isolated: bool,
    /// Block argument type indices for the entry block.
    pub(super) arg_types: Vec<usize>,
    /// Ordered operations in the entry block.
    pub(super) ops: Vec<V6OpNode>,
}

/// Complete decoded tables of an LLVM MLIR v5/v6 bytecode container.
pub(super) struct V6Tables {
    /// Raw decoded Section-2 attributes.
    pub(super) attrs: Vec<RawV6Attr>,
    /// Raw decoded Section-2 types.
    pub(super) types: Vec<RawV6Type>,
    /// Decoded Section-8 property varint vectors.
    pub(super) props: Vec<Vec<u64>>,
}

/// Reads a zigzag-encoded signed 64-bit varint from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
#[allow(clippy::cast_possible_wrap)]
pub(super) fn read_svarint(cur: &mut &[u8]) -> Option<i64> {
    let raw = decode_mlir_prefix_varint(cur).ok()?;
    Some(((raw >> 1) as i64) ^ -((raw & 1) as i64))
}

/// Reads a length-prefixed list of zigzag signed 64-bit integers from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
pub(super) fn read_svarint_list(cur: &mut &[u8]) -> Option<Vec<i64>> {
    let n = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
    let mut out = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        out.push(read_svarint(cur)?);
    }
    Some(out)
}

/// Reads a length-prefixed list of unsigned `usize` varints from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
pub(super) fn read_uvarint_list(cur: &mut &[u8]) -> Option<Vec<usize>> {
    let n = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
    let mut out = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let v = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
        out.push(v);
    }
    Some(out)
}

/// Decodes a `vhlo` / `stablehlo` custom type payload after `tag`.
///
/// # Arguments
///
/// * `tag` - `VHLO` type discriminant tag.
/// * `cur` - Remaining payload slice after `tag`.
pub(super) fn decode_vhlo_v6_type(tag: u64, cur: &mut &[u8]) -> RawV6Type {
    match tag {
        0 => RawV6Type::Int(1, 0),
        1 => {
            let elem = usize::try_from(decode_mlir_prefix_varint(cur).unwrap_or(0)).unwrap_or(0);
            RawV6Type::Complex(elem)
        }
        2 => RawV6Type::Float("bf16"),
        3 => RawV6Type::Float("f16"),
        5 => RawV6Type::Float("f64"),
        6 => RawV6Type::Float("f8E4M3FN"),
        7 => RawV6Type::Float("f8E5M2"),
        27 => RawV6Type::Float("f8E4M3FNUZ"),
        28 => RawV6Type::Float("f8E5M2FNUZ"),
        29 => RawV6Type::Float("f8E4M3B11FNUZ"),
        8 => {
            let ins = read_uvarint_list(cur).unwrap_or_default();
            let outs = read_uvarint_list(cur).unwrap_or_default();
            RawV6Type::Func(ins, outs)
        }
        9 => RawV6Type::Index,
        10 => RawV6Type::Int(4, 1),
        11 => RawV6Type::Int(8, 1),
        12 => RawV6Type::Int(16, 1),
        13 => RawV6Type::Int(32, 0),
        14 => RawV6Type::Int(64, 0),
        15 => RawV6Type::Int(4, 2),
        16 => RawV6Type::Int(8, 2),
        17 => RawV6Type::Int(16, 2),
        18 => RawV6Type::Int(32, 2),
        19 => RawV6Type::Int(64, 2),
        20 | 21 => {
            if tag == 21 {
                let _ = decode_mlir_prefix_varint(cur);
            }
            let dims = read_svarint_list(cur).unwrap_or_default();
            let elem = usize::try_from(decode_mlir_prefix_varint(cur).unwrap_or(0)).unwrap_or(0);
            RawV6Type::Tensor(dims, elem)
        }
        22 => RawV6Type::Token,
        23 => RawV6Type::Tuple(read_uvarint_list(cur).unwrap_or_default()),
        _ => RawV6Type::Float("f32"),
    }
}

/// Decodes a single `builtin` or `vhlo` custom type slice from Section `2`.
///
/// # Arguments
///
/// * `dialect` - Dialect name owning the type (`"builtin"` or `"vhlo"`).
/// * `slice` - Raw custom-encoded byte slice for one type.
pub(super) fn decode_v6_type(dialect: &str, slice: &[u8]) -> RawV6Type {
    let mut cur = slice;
    let Ok(tag) = decode_mlir_prefix_varint(&mut cur) else {
        return RawV6Type::Float("f32");
    };
    if dialect == "vhlo" || dialect == "stablehlo" {
        return decode_vhlo_v6_type(tag, &mut cur);
    }
    match tag {
        0 => {
            let info = decode_mlir_prefix_varint(&mut cur).unwrap_or(128);
            let width = u32::try_from(info >> 2).unwrap_or(32);
            let sign = u8::try_from(info & 3).unwrap_or(0);
            RawV6Type::Int(width, sign)
        }
        1 => RawV6Type::Index,
        2 => {
            let ins = read_uvarint_list(&mut cur).unwrap_or_default();
            let outs = read_uvarint_list(&mut cur).unwrap_or_default();
            RawV6Type::Func(ins, outs)
        }
        3 => RawV6Type::Float("bf16"),
        4 => RawV6Type::Float("f16"),
        6 => RawV6Type::Float("f64"),
        9 => {
            let elem =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Type::Complex(elem)
        }
        10 | 11 => {
            if tag == 11 {
                let _mem_space = decode_mlir_prefix_varint(&mut cur);
            }
            let dims = read_svarint_list(&mut cur).unwrap_or_default();
            let elem =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let _layout = decode_mlir_prefix_varint(&mut cur);
            RawV6Type::Tensor(dims, elem)
        }
        13 | 14 => {
            if tag == 14 {
                let _ = decode_mlir_prefix_varint(&mut cur);
            }
            let dims = read_svarint_list(&mut cur).unwrap_or_default();
            let elem =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Type::Tensor(dims, elem)
        }
        15 => RawV6Type::Tuple(read_uvarint_list(&mut cur).unwrap_or_default()),
        19 | 20 => {
            if tag == 20 {
                let _scalable = decode_mlir_prefix_varint(&mut cur);
            }
            let dims = read_svarint_list(&mut cur).unwrap_or_default();
            let elem =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Type::Tensor(dims, elem)
        }
        22 => RawV6Type::Float("f8E5M2"),
        23 | 24 => RawV6Type::Float("f8E4M3FN"),
        25 => RawV6Type::Float("f8E5M2FNUZ"),
        26 => RawV6Type::Float("f8E4M3FNUZ"),
        27 => RawV6Type::Float("f8E4M3B11FNUZ"),
        _ => RawV6Type::Float("f32"),
    }
}

/// Decodes a non-custom (`hasCustomEncoding == 0`) assembly-printed MLIR type slice from Section `2` (such as `builtin` `"f8E4M3FN\0"`, `"f8E5M2\0"`, `"f8E4M3FNUZ\0"`,
///
/// `"f8E5M2FNUZ\0"`, or `"f8E4M3B11FNUZ\0"`).
///
/// # Arguments
///
/// * `slice` - Raw NUL-terminated assembly text bytes for one type entry.
pub(super) fn decode_v6_asm_type_fallback(slice: &[u8]) -> RawV6Type {
    let trimmed = std::str::from_utf8(slice)
        .unwrap_or("")
        .trim_end_matches('\0')
        .trim();
    match trimmed {
        "f8E5M2" => RawV6Type::Float("f8E5M2"),
        "f8E4M3FN" => RawV6Type::Float("f8E4M3FN"),
        "f8E5M2FNUZ" => RawV6Type::Float("f8E5M2FNUZ"),
        "f8E4M3FNUZ" => RawV6Type::Float("f8E4M3FNUZ"),
        "f8E4M3B11FNUZ" => RawV6Type::Float("f8E4M3B11FNUZ"),
        "bf16" => RawV6Type::Float("bf16"),
        "f16" => RawV6Type::Float("f16"),
        "f64" => RawV6Type::Float("f64"),
        _ => RawV6Type::Float("f32"),
    }
}

/// Reads a length-prefixed `(name_attr_idx, value_attr_idx)` dictionary pair list from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
pub(super) fn read_dict_pairs(cur: &mut &[u8]) -> Option<Vec<(usize, usize)>> {
    let n = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
    let mut pairs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let k = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
        let v = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
        pairs.push((k, v));
    }
    Some(pairs)
}

/// Carves a zero-copy [`AlignedTensorSlab`] sub-view out of `container` when `sub_slice` lies within `base_addr .. base_addr + root_slab.len()`,
///
/// or falls back to [`AlignedTensorSlab::from_slice`].
///
/// # Arguments
///
/// * `sub_slice` - Borrowed payload slice inside the MLIR bytecode buffer.
/// * `container` - Optional `(container_base_addr, container_slab)` pair for zero-copy sub-slicing.
pub(super) fn slice_to_zero_copy_slab(
    sub_slice: &[u8],
    container: Option<(usize, &AlignedTensorSlab)>,
) -> AlignedTensorSlab {
    if let Some((base_addr, root_slab)) = container {
        let sub_addr = sub_slice.as_ptr() as usize;
        if let Some(rel_off) = sub_addr.checked_sub(base_addr)
            && let Some(view) = root_slab.subslice(rel_off, sub_slice.len())
        {
            return view;
        }
    }
    AlignedTensorSlab::from_slice(sub_slice)
}

/// Decodes a `vhlo` custom attribute slice from Section `2`.
///
/// # Arguments
///
/// * `tag` - `VHLO` attribute discriminant tag.
/// * `cur` - Remaining attribute payload bytes after `tag`.
/// * `strings` - Decoded Section-0 string table.
/// * `container` - Optional `(base_addr, root_slab)` for zero-copy `>= 4 KiB` `TensorV1Attr` views.
pub(super) fn decode_vhlo_attr(
    tag: u64,
    mut cur: &[u8],
    strings: &[String],
    container: Option<(usize, &AlignedTensorSlab)>,
) -> LibTpuResult<RawV6Attr> {
    Ok(match tag {
        1 => RawV6Attr::Array(read_uvarint_list(&mut cur).unwrap_or_default()),
        3 => {
            let d = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "NE",
                2 => "GE",
                3 => "GT",
                4 => "LE",
                5 => "LT",
                _ => "EQ",
            };
            RawV6Attr::CmpDir(d)
        }
        6 => RawV6Attr::Dict(read_dict_pairs(&mut cur).unwrap_or_default()),
        7 => {
            let fft = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "IFFT",
                2 => "RFFT",
                3 => "IRFFT",
                _ => "FFT",
            };
            RawV6Attr::FftType(fft)
        }
        9 => {
            let _tidx = decode_mlir_prefix_varint(&mut cur).unwrap_or(0);
            RawV6Attr::Int(read_svarint(&mut cur).unwrap_or(0))
        }
        11 => {
            let p = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "HIGH",
                2 => "HIGHEST",
                _ => "DEFAULT",
            };
            RawV6Attr::Precision(p)
        }
        14 => {
            let sidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::Str(strings.get(sidx).cloned().unwrap_or_default())
        }
        15 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let blen =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            if blen >= ZERO_COPY_DENSE_SLAB_MIN_BYTES && cur.len() < blen {
                return Err(LibTpuError::mlir_dense_resource_borrow_error(
                    format!("vhlo.tensor_v1_attr[ty={tidx}]"),
                    0,
                    blen,
                    cur.len(),
                    String::from("Truncated VHLO TensorV1Attr >= 4 KiB constant payload"),
                ));
            }
            let raw_slice = cur.get(..blen.min(cur.len())).unwrap_or_default();
            if raw_slice.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                RawV6Attr::DenseSlab(tidx, slice_to_zero_copy_slab(raw_slice, container))
            } else {
                RawV6Attr::DenseElements(tidx, raw_slice.to_vec())
            }
        }
        17 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::TypeRef(tidx)
        }
        22 => {
            let name_attr_idx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::AxisRef { name_attr_idx }
        }
        23 => {
            let mesh_attr_idx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let axes_attr_idx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::ReplicaGroupMeshAxes {
                mesh_attr_idx,
                axes_attr_idx,
            }
        }
        _ => RawV6Attr::Opaque,
    })
}

/// Decodes a `sdy` custom attribute slice from Section `2`.
///
/// # Arguments
///
/// * `tag` - Shardy attribute discriminant tag.
/// * `cur` - Remaining attribute payload bytes after `tag`.
/// * `strings` - Decoded Section-0 string table.
pub(super) fn decode_sdy_attr(tag: u64, mut cur: &[u8], strings: &[String]) -> RawV6Attr {
    match tag {
        1 => {
            let sidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::SdyMeshAxis(
                strings.get(sidx).cloned().unwrap_or_default(),
                read_svarint(&mut cur).unwrap_or(1),
            )
        }
        2 => RawV6Attr::SdyMesh(read_uvarint_list(&mut cur).unwrap_or_default()),
        4 => {
            let sidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::SdyAxisRef(strings.get(sidx).cloned().unwrap_or_default())
        }
        5 => RawV6Attr::SdyDimSharding(read_uvarint_list(&mut cur).unwrap_or_default()),
        6 => {
            let mesh_idx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::SdyTensorSharding(mesh_idx, read_uvarint_list(&mut cur).unwrap_or_default())
        }
        7 => RawV6Attr::SdyShardingPerValue(read_uvarint_list(&mut cur).unwrap_or_default()),
        _ => RawV6Attr::Opaque,
    }
}

/// Decodes a `stablehlo` or `mhlo` custom attribute slice from Section `2`.
///
/// # Arguments
///
/// * `tag` - `StableHLO` / `MHLO` attribute discriminant tag.
/// * `cur` - Remaining attribute payload bytes after `tag`.
pub(super) fn decode_stablehlo_attr(tag: u64, mut cur: &[u8]) -> RawV6Attr {
    match tag {
        0 => RawV6Attr::Channel(read_svarint(&mut cur).unwrap_or(0)),
        2 => {
            let d = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "NE",
                2 => "GE",
                3 => "GT",
                4 => "LE",
                5 => "LT",
                _ => "EQ",
            };
            RawV6Attr::CmpDir(d)
        }
        3 => {
            let in_batch = read_svarint(&mut cur).unwrap_or(0);
            let in_feature = read_svarint(&mut cur).unwrap_or(1);
            let in_spatial = read_svarint_list(&mut cur).unwrap_or_default();
            let ker_in_feature = read_svarint(&mut cur).unwrap_or(0);
            let ker_out_feature = read_svarint(&mut cur).unwrap_or(1);
            let ker_spatial = read_svarint_list(&mut cur).unwrap_or_default();
            let out_batch = read_svarint(&mut cur).unwrap_or(0);
            let out_feature = read_svarint(&mut cur).unwrap_or(1);
            let out_spatial = read_svarint_list(&mut cur).unwrap_or_default();
            RawV6Attr::ConvDims {
                in_batch,
                in_feature,
                in_spatial,
                ker_in_feature,
                ker_out_feature,
                ker_spatial,
                out_batch,
                out_feature,
                out_spatial,
            }
        }
        5 => {
            let lb = read_svarint_list(&mut cur).unwrap_or_default();
            let rb = read_svarint_list(&mut cur).unwrap_or_default();
            let lc = read_svarint_list(&mut cur).unwrap_or_default();
            let rc = read_svarint_list(&mut cur).unwrap_or_default();
            RawV6Attr::DotDims(lb, rb, lc, rc)
        }
        6 => {
            let fft = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "IFFT",
                2 => "RFFT",
                3 => "IRFFT",
                _ => "FFT",
            };
            RawV6Attr::FftType(fft)
        }
        7 => {
            let off = read_svarint_list(&mut cur).unwrap_or_default();
            let col = read_svarint_list(&mut cur).unwrap_or_default();
            let ob = read_svarint_list(&mut cur).unwrap_or_default();
            let sib = read_svarint_list(&mut cur).unwrap_or_default();
            let sim = read_svarint_list(&mut cur).unwrap_or_default();
            let ivd = read_svarint(&mut cur).unwrap_or(0);
            RawV6Attr::GatherDims(off, col, ob, sib, sim, ivd)
        }
        8 => {
            let p = match decode_mlir_prefix_varint(&mut cur).unwrap_or(0) {
                1 => "HIGH",
                2 => "HIGHEST",
                _ => "DEFAULT",
            };
            RawV6Attr::Precision(p)
        }
        12 => {
            let uwd = read_svarint_list(&mut cur).unwrap_or_default();
            let iwd = read_svarint_list(&mut cur).unwrap_or_default();
            let ib = read_svarint_list(&mut cur).unwrap_or_default();
            let sib = read_svarint_list(&mut cur).unwrap_or_default();
            let sd2o = read_svarint_list(&mut cur).unwrap_or_default();
            let ivd = read_svarint(&mut cur).unwrap_or(0);
            RawV6Attr::ScatterDims(uwd, iwd, ib, sib, sd2o, ivd)
        }
        _ => RawV6Attr::Opaque,
    }
}

/// Decodes a single `builtin`, `vhlo`, `sdy`, or `stablehlo` custom attribute slice from Section `2`.
///
/// # Arguments
///
/// * `dialect` - Dialect name owning the attribute (`"builtin"`, `"vhlo"`, `"sdy"`, `"stablehlo"`).
/// * `slice` - Raw custom-encoded byte slice for one attribute.
/// * `strings` - Decoded Section-0 string table.
#[cfg(test)]
pub(super) fn decode_v6_attr(
    dialect: &str,
    slice: &[u8],
    strings: &[String],
) -> LibTpuResult<RawV6Attr> {
    decode_v6_attr_with_container(dialect, slice, strings, None)
}

/// Decodes a single `builtin`, `vhlo`, `sdy`, or `stablehlo` custom attribute slice from Section `2`,
///
/// carving zero-copy [`AlignedTensorSlab`] sub-views from `container` for `>= 4 KiB` dense constants.
///
/// # Arguments
///
/// * `dialect` - Dialect name owning the attribute (`"builtin"`, `"vhlo"`, `"sdy"`, `"stablehlo"`).
/// * `slice` - Raw custom-encoded byte slice for one attribute.
/// * `strings` - Decoded Section-0 string table.
/// * `container` - Optional `(base_addr, root_slab)` for zero-copy constant sub-views.
#[allow(clippy::too_many_lines)]
pub(super) fn decode_v6_attr_with_container(
    dialect: &str,
    slice: &[u8],
    strings: &[String],
    container: Option<(usize, &AlignedTensorSlab)>,
) -> LibTpuResult<RawV6Attr> {
    let mut cur = slice;
    let Ok(tag) = decode_mlir_prefix_varint(&mut cur) else {
        return Ok(RawV6Attr::Opaque);
    };
    if dialect == "vhlo" {
        return decode_vhlo_attr(tag, cur, strings, container);
    }
    if dialect == "sdy" {
        return Ok(decode_sdy_attr(tag, cur, strings));
    }
    if dialect == "stablehlo" || dialect == "mhlo" {
        return Ok(decode_stablehlo_attr(tag, cur));
    }

    Ok(match tag {
        0 => RawV6Attr::Array(read_uvarint_list(&mut cur).unwrap_or_default()),
        1 => RawV6Attr::Dict(read_dict_pairs(&mut cur).unwrap_or_default()),
        2 | 3 => {
            let sidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::Str(strings.get(sidx).cloned().unwrap_or_default())
        }
        4 => {
            let aidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::SymRefAttrIdx(aidx)
        }
        6 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::TypeRef(tidx)
        }
        7 => RawV6Attr::Unit,
        8 => {
            let _tidx = decode_mlir_prefix_varint(&mut cur).unwrap_or(0);
            let val = read_svarint(&mut cur).unwrap_or(0);
            RawV6Attr::Int(val)
        }
        9 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            #[allow(clippy::cast_sign_loss)]
            let bits = read_svarint(&mut cur).unwrap_or(0) as u64;
            RawV6Attr::FloatBits(tidx, bits)
        }
        16 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let ridx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            RawV6Attr::DenseResourceRef(tidx, ridx)
        }
        17 => {
            let _tidx = decode_mlir_prefix_varint(&mut cur).unwrap_or(0);
            let count =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let blen =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let raw = cur.get(..blen.min(cur.len())).unwrap_or_default().to_vec();
            RawV6Attr::DenseArray(count, raw)
        }
        18 => {
            let tidx =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            let blen =
                usize::try_from(decode_mlir_prefix_varint(&mut cur).unwrap_or(0)).unwrap_or(0);
            if blen >= ZERO_COPY_DENSE_SLAB_MIN_BYTES && cur.len() < blen {
                return Err(LibTpuError::mlir_dense_resource_borrow_error(
                    format!("builtin.dense_elements[ty={tidx}]"),
                    0,
                    blen,
                    cur.len(),
                    String::from("Truncated builtin DenseElementsAttr >= 4 KiB constant payload"),
                ));
            }
            let raw_slice = cur.get(..blen.min(cur.len())).unwrap_or_default();
            if raw_slice.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                RawV6Attr::DenseSlab(tidx, slice_to_zero_copy_slab(raw_slice, container))
            } else {
                RawV6Attr::DenseElements(tidx, raw_slice.to_vec())
            }
        }
        _ => RawV6Attr::Opaque,
    })
}

/// Section 0–8 table decoding, properties, and resource offset parsing for `V6Tables`.
///
mod table_decoder;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::table_decoder::*;
/// Section 4 (`kIR`) operation/region stream decoder and canonical `StableHLO` op emitter.
///
mod ir_op_emitter;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::ir_op_emitter::*;
/// Mosaic/Pallas custom-call lowering, `ML\xefR` v5/v6 container parser, and module renderer.
///
mod mosaic_container;
pub use self::mosaic_container::*;

/// Unit tests for the upstream LLVM MLIR v5/v6 binary bitstream disassembler.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
