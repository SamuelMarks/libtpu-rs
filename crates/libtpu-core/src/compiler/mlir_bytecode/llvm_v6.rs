//! Upstream LLVM MLIR v5/v6 (`MLIR19`+) binary bitstream disassembler into canonical `StableHLO` MLIR.
//!
//! Decodes real `jax` / `jaxlib` (`mlir::writeBytecodeToFile`) `ML\xefR` v5/v6 containers where
//! Section `0` (`kString`) and Section `8` (`kProperties`) appear after Section `4` (`kIR`),
//! Section `3` (`kAttrTypeOffset`) encodes `(byte_len << 1) | has_custom_encoding`, and
//! Section `4` (`kIR`) encodes isolated vs inline region sub-sections.

use super::{MLIR_ALIGNMENT_BYTE, MLIR_BYTECODE_MAGIC, decode_mlir_prefix_varint};
use crate::compiler::ast::{AlignedTensorSlab, ZERO_COPY_DENSE_SLAB_MIN_BYTES};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::DenseResourceBlobOffset;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Decoded upstream `builtin` type entry from Section `2` (`kAttrType`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum RawV6Type {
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
enum RawV6Attr {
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
    /// `stablehlo` dot dimension numbers (`(lhs_batch, rhs_batch, lhs_contract, rhs_contract)`).
    DotDims(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>),
    /// `stablehlo` gather dimension numbers (`(offset_dims, collapsed_slice_dims, operand_batching_dims, start_indices_batching_dims, start_index_map, index_vector_dim)`).
    GatherDims(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, i64),
    /// `stablehlo` scatter dimension numbers (`(update_window_dims, inserted_window_dims, input_batching_dims, scatter_indices_batching_dims, scatter_dims_to_operand_dims, index_vector_dim)`).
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
struct V6OpNode {
    /// Qualified `<dialect>.<mnemonic>` operation name.
    name: String,
    /// Optional Section-2 dictionary attribute index (`mask & 0x01`).
    dict_attr_idx: Option<usize>,
    /// Optional Section-8 property table index.
    prop_idx: Option<usize>,
    /// Result type table indices.
    result_types: Vec<usize>,
    /// Input operand SSA value numbers in the enclosing scope.
    operands: Vec<usize>,
    /// Nested child regions (`Vec<V6Region>`).
    regions: Vec<V6Region>,
}

/// Parsed region containing blocks with typed block arguments and operations.
#[derive(Debug, Clone)]
struct V6Region {
    /// Whether this region is `IsolatedFromAbove` (`nri & 1 != 0` in Section `4`).
    is_isolated: bool,
    /// Block argument type indices for the entry block.
    arg_types: Vec<usize>,
    /// Ordered operations in the entry block.
    ops: Vec<V6OpNode>,
}

/// Complete decoded tables of an LLVM MLIR v5/v6 bytecode container.
struct V6Tables {
    /// Raw decoded Section-2 attributes.
    attrs: Vec<RawV6Attr>,
    /// Raw decoded Section-2 types.
    types: Vec<RawV6Type>,
    /// Decoded Section-8 property varint vectors.
    props: Vec<Vec<u64>>,
}

/// Reads a zigzag-encoded signed 64-bit varint from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
#[allow(clippy::cast_possible_wrap)]
fn read_svarint(cur: &mut &[u8]) -> Option<i64> {
    let raw = decode_mlir_prefix_varint(cur).ok()?;
    Some(((raw >> 1) as i64) ^ -((raw & 1) as i64))
}

/// Reads a length-prefixed list of zigzag signed 64-bit integers from `cur`.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor.
fn read_svarint_list(cur: &mut &[u8]) -> Option<Vec<i64>> {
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
fn read_uvarint_list(cur: &mut &[u8]) -> Option<Vec<usize>> {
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
fn decode_vhlo_v6_type(tag: u64, cur: &mut &[u8]) -> RawV6Type {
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
fn decode_v6_type(dialect: &str, slice: &[u8]) -> RawV6Type {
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

/// Decodes a non-custom (`hasCustomEncoding == 0`) assembly-printed MLIR type slice from Section `2`
/// (such as `builtin` `"f8E4M3FN\0"`, `"f8E5M2\0"`, `"f8E4M3FNUZ\0"`, `"f8E5M2FNUZ\0"`, or `"f8E4M3B11FNUZ\0"`).
///
/// # Arguments
///
/// * `slice` - Raw NUL-terminated assembly text bytes for one type entry.
fn decode_v6_asm_type_fallback(slice: &[u8]) -> RawV6Type {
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
fn read_dict_pairs(cur: &mut &[u8]) -> Option<Vec<(usize, usize)>> {
    let n = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
    let mut pairs = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let k = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
        let v = usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?;
        pairs.push((k, v));
    }
    Some(pairs)
}

/// Carves a zero-copy [`AlignedTensorSlab`] sub-view out of `container` when `sub_slice` lies
/// within `base_addr .. base_addr + root_slab.len()`, or falls back to [`AlignedTensorSlab::from_slice`].
///
/// # Arguments
///
/// * `sub_slice` - Borrowed payload slice inside the MLIR bytecode buffer.
/// * `container` - Optional `(container_base_addr, container_slab)` pair for zero-copy sub-slicing.
fn slice_to_zero_copy_slab(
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
fn decode_vhlo_attr(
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
fn decode_sdy_attr(tag: u64, mut cur: &[u8], strings: &[String]) -> RawV6Attr {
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
fn decode_stablehlo_attr(tag: u64, mut cur: &[u8]) -> RawV6Attr {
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
        5 => {
            let lb = read_svarint_list(&mut cur).unwrap_or_default();
            let rb = read_svarint_list(&mut cur).unwrap_or_default();
            let lc = read_svarint_list(&mut cur).unwrap_or_default();
            let rc = read_svarint_list(&mut cur).unwrap_or_default();
            RawV6Attr::DotDims(lb, rb, lc, rc)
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
fn decode_v6_attr(dialect: &str, slice: &[u8], strings: &[String]) -> LibTpuResult<RawV6Attr> {
    decode_v6_attr_with_container(dialect, slice, strings, None)
}

/// Decodes a single `builtin`, `vhlo`, `sdy`, or `stablehlo` custom attribute slice from Section `2`,
/// carving zero-copy [`AlignedTensorSlab`] sub-views from `container` for `>= 4 KiB` dense constants.
///
/// # Arguments
///
/// * `dialect` - Dialect name owning the attribute (`"builtin"`, `"vhlo"`, `"sdy"`, `"stablehlo"`).
/// * `slice` - Raw custom-encoded byte slice for one attribute.
/// * `strings` - Decoded Section-0 string table.
/// * `container` - Optional `(base_addr, root_slab)` for zero-copy constant sub-views.
fn decode_v6_attr_with_container(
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

impl V6Tables {
    /// Formats a Shardy `SdyTensorSharding` attribute at `sharding_idx` into a canonical GSPMD
    /// `OpSharding` string (`"{replicated}"`, `"{devices=[...]<=[...]}"`, or subgroup-replicated
    /// `"{devices=[...]<=[...]T(...) last_tile_dim_replicate}"`).
    ///
    /// # Arguments
    ///
    /// * `sharding_idx` - Attribute index of a [`RawV6Attr::SdyTensorSharding`] in `self.attrs`.
    fn fmt_sdy_tensor_sharding_as_op_sharding(&self, sharding_idx: usize) -> String {
        let Some(RawV6Attr::SdyTensorSharding(mesh_ref_idx, dim_idxs)) =
            self.attrs.get(sharding_idx)
        else {
            return String::from("{replicated}");
        };
        let mesh_name = match self.attrs.get(*mesh_ref_idx) {
            Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
            _ => "",
        };
        let axis_idxs = self
            .props
            .iter()
            .find_map(|pv| {
                let m_i = usize::try_from(*pv.first()?).ok()?;
                let n_i = usize::try_from(*pv.get(1)?).ok()?;
                if let (Some(RawV6Attr::SdyMesh(axes)), Some(RawV6Attr::Str(nm))) =
                    (self.attrs.get(m_i), self.attrs.get(n_i))
                    && nm == mesh_name
                {
                    return Some(axes.as_slice());
                }
                None
            })
            .unwrap_or(&[]);
        let mesh_axes: Vec<(&str, i64)> = axis_idxs
            .iter()
            .filter_map(|&ma_idx| match self.attrs.get(ma_idx) {
                Some(RawV6Attr::SdyMeshAxis(m_ax, sz)) if *sz > 1 => Some((m_ax.as_str(), *sz)),
                _ => None,
            })
            .collect();
        let mut used_axes: Vec<usize> = Vec::with_capacity(mesh_axes.len());
        let mut factors = Vec::with_capacity(dim_idxs.len() + 1);
        for &d_idx in dim_idxs {
            let mut factor = 1_i64;
            if let Some(RawV6Attr::SdyDimSharding(ax_refs)) = self.attrs.get(d_idx) {
                for &ar_idx in ax_refs {
                    if let Some(RawV6Attr::SdyAxisRef(ax_name)) = self.attrs.get(ar_idx)
                        && let Some((mi, &(_, sz))) = mesh_axes
                            .iter()
                            .enumerate()
                            .find(|&(_, &(m_ax, _))| m_ax == ax_name)
                    {
                        factor = factor.saturating_mul(sz);
                        if !used_axes.contains(&mi) {
                            used_axes.push(mi);
                        }
                    }
                }
            }
            factors.push(factor);
        }
        if factors.iter().all(|&f| f <= 1) {
            return String::from("{replicated}");
        }
        let unused_axes: Vec<usize> = (0..mesh_axes.len())
            .filter(|mi| !used_axes.contains(mi))
            .collect();
        let rep_factor = unused_axes.iter().fold(1_i64, |acc, &mi| {
            acc.saturating_mul(mesh_axes.get(mi).map_or(1, |&(_, sz)| sz))
        });
        let rep_suffix = if rep_factor > 1 {
            factors.push(rep_factor);
            " last_tile_dim_replicate"
        } else {
            ""
        };
        let dims_s = factors
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut ordered_axes = used_axes;
        ordered_axes.extend_from_slice(&unused_axes);
        if ordered_axes.iter().enumerate().any(|(i, &ax)| i != ax) {
            let mesh_s = mesh_axes
                .iter()
                .map(|&(_, sz)| sz.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let perm_s = ordered_axes
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!("{{devices=[{dims_s}]<=[{mesh_s}]T({perm_s}){rep_suffix}}}")
        } else {
            let total: i64 = factors.iter().fold(1_i64, |a, &b| a.saturating_mul(b));
            format!("{{devices=[{dims_s}]<=[{total}]{rep_suffix}}}")
        }
    }

    /// Resolves a `SdyShardingPerValue` attribute at `attr_idx` into per-value `OpSharding` strings.
    ///
    /// # Arguments
    ///
    /// * `attr_idx` - Attribute index in `self.attrs`.
    fn sdy_per_value_op_shardings(&self, attr_idx: usize) -> Vec<String> {
        match self.attrs.get(attr_idx) {
            Some(RawV6Attr::SdyShardingPerValue(sh_idxs)) => sh_idxs
                .iter()
                .map(|&si| self.fmt_sdy_tensor_sharding_as_op_sharding(si))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Formats a collective `replica_groups` attribute (`ReplicaGroupMeshAxesV1Attr` or 2D
    /// `DenseIntElementsV1Attr`) from `prop_vals` or `dict_attr_idx` into canonical
    /// `replica_groups = dense<[[...]]> : tensor<GxMxi64>` syntax.
    ///
    /// # Arguments
    ///
    /// * `prop_vals` - Decoded Section-8 property varint slice for the collective operation.
    /// * `dict_attr_idx` - Optional Section-2 dictionary attribute index on the operation.
    #[allow(clippy::too_many_lines)]
    fn extract_collective_replica_groups_attr(
        &self,
        prop_vals: &[u64],
        dict_attr_idx: Option<usize>,
    ) -> Option<String> {
        let mut candidates = Vec::with_capacity(prop_vals.len() + 2);
        for &pv in prop_vals {
            candidates.push(usize::try_from(pv).unwrap_or(usize::MAX));
            if (pv & 1) != 0 {
                candidates.push(usize::try_from(pv >> 1).unwrap_or(usize::MAX));
            }
        }
        if let Some(di) = dict_attr_idx
            && let Some(vi) = self.dict_get(di, "replica_groups")
        {
            candidates.push(vi);
        }
        for attr_idx in candidates {
            match self.attrs.get(attr_idx) {
                Some(RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx,
                    axes_attr_idx,
                }) => {
                    let mesh_name = match self.attrs.get(*mesh_attr_idx) {
                        Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
                        _ => "",
                    };
                    let axis_idxs = self
                        .props
                        .iter()
                        .find_map(|pv| {
                            let m_i = usize::try_from(*pv.first()?).ok()?;
                            let n_i = usize::try_from(*pv.get(1)?).ok()?;
                            if let (Some(RawV6Attr::SdyMesh(axes)), Some(RawV6Attr::Str(nm))) =
                                (self.attrs.get(m_i), self.attrs.get(n_i))
                                && (mesh_name.is_empty() || nm == mesh_name)
                            {
                                return Some(axes.as_slice());
                            }
                            None
                        })
                        .or_else(|| {
                            self.props.iter().find_map(|pv| {
                                let m_i = usize::try_from(*pv.first()?).ok()?;
                                match self.attrs.get(m_i) {
                                    Some(RawV6Attr::SdyMesh(axes)) => Some(axes.as_slice()),
                                    _ => None,
                                }
                            })
                        })?;
                    let mut mesh_axes = Vec::with_capacity(axis_idxs.len());
                    for &ma_idx in axis_idxs {
                        if let Some(RawV6Attr::SdyMeshAxis(nm, sz)) = self.attrs.get(ma_idx) {
                            let sz_u = usize::try_from((*sz).max(1)).unwrap_or(1);
                            mesh_axes.push((nm.clone(), sz_u));
                        }
                    }
                    let mesh = crate::compiler::ast::SdyMeshAttr {
                        name: String::from(mesh_name),
                        axes: mesh_axes,
                        device_ids: Vec::new(),
                    };
                    let mut target_axes = Vec::new();
                    if let Some(RawV6Attr::Array(items)) = self.attrs.get(*axes_attr_idx) {
                        for &item_idx in items {
                            match self.attrs.get(item_idx) {
                                Some(RawV6Attr::AxisRef { name_attr_idx }) => {
                                    if let Some(RawV6Attr::Str(nm) | RawV6Attr::SymRef(nm)) =
                                        self.attrs.get(*name_attr_idx)
                                    {
                                        target_axes.push(nm.clone());
                                    }
                                }
                                Some(RawV6Attr::SdyAxisRef(nm) | RawV6Attr::Str(nm)) => {
                                    target_axes.push(nm.clone());
                                }
                                _ => {}
                            }
                        }
                    }
                    let groups = crate::compiler::ast::expand_mesh_axes_to_replica_groups(
                        &mesh,
                        &target_axes,
                    );
                    let m_cnt = groups.first().map_or(0, Vec::len);
                    if m_cnt > 0 {
                        let g_cnt = groups.len();
                        let rows: Vec<String> = groups
                            .iter()
                            .map(|grp| {
                                let elems = grp
                                    .iter()
                                    .map(usize::to_string)
                                    .collect::<Vec<_>>()
                                    .join(", ");
                                format!("[{elems}]")
                            })
                            .collect();
                        return Some(format!(
                            "replica_groups = dense<[{}]> : tensor<{g_cnt}x{m_cnt}xi64>",
                            rows.join(", ")
                        ));
                    }
                }
                Some(RawV6Attr::DenseElements(ty_idx, _)) => {
                    if let Some(RawV6Type::Tensor(dims, elem_idx)) = self.types.get(*ty_idx)
                        && dims.len() == 2
                        && matches!(self.types.get(*elem_idx), Some(RawV6Type::Int(_, _)))
                    {
                        let g_cnt =
                            usize::try_from(dims.first().copied().unwrap_or(0)).unwrap_or(0);
                        let m_cnt = usize::try_from(dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
                        let expected = g_cnt.saturating_mul(m_cnt);
                        let vals = self.attr_as_i64_vec(attr_idx);
                        if expected > 0 && vals.len() == expected {
                            let rows: Vec<String> = vals
                                .chunks_exact(m_cnt)
                                .map(|chunk| {
                                    let elems = chunk
                                        .iter()
                                        .map(i64::to_string)
                                        .collect::<Vec<_>>()
                                        .join(", ");
                                    format!("[{elems}]")
                                })
                                .collect();
                            return Some(format!(
                                "replica_groups = dense<[{}]> : tensor<{g_cnt}x{m_cnt}xi64>",
                                rows.join(", ")
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Appends `tf.aliasing_output` and `jax.buffer_donor` attributes from `attrs[d_idx]` into `out_parts`.
    ///
    /// # Arguments
    ///
    /// * `d_idx` - Dictionary attribute index in `self.attrs`.
    /// * `out_parts` - Destination list of formatted argument attribute fragments.
    fn append_arg_donation_attrs(&self, d_idx: usize, out_parts: &mut Vec<String>) {
        let Some(RawV6Attr::Dict(pairs)) = self.attrs.get(d_idx) else {
            return;
        };
        for &(k_i, v_i) in pairs {
            let Some(RawV6Attr::Str(ks)) = self.attrs.get(k_i) else {
                continue;
            };
            if ks == "tf.aliasing_output"
                && let Some(alias_idx) = self.attr_as_i64(v_i)
            {
                out_parts.push(format!("tf.aliasing_output = {alias_idx} : i32"));
            } else if ks == "jax.buffer_donor"
                && matches!(
                    self.attrs.get(v_i),
                    Some(RawV6Attr::Int(v)) if *v != 0
                )
            {
                out_parts.push(String::from("jax.buffer_donor = true"));
            }
        }
    }

    /// Formats `types[idx]` into canonical MLIR type syntax (e.g., `"tensor<2x3xf32>"`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Type index in `self.types`.
    /// * `depth` - Recursion guard depth.
    fn fmt_type(&self, idx: usize, depth: u8) -> String {
        if depth > 8 {
            return String::from("tensor<f32>");
        }
        match self.types.get(idx) {
            Some(RawV6Type::Int(w, sign)) => match sign {
                2 => format!("ui{w}"),
                _ => format!("i{w}"),
            },
            Some(RawV6Type::Index) => String::from("index"),
            Some(RawV6Type::Token) => String::from("!stablehlo.token"),
            Some(RawV6Type::Float(f)) => String::from(*f),
            Some(RawV6Type::Complex(e)) => format!("complex<{}>", self.fmt_type(*e, depth + 1)),
            Some(RawV6Type::Tensor(dims, elem)) => {
                let el = self.fmt_type(*elem, depth + 1);
                if dims.is_empty() {
                    format!("tensor<{el}>")
                } else {
                    let ds: Vec<String> = dims
                        .iter()
                        .map(|&d| {
                            if d < 0 {
                                String::from("?")
                            } else {
                                d.to_string()
                            }
                        })
                        .collect();
                    format!("tensor<{}x{el}>", ds.join("x"))
                }
            }
            Some(RawV6Type::Tuple(elems)) => {
                let inner: Vec<String> =
                    elems.iter().map(|&e| self.fmt_type(e, depth + 1)).collect();
                format!("tuple<{}>", inner.join(", "))
            }
            Some(RawV6Type::Func(ins, outs)) => {
                let i_s: Vec<String> = ins.iter().map(|&t| self.fmt_type(t, depth + 1)).collect();
                let o_s: Vec<String> = outs.iter().map(|&t| self.fmt_type(t, depth + 1)).collect();
                format!("({}) -> ({})", i_s.join(", "), o_s.join(", "))
            }
            None => String::from("f32"),
        }
    }

    /// Extracts a list of `i64` values from `attrs[idx]` (`DenseArray` or `DenseElements` or `Array`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    fn attr_as_i64_vec(&self, idx: usize) -> Vec<i64> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::DenseArray(count, raw)) => {
                if *count == 0 {
                    return Vec::new();
                }
                if raw.len() >= count.saturating_mul(8) {
                    raw.chunks_exact(8)
                        .take(*count)
                        .map(|c| {
                            let mut b = [0_u8; 8];
                            b.copy_from_slice(c);
                            i64::from_le_bytes(b)
                        })
                        .collect()
                } else if raw.len() >= count.saturating_mul(4) {
                    raw.chunks_exact(4)
                        .take(*count)
                        .map(|c| {
                            let mut b = [0_u8; 4];
                            b.copy_from_slice(c);
                            i64::from(i32::from_le_bytes(b))
                        })
                        .collect()
                } else {
                    raw.iter().take(*count).map(|&b| i64::from(b)).collect()
                }
            }
            Some(RawV6Attr::DenseElements(ty_idx, raw)) => {
                let (dims, elem_ty) = match self.types.get(*ty_idx) {
                    Some(RawV6Type::Tensor(ds, e)) => (ds.as_slice(), self.types.get(*e)),
                    other => (&[][..], other),
                };
                let num_elems = dims.iter().fold(1_usize, |acc, &d| {
                    acc.saturating_mul(usize::try_from(d.max(0)).unwrap_or(0))
                });
                let vals: Vec<i64> = match elem_ty {
                    Some(RawV6Type::Int(32, _)) => raw
                        .chunks_exact(4)
                        .map(|c| {
                            let mut b = [0_u8; 4];
                            b.copy_from_slice(c);
                            i64::from(i32::from_le_bytes(b))
                        })
                        .collect(),
                    _ => raw
                        .chunks_exact(8)
                        .map(|c| {
                            let mut b = [0_u8; 8];
                            b.copy_from_slice(c);
                            i64::from_le_bytes(b)
                        })
                        .collect(),
                };
                if vals.len() == 1 && num_elems > 1 {
                    vec![vals.first().copied().unwrap_or(0); num_elems]
                } else if num_elems == 0 {
                    Vec::new()
                } else {
                    vals
                }
            }
            Some(RawV6Attr::Array(items)) => items
                .iter()
                .filter_map(|&i| match self.attrs.get(i) {
                    Some(RawV6Attr::Int(v)) => Some(*v),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Extracts a scalar `i64` from `attrs[idx]`.
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    fn attr_as_i64(&self, idx: usize) -> Option<i64> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::Int(v) | RawV6Attr::Channel(v)) => Some(*v),
            _ => None,
        }
    }

    /// Extracts a `Vec<i64>` from a Section-8 property varint (supporting both direct indices and
    /// `(attr_idx << 1) | 1` optional attribute encodings).
    ///
    /// # Arguments
    ///
    /// * `pv` - Raw property varint value.
    fn prop_i64_vec(&self, pv: u64) -> Vec<i64> {
        let direct = usize::try_from(pv)
            .ok()
            .map(|idx| self.attr_as_i64_vec(idx))
            .unwrap_or_default();
        if !direct.is_empty() {
            return direct;
        }
        if (pv & 1) != 0 {
            return usize::try_from(pv >> 1)
                .ok()
                .map(|idx| self.attr_as_i64_vec(idx))
                .unwrap_or_default();
        }
        Vec::new()
    }

    /// Extracts an `i64` scalar from a Section-8 property varint (supporting both direct indices and
    /// `(attr_idx << 1) | 1` optional attribute encodings).
    ///
    /// # Arguments
    ///
    /// * `pv` - Raw property varint value.
    fn prop_i64(&self, pv: u64) -> Option<i64> {
        if let Some(v) = usize::try_from(pv)
            .ok()
            .and_then(|idx| self.attr_as_i64(idx))
        {
            return Some(v);
        }
        if (pv & 1) != 0 {
            return usize::try_from(pv >> 1)
                .ok()
                .and_then(|idx| self.attr_as_i64(idx));
        }
        None
    }

    /// Looks up `key` inside a `DictionaryAttr` at `dict_idx`, returning the value's attribute index.
    ///
    /// # Arguments
    ///
    /// * `dict_idx` - Dictionary attribute index in `self.attrs`.
    /// * `key` - Attribute key name to search for.
    fn dict_get(&self, dict_idx: usize, key: &str) -> Option<usize> {
        let RawV6Attr::Dict(pairs) = self.attrs.get(dict_idx)? else {
            return None;
        };
        for &(k_idx, v_idx) in pairs {
            if let Some(RawV6Attr::Str(s)) = self.attrs.get(k_idx)
                && s == key
            {
                return Some(v_idx);
            }
        }
        None
    }

    /// Extracts a list of `StableHLO` precision mnemonics (`"DEFAULT"`, `"HIGH"`, `"HIGHEST"`)
    /// from `attrs[idx]` (`RawV6Attr::Precision` or `RawV6Attr::Array` of `RawV6Attr::Precision`).
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    fn attr_as_precision_vec(&self, idx: usize) -> Vec<&'static str> {
        match self.attrs.get(idx) {
            Some(RawV6Attr::Precision(p)) => vec![*p],
            Some(RawV6Attr::Array(items)) if !items.is_empty() => {
                let precs: Vec<&'static str> = items
                    .iter()
                    .filter_map(|&i| match self.attrs.get(i) {
                        Some(RawV6Attr::Precision(p)) => Some(*p),
                        _ => None,
                    })
                    .collect();
                if precs.len() == items.len() {
                    precs
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    }

    /// Extracts non-`DEFAULT` contraction precision mnemonics from `prop_vals` or `dict_attr_idx`.
    ///
    /// # Arguments
    ///
    /// * `prop_vals` - Decoded Section-8 property varint slice for the operation.
    /// * `optional_slots` - Property positions using `(attr_idx << 1) | 1` optional encoding.
    /// * `direct_slots` - Property positions using direct `attr_idx` encoding.
    /// * `dict_attr_idx` - Optional Section-2 dictionary attribute index on the operation.
    fn extract_precision_config(
        &self,
        prop_vals: &[u64],
        optional_slots: &[usize],
        direct_slots: &[usize],
        dict_attr_idx: Option<usize>,
    ) -> Vec<&'static str> {
        for &slot in direct_slots {
            if let Some(idx) = prop_vals.get(slot).and_then(|&pv| usize::try_from(pv).ok()) {
                let v = self.attr_as_precision_vec(idx);
                if !v.is_empty() {
                    return v;
                }
            }
        }
        for &slot in optional_slots {
            if let Some(&pv) = prop_vals.get(slot)
                && (pv & 1) != 0
            {
                let idx = usize::try_from(pv >> 1).unwrap_or(usize::MAX);
                let v = self.attr_as_precision_vec(idx);
                if !v.is_empty() {
                    return v;
                }
            }
        }
        if let Some(di) = dict_attr_idx
            && let Some(vi) = self
                .dict_get(di, "precision_config")
                .or_else(|| self.dict_get(di, "precision"))
        {
            return self.attr_as_precision_vec(vi);
        }
        Vec::new()
    }

    /// Formats a `DenseElementsAttr` or `DenseSlab` (`attrs[idx]`) into canonical `dense<...>` or
    /// zero-copy `dense_resource<__libtpu_slab_N> : tensor<...>` syntax.
    ///
    /// # Arguments
    ///
    /// * `idx` - Attribute index in `self.attrs`.
    fn fmt_dense_elements(&self, idx: usize) -> Option<(String, String)> {
        match self.attrs.get(idx)? {
            RawV6Attr::DenseElements(ty_idx, raw) => {
                let (lit, ty) = self.fmt_dense_payload(*ty_idx, raw);
                Some((format!("dense<{lit}>"), ty))
            }
            RawV6Attr::DenseSlab(ty_idx, slab) => {
                let ty = self.fmt_type(*ty_idx, 0);
                let num_elems = match self.types.get(*ty_idx) {
                    Some(RawV6Type::Tensor(d, _)) => d.iter().fold(1_usize, |acc, &x| {
                        acc.saturating_mul(usize::try_from(x.max(1)).unwrap_or(1))
                    }),
                    _ => 1,
                };
                if num_elems > 1 && slab.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    Some((format!("dense_resource<__libtpu_slab_{idx}>"), ty))
                } else {
                    let (lit, ty_str) = self.fmt_dense_payload(*ty_idx, slab.as_slice());
                    Some((format!("dense<{lit}>"), ty_str))
                }
            }
            _ => None,
        }
    }

    /// Formats a `(ty_idx, raw)` dense tensor payload into `(literal_text, tensor_type_text)`.
    ///
    /// # Arguments
    ///
    /// * `ty_idx` - Shaped type index in `self.types`.
    /// * `raw` - Raw little-endian element payload bytes.
    fn fmt_dense_payload(&self, ty_idx: usize, raw: &[u8]) -> (String, String) {
        let ty_str = self.fmt_type(ty_idx, 0);
        let (dims, elem_idx) = match self.types.get(ty_idx) {
            Some(RawV6Type::Tensor(d, e)) => (d.as_slice(), *e),
            _ => (&[][..], 0),
        };
        let num_elems: usize = dims.iter().fold(1_usize, |acc, &d| {
            acc.saturating_mul(usize::try_from(d.max(1)).unwrap_or(1))
        });
        let lit_str = match self.types.get(elem_idx) {
            Some(RawV6Type::Float(fk)) => Self::fmt_dense_float_lit(fk, raw, num_elems),
            Some(RawV6Type::Int(w, sign)) => Self::fmt_dense_int_lit(*w, *sign, raw, num_elems),
            Some(RawV6Type::Index) => Self::fmt_dense_int_lit(64, 0, raw, num_elems),
            _ => String::from("0.0"),
        };
        (lit_str, ty_str)
    }

    /// Formats a dense floating-point payload (`bf16`, `f16`, `f32`, `f64`) into MLIR literal text.
    ///
    /// # Arguments
    ///
    /// * `fk` - Floating-point width mnemonic.
    /// * `raw` - Raw little-endian payload bytes.
    /// * `num_elems` - Logical tensor element count.
    fn fmt_dense_float_lit(fk: &str, raw: &[u8], num_elems: usize) -> String {
        let fmt_f32 = |v: f32| -> String {
            if v.is_nan() {
                String::from("0x7FC00000")
            } else if v == f32::INFINITY {
                String::from("0x7F800000")
            } else if v == f32::NEG_INFINITY {
                String::from("0xFF800000")
            } else {
                format!("{v:.8e}")
            }
        };
        let vals: Vec<String> = match fk {
            "bf16" => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    fmt_f32(f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                })
                .collect(),
            "f16" => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    fmt_f32(half::f16::from_le_bytes(b).to_f32())
                })
                .collect(),
            "f64" => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    let v = f64::from_le_bytes(b);
                    if v.is_nan() {
                        String::from("0x7FC00000")
                    } else if v == f64::INFINITY {
                        String::from("0x7F800000")
                    } else if v == f64::NEG_INFINITY {
                        String::from("0xFF800000")
                    } else {
                        format!("{v:.12e}")
                    }
                })
                .collect(),
            _ => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    fmt_f32(f32::from_le_bytes(b))
                })
                .collect(),
        };
        if vals.len() <= 1 || num_elems <= 1 {
            vals.first().cloned().unwrap_or_else(|| String::from("0.0"))
        } else {
            format!("[{}]", vals.join(", "))
        }
    }

    /// Formats a dense integer payload (`i1`, `i8`/`ui8`, `i16`/`ui16`, `i32`/`ui32`, `i64`/`ui64`) into MLIR literal text.
    ///
    /// # Arguments
    ///
    /// * `width` - Integer bit width.
    /// * `sign` - Signedness tag (`2` for unsigned `ui*`).
    /// * `raw` - Raw little-endian payload bytes.
    /// * `num_elems` - Logical tensor element count.
    fn fmt_dense_int_lit(width: u32, sign: u8, raw: &[u8], num_elems: usize) -> String {
        if width == 1 {
            let b0 = raw.first().copied().unwrap_or(0) & 1;
            return if b0 != 0 {
                String::from("true")
            } else {
                String::from("false")
            };
        }
        let vals: Vec<String> = match width {
            8 => raw
                .iter()
                .map(|&b| {
                    if sign == 2 {
                        b.to_string()
                    } else {
                        #[allow(clippy::cast_possible_wrap)]
                        let s = b as i8;
                        s.to_string()
                    }
                })
                .collect(),
            16 => raw
                .chunks_exact(2)
                .map(|c| {
                    let mut b = [0_u8; 2];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u16::from_le_bytes(b).to_string()
                    } else {
                        i16::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
            32 => raw
                .chunks_exact(4)
                .map(|c| {
                    let mut b = [0_u8; 4];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u32::from_le_bytes(b).to_string()
                    } else {
                        i32::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
            _ => raw
                .chunks_exact(8)
                .map(|c| {
                    let mut b = [0_u8; 8];
                    b.copy_from_slice(c);
                    if sign == 2 {
                        u64::from_le_bytes(b).to_string()
                    } else {
                        i64::from_le_bytes(b).to_string()
                    }
                })
                .collect(),
        };
        if vals.len() <= 1 || num_elems <= 1 {
            vals.first().cloned().unwrap_or_else(|| String::from("0"))
        } else {
            format!("[{}]", vals.join(", "))
        }
    }
}

/// Skips an upstream LLVM MLIR `ver >= 3` `UseListOrders` payload for `num_values` SSA definitions.
///
/// # Arguments
///
/// * `cur` - Mutable byte slice cursor inside Section `4` (`kIR`).
/// * `num_values` - Number of results or block arguments defined at this site.
fn skip_use_list_orders(cur: &mut &[u8], num_values: usize) -> Option<()> {
    if num_values == 0 {
        return Some(());
    }
    let num_entries = if num_values > 1 {
        usize::try_from(decode_mlir_prefix_varint(cur).ok()?).ok()?
    } else {
        1
    };
    for _ in 0..num_entries {
        if num_values > 1 {
            let _val_idx = decode_mlir_prefix_varint(cur).ok()?;
        }
        let desc = decode_mlir_prefix_varint(cur).ok()?;
        let count = usize::try_from(desc >> 1).ok()?;
        for _ in 0..count {
            let _ = decode_mlir_prefix_varint(cur).ok()?;
        }
    }
    Some(())
}

/// Parses an operation node from `buf` at `pos` inside Section `4` (`kIR`).
///
/// # Arguments
///
/// * `buf` - Section-4 byte buffer.
/// * `pos` - Current byte offset in `buf`.
/// * `ops` - Registered operation table from Section `1`.
/// * `ver` - MLIR bytecode container version (`0..=6`).
fn parse_ir_op(buf: &[u8], mut pos: usize, ops: &[String], ver: u64) -> Option<(usize, V6OpNode)> {
    let mut cur = buf.get(pos..)?;
    let op_id = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
    let (&mask, rest) = cur.split_first()?;
    cur = rest;
    let _loc_idx = decode_mlir_prefix_varint(&mut cur).ok()?;
    let dict_attr_idx = if (mask & 0x01) != 0 {
        Some(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?)
    } else {
        None
    };
    let prop_idx = if ver >= 5 && (mask & 0x40) != 0 {
        Some(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?)
    } else {
        None
    };
    let result_types = if (mask & 0x02) != 0 {
        let nr = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        let mut rts = Vec::with_capacity(nr.min(32));
        for _ in 0..nr {
            rts.push(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?);
        }
        rts
    } else {
        Vec::new()
    };
    let operands = if (mask & 0x04) != 0 {
        let no = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        let mut ops_in = Vec::with_capacity(no.min(32));
        for _ in 0..no {
            ops_in.push(usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?);
        }
        ops_in
    } else {
        Vec::new()
    };
    if (mask & 0x08) != 0 {
        let ns = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
        for _ in 0..ns {
            let _ = decode_mlir_prefix_varint(&mut cur).ok()?;
        }
    }
    if ver >= 3 && (mask & 0x20) != 0 {
        skip_use_list_orders(&mut cur, result_types.len())?;
    }
    pos = buf.len().saturating_sub(cur.len());
    let mut regions = Vec::new();
    if (mask & 0x10) != 0 {
        let mut rcur = buf.get(pos..)?;
        let nri = decode_mlir_prefix_varint(&mut rcur).ok()?;
        let n_reg = usize::try_from(nri >> 1).ok()?;
        let is_iso = (nri & 1) != 0;
        pos = buf.len().saturating_sub(rcur.len());
        if ver >= 5 && is_iso && buf.get(pos) == Some(&4) {
            let mut sub_cur = buf.get(pos + 1..)?;
            let rlen = usize::try_from(decode_mlir_prefix_varint(&mut sub_cur).ok()?).ok()?;
            let sub_start = buf.len().saturating_sub(sub_cur.len());
            let sub_slice = buf.get(sub_start..sub_start.saturating_add(rlen))?;
            pos = sub_start.saturating_add(rlen);
            let mut rp = 0_usize;
            for _ in 0..n_reg {
                let (next_rp, reg) = parse_ir_region(sub_slice, rp, ops, ver, is_iso)?;
                rp = next_rp;
                regions.push(reg);
            }
        } else {
            for _ in 0..n_reg {
                let (next_p, reg) = parse_ir_region(buf, pos, ops, ver, is_iso)?;
                pos = next_p;
                regions.push(reg);
            }
        }
    }
    let name = ops
        .get(op_id)
        .cloned()
        .unwrap_or_else(|| String::from("stablehlo.identity"));
    Some((
        pos,
        V6OpNode {
            name,
            dict_attr_idx,
            prop_idx,
            result_types,
            operands,
            regions,
        },
    ))
}

/// Parses a region (`num_blocks`, `num_values`, block arguments, and block ops) from `buf` at `pos`.
///
/// # Arguments
///
/// * `buf` - Byte slice containing the region stream.
/// * `pos` - Current byte offset in `buf`.
/// * `ops` - Registered operation table from Section `1`.
/// * `ver` - MLIR bytecode container version (`0..=6`).
/// * `is_isolated` - Whether the enclosing operation marked this region `IsolatedFromAbove`.
fn parse_ir_region(
    buf: &[u8],
    mut pos: usize,
    ops: &[String],
    ver: u64,
    is_isolated: bool,
) -> Option<(usize, V6Region)> {
    let mut cur = buf.get(pos..)?;
    let nb = usize::try_from(decode_mlir_prefix_varint(&mut cur).ok()?).ok()?;
    if nb == 0 {
        return Some((
            buf.len().saturating_sub(cur.len()),
            V6Region {
                is_isolated,
                arg_types: Vec::new(),
                ops: Vec::new(),
            },
        ));
    }
    let _nv = decode_mlir_prefix_varint(&mut cur).ok()?;
    pos = buf.len().saturating_sub(cur.len());
    let mut arg_types = Vec::new();
    let mut block_ops = Vec::new();
    for b_idx in 0..nb {
        let mut bcur = buf.get(pos..)?;
        let oh = decode_mlir_prefix_varint(&mut bcur).ok()?;
        let nops = usize::try_from(oh >> 1).ok()?;
        let has_args = (oh & 1) != 0;
        if has_args {
            let na = usize::try_from(decode_mlir_prefix_varint(&mut bcur).ok()?).ok()?;
            for _ in 0..na {
                if ver >= 3 {
                    let tl = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    if b_idx == 0 {
                        arg_types.push(usize::try_from(tl >> 1).unwrap_or(0));
                    }
                    if (tl & 1) != 0 {
                        let _ = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    }
                } else {
                    let ty = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    let _loc = decode_mlir_prefix_varint(&mut bcur).ok()?;
                    if b_idx == 0 {
                        arg_types.push(usize::try_from(ty).unwrap_or(0));
                    }
                }
            }
            if ver >= 3 {
                let (&u_flag, after_u) = bcur.split_first()?;
                bcur = after_u;
                if u_flag != 0 {
                    skip_use_list_orders(&mut bcur, na)?;
                }
            }
        }
        pos = buf.len().saturating_sub(bcur.len());
        for _ in 0..nops {
            let (next_p, op_node) = parse_ir_op(buf, pos, ops, ver)?;
            pos = next_p;
            if b_idx == 0 {
                block_ops.push(op_node);
            }
        }
    }
    Some((
        pos,
        V6Region {
            is_isolated,
            arg_types,
            ops: block_ops,
        },
    ))
}

/// Formats an operation inside a function or nested region into canonical `StableHLO` MLIR text.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `res_lhs` - Pre-assigned SSA result prefix (`""`, `"%r0 = "`, or `"%r0:4 = "`).
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Complete SSA value ID -> textual name table for the enclosing block.
/// * `next_tmp` - Mutable counter generating unique SSA result names.
/// * `indent` - Leading indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_lines)]
#[cfg(test)]
fn emit_v6_op(
    op: &V6OpNode,
    res_lhs: &str,
    tables: &V6Tables,
    ssa_names: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let empty_consumed = std::collections::BTreeSet::new();
    emit_v6_op_with_consumers(
        op,
        res_lhs,
        tables,
        ssa_names,
        &empty_consumed,
        next_tmp,
        indent,
        out,
    );
}

/// Emits a single [`V6OpNode`] as textual `StableHLO` / `func` / `sdy` MLIR, tracking which
/// enclosing-block SSA names are consumed by subsequent in-graph operations.
///
/// # Arguments
///
/// * `op` - Parsed [`V6OpNode`].
/// * `res_lhs` - Pre-assigned SSA result prefix (`""`, `"%r0 = "`, `"%r0:4 = "`, or `"%mc_out0"`).
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Complete SSA value ID -> textual name table for the enclosing block.
/// * `in_graph_consumed` - Set of SSA names consumed by non-return, non-cast operations in the enclosing block.
/// * `next_tmp` - Mutable counter generating unique SSA result names.
/// * `indent` - Leading indentation spaces.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_v6_op_with_consumers(
    op: &V6OpNode,
    res_lhs: &str,
    tables: &V6Tables,
    ssa_names: &[String],
    in_graph_consumed: &std::collections::BTreeSet<&str>,
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let pad = " ".repeat(indent);
    let opnd_strs: Vec<String> = op
        .operands
        .iter()
        .map(|&id| {
            ssa_names
                .get(id)
                .cloned()
                .unwrap_or_else(|| format!("%v{id}"))
        })
        .collect();
    let prop_vals: &[u64] = op
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .map_or(&[], Vec::as_slice);
    let res_tys: Vec<String> = op
        .result_types
        .iter()
        .map(|&ti| tables.fmt_type(ti, 0))
        .collect();

    match op.name.as_str() {
        "func.return" | "stablehlo.return" => {
            if opnd_strs.is_empty() {
                let _ = writeln!(out, "{pad}{}", op.name);
            } else {
                let _ = writeln!(out, "{pad}{} {}", op.name, opnd_strs.join(", "));
            }
        }
        "stablehlo.constant" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let (dense_s, ty_s) = tables.fmt_dense_elements(aidx).unwrap_or_else(|| {
                (
                    String::from("dense<0.0>"),
                    res_tys
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("tensor<f32>")),
                )
            });
            let _ = writeln!(out, "{pad}{res_lhs}stablehlo.constant {dense_s} : {ty_s}");
        }
        "stablehlo.dot_general" => {
            let (lb, rb, lc, rc) = if prop_vals.len() >= 5 {
                // VHLO `dot_general_v2` (12 alphabetical ODS properties): [2, 4, 8, 10]
                // VHLO `dot_general_v1` (5 alphabetical ODS properties):  [0, 1, 3, 4]
                let slots = if prop_vals.len() >= 12 {
                    [2_usize, 4, 8, 10]
                } else {
                    [0_usize, 1, 3, 4]
                };
                let fetch_dims = |pos: usize| -> Vec<i64> {
                    let s_idx = slots.get(pos).copied().unwrap_or(0);
                    let a_idx =
                        usize::try_from(prop_vals.get(s_idx).copied().unwrap_or(0)).unwrap_or(0);
                    tables.attr_as_i64_vec(a_idx)
                };
                (fetch_dims(0), fetch_dims(2), fetch_dims(1), fetch_dims(3))
            } else {
                prop_vals
                    .iter()
                    .find_map(|&pv| {
                        let d_idx = usize::try_from(pv).unwrap_or(usize::MAX);
                        match tables.attrs.get(d_idx) {
                            Some(RawV6Attr::DotDims(a, b, c, d)) => {
                                Some((a.clone(), b.clone(), c.clone(), d.clone()))
                            }
                            _ => None,
                        }
                    })
                    .unwrap_or_else(|| (Vec::new(), Vec::new(), vec![1], vec![0]))
            };
            let precs = if prop_vals.len() >= 12 {
                tables.extract_precision_config(prop_vals, &[], &[7], op.dict_attr_idx)
            } else if prop_vals.len() >= 5 {
                tables.extract_precision_config(prop_vals, &[], &[2], op.dict_attr_idx)
            } else {
                tables.extract_precision_config(prop_vals, &[1, 2], &[1, 2], op.dict_attr_idx)
            };
            let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
                format!(", precision = [{}]", precs.join(", "))
            } else {
                String::new()
            };
            let fmt_list = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.dot_general {}, {}, #stablehlo.dot<lhs_batching_dimensions = [{}], rhs_batching_dimensions = [{}], lhs_contracting_dimensions = [{}], rhs_contracting_dimensions = [{}]>{prec_suffix} : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg1", String::as_str),
                fmt_list(&lb),
                fmt_list(&rb),
                fmt_list(&lc),
                fmt_list(&rc),
            );
        }
        "stablehlo.broadcast" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let lead_count = tables.attr_as_i64_vec(aidx).len();
            let out_rank = op
                .result_types
                .first()
                .and_then(|&ti| match tables.types.get(ti) {
                    Some(RawV6Type::Tensor(d, _)) => Some(d.len()),
                    _ => None,
                })
                .unwrap_or(lead_count);
            let ds = (lead_count..out_rank)
                .map(|idx| idx.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.broadcast_in_dim {}, dims = [{ds}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.broadcast_in_dim" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let dims = tables.attr_as_i64_vec(aidx);
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.broadcast_in_dim {}, dims = [{ds}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.transpose" => {
            let aidx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let perm = tables.attr_as_i64_vec(aidx);
            let ps = perm
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.transpose {}, dims = [{ps}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.slice" => {
            // MLIR ODS alphabetical property order: [limit_indices, start_indices, strides].
            let limit_attr_idx =
                usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let start_attr_idx =
                usize::try_from(prop_vals.get(1).copied().unwrap_or(0)).unwrap_or(0);
            let stride_attr_idx =
                usize::try_from(prop_vals.get(2).copied().unwrap_or(0)).unwrap_or(0);
            let starts = tables.attr_as_i64_vec(start_attr_idx);
            let limits = tables.attr_as_i64_vec(limit_attr_idx);
            let strides = tables.attr_as_i64_vec(stride_attr_idx);
            let specs: Vec<String> = (0..starts.len())
                .map(|i| {
                    let a = starts.get(i).copied().unwrap_or(0);
                    let b = limits.get(i).copied().unwrap_or(1);
                    let c = strides.get(i).copied().unwrap_or(1);
                    format!("{a}:{b}:{c}")
                })
                .collect();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.slice {} [{}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                specs.join(", "),
            );
        }
        "stablehlo.dynamic_slice" => {
            let sz_idx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let sizes = tables.attr_as_i64_vec(sz_idx);
            let ss = sizes
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.dynamic_slice {}, sizes = [{ss}] : () -> {rty}",
                opnd_strs.join(", "),
            );
        }
        "stablehlo.compare" => {
            // ODS props = [compare_type(optional), comparison_direction]: scan for `CmpDir`.
            let dir = prop_vals
                .iter()
                .find_map(|&pv| {
                    let direct = usize::try_from(pv).ok().and_then(|i| tables.attrs.get(i));
                    let shifted = if (pv & 1) != 0 {
                        usize::try_from(pv >> 1)
                            .ok()
                            .and_then(|i| tables.attrs.get(i))
                    } else {
                        None
                    };
                    match direct.or(shifted) {
                        Some(RawV6Attr::CmpDir(d)) => Some(*d),
                        _ => None,
                    }
                })
                .unwrap_or("EQ");
            let rty = res_tys.first().map_or("tensor<i1>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.compare {dir}, {}, {} : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.iota" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(0);
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.iota"() {{iota_dimension = {dim} : i64}} : () -> {rty}"#,
            );
        }
        "stablehlo.concatenate" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(0);
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.concatenate"({}) {{dimension = {dim} : i64}} : () -> {rty}"#,
                opnd_strs.join(", "),
            );
        }
        "stablehlo.pad" => {
            // ODS alphabetical order: [edge_padding_high, edge_padding_low, interior_padding]
            let high = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let low = prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let inter = prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.pad"({}, {}) {{edge_padding_low = array<i64: {}>, edge_padding_high = array<i64: {}>, interior_padding = array<i64: {}>}} : () -> {rty}"#,
                opnd_strs.first().map_or("%arg0", String::as_str),
                opnd_strs.get(1).map_or("%arg0", String::as_str),
                fmt_v(&low),
                fmt_v(&high),
                fmt_v(&inter),
            );
        }
        "stablehlo.reverse" => {
            let dims = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.reverse"({}) {{dimensions = array<i64: {ds}>}} : () -> {rty}"#,
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.reduce_window" => {
            // ODS alphabetical order: [base_dilations(opt), padding(opt), window_dilations(opt), window_dimensions, window_strides(opt)]
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let b_dil = prop_vals
                .first()
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let pad_flat = prop_vals
                .get(1)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_dil = prop_vals
                .get(2)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_dims = prop_vals
                .get(3)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let w_strides = prop_vals
                .get(4)
                .map_or_else(Vec::new, |&pv| tables.prop_i64_vec(pv));
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let mut attr_parts = Vec::new();
            if !w_dims.is_empty() {
                attr_parts.push(format!(
                    "window_dimensions = array<i64: {}>",
                    fmt_v(&w_dims)
                ));
            }
            if !w_strides.is_empty() {
                attr_parts.push(format!(
                    "window_strides = array<i64: {}>",
                    fmt_v(&w_strides)
                ));
            }
            if !pad_flat.is_empty() {
                attr_parts.push(format!("padding = array<i64: {}>", fmt_v(&pad_flat)));
            }
            if !b_dil.is_empty() {
                attr_parts.push(format!("lhs_dilation = array<i64: {}>", fmt_v(&b_dil)));
            }
            if !w_dil.is_empty() {
                attr_parts.push(format!("rhs_dilation = array<i64: {}>", fmt_v(&w_dil)));
            }
            let attr_str = if attr_parts.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attr_parts.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.reduce_window"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(reg) = op.regions.first() {
                emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}){attr_str} : () -> {rty}");
        }
        "stablehlo.scatter" => {
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let mut sdn_opt = None;
            for &pv in prop_vals {
                let idx = usize::try_from(pv).unwrap_or(usize::MAX);
                if let Some(RawV6Attr::ScatterDims(uwd, iwd, ib, sib, sd2o, ivd)) =
                    tables.attrs.get(idx)
                {
                    sdn_opt = Some((
                        uwd.clone(),
                        iwd.clone(),
                        ib.clone(),
                        sib.clone(),
                        sd2o.clone(),
                        *ivd,
                    ));
                    break;
                }
            }
            if sdn_opt.is_none() && prop_vals.len() >= 8 {
                // VHLO `scatter_v1` / `scatter_v2` 8 flattened properties:
                // [0]=index_vector_dim, [1]=indices_are_sorted, [2]=input_batching_dims,
                // [3]=inserted_window_dims, [4]=scatter_dims_to_operand_dims,
                // [5]=scatter_indices_batching_dims, [6]=unique_indices, [7]=update_window_dims
                let ivd = prop_vals
                    .first()
                    .and_then(|&v| tables.prop_i64(v))
                    .unwrap_or(0);
                let ib = prop_vals
                    .get(2)
                    .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
                let iwd = prop_vals
                    .get(3)
                    .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
                let sd2o = prop_vals
                    .get(4)
                    .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
                let sib = prop_vals
                    .get(5)
                    .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
                let uwd = prop_vals
                    .get(7)
                    .map_or_else(Vec::new, |&v| tables.prop_i64_vec(v));
                sdn_opt = Some((uwd, iwd, ib, sib, sd2o, ivd));
            }
            let attr_str = if let Some((uwd, iwd, ib, sib, sd2o, ivd)) = sdn_opt {
                format!(
                    " {{update_window_dims = array<i64: {}>, inserted_window_dims = array<i64: {}>, input_batching_dims = array<i64: {}>, scatter_indices_batching_dims = array<i64: {}>, scatter_dims_to_operand_dims = array<i64: {}>, index_vector_dim = {ivd} : i64}}",
                    fmt_v(&uwd),
                    fmt_v(&iwd),
                    fmt_v(&ib),
                    fmt_v(&sib),
                    fmt_v(&sd2o),
                )
            } else {
                String::new()
            };
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.scatter"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(reg) = op.regions.first() {
                emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}){attr_str} : () -> {rty}");
        }
        "stablehlo.gather" => {
            let fmt_v = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let mut gdn_opt = None;
            let mut slice_sizes = Vec::new();
            for &pv in prop_vals {
                let idx = usize::try_from(pv).unwrap_or(usize::MAX);
                match tables.attrs.get(idx) {
                    Some(RawV6Attr::GatherDims(off, col, ob, sib, sim, ivd)) => {
                        gdn_opt = Some((
                            off.clone(),
                            col.clone(),
                            ob.clone(),
                            sib.clone(),
                            sim.clone(),
                            *ivd,
                        ));
                    }
                    Some(RawV6Attr::DenseArray(..) | RawV6Attr::DenseElements(..)) => {
                        slice_sizes = tables.attr_as_i64_vec(idx);
                    }
                    _ => {}
                }
            }
            if gdn_opt.is_none() && prop_vals.len() >= 8 {
                let p_idx =
                    |i: usize| usize::try_from(prop_vals.get(i).copied().unwrap_or(0)).unwrap_or(0);
                let col = tables.attr_as_i64_vec(p_idx(0));
                let ivd = tables.attr_as_i64(p_idx(1)).unwrap_or(0);
                let off = tables.attr_as_i64_vec(p_idx(3));
                let ob = tables.attr_as_i64_vec(p_idx(4));
                slice_sizes = tables.attr_as_i64_vec(p_idx(5));
                let sim = tables.attr_as_i64_vec(p_idx(6));
                let sib = tables.attr_as_i64_vec(p_idx(7));
                gdn_opt = Some((off, col, ob, sib, sim, ivd));
            } else if gdn_opt.is_none() && prop_vals.len() >= 6 {
                let p_idx =
                    |i: usize| usize::try_from(prop_vals.get(i).copied().unwrap_or(0)).unwrap_or(0);
                let col = tables.attr_as_i64_vec(p_idx(0));
                let ivd = tables.attr_as_i64(p_idx(1)).unwrap_or(0);
                let off = tables.attr_as_i64_vec(p_idx(3));
                slice_sizes = tables.attr_as_i64_vec(p_idx(4));
                let sim = tables.attr_as_i64_vec(p_idx(5));
                gdn_opt = Some((off, col, Vec::new(), Vec::new(), sim, ivd));
            }
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            if let Some((off, col, ob, sib, sim, ivd)) = gdn_opt {
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.gather"({}) {{offset_dims = array<i64: {}>, collapsed_slice_dims = array<i64: {}>, operand_batching_dims = array<i64: {}>, start_indices_batching_dims = array<i64: {}>, start_index_map = array<i64: {}>, index_vector_dim = {ivd} : i64, slice_sizes = array<i64: {}>}} : () -> {rty}"#,
                    opnd_strs.join(", "),
                    fmt_v(&off),
                    fmt_v(&col),
                    fmt_v(&ob),
                    fmt_v(&sib),
                    fmt_v(&sim),
                    fmt_v(&slice_sizes),
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad}{res_lhs}stablehlo.gather {} : () -> {rty}",
                    opnd_strs.join(", ")
                );
            }
        }
        "stablehlo.sort" => {
            let dim = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(-1);
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.sort"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(reg) = op.regions.first() {
                let fast_cmp_dir = (reg.ops.len() > 3 && reg.arg_types.len() >= 2)
                    .then(|| {
                        reg.ops
                            .iter()
                            .filter(|so| so.name == "stablehlo.compare")
                            .find_map(|so| {
                                let sp = so
                                    .prop_idx
                                    .and_then(|pi| tables.props.get(pi))
                                    .map_or(&[][..], Vec::as_slice);
                                sp.iter().find_map(|&pv| {
                                    let direct =
                                        usize::try_from(pv).ok().and_then(|i| tables.attrs.get(i));
                                    let shifted = ((pv & 1) != 0)
                                        .then(|| {
                                            usize::try_from(pv >> 1)
                                                .ok()
                                                .and_then(|i| tables.attrs.get(i))
                                        })
                                        .flatten();
                                    match direct.or(shifted) {
                                        Some(RawV6Attr::CmpDir(d))
                                            if matches!(*d, "LT" | "LE" | "GT" | "GE") =>
                                        {
                                            Some(*d)
                                        }
                                        _ => None,
                                    }
                                })
                            })
                    })
                    .flatten();
                if let Some(dir) = fast_cmp_dir {
                    let bpad = " ".repeat(indent + 2);
                    let a0_ty = tables.fmt_type(reg.arg_types.first().copied().unwrap_or(0), 0);
                    let _ = writeln!(
                        out,
                        "{bpad}^bb0(%sc_lhs: {a0_ty}, %sc_rhs: {a0_ty}):\n{bpad}%sc_cmp = stablehlo.compare {dir}, %sc_lhs, %sc_rhs : () -> tensor<i1>\n{bpad}stablehlo.return %sc_cmp"
                    );
                } else {
                    emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
                }
            }
            let _ = writeln!(out, "{pad}}}) {{dimension = {dim} : i64}} : () -> {rty}");
        }
        "chlo.top_k" => {
            let k_val = prop_vals
                .first()
                .and_then(|&pv| tables.prop_i64(pv))
                .unwrap_or(1);
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.top_k"({}) {{k = {k_val} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.get_tuple_element" => {
            let raw_idx = prop_vals.first().copied().unwrap_or(0);
            let elem_i = match tables.attrs.get(usize::try_from(raw_idx).unwrap_or(0)) {
                Some(RawV6Attr::Int(v)) => *v,
                _ => 0,
            };
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                "{pad}{res_lhs}stablehlo.get_tuple_element {}[{elem_i}] : () -> {rty}",
                opnd_strs.first().map_or("%arg0", String::as_str),
            );
        }
        "stablehlo.reduce" => {
            let dim_idx = usize::try_from(prop_vals.first().copied().unwrap_or(0)).unwrap_or(0);
            let dims = tables.attr_as_i64_vec(dim_idx);
            let ds = dims
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.reduce"({}) ({{"#,
                opnd_strs.join(", "),
            );
            if let Some(reg) = op.regions.first() {
                emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(
                out,
                "{pad}}}) {{dimensions = array<i64: {ds}>}} : () -> {rty}"
            );
        }
        "stablehlo.while" => {
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.while"({}) ({{"#,
                opnd_strs.join(", ")
            );
            if let Some(cond_reg) = op.regions.first() {
                emit_v6_region_body(cond_reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}, {{");
            if let Some(do_reg) = op.regions.get(1) {
                emit_v6_region_body(do_reg, tables, ssa_names, next_tmp, indent + 2, out);
            }
            let _ = writeln!(out, "{pad}}}) : () -> {rty}");
        }
        "stablehlo.case" => {
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let idx_opnd = opnd_strs.first().map_or("%arg0", String::as_str);
            let _ = write!(out, r#"{pad}{res_lhs}"stablehlo.case"({idx_opnd}) ("#);
            for (r_i, reg) in op.regions.iter().enumerate() {
                if r_i > 0 {
                    let _ = write!(out, ", ");
                }
                let _ = writeln!(out, "{{");
                let mut branch_ssa = if reg.is_isolated {
                    Vec::new()
                } else {
                    ssa_names.to_vec()
                };
                emit_v6_ops(&reg.ops, tables, &mut branch_ssa, next_tmp, indent + 2, out);
                let _ = write!(out, "{pad}}}");
            }
            let _ = writeln!(out, ") : () -> {rty}");
        }
        "func.call" => {
            let callee = prop_vals
                .iter()
                .find_map(|&pv| {
                    let idx = usize::try_from(pv).ok()?;
                    let s = match tables.attrs.get(idx) {
                        Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) => s.as_str(),
                        _ => "",
                    };
                    (!s.is_empty()).then_some(s)
                })
                .or_else(|| {
                    let di = op.dict_attr_idx?;
                    if let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(di) {
                        for &(_k, v_i) in pairs {
                            if let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) =
                                tables.attrs.get(v_i)
                                && !s.is_empty()
                            {
                                return Some(s.as_str());
                            }
                        }
                    }
                    None
                })
                .unwrap_or("helper");
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}func.call @{callee}({}) : () -> {rty}",
                opnd_strs.join(", ")
            );
        }
        "stablehlo.composite" => {
            let find_decomp = |require_impl: bool| -> Option<&str> {
                for &pv in prop_vals {
                    for cand in [pv, pv >> 1] {
                        let idx = usize::try_from(cand).unwrap_or(usize::MAX);
                        if let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) =
                            tables.attrs.get(idx)
                            && !s.is_empty()
                            && (!require_impl || s.contains(".impl"))
                        {
                            return Some(s.as_str());
                        }
                    }
                }
                if let Some(di) = op.dict_attr_idx
                    && let Some(vi) = tables.dict_get(di, "decomposition")
                    && let Some(RawV6Attr::SymRef(s) | RawV6Attr::Str(s)) = tables.attrs.get(vi)
                    && !s.is_empty()
                {
                    return Some(s.as_str());
                }
                None
            };
            let callee = find_decomp(true)
                .or_else(|| find_decomp(false))
                .unwrap_or("helper");
            let rty = if res_tys.len() == 1 {
                res_tys.first().cloned().unwrap_or_default()
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}func.call @{callee}({}) : () -> {rty}",
                opnd_strs.join(", ")
            );
        }
        "stablehlo.custom_call" => {
            let bc_str = prop_vals
                .get(1)
                .and_then(|&pv| tables.attrs.get(usize::try_from(pv).ok()?))
                .and_then(|a| match a {
                    RawV6Attr::Str(s) if s.contains("\"body\":") => Some(s.clone()),
                    _ => None,
                })
                .or_else(|| {
                    for &pv in prop_vals {
                        for cand in [pv, pv >> 1] {
                            let idx = usize::try_from(cand).unwrap_or(usize::MAX);
                            if let Some(RawV6Attr::Str(s)) = tables.attrs.get(idx)
                                && s.contains("\"body\":")
                            {
                                return Some(s.clone());
                            }
                        }
                    }
                    if let Some(di) = op.dict_attr_idx
                        && let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(di)
                    {
                        for &(_k, v_i) in pairs {
                            if let Some(RawV6Attr::Str(s)) = tables.attrs.get(v_i)
                                && s.contains("\"body\":")
                            {
                                return Some(s.clone());
                            }
                        }
                    }
                    None
                })
                .unwrap_or_default();
            let target = prop_vals
                .iter()
                .find_map(|&pv| {
                    let raw = if (pv & 1) != 0
                        && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                    {
                        pv >> 1
                    } else {
                        pv
                    };
                    let idx = usize::try_from(raw).unwrap_or(usize::MAX);
                    match tables.attrs.get(idx) {
                        Some(RawV6Attr::Str(s))
                            if s.starts_with("mhlo.")
                                || s.starts_with("chlo.")
                                || s.starts_with("tpu_")
                                || s.starts_with("SPMD")
                                || matches!(
                                    s.as_str(),
                                    "Sharding" | "Eigh" | "Qr" | "Lu" | "TopK"
                                ) =>
                        {
                            Some(s.clone())
                        }
                        _ => None,
                    }
                })
                .or_else(|| {
                    prop_vals
                        .get(2)
                        .and_then(|&pv| tables.attrs.get(usize::try_from(pv).unwrap_or(usize::MAX)))
                        .and_then(|a| match a {
                            RawV6Attr::Str(s) if !s.is_empty() => Some(s.clone()),
                            _ => None,
                        })
                })
                .unwrap_or_else(|| {
                    for &pv in prop_vals {
                        let idx = usize::try_from(
                            if (pv & 1) != 0
                                && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                            {
                                pv >> 1
                            } else {
                                pv
                            },
                        )
                        .unwrap_or(0);
                        if let Some(RawV6Attr::Str(s)) = tables.attrs.get(idx)
                            && !s.is_empty()
                            && !s.starts_with('{')
                            && !s.chars().all(|c| c.is_ascii_digit())
                        {
                            return s.clone();
                        }
                    }
                    String::from("custom_target")
                });
            let rty_multi = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            if let Some(stem) = target
                .strip_prefix("mhlo.")
                .or_else(|| target.strip_prefix("chlo."))
            {
                if matches!(stem, "topk" | "top_k") {
                    if let [tup_ti] = op.result_types.as_slice()
                        && let Some(RawV6Type::Tuple(elem_tys)) = tables.types.get(*tup_ti)
                        && elem_tys.len() >= 2
                    {
                        let tk_tmp = format!("%tk{}", *next_tmp);
                        *next_tmp += 1;
                        let elem_strs: Vec<String> =
                            elem_tys.iter().map(|&t| tables.fmt_type(t, 0)).collect();
                        let _ = writeln!(
                            out,
                            r#"{pad}{tk_tmp}:{} = "stablehlo.top_k"({}) : () -> ({})"#,
                            elem_tys.len(),
                            opnd_strs.join(", "),
                            elem_strs.join(", ")
                        );
                        let refs: Vec<String> = (0..elem_tys.len())
                            .map(|i| format!("{tk_tmp}#{i}"))
                            .collect();
                        let _ = writeln!(
                            out,
                            "{pad}{res_lhs}stablehlo.tuple {} : () -> {rty}",
                            refs.join(", ")
                        );
                        return;
                    }
                    let _ = writeln!(
                        out,
                        r#"{pad}{res_lhs}"stablehlo.top_k"({}) : () -> {rty_multi}"#,
                        opnd_strs.join(", ")
                    );
                    return;
                }
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"chlo.{stem}"({}) : () -> {rty_multi}"#,
                    opnd_strs.join(", ")
                );
                return;
            }
            let mosaic_done = matches!(target.as_str(), "tpu_custom_call" | "mosaic_custom_call")
                && try_emit_mosaic_custom_call(
                    &bc_str, &opnd_strs, res_lhs, rty, &pad, next_tmp, out,
                )
                .unwrap_or(false);
            if !mosaic_done {
                let sharding_val = op.dict_attr_idx.and_then(|di| match tables.attrs.get(di) {
                    Some(RawV6Attr::Dict(pairs)) => {
                        for &(k_i, v_i) in pairs {
                            if let Some(RawV6Attr::Str(vs)) = tables.attrs.get(v_i)
                                && (vs.starts_with("{devices=")
                                    || vs.starts_with("{replicated")
                                    || vs.starts_with("{maximal")
                                    || vs.starts_with("{manual")
                                    || matches!(
                                        tables.attrs.get(k_i),
                                        Some(RawV6Attr::Str(ks)) if ks.contains("sharding")
                                    ))
                            {
                                return Some(vs.clone());
                            }
                        }
                        None
                    }
                    _ => None,
                });
                let extra_sh = sharding_val
                    .map(|s| format!(", mhlo.sharding = \"{s}\""))
                    .unwrap_or_default();
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.custom_call"({}) {{call_target_name = "{target}"{extra_sh}}} : () -> {rty_multi}"#,
                    opnd_strs.join(", ")
                );
            }
        }
        "stablehlo.send" => {
            let cid = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(1);
            let rty = res_tys.first().map_or("!stablehlo.token", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.send"({}) {{channel_id = {cid} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.recv" => {
            let cid = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(2);
            let rty = format!("({})", res_tys.join(", "));
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.recv"({}) {{channel_id = {cid} : i64}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.all_reduce" | "stablehlo.reduce_scatter"
            if let Some(reg) = op.regions.first() =>
        {
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let mut attr_parts = Vec::new();
            if op.name == "stablehlo.reduce_scatter" {
                let sdim = prop_vals
                    .get(2)
                    .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                    .unwrap_or(0);
                attr_parts.push(format!("scatter_dimension = {sdim} : i64"));
            }
            if let Some(rg_attr) =
                tables.extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
            {
                attr_parts.push(rg_attr);
            }
            let extra = if attr_parts.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attr_parts.join(", "))
            };
            let qname = format!("\"{}\"", op.name);
            let _ = writeln!(out, "{pad}{res_lhs}{qname}({}) ({{", opnd_strs.join(", "));
            emit_v6_region_body(reg, tables, ssa_names, next_tmp, indent + 2, out);
            let _ = writeln!(out, "{pad}}}){extra} : () -> {rty}");
        }
        "stablehlo.all_gather" => {
            let ag_dim = prop_vals
                .first()
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let rg_suffix = tables
                .extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
                .map(|s| format!(", {s}"))
                .unwrap_or_default();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.all_gather"({}) {{all_gather_dim = {ag_dim} : i64{rg_suffix}}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.all_to_all" => {
            let concat_dim = prop_vals
                .get(1)
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let split_dim = prop_vals
                .get(4)
                .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                .unwrap_or(0);
            let rg_suffix = tables
                .extract_collective_replica_groups_attr(prop_vals, op.dict_attr_idx)
                .map(|s| format!(", {s}"))
                .unwrap_or_default();
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let _ = writeln!(
                out,
                r#"{pad}{res_lhs}"stablehlo.all_to_all"({}) {{split_dimension = {split_dim} : i64, concat_dimension = {concat_dim} : i64{rg_suffix}}} : () -> {rty}"#,
                opnd_strs.join(", ")
            );
        }
        "stablehlo.convolution" => {
            let fmt_i64s = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            let rty = res_tys.first().map_or("tensor<f32>", String::as_str);
            let precs = if prop_vals.len() >= 17 {
                tables.extract_precision_config(prop_vals, &[], &[13], op.dict_attr_idx)
            } else {
                tables.extract_precision_config(prop_vals, &[5], &[5], op.dict_attr_idx)
            };
            let prec_suffix = if precs.iter().any(|&p| p != "DEFAULT") {
                let items: Vec<String> = precs
                    .iter()
                    .map(|p| format!("#stablehlo<precision {p}>"))
                    .collect();
                format!(", precision_config = [{}]", items.join(", "))
            } else {
                String::new()
            };
            if prop_vals.len() >= 17 {
                let get_i = |slot: usize, def: i64| {
                    prop_vals
                        .get(slot)
                        .and_then(|&pv| tables.attr_as_i64(usize::try_from(pv).ok()?))
                        .unwrap_or(def)
                };
                let get_v = |slot: usize| {
                    prop_vals
                        .get(slot)
                        .and_then(|&pv| usize::try_from(pv).ok())
                        .map(|idx| tables.attr_as_i64_vec(idx))
                        .unwrap_or_default()
                };
                let bg = get_i(0, 1);
                let fg = get_i(1, 1);
                let cdims = [
                    get_i(2, 0),
                    get_i(3, 1),
                    get_i(5, 1),
                    get_i(6, 0),
                    get_i(9, 0),
                    get_i(10, 1),
                ];
                let in_sp = get_v(4);
                let ker_sp = get_v(7);
                let lhs_dil = get_v(8);
                let out_sp = get_v(11);
                let pad_flat = get_v(12);
                let rhs_dil = get_v(14);
                let strides = get_v(16);
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, conv_dims = array<i64: {}>, input_spatial_dims = array<i64: {}>, kernel_spatial_dims = array<i64: {}>, output_spatial_dims = array<i64: {}>, padding_flat = array<i64: {}>, lhs_dilation = array<i64: {}>, rhs_dilation = array<i64: {}>, feature_group_count = {fg} : i64, batch_group_count = {bg} : i64{prec_suffix}}} : () -> {rty}"#,
                    opnd_strs.join(", "),
                    fmt_i64s(&strides),
                    fmt_i64s(&cdims),
                    fmt_i64s(&in_sp),
                    fmt_i64s(&ker_sp),
                    fmt_i64s(&out_sp),
                    fmt_i64s(&pad_flat),
                    fmt_i64s(&lhs_dil),
                    fmt_i64s(&rhs_dil),
                );
            } else {
                let stride_s = prop_vals.first().filter(|&&v| (v & 1) != 0).map_or_else(
                    || vec![1, 1],
                    |&v| tables.attr_as_i64_vec(usize::try_from(v >> 1).unwrap_or(0)),
                );
                let _ = writeln!(
                    out,
                    r#"{pad}{res_lhs}"stablehlo.convolution"({}) {{window_strides = array<i64: {}>, feature_group_count = 1 : i64, batch_group_count = 1 : i64{prec_suffix}}} : () -> {rty}"#,
                    opnd_strs.join(", "),
                    fmt_i64s(&stride_s),
                );
            }
        }
        "sdy.manual_computation" if let Some(reg) = op.regions.first() => {
            let in_sh_list = prop_vals
                .first()
                .and_then(|&pv| usize::try_from(pv).ok())
                .map(|idx| tables.sdy_per_value_op_shardings(idx))
                .unwrap_or_default();
            let out_sh_list = prop_vals
                .get(2)
                .and_then(|&pv| usize::try_from(pv).ok())
                .map(|idx| tables.sdy_per_value_op_shardings(idx))
                .unwrap_or_default();
            let mut local_ssa = if reg.is_isolated {
                Vec::new()
            } else {
                ssa_names.to_vec()
            };
            let base = *next_tmp;
            *next_tmp += 1;
            for (i, &ty_i) in reg.arg_types.iter().enumerate() {
                let outer_opnd = opnd_strs.get(i).map_or("%arg0", String::as_str);
                let in_sh = in_sh_list.get(i).map_or("{replicated}", String::as_str);
                let local_ty = tables.fmt_type(ty_i, 0);
                let shard_ssa = format!("%mc_in{base}_{i}");
                let _ = writeln!(
                    out,
                    r#"{pad}{shard_ssa} = stablehlo.custom_call @SPMDFullToShardShape({outer_opnd}) {{call_target_name = "SPMDFullToShardShape", mhlo.sharding = "{in_sh}"}} : () -> {local_ty}"#,
                );
                local_ssa.push(shard_ssa);
            }
            let body_end = reg
                .ops
                .iter()
                .position(|sub| sub.name == "sdy.return")
                .unwrap_or(reg.ops.len());
            let body_slice = reg.ops.get(..body_end).unwrap_or(&[]);
            let local_ssa_types = collect_region_ssa_types(reg, ssa_names.len(), body_slice);
            emit_v6_ops(body_slice, tables, &mut local_ssa, next_tmp, indent, out);
            let ret_op = reg.ops.get(body_end);
            let num_mc_results = op.result_types.len().max(1);
            for r_idx in 0..num_mc_results {
                let ret_val_idx = ret_op
                    .and_then(|ro| ro.operands.get(r_idx).copied())
                    .unwrap_or(0);
                let ret_ssa = local_ssa.get(ret_val_idx).map_or("%arg0", String::as_str);
                let local_out_ty = local_ssa_types
                    .get(ret_val_idx)
                    .and_then(|&opt_ti| opt_ti)
                    .or_else(|| {
                        body_slice
                            .iter()
                            .rev()
                            .find(|lo| lo.name != "builtin.unrealized_conversion_cast")
                            .and_then(|lo| lo.result_types.first().copied())
                    })
                    .or_else(|| reg.arg_types.first().copied())
                    .map(|ti| tables.fmt_type(ti, 0))
                    .or_else(|| res_tys.get(r_idx).cloned())
                    .unwrap_or_else(|| String::from("tensor<f32>"));
                let out_sh = out_sh_list
                    .get(r_idx)
                    .map_or("{replicated}", String::as_str);
                let (out_ssa_key, out_lhs) = if op.result_types.len() > 1 {
                    let key = format!("{res_lhs}_{r_idx}");
                    let lhs = format!("{key} = ");
                    (key, lhs)
                } else {
                    (
                        String::from(res_lhs.trim_end_matches(" = ")),
                        String::from(res_lhs),
                    )
                };
                let emitted_out_ty = if in_graph_consumed.contains(out_ssa_key.as_str()) {
                    res_tys.get(r_idx).cloned().unwrap_or(local_out_ty)
                } else {
                    local_out_ty
                };
                let _ = writeln!(
                    out,
                    r#"{pad}{out_lhs}stablehlo.custom_call @SPMDShardToFullShape({ret_ssa}) {{call_target_name = "SPMDShardToFullShape", mhlo.sharding = "{out_sh}"}} : () -> {emitted_out_ty}"#,
                );
            }
        }
        "builtin.unrealized_conversion_cast" => {}
        _ => {
            let rty = if res_tys.len() <= 1 {
                String::from(res_tys.first().map_or("tensor<f32>", String::as_str))
            } else {
                format!("({})", res_tys.join(", "))
            };
            let _ = writeln!(
                out,
                "{pad}{res_lhs}{} {} : () -> {rty}",
                op.name,
                opnd_strs.join(", ")
            );
        }
    }
}

/// Builds the SSA-index-to-type-index table for an `sdy.manual_computation` region body.
///
/// # Arguments
///
/// * `reg` - Parsed [`V6Region`] of the `sdy.manual_computation`.
/// * `enclosing_len` - Number of enclosing block SSA values prior to descending into `reg`.
/// * `body_ops` - Region operations preceding `sdy.return`.
fn collect_region_ssa_types(
    reg: &V6Region,
    enclosing_len: usize,
    body_ops: &[V6OpNode],
) -> Vec<Option<usize>> {
    let mut tys = if reg.is_isolated {
        Vec::new()
    } else {
        vec![None; enclosing_len]
    };
    for &ty_i in &reg.arg_types {
        tys.push(Some(ty_i));
    }
    for sub_op in body_ops {
        if sub_op.name == "builtin.unrealized_conversion_cast" {
            for (idx, &rt) in sub_op.result_types.iter().enumerate() {
                let src_ty = sub_op
                    .operands
                    .get(idx)
                    .and_then(|&id| tys.get(id))
                    .copied()
                    .flatten()
                    .or(Some(rt));
                tys.push(src_ty);
            }
        } else {
            for &rt in &sub_op.result_types {
                tys.push(Some(rt));
            }
        }
    }
    tys
}

/// Recursively collects enclosing-block SSA value indices referenced by `op` and any non-isolated
/// child regions of `op`.
///
/// # Arguments
///
/// * `op` - Operation node to inspect.
/// * `enclosing_ssa_limit` - Upper bound (`ssa_names.len()`) of enclosing-block SSA indices.
/// * `out_ids` - Destination list of referenced enclosing-block SSA indices.
fn collect_enclosing_operand_ids(
    op: &V6OpNode,
    enclosing_ssa_limit: usize,
    out_ids: &mut Vec<usize>,
) {
    for &id in &op.operands {
        if id < enclosing_ssa_limit {
            out_ids.push(id);
        }
    }
    for reg in &op.regions {
        if !reg.is_isolated {
            for sub in &reg.ops {
                collect_enclosing_operand_ids(sub, enclosing_ssa_limit, out_ids);
            }
        }
    }
}

/// Emits a sequence of operations in a block using MLIR's two-pass breadth-first block SSA numbering
/// (all block op results are numbered before descending into child regions).
///
/// # Arguments
///
/// * `ops` - Slice of [`V6OpNode`]s.
/// * `tables` - Decoded [`V6Tables`].
/// * `ssa_names` - Mutable SSA value list.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Indentation width.
/// * `out` - Output MLIR text buffer.
fn emit_v6_ops(
    ops: &[V6OpNode],
    tables: &V6Tables,
    ssa_names: &mut Vec<String>,
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let mut lhs_list = Vec::with_capacity(ops.len());
    for op in ops {
        if op.name == "builtin.unrealized_conversion_cast" {
            for (idx, _) in op.result_types.iter().enumerate() {
                let aliased = op
                    .operands
                    .get(idx)
                    .and_then(|&id| ssa_names.get(id))
                    .map_or("%arg0", String::as_str);
                ssa_names.push(String::from(aliased));
            }
            lhs_list.push(String::new());
            continue;
        }
        if op.name == "sdy.manual_computation" && op.result_types.len() > 1 {
            let base = format!("%mc_out{}", *next_tmp);
            *next_tmp += 1;
            for idx in 0..op.result_types.len() {
                ssa_names.push(format!("{base}_{idx}"));
            }
            lhs_list.push(base);
            continue;
        }
        let n_res = op.result_types.len();
        if n_res == 0 {
            lhs_list.push(String::new());
        } else if n_res == 1 {
            let nm = format!("%r{}", *next_tmp);
            *next_tmp += 1;
            ssa_names.push(nm.clone());
            lhs_list.push(format!("{nm} = "));
        } else {
            let base = format!("%r{}", *next_tmp);
            *next_tmp += 1;
            for idx in 0..n_res {
                ssa_names.push(format!("{base}#{idx}"));
            }
            lhs_list.push(format!("{base}:{n_res} = "));
        }
    }
    let ssa_snapshot = ssa_names.clone();
    let mut referenced_ids = Vec::new();
    for op in ops {
        if !matches!(
            op.name.as_str(),
            "func.return"
                | "stablehlo.return"
                | "sdy.return"
                | "builtin.unrealized_conversion_cast"
        ) {
            collect_enclosing_operand_ids(op, ssa_snapshot.len(), &mut referenced_ids);
        }
    }
    let in_graph_consumed: std::collections::BTreeSet<&str> = referenced_ids
        .into_iter()
        .filter_map(|id| ssa_snapshot.get(id).map(String::as_str))
        .collect();
    for (op, res_lhs) in ops.iter().zip(&lhs_list) {
        emit_v6_op_with_consumers(
            op,
            res_lhs,
            tables,
            &ssa_snapshot,
            &in_graph_consumed,
            next_tmp,
            indent,
            out,
        );
    }
}

/// Emits a region body with an explicit `^bb0(...)` header when block arguments are present.
///
/// # Arguments
///
/// * `reg` - Parsed [`V6Region`].
/// * `tables` - Decoded [`V6Tables`].
/// * `enclosing_ssa` - Enclosing SSA value table.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `indent` - Indentation width.
/// * `out` - Output MLIR text buffer.
fn emit_v6_region_body(
    reg: &V6Region,
    tables: &V6Tables,
    enclosing_ssa: &[String],
    next_tmp: &mut usize,
    indent: usize,
    out: &mut String,
) {
    let mut local_ssa = if reg.is_isolated {
        Vec::new()
    } else {
        enclosing_ssa.to_vec()
    };
    let base = *next_tmp;
    *next_tmp += 1;
    let mut arg_decls = Vec::with_capacity(reg.arg_types.len());
    for (i, &ty_i) in reg.arg_types.iter().enumerate() {
        let anm = format!("%b{base}_{i}");
        arg_decls.push(format!("{anm}: {}", tables.fmt_type(ty_i, 0)));
        local_ssa.push(anm);
    }
    if !arg_decls.is_empty() {
        let pad = " ".repeat(indent);
        let _ = writeln!(out, "{pad}^bb0({}):", arg_decls.join(", "));
    }
    emit_v6_ops(&reg.ops, tables, &mut local_ssa, next_tmp, indent, out);
}

/// Decodes an RFC-4648 base64 string into raw bytes.
///
/// # Arguments
///
/// * `input` - Base64-encoded ASCII slice.
fn decode_base64_bytes(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a' + 26),
            b'0'..=b'9' => u32::from(b - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            b'=' | b' ' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            #[allow(clippy::cast_possible_truncation)]
            out.push((buf >> bits) as u8);
            buf &= (1_u32 << bits) - 1;
        }
    }
    Some(out)
}

/// Formats an `arith.constant` inside a Mosaic kernel into `(literal_text, tensor_type_text)`.
///
/// # Arguments
///
/// * `mop` - Parsed Mosaic `arith.constant` [`V6OpNode`].
/// * `tables` - Decoded Mosaic bytecode tables.
fn format_mosaic_arith_constant(mop: &V6OpNode, tables: &V6Tables) -> (String, String) {
    let attr_idx = mop
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .and_then(|pv| pv.first().copied())
        .and_then(|v| usize::try_from(v).ok())
        .or_else(|| {
            mop.dict_attr_idx.and_then(|di| match tables.attrs.get(di) {
                Some(RawV6Attr::Dict(pairs)) => pairs.first().map(|p| p.1),
                _ => None,
            })
        });
    match attr_idx.and_then(|ai| tables.attrs.get(ai)) {
        Some(RawV6Attr::FloatBits(ti, bits)) => {
            let f_val = match tables.types.get(*ti) {
                Some(RawV6Type::Float("f64")) => f64::from_bits(*bits),
                Some(RawV6Type::Float("bf16")) => {
                    #[allow(clippy::cast_possible_truncation)]
                    let u = u32::from(*bits as u16);
                    f64::from(f32::from_bits(u << 16))
                }
                _ => {
                    #[allow(clippy::cast_possible_truncation)]
                    let v = f32::from_bits(*bits as u32);
                    f64::from(v)
                }
            };
            let elem = tables.fmt_type(*ti, 0);
            (format!("{f_val:.8e}"), format!("tensor<{elem}>"))
        }
        Some(RawV6Attr::DenseElements(ti, raw)) => tables.fmt_dense_payload(*ti, raw),
        Some(RawV6Attr::DenseSlab(ti, slab)) => tables.fmt_dense_payload(*ti, slab.as_slice()),
        Some(RawV6Attr::Int(v)) => {
            let raw_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from("i32"), |&ti| tables.fmt_type(ti, 0));
            let wrapped = if raw_ty.starts_with("tensor<") {
                raw_ty
            } else if raw_ty == "index" {
                String::from("tensor<i32>")
            } else {
                format!("tensor<{raw_ty}>")
            };
            (v.to_string(), wrapped)
        }
        _ => (String::from("0"), String::from("tensor<i32>")),
    }
}

/// Emits a `stablehlo.broadcast_in_dim` line for a Mosaic `vector.broadcast` / `tpu.broadcast` / `tpu.repeat` op.
///
/// # Arguments
///
/// * `mop` - Mosaic operation node.
/// * `tables` - Decoded MLIR bytecode tables.
/// * `src` - Source SSA value string.
/// * `rty` - Fallback result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
fn emit_mosaic_broadcast_op(
    mop: &V6OpNode,
    tables: &V6Tables,
    src: &str,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) -> String {
    let nm = format!("%mb{}", *next_tmp);
    *next_tmp += 1;
    let dst_ty = mop
        .result_types
        .first()
        .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
    let elem_s = dst_ty
        .rsplit('x')
        .next()
        .and_then(|s| s.strip_suffix('>'))
        .unwrap_or("f32");
    let src_ty = format!("tensor<{elem_s}>");
    let _ = writeln!(
        out,
        "{pad}{nm} = stablehlo.broadcast_in_dim {src}, dims = [] : ({src_ty}) -> {dst_ty}"
    );
    nm
}

/// Emits a single Mosaic/Pallas kernel body operation as `StableHLO` text.
///
/// # Arguments
///
/// * `mop` - Parsed Mosaic [`V6OpNode`].
/// * `tables` - Decoded Mosaic bytecode tables.
/// * `m_ssa` - Mutable SSA value name table for the Mosaic kernel block.
/// * `stored_out` - Mutable slot recording the most recent `vector.store` source SSA value.
/// * `rty` - Enclosing `custom_call` result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
#[allow(clippy::too_many_arguments)]
fn emit_mosaic_kernel_op(
    mop: &V6OpNode,
    tables: &V6Tables,
    m_ssa: &mut Vec<String>,
    stored_out: &mut Option<String>,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) {
    let mapped: Vec<String> = mop
        .operands
        .iter()
        .map(|&id| m_ssa.get(id).cloned().unwrap_or_else(|| format!("%mv{id}")))
        .collect();
    match mop.name.as_str() {
        "vector.load" | "tpu.vector_load" | "tpu.load" | "tpu.strided_load" => {
            let src = mapped
                .first()
                .cloned()
                .unwrap_or_else(|| String::from("%arg0"));
            m_ssa.push(src);
        }
        "vector.store" | "tpu.vector_store" | "tpu.store" | "tpu.strided_store" => {
            if let Some(val_s) = mapped.first() {
                *stored_out = Some(val_s.clone());
            }
        }
        "tpu.region" => {
            for reg in &mop.regions {
                for sub_op in &reg.ops {
                    emit_mosaic_kernel_op(
                        sub_op, tables, m_ssa, stored_out, rty, pad, next_tmp, out,
                    );
                }
            }
        }
        "arith.constant" => {
            let c_nm = format!("%mc{}", *next_tmp);
            *next_tmp += 1;
            let (lit_s, ty_s) = format_mosaic_arith_constant(mop, tables);
            let _ = writeln!(
                out,
                "{pad}{c_nm} = stablehlo.constant dense<{lit_s}> : {ty_s}"
            );
            m_ssa.push(c_nm);
        }
        "vector.broadcast" | "tpu.broadcast" | "tpu.repeat" => {
            let src = mapped.first().map_or("%arg0", String::as_str);
            m_ssa.push(emit_mosaic_broadcast_op(
                mop, tables, src, rty, pad, next_tmp, out,
            ));
        }
        "arith.addf" | "arith.addi" | "arith.subf" | "arith.mulf" | "arith.divf" => {
            let shlo = match mop.name.as_str() {
                "arith.subf" => "stablehlo.subtract",
                "arith.mulf" => "stablehlo.multiply",
                "arith.divf" => "stablehlo.divide",
                _ => "stablehlo.add",
            };
            let nm = format!("%mk{}", *next_tmp);
            *next_tmp += 1;
            let op_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
            let _ = writeln!(
                out,
                "{pad}{nm} = {shlo} {}, {} : {op_ty}",
                mapped.first().map_or("%arg0", String::as_str),
                mapped.get(1).map_or("%arg0", String::as_str),
            );
            m_ssa.push(nm);
        }
        "tpu.matmul" => {
            let nm = format!("%mk{}", *next_tmp);
            *next_tmp += 1;
            let op_ty = mop
                .result_types
                .first()
                .map_or_else(|| String::from(rty), |&ti| tables.fmt_type(ti, 0));
            let _ = writeln!(
                out,
                "{pad}{nm} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [0] : () -> {op_ty}",
                mapped.first().map_or("%arg0", String::as_str),
                mapped.get(1).map_or("%arg0", String::as_str),
            );
            m_ssa.push(nm);
        }
        "func.return" => {}
        _ => {
            for _ in 0..mop.result_types.len() {
                m_ssa.push(
                    mapped
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("%arg0")),
                );
            }
        }
    }
}

/// Attempts to decode a Mosaic/Pallas `tpu_custom_call` JSON `backend_config` (containing a
/// Base64-encoded `MLIR` v0/v5/v6 kernel module under `"body"`) into inline `StableHLO` ops.
///
/// # Arguments
///
/// * `backend_config` - Raw `backend_config` JSON string on `stablehlo.custom_call`.
/// * `opnd_strs` - Outer `custom_call` operand SSA strings.
/// * `res_lhs` - Result assignment prefix (`"%r0 = "`).
/// * `rty` - Formatted result tensor type string.
/// * `pad` - Indentation prefix.
/// * `next_tmp` - Mutable temporary SSA ID counter.
/// * `out` - Output MLIR text buffer.
fn try_emit_mosaic_custom_call(
    backend_config: &str,
    opnd_strs: &[String],
    res_lhs: &str,
    rty: &str,
    pad: &str,
    next_tmp: &mut usize,
    out: &mut String,
) -> Option<bool> {
    let (_, after_body) = backend_config.split_once("\"body\":")?;
    let quote_start = after_body.find('"')?;
    let tail = after_body.get(quote_start + 1..)?;
    let quote_end = tail.find('"')?;
    let b64 = tail.get(..quote_end)?;
    let raw_bc = decode_base64_bytes(b64)?;
    let (_ver, tables, root_op) = parse_mlir_bytecode_container(&raw_bc, true)?;
    let mod_reg = root_op.regions.first()?;
    let fn_op = mod_reg.ops.iter().find(|o| o.name == "func.func")?;
    let fn_reg = fn_op.regions.first()?;
    let num_memref_args = fn_reg.arg_types.len();
    if num_memref_args == 0 {
        return None;
    }
    let mut m_ssa: Vec<String> = (0..num_memref_args)
        .map(|idx| {
            opnd_strs
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("%mout_{idx}"))
        })
        .collect();
    let mut stored_out: Option<String> = None;
    for mop in &fn_reg.ops {
        emit_mosaic_kernel_op(
            mop,
            &tables,
            &mut m_ssa,
            &mut stored_out,
            rty,
            pad,
            next_tmp,
            out,
        );
    }
    let final_src = stored_out
        .or_else(|| opnd_strs.first().cloned())
        .unwrap_or_else(|| String::from("%arg0"));
    let _ = writeln!(
        out,
        "{pad}{res_lhs}stablehlo.reshape {final_src} : ({rty}) -> {rty}"
    );
    Some(true)
}

/// Decodes Section `5` (`kResource`) `asm_resource_blob` entries starting at each
/// [`DenseResourceBlobOffset`] into ref-counted [`AlignedTensorSlab`] payloads.
///
/// # Arguments
///
/// * `s5_raw` - Raw Section-5 (`kResource`) byte slice.
/// * `strings` - Decoded Section-0 string table.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if an `asm_resource_blob` header declares
/// a byte length exceeding the remaining bytes in Section `5`.
#[cfg(test)]
fn decode_v6_resource_section_blobs(
    s5_raw: &[u8],
    strings: &[String],
) -> LibTpuResult<Vec<AlignedTensorSlab>> {
    decode_v6_resource_section_blobs_with_container(s5_raw, strings, None)
}

/// Decodes Section `5` (`kResource`) `asm_resource_blob` entries into [`AlignedTensorSlab`]s,
/// carving zero-copy sub-views from `container` when available.
///
/// # Arguments
///
/// * `s5_raw` - Raw Section-5 byte slice.
/// * `strings` - Decoded Section-0 string table.
/// * `container` - Optional `(base_addr, root_slab)` for zero-copy sub-slicing.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if an `asm_resource_blob` header declares
/// a byte length exceeding the remaining bytes in Section `5`.
fn decode_v6_resource_section_blobs_with_container(
    s5_raw: &[u8],
    strings: &[String],
    container: Option<(usize, &AlignedTensorSlab)>,
) -> LibTpuResult<Vec<AlignedTensorSlab>> {
    let mut cur = s5_raw;
    let mut blobs = Vec::new();
    while !cur.is_empty() {
        while cur.first() == Some(&MLIR_ALIGNMENT_BYTE) {
            cur = cur.get(1..).unwrap_or(&[]);
        }
        if cur.is_empty() {
            break;
        }
        let Ok(key_sidx_u64) = decode_mlir_prefix_varint(&mut cur) else {
            break;
        };
        let key_sidx = usize::try_from(key_sidx_u64).unwrap_or(0);
        let key_name = strings
            .get(key_sidx)
            .cloned()
            .unwrap_or_else(|| format!("resource_{}", blobs.len()));
        let Some((&kind_byte, after_kind)) = cur.split_first() else {
            break;
        };
        cur = after_kind;
        match kind_byte {
            0 => {
                let Ok(blob_len_u64) = decode_mlir_prefix_varint(&mut cur) else {
                    break;
                };
                let blob_len = usize::try_from(blob_len_u64).unwrap_or(0);
                let align_u64 = decode_mlir_prefix_varint(&mut cur).unwrap_or(1);
                let align = usize::try_from(align_u64).unwrap_or(1);
                if align > 1 && align.is_power_of_two() {
                    while (s5_raw.len().saturating_sub(cur.len()) & (align - 1)) != 0
                        && cur.first() == Some(&MLIR_ALIGNMENT_BYTE)
                    {
                        cur = cur.get(1..).unwrap_or(&[]);
                    }
                }
                let blob_offset = DenseResourceBlobOffset(s5_raw.len().saturating_sub(cur.len()));
                if cur.len() < blob_len {
                    return Err(LibTpuError::mlir_dense_resource_borrow_error(
                        key_name,
                        blob_len,
                        cur.len(),
                        align,
                        format!(
                            "Truncated MLIR Section 5 asm_resource_blob payload at offset {blob_offset}"
                        ),
                    ));
                }
                let (payload, rest) = cur.split_at(blob_len);
                cur = rest;
                blobs.push(slice_to_zero_copy_slab(payload, container));
            }
            1 => {
                cur = cur.get(1..).unwrap_or(&[]);
            }
            2 => {
                let _ = decode_mlir_prefix_varint(&mut cur);
            }
            _ => break,
        }
    }
    Ok(blobs)
}

/// Parses an LLVM MLIR bytecode container (`v0` Mosaic or `v5`/`v6` `StableHLO`/`VHLO`) into `(version, V6Tables, root_op)`.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `allow_v0_mosaic` - If `true`, accepts `ver == 0` when producer starts with `"MLIR"`.
#[allow(clippy::too_many_lines)]
fn parse_mlir_bytecode_container(
    bytes: &[u8],
    allow_v0_mosaic: bool,
) -> Option<(u64, V6Tables, V6OpNode)> {
    parse_mlir_bytecode_container_checked(bytes, allow_v0_mosaic, None)
        .ok()
        .flatten()
}

/// Strictly parses an LLVM MLIR bytecode container (`v0` Mosaic or `v5`/`v6` `StableHLO`/`VHLO`),
/// propagating [`LibTpuError::MlirDenseResourceBorrowError`] on truncated `DenseElementsAttr` or
/// `DenseResourceElementsAttr` (`asm_resource_blob`) constant slabs.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `allow_v0_mosaic` - If `true`, accepts `ver == 0` when producer starts with `"MLIR"`.
/// * `container_slab` - Optional shared [`AlignedTensorSlab`] backing `bytes` for zero-copy views.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or Section-5
/// `asm_resource_blob` payload is truncated.
#[allow(clippy::too_many_lines)]
fn parse_mlir_bytecode_container_checked(
    bytes: &[u8],
    allow_v0_mosaic: bool,
    container_slab: Option<&AlignedTensorSlab>,
) -> LibTpuResult<Option<(u64, V6Tables, V6OpNode)>> {
    let Some(mut cur) = bytes.strip_prefix(MLIR_BYTECODE_MAGIC) else {
        return Ok(None);
    };
    let Ok(ver) = decode_mlir_prefix_varint(&mut cur) else {
        return Ok(None);
    };
    let Some(nul) = cur.iter().position(|&b| b == 0) else {
        return Ok(None);
    };
    let Some(prod) = cur.get(..nul).and_then(|s| std::str::from_utf8(s).ok()) else {
        return Ok(None);
    };
    if ver < 5 && !(allow_v0_mosaic && (prod.starts_with("MLIR19") || prod.starts_with("MLIR2"))) {
        return Ok(None);
    }
    if !prod.starts_with("StableHLO")
        && !prod.starts_with("MLIR19")
        && !prod.starts_with("MLIR2")
        && !prod.starts_with("LLVM")
    {
        return Ok(None);
    }
    cur = cur.get(nul + 1..).unwrap_or(&[]);

    let mut secs: BTreeMap<u8, &[u8]> = BTreeMap::new();
    while let Some((&id_b, rest)) = cur.split_first() {
        cur = rest;
        let sid = id_b & 0x7F;
        let has_align = (id_b & 0x80) != 0;
        let Ok(slen_u64) = decode_mlir_prefix_varint(&mut cur) else {
            return Ok(None);
        };
        let slen = usize::try_from(slen_u64).unwrap_or(usize::MAX);
        if has_align {
            let Ok(align_u64) = decode_mlir_prefix_varint(&mut cur) else {
                return Ok(None);
            };
            let align = usize::try_from(align_u64).unwrap_or(usize::MAX);
            if align > 1 && align.is_power_of_two() {
                while ((bytes.len().saturating_sub(cur.len())) & (align - 1)) != 0
                    && cur.first() == Some(&MLIR_ALIGNMENT_BYTE)
                {
                    cur = cur.get(1..).unwrap_or(&[]);
                }
            }
        }
        if sid == 5 && cur.len() < slen {
            return Err(LibTpuError::mlir_dense_resource_borrow_error(
                String::from("kResource"),
                slen,
                cur.len(),
                1,
                String::from("Truncated MLIR Section 5 kResource container section"),
            ));
        }
        let Some((sdata, after)) = cur.split_at_checked(slen) else {
            return Ok(None);
        };
        cur = after;
        secs.insert(sid, sdata);
    }

    // 1. Section 0: Strings
    let Some(&s0_init) = secs.get(&0) else {
        return Ok(None);
    };
    let mut s0 = s0_init;
    let Ok(n_str_u64) = decode_mlir_prefix_varint(&mut s0) else {
        return Ok(None);
    };
    let n_str = usize::try_from(n_str_u64).unwrap_or(usize::MAX);
    let mut rev_lens = Vec::with_capacity(n_str.min(4096));
    for _ in 0..n_str {
        let Ok(rl_u64) = decode_mlir_prefix_varint(&mut s0) else {
            return Ok(None);
        };
        rev_lens.push(usize::try_from(rl_u64).unwrap_or(usize::MAX));
    }
    let mut strings = Vec::with_capacity(n_str.min(4096));
    for &ln in rev_lens.iter().rev() {
        let Some((chunk, next_s0)) = s0.split_at_checked(ln) else {
            return Ok(None);
        };
        s0 = next_s0;
        let trimmed = chunk.strip_suffix(&[0]).unwrap_or(chunk);
        strings.push(String::from_utf8_lossy(trimmed).into_owned());
    }

    let container_view = container_slab
        .filter(|slab| slab.len() == bytes.len())
        .map(|slab| (bytes.as_ptr() as usize, slab));
    let resource_blobs = match secs.get(&5) {
        Some(&s5) => decode_v6_resource_section_blobs_with_container(s5, &strings, container_view)?,
        None => Vec::new(),
    };

    // 2. Section 1: Dialects & Registered Operations
    let Some(&s1_init) = secs.get(&1) else {
        return Ok(None);
    };
    let mut s1 = s1_init;
    let Ok(n_dial_u64) = decode_mlir_prefix_varint(&mut s1) else {
        return Ok(None);
    };
    let n_dial = usize::try_from(n_dial_u64).unwrap_or(usize::MAX);
    let mut raw_dialects = Vec::with_capacity(n_dial.min(64));
    for _ in 0..n_dial {
        let Ok(dv) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let sidx = if ver >= 1 {
            usize::try_from(dv >> 1).unwrap_or(usize::MAX)
        } else {
            usize::try_from(dv).unwrap_or(usize::MAX)
        };
        let Some(raw_d) = strings.get(sidx).cloned() else {
            return Ok(None);
        };
        if ver >= 1 && (dv & 1) != 0 {
            let Ok(vlen_u64) = decode_mlir_prefix_varint(&mut s1) else {
                return Ok(None);
            };
            let vlen = usize::try_from(vlen_u64).unwrap_or(usize::MAX);
            let Some(next_s1) = s1.get(vlen..) else {
                return Ok(None);
            };
            s1 = next_s1;
        }
        raw_dialects.push(raw_d);
    }
    let n_ops = if ver >= 1 {
        let Ok(n_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        usize::try_from(n_u64).unwrap_or(usize::MAX)
    } else {
        usize::MAX
    };
    let mut ops = Vec::with_capacity(n_ops.min(1024));
    while ops.len() < n_ops && !s1.is_empty() {
        let Ok(did_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let Ok(cnt_u64) = decode_mlir_prefix_varint(&mut s1) else {
            return Ok(None);
        };
        let did = usize::try_from(did_u64).unwrap_or(usize::MAX);
        let cnt = usize::try_from(cnt_u64).unwrap_or(usize::MAX);
        let Some(raw_d) = raw_dialects.get(did).map(String::as_str) else {
            return Ok(None);
        };
        for _ in 0..cnt {
            let Ok(ov) = decode_mlir_prefix_varint(&mut s1) else {
                return Ok(None);
            };
            let oidx = if ver >= 2 {
                usize::try_from(ov >> 1).unwrap_or(usize::MAX)
            } else {
                usize::try_from(ov).unwrap_or(usize::MAX)
            };
            let Some(oname) = strings.get(oidx).map(String::as_str) else {
                return Ok(None);
            };
            let stem = oname
                .rsplit_once("_v")
                .filter(|(_, ver_s)| ver_s.bytes().all(|b| b.is_ascii_digit()))
                .map_or(oname, |(st, _)| st);
            let full = match (raw_d, stem) {
                ("vhlo", "func") => String::from("func.func"),
                ("vhlo", "call") => String::from("func.call"),
                ("vhlo", other) => format!("stablehlo.{other}"),
                (_, other) if other.contains('.') => String::from(other),
                (d, other) => format!("{d}.{other}"),
            };
            ops.push(full);
        }
    }

    // 3. Section 3 & 2: AttrTypeOffsets & AttrType payloads
    let Some(&s3_init) = secs.get(&3) else {
        return Ok(None);
    };
    let Some(&s2) = secs.get(&2) else {
        return Ok(None);
    };
    let mut s3 = s3_init;
    let Ok(attr_count_u64) = decode_mlir_prefix_varint(&mut s3) else {
        return Ok(None);
    };
    let Ok(type_count_u64) = decode_mlir_prefix_varint(&mut s3) else {
        return Ok(None);
    };
    let n_attr = usize::try_from(attr_count_u64).unwrap_or(usize::MAX);
    let n_ty = usize::try_from(type_count_u64).unwrap_or(usize::MAX);
    let total_items = n_attr.saturating_add(n_ty);
    let mut items = Vec::with_capacity(total_items.min(8192));
    while items.len() < total_items && !s3.is_empty() {
        let Ok(did_u64) = decode_mlir_prefix_varint(&mut s3) else {
            return Ok(None);
        };
        let Ok(cnt_u64) = decode_mlir_prefix_varint(&mut s3) else {
            return Ok(None);
        };
        let did = usize::try_from(did_u64).unwrap_or(usize::MAX);
        let cnt = usize::try_from(cnt_u64).unwrap_or(usize::MAX);
        for _ in 0..cnt {
            let Ok(sz_f) = decode_mlir_prefix_varint(&mut s3) else {
                return Ok(None);
            };
            let sz = usize::try_from(sz_f >> 1).unwrap_or(usize::MAX);
            items.push((did, sz, (sz_f & 1) != 0));
        }
    }
    let Some((attr_items, type_items)) = items.split_at_checked(n_attr) else {
        return Ok(None);
    };
    let mut off = 0_usize;
    let mut attrs = Vec::with_capacity(n_attr);
    for &(did, sz, is_cust) in attr_items {
        let Some(slice) = s2.get(off..off.saturating_add(sz)) else {
            return Ok(None);
        };
        off = off.saturating_add(sz);
        let dname = raw_dialects.get(did).map_or("builtin", String::as_str);
        if is_cust {
            attrs.push(decode_v6_attr_with_container(
                dname,
                slice,
                &strings,
                container_view,
            )?);
        } else {
            attrs.push(RawV6Attr::Opaque);
        }
    }
    let mut resolved_attrs = Vec::with_capacity(attrs.len());
    for attr in &attrs {
        match attr {
            RawV6Attr::SymRefAttrIdx(target_idx) => {
                let sym = match attrs.get(*target_idx) {
                    Some(RawV6Attr::Str(s)) => s.clone(),
                    _ => strings.get(*target_idx).cloned().unwrap_or_default(),
                };
                resolved_attrs.push(RawV6Attr::SymRef(sym));
            }
            RawV6Attr::DenseResourceRef(ty_idx, res_idx) => {
                let Some(slab) = resource_blobs.get(*res_idx) else {
                    return Err(LibTpuError::mlir_dense_resource_borrow_error(
                        format!("resource_handle_{res_idx}"),
                        0,
                        1,
                        0,
                        format!(
                            "DenseResourceElementsAttr references missing Section 5 resource index {res_idx} (available={})",
                            resource_blobs.len()
                        ),
                    ));
                };
                if slab.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES {
                    resolved_attrs.push(RawV6Attr::DenseSlab(*ty_idx, slab.clone()));
                } else {
                    resolved_attrs
                        .push(RawV6Attr::DenseElements(*ty_idx, slab.as_slice().to_vec()));
                }
            }
            other => resolved_attrs.push(other.clone()),
        }
    }
    let attrs = resolved_attrs;
    let mut types = Vec::with_capacity(n_ty);
    for &(did, sz, is_cust) in type_items {
        let Some(slice) = s2.get(off..off.saturating_add(sz)) else {
            return Ok(None);
        };
        off = off.saturating_add(sz);
        if is_cust {
            let dname = raw_dialects.get(did).map_or("builtin", String::as_str);
            types.push(decode_v6_type(dname, slice));
        } else {
            types.push(decode_v6_asm_type_fallback(slice));
        }
    }

    // 4. Section 8: Properties
    let mut props = Vec::new();
    if let Some(&s8_raw) = secs.get(&8) {
        let mut s8 = s8_raw;
        if let Ok(np) = decode_mlir_prefix_varint(&mut s8) {
            let count = usize::try_from(np).unwrap_or(0);
            for _ in 0..count {
                let Ok(plen_u64) = decode_mlir_prefix_varint(&mut s8) else {
                    break;
                };
                let plen = usize::try_from(plen_u64).unwrap_or(0);
                let Some((pbytes, after_p)) = s8.split_at_checked(plen) else {
                    break;
                };
                s8 = after_p;
                let mut pc = pbytes;
                let mut pvec = Vec::new();
                while let Ok(v) = decode_mlir_prefix_varint(&mut pc) {
                    pvec.push(v);
                }
                props.push(pvec);
            }
        }
    }

    // 5. Section 4: Top-level builtin.module IR walk
    let Some(&s4) = secs.get(&4) else {
        return Ok(None);
    };
    let mut s4_hdr = s4;
    if decode_mlir_prefix_varint(&mut s4_hdr).is_err() {
        return Ok(None);
    }
    let start_pos = s4.len().saturating_sub(s4_hdr.len());
    let Some((_, root_op)) = parse_ir_op(s4, start_pos, &ops, ver) else {
        return Ok(None);
    };
    Ok(Some((
        ver,
        V6Tables {
            attrs,
            types,
            props,
        },
        root_op,
    )))
}

/// Disassembles an upstream LLVM `ML\xefR` v5/v6 (`MLIR19`+) binary container into canonical
/// textual `StableHLO` MLIR accepted by [`crate::compiler::parse_mlir_ast_module`].
///
/// Returns `None` if `bytes` is not an upstream LLVM `MLIR*` v5/v6 container (e.g., synthetic v1–v4
/// test containers), allowing callers to fall through to existing decoders unchanged.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
#[must_use]
pub fn decode_llvm_mlir_v6_to_text(bytes: &[u8]) -> Option<String> {
    let (_ver, tables, root_op) = parse_mlir_bytecode_container(bytes, false)?;
    Some(render_v6_module_text(&tables, &root_op))
}

/// Disassembles an LLVM `ML\xefR` v5/v6 container into textual `StableHLO` plus zero-copy slabs.
///
/// Emits canonical MLIR paired with a `BTreeMap<String, AlignedTensorSlab>` table for every
/// non-splat `>= 4 KiB` `DenseElementsAttr` and Section-5 `DenseResourceElementsAttr`.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or
/// Section-5 `asm_resource_blob` payload is truncated or references a missing resource index.
pub fn decode_llvm_mlir_v6_with_slabs(
    bytes: &[u8],
) -> LibTpuResult<Option<(String, BTreeMap<String, AlignedTensorSlab>)>> {
    let owned_container = (bytes.len() >= ZERO_COPY_DENSE_SLAB_MIN_BYTES)
        .then(|| AlignedTensorSlab::from_slice(bytes));
    decode_llvm_mlir_v6_with_container_slab(bytes, owned_container.as_ref())
}

/// Disassembles an LLVM `ML\xefR` v5/v6 container into textual `StableHLO` plus zero-copy
/// [`AlignedTensorSlab`] sub-views sharing `container_slab` (`Arc<Vec<u8>>`) when provided.
///
/// # Arguments
///
/// * `bytes` - Raw `ML\xefR` bytecode slice.
/// * `container_slab` - Optional pre-allocated [`AlignedTensorSlab`] containing `bytes`.
///
/// # Errors
///
/// Returns [`LibTpuError::MlirDenseResourceBorrowError`] if a `>= 4 KiB` dense constant or
/// Section-5 `asm_resource_blob` payload is truncated or references a missing resource index.
pub fn decode_llvm_mlir_v6_with_container_slab(
    bytes: &[u8],
    container_slab: Option<&AlignedTensorSlab>,
) -> LibTpuResult<Option<(String, BTreeMap<String, AlignedTensorSlab>)>> {
    let Some((_ver, tables, root_op)) =
        parse_mlir_bytecode_container_checked(bytes, false, container_slab)?
    else {
        return Ok(None);
    };
    let mut slabs = BTreeMap::new();
    for (idx, attr) in tables.attrs.iter().enumerate() {
        if let RawV6Attr::DenseSlab(ty_idx, slab) = attr {
            let num_elems = match tables.types.get(*ty_idx) {
                Some(RawV6Type::Tensor(d, _)) => d.iter().fold(1_usize, |acc, &x| {
                    acc.saturating_mul(usize::try_from(x.max(1)).unwrap_or(1))
                }),
                _ => 1,
            };
            if num_elems > 1 {
                slabs.insert(format!("__libtpu_slab_{idx}"), slab.clone());
            }
        }
    }
    let text = render_v6_module_text(&tables, &root_op);
    Ok(Some((text, slabs)))
}

/// Renders a decoded [`V6OpNode`] `builtin.module` and [`V6Tables`] into canonical textual MLIR.
///
/// # Arguments
///
/// * `tables` - Decoded Section-2 and Section-8 tables.
/// * `root_op` - Decoded root `builtin.module` [`V6OpNode`].
#[allow(clippy::too_many_lines)]
fn render_v6_module_text(tables: &V6Tables, root_op: &V6OpNode) -> String {
    // Extract module name & functions
    let mod_name = root_op
        .prop_idx
        .and_then(|pi| tables.props.get(pi))
        .and_then(|pv| pv.first().copied())
        .filter(|&v| (v & 1) != 0)
        .and_then(|v| match tables.attrs.get(usize::try_from(v >> 1).ok()?) {
            Some(RawV6Attr::Str(s)) if !s.is_empty() => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| String::from("jax_module"));
    let mut mod_attrs = Vec::new();
    if let Some(di) = root_op.dict_attr_idx {
        if let Some(np) = tables
            .dict_get(di, "mhlo.num_partitions")
            .and_then(|vi| tables.attr_as_i64(vi))
        {
            mod_attrs.push(format!("mhlo.num_partitions = {np} : i32"));
        }
        if let Some(nr) = tables
            .dict_get(di, "mhlo.num_replicas")
            .and_then(|vi| tables.attr_as_i64(vi))
        {
            mod_attrs.push(format!("mhlo.num_replicas = {nr} : i32"));
        }
    }
    if let Some(mod_reg) = root_op.regions.first() {
        for fn_op in &mod_reg.ops {
            if fn_op.name != "func.func" {
                continue;
            }
            let fp = fn_op
                .prop_idx
                .and_then(|pi| tables.props.get(pi))
                .map_or(&[][..], Vec::as_slice);
            let res_slot = if fp.len() >= 6 { 3 } else { 2 };
            let has_manual_comp = fn_op
                .regions
                .first()
                .is_some_and(|r| r.ops.iter().any(|o| o.name == "sdy.manual_computation"));
            for slot in [0, res_slot] {
                if let Some(&ra_raw) = fp.get(slot) {
                    let raw_adj = if (ra_raw & 1) != 0
                        && usize::try_from(ra_raw).unwrap_or(usize::MAX) >= tables.attrs.len()
                    {
                        ra_raw >> 1
                    } else {
                        ra_raw
                    };
                    let ra_idx = usize::try_from(raw_adj).unwrap_or(usize::MAX);
                    if let Some(RawV6Attr::Array(dicts)) = tables.attrs.get(ra_idx) {
                        for &d_idx in dicts {
                            if let Some(RawV6Attr::Dict(pairs)) = tables.attrs.get(d_idx) {
                                for &(k_i, v_i) in pairs {
                                    if let Some(RawV6Attr::Str(ks)) = tables.attrs.get(k_i)
                                        && ks.contains("sharding")
                                    {
                                        match tables.attrs.get(v_i) {
                                            Some(RawV6Attr::Str(vs))
                                                if !vs.is_empty()
                                                    && !vs.contains("manual")
                                                    && !vs.contains("replicated") =>
                                            {
                                                let entry = format!("mhlo.sharding = \"{vs}\"");
                                                if !mod_attrs.contains(&entry) {
                                                    mod_attrs.push(entry);
                                                }
                                            }
                                            Some(RawV6Attr::SdyTensorSharding(_, _))
                                                if !has_manual_comp =>
                                            {
                                                let s = tables
                                                    .fmt_sdy_tensor_sharding_as_op_sharding(v_i);
                                                let entry = format!("mhlo.sharding = \"{s}\"");
                                                if !mod_attrs.contains(&entry) {
                                                    mod_attrs.push(entry);
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let module_header_suffix = if mod_attrs.is_empty() {
        String::new()
    } else {
        format!(" attributes {{{}}}", mod_attrs.join(", "))
    };

    let mut out = String::new();
    let _ = writeln!(out, "module @{mod_name}{module_header_suffix} {{");
    let mut next_tmp = 0_usize;
    let mut has_sdy_mesh = false;
    if let Some(mod_reg) = root_op.regions.first() {
        for top_op in &mod_reg.ops {
            if top_op.name == "sdy.mesh" {
                has_sdy_mesh = true;
                let mp = top_op
                    .prop_idx
                    .and_then(|pi| tables.props.get(pi))
                    .map_or(&[][..], Vec::as_slice);
                let mut m_name = "mesh";
                let mut axes_parts = Vec::new();
                for &pv in mp {
                    let idx = usize::try_from(
                        if (pv & 1) != 0
                            && usize::try_from(pv).unwrap_or(usize::MAX) >= tables.attrs.len()
                        {
                            pv >> 1
                        } else {
                            pv
                        },
                    )
                    .unwrap_or(usize::MAX);
                    match tables.attrs.get(idx) {
                        Some(RawV6Attr::Str(s)) if !s.is_empty() => m_name = s.as_str(),
                        Some(RawV6Attr::SdyMesh(axis_idxs)) => {
                            for &ai in axis_idxs {
                                if let Some(RawV6Attr::SdyMeshAxis(anm, asz)) = tables.attrs.get(ai)
                                {
                                    axes_parts.push(format!("\"{anm}\"={asz}"));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !axes_parts.is_empty() {
                    let _ = writeln!(out, "  sdy.mesh @{m_name} = <[{}]>", axes_parts.join(", "));
                }
            }
        }
        for fn_op in &mod_reg.ops {
            if fn_op.name != "func.func" {
                continue;
            }
            let fp = fn_op
                .prop_idx
                .and_then(|pi| tables.props.get(pi))
                .map_or(&[][..], Vec::as_slice);
            let decode_opt_array = |raw_v: u64| -> Option<&[usize]> {
                if raw_v == 0 {
                    return None;
                }
                let sh_i = usize::try_from(raw_v >> 1).unwrap_or(usize::MAX);
                if (raw_v & 1) != 0
                    && let Some(RawV6Attr::Array(arr)) = tables.attrs.get(sh_i)
                {
                    return Some(arr.as_slice());
                }
                let dir_i = usize::try_from(raw_v).unwrap_or(usize::MAX);
                match tables.attrs.get(dir_i) {
                    Some(RawV6Attr::Array(arr)) => Some(arr.as_slice()),
                    _ => None,
                }
            };
            let fn_ty_opt = fp.iter().find_map(|&pv| {
                let i = usize::try_from(pv).unwrap_or(usize::MAX);
                match tables.attrs.get(i) {
                    Some(RawV6Attr::TypeRef(ti)) => match tables.types.get(*ti) {
                        Some(RawV6Type::Func(ins, outs)) => Some((ins.clone(), outs.clone())),
                        _ => None,
                    },
                    _ => None,
                }
            });
            let decode_vis_str = |raw_v: u64| -> Option<&str> {
                if raw_v == 0 {
                    return None;
                }
                if (raw_v & 1) != 0
                    && let Some(RawV6Attr::Str(s)) = tables
                        .attrs
                        .get(usize::try_from(raw_v >> 1).unwrap_or(usize::MAX))
                    && matches!(s.as_str(), "private" | "public" | "nested")
                {
                    return Some(s.as_str());
                }
                match tables
                    .attrs
                    .get(usize::try_from(raw_v).unwrap_or(usize::MAX))
                {
                    Some(RawV6Attr::Str(s))
                        if matches!(s.as_str(), "private" | "public" | "nested") =>
                    {
                        Some(s.as_str())
                    }
                    _ => None,
                }
            };
            let (name_slot, vis) = if fp.len() <= 4 {
                (fp.len().saturating_sub(1), "public ")
            } else {
                let vis_start = if fp.len() >= 6 { 5 } else { 4 };
                let vis_opt = fp.iter().skip(vis_start).copied().find_map(decode_vis_str);
                let vis_s = if vis_opt == Some("private") {
                    "private "
                } else {
                    "public "
                };
                let slot = if fp.len() >= 6 {
                    4
                } else if fp.get(3).copied() == Some(1) && vis_opt.is_some() {
                    2
                } else {
                    3
                };
                (slot, vis_s)
            };
            let fn_name = if let Some(&nv) = fp.get(name_slot)
                && let Some(RawV6Attr::Str(s)) =
                    tables.attrs.get(usize::try_from(nv).unwrap_or(usize::MAX))
                && !s.is_empty()
            {
                s.as_str()
            } else {
                "main"
            };
            let (in_tys, out_tys) = fn_ty_opt.unwrap_or_default();
            let extract_sharding_from_dict = |d_idx: usize| -> Option<String> {
                let RawV6Attr::Dict(pairs) = tables.attrs.get(d_idx)? else {
                    return None;
                };
                for &(k_i, v_i) in pairs {
                    if let Some(RawV6Attr::Str(ks)) = tables.attrs.get(k_i)
                        && ks.contains("sharding")
                    {
                        match tables.attrs.get(v_i) {
                            Some(RawV6Attr::Str(vs)) if !vs.is_empty() => return Some(vs.clone()),
                            Some(RawV6Attr::SdyTensorSharding(_, _)) => {
                                return Some(tables.fmt_sdy_tensor_sharding_as_op_sharding(v_i));
                            }
                            _ => {}
                        }
                    }
                }
                None
            };
            let arg_dict_slice = fp.first().copied().and_then(decode_opt_array).or_else(|| {
                fn_op
                    .dict_attr_idx
                    .and_then(|di| tables.dict_get(di, "arg_attrs"))
                    .and_then(|ai| match tables.attrs.get(ai) {
                        Some(RawV6Attr::Array(arr)) => Some(arr.as_slice()),
                        _ => None,
                    })
            });
            let res_prop_slot = if name_slot >= 4 { 3 } else { 2 };
            let res_dict_slice = fp.get(res_prop_slot).copied().and_then(decode_opt_array);
            let should_emit_func_sharding = |sh: &str| -> bool {
                has_sdy_mesh
                    || in_tys.len() >= 2
                    || sh.contains("replicated")
                    || sh.contains("last_tile_dim")
            };
            let mut ssa_names = Vec::with_capacity(in_tys.len() + 16);
            let mut arg_decls = Vec::with_capacity(in_tys.len());
            for (idx, &ti) in in_tys.iter().enumerate() {
                let anm = format!("%arg{idx}");
                let mut arg_attr_parts: Vec<String> = Vec::new();
                if let Some(d_idx) = arg_dict_slice.and_then(|arr| arr.get(idx).copied()) {
                    if let Some(sh) = extract_sharding_from_dict(d_idx)
                        && should_emit_func_sharding(&sh)
                    {
                        arg_attr_parts.push(format!("mhlo.sharding = \"{sh}\""));
                    }
                    tables.append_arg_donation_attrs(d_idx, &mut arg_attr_parts);
                }
                let attr_suffix = if arg_attr_parts.is_empty() {
                    String::new()
                } else {
                    format!(" {{{}}}", arg_attr_parts.join(", "))
                };
                arg_decls.push(format!("{anm}: {}{attr_suffix}", tables.fmt_type(ti, 0)));
                ssa_names.push(anm);
            }
            let mut ret_strs = Vec::with_capacity(out_tys.len());
            for (idx, &ti) in out_tys.iter().enumerate() {
                let sh_suffix = if let Some(sh) = res_dict_slice
                    .and_then(|arr| arr.get(idx).copied())
                    .and_then(extract_sharding_from_dict)
                    && should_emit_func_sharding(&sh)
                {
                    format!(" {{mhlo.sharding = \"{sh}\"}}")
                } else {
                    String::new()
                };
                ret_strs.push(format!("{}{sh_suffix}", tables.fmt_type(ti, 0)));
            }
            let ret_sig = if ret_strs.is_empty() {
                String::from("()")
            } else if let [single_ret] = ret_strs.as_slice()
                && !single_ret.contains('{')
            {
                single_ret.clone()
            } else {
                format!("({})", ret_strs.join(", "))
            };
            let _ = writeln!(
                out,
                "  func.func {vis}@{fn_name}({}) -> {ret_sig} {{",
                arg_decls.join(", ")
            );
            if let Some(fn_reg) = fn_op.regions.first() {
                emit_v6_ops(
                    &fn_reg.ops,
                    tables,
                    &mut ssa_names,
                    &mut next_tmp,
                    4,
                    &mut out,
                );
            }
            let _ = writeln!(out, "  }}");
        }
    }
    let _ = writeln!(out, "}}");
    out
}

#[cfg(test)]
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::mlir_bytecode::encode_mlir_prefix_varint;

    fn uv(v: u64) -> Vec<u8> {
        encode_mlir_prefix_varint(v)
    }

    #[allow(clippy::cast_sign_loss)]
    fn sv(v: i64) -> Vec<u8> {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        encode_mlir_prefix_varint(zz)
    }

    fn ulist(vals: &[u64]) -> Vec<u8> {
        let mut out = uv(vals.len() as u64);
        for &x in vals {
            out.extend(uv(x));
        }
        out
    }

    fn slist(vals: &[i64]) -> Vec<u8> {
        let mut out = uv(vals.len() as u64);
        for &x in vals {
            out.extend(sv(x));
        }
        out
    }

    fn b64_encode(raw: &[u8]) -> String {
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

    fn build_section(id: u8, data: &[u8], align: Option<u64>) -> Vec<u8> {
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

    #[test]
    fn test_llvm_v6_varints_types_attrs_and_table_helpers() {
        let mut empty_cur: &[u8] = &[];
        assert_eq!(read_svarint(&mut empty_cur), None);
        assert_eq!(read_svarint_list(&mut empty_cur), None);
        assert_eq!(read_uvarint_list(&mut empty_cur), None);
        assert_eq!(read_dict_pairs(&mut empty_cur), None);

        let mut short_signed_list: &[u8] = &uv(2);
        assert_eq!(read_svarint_list(&mut short_signed_list), None);
        let mut short_unsigned_list: &[u8] = &uv(2);
        assert_eq!(read_uvarint_list(&mut short_unsigned_list), None);
        let mut trunc_dict1: &[u8] = &uv(1);
        assert_eq!(read_dict_pairs(&mut trunc_dict1), None);
        let mut d_buf = uv(1);
        d_buf.extend(uv(0));
        let mut trunc_dict2: &[u8] = &d_buf;
        assert_eq!(read_dict_pairs(&mut trunc_dict2), None);

        assert!(matches!(
            decode_v6_type("builtin", &[]),
            RawV6Type::Float("f32")
        ));
        for tag in [
            0_u64, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 99,
        ] {
            let mut pl = uv(tag);
            pl.extend(uv(1));
            pl.extend(slist(&[2, -1]));
            pl.extend(uv(0));
            let _ = decode_v6_type("vhlo", &pl);
            let _ = decode_v6_type("stablehlo", &pl);
        }
        for tag in [0_u64, 1, 2, 3, 4, 6, 9, 10, 11, 13, 14, 15, 19, 99] {
            let mut pl = uv(tag);
            pl.extend(uv((16 << 2) | 2));
            pl.extend(slist(&[4]));
            pl.extend(uv(0));
            pl.extend(uv(0));
            let _ = decode_v6_type("builtin", &pl);
        }

        let strings = vec![String::from("alpha"), String::from("beta")];
        assert!(matches!(
            decode_v6_attr("builtin", &[], &strings),
            Ok(RawV6Attr::Opaque)
        ));
        for dir_code in 0..=6_u64 {
            let mut p1 = uv(3);
            p1.extend(uv(dir_code));
            let _ = decode_v6_attr("vhlo", &p1, &strings);
            let mut p2 = uv(2);
            p2.extend(uv(dir_code));
            let _ = decode_v6_attr("stablehlo", &p2, &strings);
        }
        for tag in [1_u64, 6, 9, 14, 15, 17, 99] {
            let mut pl = uv(tag);
            pl.extend(uv(1));
            pl.extend(uv(0));
            pl.extend(uv(1));
            pl.push(7);
            let _ = decode_v6_attr("vhlo", &pl, &strings);
        }
        for tag in [0_u64, 5, 99] {
            let mut pl = uv(tag);
            for _ in 0..4 {
                pl.extend(slist(&[0]));
            }
            let _ = decode_v6_attr("mhlo", &pl, &strings);
        }
        for tag in [0_u64, 1, 2, 3, 4, 6, 7, 8, 9, 17, 18, 99] {
            let mut pl = uv(tag);
            pl.extend(uv(0));
            pl.extend(uv(1));
            pl.extend(uv(1));
            pl.push(42);
            let _ = decode_v6_attr("builtin", &pl, &strings);
        }

        let tables = V6Tables {
            types: vec![
                RawV6Type::Int(32, 0),
                RawV6Type::Int(16, 2),
                RawV6Type::Index,
                RawV6Type::Token,
                RawV6Type::Float("f32"),
                RawV6Type::Float("f64"),
                RawV6Type::Int(1, 0),
                RawV6Type::Int(64, 0),
                RawV6Type::Complex(4),
                RawV6Type::Tensor(vec![], 4),
                RawV6Type::Tensor(vec![2, -1], 4),
                RawV6Type::Tuple(vec![0, 4]),
                RawV6Type::Func(vec![0], vec![4]),
                RawV6Type::Tensor(vec![2], 0),
                RawV6Type::Tensor(vec![2], 5),
                RawV6Type::Tensor(vec![2], 7),
                RawV6Type::Tensor(vec![0], 0),
                RawV6Type::Tensor(vec![1], 6),
                RawV6Type::Float("bf16"),
                RawV6Type::Tensor(vec![2], 18),
            ],
            attrs: vec![
                RawV6Attr::DenseArray(0, vec![]),
                RawV6Attr::DenseArray(2, [1_i64.to_le_bytes(), 2_i64.to_le_bytes()].concat()),
                RawV6Attr::DenseArray(2, [3_i32.to_le_bytes(), 4_i32.to_le_bytes()].concat()),
                RawV6Attr::DenseArray(2, vec![5, 6]),
                RawV6Attr::DenseElements(13, 9_i32.to_le_bytes().to_vec()),
                RawV6Attr::DenseElements(13, [1_i32.to_le_bytes(), 2_i32.to_le_bytes()].concat()),
                RawV6Attr::DenseElements(15, [7_i64.to_le_bytes(), 8_i64.to_le_bytes()].concat()),
                RawV6Attr::DenseElements(16, 1_i32.to_le_bytes().to_vec()),
                RawV6Attr::DenseElements(0, 5_i32.to_le_bytes().to_vec()),
                RawV6Attr::Int(11),
                RawV6Attr::Unit,
                RawV6Attr::Array(vec![9, 10]),
                RawV6Attr::Channel(42),
                RawV6Attr::Str(String::from("my_key")),
                RawV6Attr::Dict(vec![(10, 9), (13, 9)]),
                RawV6Attr::DenseElements(
                    10,
                    [f32::NAN.to_le_bytes(), 1.5_f32.to_le_bytes()].concat(),
                ),
                RawV6Attr::DenseElements(9, vec![]),
                RawV6Attr::DenseElements(
                    14,
                    [1.25_f64.to_le_bytes(), 2.5_f64.to_le_bytes()].concat(),
                ),
                RawV6Attr::DenseElements(5, vec![]),
                RawV6Attr::DenseElements(17, vec![1]),
                RawV6Attr::DenseElements(17, vec![0]),
                RawV6Attr::DenseElements(0, vec![]),
                RawV6Attr::DenseElements(7, vec![]),
                RawV6Attr::DenseElements(19, vec![1, 2]),
            ],
            props: vec![],
        };
        assert_eq!(tables.fmt_type(0, 9), "tensor<f32>");
        for ti in 0..=tables.types.len() {
            assert_ne!(tables.fmt_type(ti, 0), "");
        }
        for ai in 0..=12 {
            let _ = tables.attr_as_i64_vec(ai);
        }
        assert_eq!(tables.attr_as_i64(9), Some(11));
        assert_eq!(tables.attr_as_i64(12), Some(42));
        assert_eq!(tables.attr_as_i64(10), None);
        assert_eq!(tables.dict_get(10, "my_key"), None);
        assert_eq!(tables.dict_get(14, "my_key"), Some(9));
        assert_eq!(tables.dict_get(14, "missing"), None);
        assert_eq!(tables.fmt_dense_elements(10), None);
        for di in [4, 5, 6, 15, 16, 17, 18, 19, 20, 21, 22, 23] {
            assert!(tables.fmt_dense_elements(di).is_some());
        }
    }

    #[test]
    fn test_llvm_v6_ir_parser_op_emitters_and_mosaic_lowering() {
        assert_eq!(
            decode_base64_bytes("QUJD\n+/09=="),
            Some(vec![65, 66, 67, 251, 253, 61])
        );
        assert_eq!(decode_base64_bytes("@@@"), None);

        let reg_ops = vec![String::from("func.return")];
        assert!(parse_ir_op(&[], 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&uv(0), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0]].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x01], uv(0)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x40], uv(0)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x02], uv(0)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x02], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x04], uv(0)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x04], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x08], uv(0)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x08], uv(0), uv(1)].concat(), 0, &reg_ops, 6).is_none());
        assert!(parse_ir_op(&[uv(0), vec![0x10], uv(0)].concat(), 0, &reg_ops, 6).is_none());

        // Empty region (`nb == 0`)
        assert!(parse_ir_region(&[], 0, &reg_ops, 6, false).is_none());
        let empty_reg = parse_ir_region(&uv(0), 0, &reg_ops, 6, true);
        assert!(empty_reg.is_some());
        assert!(parse_ir_region(&uv(1), 0, &reg_ops, 6, false).is_none());
        assert!(parse_ir_region(&[uv(1), uv(0)].concat(), 0, &reg_ops, 6, false).is_none());
        assert!(parse_ir_region(&[uv(1), uv(0), uv(1)].concat(), 0, &reg_ops, 6, false).is_none());
        // Region with 2 blocks (`b_idx == 0` and `b_idx == 1`), `ver >= 3` & `ver < 3`
        let mut r_v6 = Vec::new();
        r_v6.extend(uv(2)); // 2 blocks
        r_v6.extend(uv(2)); // nv
        // block 0: 1 op, has_args=1
        r_v6.extend(uv((1 << 1) | 1));
        r_v6.extend(uv(2)); // 2 args
        r_v6.extend(uv(0)); // arg0 without loc
        r_v6.extend(uv(1)); // arg1 with loc
        r_v6.extend(uv(0)); // loc
        r_v6.push(0); // u_flag
        // op in block 0: mask with 0x01|0x02|0x04|0x08|0x40, unknown op_id=5
        r_v6.extend(uv(5));
        r_v6.push(0x01 | 0x02 | 0x04 | 0x08 | 0x40);
        r_v6.extend(uv(0)); // loc
        r_v6.extend(uv(0)); // dict
        r_v6.extend(uv(0)); // prop
        r_v6.extend(ulist(&[0])); // result_types
        r_v6.extend(ulist(&[0])); // operands
        r_v6.extend(ulist(&[0])); // successors
        // block 1: 1 op, has_args=1
        r_v6.extend(uv((1 << 1) | 1));
        r_v6.extend(uv(1));
        r_v6.extend(uv(0));
        r_v6.push(0);
        r_v6.extend(uv(0));
        r_v6.push(0);
        r_v6.extend(uv(0));
        assert!(parse_ir_region(&r_v6, 0, &reg_ops, 6, false).is_some());
        // Truncated u_flag in ver >= 3
        let trunc_u = [uv(1), uv(1), uv(1), uv(1), uv(0)].concat();
        assert!(parse_ir_region(&trunc_u, 0, &reg_ops, 6, false).is_none());
        let trunc_tl_loc = [uv(1), uv(1), uv(1), uv(1), uv(1)].concat();
        assert!(parse_ir_region(&trunc_tl_loc, 0, &reg_ops, 6, false).is_none());
        let trunc_op_in_blk = [uv(1), uv(0), uv(2)].concat();
        assert!(parse_ir_region(&trunc_op_in_blk, 0, &reg_ops, 6, false).is_none());

        // `ver < 3` region block args (2 blocks + truncated paths)
        let mut r_v2 = Vec::new();
        r_v2.extend(uv(2));
        r_v2.extend(uv(2));
        r_v2.extend(uv(1)); // 0 ops, has_args=1
        r_v2.extend(uv(1)); // 1 arg
        r_v2.extend(uv(0)); // ty
        r_v2.extend(uv(0)); // loc
        r_v2.extend(uv(1)); // block 1: 0 ops, has_args=1
        r_v2.extend(uv(1));
        r_v2.extend(uv(0));
        r_v2.extend(uv(0));
        assert!(parse_ir_region(&r_v2, 0, &reg_ops, 2, false).is_some());
        assert!(
            parse_ir_region(
                &[uv(1), uv(1), uv(1), uv(1)].concat(),
                0,
                &reg_ops,
                2,
                false
            )
            .is_none()
        );
        assert!(
            parse_ir_region(
                &[uv(1), uv(1), uv(1), uv(1), uv(0)].concat(),
                0,
                &reg_ops,
                2,
                false
            )
            .is_none()
        );

        // `parse_ir_op` with isolated sub-section `4` AND inline region
        let sub_reg = uv(0); // empty region
        let mut iso_op = Vec::new();
        iso_op.extend(uv(0));
        iso_op.push(0x10);
        iso_op.extend(uv(0));
        iso_op.extend(uv((1 << 1) | 1)); // 1 isolated region
        iso_op.push(4);
        iso_op.extend(uv(sub_reg.len() as u64));
        iso_op.extend_from_slice(&sub_reg);
        assert!(parse_ir_op(&iso_op, 0, &reg_ops, 6).is_some());
        // Truncated sub-section 4
        let trunc_iso = iso_op.get(..iso_op.len() - 1).unwrap_or_default();
        assert!(parse_ir_op(trunc_iso, 0, &reg_ops, 6).is_none());
        let bad_iso = [uv(0), vec![0x10], uv(0), uv(3), vec![4]].concat();
        assert!(parse_ir_op(&bad_iso, 0, &reg_ops, 6).is_none());
        let bad_iso_reg = [uv(0), vec![0x10], uv(0), uv(3), vec![4], uv(1), uv(1)].concat();
        assert!(parse_ir_op(&bad_iso_reg, 0, &reg_ops, 6).is_none());
        // Inline non-isolated region (`is_iso = false`)
        let inl_op = [uv(0), vec![0x10], uv(0), uv(2), uv(0)].concat();
        assert!(parse_ir_op(&inl_op, 0, &reg_ops, 4).is_some());
        let bad_inl_op = [uv(0), vec![0x10], uv(0), uv(2)].concat();
        assert!(parse_ir_op(&bad_inl_op, 0, &reg_ops, 4).is_none());

        // Exercise `emit_v6_op` & `emit_v6_ops` across all op mnemonics & branches
        let tables = V6Tables {
            types: vec![
                RawV6Type::Tensor(vec![4], 1),
                RawV6Type::Float("f32"),
                RawV6Type::Int(1, 0),
                RawV6Type::Tensor(vec![], 2),
                RawV6Type::Token,
            ],
            attrs: vec![
                RawV6Attr::DenseElements(0, [1.0_f32.to_le_bytes(); 4].concat()),
                RawV6Attr::DotDims(vec![], vec![], vec![1], vec![0]),
                RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()),
                RawV6Attr::CmpDir("LT"),
                RawV6Attr::Int(1),
                RawV6Attr::SymRef(String::from("sub_fn")),
                RawV6Attr::Str(String::from("dict_fn")),
                RawV6Attr::Str(String::from("callee")),
                RawV6Attr::Dict(vec![(7, 6)]),
                RawV6Attr::Str(String::from("mhlo.sharding")),
                RawV6Attr::Str(String::from("{replicated}")),
                RawV6Attr::Dict(vec![(9, 10)]),
                RawV6Attr::Str(String::from(
                    "{\"custom_call_config\":{\"body\":\"invalid\"}}",
                )),
                RawV6Attr::Str(String::from("my_custom_op")),
                RawV6Attr::Dict(vec![(7, 12)]),
                RawV6Attr::Str(String::new()),
                RawV6Attr::Str(String::from("123")),
                RawV6Attr::Dict(vec![(7, 9)]),
            ],
            props: vec![
                vec![0],                                       // 0: dense attr 0
                vec![99],                                      // 1: missing attr
                vec![2, 2, 0, 2, 2],                           // 2: 5-prop dot_general
                vec![1],                                       // 3: DotDims attr 1
                vec![2, 2, 2],                                 // 4: slice
                vec![0, 3],                                    // 5: compare LT
                vec![4],                                       // 6: get_tuple_element Int(1)
                vec![5],                                       // 7: func.call SymRef
                vec![1, 12, 13], // 8: custom_call prop(1)=body, prop(2)=target
                vec![0, (12 << 1) | 1, 15, 16, (13 << 1) | 1], // 9: custom_call shifted body + fallback target
                vec![4, 4, 4, 4, 4],                           // 10: collectives
                vec![4; 17],                                   // 11: 17-prop convolution
                vec![(2 << 1) | 1], // 12: <17-prop convolution with odd stride prop
            ],
        };
        let simple_ret = V6Region {
            is_isolated: false,
            arg_types: vec![0],
            ops: vec![V6OpNode {
                name: String::from("stablehlo.return"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![],
                operands: vec![0, 99],
                regions: vec![],
            }],
        };
        let iso_ret = V6Region {
            is_isolated: true,
            arg_types: vec![],
            ops: vec![V6OpNode {
                name: String::from("func.return"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            }],
        };
        let op_nodes = vec![
            V6OpNode {
                name: String::from("func.return"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.constant"),
                dict_attr_idx: None,
                prop_idx: Some(0),
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.constant"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(3),
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.broadcast_in_dim"),
                dict_attr_idx: None,
                prop_idx: Some(0),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.transpose"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.slice"),
                dict_attr_idx: None,
                prop_idx: Some(4),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.dynamic_slice"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.compare"),
                dict_attr_idx: None,
                prop_idx: Some(5),
                result_types: vec![3],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.compare"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.get_tuple_element"),
                dict_attr_idx: None,
                prop_idx: Some(6),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.get_tuple_element"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.reduce"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![simple_ret.clone()],
            },
            V6OpNode {
                name: String::from("stablehlo.reduce"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.while"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![0],
                regions: vec![simple_ret.clone(), iso_ret.clone()],
            },
            V6OpNode {
                name: String::from("stablehlo.while"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0, 0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.case"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![0],
                regions: vec![simple_ret.clone(), iso_ret],
            },
            V6OpNode {
                name: String::from("stablehlo.case"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0, 0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: None,
                prop_idx: Some(7),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: Some(8),
                prop_idx: Some(1),
                result_types: vec![0, 0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: Some(0),
                prop_idx: None,
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(11),
                prop_idx: Some(8),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(17),
                prop_idx: Some(9),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(14),
                prop_idx: None,
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(0),
                prop_idx: None,
                result_types: vec![0],
                operands: vec![],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.send"),
                dict_attr_idx: None,
                prop_idx: Some(6),
                result_types: vec![4],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.recv"),
                dict_attr_idx: None,
                prop_idx: Some(6),
                result_types: vec![0, 4],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.all_reduce"),
                dict_attr_idx: None,
                prop_idx: Some(10),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![simple_ret.clone()],
            },
            V6OpNode {
                name: String::from("stablehlo.reduce_scatter"),
                dict_attr_idx: None,
                prop_idx: Some(10),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![simple_ret],
            },
            V6OpNode {
                name: String::from("stablehlo.all_reduce"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.all_gather"),
                dict_attr_idx: None,
                prop_idx: Some(10),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.all_to_all"),
                dict_attr_idx: None,
                prop_idx: Some(10),
                result_types: vec![0],
                operands: vec![0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.convolution"),
                dict_attr_idx: None,
                prop_idx: Some(11),
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.convolution"),
                dict_attr_idx: None,
                prop_idx: Some(12),
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.convolution"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.add"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![0, 0],
                operands: vec![0, 0],
                regions: vec![],
            },
            V6OpNode {
                name: String::from("stablehlo.nop"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![],
                operands: vec![],
                regions: vec![],
            },
        ];
        let mut ssa = vec![String::from("%arg0")];
        let mut tmp = 0_usize;
        let mut emitted = String::new();
        emit_v6_ops(&op_nodes, &tables, &mut ssa, &mut tmp, 2, &mut emitted);
        assert!(emitted.contains("stablehlo.convolution"));
        assert!(emitted.contains("stablehlo.reduce_scatter"));

        // `try_emit_mosaic_custom_call` error & full kernel paths
        let mut m_out = String::new();
        assert_eq!(
            try_emit_mosaic_custom_call(
                "no_body",
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_out
            ),
            None
        );
        assert_eq!(
            try_emit_mosaic_custom_call(
                "\"body\":123",
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_out
            ),
            None
        );
        assert_eq!(
            try_emit_mosaic_custom_call(
                "\"body\":\"unterminated",
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_out
            ),
            None
        );
        assert_eq!(
            try_emit_mosaic_custom_call(
                "\"body\":\"@@@\"",
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_out
            ),
            None
        );
        assert_eq!(
            try_emit_mosaic_custom_call(
                "\"body\":\"QUJD\"",
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_out
            ),
            None
        );
    }

    /// Dialect specification tuple `(dialect_name, optional_inline_version, registered_op_names)` for test containers.
    type DialectTestSpec<'a> = (&'a str, Option<&'a [u8]>, &'a [&'a str]);

    /// Attribute specification tuple `(dialect_idx, has_custom_encoding, raw_payload_bytes)` for test containers.
    type AttrTestSpec = (usize, bool, Vec<u8>);

    /// Builds a valid `ML\xefR` bytecode container from high-level string/dialect/attr/type/IR/prop components.
    ///
    /// # Arguments
    ///
    /// * `ver` - MLIR bytecode container version (`0..=6`).
    /// * `producer` - Producer header string (`"MLIR20"`, `"StableHLO_v1"`, etc.).
    /// * `strings` - Section `0` string table entries.
    /// * `dialects` - Section `1` dialect and registered op entries.
    /// * `attrs` - Section `2`/`3` attribute entries.
    /// * `types` - Section `2`/`3` type entries.
    /// * `props` - Section `8` operation property varint vectors.
    /// * `root_ir` - Section `4` serialized root operation bitstream.
    /// * `align_s0` - Whether to emit Section `0` with explicit 4-byte `0xCB` alignment padding.
    #[allow(clippy::too_many_arguments)]
    fn build_container(
        ver: u64,
        producer: &str,
        strings: &[&str],
        dialects: &[DialectTestSpec<'_>],
        attrs: &[AttrTestSpec],
        types: &[(usize, Vec<u8>)],
        props: &[Vec<u64>],
        root_ir: &[u8],
        align_s0: bool,
    ) -> Vec<u8> {
        let mut out = MLIR_BYTECODE_MAGIC.to_vec();
        out.extend(uv(ver));
        out.extend_from_slice(producer.as_bytes());
        out.push(0);

        // Section 0: Strings (reverse lengths, then concatenated bytes)
        let mut s0 = uv(strings.len() as u64);
        for s in strings.iter().rev() {
            s0.extend(uv((s.len() + 1) as u64));
        }
        for s in strings {
            s0.extend_from_slice(s.as_bytes());
            s0.push(0);
        }
        if align_s0 {
            let mut hdr = vec![0x80_u8];
            hdr.extend(uv(s0.len() as u64));
            hdr.extend(uv(4));
            while (out.len() + hdr.len()) % 4 != 0 {
                hdr.push(MLIR_ALIGNMENT_BYTE);
            }
            out.extend(hdr);
            out.extend(s0);
        } else {
            out.extend(build_section(0, &s0, None));
        }

        // Section 1: Dialects + ops
        let str_idx =
            |needle: &str| -> u64 { strings.iter().position(|&x| x == needle).unwrap_or(0) as u64 };
        let mut s1 = uv(dialects.len() as u64);
        let mut total_ops = 0_u64;
        for &(dname, dver, dops) in dialects {
            total_ops += dops.len() as u64;
            let si = str_idx(dname);
            if ver >= 1 {
                if let Some(vb) = dver {
                    s1.extend(uv((si << 1) | 1));
                    s1.extend(uv(vb.len() as u64));
                    s1.extend_from_slice(vb);
                } else {
                    s1.extend(uv(si << 1));
                }
            } else {
                s1.extend(uv(si));
            }
        }
        if ver >= 1 {
            s1.extend(uv(total_ops));
        }
        for (did, &(_dname, _dver, dops)) in dialects.iter().enumerate() {
            if dops.is_empty() {
                continue;
            }
            s1.extend(uv(did as u64));
            s1.extend(uv(dops.len() as u64));
            for &opn in dops {
                let oi = str_idx(opn);
                if ver >= 2 {
                    s1.extend(uv(oi << 1));
                } else {
                    s1.extend(uv(oi));
                }
            }
        }
        out.extend(build_section(1, &s1, None));

        // Section 2 & 3: AttrType & AttrTypeOffset
        let mut s2 = Vec::new();
        let mut s3 = uv(attrs.len() as u64);
        s3.extend(uv(types.len() as u64));
        for &(did, is_cust, ref bytes) in attrs {
            s3.extend(uv(did as u64));
            s3.extend(uv(1));
            s3.extend(uv(((bytes.len() as u64) << 1) | u64::from(is_cust)));
            s2.extend_from_slice(bytes);
        }
        for &(did, ref bytes) in types {
            s3.extend(uv(did as u64));
            s3.extend(uv(1));
            s3.extend(uv(((bytes.len() as u64) << 1) | 1));
            s2.extend_from_slice(bytes);
        }
        out.extend(build_section(2, &s2, None));
        out.extend(build_section(3, &s3, None));

        // Section 8: Properties
        if !props.is_empty() {
            let mut s8 = uv(props.len() as u64);
            for pv in props {
                let mut pbuf = Vec::new();
                for &x in pv {
                    pbuf.extend(uv(x));
                }
                s8.extend(uv(pbuf.len() as u64));
                s8.extend(pbuf);
            }
            out.extend(build_section(8, &s8, None));
        }

        // Section 4: kIR
        let mut s4 = uv(0);
        s4.extend_from_slice(root_ir);
        out.extend(build_section(4, &s4, None));
        out
    }

    #[test]
    fn test_llvm_v6_container_mosaic_v0_and_compiled_program() {
        // Negative container headers
        assert_eq!(decode_llvm_mlir_v6_to_text(b"not_mlir"), None);
        assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR"), None);
        assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x0dno_nul"), None);
        assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x05MLIR19\0"), None);
        assert_eq!(
            decode_llvm_mlir_v6_to_text(b"ML\xefR\x0dUnknownProd\0"),
            None
        );
        assert_eq!(decode_llvm_mlir_v6_to_text(b"ML\xefR\x0d\xff\0"), None);

        // Build a v0 `MLIR20` Mosaic container exercising EVERY Mosaic op in `try_emit_mosaic_custom_call`
        let m_strings = [
            "builtin",
            "func",
            "vector",
            "arith",
            "tpu",
            "module",
            "func",
            "load",
            "store",
            "constant",
            "broadcast",
            "addf",
            "subf",
            "mulf",
            "divf",
            "matmul",
            "return",
            "noop",
            "val_key",
        ];
        let m_dialects: &[DialectTestSpec<'_>] = &[
            ("builtin", None, &["module"]),
            ("func", None, &["func", "return"]),
            ("vector", None, &["load", "broadcast", "store"]),
            ("arith", None, &["constant", "addf", "subf", "mulf", "divf"]),
            ("tpu", None, &["matmul", "noop"]),
        ];
        // Mosaic types: 0=f32, 1=f64, 2=bf16, 3=i32, 4=index, 5=tensor<4xf32>
        let m_types = vec![
            (0, uv(99)),                                // 0: f32
            (0, uv(6)),                                 // 1: f64
            (0, uv(3)),                                 // 2: bf16
            (0, [uv(0), uv(32 << 2)].concat()),         // 3: i32
            (0, uv(1)),                                 // 4: index
            (0, [uv(13), slist(&[4]), uv(0)].concat()), // 5: tensor<4xf32>
        ];
        // Mosaic attrs:
        // 0: FloatBits(f32=0, 2.0), 1: FloatBits(f64=1, 3.0), 2: FloatBits(bf16=2, 0x4000),
        // 3: DenseElements(5, 4xf32), 4: Int(7), 5: Unit, 6: Str("val_key"), 7: Dict([(6, 0)])
        #[allow(clippy::cast_possible_wrap)]
        let m_attrs = vec![
            (
                0,
                true,
                [uv(9), uv(0), sv(i64::from(2.0_f32.to_bits()))].concat(),
            ),
            (
                0,
                true,
                [uv(9), uv(1), sv(3.0_f64.to_bits() as i64)].concat(),
            ),
            (0, true, [uv(9), uv(2), sv(0x4000)].concat()),
            (
                0,
                true,
                [uv(18), uv(5), uv(16), [1.0_f32.to_le_bytes(); 4].concat()].concat(),
            ),
            (0, true, [uv(8), uv(3), sv(7)].concat()),
            (0, false, vec![]),
            (0, true, [uv(2), uv(18)].concat()),
            (0, true, [uv(1), uv(1), uv(6), uv(0)].concat()),
        ];
        let m_props = vec![vec![1], vec![2], vec![3], vec![4], vec![5]];

        let mk_mop = |op_id: u64,
                      dict: Option<u64>,
                      prop: Option<u64>,
                      rts: &[u64],
                      opnds: &[u64]|
         -> Vec<u8> {
            let mut b = uv(op_id);
            let mut mask = 0_u8;
            if dict.is_some() {
                mask |= 0x01;
            }
            if !rts.is_empty() {
                mask |= 0x02;
            }
            if !opnds.is_empty() {
                mask |= 0x04;
            }
            if prop.is_some() {
                mask |= 0x40;
            }
            b.push(mask);
            b.extend(uv(0));
            if let Some(d) = dict {
                b.extend(uv(d));
            }
            if let Some(p) = prop {
                b.extend(uv(p));
            }
            if !rts.is_empty() {
                b.extend(ulist(rts));
            }
            if !opnds.is_empty() {
                b.extend(ulist(opnds));
            }
            b
        };
        // Op IDs in m_dialects: 0=builtin.module, 1=func.func, 2=func.return,
        // 3=vector.load, 4=vector.broadcast, 5=vector.store,
        // 6=arith.constant, 7=arith.addf, 8=arith.subf, 9=arith.mulf, 10=arith.divf,
        // 11=tpu.matmul, 12=tpu.noop
        // Note: in v0 (`ver < 5`), `prop_idx` is not read from `mask & 0x40`, so use v5 for Mosaic or dict_attr_idx!
        // `parse_mlir_bytecode_container` accepts v5 with `MLIR20` as well! Let's build Mosaic as v5 so BOTH `prop_idx` AND `dict_attr_idx` are tested, AND build a minimal v0 Mosaic container for `ver == 0`!
        let mut fn_ops_bytes = Vec::new();
        let fn_ops_list = [
            mk_mop(3, None, None, &[5], &[0]),       // vector.load %arg0
            mk_mop(6, Some(7), None, &[0], &[]),     // arith.constant via dict -> FloatBits f32
            mk_mop(6, None, Some(0), &[1], &[]),     // arith.constant -> FloatBits f64
            mk_mop(6, None, Some(1), &[2], &[]),     // arith.constant -> FloatBits bf16
            mk_mop(6, None, Some(2), &[5], &[]),     // arith.constant -> DenseElements
            mk_mop(6, None, Some(3), &[5], &[]),     // arith.constant -> Int with tensor<...>
            mk_mop(6, None, Some(3), &[4], &[]),     // arith.constant -> Int with index
            mk_mop(6, None, Some(3), &[3], &[]),     // arith.constant -> Int with i32
            mk_mop(6, None, Some(4), &[3], &[]),     // arith.constant -> Opaque fallback
            mk_mop(4, None, None, &[5], &[3]),       // vector.broadcast
            mk_mop(7, None, None, &[5], &[2, 11]),   // arith.addf
            mk_mop(8, None, None, &[5], &[12, 11]),  // arith.subf
            mk_mop(9, None, None, &[5], &[13, 11]),  // arith.mulf
            mk_mop(10, None, None, &[5], &[14, 11]), // arith.divf
            mk_mop(11, None, None, &[5], &[15, 11]), // tpu.matmul
            mk_mop(12, None, None, &[5], &[16]),     // generic tpu.noop
            mk_mop(5, None, None, &[], &[17, 1]),    // vector.store
            mk_mop(2, None, None, &[], &[]),         // func.return
        ];
        for ob in &fn_ops_list {
            fn_ops_bytes.extend_from_slice(ob);
        }
        // fn_reg: 1 block, nv=20, nops=fn_ops_list.len(), has_args=1 (2 memref args)
        let mut fn_reg = uv(1);
        fn_reg.extend(uv(20));
        fn_reg.extend(uv(((fn_ops_list.len() as u64) << 1) | 1));
        fn_reg.extend(uv(2)); // 2 args
        fn_reg.extend(uv(5 << 1));
        fn_reg.extend(uv(5 << 1));
        fn_reg.push(0); // u_flag
        fn_reg.extend(fn_ops_bytes);

        let mut fn_op = uv(1); // func.func
        fn_op.push(0x10);
        fn_op.extend(uv(0));
        fn_op.extend(uv(2)); // 1 non-isolated region
        fn_op.extend(fn_reg);

        let mut mod_reg = uv(1);
        mod_reg.extend(uv(0));
        mod_reg.extend(uv(1 << 1)); // 1 op, no args
        mod_reg.extend(fn_op);

        let mut root_ir = uv(0); // builtin.module
        root_ir.push(0x10);
        root_ir.extend(uv(0));
        root_ir.extend(uv(2));
        root_ir.extend(mod_reg);

        let mosaic_v5 = build_container(
            5, "MLIR20", &m_strings, m_dialects, &m_attrs, &m_types, &m_props, &root_ir, false,
        );
        let mosaic_b64 = b64_encode(&mosaic_v5);

        // Also test v0 Mosaic with 0 memref args (`num_memref_args == 0` -> returns `None`)
        let empty_fn_reg = [uv(1), uv(0), uv(0)].concat();
        let empty_fn_op = [uv(1), vec![0x10], uv(0), uv(2), empty_fn_reg].concat();
        let empty_mod_reg = [uv(1), uv(0), uv(2), empty_fn_op].concat();
        let empty_root = [uv(0), vec![0x10], uv(0), uv(2), empty_mod_reg].concat();
        let mosaic_v0_zero_args = build_container(
            0,
            "MLIR19",
            &["builtin", "func", "module", "func"],
            &[("builtin", None, &["module"]), ("func", None, &["func"])],
            &[],
            &[],
            &[],
            &empty_root,
            false,
        );
        let zero_args_cfg = format!("{{\"body\":\"{}\"}}", b64_encode(&mosaic_v0_zero_args));
        let mut tmp = 0_usize;
        let mut zero_out = String::new();
        assert_eq!(
            try_emit_mosaic_custom_call(
                &zero_args_cfg,
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut zero_out
            ),
            None
        );

        // Now build a full v6 `StableHLO` container with:
        // - aligned Section 0 (`0x80`), dialect inline version (`dv & 1`), `vhlo` (`func_v1`, `call_v1`, `add_v1`) + `builtin` (`module`) + `stablehlo` (`custom_call`, `return`)
        // - `SymRefAttrIdx` pointing to `Str` AND `SymRefAttrIdx` pointing to non-Str (string-table fallback)
        // - module `mhlo.num_partitions`, `mhlo.num_replicas`, `res_attrs` `mhlo.sharding`
        // - 3 `func.func`s (private 0-result, public 1-result calling Mosaic `tpu_custom_call`, public 2-result) + 1 non-`func.func` op in module
        let v6_strings = [
            "builtin",
            "vhlo",
            "stablehlo",
            "func",
            "module",
            "func_v1",
            "call_v1",
            "add_v1",
            "custom_call",
            "func.return",
            "my_mod",
            "mhlo.num_partitions",
            "mhlo.num_replicas",
            "mhlo.sharding",
            "{devices=[2,2]<=[4]}",
            "helper",
            "private",
            "main",
            "two_out",
            "tpu_custom_call",
        ];
        let mosaic_json = format!("{{\"custom_call_config\":{{\"body\":\"{mosaic_b64}\"}}}}");
        let mut dyn_strings: Vec<&str> = v6_strings.to_vec();
        dyn_strings.push(&mosaic_json);

        let v6_dialects: &[DialectTestSpec<'_>] = &[
            ("builtin", Some(&[1, 0]), &["module"]),
            ("vhlo", None, &["func_v1", "call_v1", "add_v1"]),
            ("stablehlo", None, &["custom_call"]),
            ("func", None, &["func.return"]),
        ];
        // Types: 0=f32, 1=tensor<4xf32>, 2=()->(), 3=(tensor<4xf32>)->(tensor<4xf32>), 4=(tensor<4xf32>)->(tensor<4xf32>, tensor<4xf32>)
        let v6_types = vec![
            (0, uv(99)),
            (0, [uv(13), slist(&[4]), uv(0)].concat()),
            (0, [uv(2), ulist(&[]), ulist(&[])].concat()),
            (0, [uv(2), ulist(&[1]), ulist(&[1])].concat()),
            (0, [uv(2), ulist(&[1]), ulist(&[1, 1])].concat()),
        ];
        // Attrs:
        // 0: Str("my_mod")
        // 1: Str("mhlo.num_partitions")
        // 2: Str("mhlo.num_replicas")
        // 3: Int(4)
        // 4: Int(1)
        // 5: Dict([(1, 3), (2, 4)])  -- module dict
        // 6: Str("mhlo.sharding")
        // 7: Str("{devices=[2,2]<=[4]}")
        // 8: Dict([(6, 7)])
        // 9: Array([8])              -- res_attrs sharding
        // 10: Str("helper")
        // 11: Str("private")
        // 12: Str("main")
        // 13: Str("two_out")
        // 14: TypeRef(2)             -- ()->()
        // 15: TypeRef(3)             -- (tensor<4xf32>)->(tensor<4xf32>)
        // 16: TypeRef(4)             -- (tensor<4xf32>)->(tensor<4xf32>, tensor<4xf32>)
        // 17: SymRefAttrIdx(10)      -- resolves via Str("helper")
        // 18: SymRefAttrIdx(3)       -- target attr 3 is Int(4), resolves via strings[3]
        // 19: Str("tpu_custom_call")
        // 20: Str(mosaic_json)
        let v6_attrs = vec![
            (0, true, [uv(2), uv(10)].concat()),
            (0, true, [uv(2), uv(11)].concat()),
            (0, true, [uv(2), uv(12)].concat()),
            (0, true, [uv(8), uv(0), sv(4)].concat()),
            (0, true, [uv(8), uv(0), sv(1)].concat()),
            (0, true, [uv(1), uv(2), uv(1), uv(3), uv(2), uv(4)].concat()),
            (0, true, [uv(2), uv(13)].concat()),
            (0, true, [uv(2), uv(14)].concat()),
            (0, true, [uv(1), uv(1), uv(6), uv(7)].concat()),
            (0, true, [uv(0), ulist(&[8])].concat()),
            (0, true, [uv(2), uv(15)].concat()),
            (0, true, [uv(2), uv(16)].concat()),
            (0, true, [uv(2), uv(17)].concat()),
            (0, true, [uv(2), uv(18)].concat()),
            (0, true, [uv(6), uv(2)].concat()),
            (0, true, [uv(6), uv(3)].concat()),
            (0, true, [uv(6), uv(4)].concat()),
            (0, true, [uv(4), uv(10)].concat()),
            (0, true, [uv(4), uv(3)].concat()),
            (0, true, [uv(2), uv(19)].concat()),
            (0, true, [uv(2), uv(20)].concat()),
        ];
        // Props:
        // 0: module props [(0 << 1) | 1] -> "my_mod"
        // 1: helper func props [0, 14, 0, 10, (11 << 1) | 1] (private, ()->())
        // 2: main func props [0, 15, (9 << 1) | 1, 12, 0] (public, shifted res_attrs=9, (tensor<4xf32>)->tensor<4xf32>)
        // 3: two_out func props [0, 16, 9, 13] (public, direct res_attrs=9, 2 outputs)
        // 4: tpu_custom_call props [0, 20, 19] (mosaic_json, "tpu_custom_call")
        // 5: call_v1 props [17]
        let v6_props = vec![
            vec![1],
            vec![0, 14, 0, 10, (11 << 1) | 1],
            vec![0, 15, (9 << 1) | 1, 12, 0],
            vec![0, 16, 9, 13],
            vec![0, 20, 19],
            vec![17],
        ];
        // Ops in v6_dialects: 0=builtin.module, 1=func.func, 2=func.call, 3=stablehlo.add, 4=stablehlo.custom_call, 5=func.return
        let f_helper = {
            let ret = mk_mop(5, None, None, &[], &[]);
            let reg = [uv(1), uv(0), uv(1 << 1), ret].concat();
            let mut f = uv(1);
            f.push(0x10 | 0x40);
            f.extend(uv(0));
            f.extend(uv(1)); // prop 1
            f.extend(uv(2));
            f.extend(reg);
            f
        };
        let f_main = {
            let ccall = mk_mop(4, None, Some(4), &[1], &[0]);
            let ret = mk_mop(5, None, None, &[], &[1]);
            let mut reg = uv(1);
            reg.extend(uv(2));
            reg.extend(uv((2 << 1) | 1));
            reg.extend(uv(1));
            reg.extend(uv(1 << 1));
            reg.push(0);
            reg.extend(ccall);
            reg.extend(ret);
            let mut f = uv(1);
            f.push(0x10 | 0x40);
            f.extend(uv(0));
            f.extend(uv(2)); // prop 2
            f.extend(uv(2));
            f.extend(reg);
            f
        };
        let f_two = {
            let call_h = mk_mop(2, None, Some(5), &[], &[]);
            let add_op = mk_mop(3, None, None, &[1], &[0, 0]);
            let ret = mk_mop(5, None, None, &[], &[0, 1]);
            let mut reg = uv(1);
            reg.extend(uv(2));
            reg.extend(uv((3 << 1) | 1));
            reg.extend(uv(1));
            reg.extend(uv(1 << 1));
            reg.push(0);
            reg.extend(call_h);
            reg.extend(add_op);
            reg.extend(ret);
            let mut f = uv(1);
            f.push(0x10 | 0x40);
            f.extend(uv(0));
            f.extend(uv(3)); // prop 3
            f.extend(uv(2));
            f.extend(reg);
            f
        };
        let non_fn = mk_mop(5, None, None, &[], &[]);
        let mut mod_reg_v6 = uv(1);
        mod_reg_v6.extend(uv(0));
        mod_reg_v6.extend(uv(4 << 1));
        mod_reg_v6.extend(f_helper);
        mod_reg_v6.extend(f_main);
        mod_reg_v6.extend(f_two);
        mod_reg_v6.extend(non_fn);

        let mut root_v6 = uv(0);
        root_v6.push(0x01 | 0x10 | 0x40);
        root_v6.extend(uv(0));
        root_v6.extend(uv(5)); // dict 5
        root_v6.extend(uv(0)); // prop 0
        root_v6.extend(uv(2));
        root_v6.extend(mod_reg_v6);

        let v6_bytes = build_container(
            6,
            "StableHLO_v1",
            &dyn_strings,
            v6_dialects,
            &v6_attrs,
            &v6_types,
            &v6_props,
            &root_v6,
            true,
        );
        let decoded = decode_llvm_mlir_v6_to_text(&v6_bytes);
        assert!(decoded.is_some());
        let text = decoded.unwrap_or_default();
        assert!(text.contains("module @my_mod attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32, mhlo.sharding = \"{devices=[2,2]<=[4]}\"}"));
        assert!(text.contains("func.func private @helper() -> ()"));
        assert!(text.contains("func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32>"));
        assert!(text.contains(
            "func.func public @two_out(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)"
        ));

        // Compile `f_main`-only v6 container end-to-end through `CompiledProgram::compile` (`compiler.rs` line 295)
        let mut single_mod_reg = uv(1);
        single_mod_reg.extend(uv(0));
        let simple_add_fn = {
            let add_op = mk_mop(3, None, None, &[1], &[0, 0]);
            let ret = mk_mop(5, None, None, &[], &[1]);
            let mut reg = uv(1);
            reg.extend(uv(2));
            reg.extend(uv((2 << 1) | 1));
            reg.extend(uv(1));
            reg.extend(uv(1 << 1));
            reg.push(0);
            reg.extend(add_op);
            reg.extend(ret);
            let mut f = uv(1);
            f.push(0x10 | 0x40);
            f.extend(uv(0));
            f.extend(uv(2));
            f.extend(uv(2));
            f.extend(reg);
            f
        };
        single_mod_reg.extend(uv(1 << 1));
        single_mod_reg.extend(simple_add_fn);
        let simple_root = [uv(0), vec![0x10], uv(0), uv(2), single_mod_reg].concat();
        let compilable_v6 = build_container(
            6,
            "LLVM_MLIR",
            &dyn_strings,
            v6_dialects,
            &v6_attrs,
            &v6_types,
            &v6_props,
            &simple_root,
            false,
        );
        let compiled = crate::compiler::CompiledProgram::compile("mlir", &compilable_v6, b"");
        assert!(compiled.is_ok());

        // Truncated section slices & truncated Section 8 properties
        for cut in 1..25 {
            if let Some(prefix) = compilable_v6.get(..cut) {
                let _ = decode_llvm_mlir_v6_to_text(prefix);
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_llvm_v6_exhaustive_dense_mosaic_and_header_branches() {
        // 1. fmt_dense_elements across multi-element & 1-element f32, f64, i32, i64, index
        let dt_tables = V6Tables {
            types: vec![
                RawV6Type::Float("f32"),
                RawV6Type::Float("f64"),
                RawV6Type::Int(32, 1),
                RawV6Type::Int(64, 1),
                RawV6Type::Index,
                RawV6Type::Float("bf16"),
                RawV6Type::Tensor(vec![1], 0),
                RawV6Type::Tensor(vec![2], 1),
                RawV6Type::Tensor(vec![1], 1),
                RawV6Type::Tensor(vec![1], 2),
                RawV6Type::Tensor(vec![2], 3),
                RawV6Type::Tensor(vec![1], 3),
                RawV6Type::Tensor(vec![1], 4),
            ],
            attrs: vec![
                RawV6Attr::DenseElements(6, vec![0_u8; 8]), // 0: 2xf32 bytes on tensor<1xf32>
                RawV6Attr::DenseElements(7, vec![0_u8; 16]), // 1: 2xf64 on tensor<2xf64>
                RawV6Attr::DenseElements(8, vec![0_u8; 16]), // 2: 2xf64 on tensor<1xf64>
                RawV6Attr::DenseElements(8, vec![0_u8; 8]), // 3: 1xf64 on tensor<1xf64>
                RawV6Attr::DenseElements(9, vec![0_u8; 8]), // 4: 2xi32 on tensor<1xi32>
                RawV6Attr::DenseElements(10, vec![0_u8; 16]), // 5: 2xi64 on tensor<2xi64>
                RawV6Attr::DenseElements(11, vec![0_u8; 16]), // 6: 2xi64 on tensor<1xi64>
                RawV6Attr::DenseElements(11, vec![0_u8; 8]), // 7: 1xi64 on tensor<1xi64>
                RawV6Attr::DenseElements(12, vec![0_u8; 8]), // 8: 1xindex on tensor<1xindex>
                RawV6Attr::FloatBits(1, 1.5_f64.to_bits()), // 9: f64 FloatBits
                RawV6Attr::FloatBits(5, 0x3F80),            // 10: bf16 FloatBits
                RawV6Attr::FloatBits(0, 2.0_f32.to_bits().into()), // 11: f32 FloatBits
                RawV6Attr::Int(7),                          // 12: Int
                RawV6Attr::Opaque,                          // 13: Opaque
                RawV6Attr::Dict(vec![(0, 12)]),             // 14: Dict -> Int
                RawV6Attr::DenseElements(999, Vec::new()),  // 15: invalid DenseElements type idx
                RawV6Attr::Str(String::new()),              // 16: empty Str
                RawV6Attr::SymRef(String::from("dict_callee")), // 17: SymRef
                RawV6Attr::Dict(vec![(0, 13), (0, 16), (0, 17)]), // 18: Dict for func.call
                RawV6Attr::Str(String::from("{\"body\":\"QUJD\"}")), // 19: body JSON
                RawV6Attr::Dict(vec![(0, 13), (0, 19)]),    // 20: Dict with body JSON
                RawV6Attr::Str(String::from("direct_tgt")), // 21: target Str
                RawV6Attr::Str(String::from("{maximal=0}")), // 22: maximal sharding
                RawV6Attr::Str(String::from("{manual}")),   // 23: manual sharding
                RawV6Attr::Str(String::from("sdy.sharding")), // 24: sharding key
                RawV6Attr::Str(String::from("mesh_spec")),  // 25: custom sharding value
                RawV6Attr::Dict(vec![(0, 22)]),             // 26: Dict maximal
                RawV6Attr::Dict(vec![(0, 23)]),             // 27: Dict manual
                RawV6Attr::Dict(vec![(24, 25)]),            // 28: Dict key="sdy.sharding"
                RawV6Attr::Dict(vec![(0, 16)]),             // 29: Dict non-sharding
            ],
            props: vec![
                vec![9],
                vec![10],
                vec![11],
                vec![0],
                vec![15],
                vec![12],
                vec![13],
                vec![u64::MAX, 16], // 7: func.call invalid & empty prop -> dict fallback
                vec![0, (19 << 1) | 1, 21], // 8: custom_call shifted body + direct target
                vec![16, 20, 19 << 1], // 9: custom_call fallback loop (even, odd, '{', digits)
            ],
        };
        for ai in 0..=8 {
            assert!(dt_tables.fmt_dense_elements(ai).is_some());
        }

        // 2. format_mosaic_arith_constant & emit_mosaic_kernel_op all branches
        for pi in 0..=6 {
            let mop = V6OpNode {
                name: String::from("arith.constant"),
                dict_attr_idx: None,
                prop_idx: Some(pi),
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            };
            let _ = format_mosaic_arith_constant(&mop, &dt_tables);
        }
        for (di, rts) in [
            (Some(14), vec![4]),
            (Some(14), vec![2]),
            (Some(14), Vec::new()),
            (Some(13), Vec::new()),
        ] {
            let mop = V6OpNode {
                name: String::from("arith.constant"),
                dict_attr_idx: di,
                prop_idx: None,
                result_types: rts,
                operands: Vec::new(),
                regions: Vec::new(),
            };
            let _ = format_mosaic_arith_constant(&mop, &dt_tables);
        }
        let mut m_ssa = Vec::new();
        let mut stored = None;
        let mut tmp = 0_usize;
        let mut m_buf = String::new();
        for (mname, rts, ops_in) in [
            ("vector.load", vec![6], vec![99]),
            ("vector.load", vec![6], Vec::new()),
            ("vector.store", Vec::new(), Vec::new()),
            ("vector.broadcast", Vec::new(), Vec::new()),
            ("arith.subf", Vec::new(), Vec::new()),
            ("arith.mulf", Vec::new(), Vec::new()),
            ("arith.divf", Vec::new(), Vec::new()),
            ("tpu.matmul", Vec::new(), Vec::new()),
            ("tpu.unknown_op", vec![6], Vec::new()),
        ] {
            let mop = V6OpNode {
                name: String::from(mname),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: rts,
                operands: ops_in,
                regions: Vec::new(),
            };
            emit_mosaic_kernel_op(
                &mop,
                &dt_tables,
                &mut m_ssa,
                &mut stored,
                "invalid_ty",
                "  ",
                &mut tmp,
                &mut m_buf,
            );
        }

        // 3. parse_ir_op with `mask & 0x08 != 0` and `ns == 0`, and emit_v6_ops for func.call / custom_call / empty-arg bb_header
        let succ0_op = [uv(0), vec![0x08], uv(0), uv(0)].concat();
        assert!(parse_ir_op(&succ0_op, 0, &[String::from("func.return")], 6).is_some());

        let extra_ops = vec![
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: Some(18),
                prop_idx: Some(7),
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("func.call"),
                dict_attr_idx: Some(13),
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(20),
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(26),
                prop_idx: Some(8),
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(27),
                prop_idx: Some(9),
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(28),
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(29),
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(13),
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.all_reduce"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![6],
                operands: Vec::new(),
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: Vec::new(),
                    ops: Vec::new(),
                }],
            },
        ];
        let mut ssa_e = Vec::new();
        let mut e_out = String::new();
        emit_v6_ops(&extra_ops, &dt_tables, &mut ssa_e, &mut tmp, 2, &mut e_out);
        assert!(e_out.contains("@dict_callee"));
        assert!(e_out.contains("{maximal=0}"));
        assert!(e_out.contains("{manual}"));
        assert!(e_out.contains("mesh_spec"));

        // 4. Mosaic v0 containers with 0 args & without vector.store, plus v1/v6 header/alignment/visibility/sharding edge cases
        let mk_min_op = |id: u64, rts: &[u64], ops_in: &[u64]| -> Vec<u8> {
            let mut b = uv(id);
            let mut m = 0_u8;
            if !rts.is_empty() {
                m |= 0x02;
            }
            if !ops_in.is_empty() {
                m |= 0x04;
            }
            b.push(m);
            b.extend(uv(0));
            if !rts.is_empty() {
                b.extend(uv(rts.len() as u64));
                for &r in rts {
                    b.extend(uv(r));
                }
            }
            if !ops_in.is_empty() {
                b.extend(uv(ops_in.len() as u64));
                for &o in ops_in {
                    b.extend(uv(o));
                }
            }
            b
        };
        let m_strings = ["builtin", "func", "module", "func", "return"];
        let m_dials: &[DialectTestSpec<'_>] = &[
            ("builtin", None, &["module"]),
            ("func", None, &["func", "return"]),
        ];
        let m_tys = [(0, vec![2_u8])];
        // 0-arg Mosaic function -> returns None from `try_emit_mosaic_custom_call`
        let fn_0arg = {
            let ret = mk_min_op(2, &[], &[]);
            let reg = [uv(1), uv(0), uv(1 << 1), ret].concat();
            [uv(1), vec![0x10], uv(0), uv(2), reg].concat()
        };
        let mod_0arg = [
            uv(0),
            vec![0x10],
            uv(0),
            uv(2),
            uv(1),
            uv(0),
            uv(1 << 1),
            fn_0arg,
        ]
        .concat();
        let bc_0arg = build_container(
            0,
            "MLIR19",
            &m_strings,
            m_dials,
            &[],
            &m_tys,
            &[],
            &mod_0arg,
            false,
        );
        // 1-arg Mosaic function with NO `vector.store` -> hits `stored_out = None` with non-empty and empty `opnd_strs`
        let fn_nostore = {
            let ret = mk_min_op(2, &[], &[]);
            let reg = [uv(1), uv(1), uv((1 << 1) | 1), uv(1), uv(0), uv(0), ret].concat();
            [uv(1), vec![0x10], uv(0), uv(2), reg].concat()
        };
        let mod_nostore = [
            uv(0),
            vec![0x10],
            uv(0),
            uv(2),
            uv(1),
            uv(0),
            uv(1 << 1),
            fn_nostore,
        ]
        .concat();
        let bc_nostore = build_container(
            0,
            "MLIR20",
            &m_strings,
            m_dials,
            &[],
            &m_tys,
            &[],
            &mod_nostore,
            false,
        );

        let b64_enc = |raw: &[u8]| -> String {
            const TAB: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut s = String::new();
            for ch in raw.chunks(3) {
                let b0 = ch.first().copied().unwrap_or(0);
                let b1 = ch.get(1).copied().unwrap_or(0);
                let b2 = ch.get(2).copied().unwrap_or(0);
                let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
                s.push(TAB.get(((n >> 18) & 63) as usize).copied().unwrap_or(b'A') as char);
                s.push(TAB.get(((n >> 12) & 63) as usize).copied().unwrap_or(b'A') as char);
                s.push(if ch.len() > 1 {
                    TAB.get(((n >> 6) & 63) as usize).copied().unwrap_or(b'A') as char
                } else {
                    '='
                });
                s.push(if ch.len() > 2 {
                    TAB.get((n & 63) as usize).copied().unwrap_or(b'A') as char
                } else {
                    '='
                });
            }
            s
        };
        let cfg_0arg = format!("{{\"body\":\"{}\"}}", b64_enc(&bc_0arg));
        assert_eq!(
            try_emit_mosaic_custom_call(
                &cfg_0arg,
                &[],
                "",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_buf
            ),
            None
        );
        let cfg_nostore = format!("{{\"body\":\"{}\"}}", b64_enc(&bc_nostore));
        assert_eq!(
            try_emit_mosaic_custom_call(
                &cfg_nostore,
                &[String::from("%in0")],
                "%r = ",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_buf,
            ),
            Some(true)
        );
        assert_eq!(
            try_emit_mosaic_custom_call(
                &cfg_nostore,
                &[],
                "%r = ",
                "tensor<4xf32>",
                "",
                &mut tmp,
                &mut m_buf
            ),
            Some(true)
        );

        // `ver = 0` with `"LLVM"` producer & `allow_v0_mosaic = true` -> rejected (`None`), `ver = 1` container -> accepted by `parse_mlir_bytecode_container(..., true)`
        let bad_v0_llvm = build_container(
            0,
            "LLVM",
            &m_strings,
            m_dials,
            &[],
            &m_tys,
            &[],
            &mod_0arg,
            false,
        );
        assert!(parse_mlir_bytecode_container(&bad_v0_llvm, true).is_none());
        let v1_bc = build_container(
            1,
            "MLIR19",
            &m_strings,
            m_dials,
            &[],
            &m_tys,
            &[],
            &mod_0arg,
            false,
        );
        assert!(parse_mlir_bytecode_container(&v1_bc, true).is_some());

        // `decode_llvm_mlir_v6_to_text`: SymRefAttrIdx -> Str, align=1 header, even/empty root prop, non-func op in module, res_attrs manual/empty/non-Dict, shifted private vis, non-Func TypeRef, 0-region func
        let edge_strings = [
            "builtin",
            "func",
            "module",
            "func",
            "return",
            "",
            "private",
            "mhlo.sharding",
            "{manual}",
        ];
        let edge_dials: &[DialectTestSpec<'_>] = &[
            ("builtin", None, &["module"]),
            ("func", None, &["func", "return"]),
        ];
        let edge_attrs: &[AttrTestSpec] = &[
            (0, true, [uv(2), uv(5)].concat()), // 0: empty Str("")
            (0, true, [uv(6), uv(0)].concat()), // 1: TypeRef(0) where type 0 is Int (not Func)
            (0, true, [uv(2), uv(7)].concat()), // 2: Str("mhlo.sharding")
            (0, true, [uv(2), uv(8)].concat()), // 3: Str("{manual}")
            (0, true, [uv(4), uv(7)].concat()), // 4: SymRefAttrIdx(7) -> Str("private")
            (0, true, [uv(1), uv(2), uv(2), uv(0), uv(2), uv(3)].concat()), // 5: Dict {"mhlo.sharding": "", "mhlo.sharding": "{manual}"}
            (0, true, [uv(0), uv(2), uv(0), uv(5)].concat()), // 6: Array([0 (non-Dict), 5 (Dict)])
            (0, true, [uv(2), uv(6)].concat()), // 7: Str("private") (so `(7 << 1) | 1 == 15 >= 8` -> `direct = None`, `shifted = Some`)
        ];
        let edge_types = [(0, [uv(0), uv((32 << 2) | 1)].concat())];
        let edge_props = vec![
            vec![0],                                   // 0: even prop on root module (`(v & 1) == 0`)
            vec![0, 1, (6 << 1) | 1, 0, (7 << 1) | 1], // 1: func with non-Func TypeRef, odd shifted Array res_attrs >= attrs.len(), empty name, shifted "private"
            vec![0, 0, 6, 0, 0], // 2: func with non-TypeRef fn_ty, even Array res_attrs, non-private vis, 0 regions
        ];
        let non_fn_op = mk_min_op(2, &[], &[]);
        let fn_edge1 = [uv(1), vec![0x40], uv(0), uv(1)].concat();
        let fn_edge2 = [uv(1), vec![0x40], uv(0), uv(2)].concat();
        let mut edge_mod_reg = [uv(1), uv(0), uv(3 << 1)].concat();
        edge_mod_reg.extend(non_fn_op);
        edge_mod_reg.extend(fn_edge1);
        edge_mod_reg.extend(fn_edge2);
        let edge_root = [
            uv(0),
            vec![0x01 | 0x10 | 0x40],
            uv(0),
            uv(5),
            uv(0),
            uv(2),
            edge_mod_reg,
        ]
        .concat();
        let mut edge_v6 = build_container(
            6,
            "MLIR20",
            &edge_strings,
            edge_dials,
            edge_attrs,
            &edge_types,
            &edge_props,
            &edge_root,
            false,
        );
        // Append a dummy custom section 7 with `has_align = true` and `align = 1` (`align > 1` false branch)
        edge_v6.push(0x80 | 7);
        edge_v6.extend(uv(0));
        edge_v6.extend(uv(1));
        let edge_txt = decode_llvm_mlir_v6_to_text(&edge_v6).unwrap_or_default();
        assert!(edge_txt.contains("module @jax_module"));
        assert!(edge_txt.contains("func.func private @main() -> ()"));
        assert!(edge_txt.contains("func.func public @main() -> ()"));

        // 5. Remaining micro-branches: 0-byte f64/i64 DenseElements, custom_call no-body/digits/devices/no-dict,
        //    v6 is_iso without sub-section 4, align=3 & non-0xCB align=4, truncated s3 & s8, 0-region root, short fp, non-Str/non-sharding res_attrs
        let zero_dt = V6Tables {
            types: vec![
                RawV6Type::Float("f64"),
                RawV6Type::Int(64, 1),
                RawV6Type::Tensor(vec![2], 0),
                RawV6Type::Tensor(vec![2], 1),
            ],
            attrs: vec![
                RawV6Attr::DenseElements(2, Vec::new()),
                RawV6Attr::DenseElements(3, Vec::new()),
                RawV6Attr::Str(String::from("no_body_here")),
                RawV6Attr::Str(String::from("98765")),
                RawV6Attr::Str(String::from("{devices=[2,1]0,1}")),
                RawV6Attr::Dict(vec![(2, 4)]),
            ],
            props: vec![vec![7, 2, 99]],
        };
        assert_eq!(
            zero_dt.fmt_dense_elements(0).map(|x| x.0),
            Some(String::from("dense<0.0>"))
        );
        assert_eq!(
            zero_dt.fmt_dense_elements(1).map(|x| x.0),
            Some(String::from("dense<0>"))
        );
        let cc_ops = vec![
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: None,
                prop_idx: Some(0),
                result_types: vec![2],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.custom_call"),
                dict_attr_idx: Some(5),
                prop_idx: None,
                result_types: vec![2],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.all_reduce"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![2],
                operands: Vec::new(),
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.reduce_scatter"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![2],
                operands: Vec::new(),
                regions: Vec::new(),
            },
        ];
        emit_v6_ops(&cc_ops, &zero_dt, &mut ssa_e, &mut tmp, 2, &mut e_out);
        assert!(e_out.contains("{devices=[2,1]0,1}"));

        // v6 `is_iso = true` (`nri = 3`), `buf.get(pos) != Some(&4)` (`nb = 0` -> `uv(0) == [1] != 4`)
        let iso_no_sub4 = [uv(0), vec![0x10], uv(0), uv(3), uv(0)].concat();
        assert!(parse_ir_op(&iso_no_sub4, 0, &[String::from("builtin.module")], 6).is_some());

        // 0-region root module + odd shifted empty Str root prop + short `fp` + non-Str & non-sharding `res_attrs`, plus `align = 3` & non-0xCB `align = 4`
        let root_0reg = [uv(0), vec![0x40], uv(0), uv(0)].concat();
        let mut v6_0reg = build_container(
            6,
            "MLIR20",
            &edge_strings,
            edge_dials,
            edge_attrs,
            &edge_types,
            &[vec![1]], // `(1 >> 1) == 0` -> `edge_attrs[0] == Str("")` (`!s.is_empty()` is false)
            &root_0reg,
            false,
        );
        // Custom section 7 with `align = 3` (non-power-of-two) and custom section 7 with `align = 4` + non-0xCB byte
        v6_0reg.push(0x80 | 7);
        v6_0reg.extend(uv(0));
        v6_0reg.extend(uv(3));
        v6_0reg.push(0x80 | 7);
        v6_0reg.extend(uv(0));
        v6_0reg.extend(uv(4));
        while v6_0reg.len() % 4 == 0 {
            v6_0reg.extend([0x80 | 7, 1, 3]);
        }
        let _ = decode_llvm_mlir_v6_to_text(&v6_0reg);

        // Short `fp` (`len == 1`) & `res_attrs` Dict with non-Str value `(2, 1)` and non-sharding key `(1, 1)`
        let extra_edge_attrs: &[AttrTestSpec] = &[
            (0, true, [uv(2), uv(6)].concat()), // 0: Str("private") (non-sharding key)
            (0, true, [uv(6), uv(0)].concat()), // 1: TypeRef(0) (non-Str value)
            (0, true, [uv(1), uv(2), uv(0), uv(0), uv(0), uv(1)].concat()), // 2: Dict {("private", "private"), ("private", TypeRef(0))}
            (0, true, [uv(0), uv(1), uv(2)].concat()),                      // 3: Array([2])
        ];
        let short_fp_props = vec![vec![0], vec![0, 1, 3]];
        let fn_short1 = [uv(1), vec![0x40], uv(0), uv(0)].concat();
        let fn_short2 = [uv(1), vec![0x40], uv(0), uv(1)].concat();
        let short_mod_reg = [uv(1), uv(0), uv(2 << 1), fn_short1, fn_short2].concat();
        let short_root = [uv(0), vec![0x10], uv(0), uv(2), short_mod_reg].concat();
        let short_v6 = build_container(
            6,
            "MLIR20",
            &edge_strings,
            edge_dials,
            extra_edge_attrs,
            &edge_types,
            &short_fp_props,
            &short_root,
            false,
        );
        assert!(decode_llvm_mlir_v6_to_text(&short_v6).is_some());

        // Malformed Section 3 (fewer items than `n_attr + n_ty`) & malformed Section 8 (empty, truncated count, truncated plen)
        for bad_s8 in [Vec::new(), uv(2), [uv(1), uv(99)].concat()] {
            let mut raw_c = v6_0reg.clone();
            raw_c.push(8);
            raw_c.extend(uv(bad_s8.len() as u64));
            raw_c.extend(bad_s8);
            let _ = decode_llvm_mlir_v6_to_text(&raw_c);
        }
        let mut trunc_s3_c = MLIR_BYTECODE_MAGIC.to_vec();
        trunc_s3_c.extend(uv(6));
        trunc_s3_c.extend_from_slice(b"MLIR20\0");
        for (sid, spayload) in [
            (0_u8, vec![1_u8]),
            (1_u8, [uv(0), uv(0)].concat()),
            (2_u8, Vec::new()),
            (3_u8, [uv(2), uv(0)].concat()), // n_attr=2, n_ty=0, but s3 is empty afterwards!
            (4_u8, root_0reg),
        ] {
            trunc_s3_c.push(sid);
            trunc_s3_c.extend(uv(spayload.len() as u64));
            trunc_s3_c.extend(spayload);
        }
        assert!(decode_llvm_mlir_v6_to_text(&trunc_s3_c).is_none());
    }

    #[test]
    fn test_v6_shardy_sdy_attrs_dot_general_v2_and_mlir24_func() {
        let strs = vec![String::from("x"), String::from("mesh")];
        let a_axis = decode_v6_attr("sdy", &[uv(1), uv(0), sv(4)].concat(), &strs);
        assert!(matches!(a_axis, Ok(RawV6Attr::SdyMeshAxis(_, 4))));
        let a_mesh = decode_v6_attr("sdy", &[uv(2), ulist(&[0])].concat(), &strs);
        assert!(matches!(a_mesh, Ok(RawV6Attr::SdyMesh(_))));
        let a_ref = decode_v6_attr("sdy", &[uv(4), uv(0)].concat(), &strs);
        assert!(matches!(a_ref, Ok(RawV6Attr::SdyAxisRef(_))));
        let a_dim = decode_v6_attr("sdy", &[uv(5), ulist(&[2])].concat(), &strs);
        assert!(matches!(a_dim, Ok(RawV6Attr::SdyDimSharding(_))));
        let a_ts = decode_v6_attr("sdy", &[uv(6), uv(1), ulist(&[3])].concat(), &strs);
        assert!(matches!(a_ts, Ok(RawV6Attr::SdyTensorSharding(1, _))));
        let a_pv = decode_v6_attr("sdy", &[uv(7), ulist(&[4])].concat(), &strs);
        assert!(matches!(a_pv, Ok(RawV6Attr::SdyShardingPerValue(_))));
        assert!(matches!(
            decode_v6_attr("sdy", &uv(99), &strs),
            Ok(RawV6Attr::Opaque)
        ));

        let sdy_tables = V6Tables {
            attrs: vec![
                RawV6Attr::SdyMeshAxis(String::from("x"), 4),    // 0
                RawV6Attr::SdyMeshAxis(String::from("y"), 2),    // 1
                RawV6Attr::SdyMesh(vec![0, 1, 20, 99]),          // 2
                RawV6Attr::Str(String::from("mesh")),            // 3
                RawV6Attr::SymRef(String::from("mesh")),         // 4
                RawV6Attr::SdyAxisRef(String::from("x")),        // 5
                RawV6Attr::SdyDimSharding(vec![5, 5, 99]),       // 6: {"x"} (+ dup axis ref)
                RawV6Attr::SdyDimSharding(Vec::new()),           // 7: {}
                RawV6Attr::SdyTensorSharding(4, vec![6, 7, 99]), // 8: [{"x"}, {}, ?]
                RawV6Attr::SdyTensorSharding(99, vec![7, 7]),    // 9: [{}, {}] unknown mesh
                RawV6Attr::SdyShardingPerValue(vec![8]),         // 10
                RawV6Attr::SdyShardingPerValue(vec![9]),         // 11
                RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()), // 12
                RawV6Attr::DenseArray(0, Vec::new()),            // 13
                RawV6Attr::Str(String::from("sdy.sharding")),    // 14
                RawV6Attr::Dict(vec![(14, 8)]),                  // 15
                RawV6Attr::Array(vec![15]),                      // 16
                RawV6Attr::TypeRef(2),                           // 17: fn type
                RawV6Attr::Str(String::from("main")),            // 18
                RawV6Attr::Str(String::from("public")),          // 19
                RawV6Attr::SdyMeshAxis(String::from("z"), 1),    // 20: size-1 mesh axis
                RawV6Attr::SdyAxisRef(String::from("y")),        // 21
                RawV6Attr::SdyDimSharding(vec![21]),             // 22: {"y"}
                RawV6Attr::SdyTensorSharding(4, vec![6, 22]),    // 23: [{"x"}, {"y"}]
                RawV6Attr::SdyTensorSharding(4, vec![7, 22]),    // 24: [{}, {"y"}]
            ],
            types: vec![
                RawV6Type::Float("f32"),
                RawV6Type::Tensor(vec![4, 4], 0),
                RawV6Type::Func(vec![1], vec![1]),
            ],
            props: vec![
                vec![99],                                     // 0: short prop
                vec![2, 99],                                  // 1: non-Str name
                vec![2, 3],                                   // 2: sdy.mesh @mesh
                vec![10, 0, 11],                              // 3: sdy.manual_computation props
                vec![0, 0, 13, 0, 12, 0, 0, 0, 13, 0, 12, 0], // 4: vhlo.dot_general_v2 (12 props)
            ],
        };
        assert_eq!(
            sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(99),
            "{replicated}"
        );
        assert_eq!(
            sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(8),
            "{devices=[16,1,1,2]<=[32] last_tile_dim_replicate}"
        );
        assert_eq!(
            sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(23),
            "{devices=[16,2]<=[32]}"
        );
        assert_eq!(
            sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(24),
            "{devices=[1,2,4]<=[4,2]T(1,0) last_tile_dim_replicate}"
        );
        assert_eq!(
            sdy_tables.fmt_sdy_tensor_sharding_as_op_sharding(9),
            "{replicated}"
        );
        assert_eq!(
            sdy_tables.sdy_per_value_op_shardings(0),
            Vec::<String>::new()
        );
        assert_eq!(
            sdy_tables.sdy_per_value_op_shardings(10),
            vec![String::from(
                "{devices=[16,1,1,2]<=[32] last_tile_dim_replicate}"
            )]
        );
        emit_sdy_manual_computation_test_ops(&sdy_tables);
    }

    /// Exercises `sdy.manual_computation`, `builtin.unrealized_conversion_cast`, and 12-property
    /// `vhlo.dot_general_v2` emission in [`emit_v6_ops`].
    ///
    /// # Arguments
    ///
    /// * `sdy_tables` - Prepopulated [`V6Tables`] containing Shardy mesh/sharding attributes.
    fn emit_sdy_manual_computation_test_ops(sdy_tables: &V6Tables) {
        let mc_ops = vec![
            V6OpNode {
                name: String::from("builtin.unrealized_conversion_cast"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(4),
                result_types: vec![1],
                operands: vec![1, 1],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("sdy.manual_computation"),
                dict_attr_idx: None,
                prop_idx: Some(3),
                result_types: vec![1],
                operands: vec![2],
                regions: vec![V6Region {
                    is_isolated: true,
                    arg_types: vec![1],
                    ops: vec![
                        V6OpNode {
                            name: String::from("stablehlo.negate"),
                            dict_attr_idx: None,
                            prop_idx: None,
                            result_types: vec![1],
                            operands: vec![0],
                            regions: Vec::new(),
                        },
                        V6OpNode {
                            name: String::from("builtin.unrealized_conversion_cast"),
                            dict_attr_idx: None,
                            prop_idx: None,
                            result_types: vec![1],
                            operands: vec![1],
                            regions: Vec::new(),
                        },
                        V6OpNode {
                            name: String::from("sdy.return"),
                            dict_attr_idx: None,
                            prop_idx: None,
                            result_types: Vec::new(),
                            operands: vec![2],
                            regions: Vec::new(),
                        },
                    ],
                }],
            },
            V6OpNode {
                name: String::from("sdy.manual_computation"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![1],
                operands: Vec::new(),
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: Vec::new(),
                    ops: Vec::new(),
                }],
            },
            V6OpNode {
                name: String::from("sdy.manual_computation"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![1],
                operands: Vec::new(),
                regions: Vec::new(),
            },
        ];
        let mut ssa = vec![String::from("%arg0")];
        let mut tmp = 0_usize;
        let mut emitted = String::new();
        emit_v6_ops(&mc_ops, sdy_tables, &mut ssa, &mut tmp, 2, &mut emitted);
        assert!(
            emitted.contains("lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]")
        );
        assert!(emitted.contains("SPMDFullToShardShape"));
        assert!(emitted.contains("SPMDShardToFullShape"));
    }

    #[test]
    fn test_v6_mlir24_six_prop_func_and_sdy_mesh_containers() {
        let mlir24_strings = [
            "builtin",
            "sdy",
            "func",
            "module",
            "mesh",
            "manual_computation",
            "return",
            "x",
            "main",
            "public",
            "sdy.sharding",
        ];
        let mlir24_dials: &[DialectTestSpec<'_>] = &[
            ("builtin", None, &["module"]),
            ("sdy", None, &["mesh", "manual_computation"]),
            ("func", None, &["func", "return"]),
        ];
        let mlir24_attrs: &[AttrTestSpec] = &[
            (1, true, [uv(1), uv(7), sv(4)].concat()), // 0: SdyMeshAxis("x", 4)
            (1, true, [uv(2), ulist(&[0])].concat()),  // 1: SdyMesh([0])
            (0, true, [uv(2), uv(4)].concat()),        // 2: Str("mesh")
            (0, true, [uv(4), uv(2)].concat()),        // 3: SymRef(@mesh)
            (1, true, [uv(4), uv(7)].concat()),        // 4: SdyAxisRef("x")
            (1, true, [uv(5), ulist(&[4])].concat()),  // 5: SdyDimSharding([4])
            (1, true, [uv(6), uv(3), ulist(&[5])].concat()), // 6: SdyTensorSharding(@mesh, [{"x"}])
            (0, true, [uv(2), uv(10)].concat()),       // 7: Str("sdy.sharding")
            (0, true, [uv(1), uv(2), uv(0), uv(6), uv(7), uv(6)].concat()), // 8: Dict {0: 6, sdy.sharding: 6}
            (0, true, [uv(0), uv(1), uv(8)].concat()),                      // 9: Array([8])
            (0, true, [uv(6), uv(2)].concat()),                             // 10: TypeVal(2)
            (0, true, [uv(2), uv(8)].concat()),                             // 11: Str("main")
            (0, true, [uv(2), uv(9)].concat()),                             // 12: Str("public")
        ];
        let mlir24_types: &[(usize, Vec<u8>)] = &[
            (0, [uv(1), uv(2)].concat()),                      // 0: f32
            (0, [uv(13), ulist(&[4]), uv(0)].concat()),        // 1: tensor<4xf32>
            (0, [uv(5), uv(1), uv(1), uv(1), uv(1)].concat()), // 2: (tensor<4xf32>) -> tensor<4xf32>
        ];
        let mlir24_props = vec![
            vec![1, 2],                                      // 0: sdy.mesh @mesh
            vec![(9 << 1) | 1, 10, 0, 0, 11, (12 << 1) | 1], // 1: 6-prop func.func
        ];
        let ret_ir = [uv(4), vec![0x00], uv(0)].concat();
        let fn_reg = [uv(1), uv(0), uv(1 << 1), ret_ir.clone()].concat();
        let fn_ir = [uv(3), vec![0x50], uv(0), uv(1), uv(1 << 1), fn_reg].concat();
        let mesh_ir = [uv(1), vec![0x40], uv(0), uv(0)].concat();
        let mod_reg = [uv(1), uv(0), uv(2 << 1), mesh_ir.clone(), fn_ir].concat();
        let root_ir = [uv(0), vec![0x10], uv(0), uv(1 << 1), mod_reg].concat();
        let mlir24_bc = build_container(
            6,
            "MLIR24.0.0git",
            &mlir24_strings,
            mlir24_dials,
            mlir24_attrs,
            mlir24_types,
            &mlir24_props,
            &root_ir,
            false,
        );
        let txt24 = decode_llvm_mlir_v6_to_text(&mlir24_bc);
        assert!(
            txt24
                .as_deref()
                .is_some_and(|s| s.contains("devices=[4]<=[4]"))
        );

        // Second container with `sdy.manual_computation` inside `func.func` (`has_manual_comp == true`)
        let mc_inner_reg = uv(0);
        let mc_op_ir = [uv(2), vec![0x10], uv(0), uv(1 << 1), mc_inner_reg].concat();
        let fn_mc_reg = [uv(1), uv(0), uv(2 << 1), mc_op_ir, ret_ir].concat();
        let fn_mc_ir = [uv(3), vec![0x50], uv(0), uv(1), uv(1 << 1), fn_mc_reg].concat();
        let mod_mc_reg = [uv(1), uv(0), uv(2 << 1), mesh_ir, fn_mc_ir].concat();
        let root_mc_ir = [uv(0), vec![0x10], uv(0), uv(1 << 1), mod_mc_reg].concat();
        let mlir24_mc_bc = build_container(
            6,
            "MLIR24.0.0git",
            &mlir24_strings,
            mlir24_dials,
            mlir24_attrs,
            mlir24_types,
            &mlir24_props,
            &root_mc_ir,
            false,
        );
        assert!(decode_llvm_mlir_v6_to_text(&mlir24_mc_bc).is_some());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase8_llvm_v6_emit_and_attr_decoders_exhaustive() {
        // 1. VHLO GatherDims (tag 7) & ScatterDims (tag 12) decoders
        let mut g_bytes = Vec::new();
        for _ in 0..5 {
            g_bytes.extend_from_slice(&uv(1));
            g_bytes.extend_from_slice(&sv(0));
        }
        g_bytes.extend_from_slice(&sv(1));
        assert!(matches!(
            decode_stablehlo_attr(7, &g_bytes),
            RawV6Attr::GatherDims(..)
        ));
        assert!(matches!(
            decode_stablehlo_attr(12, &g_bytes),
            RawV6Attr::ScatterDims(..)
        ));

        // 2. skip_use_list_orders (0, 1, and >1 values)
        let mut empty_cur: &[u8] = &[];
        assert_eq!(skip_use_list_orders(&mut empty_cur, 0), Some(()));
        let single_ulo = [uv(1 << 1), uv(0)].concat();
        let mut s_cur = single_ulo.as_slice();
        assert_eq!(skip_use_list_orders(&mut s_cur, 1), Some(()));
        let multi_ulo = [uv(1), uv(0), uv(1 << 1), uv(0)].concat();
        let mut m_cur = multi_ulo.as_slice();
        assert_eq!(skip_use_list_orders(&mut m_cur, 2), Some(()));

        // 3. V6Tables dense float/int/index formatting & prop_i64 / prop_i64_vec shifted encoding
        let da_raw: Vec<u8> = [1_i64, 2].into_iter().flat_map(i64::to_le_bytes).collect();
        let tables = V6Tables {
            types: vec![
                RawV6Type::Float("f32"),                 // 0
                RawV6Type::Float("f64"),                 // 1
                RawV6Type::Int(8, 1),                    // 2
                RawV6Type::Int(8, 2),                    // 3
                RawV6Type::Int(16, 1),                   // 4
                RawV6Type::Int(16, 2),                   // 5
                RawV6Type::Int(32, 2),                   // 6
                RawV6Type::Int(64, 2),                   // 7
                RawV6Type::Index,                        // 8
                RawV6Type::Tensor(vec![3], 0),           // 9: tensor<3xf32>
                RawV6Type::Tensor(vec![3], 1),           // 10: tensor<3xf64>
                RawV6Type::Tensor(vec![2], 2),           // 11: i8
                RawV6Type::Tensor(vec![2], 3),           // 12: ui8
                RawV6Type::Tensor(vec![2], 4),           // 13: i16
                RawV6Type::Tensor(vec![2], 5),           // 14: ui16
                RawV6Type::Tensor(vec![2], 6),           // 15: ui32
                RawV6Type::Tensor(vec![2], 7),           // 16: ui64
                RawV6Type::Tensor(vec![2], 8),           // 17: index
                RawV6Type::Tuple(vec![9, 15]),           // 18: tuple
                RawV6Type::Func(vec![9, 9], vec![9]), // 19: (tensor<3xf32>, tensor<3xf32>) -> tensor<3xf32>
                RawV6Type::Func(Vec::new(), Vec::new()), // 20: () -> ()
                RawV6Type::Int(64, 1),                // 21: i64
                RawV6Type::Tensor(vec![2], 21),       // 22: tensor<2xi64>
                RawV6Type::Float("f16"),              // 23: f16
                RawV6Type::Tensor(vec![2], 23),       // 24: tensor<2xf16>
                RawV6Type::Tensor(vec![2], 18),       // 25: tensor<2xtuple> (non-numeric elem)
                RawV6Type::Tuple(vec![9]),            // 26: 1-elem tuple
                RawV6Type::Func(vec![9], vec![9]),    // 27: 1-arg -> 1-res
            ],
            attrs: vec![
                RawV6Attr::Opaque,                                                            // 0
                RawV6Attr::Int(2),                                                            // 1
                RawV6Attr::DenseElements(22, da_raw),                                         // 2
                RawV6Attr::ScatterDims(vec![0], vec![1], vec![0], vec![0], vec![0], 1),       // 3
                RawV6Attr::GatherDims(vec![1], vec![0], vec![0], vec![0], vec![0], 1),        // 4
                RawV6Attr::Str(String::from("mhlo.topk")),                                    // 5
                RawV6Attr::Str(String::from("chlo.erf")),                                     // 6
                RawV6Attr::Str(String::from("my_custom")),                                    // 7
                RawV6Attr::Str(String::from("mhlo.sharding")),                                // 8
                RawV6Attr::Str(String::from("{devices=[4]<=[4]}")),                           // 9
                RawV6Attr::Str(String::from("private")),                                      // 10
                RawV6Attr::Str(String::from("helper_fn")),                                    // 11
                RawV6Attr::TypeRef(19),                                                       // 12
                RawV6Attr::Dict(vec![(8, 9)]),                                                // 13
                RawV6Attr::Array(vec![13, 13]),                                               // 14
                RawV6Attr::TypeRef(20),                                                       // 15
                RawV6Attr::SdyAxisRef(String::from("x")),                                     // 16
                RawV6Attr::SdyDimSharding(vec![16]),                                          // 17
                RawV6Attr::SdyTensorSharding(11, vec![17]),                                   // 18
                RawV6Attr::Dict(vec![(8, 18)]),                                               // 19
                RawV6Attr::Array(vec![19]), // 20: array of sdy sharding dict
                RawV6Attr::SdyShardingPerValue(vec![18]), // 21: sdy manual sharding per-value
                RawV6Attr::Array(Vec::new()), // 22: sdy manual axes array
                RawV6Attr::Str(String::from("SPMDFullToShardShape")), // 23
                RawV6Attr::Str(String::from("mhlo.num_partitions")), // 24
                RawV6Attr::Str(String::from("mhlo.num_replicas")), // 25
                RawV6Attr::Dict(vec![(24, 1), (25, 1)]), // 26: mod dict
                RawV6Attr::SdyMeshAxis(String::from("x"), 4), // 27
                RawV6Attr::SdyMesh(vec![27]), // 28
                RawV6Attr::TypeRef(27),     // 29: 1-arg func type
                RawV6Attr::Str(String::from("{replicated}")), // 30
                RawV6Attr::Str(String::from("{devices=[2,2]<=[4] last_tile_dim_replicate}")), // 31
                RawV6Attr::Dict(vec![(8, 30)]), // 32: replicated dict
                RawV6Attr::Dict(vec![(8, 31)]), // 33: last_tile_dim dict
                RawV6Attr::Dict(vec![(8, 0)]), // 34: non-str sharding val
                RawV6Attr::Array(vec![32]), // 35
                RawV6Attr::Array(vec![33]), // 36
                RawV6Attr::Array(vec![0, 34]), // 37: opaque + non-str dict
                RawV6Attr::Str(String::new()), // 38: empty string
                RawV6Attr::SdyMesh(vec![0]), // 39: mesh with non-axis attr
                RawV6Attr::Dict(vec![(0, 9), (7, 9), (8, 38)]), // 40: non-str key + non-sharding key + empty sharding str
                RawV6Attr::Array(vec![19, 19]), // 41: duplicate SdyTensorSharding on 2 args
                RawV6Attr::Array(vec![40]),     // 42: array of dict 40
                RawV6Attr::Str(String::from("my_shifted_target")), // 43: high-index custom target
            ],
            props: vec![
                vec![1],                                                      // 0: scalar int
                vec![2, 2, 2, 2, 2],          // 1: 5 vecs (pad / reduce_window)
                vec![3],                      // 2: ScatterDims
                vec![1, 0, 2, 2, 2, 2, 0, 2], // 3: 8-prop VHLO scatter / gather_v2
                vec![4, 2],                   // 4: GatherDims + slice_sizes
                vec![2, 1, 0, 2, 2, 2],       // 5: 6-prop VHLO gather_v1
                Vec::new(),                   // 6: empty props
                vec![5],                      // 7: mhlo.topk
                vec![6],                      // 8: chlo.erf
                vec![0, 0, 7],                // 9: prop[2] custom target
                vec![(43_u64 << 1) | 1],      // 10: odd-shifted custom target >= attrs.len()
                vec![(14_u64 << 1) | 1, 12, 0, (14_u64 << 1) | 1, 11, 1, 10], // 11: private 7-prop func
                vec![0, 15, 0, 11],                         // 12: void 4-prop func
                vec![14, 12, 20, 11, 10], // 13: 5-prop direct Array + SdyTensorSharding res
                vec![21, 22, 21],         // 14: sdy.manual_computation props
                vec![(11_u64 << 1) | 1],  // 15: mod name prop
                vec![(11_u64 << 1) | 1, (28_u64 << 1) | 1], // 16: sdy.mesh props
                vec![35, 29, 36, 11, 0],  // 17: 1-arg replicated -> last_tile_dim, last_v == 0
                vec![1, 12, 37, 0, 1],    // 18: non-array arg_dict, opaque res_dict, non-str last_v
                vec![23],                 // 19: SPMDFullToShardShape
                vec![u64::MAX],           // 20: huge pv
                vec![(38_u64 << 1) | 1, (39_u64 << 1) | 1], // 21: empty-name non-axis sdy.mesh
                vec![41, 12, 42, 38, 10], // 22: dup sdy arg sharding + dict 40 + empty fn name
                vec![36, 29, 35, 11, 0],  // 23: 1-arg -> replicated res sharding
                vec![0, 12, 0, 1, 10],    // 24: 5-prop with prev_v == 1 && last_str == "private"
            ],
        };

        assert_eq!(tables.prop_i64(1), Some(2));
        assert_eq!(tables.prop_i64((1_u64 << 1) | 1), Some(2));
        assert_eq!(tables.prop_i64(0), None);
        assert_eq!(tables.prop_i64_vec(2), vec![1, 2]);
        assert_eq!(tables.prop_i64_vec((2_u64 << 1) | 1), vec![1, 2]);
        assert_eq!(tables.prop_i64_vec(0), Vec::<i64>::new());

        let f32_special: Vec<u8> = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let f64_special: Vec<u8> = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        assert!(
            tables
                .fmt_dense_payload(9, &f32_special)
                .0
                .contains("0x7F800000")
        );
        assert!(
            tables
                .fmt_dense_payload(10, &f64_special)
                .0
                .contains("0xFF800000")
        );
        for ti in [11, 12, 13, 14, 15, 16, 17, 18, 24, 25] {
            let _ = tables.fmt_dense_payload(
                ti,
                &[
                    0x7E, 0x7C, 0x00, 0x3C, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                ],
            );
        }

        // 4. emit_v6_op across iota, concatenate, pad, reverse, reduce_window, scatter, gather, sort, top_k, custom_call
        let empty_reg = V6Region {
            is_isolated: false,
            arg_types: vec![0, 0],
            ops: vec![V6OpNode {
                name: String::from("stablehlo.return"),
                dict_attr_idx: None,
                prop_idx: None,
                operands: vec![0],
                result_types: Vec::new(),
                regions: Vec::new(),
            }],
        };
        let ops_to_test = [
            ("stablehlo.iota", Some(0), Vec::new(), vec![9], Vec::new()),
            (
                "stablehlo.concatenate",
                Some(0),
                vec![0, 1],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.broadcast_in_dim",
                Some(1),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.broadcast_in_dim",
                Some(6),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.reduce",
                Some(1),
                vec![0, 1],
                vec![9, 9],
                vec![empty_reg.clone()],
            ),
            (
                "sdy.manual_computation",
                Some(14),
                vec![0],
                vec![9],
                vec![empty_reg.clone()],
            ),
            ("stablehlo.pad", Some(1), vec![0, 1], vec![9], Vec::new()),
            ("stablehlo.reverse", Some(1), vec![0], vec![9], Vec::new()),
            (
                "stablehlo.reduce_window",
                Some(1),
                vec![0, 1],
                vec![9, 9],
                vec![empty_reg.clone()],
            ),
            (
                "stablehlo.reduce_window",
                Some(6),
                vec![0, 1],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.scatter",
                Some(2),
                vec![0, 1, 0],
                vec![9],
                vec![empty_reg.clone()],
            ),
            (
                "stablehlo.scatter",
                Some(3),
                vec![0, 1, 0],
                vec![9, 9],
                Vec::new(),
            ),
            (
                "stablehlo.scatter",
                Some(6),
                vec![0, 1, 0],
                vec![9],
                Vec::new(),
            ),
            ("stablehlo.gather", Some(4), vec![0, 1], vec![9], Vec::new()),
            ("stablehlo.gather", Some(3), vec![0, 1], vec![9], Vec::new()),
            ("stablehlo.gather", Some(5), vec![0, 1], vec![9], Vec::new()),
            ("stablehlo.gather", Some(6), vec![0, 1], vec![9], Vec::new()),
            (
                "stablehlo.sort",
                Some(0),
                vec![0, 1],
                vec![9, 15],
                vec![empty_reg.clone()],
            ),
            ("stablehlo.sort", Some(6), vec![0], vec![9], Vec::new()),
            ("chlo.top_k", Some(0), vec![0], vec![9, 15], Vec::new()),
            ("chlo.top_k", Some(6), vec![0], vec![9], Vec::new()),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                vec![18],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                vec![26],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                Vec::new(),
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                vec![9, 15],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(7),
                vec![0],
                vec![999],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(8),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(9),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(10),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(19),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(20),
                vec![0],
                vec![9],
                Vec::new(),
            ),
            (
                "stablehlo.custom_call",
                Some(6),
                vec![0],
                vec![9],
                Vec::new(),
            ),
        ];
        let mut out_text = String::new();
        let ssa = vec![String::from("%arg0"), String::from("%arg1")];
        let mut next_tmp = 0_usize;
        for (nm, pidx, opnds, rtys, regs) in ops_to_test {
            let raw_op = V6OpNode {
                name: String::from(nm),
                dict_attr_idx: Some(13),
                prop_idx: pidx,
                operands: opnds,
                result_types: rtys,
                regions: regs,
            };
            emit_v6_op(
                &raw_op,
                "%t = ",
                &tables,
                &ssa,
                &mut next_tmp,
                4,
                &mut out_text,
            );
        }
        assert!(out_text.contains("stablehlo.pad") && out_text.contains("stablehlo.top_k"));

        // 5. render_v6_module_text with mod name, num_partitions/num_replicas, sdy.mesh, private/void/1-arg/opaque funcs
        let root_mod = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: Some(26),
            prop_idx: Some(15),
            operands: Vec::new(),
            result_types: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![
                    V6OpNode {
                        name: String::from("sdy.mesh"),
                        dict_attr_idx: None,
                        prop_idx: Some(16),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("sdy.mesh"),
                        dict_attr_idx: None,
                        prop_idx: Some(21),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(22),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(23),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(6),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(24),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(11),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(12),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(13),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(17),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg.clone()],
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: None,
                        prop_idx: Some(18),
                        operands: Vec::new(),
                        result_types: Vec::new(),
                        regions: vec![empty_reg],
                    },
                ],
            }],
        };
        let mod_str = render_v6_module_text(&tables, &root_mod);
        assert!(mod_str.contains("func.func private @helper_fn") && mod_str.contains("-> ()"));

        // 6. parse_ir_op mask & 0x20 (use-list-order) & parse_ir_region v2 block args + u_flag != 0
        let op_ulo = [uv(0), vec![0x22], uv(0), uv(1), uv(9), uv(1 << 1), uv(0)].concat();
        assert!(parse_ir_op(&op_ulo, 0, &[String::from("stablehlo.negate")], 6).is_some());
        let reg_v2 = [uv(1), uv(1), uv(1), uv(1), uv(9), uv(0)].concat();
        assert!(parse_ir_region(&reg_v2, 0, &[], 2, false).is_some());
        let reg_v6_ulo = [
            uv(1),
            uv(1),
            uv(1),
            uv(1),
            uv(9 << 1),
            vec![1],
            uv(1 << 1),
            uv(0),
        ]
        .concat();
        assert!(parse_ir_region(&reg_v6_ulo, 0, &[], 6, false).is_some());
    }

    /// Exercises `vhlo` (`tag = 11`) and `stablehlo` (`tag = 8`) `Precision` decoding and emission
    /// across `dot_general` (`<5`, `5`, and `12` props + dict fallback) and `convolution` (`<17` and `17` props).
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_v6_precision_config_decode_and_emit_dot_and_convolution() {
        let strs = Vec::new();
        for (code, expected) in [(0_u64, "DEFAULT"), (1, "HIGH"), (2, "HIGHEST")] {
            assert!(matches!(
                decode_v6_attr("vhlo", &[uv(11), uv(code)].concat(), &strs),
                Ok(RawV6Attr::Precision(p)) if p == expected
            ));
            assert!(matches!(
                decode_v6_attr("stablehlo", &[uv(8), uv(code)].concat(), &strs),
                Ok(RawV6Attr::Precision(p)) if p == expected
            ));
        }

        let tables = V6Tables {
            attrs: vec![
                RawV6Attr::Precision("DEFAULT"),                        // 0
                RawV6Attr::Precision("HIGH"),                           // 1
                RawV6Attr::Precision("HIGHEST"),                        // 2
                RawV6Attr::Array(vec![1, 1]),                           // 3: [HIGH, HIGH]
                RawV6Attr::Array(vec![2, 2]),                           // 4: [HIGHEST, HIGHEST]
                RawV6Attr::Array(vec![0, 0]),                           // 5: [DEFAULT, DEFAULT]
                RawV6Attr::Array(vec![1, 9]),                           // 6: mixed invalid array
                RawV6Attr::Array(Vec::new()),                           // 7: empty array
                RawV6Attr::DotDims(vec![], vec![], vec![1], vec![0]),   // 8
                RawV6Attr::Int(1),                                      // 9
                RawV6Attr::DenseArray(1, 0_i64.to_le_bytes().to_vec()), // 10
                RawV6Attr::Str(String::from("precision_config")),       // 11
                RawV6Attr::Str(String::from("precision")),              // 12
                RawV6Attr::Dict(vec![(11, 3)]),                         // 13
                RawV6Attr::Dict(vec![(12, 4)]),                         // 14
            ],
            types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![4, 4], 0)],
            props: vec![
                vec![8, (3 << 1) | 1],   // 0: 2-prop dot_general optional HIGH
                vec![10, 10, 4, 10, 10], // 1: 5-prop vhlo.dot_general_v1 HIGHEST
                vec![9, 9, 10, 9, 10, 9, 9, 3, 10, 9, 10, 9], // 2: 12-prop vhlo.dot_general_v2 HIGH
                vec![8, (5 << 1) | 1],   // 3: 2-prop dot_general DEFAULT
                vec![8],                 // 4: 1-prop dot_general using dict_attr_idx
                vec![9, 9, 9, 9, 10, 9, 9, 10, 10, 9, 9, 10, 10, 3, 10, 9, 10], // 5: 17-prop conv HIGH
                vec![9, 9, 9, 9, 9, (4 << 1) | 1], // 6: <17-prop conv optional HIGHEST
            ],
        };

        assert_eq!(tables.attr_as_precision_vec(1), vec!["HIGH"]);
        assert_eq!(tables.attr_as_precision_vec(3), vec!["HIGH", "HIGH"]);
        assert_eq!(tables.attr_as_precision_vec(6), Vec::<&str>::new());
        assert_eq!(tables.attr_as_precision_vec(7), Vec::<&str>::new());
        assert_eq!(tables.attr_as_precision_vec(9), Vec::<&str>::new());
        assert_eq!(
            tables.extract_precision_config(&[], &[], &[], Some(13)),
            vec!["HIGH", "HIGH"]
        );
        assert_eq!(
            tables.extract_precision_config(&[], &[], &[], Some(14)),
            vec!["HIGHEST", "HIGHEST"]
        );
        assert_eq!(
            tables.extract_precision_config(&[0], &[0], &[99], Some(9)),
            Vec::<&str>::new()
        );
        assert_eq!(
            tables.extract_precision_config(&[(6 << 1) | 1], &[0], &[], None),
            Vec::<&str>::new()
        );

        let ops = vec![
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(0),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(3),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: Some(14),
                prop_idx: Some(4),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.convolution"),
                dict_attr_idx: None,
                prop_idx: Some(5),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.convolution"),
                dict_attr_idx: None,
                prop_idx: Some(6),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
        ];
        let mut ssa = vec![String::from("%arg0")];
        let mut tmp = 0_usize;
        let mut out = String::new();
        emit_v6_ops(&ops, &tables, &mut ssa, &mut tmp, 2, &mut out);
        assert!(out.contains("precision = [HIGH, HIGH]"));
        assert!(out.contains("precision = [HIGHEST, HIGHEST]"));
        assert!(out.contains(
            "precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]"
        ));
        assert!(out.contains(
            "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
        ));
    }

    /// Exercises `0.0.54` Mosaic `tpu.region`, `tpu.prng_random_bits`, `mosaic_custom_call`, and `Shardy` dialect classification.
    #[test]
    fn test_0_0_54_mosaic_pallas_and_shardy_dialect_coverage() {
        use crate::compiler::ast::{AstOpKind, DialectKind};
        use crate::compiler::mlir_bytecode::VhloVersion;
        use crate::compiler::opcode::TpuOpCode;
        use crate::compiler::parser::classify_ast_operation;
        use crate::types::ElementType;

        assert!(VhloVersion::V1_27_1.is_supported());
        let empty_attrs = BTreeMap::new();
        for (dialect, mnem, expected) in [
            (
                DialectKind::TpuMosaic,
                "prng_random_bits",
                AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator),
            ),
            (
                DialectKind::StableHlo,
                "prng_random_bits",
                AstOpKind::HardwareOp(TpuOpCode::RngBitGenerator),
            ),
            (
                DialectKind::TpuMosaic,
                "stochastic_convert",
                AstOpKind::HardwareOp(TpuOpCode::Convert),
            ),
            (
                DialectKind::TpuMosaic,
                "dynamic_gather",
                AstOpKind::HardwareOp(TpuOpCode::Gather),
            ),
            (
                DialectKind::TpuMosaic,
                "iota",
                AstOpKind::HardwareOp(TpuOpCode::Iota),
            ),
            (
                DialectKind::TpuMosaic,
                "pack_elementwise",
                AstOpKind::HardwareOp(TpuOpCode::Reshape),
            ),
            (
                DialectKind::TpuMosaic,
                "core_id",
                AstOpKind::MosaicSemaphore(String::from("core_id")),
            ),
            (
                DialectKind::Sdy,
                "all_gather",
                AstOpKind::HardwareOp(TpuOpCode::AllGather),
            ),
            (
                DialectKind::Sdy,
                "all_reduce",
                AstOpKind::HardwareOp(TpuOpCode::AllReduceSumF32),
            ),
            (
                DialectKind::Sdy,
                "reduce_scatter",
                AstOpKind::HardwareOp(TpuOpCode::ReduceScatter),
            ),
            (
                DialectKind::Sdy,
                "all_to_all",
                AstOpKind::HardwareOp(TpuOpCode::AllToAll),
            ),
        ] {
            assert_eq!(
                classify_ast_operation(dialect, mnem, ElementType::Bf16, &empty_attrs, &[]),
                expected
            );
        }

        let tables = V6Tables {
            types: vec![RawV6Type::Float("bf16"), RawV6Type::Tensor(vec![8, 128], 0)],
            attrs: vec![
                RawV6Attr::Str(String::from("mosaic_custom_call")),
                RawV6Attr::Str(String::from("{}")),
            ],
            props: vec![vec![1, 0]],
        };
        let region_mop = V6OpNode {
            name: String::from("tpu.region"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: Vec::new(),
                ops: vec![
                    V6OpNode {
                        name: String::from("tpu.strided_load"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: vec![1],
                        operands: vec![0],
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("tpu.matmul"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: vec![1],
                        operands: vec![1, 1],
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("tpu.strided_store"),
                        dict_attr_idx: None,
                        prop_idx: None,
                        result_types: Vec::new(),
                        operands: vec![2],
                        regions: Vec::new(),
                    },
                ],
            }],
        };
        let mut m_ssa = vec![String::from("%arg0")];
        let mut stored_out = None;
        let mut tmp = 0_usize;
        let mut out = String::new();
        emit_mosaic_kernel_op(
            &region_mop,
            &tables,
            &mut m_ssa,
            &mut stored_out,
            "tensor<8x128xbf16>",
            "  ",
            &mut tmp,
            &mut out,
        );
        assert!(out.contains("stablehlo.dot_general"));
        assert_eq!(stored_out.as_deref(), Some("%mk0"));

        let cc_op = V6OpNode {
            name: String::from("stablehlo.custom_call"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![1],
            operands: vec![0],
            regions: Vec::new(),
        };
        let mut cc_ssa = vec![String::from("%arg0")];
        let mut cc_out = String::new();
        emit_v6_ops(&[cc_op], &tables, &mut cc_ssa, &mut tmp, 2, &mut cc_out);
        assert!(cc_out.contains("mosaic_custom_call"));
    }

    /// Exercises `JAX 0.12.1` `ReplicaGroupMeshAxesV1Attr` (`tag = 23`), `AxisRefV1Attr` (`tag = 22`),
    /// 2D `DenseIntElementsV1Attr` `replica_groups`, `vhlo.broadcast_v1` leading-axis expansion,
    /// and `TorchTPU 0.3.0` zero-extent `tensor<0xbf16>` shape preservation.
    #[test]
    fn test_0_0_54_jax_replica_group_mesh_axes_and_torchtpu_zero_extent_shapes() {
        use crate::compiler::CompiledProgram;
        use crate::compiler::ast::{
            DenseElementsAttr, DimensionSize, MlirAttribute, RankedTensorType, SdyMeshAttr,
            expand_mesh_axes_to_replica_groups, parse_replica_group_mesh_axes_text,
        };
        use crate::compiler::opcode::TpuOpCode;
        use crate::types::ElementType;

        // 1. Real JAX 0.12.1 `shard_map` VHLO portable bytecode (`all_gather_v2` + `all_reduce_v2`)
        let jax_shard_map_b64 = "TUzvUg1TdGFibGVITE9fdjEuMjUuMwABLQcBBQkXAQUPEwMHFxsfBQ0jJysvMzcD67sZAXkHCw8LDw8TCwsLCwsPDw8PCw8bCw8LDwsLEwsTGw8bDwsLDxsLCw8LDw8LGwsbCwsPCw8LDxsbCw8PCw8DExcPDw8bFw8TEwUxDwsLDwsLDxMLCwsLDw8PDwtPLy8PDw8LAQsPDxcHFwUPFwcXBxMPFwJ+BR8FHR1DRQUfHSELHQdtAwMxMwUhBSMFJQUnBQsdSQEdWVsdXRsdX2EFKR1vcQMFJykrLQUrEQERBS0RAQUFLwUxAwM1NwUzAQU5PQMFDxETOxEDEQMFDxUTPxEDBQU1BTcdB0ctAwcRGX0FOQkXHU9RBTsVUxsdVVcFPS0DBxUX6wU/LQMHFzmHBUEFQx1jAQVFHWdpBUcdB2stAwcTOVctAwcTH2sFSR0hAR11dwVLFQsLBQV9fwEPA4EDIxEDJwUNSwWDhwELA4UBAQkjAQsBAQEBBREVExEFHTUFAwMDkw0BIxcDA5kNA5udHU0dTx1RHVMTEQEvjacDA6ktqwEdIx8TIQIAAAAAAAAABAAAAAAAAAAfExEAAAAAAAAAAB8TEQEAAAAAAAAAL421AwO3LbkBHScBAgIBAgQbBSERBwsbBQkRBykFIRENCSkFCRENHSkDCREpAQ0RAwsDCwQ6AgUDUQElAQcEEgIDAQ0FQQENAwVBBQ0FDVABBwcE4QMJEwMXGQABBhkDBQMBB1ZNCQMFAwMHBJcDDRsDEx8AAQYFAw8DAQ9GBQsDCwMDEUZlDQMPAwUTVgkPAw8DBwcELQMHCwUrIysjABUGcwMVBQEDCwQJAwUBBgkDCQMJCQQfAwsBBh0DCwMFCwQdAwcGAwEFAQDKBlUPCw8hCQ0NFRcREwclBRcPCx8PJSkLDQsLCyMTDx0THREVDycLDzcLCRFidWlsdGluAHNkeQB2aGxvAHVucmVhbGl6ZWRfY29udmVyc2lvbl9jYXN0AG1vZHVsZQBtZXNoAG1hbnVhbF9jb21wdXRhdGlvbgByZXR1cm4AcmV0dXJuX3YxAGZ1bmNfdjEAYWxsX2dhdGhlcl92MgBzbGljZV92MQBhbGxfcmVkdWNlX3YyAGFkZF92MQA8c3RyaW5nPgBmbi48bG9jYWxzPi5ib2R5AG5hbWUAZGF0YQBzaXplAG1vZGVsAHBzdW0AbWhsby5udW1fcGFydGl0aW9ucwBtaGxvLm51bV9yZXBsaWNhcwBqaXRfZm4Ac3RhYmxlaGxvLm1lc2gAYXhlcwBtZXNoXzAAYWxsX2dhdGhlcgB4AGppdChmbikvc2hhcmRfbWFwAGZuADxtb2R1bGU+AGppdChmbikAc2hhcmRfbWFwOgBzaGFyZF9tYXAAc2xpY2UAcHN1bToAYWRkAGpheC5yZXN1bHRfaW5mbwByZXN1bHQAbWFpbgBwdWJsaWMACEMRBV8BBXkXBXlBC5GVl5+hB3uJewmji6WPB62vsQeLs48=";
        let jax_bytes = decode_base64_bytes(jax_shard_map_b64).unwrap_or_default();
        assert_ne!(jax_bytes.len(), 0);
        let jax_prog_res = CompiledProgram::compile("mlir", &jax_bytes, b"");
        assert!(jax_prog_res.is_ok());
        if let Ok(jax_prog) = jax_prog_res {
            let ag = jax_prog
                .instruction_bundles
                .iter()
                .find(|b| b.opcode == TpuOpCode::AllGather);
            let ar = jax_prog
                .instruction_bundles
                .iter()
                .find(|b| b.opcode == TpuOpCode::AllReduceSumF32);
            assert!(ag.is_some_and(|b| b.attrs.replica_groups == vec![vec![0, 1, 2, 3]]));
            assert!(ar.is_some_and(
                |b| b.attrs.replica_groups == vec![vec![0], vec![1], vec![2], vec![3]]
            ));
        }

        // 2. Real TorchTPU 0.3.0 zero-extent `prog_029.mlir` (`tensor<0xbf16>` constant return)
        let torch_zero_b64 = "TUzvUg1TdGFibGVITE9fdjEuMjQuMAABGQUBBQkBAwsDBw8TFwMpEwcBCQcLDwsDCwsLCwsXAwcTEwcCPR8FDR0HAQUPAwEjAx0RHRMfAQUAACkDAQURAQMBBQRBBQFQAQEHBDEDAQUDUAEDBwQdAwMJBUIFBQMBBwQBAwEGAwEFAQAiAxUDC3+NFRkRDwsRYnVpbHRpbgB2aGxvAG1vZHVsZQBmdW5jX3YxAGNvbnN0YW50X3YxAHJldHVybl92MQB0dF9qaXRfc2NhbGVkX2RvdF9wcm9kdWN0X2Z1c2VkX2F0dGVudGlvbl9vdmVycmlkZWFibGVfYmFja3dhcmRfemVyb3MAc2NhbGVkX2RvdF9wcm9kdWN0X2Z1c2VkX2F0dGVudGlvbl9vdmVycmlkZWFibGVfYmFja3dhcmQvemVyb3MAbWFpbgAACBkHBQcBCwkLCQ0PAxE=";
        let torch_bytes = decode_base64_bytes(torch_zero_b64).unwrap_or_default();
        let torch_prog_res = CompiledProgram::compile("mlir", &torch_bytes, b"");
        assert!(torch_prog_res.is_ok());
        if let Ok(torch_prog) = torch_prog_res {
            assert_eq!(
                torch_prog.output_shapes.first().map(|s| s.dims.as_slice()),
                Some(&[0_i64][..])
            );
        }

        let vhlo107_b64 = "TUzvUg1TdGFibGVITE9fdjEuOS4wAAE5BwEFCSMBAw8DAxMFHxcbHyMnKy8zNzs/Q0dLTwNaAucvAXMLCxMjEwsLCw8LDwsTEwsTCw8bCwsLDwsTExMXFxcTExMTExMTExMTExMTExMTExMTExMXExMTExMDBRMPBXELCw8LCwsLCwsLLxMLLwsLCxcLGxMLCxsTCwsLDxMLCwsLCwsLD48fFwsbCwsLEwsLGwsLCy8vLwEFDw8FKx8HHx8HDwcfHxMfHxcTHxcfBxMfFwKuCAUpBSsXAQsVAwcDCQ8RExUDAwsNBS0FLwUxEQERBTMRAQUFNRcBAwMDAx0fBTcDAyEjBTkBAyUDBScpKy0FOwU9BT8RAxEFCRcBBQcXAQkHFwEpBxcBC+4CFwELXgMXAQvSAxcBDRkXAQ8ZFwERGRcBExkXARUZFwEfDxcBFxkXARdBFwEZHRcBGxMXASk3FwErGRcBLRUXAS8VFwExFRcBMxUXATUVFwE3FRcBOQsXAQk1FwEJbRcBCSICAwMDywMDA9MDAwPZFwEjFRcBJQsFA3UBAz0RIycDAR8pAR1BBQMdKx1DHUUdRx1JHx8RAQAAAAAAAAADBY+PFwEfHxEAAAAAAAAAAB1LHU0LAwMHm52lDQENBYGfhaMNA4OhHU8dUQ0FgaeFqw0Dg6kdUx1VIyEDA7ENA7O1HVcdWR1bHV0jIx1fIyUTDQUfLUEAAAAAAAAAAAEAAAAAAAAAAgAAAAAAAAADAAAAAAAAAB8PCQAAgD8pAQEByScBDQXNz5OVHWEdYx1lDQPV1x1nHWkNBZOV290dax1tHW8fFxEIAAAAAAAAAB8XEQAAAAAAAAAAHxcRAQAAAAAAAAABAgIBAgQpBQICAggRBSkFAgICEAcpBQICAhARHSkBEQkpBQIQAggHKQUCCAIQBykDCQ0pBQIQAiAHKQUCIAIQBykFISERKQMFDREHCRkbAx0RAwUDBREHCRMVAwtDKQMBDSkFAgICCAcpBQURDQTOAwUBURkHAQcEpgMDAREDQTEbAwdQMwUHBHMDExcHE2MzZTdnAA9HBWkHBwkTFQcBAwULRwVrCQMLBwcJCw9HBW0LAwsDDSFGbw0DHQMPBQRxAxEHUDUPBwSDAxEjAwtRABVCUxEDDxdGVRMDBQMDGQZXAwUDARtGWRUDBQMHDQZbAwUFBQkdBl0DBQUFCx8GXwMFBQENBQRhAw8HUAUXBwSlAxEbBxM3JzkrOwAJRj0ZAwUFAQMLRj8bAwUDBxEGQQMrAwkJRkMZAwsFCwUTVkUdAwsDDQcELQMHCwUfSR9LAA0GTQMPBQEDBQRPAwUFBEcDDwYDAQUBAKYOcTdbLRMXN7crEQ8LDyErRytHMSlBCx0jAwsHCwsfGSUpOx8zBRMZFR8VKRkdFx8PER8RFQsPCwkRYnVpbHRpbgBzZHkAdmhsbwBtb2R1bGUAbWVzaAByZXR1cm5fdjEAZnVuY192MQBkb3RfZ2VuZXJhbF92MgBjYWxsX3YxAGFkZF92MQBjdXN0b21fY2FsbF92MQBjb252ZXJ0X3YxAGFsbF9yZWR1Y2VfdjIAY29uc3RhbnRfdjEAYnJvYWRjYXN0X2luX2RpbV92MQBuZWdhdGVfdjEAZXhwb25lbnRpYWxfdjIAZGl2aWRlX3YxAG11bHRpcGx5X3YxAHNsaWNlX3YxAC0AbWhsby5mcm9udGVuZF9hdHRyaWJ1dGVzAHhsYS5zZHkubWVzaGVzAHttZXNoID0gI3NkeS5tZXNoPFsidHAiPTRdPn0AbWhsby5udW1fcGFydGl0aW9ucwBtaGxvLm51bV9yZXBsaWNhcwBqaXRfX2xhbWJkYQBzdGFibGVobG8ubWVzaABheGVzAG5hbWUAdHAAc2l6ZQAAeGxhLnNkeS5zaGFyZGluZwBtaGxvLnNoYXJkaW5nAHNpbHUAeGxhLnNkeS5tYW51YWxfY29tcHV0YXRpb25fYm9keQB4bGEuc2R5Lm1hbnVhbF9heGVzACNzZHk8bWFudWFsX2F4ZXN7InRwIn0+ACNzZHkuc2hhcmRpbmc8QG1lc2gsIFt7fSwgeyJ0cCJ9XT4Ae2RldmljZXM9WzEsNF08PVs0XX0AI3NkeS5zaGFyZGluZzxAbWVzaCwgW3sidHAifSwge31dPgB7ZGV2aWNlcz1bNCwxXTw9WzRdfQBqYXgucmVzdWx0X2luZm8AcmVzdWx0AG1haW4AcHVibGljAHByaXZhdGUAeGxhLnNkeS5pbl9zaGFyZGluZ3MAI3NkeS5zaGFyZGluZ19wZXJfdmFsdWU8WzxAbWVzaCwgW3t9LCB7fV0+LCA8QG1lc2gsIFt7fSwgeyJ0cCJ9XT4sIDxAbWVzaCwgW3sidHAifSwge31dPl0+AHhsYS5zZHkuR2xvYmFsVG9Mb2NhbFNoYXBlAGlubGluZWFibGUAeGxhX2xhdGUAeGxhLnNkeS5vdXRfc2hhcmRpbmdzACNzZHkuc2hhcmRpbmdfcGVyX3ZhbHVlPFs8QG1lc2gsIFt7fSwge31dPl0+AHhsYS5zZHkuTG9jYWxUb0dsb2JhbFNoYXBlAAiVHwUvAQVzLwuZra+3uRGXfdF5f3l5eQOJEZd933l/eXl5B+Hj5Qt5u3mHvQPFA3sDxwt5v3mJfRl3d3t3i3d3jXt3kXcDhwfBw38=";
        let vhlo107_raw = decode_base64_bytes(vhlo107_b64).unwrap_or_default();
        let p_107_res = CompiledProgram::compile("mlir", &vhlo107_raw, b"");
        assert!(p_107_res.is_ok());
        if let Ok(p_107) = p_107_res {
            let ar_107 = p_107
                .instruction_bundles
                .iter()
                .find(|b| b.opcode == TpuOpCode::AllReduceSumF32);
            assert_eq!(
                ar_107
                    .and_then(|b| b.attrs.output_shape.as_ref())
                    .map(|s| s.dims.as_slice()),
                Some(&[8_i64, 8_i64][..])
            );
        }

        // 3. Textual `#stablehlo.replica_group_mesh_axes`, `broadcast`, and AST helper branches
        assert_eq!(DimensionSize::Static(0).concrete_extent(), 0);
        assert_eq!(DimensionSize::Bounded(0).concrete_extent(), 0);
        assert_eq!(DimensionSize::Static(-1).concrete_extent(), 1);
        assert_eq!(DimensionSize::Dynamic.concrete_extent(), 1);

        let empty_groups: Vec<Vec<usize>> = Vec::new();
        let empty_mesh = SdyMeshAttr::default();
        assert_eq!(
            expand_mesh_axes_to_replica_groups(&empty_mesh, &[]),
            empty_groups
        );
        let dev_only_mesh = SdyMeshAttr {
            name: String::from("m"),
            axes: Vec::new(),
            device_ids: vec![3, 2, 1, 0],
        };
        assert_eq!(
            expand_mesh_axes_to_replica_groups(&dev_only_mesh, &[]),
            vec![vec![3, 2, 1, 0]]
        );
        let mesh_2x2 = SdyMeshAttr {
            name: String::from("m2"),
            axes: vec![(String::from("x"), 2), (String::from("y"), 2)],
            device_ids: vec![0, 1, 2, 3],
        };
        assert_eq!(
            expand_mesh_axes_to_replica_groups(&mesh_2x2, &[String::from("missing")]),
            empty_groups
        );
        assert_eq!(
            expand_mesh_axes_to_replica_groups(&mesh_2x2, &[String::from("x"), String::from("x")]),
            vec![vec![0, 2], vec![1, 3]]
        );
        assert!(parse_replica_group_mesh_axes_text("plain").is_none());
        assert!(parse_replica_group_mesh_axes_text("replica_group_mesh_axes<no_at>").is_none());
        assert!(parse_replica_group_mesh_axes_text("replica_group_mesh_axes<mesh = @>").is_none());
        assert!(
            parse_replica_group_mesh_axes_text("replica_group_mesh_axes<mesh = @m2, axes = [\"x>")
                .is_some()
        );

        let mut meshes = BTreeMap::new();
        assert_eq!(
            MlirAttribute::String(String::from(
                "#stablehlo.replica_group_mesh_axes<mesh = @m2, axes = [\"y\"]>"
            ))
            .to_replica_groups(&meshes),
            empty_groups
        );
        meshes.insert(String::from("m2"), mesh_2x2);
        assert_eq!(
            MlirAttribute::String(String::from("plain")).to_replica_groups(&meshes),
            empty_groups
        );
        assert_eq!(
            MlirAttribute::Bool(true).to_replica_groups(&meshes),
            empty_groups
        );
        assert_eq!(
            MlirAttribute::DenseI64Array(Vec::new()).to_replica_groups(&meshes),
            empty_groups
        );
        assert_eq!(
            MlirAttribute::DenseI64Array(vec![0, 1]).to_replica_groups(&meshes),
            vec![vec![0, 1]]
        );
        let de_empty = MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: Vec::new(),
            raw_bytes: None,
            is_splat: false,
            tensor_type: None,
        });
        assert_eq!(de_empty.to_replica_groups(&meshes), empty_groups);
        let de_raw = MlirAttribute::DenseElements(DenseElementsAttr {
            values_f64: Vec::new(),
            raw_bytes: Some(
                [0_i64, 1_i64]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            is_splat: false,
            tensor_type: Some(RankedTensorType {
                dims: vec![DimensionSize::Static(2)],
                element_type: ElementType::S64,
                encoding: None,
                layout: None,
            }),
        });
        assert_eq!(de_raw.to_replica_groups(&meshes), vec![vec![0, 1]]);

        let textual_mlir = r#"
module @mesh_axes_and_bcast {
  sdy.mesh @mesh_0 = <["data"=2, "model"=2]>
  func.func @main(%arg0: tensor<4xf32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.all_reduce"(%arg0) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %sum = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_0, axes = [#stablehlo.axis_ref<name = "model">]>} : (tensor<4xf32>) -> tensor<4xf32>
    %1 = "stablehlo.broadcast"(%0) {broadcast_sizes = array<i64: 2>} : (tensor<4xf32>) -> tensor<2x4xf32>
    return %1 : tensor<2x4xf32>
  }
}
"#;
        let parsed_txt = CompiledProgram::compile("mlir", textual_mlir.as_bytes(), b"");
        assert!(parsed_txt.is_ok());
        if let Ok(tp) = parsed_txt {
            let bcast = tp
                .instruction_bundles
                .iter()
                .find(|b| b.opcode == TpuOpCode::BroadcastInDim);
            assert!(bcast.is_some_and(|b| b.attrs.broadcast_dims == vec![1]));
        }

        // 4. Direct V6Tables branches for 2D DenseElements replica_groups, fallback mesh, SdyAxisRef, broadcast, reduce_scatter, all_to_all
        let mut dense_rg_bytes = Vec::new();
        for v in [0_i64, 1, 2, 3] {
            dense_rg_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let rg_tables = V6Tables {
            types: vec![
                RawV6Type::Float("f32"),
                RawV6Type::Int(64, 0),
                RawV6Type::Tensor(vec![4], 0),
                RawV6Type::Tensor(vec![2, 4], 0),
                RawV6Type::Tensor(vec![2, 2], 1),
            ],
            attrs: vec![
                RawV6Attr::SdyMeshAxis(String::from("x"), 2), // 0
                RawV6Attr::SdyMeshAxis(String::from("y"), 2), // 1
                RawV6Attr::SdyMesh(vec![0, 1]),               // 2
                RawV6Attr::Str(String::from("other_mesh")),   // 3
                RawV6Attr::SdyAxisRef(String::from("y")),     // 4
                RawV6Attr::Array(vec![4]),                    // 5
                RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx: 99,
                    axes_attr_idx: 5,
                }, // 6: fallback unnamed mesh + SdyAxisRef
                RawV6Attr::DenseElements(4, dense_rg_bytes),  // 7: 2x2 i64 replica_groups
                RawV6Attr::Str(String::from("replica_groups")), // 8
                RawV6Attr::Dict(vec![(8, 7)]),                // 9
                RawV6Attr::Int(0),                            // 10
                RawV6Attr::DenseArray(1, 2_i64.to_le_bytes().to_vec()), // 11: broadcast_sizes = [2]
            ],
            props: vec![
                vec![2],                    // 0: unnamed sdy.mesh fallback
                vec![10, (6 << 1) | 1, 10], // 1: reduce_scatter with shifted ReplicaGroupMeshAxes
                vec![10, 10, 10, 10, 10],   // 2: all_to_all using dict_attr_idx 9
                vec![11],                   // 3: stablehlo.broadcast
            ],
        };
        let reduce_reg = V6Region {
            is_isolated: false,
            arg_types: vec![0, 0],
            ops: vec![V6OpNode {
                name: String::from("stablehlo.return"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: Vec::new(),
                operands: vec![1],
                regions: Vec::new(),
            }],
        };
        let extra_ops = vec![
            V6OpNode {
                name: String::from("stablehlo.reduce_scatter"),
                dict_attr_idx: None,
                prop_idx: Some(1),
                result_types: vec![2],
                operands: vec![0],
                regions: vec![reduce_reg],
            },
            V6OpNode {
                name: String::from("stablehlo.all_to_all"),
                dict_attr_idx: Some(9),
                prop_idx: Some(2),
                result_types: vec![2],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.broadcast"),
                dict_attr_idx: None,
                prop_idx: Some(3),
                result_types: vec![3],
                operands: vec![0],
                regions: Vec::new(),
            },
        ];
        let mut ssa_extra = vec![String::from("%arg0")];
        let mut tmp_extra = 0_usize;
        let mut out_extra = String::new();
        emit_v6_ops(
            &extra_ops,
            &rg_tables,
            &mut ssa_extra,
            &mut tmp_extra,
            2,
            &mut out_extra,
        );
        assert!(out_extra.contains("replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>"));
        assert!(
            out_extra
                .contains("stablehlo.broadcast_in_dim %arg0, dims = [1] : () -> tensor<2x4xf32>")
        );

        // 5. Multi-result `sdy.manual_computation` (VJP returning distinct shard + weight-gradient types)
        let mc_reg = V6Region {
            is_isolated: true,
            arg_types: vec![2, 3],
            ops: vec![
                V6OpNode {
                    name: String::from("builtin.unrealized_conversion_cast"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: vec![2],
                    operands: vec![0],
                    regions: Vec::new(),
                },
                V6OpNode {
                    name: String::from("sdy.return"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: Vec::new(),
                    operands: vec![2, 1],
                    regions: Vec::new(),
                },
            ],
        };
        let mc_multi_op = V6OpNode {
            name: String::from("sdy.manual_computation"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![2, 3],
            operands: vec![0, 1],
            regions: vec![mc_reg],
        };
        let mut ssa_mc = vec![String::from("%arg0"), String::from("%arg1")];
        let mut tmp_mc = 0_usize;
        let mut out_mc = String::new();
        let consumer_op = V6OpNode {
            name: String::from("stablehlo.negate"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: vec![3],
            operands: vec![2],
            regions: vec![V6Region {
                is_isolated: false,
                arg_types: Vec::new(),
                ops: vec![V6OpNode {
                    name: String::from("stablehlo.add"),
                    dict_attr_idx: None,
                    prop_idx: None,
                    result_types: vec![3],
                    operands: vec![2, 99],
                    regions: Vec::new(),
                }],
            }],
        };
        emit_v6_ops(
            &[mc_multi_op, consumer_op],
            &rg_tables,
            &mut ssa_mc,
            &mut tmp_mc,
            2,
            &mut out_mc,
        );
        assert!(out_mc.contains("%mc_out0_0 = stablehlo.custom_call @SPMDShardToFullShape"));
        assert!(out_mc.contains("%mc_out0_1 = stablehlo.custom_call @SPMDShardToFullShape"));

        // 6. FP8 VHLO type tags (`6`, `7`, `27`, `28`, `29`), `stablehlo.composite`, `DotDims` (< 5 props), and `extract_collective_replica_groups_attr` edges
        for (fp8_tag, expected_fp8) in [
            (6_u64, "f8E4M3FN"),
            (7_u64, "f8E5M2"),
            (27_u64, "f8E4M3FNUZ"),
            (28_u64, "f8E5M2FNUZ"),
            (29_u64, "f8E4M3B11FNUZ"),
        ] {
            assert_eq!(
                decode_v6_type("vhlo", &uv(fp8_tag)),
                RawV6Type::Float(expected_fp8)
            );
        }
        let edge_rg_tables = V6Tables {
            attrs: vec![
                RawV6Attr::SdyMeshAxis(String::from("x"), 2), // 0
                RawV6Attr::SdyMesh(vec![0, 99]),              // 1: valid + invalid axis idx
                RawV6Attr::Str(String::from("other")),        // 2
                RawV6Attr::AxisRef { name_attr_idx: 99 },     // 3: invalid name_attr_idx
                RawV6Attr::SdyAxisRef(String::from("x")),     // 4: SdyAxisRef arm
                RawV6Attr::Array(vec![3, 4, 99]), // 5: mixed AxisRef / SdyAxisRef / unknown
                RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx: 99,
                    axes_attr_idx: 5,
                }, // 6: empty mesh_name ("")
                RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx: 2,
                    axes_attr_idx: 99,
                }, // 7: non-Array axes_attr_idx + fallback unnamed SdyMesh
                RawV6Attr::SdyAxisRef(String::from("missing")), // 8
                RawV6Attr::Array(vec![8]),        // 9
                RawV6Attr::ReplicaGroupMeshAxes {
                    mesh_attr_idx: 99,
                    axes_attr_idx: 9,
                }, // 10: empty groups (`m_cnt == 0`)
                RawV6Attr::DenseElements(99, Vec::new()), // 11: bad ty_idx
                RawV6Attr::DenseElements(0, Vec::new()), // 12: 1D tensor (`dims.len() != 2`)
                RawV6Attr::DenseElements(1, Vec::new()), // 13: 2D float tensor (non-Int)
                RawV6Attr::DenseElements(2, Vec::new()), // 14: 2D `0x2` int tensor (`expected == 0`)
                RawV6Attr::DenseElements(3, Vec::new()), // 15: 2D `2x2` int tensor with empty vals
                RawV6Attr::Dict(vec![(2, 2)]), // 16: dict without "replica_groups" / "decomposition"
                RawV6Attr::Str(String::from("decomposition")), // 17
                RawV6Attr::Str(String::from("chlo.erf.impl_0")), // 18
                RawV6Attr::Str(String::new()), // 19: empty string
                RawV6Attr::Dict(vec![(17, 18)]), // 20: dict with valid "decomposition"
                RawV6Attr::Dict(vec![(17, 19)]), // 21: dict with empty "decomposition"
                RawV6Attr::Dict(vec![(17, 1)]), // 22: dict with non-string "decomposition"
                RawV6Attr::DotDims(vec![0], vec![0], vec![1], vec![1]), // 23: DotDims
            ],
            types: vec![
                RawV6Type::Tensor(vec![2], 4),    // 0: 1D int
                RawV6Type::Tensor(vec![2, 2], 5), // 1: 2D float
                RawV6Type::Tensor(vec![0, 2], 4), // 2: 0x2 int
                RawV6Type::Tensor(vec![2, 2], 4), // 3: 2x2 int
                RawV6Type::Int(64, 0),            // 4
                RawV6Type::Float("f32"),          // 5
            ],
            props: vec![
                vec![1],     // 0: unnamed SdyMesh (`len == 1`)
                vec![1, 2],  // 1: named SdyMesh @other
                vec![18],    // 2: composite prop `.impl`
                vec![2],     // 3: composite prop fallback non-`.impl`
                vec![19, 1], // 4: composite prop empty/non-str
                vec![23],    // 5: short dot_general with DotDims
            ],
        };
        assert!(
            edge_rg_tables
                .extract_collective_replica_groups_attr(&[6], Some(16))
                .is_some()
        );
        assert!(
            edge_rg_tables
                .extract_collective_replica_groups_attr(&[7], None)
                .is_some()
        );
        assert!(
            edge_rg_tables
                .extract_collective_replica_groups_attr(
                    &[10, (11 << 1) | 1, 12, (13 << 1) | 1, 14, (15 << 1) | 1],
                    None,
                )
                .is_none()
        );
        let no_mesh_tables = V6Tables {
            attrs: edge_rg_tables.attrs.clone(),
            types: Vec::new(),
            props: vec![vec![2]],
        };
        assert!(
            no_mesh_tables
                .extract_collective_replica_groups_attr(&[6], None)
                .is_none()
        );

        let comp_ops = vec![
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: None,
                prop_idx: Some(2),
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: None,
                prop_idx: Some(3),
                result_types: vec![1, 1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: Some(20),
                prop_idx: Some(4),
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: Some(21),
                prop_idx: None,
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: Some(22),
                prop_idx: None,
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.composite"),
                dict_attr_idx: Some(16),
                prop_idx: None,
                result_types: vec![1],
                operands: vec![0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.dot_general"),
                dict_attr_idx: None,
                prop_idx: Some(5),
                result_types: vec![1],
                operands: vec![0, 0],
                regions: Vec::new(),
            },
            V6OpNode {
                name: String::from("stablehlo.broadcast"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![5],
                operands: vec![0],
                regions: Vec::new(),
            },
        ];
        let mut comp_ssa = vec![String::from("%arg0")];
        let mut comp_tmp = 0_usize;
        let mut comp_out = String::new();
        emit_v6_ops(
            &comp_ops,
            &edge_rg_tables,
            &mut comp_ssa,
            &mut comp_tmp,
            2,
            &mut comp_out,
        );
        assert!(comp_out.contains("func.call @chlo.erf.impl_0(%arg0)"));
        assert!(comp_out.contains("func.call @other(%arg0)"));
        assert!(comp_out.contains("func.call @helper(%arg0)"));
        assert!(comp_out.contains("lhs_batching_dimensions = [0]"));

        let don_tables = V6Tables {
            attrs: vec![
                RawV6Attr::Str(String::from("tf.aliasing_output")),
                RawV6Attr::Int(0),
                RawV6Attr::Str(String::from("jax.buffer_donor")),
                RawV6Attr::Int(-1),
                RawV6Attr::Int(0),
                RawV6Attr::Dict(vec![(0, 1), (0, 0), (2, 3), (2, 4), (1, 1)]),
                RawV6Attr::Array(vec![5]),
                RawV6Attr::Str(String::from("arg_attrs")),
                RawV6Attr::Dict(vec![(7, 6)]),
                RawV6Attr::Dict(vec![(7, 0)]),
                RawV6Attr::TypeRef(1),
                RawV6Attr::Str(String::from("main")),
            ],
            types: vec![
                RawV6Type::Tensor(vec![4], 2),
                RawV6Type::Func(vec![0], vec![0]),
                RawV6Type::Float("f32"),
            ],
            props: vec![vec![0, 10, 0, 11]],
        };
        let mut parts = Vec::new();
        don_tables.append_arg_donation_attrs(0, &mut parts);
        assert_eq!(parts, [] as [String; 0]);
        don_tables.append_arg_donation_attrs(5, &mut parts);
        assert_eq!(
            parts,
            vec![
                String::from("tf.aliasing_output = 0 : i32"),
                String::from("jax.buffer_donor = true"),
            ]
        );
        let root_with_dict_arg_attrs = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: Some(8),
                        prop_idx: Some(0),
                        result_types: Vec::new(),
                        operands: Vec::new(),
                        regions: Vec::new(),
                    },
                    V6OpNode {
                        name: String::from("func.func"),
                        dict_attr_idx: Some(9),
                        prop_idx: Some(0),
                        result_types: Vec::new(),
                        operands: Vec::new(),
                        regions: Vec::new(),
                    },
                ],
            }],
        };
        let rendered_don = render_v6_module_text(&don_tables, &root_with_dict_arg_attrs);
        assert!(rendered_don.contains("tf.aliasing_output = 0 : i32"));
        assert!(rendered_don.contains("jax.buffer_donor = true"));

        for (asm_bytes, expected) in [
            (&b"f8E5M2\0"[..], "f8E5M2"),
            (&b"f8E4M3FN\0"[..], "f8E4M3FN"),
            (&b"f8E5M2FNUZ\0"[..], "f8E5M2FNUZ"),
            (&b"f8E4M3FNUZ\0"[..], "f8E4M3FNUZ"),
            (&b"f8E4M3B11FNUZ\0"[..], "f8E4M3B11FNUZ"),
            (&b"bf16\0"[..], "bf16"),
            (&b"f16\0"[..], "f16"),
            (&b"f64\0"[..], "f64"),
            (&b"f32\0"[..], "f32"),
            (&[0xFF_u8][..], "f32"),
        ] {
            assert_eq!(
                decode_v6_asm_type_fallback(asm_bytes),
                RawV6Type::Float(expected)
            );
        }
        for (btag, expected) in [
            (21_u64, "f32"),
            (22_u64, "f8E5M2"),
            (23_u64, "f8E4M3FN"),
            (24_u64, "f8E4M3FN"),
            (25_u64, "f8E5M2FNUZ"),
            (26_u64, "f8E4M3FNUZ"),
            (27_u64, "f8E4M3B11FNUZ"),
        ] {
            assert_eq!(
                decode_v6_type("builtin", &uv(btag)),
                RawV6Type::Float(expected)
            );
        }

        // Cover `tag == 20` scalable vector type branch (`283:16 T`) and non-custom Section 3 type (`3354:12 F`)
        let mut scalable_vec_payload = uv(20);
        scalable_vec_payload.extend(uv(0));
        scalable_vec_payload.extend(uv(1));
        scalable_vec_payload.extend(uv(8));
        scalable_vec_payload.extend(uv(0));
        assert_eq!(
            decode_v6_type("builtin", &scalable_vec_payload),
            RawV6Type::Tensor(vec![4], 0)
        );

        let mut non_cust_ty = MLIR_BYTECODE_MAGIC.to_vec();
        non_cust_ty.extend(uv(5));
        non_cust_ty.extend_from_slice(b"MLIR20\0");
        let s0_nc = {
            let mut b = uv(2);
            b.extend(uv(15));
            b.extend(uv(8));
            b.extend_from_slice(b"builtin\0builtin.module\0");
            b
        };
        let s1_nc = {
            let mut b = uv(1);
            b.extend(uv(0));
            b.extend(uv(1));
            b.extend(uv(0));
            b.extend(uv(1));
            b.extend(uv(2));
            b
        };
        let s2_nc = b"f8E4M3FN\0".to_vec();
        let s3_nc = {
            let mut b = uv(0);
            b.extend(uv(1));
            b.extend(uv(0));
            b.extend(uv(1));
            b.extend(uv((s2_nc.len() as u64) << 1)); // `is_cust == false`
            b
        };
        let mut s4_nc = uv(0);
        s4_nc.extend(uv(0));
        s4_nc.push(0x00);
        s4_nc.extend(uv(0));
        non_cust_ty.extend(build_section(0, &s0_nc, None));
        non_cust_ty.extend(build_section(1, &s1_nc, None));
        non_cust_ty.extend(build_section(2, &s2_nc, None));
        non_cust_ty.extend(build_section(3, &s3_nc, None));
        non_cust_ty.extend(build_section(4, &s4_nc, None));
        assert!(decode_llvm_mlir_v6_to_text(&non_cust_ty).is_some());

        // Cover `stablehlo.sort` >3-op total-order comparator compaction (`fast_cmp_dir`) and fallbacks
        let sort_tables = V6Tables {
            attrs: vec![
                RawV6Attr::Int(0),
                RawV6Attr::CmpDir("EQ"),
                RawV6Attr::CmpDir("LT"),
                RawV6Attr::CmpDir("GT"),
            ],
            types: vec![
                RawV6Type::Float("f32"),
                RawV6Type::Tensor(vec![], 0),
                RawV6Type::Int(1, 0),
                RawV6Type::Tensor(vec![], 2),
                RawV6Type::Tensor(vec![4], 0),
            ],
            props: vec![
                vec![u64::MAX, 0, 1], // out-of-range, non-CmpDir `Int(0)`, `CmpDir("EQ")`
                vec![2],              // direct `CmpDir("LT")` (`(pv & 1) == 0`)
                vec![7], // shifted `(7 >> 1) == 3` -> `CmpDir("GT")` (`direct` out-of-range)
            ],
        };
        let mk_cmp = |p: Option<usize>| V6OpNode {
            name: String::from("stablehlo.compare"),
            dict_attr_idx: None,
            prop_idx: p,
            result_types: vec![3],
            operands: vec![0, 1],
            regions: Vec::new(),
        };
        let mk_ret = || V6OpNode {
            name: String::from("stablehlo.return"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: vec![0],
            regions: Vec::new(),
        };
        let sort_ops = vec![
            // 1. Direct `CmpDir("LT")` after skipping `prop_idx: None` and `CmpDir("EQ")`
            V6OpNode {
                name: String::from("stablehlo.sort"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![4],
                operands: vec![0],
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: vec![1, 1],
                    ops: vec![mk_cmp(None), mk_cmp(Some(0)), mk_cmp(Some(1)), mk_ret()],
                }],
            },
            // 2. Shifted `CmpDir("GT")` (`(pv & 1) != 0`)
            V6OpNode {
                name: String::from("stablehlo.sort"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![4],
                operands: vec![0],
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: vec![1, 1],
                    ops: vec![mk_ret(), mk_ret(), mk_cmp(Some(2)), mk_ret()],
                }],
            },
            // 3. Fallback: `reg.ops.len() > 3` && `reg.arg_types.len() >= 2` but only `CmpDir("EQ")`
            V6OpNode {
                name: String::from("stablehlo.sort"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![4],
                operands: vec![0],
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: vec![1, 1],
                    ops: vec![mk_cmp(Some(0)), mk_ret(), mk_ret(), mk_ret()],
                }],
            },
            // 4. Fallback: `reg.ops.len() > 3` but `reg.arg_types.len() < 2`
            V6OpNode {
                name: String::from("stablehlo.sort"),
                dict_attr_idx: None,
                prop_idx: None,
                result_types: vec![4],
                operands: vec![0],
                regions: vec![V6Region {
                    is_isolated: false,
                    arg_types: vec![1],
                    ops: vec![mk_cmp(Some(1)), mk_ret(), mk_ret(), mk_ret()],
                }],
            },
        ];
        let mut sort_ssa = vec![String::from("%arg0")];
        let mut sort_tmp = 0_usize;
        let mut sort_out = String::new();
        emit_v6_ops(
            &sort_ops,
            &sort_tables,
            &mut sort_ssa,
            &mut sort_tmp,
            2,
            &mut sort_out,
        );
        assert!(sort_out.contains("stablehlo.compare LT, %sc_lhs, %sc_rhs"));
        assert!(sort_out.contains("stablehlo.compare GT, %sc_lhs, %sc_rhs"));

        // Cover 5/6/7-property `func.func` visibility & `sym_name` layouts + 3-prop `[0, DotDims, 0]` `dot_general`.
        let fn_vis_tables = V6Tables {
            attrs: vec![
                RawV6Attr::Int(0),
                RawV6Attr::Str(String::from("shadowed_non_vis_at_idx_1")),
                RawV6Attr::Str(String::from("tril")),
                RawV6Attr::Str(String::from("private")),
                RawV6Attr::TypeRef(1),
                RawV6Attr::Str(String::from("public")),
                RawV6Attr::Str(String::from("nested")),
                RawV6Attr::DotDims(vec![0, 1], vec![0, 1], vec![3], vec![3]),
            ],
            types: vec![RawV6Type::Float("f32"), RawV6Type::Func(vec![0], vec![0])],
            props: vec![
                vec![0, 4, 0, 0, 2, 1, 3],
                vec![0, 4, 0, 0, 2, (3 << 1) | 1, 0],
                vec![0, 4, 2, 1, (3 << 1) | 1],
                vec![0, 4, 0, 2, 3],
                vec![0, 4, 0, 2, 5],
                vec![0, 4, 0, 2, 6],
                vec![0, 4, 0, 2, (6 << 1) | 1],
                vec![0, 4, 2, 1, 4],
                vec![0, 7, 0],
            ],
        };
        let mk_fn = |p_idx: usize| V6OpNode {
            name: String::from("func.func"),
            dict_attr_idx: None,
            prop_idx: Some(p_idx),
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: vec![0, 0],
                ops: vec![
                    V6OpNode {
                        name: String::from("stablehlo.dot_general"),
                        dict_attr_idx: None,
                        prop_idx: Some(8),
                        result_types: vec![0],
                        operands: vec![0, 1],
                        regions: Vec::new(),
                    },
                    mk_ret(),
                ],
            }],
        };
        let vis_mod = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: (0..8).map(mk_fn).collect(),
            }],
        };
        let vis_txt = render_v6_module_text(&fn_vis_tables, &vis_mod);
        assert!(vis_txt.contains("func.func private @tril("));
        assert!(vis_txt.contains("lhs_batching_dimensions = [0, 1]"));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase3_zero_copy_aligned_tensor_slabs_and_resource_borrowing() -> LibTpuResult<()> {
        use crate::compiler::ast::{AlignedTensorSlab, MlirAttribute};
        use crate::compiler::opcode::InstructionAttrs;
        use crate::compiler::{
            CompiledProgram, parse_unified_ast_module_with_slabs, stablehlo_to_hlo_module_proto,
        };

        // 1. `AlignedTensorSlab` methods, lazy `Blake3` caching, equality, Debug, Deref, and `InstructionAttrs` helpers
        let empty_slab = AlignedTensorSlab::default();
        assert!(empty_slab.is_empty());
        assert_eq!(empty_slab.len(), 0);
        assert_eq!(empty_slab.as_slice(), &[] as &[u8]);

        let raw_4k = vec![0x3F_u8; 4096];
        let slab_a = AlignedTensorSlab::from_vec(raw_4k.clone());
        let slab_b = AlignedTensorSlab::from_slice(&raw_4k);
        let slab_clone = slab_a.clone();
        assert!(!slab_a.is_empty());
        assert_eq!(slab_a.len(), 4096);
        assert!(slab_a.arc_ptr_eq(&slab_clone));
        assert!(!slab_a.arc_ptr_eq(&slab_b));
        assert_eq!(&*slab_a, raw_4k.as_slice());
        assert_eq!(slab_a, slab_clone);
        assert_eq!(slab_a, slab_b);
        let h1 = slab_a.content_hash_blake3();
        let h2 = slab_a.content_hash_blake3();
        assert_eq!(h1, h2);
        assert_eq!(slab_a, slab_b);
        assert!(format!("{slab_a:?}").contains("AlignedTensorSlab"));

        let mut iattrs = InstructionAttrs::default();
        assert!(!iattrs.has_constant_payload());
        assert_eq!(iattrs.constant_payload(), &[] as &[u8]);
        iattrs.constant_slab = Some(slab_a.clone());
        assert!(iattrs.has_constant_payload());
        assert_eq!(iattrs.constant_payload().len(), 4096);

        // 2. `decode_v6_attr` `>= 4 KiB` `DenseSlab` (`builtin` tag=18, `vhlo` tag=15), `DenseResourceRef` (`builtin` tag=16), and truncated error
        let strs = vec![String::from("w_slab")];
        let mut dense_4k_pl = uv(18);
        dense_4k_pl.extend(uv(0));
        dense_4k_pl.extend(uv(4096));
        dense_4k_pl.extend_from_slice(&raw_4k);
        assert!(matches!(
            decode_v6_attr("builtin", &dense_4k_pl, &strs),
            Ok(RawV6Attr::DenseSlab(0, ref s)) if s.len() == 4096
        ));

        let mut vhlo_4k_pl = uv(15);
        vhlo_4k_pl.extend(uv(0));
        vhlo_4k_pl.extend(uv(4096));
        vhlo_4k_pl.extend_from_slice(&raw_4k);
        assert!(matches!(
            decode_v6_attr("vhlo", &vhlo_4k_pl, &strs),
            Ok(RawV6Attr::DenseSlab(0, ref s)) if s.len() == 4096
        ));

        let mut trunc_4k_pl = uv(18);
        trunc_4k_pl.extend(uv(0));
        trunc_4k_pl.extend(uv(4096));
        trunc_4k_pl.extend_from_slice(&[0_u8; 64]);
        assert!(matches!(
            decode_v6_attr("builtin", &trunc_4k_pl, &strs),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        let mut res_ref_pl = uv(16);
        res_ref_pl.extend(uv(0));
        res_ref_pl.extend(uv(0));
        assert!(matches!(
            decode_v6_attr("builtin", &res_ref_pl, &strs),
            Ok(RawV6Attr::DenseResourceRef(0, 0))
        ));

        // 3. `decode_v6_resource_section_blobs` happy path (with alignment byte + kind 1 + kind 2) and truncated error
        let mut s5_ok = vec![MLIR_ALIGNMENT_BYTE];
        s5_ok.extend(uv(0)); // key index 0
        s5_ok.push(0); // kind = blob
        s5_ok.extend(uv(4096)); // blob_len
        s5_ok.extend(uv(4)); // align = 4
        while (s5_ok.len() & 3) != 0 {
            s5_ok.push(MLIR_ALIGNMENT_BYTE);
        }
        s5_ok.extend_from_slice(&raw_4k);
        s5_ok.extend(uv(0));
        s5_ok.push(1); // kind = bool
        s5_ok.push(1);
        s5_ok.extend(uv(0));
        s5_ok.push(2); // kind = string varint
        s5_ok.extend(uv(0));
        let blobs = decode_v6_resource_section_blobs(&s5_ok, &strs)?;
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs.first().map(AlignedTensorSlab::len), Some(4096));

        let mut s5_trunc = Vec::new();
        s5_trunc.extend(uv(0));
        s5_trunc.push(0);
        s5_trunc.extend(uv(4096));
        s5_trunc.extend(uv(1));
        s5_trunc.extend_from_slice(&[0_u8; 32]);
        assert!(matches!(
            decode_v6_resource_section_blobs(&s5_trunc, &strs),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        // Truncated Section-5 container header inside `decode_llvm_mlir_v6_with_slabs`
        let mut trunc_container = Vec::from(MLIR_BYTECODE_MAGIC.as_slice());
        trunc_container.extend(uv(6));
        trunc_container.extend_from_slice(b"MLIR20.0.0\0");
        trunc_container.push(5); // Section 5 (kResource)
        trunc_container.extend(uv(512)); // declares 512 bytes, only 4 follow
        trunc_container.extend_from_slice(&[1, 2, 3, 4]);
        assert!(matches!(
            decode_llvm_mlir_v6_with_slabs(&trunc_container),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));
        assert!(decode_llvm_mlir_v6_with_slabs(b"not mlir bytecode")?.is_none());

        // `render_v6_module_text` emits `dense_resource<__libtpu_slab_2>` for `RawV6Attr::DenseSlab`
        let slab_tables = V6Tables {
            attrs: vec![
                RawV6Attr::Str(String::from("main")),
                RawV6Attr::TypeRef(2),
                RawV6Attr::DenseSlab(1, slab_a.clone()),
            ],
            types: vec![
                RawV6Type::Float("f32"),
                RawV6Type::Tensor(vec![1024], 0),
                RawV6Type::Func(Vec::new(), vec![1]),
            ],
            props: vec![vec![0, 1, 0, 0], vec![2]],
        };
        let const_mod = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![V6OpNode {
                    name: String::from("func.func"),
                    dict_attr_idx: None,
                    prop_idx: Some(0),
                    result_types: Vec::new(),
                    operands: Vec::new(),
                    regions: vec![V6Region {
                        is_isolated: true,
                        arg_types: Vec::new(),
                        ops: vec![
                            V6OpNode {
                                name: String::from("stablehlo.constant"),
                                dict_attr_idx: None,
                                prop_idx: Some(1),
                                result_types: vec![1],
                                operands: Vec::new(),
                                regions: Vec::new(),
                            },
                            V6OpNode {
                                name: String::from("func.return"),
                                dict_attr_idx: None,
                                prop_idx: None,
                                result_types: Vec::new(),
                                operands: vec![0],
                                regions: Vec::new(),
                            },
                        ],
                    }],
                }],
            }],
        };
        let txt_ds = render_v6_module_text(&slab_tables, &const_mod);
        assert!(txt_ds.contains("dense_resource<__libtpu_slab_2>"));
        let mut borrowed_map = BTreeMap::new();
        borrowed_map.insert(String::from("__libtpu_slab_2"), slab_a.clone());

        // 4. `parser.rs` & `hlo_bridge.rs` across `borrowed_slabs`, inline `>= 4 KiB` hex, `dialect_resources` truncation, and multi-dtype `LiteralProto`
        let parsed_ok = parse_unified_ast_module_with_slabs(&txt_ds, &borrowed_map)?;
        let hlo_ok = stablehlo_to_hlo_module_proto(&parsed_ok)?;
        assert_ne!(hlo_ok.computations.len(), 0);

        // Missing borrowed slab error, undersized borrowed slab error, & truncated `dialect_resources` error
        assert!(matches!(
            parse_unified_ast_module_with_slabs(&txt_ds, &BTreeMap::new()),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));
        let mut tiny_borrowed = BTreeMap::new();
        tiny_borrowed.insert(
            String::from("__libtpu_slab_2"),
            AlignedTensorSlab::from_slice(&[0_u8; 16]),
        );
        assert!(matches!(
            parse_unified_ast_module_with_slabs(&txt_ds, &tiny_borrowed),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));
        let trunc_res_mlir = r#"
module {
  func.func @main() -> tensor<4xf32> {
    %0 = stablehlo.constant dense_resource<w0> : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
{-#
  dialect_resources: {
    builtin: {
      w0: "0x400000000000803F"
    }
  }
#-}
"#;
        assert!(matches!(
            parse_unified_ast_module_with_slabs(trunc_res_mlir, &BTreeMap::new()),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        // Multi-dtype `BorrowedDenseSlab` lowering (`bf16`, `f16`, `f64`, `i32`, `ui32`, `ui8`) + inline `>= 4 KiB` hex
        let hex_8k = "00".repeat(4096);
        let multi_dtype_mlir = format!(
            r#"
module {{
  func.func @main() -> tensor<2048xbf16> {{
    %0 = stablehlo.constant dense<"0x{hex_8k}"> : tensor<2048xbf16>
    %1 = stablehlo.constant dense_resource<s_f16> : tensor<2048xf16>
    %2 = stablehlo.constant dense_resource<s_f64> : tensor<512xf64>
    %3 = stablehlo.constant dense_resource<s_i32> : tensor<1024xi32>
    %4 = stablehlo.constant dense_resource<s_u32> : tensor<1024xui32>
    %5 = stablehlo.constant dense_resource<s_u8> : tensor<4096xui8>
    return %0 : tensor<2048xbf16>
  }}
}}
"#
        );
        let mut dtype_slabs = BTreeMap::new();
        dtype_slabs.insert(String::from("s_f16"), slab_a.clone());
        dtype_slabs.insert(String::from("s_f64"), slab_a.clone());
        dtype_slabs.insert(String::from("s_i32"), slab_a.clone());
        dtype_slabs.insert(String::from("s_u32"), slab_a.clone());
        dtype_slabs.insert(String::from("s_u8"), slab_a);
        let multi_ast = parse_unified_ast_module_with_slabs(&multi_dtype_mlir, &dtype_slabs)?;
        assert!(matches!(
            multi_ast
                .functions
                .first()
                .and_then(|f| f.body.blocks.first())
                .and_then(|b| b.operations.first())
                .and_then(|op| op.attributes.values().next()),
            Some(MlirAttribute::BorrowedDenseSlab { .. })
        ));
        let multi_hlo = stablehlo_to_hlo_module_proto(&multi_ast)?;
        assert_eq!(
            multi_hlo.computations.first().map(|c| c.instructions.len()),
            Some(6)
        );

        // 5. End-to-end `CompiledProgram::compile` on a `>= 64 KiB` weight constant exercising `OPAQUE_WEIGHT_FOLD_SKIP_BYTES`,
        // `source_slab`, `Blake3` `compute_fingerprint`, and zero-copy `seal_resident_hash64`
        let hex_64k = "0000803f".repeat(16_384); // 16,384 f32s = 65,536 bytes
        let large_mlir = format!(
            r#"
module {{
  func.func @main(%x: tensor<16384xf32>) -> tensor<16384xf32> {{
    %w = stablehlo.constant dense<"0x{hex_64k}"> : tensor<16384xf32>
    %nw = stablehlo.negate %w : tensor<16384xf32>
    %y = stablehlo.add %x, %nw : tensor<16384xf32>
    return %y : tensor<16384xf32>
  }}
}}
"#
        );
        let mut prog = CompiledProgram::compile("mlir", large_mlir.as_bytes(), &[])?;
        prog.seal_resident_hash64();
        assert!(prog.source_slab.is_some());
        assert_eq!(prog.source_payload().len(), large_mlir.len());
        assert_ne!(prog.sealed_resident_hash64, 0);
        Ok(())
    }

    /// Verifies truncated `VHLO` `TensorV1Attr` (`>= 4 KiB`), `DenseSlab` scalar/small formatting,
    /// Mosaic `arith.constant` `DenseSlab`, and Section-5 `asm_resource_blob` edge cases.
    #[test]
    fn test_v6_dense_slab_formatting_and_section5_resource_edges() -> LibTpuResult<()> {
        let strs = vec![String::from("w0")];
        let mut trunc_vhlo = uv(15);
        trunc_vhlo.extend(uv(0));
        trunc_vhlo.extend(uv(4096));
        trunc_vhlo.extend_from_slice(&[0_u8; 32]);
        assert!(matches!(
            decode_v6_attr("vhlo", &trunc_vhlo, &strs),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        let small_slab = AlignedTensorSlab::from_slice(&[0_u8, 0, 0x80, 0x3F, 0, 0, 0, 0x40]);
        let tables = V6Tables {
            attrs: vec![
                RawV6Attr::DenseSlab(0, small_slab.clone()),
                RawV6Attr::DenseSlab(1, small_slab),
            ],
            types: vec![RawV6Type::Float("f32"), RawV6Type::Tensor(vec![2], 0)],
            props: vec![vec![1]],
        };
        assert!(
            tables
                .fmt_dense_elements(0)
                .is_some_and(|(lit, _)| lit.starts_with("dense<"))
        );
        assert!(
            tables
                .fmt_dense_elements(1)
                .is_some_and(|(lit, _)| lit.starts_with("dense<"))
        );
        let mop = V6OpNode {
            name: String::from("arith.constant"),
            dict_attr_idx: None,
            prop_idx: Some(0),
            result_types: vec![1],
            operands: Vec::new(),
            regions: Vec::new(),
        };
        let (m_lit, m_ty) = format_mosaic_arith_constant(&mop, &tables);
        assert_ne!(m_lit, "");
        assert_eq!(m_ty, "tensor<2xf32>");

        assert_eq!(
            decode_v6_resource_section_blobs(&[MLIR_ALIGNMENT_BYTE], &strs)?.len(),
            0
        );
        assert_eq!(decode_v6_resource_section_blobs(&[0x00], &strs)?.len(), 0);
        assert_eq!(decode_v6_resource_section_blobs(&uv(99), &strs)?.len(), 0);
        assert_eq!(
            decode_v6_resource_section_blobs(&[uv(0), vec![0, 0x00]].concat(), &strs)?.len(),
            0
        );
        assert_eq!(
            decode_v6_resource_section_blobs(&[uv(0), vec![9]].concat(), &strs)?.len(),
            0
        );

        let s5_non_pow2 = [uv(0), vec![0], uv(4), uv(3), vec![1, 2, 3, 4]].concat();
        assert_eq!(
            decode_v6_resource_section_blobs(&s5_non_pow2, &strs)?.len(),
            1
        );
        let s5_unaligned_non_pad = [uv(0), vec![0], uv(4), uv(8), vec![1, 2, 3, 4]].concat();
        assert_eq!(
            decode_v6_resource_section_blobs(&s5_unaligned_non_pad, &strs)?.len(),
            1
        );
        Ok(())
    }

    /// Verifies Section-5 `DenseResourceElementsAttr` resolution (`< 4 KiB`, `>= 4 KiB`, scalar, and missing resource)
    /// via [`decode_llvm_mlir_v6_with_slabs`].
    #[test]
    fn test_v6_dense_resource_elements_attr_resolution_and_missing_blob_error() -> LibTpuResult<()>
    {
        let strings = ["builtin", "module", "r0"];
        let dialects: &[DialectTestSpec<'_>] = &[("builtin", None, &["module"])];
        let types = vec![
            (0, uv(99)),
            (0, [uv(13), slist(&[1024]), uv(0)].concat()),
            (0, [uv(13), slist(&[4]), uv(0)].concat()),
        ];
        let attrs = vec![
            (0, true, [uv(16), uv(1), uv(0)].concat()),
            (0, true, [uv(16), uv(2), uv(1)].concat()),
            (0, true, [uv(16), uv(0), uv(2)].concat()),
        ];
        let root_ir = [uv(0), vec![0x00], uv(0)].concat();
        let no_s5 = build_container(
            6,
            "MLIR20.0.0",
            &strings,
            dialects,
            &attrs,
            &types,
            &[],
            &root_ir,
            false,
        );
        assert!(matches!(
            decode_llvm_mlir_v6_with_slabs(&no_s5),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        let raw_4k = vec![0x3F_u8; 4096];
        let mut s5 = Vec::new();
        for payload in [raw_4k.as_slice(), &[0_u8; 16], raw_4k.as_slice()] {
            s5.extend(uv(2));
            s5.push(0);
            s5.extend(uv(payload.len() as u64));
            s5.extend(uv(1));
            s5.extend_from_slice(payload);
        }
        let mut with_s5 = no_s5.clone();
        with_s5.extend(build_section(5, &s5, None));
        let decoded = decode_llvm_mlir_v6_with_slabs(&with_s5)?;
        assert!(decoded.is_some());
        if let Some((_txt, slabs)) = decoded {
            assert_eq!(slabs.len(), 1);
            assert!(slabs.contains_key("__libtpu_slab_0"));
        }
        assert!(matches!(
            crate::compiler::CompiledProgram::compile("mlir", &no_s5, b""),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));
        let compiled_with_s5 = crate::compiler::CompiledProgram::compile("mlir", &with_s5, b"")?;
        assert_ne!(compiled_with_s5.fingerprint, "");
        Ok(())
    }

    /// Verifies graceful `Ok(None)` returns across truncated Sections `0..=4` in [`decode_llvm_mlir_v6_with_slabs`].
    #[test]
    fn test_v6_container_truncated_sections_graceful_none() -> LibTpuResult<()> {
        let hdr = || -> Vec<u8> {
            let mut b = MLIR_BYTECODE_MAGIC.to_vec();
            b.extend(uv(6));
            b.extend_from_slice(b"MLIR20.0.0\0");
            b
        };
        let valid_s0 = [
            uv(2),
            uv(7),
            uv(8),
            b"builtin\0".to_vec(),
            b"module\0".to_vec(),
        ]
        .concat();
        let valid_s1 = [uv(1), uv(0), uv(1), uv(0), uv(1), uv(1 << 1)].concat();
        let valid_s2 = uv(99);
        let valid_s3 = [
            uv(0),
            uv(1),
            uv(0),
            uv(1),
            uv(((valid_s2.len() as u64) << 1) | 1),
        ]
        .concat();

        let mut bad_align = hdr();
        bad_align.extend([0x80]);
        bad_align.extend(uv(0));
        assert!(decode_llvm_mlir_v6_with_slabs(&bad_align)?.is_none());

        for bad_s0 in [Vec::new(), uv(1), [uv(1), uv(10), b"hi".to_vec()].concat()] {
            let mut c = hdr();
            c.extend(build_section(0, &bad_s0, None));
            assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
        }

        let mut no_s1 = hdr();
        no_s1.extend(build_section(0, &valid_s0, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&no_s1)?.is_none());

        for bad_s1 in [
            Vec::new(),
            uv(1),
            [uv(1), uv(99 << 1)].concat(),
            [uv(1), uv(1)].concat(),
            [uv(1), uv(1), uv(10), vec![0]].concat(),
            uv(0),
            [uv(0), uv(1), vec![0x00]].concat(),
            [uv(1), uv(0), uv(1), uv(0)].concat(),
            [uv(1), uv(0), uv(1), uv(9), uv(1)].concat(),
            [uv(1), uv(0), uv(1), uv(0), uv(1)].concat(),
            [uv(1), uv(0), uv(1), uv(0), uv(1), uv(99 << 1)].concat(),
        ] {
            let mut c = no_s1.clone();
            c.extend(build_section(1, &bad_s1, None));
            assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
        }

        let mut s01 = no_s1;
        s01.extend(build_section(1, &valid_s1, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&s01)?.is_none());

        let mut s013_no_s2 = s01.clone();
        s013_no_s2.extend(build_section(3, &valid_s3, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&s013_no_s2)?.is_none());

        for (s2, s3) in [
            (Vec::new(), Vec::new()),
            (Vec::new(), uv(0)),
            (Vec::new(), [uv(1), uv(0), vec![0x00]].concat()),
            (Vec::new(), [uv(1), uv(0), uv(0)].concat()),
            (Vec::new(), [uv(1), uv(0), uv(0), uv(1)].concat()),
            (vec![0], [uv(1), uv(0), uv(0), uv(1), uv(10 << 1)].concat()),
            (vec![0], [uv(0), uv(1), uv(0), uv(1), uv(10 << 1)].concat()),
        ] {
            let mut c = s01.clone();
            c.extend(build_section(2, &s2, None));
            c.extend(build_section(3, &s3, None));
            assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
        }

        let mut s0123 = s01.clone();
        s0123.extend(build_section(2, &valid_s2, None));
        s0123.extend(build_section(3, &valid_s3, None));
        assert!(decode_llvm_mlir_v6_with_slabs(&s0123)?.is_none());

        for bad_s4 in [Vec::new(), uv(0)] {
            let mut c = s0123.clone();
            c.extend(build_section(4, &bad_s4, None));
            assert!(decode_llvm_mlir_v6_with_slabs(&c)?.is_none());
        }

        // Cover `decode_v6_attr_with_container(...)?` error propagation (`L3718`) on truncated `>= 4 KiB` Section-2 constant
        let trunc_s2 = [
            uv(18),
            uv(0),
            uv(ZERO_COPY_DENSE_SLAB_MIN_BYTES as u64),
            vec![0_u8; 4],
        ]
        .concat();
        let trunc_s3 = [
            uv(1),
            uv(0),
            uv(0),
            uv(1),
            uv(((trunc_s2.len() as u64) << 1) | 1),
        ]
        .concat();
        let mut trunc_c = s01;
        trunc_c.extend(build_section(2, &trunc_s2, None));
        trunc_c.extend(build_section(3, &trunc_s3, None));
        trunc_c.extend(build_section(4, &[uv(0), uv(1)].concat(), None));
        assert!(matches!(
            decode_llvm_mlir_v6_with_slabs(&trunc_c),
            Err(LibTpuError::MlirDenseResourceBorrowError(_))
        ));

        // Cover all 4 `should_emit_func_sharding` arms when `has_sdy_mesh == false`:
        // 2-arg function, 1-arg `"replicated"`, 1-arg `"last_tile_dim"`, and 1-arg tile-only.
        let sh_tables = V6Tables {
            attrs: vec![
                RawV6Attr::Str(String::from("mhlo.sharding")), // 0
                RawV6Attr::Str(String::from("{devices=[2,2]<=[4]}")), // 1
                RawV6Attr::Str(String::from("{replicated}")),  // 2
                RawV6Attr::Str(String::from("{devices=[2,2]<=[4] last_tile_dim_replicate}")), // 3
                RawV6Attr::Dict(vec![(0, 1)]),                 // 4
                RawV6Attr::Dict(vec![(0, 2)]),                 // 5
                RawV6Attr::Dict(vec![(0, 3)]),                 // 6
                RawV6Attr::Array(vec![4, 4]),                  // 7 (2-arg)
                RawV6Attr::Array(vec![5]),                     // 8 (replicated)
                RawV6Attr::Array(vec![6]),                     // 9 (last_tile_dim)
                RawV6Attr::Array(vec![4]),                     // 10 (1-arg tile-only)
                RawV6Attr::Str(String::from("fn_a")),          // 11
                RawV6Attr::TypeRef(1),                         // 12 (TypeRef -> 2-arg Func)
                RawV6Attr::TypeRef(2),                         // 13 (TypeRef -> 1-arg Func)
            ],
            types: vec![
                RawV6Type::Float("f32"),              // 0
                RawV6Type::Func(vec![0, 0], vec![0]), // 1 (2-arg)
                RawV6Type::Func(vec![0], vec![0]),    // 2 (1-arg)
            ],
            props: vec![
                vec![(7 << 1) | 1, 12, (7 << 1) | 1, 11],
                vec![(8 << 1) | 1, 13, (8 << 1) | 1, 11],
                vec![(9 << 1) | 1, 13, (9 << 1) | 1, 11],
                vec![(10 << 1) | 1, 13, (10 << 1) | 1, 11],
            ],
        };
        let mk_fn_node = |p_idx: usize| V6OpNode {
            name: String::from("func.func"),
            dict_attr_idx: None,
            prop_idx: Some(p_idx),
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: Vec::new(),
        };
        let sh_root = V6OpNode {
            name: String::from("builtin.module"),
            dict_attr_idx: None,
            prop_idx: None,
            result_types: Vec::new(),
            operands: Vec::new(),
            regions: vec![V6Region {
                is_isolated: true,
                arg_types: Vec::new(),
                ops: vec![mk_fn_node(0), mk_fn_node(1), mk_fn_node(2), mk_fn_node(3)],
            }],
        };
        let sh_rendered = render_v6_module_text(&sh_tables, &sh_root);
        assert!(sh_rendered.contains("{replicated}"));
        assert!(sh_rendered.contains("last_tile_dim_replicate"));

        // Verify `slice_to_zero_copy_slab` both within and outside a container slab
        let backing = vec![0x77_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES * 2];
        let root_slab = AlignedTensorSlab::from_vec(backing);
        let root_slice = root_slab.as_slice();
        let sub_in = root_slice
            .get(256..256 + ZERO_COPY_DENSE_SLAB_MIN_BYTES)
            .unwrap_or(&[]);
        let carved =
            slice_to_zero_copy_slab(sub_in, Some((root_slice.as_ptr() as usize, &root_slab)));
        assert_eq!(carved.len(), ZERO_COPY_DENSE_SLAB_MIN_BYTES);
        let standalone = [0x11_u8; 64];
        let fallback_carved = slice_to_zero_copy_slab(&standalone, Some((usize::MAX, &root_slab)));
        assert_eq!(fallback_carved.as_slice(), &standalone);
        let short_root = AlignedTensorSlab::from_slice(standalone.get(..16).unwrap_or(&[]));
        let out_of_bounds_sub = standalone.get(8..32).unwrap_or(&[]);
        let oob_carved = slice_to_zero_copy_slab(
            out_of_bounds_sub,
            Some((standalone.as_ptr() as usize, &short_root)),
        );
        assert_eq!(oob_carved.as_slice(), out_of_bounds_sub);
        Ok(())
    }
}
