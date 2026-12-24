//! MLIR Bytecode (`ML\xefR`) container decoder, encoder, `PrefixVarInt` codecs, and dialect bitstreams.
#![allow(unused_imports)]

/// Upstream MLIR `builtin` dialect custom bytecode type (`0..=20`) and attribute (`0..=23`) codecs.
///
pub mod builtin;
/// `OpenXLA` Shardy (`sdy`) and JAX Mosaic (`tpu`) custom dialect bytecode codecs.
///
pub mod dialects;
/// Upstream LLVM MLIR v5/v6 (`MLIR19`+) bitstream disassembler into canonical `StableHLO` MLIR.
///
pub mod llvm_v6;
/// Spec-compliant `DialectBytecodeReader`, `DialectBytecodeWriter`, section IDs, and `0xCB` alignment padding.
///
pub mod stream;
/// Complete `OpenXLA` `vhlo` (`v0.9.0`–`v1.11.0+`) 41-type, 20-attribute, and 140-op bytecode codecs & upgrade/downgrade passes.
///
pub mod vhlo;

pub use builtin::{BuiltinAttrCode, BuiltinCustomAttr, BuiltinCustomType, BuiltinTypeCode};
pub use dialects::{SdyAttrCode, SdyCustomAttr, TpuMosaicBytecodeCode, TpuMosaicCustomEntry};
pub use llvm_v6::{
    decode_llvm_mlir_v6_to_text, decode_llvm_mlir_v6_with_container_slab,
    decode_llvm_mlir_v6_with_slabs,
};
pub use stream::{
    DialectBytecodeReader, DialectBytecodeWriter, MLIR_ALIGNMENT_BYTE, MLIR_MAX_BYTECODE_VERSION,
    MLIR_MIN_BYTECODE_VERSION, MlirSectionId, OpEncodingMask,
};
pub use vhlo::{
    VHLO_OP_SPECS, VhloAttrCode, VhloCustomAttr, VhloCustomType, VhloOpSpec, VhloTypeCode,
    VhloVersion, deserialize_portable_vhlo_artifact, downgrade_stablehlo_to_vhlo,
    lookup_vhlo_op_by_name, select_vhlo_op_for_stablehlo, serialize_portable_vhlo_artifact,
    upgrade_vhlo_to_stablehlo,
};

use crate::error::{LibTpuError, LibTpuResult};

/// Magic 4-byte header identifying an MLIR bytecode payload (`b"ML\xefR"`).
pub const MLIR_BYTECODE_MAGIC: &[u8; 4] = b"ML\xefR";

/// MLIR bytecode Section `0`: string table (`kString`).
pub const SECTION_STRING: u8 = 0;

/// MLIR bytecode Section `1`: dialect table (`kDialect`).
pub const SECTION_DIALECT: u8 = 1;

/// MLIR bytecode Section `2`: attribute and type payload table (`kAttrType`).
pub const SECTION_ATTR_TYPE: u8 = 2;

/// MLIR bytecode Section `3`: attribute and type byte offset table (`kAttrTypeOffset`).
pub const SECTION_ATTR_TYPE_OFFSET: u8 = 3;

/// MLIR bytecode Section `4`: IR operation and region stream (`kIR`).
pub const SECTION_IR: u8 = 4;

/// MLIR bytecode Section `5`: external resource blob payloads (`kResource`).
pub const SECTION_RESOURCE: u8 = 5;

/// MLIR bytecode Section `6`: external resource blob byte offsets (`kResourceOffset`).
pub const SECTION_RESOURCE_OFFSET: u8 = 6;

/// MLIR bytecode Section `7`: dialect version metadata (`kDialectVersions`).
pub const SECTION_DIALECT_VERSIONS: u8 = 7;

/// MLIR bytecode Section `8`: MLIR v5/v6 inline operation property table (`kProperties`).
pub const SECTION_PROPERTIES: u8 = 8;

/// Decodes an MLIR `PrefixVarInt` from the front of `cursor` and advances `cursor`.
///
/// MLIR bytecode encodes variable-length unsigned integers using the number of trailing zero
/// bits in the first byte (`0..=8`) to indicate how many additional bytes follow.
///
/// # Arguments
///
/// * `cursor` - Mutable byte slice cursor.
///
/// # Errors
///
/// Returns [`LibTpuError::StableHloParseError`] if `cursor` is empty or truncated before the varint completes.
pub fn decode_mlir_prefix_varint(cursor: &mut &[u8]) -> LibTpuResult<u64> {
    let (&first, rest) = cursor
        .split_first()
        .ok_or_else(|| LibTpuError::StableHloParseError {
            reason: String::from("Unexpected end of stream reading MLIR PrefixVarInt header byte"),
        })?;
    if first == 0 {
        let (tail, after) =
            rest.split_at_checked(8)
                .ok_or_else(|| LibTpuError::StableHloParseError {
                    reason: String::from("Truncated 9-byte MLIR PrefixVarInt payload"),
                })?;
        *cursor = after;
        return Ok(u64::from_le(bytemuck::pod_read_unaligned::<u64>(tail)));
    }
    let extra_bytes = first.trailing_zeros() as usize;
    let (tail, after) =
        rest.split_at_checked(extra_bytes)
            .ok_or_else(|| LibTpuError::StableHloParseError {
                reason: String::from("Truncated multi-byte MLIR PrefixVarInt payload"),
            })?;
    *cursor = after;
    let mut val = u64::from(first) >> (extra_bytes + 1);
    for (idx, &b) in tail.iter().enumerate() {
        let shift = (8 - (extra_bytes + 1)) + (idx * 8);
        val |= u64::from(b) << shift;
    }
    Ok(val)
}

/// Encodes a `u64` value as a single-byte or multi-byte MLIR `PrefixVarInt`.
///
/// # Arguments
///
/// * `value` - Unsigned 64-bit integer to encode.
#[must_use]
pub fn encode_mlir_prefix_varint(value: u64) -> Vec<u8> {
    if value < 0x80 {
        #[allow(clippy::cast_possible_truncation)]
        let b = ((value << 1) | 1) as u8;
        vec![b]
    } else if value < 0x4000 {
        #[allow(clippy::cast_possible_truncation)]
        let b0 = (((value & 0x3F) << 2) | 2) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let b1 = (value >> 6) as u8;
        vec![b0, b1]
    } else {
        let mut out = Vec::with_capacity(9);
        out.push(0);
        out.extend_from_slice(&value.to_le_bytes());
        out
    }
}

/// Parsed MLIR Bytecode section entry (`section_id`, `alignment`, `data`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirBytecodeSection {
    /// Section ID (`0` = `kString`, `1` = `kDialect`, `2` = `kAttrType`, `3` = `kAttrTypeOffset`, `4` = `kIR`, `5` = `kResource`).
    pub section_id: u8,
    /// Optional section byte alignment when the `0x80` alignment flag is set in the section header byte.
    pub alignment: Option<u64>,
    /// Unmasked section payload bytes.
    pub data: Vec<u8>,
}

/// Decoded dialect descriptor entry from Section `1` (`kDialect`) and Section `7` (`kDialectVersions`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlirDialectDescriptor {
    /// Canonical dialect name (e.g., `"vhlo"`, `"stablehlo"`, `"sdy"`, `"tpu"`, `"func"`).
    pub name: String,
    /// Optional binary version payload extracted from inline version bytes or Section `7` (`kDialectVersions`).
    pub version_bytes: Vec<u8>,
    /// Registered operation names `(dialect_name, op_mnemonic)` belonging to this dialect.
    pub registered_ops: Vec<String>,
}

/// Strongly-typed custom binary encoding for Section `2` (`kAttrType`) across `builtin`,
/// `vhlo` (`v0.9.0`–`v1.11.0+`), `stablehlo`, `sdy` (Shardy), and `tpu` (Mosaic) dialects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryAttrTypeEntry {
    /// `builtin::IntegerType` or `vhlo::IntegerV1Type` (`tag = 1`).
    IntegerType {
        /// Bit width (`1`, `2`, `4`, `8`, `16`, `32`, `64`).
        width: u32,
        /// Signedness (`0` = signless, `1` = signed `s*`, `2` = unsigned `u*`).
        signedness: u8,
    },
    /// `builtin` / `vhlo` scalar floating-point, index, token, or none type (`tag = 2`).
    ScalarType(crate::types::ElementType),
    /// `builtin::RankedTensorType`, `builtin::MemRefType`, or `vhlo::TensorV1Type` (`tag = 3`).
    RankedTensorType {
        /// Dimension extents (`-1` encodes dynamic `?`).
        dims: Vec<i64>,
        /// Scalar element type.
        element_type: crate::types::ElementType,
        /// Memory space (`0` = default/HBM, `1` = VMEM, `2` = SMEM, `3` = CMEM).
        memory_space: u8,
    },
    /// `builtin::FunctionType` or `vhlo::FunctionV1Type` (`tag = 4`).
    FunctionType {
        /// Indices into `kAttrType` for each input parameter type.
        input_type_indices: Vec<u32>,
        /// Indices into `kAttrType` for each result type.
        result_type_indices: Vec<u32>,
    },
    /// `builtin::IntegerAttr`, `vhlo::BooleanV1Attr`, or `vhlo::IntegerV1Attr` (`tag = 5`).
    IntegerAttr {
        /// Signed 64-bit integer value.
        value: i64,
        /// Scalar element type (`Pred`, `S32`, `S64`, etc.).
        element_type: crate::types::ElementType,
    },
    /// `builtin::FloatAttr` or `vhlo::FloatV1Attr` (`tag = 6`).
    FloatAttr {
        /// IEEE-754 `f64` bit pattern.
        bits: u64,
        /// Floating-point element type (`F32`, `Bf16`, `F64`, etc.).
        element_type: crate::types::ElementType,
    },
    /// `builtin::StringAttr` or `vhlo::StringV1Attr` (`tag = 7`).
    StringAttr {
        /// Index into Section `0` (`kString`).
        string_index: u32,
    },
    /// `builtin::DictionaryAttr` (`tag = 8`).
    DictionaryAttr {
        /// Sorted `(name_string_index, value_attr_index)` pairs.
        entries: Vec<(u32, u32)>,
    },
    /// `builtin::DenseIntOrFPElementsAttr` or `vhlo::TensorV1Attr` (`tag = 9`).
    DenseElementsAttr {
        /// Tensor shape dimensions.
        dims: Vec<i64>,
        /// Tensor element type.
        element_type: crate::types::ElementType,
        /// Whether `raw_bytes` is a single-element splat.
        is_splat: bool,
        /// Little-endian raw element bytes.
        raw_bytes: Vec<u8>,
    },
    /// `builtin::DenseResourceElementsAttr` referencing Section `5` (`kResource`) (`tag = 10`).
    DenseResourceAttr {
        /// Tensor shape dimensions.
        dims: Vec<i64>,
        /// Tensor element type.
        element_type: crate::types::ElementType,
        /// 0-based index into Section `5` (`kResource`).
        resource_index: u32,
    },
    /// `vhlo::DotDimensionNumbersV1Attr` / `stablehlo.dot` (`tag = 11`).
    DotDimensionNumbersAttr {
        /// Left-hand side batching dimensions.
        lhs_batching: Vec<usize>,
        /// Right-hand side batching dimensions.
        rhs_batching: Vec<usize>,
        /// Left-hand side contracting dimensions.
        lhs_contracting: Vec<usize>,
        /// Right-hand side contracting dimensions.
        rhs_contracting: Vec<usize>,
    },
    /// `sdy::MeshAttr` (`#sdy.mesh<...>`, `tag = 12`).
    SdyMeshAttr {
        /// `(axis_name_string_index, axis_size)` pairs.
        axes: Vec<(u32, u32)>,
    },
    /// `sdy::TensorShardingAttr` (`#sdy.sharding<...>`, `tag = 13`).
    SdyShardingAttr {
        /// Mesh symbol name index in Section `0` (`kString`).
        mesh_name_index: u32,
        /// Per-dimension list of axis name string indices.
        dim_axis_indices: Vec<Vec<u32>>,
    },
    /// `tpu::TiledLayoutAttr` (`#tpu.tiled<...>`, `tag = 14`).
    TpuTiledLayoutAttr {
        /// Physical tile dimensions (e.g., `[8, 128]`).
        tile_dims: Vec<i64>,
        /// Target memory space (`0` = HBM, `1` = VMEM, `2` = SMEM, `3` = CMEM).
        memory_space: u8,
    },
    /// `builtin::UnknownLoc` (`loc(unknown)`, `tag = 15`).
    UnknownLocAttr,
    /// `builtin::FileLineColLoc` (`loc("file":line:col)`, `tag = 16`).
    FileLineColLocAttr {
        /// File path index in Section `0` (`kString`).
        file_string_index: u32,
        /// 1-based source line number.
        line: u32,
        /// 1-based source column number.
        column: u32,
    },
    /// `builtin::CallSiteLoc` (`loc(callsite(callee at caller))`, `tag = 17`).
    CallSiteLocAttr {
        /// Callee location attribute index in Section `2` (`kAttrType`).
        callee_loc_index: u32,
        /// Caller location attribute index in Section `2` (`kAttrType`).
        caller_loc_index: u32,
    },
    /// `builtin::FusedLoc` (`loc(fused[...])`, `tag = 18`).
    FusedLocAttr {
        /// Fused location attribute indices in Section `2` (`kAttrType`).
        loc_indices: Vec<u32>,
    },
    /// `builtin::NameLoc` (`loc("name"(child))`, `tag = 19`).
    NameLocAttr {
        /// Name string index in Section `0` (`kString`).
        name_string_index: u32,
        /// Child location attribute index in Section `2` (`kAttrType`).
        child_loc_index: u32,
    },
    /// `vhlo::ComparisonDirectionV1Attr` (`#vhlo.comparison_direction_v1<...>`, `tag = 20`).
    VhloComparisonDirectionV1(super::ast::ComparisonDirection),
    /// `vhlo::ComparisonTypeV1Attr` (`#vhlo.comparison_type_v1<...>`, `tag = 21`).
    VhloComparisonTypeV1(super::ast::ComparisonType),
    /// `vhlo::PrecisionV1Attr` array (`[#vhlo.precision_v1<...>]`, `tag = 22`).
    VhloPrecisionConfigV1(Vec<super::ast::PrecisionLevel>),
    /// `vhlo::TransposeV1Attr` (`#vhlo.transpose_v1<...>`, `tag = 23`).
    VhloTransposeV1(super::ast::TransposeMode),
    /// `vhlo::ConvDimensionNumbersV1Attr` (`#vhlo.conv_v1<...>`, `tag = 24`).
    VhloConvDimensionNumbersV1(super::ast::ConvDimensionNumbersAttr),
    /// `vhlo::GatherDimensionNumbersV1Attr` (`#vhlo.gather_v1<...>`, `tag = 25`).
    VhloGatherDimensionNumbersV1(super::ast::GatherDimensionNumbersAttr),
    /// `vhlo::ScatterDimensionNumbersV1Attr` (`#vhlo.scatter_v1<...>`, `tag = 26`).
    VhloScatterDimensionNumbersV1(super::ast::ScatterDimensionNumbersAttr),
    /// `vhlo::ChannelHandleV1Attr` (`#vhlo.channel_handle_v1<...>`, `tag = 27`).
    VhloChannelHandleV1 {
        /// Cross-device communication channel ID.
        handle: i64,
        /// Communication channel kind (`1` = `DeviceToDevice`, `2` = `DeviceToHost`, `3` = `HostToDevice`).
        channel_type: i64,
    },
    /// `vhlo::FftTypeV1Attr` (`#vhlo.fft_type_v1<...>`, `tag = 28`).
    VhloFftTypeV1(super::ast::FftKind),
    /// `vhlo::CustomCallApiVersionV1Attr` (`#vhlo.custom_call_api_version_v1<...>`, `tag = 29`).
    VhloCustomCallApiVersionV1(i32),
    /// `vhlo::OutputOperandAliasV1Attr` (`#vhlo.output_operand_alias_v1<...>`, `tag = 30`).
    VhloOutputOperandAliasV1 {
        /// Output tuple index path.
        output_tuple_indices: Vec<i64>,
        /// Aliased input operand index.
        operand_index: i64,
        /// Input operand tuple index path.
        operand_tuple_indices: Vec<i64>,
    },
}

/// Binary encoding, decoding, and canonical MLIR formatting for `BinaryAttrTypeEntry`.
///
mod attr_type_codec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::attr_type_codec::*;
/// `MlirBytecodeOpNode`, `MlirBytecodeEncoder`, and `MlirBytecodeHeader` section container.
///
mod section_container;
pub use self::section_container::*;
/// `AstModule` <-> `MlirBytecodeHeader` binary IR Section 4 encoder and decoder.
///
mod ast_codec;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::ast_codec::*;
/// `Builtin`, `Vhlo`, `Sdy`, and `Mosaic` dialect decoders and IR section reader/writer.
///
mod dialect_ir_io;
pub use self::dialect_ir_io::*;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for void-result AST bytecode encoding and `>= 4 KiB` `DenseElementsAttr` slab decoding.
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::ast::{MlirAttribute, ZERO_COPY_DENSE_SLAB_MIN_BYTES};
    use crate::compiler::parser::parse_mlir_ast_module;
    use crate::types::ElementType;

    /// Verifies [`MlirBytecodeHeader::encode_from_ast_module`] handles zero-result operations and [`BuiltinDialectAttrTypeDecoder::decode_attribute`] yields
    ///
    /// [`MlirAttribute::BorrowedDenseSlab`] for non-splat `>= 4 KiB` `DenseElementsAttr` payloads.
    #[test]
    fn test_void_result_encoding_and_large_dense_elements_slab_decode() -> LibTpuResult<()> {
        let mlir = r#"
module @void_op_bc {
  func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    "stablehlo.custom_call"(%x) {call_target_name = "side_effect"} : (tensor<4xf32>) -> ()
    return %x : tensor<4xf32>
  }
}
"#;
        let ast = parse_mlir_ast_module(mlir)?;
        let encoded = MlirBytecodeHeader::encode_from_ast_module(&ast);
        assert!(encoded.starts_with(b"ML\xefR"));

        let entry = BinaryAttrTypeEntry::DenseElementsAttr {
            dims: vec![1024],
            element_type: ElementType::F32,
            is_splat: false,
            raw_bytes: vec![0x3F_u8; ZERO_COPY_DENSE_SLAB_MIN_BYTES],
        };
        let decoded = BuiltinDialectAttrTypeDecoder::decode_attribute(&entry, &[], &[]);
        assert!(matches!(
            decoded,
            Some(MlirAttribute::BorrowedDenseSlab { .. })
        ));
        Ok(())
    }
}
