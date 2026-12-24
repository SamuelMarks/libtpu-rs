//! Exhaustive Phase 4 (`4.1`–`4.3`) unit and integration test suite.
//!
//! Covers upstream MLIR v1–v6 `DialectBytecodeReader`/`DialectBytecodeWriter`, `builtin` (`0..=23`),
//! `vhlo` (`v0.9.0`–`v1.11.0+`, 41 types, 20 attrs, 140 versioned ops, portable artifacts),
//! `sdy` and `tpu` Mosaic dialect codecs, `chlo` multi-op canonical decomposition, textual
//! `dialect_resources` & `#loc` resolution, static/dynamic/bounded shape verification, and
//! lossless `StableHLO` <-> `xla::HloModuleProto` conversion.
#![allow(clippy::too_many_lines)]
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::mlir_bytecode::stream::{
    decode_prefix_varint, decode_signed_varint, encode_prefix_varint, encode_signed_varint,
};
use crate::compiler::opcode::TpuOpCode;
use crate::compiler::{
    AffineMapExpr, AstFunctionType, AstModule, AstOpKind, AstOpResult, AstOperand, AstOperation,
    BuiltinAttrCode, BuiltinCustomAttr, BuiltinCustomType, BuiltinTypeCode, ComparisonDirection,
    ComparisonType, DialectBytecodeReader, DialectBytecodeWriter, DialectKind, DimensionSize,
    DotDimensionNumbersAttr, FftKind, MLIR_ALIGNMENT_BYTE, MLIR_BYTECODE_MAGIC, MlirAttribute,
    MlirBytecodeHeader, MlirSectionId, MlirType, OpEncodingMask, PrecisionLevel, RankedTensorType,
    RngAlgorithmKind, SdyAttrCode, SdyCustomAttr, SdyDimensionSharding, SdyTensorShardingAttr,
    TokenSpan, TpuMemorySpace, TpuMosaicBytecodeCode, TpuMosaicCustomEntry, TpuSemaphoreKind,
    TransposeMode, VHLO_OP_SPECS, VhloAttrCode, VhloCustomAttr, VhloCustomType, VhloTypeCode,
    VhloVersion, are_dimensions_compatible, are_tensor_shapes_compatible, decompose_chlo_module,
    deserialize_portable_vhlo_artifact, downgrade_stablehlo_to_vhlo, hlo_ast_to_proto,
    hlo_module_proto_to_stablehlo, lookup_vhlo_op_by_name, lower_ast_module_to_parsed_hlo,
    mlir_type_to_xla_shape_proto, parse_mlir_ast_module, parse_unified_ast_module,
    select_vhlo_op_for_stablehlo, serialize_portable_vhlo_artifact, stablehlo_to_hlo_module_proto,
    upgrade_vhlo_to_stablehlo, verify_ast_module_semantics,
    verify_operation_static_and_dynamic_types, xla_shape_proto_to_mlir_type,
};
use crate::proto::{HloModuleProto, ProtoSchemaMessage};
use crate::types::{ElementType, MemoryLayout};
use std::collections::BTreeMap;

/// Phase 4.3 tests for `dialect_resources`, `#loc`, shape verifier, and `HloModuleProto` bridge.
///
mod bridge_verifier_tests;
/// Phase 4 branch coverage tests for dialects, builtin, bytecode alignment, and bridge ops.
///
mod edge_branch_part1_tests;
/// Phase 4 final branch-completion sweep across `vhlo`, `parser`, `chlo`, and `hlo_bridge`.
///
mod edge_branch_part2_tests;
/// Phase 4.1 tests for MLIR bytecode varints, `APInt`/`APFloat`, and `builtin` codecs.
///
mod stream_builtin_tests;
/// Phase 4.2 tests for `vhlo` 140-op portable artifacts, `sdy`, `tpu` Mosaic, and `chlo`.
///
mod vhlo_sdy_mosaic_tests;
