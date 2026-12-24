//! Unit and property-based test suite for the `libtpu-rs` HLO / `StableHLO` compiler.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::proto::{
    CompileOptionsProtoExt as _, ExecutableBuildOptionsProto, HloComputationProto,
    HloInstructionProto, PjRtPartialProgramProto, ProtoSchemaMessage as _, ShapeProto,
    TpuSerializedExecutableProto,
};
use crate::types::ElementType;

/// 100% branch-closure tests for compiler frontends, passes, slabs, and panel prewarming.
///
mod branch_closure_slab_tests;
/// Unit tests for deserialization errors, lexer, recursive-descent MLIR, and textual HLO.
///
mod mlir_hlo_frontend_tests;
/// Unit tests for multi-computation control-flow lowering and SPMD collective synthesis.
///
mod multicomp_spmd_pipeline_tests;
/// Unit tests for `TpuOpCode` variants, compilation formats, and binary `HloModuleProto`.
///
mod opcode_hlo_proto_tests;
/// Property-based shape round-trips and exhaustive pass/codec/lexer/parser tests.
///
mod passes_codecs_proptest_tests;
/// Unit tests for `TokenCursor`, shape inference, and `BinaryAttrTypeEntry` codecs.
///
mod token_cursor_bytecode_tests;
/// Unit tests for nested `vhlo` functions, LICM, latency hiding, and Section 8 properties.
///
mod vhlo_licm_section8_tests;
