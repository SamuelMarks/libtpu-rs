//! Exhaustive unit and branch-coverage tests for Phase 6 (`llo`, `isa`, `sparsecore`, `vliw`, and `serialization`).
#![allow(unused_imports)]
#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports, unused_imports)]
use super::isa::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use super::llo::*;
use super::opcode::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
use super::parser::parse_mlir_ast_module;
#[allow(clippy::wildcard_imports, unused_imports)]
use super::sparsecore::*;
use super::vliw::{
    assemble_llo_bundle, disassemble_llo_bundle, extract_slot_bitfield, parse_llo_assembly,
};
use super::{COMPILATION_PHASE_NAMES, CompiledProgram};
use crate::proto::{
    ClippingLimitsProto, HloComputationProto, HloInstructionProto, HloModuleProto,
    LearningRateProto, LloInstructionProto, LloModuleProto, LloOpcodeProto, LloRegionProto,
    LloRegisterTypeProto, OptimizationParametersProto, PjRtExecutableAbiVersionProto,
    PjRtPartialProgramProto, ProtoSchemaMessage as _, ShapeProto, llo_instruction_proto,
};
use crate::types::{
    DeviceAddress, ElementType, MatmulAccIndex, MemoryLayout, PregIndex, Shape, SregIndex,
    SyncFlagId, TpuGeneration,
};

/// Unit tests for 6-generation ISA codecs, `SparseCore` V2/V3, and `LTPUEXEC`/Riegeli.
///
mod isa_sparsecore_riegeli_tests;
/// Unit tests for LLO IR units, instruction selector, modulo pipeliner, regalloc, and packer.
///
mod llo_isel_pipeliner_tests;
