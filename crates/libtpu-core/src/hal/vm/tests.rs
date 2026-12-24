//! Unit tests for virtual machine register execution, scratch pooling, and `SparseCore` planning.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::{
    CompiledMemoryStats, CostAnalysis, FusedElementwiseDag, FusedExternalInputStride,
    FusedMicroInstruction, FusedOperandSource, InstructionAttrs, MosaicTargetMetadata,
    PrngKeyInputMode, ProgramFormat, RngDistributionFusionAttr, TpuOpCode,
};
use crate::proto::{BufferAssignmentProto, HloModuleProto};
use crate::types::{FusionKind, FusionRegionId, MemoryLayout, PrecisionMode, Shape, TpuGeneration};

/// Builds an infallible test [`Shape`] for `et` and `dims`.
///
/// # Arguments
///
/// * `et` - Tensor [`ElementType`].
/// * `dims` - Tensor dimension extents.
pub(super) fn make_shape(et: ElementType, dims: &[i64]) -> Shape {
    Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: MemoryLayout::default_tpu_tiled_for_type(dims.len(), et),
    }
}

/// Builds a baseline [`TpuInstructionBundle`] with default attributes.
///
/// # Arguments
///
/// * `opcode` - Bundle [`TpuOpCode`].
/// * `operands` - Source register slot indices.
/// * `out` - Destination register slot index.
pub(super) fn make_bundle(
    opcode: TpuOpCode,
    operands: &[usize],
    out: usize,
) -> TpuInstructionBundle {
    TpuInstructionBundle {
        pc_offset: 64,
        opcode,
        operand_slots: operands.to_vec(),
        output_slot: out,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    }
}

/// Builds a minimal [`CompiledProgram`] wrapping `bundles`, `output_slots`, and `output_shapes`.
///
/// # Arguments
///
/// * `bundles` - Ordered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Output register slot indices.
/// * `output_shapes` - Output tensor [`Shape`]s.
pub(super) fn make_program(
    bundles: Vec<TpuInstructionBundle>,
    output_slots: Vec<usize>,
    output_shapes: Vec<Shape>,
) -> CompiledProgram {
    let opcode = bundles.first().map_or(TpuOpCode::Identity, |b| b.opcode);
    CompiledProgram {
        name: String::from("vm_unit_test"),
        program_format: ProgramFormat::Mlir,
        format: String::from("mlir"),
        source_bytes: Vec::new(),
        mosaic_metadata: MosaicTargetMetadata::default(),
        num_replicas: 1,
        num_partitions: 1,
        opcode,
        instruction_bundles: bundles,
        output_slots,
        parameter_shapes: Vec::new(),
        output_shapes,
        parameter_shardings: Vec::new(),
        output_shardings: Vec::new(),
        explicit_parameter_shardings: Vec::new(),
        explicit_output_shardings: Vec::new(),
        global_parameter_shapes: Vec::new(),
        global_output_shapes: Vec::new(),
        parameter_memory_kinds: Vec::new(),
        output_memory_kinds: Vec::new(),
        fingerprint: String::from("00000000000000000000000000000000"),
        compile_options_bytes: Vec::new(),
        cost_analysis: CostAnalysis {
            flops: 1.0,
            transcendentals: 0.0,
            bytes_accessed: 16.0,
            optimal_seconds: 1.0e-6,
        },
        memory_stats: CompiledMemoryStats {
            generated_code_size_in_bytes: 64,
            argument_size_in_bytes: 16,
            output_size_in_bytes: 16,
            alias_size_in_bytes: 0,
            temp_size_in_bytes: 16,
        },
        hlo_module_proto: HloModuleProto::default(),
        buffer_assignment_proto: BufferAssignmentProto::default(),
        buffer_donations: Vec::new(),
        source_slab: None,
        sealed_resident_hash64: 0,
    }
}

/// Unit tests for borrowed HBM slice execution, stationary slice caching, and donations.
///
mod borrowed_slice_exec_tests;
/// Unit tests for demand-driven probed `SparseCore` step plans and `BF16`/`MX` guards.
///
mod probed_sparse_plan_tests;
/// Unit tests for `ExecutionScratchPool`, `TypedRegisterSlot`, `ThreeFry`, `Iota`, and `Pad`.
///
mod register_scratch_tests;
/// Unit tests for typed `FusedElementwise`, linear algebra, `Select`/`Clamp`, and `DotGeneral`.
///
mod typed_alu_dot_tests;
/// Unit tests for typed reductions, `While`/`Conditional` loops, liveness, and parallel `F32` ops.
///
mod typed_control_parallel_tests;
/// Unit tests for typed `BitcastConvert`, `Transpose`, `BroadcastInDim`, `Slice`, and integer ALU.
///
mod typed_shape_slice_tests;
