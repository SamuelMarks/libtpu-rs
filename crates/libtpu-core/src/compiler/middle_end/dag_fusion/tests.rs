//! Unit tests for transitive DAG fusion, reduction/dot epilogues, and basis/diagonal/trace folding.

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;
use crate::compiler::{
    AlgebraicSimplifierPass, BroadcastSimplifierPass, CompiledProgram, HloCsePass, HloDcePass,
    TpuProducerConsumerFusionPass,
};
use crate::hal::{SimulatedTpuHal, TpuCoreVmState};
use crate::proto::{
    AlgebraicSimplifierOptionsProto, DotDimensionNumbers, HloComputationProto, HloInstructionProto,
    HloModuleProto, LiteralProto, PrimitiveType, ShapeProto,
};
use crate::types::TpuGeneration;

/// Builds a test [`ShapeProto`] with `F32` elements and `dims`.
///
/// # Arguments
///
/// * `dims` - Tensor dimensions.
pub(super) fn make_f32_proto_shape(dims: &[i64]) -> ShapeProto {
    ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: dims.to_vec(),
        is_dynamic_dimension: vec![false; dims.len()],
        ..ShapeProto::default()
    }
}

/// Builds a test [`Shape`] with `et` and `dims`.
///
/// # Arguments
///
/// * `et` - Tensor [`ElementType`].
/// * `dims` - Tensor dimensions.
pub(super) fn mk_shape(et: ElementType, dims: &[i64]) -> Shape {
    Shape {
        element_type: et,
        dims: dims.to_vec(),
        dynamic_dims: vec![false; dims.len()],
        layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
    }
}

/// Builds a minimal [`TpuInstructionBundle`] for unit testing middle-end passes.
///
/// # Arguments
///
/// * `opcode` - Bundle [`TpuOpCode`].
/// * `operand_slots` - Input register slot indices.
/// * `output_slot` - Destination register slot index.
/// * `input_shapes` - Input operand [`Shape`]s.
/// * `output_shape` - Optional output [`Shape`].
pub(super) fn mk_bundle(
    opcode: TpuOpCode,
    operand_slots: Vec<usize>,
    output_slot: usize,
    input_shapes: Vec<Shape>,
    output_shape: Option<Shape>,
) -> TpuInstructionBundle {
    TpuInstructionBundle {
        pc_offset: 0,
        opcode,
        operand_slots,
        output_slot,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes,
            output_shape,
            ..InstructionAttrs::default()
        },
    }
}

/// Unit tests for multi-hop DAG strip-mining, basis/eye folding, and algebraic linalg.
///
mod algebraic_linalg_tests;
/// Unit tests for narrow-precision (`FP8`/`BF16`) and `F32` master-weight `Convert -> DotGeneral` folding.
///
mod cast_dot_folding_tests;
/// Unit tests for DAG stride resolution, `OutputDotEpilogue`, and bypassed bundle pruning.
///
mod dot_epilogue_stride_tests;
/// Unit tests for 1D iota diagonal dots, `FP8` converts, `BF16` FMA, and `Pred` DAGs.
///
mod fp8_diagonal_bf16_pred_tests;
/// Unit tests for pre-quantized `FP8` LHS fusion and Ironwood MX block-scaled dots.
///
mod ironwood_mx_fp8_dot_tests;
/// Unit tests for rank-2 Megatron TP prefix-slice pushdown and diamond cone guards.
///
mod rank2_slice_pushdown_tests;
