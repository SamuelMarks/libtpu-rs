//! Exhaustive unit and branch-coverage tests for Phase 5 XLA-TPU Middle-End passes.
#![allow(unused_imports)]
#![allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    clippy::uninlined_format_args,
    clippy::float_cmp
)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

#[allow(clippy::wildcard_imports)]
use super::middle_end::*;
use crate::error::LibTpuResult;
use crate::proto::{
    AlgebraicSimplifierOptionsProto, ConvolutionDimensionNumbers, DotDimensionNumbers,
    EmitterLearnedCostModelOptionsProto, FrontendAttributes, HloAliasEntryProto,
    HloBufferDonorEntryProto, HloBufferDonorProto, HloComputationProto, HloInputOutputAliasProto,
    HloInstructionProto, HloModuleProto, JellyfishLearnedCostModelModeProto,
    JellyfishMemorySpaceProto, JellyfishMlOutputValidationStrategyProto, LayoutProto, LiteralProto,
    MemoryBoundLoopOptimizerOptionsProto, MsaHloOperandFilterProto, MsaHloPositionMatcherProto,
    MsaKeepInDefaultMemoryActionProto, MsaPinInAlternateMemoryActionProto,
    MsaSortOrderOverrideOptionsProto, MsaSortOrderOverrideProto, MsaSortOrderOverridesProto,
    MsaTensorOverrideProto, MsaTensorOverridesProto, OpShardingProto,
    PreferredPrefetchOverrideOptionsProto, PreferredPrefetchOverrideProto,
    PreferredPrefetchOverridesProto, PrimitiveType, ProgramShapeProto, ShapeProto,
    ShardyAxisRefProto, ShardyDimensionShardingProto, ShardyMeshAxisProto, ShardyMeshProto,
    ShardySubAxisInfoProto, ShardyTensorShardingProto, SlicedPrefetchOptionsProto, Window,
    WindowDimension, msa_sort_order_override_options, msa_tensor_override,
    preferred_prefetch_override_options,
};
use crate::types::TpuGeneration;
use std::collections::BTreeMap;

/// Helper constructing an `F32` tensor [`ShapeProto`] with given dimensions.
///
/// # Arguments
///
/// * `dims` - Tensor dimension extents.
pub(super) fn f32_shape(dims: &[i64]) -> ShapeProto {
    ShapeProto {
        element_type: PrimitiveType::F32 as i32,
        dimensions: dims.to_vec(),
        is_dynamic_dimension: vec![false; dims.len()],
        ..ShapeProto::default()
    }
}

/// Helper serializing a [`ShardyTensorShardingProto`] into [`FrontendAttributes`].
///
/// # Arguments
///
/// * `sharding` - Shardy tensor sharding descriptor.
pub(super) fn sdy_front_attrs(sharding: &ShardyTensorShardingProto) -> FrontendAttributes {
    use crate::proto::ProtoSchemaMessage as _;
    let mut fa = FrontendAttributes::default();
    if let Ok(s) = sharding.to_proto_json() {
        fa.map.insert(String::from(SDY_SHARDING_ATTR_KEY), s);
    }
    fa
}

/// Exhaustive Phase 5 edge-case and defensive guard matrix.
///
mod exhaustive_branch_matrix_tests;
/// Unit tests for layout/MXU tiling, fusion, rematerialization, MSA prefetch, and pipeline.
///
mod layout_msa_pipeline_tests;
/// 100% branch-closure tests for `legalize_and_simplify`, multi-gap MSA, and MOF.
///
mod legalize_gap_closure_tests;
/// Unit tests for Shardy propagation, GSPMD 6-collective synthesis, and dot/conv legalizers.
///
mod shardy_gspmd_dot_conv_tests;
/// Unit tests for algebraic/const simplifiers, LICM, CSE, DCE, and async latency hiding.
///
mod simplifiers_licm_latency_tests;
/// 100% branch-closure tests for `spmd`, `memory_space_assignment`, and `layout_and_fusion`.
///
mod spmd_msa_fusion_closure_tests;
