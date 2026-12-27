//! Pure-Rust Structured `WGSL` Compute Shader Lowerer & In-WGSL Raw `DeepSea` VLIW / `SparseCore` VM (`hal/wgsl.rs`).
//!
//! Unifies both `WebGPU` / `wgpu` GPU execution pipelines inside `libtpu-core` (with zero `wgpu` crate
//! dependency so `libtpu-c-api` and `libtpu.so`/`libtpu.dylib` incur **0 bytes** of native size growth):
//! 1. **Ahead-of-Time Structured `WGSL` Lowerer**: Compiles [`CompiledProgram`] instruction bundles into
//!    pipelined [`WgslExecutableBundleProto`] `@compute` stages across [`mxu_gemm_shader`],
//!    [`elementwise_reduce_shader`], [`attention_shader`], and [`sparsecore_ici_shader`].
//! 2. **`@workgroup_size(128, 1, 1)` In-WGSL Raw Binary VLIW & `SparseCore` VM ([`vliw_vm`])**: Fetches,
//!    `HighwayHash64`-verifies, decodes, and executes authentic `jfc`–`iwc` `TensorCore` (`32`–`64` B) and
//!    `SparseCore` `V2`/`V3` (`16`/`24` B) bitstreams directly over GPU storage buffers with pass-segmented
//!    multi-chip `ICI` collective barriers and `32`-byte `HardwareTraceRingRecord` emission.

pub mod attention_shader;
pub mod elementwise_reduce_shader;
pub mod mxu_gemm_shader;
pub mod prelude_codecs;
pub mod sparsecore_ici_shader;
pub mod vliw_vm;

use crate::compiler::{
    CompiledProgram, TpuInstructionBundle, TpuInstructionBundleVliwExt as _, TpuOpCode,
    encode_bundle_for_generation,
};
use crate::error::LibTpuResult;
use crate::proto::{WgslComputeStageProto, WgslExecutableBundleProto};
use crate::types::{
    TpuGeneration, WgpuAdapterFeatureMask, WgslDispatchMode, WgslPipelineDigest64,
    WgslWorkgroupVmemBytes,
};

pub use self::attention_shader::check_paged_kv_wgsl_error_word;
use self::attention_shader::{
    is_wgsl_flash_attention_grad_custom_call, is_wgsl_paged_kv_custom_call,
    lower_flash_attention_grad_stage, lower_flash_attention_stage, lower_paged_kv_decode_stage,
};
use self::elementwise_reduce_shader::{
    lower_standalone_elementwise_stage, lower_threefry_prng_stage, lower_tree_reduction_stage,
};
use self::mxu_gemm_shader::{lower_convolution_stage, lower_mxu_dot_stage};
use self::sparsecore_ici_shader::{
    WgslControlFlowPlan, build_control_flow_wgsl_plan, lower_ici_collective_stage,
    lower_sort_gather_scatter_topk_stage, lower_sparsecore_embedding_bundle_stages,
};
use self::vliw_vm::{
    WgslVliwSegmentedPass, generation_vliw_codec_params, segment_raw_imem_into_wgsl_passes,
};

/// Computes a deterministic 64-bit `Blake3` pipeline cache tag over `(wgsl_source, entry_point, features)`.
///
/// # Arguments
///
/// * `wgsl_source` - Complete `WGSL` module source string.
/// * `entry_point` - `@compute` entrypoint identifier.
/// * `features` - Active [`WgpuAdapterFeatureMask`] specialization bits.
#[must_use]
pub fn compute_wgsl_pipeline_blake3_tag64(
    wgsl_source: &str,
    entry_point: &str,
    features: WgpuAdapterFeatureMask,
) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(wgsl_source.as_bytes());
    hasher.update(b"|ep:");
    hasher.update(entry_point.as_bytes());
    hasher.update(&features.bits().to_le_bytes());
    let digest = hasher.finalize();
    let mut b8 = [0_u8; 8];
    b8.copy_from_slice(digest.as_bytes().get(0..8).unwrap_or(&[0_u8; 8]));
    WgslPipelineDigest64(u64::from_le_bytes(b8)).0
}

/// Encodes a [`CompiledProgram`]'s instruction bundles into a generation-exact raw `jfc`–`iwc` `IMEM` byte stream.
///
/// # Arguments
///
/// * `program` - Source [`CompiledProgram`].
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub fn encode_compiled_program_imem_stream(
    program: &CompiledProgram,
    generation: TpuGeneration,
) -> Vec<u8> {
    let (_, _, tc_bw, _) = generation_vliw_codec_params(generation);
    let bw = usize::try_from(tc_bw).unwrap_or(64);
    let mut out = Vec::with_capacity(program.instruction_bundles.len().saturating_mul(bw).max(bw));
    if program.instruction_bundles.is_empty() {
        let nop = crate::compiler::LloBundle::default();
        out.extend_from_slice(&encode_bundle_for_generation(generation, &nop));
        return out;
    }
    for ir_bundle in &program.instruction_bundles {
        let mut llo = ir_bundle.encode_architectural_bundle();
        llo.generation = generation;
        out.extend_from_slice(&encode_bundle_for_generation(generation, &llo));
    }
    out
}

/// Lowers a slice of [`TpuInstructionBundle`]s into structured ahead-of-time [`WgslComputeStageProto`] stages.
///
/// # Arguments
///
/// * `bundles` - Ordered [`TpuInstructionBundle`] slice.
/// * `base_stage_index` - Starting stage ordinal (`0` for top-level modules).
/// * `generation` - Target [`TpuGeneration`].
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `num_shards` - Participating virtual TPU shard count (`>= 1`).
/// * `donated_param_slots` - Parameter buffer slots marked for in-place donation (`buffer_donations`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if any bundle carries invalid operand shapes or `ElementType::Invalid`.
#[allow(clippy::too_many_lines)]
pub fn lower_bundle_slice_to_structured_wgsl_stages(
    bundles: &[TpuInstructionBundle],
    base_stage_index: u32,
    generation: TpuGeneration,
    features: WgpuAdapterFeatureMask,
    num_shards: u32,
    donated_param_slots: &[usize],
) -> LibTpuResult<(Vec<WgslComputeStageProto>, WgslWorkgroupVmemBytes)> {
    let mut stages: Vec<WgslComputeStageProto> = Vec::with_capacity(bundles.len());
    let mut max_vmem = WgslWorkgroupVmemBytes(0);
    let mut cur_idx = base_stage_index;

    for bundle in bundles {
        match bundle.opcode {
            TpuOpCode::DotGeneralF32
            | TpuOpCode::SlicedDiagonalDot
            | TpuOpCode::OuterProductF32 => {
                let (st, vm) = lower_mxu_dot_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::Convolution | TpuOpCode::DynamicConv => {
                let (st, vm) = lower_convolution_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::FlashAttentionFused => {
                let (st, vm) = lower_flash_attention_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::CustomCall => {
                let target = bundle.attrs.custom_call_target.as_str();
                if is_wgsl_paged_kv_custom_call(target) {
                    let (st, vm) = lower_paged_kv_decode_stage(
                        cur_idx,
                        bundle,
                        generation,
                        features,
                        compute_wgsl_pipeline_blake3_tag64,
                    )?;
                    max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                    stages.push(st);
                } else if is_wgsl_flash_attention_grad_custom_call(target) {
                    let (st, vm) = lower_flash_attention_grad_stage(
                        cur_idx,
                        bundle,
                        generation,
                        features,
                        compute_wgsl_pipeline_blake3_tag64,
                    )?;
                    max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                    stages.push(st);
                } else {
                    let st = lower_standalone_elementwise_stage(
                        cur_idx,
                        bundle,
                        generation,
                        features,
                        compute_wgsl_pipeline_blake3_tag64,
                    )?;
                    stages.push(st);
                }
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::SparseCoreEmbeddingUpdateFused => {
                let donated = bundle
                    .operand_slots
                    .first()
                    .is_some_and(|s| donated_param_slots.contains(s))
                    || (bundle.operand_slots.first().copied() == Some(bundle.output_slot));
                let (sc_stages, vm) = lower_sparsecore_embedding_bundle_stages(
                    cur_idx,
                    bundle,
                    donated,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                cur_idx = cur_idx.saturating_add(u32::try_from(sc_stages.len()).unwrap_or(2));
                stages.extend(sc_stages);
            }
            TpuOpCode::AllReduceSumF32
            | TpuOpCode::ReduceScatter
            | TpuOpCode::AllGather
            | TpuOpCode::AllToAll
            | TpuOpCode::CollectivePermute
            | TpuOpCode::CollectiveBroadcast
            | TpuOpCode::RaggedAllToAll => {
                let (st, vm) = lower_ici_collective_stage(
                    cur_idx,
                    bundle,
                    num_shards,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::Sort
            | TpuOpCode::TopK
            | TpuOpCode::Gather
            | TpuOpCode::DynamicGather
            | TpuOpCode::Scatter
            | TpuOpCode::SelectAndScatter => {
                let (st, vm) = lower_sort_gather_scatter_topk_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::RngBitGenerator | TpuOpCode::Threefry2x32Fused => {
                let st = lower_threefry_prng_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::ReduceSumF32
            | TpuOpCode::ReduceMax
            | TpuOpCode::ReduceMin
            | TpuOpCode::ReduceWindow => {
                let (st, vm) = lower_tree_reduction_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(vm.0));
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
            TpuOpCode::While | TpuOpCode::Conditional | TpuOpCode::Call => {
                let plan = build_control_flow_wgsl_plan(bundle, |region| {
                    let (sub_st, sub_vm) = lower_bundle_slice_to_structured_wgsl_stages(
                        region,
                        cur_idx,
                        generation,
                        features,
                        num_shards,
                        donated_param_slots,
                    )?;
                    max_vmem = WgslWorkgroupVmemBytes(max_vmem.0.max(sub_vm.0));
                    cur_idx = cur_idx.saturating_add(u32::try_from(sub_st.len()).unwrap_or(0));
                    Ok(sub_st)
                })?;
                match plan {
                    WgslControlFlowPlan::WhileLoop {
                        condition_stages,
                        body_stages,
                        ..
                    } => {
                        stages.extend(condition_stages);
                        stages.extend(body_stages);
                    }
                    WgslControlFlowPlan::ConditionalCase { branch_stages, .. } => {
                        for br in branch_stages {
                            stages.extend(br);
                        }
                    }
                    WgslControlFlowPlan::SubroutineCall { callee_stages } => {
                        stages.extend(callee_stages);
                    }
                }
            }
            _ => {
                let st = lower_standalone_elementwise_stage(
                    cur_idx,
                    bundle,
                    generation,
                    features,
                    compute_wgsl_pipeline_blake3_tag64,
                )?;
                stages.push(st);
                cur_idx = cur_idx.saturating_add(1);
            }
        }
    }

    for (ord, stage) in stages.iter_mut().enumerate() {
        stage.stage_index = u32::try_from(ord).unwrap_or(0);
    }
    Ok((stages, max_vmem))
}

/// Lowers a [`CompiledProgram`] into a wire-serializable [`WgslExecutableBundleProto`] under `mode`.
///
/// - [`WgslDispatchMode::Auto`]: Emits structured fused `WGSL` stages unless `profiler_active` requests
///   hardware trace-ring records (`RawVliwBitstreamVm`).
/// - [`WgslDispatchMode::FusedStructuredKernels`]: Always emits structured fused `WGSL` compute stages.
/// - [`WgslDispatchMode::RawVliwBitstreamVm`]: Encodes `program` into a generation-exact raw `IMEM`
///   bitstream and emits `@workgroup_size(128, 1, 1)` in-WGSL VLIW VM pass stages.
/// - [`WgslDispatchMode::WasmSimd128CpuFallback`]: Emits a metadata-only bundle (`stages = []`) signaling
///   host `SimdIsaLevel::WasmSimd128` execution.
///
/// # Arguments
///
/// * `program` - Compiled TPU program.
/// * `generation` - Target [`TpuGeneration`].
/// * `mode` - Requested [`WgslDispatchMode`].
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `num_shards` - Participating virtual TPU shard count (`>= 1`).
/// * `profiler_active` - Whether cycle-accurate `HardwareTraceRingRecord` capture is active.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if any stage fails `WGSL` lowering.
pub fn lower_compiled_program_to_wgsl_bundle(
    program: &CompiledProgram,
    generation: TpuGeneration,
    mode: WgslDispatchMode,
    features: WgpuAdapterFeatureMask,
    num_shards: u32,
    profiler_active: bool,
) -> LibTpuResult<WgslExecutableBundleProto> {
    let (_, _, tc_bw, sc_bw) = generation_vliw_codec_params(generation);
    let effective_mode = match mode {
        WgslDispatchMode::Auto if profiler_active => WgslDispatchMode::RawVliwBitstreamVm,
        WgslDispatchMode::Auto => WgslDispatchMode::FusedStructuredKernels,
        other => other,
    };

    match effective_mode {
        WgslDispatchMode::WasmSimd128CpuFallback => Ok(WgslExecutableBundleProto {
            tpu_generation: generation as i32,
            dispatch_mode: u32::from(u8::from(mode)),
            stages: Vec::new(),
            vmem_workgroup_bytes: 0,
            requires_raw_vliw_vm: false,
            imem_bundle_byte_width: tc_bw,
            sc_bundle_byte_width: sc_bw,
        }),
        WgslDispatchMode::RawVliwBitstreamVm => {
            let imem = encode_compiled_program_imem_stream(program, generation);
            let max_elems = program
                .output_shapes
                .iter()
                .chain(program.parameter_shapes.iter())
                .map(|s| u32::try_from(s.element_count().max(128)).unwrap_or(1024))
                .max()
                .unwrap_or(1024);
            let mut bundle = lower_raw_imem_to_wgsl_bundle(
                generation,
                &imem,
                &[],
                features,
                num_shards,
                max_elems,
                profiler_active,
            )?;
            bundle.dispatch_mode = u32::from(u8::from(mode));
            Ok(bundle)
        }
        WgslDispatchMode::FusedStructuredKernels | WgslDispatchMode::Auto => {
            let donated: Vec<usize> = program
                .buffer_donations
                .iter()
                .map(|d| d.param.as_usize())
                .collect();
            let (stages, vmem) = lower_bundle_slice_to_structured_wgsl_stages(
                &program.instruction_bundles,
                0,
                generation,
                features,
                num_shards,
                &donated,
            )?;
            Ok(WgslExecutableBundleProto {
                tpu_generation: generation as i32,
                dispatch_mode: u32::from(u8::from(mode)),
                stages,
                vmem_workgroup_bytes: vmem.0,
                requires_raw_vliw_vm: false,
                imem_bundle_byte_width: tc_bw,
                sc_bundle_byte_width: sc_bw,
            })
        }
    }
}

/// Lowers raw binary `TensorCore` `IMEM` (+ optional `SparseCore` `SC_IMEM`) bytes into a pass-segmented
/// [`WgslExecutableBundleProto`] targeting the `@workgroup_size(128, 1, 1)` in-WGSL VLIW VM.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `imem_bytes` - Raw `jfc`–`iwc` `TensorCore` VLIW bitstream.
/// * `sc_imem_bytes` - Optional raw `SparseCore` `V2`/`V3` bitstream.
/// * `features` - Negotiated [`WgpuAdapterFeatureMask`].
/// * `num_shards` - Participating virtual TPU shard count (`>= 1`).
/// * `tile_elements` - Words per architectural `VREG` tile (`>= 128`).
/// * `profiler_active` - Whether `32`-byte `HardwareTraceRingRecord` emission is enabled.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if an `ICI` collective pass fails lowering.
pub fn lower_raw_imem_to_wgsl_bundle(
    generation: TpuGeneration,
    imem_bytes: &[u8],
    sc_imem_bytes: &[u8],
    features: WgpuAdapterFeatureMask,
    num_shards: u32,
    tile_elements: u32,
    profiler_active: bool,
) -> LibTpuResult<WgslExecutableBundleProto> {
    let (_, _, tc_bw, default_sc_bw) = generation_vliw_codec_params(generation);
    let sc_bw = if sc_imem_bytes.first().copied() == Some(0x52) {
        16
    } else if sc_imem_bytes.first().copied() == Some(0x53) {
        24
    } else {
        default_sc_bw
    };
    let (passes, vmem) = segment_raw_imem_into_wgsl_passes(
        generation,
        imem_bytes,
        sc_imem_bytes,
        num_shards,
        tile_elements,
        profiler_active,
        features,
        compute_wgsl_pipeline_blake3_tag64,
    )?;
    let stages: Vec<WgslComputeStageProto> = passes
        .into_iter()
        .map(|p| match p {
            WgslVliwSegmentedPass::VliwBundleRange { stage_proto, .. } => stage_proto,
            WgslVliwSegmentedPass::IciCollectiveBarrier(ici) => ici.stage_proto,
        })
        .collect();
    Ok(WgslExecutableBundleProto {
        tpu_generation: generation as i32,
        dispatch_mode: u32::from(u8::from(WgslDispatchMode::RawVliwBitstreamVm)),
        stages,
        vmem_workgroup_bytes: vmem.0,
        requires_raw_vliw_vm: true,
        imem_bundle_byte_width: tc_bw,
        sc_bundle_byte_width: sc_bw,
    })
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! End-to-end unit tests for [`lower_compiled_program_to_wgsl_bundle`] and [`lower_raw_imem_to_wgsl_bundle`].
    use super::*;

    #[test]
    fn lowers_stablehlo_program_across_all_wgsl_dispatch_modes() {
        let mlir = br"
module @wgsl_demo {
  func.func @main(%arg0: tensor<8x16xf32>, %arg1: tensor<16x8xf32>) -> tensor<8x8xf32> {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %1 = stablehlo.exponential %0 : tensor<8x8xf32>
    return %1 : tensor<8x8xf32>
  }
}
";
        let prog_res = CompiledProgram::compile("mlir", mlir, &[]);
        assert!(prog_res.is_ok());
        let Ok(prog) = prog_res else {
            return;
        };

        let fused = lower_compiled_program_to_wgsl_bundle(
            &prog,
            TpuGeneration::V6e,
            WgslDispatchMode::Auto,
            WgpuAdapterFeatureMask::empty(),
            1,
            false,
        );
        assert!(fused.is_ok_and(|b| !b.requires_raw_vliw_vm && !b.stages.is_empty()));

        let auto_prof = lower_compiled_program_to_wgsl_bundle(
            &prog,
            TpuGeneration::V7x,
            WgslDispatchMode::Auto,
            WgpuAdapterFeatureMask::SHADER_F16,
            1,
            true,
        );
        assert!(auto_prof.is_ok_and(|b| b.requires_raw_vliw_vm && !b.stages.is_empty()));

        let cpu_fb = lower_compiled_program_to_wgsl_bundle(
            &prog,
            TpuGeneration::V5e,
            WgslDispatchMode::WasmSimd128CpuFallback,
            WgpuAdapterFeatureMask::empty(),
            1,
            false,
        );
        assert!(cpu_fb.is_ok_and(|b| b.stages.is_empty() && !b.requires_raw_vliw_vm));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn covers_all_structured_opcodes_control_flow_and_raw_imem_branches() {
        use crate::compiler::InstructionAttrs;
        use crate::types::{
            BufferDonationPair, ElementType, MemoryLayout, OutputSlotIndex, ParameterSlotIndex,
            Shape,
        };

        let make_sh = |et: ElementType, dims: &[i64]| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        };

        // Empty instruction_bundles program -> NOP bundle IMEM & buffer_donations + empty shapes
        let mlir = br"
module @empty_test {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}
";
        let Ok(mut empty_prog) = CompiledProgram::compile("mlir", mlir, &[]) else {
            return;
        };
        empty_prog.instruction_bundles.clear();
        empty_prog.parameter_shapes.clear();
        empty_prog.output_shapes.clear();
        empty_prog.buffer_donations.push(BufferDonationPair {
            param: ParameterSlotIndex(0),
            output: OutputSlotIndex(0),
            must_alias: true,
        });
        let nop_imem = encode_compiled_program_imem_stream(&empty_prog, TpuGeneration::V6e);
        assert_eq!(nop_imem.len(), 64);
        assert!(
            lower_compiled_program_to_wgsl_bundle(
                &empty_prog,
                TpuGeneration::V6e,
                WgslDispatchMode::RawVliwBitstreamVm,
                WgpuAdapterFeatureMask::empty(),
                1,
                false,
            )
            .is_ok()
        );
        assert!(
            lower_compiled_program_to_wgsl_bundle(
                &empty_prog,
                TpuGeneration::V6e,
                WgslDispatchMode::FusedStructuredKernels,
                WgpuAdapterFeatureMask::empty(),
                1,
                false,
            )
            .is_ok()
        );
        assert!(
            lower_compiled_program_to_wgsl_bundle(
                &empty_prog,
                TpuGeneration::V6e,
                WgslDispatchMode::RawVliwBitstreamVm,
                WgpuAdapterFeatureMask::empty(),
                0,
                false,
            )
            .is_err()
        );

        // Raw IMEM with SparseCore V2 (0x52), V3 (0x53), empty, and num_shards = 0 Err
        assert!(
            lower_raw_imem_to_wgsl_bundle(
                TpuGeneration::V6e,
                &nop_imem,
                &[0x52; 16],
                WgpuAdapterFeatureMask::empty(),
                1,
                128,
                false,
            )
            .is_ok_and(|b| b.sc_bundle_byte_width == 16)
        );
        assert!(
            lower_raw_imem_to_wgsl_bundle(
                TpuGeneration::V5e,
                &[],
                &[0x53; 24],
                WgpuAdapterFeatureMask::empty(),
                1,
                128,
                false,
            )
            .is_ok_and(|b| b.sc_bundle_byte_width == 24)
        );
        assert!(
            lower_raw_imem_to_wgsl_bundle(
                TpuGeneration::V6e,
                &nop_imem,
                &[],
                WgpuAdapterFeatureMask::empty(),
                0,
                128,
                false,
            )
            .is_err()
        );

        let sh_2d = make_sh(ElementType::F32, &[4, 4]);
        let sh_1d = make_sh(ElementType::F32, &[4]);
        let sh_idx = make_sh(ElementType::S32, &[2]);
        let sub_add = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::AddF32,
            operand_slots: vec![0, 1],
            output_slot: 2,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_1d.clone(), sh_1d.clone()],
                output_shape: Some(sh_1d.clone()),
                ..InstructionAttrs::default()
            },
        };

        // Valid bundles covering every arm in `lower_bundle_slice_to_structured_wgsl_stages`
        let all_valid_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::SlicedDiagonalDot,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_2d.clone(), sh_2d.clone()],
                    output_shape: Some(sh_1d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Convolution,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![
                        make_sh(ElementType::F32, &[1, 4, 4, 2]),
                        make_sh(ElementType::F32, &[2, 2, 2, 3]),
                    ],
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::FlashAttentionFused,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_2d.clone(), sh_2d.clone(), sh_2d.clone()],
                    output_shape: Some(sh_2d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0, 1, 2, 3, 4],
                output_slot: 5,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("tpu.paged_kv_decode_attention_v1"),
                    input_shapes: vec![
                        make_sh(ElementType::F32, &[2, 4, 32]),
                        make_sh(ElementType::F32, &[8, 16, 2, 32]),
                        make_sh(ElementType::F32, &[8, 16, 2, 32]),
                        make_sh(ElementType::S32, &[2, 4]),
                        make_sh(ElementType::S32, &[2]),
                    ],
                    output_shape: Some(make_sh(ElementType::F32, &[2, 4, 32])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0, 1, 2, 3],
                output_slot: 4,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("tpu.flash_attention_bwd_dq_vmem_fused"),
                    input_shapes: vec![make_sh(ElementType::F32, &[1, 2, 16, 16]); 4],
                    output_shape: Some(make_sh(ElementType::F32, &[1, 2, 16, 16])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("opaque_passthrough"),
                    input_shapes: vec![sh_1d.clone()],
                    output_shape: Some(sh_1d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    scatter_overwrite: true,
                    input_shapes: vec![
                        sh_2d.clone(),
                        sh_idx.clone(),
                        make_sh(ElementType::F32, &[2, 4]),
                    ],
                    output_shape: Some(sh_2d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
                operand_slots: vec![9, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    scatter_overwrite: false,
                    input_shapes: vec![sh_2d.clone(), sh_idx, make_sh(ElementType::F32, &[2, 4])],
                    output_shape: Some(sh_2d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::CollectivePermute,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    source_target_pairs: vec![(0, 1)],
                    input_shapes: vec![sh_1d.clone()],
                    output_shape: Some(sh_1d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::CollectivePermute,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    source_target_pairs: Vec::new(),
                    input_shapes: vec![sh_1d.clone()],
                    output_shape: Some(sh_1d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::Sort,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    input_shapes: vec![make_sh(ElementType::Bf16, &[4])],
                    output_shape: Some(make_sh(ElementType::Bf16, &[4])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 11,
                opcode: TpuOpCode::RngBitGenerator,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    output_shape: Some(sh_1d.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 12,
                opcode: TpuOpCode::ReduceSumF32,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    reduce_dims: vec![1],
                    input_shapes: vec![sh_2d],
                    output_shape: Some(sh_1d),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 13,
                opcode: TpuOpCode::While,
                operand_slots: vec![0],
                output_slot: 0,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    sub_computations: vec![vec![sub_add.clone()], vec![sub_add.clone()]],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 14,
                opcode: TpuOpCode::Conditional,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    sub_computations: vec![vec![sub_add.clone()], vec![sub_add.clone()]],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 15,
                opcode: TpuOpCode::Call,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    sub_computations: vec![vec![sub_add]],
                    ..InstructionAttrs::default()
                },
            },
        ];

        assert!(
            lower_bundle_slice_to_structured_wgsl_stages(
                &all_valid_bundles,
                0,
                TpuGeneration::V6e,
                WgpuAdapterFeatureMask::empty(),
                3,
                &[0],
            )
            .is_ok_and(|(stages, vmem)| stages.len() >= 18 && vmem.0 > 0)
        );

        // Exercise `ElementType::Invalid` error propagation across every match arm & `mxu_gemm_shader` rhs/out dtypes
        let bad_sh = make_sh(ElementType::Invalid, &[4, 4]);
        let ok_sh = make_sh(ElementType::F32, &[4, 4]);
        let invalid_cases = vec![
            (
                TpuOpCode::DotGeneralF32,
                "",
                vec![ok_sh.clone(), bad_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::DotGeneralF32,
                "",
                vec![ok_sh.clone(), ok_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::Convolution,
                "",
                vec![bad_sh.clone(), ok_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::Convolution,
                "",
                vec![ok_sh.clone(), bad_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::Convolution,
                "",
                vec![ok_sh.clone(), ok_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::FlashAttentionFused,
                "",
                vec![ok_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::CustomCall,
                "tpu.paged_kv_decode_attention_v1",
                vec![bad_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::CustomCall,
                "tpu.flash_attention_bwd_dq_vmem_fused",
                vec![bad_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::CustomCall,
                "user_op",
                vec![bad_sh.clone()],
                Some(ok_sh.clone()),
            ),
            (
                TpuOpCode::SparseCoreEmbeddingUpdateFused,
                "",
                vec![bad_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::AllReduceSumF32,
                "",
                vec![bad_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::Sort,
                "",
                vec![bad_sh.clone()],
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::RngBitGenerator,
                "",
                Vec::new(),
                Some(bad_sh.clone()),
            ),
            (
                TpuOpCode::ReduceSumF32,
                "",
                vec![bad_sh.clone()],
                Some(ok_sh),
            ),
            (
                TpuOpCode::AddF32,
                "",
                vec![bad_sh.clone()],
                Some(bad_sh.clone()),
            ),
        ];

        for (op, target, in_shs, out_sh) in invalid_cases {
            let bad_bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 1,
                attrs: InstructionAttrs {
                    custom_call_target: String::from(target),
                    input_shapes: in_shs,
                    output_shape: out_sh,
                    ..InstructionAttrs::default()
                },
            };
            assert!(
                lower_bundle_slice_to_structured_wgsl_stages(
                    std::slice::from_ref(&bad_bundle),
                    0,
                    TpuGeneration::V6e,
                    WgpuAdapterFeatureMask::empty(),
                    2,
                    &[],
                )
                .is_err()
            );
        }

        // Control-flow region error propagation + top-level structured program error propagation
        let bad_region_call = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Call,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                sub_computations: vec![vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::AddF32,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 1,
                    attrs: InstructionAttrs {
                        output_shape: Some(bad_sh),
                        ..InstructionAttrs::default()
                    },
                }]],
                ..InstructionAttrs::default()
            },
        };
        empty_prog.instruction_bundles = vec![bad_region_call];
        assert!(
            lower_compiled_program_to_wgsl_bundle(
                &empty_prog,
                TpuGeneration::V6e,
                WgslDispatchMode::FusedStructuredKernels,
                WgpuAdapterFeatureMask::empty(),
                1,
                false,
            )
            .is_err()
        );
    }
}
