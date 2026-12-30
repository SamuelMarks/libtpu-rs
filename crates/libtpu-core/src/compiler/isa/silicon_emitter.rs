//! Silicon-executable `DeepSea` VLIW program emitter.
//!
//! Compiles [`CompiledProgram`] executables directly into `512`-byte aligned physical `DeepSea`
//! `IMEM` (`CODE`) and `CMEM` (`DATA`) bitstreams linked into the generation's
//! [`ContinuationEnvelopeTemplate`](crate::hal::chip_config::ContinuationEnvelopeTemplate) across
//! `v4` (`pfc`), `v5e` (`vlc`), `v5p` (`vfc` Megacore), `v6e` (`glc` Trillium), and `v7x` (`gfc` Ironwood).

#![allow(clippy::too_long_first_doc_paragraph)]

use crate::compiler::CompiledProgram;
use crate::compiler::opcode::{TpuInstructionBundle, TpuOpCode};
use crate::error::LibTpuResult;
use crate::hal::chip_config::load_continuation_envelope_for_generation;
use crate::types::{DotOperandCastFoldKind, ElementType, MemoryLayout, Shape, TpuGeneration};

/// Bit-exact `DeepSea` bundle builders, `ContinuationEnvelopeTemplate` linker, and lossless disassembler.
pub mod envelope_linker;
/// General `VPU` / `EUP` / `XLU` / `CMEM` / `FlashAttention` / `ICI` silicon DAG lowering.
pub mod kernel_lowering;
/// `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) general DAG silicon lowering.
pub mod kernel_lowering_pxc;
/// Concrete-lifted `DeepSea` VLIW hardware slot & instruction bitfield tables (`v4`–`v7x`).
pub mod lifted_specs;
/// Roofline-optimal hardware-looped `MXU` & Megacore systolic GEMM lowering (`185.7–724.9 TFLOP/s`).
pub mod roofline_mxu;
/// `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) hardware-looped `MXU` & Megacore GEMM lowering.
pub mod roofline_mxu_pxc;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;

pub use self::envelope_linker::{
    DecodedSiliconBundle, DecodedSiliconProgram, PxcBundleBuilder51, SiliconBundleBuilder64,
    decode_physical_silicon_imem, link_kernel_into_continuation_envelope, read_bitruns_u64,
    reencode_decoded_physical_silicon_imem, silicon64_family_for_generation, write_bitruns_u64,
};
pub use self::kernel_lowering::{
    SMEM_WORD_XLA_CMEM_CONST_BASE, SiliconDagSlotTable, extract_2d_mnk, lower_general_program_dag,
    validate_bundle_supported_on_silicon,
};
pub use self::lifted_specs::{
    BitRun, LiftedFieldSpec, LiftedInstSpec, LiftedSlotPredSpec, PxcInst, PxcSlot, Silicon64Family,
    Silicon64Inst, Silicon64Slot, all_insts_for_family_64, all_pxc_insts, imm_bitrun_64,
    lookup_inst_spec_64, lookup_pxc_inst_spec, pxc_slot_pred_runs, slot_pred_spec_64,
    vs_bitrun_64,
};
pub use self::roofline_mxu::{
    SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, hbm_smem_to_dma_shift,
    lower_silicon_gemm_stages, select_clamped_macro_tile,
};

/// Complete physical `DeepSea` `TensorCore` executable artifact ready for `ContinuationQueue` dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalSiliconProgramArtifact {
    /// `512`-byte aligned physical `DeepSea` `IMEM` (`CODE`) binary stream.
    pub imem_bytes: Vec<u8>,
    /// `512`-byte aligned constant `.rodata` `CMEM` (`DATA`) binary stream (`SMEM[262,110]`).
    pub cmem_bytes: Vec<u8>,
    /// Temporary HBM scratch slab byte size (`0` when no intermediate HBM buffers are required).
    pub scratch_hbm_bytes: usize,
    /// Ordered `4,096`-byte aligned byte offsets within the scratch HBM slab appended to `parameter_hbm_addrs`.
    pub scratch_slot_offsets: Vec<u64>,
    /// Base hardware `SyncFlag` patched into the continuation prologue (`51` for scalar/vector, `52` for `MXU`).
    pub base_sync_flag: u32,
}

impl CompiledProgram {
    /// Compiles this [`CompiledProgram`] into a physical `DeepSea` [`PhysicalSiliconProgramArtifact`]
    /// linked into `generation`'s `ContinuationEnvelopeTemplate`.
    ///
    /// Automatically fuses single and multi-stage `DotGeneralF32` + `Convert(F32 -> BF16)` chains
    /// (such as `chained_8x_matmul_8192x8192_bf16_full`) into ping-pong `IMEM`-cache-resident (`<= 96 KiB`)
    /// hardware-looped `MXU` programs executing all stages in a single device launch with `0` host wakeups.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`] (`V4`, `V4Lite`, `V5e`, `V5p`, `V6e`, `V7x`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if `generation` lacks a `DeepSea` continuation envelope
    /// (`V2`/`V3`) or if any instruction in `self.instruction_bundles` is unsupported on physical silicon.
    pub fn encode_physical_silicon_imem(
        &self,
        generation: TpuGeneration,
    ) -> LibTpuResult<PhysicalSiliconProgramArtifact> {
        let env_gen = if generation == TpuGeneration::V7x {
            TpuGeneration::V6e
        } else {
            generation
        };
        let tpl = load_continuation_envelope_for_generation(env_gen)?;

        if let Some((stages, scratch_bytes)) = try_extract_pure_gemm_chain(self) {
            let kernel_bundles = lower_silicon_gemm_stages(generation, &tpl, &stages)?;
            let imem_bytes = link_kernel_into_continuation_envelope(generation, &kernel_bundles, 52)?;
            let scratch_slot_offsets = if scratch_bytes > 0 { vec![0] } else { Vec::new() };
            return Ok(PhysicalSiliconProgramArtifact {
                imem_bytes,
                cmem_bytes: Vec::new(),
                scratch_hbm_bytes: scratch_bytes,
                scratch_slot_offsets,
                base_sync_flag: 52,
            });
        }

        let slots = SiliconDagSlotTable::build(self);
        let kernel_bundles = lower_general_program_dag(generation, &tpl, self, &slots)?;
        let has_mxu = self.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution | TpuOpCode::FlashAttentionFused
            )
        });
        let base_sf = if has_mxu { 52 } else { 51 };
        let imem_bytes = link_kernel_into_continuation_envelope(generation, &kernel_bundles, base_sf)?;
        Ok(PhysicalSiliconProgramArtifact {
            imem_bytes,
            cmem_bytes: slots.cmem_bytes,
            scratch_hbm_bytes: slots.scratch_hbm_bytes,
            scratch_slot_offsets: slots.scratch_slot_offsets,
            base_sync_flag: base_sf,
        })
    }
}

/// Recognizes a `1..=16`-stage pure 2D GEMM contraction pipeline (with optional explicit or folded
/// `Convert(F32 -> BF16)` casts between stages and at the live-out root), assigning `1`-buffer
/// ping-pong `SMEM` pointers so the final stage writes directly to `outputs[0]` (`SMEM[262,115]`).
///
/// # Arguments
///
/// * `program` - Source [`CompiledProgram`] to inspect.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn try_extract_pure_gemm_chain(
    program: &CompiledProgram,
) -> Option<(Vec<SiliconGemmStageSpec>, usize)> {
    if program.output_slots.len() != 1 || program.instruction_bundles.is_empty() {
        return None;
    }
    let num_params = program.parameter_shapes.len();
    let mut raw_dots: Vec<(&TpuInstructionBundle, bool)> = Vec::new();
    let bundles = &program.instruction_bundles;
    let mut idx = 0_usize;
    while let Some(b) = bundles.get(idx) {
        if matches!(
            b.opcode,
            TpuOpCode::Identity
                | TpuOpCode::Reshape
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::SemaphoreSignal
                | TpuOpCode::SemaphoreWait
                | TpuOpCode::AfterAll
                | TpuOpCode::OptimizationBarrier
        ) || (b.opcode == TpuOpCode::CustomCall
            && matches!(
                b.attrs.custom_call_target.as_str(),
                "" | "Sharding"
                    | "SPMDShardToFullShape"
                    | "SPMDFullToShardShape"
                    | "xla.sdy.LocalToGlobalShape"
                    | "xla.sdy.GlobalToLocalShape"
            ))
        {
            idx += 1;
            continue;
        }
        if b.opcode != TpuOpCode::DotGeneralF32 || b.operand_slots.len() != 2 {
            return None;
        }
        let mut pack_bf16 = b
            .attrs
            .output_shape
            .as_ref()
            .is_some_and(|s| s.element_type == ElementType::Bf16);
        if let Some(next_b) = bundles.get(idx + 1) {
            if is_bf16_cast_epilogue_bundle(next_b, b.output_slot) {
                pack_bf16 = true;
                idx += 2;
                raw_dots.push((b, pack_bf16));
                continue;
            }
            if next_b.opcode == TpuOpCode::DotGeneralF32
                && next_b.operand_slots.first().copied() == Some(b.output_slot)
                && next_b.attrs.lhs_cast_fold == DotOperandCastFoldKind::F32MasterWeightToBf16Pair
            {
                pack_bf16 = true;
            }
        }
        raw_dots.push((b, pack_bf16));
        idx += 1;
    }

    if raw_dots.is_empty() || raw_dots.len() > 16 {
        return None;
    }

    // Verify linear chain structure for multi-stage GEMMs: stage 0 reads params, stage i > 0 reads stage i - 1 as LHS and a param as RHS.
    let stage_count = raw_dots.len();
    let scratch_smem = 262_107_u32.saturating_sub(num_params as u32);
    let mut max_inter_bytes = 0_usize;
    let mut stages = Vec::with_capacity(stage_count);

    for (s_idx, &(dot_b, pack_bf16)) in raw_dots.iter().enumerate() {
        let lhs_slot = dot_b.operand_slots.first().copied()?;
        let rhs_slot = dot_b.operand_slots.get(1).copied()?;
        if rhs_slot >= num_params {
            return None;
        }
        let rhs_smem = 262_107_u32.saturating_sub(rhs_slot as u32);
        let rhs_sh = program
            .parameter_shapes
            .get(rhs_slot)
            .or_else(|| dot_b.attrs.input_shapes.get(1))
            .cloned()?;

        let (lhs_smem, lhs_sh) = if s_idx == 0 {
            if lhs_slot >= num_params {
                return None;
            }
            let sh = program
                .parameter_shapes
                .get(lhs_slot)
                .or_else(|| dot_b.attrs.input_shapes.first())
                .cloned()?;
            (262_107_u32.saturating_sub(lhs_slot as u32), sh)
        } else {
            let prev: &SiliconGemmStageSpec = stages.get(s_idx - 1)?;
            let prev_dt = if prev.pack_output_bf16 {
                ElementType::Bf16
            } else {
                ElementType::F32
            };
            let sh = Shape {
                element_type: prev_dt,
                dims: vec![i64::from(prev.rows_m), i64::from(prev.cols_n)],
                dynamic_dims: vec![false, false],
                layout: MemoryLayout::default_tpu_tiled_for_type(2, prev_dt),
            };
            (prev.out_smem_word, sh)
        };

        let out_sh = if s_idx + 1 == stage_count {
            program
                .output_shapes
                .first()
                .or(dot_b.attrs.output_shape.as_ref())
                .cloned()?
        } else {
            dot_b.attrs.output_shape.clone().unwrap_or_else(|| {
                let dt = if pack_bf16 {
                    ElementType::Bf16
                } else {
                    ElementType::F32
                };
                Shape {
                    element_type: dt,
                    dims: vec![
                        lhs_sh.dims.first().copied().unwrap_or(128),
                        rhs_sh.dims.last().copied().unwrap_or(128),
                    ],
                    dynamic_dims: vec![false, false],
                    layout: MemoryLayout::default_tpu_tiled_for_type(2, dt),
                }
            })
        };
        if lhs_sh.dims.len() != 2 || rhs_sh.dims.len() != 2 {
            return None;
        }
        let (rows_m, inner_k, cols_n) = extract_2d_mnk(&lhs_sh, &rhs_sh, &out_sh);
        let steps_from_end = stage_count - 1 - s_idx;
        let out_smem = if steps_from_end % 2 == 1 {
            scratch_smem
        } else {
            262_115_u32
        };
        let out_elem_bytes = if pack_bf16 { 2_u32 } else { 4_u32 };
        if s_idx + 1 < stage_count {
            let stage_bytes = (rows_m as usize)
                .saturating_mul(cols_n as usize)
                .saturating_mul(out_elem_bytes as usize)
                .max(4096)
                .next_multiple_of(4096);
            if out_smem == scratch_smem {
                max_inter_bytes = max_inter_bytes.max(stage_bytes);
            }
        }
        let in_elem_bytes = (lhs_sh.element_type.bit_size() / 8).clamp(1, 4) as u32;
        let precision = if pack_bf16 && lhs_sh.element_type == ElementType::Bf16 && rhs_sh.element_type == ElementType::Bf16 {
            SiliconMxuPrecisionSchedule::Bf16SinglePass
        } else {
            SiliconMxuPrecisionSchedule::from_bundle(dot_b, lhs_sh.element_type, rhs_sh.element_type)
        };
        stages.push(SiliconGemmStageSpec {
            rows_m,
            cols_n,
            inner_k,
            lhs_smem_word: lhs_smem,
            rhs_smem_word: rhs_smem,
            out_smem_word: out_smem,
            in_elem_bytes,
            out_elem_bytes,
            precision,
            pack_output_bf16: pack_bf16,
        });
    }

    Some((stages, max_inter_bytes))
}

/// Returns `true` when `next_b` is a single-input `F32 -> BF16` cast (`Convert` or 1-op `FusedElementwise`)
/// consuming `dot_output_slot`.
///
/// # Arguments
///
/// * `next_b` - Candidate consumer [`TpuInstructionBundle`].
/// * `dot_output_slot` - Output register slot produced by the preceding `DotGeneralF32`.
fn is_bf16_cast_epilogue_bundle(next_b: &TpuInstructionBundle, dot_output_slot: usize) -> bool {
    if next_b.operand_slots.as_slice() != [dot_output_slot] {
        return false;
    }
    let out_is_bf16 = next_b
        .attrs
        .output_shape
        .as_ref()
        .is_some_and(|s| s.element_type == ElementType::Bf16);
    if !out_is_bf16 {
        return false;
    }
    match next_b.opcode {
        TpuOpCode::Convert => true,
        TpuOpCode::FusedElementwise => next_b
            .attrs
            .fused_dag
            .as_ref()
            .is_some_and(|dag| dag.ops.len() == 1 && dag.ops.first().is_some_and(|op| op.opcode == TpuOpCode::Convert)),
        _ => false,
    }
}
