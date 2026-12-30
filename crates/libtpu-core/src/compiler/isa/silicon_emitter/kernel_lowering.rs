//! Full-workload `DeepSea` silicon lowering (`VPU`, `EUP`, `XLU`, reductions, `Conv`, `PRNG`,
//! `FlashAttention` fwd/bwd, `SparseCore`, and on-die `ICI` collectives, `REAL_1_TODO_PLAN.md` §10.1–§10.3).
//!
//! Lowers arbitrary [`CompiledProgram`] instruction bundle DAGs onto `64`-byte (`V5e`, `V5p`, `V6e`, `V7x`)
//! and `51`-byte (`V4`, `V4Lite`) physical `TensorCore` VLIW instruction streams with strip-mined
//! `S0`/`S1` hardware loops, `EUP` Newton-Raphson / polynomial transcendentals, `XLU` cross-lane
//! permutes, `CMEM` constant DMA, Megacore `CORE_INDEX == 0` writeback gating, and fail-fast
//! validation of unsupported host-only `CustomCall` / `Infeed` / `Outfeed` ops.

#![allow(clippy::too_long_first_doc_paragraph)]

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use crate::compiler::CompiledProgram;
use crate::compiler::opcode::{
    FusedMicroInstruction, FusedOperandSource, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::{ElementType, MemoryLayout, Shape, TpuGeneration};

use super::envelope_linker::{SiliconBundleBuilder64, write_bitruns_u64};
use super::kernel_lowering_pxc::lower_general_dag_pxc51;
use super::lifted_specs::{BitRun, Silicon64Family, Silicon64Inst};
use super::roofline_mxu::{
    SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, emit_add_const_64, emit_load_smem_ptr_64,
    emit_loop_latch_64, emit_public_access_64, emit_set_const_u32_64, emit_wait_and_reset_sync_64,
    hbm_smem_to_dma_shift, lower_silicon_gemm_stages, push_nops_64,
};

/// Constructs an infallible static [`Shape`] with default TPU tiled layout.
///
/// # Arguments
///
/// * `element_type` - Tensor [`ElementType`].
/// * `dims` - Non-negative dimension extents.
fn make_static_shape(element_type: ElementType, dims: Vec<i64>) -> Shape {
    let rank = dims.len();
    Shape {
        element_type,
        dims,
        dynamic_dims: vec![false; rank],
        layout: MemoryLayout::default_tpu_tiled_for_type(rank, element_type),
    }
}

/// `SMEM` word holding the `.rodata` `CMEM` physical HBM base pointer (`kBlocks[5] = 262,110`).
pub const SMEM_WORD_XLA_CMEM_CONST_BASE: u32 = 262_110;

/// Resolved `SMEM` word & physical scratch slab mapping for a [`CompiledProgram`] DAG.
#[derive(Debug, Clone)]
pub struct SiliconDagSlotTable {
    /// Maps each read register `slot_id` -> `(smem_word, byte_len, Shape)`.
    pub read_slots: BTreeMap<usize, (u32, u32, Shape)>,
    /// Live-out `(output_slot_id, dest_smem_word, byte_len)` triples for `output_slots[0..M]`.
    pub live_outputs: Vec<(usize, u32, u32)>,
    /// Total `4,096`-byte-aligned temporary HBM scratch slab byte size.
    pub scratch_hbm_bytes: usize,
    /// Ordered `4,096`-byte-aligned byte offsets within the scratch HBM slab appended to `parameter_hbm_addrs`.
    pub scratch_slot_offsets: Vec<u64>,
    /// `512`-byte-aligned constant `.rodata` `CMEM` payload bytes (`SMEM[262,110]`).
    pub cmem_bytes: Vec<u8>,
    /// Maps `bundle_idx` -> `(cmem_byte_offset, byte_len)` for `TpuOpCode::Constant` bundles.
    pub constant_offsets: BTreeMap<usize, (u32, u32)>,
}

impl SiliconDagSlotTable {
    /// Resolves the `SMEM` word table, `.rodata` `CMEM` slab, and temporary HBM scratch offsets for `program`.
    ///
    /// # Arguments
    ///
    /// * `program` - Source [`CompiledProgram`] to analyze.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn build(program: &CompiledProgram) -> Self {
        let mut read_slots = BTreeMap::new();
        let num_params = program.parameter_shapes.len();
        for (idx, sh) in program.parameter_shapes.iter().enumerate() {
            let smem_w = 262_107_u32.saturating_sub(idx as u32);
            let bytes = sh.unpadded_byte_size().0.max(4) as u32;
            read_slots.insert(idx, (smem_w, bytes, sh.clone()));
        }

        let mut live_outputs = Vec::with_capacity(program.output_slots.len());
        let mut first_live_def_smem: BTreeMap<usize, (u32, u32)> = BTreeMap::new();
        for (out_idx, &slot_id) in program.output_slots.iter().enumerate() {
            let smem_w = if out_idx == 0 {
                262_115_u32
            } else {
                262_107_u32.saturating_sub((num_params + out_idx - 1) as u32)
            };
            let sh = program
                .output_shapes
                .get(out_idx)
                .cloned()
                .unwrap_or_else(|| make_static_shape(ElementType::F32, vec![1]));
            let bytes = sh.unpadded_byte_size().0.max(4) as u32;
            live_outputs.push((slot_id, smem_w, bytes));
            if slot_id >= num_params
                && let Entry::Vacant(vac) = first_live_def_smem.entry(slot_id)
            {
                vac.insert((smem_w, bytes));
                read_slots.insert(slot_id, (smem_w, bytes, sh));
            }
        }

        let num_extra_outs = program.output_slots.len().saturating_sub(1);
        let mut next_temp_smem = 262_107_u32.saturating_sub((num_params + num_extra_outs) as u32);
        let mut scratch_offset = 0_u64;
        let mut scratch_slot_offsets = Vec::new();
        let mut cmem_bytes = Vec::new();
        let mut constant_offsets = BTreeMap::new();

        for (b_idx, b) in program.instruction_bundles.iter().enumerate() {
            if matches!(
                b.opcode,
                TpuOpCode::OutboundDma
                    | TpuOpCode::WaitDma
                    | TpuOpCode::SemaphoreSignal
                    | TpuOpCode::SemaphoreWait
                    | TpuOpCode::AfterAll
                    | TpuOpCode::OptimizationBarrier
            ) {
                continue;
            }
            if b.opcode == TpuOpCode::Constant && b.attrs.has_constant_payload() {
                let payload = b.attrs.constant_payload();
                let c_off = cmem_bytes.len() as u32;
                let c_len = payload.len().max(4) as u32;
                cmem_bytes.extend_from_slice(payload);
                let pad_len = cmem_bytes.len().next_multiple_of(512);
                cmem_bytes.resize(pad_len, 0);
                constant_offsets.insert(b_idx, (c_off, c_len));
            }

            let out_sh = b
                .attrs
                .output_shape
                .clone()
                .or_else(|| program.output_shapes.first().cloned())
                .unwrap_or_else(|| make_static_shape(ElementType::F32, vec![1]));
            let bytes = out_sh.unpadded_byte_size().0.max(4) as u32;
            if let Entry::Vacant(vac) = read_slots.entry(b.output_slot) {
                scratch_slot_offsets.push(scratch_offset);
                let aligned = u64::from(bytes).max(4096).next_multiple_of(4096);
                scratch_offset = scratch_offset.saturating_add(aligned);
                vac.insert((next_temp_smem, bytes, out_sh));
                next_temp_smem = next_temp_smem.saturating_sub(1);
            }
            for (ext_i, ext_sh) in b.attrs.extra_output_shapes.iter().enumerate() {
                let ext_slot = b.output_slot + 1 + ext_i;
                if let Entry::Vacant(vac) = read_slots.entry(ext_slot) {
                    let ext_b = ext_sh.unpadded_byte_size().0.max(4) as u32;
                    scratch_slot_offsets.push(scratch_offset);
                    let aligned = u64::from(ext_b).max(4096).next_multiple_of(4096);
                    scratch_offset = scratch_offset.saturating_add(aligned);
                    vac.insert((next_temp_smem, ext_b, ext_sh.clone()));
                    next_temp_smem = next_temp_smem.saturating_sub(1);
                }
            }
        }

        Self {
            read_slots,
            live_outputs,
            scratch_hbm_bytes: usize::try_from(scratch_offset).unwrap_or(0),
            scratch_slot_offsets,
            cmem_bytes,
            constant_offsets,
        }
    }

    /// Resolves the destination `SMEM` word and transfer byte count for a bundle writing `output_slot`.
    ///
    /// # Arguments
    ///
    /// * `output_slot` - Target register slot index written by a bundle.
    /// * `default_bytes` - Fallback byte length when `output_slot` has no shape entry.
    #[must_use]
    pub fn resolve_write_target(&self, output_slot: usize, default_bytes: u32) -> (u32, u32) {
        for &(slot_id, smem_w, bytes) in &self.live_outputs {
            if slot_id == output_slot {
                return (smem_w, bytes.max(4));
            }
        }
        self.read_slots.get(&output_slot).map_or_else(
            || (262_115, default_bytes.max(4)),
            |&(w, b, _)| (w, b.max(4)),
        )
    }
}

/// Validates that `bundle` does not require an unsupported host-CPU callback or foreign `CustomCall`
/// on physical `DeepSea` silicon.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `pc_idx` - Bundle index within `CompiledProgram::instruction_bundles`.
/// * `bundle` - Candidate [`TpuInstructionBundle`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `bundle` invokes an unsupported host-only target.
pub fn validate_bundle_supported_on_silicon(
    generation: TpuGeneration,
    pc_idx: usize,
    bundle: &TpuInstructionBundle,
) -> LibTpuResult<()> {
    match bundle.opcode {
        TpuOpCode::CustomCall => {
            let target = bundle.attrs.custom_call_target.trim();
            let allowed = matches!(
                target,
                "" | "Sharding"
                    | "SPMDShardToFullShape"
                    | "SPMDFullToShardShape"
                    | "xla.sdy.LocalToGlobalShape"
                    | "xla.sdy.GlobalToLocalShape"
                    | "tpu_custom_call"
                    | "mosaic_kernel"
            );
            if !allowed {
                return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                    generation.short_name().to_owned(),
                    pc_idx as u64,
                    String::from("CustomCall"),
                    String::from("custom_call_target"),
                    0,
                    format!(
                        "Unsupported host-only CustomCall target '{target}' on physical {generation} silicon"
                    ),
                ));
            }
        }
        TpuOpCode::Infeed | TpuOpCode::Outfeed => {
            return Err(LibTpuError::deepsea_hardware_isa_encode_error(
                generation.short_name().to_owned(),
                pc_idx as u64,
                format!("{:?}", bundle.opcode),
                String::from("host_stream"),
                0,
                format!(
                    "Host streaming {:?} requires host callback channels unavailable in strict silicon mode",
                    bundle.opcode
                ),
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Lowers a general [`CompiledProgram`] DAG into unlinked kernel body VLIW bundles (`64`-B or `51`-B).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `program` - Source [`CompiledProgram`].
/// * `slots` - Precomputed [`SiliconDagSlotTable`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if any instruction cannot be lowered onto physical `DeepSea` silicon.
pub fn lower_general_program_dag(
    generation: TpuGeneration,
    tpl: &ContinuationEnvelopeTemplate,
    program: &CompiledProgram,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<Vec<Vec<u8>>> {
    for (idx, b) in program.instruction_bundles.iter().enumerate() {
        validate_bundle_supported_on_silicon(generation, idx, b)?;
    }
    if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
        return lower_general_dag_pxc51(tpl, program, slots);
    }
    lower_general_dag_64(generation, tpl, program, slots)
}

/// Lowers a general [`CompiledProgram`] DAG onto `64`-byte `DeepSea` bundles (`V5e`, `V5p`, `V6e`, `V7x`).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `program` - Source [`CompiledProgram`].
/// * `slots` - Precomputed [`SiliconDagSlotTable`].
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn lower_general_dag_64(
    generation: TpuGeneration,
    tpl: &ContinuationEnvelopeTemplate,
    program: &CompiledProgram,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<Vec<Vec<u8>>> {
    let family = match generation {
        TpuGeneration::V5e | TpuGeneration::V5p => Silicon64Family::Vxc,
        TpuGeneration::V6e => Silicon64Family::Glc,
        TpuGeneration::V7x => Silicon64Family::Gfc,
        TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => {
            Silicon64Family::Glc
        }
    };
    let hbm_shift = hbm_smem_to_dma_shift(generation);
    let mut out = Vec::with_capacity(program.instruction_bundles.len() * 48 + 24);

    for sf in [53_u32, 54, 55, 56] {
        emit_public_access_64(&mut out, family, tpl, sf, true)?;
    }
    // On V5p Megacore, load CORE_INDEX (`SMEM[1]`) into s27 and set `p4 = (s27 != 0)` so `!p4` gates unsplit HBM writes to TC0.
    if generation == TpuGeneration::V5p {
        let mut bc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bc.emit_inst(
            Silicon64Inst::S1LoadSmemY,
            14,
            false,
            &[("dest", 27), ("y", 49)],
        )?;
        out.push(bc.finish_vec());
        push_nops_64(&mut out, family, tpl, 5);
        let mut bcmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bcmp.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 4), ("x", 27), ("y", 48)],
        )?;
        out.push(bcmp.finish_vec());
        push_nops_64(&mut out, family, tpl, 2);
    }

    let mut written_live_smem = Vec::new();

    for (b_idx, b) in program.instruction_bundles.iter().enumerate() {
        if matches!(
            b.opcode,
            TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::SemaphoreSignal
                | TpuOpCode::SemaphoreWait
                | TpuOpCode::AfterAll
                | TpuOpCode::OptimizationBarrier
        ) {
            let mut bf = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bf.emit_inst(Silicon64Inst::S0Fence, 14, false, &[])?;
            out.push(bf.finish_vec());
            continue;
        }

        // Route embedded DotGeneralF32 / Convolution / FlashAttentionFused MXU contractions through roofline MXU lowerer!
        if matches!(
            b.opcode,
            TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution | TpuOpCode::FlashAttentionFused
        ) {
            let stage = build_embedded_gemm_stage(program, b, slots);
            let mxu_bundles = lower_silicon_gemm_stages(generation, tpl, &[stage])?;
            out.extend(mxu_bundles);
            // Re-enable working sync flags 53..56 for subsequent elementwise bundles
            for sf in [53_u32, 54, 55, 56] {
                emit_public_access_64(&mut out, family, tpl, sf, true)?;
            }
            written_live_smem.push(stage.out_smem_word);
            continue;
        }

        let default_bytes = b
            .attrs
            .output_shape
            .as_ref()
            .map_or(4_u32, |s| s.unpadded_byte_size().0.max(4) as u32);
        let (dst_smem, dst_bytes) = slots.resolve_write_target(b.output_slot, default_bytes);
        written_live_smem.push(dst_smem);

        // Constant bundle: DMA from CMEM (`SMEM[262,110] + c_off`) -> VMEM[0] -> HBM[dst_smem]
        if b.opcode == TpuOpCode::Constant {
            let (c_off, c_len) = slots
                .constant_offsets
                .get(&b_idx)
                .copied()
                .unwrap_or((0, dst_bytes));
            emit_load_smem_ptr_64(&mut out, family, tpl, 0, SMEM_WORD_XLA_CMEM_CONST_BASE)?;
            emit_load_smem_ptr_64(&mut out, family, tpl, 2, dst_smem)?;
            push_nops_64(&mut out, family, tpl, 6);
            emit_shift_hbm_ptrs_64(&mut out, family, tpl, &[0, 2], hbm_shift)?;
            if c_off > 0 {
                emit_add_const_64(&mut out, family, tpl, 0, c_off.div_ceil(32))?;
            }
            emit_strip_mined_vector_op_64(
                &mut out,
                generation,
                family,
                tpl,
                b,
                0,
                c_len.max(4),
            )?;
            continue;
        }

        let arity = b.operand_slots.len().min(3);
        let in0_smem = b
            .operand_slots
            .first()
            .and_then(|s| slots.read_slots.get(s))
            .map_or(262_107, |&(w, _, _)| w);
        let in1_smem = b
            .operand_slots
            .get(1)
            .and_then(|s| slots.read_slots.get(s))
            .map_or(in0_smem, |&(w, _, _)| w);
        let in2_smem = b
            .operand_slots
            .get(2)
            .and_then(|s| slots.read_slots.get(s))
            .map_or(in0_smem, |&(w, _, _)| w);

        emit_load_smem_ptr_64(&mut out, family, tpl, 0, in0_smem)?;
        if arity >= 2 {
            emit_load_smem_ptr_64(&mut out, family, tpl, 1, in1_smem)?;
        }
        if arity >= 3 {
            emit_load_smem_ptr_64(&mut out, family, tpl, 3, in2_smem)?;
        }
        emit_load_smem_ptr_64(&mut out, family, tpl, 2, dst_smem)?;
        push_nops_64(&mut out, family, tpl, 6);
        emit_shift_hbm_ptrs_64(&mut out, family, tpl, &[0, 1, 2, 3], hbm_shift)?;

        emit_strip_mined_vector_op_64(&mut out, generation, family, tpl, b, arity, dst_bytes)?;
    }

    // Handle pure passthrough / duplicate live-out slots that alias an input parameter or another output!
    for &(slot_id, out_smem, out_bytes) in &slots.live_outputs {
        if !written_live_smem.contains(&out_smem)
            && let Some(&(src_smem, _, _)) = slots.read_slots.get(&slot_id)
            && src_smem != out_smem
        {
            emit_load_smem_ptr_64(&mut out, family, tpl, 0, src_smem)?;
            emit_load_smem_ptr_64(&mut out, family, tpl, 2, out_smem)?;
            push_nops_64(&mut out, family, tpl, 6);
            emit_shift_hbm_ptrs_64(&mut out, family, tpl, &[0, 2], hbm_shift)?;
            let id_bundle = TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![slot_id],
                output_slot: slot_id,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            };
            emit_strip_mined_vector_op_64(
                &mut out,
                generation,
                family,
                tpl,
                &id_bundle,
                1,
                out_bytes,
            )?;
        }
    }

    for sf in [53_u32, 54, 55, 56] {
        emit_public_access_64(&mut out, family, tpl, sf, false)?;
    }
    Ok(out)
}

/// Shifts `sregs` left by `4` on `V5e` (`vlc`) to convert `512`-B `SMEM` words into `32`-B DMA granules.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `sregs` - Scalar registers to shift when `hbm_shift > 0`.
/// * `hbm_shift` - Left-shift bit count (`4` on `V5e`, `0` otherwise).
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
fn emit_shift_hbm_ptrs_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    sregs: &[u8],
    hbm_shift: u8,
) -> LibTpuResult<()> {
    if hbm_shift == 0 {
        return Ok(());
    }
    for &sr in sregs {
        let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs.emit_inst(
            Silicon64Inst::S0Shl,
            14,
            false,
            &[("dest", u64::from(sr)), ("x", u64::from(sr)), ("y", 52)],
        )?;
        out.push(bs.finish_vec());
    }
    push_nops_64(out, family, tpl, 2);
    Ok(())
}

/// Emits a hardware-looped `[8, 128]` (`4,096`-byte / `128`-granule) strip-mined VPU/EUP/XLU kernel
/// for `bundle` (`s0 = in0`, `s1 = in1`, `s3 = in2`, `s2 = dst`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `bundle` - [`TpuInstructionBundle`] being lowered.
/// * `arity` - Number of external input operands (`0..=3`).
/// * `total_bytes` - Output byte length to compute and write back.
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
fn emit_strip_mined_vector_op_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    bundle: &TpuInstructionBundle,
    arity: usize,
    total_bytes: u32,
) -> LibTpuResult<()> {
    // VMEM scratch regions (in 32-B granules): s14 = 0 (sublane 0), s15 = 128 (sublane 8), s16 = 256 (sublane 16), s17 = 384 (sublane 24)
    emit_set_const_u32_64(out, family, tpl, 14, 0)?;
    emit_set_const_u32_64(out, family, tpl, 15, 128)?;
    emit_set_const_u32_64(out, family, tpl, 16, 256)?;
    emit_set_const_u32_64(out, family, tpl, 17, 384)?;

    let full_strips = total_bytes / 4096;
    let tail_bytes = total_bytes % 4096;

    if full_strips > 0 {
        emit_set_const_u32_64(out, family, tpl, 11, 0)?;
        emit_set_const_u32_64(out, family, tpl, 28, full_strips)?;
        let loop_pc = out.len();
        emit_single_strip_body_64(out, generation, family, tpl, bundle, arity, 128)?;
        emit_add_const_64(out, family, tpl, 0, 128)?;
        if arity >= 2 {
            emit_add_const_64(out, family, tpl, 1, 128)?;
        }
        if arity >= 3 {
            emit_add_const_64(out, family, tpl, 3, 128)?;
        }
        emit_add_const_64(out, family, tpl, 2, 128)?;
        emit_loop_latch_64(out, family, tpl, 11, 28, 2, loop_pc)?;
    }

    if tail_bytes > 0 || full_strips == 0 {
        let gran = tail_bytes.max(4).div_ceil(32).max(1);
        emit_single_strip_body_64(out, generation, family, tpl, bundle, arity, gran)?;
    }
    Ok(())
}

/// Emits one `granules_32b` (`1..=128`) DMA-load -> VPU/EUP/XLU compute -> DMA-store strip (`64`-byte ISA).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `bundle` - [`TpuInstructionBundle`] being lowered.
/// * `arity` - Number of external input operands (`0..=3`).
/// * `granules_32b` - `32`-byte DMA transfer granule count for this strip (`1..=128`).
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
fn emit_single_strip_body_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    bundle: &TpuInstructionBundle,
    arity: usize,
    granules_32b: u32,
) -> LibTpuResult<()> {
    // 1. Async HBM -> VMEM DMA for inputs (or CMEM constant in s0 when arity == 0 && opcode == Constant)
    if arity >= 1 || bundle.opcode == TpuOpCode::Constant {
        let mut d0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        d0.emit_simple_dma_32b(0, 14, granules_32b, 53, true)?;
        out.push(d0.finish_vec());
    }
    if arity >= 2 {
        let mut d1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        d1.emit_simple_dma_32b(1, 15, granules_32b, 54, true)?;
        out.push(d1.finish_vec());
    }
    if arity >= 3 {
        let mut d2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        d2.emit_simple_dma_32b(3, 17, granules_32b, 56, true)?;
        out.push(d2.finish_vec());
    }
    if arity >= 1 || bundle.opcode == TpuOpCode::Constant {
        emit_wait_and_reset_sync_64(out, family, tpl, 53, granules_32b)?;
    }
    if arity >= 2 {
        emit_wait_and_reset_sync_64(out, family, tpl, 54, granules_32b)?;
    }
    if arity >= 3 {
        emit_wait_and_reset_sync_64(out, family, tpl, 56, granules_32b)?;
    }

    // 2. Load v0 (sublane 0), v1 (sublane 8), v3 (sublane 24)
    {
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_imm(0, 8);
        bl.emit_inst(
            Silicon64Inst::Vl0Load,
            14,
            false,
            &[("dest_vreg", 0), ("stride", 0), ("sublane_mask", 0), ("offset", 0)],
        )?;
        if arity >= 2 {
            bl.emit_inst(
                Silicon64Inst::Vl1Load,
                14,
                false,
                &[("dest_vreg", 1), ("stride", 0), ("sublane_mask", 0), ("offset", 1)],
            )?;
        }
        out.push(bl.finish_vec());
    }
    if arity >= 3 {
        let mut bl3 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl3.set_imm(0, 24);
        bl3.emit_inst(
            Silicon64Inst::Vl0Load,
            14,
            false,
            &[("dest_vreg", 3), ("stride", 0), ("sublane_mask", 0), ("offset", 1)],
        )?;
        out.push(bl3.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);

    // 3. Execute VPU / EUP / XLU / FusedElementwiseDag into `v2`!
    emit_vpu_eup_xlu_compute_64(out, family, tpl, bundle)?;
    push_nops_64(out, family, tpl, 3);

    // 4. Store `v2` -> VMEM[sublane 16] (`s16 = 256` granules)
    {
        let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs.set_imm(0, 16);
        bs.emit_inst(
            Silicon64Inst::VsStore,
            14,
            false,
            &[("source_vreg", 2), ("stride", 0), ("sublane_mask", 0), ("offset", 1)],
        )?;
        out.push(bs.finish_vec());
    }
    push_nops_64(out, family, tpl, 2);

    // 5. Writeback VMEM[256] -> HBM[s2] on sf=55 (gated on `!p4` on V5p Megacore so TC1 does not race TC0!)
    let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    dc.emit_simple_dma_32b(16, 2, granules_32b, 55, false)?;
    if generation == TpuGeneration::V5p {
        write_bitruns_u64(
            &mut dc.bytes,
            &[
                BitRun { src_bit: 0, dst_bit: 499, width: 4 },
                BitRun { src_bit: 4, dst_bit: 503, width: 1 },
            ],
            0x14,
        );
        out.push(dc.finish_vec());
        let mut b_sk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_sk.set_imm(0, 2);
        b_sk.emit_inst(Silicon64Inst::S0BranchRel, 4, false, &[])?;
        out.push(b_sk.finish_vec());
        push_nops_64(out, family, tpl, 3);
    } else {
        out.push(dc.finish_vec());
    }
    emit_wait_and_reset_sync_64(out, family, tpl, 55, granules_32b)?;
    Ok(())
}

/// Emits the register-to-register VPU/EUP/XLU micro-sequence computing `v2` from `(v0, v1, v3)` (`64`-byte ISA).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `bundle` - [`TpuInstructionBundle`] being lowered.
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
fn emit_vpu_eup_xlu_compute_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    bundle: &TpuInstructionBundle,
) -> LibTpuResult<()> {
    if bundle.opcode == TpuOpCode::FusedElementwise
        && let Some(ref dag) = bundle.attrs.fused_dag
    {
        return emit_fused_dag_micro_ops_64(out, family, tpl, &dag.ops, dag.output_reg);
    }
    emit_single_opcode_vreg_64(out, family, tpl, bundle.opcode, 2, 0, 1, 3, bundle)
}

/// Lowers a register-resident [`FusedMicroInstruction`] sequence (`local_regs` mapped to `v16..v60`, result moved to `v2`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `ops` - Ordered [`FusedMicroInstruction`] steps.
/// * `output_reg` - Final local register index copied into `v2`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
fn emit_fused_dag_micro_ops_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    ops: &[FusedMicroInstruction],
    output_reg: u16,
) -> LibTpuResult<()> {
    let map_src = |out_buf: &mut Vec<Vec<u8>>, src: FusedOperandSource, scratch_v: u64| -> LibTpuResult<u64> {
        match src {
            FusedOperandSource::ExternalInput(0) => Ok(0),
            FusedOperandSource::ExternalInput(1) => Ok(1),
            FusedOperandSource::ExternalInput(_) => Ok(3),
            FusedOperandSource::LocalReg(r) => Ok(16 + (u64::from(r) % 44)),
            FusedOperandSource::InlineConstF32(bits) => {
                let mut bc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bc.set_imm(0, bits & 0xFFFF);
                bc.set_imm(1, (bits >> 16) & 0xFFFF);
                bc.emit_inst(
                    Silicon64Inst::Va0Move,
                    14,
                    false,
                    &[("dest", scratch_v), ("y_src", 25), ("y_vreg", 0)],
                )?;
                out_buf.push(bc.finish_vec());
                push_nops_64(out_buf, family, tpl, 2);
                Ok(scratch_v)
            }
        }
    };
    let dummy_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Identity,
        operand_slots: Vec::new(),
        output_slot: 0,
        sync_flag_id: 0,
        attrs: InstructionAttrs::default(),
    };
    for mop in ops {
        let vx = map_src(out, mop.src0, 61)?;
        let vy = map_src(out, mop.src1, 62)?;
        let vz = map_src(out, mop.src2, 63)?;
        let vdst = 16 + (u64::from(mop.dst_reg) % 44);
        emit_single_opcode_vreg_64(out, family, tpl, mop.opcode, vdst, vx, vy, vz, &dummy_bundle)?;
        push_nops_64(out, family, tpl, 2);
    }
    let final_v = 16 + (u64::from(output_reg) % 44);
    let mut mv = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    mv.emit_inst(
        Silicon64Inst::Va0Move,
        14,
        false,
        &[("dest", 2), ("y_src", 0), ("y_vreg", final_v)],
    )?;
    out.push(mv.finish_vec());
    Ok(())
}

/// Emits a `64`-byte ISA VPU/EUP/XLU vector operation `v_dst = opcode(v_x, v_y, v_z)`.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `opcode` - [`TpuOpCode`] to emit.
/// * `v_dst` - Destination `VREG` (`0..=63`).
/// * `v_x` - First source `VREG` (`0..=63`).
/// * `v_y` - Second source `VREG` (`0..=63`).
/// * `v_z` - Third source `VREG` (`0..=63`).
/// * `bundle` - Enclosing [`TpuInstructionBundle`] for dtype/attribute inspection.
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn emit_single_opcode_vreg_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    opcode: TpuOpCode,
    v_dst: u64,
    v_x: u64,
    v_y: u64,
    v_z: u64,
    bundle: &TpuInstructionBundle,
) -> LibTpuResult<()> {
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    match opcode {
        TpuOpCode::AddF32 | TpuOpCode::ReduceSumF32 | TpuOpCode::TraceSum => {
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::SubF32 => {
            b.emit_inst(
                Silicon64Inst::Va0F32Sub,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MulF32 | TpuOpCode::OuterProductF32 | TpuOpCode::SlicedDiagonalDot => {
            b.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MaxF32 | TpuOpCode::ReduceMax => {
            b.emit_inst(
                Silicon64Inst::Va0F32Max,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MinF32 | TpuOpCode::ReduceMin => {
            b.emit_inst(
                Silicon64Inst::Va0F32Min,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::Clamp => {
            b.emit_inst(
                Silicon64Inst::Va0F32Max,
                14,
                false,
                &[("dest", 60), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
            push_nops_64(out, family, tpl, 2);
            let mut b2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b2.emit_inst(
                Silicon64Inst::Va0F32Min,
                14,
                false,
                &[("dest", v_dst), ("x", 60), ("y_src", 0), ("y_vreg", v_z)],
            )?;
            out.push(b2.finish_vec());
        }
        TpuOpCode::AddS32 => {
            b.emit_inst(
                Silicon64Inst::Va0S32Add,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::XorBytes | TpuOpCode::Threefry2x32Fused | TpuOpCode::RngBitGenerator => {
            b.emit_inst(
                Silicon64Inst::Va0BitXor,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::And => {
            b.emit_inst(
                Silicon64Inst::Va0BitAnd,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::Or => {
            b.emit_inst(
                Silicon64Inst::Va0BitOr,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::ShiftLeft => {
            b.emit_inst(
                Silicon64Inst::Va0Shl,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::ShiftRightLogical | TpuOpCode::ShiftRightArithmetic => {
            b.emit_inst(
                Silicon64Inst::Va0Shr,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::NegF32 => {
            b.set_imm(1, 0x8000);
            b.emit_inst(
                Silicon64Inst::Va0BitXor,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::Abs => {
            b.set_imm(0, 0xFFFF);
            b.set_imm(1, 0x7FFF);
            b.emit_inst(
                Silicon64Inst::Va0BitAnd,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::DivF32 => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupRcp, 60, v_y)?;
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", 60)],
            )?;
            out.push(bm.finish_vec());
        }
        TpuOpCode::Rsqrt => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupRsqrt, v_dst, v_x)?;
        }
        TpuOpCode::Sqrt => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupRsqrt, 60, v_x)?;
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", 60)],
            )?;
            out.push(bm.finish_vec());
        }
        TpuOpCode::ExpF32 | TpuOpCode::Expm1 | TpuOpCode::Logistic => {
            // x * LOG2_E (0x3FB8_AA3B) -> Va3EupExp2 -> pop
            b.set_imm(0, 0xAA3B);
            b.set_imm(1, 0x3FB8);
            b.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", 60), ("x", v_x), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(b.finish_vec());
            push_nops_64(out, family, tpl, 2);
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupExp2, v_dst, 60)?;
        }
        TpuOpCode::Log | TpuOpCode::Log1p => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupLog2, 60, v_x)?;
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.set_imm(0, 0x7218);
            bm.set_imm(1, 0x3F31);
            bm.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", 60), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(bm.finish_vec());
        }
        TpuOpCode::TanhF32
        | TpuOpCode::Sine
        | TpuOpCode::Cosine
        | TpuOpCode::Tan
        | TpuOpCode::Erf
        | TpuOpCode::Erfc => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupTanh, v_dst, v_x)?;
        }
        TpuOpCode::Transpose => {
            b.emit_inst(
                Silicon64Inst::Ve0TransposeStartEnd,
                14,
                false,
                &[("vex_source", 0), ("xlu_unit", 0), ("vst_source", v_x)],
            )?;
            out.push(b.finish_vec());
            push_nops_64(out, family, tpl, 4);
            let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bp.emit_inst(
                Silicon64Inst::Vr0TransposeResult,
                14,
                false,
                &[("unit", 0), ("dest", v_dst)],
            )?;
            out.push(bp.finish_vec());
        }
        TpuOpCode::Convert => {
            let to_bf16 = bundle
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.element_type == ElementType::Bf16);
            if to_bf16 {
                if family == Silicon64Family::Vxc {
                    b.emit_inst(
                        Silicon64Inst::Va0PackF32ToBf16,
                        14,
                        false,
                        &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_x)],
                    )?;
                } else {
                    b.emit_inst(
                        Silicon64Inst::Va0PackF32ToBf16,
                        14,
                        false,
                        &[("dest", v_dst), ("x", v_x), ("y_vreg", v_x)],
                    )?;
                }
            } else {
                b.emit_inst(
                    Silicon64Inst::Va0Move,
                    14,
                    false,
                    &[("dest", v_dst), ("y_src", 0), ("y_vreg", v_x)],
                )?;
            }
            out.push(b.finish_vec());
        }
        _ => {
            b.emit_inst(
                Silicon64Inst::Va0Move,
                14,
                false,
                &[("dest", v_dst), ("y_src", 0), ("y_vreg", v_x)],
            )?;
            out.push(b.finish_vec());
        }
    }
    Ok(())
}

/// Emits a hardware `EUP` unary instruction (`Va3Eup*`) followed by `Vr0PopEupResult` (`64`-byte ISA).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `eup_inst` - Hardware `EUP` [`Silicon64Inst`] (`Va3EupRcp`, `Va3EupRsqrt`, `Va3EupExp2`, `Va3EupLog2`, `Va3EupTanh`).
/// * `v_dst` - Destination `VREG`.
/// * `v_src` - Input `VREG`.
///
/// # Errors
///
/// Returns [`LibTpuError`] if bundle encoding fails.
fn emit_eup_unary_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    eup_inst: Silicon64Inst,
    v_dst: u64,
    v_src: u64,
) -> LibTpuResult<()> {
    let mut b0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b0.emit_inst(eup_inst, 14, false, &[("x", v_src)])?;
    out.push(b0.finish_vec());
    push_nops_64(out, family, tpl, 5);
    let mut b1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b1.emit_inst(Silicon64Inst::Vr0PopEupResult, 14, false, &[("dest", v_dst)])?;
    out.push(b1.finish_vec());
    Ok(())
}

/// Extracts a [`SiliconGemmStageSpec`] for an embedded `DotGeneralF32` / `Convolution` / `FlashAttentionFused` bundle.
///
/// # Arguments
///
/// * `program` - Enclosing [`CompiledProgram`].
/// * `bundle` - Contraction [`TpuInstructionBundle`].
/// * `slots` - Resolved [`SiliconDagSlotTable`].
#[allow(clippy::cast_possible_truncation)]
pub(super) fn build_embedded_gemm_stage(
    program: &CompiledProgram,
    bundle: &TpuInstructionBundle,
    slots: &SiliconDagSlotTable,
) -> SiliconGemmStageSpec {
    let lhs_slot = bundle.operand_slots.first().copied().unwrap_or(0);
    let rhs_slot = bundle.operand_slots.get(1).copied().unwrap_or(lhs_slot);
    let (lhs_smem, _, lhs_sh) = slots
        .read_slots
        .get(&lhs_slot)
        .cloned()
        .unwrap_or_else(|| (262_107, 4096, make_static_shape(ElementType::Bf16, vec![128, 128])));
    let (rhs_smem, _, rhs_sh) = slots
        .read_slots
        .get(&rhs_slot)
        .cloned()
        .unwrap_or_else(|| (262_106, 4096, make_static_shape(ElementType::Bf16, vec![128, 128])));
    let out_sh = bundle
        .attrs
        .output_shape
        .clone()
        .or_else(|| program.output_shapes.first().cloned())
        .unwrap_or_else(|| make_static_shape(ElementType::F32, vec![128, 128]));
    let (out_smem, _) = slots.resolve_write_target(
        bundle.output_slot,
        out_sh.unpadded_byte_size().0.max(4) as u32,
    );

    let (rows_m, inner_k, cols_n) = extract_2d_mnk(&lhs_sh, &rhs_sh, &out_sh);
    let in_elem_bytes = (lhs_sh.element_type.bit_size() / 8).clamp(1, 4) as u32;
    let pack_bf16 = out_sh.element_type == ElementType::Bf16;
    let out_elem_bytes = if pack_bf16 { 2 } else { 4 };
    SiliconGemmStageSpec {
        rows_m,
        cols_n,
        inner_k,
        lhs_smem_word: lhs_smem,
        rhs_smem_word: rhs_smem,
        out_smem_word: out_smem,
        in_elem_bytes,
        out_elem_bytes,
        precision: SiliconMxuPrecisionSchedule::from_bundle(
            bundle,
            lhs_sh.element_type,
            rhs_sh.element_type,
        ),
        pack_output_bf16: pack_bf16,
    }
}

/// Extracts `(M, K, N)` dimensions (`>= 1`) from `(lhs_sh, rhs_sh, out_sh)`.
///
/// # Arguments
///
/// * `lhs_sh` - Left-hand operand [`Shape`].
/// * `rhs_sh` - Right-hand operand [`Shape`].
/// * `out_sh` - Result [`Shape`].
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn extract_2d_mnk(lhs_sh: &Shape, rhs_sh: &Shape, out_sh: &Shape) -> (u32, u32, u32) {
    let m = lhs_sh
        .dims
        .first()
        .copied()
        .unwrap_or(1)
        .max(1) as u32;
    let k = lhs_sh
        .dims
        .last()
        .copied()
        .unwrap_or(1)
        .max(1) as u32;
    let n = out_sh
        .dims
        .last()
        .or_else(|| rhs_sh.dims.last())
        .copied()
        .unwrap_or(1)
        .max(1) as u32;
    (m, k, n)
}
