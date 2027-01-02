//! Full-workload `DeepSea` silicon lowering (`VPU`, `EUP`, `XLU`, `CMEM`, and `MXU` DAGs,
//! `REAL_1_TODO_PLAN.md` §10.1–§10.3).
//!
//! Lowers validated [`CompiledProgram`] instruction bundle DAGs onto `64`-byte (`V5e`, `V5p`, `V6e`, `V7x`)
//! and `51`-byte (`V4`, `V4Lite`) physical `TensorCore` VLIW instruction streams with strip-mined
//! `S0`/`S1` hardware loops, Newton-Raphson `EUP` transcendentals (`DivF32`, `Rsqrt`, `ExpF32`, `Log`,
//! `TanhF32`), `XLU` `[8, 128]` cross-lane transposes, `2:1` `Tiled8x128` `F32 -> BF16` RNE compression,
//! `CMEM` constant DMA, Megacore `CORE_INDEX == 0` writeback gating, and strict fail-fast validation
//! rejecting unlowered or host-callback operations (`DeepseaHardwareIsaEncodeError`).

#![allow(clippy::too_long_first_doc_paragraph)]

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use crate::compiler::CompiledProgram;
use crate::compiler::opcode::{
    FusedMicroInstruction, FusedOperandSource, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::hal::hbm_layout_tiler::should_use_hardware_tiled_8x128_hbm;
use crate::types::{DotOperandCastFoldKind, ElementType, MemoryLayout, Shape, TpuGeneration};

use super::envelope_linker::SiliconBundleBuilder64;
use super::kernel_lowering_pxc::lower_general_dag_pxc51;
use super::lifted_specs::{Silicon64Family, Silicon64Inst};
use super::roofline_mxu::{
    SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, emit_add_const_64, emit_load_smem_ptr_64,
    emit_loop_latch_64, emit_placeholder_branch_64, emit_public_access_64, emit_set_const_u32_64,
    emit_wait_and_reset_sync_64, hbm_smem_to_dma_shift, lower_silicon_gemm_stages,
    patch_forward_branch_target_64, push_nops_64,
};

/// Constructs an infallible static [`Shape`] with default TPU tiled layout.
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

/// Returns `true` when `opcode` is a silicon-verified `32`-bit `F32` elementwise VPU/EUP operation.
const fn is_silicon_f32_elementwise_opcode(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::Identity
            | TpuOpCode::AddF32
            | TpuOpCode::SubF32
            | TpuOpCode::MulF32
            | TpuOpCode::DivF32
            | TpuOpCode::MaxF32
            | TpuOpCode::MinF32
            | TpuOpCode::Clamp
            | TpuOpCode::NegF32
            | TpuOpCode::Abs
            | TpuOpCode::Rsqrt
            | TpuOpCode::ExpF32
            | TpuOpCode::Log
            | TpuOpCode::TanhF32
    )
}

/// Returns `true` when `opcode` is a silicon-verified `32`-bit integer/bitwise VPU operation.
const fn is_silicon_int32_elementwise_opcode(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::AddS32 | TpuOpCode::And | TpuOpCode::Or | TpuOpCode::XorBytes
    )
}

/// Returns `true` when `b` has either no `fused_dag` or a single-micro-op `Convert(F32 -> BF16)`
/// `OutputDotEpilogue` natively handled by `pack_output_bf16` on systolic `MXU` writeback.
///
/// # Arguments
///
/// * `b` - Candidate `DotGeneralF32` [`TpuInstructionBundle`].
pub(super) fn is_pure_bf16_pack_dot_fused_dag(b: &TpuInstructionBundle) -> bool {
    let Some(dag) = b.attrs.fused_dag.as_ref() else {
        return true;
    };
    dag.ops.len() == 1
        && dag
            .ops
            .first()
            .is_some_and(|op| op.opcode == TpuOpCode::Convert)
        && b.attrs
            .output_shape
            .as_ref()
            .is_some_and(|s| s.element_type == ElementType::Bf16)
        && b.operand_slots.len() == 2
}

/// Validates that `bundle` is lowered with bit-exact semantics on physical `DeepSea` silicon.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `pc_idx` - Bundle index within `CompiledProgram::instruction_bundles`.
/// * `bundle` - Candidate [`TpuInstructionBundle`].
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if `bundle` invokes an unsupported or host-offloaded op.
pub fn validate_bundle_supported_on_silicon(
    generation: TpuGeneration,
    pc_idx: usize,
    bundle: &TpuInstructionBundle,
) -> LibTpuResult<()> {
    let reject = |reason: String| -> LibTpuResult<()> {
        Err(LibTpuError::deepsea_hardware_isa_encode_error(
            generation.short_name().to_owned(),
            pc_idx as u64,
            format!("{:?}", bundle.opcode),
            String::from("silicon_lowering"),
            0,
            reason,
        ))
    };

    match bundle.opcode {
        TpuOpCode::OutboundDma
        | TpuOpCode::WaitDma
        | TpuOpCode::SemaphoreSignal
        | TpuOpCode::SemaphoreWait
        | TpuOpCode::AfterAll
        | TpuOpCode::OptimizationBarrier
        | TpuOpCode::Identity
        | TpuOpCode::Reshape
        | TpuOpCode::BitcastConvert
        | TpuOpCode::Transpose
        | TpuOpCode::Convert => Ok(()),
        TpuOpCode::CustomCall => {
            let target = bundle.attrs.custom_call_target.trim();
            let allowed = matches!(
                target,
                "" | "Sharding"
                    | "SPMDShardToFullShape"
                    | "SPMDFullToShardShape"
                    | "xla.sdy.LocalToGlobalShape"
                    | "xla.sdy.GlobalToLocalShape"
            );
            if !allowed {
                return reject(format!(
                    "Unsupported host-only CustomCall target '{target}' on physical {generation} silicon"
                ));
            }
            Ok(())
        }
        TpuOpCode::Constant => {
            if !bundle.attrs.has_constant_payload() {
                return reject(String::from("Constant bundle lacks inline CMEM payload"));
            }
            Ok(())
        }
        TpuOpCode::DotGeneralF32 => {
            if bundle.operand_slots.len() != 2
                || !bundle.attrs.dot_lhs_batch_dims.is_empty()
                || !bundle.attrs.dot_rhs_batch_dims.is_empty()
                || !(bundle.attrs.dot_lhs_contracting_dims.is_empty()
                    || bundle.attrs.dot_lhs_contracting_dims.as_slice() == [1])
                || !(bundle.attrs.dot_rhs_contracting_dims.is_empty()
                    || bundle.attrs.dot_rhs_contracting_dims.as_slice() == [0])
                || bundle.attrs.dual_gemm_backward.is_some()
                || bundle.attrs.ironwood_mx_dot.is_some()
                || !is_pure_bf16_pack_dot_fused_dag(bundle)
                || bundle.attrs.dot_fp8_quantize.any()
                || !matches!(
                    bundle.attrs.lhs_cast_fold,
                    DotOperandCastFoldKind::NoCastFold | DotOperandCastFoldKind::Bf16ToF32Accum
                )
                || !matches!(
                    bundle.attrs.rhs_cast_fold,
                    DotOperandCastFoldKind::NoCastFold | DotOperandCastFoldKind::Bf16ToF32Accum
                )
            {
                return reject(String::from(
                    "Non-standard batched/transposed/epilogue DotGeneralF32 requires host-offloaded call frame",
                ));
            }
            Ok(())
        }
        TpuOpCode::FusedElementwise => {
            let Some(ref dag) = bundle.attrs.fused_dag else {
                return reject(String::from("FusedElementwise bundle missing fused_dag"));
            };
            if dag.ops.is_empty()
                || !dag
                    .ops
                    .iter()
                    .all(|mop| is_silicon_f32_elementwise_opcode(mop.opcode))
            {
                return reject(String::from(
                    "FusedElementwise contains non-F32 or unlowered micro-op for strict silicon execution",
                ));
            }
            Ok(())
        }
        op if is_silicon_f32_elementwise_opcode(op) || is_silicon_int32_elementwise_opcode(op) => {
            Ok(())
        }
        _ => reject(format!(
            "Opcode {:?} is not directly lowered to bare-metal {generation} DeepSea VLIW",
            bundle.opcode
        )),
    }
}

/// Validates operand/output shapes and HBM tile compatibility of `bundle` against `slots`.
#[allow(clippy::too_many_lines)]
fn validate_bundle_shapes_with_slots(
    generation: TpuGeneration,
    pc_idx: usize,
    program: &CompiledProgram,
    bundle: &TpuInstructionBundle,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<()> {
    validate_bundle_supported_on_silicon(generation, pc_idx, bundle)?;
    let reject = |reason: String| -> LibTpuResult<()> {
        Err(LibTpuError::deepsea_hardware_isa_encode_error(
            generation.short_name().to_owned(),
            pc_idx as u64,
            format!("{:?}", bundle.opcode),
            String::from("shape_layout"),
            0,
            reason,
        ))
    };

    if matches!(
        bundle.opcode,
        TpuOpCode::OutboundDma
            | TpuOpCode::WaitDma
            | TpuOpCode::SemaphoreSignal
            | TpuOpCode::SemaphoreWait
            | TpuOpCode::AfterAll
            | TpuOpCode::OptimizationBarrier
    ) {
        return Ok(());
    }

    let out_sh = slots
        .read_slots
        .get(&bundle.output_slot)
        .map(|(_, _, s)| s.clone())
        .or_else(|| bundle.attrs.output_shape.clone())
        .or_else(|| program.output_shapes.first().cloned())
        .unwrap_or_else(|| make_static_shape(ElementType::F32, vec![1]));

    match bundle.opcode {
        TpuOpCode::Constant => {
            if should_use_hardware_tiled_8x128_hbm(&out_sh) {
                return reject(String::from(
                    "Row-major CMEM constant literal cannot directly populate Tiled8x128 2D HBM tensor",
                ));
            }
            Ok(())
        }
        TpuOpCode::DotGeneralF32 => {
            let lhs_sh = bundle
                .operand_slots
                .first()
                .and_then(|s| slots.read_slots.get(s))
                .map(|(_, _, s)| s);
            let rhs_sh = bundle
                .operand_slots
                .get(1)
                .and_then(|s| slots.read_slots.get(s))
                .map(|(_, _, s)| s);
            let (Some(ls), Some(rs)) = (lhs_sh, rhs_sh) else {
                return reject(String::from("DotGeneralF32 missing operand shapes"));
            };
            if ls.dims.len() != 2
                || rs.dims.len() != 2
                || out_sh.dims.len() != 2
                || ls.element_type != rs.element_type
                || !matches!(
                    ls.element_type,
                    ElementType::Bf16
                        | ElementType::F32
                        | ElementType::F8E4M3Fn
                        | ElementType::F8E5M2
                        | ElementType::S8
                )
                || !matches!(
                    out_sh.element_type,
                    ElementType::Bf16 | ElementType::F32 | ElementType::S32
                )
            {
                return reject(String::from("Unsupported DotGeneralF32 rank or dtype combination"));
            }
            let (m, k, n) = extract_2d_mnk(ls, rs, &out_sh);
            if m < 128
                || k < 128
                || n < 128
                || (m % 128) != 0
                || (k % 128) != 0
                || (n % 128) != 0
            {
                return reject(format!(
                    "Unaligned DotGeneralF32 dimensions ({m}x{k}x{n}) require padded host-offload"
                ));
            }
            Ok(())
        }
        TpuOpCode::Identity
        | TpuOpCode::Reshape
        | TpuOpCode::BitcastConvert
        | TpuOpCode::CustomCall => {
            let Some(in_sh) = bundle
                .operand_slots
                .first()
                .and_then(|s| slots.read_slots.get(s))
                .map(|(_, _, s)| s)
            else {
                return reject(String::from("Unary alias/reshape missing input shape"));
            };
            if in_sh.unpadded_byte_size() != out_sh.unpadded_byte_size()
                || should_use_hardware_tiled_8x128_hbm(in_sh)
                    != should_use_hardware_tiled_8x128_hbm(&out_sh)
            {
                return reject(String::from(
                    "Layout-changing Reshape/CustomCall across Tiled8x128 boundary requires untiling",
                ));
            }
            Ok(())
        }
        TpuOpCode::Transpose => {
            let Some(in_sh) = bundle
                .operand_slots
                .first()
                .and_then(|s| slots.read_slots.get(s))
                .map(|(_, _, s)| s)
            else {
                return reject(String::from("Transpose missing input shape"));
            };
            if in_sh.element_type != ElementType::F32
                || out_sh.element_type != ElementType::F32
                || in_sh.dims.as_slice() != [8, 128]
                || out_sh.dims.as_slice() != [128, 8]
                || matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite)
            {
                return reject(String::from(
                    "Multi-tile or non-[8,128] Transpose requires XLU multi-strip scatter",
                ));
            }
            Ok(())
        }
        TpuOpCode::Convert => {
            let Some(in_sh) = bundle
                .operand_slots
                .first()
                .and_then(|s| slots.read_slots.get(s))
                .map(|(_, _, s)| s)
            else {
                return reject(String::from("Convert missing input shape"));
            };
            let same_dtype = in_sh.dims == out_sh.dims && in_sh.element_type == out_sh.element_type;
            let tiled_f32_to_bf16 = in_sh.dims == out_sh.dims
                && should_use_hardware_tiled_8x128_hbm(in_sh)
                && in_sh.element_type == ElementType::F32
                && out_sh.element_type == ElementType::Bf16;
            if !same_dtype && !tiled_f32_to_bf16 {
                return reject(format!(
                    "Convert {:?} -> {:?} on {:?} is not Tiled8x128 F32->BF16",
                    in_sh.element_type, out_sh.element_type, in_sh.dims
                ));
            }
            Ok(())
        }
        op if is_silicon_f32_elementwise_opcode(op) || op == TpuOpCode::FusedElementwise => {
            if out_sh.element_type != ElementType::F32 || bundle.operand_slots.is_empty() {
                return reject(String::from("F32 elementwise bundle requires F32 output and >= 1 input"));
            }
            for &op_slot in &bundle.operand_slots {
                let Some((_, _, in_sh)) = slots.read_slots.get(&op_slot) else {
                    return reject(String::from("Missing F32 operand slot shape"));
                };
                if in_sh.element_type != ElementType::F32 || in_sh.dims != out_sh.dims {
                    return reject(String::from(
                        "Mismatched or broadcasted operand shape in F32 elementwise bundle",
                    ));
                }
            }
            Ok(())
        }
        op if is_silicon_int32_elementwise_opcode(op) => {
            if !matches!(out_sh.element_type, ElementType::S32 | ElementType::U32)
                || bundle.operand_slots.len() != 2
            {
                return reject(String::from("Int32 VPU bundle requires S32/U32 binary operands"));
            }
            for &op_slot in &bundle.operand_slots {
                let Some((_, _, in_sh)) = slots.read_slots.get(&op_slot) else {
                    return reject(String::from("Missing Int32 operand slot shape"));
                };
                if in_sh.element_type != out_sh.element_type || in_sh.dims != out_sh.dims {
                    return reject(String::from("Mismatched Int32 operand shape"));
                }
            }
            Ok(())
        }
        _ => reject(format!("Unsupported opcode {:?}", bundle.opcode)),
    }
}

/// Lowers a general [`CompiledProgram`] DAG into unlinked kernel body VLIW bundles (`64`-B or `51`-B).
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `program` - Compiled program DAG to lower.
/// * `slots` - Allocated [`SiliconDagSlotTable`] mapping slots to SMEM/HBM regions.
///
/// # Errors
///
/// Returns [`LibTpuError::DeepseaHardwareIsaEncodeError`] if any opcode or shape cannot execute
/// directly on bare-metal silicon, or [`LibTpuError`] if bundle encoding fails.
pub fn lower_general_program_dag(
    generation: TpuGeneration,
    tpl: &ContinuationEnvelopeTemplate,
    program: &CompiledProgram,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<Vec<Vec<u8>>> {
    for (idx, b) in program.instruction_bundles.iter().enumerate() {
        validate_bundle_shapes_with_slots(generation, idx, program, b, slots)?;
    }
    if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
        return lower_general_dag_pxc51(tpl, program, slots);
    }
    lower_general_dag_64(generation, tpl, program, slots)
}

/// Lowers a general [`CompiledProgram`] DAG onto `64`-byte `DeepSea` bundles (`V5e`, `V5p`, `V6e`, `V7x`).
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

    for sf in [53_u32, 54, 55, 56, 57] {
        emit_public_access_64(&mut out, family, tpl, sf, true)?;
    }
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

        if b.opcode == TpuOpCode::DotGeneralF32 {
            let stage = build_embedded_gemm_stage(program, b, slots);
            let mxu_bundles = lower_silicon_gemm_stages(generation, tpl, &[stage])?;
            out.extend(mxu_bundles);
            for sf in [53_u32, 54, 55, 56, 57] {
                emit_public_access_64(&mut out, family, tpl, sf, true)?;
            }
            if generation == TpuGeneration::V5p {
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
        let in0_entry = b.operand_slots.first().and_then(|s| slots.read_slots.get(s));
        let in0_smem = in0_entry.map_or(262_107, |&(w, _, _)| w);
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

        // Dedicated `2:1` `Tiled8x128` `F32 -> BF16` 2D tile-row loop (`2 * tile_cols * 128` -> `tile_cols * 128` granules)
        let out_entry = slots.read_slots.get(&b.output_slot);
        let is_2to1_bf16_convert = b.opcode == TpuOpCode::Convert
            && in0_entry.is_some_and(|(_, _, s)| s.element_type == ElementType::F32)
            && out_entry.is_some_and(|(_, _, s)| s.element_type == ElementType::Bf16);
        if is_2to1_bf16_convert {
            let (rows, cols) = out_entry.map_or_else(
                || (16_u32, (dst_bytes / 32).max(128)),
                |(_, _, s)| {
                    let r =
                        u32::try_from(s.dims.first().copied().unwrap_or(16).max(16)).unwrap_or(16);
                    let c = u32::try_from(s.dims.get(1).copied().unwrap_or(128).max(128))
                        .unwrap_or(128);
                    (r, c)
                },
            );
            emit_tiled_f32_to_bf16_convert_64(&mut out, generation, family, tpl, rows, cols)?;
            continue;
        }

        emit_strip_mined_vector_op_64(&mut out, generation, family, tpl, b, arity, dst_bytes)?;
    }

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

    for sf in [53_u32, 54, 55, 56, 57] {
        emit_public_access_64(&mut out, family, tpl, sf, false)?;
    }
    Ok(out)
}

/// Shifts `sregs` left by `4` on `V5e` (`vlc`) to convert `512`-B `SMEM` words into `32`-B DMA granules.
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

/// Emits a 2D `2:1` hardware-looped `Tiled8x128` `F32 -> BF16` RNE conversion across
/// `(bf16_tile_rows = rows / 16, tile_cols = cols / 128)` tiles, pairing `F32` tile-row bands
/// `2 * tr` and `2 * tr + 1` (separated by `tile_cols * 128` `32`-B granules) into `BF16` band `tr`.
#[allow(clippy::too_many_lines)]
fn emit_tiled_f32_to_bf16_convert_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    rows: u32,
    cols: u32,
) -> LibTpuResult<()> {
    let bf16_tile_rows = (rows / 16).max(1);
    let tile_cols = (cols / 128).max(1);
    let row_gran_stride = tile_cols * 128;
    emit_set_const_u32_64(out, family, tpl, 14, 0)?;
    emit_set_const_u32_64(out, family, tpl, 15, 128)?;
    emit_set_const_u32_64(out, family, tpl, 16, 256)?;
    emit_set_const_u32_64(out, family, tpl, 12, 0)?;
    emit_set_const_u32_64(out, family, tpl, 25, bf16_tile_rows)?;
    emit_set_const_u32_64(out, family, tpl, 28, tile_cols)?;
    let outer_pc = out.len();

    {
        let mut bs1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs1.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 1), ("x", 0), ("y", 48)],
        )?;
        out.push(bs1.finish_vec());
        push_nops_64(out, family, tpl, 1);
    }
    emit_add_const_64(out, family, tpl, 1, row_gran_stride)?;
    emit_set_const_u32_64(out, family, tpl, 11, 0)?;
    let inner_pc = out.len();

    let mut d_in0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    d_in0.emit_simple_dma_32b(0, 14, 128, 53, true)?;
    out.push(d_in0.finish_vec());
    let mut d_in1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    d_in1.emit_simple_dma_32b(1, 15, 128, 54, true)?;
    out.push(d_in1.finish_vec());
    emit_wait_and_reset_sync_64(out, family, tpl, 53, 128)?;
    emit_wait_and_reset_sync_64(out, family, tpl, 54, 128)?;

    {
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_imm(0, 8);
        bl.emit_inst(
            Silicon64Inst::Vl0Load,
            14,
            false,
            &[("dest_vreg", 0), ("stride", 0), ("sublane_mask", 0), ("offset", 0)],
        )?;
        bl.emit_inst(
            Silicon64Inst::Vl1Load,
            14,
            false,
            &[("dest_vreg", 1), ("stride", 0), ("sublane_mask", 0), ("offset", 1)],
        )?;
        out.push(bl.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);

    {
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if family == Silicon64Family::Vxc {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", 2), ("x", 0), ("y_src", 0), ("y_vreg", 1)],
            )?;
        } else {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", 2), ("x", 0), ("y_vreg", 1)],
            )?;
        }
        out.push(bp.finish_vec());
    }
    push_nops_64(out, family, tpl, 2);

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

    let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    dc.emit_simple_dma_32b(16, 2, 128, 55, false)?;
    if generation == TpuGeneration::V5p {
        dc.set_dma_predicate(4, true);
        out.push(dc.finish_vec());
        let sk_br = emit_placeholder_branch_64(out, family, tpl, 4, false)?;
        emit_wait_and_reset_sync_64(out, family, tpl, 55, 128)?;
        let after_pc = out.len();
        patch_forward_branch_target_64(out, family, sk_br, after_pc);
    } else {
        out.push(dc.finish_vec());
        emit_wait_and_reset_sync_64(out, family, tpl, 55, 128)?;
    }

    emit_add_const_64(out, family, tpl, 0, 128)?;
    emit_add_const_64(out, family, tpl, 1, 128)?;
    emit_add_const_64(out, family, tpl, 2, 128)?;
    emit_loop_latch_64(out, family, tpl, 11, 28, 2, inner_pc)?;

    {
        let mut b_adv = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_adv.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 0), ("x", 1), ("y", 48)],
        )?;
        out.push(b_adv.finish_vec());
        push_nops_64(out, family, tpl, 1);
    }
    emit_loop_latch_64(out, family, tpl, 12, 25, 3, outer_pc)?;
    Ok(())
}

/// Emits a hardware-looped `[8, 128]` (`4,096`-byte / `128`-granule) strip-mined VPU/EUP/XLU kernel.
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
        let min_hbm_gran = if generation == TpuGeneration::V5e {
            16_u32
        } else {
            1_u32
        };
        let gran = tail_bytes
            .max(4)
            .div_ceil(32)
            .max(1)
            .next_multiple_of(min_hbm_gran);
        emit_single_strip_body_64(out, generation, family, tpl, bundle, arity, gran)?;
    }
    Ok(())
}

/// Emits one `granules_32b` (`1..=128`) DMA-load -> VPU/EUP/XLU compute -> DMA-store strip (`64`-byte ISA).
fn emit_single_strip_body_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    bundle: &TpuInstructionBundle,
    arity: usize,
    granules_32b: u32,
) -> LibTpuResult<()> {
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

    emit_vpu_eup_xlu_compute_64(out, family, tpl, bundle)?;
    push_nops_64(out, family, tpl, 3);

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

    let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    dc.emit_simple_dma_32b(16, 2, granules_32b, 55, false)?;
    if generation == TpuGeneration::V5p {
        dc.set_dma_predicate(4, true);
        out.push(dc.finish_vec());
        let sk_br = emit_placeholder_branch_64(out, family, tpl, 4, false)?;
        emit_wait_and_reset_sync_64(out, family, tpl, 55, granules_32b)?;
        let after_pc = out.len();
        patch_forward_branch_target_64(out, family, sk_br, after_pc);
    } else {
        out.push(dc.finish_vec());
        emit_wait_and_reset_sync_64(out, family, tpl, 55, granules_32b)?;
    }
    Ok(())
}

/// Emits the register-to-register VPU/EUP/XLU micro-sequence computing `v2` from `(v0, v1, v3)` (`64`-byte ISA).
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
    emit_single_opcode_vreg_64(out, family, tpl, bundle.opcode, 2, 0, 1, 3)
}

/// Lowers a register-resident [`FusedMicroInstruction`] sequence (`local_regs` mapped to `v16..v55`, result moved to `v2`).
fn emit_fused_dag_micro_ops_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    ops: &[FusedMicroInstruction],
    output_reg: u16,
) -> LibTpuResult<()> {
    let map_src =
        |out_buf: &mut Vec<Vec<u8>>, src: FusedOperandSource, scratch_v: u64| -> LibTpuResult<u64> {
            match src {
                FusedOperandSource::ExternalInput(0) => Ok(0),
                FusedOperandSource::ExternalInput(1) => Ok(1),
                FusedOperandSource::ExternalInput(_) => Ok(3),
                FusedOperandSource::LocalReg(r) => Ok(16 + (u64::from(r) % 40)),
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
    for mop in ops {
        let vx = map_src(out, mop.src0, 56)?;
        let vy = map_src(out, mop.src1, 57)?;
        let vz = map_src(out, mop.src2, 58)?;
        let vdst = 16 + (u64::from(mop.dst_reg) % 40);
        emit_single_opcode_vreg_64(out, family, tpl, mop.opcode, vdst, vx, vy, vz)?;
        push_nops_64(out, family, tpl, 2);
    }
    let final_v = 16 + (u64::from(output_reg) % 40);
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

/// Emits a `64`-byte ISA VPU/EUP/XLU vector operation `v_dst = opcode(v_x, v_y, v_z)` using scratch `v59..v63`.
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
) -> LibTpuResult<()> {
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    match opcode {
        TpuOpCode::AddF32 => {
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::SubF32 => {
            // DeepSea `Va0F32Sub` (`vector_float_subtract` / `vector_f32_subtract`) computes `dest = y - x`.
            b.emit_inst(
                Silicon64Inst::Va0F32Sub,
                14,
                false,
                &[("dest", v_dst), ("x", v_y), ("y_src", 0), ("y_vreg", v_x)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MulF32 => {
            b.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MaxF32 => {
            b.emit_inst(
                Silicon64Inst::Va0F32Max,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", v_y)],
            )?;
            out.push(b.finish_vec());
        }
        TpuOpCode::MinF32 => {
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
        TpuOpCode::XorBytes => {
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
            // 2-step Newton-Raphson reciprocal refinement: `y_{k+1} = y_k * (2.0 - v_y * y_k)`
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupRcp, 60, v_y)?;
            push_nops_64(out, family, tpl, 2);
            let mut b_two = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_two.set_imm(1, 0x4000);
            b_two.emit_inst(
                Silicon64Inst::Va0Move,
                14,
                false,
                &[("dest", 61), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(b_two.finish_vec());
            push_nops_64(out, family, tpl, 2);
            for _ in 0..2_u8 {
                let mut bm0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bm0.emit_inst(
                    Silicon64Inst::Va0F32Mul,
                    14,
                    false,
                    &[("dest", 59), ("x", v_y), ("y_src", 0), ("y_vreg", 60)],
                )?;
                out.push(bm0.finish_vec());
                push_nops_64(out, family, tpl, 2);
                let mut bs0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bs0.emit_inst(
                    Silicon64Inst::Va0F32Sub,
                    14,
                    false,
                    &[("dest", 59), ("x", 59), ("y_src", 0), ("y_vreg", 61)],
                )?;
                out.push(bs0.finish_vec());
                push_nops_64(out, family, tpl, 2);
                let mut bm1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bm1.emit_inst(
                    Silicon64Inst::Va0F32Mul,
                    14,
                    false,
                    &[("dest", 60), ("x", 60), ("y_src", 0), ("y_vreg", 59)],
                )?;
                out.push(bm1.finish_vec());
                push_nops_64(out, family, tpl, 2);
            }
            let mut b_fin = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_fin.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", v_x), ("y_src", 0), ("y_vreg", 60)],
            )?;
            out.push(b_fin.finish_vec());
        }
        TpuOpCode::Rsqrt => {
            // 1-step Newton-Raphson rsqrt refinement: `y1 = y0 * (1.5 - 0.5 * x * y0 * y0)`
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupRsqrt, 60, v_x)?;
            push_nops_64(out, family, tpl, 2);
            let mut bm0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm0.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", 59), ("x", v_x), ("y_src", 0), ("y_vreg", 60)],
            )?;
            out.push(bm0.finish_vec());
            push_nops_64(out, family, tpl, 2);
            let mut bm1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm1.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", 59), ("x", 59), ("y_src", 0), ("y_vreg", 60)],
            )?;
            out.push(bm1.finish_vec());
            push_nops_64(out, family, tpl, 2);
            let mut bm2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm2.set_imm(1, 0xBF00); // -0.5_f32
            bm2.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", 59), ("x", 59), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(bm2.finish_vec());
            push_nops_64(out, family, tpl, 2);
            let mut ba = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            ba.set_imm(1, 0x3FC0); // 1.5_f32
            ba.emit_inst(
                Silicon64Inst::Va0F32Add,
                14,
                false,
                &[("dest", 59), ("x", 59), ("y_src", 25), ("y_vreg", 0)],
            )?;
            out.push(ba.finish_vec());
            push_nops_64(out, family, tpl, 2);
            let mut b_fin = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_fin.emit_inst(
                Silicon64Inst::Va0F32Mul,
                14,
                false,
                &[("dest", v_dst), ("x", 60), ("y_src", 0), ("y_vreg", 59)],
            )?;
            out.push(b_fin.finish_vec());
        }
        TpuOpCode::ExpF32 => {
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
        TpuOpCode::Log => {
            emit_eup_unary_64(out, family, tpl, Silicon64Inst::Va3EupLog2, 60, v_x)?;
            push_nops_64(out, family, tpl, 2);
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
        TpuOpCode::TanhF32 => {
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

/// Extracts a [`SiliconGemmStageSpec`] for an embedded `DotGeneralF32` bundle.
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
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn extract_2d_mnk(lhs_sh: &Shape, rhs_sh: &Shape, out_sh: &Shape) -> (u32, u32, u32) {
    let m = lhs_sh.dims.first().copied().unwrap_or(1).max(1) as u32;
    let k = lhs_sh.dims.last().copied().unwrap_or(1).max(1) as u32;
    let n = out_sh
        .dims
        .last()
        .or_else(|| rhs_sh.dims.last())
        .copied()
        .unwrap_or(1)
        .max(1) as u32;
    (m, k, n)
}
