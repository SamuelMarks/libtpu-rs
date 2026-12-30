//! `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) general `VPU` / `EUP` / `CMEM` / `MXU`
//! DAG silicon lowering (`crates/libtpu-core/src/compiler/isa/silicon_emitter/kernel_lowering_pxc.rs`).

use crate::compiler::CompiledProgram;
use crate::compiler::opcode::TpuOpCode;
use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::TpuGeneration;

use super::envelope_linker::{PxcBundleBuilder51, write_bitruns_u64};
use super::kernel_lowering::{
    SMEM_WORD_XLA_CMEM_CONST_BASE, SiliconDagSlotTable, build_embedded_gemm_stage,
};
use super::lifted_specs::{PxcInst, PxcSlot, pxc_slot_pred_runs};
use super::roofline_mxu::{lower_silicon_gemm_stages, push_nops_51};
use super::roofline_mxu_pxc::{emit_pxc_loop_latch, emit_pxc_set_const_u32};

/// Lowers a general [`CompiledProgram`] DAG onto `51`-byte `Pufferfish` (`TPU v4` / `v4lite`) bundles.
///
/// # Arguments
///
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `program` - Source [`CompiledProgram`].
/// * `slots` - Precomputed [`SiliconDagSlotTable`].
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub(super) fn lower_general_dag_pxc51(
    tpl: &ContinuationEnvelopeTemplate,
    program: &CompiledProgram,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(program.instruction_bundles.len() * 44 + 20);
    for sf in [53_u64, 54, 55] {
        let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bp.emit_inst(
            PxcInst::PxcMiscPublicAccess,
            15,
            &[("sync_flag_number", 4), ("imm2", sf), ("operand", 0)],
        )?;
        out.push(bp.finish_vec());
    }
    {
        let mut bc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bc.emit_inst(PxcInst::PxcS1LoadSmem, 15, &[("address", 49), ("dest", 21)])?;
        out.push(bc.finish_vec());
        push_nops_51(&mut out, tpl, 4);
        let mut beq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        beq.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", 21), ("sy", 48), ("dest", 4)],
        )?;
        out.push(beq.finish_vec());
        push_nops_51(&mut out, tpl, 2);
    }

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
            let mut bf = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bf.emit_inst(PxcInst::PxcS0Fence, 15, &[])?;
            out.push(bf.finish_vec());
            continue;
        }
        if matches!(
            b.opcode,
            TpuOpCode::DotGeneralF32 | TpuOpCode::Convolution | TpuOpCode::FlashAttentionFused
        ) {
            let stage = build_embedded_gemm_stage(program, b, slots);
            let mxu = lower_silicon_gemm_stages(TpuGeneration::V4, tpl, &[stage])?;
            out.extend(mxu);
            for sf in [53_u64, 54, 55] {
                let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                bp.emit_inst(
                    PxcInst::PxcMiscPublicAccess,
                    15,
                    &[("sync_flag_number", 4), ("imm2", sf), ("operand", 0)],
                )?;
                out.push(bp.finish_vec());
            }
            continue;
        }

        let default_bytes = b
            .attrs
            .output_shape
            .as_ref()
            .map_or(4_u32, |s| s.unpadded_byte_size().0.max(4) as u32);
        let (dst_smem, dst_bytes) = slots.resolve_write_target(b.output_slot, default_bytes);
        let in0_smem = if b.opcode == TpuOpCode::Constant {
            SMEM_WORD_XLA_CMEM_CONST_BASE
        } else {
            b.operand_slots
                .first()
                .and_then(|s| slots.read_slots.get(s))
                .map_or(262_107, |&(w, _, _)| w)
        };
        let in1_smem = b
            .operand_slots
            .get(1)
            .and_then(|s| slots.read_slots.get(s))
            .map_or(in0_smem, |&(w, _, _)| w);

        for (s_dst, smem_w) in [(0_u64, in0_smem), (1, in1_smem), (2, dst_smem)] {
            let mut bl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bl.emit_inst(
                PxcInst::PxcS1LoadSmem,
                15,
                &[
                    ("address", 44),
                    ("dest", s_dst),
                    ("imm0", u64::from(smem_w & 0xFFFF)),
                    ("imm1", u64::from((smem_w >> 16) & 0xFFFF)),
                ],
            )?;
            out.push(bl.finish_vec());
        }
        push_nops_51(&mut out, tpl, 5);

        if b.opcode == TpuOpCode::Constant
            && let Some(&(c_off, _)) = slots.constant_offsets.get(&b_idx)
            && c_off > 0
        {
            emit_pxc_set_const_u32(&mut out, tpl, 22, c_off / 512)?;
            let mut ba = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            ba.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 22), ("dest", 0)])?;
            out.push(ba.finish_vec());
        }

        emit_pxc_set_const_u32(&mut out, tpl, 14, 0)?;
        emit_pxc_set_const_u32(&mut out, tpl, 15, 8)?;
        emit_pxc_set_const_u32(&mut out, tpl, 16, 16)?;
        emit_pxc_set_const_u32(&mut out, tpl, 29, 8)?;

        let full_strips = dst_bytes / 4096;
        let tail_bytes = dst_bytes % 4096;
        let arity = b.operand_slots.len().min(2);

        if full_strips > 0 {
            emit_pxc_set_const_u32(&mut out, tpl, 11, 0)?;
            emit_pxc_set_const_u32(&mut out, tpl, 28, full_strips)?;
            let loop_pc = out.len();
            emit_pxc_single_strip(&mut out, tpl, b.opcode, arity, 8)?;
            let mut adv0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            adv0.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 29), ("dest", 0)])?;
            adv0.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 2), ("sy", 29), ("dest", 2)])?;
            out.push(adv0.finish_vec());
            if arity >= 2 {
                let mut adv1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                adv1.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 29), ("dest", 1)])?;
                out.push(adv1.finish_vec());
            }
            emit_pxc_loop_latch(&mut out, tpl, 11, 28, 1, loop_pc)?;
        }
        if tail_bytes > 0 || full_strips == 0 {
            let units = tail_bytes.max(4).div_ceil(512).clamp(1, 8) as u16;
            emit_pxc_single_strip(&mut out, tpl, b.opcode, arity, units)?;
        }
    }

    for sf in [53_u64, 54, 55] {
        let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bp.emit_inst(
            PxcInst::PxcMiscPublicAccess,
            15,
            &[("sync_flag_number", 5), ("operand", 4), ("imm2", 1), ("imm3", sf)],
        )?;
        out.push(bp.finish_vec());
    }
    Ok(out)
}

/// Emits one `units_512b` (`1..=8`) DMA -> VPU/EUP -> DMA strip on `Pufferfish` (`v4`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `opcode` - [`TpuOpCode`] to execute.
/// * `arity` - Number of external inputs (`0..=2`).
/// * `units_512b` - `512`-byte DMA transfer count (`1..=8`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
fn emit_pxc_single_strip(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    opcode: TpuOpCode,
    arity: usize,
    units_512b: u16,
) -> LibTpuResult<()> {
    let mut d0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    d0.emit_simple_dma_512b(0, 14, units_512b, 53, true)?;
    out.push(d0.finish_vec());
    if arity >= 2 {
        let mut d1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        d1.emit_simple_dma_512b(1, 15, units_512b, 54, true)?;
        out.push(d1.finish_vec());
    }
    for sf in if arity >= 2 { &[53_u64, 54][..] } else { &[53_u64][..] } {
        let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bw.emit_inst(
            PxcInst::PxcMiscSyncGe,
            15,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(units_512b)),
                ("imm3", *sf),
            ],
        )?;
        out.push(bw.finish_vec());
        let mut br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        br.emit_inst(
            PxcInst::PxcMiscAddSync,
            15,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(0_u16.wrapping_sub(units_512b))),
                ("imm3", *sf),
            ],
        )?;
        out.push(br.finish_vec());
    }

    let mut vl0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    vl0.emit_inst(PxcInst::PxcVlLoad, 15, &[("dest", 0), ("offset", 0), ("imm2", 0)])?;
    out.push(vl0.finish_vec());
    if arity >= 2 {
        let mut vl1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        vl1.emit_inst(PxcInst::PxcVlLoad, 15, &[("dest", 1), ("offset", 0), ("imm2", 8)])?;
        out.push(vl1.finish_vec());
    }
    push_nops_51(out, tpl, 3);

    let mut vc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    match opcode {
        TpuOpCode::AddF32 | TpuOpCode::ReduceSumF32 => {
            vc.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::SubF32 => {
            vc.emit_inst(
                PxcInst::PxcVa1FpSub,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MulF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMul,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::AddS32 => {
            vc.emit_inst(
                PxcInst::PxcVa0IntAdd,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MaxF32 | TpuOpCode::ReduceMax => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMax,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MinF32 | TpuOpCode::ReduceMin => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMin,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::XorBytes | TpuOpCode::Threefry2x32Fused | TpuOpCode::RngBitGenerator => {
            vc.emit_inst(
                PxcInst::PxcVa0BitXor,
                15,
                &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::ExpF32 | TpuOpCode::TanhF32 | TpuOpCode::Rsqrt | TpuOpCode::Log => {
            let eup = match opcode {
                TpuOpCode::ExpF32 => PxcInst::PxcVa0Exp2,
                TpuOpCode::Rsqrt => PxcInst::PxcVa0Rsqrt,
                TpuOpCode::Log => PxcInst::PxcVa0Log2,
                _ => PxcInst::PxcVa0Tanh,
            };
            vc.emit_inst(eup, 15, &[("vx", 0)])?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 5);
            let mut vp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vp.emit_inst(PxcInst::PxcVr0PopEup, 15, &[("v0_dest", 2)])?;
            out.push(vp.finish_vec());
        }
        _ => {
            vc.emit_inst(
                PxcInst::PxcVa0Move,
                15,
                &[("y_src", 0), ("y_src_vreg", 0), ("dest", 2)],
            )?;
            out.push(vc.finish_vec());
        }
    }
    push_nops_51(out, tpl, 3);

    let mut vs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    vs.emit_inst(PxcInst::PxcVsStore, 15, &[("source", 2), ("offset", 0), ("imm2", 16)])?;
    out.push(vs.finish_vec());
    push_nops_51(out, tpl, 2);

    let mut dc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    dc.emit_simple_dma_512b(16, 2, units_512b, 55, false)?;
    write_bitruns_u64(&mut dc.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar0), 4);
    out.push(dc.finish_vec());

    let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    bw.emit_inst(
        PxcInst::PxcMiscSyncGe,
        4,
        &[
            ("sync_flag_number", 5),
            ("operand", 4),
            ("imm2", u64::from(units_512b)),
            ("imm3", 55),
        ],
    )?;
    out.push(bw.finish_vec());
    let mut br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    br.emit_inst(
        PxcInst::PxcMiscAddSync,
        4,
        &[
            ("sync_flag_number", 5),
            ("operand", 4),
            ("imm2", u64::from(0_u16.wrapping_sub(units_512b))),
            ("imm3", 55),
        ],
    )?;
    out.push(br.finish_vec());
    Ok(())
}
