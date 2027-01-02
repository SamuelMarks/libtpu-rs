//! `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) general `VPU` / `EUP` / `CMEM` / `MXU`
//! DAG silicon lowering (`crates/libtpu-core/src/compiler/isa/silicon_emitter/kernel_lowering_pxc.rs`).

use crate::compiler::CompiledProgram;
use crate::compiler::opcode::{
    FusedMicroInstruction, FusedOperandSource, TpuInstructionBundle, TpuOpCode,
};
use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::{ElementType, TpuGeneration};

use super::envelope_linker::{PxcBundleBuilder51, write_bitruns_u64};
use super::kernel_lowering::{
    SMEM_WORD_XLA_CMEM_CONST_BASE, SiliconDagSlotTable, build_embedded_gemm_stage,
};
use super::lifted_specs::{PxcInst, PxcSlot, pxc_slot_pred_runs};
use super::roofline_mxu::{lower_silicon_gemm_stages, push_nops_51};
use super::roofline_mxu_pxc::{emit_pxc_loop_latch, emit_pxc_set_const_u32};

/// Lowers a general [`CompiledProgram`] DAG onto `51`-byte `Pufferfish` (`TPU v4` / `v4lite`) bundles.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub(super) fn lower_general_dag_pxc51(
    tpl: &ContinuationEnvelopeTemplate,
    program: &CompiledProgram,
    slots: &SiliconDagSlotTable,
) -> LibTpuResult<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(program.instruction_bundles.len() * 44 + 20);
    for sf in [53_u64, 54, 55, 56] {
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
        if b.opcode == TpuOpCode::DotGeneralF32 {
            let stage = build_embedded_gemm_stage(program, b, slots);
            let mxu = lower_silicon_gemm_stages(TpuGeneration::V4, tpl, &[stage])?;
            out.extend(mxu);
            for sf in [53_u64, 54, 55, 56] {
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
        let in0_entry = b.operand_slots.first().and_then(|s| slots.read_slots.get(s));
        let in0_smem = if b.opcode == TpuOpCode::Constant {
            SMEM_WORD_XLA_CMEM_CONST_BASE
        } else {
            in0_entry.map_or(262_107, |&(w, _, _)| w)
        };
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

        for (s_dst, smem_w) in [
            (0_u64, in0_smem),
            (1, in1_smem),
            (2, dst_smem),
            (3, in2_smem),
        ] {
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

        let out_entry = slots.read_slots.get(&b.output_slot);
        let is_2to1_bf16 = b.opcode == TpuOpCode::Convert
            && in0_entry.is_some_and(|(_, _, s)| s.element_type == ElementType::F32)
            && out_entry.is_some_and(|(_, _, s)| s.element_type == ElementType::Bf16);
        if is_2to1_bf16 {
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
            emit_pxc_tiled_f32_to_bf16(&mut out, tpl, rows, cols)?;
            continue;
        }

        emit_pxc_set_const_u32(&mut out, tpl, 14, 0)?;
        emit_pxc_set_const_u32(&mut out, tpl, 15, 8)?;
        emit_pxc_set_const_u32(&mut out, tpl, 16, 16)?;
        emit_pxc_set_const_u32(&mut out, tpl, 17, 24)?;
        emit_pxc_set_const_u32(&mut out, tpl, 29, 8)?;

        let full_strips = dst_bytes / 4096;
        let tail_bytes = dst_bytes % 4096;
        let arity = b.operand_slots.len().min(3);

        if full_strips > 0 {
            emit_pxc_set_const_u32(&mut out, tpl, 11, 0)?;
            emit_pxc_set_const_u32(&mut out, tpl, 28, full_strips)?;
            let loop_pc = out.len();
            emit_pxc_single_strip(&mut out, tpl, b, arity, 8)?;
            let mut adv0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            adv0.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 29), ("dest", 0)])?;
            adv0.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 2), ("sy", 29), ("dest", 2)])?;
            out.push(adv0.finish_vec());
            if arity >= 2 {
                let mut adv1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                adv1.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 29), ("dest", 1)])?;
                if arity >= 3 {
                    adv1.emit_inst(
                        PxcInst::PxcS1IntAdd,
                        15,
                        &[("sx", 3), ("sy", 29), ("dest", 3)],
                    )?;
                }
                out.push(adv1.finish_vec());
            }
            emit_pxc_loop_latch(&mut out, tpl, 11, 28, 1, loop_pc)?;
        }
        if tail_bytes > 0 || full_strips == 0 {
            let units = tail_bytes.max(4).div_ceil(512).clamp(1, 8) as u16;
            emit_pxc_single_strip(&mut out, tpl, b, arity, units)?;
        }
    }

    for sf in [53_u64, 54, 55, 56] {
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

/// Emits a 2D `2:1` `Tiled8x128` `F32 -> BF16` loop (`(rows / 16, cols / 128)` tiles, pairing
/// `F32` tile-row bands `2 * tr` and `2 * tr + 1`) on `Pufferfish` (`v4`).
#[allow(clippy::too_many_lines)]
fn emit_pxc_tiled_f32_to_bf16(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    rows: u32,
    cols: u32,
) -> LibTpuResult<()> {
    let bf16_tile_rows = (rows / 16).max(1);
    let tile_cols = (cols / 128).max(1);
    let row_unit_stride = tile_cols * 8;
    emit_pxc_set_const_u32(out, tpl, 14, 0)?;
    emit_pxc_set_const_u32(out, tpl, 15, 8)?;
    emit_pxc_set_const_u32(out, tpl, 16, 16)?;
    emit_pxc_set_const_u32(out, tpl, 26, row_unit_stride)?;
    emit_pxc_set_const_u32(out, tpl, 30, 8)?;
    emit_pxc_set_const_u32(out, tpl, 12, 0)?;
    emit_pxc_set_const_u32(out, tpl, 25, bf16_tile_rows)?;
    emit_pxc_set_const_u32(out, tpl, 28, tile_cols)?;
    let outer_pc = out.len();

    {
        let mut bs1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bs1.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 26), ("dest", 1)])?;
        out.push(bs1.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    emit_pxc_set_const_u32(out, tpl, 11, 0)?;
    let inner_pc = out.len();

    let mut d0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    d0.emit_simple_dma_512b(0, 14, 8, 53, true)?;
    out.push(d0.finish_vec());
    let mut d1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    d1.emit_simple_dma_512b(1, 15, 8, 54, true)?;
    out.push(d1.finish_vec());
    for sf in [53_u64, 54] {
        let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bw.emit_inst(
            PxcInst::PxcMiscSyncGe,
            15,
            &[("sync_flag_number", 5), ("operand", 4), ("imm2", 8), ("imm3", sf)],
        )?;
        out.push(bw.finish_vec());
        let mut br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        br.emit_inst(
            PxcInst::PxcMiscAddSync,
            15,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(0_u16.wrapping_sub(8))),
                ("imm3", sf),
            ],
        )?;
        out.push(br.finish_vec());
    }

    let mut vl0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    vl0.emit_inst(PxcInst::PxcVlLoad, 15, &[("dest", 0), ("offset", 0), ("imm2", 0)])?;
    out.push(vl0.finish_vec());
    let mut vl1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    vl1.emit_inst(PxcInst::PxcVlLoad, 15, &[("dest", 1), ("offset", 0), ("imm2", 8)])?;
    out.push(vl1.finish_vec());
    push_nops_51(out, tpl, 3);

    let mut pk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    pk.emit_inst(
        PxcInst::PxcVa0PackHalf,
        15,
        &[("vx", 0), ("y_src", 0), ("y_src_vreg", 1), ("dest", 2)],
    )?;
    out.push(pk.finish_vec());
    push_nops_51(out, tpl, 2);

    let mut vs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    vs.emit_inst(PxcInst::PxcVsStore, 15, &[("source", 2), ("offset", 0), ("imm2", 16)])?;
    out.push(vs.finish_vec());
    push_nops_51(out, tpl, 2);

    let mut dc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    dc.emit_simple_dma_512b(16, 2, 8, 55, false)?;
    write_bitruns_u64(&mut dc.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar0), 4);
    out.push(dc.finish_vec());

    let mut bwc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    bwc.emit_inst(
        PxcInst::PxcMiscSyncGe,
        4,
        &[("sync_flag_number", 5), ("operand", 4), ("imm2", 8), ("imm3", 55)],
    )?;
    out.push(bwc.finish_vec());
    let mut brc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    brc.emit_inst(
        PxcInst::PxcMiscAddSync,
        4,
        &[
            ("sync_flag_number", 5),
            ("operand", 4),
            ("imm2", u64::from(0_u16.wrapping_sub(8))),
            ("imm3", 55),
        ],
    )?;
    out.push(brc.finish_vec());

    let mut adv0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    adv0.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 30), ("dest", 0)])?;
    adv0.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 1), ("sy", 30), ("dest", 1)])?;
    out.push(adv0.finish_vec());
    let mut adv1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    adv1.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 2), ("sy", 30), ("dest", 2)])?;
    out.push(adv1.finish_vec());
    emit_pxc_loop_latch(out, tpl, 11, 28, 1, inner_pc)?;

    let mut adv_row = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    adv_row.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 48), ("dest", 0)])?;
    out.push(adv_row.finish_vec());
    push_nops_51(out, tpl, 1);
    emit_pxc_loop_latch(out, tpl, 12, 25, 2, outer_pc)
}

/// Emits one `units_512b` (`1..=8`) DMA -> VPU/EUP -> DMA strip on `Pufferfish` (`v4`).
#[allow(clippy::too_many_lines)]
fn emit_pxc_single_strip(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    bundle: &TpuInstructionBundle,
    arity: usize,
    units_512b: u16,
) -> LibTpuResult<()> {
    if arity >= 1 || bundle.opcode == TpuOpCode::Constant {
        let mut d0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        d0.emit_simple_dma_512b(0, 14, units_512b, 53, true)?;
        out.push(d0.finish_vec());
    }
    if arity >= 2 {
        let mut d1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        d1.emit_simple_dma_512b(1, 15, units_512b, 54, true)?;
        out.push(d1.finish_vec());
    }
    if arity >= 3 {
        let mut d2 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        d2.emit_simple_dma_512b(3, 17, units_512b, 56, true)?;
        out.push(d2.finish_vec());
    }
    let sfs: &[u64] = match arity {
        0 | 1 => &[53],
        2 => &[53, 54],
        _ => &[53, 54, 56],
    };
    for &sf in sfs {
        if arity == 0 && bundle.opcode != TpuOpCode::Constant {
            break;
        }
        let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bw.emit_inst(
            PxcInst::PxcMiscSyncGe,
            15,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(units_512b)),
                ("imm3", sf),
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
                ("imm3", sf),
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
    if arity >= 3 {
        let mut vl3 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        vl3.emit_inst(PxcInst::PxcVlLoad, 15, &[("dest", 3), ("offset", 0), ("imm2", 24)])?;
        out.push(vl3.finish_vec());
    }
    push_nops_51(out, tpl, 3);

    if bundle.opcode == TpuOpCode::FusedElementwise
        && let Some(ref dag) = bundle.attrs.fused_dag
    {
        emit_pxc_fused_dag(out, tpl, &dag.ops, dag.output_reg)?;
    } else {
        emit_pxc_vreg_op(out, tpl, bundle.opcode, 2, 0, 1, 3)?;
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

/// Lowers a [`FusedMicroInstruction`] DAG on `Pufferfish` (`v4`, `local_regs` in `v8..v24`, output in `v2`).
fn emit_pxc_fused_dag(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    ops: &[FusedMicroInstruction],
    output_reg: u16,
) -> LibTpuResult<()> {
    let map_src =
        |out_buf: &mut Vec<Vec<u8>>, src: FusedOperandSource, scr: u64| -> LibTpuResult<u64> {
            match src {
                FusedOperandSource::ExternalInput(0) => Ok(0),
                FusedOperandSource::ExternalInput(1) => Ok(1),
                FusedOperandSource::ExternalInput(_) => Ok(3),
                FusedOperandSource::LocalReg(r) => Ok(8 + (u64::from(r) % 18)),
                FusedOperandSource::InlineConstF32(bits) => {
                    let mut bc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                    bc.emit_inst(
                        PxcInst::PxcVa0Move,
                        15,
                        &[
                            ("y_src", 25),
                            ("y_src_vreg", 0),
                            ("dest", scr),
                            ("imm0", u64::from(bits & 0xFFFF)),
                            ("imm1", u64::from((bits >> 16) & 0xFFFF)),
                        ],
                    )?;
                    out_buf.push(bc.finish_vec());
                    push_nops_51(out_buf, tpl, 2);
                    Ok(scr)
                }
            }
        };
    for mop in ops {
        let vx = map_src(out, mop.src0, 26)?;
        let vy = map_src(out, mop.src1, 27)?;
        let vz = map_src(out, mop.src2, 28)?;
        let vdst = 8 + (u64::from(mop.dst_reg) % 18);
        emit_pxc_vreg_op(out, tpl, mop.opcode, vdst, vx, vy, vz)?;
        push_nops_51(out, tpl, 2);
    }
    let fv = 8 + (u64::from(output_reg) % 18);
    let mut mv = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    mv.emit_inst(
        PxcInst::PxcVa0Move,
        15,
        &[("y_src", 0), ("y_src_vreg", fv), ("dest", 2)],
    )?;
    out.push(mv.finish_vec());
    Ok(())
}

/// Emits one register-to-register VPU/EUP instruction `v_dst = opcode(v_x, v_y, v_z)` on `Pufferfish` (`v4`).
#[allow(clippy::too_many_lines)]
fn emit_pxc_vreg_op(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    opcode: TpuOpCode,
    v_dst: u64,
    v_x: u64,
    v_y: u64,
    v_z: u64,
) -> LibTpuResult<()> {
    let mut vc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    match opcode {
        TpuOpCode::AddF32 => {
            vc.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::SubF32 => {
            vc.emit_inst(
                PxcInst::PxcVa1FpSub,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MulF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMul,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::DivF32 => {
            vc.emit_inst(PxcInst::PxcVa0Rcp, 15, &[("vx", v_y)])?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 5);
            let mut vp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vp.emit_inst(PxcInst::PxcVr0PopEup, 15, &[("v0_dest", 29)])?;
            out.push(vp.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut vm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vm.emit_inst(
                PxcInst::PxcVa0FpMul,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", 29), ("dest", v_dst)],
            )?;
            out.push(vm.finish_vec());
        }
        TpuOpCode::AddS32 => {
            vc.emit_inst(
                PxcInst::PxcVa0IntAdd,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MaxF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMax,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::MinF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMin,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::Clamp => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMax,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", 29)],
            )?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut v2 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            v2.emit_inst(
                PxcInst::PxcVa0FpMin,
                15,
                &[("vx", 29), ("y_src", 0), ("y_src_vreg", v_z), ("dest", v_dst)],
            )?;
            out.push(v2.finish_vec());
        }
        TpuOpCode::And => {
            vc.emit_inst(
                PxcInst::PxcVa0BitAnd,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::Or => {
            vc.emit_inst(
                PxcInst::PxcVa0BitOr,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::XorBytes => {
            vc.emit_inst(
                PxcInst::PxcVa0BitXor,
                15,
                &[("vx", v_x), ("y_src", 0), ("y_src_vreg", v_y), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::NegF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0BitXor,
                15,
                &[
                    ("vx", v_x),
                    ("y_src", 25),
                    ("y_src_vreg", 0),
                    ("dest", v_dst),
                    ("imm0", 0),
                    ("imm1", 0x8000),
                ],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::Abs => {
            vc.emit_inst(
                PxcInst::PxcVa0BitAnd,
                15,
                &[
                    ("vx", v_x),
                    ("y_src", 25),
                    ("y_src_vreg", 0),
                    ("dest", v_dst),
                    ("imm0", 0xFFFF),
                    ("imm1", 0x7FFF),
                ],
            )?;
            out.push(vc.finish_vec());
        }
        TpuOpCode::ExpF32 => {
            vc.emit_inst(
                PxcInst::PxcVa0FpMul,
                15,
                &[
                    ("vx", v_x),
                    ("y_src", 25),
                    ("y_src_vreg", 0),
                    ("dest", 29),
                    ("imm0", 0xAA3B),
                    ("imm1", 0x3FB8),
                ],
            )?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut ve = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            ve.emit_inst(PxcInst::PxcVa0Exp2, 15, &[("vx", 29)])?;
            out.push(ve.finish_vec());
            push_nops_51(out, tpl, 5);
            let mut vp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vp.emit_inst(PxcInst::PxcVr0PopEup, 15, &[("v0_dest", v_dst)])?;
            out.push(vp.finish_vec());
        }
        TpuOpCode::Log => {
            vc.emit_inst(PxcInst::PxcVa0Log2, 15, &[("vx", v_x)])?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 5);
            let mut vp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vp.emit_inst(PxcInst::PxcVr0PopEup, 15, &[("v0_dest", 29)])?;
            out.push(vp.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut vm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vm.emit_inst(
                PxcInst::PxcVa0FpMul,
                15,
                &[
                    ("vx", 29),
                    ("y_src", 25),
                    ("y_src_vreg", 0),
                    ("dest", v_dst),
                    ("imm0", 0x7218),
                    ("imm1", 0x3F31),
                ],
            )?;
            out.push(vm.finish_vec());
        }
        TpuOpCode::TanhF32 | TpuOpCode::Rsqrt => {
            let eup = if opcode == TpuOpCode::Rsqrt {
                PxcInst::PxcVa0Rsqrt
            } else {
                PxcInst::PxcVa0Tanh
            };
            vc.emit_inst(eup, 15, &[("vx", v_x)])?;
            out.push(vc.finish_vec());
            push_nops_51(out, tpl, 5);
            let mut vp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vp.emit_inst(PxcInst::PxcVr0PopEup, 15, &[("v0_dest", v_dst)])?;
            out.push(vp.finish_vec());
        }
        _ => {
            vc.emit_inst(
                PxcInst::PxcVa0Move,
                15,
                &[("y_src", 0), ("y_src_vreg", v_x), ("dest", v_dst)],
            )?;
            out.push(vc.finish_vec());
        }
    }
    Ok(())
}
