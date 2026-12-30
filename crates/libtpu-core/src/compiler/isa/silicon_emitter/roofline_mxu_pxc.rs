//! `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) 3-level hardware-looped `MXU` & Megacore
//! systolic contraction lowering (`crates/libtpu-core/src/compiler/isa/silicon_emitter/roofline_mxu_pxc.rs`).

use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;

use super::envelope_linker::{PxcBundleBuilder51, write_bitruns_u64};
use super::lifted_specs::{PxcInst, PxcSlot, pxc_slot_pred_runs};
use super::roofline_mxu::{SiliconGemmStageSpec, push_nops_51};

/// Emits `s_idx += 1; p_{pred_reg} = (s_idx == s_limit); if !p_{pred_reg} branch target_pc` on `Pufferfish` (`v4`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_idx` - Loop induction scalar register.
/// * `s_limit` - Loop trip-count scalar register.
/// * `pred_reg` - `4`-bit predicate register (`0..=14`).
/// * `target_pc` - Zero-based kernel bundle index of the loop header.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
pub(super) fn emit_pxc_loop_latch(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    s_idx: u8,
    s_limit: u8,
    pred_reg: u8,
    target_pc: usize,
) -> LibTpuResult<()> {
    let mut b_inc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b_inc.emit_inst(
        PxcInst::PxcS0IntAdd,
        15,
        &[
            ("sx", u64::from(s_idx)),
            ("sy", 49),
            ("dest", u64::from(s_idx)),
        ],
    )?;
    out.push(b_inc.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b_eq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b_eq.emit_inst(
        PxcInst::PxcS0IntEq,
        15,
        &[
            ("sx", u64::from(s_idx)),
            ("sy", u64::from(s_limit)),
            ("dest", u64::from(pred_reg)),
        ],
    )?;
    out.push(b_eq.finish_vec());
    push_nops_51(out, tpl, 2);

    let br_pc = out.len();
    let signed_delta = i32::try_from(target_pc)
        .unwrap_or(0)
        .wrapping_sub(i32::try_from(br_pc + 3).unwrap_or(0));
    let branch_off_bits = u64::from(signed_delta as u16);
    let mut b_br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b_br.emit_inst(
        PxcInst::PxcS0BranchRel,
        16 | (pred_reg & 0x0F),
        &[("relative_address", branch_off_bits)],
    )?;
    out.push(b_br.finish_vec());
    push_nops_51(out, tpl, 3);
    Ok(())
}

/// Emits a `32`-bit unsigned constant load into `s_dst` on `Pufferfish` (`v4`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_dst` - Destination scalar register (`0..=31`).
/// * `val` - `32`-bit unsigned constant.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub(super) fn emit_pxc_set_const_u32(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    s_dst: u8,
    val: u32,
) -> LibTpuResult<()> {
    let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    if val <= 0xFFFF {
        b.emit_inst(
            PxcInst::PxcS0IntAdd,
            15,
            &[
                ("sx", 48),
                ("sy", 32),
                ("dest", u64::from(s_dst)),
                ("imm0", u64::from(val)),
            ],
        )?;
    } else {
        b.emit_inst(
            PxcInst::PxcS0IntAdd,
            15,
            &[
                ("sx", 48),
                ("sy", 44),
                ("dest", u64::from(s_dst)),
                ("imm0", u64::from(val & 0xFFFF)),
                ("imm1", u64::from((val >> 16) & 0xFFFF)),
            ],
        )?;
    }
    out.push(b.finish_vec());
    Ok(())
}

/// Lowers `1..=16` GEMM contraction stages onto `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundles)
/// with compact 3-level `(m_tile, n_tile, k_tile)` hardware loops and Megacore `TC0 + TC1` `M / 2` partitioning.
///
/// # Arguments
///
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `stages` - Ordered [`SiliconGemmStageSpec`] stages.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub(super) fn lower_pxc_gemm_stages(
    tpl: &ContinuationEnvelopeTemplate,
    stages: &[SiliconGemmStageSpec],
) -> LibTpuResult<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(stages.len() * 130 + 24);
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
    }

    for (stage_idx, st) in stages.iter().enumerate() {
        for (s_dst, smem_w) in [
            (0_u64, st.lhs_smem_word),
            (1, st.rhs_smem_word),
            (2, st.out_smem_word),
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

        let split_m = st.rows_m >= 256;
        let per_core_m = if split_m {
            (st.rows_m / 2).max(1)
        } else {
            st.rows_m.max(1)
        };
        {
            let mut beq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            beq.emit_inst(
                PxcInst::PxcS0IntEq,
                15,
                &[("sx", 21), ("sy", 48), ("dest", 4)],
            )?;
            out.push(beq.finish_vec());
            push_nops_51(&mut out, tpl, 2);
        }
        if split_m {
            let lhs_half_units = (per_core_m * st.inner_k * st.in_elem_bytes).div_ceil(512);
            let out_half_units = (per_core_m * st.cols_n * st.out_elem_bytes).div_ceil(512);
            emit_pxc_set_const_u32(&mut out, tpl, 22, lhs_half_units)?;
            emit_pxc_set_const_u32(&mut out, tpl, 23, out_half_units)?;
            let mut badj = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            badj.emit_inst(
                PxcInst::PxcS0IntAdd,
                20,
                &[("sx", 0), ("sy", 22), ("dest", 0)],
            )?;
            badj.emit_inst(
                PxcInst::PxcS1IntAdd,
                20,
                &[("sx", 2), ("sy", 23), ("dest", 2)],
            )?;
            out.push(badj.finish_vec());
        }

        for (s_dst, val) in [(14_u8, 0_u32), (15, 64), (16, 128)] {
            emit_pxc_set_const_u32(&mut out, tpl, s_dst, val)?;
        }

        let m_tiles = per_core_m.div_ceil(128).max(1);
        let n_tiles = st.cols_n.div_ceil(128).max(1);
        let k_tiles = st.inner_k.div_ceil(128).max(1);

        let a_units = ((128_u32.min(per_core_m) * 128_u32.min(st.inner_k) * st.in_elem_bytes)
            .div_ceil(512)
            .clamp(1, 65_535)) as u16;
        let b_units = ((128_u32.min(st.inner_k) * 128_u32.min(st.cols_n) * st.in_elem_bytes)
            .div_ceil(512)
            .clamp(1, 65_535)) as u16;
        let c_units = ((128_u32.min(per_core_m) * 128_u32.min(st.cols_n) * st.out_elem_bytes)
            .div_ceil(512)
            .clamp(1, 65_535)) as u16;

        let lhs_row_step = (128_u32.min(per_core_m) * st.inner_k * st.in_elem_bytes)
            .div_ceil(512)
            .max(1);
        let out_row_step = (128_u32.min(per_core_m) * st.cols_n * st.out_elem_bytes)
            .div_ceil(512)
            .max(1);
        let rhs_col_step = (128_u32.min(st.cols_n) * st.in_elem_bytes)
            .div_ceil(512)
            .max(1);
        let out_col_step = (128_u32.min(st.cols_n) * st.out_elem_bytes)
            .div_ceil(512)
            .max(1);
        let lhs_inner_step = (128_u32.min(st.inner_k) * st.in_elem_bytes)
            .div_ceil(512)
            .max(1);
        let rhs_inner_step = (128_u32.min(st.inner_k) * st.cols_n * st.in_elem_bytes)
            .div_ceil(512)
            .max(1);

        emit_pxc_set_const_u32(&mut out, tpl, 24, lhs_row_step)?;
        emit_pxc_set_const_u32(&mut out, tpl, 25, out_row_step)?;
        emit_pxc_set_const_u32(&mut out, tpl, 26, rhs_col_step)?;
        emit_pxc_set_const_u32(&mut out, tpl, 27, out_col_step)?;
        emit_pxc_set_const_u32(&mut out, tpl, 29, lhs_inner_step)?;
        emit_pxc_set_const_u32(&mut out, tpl, 30, rhs_inner_step)?;

        emit_pxc_set_const_u32(&mut out, tpl, 3, 0)?;
        emit_pxc_set_const_u32(&mut out, tpl, 4, m_tiles)?;
        {
            let mut bm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bm.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 48), ("dest", 5)])?;
            bm.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 2), ("sy", 48), ("dest", 6)])?;
            out.push(bm.finish_vec());
        }
        let m_loop_pc = out.len();

        emit_pxc_set_const_u32(&mut out, tpl, 7, 0)?;
        emit_pxc_set_const_u32(&mut out, tpl, 8, n_tiles)?;
        {
            let mut bn = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bn.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 48), ("dest", 9)])?;
            bn.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 6), ("sy", 48), ("dest", 10)])?;
            out.push(bn.finish_vec());
        }
        let n_loop_pc = out.len();

        for r in 12..20_u64 {
            let mut bz = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bz.emit_inst(
                PxcInst::PxcVa0BitXor,
                15,
                &[("vx", r), ("y_src", 0), ("y_src_vreg", r), ("dest", r)],
            )?;
            out.push(bz.finish_vec());
        }

        emit_pxc_set_const_u32(&mut out, tpl, 11, 0)?;
        emit_pxc_set_const_u32(&mut out, tpl, 28, k_tiles)?;
        {
            let mut bk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bk.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 5), ("sy", 48), ("dest", 12)])?;
            bk.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 9), ("sy", 48), ("dest", 13)])?;
            out.push(bk.finish_vec());
        }
        let k_loop_pc = out.len();

        let mut da = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        da.emit_simple_dma_512b(12, 14, a_units, 53, true)?;
        out.push(da.finish_vec());

        let mut db = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        db.emit_simple_dma_512b(13, 15, b_units, 54, true)?;
        out.push(db.finish_vec());

        for (sf, units) in [(53_u64, a_units), (54, b_units)] {
            let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bw.emit_inst(
                PxcInst::PxcMiscSyncGe,
                15,
                &[
                    ("sync_flag_number", 5),
                    ("operand", 4),
                    ("imm2", u64::from(units)),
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
                    ("imm2", u64::from(0_u16.wrapping_sub(units))),
                    ("imm3", sf),
                ],
            )?;
            out.push(br.finish_vec());
        }

        for r in 0..4_u64 {
            let mut vl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vl.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", r), ("offset", 0), ("imm2", 64 + r * 8)],
            )?;
            out.push(vl.finish_vec());
        }
        for r in 0..4_u64 {
            let mut vl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vl.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 4 + r), ("offset", 0), ("imm2", r * 8)],
            )?;
            out.push(vl.finish_vec());
        }
        push_nops_51(&mut out, tpl, 3);

        for r in 0..4_u64 {
            let mut gs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            gs.emit_inst(
                PxcInst::PxcVe0LoadGsfnMxu0,
                15,
                &[("read_port", 1), ("v0_x", r), ("v0_y_vreg", r)],
            )?;
            gs.emit_inst(
                PxcInst::PxcVe1LoadGsfnMxu1,
                15,
                &[("read_port", 1), ("v0_x", r), ("v0_y_vreg", r)],
            )?;
            out.push(gs.finish_vec());
        }
        for r in 0..4_u64 {
            let mut mm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            mm.emit_inst(
                PxcInst::PxcVe0MatmulPackedMxu0,
                15,
                &[("read_port", 1), ("v0_x", 4 + r), ("v0_y_vreg", 4 + r)],
            )?;
            mm.emit_inst(
                PxcInst::PxcVe1MatmulPackedMxu1,
                15,
                &[("read_port", 1), ("v0_x", 4 + r), ("v0_y_vreg", 4 + r)],
            )?;
            out.push(mm.finish_vec());
        }
        push_nops_51(&mut out, tpl, 4);

        for grp in 0..4_u64 {
            let v_e = 12 + grp * 2;
            let v_o = v_e + 1;
            let mut pp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            pp.emit_inst(
                PxcInst::PxcVr0PopMxu,
                15,
                &[("mrf_number", grp & 2), ("dest", 0), ("v0_dest", 24), ("v1_dest", 25)],
            )?;
            pp.emit_inst(
                PxcInst::PxcVr1PopMxu,
                15,
                &[
                    ("mrf_number", (grp & 2) + 1),
                    ("dest", 1),
                    ("v0_dest", 24),
                    ("v1_dest", 25),
                ],
            )?;
            out.push(pp.finish_vec());
            push_nops_51(&mut out, tpl, 2);

            let mut a0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            a0.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[("vx", v_e), ("y_src", 0), ("y_src_vreg", 24), ("dest", v_e)],
            )?;
            out.push(a0.finish_vec());
            let mut a1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            a1.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[("vx", v_o), ("y_src", 0), ("y_src_vreg", 25), ("dest", v_o)],
            )?;
            out.push(a1.finish_vec());
        }

        {
            let mut adv_k = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            adv_k.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 12), ("sy", 29), ("dest", 12)])?;
            adv_k.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 13), ("sy", 30), ("dest", 13)])?;
            out.push(adv_k.finish_vec());
        }
        emit_pxc_loop_latch(&mut out, tpl, 11, 28, 1, k_loop_pc)?;

        for grp in 0..4_u64 {
            let v_e = 12 + grp * 2;
            let v_o = v_e + 1;
            if st.pack_output_bf16 {
                let mut pk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                pk.emit_inst(
                    PxcInst::PxcVa0PackHalf,
                    15,
                    &[("vx", v_e), ("y_src", 0), ("y_src_vreg", v_o), ("dest", 20 + grp)],
                )?;
                out.push(pk.finish_vec());
                push_nops_51(&mut out, tpl, 2);
                let mut vs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                vs.emit_inst(
                    PxcInst::PxcVsStore,
                    15,
                    &[("source", 20 + grp), ("offset", 0), ("imm2", 128 + grp * 8)],
                )?;
                out.push(vs.finish_vec());
            } else {
                let mut vs0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                vs0.emit_inst(
                    PxcInst::PxcVsStore,
                    15,
                    &[("source", v_e), ("offset", 0), ("imm2", 128 + grp * 16)],
                )?;
                out.push(vs0.finish_vec());
                let mut vs1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
                vs1.emit_inst(
                    PxcInst::PxcVsStore,
                    15,
                    &[("source", v_o), ("offset", 0), ("imm2", 136 + grp * 16)],
                )?;
                out.push(vs1.finish_vec());
            }
        }
        push_nops_51(&mut out, tpl, 2);

        let mut dc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        dc.emit_simple_dma_512b(16, 10, c_units, 55, false)?;
        if !split_m {
            write_bitruns_u64(&mut dc.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar0), 4);
        }
        out.push(dc.finish_vec());

        let wait_pred = if split_m { 15_u8 } else { 4_u8 };
        let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bw.emit_inst(
            PxcInst::PxcMiscSyncGe,
            wait_pred,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(c_units)),
                ("imm3", 55),
            ],
        )?;
        out.push(bw.finish_vec());
        let mut br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        br.emit_inst(
            PxcInst::PxcMiscAddSync,
            wait_pred,
            &[
                ("sync_flag_number", 5),
                ("operand", 4),
                ("imm2", u64::from(0_u16.wrapping_sub(c_units))),
                ("imm3", 55),
            ],
        )?;
        out.push(br.finish_vec());

        {
            let mut adv_n = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            adv_n.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 9), ("sy", 26), ("dest", 9)])?;
            adv_n.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 10), ("sy", 27), ("dest", 10)])?;
            out.push(adv_n.finish_vec());
        }
        emit_pxc_loop_latch(&mut out, tpl, 7, 8, 2, n_loop_pc)?;

        {
            let mut adv_m = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            adv_m.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 5), ("sy", 24), ("dest", 5)])?;
            adv_m.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 6), ("sy", 25), ("dest", 6)])?;
            out.push(adv_m.finish_vec());
        }
        emit_pxc_loop_latch(&mut out, tpl, 3, 4, 3, m_loop_pc)?;

        if stage_idx + 1 < stages.len() {
            let mut bf = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bf.emit_inst(PxcInst::PxcS0Fence, 15, &[])?;
            out.push(bf.finish_vec());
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
