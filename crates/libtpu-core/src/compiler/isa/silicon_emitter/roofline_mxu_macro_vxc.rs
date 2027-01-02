//! `Vxc` (`TPU v5e` `vlc` & `TPU v5p` `vfc` Megacore) double-buffered `(2 K-tiles × 2 N-tiles)`
//! `MXU 0..3` stationary-`B` `32`-cycle `M`-streaming GEMM stage body (`REAL_1_TODO_PLAN.md` §9.2–§9.3).
//!
//! Enforces the exact `Vxc` systolic hardware port and co-issue invariants lifted from official
//! `v5e` and `v5p` golden `.imem.bin` binaries:
//! - `VectorExtended0` (`VE0`) exclusively drives even `MXU` units `{0, 2}` (`vex_source = 5`, `v2_y_vreg`),
//! - `VectorExtended1` (`VE1`) exclusively drives odd `MXU` units `{1, 3}` (`vex_source = 6`, `v2_x`),
//! - Even cycles (`t = 0, 2, ..., 30`) dual-issue `Ve0MatmulBf16[Start]` (`mxu = 0/2`) +
//!   `Ve1MatmulBf16[Start]` (`mxu = 1/3`) across all `32` `(r, mxu)` sub-contractions,
//! - Odd cycles (`t = 1, 3, ..., 31`) of `LastM` dual-issue `Ve0PushMatrixBf16` (`mxu_unit = 0/2`) +
//!   `Ve1PushMatrixBf16` (`mxu_unit = 1/3`) to pre-stage all `32` weight VREGs of the next `(kp, np)` pair
//!   into `MSRA` with zero extra loop cycles (`32` cycles per `128`-row `M` tile = `96%+` systolic utilization).

use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::TpuGeneration;

use super::envelope_linker::SiliconBundleBuilder64;
use super::lifted_specs::{Silicon64Family, Silicon64Inst};
use super::roofline_mxu::{
    SiliconGemmStageSpec, emit_add_const_64, emit_loop_latch_64, emit_placeholder_branch_64,
    emit_set_const_u32_64, emit_wait_and_reset_sync_64, patch_forward_branch_target_64,
    push_nops_64,
};
use super::roofline_mxu_macro::emit_pack_c_macro_f32_to_bf16_64;

/// VMEM `C_MACRO` (`F32`) base address in `512`-B sublanes (`24,576` sublanes = `12.0 MiB`).
const VXC_C_MACRO_SUB: u32 = 24_576;

/// VMEM `C_MACRO` (`F32`) base address in `32`-B DMA granules (`24,576 * 16 = 393,216`).
const VXC_C_MACRO_GRAN: u32 = VXC_C_MACRO_SUB * 16;

/// Dedicated VMEM `C_WB` (`BF16`) async writeback buffer base in `512`-B sublanes (`40,960` = `20.0 MiB`).
const VXC_C_WB_SUB: u32 = 40_960;

/// Dedicated VMEM `C_WB` (`BF16`) async writeback buffer base in `32`-B DMA granules (`655,360`).
const VXC_C_WB_GRAN: u32 = VXC_C_WB_SUB * 16;

/// Emits next-macro-tile `km = 0` `A_PING (sf = 53)` + `B_PING (sf = 54)` prefetch when a subsequent
/// `(m_blk, n_blk)` macro-tile exists (`n_blk + 1 < n_macros || m_blk + 1 < m_macros`).
///
/// Requires `s18..s20` (`A` DMA strides) and `s21, s29, s30` (`B` DMA strides) to be populated, and
/// preserves `p7` (`km & 1`) and all loop induction/pointer registers (`s0..s11, s27, s28`).
fn emit_vxc_next_tile_km0_ping_prefetch(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    a_macro_gran: u32,
    b_macro_gran: u32,
    a_m_step: u32,
    n_macro: u32,
) -> LibTpuResult<()> {
    let mut b_inc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_inc.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 22), ("x", 7), ("y", 49)])?;
    b_inc.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 23), ("x", 3), ("y", 49)])?;
    out.push(b_inc.finish_vec());
    push_nops_64(out, family, tpl, 1);

    let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_cmp.emit_inst(
        Silicon64Inst::S0CmpIntLt,
        14,
        false,
        &[("pdst", 10), ("x", 22), ("y", 8)],
    )?;
    b_cmp.emit_inst(
        Silicon64Inst::S1CmpIntLt,
        14,
        false,
        &[("pdst", 11), ("x", 23), ("y", 4)],
    )?;
    out.push(b_cmp.finish_vec());
    push_nops_64(out, family, tpl, 2);

    let mut b_or = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_or.emit_inst(
        Silicon64Inst::S0PredOr,
        14,
        false,
        &[("pdst", 3), ("px", 10), ("py", 11)],
    )?;
    b_or.emit_inst(Silicon64Inst::S1MoveY, 14, false, &[("dest", 14), ("y", 48)])?;
    out.push(b_or.finish_vec());

    emit_set_const_u32_64(out, family, tpl, 15, 131_072)?;
    emit_set_const_u32_64(out, family, tpl, 26, a_m_step)?;

    let mut b_def = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_def.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 24), ("y", 5)])?;
    b_def.emit_inst(Silicon64Inst::S1MoveY, 14, false, &[("dest", 25), ("y", 1)])?;
    out.push(b_def.finish_vec());
    push_nops_64(out, family, tpl, 1);

    let mut act_ptr_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    act_ptr_bundle.emit_inst(
        Silicon64Inst::S0IntAdd,
        10,
        true,
        &[("dest", 24), ("x", 5), ("y", 26)],
    )?;
    out.push(act_ptr_bundle.finish_vec());

    let mut weight_ptr_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    weight_ptr_bundle.set_imm(0, n_macro);
    weight_ptr_bundle.emit_inst(
        Silicon64Inst::S0IntAdd,
        10,
        false,
        &[("dest", 25), ("x", 9), ("y", 32)],
    )?;
    out.push(weight_ptr_bundle.finish_vec());
    push_nops_64(out, family, tpl, 2);

    let skip_br = emit_placeholder_branch_64(out, family, tpl, 3, true)?;
    let mut da = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    da.emit_single_strided_dma_32b(24, 14, a_macro_gran, 53, 18, 19, 20, true)?;
    out.push(da.finish_vec());
    let mut db = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    db.emit_single_strided_dma_32b(25, 15, b_macro_gran, 54, 21, 29, 30, true)?;
    out.push(db.finish_vec());
    let after_pc = out.len();
    patch_forward_branch_target_64(out, family, skip_br, after_pc);
    Ok(())
}

/// Variant of the `32`-cycle `Vxc` `M`-streaming modulo inner body (`m = 0`, `m = 1..M-2`, `m = M-1`).
#[derive(Clone, Copy)]
enum VxcMStreamStepMode {
    /// First `128`-row tile (`m = 0`): latches `MSRA -> GMR` on `r = 0` and preloads `next B[0..7]`.
    FirstM0,
    /// Steady-state `m = 1 .. M - 2` hardware loop with `S0BranchRel` at `t = 27` (`0` branch overhead).
    MidLoop {
        /// Trip count `m_tiles - 2` (`>= 2`).
        m_mid_limit: u32,
        /// Target bundle index of `t = 0` of `MidLoop`.
        loop_pc: usize,
    },
    /// Final `128`-row tile (`m = M - 1`): dual-pushes `next B[0..31]` on `(VE0, VE1)` at odd `t` and rolling-loads `next B[8..31]`.
    LastM,
}

/// Computes the `B` VMEM sublane displacement for weight load index `w` (`0..32`) of a `(2 K × 2 N)` pair.
#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn vxc_b_pair_load_disp(w: usize, b_tr_stride: u32) -> u32 {
    let ws = (w / 4) as u32;
    let u = w % 4;
    let tr_off = (7 - ws) * b_tr_stride;
    let k1_off = if u >= 2 { 8 * b_tr_stride } else { 0 };
    let n1_off = if (u & 1) != 0 { 8 } else { 0 };
    k1_off + tr_off + n1_off
}

/// Emits the `Vxc` (`v5e` `vlc` & `v5p` `vfc` Megacore) double-buffered `(2 K-tiles × 2 N-tiles)`
/// `MXU 0..3` stationary-`B` `32`-cycle `M`-streaming GEMM stage body (`96%+` systolic efficiency).
///
/// # Arguments
///
/// * `out` - Destination VLIW bundle list.
/// * `generation` - Target [`TpuGeneration`] (`V5e` or `V5p`).
/// * `family` - Target [`Silicon64Family`] (`Vxc`).
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `st` - [`SiliconGemmStageSpec`] stage geometry descriptor (`M, N, K` multiples of `512`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
pub(super) fn emit_vxc_macro_stage_body(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let split_megacore = generation == TpuGeneration::V5p && st.rows_m >= 1024;
    let per_core_m = if split_megacore {
        st.rows_m / 2
    } else {
        st.rows_m
    };
    if split_megacore {
        let lhs_half_gran = (per_core_m / 16) * (st.inner_k / 128) * 128;
        let out_half_gran = if st.pack_output_bf16 {
            (per_core_m / 16) * (st.cols_n / 128) * 128
        } else {
            (per_core_m / 8) * (st.cols_n / 128) * 128
        };
        emit_set_const_u32_64(out, family, tpl, 25, lhs_half_gran)?;
        emit_set_const_u32_64(out, family, tpl, 26, out_half_gran)?;
        let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_cmp.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 3), ("x", 27), ("y", 48)],
        )?;
        out.push(b_cmp.finish_vec());
        push_nops_64(out, family, tpl, 2);
        let mut b_adj = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_adj.emit_inst(
            Silicon64Inst::S0IntAdd,
            3,
            false,
            &[("dest", 0), ("x", 0), ("y", 25)],
        )?;
        b_adj.emit_inst(
            Silicon64Inst::S1IntAdd,
            3,
            false,
            &[("dest", 2), ("x", 2), ("y", 26)],
        )?;
        out.push(b_adj.finish_vec());
    } else if generation == TpuGeneration::V5p {
        let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_cmp.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 4), ("x", 27), ("y", 48)],
        )?;
        out.push(b_cmp.finish_vec());
    }

    let k_macro = if (st.inner_k % 1024) == 0 {
        1024_u32
    } else {
        512_u32
    };
    let n_macro = if (st.cols_n % 1024) == 0 && k_macro == 1024 {
        1024_u32
    } else {
        512_u32
    };
    let m_macro = if (per_core_m % 2048) == 0 {
        2048_u32
    } else if (per_core_m % 1024) == 0 {
        1024_u32
    } else {
        512_u32
    };

    let m_macros = per_core_m / m_macro;
    let n_macros = st.cols_n / n_macro;
    let k_macros = st.inner_k / k_macro;
    let k_tile_cols = st.inner_k / 128;
    let n_tile_cols = st.cols_n / 128;

    let a_macro_gran = (m_macro / 16) * k_macro;
    let b_macro_gran = (k_macro / 16) * n_macro;
    let c_macro_gran = if st.pack_output_bf16 {
        (m_macro / 16) * n_macro
    } else {
        (m_macro / 8) * n_macro
    };

    let a_m_step = (m_macro / 16) * k_tile_cols * 128;
    let c_m_step = if st.pack_output_bf16 {
        (m_macro / 16) * n_tile_cols * 128
    } else {
        (m_macro / 8) * n_tile_cols * 128
    };
    let b_k_step = (k_macro / 16) * n_tile_cols * 128;

    let m_tiles = m_macro / 128;
    let n_pairs = n_macro / 256;
    let k_pairs = k_macro / 256;
    let total_pairs = k_pairs * n_pairs;
    let a_tr_stride = (k_macro / 128) * 8;
    let b_tr_stride = (n_macro / 128) * 8;
    let c_band_stride = (n_macro / 128) * 8;
    let b_kp_shift: u32 = if n_macro == 1024 { 10 } else { 9 };

    let async_c_wb = st.pack_output_bf16 && (generation != TpuGeneration::V5p || split_megacore);
    let even_multi_km = k_macros >= 2 && (k_macros & 1) == 0;

    // Issue initial `(m_blk = 0, n_blk = 0)` `km = 0` prefetch into PING (`A_PING = 0` on sf=53,
    // `B_PING = 131_072` on sf=54) once before `m_loop`; every subsequent macro-tile's `km = 0`
    // prefetch is overlapped with the preceding macro-tile's compute / pack!
    emit_set_const_u32_64(out, family, tpl, 14, 0)?;
    emit_set_const_u32_64(out, family, tpl, 15, 131_072)?;
    emit_set_const_u32_64(out, family, tpl, 18, k_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 19, k_macro)?;
    emit_set_const_u32_64(out, family, tpl, 20, k_macro / 16)?;
    emit_set_const_u32_64(out, family, tpl, 21, n_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 29, n_macro)?;
    emit_set_const_u32_64(out, family, tpl, 30, n_macro / 16)?;
    push_nops_64(out, family, tpl, 2);
    {
        let mut da0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        da0.emit_single_strided_dma_32b(0, 14, a_macro_gran, 53, 18, 19, 20, true)?;
        out.push(da0.finish_vec());
        let mut db0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        db0.emit_single_strided_dma_32b(1, 15, b_macro_gran, 54, 21, 29, 30, true)?;
        out.push(db0.finish_vec());
    }
    if async_c_wb {
        let mut b_seed = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_seed.set_imm(0, c_macro_gran);
        b_seed.set_imm(1, 55);
        b_seed.emit_inst(
            Silicon64Inst::VmAddSync,
            14,
            false,
            &[("sync_flag_number", 6), ("operand", 5)],
        )?;
        out.push(b_seed.finish_vec());
    }

    emit_set_const_u32_64(out, family, tpl, 3, 0)?;
    emit_set_const_u32_64(out, family, tpl, 4, m_macros)?;
    {
        let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bm.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 5), ("x", 0), ("y", 48)])?;
        bm.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 6), ("x", 2), ("y", 48)])?;
        out.push(bm.finish_vec());
    }
    let m_loop_pc = out.len();

    emit_set_const_u32_64(out, family, tpl, 7, 0)?;
    emit_set_const_u32_64(out, family, tpl, 8, n_macros)?;
    {
        let mut bn = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bn.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 9), ("x", 1), ("y", 48)])?;
        bn.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 10), ("x", 6), ("y", 48)])?;
        out.push(bn.finish_vec());
    }
    let n_loop_pc = out.len();

    {
        let mut bk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bk.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 12), ("x", 5), ("y", 48)])?;
        bk.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 13), ("x", 9), ("y", 48)])?;
        out.push(bk.finish_vec());
    }

    emit_set_const_u32_64(out, family, tpl, 11, 0)?;
    emit_set_const_u32_64(out, family, tpl, 28, k_macros)?;
    let km_loop_pc = out.len();

    {
        let mut parity_calc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        parity_calc.emit_inst(Silicon64Inst::S0BitAnd, 14, false, &[("dest", 22), ("x", 11), ("y", 49)])?;
        parity_calc.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 23), ("x", 11), ("y", 49)])?;
        out.push(parity_calc.finish_vec());
        push_nops_64(out, family, tpl, 1);
        let mut pred_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        pred_cmp.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 7), ("x", 22), ("y", 48)],
        )?;
        pred_cmp.emit_inst(
            Silicon64Inst::S1CmpIntLt,
            14,
            false,
            &[("pdst", 8), ("x", 23), ("y", 28)],
        )?;
        out.push(pred_cmp.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }

    emit_add_const_64(out, family, tpl, 12, k_macro)?;
    emit_add_const_64(out, family, tpl, 13, b_k_step)?;
    {
        emit_set_const_u32_64(out, family, tpl, 14, 196_608)?;
        emit_set_const_u32_64(out, family, tpl, 15, 327_680)?;
        let mut b_ov0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_ov0.emit_inst(Silicon64Inst::S0MoveY, 7, false, &[("dest", 14), ("y", 48)])?;
        out.push(b_ov0.finish_vec());
        let mut b_ov1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_ov1.set_imm(0, 131_072);
        b_ov1.emit_inst(Silicon64Inst::S0MoveY, 7, false, &[("dest", 15), ("y", 32)])?;
        out.push(b_ov1.finish_vec());
        emit_set_const_u32_64(out, family, tpl, 18, k_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 19, k_macro)?;
        emit_set_const_u32_64(out, family, tpl, 20, k_macro / 16)?;
        emit_set_const_u32_64(out, family, tpl, 21, n_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 29, n_macro)?;
        emit_set_const_u32_64(out, family, tpl, 30, n_macro / 16)?;
        push_nops_64(out, family, tpl, 2);

        let sk_pf_br = emit_placeholder_branch_64(out, family, tpl, 8, true)?;

        let mut lhs_pong_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_pong_dma.emit_single_strided_dma_32b(12, 14, a_macro_gran, 56, 18, 19, 20, true)?;
        lhs_pong_dma.set_dma_predicate(7, true);
        out.push(lhs_pong_dma.finish_vec());

        let mut rhs_pong_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        rhs_pong_dma.emit_single_strided_dma_32b(13, 15, b_macro_gran, 57, 21, 29, 30, true)?;
        rhs_pong_dma.set_dma_predicate(7, true);
        out.push(rhs_pong_dma.finish_vec());

        let mut lhs_ping_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_ping_dma.emit_single_strided_dma_32b(12, 14, a_macro_gran, 53, 18, 19, 20, true)?;
        lhs_ping_dma.set_dma_predicate(7, false);
        out.push(lhs_ping_dma.finish_vec());

        let mut rhs_ping_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        rhs_ping_dma.emit_single_strided_dma_32b(13, 15, b_macro_gran, 54, 21, 29, 30, true)?;
        rhs_ping_dma.set_dma_predicate(7, false);
        out.push(rhs_ping_dma.finish_vec());

        if even_multi_km {
            let join_pf_br = emit_placeholder_branch_64(out, family, tpl, 14, false)?;
            let last_km_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_pf_br, last_km_pf_pc);
            emit_vxc_next_tile_km0_ping_prefetch(
                out,
                family,
                tpl,
                a_macro_gran,
                b_macro_gran,
                a_m_step,
                n_macro,
            )?;
            let after_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, join_pf_br, after_pf_pc);
        } else {
            let after_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_pf_br, after_pf_pc);
        }

        emit_set_const_u32_64(out, family, tpl, 16, 0)?;
        emit_set_const_u32_64(out, family, tpl, 17, 8192)?;
        let mut lhs_sub_mv = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_sub_mv.set_imm(0, 12_288);
        lhs_sub_mv.emit_inst(Silicon64Inst::S0MoveY, 7, false, &[("dest", 16), ("y", 32)])?;
        out.push(lhs_sub_mv.finish_vec());
        let mut rhs_sub_mv = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        rhs_sub_mv.set_imm(0, 20_480);
        rhs_sub_mv.emit_inst(Silicon64Inst::S0MoveY, 7, false, &[("dest", 17), ("y", 32)])?;
        out.push(rhs_sub_mv.finish_vec());

        let pong_wait_br = emit_placeholder_branch_64(out, family, tpl, 7, false)?;
        emit_wait_and_reset_sync_64(out, family, tpl, 53, a_macro_gran)?;
        emit_wait_and_reset_sync_64(out, family, tpl, 54, b_macro_gran)?;
        let wait_done_br = emit_placeholder_branch_64(out, family, tpl, 14, false)?;

        let pong_wait_pc = out.len();
        patch_forward_branch_target_64(out, family, pong_wait_br, pong_wait_pc);
        emit_wait_and_reset_sync_64(out, family, tpl, 56, a_macro_gran)?;
        emit_wait_and_reset_sync_64(out, family, tpl, 57, b_macro_gran)?;
        let wait_done_pc = out.len();
        patch_forward_branch_target_64(out, family, wait_done_br, wait_done_pc);
    }

    // Zero `v40..v47` (`C_old` preload bank) once so `km == 0 && kp == 0` accumulates against `0.0` without VMEM zeroing!
    for pair_i in 0..4_u64 {
        let ve = 40 + pair_i * 2;
        let vo = ve + 1;
        let mut bz = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bz.emit_inst(
            Silicon64Inst::Va0BitXor,
            14,
            false,
            &[("dest", ve), ("x", ve), ("y_src", 0), ("y_vreg", ve)],
        )?;
        bz.emit_inst(
            Silicon64Inst::Va1BitXor,
            14,
            false,
            &[("dest", vo), ("x", vo), ("y_src", 0), ("y_vreg", vo)],
        )?;
        out.push(bz.finish_vec());
    }

    // Prologue: load all 32 `B[0, 0]` VREGs (`s17`) into distinct idle VREGs (`v0..v7, v24..v39, v48..v55`)
    // and push into `MSRA` of `MXU 0..3` (`VE0 -> {0, 2}`, `VE1 -> {1, 3}`), co-loading `A[0, 0]` `r = 0..6`!
    emit_vxc_km_prologue_push_b0_and_a0(out, family, tpl, a_tr_stride, b_tr_stride)?;

    // Initialize continuous `(kp, np)` M-stream scalar & predicate conveyor belt
    emit_set_const_u32_64(out, family, tpl, 18, 0)?;
    emit_set_const_u32_64(out, family, tpl, 19, 0)?;
    emit_set_const_u32_64(out, family, tpl, 20, 0)?;
    emit_set_const_u32_64(out, family, tpl, 24, VXC_C_MACRO_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 25, VXC_C_MACRO_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 26, VXC_C_MACRO_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 30, 0)?;
    emit_set_const_u32_64(out, family, tpl, 31, 1)?;
    {
        let mut bi0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bi0.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 22), ("y", 16)])?;
        bi0.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 23), ("x", 16), ("y", 48)])?;
        out.push(bi0.finish_vec());
        let mut bi1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bi1.set_imm(0, 16);
        bi1.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 29), ("x", 17), ("y", 32)])?;
        out.push(bi1.finish_vec());
        emit_add_const_64(out, family, tpl, 23, 8 * a_tr_stride)?;
        let mut bp0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bp0.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 5), ("x", 18), ("y", 48)])?;
        bp0.emit_inst(Silicon64Inst::S1CmpIntLt, 14, false, &[("pdst", 6), ("x", 18), ("y", 48)])?;
        out.push(bp0.finish_vec());
        let mut bp1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bp1.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 7), ("x", 11), ("y", 48)])?;
        bp1.emit_inst(Silicon64Inst::S1CmpIntLt, 14, false, &[("pdst", 9), ("x", 18), ("y", 49)])?;
        out.push(bp1.finish_vec());
        let mut bp2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bp2.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 8), ("x", 11), ("y", 48)])?;
        out.push(bp2.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }

    let pair_loop_pc = out.len();

    // 1. `m = 0` (`32` bundles: latches `MSRA -> GMR` on `r = 0`, drains previous pair's `m = M - 1`, preloads `next B[0..7]`)
    emit_vxc_m_stream_32_step(
        out,
        family,
        tpl,
        VxcMStreamStepMode::FirstM0,
        a_tr_stride,
        b_tr_stride,
        c_band_stride,
    )?;
    {
        let mut bt = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bt.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 7), ("x", 14), ("y", 48)])?;
        bt.emit_inst(Silicon64Inst::S1CmpIntLt, 14, false, &[("pdst", 5), ("x", 21), ("y", 49)])?;
        out.push(bt.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }

    // 2. `m = 1 .. M - 2` (`32`-bundle hardware loop with `S0BranchRel` at `t = 27` -> `0` branch overhead!)
    let m_mid_loop_pc = out.len();
    emit_vxc_m_stream_32_step(
        out,
        family,
        tpl,
        VxcMStreamStepMode::MidLoop {
            m_mid_limit: m_tiles - 2,
            loop_pc: m_mid_loop_pc,
        },
        a_tr_stride,
        b_tr_stride,
        c_band_stride,
    )?;

    // 3. `m = M - 1` (`32` bundles: dual-pushes `next B[0..31]` on `(VE0, VE1)` at odd `t`, rolling-loads `next B[8..31]`, preloads `next A[0]`)
    emit_vxc_m_stream_32_step(
        out,
        family,
        tpl,
        VxcMStreamStepMode::LastM,
        a_tr_stride,
        b_tr_stride,
        c_band_stride,
    )?;

    // Advance `(kp, np)` pair state and branch back to `pair_loop_pc` while `pair_idx < total_pairs`
    {
        let mut bs0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs0.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 20), ("x", 20), ("y", 49)])?;
        bs0.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 18), ("x", 30), ("y", 48)])?;
        out.push(bs0.finish_vec());

        let mut bs1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs1.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 7), ("x", 14), ("y", 48)])?;
        bs1.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 19), ("x", 31), ("y", 48)])?;
        out.push(bs1.finish_vec());

        let mut bs2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs2.set_imm(0, total_pairs);
        bs2.emit_inst(Silicon64Inst::S0CmpIntLt, 14, false, &[("pdst", 2), ("x", 20), ("y", 32)])?;
        bs2.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 15), ("x", 20), ("y", 49)])?;
        out.push(bs2.finish_vec());

        let mut bs3 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs3.emit_inst(Silicon64Inst::S0BitOr, 14, false, &[("dest", 14), ("x", 11), ("y", 18)])?;
        bs3.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 31), ("x", 31), ("y", 49)])?;
        out.push(bs3.finish_vec());

        let mut bs4 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs4.set_imm(0, total_pairs);
        bs4.emit_inst(Silicon64Inst::S0CmpIntLt, 14, false, &[("pdst", 9), ("x", 15), ("y", 32)])?;
        out.push(bs4.finish_vec());

        let mut bs5 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs5.set_imm(0, n_pairs);
        bs5.emit_inst(Silicon64Inst::S0CmpIntNe, 14, false, &[("pdst", 8), ("x", 14), ("y", 48)])?;
        bs5.emit_inst(Silicon64Inst::S1CmpIntLt, 14, false, &[("pdst", 11), ("x", 31), ("y", 32)])?;
        out.push(bs5.finish_vec());

        let mut bs6 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs6.set_imm(0, 8 * a_tr_stride);
        bs6.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 23), ("x", 22), ("y", 32)])?;
        out.push(bs6.finish_vec());

        let mut bs7 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs7.emit_inst(Silicon64Inst::S0Shl, 14, false, &[("dest", 24), ("x", 19), ("y", 52)])?;
        out.push(bs7.finish_vec());

        let mut bs8 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs8.emit_inst(Silicon64Inst::S0MoveY, 11, true, &[("dest", 31), ("y", 48)])?;
        bs8.emit_inst(Silicon64Inst::S1IntAdd, 11, true, &[("dest", 30), ("x", 30), ("y", 49)])?;
        out.push(bs8.finish_vec());

        let mut bs9 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs9.set_imm(0, VXC_C_MACRO_SUB);
        bs9.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 24), ("x", 24), ("y", 32)])?;
        out.push(bs9.finish_vec());

        let mut nxt_b_shl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        nxt_b_shl.set_imm(0, b_kp_shift);
        nxt_b_shl.emit_inst(Silicon64Inst::S0Shl, 14, false, &[("dest", 29), ("x", 30), ("y", 32)])?;
        out.push(nxt_b_shl.finish_vec());
        let mut nxt_np_shl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        nxt_np_shl.emit_inst(Silicon64Inst::S0Shl, 14, false, &[("dest", 15), ("x", 31), ("y", 52)])?;
        out.push(nxt_np_shl.finish_vec());

        let br_pair_pc = out.len();
        #[allow(clippy::cast_sign_loss)]
        let rel_pair = ((i32::try_from(pair_loop_pc)
            .unwrap_or(0)
            .wrapping_sub(i32::try_from(br_pair_pc).unwrap_or(0))) as u32)
            & 0x000F_FFFF;
        let mut b_br = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_br.set_imm(0, rel_pair);
        b_br.emit_inst(Silicon64Inst::S0BranchRel, 2, false, &[])?;
        out.push(b_br.finish_vec());

        // 4 delay slots of `S0BranchRel(p2)`: `s29` written at slot 3 has 2 full cycles before `FirstM0` `t = 0`!
        let mut nxt_b_base = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        nxt_b_base.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 29), ("x", 17), ("y", 29)])?;
        out.push(nxt_b_base.finish_vec());
        push_nops_64(out, family, tpl, 1);
        let mut nxt_b_fin = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        nxt_b_fin.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 29), ("x", 29), ("y", 15)])?;
        out.push(nxt_b_fin.finish_vec());
        push_nops_64(out, family, tpl, 1);
    }

    // Drain final `S - 2` wrap-around (`t = 0..7`) + final `S - 1` (`t = 0..39`, `40` bundles)
    emit_vxc_km_drain_epilogue_40(out, family, tpl, c_band_stride)?;

    emit_loop_latch_64(out, family, tpl, 11, 28, 2, km_loop_pc)?;

    if !even_multi_km {
        emit_set_const_u32_64(out, family, tpl, 18, k_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 19, k_macro)?;
        emit_set_const_u32_64(out, family, tpl, 20, k_macro / 16)?;
        emit_set_const_u32_64(out, family, tpl, 21, n_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 29, n_macro)?;
        emit_set_const_u32_64(out, family, tpl, 30, n_macro / 16)?;
        emit_vxc_next_tile_km0_ping_prefetch(
            out,
            family,
            tpl,
            a_macro_gran,
            b_macro_gran,
            a_m_step,
            n_macro,
        )?;
    }

    if async_c_wb {
        emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
        emit_pack_c_macro_f32_to_bf16_64(
            out,
            family,
            tpl,
            VXC_C_MACRO_SUB,
            VXC_C_WB_SUB,
            m_macro / 16,
            n_macro / 128,
        )?;
        emit_set_const_u32_64(out, family, tpl, 14, VXC_C_WB_GRAN)?;
        emit_set_const_u32_64(out, family, tpl, 21, n_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 29, n_macro)?;
        emit_set_const_u32_64(out, family, tpl, 30, n_macro / 16)?;
        push_nops_64(out, family, tpl, 2);
        let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        dc.emit_single_strided_dma_32b(14, 10, c_macro_gran, 55, 29, 21, 30, false)?;
        out.push(dc.finish_vec());
    } else {
        let wb_vmem_gran = if st.pack_output_bf16 {
            emit_pack_c_macro_f32_to_bf16_64(
                out,
                family,
                tpl,
                VXC_C_MACRO_SUB,
                VXC_C_WB_SUB,
                m_macro / 16,
                n_macro / 128,
            )?;
            VXC_C_WB_GRAN
        } else {
            VXC_C_MACRO_GRAN
        };

        emit_set_const_u32_64(out, family, tpl, 14, wb_vmem_gran)?;
        emit_set_const_u32_64(out, family, tpl, 21, n_tile_cols * 128)?;
        emit_set_const_u32_64(out, family, tpl, 29, n_macro)?;
        emit_set_const_u32_64(out, family, tpl, 30, n_macro / 16)?;
        push_nops_64(out, family, tpl, 2);
        let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        dc.emit_single_strided_dma_32b(14, 10, c_macro_gran, 55, 29, 21, 30, false)?;
        if generation == TpuGeneration::V5p && !split_megacore {
            dc.set_dma_predicate(4, true);
            out.push(dc.finish_vec());
            let sk_wb_br = emit_placeholder_branch_64(out, family, tpl, 4, false)?;
            emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
            let after_wb_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_wb_br, after_wb_pc);
        } else {
            out.push(dc.finish_vec());
            emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
        }
    }

    emit_add_const_64(out, family, tpl, 9, n_macro)?;
    emit_add_const_64(out, family, tpl, 10, n_macro)?;
    emit_loop_latch_64(out, family, tpl, 7, 8, 5, n_loop_pc)?;

    emit_add_const_64(out, family, tpl, 5, a_m_step)?;
    emit_add_const_64(out, family, tpl, 6, c_m_step)?;
    emit_loop_latch_64(out, family, tpl, 3, 4, 6, m_loop_pc)?;

    if async_c_wb {
        emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
    }
    Ok(())
}

/// Loads all `32` `B[0, 0]` weight VREGs (`s17`) into distinct idle VREGs (`v0..v7, v24..v39, v48..v55`),
/// pushes them into `MSRA` of `MXU 0..3` (`VE0 -> {0, 2}`, `VE1 -> {1, 3}`), and co-loads `A[0, 0]` `r = 0..6`.
fn emit_vxc_km_prologue_push_b0_and_a0(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    a_tr_stride: u32,
    b_tr_stride: u32,
) -> LibTpuResult<()> {
    let b_vreg_for = |w: usize| -> u64 {
        if w < 8 {
            w as u64
        } else if w < 24 {
            (16 + w) as u64
        } else {
            (24 + w) as u64
        }
    };
    let mut b_loads: [(u64, u32); 32] = [(0, 0); 32];
    for (w, slot) in b_loads.iter_mut().enumerate() {
        *slot = (b_vreg_for(w), vxc_b_pair_load_disp(w, b_tr_stride));
    }
    for chunk in b_loads.chunks(3) {
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_vs(0, 17);
        for (si, &(vr, disp)) in chunk.iter().enumerate() {
            bl.set_imm(si + 1, disp);
            let inst = match si {
                0 => Silicon64Inst::Vl0LoadBase,
                1 => Silicon64Inst::Vl1LoadBase,
                _ => Silicon64Inst::VmLoadBase,
            };
            bl.emit_inst(
                inst,
                14,
                false,
                &[
                    ("dest_vreg", vr),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", (si as u64) + 2),
                ],
            )?;
        }
        out.push(bl.finish_vec());
    }
    push_nops_64(out, family, tpl, 4);

    let mut a0_loads: [(u64, u32); 14] = [(0, 0); 14];
    for r in 0..7_usize {
        let r_u32 = u32::try_from(r).unwrap_or(0);
        if let Some(s0) = a0_loads.get_mut(r * 2) {
            *s0 = ((8 + r) as u64, r_u32 * a_tr_stride);
        }
        if let Some(s1) = a0_loads.get_mut(r * 2 + 1) {
            *s1 = ((16 + r) as u64, r_u32 * a_tr_stride + 8);
        }
    }

    for ps in 0..16_usize {
        let w0 = ps * 2;
        let w1 = w0 + 1;
        let u0 = (w0 % 4) as u64;
        let u1 = (w1 % 4) as u64;
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if ps < 7
            && let (Some(&(av0, ad0)), Some(&(av1, ad1))) =
                (a0_loads.get(ps * 2), a0_loads.get(ps * 2 + 1))
        {
            bp.set_vs(0, 16);
            bp.set_imm(1, ad0);
            bp.set_imm(2, ad1);
            bp.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", av0),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            bp.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", av1),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
        }
        bp.emit_inst(
            Silicon64Inst::Ve0PushMatrixBf16,
            14,
            false,
            &[("vex_source", 5), ("mxu_unit", u0), ("v2_y_vreg", b_vreg_for(w0))],
        )?;
        bp.emit_inst(
            Silicon64Inst::Ve1PushMatrixBf16,
            14,
            false,
            &[("vex_source", 6), ("mxu_unit", u1), ("v2_x", b_vreg_for(w1))],
        )?;
        out.push(bp.finish_vec());
    }
    Ok(())
}

/// Emits one `32`-bundle (`32`-cycle) modulo-scheduled `M`-stream step (`FirstM0`, `MidLoop`, or `LastM`),
/// dual-issuing `VE0` (`mxu 0/2`) + `VE1` (`mxu 1/3`) `MatmulBf16` on all `16` even cycles and
/// dual-issuing `VE0` (`mxu 0/2`) + `VE1` (`mxu 1/3`) `PushMatrixBf16` on all `16` odd cycles of `LastM`,
/// alongside `VR0+VR1` (`64` pops), `VA0+VA1` (`64` `F32Add`s), `VS` (`32` `C` stores), `VL0+VL1+VM`, and `S0+S1`.
#[allow(clippy::too_many_lines)]
fn emit_vxc_m_stream_32_step(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    mode: VxcMStreamStepMode,
    a_tr_stride: u32,
    b_tr_stride: u32,
    c_band_stride: u32,
) -> LibTpuResult<()> {
    let s1_pred: u8 = if matches!(mode, VxcMStreamStepMode::FirstM0) {
        5
    } else {
        14
    };
    for t in 0..32_usize {
        let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b.set_vs(0, 25);
        b.set_vs(1, 26);
        b.set_vs(2, if t == 1 { 22 } else { 23 });
        b.set_vs(3, 29);

        // 1. Even cycles `t = 0, 2, ..., 30`: dual-issue `Ve0MatmulBf16[Start]` (`mxu = 0/2`) +
        //    `Ve1MatmulBf16[Start]` (`mxu = 1/3`).
        //    Odd cycles `t = 1, 3, ..., 31` (`LastM` only, `pred = 9`): dual-issue
        //    `Ve0PushMatrixBf16` (`mxu_unit = 0/2`) + `Ve1PushMatrixBf16` (`mxu_unit = 1/3`).
        if (t & 1) == 0 {
            let e = t / 2;
            let r_mm = (e / 2) as u64;
            let mxu_base = ((e % 2) * 2) as u64;
            let a_vr = if mxu_base == 0 { 8 + r_mm } else { 16 + r_mm };
            let (ve0_op, ve1_op) = if matches!(mode, VxcMStreamStepMode::FirstM0) && r_mm == 0 {
                (
                    Silicon64Inst::Ve0MatmulBf16Start,
                    Silicon64Inst::Ve1MatmulBf16Start,
                )
            } else {
                (Silicon64Inst::Ve0MatmulBf16, Silicon64Inst::Ve1MatmulBf16)
            };
            b.emit_inst(
                ve0_op,
                14,
                false,
                &[("vex_source", 5), ("mxu", mxu_base), ("v2_y_vreg", a_vr)],
            )?;
            b.emit_inst(
                ve1_op,
                14,
                false,
                &[("vex_source", 6), ("mxu", mxu_base + 1), ("v2_x", a_vr)],
            )?;
        } else if matches!(mode, VxcMStreamStepMode::LastM) {
            let o = t / 2;
            let w0 = o * 2;
            let w1 = w0 + 1;
            let mxu_base = ((o % 2) * 2) as u64;
            b.emit_inst(
                Silicon64Inst::Ve0PushMatrixBf16,
                9,
                false,
                &[
                    ("vex_source", 5),
                    ("mxu_unit", mxu_base),
                    ("v2_y_vreg", (w0 % 8) as u64),
                ],
            )?;
            b.emit_inst(
                Silicon64Inst::Ve1PushMatrixBf16,
                9,
                false,
                &[
                    ("vex_source", 6),
                    ("mxu_unit", mxu_base + 1),
                    ("v2_x", (w1 % 8) as u64),
                ],
            )?;
        }

        // 2. VS: Store C_final (`t = 0..7` wrap-around S-2 on vs1=s26 pred=6; `t = 8..15` S-1 on vs0=s25; `t = 16..31` S-1 on vs1=s26)
        let (store_pred, store_vs, st_band) = if t < 8 {
            (6_u8, 1_u64, 12 + (t / 2))
        } else if t < 16 {
            (s1_pred, 0_u64, (t - 8) / 2)
        } else {
            (s1_pred, 1_u64, (t - 8) / 2)
        };
        let st_sl = (st_band % 4) as u64;
        let st_band_u32 = u32::try_from(st_band).unwrap_or(0);
        let (st_vreg, st_disp) = if (t & 1) == 0 {
            (56 + st_sl, st_band_u32 * c_band_stride)
        } else {
            (60 + st_sl, st_band_u32 * c_band_stride + 8)
        };
        b.set_imm(1, st_disp);
        b.emit_inst(
            Silicon64Inst::VsStoreBase,
            store_pred,
            false,
            &[
                ("source_vreg", st_vreg),
                ("stride", 0),
                ("base_address", store_vs),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;

        // 3. VA0 & VA1: F32Add (even t: Add1 `c_old + m01`; odd t: Add2 `c_part + m23`)
        if (t & 1) == 0 {
            let (a1_pred, b_a1) = if t == 0 {
                (6_u8, 15_usize)
            } else {
                (s1_pred, (t - 2) / 2)
            };
            let sl = (b_a1 % 4) as u64;
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                a1_pred,
                false,
                &[("dest", 48 + sl), ("x", 40 + sl), ("y_src", 0), ("y_vreg", 24 + sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Va1F32Add,
                a1_pred,
                false,
                &[("dest", 52 + sl), ("x", 44 + sl), ("y_src", 0), ("y_vreg", 28 + sl)],
            )?;
        } else {
            let (a2_pred, b_a2) = if t < 5 {
                (6_u8, 14 + (t / 2))
            } else {
                (s1_pred, (t - 5) / 2)
            };
            let sl = (b_a2 % 4) as u64;
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                a2_pred,
                false,
                &[("dest", 56 + sl), ("x", 48 + sl), ("y_src", 0), ("y_vreg", 32 + sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Va1F32Add,
                a2_pred,
                false,
                &[("dest", 60 + sl), ("x", 52 + sl), ("y_src", 0), ("y_vreg", 36 + sl)],
            )?;
        }

        // 4. VR0 & VR1: Pop S-1 MXU FIFOs (`(0, 1)` on even t, `(2, 3)` on odd t)
        let b_pop = t / 2;
        let pop_sl = (b_pop % 4) as u64;
        if (t & 1) == 0 {
            b.emit_inst(
                Silicon64Inst::Vr0PopMxuResult,
                s1_pred,
                false,
                &[("unit", 0), ("dest", 24 + pop_sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Vr1PopMxuResult,
                s1_pred,
                false,
                &[("unit", 1), ("dest", 28 + pop_sl)],
            )?;
        } else {
            b.emit_inst(
                Silicon64Inst::Vr0PopMxuResult,
                s1_pred,
                false,
                &[("unit", 2), ("dest", 32 + pop_sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Vr1PopMxuResult,
                s1_pred,
                false,
                &[("unit", 3), ("dest", 36 + pop_sl)],
            )?;
        }

        // 5. VL0 & VL1 & VM: VMEM Loads (`imm2/3/4` -> `offset = 3/4/5`)
        if (t & 1) == 0 {
            let ld_vs = u64::from(t >= 16);
            let b_ld_u32 = u32::try_from(b_pop).unwrap_or(0);
            b.set_imm(2, b_ld_u32 * c_band_stride);
            b.set_imm(3, b_ld_u32 * c_band_stride + 8);
            b.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                7,
                false,
                &[
                    ("dest_vreg", 40 + pop_sl),
                    ("stride", 0),
                    ("base_address", ld_vs),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
            b.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                7,
                false,
                &[
                    ("dest_vreg", 44 + pop_sl),
                    ("stride", 0),
                    ("base_address", ld_vs),
                    ("sublane_mask", 0),
                    ("offset", 4),
                ],
            )?;
        } else if t == 1 {
            b.set_imm(2, 7 * a_tr_stride);
            b.set_imm(3, 7 * a_tr_stride + 8);
            b.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", 15),
                    ("stride", 0),
                    ("base_address", 2),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
            b.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", 23),
                    ("stride", 0),
                    ("base_address", 2),
                    ("sublane_mask", 0),
                    ("offset", 4),
                ],
            )?;
        } else if matches!(t, 5 | 9 | 13 | 17 | 21 | 25 | 29) {
            let r_nx = (t - 5) / 4;
            let r_nx_u32 = u32::try_from(r_nx).unwrap_or(0);
            let a_nx_pred = if matches!(mode, VxcMStreamStepMode::LastM) {
                9_u8
            } else {
                14_u8
            };
            b.set_imm(2, r_nx_u32 * a_tr_stride);
            b.set_imm(3, r_nx_u32 * a_tr_stride + 8);
            b.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                a_nx_pred,
                false,
                &[
                    ("dest_vreg", (8 + r_nx) as u64),
                    ("stride", 0),
                    ("base_address", 2),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
            b.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                a_nx_pred,
                false,
                &[
                    ("dest_vreg", (16 + r_nx) as u64),
                    ("stride", 0),
                    ("base_address", 2),
                    ("sublane_mask", 0),
                    ("offset", 4),
                ],
            )?;
        }

        // Rolling `next B` preload (`FirstM0` `t = 0..8` preloads `w = 0..8` -> `v0..v7`;
        // `LastM` `t = 2..26` loads `w = 8..32` -> `v_{(t + 6) % 8}`, `1..2` cycles after old push & `6..7` cycles before next push!)
        if matches!(mode, VxcMStreamStepMode::FirstM0) && t < 8 {
            b.set_imm(4, vxc_b_pair_load_disp(t, b_tr_stride));
            b.emit_inst(
                Silicon64Inst::VmLoadBase,
                9,
                false,
                &[
                    ("dest_vreg", t as u64),
                    ("stride", 0),
                    ("base_address", 3),
                    ("sublane_mask", 0),
                    ("offset", 5),
                ],
            )?;
        } else if matches!(mode, VxcMStreamStepMode::LastM) && (2..26).contains(&t) {
            let w_next = t + 6;
            b.set_imm(4, vxc_b_pair_load_disp(w_next, b_tr_stride));
            b.emit_inst(
                Silicon64Inst::VmLoadBase,
                9,
                false,
                &[
                    ("dest_vreg", (w_next % 8) as u64),
                    ("stride", 0),
                    ("base_address", 3),
                    ("sublane_mask", 0),
                    ("offset", 5),
                ],
            )?;
        }

        // 6. S0 & S1: Scalar pointer & predicate conveyor belt (`imm0` exclusively!)
        let cur_pc = out.len();
        emit_vxc_step_scalar_ops(&mut b, mode, t, cur_pc, a_tr_stride, c_band_stride)?;
        out.push(b.finish_vec());
    }
    Ok(())
}

/// Emits the cycle-exact `S0`/`S1` scalar conveyor-belt operations at cycle `t` (`0..32`).
fn emit_vxc_step_scalar_ops(
    b: &mut SiliconBundleBuilder64,
    mode: VxcMStreamStepMode,
    t: usize,
    cur_pc: usize,
    a_tr_stride: u32,
    c_band_stride: u32,
) -> LibTpuResult<()> {
    match t {
        6 => {
            b.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 22), ("y", 23)])?;
        }
        10 => {
            b.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 26), ("y", 25)])?;
        }
        18 => {
            b.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 25), ("y", 24)])?;
        }
        _ => {}
    }
    match mode {
        VxcMStreamStepMode::FirstM0 => match t {
            22 => {
                b.set_imm(0, 16 * c_band_stride);
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 24), ("x", 24), ("y", 32)],
                )?;
            }
            24 => {
                b.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 21), ("y", 48)])?;
                b.emit_inst(Silicon64Inst::S1MoveY, 14, false, &[("dest", 14), ("y", 48)])?;
            }
            28 => {
                b.emit_inst(Silicon64Inst::S0MoveY, 8, false, &[("dest", 14), ("y", 49)])?;
            }
            30 => {
                b.set_imm(0, 8 * a_tr_stride);
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 23), ("x", 23), ("y", 32)],
                )?;
            }
            _ => {}
        },
        VxcMStreamStepMode::MidLoop {
            m_mid_limit,
            loop_pc,
        } => match t {
            12 => {
                b.emit_inst(
                    Silicon64Inst::S0CmpIntNe,
                    14,
                    false,
                    &[("pdst", 6), ("x", 24), ("y", 48)],
                )?;
            }
            14 => {
                b.emit_inst(
                    Silicon64Inst::S0Shl,
                    14,
                    false,
                    &[("dest", 15), ("x", 30), ("y", 52)],
                )?;
            }
            16 => {
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 21), ("x", 21), ("y", 49)],
                )?;
            }
            20 => {
                b.set_imm(0, m_mid_limit);
                b.emit_inst(
                    Silicon64Inst::S0CmpIntLt,
                    14,
                    false,
                    &[("pdst", 10), ("x", 21), ("y", 32)],
                )?;
            }
            22 => {
                b.set_imm(0, 16 * c_band_stride);
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 24), ("x", 24), ("y", 32)],
                )?;
            }
            24 => {
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 15), ("x", 16), ("y", 15)],
                )?;
            }
            27 => {
                #[allow(clippy::cast_sign_loss)]
                let rel = ((i32::try_from(loop_pc)
                    .unwrap_or(0)
                    .wrapping_sub(i32::try_from(cur_pc).unwrap_or(0)))
                    as u32)
                    & 0x000F_FFFF;
                b.set_imm(0, rel);
                b.emit_inst(Silicon64Inst::S0BranchRel, 10, false, &[])?;
            }
            30 => {
                b.set_imm(0, 8 * a_tr_stride);
                b.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    10,
                    false,
                    &[("dest", 23), ("x", 23), ("y", 32)],
                )?;
            }
            31 => {
                b.emit_inst(Silicon64Inst::S0MoveY, 10, true, &[("dest", 23), ("y", 15)])?;
            }
            _ => {}
        },
        VxcMStreamStepMode::LastM => match t {
            24 => {
                b.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 14), ("y", 48)])?;
            }
            28 => {
                b.emit_inst(Silicon64Inst::S0MoveY, 8, false, &[("dest", 14), ("y", 49)])?;
            }
            _ => {}
        },
    }
    Ok(())
}

/// Drains the final `S - 2` wrap-around (`t = 0..7`) and final `S - 1` (`t = 0..39`) after `pair_loop` completes.
fn emit_vxc_km_drain_epilogue_40(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    c_band_stride: u32,
) -> LibTpuResult<()> {
    for t in 0..40_usize {
        let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b.set_vs(0, 25);
        b.set_vs(1, 26);

        let (st_pred, st_vs, st_band) = if t < 8 {
            (6_u8, 1_u64, 12 + (t / 2))
        } else {
            (14_u8, 0_u64, (t - 8) / 2)
        };
        let st_sl = (st_band % 4) as u64;
        let st_band_u32 = u32::try_from(st_band).unwrap_or(0);
        let (st_vreg, st_disp) = if (t & 1) == 0 {
            (56 + st_sl, st_band_u32 * c_band_stride)
        } else {
            (60 + st_sl, st_band_u32 * c_band_stride + 8)
        };
        b.set_imm(1, st_disp);
        b.emit_inst(
            Silicon64Inst::VsStoreBase,
            st_pred,
            false,
            &[
                ("source_vreg", st_vreg),
                ("stride", 0),
                ("base_address", st_vs),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;

        if (t & 1) == 0 && t <= 32 {
            let (a1_pred, b_a1) = if t == 0 {
                (6_u8, 15_usize)
            } else {
                (14_u8, (t - 2) / 2)
            };
            let sl = (b_a1 % 4) as u64;
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                a1_pred,
                false,
                &[("dest", 48 + sl), ("x", 40 + sl), ("y_src", 0), ("y_vreg", 24 + sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Va1F32Add,
                a1_pred,
                false,
                &[("dest", 52 + sl), ("x", 44 + sl), ("y_src", 0), ("y_vreg", 28 + sl)],
            )?;
        } else if (t & 1) == 1 && t <= 35 {
            let (a2_pred, b_a2) = if t < 5 {
                (6_u8, 14 + (t / 2))
            } else {
                (14_u8, (t - 5) / 2)
            };
            let sl = (b_a2 % 4) as u64;
            b.emit_inst(
                Silicon64Inst::Va0F32Add,
                a2_pred,
                false,
                &[("dest", 56 + sl), ("x", 48 + sl), ("y_src", 0), ("y_vreg", 32 + sl)],
            )?;
            b.emit_inst(
                Silicon64Inst::Va1F32Add,
                a2_pred,
                false,
                &[("dest", 60 + sl), ("x", 52 + sl), ("y_src", 0), ("y_vreg", 36 + sl)],
            )?;
        }

        if t < 32 {
            let b_pop = t / 2;
            let pop_sl = (b_pop % 4) as u64;
            if (t & 1) == 0 {
                b.emit_inst(
                    Silicon64Inst::Vr0PopMxuResult,
                    14,
                    false,
                    &[("unit", 0), ("dest", 24 + pop_sl)],
                )?;
                b.emit_inst(
                    Silicon64Inst::Vr1PopMxuResult,
                    14,
                    false,
                    &[("unit", 1), ("dest", 28 + pop_sl)],
                )?;
                let b_ld_u32 = u32::try_from(b_pop).unwrap_or(0);
                b.set_imm(2, b_ld_u32 * c_band_stride);
                b.set_imm(3, b_ld_u32 * c_band_stride + 8);
                b.emit_inst(
                    Silicon64Inst::Vl0LoadBase,
                    7,
                    false,
                    &[
                        ("dest_vreg", 40 + pop_sl),
                        ("stride", 0),
                        ("base_address", 0),
                        ("sublane_mask", 0),
                        ("offset", 3),
                    ],
                )?;
                b.emit_inst(
                    Silicon64Inst::Vl1LoadBase,
                    7,
                    false,
                    &[
                        ("dest_vreg", 44 + pop_sl),
                        ("stride", 0),
                        ("base_address", 0),
                        ("sublane_mask", 0),
                        ("offset", 4),
                    ],
                )?;
            } else {
                b.emit_inst(
                    Silicon64Inst::Vr0PopMxuResult,
                    14,
                    false,
                    &[("unit", 2), ("dest", 32 + pop_sl)],
                )?;
                b.emit_inst(
                    Silicon64Inst::Vr1PopMxuResult,
                    14,
                    false,
                    &[("unit", 3), ("dest", 36 + pop_sl)],
                )?;
            }
        }
        out.push(b.finish_vec());
    }
    Ok(())
}
