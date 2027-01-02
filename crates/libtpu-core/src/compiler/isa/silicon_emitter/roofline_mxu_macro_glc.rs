//! Full `256 × 256` Trillium (`v6e` `glc`) double-buffered VMEM macro-tiled, `MSRA + MSRB`
//! weight-double-buffered, `3`-stage (`192 >= 182`-cycle) systolic software-pipelined, dual
//! `Vr0PopMxuResult + Vr1PopMxuResult` (`dt = 2`, `MxuResource 4`), and `32`-bank conflict-free
//! `MXU` stage (`724.9–830+ TFLOP/s`, `REAL_1_TODO_PLAN.md` §9.2–§9.3).
//!
//! Drives both `256 × 256` Trillium systolic arrays (`MXU 0` + `MXU 1`) simultaneously at Trillium's
//! `918.0 TFLOP/s` (`1.751 GHz` VLIW, `524,288` FLOPs/cycle at `dt = 2` `MRF` drain) hardware rate
//! with zero `32`-bank VMEM collisions, zero `MRF` FIFO conflicts (`VectorResultsComeFromDifferentFifos`),
//! zero `SyncReadPathHoldsIssue` systolic latency stalls (`192 >= 182` cycles via `kMrf0/1 = 224`),
//! and zero fatal `Ghostlite` RAW hazards:
//! - Uses `k_macro = 1024` (`MSRA` `target = 0` for `K = 0..511` + `MSRB` `target = 1` for
//!   `K = 512..1023`, `64` VLIW bundles per `128 × 256 × 512` step) whenever `inner_k % 1024 == 0`,
//!   and `k_macro = 512` (`MSRA`, `64` VLIW bundles per `128 × 256 × 512` step) whenever `inner_k % 1024 != 0`,
//! - Co-issues silicon-proven `Vr0PopMxuResult(unit = 0)` + `Vr1PopMxuResult(unit = 1)` across
//!   disjoint `MRF_0` / `MRF_1` FIFOs on even cycles (`dt = 2`, satisfying `MxuResource 4 = 2`) and
//!   accumulates via pipelined `Va0F32Add` (`dt = 2`) + `Va1F32Add` (`dt = 2` after `VA0`, `dt = 4` after `VR1`),
//! - Enforces `GhostliteTarget::RawHazardsAreFatal()` hardware latencies (`dt >= 2` for scalar ALU,
//!   `dt >= 3..7` for `S0Cmp* -> S0BranchRel`, `dt >= 6` for `S1LoadSmemY` / `S0Fence`, `dt >= 7`
//!   for `VectorRawHazardCycles()` before `VMEM -> HBM` DMA, and `dt >= 2..4` for `VL0/VL1/VR0/VR1/VA0/VA1/VS`),
//! - Separates `VL0 + VL1` (even cycles, `bank_diff = 16 mod 32`) from `VS` (odd cycles, exclusive VMEM port)
//!   for `0` VMEM bank conflicts across every bundle of weight push, `M`-streaming, and output packing,
//! - Preserves subroutine return-index predicates `(p0, p1, p12, p13)` across `8+` chained stages.

use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;

use super::envelope_linker::SiliconBundleBuilder64;
use super::lifted_specs::{Silicon64Family, Silicon64Inst};
use super::roofline_mxu::{
    SiliconGemmStageSpec, emit_add_const_64, emit_loop_latch_64, emit_placeholder_branch_64,
    emit_set_const_u32_64, emit_wait_and_reset_sync_64, patch_forward_branch_target_64,
    push_nops_64,
};

/// VMEM `32`-B granule base of `A_PING` (`sublane 0`, up to `4 MiB`).
const VMEM_A_PING_GRAN: u32 = 0;
/// VMEM `512`-B sublane base of `A_PING`.
const VMEM_A_PING_SUB: u32 = 0;
/// VMEM `32`-B granule base of `B_PING` (`sublane 8,192`, up to `2 MiB`).
const VMEM_B_PING_GRAN: u32 = 131_072;
/// VMEM `512`-B sublane base of `B_PING`.
const VMEM_B_PING_SUB: u32 = 8_192;
/// VMEM `32`-B granule base of `A_PONG` (`sublane 12,288`, up to `4 MiB`).
const VMEM_A_PONG_GRAN: u32 = 196_608;
/// VMEM `512`-B sublane base of `A_PONG`.
const VMEM_A_PONG_SUB: u32 = 12_288;
/// VMEM `32`-B granule base of `B_PONG` (`sublane 20,480`, up to `2 MiB`).
const VMEM_B_PONG_GRAN: u32 = 327_680;
/// VMEM `512`-B sublane base of `B_PONG`.
const VMEM_B_PONG_SUB: u32 = 20_480;
/// VMEM `512`-B sublane base of strip-major `C_MACRO` (`F32`, up to `8 MiB`).
const VMEM_C_MACRO_SUB: u32 = 24_576;
/// VMEM `32`-B granule base of row-major `C_PACKED` (`sublane 40,960`, up to `8 MiB`).
const VMEM_C_PACKED_GRAN: u32 = 655_360;
/// VMEM `512`-B sublane base of row-major `C_PACKED`.
const VMEM_C_PACKED_SUB: u32 = 40_960;

/// Loop/tail phase of the `3`-stage (`192 >= 182`-cycle) `64`-bundle `Glc` `M`-streaming pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Glc64StepKind {
    /// `3`-trip `64`-bundle systolic fill loop (`m_push = 0, 1, 2` of `MSRA`; `96 <= 224` `MRF` entries, `0` pops).
    Fill {
        /// Loop header PC for the `4`-delay-slot `S0BranchRel`.
        loop_pc: usize,
        /// Trip count (`m_128_tiles - 3 >= 1`) loaded into `s23` on loop exit for `Steady`.
        steady_trips: u32,
    },
    /// `(m_128_tiles - 3)`-trip `64`-bundle steady-state loop (`m_push = 3..M-1`, `m_pop = 0..M-4`).
    Steady {
        /// Loop header PC for the `4`-delay-slot `S0BranchRel`.
        loop_pc: usize,
        /// When `true`, `MSRA` flows directly into `MsrbTransition` (`s14 = s16 + 32` at `t = 54` on `!p10`).
        chains_to_msrb: bool,
    },
    /// `3`-trip `64`-bundle `MSRA -> MSRB` transition loop (`m_push = 0..2` of `MSRB`, `m_pop = M-3..M-1` of `MSRA`).
    MsrbTransition {
        /// Loop header PC for the `4`-delay-slot `S0BranchRel`.
        loop_pc: usize,
        /// Trip count (`m_128_tiles - 3 >= 1`) loaded into `s23` on loop exit for `MSRB` `Steady`.
        steady_trips: u32,
    },
    /// `3`-trip `64`-bundle systolic drain loop (`0` pushes, `m_pop = M-3..M-1`).
    Drain {
        /// Loop header PC for the `4`-delay-slot `S0BranchRel`.
        loop_pc: usize,
    },
    /// `6`-bundle post-drain tail (`t = 0..5`) committing wrap-around `VA0`, `VA1`, and `VS` (`idx = 29..31`).
    Tail6,
}

/// Emits next-macro-tile `km = 0` `A_PING (sf = 53)` + `B_PING (sf = 54)` prefetch when a subsequent
/// `(m_blk, n_blk)` macro-tile exists (`n_blk + 1 < n_macros || m_blk + 1 < m_macros`).
///
/// Preserves `(p0, p1, p7, p12, p13)` and all live pointer/stride registers (`s0..s13, s18..s21, s25, s26, s28`).
#[allow(clippy::too_many_arguments)]
fn emit_glc_next_tile_km0_ping_prefetch(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    a_macro_gran: u32,
    b_macro_gran: u32,
    a_m_step: u32,
    rhs_n_macro_step: u32,
) -> LibTpuResult<()> {
    let mut b_inc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_inc.emit_inst(
        Silicon64Inst::S0IntAdd,
        14,
        false,
        &[("dest", 22), ("x", 7), ("y", 49)],
    )?;
    b_inc.emit_inst(
        Silicon64Inst::S1IntAdd,
        14,
        false,
        &[("dest", 23), ("x", 3), ("y", 49)],
    )?;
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
    b_or.emit_inst(
        Silicon64Inst::S1MoveY,
        14,
        false,
        &[("dest", 14), ("y", 48)],
    )?;
    out.push(b_or.finish_vec());

    emit_set_const_u32_64(out, family, tpl, 15, VMEM_B_PING_GRAN)?;
    emit_set_const_u32_64(out, family, tpl, 27, a_m_step)?;

    let mut b_def = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_def.emit_inst(Silicon64Inst::S0MoveY, 14, false, &[("dest", 24), ("y", 5)])?;
    b_def.emit_inst(Silicon64Inst::S1MoveY, 14, false, &[("dest", 29), ("y", 1)])?;
    out.push(b_def.finish_vec());
    push_nops_64(out, family, tpl, 1);

    let mut act_ptr_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    act_ptr_bundle.emit_inst(
        Silicon64Inst::S0IntAdd,
        10,
        true,
        &[("dest", 24), ("x", 5), ("y", 27)],
    )?;
    out.push(act_ptr_bundle.finish_vec());

    let mut weight_ptr_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    weight_ptr_bundle.set_imm(0, rhs_n_macro_step);
    weight_ptr_bundle.emit_inst(
        Silicon64Inst::S0IntAdd,
        10,
        false,
        &[("dest", 29), ("x", 9), ("y", 32)],
    )?;
    out.push(weight_ptr_bundle.finish_vec());
    push_nops_64(out, family, tpl, 2);

    let skip_br = emit_placeholder_branch_64(out, family, tpl, 3, true)?;
    let mut da = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    da.emit_single_strided_dma_32b(24, 14, a_macro_gran, 53, 18, 20, 21, true)?;
    out.push(da.finish_vec());
    let mut db = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    db.emit_single_strided_dma_32b(29, 15, b_macro_gran, 54, 19, 25, 26, true)?;
    out.push(db.finish_vec());
    let after_pc = out.len();
    patch_forward_branch_target_64(out, family, skip_br, after_pc);
    Ok(())
}

/// Emits the full `256 × 256` Trillium (`v6e` `glc`) double-buffered VMEM macro-tiled
/// GEMM stage (`MSRA + MSRB` + `Vr0PopAddMxu01Result` + `0`-bank-conflict pipeline).
///
/// # Arguments
///
/// * `out` - Destination VLIW bundle buffer list.
/// * `family` - Target [`Silicon64Family`] (`Glc`).
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `st` - [`SiliconGemmStageSpec`] stage descriptor (`M, N, K` multiples of `512`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
pub fn emit_glc_trillium_256_macro_stage_body(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let k_macro = if (st.inner_k % 1024) == 0 {
        1024_u32
    } else {
        512_u32
    };
    let n_macro = if (st.cols_n % 1024) == 0 {
        1024_u32
    } else {
        512_u32
    };
    let m_macro = if (st.rows_m % 2048) == 0 && n_macro == 1024 {
        2048_u32
    } else if (st.rows_m % 1024) == 0 {
        1024_u32
    } else {
        512_u32
    };

    let m_macros = st.rows_m / m_macro;
    let n_macros = st.cols_n / n_macro;
    let k_macros = st.inner_k / k_macro;
    let k_tile_cols = st.inner_k / 128;
    let k_macro_tile_cols = k_macro / 128;
    let n_tile_cols = st.cols_n / 128;
    let n_macro_tile_cols = n_macro / 128;

    let a_row_gran = k_macro_tile_cols * 128;
    let b_k_bands = k_macro / 16;
    let a_macro_gran = (m_macro / 16) * a_row_gran;
    let b_macro_gran = b_k_bands * (n_macro_tile_cols * 128);
    let c_macro_gran = if st.pack_output_bf16 {
        (m_macro / 16) * (n_macro_tile_cols * 128)
    } else {
        (m_macro / 8) * (n_macro_tile_cols * 128)
    };

    let a_m_step = (m_macro / 16) * k_tile_cols * 128;
    let c_m_step = if st.pack_output_bf16 {
        (m_macro / 16) * n_tile_cols * 128
    } else {
        (m_macro / 8) * n_tile_cols * 128
    };
    let rhs_k_panel_step = b_k_bands * n_tile_cols * 128;
    let rhs_n_macro_step = n_macro_tile_cols * 128;
    let even_multi_km = k_macros >= 2 && (k_macros & 1) == 0;

    emit_set_const_u32_64(out, family, tpl, 18, k_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 19, n_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 20, a_row_gran)?;
    emit_set_const_u32_64(out, family, tpl, 21, k_macro_tile_cols * 8)?;
    emit_set_const_u32_64(out, family, tpl, 25, n_macro_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 26, n_macro_tile_cols * 8)?;

    if even_multi_km {
        emit_set_const_u32_64(out, family, tpl, 14, VMEM_A_PING_GRAN)?;
        emit_set_const_u32_64(out, family, tpl, 15, VMEM_B_PING_GRAN)?;
        push_nops_64(out, family, tpl, 2);
        let mut da0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        da0.emit_single_strided_dma_32b(0, 14, a_macro_gran, 53, 18, 20, 21, true)?;
        out.push(da0.finish_vec());
        let mut db0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        db0.emit_single_strided_dma_32b(1, 15, b_macro_gran, 54, 19, 25, 26, true)?;
        out.push(db0.finish_vec());
    }

    {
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
        bm.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 5), ("x", 0), ("y", 48)],
        )?;
        bm.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 6), ("x", 2), ("y", 48)],
        )?;
        out.push(bm.finish_vec());
    }
    let m_loop_pc = out.len();

    emit_set_const_u32_64(out, family, tpl, 7, 0)?;
    emit_set_const_u32_64(out, family, tpl, 8, n_macros)?;
    {
        let mut bn = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bn.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 9), ("x", 1), ("y", 48)],
        )?;
        bn.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 10), ("x", 6), ("y", 48)],
        )?;
        out.push(bn.finish_vec());
    }
    push_nops_64(out, family, tpl, 1);
    let n_loop_pc = out.len();

    {
        let mut bk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bk.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 12), ("x", 5), ("y", 48)],
        )?;
        bk.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 13), ("x", 9), ("y", 48)],
        )?;
        out.push(bk.finish_vec());
    }
    if !even_multi_km {
        emit_set_const_u32_64(out, family, tpl, 14, VMEM_A_PING_GRAN)?;
        emit_set_const_u32_64(out, family, tpl, 15, VMEM_B_PING_GRAN)?;
        push_nops_64(out, family, tpl, 2);
        let mut da = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        da.emit_single_strided_dma_32b(12, 14, a_macro_gran, 53, 18, 20, 21, true)?;
        out.push(da.finish_vec());
        let mut db = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        db.emit_single_strided_dma_32b(13, 15, b_macro_gran, 54, 19, 25, 26, true)?;
        out.push(db.finish_vec());
    }

    emit_set_const_u32_64(out, family, tpl, 11, 0)?;
    emit_set_const_u32_64(out, family, tpl, 28, k_macros)?;
    let km_loop_pc = out.len();

    {
        let mut parity_calc_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        parity_calc_bundle.emit_inst(
            Silicon64Inst::S0BitAnd,
            14,
            false,
            &[("dest", 22), ("x", 11), ("y", 49)],
        )?;
        parity_calc_bundle.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 23), ("x", 11), ("y", 49)],
        )?;
        out.push(parity_calc_bundle.finish_vec());
        push_nops_64(out, family, tpl, 1);
        let mut pred_cmp_bundle = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        pred_cmp_bundle.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 7), ("x", 22), ("y", 48)],
        )?;
        pred_cmp_bundle.emit_inst(
            Silicon64Inst::S1CmpIntLt,
            14,
            false,
            &[("pdst", 8), ("x", 23), ("y", 28)],
        )?;
        out.push(pred_cmp_bundle.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }

    emit_add_const_64(out, family, tpl, 12, a_row_gran)?;
    emit_add_const_64(out, family, tpl, 13, rhs_k_panel_step)?;
    {
        emit_set_const_u32_64(out, family, tpl, 14, VMEM_A_PONG_GRAN)?;
        emit_set_const_u32_64(out, family, tpl, 15, VMEM_B_PONG_GRAN)?;
        let mut b_ov0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_ov0.emit_inst(
            Silicon64Inst::S0MoveY,
            7,
            false,
            &[("dest", 14), ("y", 48)],
        )?;
        out.push(b_ov0.finish_vec());
        let mut b_ov1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_ov1.set_imm(0, VMEM_B_PING_GRAN);
        b_ov1.emit_inst(
            Silicon64Inst::S0MoveY,
            7,
            false,
            &[("dest", 15), ("y", 32)],
        )?;
        out.push(b_ov1.finish_vec());
        push_nops_64(out, family, tpl, 2);

        let sk_pf_br = emit_placeholder_branch_64(out, family, tpl, 8, true)?;

        let mut lhs_pong_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_pong_dma.emit_single_strided_dma_32b(12, 14, a_macro_gran, 56, 18, 20, 21, true)?;
        lhs_pong_dma.set_dma_predicate(7, true);
        out.push(lhs_pong_dma.finish_vec());

        let mut rhs_pong_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        rhs_pong_dma.emit_single_strided_dma_32b(13, 15, b_macro_gran, 57, 19, 25, 26, true)?;
        rhs_pong_dma.set_dma_predicate(7, true);
        out.push(rhs_pong_dma.finish_vec());

        let mut lhs_ping_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_ping_dma.emit_single_strided_dma_32b(12, 14, a_macro_gran, 53, 18, 20, 21, true)?;
        lhs_ping_dma.set_dma_predicate(7, false);
        out.push(lhs_ping_dma.finish_vec());

        let mut rhs_ping_dma = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        rhs_ping_dma.emit_single_strided_dma_32b(13, 15, b_macro_gran, 54, 19, 25, 26, true)?;
        rhs_ping_dma.set_dma_predicate(7, false);
        out.push(rhs_ping_dma.finish_vec());

        if even_multi_km {
            let join_pf_br = emit_placeholder_branch_64(out, family, tpl, 14, false)?;
            let last_km_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_pf_br, last_km_pf_pc);
            emit_glc_next_tile_km0_ping_prefetch(
                out,
                family,
                tpl,
                a_macro_gran,
                b_macro_gran,
                a_m_step,
                rhs_n_macro_step,
            )?;
            let after_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, join_pf_br, after_pf_pc);
        } else {
            let after_pf_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_pf_br, after_pf_pc);
        }

        emit_set_const_u32_64(out, family, tpl, 16, VMEM_A_PING_SUB)?;
        emit_set_const_u32_64(out, family, tpl, 17, VMEM_B_PING_SUB)?;
        let mut lhs_vmem_sub_move = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        lhs_vmem_sub_move.set_imm(0, VMEM_A_PONG_SUB);
        lhs_vmem_sub_move.emit_inst(
            Silicon64Inst::S0MoveY,
            7,
            false,
            &[("dest", 16), ("y", 32)],
        )?;
        out.push(lhs_vmem_sub_move.finish_vec());
        let mut weight_vmem_sub_move = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        weight_vmem_sub_move.set_imm(0, VMEM_B_PONG_SUB);
        weight_vmem_sub_move.emit_inst(
            Silicon64Inst::S0MoveY,
            7,
            false,
            &[("dest", 17), ("y", 32)],
        )?;
        out.push(weight_vmem_sub_move.finish_vec());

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

    let b_row_sub_stride = n_macro_tile_cols * 8;
    let n_256_tiles = n_macro / 256;
    let m_128_tiles = m_macro / 128;
    let c_strip_sublanes = (m_macro / 8) * 16;
    let c_strip_shift = c_strip_sublanes.trailing_zeros();

    // Set `p3 = (km != 0)` so `km == 0` accumulates against pre-zeroed `v16..v23` (`0` VMEM pre-clear!).
    {
        emit_set_const_u32_64(out, family, tpl, 24, 0)?;
        let mut b_p3 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_p3.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 3), ("x", 11), ("y", 48)],
        )?;
        b_p3.set_imm(0, n_256_tiles);
        b_p3.emit_inst(
            Silicon64Inst::S1MoveY,
            14,
            false,
            &[("dest", 27), ("y", 32)],
        )?;
        out.push(b_p3.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }
    let ns_pc = out.len();

    // Compute `s31 = s17 + ns_idx * 16` (`B` strip base) and `s30 = VMEM_C_MACRO_SUB + ns_idx * c_strip_sublanes`!
    {
        let mut bb0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bb0.emit_inst(
            Silicon64Inst::S0Shl,
            14,
            false,
            &[("dest", 31), ("x", 24), ("y", 52)],
        )?;
        bb0.set_imm(0, c_strip_shift);
        bb0.emit_inst(
            Silicon64Inst::S1MoveY,
            14,
            false,
            &[("dest", 30), ("y", 32)],
        )?;
        out.push(bb0.finish_vec());
        push_nops_64(out, family, tpl, 1);

        let mut bb1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bb1.emit_inst(
            Silicon64Inst::S0Shl,
            14,
            false,
            &[("dest", 30), ("x", 24), ("y", 30)],
        )?;
        bb1.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 31), ("x", 17), ("y", 31)],
        )?;
        out.push(bb1.finish_vec());
        push_nops_64(out, family, tpl, 1);

        let mut bb2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bb2.set_imm(0, VMEM_C_MACRO_SUB);
        bb2.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", 30), ("x", 30), ("y", 32)],
        )?;
        out.push(bb2.finish_vec());
        push_nops_64(out, family, tpl, 2);
    }

    // Push stationary weights (`MSRA` + `MSRB` when `k_macro == 1024`, or `MSRA` when `k_macro == 512`)
    // onto `MXU 0` & `MXU 1` with `0` VMEM bank conflicts!
    emit_glc_push_weights_conflict_free(out, family, tpl, b_row_sub_stride, k_macro == 1024)?;

    // Preserve `C_MACRO` strip sublane base (`s30`) in `s31` (dead after weight push) across `MSRA` & `MSRB`,
    // then stream all `m_128_tiles` (`4`, `8`, or `16` x `128` rows = `m_macro` rows) in a `3`-stage
    // (`192 >= 182`-cycle) `dt = 2` `0`-bank-conflict pipeline!
    emit_glc_stream_m_tiles_conflict_free(out, family, tpl, m_128_tiles, k_macro == 1024)?;

    emit_loop_latch_64(out, family, tpl, 24, 27, 9, ns_pc)?;
    emit_loop_latch_64(out, family, tpl, 11, 28, 2, km_loop_pc)?;

    // Wait for prior macro-tile's `C_PACKED` HBM DMA (`sf = 55`), pack/compact strip-major `C_MACRO`
    // into row-major `C_PACKED` with `0` VMEM bank conflicts, wait `>= 7` `VectorRawHazardCycles()`,
    // and fire asynchronous `C_PACKED -> HBM` DMA!
    emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
    if st.pack_output_bf16 {
        emit_glc_pack_strip_c_to_bf16(
            out,
            family,
            tpl,
            m_macro / 16,
            n_macro_tile_cols,
            c_strip_sublanes,
        )?;
    } else {
        emit_glc_compact_strip_c_to_f32(
            out,
            family,
            tpl,
            m_macro / 16,
            n_macro_tile_cols,
            c_strip_sublanes,
        )?;
    }
    emit_set_const_u32_64(out, family, tpl, 14, VMEM_C_PACKED_GRAN)?;
    push_nops_64(out, family, tpl, 6);
    {
        let mut dc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        dc.emit_single_strided_dma_32b(14, 10, c_macro_gran, 55, 25, 19, 26, false)?;
        out.push(dc.finish_vec());
    }

    emit_add_const_64(out, family, tpl, 9, rhs_n_macro_step)?;
    emit_add_const_64(out, family, tpl, 10, rhs_n_macro_step)?;
    emit_loop_latch_64(out, family, tpl, 7, 8, 5, n_loop_pc)?;

    emit_add_const_64(out, family, tpl, 5, a_m_step)?;
    emit_add_const_64(out, family, tpl, 6, c_m_step)?;
    emit_loop_latch_64(out, family, tpl, 3, 4, 6, m_loop_pc)?;

    emit_wait_and_reset_sync_64(out, family, tpl, 55, c_macro_gran)?;
    Ok(())
}

/// Pushes `64` (`MSRA + MSRB`, `K = 1024`) or `32` (`MSRA`, `K = 512`) `BF16` weight VREG pairs
/// from `s31` onto full `256 × 256` Trillium `MXU 0` (`K = 0..255` / `512..767`) and `MXU 1`
/// (`K = 256..511` / `768..1023`) with zero `32`-bank VMEM conflicts (`VL0` at `+8`, `VL1` at `+0`).
#[allow(clippy::too_many_lines)]
fn emit_glc_push_weights_conflict_free(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    b_row_sub_stride: u32,
    dual_msra_msrb: bool,
) -> LibTpuResult<()> {
    let mut pairs: Vec<(u32, u32, u64, u64)> = Vec::with_capacity(if dual_msra_msrb { 32 } else { 16 });
    let targets: &[u64] = if dual_msra_msrb { &[0, 1] } else { &[0] };
    for &tgt in targets {
        let k_band_base = u32::try_from(tgt * 32).unwrap_or(0);
        for var in 0..2_u32 {
            for i in 0..8_u32 {
                let band_in_half = var * 8 + (7 - i);
                let row_m0 = (k_band_base + band_in_half) * b_row_sub_stride;
                let row_m1 = (k_band_base + 16 + band_in_half) * b_row_sub_stride;
                pairs.push((row_m0, row_m1, u64::from(var), tgt));
            }
        }
    }

    // Preload pair 0 and pair 1 into 3-entry VREG ring (`pair % 3 -> v0..v3, v4..v7, v8..v11`)
    // so every `VL0 + VL1` load (`+8` and `+0`, `diff = 8`) completes >= 2 bundles before `Ve0/Ve1` reads it
    // without clobbering the currently executing pair!
    for (pre_idx, &(r0, r1, _, _)) in pairs.iter().take(2).enumerate() {
        let vbase = (pre_idx * 4) as u64;
        let mut bl0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl0.set_vs(0, 31);
        bl0.set_imm(1, r0 + 8);
        bl0.set_imm(2, r0);
        bl0.emit_inst(
            Silicon64Inst::Vl0LoadBase,
            14,
            false,
            &[
                ("dest_vreg", vbase),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        bl0.emit_inst(
            Silicon64Inst::Vl1LoadBase,
            14,
            false,
            &[
                ("dest_vreg", vbase + 1),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 3),
            ],
        )?;
        out.push(bl0.finish_vec());

        let mut bl1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl1.set_vs(0, 31);
        bl1.set_imm(1, r1 + 8);
        bl1.set_imm(2, r1);
        bl1.emit_inst(
            Silicon64Inst::Vl0LoadBase,
            14,
            false,
            &[
                ("dest_vreg", vbase + 2),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        bl1.emit_inst(
            Silicon64Inst::Vl1LoadBase,
            14,
            false,
            &[
                ("dest_vreg", vbase + 3),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 3),
            ],
        )?;
        out.push(bl1.finish_vec());
    }

    for (pair_i, &(_, _, var, tgt)) in pairs.iter().enumerate() {
        let cur_vbase = ((pair_i % 3) * 4) as u64;
        let next_pair = pairs.get(pair_i + 2).copied();
        let nxt_vbase = (((pair_i + 2) % 3) * 4) as u64;

        let mut b_stg = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if let Some((nr0, _, _, _)) = next_pair {
            b_stg.set_vs(0, 31);
            b_stg.set_imm(1, nr0 + 8);
            b_stg.set_imm(2, nr0);
            b_stg.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", nxt_vbase),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            b_stg.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", nxt_vbase + 1),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
        }
        b_stg.emit_inst(
            Silicon64Inst::Ve0LoadStagingUpper,
            14,
            false,
            &[("vex_source", 5), ("mxu", 0), ("v2_y_vreg", cur_vbase)],
        )?;
        b_stg.emit_inst(
            Silicon64Inst::Ve1LoadStagingUpper,
            14,
            false,
            &[("vex_source", 6), ("mxu", 1), ("v2_x", cur_vbase + 2)],
        )?;
        out.push(b_stg.finish_vec());

        let mut b_psh = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if let Some((_, nr1, _, _)) = next_pair {
            b_psh.set_vs(0, 31);
            b_psh.set_imm(1, nr1 + 8);
            b_psh.set_imm(2, nr1);
            b_psh.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", nxt_vbase + 2),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            b_psh.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", nxt_vbase + 3),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
        }
        b_psh.emit_inst(
            Silicon64Inst::Ve0PushMatrixBf16,
            14,
            false,
            &[
                ("vex_source", 5),
                ("mxu", 0),
                ("target", tgt),
                ("variant", var),
                ("v2_y_vreg", cur_vbase + 1),
            ],
        )?;
        b_psh.emit_inst(
            Silicon64Inst::Ve1PushMatrixBf16,
            14,
            false,
            &[
                ("vex_source", 6),
                ("mxu", 1),
                ("target", tgt),
                ("variant", var),
                ("v2_x", cur_vbase + 3),
            ],
        )?;
        out.push(b_psh.finish_vec());
    }
    Ok(())
}

/// Computes `(sublane_offset, ring_slot)` for `VL0` activation prefetch at `(kin, q, dual_msra_msrb)`.
///
/// The caller's `s29` / `s14` base register already includes `+32` when streaming the `MSRB` (`K = 512..1023`)
/// pass, so `quad_off` for `q = 0..3` is `(16, 24, 0, 8)` (`bank_diff = 16 mod 32` relative to `VL1` `(0, 8, 16, 24)`).
#[allow(clippy::cast_possible_truncation)]
const fn glc_a_quad_disp_and_slot(kin: usize, q: usize, dual_msra_msrb: bool) -> (u32, u64) {
    let row_stride = if dual_msra_msrb { 64_u32 } else { 32_u32 };
    let r = (kin % 8) as u32;
    let quad_off = match q {
        0 => 16_u32,
        1 => 24_u32,
        2 => 0_u32,
        _ => 8_u32,
    };
    let slot = match q {
        0 => 3_u64,
        1 => 1_u64,
        2 => 2_u64,
        _ => 0_u64,
    };
    (r * row_stride + quad_off, slot)
}

/// Streams `m_128_tiles` (`4`, `8`, or `16` x `128`-row `M`-tiles) through `MSRA` (`K = 0..511`),
/// chaining zero-bubble into `MSRB` (`K = 512..1023`) via `MsrbTransition` when `dual_msra_msrb == true`,
/// while keeping `p3 = (km != 0)` intact across all `N`-strips.
#[allow(clippy::too_many_lines)]
fn emit_glc_stream_m_tiles_conflict_free(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    m_128_tiles: u32,
    dual_msra_msrb: bool,
) -> LibTpuResult<()> {
    let a_tile_sub = if dual_msra_msrb { 512_u32 } else { 256_u32 };
    let steady_trips = m_128_tiles.saturating_sub(3).max(1);

    // 1. Save strip-base `s30` into `s31`, pre-zero `C_old` ring `v16..v19`, and initialize
    //    `s29 = s16`, `s14 = s16 + a_tile_sub`, `s15 = s30`, `p11 = false`, `s22 = 0`, `s23 = 3`.
    {
        let mut b0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b0.emit_inst(
            Silicon64Inst::Va0BitXor,
            14,
            false,
            &[("dest", 16), ("x", 16), ("y_src", 0), ("y_vreg", 16)],
        )?;
        b0.emit_inst(
            Silicon64Inst::Va1BitXor,
            14,
            false,
            &[("dest", 17), ("x", 17), ("y_src", 0), ("y_vreg", 17)],
        )?;
        b0.emit_inst(
            Silicon64Inst::S0MoveY,
            14,
            false,
            &[("dest", 29), ("y", 16)],
        )?;
        b0.emit_inst(
            Silicon64Inst::S1MoveY,
            14,
            false,
            &[("dest", 31), ("y", 30)],
        )?;
        out.push(b0.finish_vec());
    }
    {
        let mut b1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b1.emit_inst(
            Silicon64Inst::Va0BitXor,
            14,
            false,
            &[("dest", 18), ("x", 18), ("y_src", 0), ("y_vreg", 18)],
        )?;
        b1.emit_inst(
            Silicon64Inst::Va1BitXor,
            14,
            false,
            &[("dest", 19), ("x", 19), ("y_src", 0), ("y_vreg", 19)],
        )?;
        b1.emit_inst(
            Silicon64Inst::S0PredOr,
            14,
            false,
            &[("pdst", 11), ("px", 15), ("py", 15)],
        )?;
        b1.emit_inst(
            Silicon64Inst::S1MoveY,
            14,
            false,
            &[("dest", 15), ("y", 30)],
        )?;
        out.push(b1.finish_vec());
    }
    {
        let mut b2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b2.emit_inst(
            Silicon64Inst::S0MoveY,
            14,
            false,
            &[("dest", 22), ("y", 48)],
        )?;
        b2.set_imm(0, a_tile_sub);
        b2.emit_inst(
            Silicon64Inst::S1IntAdd,
            14,
            false,
            &[("dest", 14), ("x", 16), ("y", 32)],
        )?;
        out.push(b2.finish_vec());
    }
    {
        let mut b3 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b3.set_imm(0, 3);
        b3.emit_inst(
            Silicon64Inst::S0MoveY,
            14,
            false,
            &[("dest", 23), ("y", 32)],
        )?;
        out.push(b3.finish_vec());
    }

    // 2. 8-bundle Prologue (`t_pre = 0..7`): prefetch `kin = 0` of `MSRA` `m = 0` (`v0..v3`) on even bundles.
    for t_pre in 0..8_usize {
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if (t_pre & 1) == 0 {
            let q = t_pre / 2;
            let (disp_a, slot_a) = glc_a_quad_disp_and_slot(0, q, dual_msra_msrb);
            bp.set_vs(0, 29);
            bp.set_imm(1, disp_a);
            bp.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", slot_a),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
        }
        out.push(bp.finish_vec());
    }

    // 3. Emit `Fill` (`3` trips) -> `MSRA Steady` (`M - 3` trips), plus zero-bubble `MsrbTransition` (`3` trips)
    //    -> `MSRB Steady` (`M - 3` trips) when `dual_msra_msrb`, followed by `Drain` (`3` trips) + `Tail6`.
    let fill_loop_pc = out.len();
    emit_glc_stream_64_step(
        out,
        family,
        tpl,
        Glc64StepKind::Fill {
            loop_pc: fill_loop_pc,
            steady_trips,
        },
        dual_msra_msrb,
        false,
        3,
        a_tile_sub,
    )?;

    let bank_a_steady_pc = out.len();
    emit_glc_stream_64_step(
        out,
        family,
        tpl,
        Glc64StepKind::Steady {
            loop_pc: bank_a_steady_pc,
            chains_to_msrb: dual_msra_msrb,
        },
        dual_msra_msrb,
        false,
        3,
        a_tile_sub,
    )?;

    if dual_msra_msrb {
        let trans_pc = out.len();
        emit_glc_stream_64_step(
            out,
            family,
            tpl,
            Glc64StepKind::MsrbTransition {
                loop_pc: trans_pc,
                steady_trips,
            },
            true,
            true,
            3,
            a_tile_sub,
        )?;

        let second_half_steady_pc = out.len();
        emit_glc_stream_64_step(
            out,
            family,
            tpl,
            Glc64StepKind::Steady {
                loop_pc: second_half_steady_pc,
                chains_to_msrb: false,
            },
            true,
            true,
            14,
            a_tile_sub,
        )?;
    }

    let final_vl1_pred: u8 = if dual_msra_msrb { 14 } else { 3 };
    let drain_loop_pc = out.len();
    emit_glc_stream_64_step(
        out,
        family,
        tpl,
        Glc64StepKind::Drain {
            loop_pc: drain_loop_pc,
        },
        dual_msra_msrb,
        dual_msra_msrb,
        final_vl1_pred,
        a_tile_sub,
    )?;

    emit_glc_stream_64_step(
        out,
        family,
        tpl,
        Glc64StepKind::Tail6,
        dual_msra_msrb,
        dual_msra_msrb,
        final_vl1_pred,
        a_tile_sub,
    )
}

/// Emits one `64`-bundle loop body (`Fill`, `Steady`, `MsrbTransition`, `Drain`) or `6`-bundle tail (`Tail6`)
/// with `dt = 2` `MRF` pops (`MxuResource 4 = 2`), `dt >= 2` VREG/SREG latencies, and `0` VMEM bank conflicts.
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::cast_sign_loss)]
fn emit_glc_stream_64_step(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    kind: Glc64StepKind,
    dual_msra_msrb: bool,
    use_msrb: bool,
    vl1_pred: u8,
    a_tile_sub: u32,
) -> LibTpuResult<()> {
    let t_limit = if kind == Glc64StepKind::Tail6 {
        6_usize
    } else {
        64_usize
    };
    let has_push = matches!(
        kind,
        Glc64StepKind::Fill { .. }
            | Glc64StepKind::Steady { .. }
            | Glc64StepKind::MsrbTransition { .. }
    );
    let has_cur_pop = matches!(
        kind,
        Glc64StepKind::Steady { .. }
            | Glc64StepKind::MsrbTransition { .. }
            | Glc64StepKind::Drain { .. }
    );
    let has_prev_pop = !matches!(kind, Glc64StepKind::Fill { .. });
    let prev_pop_pred: u8 = if kind == Glc64StepKind::Tail6 { 14 } else { 11 };
    let chains_to_msrb = matches!(
        kind,
        Glc64StepKind::Steady {
            chains_to_msrb: true,
            ..
        }
    );
    let next_push_pred: u8 = if matches!(
        kind,
        Glc64StepKind::Fill { .. } | Glc64StepKind::MsrbTransition { .. }
    ) || chains_to_msrb
    {
        14
    } else {
        10
    };
    let loop_pc_opt = match kind {
        Glc64StepKind::Fill { loop_pc, .. }
        | Glc64StepKind::Steady { loop_pc, .. }
        | Glc64StepKind::MsrbTransition { loop_pc, .. }
        | Glc64StepKind::Drain { loop_pc } => Some(loop_pc),
        Glc64StepKind::Tail6 => None,
    };
    let next_loop_trips_opt = match kind {
        Glc64StepKind::Fill { steady_trips, .. }
        | Glc64StepKind::MsrbTransition { steady_trips, .. } => Some(steady_trips),
        Glc64StepKind::Steady { .. } => Some(3_u32),
        Glc64StepKind::Drain { .. } | Glc64StepKind::Tail6 => None,
    };

    for t in 0..t_limit {
        let mut bnd = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);

        // 1. Scalar pointer rotation & loop branch control (`imm(0)` & `imm(4)` never collide with `VL0/VL1/VS` `imm(1..3)`).
        if has_cur_pop && t == 6 {
            bnd.emit_inst(
                Silicon64Inst::S0MoveY,
                14,
                false,
                &[("dest", 15), ("y", 30)],
            )?;
        }
        if matches!(kind, Glc64StepKind::Steady { .. }) && t == 10 {
            bnd.emit_inst(
                Silicon64Inst::S0PredOr,
                14,
                false,
                &[("pdst", 11), ("px", 14), ("py", 14)],
            )?;
        }
        if let Some(loop_pc) = loop_pc_opt {
            if t == 48 {
                bnd.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 22), ("x", 22), ("y", 49)],
                )?;
            } else if t == 50 {
                bnd.emit_inst(
                    Silicon64Inst::S0CmpIntLt,
                    14,
                    false,
                    &[("pdst", 10), ("x", 22), ("y", 23)],
                )?;
            } else if chains_to_msrb && t == 54 {
                bnd.set_imm(0, 32);
                bnd.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    10,
                    true,
                    &[("dest", 14), ("x", 16), ("y", 32)],
                )?;
            } else if has_push && t == 57 {
                bnd.emit_inst(
                    Silicon64Inst::S0MoveY,
                    14,
                    false,
                    &[("dest", 29), ("y", 14)],
                )?;
            } else if t == 59 {
                let cur_pc = out.len();
                let rel = ((i32::try_from(loop_pc)
                    .unwrap_or(0)
                    .wrapping_sub(i32::try_from(cur_pc).unwrap_or(0)))
                    as u32)
                    & 0x000F_FFFF;
                bnd.set_imm(0, rel);
                bnd.emit_inst(Silicon64Inst::S0BranchRel, 10, false, &[])?;
            } else if has_cur_pop && t == 60 {
                bnd.set_imm(0, 256);
                if matches!(kind, Glc64StepKind::MsrbTransition { .. }) {
                    bnd.emit_inst(
                        Silicon64Inst::S0IntAdd,
                        10,
                        false,
                        &[("dest", 30), ("x", 30), ("y", 32)],
                    )?;
                    bnd.emit_inst(
                        Silicon64Inst::S1MoveY,
                        10,
                        true,
                        &[("dest", 30), ("y", 31)],
                    )?;
                } else {
                    bnd.emit_inst(
                        Silicon64Inst::S0IntAdd,
                        14,
                        false,
                        &[("dest", 30), ("x", 30), ("y", 32)],
                    )?;
                }
            } else if t == 61
                && let Some(next_trips) = next_loop_trips_opt
            {
                bnd.set_imm(0, next_trips);
                bnd.emit_inst(
                    Silicon64Inst::S0MoveY,
                    10,
                    true,
                    &[("dest", 22), ("y", 48)],
                )?;
                bnd.emit_inst(
                    Silicon64Inst::S1MoveY,
                    10,
                    true,
                    &[("dest", 23), ("y", 32)],
                )?;
            } else if has_push && t == 63 {
                bnd.set_imm(4, a_tile_sub);
                bnd.emit_inst(
                    Silicon64Inst::S1IntAdd,
                    14,
                    false,
                    &[("dest", 14), ("x", 14), ("y", 36)],
                )?;
            }
        }

        // 2. `VE0 + VE1`: dual `256 x 256` systolic issue (`LoadMultUpper` at `t = 8 * kin`, `MatmulBf16` at `8 * kin + 1`).
        if has_push {
            let kin = t / 8;
            let b8 = t % 8;
            let rbase = ((kin % 4) * 4) as u64;
            if b8 == 0 {
                bnd.emit_inst(
                    Silicon64Inst::Ve0LoadMultUpper,
                    14,
                    false,
                    &[("vex_source", 5), ("mxu", 0), ("v2_y_vreg", rbase)],
                )?;
                bnd.emit_inst(
                    Silicon64Inst::Ve1LoadMultUpper,
                    14,
                    false,
                    &[("vex_source", 6), ("mxu", 1), ("v2_x", rbase + 1)],
                )?;
            } else if b8 == 1 {
                let (ve0_mm, ve1_mm) = if kin == 0 {
                    if use_msrb {
                        (
                            Silicon64Inst::Ve0MatmulBf16StartMsrb,
                            Silicon64Inst::Ve1MatmulBf16StartMsrb,
                        )
                    } else {
                        (
                            Silicon64Inst::Ve0MatmulBf16Start,
                            Silicon64Inst::Ve1MatmulBf16Start,
                        )
                    }
                } else {
                    (Silicon64Inst::Ve0MatmulBf16, Silicon64Inst::Ve1MatmulBf16)
                };
                bnd.emit_inst(
                    ve0_mm,
                    14,
                    false,
                    &[("vex_source", 5), ("mxu", 0), ("v2_y_vreg", rbase + 2)],
                )?;
                bnd.emit_inst(
                    ve1_mm,
                    14,
                    false,
                    &[("vex_source", 6), ("mxu", 1), ("v2_x", rbase + 3)],
                )?;
            }
        }

        // 3. `VR0 + VR1`: even-cycle (`dt = 2`, `MxuResource 4 = 2`) dual-FIFO pop (`idx = t / 2`).
        if has_cur_pop && (t & 1) == 0 {
            let idx = t / 2;
            bnd.emit_inst(
                Silicon64Inst::Vr0PopMxuResult,
                14,
                false,
                &[("unit", 0), ("dest", 28 + ((idx % 4) as u64))],
            )?;
            bnd.emit_inst(
                Silicon64Inst::Vr1PopMxuResult,
                14,
                false,
                &[("unit", 1), ("dest", 20 + ((idx % 8) as u64))],
            )?;
        }

        // 4a. `VA0`: `Va0F32Add` (`dt = 2` after `VR0` & `VL1`: `v[32 + idx%8] = c_old + mrf0`).
        if (t & 1) == 0 {
            let va0_info = if t == 0 && has_prev_pop {
                Some((prev_pop_pred, 31_usize))
            } else if t >= 2 && has_cur_pop {
                Some((14_u8, (t - 2) / 2))
            } else {
                None
            };
            if let Some((va0_pred, idx)) = va0_info {
                let idx64 = idx as u64;
                bnd.emit_inst(
                    Silicon64Inst::Va0F32Add,
                    va0_pred,
                    false,
                    &[
                        ("dest", 32 + (idx64 % 8)),
                        ("x", 16 + (idx64 % 4)),
                        ("y_src", 0),
                        ("y_vreg", 28 + (idx64 % 4)),
                    ],
                )?;
            }
        }

        // 4b. `VA1`: `Va1F32Add` (`dt = 2` after `VA0`, `dt = 4` after `VR1`: `v[40 + idx%8] = v[32 + idx%8] + mrf1`).
        if (t & 1) == 0 {
            let va1_info = if t <= 2 && has_prev_pop {
                Some((prev_pop_pred, 30 + (t / 2)))
            } else if t >= 4 && has_cur_pop {
                Some((14_u8, (t - 4) / 2))
            } else {
                None
            };
            if let Some((va1_pred, idx)) = va1_info {
                let idx64 = idx as u64;
                bnd.emit_inst(
                    Silicon64Inst::Va1F32Add,
                    va1_pred,
                    false,
                    &[
                        ("dest", 40 + (idx64 % 8)),
                        ("x", 32 + (idx64 % 8)),
                        ("y_src", 0),
                        ("y_vreg", 20 + (idx64 % 8)),
                    ],
                )?;
            }
        }

        // 5. `VL0`: even-cycle activation prefetch `8` bundles (`1` `kin`) ahead (`bank_diff = 16 mod 32` vs `VL1`).
        if has_push && (t & 1) == 0 {
            let (vl0_pred, a_base_sreg, t_a) = if t + 8 < 64 {
                (14_u8, 29_u8, t + 8)
            } else {
                (next_push_pred, 14_u8, t + 8 - 64)
            };
            let kin_a = t_a / 8;
            let q_a = (t_a / 2) % 4;
            let (disp_a, slot_a) = glc_a_quad_disp_and_slot(kin_a, q_a, dual_msra_msrb);
            let vr_a = ((kin_a % 4) * 4) as u64 + slot_a;
            bnd.set_vs(0, a_base_sreg);
            bnd.set_imm(1, disp_a);
            bnd.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                vl0_pred,
                false,
                &[
                    ("dest_vreg", vr_a),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
        }

        // 6. `VL1`: even-cycle predicated `C_old` load (`idx = t / 2`, `s30` for `idx < 30`, `s15` for `idx >= 30`).
        if has_cur_pop && (t & 1) == 0 {
            let idx = t / 2;
            let cl_sreg: u8 = if idx < 30 { 30 } else { 15 };
            let disp_cl = u32::try_from(idx * 8).unwrap_or(0);
            bnd.set_vs(1, cl_sreg);
            bnd.set_imm(2, disp_cl);
            bnd.emit_inst(
                Silicon64Inst::Vl1LoadBase,
                vl1_pred,
                false,
                &[
                    ("dest_vreg", 16 + ((idx % 4) as u64)),
                    ("stride", 0),
                    ("base_address", 1),
                    ("sublane_mask", 0),
                    ("offset", 3),
                ],
            )?;
        }

        // 7. `VS`: odd-cycle (`t & 1 == 1`) exclusive-VMEM-port `C_new` store (`0` `VL0/VL1` co-issued -> `0` bank conflicts).
        if (t & 1) == 1 {
            let vs_info = if t <= 5 && has_prev_pop {
                Some((prev_pop_pred, 15_u8, 29 + ((t - 1) / 2)))
            } else if t >= 7 && has_cur_pop {
                let idx = (t - 7) / 2;
                let cs_sreg: u8 = if idx < 2 { 30 } else { 15 };
                Some((14_u8, cs_sreg, idx))
            } else {
                None
            };
            if let Some((vs_pred, cs_sreg, s_idx)) = vs_info {
                let disp_cs = u32::try_from(s_idx * 8).unwrap_or(0);
                bnd.set_vs(2, cs_sreg);
                bnd.set_imm(3, disp_cs);
                bnd.emit_inst(
                    Silicon64Inst::VsStoreBase,
                    vs_pred,
                    false,
                    &[
                        ("source_vreg", 40 + ((s_idx % 8) as u64)),
                        ("stride", 0),
                        ("base_address", 2),
                        ("sublane_mask", 0),
                        ("offset", 4),
                    ],
                )?;
            }
        }

        out.push(bnd.finish_vec());
    }
    Ok(())
}

/// Packs strip-major `C_MACRO` (`F32`, strips of `c_strip_sublanes` sublanes with `16`-sublane row stride)
/// into row-major `C_PACKED` (`BF16`) using zero-bank-conflict `VL0 (even row) + VL1 (odd row at +16)` loads
/// and dual `Va0PackF32ToBf16 + Va1PackF32ToBf16` units (`20` cycles/row for `8`-col `1024`-wide tiles).
#[allow(clippy::cast_sign_loss, clippy::too_many_lines)]
fn emit_glc_pack_strip_c_to_bf16(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    bf16_tile_rows: u32,
    tile_cols: u32,
    c_strip_sublanes: u32,
) -> LibTpuResult<()> {
    let packed_row_stride = tile_cols * 8;
    emit_set_const_u32_64(out, family, tpl, 16, VMEM_C_MACRO_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 17, VMEM_C_PACKED_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 22, 0)?;
    emit_set_const_u32_64(out, family, tpl, 23, bf16_tile_rows)?;
    push_nops_64(out, family, tpl, 2);
    let pk_pc = out.len();

    for col_idx in 0..tile_cols {
        let ns_idx = col_idx / 2;
        let half_off = (col_idx % 2) * 8;
        let even_off = ns_idx * c_strip_sublanes + half_off;
        let odd_off = even_off + 16;
        let v_lo = u64::from(col_idx * 2);
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_vs(0, 16);
        bl.set_imm(1, even_off);
        bl.set_imm(2, odd_off);
        bl.emit_inst(
            Silicon64Inst::Vl0LoadBase,
            14,
            false,
            &[
                ("dest_vreg", v_lo),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        bl.emit_inst(
            Silicon64Inst::Vl1LoadBase,
            14,
            false,
            &[
                ("dest_vreg", v_lo + 1),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 3),
            ],
        )?;
        out.push(bl.finish_vec());
    }
    if tile_cols < 8 {
        push_nops_64(out, family, tpl, 2);
    }

    for pack_grp in 0..u64::from(tile_cols / 2) {
        let v_base = pack_grp * 4;
        let d_base = 16 + pack_grp * 2;
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bp.emit_inst(
            Silicon64Inst::Va0PackF32ToBf16,
            14,
            false,
            &[("dest", d_base), ("x", v_base), ("y_vreg", v_base + 1)],
        )?;
        bp.emit_inst(
            Silicon64Inst::Va1PackF32ToBf16,
            14,
            false,
            &[
                ("dest", d_base + 1),
                ("x", v_base + 2),
                ("y_vreg", v_base + 3),
            ],
        )?;
        if tile_cols == 8 {
            if pack_grp == 0 {
                bp.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 22), ("x", 22), ("y", 49)],
                )?;
            } else if pack_grp == 2 {
                bp.emit_inst(
                    Silicon64Inst::S0CmpIntLt,
                    14,
                    false,
                    &[("pdst", 10), ("x", 22), ("y", 23)],
                )?;
            }
        }
        out.push(bp.finish_vec());
    }
    if tile_cols < 8 {
        push_nops_64(out, family, tpl, 2);
    }

    if tile_cols == 8 {
        for st_idx in 0..8_u32 {
            let col_off = st_idx * 8;
            let cur_pc = out.len();
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.set_vs(0, 17);
            bs.set_imm(1, col_off);
            bs.emit_inst(
                Silicon64Inst::VsStoreBase,
                14,
                false,
                &[
                    ("source_vreg", 16 + u64::from(st_idx)),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            match st_idx {
                1 => {
                    bs.set_imm(0, 32);
                    bs.emit_inst(
                        Silicon64Inst::S0IntAdd,
                        14,
                        false,
                        &[("dest", 16), ("x", 16), ("y", 32)],
                    )?;
                }
                3 => {
                    let rel = ((i32::try_from(pk_pc)
                        .unwrap_or(0)
                        .wrapping_sub(i32::try_from(cur_pc).unwrap_or(0)))
                        as u32)
                        & 0x000F_FFFF;
                    bs.set_imm(0, rel);
                    bs.emit_inst(Silicon64Inst::S0BranchRel, 10, false, &[])?;
                }
                7 => {
                    bs.set_imm(0, packed_row_stride);
                    bs.emit_inst(
                        Silicon64Inst::S0IntAdd,
                        14,
                        false,
                        &[("dest", 17), ("x", 17), ("y", 32)],
                    )?;
                }
                _ => {}
            }
            out.push(bs.finish_vec());
        }
    } else {
        for st_idx in 0..tile_cols {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.set_vs(0, 17);
            bs.set_imm(1, st_idx * 8);
            bs.emit_inst(
                Silicon64Inst::VsStoreBase,
                14,
                false,
                &[
                    ("source_vreg", 16 + u64::from(st_idx)),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            out.push(bs.finish_vec());
        }
        emit_add_const_64(out, family, tpl, 16, 32)?;
        emit_add_const_64(out, family, tpl, 17, packed_row_stride)?;
        emit_loop_latch_64(out, family, tpl, 22, 23, 10, pk_pc)?;
    }
    Ok(())
}

/// Compacts strip-major `C_MACRO` (`F32`) into contiguous row-major `C_PACKED` (`F32`) with zero
/// `32`-bank VMEM conflicts when `!st.pack_output_bf16` (`BF16 -> F32` output stages).
fn emit_glc_compact_strip_c_to_f32(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    pair_rows: u32,
    tile_cols: u32,
    c_strip_sublanes: u32,
) -> LibTpuResult<()> {
    let f32_row_stride = tile_cols * 8;
    emit_set_const_u32_64(out, family, tpl, 16, VMEM_C_MACRO_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 17, VMEM_C_PACKED_SUB)?;
    emit_set_const_u32_64(out, family, tpl, 22, 0)?;
    emit_set_const_u32_64(out, family, tpl, 23, pair_rows)?;
    push_nops_64(out, family, tpl, 2);
    let cp_pc = out.len();

    for col_idx in 0..tile_cols {
        let ns_idx = col_idx / 2;
        let half_off = (col_idx % 2) * 8;
        let even_off = ns_idx * c_strip_sublanes + half_off;
        let odd_off = even_off + 16;
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_vs(0, 16);
        bl.set_imm(1, even_off);
        bl.set_imm(2, odd_off);
        bl.emit_inst(
            Silicon64Inst::Vl0LoadBase,
            14,
            false,
            &[
                ("dest_vreg", u64::from(col_idx)),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        bl.emit_inst(
            Silicon64Inst::Vl1LoadBase,
            14,
            false,
            &[
                ("dest_vreg", 8 + u64::from(col_idx)),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 3),
            ],
        )?;
        out.push(bl.finish_vec());
    }
    push_nops_64(out, family, tpl, 2);

    for st_idx in 0..tile_cols {
        let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs.set_vs(0, 17);
        bs.set_imm(1, st_idx * 8);
        bs.emit_inst(
            Silicon64Inst::VsStoreBase,
            14,
            false,
            &[
                ("source_vreg", u64::from(st_idx)),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        out.push(bs.finish_vec());
    }
    for st_idx in 0..tile_cols {
        let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bs.set_vs(0, 17);
        bs.set_imm(1, f32_row_stride + st_idx * 8);
        bs.emit_inst(
            Silicon64Inst::VsStoreBase,
            14,
            false,
            &[
                ("source_vreg", 8 + u64::from(st_idx)),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        out.push(bs.finish_vec());
    }

    emit_add_const_64(out, family, tpl, 16, 32)?;
    emit_add_const_64(out, family, tpl, 17, f32_row_stride * 2)?;
    emit_loop_latch_64(out, family, tpl, 22, 23, 10, cp_pc)?;
    Ok(())
}
