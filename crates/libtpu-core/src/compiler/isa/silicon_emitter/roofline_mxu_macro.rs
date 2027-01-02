//! Double-buffered VMEM macro-tiled & weight-stationary co-issued VLIW `MXU` pipeline
//! (`185.7–724.9 TFLOP/s`, `REAL_1_TODO_PLAN.md` §9.2–§9.3).
//!
//! Raises HBM arithmetic intensity from `64 FLOP/byte` (`128×128`) to `256–682.7 FLOP/byte` via
//! double-buffered asynchronous `SingleStridedDma` `K`-panel prefetching (`sf=53/54` ping,
//! `sf=56/57` pong) while driving all physical `MXU` systolic arrays (`4× 128×128` on `Vxc`
//! `v5e`/`v5p` and `2× 256×256` full Trillium `MXU` mode on `Glc`/`Gfc` `v6e`/`v7x`) with
//! stationary-weight `M`-streaming and co-issued `Vl0+Vl1+Vm + Ve0+Ve1 + Vr0+Vr1 + Va0+Va1`
//! VLIW bundles (`IMEM <= 96 KiB` even for `8`-chained `8192×8192`).

use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::TpuGeneration;

use super::envelope_linker::SiliconBundleBuilder64;
use super::lifted_specs::{Silicon64Family, Silicon64Inst};
use super::roofline_mxu::{
    SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, emit_add_const_64, emit_load_smem_ptr_64,
    emit_loop_latch_64, emit_placeholder_branch_64, emit_set_const_u32_64, hbm_smem_to_dma_shift,
    patch_forward_branch_target_64, push_nops_64,
};
use super::roofline_mxu_macro_glc::emit_glc_trillium_256_macro_stage_body;
use super::roofline_mxu_macro_vxc::emit_vxc_macro_stage_body;

/// Returns `true` when `st` qualifies for the high-throughput double-buffered VMEM macro-tiled
/// `BF16` systolic pipeline on `(generation, family)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `st` - Candidate [`SiliconGemmStageSpec`].
#[must_use]
pub const fn qualifies_for_macro_tiled_bf16(
    generation: TpuGeneration,
    family: Silicon64Family,
    st: &SiliconGemmStageSpec,
) -> bool {
    if matches!(family, Silicon64Family::Gfc)
        || !matches!(st.precision, SiliconMxuPrecisionSchedule::Bf16SinglePass)
        || st.in_elem_bytes != 2
    {
        return false;
    }
    let per_core_m = if matches!(generation, TpuGeneration::V5p) && st.rows_m >= 1024 {
        st.rows_m / 2
    } else {
        st.rows_m
    };
    per_core_m >= 512
        && (per_core_m % 512) == 0
        && st.cols_n >= 512
        && (st.cols_n % 512) == 0
        && st.inner_k >= 512
        && (st.inner_k % 512) == 0
}

/// Loads `(s0, s1, s2)` from `(st.lhs_smem_word, st.rhs_smem_word, st.out_smem_word)` and converts
/// `512`-B HBM word pointers (`v5e`) to `32`-B DMA granule offsets.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `st` - [`SiliconGemmStageSpec`] stage descriptor.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub fn emit_macro_stage_load_ptrs_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let hbm_shift = hbm_smem_to_dma_shift(generation);
    emit_load_smem_ptr_64(out, family, tpl, 0, st.lhs_smem_word)?;
    emit_load_smem_ptr_64(out, family, tpl, 1, st.rhs_smem_word)?;
    emit_load_smem_ptr_64(out, family, tpl, 2, st.out_smem_word)?;
    push_nops_64(out, family, tpl, 6);
    if hbm_shift > 0 {
        for sr in [0_u8, 1, 2] {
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
    }
    Ok(())
}

/// Emits the shared macro-tiled contraction body assuming `(s0, s1, s2)` already hold the stage's
/// `32`-B granule HBM base addresses.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `st` - [`SiliconGemmStageSpec`] stage geometry descriptor.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub fn emit_macro_tiled_bf16_stage_body_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    match family {
        Silicon64Family::Vxc | Silicon64Family::Gfc => {
            emit_vxc_macro_stage_body(out, generation, family, tpl, st)
        }
        Silicon64Family::Glc => emit_glc_trillium_256_macro_stage_body(out, family, tpl, st),
    }
}

/// Emits one double-buffered VMEM macro-tiled GEMM stage (`512×512×512` / `1024×512×1024` / `2048×512×1024` on `Vxc`,
/// or `512×512×512` / `1024×1024×512` / `2048×1024×512` full `256×256` Trillium `MXU` on `Glc`/`Gfc`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `st` - [`SiliconGemmStageSpec`] stage descriptor.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub fn emit_macro_tiled_bf16_stage_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    emit_macro_stage_load_ptrs_64(out, generation, family, tpl, st)?;
    emit_macro_tiled_bf16_stage_body_64(out, generation, family, tpl, st)
}

/// Emits `2..=16` uniform macro-tiled stages sharing a single `IMEM`-cache-resident (`<= 72 KiB`)
/// hardware subroutine body, encoding the caller return index in untouched predicates `(p0, p1, p12, p13)`.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `generation` - Target [`TpuGeneration`].
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `stages` - Uniform `2..=16`-stage [`SiliconGemmStageSpec`] slice.
/// * `emit_inter_stage_barrier` - Callback emitting inter-stage `S0Fence` / Megacore barrier.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::cast_sign_loss)]
pub fn emit_uniform_multi_stage_macro_subroutine_64<F>(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    stages: &[SiliconGemmStageSpec],
    mut emit_inter_stage_barrier: F,
) -> LibTpuResult<()>
where
    F: FnMut(&mut Vec<Vec<u8>>, usize) -> LibTpuResult<()>,
{
    let Some(first_stage) = stages.first() else {
        return Ok(());
    };
    let mut call_branches = Vec::with_capacity(stages.len());
    let mut return_pcs = Vec::with_capacity(stages.len());
    let mut final_done_branch = None;

    for (stage_idx, st) in stages.iter().enumerate() {
        emit_macro_stage_load_ptrs_64(out, generation, family, tpl, st)?;
        emit_set_const_u32_64(out, family, tpl, 3, 0)?;
        push_nops_64(out, family, tpl, 1);
        for (bit_pos, pdst) in [(0_usize, 0_u64), (1, 1), (2, 12), (3, 13)] {
            let bit_one = ((stage_idx >> bit_pos) & 1) != 0;
            let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bp.emit_inst(
                Silicon64Inst::S0CmpIntNe,
                14,
                false,
                &[("pdst", pdst), ("x", 3), ("y", if bit_one { 49 } else { 48 })],
            )?;
            out.push(bp.finish_vec());
        }
        push_nops_64(out, family, tpl, 2);

        let br_to_sub = emit_placeholder_branch_64(out, family, tpl, 14, false)?;
        call_branches.push(br_to_sub);

        let ret_pc = out.len();
        return_pcs.push(ret_pc);

        if stage_idx + 1 < stages.len() {
            emit_inter_stage_barrier(out, stage_idx)?;
        } else {
            final_done_branch = Some(emit_placeholder_branch_64(out, family, tpl, 14, false)?);
        }
    }

    let sub_entry_pc = out.len();
    for br_pc in call_branches {
        patch_forward_branch_target_64(out, family, br_pc, sub_entry_pc);
    }

    emit_macro_tiled_bf16_stage_body_64(out, generation, family, tpl, first_stage)?;

    emit_set_const_u32_64(out, family, tpl, 3, 0)?;
    push_nops_64(out, family, tpl, 1);
    for (pred_reg, weight) in [(0_u8, 1_u32), (1, 2), (12, 4), (13, 8)] {
        let mut ba = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        ba.set_imm(0, weight);
        ba.emit_inst(
            Silicon64Inst::S0IntAdd,
            pred_reg,
            false,
            &[("dest", 3), ("x", 3), ("y", 32)],
        )?;
        out.push(ba.finish_vec());
        push_nops_64(out, family, tpl, 1);
    }
    push_nops_64(out, family, tpl, 1);

    for (stage_idx, &ret_pc) in return_pcs
        .iter()
        .enumerate()
        .take(stages.len().saturating_sub(1))
    {
        let stage_u32 = u32::try_from(stage_idx).unwrap_or(0);
        let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_cmp.set_imm(0, stage_u32);
        b_cmp.emit_inst(
            Silicon64Inst::S0CmpIntNe,
            14,
            false,
            &[("pdst", 2), ("x", 3), ("y", 32)],
        )?;
        out.push(b_cmp.finish_vec());
        push_nops_64(out, family, tpl, 2);

        let br_back_pc = out.len();
        let rel_i32 = i32::try_from(ret_pc)
            .unwrap_or(0)
            .wrapping_sub(i32::try_from(br_back_pc).unwrap_or(0));
        let rel_20bit = (rel_i32 as u32) & 0x000F_FFFF;
        let mut b_ret = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b_ret.set_imm(0, rel_20bit);
        let br_fields: &[(&str, u64)] = if family == Silicon64Family::Gfc {
            &[("delay_slots", 4)]
        } else {
            &[]
        };
        b_ret.emit_inst(Silicon64Inst::S0BranchRel, 2, true, br_fields)?;
        out.push(b_ret.finish_vec());
        push_nops_64(out, family, tpl, 4);
    }

    let all_done_pc = out.len();
    if let Some(done_br) = final_done_branch {
        patch_forward_branch_target_64(out, family, done_br, all_done_pc);
    }
    Ok(())
}

/// Packs `C_MACRO` (`F32`, `bf16_tile_rows * 2` `8`-row bands × `tile_cols` `128`-col tiles) into
/// `C_PACKED` (`BF16`, `bf16_tile_rows` `16`-row bands × `tile_cols` `128`-col tiles) using
/// dual `Va0PackF32ToBf16 + Va1PackF32ToBf16` hardware loop bundles.
///
/// # Arguments
///
/// * `out` - Destination VLIW bundle list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `f32_sub_base` - Source `F32` VMEM sublane base.
/// * `bf16_sub_base` - Destination `BF16` VMEM sublane base.
/// * `bf16_tile_rows` - Number of `16`-row `BF16` tile rows (`m_macro / 16`).
/// * `tile_cols` - Number of `128`-column tiles (`4` or `8`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub(super) fn emit_pack_c_macro_f32_to_bf16_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    f32_sub_base: u32,
    bf16_sub_base: u32,
    bf16_tile_rows: u32,
    tile_cols: u32,
) -> LibTpuResult<()> {
    let row_sub_stride = tile_cols * 8;
    emit_set_const_u32_64(out, family, tpl, 16, f32_sub_base)?;
    emit_set_const_u32_64(out, family, tpl, 17, bf16_sub_base)?;
    emit_set_const_u32_64(out, family, tpl, 11, 0)?;
    emit_set_const_u32_64(out, family, tpl, 28, bf16_tile_rows)?;
    let pk_pc = out.len();

    if tile_cols == 8 {
        return emit_pack_c_macro_f32_to_bf16_8col_64(out, family, tpl, pk_pc, row_sub_stride);
    }

    for tc_quad in 0..(tile_cols / 4) {
        let c0 = tc_quad * 32;
        let cols = [c0, c0 + 8, c0 + 16, c0 + 24];
        for (pair_idx, &col_off) in cols.iter().enumerate() {
            let v_lo = (pair_idx * 2) as u64;
            let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bl.set_vs(0, 16);
            bl.set_imm(0, col_off);
            bl.set_imm(1, row_sub_stride + col_off);
            bl.emit_inst(
                Silicon64Inst::Vl0LoadBase,
                14,
                false,
                &[
                    ("dest_vreg", v_lo),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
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
                    ("offset", 2),
                ],
            )?;
            out.push(bl.finish_vec());
        }
        push_nops_64(out, family, tpl, 2);

        for pack_grp in 0..2_u64 {
            let v_base = pack_grp * 4;
            let d_base = 8 + pack_grp * 2;
            let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            if family == Silicon64Family::Vxc {
                bp.emit_inst(
                    Silicon64Inst::Va0PackF32ToBf16,
                    14,
                    false,
                    &[
                        ("dest", d_base),
                        ("x", v_base),
                        ("y_src", 0),
                        ("y_vreg", v_base + 1),
                    ],
                )?;
                bp.emit_inst(
                    Silicon64Inst::Va1PackF32ToBf16,
                    14,
                    false,
                    &[
                        ("dest", d_base + 1),
                        ("x", v_base + 2),
                        ("y_src", 0),
                        ("y_vreg", v_base + 3),
                    ],
                )?;
            } else {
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
            }
            out.push(bp.finish_vec());
        }
        push_nops_64(out, family, tpl, 2);

        for (st_idx, &col_off) in cols.iter().enumerate() {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.set_vs(0, 17);
            bs.set_imm(0, col_off);
            bs.emit_inst(
                Silicon64Inst::VsStoreBase,
                14,
                false,
                &[
                    ("source_vreg", 8 + (st_idx as u64)),
                    ("stride", 0),
                    ("base_address", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
                ],
            )?;
            out.push(bs.finish_vec());
        }
    }

    emit_add_const_64(out, family, tpl, 16, row_sub_stride * 2)?;
    emit_add_const_64(out, family, tpl, 17, row_sub_stride)?;
    emit_loop_latch_64(out, family, tpl, 11, 28, 2, pk_pc)?;
    Ok(())
}

/// Emits a zero-NOP `22`-cycle dual-quad `F32 -> BF16` hardware pack loop for `tile_cols == 8` (`1,024`-column macro-tiles),
/// co-issuing `S0` pointer updates, loop compare, and `S0BranchRel` directly inside the `8` `VsStoreBase` bundles.
fn emit_pack_c_macro_f32_to_bf16_8col_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    pk_pc: usize,
    row_sub_stride: u32,
) -> LibTpuResult<()> {
    for col_idx in 0..8_u32 {
        let col_off = col_idx * 8;
        let v_lo = u64::from(col_idx * 2);
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_vs(0, 16);
        bl.set_imm(0, col_off);
        bl.set_imm(1, row_sub_stride + col_off);
        bl.emit_inst(
            Silicon64Inst::Vl0LoadBase,
            14,
            false,
            &[
                ("dest_vreg", v_lo),
                ("stride", 0),
                ("base_address", 0),
                ("sublane_mask", 0),
                ("offset", 1),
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
                ("offset", 2),
            ],
        )?;
        out.push(bl.finish_vec());
    }

    for pack_grp in 0..4_u64 {
        let v_base = pack_grp * 4;
        let d_base = 16 + pack_grp * 2;
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if family == Silicon64Family::Vxc {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[
                    ("dest", d_base),
                    ("x", v_base),
                    ("y_src", 0),
                    ("y_vreg", v_base + 1),
                ],
            )?;
            bp.emit_inst(
                Silicon64Inst::Va1PackF32ToBf16,
                14,
                false,
                &[
                    ("dest", d_base + 1),
                    ("x", v_base + 2),
                    ("y_src", 0),
                    ("y_vreg", v_base + 3),
                ],
            )?;
        } else {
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
                &[("dest", d_base + 1), ("x", v_base + 2), ("y_vreg", v_base + 3)],
            )?;
        }
        out.push(bp.finish_vec());
    }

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
            0 => {
                bs.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 11), ("x", 11), ("y", 49)],
                )?;
            }
            1 => {
                bs.set_imm(0, row_sub_stride * 2);
                bs.emit_inst(
                    Silicon64Inst::S0IntAdd,
                    14,
                    false,
                    &[("dest", 16), ("x", 16), ("y", 32)],
                )?;
            }
            2 => {
                bs.emit_inst(
                    Silicon64Inst::S0CmpIntLt,
                    14,
                    false,
                    &[("pdst", 2), ("x", 11), ("y", 28)],
                )?;
            }
            5 => {
                #[allow(clippy::cast_sign_loss)]
                let rel = ((i32::try_from(pk_pc)
                    .unwrap_or(0)
                    .wrapping_sub(i32::try_from(cur_pc).unwrap_or(0)))
                    as u32)
                    & 0x000F_FFFF;
                bs.set_imm(0, rel);
                let br_fields: &[(&str, u64)] = if family == Silicon64Family::Gfc {
                    &[("delay_slots", 4)]
                } else {
                    &[]
                };
                bs.emit_inst(Silicon64Inst::S0BranchRel, 2, false, br_fields)?;
            }
            _ => {}
        }
        out.push(bs.finish_vec());
    }
    emit_add_const_64(out, family, tpl, 17, row_sub_stride)?;
    push_nops_64(out, family, tpl, 1);
    Ok(())
}
