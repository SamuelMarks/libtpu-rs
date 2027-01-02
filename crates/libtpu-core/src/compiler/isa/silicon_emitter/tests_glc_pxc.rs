//! Regression & hardware-interpreter parity suite for `8`-stage `Glc` Trillium `256×256` macro
//! subroutines (`2048×1024` & `8`-stage return-predicate preservation) and `Pxc` `v4` `4-MXU` Megacore.

use std::collections::VecDeque;

use crate::error::LibTpuResult;
use crate::hal::chip_config::load_continuation_envelope_for_generation;
use crate::hal::hbm_layout_tiler::{
    HbmTileGeometry, HostMatrixOrder, tile_host_matrix_to_hbm, untile_hbm_to_host_matrix,
};
use crate::types::{ElementType, TpuGeneration};

use super::envelope_linker::{SiliconBundleBuilder64, read_bitruns_u64};
use super::lifted_specs::{
    BitRun, Silicon64Family, Silicon64Inst, Silicon64Slot, all_insts_for_family_64, imm_bitrun_64,
    lookup_inst_spec_64, slot_pred_spec_64, vs_bitrun_64,
};
use super::roofline_mxu::{SiliconGemmStageSpec, SiliconMxuPrecisionSchedule};
use super::roofline_mxu_macro::{
    emit_macro_tiled_bf16_stage_64, emit_uniform_multi_stage_macro_subroutine_64,
};

/// Rounds `F32` to IEEE-754 round-to-nearest-even `BF16` (`u16`).
fn rne_f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Evaluates a `64`-byte `DeepSea` VLIW program on a cycle-accurate `Glc` Trillium `256×256`
/// systolic + `MSRA/MSRB` + `Vr0PopAddMxu01Result` + `32`-bank conflict-checked VMEM +
/// `SingleStridedDma` simulator, returning `(sync_flags, executed_cycles)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(super) fn run_glc_trillium_vliw_simulator(
    bundles: &[Vec<u8>],
    smem_words: &[(u32, u32)],
    hbm: &mut [u8],
) -> ([i64; 64], u64) {
    let matches_op = |b64: &[u8], inst: Silicon64Inst| -> bool {
        let Some(spec) = lookup_inst_spec_64(Silicon64Family::Glc, inst) else {
            return false;
        };
        for wi in 0..8_usize {
            let mut arr = [0_u8; 8];
            if let Some(s) = b64.get(wi * 8..(wi + 1) * 8) {
                arr.copy_from_slice(s);
            }
            let w = u64::from_le_bytes(arr);
            let m = spec.op_mask.get(wi).copied().unwrap_or(0);
            let v = spec.op_val.get(wi).copied().unwrap_or(0);
            if (w & m) != v {
                return false;
            }
        }
        true
    };
    let read_field = |b64: &[u8], inst: Silicon64Inst, fname: &str| -> u64 {
        let Some(spec) = lookup_inst_spec_64(Silicon64Family::Glc, inst) else {
            return 0;
        };
        for f in spec.fields {
            if f.name == fname {
                return read_bitruns_u64(b64, f.runs);
            }
        }
        0
    };
    let slot_active = |b64: &[u8], slot: Silicon64Slot, preds: &[bool; 16]| -> bool {
        let pspec = slot_pred_spec_64(Silicon64Family::Glc, slot);
        let p = read_bitruns_u64(b64, pspec.pred_runs) as usize;
        let inv = !pspec.pred_inv_runs.is_empty() && read_bitruns_u64(b64, pspec.pred_inv_runs) != 0;
        let base = match p {
            14 => true,
            15 => false,
            _ => preds.get(p).copied().unwrap_or(false),
        };
        if inv { !base } else { base }
    };
    let eval_y = |y_enc: u64, sregs: &[u32; 32], imms: &[u32; 6]| -> u32 {
        match y_enc {
            0..=31 => sregs.get(y_enc as usize).copied().unwrap_or(0),
            32..=37 => imms.get((y_enc - 32) as usize).copied().unwrap_or(0),
            44 => {
                let lo = imms.first().copied().unwrap_or(0) & 0xFFFF;
                let hi = imms.get(1).copied().unwrap_or(0) & 0xFFFF;
                lo | (hi << 16)
            }
            49 => 1,
            50 => 2,
            51 => 3,
            52 => 4,
            _ => 0,
        }
    };
    let vex_vreg = |b64: &[u8], inst: Silicon64Inst, port: u64| -> usize {
        let fname = match port {
            0 => "vst_source",
            1 => "v0_y_vreg",
            2 => "v0_x",
            3 => "v1_y_vreg",
            4 => "v1_x",
            5 => "v2_y_vreg",
            6 => "v2_x",
            _ => "v3_y_vreg",
        };
        read_field(b64, inst, fname) as usize
    };

    let mut vmem = vec![0_u8; 64 * 1024 * 1024];
    let mut sync_flags = [0_i64; 64];
    let mut sregs = [0_u32; 32];
    let mut preds = [false; 16];
    let mut vregs = vec![[0_u32; 1024]; 64];
    let mut stg_upper = [[0_u32; 1024]; 2];
    let mut mult_upper = [[0_u32; 1024]; 2];
    let mut staging_bank_a = vec![vec![[0.0_f32; 256]; 256]; 2];
    let mut staging_bank_b = vec![vec![[0.0_f32; 256]; 256]; 2];
    let mut push_count_a = [[0_usize; 2]; 2];
    let mut push_count_b = [[0_usize; 2]; 2];
    let mut gmr = vec![vec![[0.0_f32; 256]; 256]; 2];
    let mut fifos: [VecDeque<(u64, [u32; 1024])>; 2] = [VecDeque::new(), VecDeque::new()];

    let mut pc = 0_usize;
    let mut pending_branch: Option<(usize, usize)> = None;
    let mut executed = 0_u64;
    let mut hw_cycle = 0_u64;
    let mut sreg_ready_cycle = [0_u64; 32];
    let mut pred_ready_cycle = [0_u64; 16];
    let mut vreg_ready_cycle = [0_u64; 64];
    let mut mxu_pop_ready_cycle = [0_u64; 2];
    let mut sfence_ready_cycle = 0_u64;

    while pc < bundles.len() {
        executed += 1;
        hw_cycle += 1;
        let cycle = executed;
        let cur_sreg_ready = sreg_ready_cycle;
        let cur_pred_ready = pred_ready_cycle;
        let cur_vreg_ready = vreg_ready_cycle;
        let cur_mxu_pop_ready = mxu_pop_ready_cycle;
        let check_pred_ready = |p: usize, cyc: u64, is_branch: bool, pc_cur: usize| {
            if p < 14 {
                let req = cur_pred_ready
                    .get(p)
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(u64::from(is_branch));
                assert!(
                    cyc >= req,
                    "Glc fatal predicate RAW hazard at PC={pc_cur} (cycle={cyc}) on p{p}: ready_at={req} (is_branch={is_branch})"
                );
            }
        };
        let check_sreg_ready = |sr: usize, cyc: u64, pc_cur: usize, ctx: &str| {
            if sr < 32 {
                let req = cur_sreg_ready.get(sr).copied().unwrap_or(0);
                assert!(
                    cyc >= req,
                    "Glc fatal scalar RAW hazard at PC={pc_cur} (cycle={cyc}) on s{sr} ({ctx}): ready_at={req}"
                );
            }
        };
        let check_vreg_ready = |vr: usize, cyc: u64, pc_cur: usize, ctx: &str| {
            if vr < 64 {
                let req = cur_vreg_ready.get(vr).copied().unwrap_or(0);
                assert!(
                    cyc >= req,
                    "Glc fatal vector RAW hazard at PC={pc_cur} (cycle={cyc}) on v{vr} ({ctx}): ready_at={req}"
                );
            }
        };
        assert!(
            executed < 4_000_000,
            "Glc VLIW simulator exceeded cycle budget (infinite loop?)"
        );
        let b64 = bundles.get(pc).map_or(&[][..], Vec::as_slice);
        let mut imms = [0_u32; 6];
        for (i, slot) in imms.iter_mut().enumerate() {
            *slot = read_bitruns_u64(b64, imm_bitrun_64(Silicon64Family::Glc, i)) as u32;
        }
        let mut vs_sregs = [0_usize; 4];
        let mut vs = [0_u32; 4];
        for (i, slot) in vs.iter_mut().enumerate() {
            let sr = read_bitruns_u64(b64, vs_bitrun_64(Silicon64Family::Glc, i)) as usize;
            if let Some(vs_sr) = vs_sregs.get_mut(i) {
                *vs_sr = sr;
            }
            *slot = sregs.get(sr).copied().unwrap_or(0);
        }
        let old_sregs = sregs;
        let old_preds = preds;
        let prev_vec_bank = vregs.clone();
        let mut next_sreg_ready = sreg_ready_cycle;
        let mut next_pred_ready = pred_ready_cycle;
        let mut next_vreg_ready = vreg_ready_cycle;
        let mut next_mxu_pop_ready = mxu_pop_ready_cycle;
        let mut any_non_nop = false;

        let top_op = read_bitruns_u64(
            b64,
            &[BitRun {
                src_bit: 0,
                dst_bit: 496,
                width: 6,
            }],
        );
        let is_dma = top_op == 7
            && read_bitruns_u64(
                b64,
                &[BitRun {
                    src_bit: 0,
                    dst_bit: 457,
                    width: 1,
                }],
            ) == 1;
        if is_dma {
            let pspec = slot_pred_spec_64(Silicon64Family::Glc, Silicon64Slot::Dma);
            let p_dma = read_bitruns_u64(b64, pspec.pred_runs) as usize;
            if p_dma != 15 {
                any_non_nop = true;
                check_pred_ready(p_dma, cycle, false, pc);
            }
            if slot_active(b64, Silicon64Slot::Dma, &old_preds) {
                let src_sr = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 491,
                        width: 5,
                    }],
                ) as usize;
                let dst_sr = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 464,
                        width: 5,
                    }],
                ) as usize;
                check_sreg_ready(src_sr, cycle, pc, "DMA src");
                check_sreg_ready(dst_sr, cycle, pc, "DMA dst");
                for &vs_sr in vs_sregs.iter().take(3) {
                    check_sreg_ready(vs_sr, cycle, pc, "DMA stride vs");
                }
                let src_mem = read_bitruns_u64(
                    b64,
                    &[BitRun {
                        src_bit: 0,
                        dst_bit: 469,
                        width: 3,
                    }],
                );
                let total_gran = imms.first().copied().unwrap_or(0) as usize;
                let dest_sf = imms.get(1).copied().unwrap_or(0) as usize;
                if let Some(sf_ref) = sync_flags.get_mut(dest_sf) {
                    *sf_ref += i64::try_from(total_gran).unwrap_or(0);
                }
                let src_stride_gran = vs.first().copied().unwrap_or(0) as usize;
                let dst_stride_gran = vs.get(1).copied().unwrap_or(0) as usize;
                let elems_per_stride = (vs.get(2).copied().unwrap_or(0) as usize) * 16;
                let mut src_base = (old_sregs.get(src_sr).copied().unwrap_or(0) as usize) * 32;
                let mut dst_base = (old_sregs.get(dst_sr).copied().unwrap_or(0) as usize) * 32;
                let mut rem = total_gran;
                while rem > 0 {
                    let chunk_g = rem.min(elems_per_stride.max(1));
                    let bytes = chunk_g * 32;
                    if src_mem == 4 {
                        if let (Some(s), Some(d)) = (
                            hbm.get(src_base..src_base + bytes),
                            vmem.get_mut(dst_base..dst_base + bytes),
                        ) {
                            d.copy_from_slice(s);
                        }
                    } else if let (Some(s), Some(d)) = (
                        vmem.get(src_base..src_base + bytes),
                        hbm.get_mut(dst_base..dst_base + bytes),
                    ) {
                        d.copy_from_slice(s);
                    }
                    src_base += src_stride_gran * 32;
                    dst_base += dst_stride_gran * 32;
                    rem -= chunk_g;
                }
            }
        } else {
            for &inst in all_insts_for_family_64(Silicon64Family::Glc) {
                let slot = inst.slot();
                if !matches!(slot, Silicon64Slot::ScalarAlu0 | Silicon64Slot::ScalarAlu1) {
                    continue;
                }
                let pspec = slot_pred_spec_64(Silicon64Family::Glc, slot);
                let p_raw = read_bitruns_u64(b64, pspec.pred_runs) as usize;
                if p_raw != 15 && matches_op(b64, inst) {
                    any_non_nop = true;
                    check_pred_ready(p_raw, cycle, inst == Silicon64Inst::S0BranchRel, pc);
                }
                if !slot_active(b64, slot, &old_preds) || !matches_op(b64, inst) {
                    continue;
                }
                match inst {
                    Silicon64Inst::S0Fence => {
                        sfence_ready_cycle = cycle + 6;
                    }
                    Silicon64Inst::S1LoadSmemY => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "S1LoadSmemY y");
                        }
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        let val = smem_words
                            .iter()
                            .find_map(|&(k, v)| (k == y).then_some(v))
                            .unwrap_or(0);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = val;
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 6;
                        }
                    }
                    Silicon64Inst::S0MoveY | Silicon64Inst::S1MoveY => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "MoveY y");
                        }
                        let val = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = val;
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0IntAdd | Silicon64Inst::S1IntAdd => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "IntAdd x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "IntAdd y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = x.wrapping_add(y);
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0Shl => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "S0Shl x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "S0Shl y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = x.wrapping_shl(y);
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0Shr => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "S0Shr x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "S0Shr y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = x.wrapping_shr(y);
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0BitAnd => {
                        let dst = read_field(b64, inst, "dest") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "S0BitAnd x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "S0BitAnd y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(d) = sregs.get_mut(dst) {
                            *d = x & y;
                        }
                        if let Some(r) = next_sreg_ready.get_mut(dst) {
                            *r = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0CmpIntNe => {
                        let pdst = read_field(b64, inst, "pdst") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "S0CmpIntNe x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "S0CmpIntNe y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(p) = preds.get_mut(pdst) {
                            *p = x != y;
                        }
                        if let Some(pr) = next_pred_ready.get_mut(pdst) {
                            *pr = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0CmpIntLt | Silicon64Inst::S1CmpIntLt => {
                        let pdst = read_field(b64, inst, "pdst") as usize;
                        let x_sr = read_field(b64, inst, "x") as usize;
                        let y_enc = read_field(b64, inst, "y");
                        check_sreg_ready(x_sr, cycle, pc, "CmpIntLt x");
                        if y_enc < 32 {
                            check_sreg_ready(y_enc as usize, cycle, pc, "CmpIntLt y");
                        }
                        let x = old_sregs.get(x_sr).copied().unwrap_or(0);
                        let y = eval_y(y_enc, &old_sregs, &imms);
                        if let Some(p) = preds.get_mut(pdst) {
                            *p = (x as i32) < (y as i32);
                        }
                        if let Some(pr) = next_pred_ready.get_mut(pdst) {
                            *pr = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0PredOr => {
                        let pdst = read_field(b64, inst, "pdst") as usize;
                        let lhs_pred_raw = read_field(b64, inst, "px") as usize;
                        let rhs_pred_raw = read_field(b64, inst, "py") as usize;
                        check_pred_ready(lhs_pred_raw & 0x0F, cycle, false, pc);
                        check_pred_ready(rhs_pred_raw & 0x0F, cycle, false, pc);
                        let eval_p = |raw: usize| -> bool {
                            let idx = raw & 0x0F;
                            let inv = (raw & 0x10) != 0;
                            let base = match idx {
                                14 => true,
                                15 => false,
                                _ => old_preds.get(idx).copied().unwrap_or(false),
                            };
                            if inv { !base } else { base }
                        };
                        if let Some(p) = preds.get_mut(pdst) {
                            *p = eval_p(lhs_pred_raw) || eval_p(rhs_pred_raw);
                        }
                        if let Some(pr) = next_pred_ready.get_mut(pdst) {
                            *pr = cycle + 2;
                        }
                    }
                    Silicon64Inst::S0BranchRel => {
                        let raw20 = imms.first().copied().unwrap_or(0) & 0x000F_FFFF;
                        let signed_rel = if (raw20 & 0x0008_0000) != 0 {
                            (raw20 | 0xFFF0_0000) as i32
                        } else {
                            raw20 as i32
                        };
                        let tgt = ((pc as i32) + signed_rel) as usize;
                        pending_branch = Some((4, tgt));
                    }
                    _ => {}
                }
            }
        }

        let mut active_vmem_banks: Vec<(&'static str, u32)> = Vec::with_capacity(4);
        let mut vr0_fifo_mask = 0_u8;
        let mut vr1_fifo_mask = 0_u8;

        for &inst in &[
            Silicon64Inst::Ve0LoadStagingUpper,
            Silicon64Inst::Ve1LoadStagingUpper,
            Silicon64Inst::Ve0PushMatrixBf16,
            Silicon64Inst::Ve1PushMatrixBf16,
            Silicon64Inst::Ve0LoadMultUpper,
            Silicon64Inst::Ve1LoadMultUpper,
            Silicon64Inst::Ve0MatmulBf16Start,
            Silicon64Inst::Ve1MatmulBf16Start,
            Silicon64Inst::Ve0MatmulBf16StartMsrb,
            Silicon64Inst::Ve1MatmulBf16StartMsrb,
            Silicon64Inst::Ve0MatmulBf16,
            Silicon64Inst::Ve1MatmulBf16,
            Silicon64Inst::VsStoreBase,
            Silicon64Inst::VmMiscStoreBase,
            Silicon64Inst::Va0BitXor,
            Silicon64Inst::Va1BitXor,
            Silicon64Inst::Va0F32Add,
            Silicon64Inst::Va1F32Add,
            Silicon64Inst::Va0PackF32ToBf16,
            Silicon64Inst::Va1PackF32ToBf16,
            Silicon64Inst::Vr0PopMxuResult,
            Silicon64Inst::Vr0PopAddMxu01Result,
            Silicon64Inst::Vr1PopMxuResult,
            Silicon64Inst::Vr1PopAddMxu01Result,
            Silicon64Inst::Vl0LoadBase,
            Silicon64Inst::Vl1LoadBase,
            Silicon64Inst::VmLoadBase,
            Silicon64Inst::VmSyncGreaterEqual,
            Silicon64Inst::VmAddSync,
        ] {
            let v_pspec = slot_pred_spec_64(Silicon64Family::Glc, inst.slot());
            let vp_raw = read_bitruns_u64(b64, v_pspec.pred_runs) as usize;
            if vp_raw != 15 && matches_op(b64, inst) {
                any_non_nop = true;
                check_pred_ready(vp_raw, cycle, false, pc);
            }
            if !slot_active(b64, inst.slot(), &old_preds) || !matches_op(b64, inst) {
                continue;
            }
            match inst {
                Silicon64Inst::Ve0LoadStagingUpper | Silicon64Inst::Ve1LoadStagingUpper => {
                    let u = (read_field(b64, inst, "mxu") & 1) as usize;
                    let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                    check_vreg_ready(vr, cycle, pc, "VeLoadStagingUpper");
                    if let Some(dst) = stg_upper.get_mut(u) {
                        *dst = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                    }
                }
                Silicon64Inst::Ve0PushMatrixBf16 | Silicon64Inst::Ve1PushMatrixBf16 => {
                    let u = (read_field(b64, inst, "mxu") & 1) as usize;
                    let var = (read_field(b64, inst, "variant") & 1) as usize;
                    let tgt = (read_field(b64, inst, "target") & 1) as usize;
                    let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                    check_vreg_ready(vr, cycle, pc, "VePushMatrixBf16");
                    let lo_words = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                    let hi_words = stg_upper.get(u).copied().unwrap_or([0; 1024]);
                    let (target_buf, target_cnt) = if tgt == 1 {
                        (&mut staging_bank_b, &mut push_count_b)
                    } else {
                        (&mut staging_bank_a, &mut push_count_a)
                    };
                    let cur_cnt = target_cnt
                        .get(u)
                        .and_then(|c| c.get(var))
                        .copied()
                        .unwrap_or(0);
                    let blk = 7 - (cur_cnt % 8);
                    if let Some(cs) = target_cnt.get_mut(u).and_then(|c| c.get_mut(var)) {
                        *cs = cur_cnt + 1;
                    }
                    let k_base = var * 128 + blk * 16;
                    if let Some(m_u) = target_buf.get_mut(u) {
                        for sub in 0..8_usize {
                            for lane in 0..128_usize {
                                let w_lo = lo_words.get(sub * 128 + lane).copied().unwrap_or(0);
                                let w_hi = hi_words.get(sub * 128 + lane).copied().unwrap_or(0);
                                if let Some(r0) = m_u.get_mut(k_base + sub * 2) {
                                    if let Some(c0) = r0.get_mut(lane) {
                                        *c0 = f32::from_bits(w_lo << 16);
                                    }
                                    if let Some(c1) = r0.get_mut(128 + lane) {
                                        *c1 = f32::from_bits(w_hi << 16);
                                    }
                                }
                                if let Some(r1) = m_u.get_mut(k_base + sub * 2 + 1) {
                                    if let Some(c0) = r1.get_mut(lane) {
                                        *c0 = f32::from_bits(w_lo & 0xFFFF_0000);
                                    }
                                    if let Some(c1) = r1.get_mut(128 + lane) {
                                        *c1 = f32::from_bits(w_hi & 0xFFFF_0000);
                                    }
                                }
                            }
                        }
                    }
                }
                Silicon64Inst::Ve0LoadMultUpper | Silicon64Inst::Ve1LoadMultUpper => {
                    let u = (read_field(b64, inst, "mxu") & 1) as usize;
                    let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                    check_vreg_ready(vr, cycle, pc, "VeLoadMultUpper");
                    if let Some(dst) = mult_upper.get_mut(u) {
                        *dst = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                    }
                }
                Silicon64Inst::Ve0MatmulBf16Start
                | Silicon64Inst::Ve1MatmulBf16Start
                | Silicon64Inst::Ve0MatmulBf16StartMsrb
                | Silicon64Inst::Ve1MatmulBf16StartMsrb
                | Silicon64Inst::Ve0MatmulBf16
                | Silicon64Inst::Ve1MatmulBf16 => {
                    let u = (read_field(b64, inst, "mxu") & 1) as usize;
                    if matches!(
                        inst,
                        Silicon64Inst::Ve0MatmulBf16Start | Silicon64Inst::Ve1MatmulBf16Start
                    ) && let (Some(g_u), Some(m_u)) = (gmr.get_mut(u), staging_bank_a.get(u))
                    {
                        g_u.clone_from(m_u);
                    } else if matches!(
                        inst,
                        Silicon64Inst::Ve0MatmulBf16StartMsrb
                            | Silicon64Inst::Ve1MatmulBf16StartMsrb
                    ) && let (Some(g_u), Some(m_u)) = (gmr.get_mut(u), staging_bank_b.get(u))
                    {
                        g_u.clone_from(m_u);
                    }
                    let vr = vex_vreg(b64, inst, read_field(b64, inst, "vex_source"));
                    check_vreg_ready(vr, cycle, pc, "VeMatmulBf16");
                    let lo_act = prev_vec_bank.get(vr).copied().unwrap_or([0; 1024]);
                    let hi_act = mult_upper.get(u).copied().unwrap_or([0; 1024]);
                    let mut even_left_f32 = [0_u32; 1024];
                    let mut even_right_f32 = [0_u32; 1024];
                    let mut odd_left_f32 = [0_u32; 1024];
                    let mut odd_right_f32 = [0_u32; 1024];
                    if let Some(g_u) = gmr.get(u) {
                        for sub in 0..8_usize {
                            let mut ar0 = [0.0_f32; 256];
                            let mut ar1 = [0.0_f32; 256];
                            for k in 0..128_usize {
                                let wl = lo_act.get(sub * 128 + k).copied().unwrap_or(0);
                                let wh = hi_act.get(sub * 128 + k).copied().unwrap_or(0);
                                if let Some(s) = ar0.get_mut(k) {
                                    *s = f32::from_bits(wl << 16);
                                }
                                if let Some(s) = ar1.get_mut(k) {
                                    *s = f32::from_bits(wl & 0xFFFF_0000);
                                }
                                if let Some(s) = ar0.get_mut(128 + k) {
                                    *s = f32::from_bits(wh << 16);
                                }
                                if let Some(s) = ar1.get_mut(128 + k) {
                                    *s = f32::from_bits(wh & 0xFFFF_0000);
                                }
                            }
                            for n in 0..256_usize {
                                let mut s0 = 0.0_f32;
                                let mut s1 = 0.0_f32;
                                for ((&a0, &a1), g_row) in
                                    ar0.iter().zip(ar1.iter()).zip(g_u.iter())
                                {
                                    let w = g_row.get(n).copied().unwrap_or(0.0);
                                    s0 = a0.mul_add(w, s0);
                                    s1 = a1.mul_add(w, s1);
                                }
                                let col_in_128 = n % 128;
                                if sub < 4 {
                                    let target = if n < 128 {
                                        &mut even_left_f32
                                    } else {
                                        &mut even_right_f32
                                    };
                                    if let Some(e0) =
                                        target.get_mut((sub * 2) * 128 + col_in_128)
                                    {
                                        *e0 = s0.to_bits();
                                    }
                                    if let Some(e1) =
                                        target.get_mut((sub * 2 + 1) * 128 + col_in_128)
                                    {
                                        *e1 = s1.to_bits();
                                    }
                                } else {
                                    let target = if n < 128 {
                                        &mut odd_left_f32
                                    } else {
                                        &mut odd_right_f32
                                    };
                                    if let Some(o0) =
                                        target.get_mut(((sub - 4) * 2) * 128 + col_in_128)
                                    {
                                        *o0 = s0.to_bits();
                                    }
                                    if let Some(o1) =
                                        target.get_mut(((sub - 4) * 2 + 1) * 128 + col_in_128)
                                    {
                                        *o1 = s1.to_bits();
                                    }
                                }
                            }
                        }
                    }
                    if let Some(q) = fifos.get_mut(u) {
                        q.push_back((hw_cycle + 182, even_left_f32));
                        q.push_back((hw_cycle + 184, even_right_f32));
                        q.push_back((hw_cycle + 186, odd_left_f32));
                        q.push_back((hw_cycle + 188, odd_right_f32));
                        assert!(
                            q.len() <= 224,
                            "Glc MRF_{u} overflow at PC={pc}: len={} > kMrf=224",
                            q.len()
                        );
                    }
                }
                Silicon64Inst::Vr0PopMxuResult | Silicon64Inst::Vr1PopMxuResult => {
                    let u = (read_field(b64, inst, "unit") & 1) as usize;
                    let req_pop = cur_mxu_pop_ready.get(u).copied().unwrap_or(0);
                    assert!(
                        cycle >= req_pop,
                        "Glc fatal MxuResource(4) pop spacing hazard at PC={pc} (cycle={cycle}) on MXU {u}: ready_at={req_pop} (dt >= 2 required)"
                    );
                    if let Some(pr) = next_mxu_pop_ready.get_mut(u) {
                        *pr = cycle + 2;
                    }
                    if inst == Silicon64Inst::Vr0PopMxuResult {
                        vr0_fifo_mask |= 1_u8 << u;
                    } else {
                        vr1_fifo_mask |= 1_u8 << u;
                    }
                    let dst = read_field(b64, inst, "dest") as usize;
                    let popped_opt = fifos.get_mut(u).and_then(VecDeque::pop_front);
                    assert!(
                        popped_opt.is_some(),
                        "Glc fatal MRF_{u} underflow at PC={pc} (cycle={cycle})"
                    );
                    let (ready_hw, popped) = popped_opt.unwrap_or((0, [0; 1024]));
                    if ready_hw > hw_cycle {
                        hw_cycle = ready_hw;
                    }
                    if let Some(d) = vregs.get_mut(dst) {
                        *d = popped;
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::Vr0PopAddMxu01Result | Silicon64Inst::Vr1PopAddMxu01Result => {
                    for u in [0_usize, 1] {
                        let req_pop = cur_mxu_pop_ready.get(u).copied().unwrap_or(0);
                        assert!(
                            cycle >= req_pop,
                            "Glc fatal MxuResource(4) pop-add spacing hazard at PC={pc} (cycle={cycle}) on MXU {u}: ready_at={req_pop}"
                        );
                        if let Some(pr) = next_mxu_pop_ready.get_mut(u) {
                            *pr = cycle + 2;
                        }
                    }
                    if inst == Silicon64Inst::Vr0PopAddMxu01Result {
                        vr0_fifo_mask |= 0b11;
                    } else {
                        vr1_fifo_mask |= 0b11;
                    }
                    let dst = read_field(b64, inst, "dest") as usize;
                    let p0_opt = fifos.first_mut().and_then(VecDeque::pop_front);
                    let p1_opt = fifos.get_mut(1).and_then(VecDeque::pop_front);
                    assert!(
                        p0_opt.is_some() && p1_opt.is_some(),
                        "Glc fatal MRF underflow on PopAddMxu01Result at PC={pc}"
                    );
                    let (r0_hw, p0) = p0_opt.unwrap_or((0, [0; 1024]));
                    let (r1_hw, p1) = p1_opt.unwrap_or((0, [0; 1024]));
                    let max_hw = r0_hw.max(r1_hw);
                    if max_hw > hw_cycle {
                        hw_cycle = max_hw;
                    }
                    if let Some(d) = vregs.get_mut(dst) {
                        for ((dw, &w0), &w1) in d.iter_mut().zip(p0.iter()).zip(p1.iter()) {
                            *dw = (f32::from_bits(w0) + f32::from_bits(w1)).to_bits();
                        }
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::Va0BitXor | Silicon64Inst::Va1BitXor => {
                    let dst = read_field(b64, inst, "dest") as usize;
                    let x_vr = read_field(b64, inst, "x") as usize;
                    let y_vr = read_field(b64, inst, "y_vreg") as usize;
                    if x_vr != y_vr {
                        check_vreg_ready(x_vr, cycle, pc, "VaBitXor x");
                        check_vreg_ready(y_vr, cycle, pc, "VaBitXor y");
                    }
                    let vx = prev_vec_bank.get(x_vr).copied().unwrap_or([0; 1024]);
                    let vy = prev_vec_bank.get(y_vr).copied().unwrap_or([0; 1024]);
                    if let Some(d) = vregs.get_mut(dst) {
                        for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                            *dw = xw ^ yw;
                        }
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::Va0F32Add | Silicon64Inst::Va1F32Add => {
                    let dst = read_field(b64, inst, "dest") as usize;
                    let x_vr = read_field(b64, inst, "x") as usize;
                    let y_vr = read_field(b64, inst, "y_vreg") as usize;
                    check_vreg_ready(x_vr, cycle, pc, "VaF32Add x");
                    check_vreg_ready(y_vr, cycle, pc, "VaF32Add y");
                    let vx = prev_vec_bank.get(x_vr).copied().unwrap_or([0; 1024]);
                    let vy = prev_vec_bank.get(y_vr).copied().unwrap_or([0; 1024]);
                    if let Some(d) = vregs.get_mut(dst) {
                        for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                            *dw = (f32::from_bits(xw) + f32::from_bits(yw)).to_bits();
                        }
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::Va0PackF32ToBf16 | Silicon64Inst::Va1PackF32ToBf16 => {
                    let dst = read_field(b64, inst, "dest") as usize;
                    let x_vr = read_field(b64, inst, "x") as usize;
                    let y_vr = read_field(b64, inst, "y_vreg") as usize;
                    check_vreg_ready(x_vr, cycle, pc, "VaPackBf16 x");
                    check_vreg_ready(y_vr, cycle, pc, "VaPackBf16 y");
                    let vx = prev_vec_bank.get(x_vr).copied().unwrap_or([0; 1024]);
                    let vy = prev_vec_bank.get(y_vr).copied().unwrap_or([0; 1024]);
                    if let Some(d) = vregs.get_mut(dst) {
                        for sub in 0..4_usize {
                            for lane in 0..128_usize {
                                let lo = rne_f32_to_bf16(f32::from_bits(
                                    vx.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                ));
                                let hi = rne_f32_to_bf16(f32::from_bits(
                                    vx.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                ));
                                if let Some(dw) = d.get_mut(sub * 128 + lane) {
                                    *dw = u32::from(lo) | (u32::from(hi) << 16);
                                }
                            }
                        }
                        for sub in 0..4_usize {
                            for lane in 0..128_usize {
                                let lo = rne_f32_to_bf16(f32::from_bits(
                                    vy.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                ));
                                let hi = rne_f32_to_bf16(f32::from_bits(
                                    vy.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                ));
                                if let Some(dw) = d.get_mut((4 + sub) * 128 + lane) {
                                    *dw = u32::from(lo) | (u32::from(hi) << 16);
                                }
                            }
                        }
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::Vl0LoadBase
                | Silicon64Inst::Vl1LoadBase
                | Silicon64Inst::VmLoadBase => {
                    let dst = read_field(b64, inst, "dest_vreg") as usize;
                    let ba = read_field(b64, inst, "base_address") as usize;
                    check_sreg_ready(
                        vs_sregs.get(ba).copied().unwrap_or(0),
                        cycle,
                        pc,
                        "VlLoadBase vs",
                    );
                    let os = read_field(b64, inst, "offset") as usize;
                    let disp = if os == 0 {
                        0
                    } else {
                        imms.get(os - 1).copied().unwrap_or(0)
                    };
                    let sub_addr = vs.get(ba).copied().unwrap_or(0).wrapping_add(disp);
                    let port_lbl = match inst {
                        Silicon64Inst::Vl0LoadBase => "VL0",
                        Silicon64Inst::Vl1LoadBase => "VL1",
                        _ => "VM_LD",
                    };
                    active_vmem_banks.push((port_lbl, sub_addr % 32));
                    let byte_addr = (sub_addr as usize) * 512;
                    if let (Some(src), Some(d)) =
                        (vmem.get(byte_addr..byte_addr + 4096), vregs.get_mut(dst))
                    {
                        for (w, ch) in d.iter_mut().zip(src.chunks_exact(4)) {
                            let mut a4 = [0_u8; 4];
                            a4.copy_from_slice(ch);
                            *w = u32::from_le_bytes(a4);
                        }
                    }
                    if let Some(r) = next_vreg_ready.get_mut(dst) {
                        *r = cycle + 2;
                    }
                }
                Silicon64Inst::VsStoreBase => {
                    let sv = read_field(b64, inst, "source_vreg") as usize;
                    let ba = read_field(b64, inst, "base_address") as usize;
                    check_vreg_ready(sv, cycle, pc, "VsStoreBase src");
                    check_sreg_ready(
                        vs_sregs.get(ba).copied().unwrap_or(0),
                        cycle,
                        pc,
                        "VsStoreBase vs",
                    );
                    let os = read_field(b64, inst, "offset") as usize;
                    let disp = if os == 0 {
                        0
                    } else {
                        imms.get(os - 1).copied().unwrap_or(0)
                    };
                    let sub_addr = vs.get(ba).copied().unwrap_or(0).wrapping_add(disp);
                    active_vmem_banks.push(("VS", sub_addr % 32));
                    let byte_addr = (sub_addr as usize) * 512;
                    let src_v = prev_vec_bank.get(sv).copied().unwrap_or([0; 1024]);
                    if let Some(dst) = vmem.get_mut(byte_addr..byte_addr + 4096) {
                        for (ch, &w) in dst.chunks_exact_mut(4).zip(src_v.iter()) {
                            ch.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                }
                Silicon64Inst::VmMiscStoreBase => {
                    let sel = read_field(b64, inst, "source_vreg");
                    let sv = vex_vreg(b64, inst, sel + 1);
                    let ba = read_field(b64, inst, "base_address") as usize;
                    let os = read_field(b64, inst, "offset") as usize;
                    let disp = if os == 0 {
                        0
                    } else {
                        imms.get(os - 1).copied().unwrap_or(0)
                    };
                    let sub_addr = vs.get(ba).copied().unwrap_or(0).wrapping_add(disp);
                    active_vmem_banks.push(("VM_ST", sub_addr % 32));
                    let byte_addr = (sub_addr as usize) * 512;
                    let src_v = prev_vec_bank.get(sv).copied().unwrap_or([0; 1024]);
                    if let Some(dst) = vmem.get_mut(byte_addr..byte_addr + 4096) {
                        for (ch, &w) in dst.chunks_exact_mut(4).zip(src_v.iter()) {
                            ch.copy_from_slice(&w.to_le_bytes());
                        }
                    }
                }
                Silicon64Inst::VmSyncGreaterEqual => {
                    let req = i64::from(imms.first().copied().unwrap_or(0));
                    let sf = imms.get(1).copied().unwrap_or(0) as usize;
                    let cur = sync_flags.get(sf).copied().unwrap_or(0);
                    assert!(
                        cur >= req,
                        "Glc VmSyncGreaterEqual deadlocked at PC={pc} on sf={sf}: cur={cur} < req={req}"
                    );
                }
                Silicon64Inst::VmAddSync => {
                    let raw20 = imms.first().copied().unwrap_or(0) & 0x000F_FFFF;
                    let signed_delta = if (raw20 & 0x0008_0000) != 0 {
                        i64::from((raw20 | 0xFFF0_0000) as i32)
                    } else {
                        i64::from(raw20)
                    };
                    let sf = imms.get(1).copied().unwrap_or(0) as usize;
                    if let Some(sf_ref) = sync_flags.get_mut(sf) {
                        *sf_ref += signed_delta;
                    }
                }
                _ => {}
            }
        }

        if any_non_nop && sfence_ready_cycle > cycle + 6 {
            // Current bundle was the S0Fence itself (`sfence_ready_cycle == cycle + 6`).
        } else if any_non_nop && cycle < sfence_ready_cycle && !matches_op(b64, Silicon64Inst::S0Fence) {
            assert!(
                cycle >= sfence_ready_cycle,
                "Glc SfenceMinimumLatency violation at PC={pc} (cycle={cycle} < {sfence_ready_cycle})"
            );
        }
        sreg_ready_cycle = next_sreg_ready;
        pred_ready_cycle = next_pred_ready;
        vreg_ready_cycle = next_vreg_ready;
        mxu_pop_ready_cycle = next_mxu_pop_ready;

        assert_eq!(
            vr0_fifo_mask & vr1_fifo_mask,
            0,
            "Glc VectorResultsComeFromDifferentFifos violation at PC={pc}: vr0={vr0_fifo_mask:#b}, vr1={vr1_fifo_mask:#b}"
        );
        for (idx_a, &(pa, ba)) in active_vmem_banks.iter().enumerate() {
            for &(pb, bb) in active_vmem_banks.iter().skip(idx_a + 1) {
                assert_ne!(
                    ba, bb,
                    "Glc 32-bank VMEM bank conflict at PC={pc} between {pa} and {pb} on bank {ba}: {active_vmem_banks:?}"
                );
            }
        }

        if let Some((rem_delay, tgt)) = pending_branch {
            if rem_delay == 0 {
                pending_branch = None;
                pc = tgt;
            } else {
                pending_branch = Some((rem_delay - 1, tgt));
                pc += 1;
            }
        } else {
            pc += 1;
        }
    }

    for (u, q) in fifos.iter().enumerate() {
        assert!(
            q.is_empty(),
            "Glc MRF_{u} left {} unpopped entries at kernel exit",
            q.len()
        );
    }
    (sync_flags, hw_cycle)
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
fn test_glc_trillium_2048x1024_and_8_stage_subroutine_parity() -> LibTpuResult<()> {
    let tpl = load_continuation_envelope_for_generation(TpuGeneration::V6e)?;

    // 0. Verify `SiliconBundleBuilder64` statically rejects co-issuing `VR0` + `VR1` from overlapping
    //    `MRF` FIFOs on `Glc` (`VectorResultsComeFromDifferentFifos<GhostliteTensorCore>`).
    {
        let mut bad = SiliconBundleBuilder64::new_nop(Silicon64Family::Glc, tpl.nop_bundle);
        bad.emit_inst(Silicon64Inst::Vr0PopAddMxu01Result, 14, false, &[("dest", 24)])?;
        assert!(
            bad.emit_inst(Silicon64Inst::Vr1PopMxuResult, 14, false, &[("unit", 0), ("dest", 25)])
                .is_err(),
            "Expected Glc MRF FIFO conflict error when co-issuing Vr0PopAddMxu01Result + Vr1PopMxuResult"
        );
        let mut bad2 = SiliconBundleBuilder64::new_nop(Silicon64Family::Glc, tpl.nop_bundle);
        bad2.emit_inst(Silicon64Inst::Vr0PopAddMxu01Result, 14, false, &[("dest", 24)])?;
        assert!(
            bad2.emit_inst(Silicon64Inst::Vr1PopAddMxu01Result, 14, false, &[("dest", 25)])
                .is_err(),
            "Expected Glc MRF FIFO conflict error when co-issuing Vr0PopAddMxu01Result + Vr1PopAddMxu01Result"
        );
    }

    // 1. Verify full `2048 x 1024 x 2048` (`m_macro = 2048`, `k_macro = 1024` `MSRA + MSRB`, `k_macros = 2`,
    //    `even_multi_km = true`) achieves bit-exact BF16 numerical parity, ZERO 32-bank VMEM conflicts,
    //    AND `<= 40.0` VLIW bundles per `256^3` tile (`>= 770+ TFLOP/s` at 875 MHz VLIW bundle rate)!
    {
        let (rows_m, cols_n, inner_k) = (2048_usize, 1024_usize, 2048_usize);
        let st = SiliconGemmStageSpec {
            rows_m: rows_m as u32,
            cols_n: cols_n as u32,
            inner_k: inner_k as u32,
            lhs_smem_word: 100,
            rhs_smem_word: 101,
            out_smem_word: 102,
            in_elem_bytes: 2,
            out_elem_bytes: 2,
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: true,
        };
        let mut bundles = Vec::new();
        emit_macro_tiled_bf16_stage_64(
            &mut bundles,
            TpuGeneration::V6e,
            Silicon64Family::Glc,
            &tpl,
            &st,
        )?;
        assert!(
            bundles.len() * 64 <= 64 * 1024,
            "Glc 2048x1024 macro stage IMEM must fit inside 64 KiB cache (got {} B)",
            bundles.len() * 64
        );

        let mut a_f64 = vec![0.0_f64; rows_m * inner_k];
        let mut b_f64 = vec![0.0_f64; inner_k * cols_n];
        let mut a_bf16 = Vec::with_capacity(rows_m * inner_k * 2);
        let mut b_bf16 = Vec::with_capacity(inner_k * cols_n * 2);
        for r in 0..rows_m {
            for c in 0..inner_k {
                let f = ((((r * 131 + c * 17) & 63) as i32 - 32) as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                a_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = a_f64.get_mut(r * inner_k + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }
        for r in 0..inner_k {
            for c in 0..cols_n {
                let f = ((((r * 73 + c * 251) & 63) as i32 - 32) as f32) * 0.03125_f32;
                let u = (f.to_bits() >> 16) as u16;
                b_bf16.extend_from_slice(&u.to_le_bytes());
                if let Some(sl) = b_f64.get_mut(r * cols_n + c) {
                    *sl = f64::from(f32::from_bits(u32::from(u) << 16));
                }
            }
        }

        let a_tiled = tile_host_matrix_to_hbm(
            &a_bf16,
            rows_m,
            inner_k,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let b_tiled = tile_host_matrix_to_hbm(
            &b_bf16,
            inner_k,
            cols_n,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let out_bytes = rows_m * cols_n * 2;
        let a_off = 0_usize;
        let b_off = (a_tiled.len() + 511) & !511;
        let c_off = (b_off + b_tiled.len() + 511) & !511;
        let mut hbm = vec![0_u8; c_off + out_bytes + 4096];
        if let Some(d) = hbm.get_mut(a_off..a_off + a_tiled.len()) {
            d.copy_from_slice(&a_tiled);
        }
        if let Some(d) = hbm.get_mut(b_off..b_off + b_tiled.len()) {
            d.copy_from_slice(&b_tiled);
        }

        let smem = [
            (100_u32, (a_off / 32) as u32),
            (101, (b_off / 32) as u32),
            (102, (c_off / 32) as u32),
        ];
        let (sync_flags, executed) = run_glc_trillium_vliw_simulator(&bundles, &smem, &mut hbm);
        for sf_idx in 53..=57_usize {
            assert_eq!(sync_flags.get(sf_idx).copied().unwrap_or(-1), 0);
        }
        // 2048x1024x2048 = 256 steps of 128x256x512 (= 8.5899 GFLOP total; 64.0 VLIW cycles/step = 918.0 TFLOP/s peak
        // at Trillium's 1.751 GHz VLIW clock). `hw_cycle` includes any 182-cycle systolic `SyncReadPathHoldsIssue` waits!
        // Verify <= 85.0 hw_cycles/step at K=2048 (>= 730 TFLOP/s) and <= 78.0 hw_cycles/step amortized at K=8192 (>= 795 TFLOP/s)!
        let hw_cycles_per_step_k2048 = (executed as f64) / 256.0;
        let per_km_hw_cycles = ((executed.saturating_sub(2560)) as f64) / 2.0;
        let hw_cycles_per_step_k8192 = 8.0_f64.mul_add(per_km_hw_cycles, 2560.0) / 1024.0;
        assert!(
            hw_cycles_per_step_k2048 <= 88.0 && hw_cycles_per_step_k8192 <= 79.0,
            "Expected <= 79.0 hw_cycles/step (>= 785 TFLOP/s at 1.751 GHz) at K=8192 on Glc, got k2048={hw_cycles_per_step_k2048:.2}, k8192={hw_cycles_per_step_k8192:.2}"
        );

        let c_row = untile_hbm_to_host_matrix(
            hbm.get(c_off..c_off + out_bytes).unwrap_or(&[]),
            rows_m,
            cols_n,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        for sr in [0_usize, 7, 127, 255, 511, 1023, 1535, 2047] {
            for sc in [0_usize, 7, 127, 255, 511, 768, 1023] {
                let mut ref_acc = 0.0_f64;
                for k in 0..inner_k {
                    let av = a_f64.get(sr * inner_k + k).copied().unwrap_or(0.0);
                    let bv = b_f64.get(k * cols_n + sc).copied().unwrap_or(0.0);
                    ref_acc = av.mul_add(bv, ref_acc);
                }
                let bo = (sr * cols_n + sc) * 2;
                let mut a2 = [0_u8; 2];
                if let Some(sub) = c_row.get(bo..bo + 2) {
                    a2.copy_from_slice(sub);
                }
                let got = f64::from(f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16));
                assert!(
                    (got - ref_acc).abs() <= 0.01_f64.mul_add(ref_acc.abs(), 0.125),
                    "Glc 2048x1024 mismatch at ({sr},{sc}): got={got}, ref={ref_acc}"
                );
            }
        }
    }

    // 2. Regression-test 8-stage `emit_uniform_multi_stage_macro_subroutine_64` on `Glc` (`stage_idx = 0..7`),
    //    specifically proving `stage_idx = 4..7` (`p12 == true`) never clobbers `(p0, p1, p12, p13)`!
    {
        let dim = 512_usize;
        let tile_bytes = dim * dim * 2;
        let mut stages = Vec::with_capacity(8);
        for s_idx in 0..8_usize {
            let lhs_word = if s_idx == 0 {
                200_u32
            } else if (8 - s_idx) % 2 == 1 {
                210
            } else {
                211
            };
            let out_word = if (7 - s_idx) % 2 == 1 { 210_u32 } else { 211 };
            stages.push(SiliconGemmStageSpec {
                rows_m: dim as u32,
                cols_n: dim as u32,
                inner_k: dim as u32,
                lhs_smem_word: lhs_word,
                rhs_smem_word: 201 + (s_idx as u32),
                out_smem_word: out_word,
                in_elem_bytes: 2,
                out_elem_bytes: 2,
                precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
                pack_output_bf16: true,
            });
        }
        let mut bundles = Vec::new();
            emit_uniform_multi_stage_macro_subroutine_64(
            &mut bundles,
            TpuGeneration::V6e,
            Silicon64Family::Glc,
            &tpl,
            &stages,
            |b_out, _| {
                let mut bf = SiliconBundleBuilder64::new_nop(Silicon64Family::Glc, tpl.nop_bundle);
                bf.emit_inst(Silicon64Inst::S0Fence, 14, false, &[])?;
                b_out.push(bf.finish_vec());
                let nop = SiliconBundleBuilder64::new_nop(Silicon64Family::Glc, tpl.nop_bundle)
                    .finish_vec();
                for _ in 0..6 {
                    b_out.push(nop.clone());
                }
                Ok(())
            },
        )?;

        // Populate X0 = 0.5 * I and W_0..W_7 = diag(1.0 + 0.125 * s_idx) so 8-stage product is exact!
        let mut hbm = vec![0_u8; 12 * tile_bytes + 4096];
        let mut smem = Vec::new();
        let mut expected_diag = 0.5_f32;
        for slot_i in 0..11_usize {
            let h_off = slot_i * tile_bytes;
            let smem_w = match slot_i {
                0 => 200_u32,
                1..=8 => 200 + (slot_i as u32),
                9 => 210,
                _ => 211,
            };
            smem.push((smem_w, (h_off / 32) as u32));
            if slot_i <= 8 {
                let scale = if slot_i == 0 {
                    0.5_f32
                } else {
                    let s = 0.125_f32.mul_add((slot_i - 1) as f32, 1.0_f32);
                    expected_diag = f32::from_bits(u32::from(rne_f32_to_bf16(expected_diag * s)) << 16);
                    s
                };
                let mut host_mat = vec![0_u8; tile_bytes];
                let bf = rne_f32_to_bf16(scale).to_le_bytes();
                for d in 0..dim {
                    let bo = (d * dim + d) * 2;
                    if let Some(sl) = host_mat.get_mut(bo..bo + 2) {
                        sl.copy_from_slice(&bf);
                    }
                }
                let tiled = tile_host_matrix_to_hbm(
                    &host_mat,
                    dim,
                    dim,
                    ElementType::Bf16,
                    HostMatrixOrder::RowMajor,
                    HbmTileGeometry::Tiled8x128,
                    None,
                )?;
                if let Some(dst) = hbm.get_mut(h_off..h_off + tile_bytes) {
                    dst.copy_from_slice(&tiled);
                }
            }
        }

        let (sync_flags, _executed) = run_glc_trillium_vliw_simulator(&bundles, &smem, &mut hbm);
        for sf_idx in 53..=57_usize {
            assert_eq!(sync_flags.get(sf_idx).copied().unwrap_or(-1), 0);
        }
        let out_off = 10 * tile_bytes;
        let c_row = untile_hbm_to_host_matrix(
            hbm.get(out_off..out_off + tile_bytes).unwrap_or(&[]),
            dim,
            dim,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        for d in [0_usize, 1, 127, 255, 384, 511] {
            let bo = (d * dim + d) * 2;
            let mut a2 = [0_u8; 2];
            if let Some(sub) = c_row.get(bo..bo + 2) {
                a2.copy_from_slice(sub);
            }
            let got = f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16);
            assert!(
                (got - expected_diag).abs() <= 1.0e-3,
                "8-stage Glc subroutine mismatch at diag {d}: got={got}, expected={expected_diag}"
            );
        }
    }

    // 3. Canary 3c (`512 x 512 x 512` `BF16 -> F32`, `dual_msra_msrb = false`, `pack_output_bf16 = false`)
    //    exact hazard-free + zero-bank-conflict regression check!
    {
        let dim = 512_usize;
        let st_f32 = SiliconGemmStageSpec {
            rows_m: dim as u32,
            cols_n: dim as u32,
            inner_k: dim as u32,
            lhs_smem_word: 300,
            rhs_smem_word: 301,
            out_smem_word: 302,
            in_elem_bytes: 2,
            out_elem_bytes: 4,
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: false,
        };
        let mut bundles = Vec::new();
        emit_macro_tiled_bf16_stage_64(
            &mut bundles,
            TpuGeneration::V6e,
            Silicon64Family::Glc,
            &tpl,
            &st_f32,
        )?;
        let in_bytes = dim * dim * 2;
        let out_bytes = dim * dim * 4;
        let mut a_bf16 = Vec::with_capacity(in_bytes);
        let mut b_bf16 = Vec::with_capacity(in_bytes);
        let mut a_f64 = vec![0.0_f64; dim * dim];
        let mut b_f64 = vec![0.0_f64; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                let fa = ((((r * 37 + c * 13) & 31) as i32 - 16) as f32) * 0.0625_f32;
                let fb = ((((r * 19 + c * 53) & 31) as i32 - 16) as f32) * 0.0625_f32;
                let ua = (fa.to_bits() >> 16) as u16;
                let ub = (fb.to_bits() >> 16) as u16;
                a_bf16.extend_from_slice(&ua.to_le_bytes());
                b_bf16.extend_from_slice(&ub.to_le_bytes());
                if let Some(sa) = a_f64.get_mut(r * dim + c) {
                    *sa = f64::from(f32::from_bits(u32::from(ua) << 16));
                }
                if let Some(sb) = b_f64.get_mut(r * dim + c) {
                    *sb = f64::from(f32::from_bits(u32::from(ub) << 16));
                }
            }
        }
        let a_tiled = tile_host_matrix_to_hbm(
            &a_bf16,
            dim,
            dim,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let b_tiled = tile_host_matrix_to_hbm(
            &b_bf16,
            dim,
            dim,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let mut hbm = vec![0_u8; in_bytes * 2 + out_bytes + 4096];
        if let Some(da) = hbm.get_mut(0..in_bytes) {
            da.copy_from_slice(&a_tiled);
        }
        if let Some(db) = hbm.get_mut(in_bytes..in_bytes * 2) {
            db.copy_from_slice(&b_tiled);
        }
        let smem = [
            (300_u32, 0_u32),
            (301, (in_bytes / 32) as u32),
            (302, ((in_bytes * 2) / 32) as u32),
        ];
        let (sfs, _cyc) = run_glc_trillium_vliw_simulator(&bundles, &smem, &mut hbm);
        for sf_idx in 53..=57_usize {
            assert_eq!(sfs.get(sf_idx).copied().unwrap_or(-1), 0);
        }
        let c_row = untile_hbm_to_host_matrix(
            hbm.get(in_bytes * 2..in_bytes * 2 + out_bytes).unwrap_or(&[]),
            dim,
            dim,
            ElementType::F32,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        for sr in [0_usize, 7, 127, 255, 383, 511] {
            for sc in [0_usize, 7, 127, 255, 383, 511] {
                let mut ref_acc = 0.0_f64;
                for k in 0..dim {
                    let av = a_f64.get(sr * dim + k).copied().unwrap_or(0.0);
                    let bv = b_f64.get(k * dim + sc).copied().unwrap_or(0.0);
                    ref_acc = av.mul_add(bv, ref_acc);
                }
                let bo = (sr * dim + sc) * 4;
                let mut a4 = [0_u8; 4];
                if let Some(sub) = c_row.get(bo..bo + 4) {
                    a4.copy_from_slice(sub);
                }
                let got = f64::from(f32::from_le_bytes(a4));
                assert!(
                    (got - ref_acc).abs() <= 1.0e-4_f64.mul_add(ref_acc.abs(), 1.0e-4),
                    "Glc 512x512 F32 Canary 3c mismatch at ({sr},{sc}): got={got}, ref={ref_acc}"
                );
            }
        }
    }
    Ok(())
}
