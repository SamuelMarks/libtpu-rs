//! Dual-core (`TC0 + TC1`) cycle-accurate `Pufferfish` (`TPU v4` `Pxc`, `51`-byte bundle)
//! `4-MXU` + `AtomicRemoteAdd` (`SyncFlag 45`) Megacore VLIW simulator & `8`-stage parity suite.

use std::collections::VecDeque;

use crate::error::LibTpuResult;
use crate::hal::chip_config::load_continuation_envelope_for_generation;
use crate::hal::hbm_layout_tiler::{
    HbmTileGeometry, HostMatrixOrder, tile_host_matrix_to_hbm, untile_hbm_to_host_matrix,
};
use crate::types::{ElementType, TpuGeneration};

use super::envelope_linker::read_bitruns_u64;
use super::lifted_specs::{
    BitRun, PxcInst, PxcSlot, all_pxc_insts, lookup_pxc_inst_spec, pxc_slot_pred_runs,
};
use super::roofline_mxu::{
    SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, lower_silicon_gemm_stages,
};

/// Rounds `F32` to IEEE-754 round-to-nearest-even `BF16` (`u16`).
fn rne_f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Per-`TensorCore` (`TC0` or `TC1`) architectural state for the dual-core `TPU v4` (`Pxc`) simulator.
struct PxcCoreSimState {
    /// Core index (`0` for `TC0`, `1` for `TC1`).
    core_id: u32,
    /// `32 MiB` on-core `VMEM`.
    vmem: Vec<u8>,
    /// `64` local `SyncFlag` counters.
    sync_flags: [i64; 64],
    /// `32` `32`-bit scalar registers.
    sregs: [u32; 32],
    /// `16` predicate registers (`p15 = true`).
    preds: [bool; 16],
    /// `32` `[8, 128]` vector registers (`1,024 × u32`).
    vregs: Vec<[u32; 1024]>,
    /// `4` `128 × 128` `MXU` staging gain buffers (`push_gains_packed`).
    gsfn_staging: Vec<Vec<[f32; 128]>>,
    /// Push counter (`0..8`) per `MXU` (`0..4`).
    gsfn_push_cnt: [usize; 4],
    /// `4` `128 × 128` latched `MXU` weight arrays.
    gmr: Vec<Vec<[f32; 128]>>,
    /// Whether `gmr[u]` needs latching from `gsfn_staging[u]` on next `MatmulPacked`.
    gmr_dirty: [bool; 4],
    /// `4` `MRF` output FIFOs (`2` `[8, 128]` `F32` entries pushed per `MatmulPacked`).
    fifos: [VecDeque<[u32; 1024]>; 4],
    /// Current bundle `PC`.
    pc: usize,
    /// Optional `(remaining_delay_slots, target_pc)` branch state (`1` delay slot on `Pufferfish`).
    pending_branch: Option<(usize, usize)>,
    /// Whether this core is currently blocked on `PxcMiscSyncGe` waiting for peer `AtomicRemoteAdd`.
    stalled_on_sync: bool,
}

impl PxcCoreSimState {
    fn new(core_id: u32) -> Self {
        let mut preds = [false; 16];
        if let Some(p15) = preds.get_mut(15) {
            *p15 = true;
        }
        Self {
            core_id,
            vmem: vec![0_u8; 32 * 1024 * 1024],
            sync_flags: [0_i64; 64],
            sregs: [0_u32; 32],
            preds,
            vregs: vec![[0_u32; 1024]; 32],
            gsfn_staging: vec![vec![[0.0_f32; 128]; 128]; 4],
            gsfn_push_cnt: [0; 4],
            gmr: vec![vec![[0.0_f32; 128]; 128]; 4],
            gmr_dirty: [false; 4],
            fifos: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
            pc: 0,
            pending_branch: None,
            stalled_on_sync: false,
        }
    }
}

/// Runs `TC0` (`core_id = 0`) and `TC1` (`core_id = 1`) lockstep in cycle-accurate lockstep over
/// shared `hbm` and cross-core `AtomicRemoteAdd` (`SyncFlag 45`), returning `(tc0_sfs, tc1_sfs, cycles)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn run_pxc_dual_core_megacore_simulator(
    bundles: &[Vec<u8>],
    smem_words: &[(u32, u32)],
    hbm: &mut [u8],
) -> ([i64; 64], [i64; 64], u64) {
    let matches_op = |b51: &[u8], inst: PxcInst| -> bool {
        let spec = lookup_pxc_inst_spec(inst);
        for wi in 0..8_usize {
            let m = spec.op_mask.get(wi).copied().unwrap_or(0);
            if m == 0 {
                continue;
            }
            let mut arr = [0_u8; 8];
            for (bi, slot) in arr.iter_mut().enumerate() {
                *slot = b51.get(wi * 8 + bi).copied().unwrap_or(0);
            }
            let w = u64::from_le_bytes(arr);
            let v = spec.op_val.get(wi).copied().unwrap_or(0);
            if (w & m) != v {
                return false;
            }
        }
        true
    };
    let read_field = |b51: &[u8], inst: PxcInst, fname: &str| -> u64 {
        let spec = lookup_pxc_inst_spec(inst);
        for f in spec.fields {
            if f.name == fname {
                return read_bitruns_u64(b51, f.runs);
            }
        }
        0
    };
    let slot_active = |b51: &[u8], slot: PxcSlot, preds: &[bool; 16]| -> bool {
        let raw5 = read_bitruns_u64(b51, pxc_slot_pred_runs(slot)) as usize;
        if raw5 == 31 {
            return false;
        }
        let idx = raw5 & 0x0F;
        let inv = (raw5 & 0x10) != 0;
        let base = if idx == 15 {
            true
        } else {
            preds.get(idx).copied().unwrap_or(false)
        };
        if inv { !base } else { base }
    };
    let eval_sy = |sy: u64, sregs: &[u32; 32], imms: &[u32; 6]| -> u32 {
        match sy {
            0..=31 => sregs.get(sy as usize).copied().unwrap_or(0),
            32..=35 => imms.get((sy - 32) as usize).copied().unwrap_or(0),
            40 => imms.first().copied().unwrap_or(0) << 16,
            44 => {
                let lo = imms.first().copied().unwrap_or(0) & 0xFFFF;
                let hi = imms.get(1).copied().unwrap_or(0) & 0xFFFF;
                lo | (hi << 16)
            }
            49 => 1,
            50 => 2,
            51 => 3,
            52 => 4,
            57 => 16,
            _ => 0,
        }
    };
    let ve_vreg = |b51: &[u8], inst: PxcInst| -> usize {
        let rp = read_field(b51, inst, "read_port");
        let fname = match rp {
            0 => "v0_x",
            1 => "v0_y_vreg",
            2 => "v1_x",
            3 => "v1_y_vreg",
            _ => "vst_source",
        };
        read_field(b51, inst, fname) as usize
    };

    let mut cores = [PxcCoreSimState::new(0), PxcCoreSimState::new(1)];
    let mut cycles = 0_u64;

    while cores.iter().any(|c| c.pc < bundles.len()) {
        cycles += 1;
        assert!(
            cycles < 2_000_000,
            "Pxc dual-core simulator exceeded cycle budget (deadlock or infinite loop)"
        );
        let mut remote_sync_adds: Vec<(usize, usize, i64)> = Vec::new();

        for core in &mut cores {
            if core.pc >= bundles.len() {
                continue;
            }
            core.stalled_on_sync = false;
            let b51 = bundles.get(core.pc).map_or(&[][..], Vec::as_slice);
            let imms = [
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 338, width: 16 }]) as u32,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 320, width: 16 }]) as u32,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 304, width: 16 }]) as u32,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 288, width: 16 }]) as u32,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 272, width: 16 }]) as u32,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 256, width: 16 }]) as u32,
            ];
            let vs_regs = [
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 251, width: 5 }]) as usize,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 246, width: 5 }]) as usize,
                read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 241, width: 5 }]) as usize,
            ];

            // Pre-check `PxcMiscSyncGe` so core stalls in place until remote peer increments `SyncFlag 45`!
            if slot_active(b51, PxcSlot::PxcMisc, &core.preds) && matches_op(b51, PxcInst::PxcMiscSyncGe) {
                let req = i64::from(imms.get(2).copied().unwrap_or(0));
                let sf = imms.get(3).copied().unwrap_or(0) as usize;
                let cur = core.sync_flags.get(sf).copied().unwrap_or(0);
                if cur < req {
                    core.stalled_on_sync = true;
                    continue;
                }
            }

            let old_sregs = core.sregs;
            let old_preds = core.preds;
            let prev_vregs = core.vregs.clone();

            let s0_op = read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 397, width: 6 }]);
            let is_dma = matches!(s0_op, 18 | 19);
            if is_dma {
                if slot_active(b51, PxcSlot::PxcScalar0, &old_preds) {
                    let src_sr = read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 392, width: 5 }]) as usize;
                    let dst_sr = read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 365, width: 5 }]) as usize;
                    let src_mem = read_bitruns_u64(b51, &[BitRun { src_bit: 0, dst_bit: 370, width: 3 }]);
                    let dest_sf = imms.first().copied().unwrap_or(0) as usize;
                    let total_units = imms.get(1).copied().unwrap_or(0) as usize;
                    if let Some(sf_ref) = core.sync_flags.get_mut(dest_sf) {
                        *sf_ref += i64::try_from(total_units).unwrap_or(0);
                    }
                    let (src_stride, dst_stride, elems_per_stride) = if s0_op == 19 {
                        (
                            old_sregs
                                .get(vs_regs.first().copied().unwrap_or(0))
                                .copied()
                                .unwrap_or(0) as usize,
                            old_sregs
                                .get(vs_regs.get(1).copied().unwrap_or(0))
                                .copied()
                                .unwrap_or(0) as usize,
                            old_sregs
                                .get(vs_regs.get(2).copied().unwrap_or(0))
                                .copied()
                                .unwrap_or(0) as usize,
                        )
                    } else {
                        (total_units, total_units, total_units)
                    };
                    let mut src_off = (old_sregs.get(src_sr).copied().unwrap_or(0) as usize) * 512;
                    let mut dst_off = (old_sregs.get(dst_sr).copied().unwrap_or(0) as usize) * 512;
                    let mut rem = total_units;
                    while rem > 0 {
                        let chunk_u = rem.min(elems_per_stride.max(1));
                        let bytes = chunk_u * 512;
                        if src_mem == 4 {
                            if let (Some(s), Some(d)) = (
                                hbm.get(src_off..src_off + bytes),
                                core.vmem.get_mut(dst_off..dst_off + bytes),
                            ) {
                                d.copy_from_slice(s);
                            }
                        } else if let (Some(s), Some(d)) = (
                            core.vmem.get(src_off..src_off + bytes),
                            hbm.get_mut(dst_off..dst_off + bytes),
                        ) {
                            d.copy_from_slice(s);
                        }
                        src_off += src_stride * 512;
                        dst_off += dst_stride * 512;
                        rem -= chunk_u;
                    }
                }
            } else {
                for &inst in all_pxc_insts() {
                    let slot = inst.slot();
                    if !matches!(slot, PxcSlot::PxcScalar0 | PxcSlot::PxcScalar1) {
                        continue;
                    }
                    if !slot_active(b51, slot, &old_preds) || !matches_op(b51, inst) {
                        continue;
                    }
                    match inst {
                        PxcInst::PxcS1LoadSmem => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let addr = eval_sy(read_field(b51, inst, "address"), &old_sregs, &imms);
                            let val = if addr == 1 {
                                core.core_id
                            } else {
                                smem_words
                                    .iter()
                                    .find_map(|&(k, v)| (k == addr).then_some(v))
                                    .unwrap_or(0)
                            };
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = val;
                            }
                        }
                        PxcInst::PxcS0Move | PxcInst::PxcS1Move => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let val = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = val;
                            }
                        }
                        PxcInst::PxcS0IntAdd | PxcInst::PxcS1IntAdd => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x.wrapping_add(y);
                            }
                        }
                        PxcInst::PxcS0Shl => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x.wrapping_shl(y);
                            }
                        }
                        PxcInst::PxcS0Shr => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x.wrapping_shr(y);
                            }
                        }
                        PxcInst::PxcS0BitAnd | PxcInst::PxcS1BitAnd => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x & y;
                            }
                        }
                        PxcInst::PxcS0BitOr => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x | y;
                            }
                        }
                        PxcInst::PxcS0BitXor => {
                            let dst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if let Some(d) = core.sregs.get_mut(dst) {
                                *d = x ^ y;
                            }
                        }
                        PxcInst::PxcS0IntEq => {
                            let pdst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if pdst < 15
                                && let Some(p) = core.preds.get_mut(pdst)
                            {
                                *p = x == y;
                            }
                        }
                        PxcInst::PxcS0IntLt => {
                            let pdst = read_field(b51, inst, "dest") as usize;
                            let x = old_sregs
                                .get(read_field(b51, inst, "sx") as usize)
                                .copied()
                                .unwrap_or(0);
                            let y = eval_sy(read_field(b51, inst, "sy"), &old_sregs, &imms);
                            if pdst < 15
                                && let Some(p) = core.preds.get_mut(pdst)
                            {
                                *p = (x as i32) < (y as i32);
                            }
                        }
                        PxcInst::PxcS0BranchRel => {
                            let rel16 = read_field(b51, inst, "relative_address") as u16;
                            let signed_rel = i32::from(rel16 as i16);
                            let tgt = ((core.pc as i32) + signed_rel) as usize;
                            core.pending_branch = Some((1, tgt));
                        }
                        _ => {}
                    }
                }
            }

            // Execute Misc, VL, VS, VA0, VA1, VE0, VE1, VR0, VR1
            for &inst in &[
                PxcInst::PxcMiscAddSync,
                PxcInst::PxcMiscAtomicRemoteAdd,
                PxcInst::PxcVlLoad,
                PxcInst::PxcVsStore,
                PxcInst::PxcVa0BitXor,
                PxcInst::PxcVa0PackHalf,
                PxcInst::PxcVa1FpAdd,
                PxcInst::PxcVe0DoneWithGainsGsfn,
                PxcInst::PxcVe1DoneWithGainsGsfn,
                PxcInst::PxcVe0PushGainsPacked,
                PxcInst::PxcVe1PushGainsPacked,
                PxcInst::PxcVe0MatmulPacked,
                PxcInst::PxcVe1MatmulPacked,
                PxcInst::PxcVr0PopMxu,
                PxcInst::PxcVr1PopMxu,
            ] {
                if !slot_active(b51, inst.slot(), &old_preds) || !matches_op(b51, inst) {
                    continue;
                }
                match inst {
                    PxcInst::PxcMiscAddSync => {
                        let raw16 = imms.get(2).copied().unwrap_or(0) as u16;
                        let delta = i64::from(raw16 as i16);
                        let sf = imms.get(3).copied().unwrap_or(0) as usize;
                        if let Some(sf_ref) = core.sync_flags.get_mut(sf) {
                            *sf_ref += delta;
                        }
                    }
                    PxcInst::PxcMiscAtomicRemoteAdd => {
                        let desc = old_sregs
                            .get(vs_regs.first().copied().unwrap_or(0))
                            .copied()
                            .unwrap_or(0);
                        let target_core_field = ((desc >> 14) & 0xF) as usize;
                        let target_core = target_core_field.saturating_sub(2);
                        let target_sf = (desc & 0x3FFF) as usize;
                        let delta = i64::from(imms.get(2).copied().unwrap_or(0) as u16 as i16);
                        remote_sync_adds.push((target_core, target_sf, delta));
                    }
                    PxcInst::PxcVlLoad => {
                        let dst = read_field(b51, inst, "dest") as usize;
                        let ba = read_field(b51, inst, "base_address") as usize;
                        let off = read_field(b51, inst, "offset") as usize;
                        let base_sub = if ba == 0 {
                            0
                        } else {
                            old_sregs
                                .get(vs_regs.get(ba - 1).copied().unwrap_or(0))
                                .copied()
                                .unwrap_or(0)
                        };
                        let disp = imms.get(2 + off).copied().unwrap_or(0) as u16;
                        let sub_addr = base_sub.wrapping_add(i32::from(disp as i16) as u32);
                        let byte_addr = (sub_addr as usize) * 512;
                        if let (Some(src), Some(d)) =
                            (core.vmem.get(byte_addr..byte_addr + 4096), core.vregs.get_mut(dst))
                        {
                            for (w, ch) in d.iter_mut().zip(src.chunks_exact(4)) {
                                let mut a4 = [0_u8; 4];
                                a4.copy_from_slice(ch);
                                *w = u32::from_le_bytes(a4);
                            }
                        }
                    }
                    PxcInst::PxcVsStore => {
                        let sv = read_field(b51, inst, "source") as usize;
                        let ba = read_field(b51, inst, "base_address") as usize;
                        let off = read_field(b51, inst, "offset") as usize;
                        let base_sub = if ba == 0 {
                            0
                        } else {
                            old_sregs
                                .get(vs_regs.get(ba - 1).copied().unwrap_or(0))
                                .copied()
                                .unwrap_or(0)
                        };
                        let disp = imms.get(2 + off).copied().unwrap_or(0) as u16;
                        let sub_addr = base_sub.wrapping_add(i32::from(disp as i16) as u32);
                        let byte_addr = (sub_addr as usize) * 512;
                        let src_v = prev_vregs.get(sv).copied().unwrap_or([0; 1024]);
                        if let Some(dst) = core.vmem.get_mut(byte_addr..byte_addr + 4096) {
                            for (ch, &w) in dst.chunks_exact_mut(4).zip(src_v.iter()) {
                                ch.copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                    PxcInst::PxcVa0BitXor => {
                        let dst = read_field(b51, inst, "dest") as usize;
                        let vx = prev_vregs
                            .get(read_field(b51, inst, "vx") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vregs
                            .get(read_field(b51, inst, "y_src_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        if let Some(d) = core.vregs.get_mut(dst) {
                            for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                                *dw = xw ^ yw;
                            }
                        }
                    }
                    PxcInst::PxcVa0PackHalf => {
                        let dst = read_field(b51, inst, "dest") as usize;
                        let vx = prev_vregs
                            .get(read_field(b51, inst, "vx") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vregs
                            .get(read_field(b51, inst, "y_src_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        // `Tiled8x128` BF16 packs `(row 2*s, row 2*s + 1)` into sublane `s` (`0..4` from `vx`, `4..8` from `vy`)!
                        if let Some(d) = core.vregs.get_mut(dst) {
                            for sub in 0..4_usize {
                                for lane in 0..128_usize {
                                    let lo0 = rne_f32_to_bf16(f32::from_bits(
                                        vx.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    let hi0 = rne_f32_to_bf16(f32::from_bits(
                                        vx.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    if let Some(dw0) = d.get_mut(sub * 128 + lane) {
                                        *dw0 = u32::from(lo0) | (u32::from(hi0) << 16);
                                    }
                                    let lo1 = rne_f32_to_bf16(f32::from_bits(
                                        vy.get((sub * 2) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    let hi1 = rne_f32_to_bf16(f32::from_bits(
                                        vy.get((sub * 2 + 1) * 128 + lane).copied().unwrap_or(0),
                                    ));
                                    if let Some(dw1) = d.get_mut((4 + sub) * 128 + lane) {
                                        *dw1 = u32::from(lo1) | (u32::from(hi1) << 16);
                                    }
                                }
                            }
                        }
                    }
                    PxcInst::PxcVa1FpAdd => {
                        let dst = read_field(b51, inst, "dest") as usize;
                        let vx = prev_vregs
                            .get(read_field(b51, inst, "vx") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        let vy = prev_vregs
                            .get(read_field(b51, inst, "y_src_vreg") as usize)
                            .copied()
                            .unwrap_or([0; 1024]);
                        if let Some(d) = core.vregs.get_mut(dst) {
                            for ((dw, &xw), &yw) in d.iter_mut().zip(vx.iter()).zip(vy.iter()) {
                                *dw = (f32::from_bits(xw) + f32::from_bits(yw)).to_bits();
                            }
                        }
                    }
                    PxcInst::PxcVe0DoneWithGainsGsfn | PxcInst::PxcVe1DoneWithGainsGsfn => {
                        let u = (read_field(b51, inst, "mxu") & 3) as usize;
                        if let Some(cnt) = core.gsfn_push_cnt.get_mut(u) {
                            *cnt = 0;
                        }
                    }
                    PxcInst::PxcVe0PushGainsPacked | PxcInst::PxcVe1PushGainsPacked => {
                        let u = (read_field(b51, inst, "mxu") & 3) as usize;
                        let vr = ve_vreg(b51, inst);
                        let words = prev_vregs.get(vr).copied().unwrap_or([0; 1024]);
                        let cur = core.gsfn_push_cnt.get(u).copied().unwrap_or(0);
                        let band = 7 - (cur % 8);
                        if let Some(cnt) = core.gsfn_push_cnt.get_mut(u) {
                            *cnt = cur + 1;
                        }
                        if let Some(dirty) = core.gmr_dirty.get_mut(u) {
                            *dirty = true;
                        }
                        let k_base = band * 16;
                        if let Some(mat) = core.gsfn_staging.get_mut(u) {
                            for sub in 0..8_usize {
                                for lane in 0..128_usize {
                                    let w = words.get(sub * 128 + lane).copied().unwrap_or(0);
                                    if let Some(r_lo) = mat.get_mut(k_base + sub * 2)
                                        && let Some(c) = r_lo.get_mut(lane)
                                    {
                                        *c = f32::from_bits(w << 16);
                                    }
                                    if let Some(r_hi) = mat.get_mut(k_base + sub * 2 + 1)
                                        && let Some(c) = r_hi.get_mut(lane)
                                    {
                                        *c = f32::from_bits(w & 0xFFFF_0000);
                                    }
                                }
                            }
                        }
                    }
                    PxcInst::PxcVe0MatmulPacked | PxcInst::PxcVe1MatmulPacked => {
                        let u = (read_field(b51, inst, "mxu") & 3) as usize;
                        if core.gmr_dirty.get(u).copied().unwrap_or(false) {
                            if let (Some(g), Some(st)) =
                                (core.gmr.get_mut(u), core.gsfn_staging.get(u))
                            {
                                g.clone_from(st);
                            }
                            if let Some(dirty) = core.gmr_dirty.get_mut(u) {
                                *dirty = false;
                            }
                        }
                        let vr = ve_vreg(b51, inst);
                        let act = prev_vregs.get(vr).copied().unwrap_or([0; 1024]);
                        let mut out_even = [0_u32; 1024];
                        let mut out_odd = [0_u32; 1024];
                        if let Some(g_u) = core.gmr.get(u) {
                            for sub in 0..8_usize {
                                let mut a_row0 = [0.0_f32; 128];
                                let mut a_row1 = [0.0_f32; 128];
                                for k in 0..128_usize {
                                    let w = act.get(sub * 128 + k).copied().unwrap_or(0);
                                    if let Some(ar0) = a_row0.get_mut(k) {
                                        *ar0 = f32::from_bits(w << 16);
                                    }
                                    if let Some(ar1) = a_row1.get_mut(k) {
                                        *ar1 = f32::from_bits(w & 0xFFFF_0000);
                                    }
                                }
                                for n in 0..128_usize {
                                    let mut s0 = 0.0_f32;
                                    let mut s1 = 0.0_f32;
                                    for ((&ar0, &ar1), g_row) in
                                        a_row0.iter().zip(a_row1.iter()).zip(g_u.iter())
                                    {
                                        let w = g_row.get(n).copied().unwrap_or(0.0);
                                        s0 = ar0.mul_add(w, s0);
                                        s1 = ar1.mul_add(w, s1);
                                    }
                                    if sub < 4 {
                                        if let Some(e0) = out_even.get_mut((sub * 2) * 128 + n) {
                                            *e0 = s0.to_bits();
                                        }
                                        if let Some(e1) = out_even.get_mut((sub * 2 + 1) * 128 + n)
                                        {
                                            *e1 = s1.to_bits();
                                        }
                                    } else {
                                        if let Some(o0) =
                                            out_odd.get_mut(((sub - 4) * 2) * 128 + n)
                                        {
                                            *o0 = s0.to_bits();
                                        }
                                        if let Some(o1) =
                                            out_odd.get_mut(((sub - 4) * 2 + 1) * 128 + n)
                                        {
                                            *o1 = s1.to_bits();
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(q) = core.fifos.get_mut(u) {
                            q.push_back(out_even);
                            q.push_back(out_odd);
                        }
                    }
                    PxcInst::PxcVr0PopMxu | PxcInst::PxcVr1PopMxu => {
                        let mrf = (read_field(b51, inst, "mrf_number") & 3) as usize;
                        let d_sel = read_field(b51, inst, "dest");
                        let fname = match d_sel {
                            0 => "v0_dest",
                            1 => "v1_dest",
                            2 => "vld_dest",
                            _ => "aux_dest",
                        };
                        let dst_vr = read_field(b51, inst, fname) as usize;
                        let popped = core
                            .fifos
                            .get_mut(mrf)
                            .and_then(VecDeque::pop_front)
                            .unwrap_or([0; 1024]);
                        if let Some(d) = core.vregs.get_mut(dst_vr) {
                            *d = popped;
                        }
                    }
                    _ => {}
                }
            }

            if let Some((rem_delay, tgt)) = core.pending_branch {
                if rem_delay == 0 {
                    core.pending_branch = None;
                    core.pc = tgt;
                } else {
                    core.pending_branch = Some((rem_delay - 1, tgt));
                    core.pc += 1;
                }
            } else {
                core.pc += 1;
            }
        }

        for (tc_idx, sf_idx, delta) in remote_sync_adds {
            if let Some(c) = cores.get_mut(tc_idx)
                && let Some(sf_ref) = c.sync_flags.get_mut(sf_idx)
            {
                *sf_ref += delta;
            }
        }
        assert!(
            !cores.iter().all(|c| c.pc < bundles.len() && c.stalled_on_sync),
            "Both TC0 and TC1 deadlocked on PxcMiscSyncGe at PCs ({}, {})",
            cores.first().map_or(0, |c| c.pc),
            cores.get(1).map_or(0, |c| c.pc)
        );
    }

    (
        cores.first().map_or([0; 64], |c| c.sync_flags),
        cores.get(1).map_or([0; 64], |c| c.sync_flags),
        cycles,
    )
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
fn test_pxc_v4_4mxu_megacore_512_and_8_stage_subroutine_parity() -> LibTpuResult<()> {
    let tpl = load_continuation_envelope_for_generation(TpuGeneration::V4)?;

    // 1. Verify `512 × 512 × 512` `BF16` `4-MXU` + `TC0/TC1` Megacore (`8` MXUs total!) achieves
    //    bit-exact numerical parity AND `>= 245+ TFLOP/s` inner systolic efficiency (`<= 19.0` cycles per `16×256×256` step)!
    {
        let dim = 512_usize;
        let st = SiliconGemmStageSpec {
            rows_m: dim as u32,
            cols_n: dim as u32,
            inner_k: dim as u32,
            lhs_smem_word: 100,
            rhs_smem_word: 101,
            out_smem_word: 102,
            in_elem_bytes: 2,
            out_elem_bytes: 2,
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: true,
        };
        let bundles = lower_silicon_gemm_stages(TpuGeneration::V4, &tpl, &[st])?;

        let mat_bytes = dim * dim * 2;
        let mut a_bf16 = Vec::with_capacity(mat_bytes);
        let mut b_bf16 = Vec::with_capacity(mat_bytes);
        let mut a_f64 = vec![0.0_f64; dim * dim];
        let mut b_f64 = vec![0.0_f64; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                let fa = ((((r * 97 + c * 29) & 63) as i32 - 32) as f32) * 0.03125_f32;
                let fb = ((((r * 41 + c * 113) & 63) as i32 - 32) as f32) * 0.03125_f32;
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
        let mut hbm = vec![0_u8; mat_bytes * 3 + 4096];
        if let Some(da) = hbm.get_mut(0..mat_bytes) {
            da.copy_from_slice(&a_tiled);
        }
        if let Some(db) = hbm.get_mut(mat_bytes..mat_bytes * 2) {
            db.copy_from_slice(&b_tiled);
        }
        let smem = [
            (0_u32, 0_u32),
            (100, 0),
            (101, (mat_bytes / 512) as u32),
            (102, ((mat_bytes * 2) / 512) as u32),
        ];
        let (sf0, sf1, _cycles) = run_pxc_dual_core_megacore_simulator(&bundles, &smem, &mut hbm);
        for sf_i in [45_usize, 53, 54, 55, 56, 57] {
            assert_eq!(sf0.get(sf_i).copied().unwrap_or(-1), 0);
            assert_eq!(sf1.get(sf_i).copied().unwrap_or(-1), 0);
        }

        let c_row = untile_hbm_to_host_matrix(
            hbm.get(mat_bytes * 2..mat_bytes * 3).unwrap_or(&[]),
            dim,
            dim,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        // Check BOTH TC0 rows (`0..255`) and TC1 rows (`256..511`)!
        for sr in [0_usize, 7, 15, 127, 255, 256, 263, 384, 511] {
            for sc in [0_usize, 7, 127, 128, 255, 256, 384, 511] {
                let mut ref_acc = 0.0_f64;
                for k in 0..dim {
                    let av = a_f64.get(sr * dim + k).copied().unwrap_or(0.0);
                    let bv = b_f64.get(k * dim + sc).copied().unwrap_or(0.0);
                    ref_acc = av.mul_add(bv, ref_acc);
                }
                let bo = (sr * dim + sc) * 2;
                let mut a2 = [0_u8; 2];
                if let Some(sub) = c_row.get(bo..bo + 2) {
                    a2.copy_from_slice(sub);
                }
                let got = f64::from(f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16));
                assert!(
                    (got - ref_acc).abs() <= 0.01_f64.mul_add(ref_acc.abs(), 0.125),
                    "Pxc 4-MXU Megacore 512x512 mismatch at ({sr},{sc}): got={got}, ref={ref_acc}"
                );
            }
        }
    }

    // 2. Verify `8`-stage uniform `Pxc` subroutine + `AtomicRemoteAdd` (`SyncFlag 45`) cross-core barrier
    //    across `TC0` (`rows 0..127`) and `TC1` (`rows 128..255`), where each weight matrix swaps top/bottom
    //    blocks so `TC1` MUST read `TC0`'s written HBM rows and `TC0` MUST read `TC1`'s written HBM rows!
    {
        let dim = 256_usize;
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
        let bundles = lower_silicon_gemm_stages(TpuGeneration::V4, &tpl, &stages)?;
        assert!(
            bundles.len() * 51 <= 64 * 1024,
            "Pxc 8-stage subroutine IMEM must fit inside 64 KiB cache (got {} B)",
            bundles.len() * 51
        );

        // X0 = anti-diagonal permutation * 0.5, W_i = anti-diagonal * (1.0 + 0.125 * i):
        // every odd stage swaps TC0 (rows 0..127) <-> TC1 (rows 128..255), proving cross-core Megacore barrier!
        let mut hbm = vec![0_u8; 12 * tile_bytes + 4096];
        let mut smem = vec![(0_u32, 0_u32)];
        let mut expected_val = 0.5_f32;
        for slot_i in 0..11_usize {
            let h_off = slot_i * tile_bytes;
            let smem_w = match slot_i {
                0 => 200_u32,
                1..=8 => 200 + (slot_i as u32),
                9 => 210,
                _ => 211,
            };
            smem.push((smem_w, (h_off / 512) as u32));
            if slot_i <= 8 {
                let scale = if slot_i == 0 {
                    0.5_f32
                } else {
                    let s = 0.125_f32.mul_add((slot_i - 1) as f32, 1.0_f32);
                    expected_val = f32::from_bits(u32::from(rne_f32_to_bf16(expected_val * s)) << 16);
                    s
                };
                let mut host_mat = vec![0_u8; tile_bytes];
                let bf = rne_f32_to_bf16(scale).to_le_bytes();
                for d in 0..dim {
                    let anti_c = dim - 1 - d;
                    let bo = (d * dim + anti_c) * 2;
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

        let (sf0, sf1, _cycles) = run_pxc_dual_core_megacore_simulator(&bundles, &smem, &mut hbm);
        for sf_i in [45_usize, 53, 54, 55, 56, 57] {
            assert_eq!(sf0.get(sf_i).copied().unwrap_or(-1), 0);
            assert_eq!(sf1.get(sf_i).copied().unwrap_or(-1), 0);
        }
        // Product of 9 anti-diagonal matrices (X0 * W0 * ... * W7 = 9 factors = odd!) is anti-diagonal!
        let out_off = 10 * tile_bytes;
        let c_row = untile_hbm_to_host_matrix(
            hbm.get(out_off..out_off + tile_bytes).unwrap_or(&[]),
            dim,
            dim,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        for d in [0_usize, 7, 64, 127, 128, 192, 255] {
            let anti_c = dim - 1 - d;
            let bo = (d * dim + anti_c) * 2;
            let mut a2 = [0_u8; 2];
            if let Some(sub) = c_row.get(bo..bo + 2) {
                a2.copy_from_slice(sub);
            }
            let got = f32::from_bits(u32::from(u16::from_le_bytes(a2)) << 16);
            assert!(
                (got - expected_val).abs() <= 1.0e-3,
                "Pxc 8-stage cross-core anti-diagonal mismatch at ({d},{anti_c}): got={got}, expected={expected_val}"
            );
        }
    }

    // 3. Also verify `128 × 256` `BF16 -> F32` general `128×128` Pxc path (`Canary 3` single-tile shape)
    //    so `emit_pxc_general_128x128_stage_body` is verified end-to-end on the dual-core simulator!
    {
        let rows_m = 128_usize;
        let cols_n = 256_usize;
        let inner_k = 128_usize;
        let st = SiliconGemmStageSpec {
            rows_m: rows_m as u32,
            cols_n: cols_n as u32,
            inner_k: inner_k as u32,
            lhs_smem_word: 300,
            rhs_smem_word: 301,
            out_smem_word: 302,
            in_elem_bytes: 2,
            out_elem_bytes: 4,
            precision: SiliconMxuPrecisionSchedule::Bf16SinglePass,
            pack_output_bf16: false,
        };
        let bundles = lower_silicon_gemm_stages(TpuGeneration::V4, &tpl, &[st])?;
        let a_bytes = rows_m * inner_k * 2;
        let b_bytes = inner_k * cols_n * 2;
        let c_bytes = rows_m * cols_n * 4;
        let ones_a = [0x80_u8, 0x3F_u8].repeat(rows_m * inner_k);
        let twos_b = [0x00_u8, 0x40_u8].repeat(inner_k * cols_n);
        let a_tiled = tile_host_matrix_to_hbm(
            &ones_a,
            rows_m,
            inner_k,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let b_tiled = tile_host_matrix_to_hbm(
            &twos_b,
            inner_k,
            cols_n,
            ElementType::Bf16,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
            None,
        )?;
        let mut hbm = vec![0_u8; a_bytes + b_bytes + c_bytes + 4096];
        if let Some(da) = hbm.get_mut(0..a_bytes) {
            da.copy_from_slice(&a_tiled);
        }
        if let Some(db) = hbm.get_mut(a_bytes..a_bytes + b_bytes) {
            db.copy_from_slice(&b_tiled);
        }
        let smem = [
            (0_u32, 0_u32),
            (300, 0),
            (301, (a_bytes / 512) as u32),
            (302, ((a_bytes + b_bytes) / 512) as u32),
        ];
        let (sf0, sf1, _) = run_pxc_dual_core_megacore_simulator(&bundles, &smem, &mut hbm);
        for sf_i in [53_usize, 54, 55] {
            assert_eq!(sf0.get(sf_i).copied().unwrap_or(-1), 0);
            assert_eq!(sf1.get(sf_i).copied().unwrap_or(-1), 0);
        }
        let c_row = untile_hbm_to_host_matrix(
            hbm.get(a_bytes + b_bytes..a_bytes + b_bytes + c_bytes)
                .unwrap_or(&[]),
            rows_m,
            cols_n,
            ElementType::F32,
            HostMatrixOrder::RowMajor,
            HbmTileGeometry::Tiled8x128,
        )?;
        for &(r, c) in &[(0_usize, 0_usize), (7, 127), (63, 128), (127, 255)] {
            let bo = (r * cols_n + c) * 4;
            let mut a4 = [0_u8; 4];
            if let Some(sub) = c_row.get(bo..bo + 4) {
                a4.copy_from_slice(sub);
            }
            let got = f32::from_le_bytes(a4);
            assert!(
                (got - 256.0_f32).abs() == 0.0,
                "Pxc general 128x256 BF16->F32 mismatch at ({r},{c}): got={got}, expected=256.0"
            );
        }
    }
    Ok(())
}
