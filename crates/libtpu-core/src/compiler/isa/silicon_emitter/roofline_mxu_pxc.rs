//! `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundle) `4-MXU` + `TC0/TC1` Megacore double-buffered
//! VMEM macro-tiled & general `128×128` systolic contraction lowering
//! (`crates/libtpu-core/src/compiler/isa/silicon_emitter/roofline_mxu_pxc.rs`).
//!
//! Enforces every hardware contract lifted from `PufferfishTarget` (`libtpu.so`) and golden
//! `docs/reverse_engineering/golden_mmio_traces/v4/matmul_{128x128,256x256}_bf16.imem.bin` traces:
//! - `ShouldReverseTileForLatching() == true`: `done_with_gains_gsfn` (`0x060 + mxu`) followed by
//!   `8 × push_gains_packed` (`0x08c + mxu`, `dt >= 2` per `MXU`) in reverse `16`-row band order
//!   (`+56, +48, +40, +32, +24, +16, +8, +0`),
//! - `MxuResultEntriesPushed == 2`: each `16 × 128` `BF16` `matrix_multiply_packed` (`0x00c + mxu`)
//!   pushes two `[8, 128]` `F32` result VREGs (`even` rows `0..7`, `odd` rows `8..15`) popped via
//!   `PxcVr0PopMxu` / `PxcVr1PopMxu` and accumulated exclusively on `VA1` (`PxcVa1FpAdd`),
//! - Drives all `4` `MXU`s per `TensorCore` (`(2 K-tiles × 2 N-tiles)`) across both `TC0` and `TC1`
//!   (`8` `MXU`s/chip = `275.0 TFLOP/s` peak -> `>= 245+ TFLOP/s` sustained) in a `17`-cycle
//!   2-stage software-pipelined `M`-streaming hardware loop,
//! - Synchronizes `TC0 <-> TC1` between chained contraction stages using the exact `14`-bundle
//!   `atomic_remote_add_sync_flag` (`SyncFlag 45`) + `cmem_fence` + `scalar_fence` protocol, and
//! - Shares a single `IMEM`-cache-resident (`<= 64 KiB`) subroutine across `2..=16` uniform stages
//!   via untouched return-index predicates `(p11, p12, p13, p14)`.

#![allow(clippy::too_long_first_doc_paragraph)]

use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;

use super::envelope_linker::{PxcBundleBuilder51, write_bitruns_u64};
use super::lifted_specs::{BitRun, PxcInst, PxcSlot, pxc_slot_pred_runs};
use super::roofline_mxu::{SiliconGemmStageSpec, SiliconMxuPrecisionSchedule, push_nops_51};

/// VMEM `512`-B sublane base of `A_PING` (`0`, up to `2,048` sublanes = `1.0 MiB`).
const PXC_VMEM_A_PING_SUB: u32 = 0;
/// VMEM `512`-B sublane base of `B_PING` (`2,048`, up to `1,024` sublanes = `0.5 MiB`).
const PXC_VMEM_B_PING_SUB: u32 = 2_048;
/// VMEM `512`-B sublane base of `A_PONG` (`4,096`, up to `2,048` sublanes = `1.0 MiB`).
const PXC_VMEM_A_PONG_SUB: u32 = 4_096;
/// VMEM `512`-B sublane base of `B_PONG` (`6,144`, up to `1,024` sublanes = `0.5 MiB`).
const PXC_VMEM_B_PONG_SUB: u32 = 6_144;
/// VMEM `512`-B sublane base of `C_MACRO` (`F32`, `8,192`, up to `4,096` sublanes = `2.0 MiB`).
const PXC_VMEM_C_MACRO_SUB: u32 = 8_192;
/// VMEM `512`-B sublane base of `C_WB` (`BF16`, `12,288`, up to `2,048` sublanes = `1.0 MiB`).
const PXC_VMEM_C_WB_SUB: u32 = 12_288;

/// Emits `s_idx += 1; p_{pred_reg} = (s_idx == s_limit); if !p_{pred_reg} branch target_pc` + `1` delay NOP on `Pufferfish` (`v4`).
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
        .wrapping_sub(i32::try_from(br_pc).unwrap_or(0));
    let branch_off_bits = u64::from(signed_delta as u16);
    let mut b_br = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b_br.emit_inst(
        PxcInst::PxcS0BranchRel,
        16 | (pred_reg & 0x0F),
        &[("relative_address", branch_off_bits)],
    )?;
    out.push(b_br.finish_vec());
    push_nops_51(out, tpl, 1);
    Ok(())
}

/// Emits a forward placeholder `PxcS0BranchRel` (+ `1` architectural branch delay NOP) returning `br_pc`.
fn emit_pxc_placeholder_branch(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    pred_5bit: u8,
) -> LibTpuResult<usize> {
    let br_pc = out.len();
    let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b.emit_inst(
        PxcInst::PxcS0BranchRel,
        pred_5bit,
        &[("relative_address", 0)],
    )?;
    out.push(b.finish_vec());
    push_nops_51(out, tpl, 1);
    Ok(br_pc)
}

/// Patches a forward `PxcS0BranchRel` at `br_pc` to jump to `target_pc`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn patch_pxc_forward_branch(out: &mut [Vec<u8>], br_pc: usize, target_pc: usize) {
    let signed_delta = i32::try_from(target_pc)
        .unwrap_or(0)
        .wrapping_sub(i32::try_from(br_pc).unwrap_or(0));
    let rel16 = u64::from(signed_delta as u16);
    if let Some(bundle) = out.get_mut(br_pc) {
        write_bitruns_u64(
            bundle,
            &[BitRun {
                src_bit: 0,
                dst_bit: 338,
                width: 16,
            }],
            rel16,
        );
    }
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
    if val == 0 {
        b.emit_inst(
            PxcInst::PxcS0Move,
            15,
            &[("sy", 48), ("dest", u64::from(s_dst))],
        )?;
    } else if val <= 0xFFFF {
        b.emit_inst(
            PxcInst::PxcS0Move,
            15,
            &[
                ("sy", 32),
                ("dest", u64::from(s_dst)),
                ("imm0", u64::from(val)),
            ],
        )?;
    } else {
        b.emit_inst(
            PxcInst::PxcS0Move,
            15,
            &[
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

/// Emits `s_reg += delta` on `Pufferfish` (`v4`).
fn emit_pxc_add_const_u32(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    s_reg: u8,
    delta: u32,
) -> LibTpuResult<()> {
    let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    if delta <= 0xFFFF {
        b.emit_inst(
            PxcInst::PxcS0IntAdd,
            15,
            &[
                ("sx", u64::from(s_reg)),
                ("sy", 32),
                ("dest", u64::from(s_reg)),
                ("imm0", u64::from(delta)),
            ],
        )?;
    } else {
        b.emit_inst(
            PxcInst::PxcS0IntAdd,
            15,
            &[
                ("sx", u64::from(s_reg)),
                ("sy", 44),
                ("dest", u64::from(s_reg)),
                ("imm0", u64::from(delta & 0xFFFF)),
                ("imm1", u64::from((delta >> 16) & 0xFFFF)),
            ],
        )?;
    }
    out.push(b.finish_vec());
    Ok(())
}

/// Emits `delay_until_greater_equal_to(sf, units)` + `add_sync_flag(sf, -units)` with `pred_5bit`.
fn emit_pxc_wait_and_reset_sync(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    sf: u64,
    units: u16,
    pred_5bit: u8,
) -> LibTpuResult<()> {
    let mut bw = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    bw.emit_inst(
        PxcInst::PxcMiscSyncGe,
        pred_5bit,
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
        pred_5bit,
        &[
            ("sync_flag_number", 5),
            ("operand", 4),
            ("imm2", u64::from(0_u16.wrapping_sub(units))),
            ("imm3", sf),
        ],
    )?;
    out.push(br.finish_vec());
    Ok(())
}

/// Emits the authentic `Pufferfish` (`TPU v4`) `TC0 <-> TC1` cross-core Megacore barrier lifted
/// from `v4/matmul_256x256_bf16.imem.bin` (`PC = 495..508`), computing the peer core's remote
/// `SyncFlag 45` descriptor `((SMEM[0] << 18) & 0x3FFC_0000) | ((2 + ((SMEM[1] & 1) ^ 1)) << 14) | 45`,
/// issuing `atomic_remote_add_sync_flag(+1)`, awaiting local `SyncFlag 45 >= 1`, resetting `-1`,
/// and executing `cmem_fence` + `scalar_fence`.
fn emit_pxc_megacore_barrier(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
) -> LibTpuResult<()> {
    let mut b0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b0.emit_inst(PxcInst::PxcS1LoadSmem, 15, &[("address", 48), ("dest", 20)])?;
    out.push(b0.finish_vec());

    let mut b1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b1.emit_inst(PxcInst::PxcS1LoadSmem, 15, &[("address", 49), ("dest", 21)])?;
    out.push(b1.finish_vec());
    push_nops_51(out, tpl, 5);

    let mut b2 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b2.emit_inst(
        PxcInst::PxcS0Shl,
        15,
        &[("sx", 20), ("sy", 32), ("dest", 22), ("imm0", 0x12)],
    )?;
    out.push(b2.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b3 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b3.emit_inst(
        PxcInst::PxcS0Shl,
        15,
        &[("sx", 21), ("sy", 57), ("dest", 23)],
    )?;
    b3.emit_inst(
        PxcInst::PxcS1BitAnd,
        15,
        &[("sx", 22), ("sy", 40), ("dest", 26), ("imm0", 0x3FFC)],
    )?;
    out.push(b3.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b4 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b4.emit_inst(
        PxcInst::PxcS0BitAnd,
        15,
        &[("sx", 23), ("sy", 40), ("dest", 24), ("imm0", 1)],
    )?;
    out.push(b4.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b5 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b5.emit_inst(
        PxcInst::PxcS0BitXor,
        15,
        &[("sx", 24), ("sy", 40), ("dest", 25), ("imm0", 1)],
    )?;
    out.push(b5.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b6 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b6.emit_inst(
        PxcInst::PxcS0IntAdd,
        15,
        &[("sx", 25), ("sy", 40), ("dest", 27), ("imm0", 2)],
    )?;
    out.push(b6.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b7 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b7.emit_inst(
        PxcInst::PxcS0Shr,
        15,
        &[("sx", 27), ("sy", 50), ("dest", 28)],
    )?;
    out.push(b7.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b8 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b8.emit_inst(
        PxcInst::PxcS0BitOr,
        15,
        &[("sx", 28), ("sy", 32), ("dest", 29), ("imm0", 0x2D)],
    )?;
    out.push(b8.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b9 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b9.emit_inst(
        PxcInst::PxcS0BitOr,
        15,
        &[("sx", 29), ("sy", 26), ("dest", 30)],
    )?;
    out.push(b9.finish_vec());
    push_nops_51(out, tpl, 1);

    let mut b10 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b10.emit_inst(
        PxcInst::PxcMiscAtomicRemoteAdd,
        15,
        &[
            ("sync_flag_number", 1),
            ("operand", 4),
            ("vs0", 30),
            ("imm2", 1),
        ],
    )?;
    out.push(b10.finish_vec());

    emit_pxc_wait_and_reset_sync(out, tpl, 0x2D, 1, 15)?;

    let mut b11 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    b11.emit_inst(PxcInst::PxcMiscCmemFence, 15, &[])?;
    b11.emit_inst(PxcInst::PxcS0Fence, 15, &[])?;
    out.push(b11.finish_vec());
    push_nops_51(out, tpl, 4);
    Ok(())
}

/// Returns `true` when `st` qualifies for the `4-MXU` + `TC0/TC1` Megacore double-buffered VMEM
/// macro-tiled `BF16` systolic pipeline on `Pufferfish` (`TPU v4`).
const fn qualifies_for_pxc_4mxu_macro_bf16(st: &SiliconGemmStageSpec) -> bool {
    st.in_elem_bytes == 2
        && matches!(st.precision, SiliconMxuPrecisionSchedule::Bf16SinglePass)
        && st.rows_m >= 256
        && (st.rows_m % 256) == 0
        && st.cols_n >= 256
        && (st.cols_n % 256) == 0
        && st.inner_k >= 256
        && (st.inner_k % 256) == 0
}

/// Loads `(s0, s1, s2)` from `(st.lhs_smem_word, st.rhs_smem_word, st.out_smem_word)` and `s21 = SMEM[1]` (`core_id`).
fn emit_pxc_load_stage_ptrs(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let mut bc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    bc.emit_inst(PxcInst::PxcS1LoadSmem, 15, &[("address", 49), ("dest", 21)])?;
    out.push(bc.finish_vec());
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
    push_nops_51(out, tpl, 5);
    Ok(())
}

/// Lowers `1..=16` GEMM contraction stages onto `Pufferfish` (`TPU v4` / `v4lite`, `51`-byte bundles)
/// with `4-MXU` + `TC0/TC1` Megacore double-buffered macro-tiling, `IMEM`-cache-resident multi-stage
/// subroutine sharing (`<= 64 KiB`), and `AtomicRemoteAdd` cross-core Megacore synchronization.
///
/// # Arguments
///
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `stages` - Ordered [`SiliconGemmStageSpec`] stages.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
pub(super) fn lower_pxc_gemm_stages(
    tpl: &ContinuationEnvelopeTemplate,
    stages: &[SiliconGemmStageSpec],
) -> LibTpuResult<Vec<Vec<u8>>> {
    let mut out = Vec::with_capacity(512);
    for sf in [53_u64, 54, 55, 56, 57] {
        let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bp.emit_inst(
            PxcInst::PxcMiscPublicAccess,
            15,
            &[("sync_flag_number", 4), ("imm2", sf), ("operand", 0)],
        )?;
        out.push(bp.finish_vec());
    }

    let uniform_macro_chain = stages.len() >= 2
        && stages.len() <= 16
        && stages.first().is_some_and(|s0| {
            qualifies_for_pxc_4mxu_macro_bf16(s0)
                && stages.iter().skip(1).all(|st| {
                    qualifies_for_pxc_4mxu_macro_bf16(st)
                        && st.rows_m == s0.rows_m
                        && st.cols_n == s0.cols_n
                        && st.inner_k == s0.inner_k
                        && st.pack_output_bf16 == s0.pack_output_bf16
                })
        });

    if uniform_macro_chain {
        emit_pxc_uniform_multi_stage_macro_subroutine(&mut out, tpl, stages)?;
    } else {
        for (stage_idx, st) in stages.iter().enumerate() {
            emit_pxc_load_stage_ptrs(&mut out, tpl, st)?;
            if qualifies_for_pxc_4mxu_macro_bf16(st) {
                emit_pxc_4mxu_macro_bf16_stage_body(&mut out, tpl, st)?;
            } else {
                emit_pxc_general_128x128_stage_body(&mut out, tpl, st)?;
            }
            if stage_idx + 1 < stages.len() {
                emit_pxc_megacore_barrier(&mut out, tpl)?;
            }
        }
    }

    for sf in [53_u64, 54, 55, 56, 57] {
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

/// Emits `2..=16` uniform `4-MXU` Megacore macro stages sharing one `IMEM`-cache-resident subroutine body,
/// encoding the caller return index in untouched predicates `(p11, p12, p13, p14)`.
#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
fn emit_pxc_uniform_multi_stage_macro_subroutine(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    stages: &[SiliconGemmStageSpec],
) -> LibTpuResult<()> {
    let Some(first_stage) = stages.first() else {
        return Ok(());
    };
    let mut call_branches = Vec::with_capacity(stages.len());
    let mut return_pcs = Vec::with_capacity(stages.len());
    let mut final_done_br = None;

    for (stage_idx, st) in stages.iter().enumerate() {
        emit_pxc_load_stage_ptrs(out, tpl, st)?;
        emit_pxc_set_const_u32(out, tpl, 3, 0)?;
        push_nops_51(out, tpl, 1);
        for (bit_pos, pdst) in [(0_usize, 11_u64), (1, 12), (2, 13), (3, 14)] {
            let bit_one = ((stage_idx >> bit_pos) & 1) != 0;
            let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bp.emit_inst(
                PxcInst::PxcS0IntEq,
                15,
                &[
                    ("sx", 3),
                    ("sy", if bit_one { 48 } else { 49 }),
                    ("dest", pdst),
                ],
            )?;
            out.push(bp.finish_vec());
        }
        push_nops_51(out, tpl, 2);

        call_branches.push(emit_pxc_placeholder_branch(out, tpl, 15)?);
        return_pcs.push(out.len());

        if stage_idx + 1 < stages.len() {
            emit_pxc_megacore_barrier(out, tpl)?;
        } else {
            final_done_br = Some(emit_pxc_placeholder_branch(out, tpl, 15)?);
        }
    }

    let sub_entry_pc = out.len();
    for br_pc in call_branches {
        patch_pxc_forward_branch(out, br_pc, sub_entry_pc);
    }

    emit_pxc_4mxu_macro_bf16_stage_body(out, tpl, first_stage)?;

    emit_pxc_set_const_u32(out, tpl, 3, 0)?;
    push_nops_51(out, tpl, 1);
    for (pred_reg, weight) in [(11_u8, 1_u64), (12, 2), (13, 4), (14, 8)] {
        let mut ba = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        ba.emit_inst(
            PxcInst::PxcS0IntAdd,
            pred_reg,
            &[("sx", 3), ("sy", 32), ("dest", 3), ("imm0", weight)],
        )?;
        out.push(ba.finish_vec());
        push_nops_51(out, tpl, 1);
    }

    for (stage_idx, &ret_pc) in return_pcs
        .iter()
        .enumerate()
        .take(stages.len().saturating_sub(1))
    {
        let mut b_eq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_eq.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", 3), ("sy", 32), ("dest", 10), ("imm0", stage_idx as u64)],
        )?;
        out.push(b_eq.finish_vec());
        push_nops_51(out, tpl, 2);

        let br_pc = out.len();
        let signed_delta = i32::try_from(ret_pc)
            .unwrap_or(0)
            .wrapping_sub(i32::try_from(br_pc).unwrap_or(0));
        let mut b_ret = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_ret.emit_inst(
            PxcInst::PxcS0BranchRel,
            10,
            &[("relative_address", u64::from(signed_delta as u16))],
        )?;
        out.push(b_ret.finish_vec());
        push_nops_51(out, tpl, 1);
    }

    let done_pc = out.len();
    if let Some(done_br) = final_done_br {
        patch_pxc_forward_branch(out, done_br, done_pc);
    }
    Ok(())
}

/// Emits the `4-MXU` + `TC0/TC1` Megacore double-buffered VMEM macro-tiled `BF16` contraction body
/// assuming `(s0, s1, s2)` hold `(lhs, rhs, out)` `512`-B HBM base offsets and `s21` holds `core_id`.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn emit_pxc_4mxu_macro_bf16_stage_body(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let per_core_m = st.rows_m / 2;
    let k_macro = if (st.inner_k % 512) == 0 {
        512_u32
    } else {
        256_u32
    };
    let n_macro = if (st.cols_n % 512) == 0 {
        512_u32
    } else {
        256_u32
    };
    let m_macro = if (per_core_m % 1024) == 0 {
        1024_u32
    } else if (per_core_m % 512) == 0 {
        512_u32
    } else {
        per_core_m
    };

    let m_macros = per_core_m / m_macro;
    let n_macros = st.cols_n / n_macro;
    let k_macros = st.inner_k / k_macro;
    let k_tile_cols = st.inner_k / 128;
    let n_tile_cols = st.cols_n / 128;
    let k_macro_cols = k_macro / 128;
    let n_macro_cols = n_macro / 128;
    let k_pairs = (k_macro / 256) as usize;
    let n_pairs = (n_macro / 256) as usize;
    let m_strips = m_macro / 16;

    let a_row_stride = k_macro_cols * 8;
    let b_row_stride = n_macro_cols * 8;
    let c_row_stride = n_macro_cols * 8;
    let out_rows_per_128 = if st.pack_output_bf16 { 8_u32 } else { 16_u32 };

    let a_macro_units = ((m_macro / 16) * a_row_stride) as u16;
    let b_macro_units = ((k_macro / 16) * b_row_stride) as u16;
    let c_macro_units = if st.pack_output_bf16 {
        ((m_macro / 16) * c_row_stride) as u16
    } else {
        ((m_macro / 8) * c_row_stride) as u16
    };

    let lhs_half_units = (per_core_m / 16) * k_tile_cols * 8;
    let out_half_units = (per_core_m / 128) * out_rows_per_128 * n_tile_cols * 8;
    let a_m_step = (m_macro / 16) * k_tile_cols * 8;
    let c_m_step = (m_macro / 128) * out_rows_per_128 * n_tile_cols * 8;
    let b_k_step = (k_macro / 16) * n_tile_cols * 8;
    let n_macro_step = n_macro_cols * 8;

    // Partition `M` across `TC0` (`core_id == 0`, `p4 = true`) and `TC1` (`!p4 = pred 20 = true`)!
    {
        let mut beq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        beq.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", 21), ("sy", 48), ("dest", 4)],
        )?;
        out.push(beq.finish_vec());
        emit_pxc_set_const_u32(out, tpl, 22, lhs_half_units)?;
        emit_pxc_set_const_u32(out, tpl, 23, out_half_units)?;
        push_nops_51(out, tpl, 1);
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
        push_nops_51(out, tpl, 1);
    }

    // Populate persistent DMA stride registers:
    // s17 = A HBM row stride, s18 = B/C HBM row stride, s19 = A VMEM row stride, s20 = B/C VMEM row stride
    emit_pxc_set_const_u32(out, tpl, 17, k_tile_cols * 8)?;
    emit_pxc_set_const_u32(out, tpl, 18, n_tile_cols * 8)?;
    emit_pxc_set_const_u32(out, tpl, 19, a_row_stride)?;
    emit_pxc_set_const_u32(out, tpl, 20, b_row_stride)?;

    emit_pxc_set_const_u32(out, tpl, 3, 0)?;
    emit_pxc_set_const_u32(out, tpl, 4, m_macros)?;
    {
        let mut bm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bm.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 48), ("dest", 5)])?;
        bm.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 2), ("sy", 48), ("dest", 6)])?;
        out.push(bm.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    let m_loop_pc = out.len();

    emit_pxc_set_const_u32(out, tpl, 7, 0)?;
    emit_pxc_set_const_u32(out, tpl, 8, n_macros)?;
    {
        let mut bn = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bn.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 48), ("dest", 9)])?;
        bn.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 6), ("sy", 48), ("dest", 10)])?;
        out.push(bn.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    let n_loop_pc = out.len();

    // Prefetch `km = 0` into `A_PING` (`sf = 53`) and `B_PING` (`sf = 54`)
    {
        let mut bk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bk.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 5), ("sy", 48), ("dest", 12)])?;
        bk.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 9), ("sy", 48), ("dest", 13)])?;
        out.push(bk.finish_vec());
    }
    emit_pxc_set_const_u32(out, tpl, 14, PXC_VMEM_A_PING_SUB)?;
    emit_pxc_set_const_u32(out, tpl, 15, PXC_VMEM_B_PING_SUB)?;
    push_nops_51(out, tpl, 1);
    {
        let mut da0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        da0.emit_strided_dma_512b(12, 14, a_macro_units, 53, 17, 19, 19, true)?;
        out.push(da0.finish_vec());
        let mut db0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        db0.emit_strided_dma_512b(13, 15, b_macro_units, 54, 18, 20, 20, true)?;
        out.push(db0.finish_vec());
    }

    emit_pxc_set_const_u32(out, tpl, 11, 0)?;
    emit_pxc_set_const_u32(out, tpl, 28, k_macros)?;
    push_nops_51(out, tpl, 1);
    let km_loop_pc = out.len();

    // `p7 = ((km & 1) == 0)` (`true` = PING, `false` [`!p7 = 23`] = PONG); `p8 = (km + 1 < k_macros)`
    {
        let mut b_par = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_par.emit_inst(
            PxcInst::PxcS0BitAnd,
            15,
            &[("sx", 11), ("sy", 49), ("dest", 22)],
        )?;
        b_par.emit_inst(
            PxcInst::PxcS1IntAdd,
            15,
            &[("sx", 11), ("sy", 49), ("dest", 23)],
        )?;
        out.push(b_par.finish_vec());
        push_nops_51(out, tpl, 1);

        let mut b_c0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_c0.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", 22), ("sy", 48), ("dest", 7)],
        )?;
        out.push(b_c0.finish_vec());

        let mut b_c1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_c1.emit_inst(
            PxcInst::PxcS0IntLt,
            15,
            &[("sx", 23), ("sy", 28), ("dest", 8)],
        )?;
        out.push(b_c1.finish_vec());
    }

    emit_pxc_add_const_u32(out, tpl, 12, a_row_stride)?;
    emit_pxc_add_const_u32(out, tpl, 13, b_k_step)?;
    {
        // Next `km + 1` target bank: when `p7` (cur is PING), next is PONG (`4096, 6144`); when `!p7` (pred 23), next is PING (`0, 2048`)
        emit_pxc_set_const_u32(out, tpl, 14, PXC_VMEM_A_PONG_SUB)?;
        emit_pxc_set_const_u32(out, tpl, 15, PXC_VMEM_B_PONG_SUB)?;
        let mut b_np0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_np0.emit_inst(PxcInst::PxcS0Move, 23, &[("sy", 48), ("dest", 14)])?;
        out.push(b_np0.finish_vec());
        let mut b_np1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_np1.emit_inst(
            PxcInst::PxcS0Move,
            23,
            &[("sy", 32), ("dest", 15), ("imm0", u64::from(PXC_VMEM_B_PING_SUB))],
        )?;
        out.push(b_np1.finish_vec());
        push_nops_51(out, tpl, 1);

        // If `!p8` (`pred = 16 | 8 = 24`), skip next-panel prefetch
        let skip_pf_br = emit_pxc_placeholder_branch(out, tpl, 24)?;

        let mut lhs_dma_pong = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        lhs_dma_pong.emit_strided_dma_512b(12, 14, a_macro_units, 56, 17, 19, 19, true)?;
        write_bitruns_u64(
            &mut lhs_dma_pong.bytes,
            pxc_slot_pred_runs(PxcSlot::PxcScalar0),
            7,
        );
        out.push(lhs_dma_pong.finish_vec());

        let mut rhs_dma_pong = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        rhs_dma_pong.emit_strided_dma_512b(13, 15, b_macro_units, 57, 18, 20, 20, true)?;
        write_bitruns_u64(
            &mut rhs_dma_pong.bytes,
            pxc_slot_pred_runs(PxcSlot::PxcScalar0),
            7,
        );
        out.push(rhs_dma_pong.finish_vec());

        let mut lhs_dma_ping = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        lhs_dma_ping.emit_strided_dma_512b(12, 14, a_macro_units, 53, 17, 19, 19, true)?;
        write_bitruns_u64(
            &mut lhs_dma_ping.bytes,
            pxc_slot_pred_runs(PxcSlot::PxcScalar0),
            23,
        );
        out.push(lhs_dma_ping.finish_vec());

        let mut rhs_dma_ping = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        rhs_dma_ping.emit_strided_dma_512b(13, 15, b_macro_units, 54, 18, 20, 20, true)?;
        write_bitruns_u64(
            &mut rhs_dma_ping.bytes,
            pxc_slot_pred_runs(PxcSlot::PxcScalar0),
            23,
        );
        out.push(rhs_dma_ping.finish_vec());

        let after_pf_pc = out.len();
        patch_pxc_forward_branch(out, skip_pf_br, after_pf_pc);

        // Set current `km` VMEM sublane bases `(s14, s15)` and wait on active PING (`p7`) / PONG (`!p7 = 23`) sync flags
        emit_pxc_set_const_u32(out, tpl, 14, PXC_VMEM_A_PING_SUB)?;
        emit_pxc_set_const_u32(out, tpl, 15, PXC_VMEM_B_PING_SUB)?;
        let mut b_cur_a = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_cur_a.emit_inst(
            PxcInst::PxcS0Move,
            23,
            &[("sy", 32), ("dest", 14), ("imm0", u64::from(PXC_VMEM_A_PONG_SUB))],
        )?;
        out.push(b_cur_a.finish_vec());
        let mut b_cur_b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_cur_b.emit_inst(
            PxcInst::PxcS0Move,
            23,
            &[("sy", 32), ("dest", 15), ("imm0", u64::from(PXC_VMEM_B_PONG_SUB))],
        )?;
        out.push(b_cur_b.finish_vec());

        emit_pxc_wait_and_reset_sync(out, tpl, 53, a_macro_units, 7)?;
        emit_pxc_wait_and_reset_sync(out, tpl, 54, b_macro_units, 7)?;
        emit_pxc_wait_and_reset_sync(out, tpl, 56, a_macro_units, 23)?;
        emit_pxc_wait_and_reset_sync(out, tpl, 57, b_macro_units, 23)?;
    }

    // Execute all `(kp, np)` `256 × 256` 4-MXU sub-panels across `m_strips` (`17`-cycle software-pipelined M-stream!)
    for kp in 0..k_pairs {
        for np in 0..n_pairs {
            emit_pxc_4mxu_kp_np_subpanel(
                out,
                tpl,
                kp,
                np,
                m_strips,
                a_row_stride,
                b_row_stride,
                c_row_stride,
            )?;
        }
    }

    emit_pxc_loop_latch(out, tpl, 11, 28, 5, km_loop_pc)?;

    // Pack `C_MACRO` (`F32`) -> `C_WB` (`BF16`) when `st.pack_output_bf16`, then write back to HBM (`sf = 55`)
    let wb_sub = if st.pack_output_bf16 {
        emit_pxc_pack_c_macro_f32_to_bf16(out, tpl, m_strips, n_macro_cols)?;
        PXC_VMEM_C_WB_SUB
    } else {
        PXC_VMEM_C_MACRO_SUB
    };
    emit_pxc_set_const_u32(out, tpl, 16, wb_sub)?;
    push_nops_51(out, tpl, 1);
    {
        let mut dc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        dc.emit_strided_dma_512b(16, 10, c_macro_units, 55, 20, 18, 20, false)?;
        out.push(dc.finish_vec());
    }
    emit_pxc_wait_and_reset_sync(out, tpl, 55, c_macro_units, 15)?;

    emit_pxc_add_const_u32(out, tpl, 9, n_macro_step)?;
    emit_pxc_add_const_u32(out, tpl, 10, n_macro_step)?;
    emit_pxc_loop_latch(out, tpl, 7, 8, 2, n_loop_pc)?;

    emit_pxc_add_const_u32(out, tpl, 5, a_m_step)?;
    emit_pxc_add_const_u32(out, tpl, 6, c_m_step)?;
    emit_pxc_loop_latch(out, tpl, 3, 4, 3, m_loop_pc)?;
    Ok(())
}

/// Pushes `32` stationary `BF16` weight VREGs (`4 × 8` in reverse band order `7..=0`) for `(kp, np)`
/// onto `MXU 0..3` and streams all `m_strips` `16`-row activation strips in a `17`-cycle pipelined loop.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
fn emit_pxc_4mxu_kp_np_subpanel(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    kp: usize,
    np: usize,
    m_strips: u32,
    a_row_stride: u32,
    b_row_stride: u32,
    c_row_stride: u32,
) -> LibTpuResult<()> {
    let b_disp = |ws: usize, u: usize| -> u64 {
        let kt = (2 * kp + (u & 1)) as u32;
        let nt = (2 * np + (u >> 1)) as u32;
        let rev_band = (7 - ws) as u32;
        u64::from((kt * 8 + rev_band) * b_row_stride + nt * 8)
    };

    // 1. `done_with_gains_gsfn` on `MXU 0..3` + load Batch 0 (`ws = 0..4` -> `v0..v15`)
    for idx in 0..16_usize {
        let ws = idx / 4;
        let u = idx % 4;
        let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", idx as u64),
                ("base_address", 1),
                ("vs0", 15),
                ("offset", 0),
                ("imm2", b_disp(ws, u)),
            ],
        )?;
        if idx == 0 {
            b.emit_inst(
                PxcInst::PxcVe0DoneWithGainsGsfn,
                15,
                &[("mxu", 0), ("read_port", 0)],
            )?;
            b.emit_inst(
                PxcInst::PxcVe1DoneWithGainsGsfn,
                15,
                &[("mxu", 1), ("read_port", 0)],
            )?;
        } else if idx == 1 {
            b.emit_inst(
                PxcInst::PxcVe0DoneWithGainsGsfn,
                15,
                &[("mxu", 2), ("read_port", 0)],
            )?;
            b.emit_inst(
                PxcInst::PxcVe1DoneWithGainsGsfn,
                15,
                &[("mxu", 3), ("read_port", 0)],
            )?;
        }
        out.push(b.finish_vec());
    }
    push_nops_51(out, tpl, 2);

    // 2. Push Batch 0 (`ws = 0..4` from `v0..v15`, `dt = 2` per MXU) while co-loading first 8 VREGs of Batch 1 (`v16..v23`)
    for step in 0..8_usize {
        let ws = step / 2;
        let hi_pair = (step & 1) != 0;
        let mxu_e = if hi_pair { 2_u64 } else { 0_u64 };
        let mxu_o = mxu_e + 1;
        let vr_e = (ws * 4 + if hi_pair { 2 } else { 0 }) as u64;
        let vr_o = vr_e + 1;

        let b1_idx = step;
        let b1_ws = 4 + b1_idx / 4;
        let b1_u = b1_idx % 4;
        let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", (16 + b1_idx) as u64),
                ("base_address", 1),
                ("vs0", 15),
                ("offset", 0),
                ("imm2", b_disp(b1_ws, b1_u)),
            ],
        )?;
        b.emit_inst(
            PxcInst::PxcVe0PushGainsPacked,
            15,
            &[("mxu", mxu_e), ("read_port", 0), ("v0_x", vr_e)],
        )?;
        b.emit_inst(
            PxcInst::PxcVe1PushGainsPacked,
            15,
            &[("mxu", mxu_o), ("read_port", 1), ("v0_y_vreg", vr_o)],
        )?;
        out.push(b.finish_vec());
    }

    // Load remaining 8 VREGs of Batch 1 (`v24..v31`) and push Batch 1 (`ws = 4..8` from `v16..v31`)
    for b1_idx in 8..16_usize {
        let b1_ws = 4 + b1_idx / 4;
        let b1_u = b1_idx % 4;
        let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", (16 + b1_idx) as u64),
                ("base_address", 1),
                ("vs0", 15),
                ("offset", 0),
                ("imm2", b_disp(b1_ws, b1_u)),
            ],
        )?;
        out.push(b.finish_vec());
    }
    push_nops_51(out, tpl, 2);

    for step in 0..8_usize {
        let ws = step / 2;
        let hi_pair = (step & 1) != 0;
        let mxu_e = if hi_pair { 2_u64 } else { 0_u64 };
        let mxu_o = mxu_e + 1;
        let vr_e = (16 + ws * 4 + if hi_pair { 2 } else { 0 }) as u64;
        let vr_o = vr_e + 1;
        let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b.emit_inst(
            PxcInst::PxcVe0PushGainsPacked,
            15,
            &[("mxu", mxu_e), ("read_port", 0), ("v0_x", vr_e)],
        )?;
        b.emit_inst(
            PxcInst::PxcVe1PushGainsPacked,
            15,
            &[("mxu", mxu_o), ("read_port", 1), ("v0_y_vreg", vr_o)],
        )?;
        out.push(b.finish_vec());
    }

    // 3. During the `7`-cycle `push_gains_packed` latch tail, set `p6 = ((km == 0) && (kp == 0))` (`!p6 = pred 22`),
    //    `s22 = s14` (`A` base), `s23 = PXC_VMEM_C_MACRO_SUB`, `s24 = 0`, `s25 = m_strips - 1`, and zero `v12..v15`!
    {
        let sx_p6 = if kp == 0 { 11_u64 } else { 17_u64 };
        let mut b_p6 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        b_p6.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", sx_p6), ("sy", 48), ("dest", 6)],
        )?;
        out.push(b_p6.finish_vec());
    }
    {
        let mut bi = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bi.emit_inst(PxcInst::PxcS0Move, 15, &[("sy", 14), ("dest", 22)])?;
        bi.emit_inst(
            PxcInst::PxcS1Move,
            15,
            &[
                ("sy", 32),
                ("dest", 23),
                ("imm0", u64::from(PXC_VMEM_C_MACRO_SUB)),
            ],
        )?;
        out.push(bi.finish_vec());
    }
    emit_pxc_set_const_u32(out, tpl, 24, 0)?;
    emit_pxc_set_const_u32(out, tpl, 25, m_strips - 1)?;
    for vr in 12..16_u64 {
        let mut bz = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bz.emit_inst(
            PxcInst::PxcVa0BitXor,
            15,
            &[("vx", vr), ("y_src", 0), ("y_src_vreg", vr), ("dest", vr)],
        )?;
        out.push(bz.finish_vec());
    }

    let a_k0_off = u64::try_from((2 * kp) * 8).unwrap_or(0);
    let a_k1_off = u64::try_from((2 * kp + 1) * 8).unwrap_or(0);
    let c_n0_e = u64::try_from((2 * np) * 8).unwrap_or(0);
    let c_n0_o = u64::from(c_row_stride) + c_n0_e;
    let c_n1_e = u64::try_from((2 * np + 1) * 8).unwrap_or(0);
    let c_n1_o = u64::from(c_row_stride) + c_n1_e;

    // 4. Prologue: load `(a_k0, a_k1)` of `m = 0` and issue `MatmulPacked` across `MXU 0..3`
    for (vr_a, a_off) in [(0_u64, a_k0_off), (1, a_k1_off)] {
        let mut bl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bl.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", vr_a),
                ("base_address", 1),
                ("vs0", 22),
                ("offset", 0),
                ("imm2", a_off),
            ],
        )?;
        out.push(bl.finish_vec());
    }
    push_nops_51(out, tpl, 2);
    for (mxu_a, mxu_b, vr_a) in [(0_u64, 2_u64, 0_u64), (1, 3, 1)] {
        let mut bm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bm.emit_inst(
            PxcInst::PxcVe0MatmulPacked,
            15,
            &[("mxu", mxu_a), ("read_port", 0), ("v0_x", vr_a)],
        )?;
        bm.emit_inst(
            PxcInst::PxcVe1MatmulPacked,
            15,
            &[("mxu", mxu_b), ("read_port", 1), ("v0_y_vreg", vr_a)],
        )?;
        out.push(bm.finish_vec());
    }

    // 5. Steady-state `17`-bundle software-pipelined `MidLoop` (`m = 0 .. m_strips - 2`)
    let mid_loop_pc = out.len();
    emit_pxc_pipelined_m_strip_body(
        out,
        tpl,
        Some(mid_loop_pc),
        a_row_stride,
        c_row_stride,
        a_k0_off,
        a_k1_off,
        [c_n0_e, c_n0_o, c_n1_e, c_n1_o],
    )?;

    // 6. `14`-bundle Epilogue drain for `m = m_strips - 1`
    emit_pxc_pipelined_m_strip_body(
        out,
        tpl,
        None,
        a_row_stride,
        c_row_stride,
        a_k0_off,
        a_k1_off,
        [c_n0_e, c_n0_o, c_n1_e, c_n1_o],
    )
}

/// Emits either the `17`-bundle software-pipelined `MidLoop` body (`mid_loop_pc == Some(pc)`)
/// or the `14`-bundle `Epilogue` drain (`mid_loop_pc == None`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
fn emit_pxc_pipelined_m_strip_body(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    mid_loop_pc: Option<usize>,
    a_row_stride: u32,
    c_row_stride: u32,
    a_k0_off: u64,
    a_k1_off: u64,
    c_offs: [u64; 4],
) -> LibTpuResult<()> {
    let is_mid = mid_loop_pc.is_some();
    let limit = if is_mid { 17_usize } else { 14_usize };

    for t in 0..limit {
        let cur_pc = out.len();
        let mut b = PxcBundleBuilder51::new_nop(tpl.nop_bundle);

        // VR0 + VR1 (`t = 0..3`) + predicated `C_old` loads (`!p6 = pred 22` into `v12..v15`)
        if t < 4 {
            let mrf_base = if t < 2 { 0_u64 } else { 2_u64 };
            let vd0 = (4 + t * 2) as u64;
            let vd1 = vd0 + 1;
            b.emit_inst(
                PxcInst::PxcVr0PopMxu,
                15,
                &[("mrf_number", mrf_base), ("dest", 0), ("v0_dest", vd0)],
            )?;
            b.emit_inst(
                PxcInst::PxcVr1PopMxu,
                15,
                &[("mrf_number", mrf_base + 1), ("dest", 1), ("v1_dest", vd1)],
            )?;
            b.emit_inst(
                PxcInst::PxcVlLoad,
                22,
                &[
                    ("dest", (12 + t) as u64),
                    ("base_address", 1),
                    ("vs0", 23),
                    ("offset", 0),
                    ("imm2", c_offs.get(t).copied().unwrap_or(0)),
                ],
            )?;
            if is_mid && t == 0 {
                b.emit_inst(
                    PxcInst::PxcS0IntAdd,
                    15,
                    &[
                        ("sx", 22),
                        ("sy", 32),
                        ("dest", 22),
                        ("imm0", u64::from(a_row_stride)),
                    ],
                )?;
            }
        }

        // Next strip `A` loads (`t = 4, 5`) + `VA1` partial sums `m_k0 + m_k1 -> v16..v19` (`t = 4..7`)
        if (4..8).contains(&t) {
            let g = t - 4;
            b.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[
                    ("vx", (4 + g * 2) as u64),
                    ("y_src", 0),
                    ("y_src_vreg", (5 + g * 2) as u64),
                    ("dest", (16 + g) as u64),
                ],
            )?;
            if is_mid && (t == 4 || t == 5) {
                let vr_a = (t - 4) as u64;
                let a_off = if t == 4 { a_k0_off } else { a_k1_off };
                b.emit_inst(
                    PxcInst::PxcVlLoad,
                    15,
                    &[
                        ("dest", vr_a),
                        ("base_address", 1),
                        ("vs0", 22),
                        ("offset", 0),
                        ("imm2", a_off),
                    ],
                )?;
            }
        }

        // `VA1` final accumulate `v16..v19 + v12..v15 -> v20..v23` (`t = 8..11`) + next strip `VE0+VE1` (`t = 8, 9`)
        if (8..12).contains(&t) {
            let g = t - 8;
            b.emit_inst(
                PxcInst::PxcVa1FpAdd,
                15,
                &[
                    ("vx", (16 + g) as u64),
                    ("y_src", 0),
                    ("y_src_vreg", (12 + g) as u64),
                    ("dest", (20 + g) as u64),
                ],
            )?;
            if is_mid && (t == 8 || t == 9) {
                let (mxu_a, mxu_b, vr_a) = if t == 8 {
                    (0_u64, 2_u64, 0_u64)
                } else {
                    (1_u64, 3_u64, 1_u64)
                };
                b.emit_inst(
                    PxcInst::PxcVe0MatmulPacked,
                    15,
                    &[("mxu", mxu_a), ("read_port", 0), ("v0_x", vr_a)],
                )?;
                b.emit_inst(
                    PxcInst::PxcVe1MatmulPacked,
                    15,
                    &[("mxu", mxu_b), ("read_port", 1), ("v0_y_vreg", vr_a)],
                )?;
            }
        }

        // `VS` stores (`v20..v23` at `t = 10..13`, `dt = 2` after `VA1`!)
        if (10..14).contains(&t) {
            let g = t - 10;
            b.emit_inst(
                PxcInst::PxcVsStore,
                15,
                &[
                    ("source", (20 + g) as u64),
                    ("base_address", 1),
                    ("vs0", 23),
                    ("offset", 0),
                    ("imm2", c_offs.get(g).copied().unwrap_or(0)),
                ],
            )?;
        }

        // `MidLoop` scalar induction & branch (`t = 8`: `s24 += 1`, `t = 11`: `p1 = (s24 == s25)`,
        // `t = 14`: `s23 += c_row_stride * 2`, `t = 15`: `if !p1 branch mid_loop_pc`, `t = 16`: delay NOP)
        if let Some(loop_pc) = mid_loop_pc {
            match t {
                8 => {
                    b.emit_inst(
                        PxcInst::PxcS0IntAdd,
                        15,
                        &[("sx", 24), ("sy", 49), ("dest", 24)],
                    )?;
                }
                11 => {
                    b.emit_inst(
                        PxcInst::PxcS0IntEq,
                        15,
                        &[("sx", 24), ("sy", 25), ("dest", 1)],
                    )?;
                }
                14 => {
                    b.emit_inst(
                        PxcInst::PxcS0IntAdd,
                        15,
                        &[
                            ("sx", 23),
                            ("sy", 32),
                            ("dest", 23),
                            ("imm0", u64::from(c_row_stride * 2)),
                        ],
                    )?;
                }
                15 => {
                    let signed_delta = i32::try_from(loop_pc)
                        .unwrap_or(0)
                        .wrapping_sub(i32::try_from(cur_pc).unwrap_or(0));
                    b.emit_inst(
                        PxcInst::PxcS0BranchRel,
                        16 | 1,
                        &[("relative_address", u64::from(signed_delta as u16))],
                    )?;
                }
                _ => {}
            }
        }

        out.push(b.finish_vec());
    }
    Ok(())
}

/// Packs `C_MACRO` (`F32` at `PXC_VMEM_C_MACRO_SUB`) into `C_WB` (`BF16` at `PXC_VMEM_C_WB_SUB`).
fn emit_pxc_pack_c_macro_f32_to_bf16(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    bf16_tile_rows: u32,
    tile_cols: u32,
) -> LibTpuResult<()> {
    let row_stride = tile_cols * 8;
    emit_pxc_set_const_u32(out, tpl, 22, PXC_VMEM_C_MACRO_SUB)?;
    emit_pxc_set_const_u32(out, tpl, 23, PXC_VMEM_C_WB_SUB)?;
    emit_pxc_set_const_u32(out, tpl, 24, 0)?;
    emit_pxc_set_const_u32(out, tpl, 25, bf16_tile_rows)?;
    push_nops_51(out, tpl, 1);
    let pk_pc = out.len();

    for col in 0..tile_cols {
        let e_off = u64::from(col * 8);
        let o_off = u64::from(row_stride + col * 8);
        let ve = u64::from(col * 2);
        let vo = ve + 1;
        let mut bl0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bl0.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", ve),
                ("base_address", 1),
                ("vs0", 22),
                ("offset", 0),
                ("imm2", e_off),
            ],
        )?;
        out.push(bl0.finish_vec());

        let mut bl1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bl1.emit_inst(
            PxcInst::PxcVlLoad,
            15,
            &[
                ("dest", vo),
                ("base_address", 1),
                ("vs0", 22),
                ("offset", 0),
                ("imm2", o_off),
            ],
        )?;
        out.push(bl1.finish_vec());
    }
    push_nops_51(out, tpl, 2);

    for col in 0..tile_cols {
        let ve = u64::from(col * 2);
        let vo = ve + 1;
        let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bp.emit_inst(
            PxcInst::PxcVa0PackHalf,
            15,
            &[
                ("vx", ve),
                ("y_src", 0),
                ("y_src_vreg", vo),
                ("dest", 16 + u64::from(col)),
            ],
        )?;
        out.push(bp.finish_vec());
    }
    push_nops_51(out, tpl, 2);

    for col in 0..tile_cols {
        let mut bs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bs.emit_inst(
            PxcInst::PxcVsStore,
            15,
            &[
                ("source", 16 + u64::from(col)),
                ("base_address", 1),
                ("vs0", 23),
                ("offset", 0),
                ("imm2", u64::from(col * 8)),
            ],
        )?;
        out.push(bs.finish_vec());
    }

    emit_pxc_add_const_u32(out, tpl, 22, row_stride * 2)?;
    emit_pxc_add_const_u32(out, tpl, 23, row_stride)?;
    emit_pxc_loop_latch(out, tpl, 24, 25, 9, pk_pc)
}

/// Emits the general `128 × 128` `Pufferfish` (`v4`) hardware-looped contraction stage supporting
/// arbitrary `128`-aligned `(M, N, K)` shapes (`128×128`, `128×256`, `F32`, `BF16 -> F32`, etc.)
/// with authentic `done_with_gains_gsfn` + `8 × push_gains_packed` (reverse band order `56..=0`)
/// + `8 × matrix_multiply_packed` + `16 × pop_mxu_result` (`v16..v31`).
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn emit_pxc_general_128x128_stage_body(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
) -> LibTpuResult<()> {
    let k_tile_cols = st.inner_k.div_ceil(128).max(1);
    let n_tile_cols = st.cols_n.div_ceil(128).max(1);
    let in_rows_per_128 = (128 * st.in_elem_bytes).div_ceil(32).max(1);
    let out_rows_per_128 = if st.pack_output_bf16 { 8_u32 } else { 16_u32 };

    let split_m = st.rows_m >= 256 && ((st.rows_m / 2) % 128) == 0;
    let per_core_m = if split_m {
        (st.rows_m / 2).max(128)
    } else {
        st.rows_m.max(128)
    };
    {
        let mut beq = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        beq.emit_inst(
            PxcInst::PxcS0IntEq,
            15,
            &[("sx", 21), ("sy", 48), ("dest", 4)],
        )?;
        out.push(beq.finish_vec());
        push_nops_51(out, tpl, 2);
    }
    if split_m {
        let half_m_128 = per_core_m / 128;
        let lhs_half_units = half_m_128 * in_rows_per_128 * k_tile_cols * 8;
        let out_half_units = half_m_128 * out_rows_per_128 * n_tile_cols * 8;
        emit_pxc_set_const_u32(out, tpl, 22, lhs_half_units)?;
        emit_pxc_set_const_u32(out, tpl, 23, out_half_units)?;
        push_nops_51(out, tpl, 1);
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
        push_nops_51(out, tpl, 1);
    }

    for (s_dst, val) in [
        (14_u8, 0_u32),
        (15, 128),
        (16, 256),
        (17, k_tile_cols * 8),
        (18, n_tile_cols * 8),
        (19, 8),
    ] {
        emit_pxc_set_const_u32(out, tpl, s_dst, val)?;
    }

    let m_tiles = per_core_m.div_ceil(128).max(1);
    let n_tiles = n_tile_cols;
    let k_tiles = k_tile_cols;

    let a_units = ((in_rows_per_128 * 8).clamp(1, 65_535)) as u16;
    let b_units = ((in_rows_per_128 * 8).clamp(1, 65_535)) as u16;
    let c_units = ((out_rows_per_128 * 8).clamp(1, 65_535)) as u16;

    emit_pxc_set_const_u32(out, tpl, 24, in_rows_per_128 * k_tile_cols * 8)?;
    emit_pxc_set_const_u32(out, tpl, 25, out_rows_per_128 * n_tile_cols * 8)?;
    emit_pxc_set_const_u32(out, tpl, 26, 8)?;
    emit_pxc_set_const_u32(out, tpl, 27, 8)?;
    emit_pxc_set_const_u32(out, tpl, 29, 8)?;
    emit_pxc_set_const_u32(out, tpl, 30, in_rows_per_128 * n_tile_cols * 8)?;

    emit_pxc_set_const_u32(out, tpl, 3, 0)?;
    emit_pxc_set_const_u32(out, tpl, 4, m_tiles)?;
    {
        let mut bm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bm.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 0), ("sy", 48), ("dest", 5)])?;
        bm.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 2), ("sy", 48), ("dest", 6)])?;
        out.push(bm.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    let m_loop_pc = out.len();

    emit_pxc_set_const_u32(out, tpl, 7, 0)?;
    emit_pxc_set_const_u32(out, tpl, 8, n_tiles)?;
    {
        let mut bn = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bn.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 1), ("sy", 48), ("dest", 9)])?;
        bn.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 6), ("sy", 48), ("dest", 10)])?;
        out.push(bn.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    let n_loop_pc = out.len();

    // Zero all 16 `F32` accumulators (`v16..v31`)
    for r in 16..32_u64 {
        let mut bz = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bz.emit_inst(
            PxcInst::PxcVa0BitXor,
            15,
            &[("vx", r), ("y_src", 0), ("y_src_vreg", r), ("dest", r)],
        )?;
        out.push(bz.finish_vec());
    }

    emit_pxc_set_const_u32(out, tpl, 11, 0)?;
    emit_pxc_set_const_u32(out, tpl, 28, k_tiles)?;
    {
        let mut bk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bk.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 5), ("sy", 48), ("dest", 12)])?;
        bk.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 9), ("sy", 48), ("dest", 13)])?;
        out.push(bk.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    let k_loop_pc = out.len();

    let mut da = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    if k_tile_cols > 1 {
        da.emit_strided_dma_512b(12, 14, a_units, 53, 17, 19, 19, true)?;
    } else {
        da.emit_simple_dma_512b(12, 14, a_units, 53, true)?;
    }
    out.push(da.finish_vec());

    let mut db = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    if n_tile_cols > 1 {
        db.emit_strided_dma_512b(13, 15, b_units, 54, 18, 19, 19, true)?;
    } else {
        db.emit_simple_dma_512b(13, 15, b_units, 54, true)?;
    }
    out.push(db.finish_vec());

    emit_pxc_wait_and_reset_sync(out, tpl, 53, a_units, 15)?;
    emit_pxc_wait_and_reset_sync(out, tpl, 54, b_units, 15)?;

    if st.in_elem_bytes == 4 {
        // Pack `16` `F32` `B` VREGs (`128..256`) -> `8` `BF16` VREGs (`v0..v7`) in reverse order (`t = 7..=0`)
        // and `16` `F32` `A` VREGs (`0..128`) -> `8` `BF16` VREGs (`v8..v15`)
        for idx in 0..8_u64 {
            let t = 7 - idx;
            let mut bl0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bl0.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 14), ("offset", 0), ("imm2", 128 + t * 16)],
            )?;
            out.push(bl0.finish_vec());
            let mut bl1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bl1.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 15), ("offset", 0), ("imm2", 136 + t * 16)],
            )?;
            out.push(bl1.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut bp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            bp.emit_inst(
                PxcInst::PxcVa0PackHalf,
                15,
                &[("vx", 14), ("y_src", 0), ("y_src_vreg", 15), ("dest", idx)],
            )?;
            out.push(bp.finish_vec());
        }
        for idx in 0..8_u64 {
            let mut al0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            al0.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 14), ("offset", 0), ("imm2", idx * 16)],
            )?;
            out.push(al0.finish_vec());
            let mut al1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            al1.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 15), ("offset", 0), ("imm2", 8 + idx * 16)],
            )?;
            out.push(al1.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut ap = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            ap.emit_inst(
                PxcInst::PxcVa0PackHalf,
                15,
                &[("vx", 14), ("y_src", 0), ("y_src_vreg", 15), ("dest", 8 + idx)],
            )?;
            out.push(ap.finish_vec());
        }
    } else {
        // Load `8` `BF16` `B` VREGs in reverse band order (`184, 176, ..., 128` -> `v0..v7`)
        // and `8` `BF16` `A` VREGs (`0, 8, ..., 56` -> `v8..v15`)
        for r in 0..8_u64 {
            let mut vl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vl.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", r), ("offset", 0), ("imm2", 128 + (7 - r) * 8)],
            )?;
            out.push(vl.finish_vec());
        }
        for r in 0..8_u64 {
            let mut vl = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vl.emit_inst(
                PxcInst::PxcVlLoad,
                15,
                &[("dest", 8 + r), ("offset", 0), ("imm2", r * 8)],
            )?;
            out.push(vl.finish_vec());
        }
    }
    push_nops_51(out, tpl, 2);

    // Issue `done_with_gains_gsfn(mxu = 0)` + `8 × push_gains_packed(mxu = 0)` (`dt = 2`)
    {
        let mut bd = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        bd.emit_inst(
            PxcInst::PxcVe0DoneWithGainsGsfn,
            15,
            &[("mxu", 0), ("read_port", 0)],
        )?;
        out.push(bd.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    for r in 0..8_u64 {
        let mut gp = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        gp.emit_inst(
            PxcInst::PxcVe0PushGainsPacked,
            15,
            &[("mxu", 0), ("read_port", 0), ("v0_x", r)],
        )?;
        out.push(gp.finish_vec());
        push_nops_51(out, tpl, 1);
    }
    push_nops_51(out, tpl, 6);

    // Push `8` `A` VREGs (`v8..v15`) through `MXU 0` and pop `16` `F32` result VREGs into `v16..v31`
    for r in 0..8_u64 {
        let mut mm = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        mm.emit_inst(
            PxcInst::PxcVe0MatmulPacked,
            15,
            &[("mxu", 0), ("read_port", 0), ("v0_x", 8 + r)],
        )?;
        out.push(mm.finish_vec());
    }
    push_nops_51(out, tpl, 4);

    for r in 0..8_u64 {
        let v_e = 16 + r * 2;
        let v_o = v_e + 1;
        let mut pp0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        pp0.emit_inst(
            PxcInst::PxcVr0PopMxu,
            15,
            &[("mrf_number", 0), ("dest", 0), ("v0_dest", 0)],
        )?;
        out.push(pp0.finish_vec());
        let mut pp1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        pp1.emit_inst(
            PxcInst::PxcVr0PopMxu,
            15,
            &[("mrf_number", 0), ("dest", 0), ("v0_dest", 1)],
        )?;
        out.push(pp1.finish_vec());
        push_nops_51(out, tpl, 1);

        let mut a0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        a0.emit_inst(
            PxcInst::PxcVa1FpAdd,
            15,
            &[("vx", v_e), ("y_src", 0), ("y_src_vreg", 0), ("dest", v_e)],
        )?;
        out.push(a0.finish_vec());
        let mut a1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        a1.emit_inst(
            PxcInst::PxcVa1FpAdd,
            15,
            &[("vx", v_o), ("y_src", 0), ("y_src_vreg", 1), ("dest", v_o)],
        )?;
        out.push(a1.finish_vec());
    }

    {
        let mut adv_k = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        adv_k.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 12), ("sy", 29), ("dest", 12)])?;
        adv_k.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 13), ("sy", 30), ("dest", 13)])?;
        out.push(adv_k.finish_vec());
    }
    emit_pxc_loop_latch(out, tpl, 11, 28, 1, k_loop_pc)?;

    for r in 0..8_u64 {
        let v_e = 16 + r * 2;
        let v_o = v_e + 1;
        if st.pack_output_bf16 {
            let mut pk = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            pk.emit_inst(
                PxcInst::PxcVa0PackHalf,
                15,
                &[("vx", v_e), ("y_src", 0), ("y_src_vreg", v_o), ("dest", r)],
            )?;
            out.push(pk.finish_vec());
            push_nops_51(out, tpl, 2);
            let mut vs = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vs.emit_inst(
                PxcInst::PxcVsStore,
                15,
                &[("source", r), ("offset", 0), ("imm2", 256 + r * 8)],
            )?;
            out.push(vs.finish_vec());
        } else {
            let mut vs0 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vs0.emit_inst(
                PxcInst::PxcVsStore,
                15,
                &[("source", v_e), ("offset", 0), ("imm2", 256 + r * 16)],
            )?;
            out.push(vs0.finish_vec());
            let mut vs1 = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
            vs1.emit_inst(
                PxcInst::PxcVsStore,
                15,
                &[("source", v_o), ("offset", 0), ("imm2", 264 + r * 16)],
            )?;
            out.push(vs1.finish_vec());
        }
    }
    push_nops_51(out, tpl, 2);

    let mut dc = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
    if n_tile_cols > 1 {
        dc.emit_strided_dma_512b(16, 10, c_units, 55, 19, 18, 19, false)?;
    } else {
        dc.emit_simple_dma_512b(16, 10, c_units, 55, false)?;
    }
    if !split_m {
        write_bitruns_u64(&mut dc.bytes, pxc_slot_pred_runs(PxcSlot::PxcScalar0), 4);
    }
    out.push(dc.finish_vec());

    let wait_pred = if split_m { 15_u8 } else { 4_u8 };
    emit_pxc_wait_and_reset_sync(out, tpl, 55, c_units, wait_pred)?;

    {
        let mut adv_n = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        adv_n.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 9), ("sy", 26), ("dest", 9)])?;
        adv_n.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 10), ("sy", 27), ("dest", 10)])?;
        out.push(adv_n.finish_vec());
    }
    emit_pxc_loop_latch(out, tpl, 7, 8, 2, n_loop_pc)?;

    {
        let mut adv_m = PxcBundleBuilder51::new_nop(tpl.nop_bundle);
        adv_m.emit_inst(PxcInst::PxcS0IntAdd, 15, &[("sx", 5), ("sy", 24), ("dest", 5)])?;
        adv_m.emit_inst(PxcInst::PxcS1IntAdd, 15, &[("sx", 6), ("sy", 25), ("dest", 6)])?;
        out.push(adv_m.finish_vec());
    }
    emit_pxc_loop_latch(out, tpl, 3, 4, 3, m_loop_pc)
}
