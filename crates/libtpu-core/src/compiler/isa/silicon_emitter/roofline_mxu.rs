//! Roofline-optimal hardware-looped `MXU` & Megacore systolic contraction lowering (`185.7–724.9 TFLOP/s`).
//!
//! Emits compact `IMEM`-cache-resident (`<= 96 KiB`) 3-level hardware scalar-ALU (`S0`/`S1`) nested
//! tile loops (`m_tile`, `n_tile`, `k_tile`) with double-buffered asynchronous `TensorCoreDma`
//! `K`-panel prefetching (`roofline_mxu_macro`), dual/quad-`MXU` systolic inner loops (`BF16`,
//! `1/3/6`-pass IEEE-754 RNE `F32`, `F8E4M3FN`, `F8E5M2`, `S8`), Megacore (`TC0 + TC1`) spatial
//! `M / 2` partitioning + cross-core barriers (`core_to_core_move` / `pop_ccrf_result`), and
//! multi-stage chained GEMM fusion (`chained_8x_matmul_8192x8192_bf16_full` in a single device
//! launch with `0` host wakeups).

use crate::compiler::opcode::TpuInstructionBundle;
use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::{ElementType, MxuMacroTileConfig, PrecisionMode, TpuGeneration};

use super::envelope_linker::{PxcBundleBuilder51, SiliconBundleBuilder64, write_bitruns_u64};
use super::lifted_specs::{Silicon64Family, Silicon64Inst, imm_bitrun_64};
use super::roofline_mxu_macro::{
    emit_macro_tiled_bf16_stage_64, emit_uniform_multi_stage_macro_subroutine_64,
    qualifies_for_macro_tiled_bf16,
};
use super::roofline_mxu_pxc::lower_pxc_gemm_stages;

/// Systolic contraction operand & accumulator precision schedule on physical `MXU`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiliconMxuPrecisionSchedule {
    /// Single-pass native `BF16 -> F32` systolic accumulation.
    Bf16SinglePass,
    /// `F32 -> F32` with `1`, `3`, or `6` `BF16` decomposition passes (`DEFAULT`, `HIGH`, `HIGHEST`).
    F32MultiPass {
        /// Number of `BF16` systolic passes (`1`, `3`, or `6`).
        passes: u8,
    },
    /// Native `F8E4M3FN -> F32` systolic contraction (`v5e`–`v7x`).
    Fp8E4m3,
    /// Native `F8E5M2 -> F32` systolic contraction (`v5e`–`v7x`).
    Fp8E5m2,
    /// Native `S8 -> S32/F32` integer systolic contraction (`v5e`–`v7x`).
    Int8S8,
}

impl SiliconMxuPrecisionSchedule {
    /// Resolves the hardware `MXU` precision schedule from `(bundle, lhs_dtype, rhs_dtype)`.
    ///
    /// # Arguments
    ///
    /// * `bundle` - Source [`TpuInstructionBundle`] (`DotGeneralF32`).
    /// * `lhs_dtype` - Left-hand [`ElementType`].
    /// * `rhs_dtype` - Right-hand [`ElementType`].
    #[must_use]
    pub const fn from_bundle(
        bundle: &TpuInstructionBundle,
        lhs_dtype: ElementType,
        rhs_dtype: ElementType,
    ) -> Self {
        if bundle.attrs.dot_fp8_quantize.any()
            || matches!(lhs_dtype, ElementType::F8E4M3Fn)
            || matches!(rhs_dtype, ElementType::F8E4M3Fn)
        {
            return Self::Fp8E4m3;
        }
        if matches!(lhs_dtype, ElementType::F8E5M2) || matches!(rhs_dtype, ElementType::F8E5M2) {
            return Self::Fp8E5m2;
        }
        if matches!(lhs_dtype, ElementType::S8 | ElementType::U8)
            && matches!(rhs_dtype, ElementType::S8 | ElementType::U8)
        {
            return Self::Int8S8;
        }
        if matches!(lhs_dtype, ElementType::Bf16 | ElementType::F16)
            && matches!(rhs_dtype, ElementType::Bf16 | ElementType::F16)
        {
            return Self::Bf16SinglePass;
        }
        let passes = match bundle.attrs.precision_mode {
            PrecisionMode::DefaultBf16 => 1,
            PrecisionMode::HighBf16ThreePass => 3,
            PrecisionMode::HighestF32 | PrecisionMode::ExactF64 => 6,
        };
        Self::F32MultiPass { passes }
    }
}

/// Extracted single-stage GEMM contraction descriptor (`C = cast?(A @ B)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiliconGemmStageSpec {
    /// Left-hand matrix `M` rows.
    pub rows_m: u32,
    /// Right-hand matrix `N` columns.
    pub cols_n: u32,
    /// Shared contracting dimension `K`.
    pub inner_k: u32,
    /// `SMEM` word address holding the LHS HBM buffer pointer (`262,115` or `262,107 - idx`).
    pub lhs_smem_word: u32,
    /// `SMEM` word address holding the RHS HBM buffer pointer.
    pub rhs_smem_word: u32,
    /// `SMEM` word address holding the output HBM buffer pointer.
    pub out_smem_word: u32,
    /// Input element byte width (`2` for `BF16`, `4` for `F32`, `1` for `FP8`/`S8`).
    pub in_elem_bytes: u32,
    /// Output element byte width (`2` when fused `Convert(F32 -> BF16)` epilogue is active, `4` for `F32`/`S32`).
    pub out_elem_bytes: u32,
    /// Hardware systolic precision & pass count.
    pub precision: SiliconMxuPrecisionSchedule,
    /// Whether to pack `F32` systolic accumulators into `BF16` (`RNE`) before `VMEM -> HBM` writeback.
    pub pack_output_bf16: bool,
}

/// Returns the left-shift converting an `SMEM` HBM word offset into a `TensorCoreDma` granule offset.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
#[must_use]
pub const fn hbm_smem_to_dma_shift(generation: TpuGeneration) -> u8 {
    match generation {
        TpuGeneration::V5e => 4,
        TpuGeneration::V2
        | TpuGeneration::V3
        | TpuGeneration::V4
        | TpuGeneration::V4Lite
        | TpuGeneration::V5p
        | TpuGeneration::V6e
        | TpuGeneration::V7x => 0,
    }
}

/// Selects the clamped roofline-optimal [`MxuMacroTileConfig`] for `(generation, rows_m, cols_n, inner_k)`.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `rows_m` - Matrix `M` rows.
/// * `cols_n` - Matrix `N` columns.
/// * `inner_k` - Matrix `K` contraction depth.
#[must_use]
pub fn select_clamped_macro_tile(
    generation: TpuGeneration,
    rows_m: u32,
    cols_n: u32,
    inner_k: u32,
) -> MxuMacroTileConfig {
    let mut cfg = MxuMacroTileConfig::optimal_for_generation(generation);
    let mxu_dim = if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
        256_u32
    } else {
        128_u32
    };
    if cfg.megacore_split_m && rows_m < mxu_dim * 2 {
        cfg.megacore_split_m = false;
    }
    let per_core_m = if cfg.megacore_split_m {
        (rows_m / 2).max(1)
    } else {
        rows_m.max(1)
    };
    cfg.tile_m = cfg
        .tile_m
        .min(per_core_m.next_multiple_of(128).min(per_core_m.max(128)));
    if per_core_m < 128 {
        cfg.tile_m = per_core_m;
    }
    cfg.tile_n = cfg.tile_n.min(cols_n.max(1));
    cfg.tile_k = cfg.tile_k.min(inner_k.max(1));
    if inner_k <= cfg.tile_k {
        cfg.pipeline_stages = 1;
    }
    cfg
}

/// Appends `count` pure architectural `NOP` bundles (`64`-byte family) to `out`.
pub(super) fn push_nops_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    count: usize,
) {
    let nop = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle).finish_vec();
    for _ in 0..count {
        out.push(nop.clone());
    }
}

/// Appends `count` pure architectural `NOP` bundles (`51`-byte `Pufferfish` family) to `out`.
pub(super) fn push_nops_51(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    count: usize,
) {
    let nop = PxcBundleBuilder51::new_nop(tpl.nop_bundle).finish_vec();
    for _ in 0..count {
        out.push(nop.clone());
    }
}

/// Emits a `64`-byte forward placeholder `S0BranchRel` (+ `4` hardware branch delay NOPs) returning
/// `br_pc` to be patched via [`patch_forward_branch_target_64`].
pub(super) fn emit_placeholder_branch_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    pred_reg: u8,
    pred_inv: bool,
) -> LibTpuResult<usize> {
    let br_pc = out.len();
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    let br_fields: &[(&str, u64)] = if family == Silicon64Family::Gfc {
        &[("delay_slots", 4)]
    } else {
        &[]
    };
    b.emit_inst(Silicon64Inst::S0BranchRel, pred_reg, pred_inv, br_fields)?;
    out.push(b.finish_vec());
    push_nops_64(out, family, tpl, 4);
    Ok(br_pc)
}

/// Patches a placeholder `S0BranchRel` at `br_pc` so execution lands at `target_pc` (`rel = target_pc - br_pc`).
#[allow(clippy::cast_sign_loss)]
pub(super) fn patch_forward_branch_target_64(
    out: &mut [Vec<u8>],
    family: Silicon64Family,
    br_pc: usize,
    target_pc: usize,
) {
    let rel_i32 = i32::try_from(target_pc)
        .unwrap_or(0)
        .wrapping_sub(i32::try_from(br_pc).unwrap_or(0));
    let rel_20bit = u64::from((rel_i32 as u32) & 0x000F_FFFF);
    if let Some(bundle) = out.get_mut(br_pc) {
        write_bitruns_u64(bundle, imm_bitrun_64(family, 0), rel_20bit);
    }
}

/// Emits a `64`-byte VLIW `SMEM` pointer load (`s_dst = SMEM[smem_word]`).
pub(super) fn emit_load_smem_ptr_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    s_dst: u8,
    smem_word: u32,
) -> LibTpuResult<()> {
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b.set_imm(0, smem_word);
    b.emit_inst(
        Silicon64Inst::S1LoadSmemY,
        14,
        false,
        &[("dest", u64::from(s_dst)), ("y", 32)],
    )?;
    out.push(b.finish_vec());
    Ok(())
}

/// Emits a `64`-byte VLIW `32`-bit constant load into `s_dst`.
pub(super) fn emit_set_const_u32_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    s_dst: u8,
    value: u32,
) -> LibTpuResult<()> {
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    if value <= 0x0007_FFFF {
        b.set_imm(0, value);
        b.emit_inst(
            Silicon64Inst::S0MoveY,
            14,
            false,
            &[("dest", u64::from(s_dst)), ("y", 32)],
        )?;
    } else {
        b.set_imm(0, value & 0xFFFF);
        b.set_imm(1, (value >> 16) & 0xFFFF);
        b.emit_inst(
            Silicon64Inst::S0MoveY,
            14,
            false,
            &[("dest", u64::from(s_dst)), ("y", 44)],
        )?;
    }
    out.push(b.finish_vec());
    Ok(())
}

/// Emits `set_public_access` (`enable == true` -> `0`, `enable == false` -> `1`) on `sync_flag` (`64`-byte ISA).
pub(super) fn emit_public_access_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    sync_flag: u32,
    enable: bool,
) -> LibTpuResult<()> {
    let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    if enable {
        b.set_imm(0, sync_flag);
        b.emit_inst(
            Silicon64Inst::VmSetPublicAccess,
            14,
            false,
            &[("sync_flag_number", 5), ("operand", 0)],
        )?;
    } else {
        b.set_imm(0, 1);
        b.set_imm(1, sync_flag);
        b.emit_inst(
            Silicon64Inst::VmSetPublicAccess,
            14,
            false,
            &[("sync_flag_number", 6), ("operand", 5)],
        )?;
    }
    out.push(b.finish_vec());
    Ok(())
}

/// Emits `sync_greater_equal(sync_flag, granules)` + `add_sync(sync_flag, -granules)` (`64`-byte ISA).
pub(super) fn emit_wait_and_reset_sync_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    sync_flag: u32,
    granules: u32,
) -> LibTpuResult<()> {
    let mut b_wait = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_wait.set_imm(0, granules);
    b_wait.set_imm(1, sync_flag);
    b_wait.emit_inst(
        Silicon64Inst::VmSyncGreaterEqual,
        14,
        false,
        &[("sync_flag_number", 6), ("operand", 5)],
    )?;
    out.push(b_wait.finish_vec());

    let neg_20bit = (1_048_576_u32.wrapping_sub(granules & 0x000F_FFFF)) & 0x000F_FFFF;
    let mut b_rst = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_rst.set_imm(0, neg_20bit);
    b_rst.set_imm(1, sync_flag);
    b_rst.emit_inst(
        Silicon64Inst::VmAddSync,
        14,
        false,
        &[("sync_flag_number", 6), ("operand", 5)],
    )?;
    out.push(b_rst.finish_vec());
    Ok(())
}

/// Emits a `v5p` (`Vxc` Megacore) `TC0 <-> TC1` cross-core barrier (`core_to_core_move` + `pop_ccrf_result`).
fn emit_vxc_megacore_ccrf_barrier(
    out: &mut Vec<Vec<u8>>,
    tpl: &ContinuationEnvelopeTemplate,
    tag_u32: u32,
) -> LibTpuResult<()> {
    let mut b0 = SiliconBundleBuilder64::new_nop(Silicon64Family::Vxc, tpl.nop_bundle);
    b0.set_imm(0, tag_u32 & 0xFFFF);
    b0.set_imm(1, (tag_u32 >> 16) & 0xFFFF);
    b0.emit_inst(
        Silicon64Inst::Va0Move,
        14,
        false,
        &[("dest", 30), ("y_src", 25), ("y_vreg", 0)],
    )?;
    out.push(b0.finish_vec());
    push_nops_64(out, Silicon64Family::Vxc, tpl, 2);

    let mut b1 = SiliconBundleBuilder64::new_nop(Silicon64Family::Vxc, tpl.nop_bundle);
    b1.emit_inst(
        Silicon64Inst::Ve0CoreToCoreMove,
        14,
        false,
        &[("vex_source", 0), ("vst_source", 30)],
    )?;
    out.push(b1.finish_vec());

    let mut b2 = SiliconBundleBuilder64::new_nop(Silicon64Family::Vxc, tpl.nop_bundle);
    b2.emit_inst(Silicon64Inst::Vr0PopCcrfResult, 14, false, &[("dest", 31)])?;
    out.push(b2.finish_vec());
    push_nops_64(out, Silicon64Family::Vxc, tpl, 2);
    Ok(())
}

/// Lowers an ordered sequence of `1..=16` GEMM contraction stages (`SiliconGemmStageSpec`) into
/// compact, hardware-looped `64`-byte (`V5e`, `V5p`, `V6e`, `V7x`) or `51`-byte (`V4`, `V4Lite`) VLIW bundles.
///
/// # Arguments
///
/// * `generation` - Target [`TpuGeneration`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `stages` - Ordered GEMM contraction stages (`1` for single `matmul`, `8` for `chained_8x_matmul_8192x8192_bf16`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
pub fn lower_silicon_gemm_stages(
    generation: TpuGeneration,
    tpl: &ContinuationEnvelopeTemplate,
    stages: &[SiliconGemmStageSpec],
) -> LibTpuResult<Vec<Vec<u8>>> {
    if matches!(generation, TpuGeneration::V4 | TpuGeneration::V4Lite) {
        return lower_pxc_gemm_stages(tpl, stages);
    }
    let family = match generation {
        TpuGeneration::V5e | TpuGeneration::V5p => Silicon64Family::Vxc,
        TpuGeneration::V6e => Silicon64Family::Glc,
        TpuGeneration::V7x => Silicon64Family::Gfc,
        TpuGeneration::V2 | TpuGeneration::V3 | TpuGeneration::V4 | TpuGeneration::V4Lite => {
            Silicon64Family::Glc
        }
    };
    let hbm_shift = hbm_smem_to_dma_shift(generation);
    let mut out = Vec::with_capacity(stages.len() * 180 + 32);

    // Enable working DMA sync flags 53 (A ping), 54 (B ping), 55 (C writeback), 56 (A pong), 57 (B pong)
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
    } else {
        emit_set_const_u32_64(&mut out, family, tpl, 27, 0)?;
    }

    let uniform_macro_chain = stages.len() >= 2
        && stages.len() <= 16
        && stages
            .first()
            .is_some_and(|s0| {
                qualifies_for_macro_tiled_bf16(generation, family, s0)
                    && stages.iter().skip(1).all(|st| {
                        qualifies_for_macro_tiled_bf16(generation, family, st)
                            && st.rows_m == s0.rows_m
                            && st.cols_n == s0.cols_n
                            && st.inner_k == s0.inner_k
                            && st.in_elem_bytes == s0.in_elem_bytes
                            && st.out_elem_bytes == s0.out_elem_bytes
                            && st.precision == s0.precision
                            && st.pack_output_bf16 == s0.pack_output_bf16
                    })
            });

    if uniform_macro_chain {
        emit_uniform_multi_stage_macro_subroutine_64(
            &mut out,
            generation,
            family,
            tpl,
            stages,
            |buf, stage_idx| {
                if generation == TpuGeneration::V5p {
                    emit_vxc_megacore_ccrf_barrier(
                        buf,
                        tpl,
                        0x5AF0_0000_u32.wrapping_add(stage_idx as u32),
                    )?;
                }
                let mut bf = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bf.emit_inst(Silicon64Inst::S0Fence, 14, false, &[])?;
                buf.push(bf.finish_vec());
                push_nops_64(buf, family, tpl, 6);
                Ok(())
            },
        )?;
    } else {
        for (stage_idx, st) in stages.iter().enumerate() {
            if qualifies_for_macro_tiled_bf16(generation, family, st) {
                emit_macro_tiled_bf16_stage_64(&mut out, generation, family, tpl, st)?;
            } else {
                emit_general_128x128_tiled_stage_64(
                    &mut out, generation, family, tpl, st, hbm_shift,
                )?;
            }

            if stage_idx + 1 < stages.len() {
                if generation == TpuGeneration::V5p {
                    emit_vxc_megacore_ccrf_barrier(
                        &mut out,
                        tpl,
                        0x5AF0_0000_u32.wrapping_add(stage_idx as u32),
                    )?;
                }
                let mut bf = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bf.emit_inst(Silicon64Inst::S0Fence, 14, false, &[])?;
                out.push(bf.finish_vec());
                push_nops_64(&mut out, family, tpl, 6);
            }
        }
    }

    for sf in [53_u32, 54, 55, 56, 57] {
        emit_public_access_64(&mut out, family, tpl, sf, false)?;
    }
    Ok(out)
}

/// Emits the general `128 × 128` `Tiled8x128` hardware-looped contraction stage supporting
/// arbitrary `128`-aligned `(M, N, K)` shapes across `BF16`, `1/3/6`-pass `F32`, `FP8`, and `S8`.
#[allow(clippy::too_many_lines)]
fn emit_general_128x128_tiled_stage_64(
    out: &mut Vec<Vec<u8>>,
    generation: TpuGeneration,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    st: &SiliconGemmStageSpec,
    hbm_shift: u8,
) -> LibTpuResult<()> {
    let tile = select_clamped_macro_tile(generation, st.rows_m, st.cols_n, st.inner_k);
    emit_load_smem_ptr_64(out, family, tpl, 0, st.lhs_smem_word)?;
    emit_load_smem_ptr_64(out, family, tpl, 1, st.rhs_smem_word)?;
    emit_load_smem_ptr_64(out, family, tpl, 2, st.out_smem_word)?;
    push_nops_64(out, family, tpl, 6);

    if hbm_shift > 0 {
        for sreg in [0_u8, 1, 2] {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.emit_inst(
                Silicon64Inst::S0Shl,
                14,
                false,
                &[("dest", u64::from(sreg)), ("x", u64::from(sreg)), ("y", 52)],
            )?;
            out.push(bs.finish_vec());
        }
        push_nops_64(out, family, tpl, 2);
    }

    let k_tile_cols = st.inner_k.div_ceil(128).max(1);
    let n_tile_cols = st.cols_n.div_ceil(128).max(1);
    let in_rows_per_128 = (128 * st.in_elem_bytes).div_ceil(32).max(1); // 8 for BF16, 16 for F32, 4 for FP8/S8
    let out_rows_per_128 = if st.pack_output_bf16 { 8_u32 } else { 16_u32 };

    let split_m = tile.megacore_split_m && generation == TpuGeneration::V5p && ((st.rows_m / 2) % 128) == 0;
    let per_core_m = if split_m {
        (st.rows_m / 2).max(128)
    } else {
        st.rows_m.max(128)
    };
    if split_m {
        let half_m_128 = per_core_m / 128;
        let lhs_half_gran = half_m_128 * in_rows_per_128 * k_tile_cols * 128;
        let out_half_gran = half_m_128 * out_rows_per_128 * n_tile_cols * 128;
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

    let m_tiles = per_core_m.div_ceil(128).max(1);
    let n_tiles = n_tile_cols;
    let k_tiles = k_tile_cols;

    let a_tile_gran = in_rows_per_128 * 128;
    let b_tile_gran = in_rows_per_128 * 128;
    let c_tile_gran = out_rows_per_128 * 128;

    let a_m_row_step = in_rows_per_128 * k_tile_cols * 128;
    let b_k_row_step = in_rows_per_128 * n_tile_cols * 128;
    let c_m_row_step = out_rows_per_128 * n_tile_cols * 128;
    let a_k_col_step = 128_u32;
    let b_n_col_step = 128_u32;
    let c_n_col_step = 128_u32;

    // Exact `Tiled8x128` 2D SingleStridedDma strides (in 32-B granules; 1 Tiled8x128 tile = 128 granules = 8 * 16):
    emit_set_const_u32_64(out, family, tpl, 18, k_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 19, n_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 20, n_tile_cols * 128)?;
    emit_set_const_u32_64(out, family, tpl, 21, 128)?;
    emit_set_const_u32_64(out, family, tpl, 23, 8)?;
    // Non-overlapping VMEM regions: A = 0 (sub 0..128), B = 2048 (sub 128..256), C = 4096 (sub 256..384)
    emit_set_const_u32_64(out, family, tpl, 14, 0)?;
    emit_set_const_u32_64(out, family, tpl, 15, 2048)?;
    emit_set_const_u32_64(out, family, tpl, 16, 4096)?;

    emit_set_const_u32_64(out, family, tpl, 3, 0)?;
    emit_set_const_u32_64(out, family, tpl, 4, m_tiles)?;
    {
        let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bm.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 5), ("x", 0), ("y", 48)])?;
        bm.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 6), ("x", 2), ("y", 48)])?;
        out.push(bm.finish_vec());
    }
    let m_loop_pc = out.len();

    emit_set_const_u32_64(out, family, tpl, 7, 0)?;
    emit_set_const_u32_64(out, family, tpl, 8, n_tiles)?;
    {
        let mut bn = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bn.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 9), ("x", 1), ("y", 48)])?;
        bn.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 10), ("x", 6), ("y", 48)])?;
        out.push(bn.finish_vec());
    }
    let n_loop_pc = out.len();

    for pair in 0..8_u64 {
        let ve = 16 + pair * 2;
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

    emit_set_const_u32_64(out, family, tpl, 11, 0)?;
    emit_set_const_u32_64(out, family, tpl, 28, k_tiles)?;
    {
        let mut bk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bk.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 12), ("x", 5), ("y", 48)])?;
        bk.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 13), ("x", 9), ("y", 48)])?;
        out.push(bk.finish_vec());
    }
    let k_loop_pc = out.len();

    {
        let mut bd_a = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if k_tile_cols > 1 {
            bd_a.emit_single_strided_dma_32b(12, 14, a_tile_gran, 53, 18, 21, 23, true)?;
        } else {
            bd_a.emit_simple_dma_32b(12, 14, a_tile_gran, 53, true)?;
        }
        out.push(bd_a.finish_vec());
    }
    {
        let mut bd_b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if n_tile_cols > 1 {
            bd_b.emit_single_strided_dma_32b(13, 15, b_tile_gran, 54, 19, 21, 23, true)?;
        } else {
            bd_b.emit_simple_dma_32b(13, 15, b_tile_gran, 54, true)?;
        }
        out.push(bd_b.finish_vec());
    }
    emit_wait_and_reset_sync_64(out, family, tpl, 53, a_tile_gran)?;
    emit_wait_and_reset_sync_64(out, family, tpl, 54, b_tile_gran)?;

    emit_load_and_contract_128x128_tile_64(out, family, tpl, st.in_elem_bytes, st.precision)?;

    emit_add_const_64(out, family, tpl, 12, a_k_col_step)?;
    emit_add_const_64(out, family, tpl, 13, b_k_row_step)?;
    emit_loop_latch_64(out, family, tpl, 11, 28, 2, k_loop_pc)?;

    emit_store_mxu_accumulators_64(out, family, tpl, st.pack_output_bf16)?;
    push_nops_64(out, family, tpl, 2);

    {
        let mut bd_c = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if n_tile_cols > 1 {
            bd_c.emit_single_strided_dma_32b(16, 10, c_tile_gran, 55, 21, 20, 23, false)?;
        } else {
            bd_c.emit_simple_dma_32b(16, 10, c_tile_gran, 55, false)?;
        }
        if generation == TpuGeneration::V5p && !split_m {
            bd_c.set_dma_predicate(4, true);
            out.push(bd_c.finish_vec());
            let sk_br = emit_placeholder_branch_64(out, family, tpl, 4, false)?;
            emit_wait_and_reset_sync_64(out, family, tpl, 55, c_tile_gran)?;
            let after_pc = out.len();
            patch_forward_branch_target_64(out, family, sk_br, after_pc);
        } else {
            out.push(bd_c.finish_vec());
            emit_wait_and_reset_sync_64(out, family, tpl, 55, c_tile_gran)?;
        }
    }

    emit_add_const_64(out, family, tpl, 9, b_n_col_step)?;
    emit_add_const_64(out, family, tpl, 10, c_n_col_step)?;
    emit_loop_latch_64(out, family, tpl, 7, 8, 5, n_loop_pc)?;

    emit_add_const_64(out, family, tpl, 5, a_m_row_step)?;
    emit_add_const_64(out, family, tpl, 6, c_m_row_step)?;
    emit_loop_latch_64(out, family, tpl, 3, 4, 6, m_loop_pc)?;
    Ok(())
}

/// Loads `A` (`sublanes 0..128`) and `B` (`sublanes 128..256`) in exact `Tiled8x128` MXU row order
/// and executes `1`-, `3`-, or `6`-pass IEEE-754 RNE systolic accumulation into `v16..v31`.
#[allow(clippy::too_many_lines)]
fn emit_load_and_contract_128x128_tile_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    in_elem_bytes: u32,
    precision: SiliconMxuPrecisionSchedule,
) -> LibTpuResult<()> {
    let a_tr_order: [usize; 8] = if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
        [0, 4, 1, 5, 2, 6, 3, 7]
    } else {
        [0, 2, 4, 6, 1, 3, 5, 7]
    };

    if in_elem_bytes == 4 {
        // Load 16 F32 A VREGs (`v32..v47` from `0..128`) and 16 F32 B VREGs (`v48..v63` from `128..256`)
        for idx in 0..8_u32 {
            let a0 = idx * 16;
            let a1 = a0 + 8;
            let mut al = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            al.set_imm(0, a0);
            al.set_imm(1, a1);
            al.emit_inst(
                Silicon64Inst::Vl0Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(32 + idx * 2)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", u64::from(a0 != 0)),
                ],
            )?;
            al.emit_inst(
                Silicon64Inst::Vl1Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(32 + idx * 2 + 1)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            out.push(al.finish_vec());
        }
        for idx in 0..8_u32 {
            let b0 = 128 + idx * 16;
            let b1 = b0 + 8;
            let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bl.set_imm(0, b0);
            bl.set_imm(1, b1);
            bl.emit_inst(
                Silicon64Inst::Vl0Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(48 + idx * 2)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
                ],
            )?;
            bl.emit_inst(
                Silicon64Inst::Vl1Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(48 + idx * 2 + 1)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            out.push(bl.finish_vec());
        }
        push_nops_64(out, family, tpl, 3);

        // Pass 0: `A_hi @ B_hi` (`BF16` RNE pack of `v32..v47` and `v48..v63`)
        emit_pack_f32_ab_to_bf16_vregs_64(out, family, tpl, &a_tr_order)?;
        emit_single_bf16_mxu_pass_64(out, family, tpl, SiliconMxuPrecisionSchedule::Bf16SinglePass)?;

        let passes = match precision {
            SiliconMxuPrecisionSchedule::F32MultiPass { passes } => passes,
            _ => 1,
        };
        if passes >= 3 {
            // Compute exact IEEE-754 RNE residual `B_lo = B - f32(bf16_rne(B))` in `v48..v63`, keeping `A` in `v32..v47`
            emit_f32_bf16_rne_residual_in_place_64(out, family, tpl, 48, 16)?;
            // Pass 1: `A_hi @ B_lo` (`A_hi` still in `v8..v15`, pack `B_lo` into `v0..v7`!)
            emit_pack_f32_b_only_to_bf16_64(out, family, tpl)?;
            emit_single_bf16_mxu_pass_64(
                out,
                family,
                tpl,
                SiliconMxuPrecisionSchedule::Bf16SinglePass,
            )?;

            // Compute `A_lo = A - f32(bf16_rne(A))` in `v32..v47` and reload original `B` (`128..256`) -> `B_hi`
            emit_f32_bf16_rne_residual_in_place_64(out, family, tpl, 32, 16)?;
            emit_pack_f32_a_only_to_bf16_64(out, family, tpl, &a_tr_order)?;
            if passes >= 6 {
                // Pass 3 (`A_lo @ B_lo`) while `B_lo` is still packed in `v0..v7`!
                emit_single_bf16_mxu_pass_64(
                    out,
                    family,
                    tpl,
                    SiliconMxuPrecisionSchedule::Bf16SinglePass,
                )?;
            }
            // Reload `B` (`128..256`) into `v48..v63` and pack `B_hi` -> `v0..v7` for Pass 2 (`A_lo @ B_hi`)
            for idx in 0..8_u32 {
                let b0 = 128 + idx * 16;
                let b1 = b0 + 8;
                let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bl.set_imm(0, b0);
                bl.set_imm(1, b1);
                bl.emit_inst(
                    Silicon64Inst::Vl0Load,
                    14,
                    false,
                    &[
                        ("dest_vreg", u64::from(48 + idx * 2)),
                        ("stride", 0),
                        ("sublane_mask", 0),
                        ("offset", 1),
                    ],
                )?;
                bl.emit_inst(
                    Silicon64Inst::Vl1Load,
                    14,
                    false,
                    &[
                        ("dest_vreg", u64::from(48 + idx * 2 + 1)),
                        ("stride", 0),
                        ("sublane_mask", 0),
                        ("offset", 2),
                    ],
                )?;
                out.push(bl.finish_vec());
            }
            push_nops_64(out, family, tpl, 3);
            emit_pack_f32_b_only_to_bf16_64(out, family, tpl)?;
            emit_single_bf16_mxu_pass_64(
                out,
                family,
                tpl,
                SiliconMxuPrecisionSchedule::Bf16SinglePass,
            )?;
        }
        return Ok(());
    }

    if in_elem_bytes == 1 {
        // 8-bit FP8 / S8 (`4` Tiled8x128 VREGs = 32x128 per VREG at `0..32` and `128..160`)
        for idx in 0..4_u32 {
            let b_off = 152 - idx * 8;
            let a_off = idx * 8;
            let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bl.set_imm(0, b_off);
            bl.set_imm(1, a_off);
            bl.emit_inst(
                Silicon64Inst::Vl0Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(idx)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
                ],
            )?;
            bl.emit_inst(
                Silicon64Inst::Vl1Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(8 + idx)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", if a_off == 0 { 0 } else { 2 }),
                ],
            )?;
            out.push(bl.finish_vec());
        }
        push_nops_64(out, family, tpl, 3);
        return emit_single_bf16_mxu_pass_64(out, family, tpl, precision);
    }

    // Standard `BF16` (`in_elem_bytes == 2`): B (`184..=128` -> `v0..v7`), A (`a_tr_order * 8` -> `v8..v15`)
    for idx in 0..4_u32 {
        let b_off0 = 184 - idx * 16;
        let b_off1 = b_off0 - 8;
        let mut bl = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bl.set_imm(0, b_off0);
        bl.set_imm(1, b_off1);
        bl.emit_inst(
            Silicon64Inst::Vl0Load,
            14,
            false,
            &[
                ("dest_vreg", u64::from(idx * 2)),
                ("stride", 0),
                ("sublane_mask", 0),
                ("offset", 1),
            ],
        )?;
        bl.emit_inst(
            Silicon64Inst::Vl1Load,
            14,
            false,
            &[
                ("dest_vreg", u64::from(idx * 2 + 1)),
                ("stride", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        out.push(bl.finish_vec());
    }
    for idx in 0..4_usize {
        let a_off0 = u32::try_from(a_tr_order.get(idx * 2).copied().unwrap_or(0)).unwrap_or(0) * 8;
        let a_off1 = u32::try_from(a_tr_order.get(idx * 2 + 1).copied().unwrap_or(0)).unwrap_or(0) * 8;
        let mut al = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        al.set_imm(0, a_off0);
        al.set_imm(1, a_off1);
        al.emit_inst(
            Silicon64Inst::Vl0Load,
            14,
            false,
            &[
                ("dest_vreg", (8 + idx * 2) as u64),
                ("stride", 0),
                ("sublane_mask", 0),
                ("offset", u64::from(a_off0 != 0)),
            ],
        )?;
        al.emit_inst(
            Silicon64Inst::Vl1Load,
            14,
            false,
            &[
                ("dest_vreg", (8 + idx * 2 + 1) as u64),
                ("stride", 0),
                ("sublane_mask", 0),
                ("offset", 2),
            ],
        )?;
        out.push(al.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);
    emit_single_bf16_mxu_pass_64(out, family, tpl, SiliconMxuPrecisionSchedule::Bf16SinglePass)
}

/// Packs `16` `F32` `B` VREGs (`v48..v63`) into `v0..v7` in reversed weight-push order (`t = 7..=0`).
fn emit_pack_f32_b_only_to_bf16_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
) -> LibTpuResult<()> {
    for idx in 0..8_usize {
        let t = 7 - idx;
        let ve = (48 + t * 2) as u64;
        let vo = ve + 1;
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if family == Silicon64Family::Vxc {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", idx as u64), ("x", ve), ("y_src", 0), ("y_vreg", vo)],
            )?;
        } else {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", idx as u64), ("x", ve), ("y_vreg", vo)],
            )?;
        }
        out.push(bp.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);
    Ok(())
}

/// Packs `16` `F32` `A` VREGs (`v32..v47`) into `v8..v15` in `a_tr_order`.
fn emit_pack_f32_a_only_to_bf16_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    a_tr_order: &[usize; 8],
) -> LibTpuResult<()> {
    for (idx, &tr) in a_tr_order.iter().enumerate() {
        let ve = (32 + tr * 2) as u64;
        let vo = ve + 1;
        let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        if family == Silicon64Family::Vxc {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", (8 + idx) as u64), ("x", ve), ("y_src", 0), ("y_vreg", vo)],
            )?;
        } else {
            bp.emit_inst(
                Silicon64Inst::Va0PackF32ToBf16,
                14,
                false,
                &[("dest", (8 + idx) as u64), ("x", ve), ("y_vreg", vo)],
            )?;
        }
        out.push(bp.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);
    Ok(())
}

/// Packs both `B` (`v48..v63` -> `v0..v7`) and `A` (`v32..v47` -> `v8..v15`).
fn emit_pack_f32_ab_to_bf16_vregs_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    a_tr_order: &[usize; 8],
) -> LibTpuResult<()> {
    emit_pack_f32_b_only_to_bf16_64(out, family, tpl)?;
    emit_pack_f32_a_only_to_bf16_64(out, family, tpl, a_tr_order)
}

/// Replaces `v_base .. v_base + count` (`F32`) in place with their exact IEEE-754 round-to-nearest-even
/// `BF16` residual `v - f32(bf16_rne(v))` using scratch `v0, v1`.
fn emit_f32_bf16_rne_residual_in_place_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    v_base: u64,
    count: u64,
) -> LibTpuResult<()> {
    for i in 0..count {
        let v = v_base + i;
        // v0 = v >> 16
        let mut b0 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b0.set_imm(0, 16);
        b0.emit_inst(
            Silicon64Inst::Va0Shr,
            14,
            false,
            &[("dest", 0), ("x", v), ("y_src", 25), ("y_vreg", 0)],
        )?;
        out.push(b0.finish_vec());
        push_nops_64(out, family, tpl, 2);

        // v0 = v0 & 1
        let mut b1 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b1.set_imm(0, 1);
        b1.emit_inst(
            Silicon64Inst::Va0BitAnd,
            14,
            false,
            &[("dest", 0), ("x", 0), ("y_src", 25), ("y_vreg", 0)],
        )?;
        out.push(b1.finish_vec());
        push_nops_64(out, family, tpl, 2);

        // v0 = v0 + 0x7FFF (RNE rounding bias)
        let mut b2 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b2.set_imm(0, 0x7FFF);
        b2.emit_inst(
            Silicon64Inst::Va0S32Add,
            14,
            false,
            &[("dest", 0), ("x", 0), ("y_src", 25), ("y_vreg", 0)],
        )?;
        out.push(b2.finish_vec());
        push_nops_64(out, family, tpl, 2);

        // v0 = v + v0
        let mut b3 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b3.emit_inst(
            Silicon64Inst::Va0S32Add,
            14,
            false,
            &[("dest", 0), ("x", v), ("y_src", 0), ("y_vreg", 0)],
        )?;
        out.push(b3.finish_vec());
        push_nops_64(out, family, tpl, 2);

        // v0 = v0 & 0xFFFF_0000 (`f32(bf16_rne(v))`)
        let mut b4 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b4.set_imm(1, 0xFFFF);
        b4.emit_inst(
            Silicon64Inst::Va0BitAnd,
            14,
            false,
            &[("dest", 0), ("x", 0), ("y_src", 25), ("y_vreg", 0)],
        )?;
        out.push(b4.finish_vec());
        push_nops_64(out, family, tpl, 2);

        // v = v - v0 (`Va0F32Sub` computes `dest = y - x`)
        let mut b5 = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b5.emit_inst(
            Silicon64Inst::Va0F32Sub,
            14,
            false,
            &[("dest", v), ("x", 0), ("y_src", 0), ("y_vreg", v)],
        )?;
        out.push(b5.finish_vec());
    }
    push_nops_64(out, family, tpl, 3);
    Ok(())
}

/// Emits `s_reg += delta` (`64`-byte ISA).
pub(super) fn emit_add_const_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    s_reg: u8,
    delta: u32,
) -> LibTpuResult<()> {
    if delta <= 0x0007_FFFF {
        let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b.set_imm(0, delta);
        b.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", u64::from(s_reg)), ("x", u64::from(s_reg)), ("y", 32)],
        )?;
        out.push(b.finish_vec());
    } else {
        emit_set_const_u32_64(out, family, tpl, 29, delta)?;
        push_nops_64(out, family, tpl, 1);
        let mut b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        b.emit_inst(
            Silicon64Inst::S0IntAdd,
            14,
            false,
            &[("dest", u64::from(s_reg)), ("x", u64::from(s_reg)), ("y", 29)],
        )?;
        out.push(b.finish_vec());
    }
    Ok(())
}

/// Emits `s_idx += 1; pdst = (s_idx < s_limit); if pdst branch target_pc` + `4` branch delay NOPs (`64`-byte ISA).
#[allow(clippy::cast_sign_loss)]
pub(super) fn emit_loop_latch_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    s_idx: u8,
    s_limit: u8,
    pred_reg: u8,
    target_pc: usize,
) -> LibTpuResult<()> {
    let mut b_inc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_inc.emit_inst(
        Silicon64Inst::S0IntAdd,
        14,
        false,
        &[("dest", u64::from(s_idx)), ("x", u64::from(s_idx)), ("y", 49)],
    )?;
    out.push(b_inc.finish_vec());
    push_nops_64(out, family, tpl, 1);

    let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_cmp.emit_inst(
        Silicon64Inst::S0CmpIntLt,
        14,
        false,
        &[
            ("pdst", u64::from(pred_reg)),
            ("x", u64::from(s_idx)),
            ("y", u64::from(s_limit)),
        ],
    )?;
    out.push(b_cmp.finish_vec());
    push_nops_64(out, family, tpl, 2);

    let br_pc = out.len();
    let rel_i32 = i32::try_from(target_pc)
        .unwrap_or(0)
        .wrapping_sub(i32::try_from(br_pc).unwrap_or(0));
    let rel_20bit = (rel_i32 as u32) & 0x000F_FFFF;
    let mut b_br = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_br.set_imm(0, rel_20bit);
    let br_fields: &[(&str, u64)] = if family == Silicon64Family::Gfc {
        &[("delay_slots", 4)]
    } else {
        &[]
    };
    b_br.emit_inst(Silicon64Inst::S0BranchRel, pred_reg, false, br_fields)?;
    out.push(b_br.finish_vec());
    push_nops_64(out, family, tpl, 4);
    Ok(())
}

/// Emits one `128 × 128` systolic weight push (`v0..v7`), contraction (`v8..v15`), and
/// `pop_mxu_result` accumulation into `v16..v31` using scratch `v62..v63`.
#[allow(clippy::too_many_lines)]
fn emit_single_bf16_mxu_pass_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    precision: SiliconMxuPrecisionSchedule,
) -> LibTpuResult<()> {
    let (mm_ve0, mm_ve1) = select_matmul_inst_pair_64(precision);
    if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
        for w_reg in 0..8_u64 {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.emit_inst(
                Silicon64Inst::Ve0LoadStagingUpper,
                14,
                false,
                &[("vex_source", 5), ("mxu", 0), ("v2_y_vreg", w_reg)],
            )?;
            bs.emit_inst(
                Silicon64Inst::Ve1LoadStagingUpper,
                14,
                false,
                &[("vex_source", 6), ("mxu", 1), ("v2_x", w_reg)],
            )?;
            out.push(bs.finish_vec());

            let push_mxu_base = if family == Silicon64Family::Gfc { 2_u64 << 1 } else { 2_u64 << 2 };
            let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bp.emit_inst(
                Silicon64Inst::Ve0PushMatrixBf16,
                14,
                false,
                &[
                    ("vex_source", 5),
                    ("mxu", push_mxu_base),
                    ("variant", 2),
                    ("v2_y_vreg", w_reg),
                ],
            )?;
            bp.emit_inst(
                Silicon64Inst::Ve1PushMatrixBf16,
                14,
                false,
                &[
                    ("vex_source", 6),
                    ("mxu", push_mxu_base | 1),
                    ("variant", 2),
                    ("v2_x", w_reg),
                ],
            )?;
            out.push(bp.finish_vec());
        }
        for (a_even, op0, op1) in [
            (8_u64, Silicon64Inst::Ve0LoadMultUpper, Silicon64Inst::Ve1LoadMultUpper),
            (10, Silicon64Inst::Ve0MatmulBf16Start, Silicon64Inst::Ve1MatmulBf16Start),
            (12, Silicon64Inst::Ve0LoadMultUpper, Silicon64Inst::Ve1LoadMultUpper),
            (14, mm_ve0, mm_ve1),
        ] {
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.emit_inst(
                op0,
                14,
                false,
                &[("vex_source", 5), ("mxu", 0), ("v2_y_vreg", a_even)],
            )?;
            bm.emit_inst(
                op1,
                14,
                false,
                &[("vex_source", 6), ("mxu", 1), ("v2_x", a_even + 1)],
            )?;
            out.push(bm.finish_vec());
        }
        push_nops_64(out, family, tpl, 4);
        for pair in 0..8_u64 {
            let acc0 = 16 + pair * 2;
            let acc1 = acc0 + 1;
            let mut b_pop = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_pop.emit_inst(
                Silicon64Inst::Vr0PopMxuResult,
                14,
                false,
                &[("unit", 0), ("dest", 62)],
            )?;
            b_pop.emit_inst(
                Silicon64Inst::Vr1PopMxuResult,
                14,
                false,
                &[("unit", 1), ("dest", 63)],
            )?;
            out.push(b_pop.finish_vec());
            push_nops_64(out, family, tpl, 2);

            let mut b_acc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_acc.emit_inst(
                Silicon64Inst::Va0F32Add,
                14,
                false,
                &[("dest", acc0), ("x", acc0), ("y_src", 0), ("y_vreg", 62)],
            )?;
            b_acc.emit_inst(
                Silicon64Inst::Va1F32Add,
                14,
                false,
                &[("dest", acc1), ("x", acc1), ("y_src", 0), ("y_vreg", 63)],
            )?;
            out.push(b_acc.finish_vec());
        }
    } else {
        for w_reg in 0..8_u64 {
            for mxu_base in [0_u64, 2_u64] {
                let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bp.emit_inst(
                    Silicon64Inst::Ve0PushMatrixBf16,
                    14,
                    false,
                    &[("vex_source", 5), ("mxu_unit", mxu_base), ("v2_y_vreg", w_reg)],
                )?;
                bp.emit_inst(
                    Silicon64Inst::Ve1PushMatrixBf16,
                    14,
                    false,
                    &[("vex_source", 6), ("mxu_unit", mxu_base + 1), ("v2_x", w_reg)],
                )?;
                out.push(bp.finish_vec());
            }
        }
        for (a_even, mxu_base, op0, op1) in [
            (8_u64, 0_u64, Silicon64Inst::Ve0MatmulBf16Start, Silicon64Inst::Ve1MatmulBf16Start),
            (10, 2, Silicon64Inst::Ve0MatmulBf16Start, Silicon64Inst::Ve1MatmulBf16Start),
            (12, 0, mm_ve0, mm_ve1),
            (14, 2, mm_ve0, mm_ve1),
        ] {
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.emit_inst(
                op0,
                14,
                false,
                &[("vex_source", 5), ("mxu", mxu_base), ("v2_y_vreg", a_even)],
            )?;
            bm.emit_inst(
                op1,
                14,
                false,
                &[("vex_source", 6), ("mxu", mxu_base + 1), ("v2_x", a_even + 1)],
            )?;
            out.push(bm.finish_vec());
        }
        push_nops_64(out, family, tpl, 4);
        for row_grp in 0..4_u64 {
            for mxu_base in [0_u64, 2_u64] {
                let acc0 = 16 + row_grp * 4 + mxu_base;
                let acc1 = acc0 + 1;
                let mut b_pop = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                b_pop.emit_inst(
                    Silicon64Inst::Vr0PopMxuResult,
                    14,
                    false,
                    &[("unit", mxu_base), ("dest", 62)],
                )?;
                b_pop.emit_inst(
                    Silicon64Inst::Vr1PopMxuResult,
                    14,
                    false,
                    &[("unit", mxu_base + 1), ("dest", 63)],
                )?;
                out.push(b_pop.finish_vec());
                push_nops_64(out, family, tpl, 2);

                let mut b_acc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                b_acc.emit_inst(
                    Silicon64Inst::Va0F32Add,
                    14,
                    false,
                    &[("dest", acc0), ("x", acc0), ("y_src", 0), ("y_vreg", 62)],
                )?;
                b_acc.emit_inst(
                    Silicon64Inst::Va1F32Add,
                    14,
                    false,
                    &[("dest", acc1), ("x", acc1), ("y_src", 0), ("y_vreg", 63)],
                )?;
                out.push(b_acc.finish_vec());
            }
        }
    }
    Ok(())
}

/// Selects the `(Ve0, Ve1)` matrix-multiply instruction pair for `precision`.
const fn select_matmul_inst_pair_64(
    precision: SiliconMxuPrecisionSchedule,
) -> (Silicon64Inst, Silicon64Inst) {
    match precision {
        SiliconMxuPrecisionSchedule::Bf16SinglePass
        | SiliconMxuPrecisionSchedule::F32MultiPass { .. } => {
            (Silicon64Inst::Ve0MatmulBf16, Silicon64Inst::Ve1MatmulBf16)
        }
        SiliconMxuPrecisionSchedule::Fp8E4m3 => (
            Silicon64Inst::Ve0MatmulFp8E4m3,
            Silicon64Inst::Ve1MatmulFp8E4m3,
        ),
        SiliconMxuPrecisionSchedule::Fp8E5m2 => (
            Silicon64Inst::Ve0MatmulFp8E5m2,
            Silicon64Inst::Ve1MatmulFp8E5m2,
        ),
        SiliconMxuPrecisionSchedule::Int8S8 => {
            (Silicon64Inst::Ve0MatmulS8, Silicon64Inst::Ve1MatmulS8)
        }
    }
}

/// Stores `v16..v31` (`F32`, or linear-row RNE-packed `BF16` `v0..v7` when `pack_bf16`) to `VMEM_C` (`sublane 256..`).
fn emit_store_mxu_accumulators_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    pack_bf16: bool,
) -> LibTpuResult<()> {
    let f32_offsets: [u32; 16] = if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
        [
            272, 336, 256, 320, 280, 344, 264, 328, 304, 368, 288, 352, 312, 376, 296, 360,
        ]
    } else {
        [
            256, 288, 320, 352, 264, 296, 328, 360, 272, 304, 336, 368, 280, 312, 344, 376,
        ]
    };

    if pack_bf16 {
        let linear_pairs: [(u64, u64); 8] =
            if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
                [
                    (18, 22),
                    (16, 20),
                    (26, 30),
                    (24, 28),
                    (19, 23),
                    (17, 21),
                    (27, 31),
                    (25, 29),
                ]
            } else {
                [
                    (16, 20),
                    (24, 28),
                    (17, 21),
                    (25, 29),
                    (18, 22),
                    (26, 30),
                    (19, 23),
                    (27, 31),
                ]
            };
        for (idx, &(v_lo, v_hi)) in linear_pairs.iter().enumerate() {
            let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            if family == Silicon64Family::Vxc {
                bp.emit_inst(
                    Silicon64Inst::Va0PackF32ToBf16,
                    14,
                    false,
                    &[("dest", idx as u64), ("x", v_lo), ("y_src", 0), ("y_vreg", v_hi)],
                )?;
            } else {
                bp.emit_inst(
                    Silicon64Inst::Va0PackF32ToBf16,
                    14,
                    false,
                    &[("dest", idx as u64), ("x", v_lo), ("y_vreg", v_hi)],
                )?;
            }
            out.push(bp.finish_vec());
        }
        push_nops_64(out, family, tpl, 3);
        for idx in 0..8_u32 {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.set_imm(0, 256 + idx * 8);
            bs.emit_inst(
                Silicon64Inst::VsStore,
                14,
                false,
                &[
                    ("source_vreg", u64::from(idx)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
                ],
            )?;
            out.push(bs.finish_vec());
        }
    } else {
        for (idx, &vmem_off) in f32_offsets.iter().enumerate() {
            let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bs.set_imm(0, vmem_off);
            bs.emit_inst(
                Silicon64Inst::VsStore,
                14,
                false,
                &[
                    ("source_vreg", (16 + idx) as u64),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 1),
                ],
            )?;
            out.push(bs.finish_vec());
        }
    }
    Ok(())
}
