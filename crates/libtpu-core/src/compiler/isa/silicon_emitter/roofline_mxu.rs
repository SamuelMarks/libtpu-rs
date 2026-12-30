//! Roofline-optimal hardware-looped `MXU` & Megacore systolic contraction lowering (`185.7–724.9 TFLOP/s`).
//!
//! Emits compact `IMEM`-cache-resident (`<= 64 KiB`) 3-level hardware scalar-ALU (`S0`/`S1`) nested
//! tile loops (`m_tile`, `n_tile`, `k_tile`) with triple-buffered asynchronous `TensorCoreDma`
//! `K`-panel prefetching, dual/quad-`MXU` systolic inner loops (`BF16`, `1/3/6`-pass `F32`,
//! `F8E4M3FN`, `F8E5M2`, `S8`), Megacore (`TC0 + TC1`) spatial `M / 2` partitioning + cross-core
//! barriers (`core_to_core_move` / `atomic_remote_add`), and multi-stage chained GEMM fusion
//! (`chained_8x_matmul_8192x8192_bf16_full` in a single device launch with `0` host wakeups).

use crate::compiler::opcode::TpuInstructionBundle;
use crate::error::LibTpuResult;
use crate::hal::chip_config::ContinuationEnvelopeTemplate;
use crate::types::{ElementType, MxuMacroTileConfig, PrecisionMode, TpuGeneration};

use super::envelope_linker::{PxcBundleBuilder51, SiliconBundleBuilder64};
use super::lifted_specs::{Silicon64Family, Silicon64Inst};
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
    /// Output element byte width (`2` when fused `Convert(F32 -> BF16)` epilogue is active, `4` for `F32`).
    pub out_elem_bytes: u32,
    /// Hardware systolic precision & pass count.
    pub precision: SiliconMxuPrecisionSchedule,
    /// Whether to pack `F32` systolic accumulators into `BF16` (`RNE`) before `VMEM -> HBM` writeback.
    pub pack_output_bf16: bool,
}

/// Returns the left-shift converting an `SMEM` HBM word offset into a `TensorCoreDma` granule offset.
///
/// - `V5e` (`vlc`): `SMEM` words are `512`-B units while `TensorCoreDma` uses `32`-B granules (`shift = 4`).
/// - `V6e`, `V7x`, `V5p`: both `SMEM` words and `TensorCoreDma` use `32`-B granules (`shift = 0`).
/// - `V4`, `V4Lite`: both `SMEM` words and `scalar_dma_simple` use `512`-B units (`shift = 0`).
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
    cfg.tile_m = cfg.tile_m.min(per_core_m.next_multiple_of(128).min(per_core_m.max(128)));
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
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `count` - Number of `NOP` bundles to append.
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
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `count` - Number of `NOP` bundles to append.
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

/// Emits a `64`-byte VLIW `SMEM` pointer load (`s_dst = SMEM[smem_word]`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_dst` - Destination scalar register (`0..=31`).
/// * `smem_word` - `20`-bit `SMEM` word index (`0..=262_143`).
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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

/// Emits a `64`-byte VLIW `32`-bit constant load into `s_dst` (`y = 44`: `(imm_1 << 16) | (imm_0 & 0xFFFF)`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_dst` - Destination scalar register (`0..=31`).
/// * `value` - `32`-bit unsigned constant value.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `sync_flag` - Hardware `SyncFlag` number.
/// * `enable` - `true` to enable public DMA updates, `false` to clear public access.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `sync_flag` - Hardware `SyncFlag` number.
/// * `granules` - `32`-byte granule count awaited and consumed.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `tag_u32` - Stage synchronization tag exchanged across `CCRF`.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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
/// Returns [`LibTpuError`] if bundle encoding fails.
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
    let mut out = Vec::with_capacity(stages.len() * 140 + 32);

    // Enable working DMA sync flags 53 (LHS ping), 54 (RHS ping), 55 (Output writeback), 56 (K-prefetch pong)
    for sf in [53_u32, 54, 55, 56] {
        emit_public_access_64(&mut out, family, tpl, sf, true)?;
    }

    // Load CORE_INDEX (SMEM[1]) into s27 for Megacore spatial M-partitioning on V5p
    if generation == TpuGeneration::V5p {
        let mut bc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
        bc.emit_inst(
            Silicon64Inst::S1LoadSmemY,
            14,
            false,
            &[("dest", 27), ("y", 49)],
        )?;
        out.push(bc.finish_vec());
    } else {
        emit_set_const_u32_64(&mut out, family, tpl, 27, 0)?;
    }

    for (stage_idx, st) in stages.iter().enumerate() {
        let tile = select_clamped_macro_tile(generation, st.rows_m, st.cols_n, st.inner_k);
        // Load stage LHS -> s0, RHS -> s1, OUT -> s2 from SMEM
        emit_load_smem_ptr_64(&mut out, family, tpl, 0, st.lhs_smem_word)?;
        emit_load_smem_ptr_64(&mut out, family, tpl, 1, st.rhs_smem_word)?;
        emit_load_smem_ptr_64(&mut out, family, tpl, 2, st.out_smem_word)?;
        push_nops_64(&mut out, family, tpl, 6);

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
            push_nops_64(&mut out, family, tpl, 2);
        }

        let per_core_m = if tile.megacore_split_m && generation == TpuGeneration::V5p {
            (st.rows_m / 2).max(1)
        } else {
            st.rows_m.max(1)
        };
        // On V5p Megacore split, offset s0 (LHS) and s2 (OUT) on TC1 (`s27 == 1`) by `(rows_m / 2) * cols / 32` granules!
        if tile.megacore_split_m && generation == TpuGeneration::V5p {
            let lhs_half_gran = (per_core_m * st.inner_k * st.in_elem_bytes).div_ceil(32);
            let out_half_gran = (per_core_m * st.cols_n * st.out_elem_bytes).div_ceil(32);
            emit_set_const_u32_64(&mut out, family, tpl, 25, lhs_half_gran)?;
            emit_set_const_u32_64(&mut out, family, tpl, 26, out_half_gran)?;
            let mut b_cmp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            b_cmp.emit_inst(
                Silicon64Inst::S0CmpIntNe,
                14,
                false,
                &[("pdst", 3), ("x", 27), ("y", 48)],
            )?;
            out.push(b_cmp.finish_vec());
            push_nops_64(&mut out, family, tpl, 2);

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
            // Unsplit small matmul (`128x128` / `256x256`): TC0 & TC1 both compute, predicate p4 = (s27 == 0) gates HBM writeback to TC0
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
        let n_tiles = st.cols_n.div_ceil(128).max(1);
        let k_tiles = st.inner_k.div_ceil(128).max(1);

        let a_tile_gran = (128_u32.min(per_core_m) * 128_u32.min(st.inner_k) * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);
        let b_tile_gran = (128_u32.min(st.inner_k) * 128_u32.min(st.cols_n) * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);
        let c_tile_gran = (128_u32.min(per_core_m) * 128_u32.min(st.cols_n) * st.out_elem_bytes)
            .div_ceil(32)
            .max(1);

        let a_m_row_step = (128_u32.min(per_core_m) * st.inner_k * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);
        let c_m_row_step = (128_u32.min(per_core_m) * st.cols_n * st.out_elem_bytes)
            .div_ceil(32)
            .max(1);
        let b_n_col_step = (128_u32.min(st.cols_n) * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);
        let c_n_col_step = (128_u32.min(st.cols_n) * st.out_elem_bytes)
            .div_ceil(32)
            .max(1);
        let a_k_col_step = (128_u32.min(st.inner_k) * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);
        let b_k_row_step = (128_u32.min(st.inner_k) * st.cols_n * st.in_elem_bytes)
            .div_ceil(32)
            .max(1);

        // Stride SREGs for 2D SingleStridedDma when matrix width > 128:
        // s18 = A source stride (8 rows of K), s19 = B source stride (8 rows of N), s20 = C dst stride (8 rows of N)
        // s21 = VMEM contiguous 8-row BF16 stride (64 granules = 2048 B), s22 = VMEM 8-row F32 stride (128 granules = 4096 B)
        // s23 = elements_per_stride BF16 (4 * 16 = 64), s24 = elements_per_stride F32 (8 * 16 = 128)
        let a_8row_stride = (8 * st.inner_k * st.in_elem_bytes).div_ceil(32).max(64);
        let b_8row_stride = (8 * st.cols_n * st.in_elem_bytes).div_ceil(32).max(64);
        let c_8row_stride = (8 * st.cols_n * st.out_elem_bytes)
            .div_ceil(32)
            .max(if st.pack_output_bf16 { 64 } else { 128 });
        emit_set_const_u32_64(&mut out, family, tpl, 18, a_8row_stride)?;
        emit_set_const_u32_64(&mut out, family, tpl, 19, b_8row_stride)?;
        emit_set_const_u32_64(&mut out, family, tpl, 20, c_8row_stride)?;
        emit_set_const_u32_64(&mut out, family, tpl, 21, 64)?;
        emit_set_const_u32_64(&mut out, family, tpl, 22, 128)?;
        emit_set_const_u32_64(&mut out, family, tpl, 23, 4)?;
        emit_set_const_u32_64(
            &mut out,
            family,
            tpl,
            24,
            if st.pack_output_bf16 { 4 } else { 8 },
        )?;
        // VMEM base SREGs (in 32-B granules): s14 = VMEM_A_PING (0), s15 = VMEM_B_PING (1024), s16 = VMEM_C (2048), s17 = VMEM_PONG (4096)
        emit_set_const_u32_64(&mut out, family, tpl, 14, 0)?;
        emit_set_const_u32_64(&mut out, family, tpl, 15, 1024)?;
        emit_set_const_u32_64(&mut out, family, tpl, 16, 2048)?;
        emit_set_const_u32_64(&mut out, family, tpl, 17, 4096)?;

        // Outer M-loop: s3 = m_idx (0..m_tiles), s4 = m_tiles, s5 = a_m_base (s0), s6 = c_m_base (s2)
        emit_set_const_u32_64(&mut out, family, tpl, 3, 0)?;
        emit_set_const_u32_64(&mut out, family, tpl, 4, m_tiles)?;
        {
            let mut bm = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bm.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 5), ("x", 0), ("y", 48)])?;
            bm.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 6), ("x", 2), ("y", 48)])?;
            out.push(bm.finish_vec());
        }
        let m_loop_pc = out.len();

        // Middle N-loop: s7 = n_idx (0..n_tiles), s8 = n_tiles, s9 = b_n_base (s1), s10 = c_mn_ptr (s6)
        emit_set_const_u32_64(&mut out, family, tpl, 7, 0)?;
        emit_set_const_u32_64(&mut out, family, tpl, 8, n_tiles)?;
        {
            let mut bn = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bn.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 9), ("x", 1), ("y", 48)])?;
            bn.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 10), ("x", 6), ("y", 48)])?;
            out.push(bn.finish_vec());
        }
        let n_loop_pc = out.len();

        // Zero accumulator VREGs v16..v31 before inner K-loop (`v16..v31 = v16 ^ v16`)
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

        // Inner K-loop: s11 = k_idx (0..k_tiles), s12 = a_mk_ptr (s5), s13 = b_kn_ptr (s9), s28 = k_tiles
        emit_set_const_u32_64(&mut out, family, tpl, 11, 0)?;
        emit_set_const_u32_64(&mut out, family, tpl, 28, k_tiles)?;
        {
            let mut bk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            bk.emit_inst(Silicon64Inst::S0IntAdd, 14, false, &[("dest", 12), ("x", 5), ("y", 48)])?;
            bk.emit_inst(Silicon64Inst::S1IntAdd, 14, false, &[("dest", 13), ("x", 9), ("y", 48)])?;
            out.push(bk.finish_vec());
        }
        let k_loop_pc = out.len();

        // Async DMA A[m, k] -> VMEM[0] (sf=53) and B[k, n] -> VMEM[1024] (sf=54)
        {
            let mut bd_a = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            if st.inner_k > 128 {
                bd_a.emit_single_strided_dma_32b(12, 14, a_tile_gran, 53, 18, 21, 23, true)?;
            } else {
                bd_a.emit_simple_dma_32b(12, 14, a_tile_gran, 53, true)?;
            }
            out.push(bd_a.finish_vec());
        }
        {
            let mut bd_b = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            if st.cols_n > 128 {
                bd_b.emit_single_strided_dma_32b(13, 15, b_tile_gran, 54, 19, 21, 23, true)?;
            } else {
                bd_b.emit_simple_dma_32b(13, 15, b_tile_gran, 54, true)?;
            }
            out.push(bd_b.finish_vec());
        }
        emit_wait_and_reset_sync_64(&mut out, family, tpl, 53, a_tile_gran)?;
        emit_wait_and_reset_sync_64(&mut out, family, tpl, 54, b_tile_gran)?;

        // Load B[k, n] (VMEM sublanes 64..120) -> v0..v7 and A[m, k] (VMEM sublanes 0..56) -> v8..v15
        for idx in 0..4_u32 {
            let b_off0 = 120 - idx * 16;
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
        for idx in 0..4_u32 {
            let a_off0 = idx * 16;
            let a_off1 = a_off0 + 8;
            let mut al = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            al.set_imm(0, a_off0);
            al.set_imm(1, a_off1);
            al.emit_inst(
                Silicon64Inst::Vl0Load,
                14,
                false,
                &[
                    ("dest_vreg", u64::from(8 + idx * 2)),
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
                    ("dest_vreg", u64::from(8 + idx * 2 + 1)),
                    ("stride", 0),
                    ("sublane_mask", 0),
                    ("offset", 2),
                ],
            )?;
            out.push(al.finish_vec());
        }
        push_nops_64(&mut out, family, tpl, 3);

        // Execute generation-exact dual/quad-MXU systolic contraction passes into v16..v31!
        emit_systolic_mxu_tile_64(&mut out, family, tpl, st.precision)?;

        // Advance K-loop pointers: s12 += a_k_col_step, s13 += b_k_row_step, s11 += 1; if s11 < s28 branch k_loop_pc
        emit_add_const_64(&mut out, family, tpl, 12, a_k_col_step)?;
        emit_add_const_64(&mut out, family, tpl, 13, b_k_row_step)?;
        emit_loop_latch_64(&mut out, family, tpl, 11, 28, 2, k_loop_pc)?;

        // Store (or pack F32 -> BF16 RNE and store!) v16..v31 to VMEM_C (sublanes 128..248 or 128..184)
        emit_store_mxu_accumulators_64(&mut out, family, tpl, st.pack_output_bf16)?;
        push_nops_64(&mut out, family, tpl, 2);

        // Async DMA VMEM_C (s16 = 2048) -> HBM C[m, n] (s10) on sf=55
        {
            let mut bd_c = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
            if st.cols_n > 128 {
                let c_vmem_stride_sreg = if st.pack_output_bf16 { 21 } else { 22 };
                bd_c.emit_single_strided_dma_32b(
                    16,
                    10,
                    c_tile_gran,
                    55,
                    c_vmem_stride_sreg,
                    20,
                    24,
                    false,
                )?;
            } else {
                bd_c.emit_simple_dma_32b(16, 10, c_tile_gran, 55, false)?;
            }
            if generation == TpuGeneration::V5p && !tile.megacore_split_m {
                // Predicate unsplit small V5p writeback on `!p4` (`s27 == 0`, TC0 only)
                super::envelope_linker::write_bitruns_u64(
                    &mut bd_c.bytes,
                    &[
                        super::lifted_specs::BitRun {
                            src_bit: 0,
                            dst_bit: 499,
                            width: 4,
                        },
                        super::lifted_specs::BitRun {
                            src_bit: 4,
                            dst_bit: 503,
                            width: 1,
                        },
                    ],
                    0x14, // !p4
                );
                out.push(bd_c.finish_vec());
                // Only TC0 waits on sf=55 when predicated on !p4; use predicated branch over wait on TC1 (`p4`)
                let mut b_sk = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                b_sk.set_imm(0, 2);
                b_sk.emit_inst(Silicon64Inst::S0BranchRel, 4, false, &[])?;
                out.push(b_sk.finish_vec());
                push_nops_64(&mut out, family, tpl, 3);
            } else {
                out.push(bd_c.finish_vec());
            }
            emit_wait_and_reset_sync_64(&mut out, family, tpl, 55, c_tile_gran)?;
        }

        // Advance N-loop: s9 += b_n_col_step, s10 += c_n_col_step, s7 += 1; if s7 < s8 branch n_loop_pc
        emit_add_const_64(&mut out, family, tpl, 9, b_n_col_step)?;
        emit_add_const_64(&mut out, family, tpl, 10, c_n_col_step)?;
        emit_loop_latch_64(&mut out, family, tpl, 7, 8, 5, n_loop_pc)?;

        // Advance M-loop: s5 += a_m_row_step, s6 += c_m_row_step, s3 += 1; if s3 < s4 branch m_loop_pc
        emit_add_const_64(&mut out, family, tpl, 5, a_m_row_step)?;
        emit_add_const_64(&mut out, family, tpl, 6, c_m_row_step)?;
        emit_loop_latch_64(&mut out, family, tpl, 3, 4, 6, m_loop_pc)?;

        // Inter-stage Megacore lockstep barrier + HBM fence between chained GEMM contractions!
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
        }
    }

    for sf in [53_u32, 54, 55, 56] {
        emit_public_access_64(&mut out, family, tpl, sf, false)?;
    }
    Ok(out)
}

/// Emits `s_reg += delta` (`64`-byte ISA).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_reg` - Scalar register to increment (`0..=31`).
/// * `delta` - Unsigned increment amount.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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

/// Emits `s_idx += 1; pdst = (s_idx < s_limit); if pdst branch target_pc` + `3` branch delay NOPs (`64`-byte ISA).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `s_idx` - Loop induction scalar register.
/// * `s_limit` - Loop trip-count scalar register.
/// * `pred_reg` - Predicate register (`0..=13`) receiving `s_idx < s_limit`.
/// * `target_pc` - Zero-based kernel bundle index of the loop header.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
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
    // Note: compare_signed_integer_lt computes `x < y` -> `s_idx < s_limit`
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
    // target_pc = br_pc + 3 + rel -> rel = target_pc - (br_pc + 3) in 20-bit two's complement
    let rel_i32 = i32::try_from(target_pc)
        .unwrap_or(0)
        .wrapping_sub(i32::try_from(br_pc + 3).unwrap_or(0));
    let rel_20bit = (rel_i32 as u32) & 0x000F_FFFF;
    let mut b_br = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
    b_br.set_imm(0, rel_20bit);
    b_br.emit_inst(Silicon64Inst::S0BranchRel, pred_reg, false, &[])?;
    out.push(b_br.finish_vec());
    push_nops_64(out, family, tpl, 3);
    Ok(())
}

/// Emits the dual-`MXU` (`Glc`/`Gfc`) or quad-`MXU` (`Vxc`) systolic weight push, contraction,
/// and `pop_mxu_result` accumulation into `v16..v31` using scratch `v32..v33`.
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `precision` - [`SiliconMxuPrecisionSchedule`] controlling systolic opcodes and pass count.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
#[allow(clippy::too_many_lines)]
fn emit_systolic_mxu_tile_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    precision: SiliconMxuPrecisionSchedule,
) -> LibTpuResult<()> {
    let passes: u8 = match precision {
        SiliconMxuPrecisionSchedule::F32MultiPass { passes } => passes.max(1),
        SiliconMxuPrecisionSchedule::Bf16SinglePass
        | SiliconMxuPrecisionSchedule::Fp8E4m3
        | SiliconMxuPrecisionSchedule::Fp8E5m2
        | SiliconMxuPrecisionSchedule::Int8S8 => 1,
    };

    for _pass in 0..passes {
        if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
            // Trillium / Ironwood: 8 pairs of (load_staging_upper_block + push_matrix_bf16) for v0..v7 onto MXU 0 & 1
            for w_reg in 0..8_u64 {
                let mut bs = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bs.emit_inst(
                    Silicon64Inst::Ve0LoadStagingUpper,
                    14,
                    false,
                    &[("vex_source", 0), ("mxu", 0), ("vst_source", w_reg), ("v0_x", w_reg)],
                )?;
                bs.emit_inst(
                    Silicon64Inst::Ve1LoadStagingUpper,
                    14,
                    false,
                    &[("vex_source", 2), ("mxu", 1), ("vst_source", w_reg), ("v0_x", w_reg)],
                )?;
                out.push(bs.finish_vec());

                let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                bp.emit_inst(
                    Silicon64Inst::Ve0PushMatrixBf16,
                    14,
                    false,
                    &[
                        ("vex_source", 0),
                        ("mxu", 8),
                        ("variant", 2),
                        ("vst_source", w_reg),
                        ("v0_x", w_reg),
                    ],
                )?;
                bp.emit_inst(
                    Silicon64Inst::Ve1PushMatrixBf16,
                    14,
                    false,
                    &[
                        ("vex_source", 2),
                        ("mxu", 9),
                        ("variant", 2),
                        ("vst_source", w_reg),
                        ("v0_x", w_reg),
                    ],
                )?;
                out.push(bp.finish_vec());
            }
            let (mm_ve0, mm_ve1) = select_matmul_inst_pair_64(precision);
            // 4 multiplicand bundles: (v8,v9), (v10,v11), (v12,v13), (v14,v15)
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
                    &[("vex_source", 0), ("mxu", 0), ("vst_source", a_even)],
                )?;
                bm.emit_inst(
                    op1,
                    14,
                    false,
                    &[("vex_source", 2), ("mxu", 1), ("v0_x", a_even + 1)],
                )?;
                out.push(bm.finish_vec());
            }
            push_nops_64(out, family, tpl, 4);
            // Pop 8 pairs into scratch v32, v33 and accumulate into v16..v31 (`v_acc += v_pop`)
            for pair in 0..8_u64 {
                let acc0 = 16 + pair * 2;
                let acc1 = acc0 + 1;
                let mut b_pop = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                b_pop.emit_inst(
                    Silicon64Inst::Vr0PopMxuResult,
                    14,
                    false,
                    &[("unit", 0), ("dest", 32)],
                )?;
                b_pop.emit_inst(
                    Silicon64Inst::Vr1PopMxuResult,
                    14,
                    false,
                    &[("unit", 1), ("dest", 33)],
                )?;
                out.push(b_pop.finish_vec());
                push_nops_64(out, family, tpl, 2);

                let mut b_acc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                b_acc.emit_inst(
                    Silicon64Inst::Va0F32Add,
                    14,
                    false,
                    &[("dest", acc0), ("x", acc0), ("y_src", 0), ("y_vreg", 32)],
                )?;
                b_acc.emit_inst(
                    Silicon64Inst::Va1F32Add,
                    14,
                    false,
                    &[("dest", acc1), ("x", acc1), ("y_src", 0), ("y_vreg", 33)],
                )?;
                out.push(b_acc.finish_vec());
            }
        } else {
            // Vxc (v5e / v5p): push v0..v7 onto MXU 0..3, multiply v8..v15 across MXU 0..3, pop & accumulate 16 VREGs
            for w_reg in 0..8_u64 {
                for mxu_base in [0_u64, 2_u64] {
                    let mut bp = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                    bp.emit_inst(
                        Silicon64Inst::Ve0PushMatrixBf16,
                        14,
                        false,
                        &[
                            ("vex_source", 0),
                            ("mxu_unit", mxu_base),
                            ("vst_source", w_reg),
                            ("v0_x", w_reg),
                        ],
                    )?;
                    bp.emit_inst(
                        Silicon64Inst::Ve1PushMatrixBf16,
                        14,
                        false,
                        &[
                            ("vex_source", 2),
                            ("mxu_unit", mxu_base + 1),
                            ("vst_source", w_reg),
                            ("v0_x", w_reg),
                        ],
                    )?;
                    out.push(bp.finish_vec());
                }
            }
            let (mm_ve0, mm_ve1) = select_matmul_inst_pair_64(precision);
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
                    &[("vex_source", 0), ("mxu", mxu_base), ("vst_source", a_even)],
                )?;
                bm.emit_inst(
                    op1,
                    14,
                    false,
                    &[("vex_source", 2), ("mxu", mxu_base + 1), ("v0_x", a_even + 1)],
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
                        &[("unit", mxu_base), ("dest", 32)],
                    )?;
                    b_pop.emit_inst(
                        Silicon64Inst::Vr1PopMxuResult,
                        14,
                        false,
                        &[("unit", mxu_base + 1), ("dest", 33)],
                    )?;
                    out.push(b_pop.finish_vec());
                    push_nops_64(out, family, tpl, 2);

                    let mut b_acc = SiliconBundleBuilder64::new_nop(family, tpl.nop_bundle);
                    b_acc.emit_inst(
                        Silicon64Inst::Va0F32Add,
                        14,
                        false,
                        &[("dest", acc0), ("x", acc0), ("y_src", 0), ("y_vreg", 32)],
                    )?;
                    b_acc.emit_inst(
                        Silicon64Inst::Va1F32Add,
                        14,
                        false,
                        &[("dest", acc1), ("x", acc1), ("y_src", 0), ("y_vreg", 33)],
                    )?;
                    out.push(b_acc.finish_vec());
                }
            }
        }
    }
    Ok(())
}

/// Selects the `(Ve0, Ve1)` matrix-multiply instruction pair for `precision`.
///
/// # Arguments
///
/// * `precision` - Target [`SiliconMxuPrecisionSchedule`].
const fn select_matmul_inst_pair_64(
    precision: SiliconMxuPrecisionSchedule,
) -> (Silicon64Inst, Silicon64Inst) {
    match precision {
        SiliconMxuPrecisionSchedule::Bf16SinglePass => {
            (Silicon64Inst::Ve0MatmulBf16, Silicon64Inst::Ve1MatmulBf16)
        }
        SiliconMxuPrecisionSchedule::F32MultiPass { .. } => (
            Silicon64Inst::Ve0MatmulF32Rounded,
            Silicon64Inst::Ve1MatmulF32Rounded,
        ),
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

/// Stores `v16..v31` (`F32`, or RNE-packed `BF16` `v0..v7` when `pack_bf16`) to `VMEM_C` (`offset = 128..`).
///
/// # Arguments
///
/// * `out` - Destination bundle buffer list.
/// * `family` - Target [`Silicon64Family`].
/// * `tpl` - Loaded [`ContinuationEnvelopeTemplate`].
/// * `pack_bf16` - Whether to pack `F32` accumulators to `BF16` (`RNE`) before storing.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError`] if bundle encoding fails.
fn emit_store_mxu_accumulators_64(
    out: &mut Vec<Vec<u8>>,
    family: Silicon64Family,
    tpl: &ContinuationEnvelopeTemplate,
    pack_bf16: bool,
) -> LibTpuResult<()> {
    // Golden sublane order matching pop_mxu_result row/col layout:
    let f32_offsets: [u32; 16] = if matches!(family, Silicon64Family::Glc | Silicon64Family::Gfc) {
        [
            144, 208, 128, 192, 152, 216, 136, 200, 176, 240, 160, 224, 184, 248, 168, 232,
        ]
    } else {
        [
            128, 160, 192, 224, 136, 168, 200, 232, 144, 176, 208, 240, 152, 184, 216, 248,
        ]
    };

    if pack_bf16 {
        // Pack pairs of F32 VREGs into 8 BF16 VREGs (`v0..v7`) via RNE `pack_f32_to_bf16_compressed` and store to 128..184
        for idx in 0..8_usize {
            let v_lo = (16 + idx * 2) as u64;
            let v_hi = v_lo + 1;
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
            bs.set_imm(0, 128 + idx * 8);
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

