//! Checked `BFMMLA` `8x16` and `aarch64` NEON / `ScalarPortable` `12x32` `BF16`-pair dispatchers.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Dispatches an `8x16` / `4x16` `ARMv8.6-A` `BFMMLA` tile contraction in `DirectAccum` (`C += A * B`) mode.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `shape` - [`BfmmlaRegisterQuadShape`] (`Tile8x16ZeroSpill` or `Tile4x16SkinnyM`).
/// * `lhs_quads` - Packed `[kc_quads, 16]` left-hand `u32` slice.
/// * `rhs_quads` - Packed `[kc_quads, 32]` right-hand `u32` slice.
/// * `kc_quads` - Number of `4`-element `K` quads (`ceil(kc / 4)`).
/// * `c_tile` - Mutable `8 x 16` (`128`-element) `f32` accumulator tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_quads` or `rhs_quads` is shorter than required.
#[inline]
pub fn dispatch_bfmmla_8x16_tile_checked(
    isa: SimdIsaLevel,
    shape: BfmmlaRegisterQuadShape,
    lhs_quads: &[u32],
    rhs_quads: &[u32],
    kc_quads: usize,
    c_tile: &mut [f32; 128],
) -> LibTpuResult<()> {
    // SAFETY: `detect_aarch64_feat_bf16()` probes runtime `FEAT_BF16` support on `aarch64`.
    unsafe {
        dispatch_bfmmla_8x16_mode_with_feat(
            isa,
            detect_aarch64_feat_bf16(),
            shape,
            lhs_quads,
            rhs_quads,
            kc_quads,
            MicrokernelAccumMode::DirectAccum,
            c_tile,
        )
    }
}

/// Executes `ARMv8.6-A` `bfdot` indexed lane `0` (`acc += vb . va[0]`).
///
/// # Arguments
///
/// * `acc` - Current `float32x4_t` accumulator vector.
/// * `vb` - Four `bf16x2` right-hand column pairs.
/// * `va` - Broadcast source register whose lane `0` holds the `bf16x2` left-hand pair.
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[inline]
pub(super) unsafe fn aarch64_bfdot_lane0(
    mut acc: std::arch::aarch64::float32x4_t,
    vb: std::arch::aarch64::uint32x4_t,
    va: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `neon,bf16` target feature is enabled by caller verification.
    unsafe {
        core::arch::asm!(
            "bfdot {acc:v}.4s, {vb:v}.8h, {va:v}.2h[0]",
            acc = inout(vreg) acc,
            vb = in(vreg) vb,
            va = in(vreg) va,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Executes `ARMv8.6-A` `bfdot` indexed lane `1` (`acc += vb . va[1]`).
///
/// # Arguments
///
/// * `acc` - Current `float32x4_t` accumulator vector.
/// * `vb` - Four `bf16x2` right-hand column pairs.
/// * `va` - Broadcast source register whose lane `1` holds the `bf16x2` left-hand pair.
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[inline]
pub(super) unsafe fn aarch64_bfdot_lane1(
    mut acc: std::arch::aarch64::float32x4_t,
    vb: std::arch::aarch64::uint32x4_t,
    va: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `neon,bf16` target feature is enabled by caller verification.
    unsafe {
        core::arch::asm!(
            "bfdot {acc:v}.4s, {vb:v}.8h, {va:v}.2h[1]",
            acc = inout(vreg) acc,
            vb = in(vreg) vb,
            va = in(vreg) va,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Executes `ARMv8.6-A` `bfdot` indexed lane `2` (`acc += vb . va[2]`).
///
/// # Arguments
///
/// * `acc` - Current `float32x4_t` accumulator vector.
/// * `vb` - Four `bf16x2` right-hand column pairs.
/// * `va` - Broadcast source register whose lane `2` holds the `bf16x2` left-hand pair.
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[inline]
pub(super) unsafe fn aarch64_bfdot_lane2(
    mut acc: std::arch::aarch64::float32x4_t,
    vb: std::arch::aarch64::uint32x4_t,
    va: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `neon,bf16` target feature is enabled by caller verification.
    unsafe {
        core::arch::asm!(
            "bfdot {acc:v}.4s, {vb:v}.8h, {va:v}.2h[2]",
            acc = inout(vreg) acc,
            vb = in(vreg) vb,
            va = in(vreg) va,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Executes `ARMv8.6-A` `bfdot` indexed lane `3` (`acc += vb . va[3]`).
///
/// # Arguments
///
/// * `acc` - Current `float32x4_t` accumulator vector.
/// * `vb` - Four `bf16x2` right-hand column pairs.
/// * `va` - Broadcast source register whose lane `3` holds the `bf16x2` left-hand pair.
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[inline]
pub(super) unsafe fn aarch64_bfdot_lane3(
    mut acc: std::arch::aarch64::float32x4_t,
    vb: std::arch::aarch64::uint32x4_t,
    va: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `neon,bf16` target feature is enabled by caller verification.
    unsafe {
        core::arch::asm!(
            "bfdot {acc:v}.4s, {vb:v}.8h, {va:v}.2h[3]",
            acc = inout(vreg) acc,
            vb = in(vreg) vb,
            va = in(vreg) va,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// `aarch64` `ARMv8.6-A` `FEAT_BF16` (`BFDOT` / `vbfdotq_f32`) `12x32` `bf16x2` hardware dot-product micro-kernel tiled into zero-spill `6x16` (`24` `float32x4_t`
///
/// accumulator) halves (`96` `bfdot` instructions per `kp` step vs. `320` unpack+FMA instructions).
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` and `bf16` (`FEAT_BF16`) are available, `lhs_pairs` points to
/// `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` points to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
pub(super) unsafe fn microkernel_aarch64_bfdot_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::aarch64::{
        float32x4_t, vaddq_f32, vcombine_u32, vdupq_n_f32, vdupq_n_u32, vld1_u32, vld1q_f32,
        vld1q_u32, vst1q_f32,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let zero_u64 = std::arch::aarch64::vget_low_u32(vdupq_n_u32(0));
    // SAFETY: Each `(row_base, col_base)` quadrant touches 6 rows x 16 cols (`24` `float32x4_t` registers) inside `[f32; 384]`.
    unsafe {
        for row_base in [0_usize, 6_usize] {
            for col_base in [0_usize, 16_usize] {
                let mut rows: [[float32x4_t; 4]; 6] = if mode == MicrokernelAccumMode::DirectAccum {
                    std::array::from_fn(|r| {
                        let base = (row_base + r) * 32 + col_base;
                        [
                            vld1q_f32(c_ptr.add(base)),
                            vld1q_f32(c_ptr.add(base + 4)),
                            vld1q_f32(c_ptr.add(base + 8)),
                            vld1q_f32(c_ptr.add(base + 12)),
                        ]
                    })
                } else {
                    let z = vdupq_n_f32(0.0);
                    [[z; 4]; 6]
                };

                for kp in 0..kc_pairs {
                    let a_ptr = lhs_pairs.add(kp * 12 + row_base);
                    let b_ptr = rhs_pairs.add(kp * 32 + col_base);
                    let a0123 = vld1q_u32(a_ptr);
                    let a45 = vcombine_u32(vld1_u32(a_ptr.add(4)), zero_u64);
                    let b0 = vld1q_u32(b_ptr);
                    let b1 = vld1q_u32(b_ptr.add(4));
                    let b2 = vld1q_u32(b_ptr.add(8));
                    let b3 = vld1q_u32(b_ptr.add(12));

                    rows[0][0] = aarch64_bfdot_lane0(rows[0][0], b0, a0123);
                    rows[0][1] = aarch64_bfdot_lane0(rows[0][1], b1, a0123);
                    rows[0][2] = aarch64_bfdot_lane0(rows[0][2], b2, a0123);
                    rows[0][3] = aarch64_bfdot_lane0(rows[0][3], b3, a0123);

                    rows[1][0] = aarch64_bfdot_lane1(rows[1][0], b0, a0123);
                    rows[1][1] = aarch64_bfdot_lane1(rows[1][1], b1, a0123);
                    rows[1][2] = aarch64_bfdot_lane1(rows[1][2], b2, a0123);
                    rows[1][3] = aarch64_bfdot_lane1(rows[1][3], b3, a0123);

                    rows[2][0] = aarch64_bfdot_lane2(rows[2][0], b0, a0123);
                    rows[2][1] = aarch64_bfdot_lane2(rows[2][1], b1, a0123);
                    rows[2][2] = aarch64_bfdot_lane2(rows[2][2], b2, a0123);
                    rows[2][3] = aarch64_bfdot_lane2(rows[2][3], b3, a0123);

                    rows[3][0] = aarch64_bfdot_lane3(rows[3][0], b0, a0123);
                    rows[3][1] = aarch64_bfdot_lane3(rows[3][1], b1, a0123);
                    rows[3][2] = aarch64_bfdot_lane3(rows[3][2], b2, a0123);
                    rows[3][3] = aarch64_bfdot_lane3(rows[3][3], b3, a0123);

                    rows[4][0] = aarch64_bfdot_lane0(rows[4][0], b0, a45);
                    rows[4][1] = aarch64_bfdot_lane0(rows[4][1], b1, a45);
                    rows[4][2] = aarch64_bfdot_lane0(rows[4][2], b2, a45);
                    rows[4][3] = aarch64_bfdot_lane0(rows[4][3], b3, a45);

                    rows[5][0] = aarch64_bfdot_lane1(rows[5][0], b0, a45);
                    rows[5][1] = aarch64_bfdot_lane1(rows[5][1], b1, a45);
                    rows[5][2] = aarch64_bfdot_lane1(rows[5][2], b2, a45);
                    rows[5][3] = aarch64_bfdot_lane1(rows[5][3], b3, a45);
                }

                for (r, &[c0, c1, c2, c3]) in rows.iter().enumerate() {
                    let base = (row_base + r) * 32 + col_base;
                    let d0 = c_ptr.add(base);
                    let d1 = c_ptr.add(base + 4);
                    let d2 = c_ptr.add(base + 8);
                    let d3 = c_ptr.add(base + 12);
                    if mode == MicrokernelAccumMode::BlockAccum {
                        vst1q_f32(d0, vaddq_f32(vld1q_f32(d0), c0));
                        vst1q_f32(d1, vaddq_f32(vld1q_f32(d1), c1));
                        vst1q_f32(d2, vaddq_f32(vld1q_f32(d2), c2));
                        vst1q_f32(d3, vaddq_f32(vld1q_f32(d3), c3));
                    } else {
                        vst1q_f32(d0, c0);
                        vst1q_f32(d1, c1);
                        vst1q_f32(d2, c2);
                        vst1q_f32(d3, c3);
                    }
                }
            }
        }
    }
}

/// `aarch64` `NEON` (`vfmaq_f32`) `12x32` `bf16x2` unpack-FMA micro-kernel tiled into zero-spill `6x8` (`12` `float32x4_t` accumulator) sub-tiles over `2`-byte/element
///
/// `bf16x2` panels.
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available, `lhs_pairs` points to `>= kc_pairs * 12` readable `u32`
/// words, and `rhs_pairs` points to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn microkernel_aarch64_neon_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::aarch64::{
        vaddq_f32, vandq_u32, vdupq_n_f32, vdupq_n_u32, vfmaq_n_f32, vld1q_f32, vld1q_u32,
        vreinterpretq_f32_u32, vshlq_n_u32, vst1q_f32,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let hi_mask = vdupq_n_u32(0xFFFF_0000);
    // SAFETY: Each `(row_base, col_base)` sub-tile touches 6 rows x 8 cols inside `[f32; 384]`.
    unsafe {
        for row_base in [0_usize, 6_usize] {
            for col_base in [0_usize, 8_usize, 16_usize, 24_usize] {
                let mut rows: [[_; 2]; 6] = if mode == MicrokernelAccumMode::DirectAccum {
                    std::array::from_fn(|r| {
                        let base = (row_base + r) * 32 + col_base;
                        [vld1q_f32(c_ptr.add(base)), vld1q_f32(c_ptr.add(base + 4))]
                    })
                } else {
                    let z = vdupq_n_f32(0.0);
                    [[z, z]; 6]
                };

                for kp in 0..kc_pairs {
                    let a_ptr = lhs_pairs.add(kp * 12 + row_base);
                    let b_ptr = rhs_pairs.add(kp * 32 + col_base);
                    let b0_raw = vld1q_u32(b_ptr);
                    let b1_raw = vld1q_u32(b_ptr.add(4));
                    let b0_even = vreinterpretq_f32_u32(vshlq_n_u32::<16>(b0_raw));
                    let b0_odd = vreinterpretq_f32_u32(vandq_u32(b0_raw, hi_mask));
                    let b1_even = vreinterpretq_f32_u32(vshlq_n_u32::<16>(b1_raw));
                    let b1_odd = vreinterpretq_f32_u32(vandq_u32(b1_raw, hi_mask));

                    for (r, [c0, c1]) in rows.iter_mut().enumerate() {
                        let ap = *a_ptr.add(r);
                        let a_even = f32::from_bits(ap << 16);
                        let a_odd = f32::from_bits(ap & 0xFFFF_0000);
                        *c0 = vfmaq_n_f32(vfmaq_n_f32(*c0, b0_even, a_even), b0_odd, a_odd);
                        *c1 = vfmaq_n_f32(vfmaq_n_f32(*c1, b1_even, a_even), b1_odd, a_odd);
                    }
                }

                for (r, &[c0, c1]) in rows.iter().enumerate() {
                    let base = (row_base + r) * 32 + col_base;
                    let d0 = c_ptr.add(base);
                    let d1 = c_ptr.add(base + 4);
                    if mode == MicrokernelAccumMode::BlockAccum {
                        vst1q_f32(d0, vaddq_f32(vld1q_f32(d0), c0));
                        vst1q_f32(d1, vaddq_f32(vld1q_f32(d1), c1));
                    } else {
                        vst1q_f32(d0, c0);
                        vst1q_f32(d1, c1);
                    }
                }
            }
        }
    }
}

/// Portable safe `12x32` interleaved `bf16x2` (`u32`) dot-product micro-kernel
/// (`SimdIsaLevel::ScalarPortable` reference twin).
///
/// # Arguments
///
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
#[inline]
pub fn microkernel_bf16_pair_portable_12x32(
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    c_tile: &mut [f32; 384],
) {
    for (a_step, b_step) in lhs_pairs
        .chunks_exact(12)
        .zip(rhs_pairs.chunks_exact(32))
        .take(kc_pairs)
    {
        for (&a_pair, c_row) in a_step.iter().zip(c_tile.chunks_exact_mut(32)) {
            let a0 = f32::from_bits(a_pair << 16);
            let a1 = f32::from_bits(a_pair & 0xFFFF_0000);
            for (c_slot, &b_pair) in c_row.iter_mut().zip(b_step.iter()) {
                let b0 = f32::from_bits(b_pair << 16);
                let b1 = f32::from_bits(b_pair & 0xFFFF_0000);
                *c_slot += a0.mul_add(b0, a1 * b1);
            }
        }
    }
}

/// Executes [`microkernel_bf16_pair_portable_12x32`] under `mode` (`DirectAccum`, `BlockOverwrite`, `BlockAccum`).
///
/// # Arguments
///
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing accumulator zeroing vs addition.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
#[inline]
pub(super) fn microkernel_bf16_pair_portable_12x32_mode(
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    match mode {
        MicrokernelAccumMode::DirectAccum => {
            microkernel_bf16_pair_portable_12x32(lhs_pairs, rhs_pairs, kc_pairs, c_tile);
        }
        MicrokernelAccumMode::BlockOverwrite => {
            c_tile.fill(0.0_f32);
            microkernel_bf16_pair_portable_12x32(lhs_pairs, rhs_pairs, kc_pairs, c_tile);
        }
        MicrokernelAccumMode::BlockAccum => {
            let mut step = [0.0_f32; 384];
            microkernel_bf16_pair_portable_12x32(lhs_pairs, rhs_pairs, kc_pairs, &mut step);
            for (d, &s) in c_tile.iter_mut().zip(step.iter()) {
                *d += s;
            }
        }
    }
}

/// Validates packed `12x32` `bf16x2` (`u32`) micro-panel bounds and `384`-element accumulator slice.
///
/// # Arguments
///
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `c_buf` - Output accumulator buffer requiring `>= 384` `f32` elements.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if any slice is shorter than required.
pub const fn validate_bf16_pair_microkernel_bounds(
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    c_buf: &[f32],
) -> LibTpuResult<()> {
    let req_lhs = kc_pairs.saturating_mul(12);
    if lhs_pairs.len() < req_lhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "lhs_bf16x2_micro_panel",
            expected_bytes: req_lhs.saturating_mul(4),
            actual_bytes: lhs_pairs.len().saturating_mul(4),
        });
    }
    let req_rhs = kc_pairs.saturating_mul(32);
    if rhs_pairs.len() < req_rhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "rhs_bf16x2_micro_panel",
            expected_bytes: req_rhs.saturating_mul(4),
            actual_bytes: rhs_pairs.len().saturating_mul(4),
        });
    }
    if c_buf.len() < 384 {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "c_bf16x2_micro_tile",
            expected_bytes: 384 * 4,
            actual_bytes: c_buf.len().saturating_mul(4),
        });
    }
    Ok(())
}

/// Dispatches `x86_64` `BF16` pair micro-kernels (`AVX2`, `AVX-512FMA`, `AVX-512_BF16`, `AMX-BF16`),
///
/// returning `true` if a hardware `x86_64` kernel handled the tile or `false` to fall back to `ScalarPortable`.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `lhs_pairs` - Validated `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Validated `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs.
/// * `mode` - [`MicrokernelAccumMode`] accumulation strategy.
/// * `c_buf` - Mutable `384`-element `f32` stack accumulator buffer.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn try_dispatch_x86_bf16_pair_microkernel_mode(
    isa: SimdIsaLevel,
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_buf: &mut [f32; 384],
) -> bool {
    let caps = cached_x86_microkernel_caps();
    let a_ptr = lhs_pairs.as_ptr();
    let b_ptr = rhs_pairs.as_ptr();
    match isa {
        SimdIsaLevel::X86Avx2Fma if (caps & X86_MICROKERNEL_CAP_AVX2_FMA) != 0 => {
            // SAFETY: `avx2` + `fma` detected and panel bounds verified by caller.
            unsafe {
                microkernel_x86_avx2_bf16_pair_12x32_mode(a_ptr, b_ptr, kc_pairs, mode, c_buf);
            }
            true
        }
        SimdIsaLevel::X86Avx512Fma if (caps & X86_MICROKERNEL_CAP_AVX512_BW_VL) != 0 => {
            // SAFETY: `avx512f/bw/vl` detected and panel bounds verified by caller.
            unsafe {
                microkernel_x86_avx512_fma_bf16_pair_12x32_mode(
                    a_ptr, b_ptr, kc_pairs, mode, c_buf,
                );
            }
            true
        }
        SimdIsaLevel::X86AmxBf16
            if (caps & (X86_MICROKERNEL_CAP_AMX_BF16 | X86_MICROKERNEL_CAP_AVX512_BF16))
                == (X86_MICROKERNEL_CAP_AMX_BF16 | X86_MICROKERNEL_CAP_AVX512_BF16) =>
        {
            // SAFETY: Both `AMX-BF16` (`XTILEDATA` OS grant) and `AVX-512_BF16` tail support verified.
            unsafe {
                microkernel_x86_amx_bf16_12x32_mode(a_ptr, b_ptr, kc_pairs, mode, c_buf);
            }
            true
        }
        SimdIsaLevel::X86Avx512Bf16 | SimdIsaLevel::X86Avx512Fp16Fp8 | SimdIsaLevel::X86AmxBf16
            if (caps & X86_MICROKERNEL_CAP_AVX512_BF16) != 0 =>
        {
            // SAFETY: `avx512bf16` + `avx512f/bw/vl` detected and panel bounds verified by caller.
            unsafe {
                microkernel_x86_avx512_bf16_12x32_mode(a_ptr, b_ptr, kc_pairs, mode, c_buf);
            }
            true
        }
        SimdIsaLevel::X86Avx512Fma
        | SimdIsaLevel::X86Avx512Bf16
        | SimdIsaLevel::X86Avx512Fp16Fp8
            if (caps & X86_MICROKERNEL_CAP_AVX512F) != 0 =>
        {
            // SAFETY: `avx512f` detected and panel bounds verified by caller.
            unsafe {
                microkernel_x86_avx512f_bf16_pair_12x32_mode(a_ptr, b_ptr, kc_pairs, mode, c_buf);
            }
            true
        }
        _ => false,
    }
}

/// Internal `FEAT_BF16`-parameterized dispatcher for `12x32` `bf16x2` (`u32`) micro-kernels.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `feat_bf16_available` - Runtime `FEAT_BF16` availability (`false` selects `NEON` `f32` pair fallback).
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_buf` - Mutable `384`-element `f32` stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_pairs` or `rhs_pairs` is shorter than required.
///
/// # Safety
///
/// When `feat_bf16_available` is `true` on `aarch64`, the host CPU must support `FEAT_BF16`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dispatch_bf16_pair_microkernel_mode_with_feat(
    isa: SimdIsaLevel,
    feat_bf16_available: bool,
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    validate_bf16_pair_microkernel_bounds(lhs_pairs, rhs_pairs, kc_pairs, c_buf)?;
    match isa {
        SimdIsaLevel::ScalarPortable | SimdIsaLevel::WasmSimd128 => {
            microkernel_bf16_pair_portable_12x32_mode(lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf);
        }
        SimdIsaLevel::Aarch64Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: Panel bounds verified above and `neon` is mandatory on 64-bit `aarch64`.
                unsafe {
                    microkernel_aarch64_neon_bf16_pair_12x32_mode(
                        lhs_pairs.as_ptr(),
                        rhs_pairs.as_ptr(),
                        kc_pairs,
                        mode,
                        c_buf,
                    );
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                microkernel_bf16_pair_portable_12x32_mode(
                    lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf,
                );
            }
        }
        SimdIsaLevel::Aarch64NeonBf16 => {
            #[cfg(target_arch = "aarch64")]
            {
                if feat_bf16_available {
                    // SAFETY: Panel bounds verified above and `FEAT_BF16` (`neon,bf16`) verified by caller.
                    unsafe {
                        microkernel_aarch64_bfdot_bf16_pair_12x32_mode(
                            lhs_pairs.as_ptr(),
                            rhs_pairs.as_ptr(),
                            kc_pairs,
                            mode,
                            c_buf,
                        );
                    }
                } else {
                    // SAFETY: Panel bounds verified above and `neon` is mandatory on 64-bit `aarch64`.
                    unsafe {
                        microkernel_aarch64_neon_bf16_pair_12x32_mode(
                            lhs_pairs.as_ptr(),
                            rhs_pairs.as_ptr(),
                            kc_pairs,
                            mode,
                            c_buf,
                        );
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = feat_bf16_available;
                microkernel_bf16_pair_portable_12x32_mode(
                    lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf,
                );
            }
        }
        SimdIsaLevel::X86Avx2Fma
        | SimdIsaLevel::X86Avx512Fma
        | SimdIsaLevel::X86Avx512Bf16
        | SimdIsaLevel::X86Avx512Fp16Fp8
        | SimdIsaLevel::X86AmxBf16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if !try_dispatch_x86_bf16_pair_microkernel_mode(
                    isa, lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf,
                ) {
                    microkernel_bf16_pair_portable_12x32_mode(
                        lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf,
                    );
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                microkernel_bf16_pair_portable_12x32_mode(
                    lhs_pairs, rhs_pairs, kc_pairs, mode, c_buf,
                );
            }
        }
    }
    Ok(())
}

/// Internal mode-parameterized dispatcher for `12x32` `bf16x2` (`u32`) micro-kernels.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_buf` - Mutable `384`-element `f32` stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_pairs` or `rhs_pairs` is shorter than required.
#[inline]
pub(super) fn dispatch_bf16_pair_microkernel_mode(
    isa: SimdIsaLevel,
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    // SAFETY: `detect_aarch64_feat_bf16()` probes runtime `FEAT_BF16` support on `aarch64`.
    unsafe {
        dispatch_bf16_pair_microkernel_mode_with_feat(
            isa,
            detect_aarch64_feat_bf16(),
            lhs_pairs,
            rhs_pairs,
            kc_pairs,
            mode,
            c_buf,
        )
    }
}

/// Dispatches the checked `12x32` interleaved `bf16x2` (`u32`) dot-product micro-kernel
/// (`_mm512_dpbf16_ps`, `_mm512_fmadd_ps`, `_mm256_fmadd_ps`, `vfmaq_f32`, or portable twin).
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant (`SimdIsaLevel::ScalarPortable` forces portable twin).
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `c_buf` - Mutable `384`-element `f32` stack accumulator buffer (`C += A * B`).
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_pairs` or `rhs_pairs` is shorter than required.
#[inline]
pub fn dispatch_packed_bf16_pair_microkernel_checked(
    isa: SimdIsaLevel,
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    c_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    dispatch_bf16_pair_microkernel_mode(
        isa,
        lhs_pairs,
        rhs_pairs,
        kc_pairs,
        MicrokernelAccumMode::DirectAccum,
        c_buf,
    )
}

/// Evaluates one `KC`-bounded `12x32` `bf16x2` (`u32`) block starting from `+0.0` in registers.
///
/// Overwrites (`overwrite_dest == true`) or vector-accumulates (`overwrite_dest == false`) into
/// `acc_buf` in `SystolicTile128` reduction order with zero `c_tile` stalls.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `lhs_pairs` - Packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel slice.
/// * `rhs_pairs` - Packed `kc_pairs x 32` right-hand `bf16x2` (`u32`) micro-panel slice.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `overwrite_dest` - When `true` (`pc_blk == 0`), overwrites `acc_buf`; when `false`, vector-adds onto `acc_buf`.
/// * `acc_buf` - Mutable `384`-element `f32` stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_pairs` or `rhs_pairs` is shorter than required.
#[inline]
pub fn accumulate_bf16_pair_block_12x32_checked(
    isa: SimdIsaLevel,
    lhs_pairs: &[u32],
    rhs_pairs: &[u32],
    kc_pairs: usize,
    overwrite_dest: bool,
    acc_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    let mode = if overwrite_dest {
        MicrokernelAccumMode::BlockOverwrite
    } else {
        MicrokernelAccumMode::BlockAccum
    };
    dispatch_bf16_pair_microkernel_mode(isa, lhs_pairs, rhs_pairs, kc_pairs, mode, acc_buf)
}

/// Internal mode-parameterized dispatcher for packed `f32` `MR x NR` micro-kernels.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `lhs_panel` - Packed `mr x kc` left-hand `f32` micro-panel slice.
/// * `rhs_panel` - Packed `kc x nr` right-hand `f32` micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_buf` - Mutable `384`-element stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_panel` or `rhs_panel` is shorter than `kc * mr` / `kc * nr`.
#[allow(clippy::too_many_lines)]
#[inline]
pub(super) fn dispatch_f32_microkernel_mode(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    mode: MicrokernelAccumMode,
    c_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    let (mr, nr) = validate_microkernel_panel_bounds(isa, lhs_panel, rhs_panel, kc, c_buf)?;
    match isa {
        SimdIsaLevel::ScalarPortable => {
            let mut fallback32 = [0.0_f32; 32];
            let c32 = c_buf.first_chunk_mut::<32>().unwrap_or(&mut fallback32);
            match mode {
                MicrokernelAccumMode::DirectAccum => {
                    microkernel_scalar_portable_4x8(lhs_panel, rhs_panel, kc, c32);
                }
                MicrokernelAccumMode::BlockOverwrite => {
                    c32.fill(0.0_f32);
                    microkernel_scalar_portable_4x8(lhs_panel, rhs_panel, kc, c32);
                }
                MicrokernelAccumMode::BlockAccum => {
                    let mut step = [0.0_f32; 32];
                    microkernel_scalar_portable_4x8(lhs_panel, rhs_panel, kc, &mut step);
                    for (d, &s) in c32.iter_mut().zip(step.iter()) {
                        *d += s;
                    }
                }
            }
            return Ok(());
        }
        SimdIsaLevel::WasmSimd128 => {
            let mut fallback48 = [0.0_f32; 48];
            let c48 = c_buf.first_chunk_mut::<48>().unwrap_or(&mut fallback48);
            #[cfg(target_arch = "wasm32")]
            {
                if cfg!(target_feature = "simd128") {
                    // SAFETY: `validate_microkernel_panel_bounds` verified `lhs_panel.len() >= kc * 4`
                    // and `rhs_panel.len() >= kc * 12`, and `simd128` is enabled.
                    unsafe {
                        microkernel_wasm_simd128_4x12_mode(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            mode,
                            c48,
                        );
                    }
                    return Ok(());
                }
            }
            microkernel_wasm_simd128_portable(lhs_panel, rhs_panel, kc, mode, c48);
            return Ok(());
        }
        SimdIsaLevel::Aarch64Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                let mut fallback96 = [0.0_f32; 96];
                let c96 = c_buf.first_chunk_mut::<96>().unwrap_or(&mut fallback96);
                // SAFETY: `validate_microkernel_panel_bounds` verified `lhs_panel.len() >= kc * 8`
                // and `rhs_panel.len() >= kc * 12`, and `neon` is mandatory on 64-bit `aarch64`.
                unsafe {
                    microkernel_aarch64_neon_8x12_mode(
                        lhs_panel.as_ptr(),
                        rhs_panel.as_ptr(),
                        kc,
                        mode,
                        c96,
                    );
                }
                return Ok(());
            }
        }
        SimdIsaLevel::Aarch64NeonBf16 => {
            #[cfg(target_arch = "aarch64")]
            {
                let mut fallback128 = [0.0_f32; 128];
                let c128 = c_buf.first_chunk_mut::<128>().unwrap_or(&mut fallback128);
                // SAFETY: `validate_microkernel_panel_bounds` verified `lhs_panel.len() >= kc * 8`
                // and `rhs_panel.len() >= kc * 16`, and `neon` is mandatory on 64-bit `aarch64`.
                unsafe {
                    microkernel_aarch64_neon_8x16_mode(
                        lhs_panel.as_ptr(),
                        rhs_panel.as_ptr(),
                        kc,
                        mode,
                        c128,
                    );
                }
                return Ok(());
            }
        }
        SimdIsaLevel::X86Avx2Fma => {
            #[cfg(target_arch = "x86_64")]
            {
                if (cached_x86_microkernel_caps() & X86_MICROKERNEL_CAP_AVX2_FMA) != 0 {
                    let mut fallback96 = [0.0_f32; 96];
                    let c96 = c_buf.first_chunk_mut::<96>().unwrap_or(&mut fallback96);
                    // SAFETY: `avx2` + `fma` detected and panel bounds verified above.
                    unsafe {
                        microkernel_x86_avx2_fma_6x16_mode(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            mode,
                            c96,
                        );
                    }
                    return Ok(());
                }
            }
        }
        SimdIsaLevel::X86Avx512Fma
        | SimdIsaLevel::X86Avx512Bf16
        | SimdIsaLevel::X86Avx512Fp16Fp8
        | SimdIsaLevel::X86AmxBf16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if (cached_x86_microkernel_caps() & X86_MICROKERNEL_CAP_AVX512F) != 0 {
                    // SAFETY: `avx512f` detected and panel bounds verified above.
                    unsafe {
                        microkernel_x86_avx512_12x32_mode(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            mode,
                            c_buf,
                        );
                    }
                    return Ok(());
                }
            }
        }
    }
    let tile_len = mr * nr;
    match mode {
        MicrokernelAccumMode::DirectAccum => {
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, mr, nr, c_buf);
        }
        MicrokernelAccumMode::BlockOverwrite => {
            for v in c_buf.iter_mut().take(tile_len) {
                *v = 0.0_f32;
            }
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, mr, nr, c_buf);
        }
        MicrokernelAccumMode::BlockAccum => {
            let mut step = [0.0_f32; 384];
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, mr, nr, &mut step);
            for (d, &s) in c_buf.iter_mut().take(tile_len).zip(step.iter()) {
                *d += s;
            }
        }
    }
    Ok(())
}

/// Dispatches the checked `MR x NR` micro-kernel for `isa` over packed panels `lhs_panel` and
/// `rhs_panel`, accumulating into `c_buf[0 .. mr * nr]`.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `lhs_panel` - Packed `mr x kc` left-hand micro-panel slice.
/// * `rhs_panel` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `c_buf` - Mutable `384`-element stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_panel` or `rhs_panel` is shorter than `kc * mr` / `kc * nr`.
#[inline]
pub fn dispatch_packed_microkernel_checked(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    c_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    dispatch_f32_microkernel_mode(
        isa,
        lhs_panel,
        rhs_panel,
        kc,
        MicrokernelAccumMode::DirectAccum,
        c_buf,
    )
}

/// `aarch64` `NEON` (`ARMv8.0`–`8.5` without `+bf16`) skinny-`M` `BF16 -> F32` row FMA kernel using
/// `vshll_n_u16::<16>` / `vshll_high_n_u16::<16>` in-register `bf16 -> f32` expansion + `vfmaq_n_f32`.
///
/// # Arguments
///
/// * `acc_ptr` - Mutable pointer to `[m, acc_stride]` `f32` tile accumulators.
/// * `acc_stride` - Row stride of `acc_ptr` in `f32` elements (`>= nc`).
/// * `lhs_col_vals` - `[m]` `f32` scalar multipliers `A[0..m, ki]`.
/// * `rhs_bf16_ptr` - Source `BF16` row pointer (`>= nc * 2` readable bytes).
/// * `nc` - Number of columns to accumulate (`<= acc_stride`).
///
/// # Safety
///
/// Caller must verify `neon` is available, `acc_ptr` has `>= lhs_col_vals.len() * acc_stride` writable
/// `f32` elements (`acc_stride >= nc`), and `rhs_bf16_ptr` has `>= nc * 2` readable bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn microkernel_aarch64_neon_skinny_bf16_row_fma(
    acc_ptr: *mut f32,
    acc_stride: usize,
    lhs_col_vals: &[f32],
    rhs_bf16_ptr: *const u8,
    nc: usize,
) -> usize {
    use std::arch::aarch64::{
        vfmaq_n_f32, vget_low_u16, vld1q_f32, vld1q_u8, vreinterpretq_f32_u32,
        vreinterpretq_u16_u8, vshll_high_n_u16, vshll_n_u16, vst1q_f32,
    };

    let vec_cols = nc & !7_usize;
    let m = lhs_col_vals.len();
    let mut j = 0_usize;
    while j < vec_cols {
        // SAFETY: `j + 8 <= nc <= acc_stride`, `rhs_bf16_ptr` has `>= nc * 2` bytes, and `acc_ptr`
        // has `m * acc_stride` writable `f32` elements.
        unsafe {
            let raw_b = vreinterpretq_u16_u8(vld1q_u8(rhs_bf16_ptr.add(j * 2)));
            let b_lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw_b)));
            let b_hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(raw_b));
            for (mi, &a_val) in lhs_col_vals.iter().take(m).enumerate() {
                let row_p = acc_ptr.add(mi * acc_stride + j);
                let c0 = vld1q_f32(row_p);
                let c1 = vld1q_f32(row_p.add(4));
                vst1q_f32(row_p, vfmaq_n_f32(c0, b_lo, a_val));
                vst1q_f32(row_p.add(4), vfmaq_n_f32(c1, b_hi, a_val));
            }
        }
        j += 8;
    }
    vec_cols
}

/// `x86_64` `AVX2+FMA` skinny-`M` `BF16 -> F32` row FMA kernel using `_mm256_cvtepu16_epi32` +
/// `_mm256_slli_epi32(..., 16)` + `_mm256_fmadd_ps`.
///
/// # Arguments
///
/// * `acc_ptr` - Mutable pointer to `[m, acc_stride]` `f32` tile accumulators.
/// * `acc_stride` - Row stride of `acc_ptr` in `f32` elements (`>= nc`).
/// * `lhs_col_vals` - `[m]` `f32` scalar multipliers `A[0..m, ki]`.
/// * `rhs_bf16_ptr` - Source `BF16` row pointer (`>= nc * 2` readable bytes).
/// * `nc` - Number of columns to accumulate (`<= acc_stride`).
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` at runtime and ensure `acc_ptr` has `>= m * acc_stride`
/// writable `f32` elements and `rhs_bf16_ptr` has `>= nc * 2` readable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn microkernel_x86_avx2_skinny_bf16_row_fma(
    acc_ptr: *mut f32,
    acc_stride: usize,
    lhs_col_vals: &[f32],
    rhs_bf16_ptr: *const u8,
    nc: usize,
) -> usize {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_set1_ps, _mm256_slli_epi32, _mm256_storeu_ps,
    };

    let vec_cols = nc & !7_usize;
    let m = lhs_col_vals.len();
    let mut j = 0_usize;
    while j < vec_cols {
        // SAFETY: `j + 8 <= nc`, `avx2,fma` verified by caller, and pointers within bounds.
        unsafe {
            let raw_u16 = _mm_loadu_si128(rhs_bf16_ptr.add(j * 2).cast());
            let b_vec = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw_u16), 16));
            for (mi, &a_val) in lhs_col_vals.iter().take(m).enumerate() {
                let row_p = acc_ptr.add(mi * acc_stride + j);
                let c_vec = _mm256_loadu_ps(row_p);
                let a_vec = _mm256_set1_ps(a_val);
                _mm256_storeu_ps(row_p, _mm256_fmadd_ps(a_vec, b_vec, c_vec));
            }
        }
        j += 8;
    }
    vec_cols
}

/// Dispatches skinny-`M` (`M <= 32`) contiguous `BF16` row FMA accumulation `acc[mi, j] += lhs_col_vals[mi] * bf16_to_f32(rhs_bf16_row[j])`
/// across `isa` (`NEON`, `AVX2+FMA`, or `SimdIsaLevel::ScalarPortable`).
///
/// # Arguments
///
/// * `isa` - Active [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces pure scalar execution).
/// * `acc` - Mutable `[m * acc_stride]` `f32` accumulator buffer.
/// * `acc_stride` - Row stride of `acc` (`>= nc`).
/// * `lhs_col_vals` - `[m]` `f32` multipliers for the current `K` index.
/// * `rhs_bf16_row` - Contiguous little-endian `BF16` bytes (`len >= nc * 2`).
/// * `nc` - Active column width (`<= acc_stride`).
#[inline]
pub fn dispatch_skinny_bf16_row_fma_with_isa(
    isa: SimdIsaLevel,
    acc: &mut [f32],
    acc_stride: usize,
    lhs_col_vals: &[f32],
    rhs_bf16_row: &[u8],
    nc: usize,
) {
    let m = lhs_col_vals.len();
    let eff_nc = nc.min(acc_stride).min(rhs_bf16_row.len() / 2);
    if m == 0 || eff_nc == 0 || acc.len() < m.saturating_mul(acc_stride) {
        return;
    }
    #[allow(clippy::branches_sharing_code)]
    let done = if isa == SimdIsaLevel::ScalarPortable {
        0_usize
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: Bounds verified above and `neon` is mandatory on 64-bit `aarch64`.
            unsafe {
                microkernel_aarch64_neon_skinny_bf16_row_fma(
                    acc.as_mut_ptr(),
                    acc_stride,
                    lhs_col_vals,
                    rhs_bf16_row.as_ptr(),
                    eff_nc,
                )
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: Bounds verified above and `avx2` + `fma` verified at runtime.
                unsafe {
                    microkernel_x86_avx2_skinny_bf16_row_fma(
                        acc.as_mut_ptr(),
                        acc_stride,
                        lhs_col_vals,
                        rhs_bf16_row.as_ptr(),
                        eff_nc,
                    )
                }
            } else {
                0_usize
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            0_usize
        }
    };
    for col in done..eff_nc {
        let bv = rhs_bf16_row
            .get(col * 2..col * 2 + 2)
            .and_then(|s| s.first_chunk::<2>())
            .map_or(0.0_f32, |&[b0, b1]| {
                f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16)
            });
        for (mi, &a_val) in lhs_col_vals.iter().enumerate() {
            for dst in acc.iter_mut().skip(mi * acc_stride + col).take(1) {
                *dst = a_val.mul_add(bv, *dst);
            }
        }
    }
}

/// `aarch64` `NEON` 16-lane unrolled `f32` FMA AXPY (`acc[j] += scalar * rhs[j]`).
///
/// # Arguments
///
/// * `acc_ptr` - Destination `f32` pointer (`>= len` floats).
/// * `rhs_ptr` - Source `f32` pointer (`>= len` floats).
/// * `scalar` - Broadcast `f32` multiplier.
/// * `len` - Element count.
///
/// # Safety
///
/// Caller must verify `neon` is available and both `acc_ptr` and `rhs_ptr` span `>= len` floats.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn microkernel_aarch64_neon_f32_fma_axpy(
    acc_ptr: *mut f32,
    rhs_ptr: *const f32,
    scalar: f32,
    len: usize,
) -> usize {
    use std::arch::aarch64::{vfmaq_n_f32, vld1q_f32, vst1q_f32};
    let vec16 = len & !15_usize;
    let mut j = 0_usize;
    while j < vec16 {
        // SAFETY: `j + 16 <= len`; `acc_ptr` and `rhs_ptr` hold `>= len` valid `f32` values.
        unsafe {
            let c0 = vld1q_f32(acc_ptr.add(j));
            let c1 = vld1q_f32(acc_ptr.add(j + 4));
            let c2 = vld1q_f32(acc_ptr.add(j + 8));
            let c3 = vld1q_f32(acc_ptr.add(j + 12));
            let b0 = vld1q_f32(rhs_ptr.add(j));
            let b1 = vld1q_f32(rhs_ptr.add(j + 4));
            let b2 = vld1q_f32(rhs_ptr.add(j + 8));
            let b3 = vld1q_f32(rhs_ptr.add(j + 12));
            vst1q_f32(acc_ptr.add(j), vfmaq_n_f32(c0, b0, scalar));
            vst1q_f32(acc_ptr.add(j + 4), vfmaq_n_f32(c1, b1, scalar));
            vst1q_f32(acc_ptr.add(j + 8), vfmaq_n_f32(c2, b2, scalar));
            vst1q_f32(acc_ptr.add(j + 12), vfmaq_n_f32(c3, b3, scalar));
        }
        j += 16;
    }
    vec16
}

/// Dispatches 4-vector unrolled `f32` FMA AXPY `acc[j] += scalar * rhs[j]` across `isa`.
///
/// # Arguments
///
/// * `isa` - Active [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces scalar `mul_add`).
/// * `acc` - Mutable destination `f32` slice.
/// * `rhs` - Source `f32` slice.
/// * `scalar` - Broadcast `f32` multiplier.
#[inline]
pub fn dispatch_skinny_f32_fma_axpy_with_isa(
    isa: SimdIsaLevel,
    acc: &mut [f32],
    rhs: &[f32],
    scalar: f32,
) {
    let n = acc.len().min(rhs.len());
    #[allow(clippy::branches_sharing_code)]
    let done = if isa == SimdIsaLevel::ScalarPortable {
        0_usize
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `n <= acc.len().min(rhs.len())` and `neon` is mandatory on `aarch64`.
            unsafe {
                microkernel_aarch64_neon_f32_fma_axpy(acc.as_mut_ptr(), rhs.as_ptr(), scalar, n)
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            0_usize
        }
    };
    for (d, &bv) in acc
        .get_mut(done..n)
        .unwrap_or(&mut [])
        .iter_mut()
        .zip(rhs.get(done..n).unwrap_or(&[]))
    {
        *d = scalar.mul_add(bv, *d);
    }
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{
        SimdIsaLevel, dispatch_skinny_bf16_row_fma_with_isa, dispatch_skinny_f32_fma_axpy_with_isa,
    };

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
        let lhs = [0.5_f32, -1.25_f32, 2.0_f32, 0.75_f32];
        let mut rhs_bf16 = Vec::with_capacity(38);
        for i in 0..19_u16 {
            let v = half::bf16::from_f32((f32::from(i) - 8.0) * 0.125);
            rhs_bf16.extend_from_slice(&v.to_le_bytes());
        }
        let mut acc_scalar = vec![0.25_f32; 4 * 24];
        let mut acc_simd = acc_scalar.clone();
        dispatch_skinny_bf16_row_fma_with_isa(
            SimdIsaLevel::ScalarPortable,
            &mut acc_scalar,
            24,
            &lhs,
            &rhs_bf16,
            19,
        );
        dispatch_skinny_bf16_row_fma_with_isa(
            SimdIsaLevel::Aarch64Neon,
            &mut acc_simd,
            24,
            &lhs,
            &rhs_bf16,
            19,
        );
        for (a, b) in acc_scalar.iter().zip(acc_simd.iter()) {
            assert!((a - b).abs() <= 1.0e-6);
        }
        // Exercise early-return guard on empty slice, zero active columns, and short accumulator
        dispatch_skinny_bf16_row_fma_with_isa(
            SimdIsaLevel::ScalarPortable,
            &mut [],
            0,
            &[],
            &[],
            0,
        );
        dispatch_skinny_bf16_row_fma_with_isa(
            SimdIsaLevel::ScalarPortable,
            &mut acc_scalar,
            24,
            &lhs,
            &[],
            0,
        );
        let mut short_acc = [0.0_f32; 3];
        dispatch_skinny_bf16_row_fma_with_isa(
            SimdIsaLevel::ScalarPortable,
            &mut short_acc,
            4,
            &lhs,
            &rhs_bf16,
            2,
        );

        let rhs_f32: Vec<f32> = (0_u16..21)
            .map(|k| f32::from(k).mul_add(0.25, -1.5))
            .collect();
        let mut ax_scalar = vec![1.0_f32; 21];
        let mut ax_simd = ax_scalar.clone();
        dispatch_skinny_f32_fma_axpy_with_isa(
            SimdIsaLevel::ScalarPortable,
            &mut ax_scalar,
            &rhs_f32,
            -0.5,
        );
        dispatch_skinny_f32_fma_axpy_with_isa(
            SimdIsaLevel::Aarch64Neon,
            &mut ax_simd,
            &rhs_f32,
            -0.5,
        );
        for (a, b) in ax_scalar.iter().zip(ax_simd.iter()) {
            assert!((a - b).abs() <= 1.0e-6);
        }
    }
}
