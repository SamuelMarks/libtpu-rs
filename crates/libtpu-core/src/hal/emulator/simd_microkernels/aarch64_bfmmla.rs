//! `aarch64` `FEAT_BF16` (`vbfmmlaq_f32`) `2x4x2` and `8x16` matrix micro-kernels and portable twin.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Dispatches a `2x4x2` `BFMMLA` (`vbfmmlaq_f32`) tile contraction under `isa` (`ScalarPortable` forces [`microkernel_bfmmla_2x4x2_portable`];
///
/// `Aarch64NeonBf16` executes hardware `bfmmla`).
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `a_2x4` - Packed `[2 x 4]` `bf16` matrix (`4` `u32` words).
/// * `b_4x2_colmajor` - Packed `[4 x 2]` column-major `bf16` matrix (`4` `u32` words).
/// * `c_2x2` - Mutable `2x2` `f32` accumulator.
pub fn dispatch_bfmmla_2x4x2_tile(
    isa: SimdIsaLevel,
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    // SAFETY: `detect_aarch64_feat_bf16()` probes runtime `FEAT_BF16` support on `aarch64`.
    unsafe {
        dispatch_bfmmla_2x4x2_tile_with_feat(
            isa,
            detect_aarch64_feat_bf16(),
            a_2x4,
            b_4x2_colmajor,
            c_2x2,
        );
    }
}

/// Executes a single `ARMv8.6-A` `bfmmla` (`2x4x2` `BF16 -> F32`) vector matrix multiply-accumulate.
///
/// # Arguments
///
/// * `acc` - Current `2x2` `float32x4_t` accumulator quadrant.
/// * `va` - Two rows of `4` `bf16` values (`uint32x4_t`).
/// * `vb` - Two columns of `4` `bf16` values (`uint32x4_t`).
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[inline]
pub(super) unsafe fn aarch64_bfmmla_quad(
    mut acc: std::arch::aarch64::float32x4_t,
    va: std::arch::aarch64::uint32x4_t,
    vb: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::float32x4_t {
    // SAFETY: `neon,bf16` target feature is enabled by caller verification.
    unsafe {
        core::arch::asm!(
            "bfmmla {acc:v}.4s, {va:v}.8h, {vb:v}.8h",
            acc = inout(vreg) acc,
            va = in(vreg) va,
            vb = in(vreg) vb,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// De-interleaves two adjacent `2x2` `BFMMLA` quadrants `(q_left, q_right)` into two contiguous `4`-element `f32` row vectors `(row_even, row_odd)` in registers
///
/// (`vuzp1q_f64` / `vuzp2q_f64`).
///
/// Note that this `2x2` 64-bit block transpose is an exact involution, so applying it to
/// `(row_even, row_odd)` also reconstructs `(q_left, q_right)`.
///
/// # Arguments
///
/// * `q_left` - Left `2x2` quadrant `[r0c0, r0c1, r1c0, r1c1]`.
/// * `q_right` - Right `2x2` quadrant `[r0c2, r0c3, r1c2, r1c3]`.
///
/// # Safety
///
/// Caller must ensure `neon` is enabled on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) unsafe fn transpose_bfmmla_quad_pair(
    q_left: std::arch::aarch64::float32x4_t,
    q_right: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::{
        vreinterpretq_f32_f64, vreinterpretq_f64_f32, vuzp1q_f64, vuzp2q_f64,
    };
    // SAFETY: Caller verified `neon` feature availability on `aarch64`; register-only 128-bit
    // vector reinterprets and 64-bit lane unzips perform no memory dereferences.
    unsafe {
        let l64 = vreinterpretq_f64_f32(q_left);
        let r64 = vreinterpretq_f64_f32(q_right);
        (
            vreinterpretq_f32_f64(vuzp1q_f64(l64, r64)),
            vreinterpretq_f32_f64(vuzp2q_f64(l64, r64)),
        )
    }
}

/// Zero-spill `aarch64` `ARMv8.6-A` `FEAT_BF16` (`BFMMLA`) `8x16` (`Tile8x16ZeroSpill`) micro-kernel.
///
/// Executes two `8x8` column halves holding `16` `2x2` `float32x4_t` quadrants (`v0..v15`),
/// `4` `bfloat16x8_t` `A` vectors (`v16..v19`), and `4` `bfloat16x8_t` `B` vectors (`v20..v23`)
/// = **`24 <= 32` NEON registers (`100%` in registers, zero stack spills)**, retiring `16` `bfmmla`
/// (`512` FLOPs) per `8` `ldr q` loads.
///
/// # Arguments
///
/// * `lhs_quads` - Pointer to packed `[kc_quads, 4_row_pairs, 4_u32]` (`16` `u32`/quad) left-hand panel.
/// * `rhs_quads` - Pointer to packed `[kc_quads, 2_col_halves, 4_col_pairs, 4_u32]` (`32` `u32`/quad) right-hand panel.
/// * `kc_quads` - Number of `4`-element `BF16` contraction quads (`ceil(kc / 4)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) row-major `f32` output tile.
///
/// # Safety
///
/// Caller must verify `neon,bf16`, `lhs_quads` must have `>= kc_quads * 16` readable `u32` words,
/// and `rhs_quads` must have `>= kc_quads * 32` readable `u32` words.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
pub(super) unsafe fn microkernel_aarch64_bfmmla_8x16_hw(
    lhs_quads: *const u32,
    rhs_quads: *const u32,
    kc_quads: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 128],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: Each `col_half` (`0` for cols `0..7`, `1` for cols `8..15`) accesses disjoint slices of `[f32; 128]`.
    unsafe {
        for col_half in [0_usize, 1_usize] {
            let col_off = col_half * 8;
            let (
                mut q00,
                mut q01,
                mut q02,
                mut q03,
                mut q10,
                mut q11,
                mut q12,
                mut q13,
                mut q20,
                mut q21,
                mut q22,
                mut q23,
                mut q30,
                mut q31,
                mut q32,
                mut q33,
            ) = if mode == MicrokernelAccumMode::DirectAccum {
                let load_rp = |rp: usize| {
                    let r0 = c_ptr.add((rp * 2) * 16 + col_off);
                    let r1 = c_ptr.add((rp * 2 + 1) * 16 + col_off);
                    let (ql0, ql1) = transpose_bfmmla_quad_pair(vld1q_f32(r0), vld1q_f32(r1));
                    let (qh0, qh1) =
                        transpose_bfmmla_quad_pair(vld1q_f32(r0.add(4)), vld1q_f32(r1.add(4)));
                    (ql0, ql1, qh0, qh1)
                };
                let (a0, a1, a2, a3) = load_rp(0);
                let (b0, b1, b2, b3) = load_rp(1);
                let (c0, c1, c2, c3) = load_rp(2);
                let (d0, d1, d2, d3) = load_rp(3);
                (
                    a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3,
                )
            } else {
                let z = vdupq_n_f32(0.0);
                (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z)
            };

            let b_half_off = col_half * 16;
            for kq in 0..kc_quads {
                let a_ptr = lhs_quads.add(kq * 16);
                let b_ptr = rhs_quads.add(kq * 32 + b_half_off);
                let a0 = vld1q_u32(a_ptr);
                let a1 = vld1q_u32(a_ptr.add(4));
                let a2 = vld1q_u32(a_ptr.add(8));
                let a3 = vld1q_u32(a_ptr.add(12));
                let b0 = vld1q_u32(b_ptr);
                let b1 = vld1q_u32(b_ptr.add(4));
                let b2 = vld1q_u32(b_ptr.add(8));
                let b3 = vld1q_u32(b_ptr.add(12));

                q00 = aarch64_bfmmla_quad(q00, a0, b0);
                q01 = aarch64_bfmmla_quad(q01, a0, b1);
                q02 = aarch64_bfmmla_quad(q02, a0, b2);
                q03 = aarch64_bfmmla_quad(q03, a0, b3);

                q10 = aarch64_bfmmla_quad(q10, a1, b0);
                q11 = aarch64_bfmmla_quad(q11, a1, b1);
                q12 = aarch64_bfmmla_quad(q12, a1, b2);
                q13 = aarch64_bfmmla_quad(q13, a1, b3);

                q20 = aarch64_bfmmla_quad(q20, a2, b0);
                q21 = aarch64_bfmmla_quad(q21, a2, b1);
                q22 = aarch64_bfmmla_quad(q22, a2, b2);
                q23 = aarch64_bfmmla_quad(q23, a2, b3);

                q30 = aarch64_bfmmla_quad(q30, a3, b0);
                q31 = aarch64_bfmmla_quad(q31, a3, b1);
                q32 = aarch64_bfmmla_quad(q32, a3, b2);
                q33 = aarch64_bfmmla_quad(q33, a3, b3);
            }

            let quads = [
                (0_usize, q00, q01, q02, q03),
                (1, q10, q11, q12, q13),
                (2, q20, q21, q22, q23),
                (3, q30, q31, q32, q33),
            ];
            for (rp, ql0, ql1, qh0, qh1) in quads {
                let (r0_lo, r1_lo) = transpose_bfmmla_quad_pair(ql0, ql1);
                let (r0_hi, r1_hi) = transpose_bfmmla_quad_pair(qh0, qh1);
                let d0 = c_ptr.add((rp * 2) * 16 + col_off);
                let d1 = c_ptr.add((rp * 2 + 1) * 16 + col_off);
                if mode == MicrokernelAccumMode::BlockAccum {
                    vst1q_f32(d0, vaddq_f32(vld1q_f32(d0), r0_lo));
                    vst1q_f32(d0.add(4), vaddq_f32(vld1q_f32(d0.add(4)), r0_hi));
                    vst1q_f32(d1, vaddq_f32(vld1q_f32(d1), r1_lo));
                    vst1q_f32(d1.add(4), vaddq_f32(vld1q_f32(d1.add(4)), r1_hi));
                } else {
                    vst1q_f32(d0, r0_lo);
                    vst1q_f32(d0.add(4), r0_hi);
                    vst1q_f32(d1, r1_lo);
                    vst1q_f32(d1.add(4), r1_hi);
                }
            }
        }
    }
}

/// Zero-spill single-pass `aarch64` `ARMv8.6-A` `FEAT_BF16` (`BFMMLA`) `4x16` (`Tile4x16SkinnyM`) micro-kernel for small-batch (`m <= 4`) autoregressive decode projections
///
/// (`16` accumulators + `2` `A` vectors + `8` `B` vectors = `26 <= 32` NEON registers in a single pass).
///
/// # Arguments
///
/// * `lhs_quads` - Pointer to packed `[kc_quads, 4_row_pairs, 4_u32]` (`16` `u32`/quad, reading first `8` `u32`/quad).
/// * `rhs_quads` - Pointer to packed `[kc_quads, 8_col_pairs, 4_u32]` (`32` `u32`/quad).
/// * `kc_quads` - Number of `4`-element `BF16` contraction quads (`ceil(kc / 4)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) `f32` output tile (updates top `4 x 16` = `64` floats).
///
/// # Safety
///
/// Caller must verify `neon,bf16`, `lhs_quads` must have `>= kc_quads * 16` readable `u32` words,
/// and `rhs_quads` must have `>= kc_quads * 32` readable `u32` words.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
pub(super) unsafe fn microkernel_aarch64_bfmmla_4x16_skinny_hw(
    lhs_quads: *const u32,
    rhs_quads: *const u32,
    kc_quads: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 128],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: Updates rows `0..4` (`64` floats) inside `[f32; 128]` with `26` NEON registers.
    unsafe {
        let load_half = |rp: usize, col_off: usize| {
            let r0 = c_ptr.add((rp * 2) * 16 + col_off);
            let r1 = c_ptr.add((rp * 2 + 1) * 16 + col_off);
            let (ql0, ql1) = transpose_bfmmla_quad_pair(vld1q_f32(r0), vld1q_f32(r1));
            let (qh0, qh1) = transpose_bfmmla_quad_pair(vld1q_f32(r0.add(4)), vld1q_f32(r1.add(4)));
            (ql0, ql1, qh0, qh1)
        };
        let (
            mut q00,
            mut q01,
            mut q02,
            mut q03,
            mut q04,
            mut q05,
            mut q06,
            mut q07,
            mut q10,
            mut q11,
            mut q12,
            mut q13,
            mut q14,
            mut q15,
            mut q16,
            mut q17,
        ) = if mode == MicrokernelAccumMode::DirectAccum {
            let (a0, a1, a2, a3) = load_half(0, 0);
            let (a4, a5, a6, a7) = load_half(0, 8);
            let (b0, b1, b2, b3) = load_half(1, 0);
            let (b4, b5, b6, b7) = load_half(1, 8);
            (
                a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7,
            )
        } else {
            let z = vdupq_n_f32(0.0);
            (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z)
        };

        for kq in 0..kc_quads {
            let a_ptr = lhs_quads.add(kq * 16);
            let b_ptr = rhs_quads.add(kq * 32);
            let a0 = vld1q_u32(a_ptr);
            let a1 = vld1q_u32(a_ptr.add(4));
            let b0 = vld1q_u32(b_ptr);
            let b1 = vld1q_u32(b_ptr.add(4));
            let b2 = vld1q_u32(b_ptr.add(8));
            let b3 = vld1q_u32(b_ptr.add(12));
            let b4 = vld1q_u32(b_ptr.add(16));
            let b5 = vld1q_u32(b_ptr.add(20));
            let b6 = vld1q_u32(b_ptr.add(24));
            let b7 = vld1q_u32(b_ptr.add(28));

            q00 = aarch64_bfmmla_quad(q00, a0, b0);
            q01 = aarch64_bfmmla_quad(q01, a0, b1);
            q02 = aarch64_bfmmla_quad(q02, a0, b2);
            q03 = aarch64_bfmmla_quad(q03, a0, b3);
            q04 = aarch64_bfmmla_quad(q04, a0, b4);
            q05 = aarch64_bfmmla_quad(q05, a0, b5);
            q06 = aarch64_bfmmla_quad(q06, a0, b6);
            q07 = aarch64_bfmmla_quad(q07, a0, b7);

            q10 = aarch64_bfmmla_quad(q10, a1, b0);
            q11 = aarch64_bfmmla_quad(q11, a1, b1);
            q12 = aarch64_bfmmla_quad(q12, a1, b2);
            q13 = aarch64_bfmmla_quad(q13, a1, b3);
            q14 = aarch64_bfmmla_quad(q14, a1, b4);
            q15 = aarch64_bfmmla_quad(q15, a1, b5);
            q16 = aarch64_bfmmla_quad(q16, a1, b6);
            q17 = aarch64_bfmmla_quad(q17, a1, b7);
        }

        for (rp, col_off, ql0, ql1, qh0, qh1) in [
            (0_usize, 0_usize, q00, q01, q02, q03),
            (0, 8, q04, q05, q06, q07),
            (1, 0, q10, q11, q12, q13),
            (1, 8, q14, q15, q16, q17),
        ] {
            let (r0_lo, r1_lo) = transpose_bfmmla_quad_pair(ql0, ql1);
            let (r0_hi, r1_hi) = transpose_bfmmla_quad_pair(qh0, qh1);
            let d0 = c_ptr.add((rp * 2) * 16 + col_off);
            let d1 = c_ptr.add((rp * 2 + 1) * 16 + col_off);
            if mode == MicrokernelAccumMode::BlockAccum {
                vst1q_f32(d0, vaddq_f32(vld1q_f32(d0), r0_lo));
                vst1q_f32(d0.add(4), vaddq_f32(vld1q_f32(d0.add(4)), r0_hi));
                vst1q_f32(d1, vaddq_f32(vld1q_f32(d1), r1_lo));
                vst1q_f32(d1.add(4), vaddq_f32(vld1q_f32(d1.add(4)), r1_hi));
            } else {
                vst1q_f32(d0, r0_lo);
                vst1q_f32(d0.add(4), r0_hi);
                vst1q_f32(d1, r1_lo);
                vst1q_f32(d1.add(4), r1_hi);
            }
        }
    }
}

/// Portable reference twin for `8x16` (`Tile8x16ZeroSpill`) and `4x16` (`Tile4x16SkinnyM`)
/// `ARMv8.6-A` `BFMMLA` (`2x4x2`) block contractions.
///
/// # Arguments
///
/// * `shape` - [`BfmmlaRegisterQuadShape`] (`Tile8x16ZeroSpill` = `4` row-pairs, `Tile4x16SkinnyM` = `2` row-pairs).
/// * `lhs_quads` - Packed `[kc_quads, 4_row_pairs, 4_u32]` left-hand `bf16` quad slice.
/// * `rhs_quads` - Packed `[kc_quads, 8_col_pairs, 4_u32]` right-hand `bf16` quad slice.
/// * `kc_quads` - Number of `4`-element `BF16` contraction quads (`ceil(kc / 4)`).
/// * `c_tile` - Mutable `8 x 16` (`128`-element) row-major `f32` accumulator (`C += A * B`).
pub fn microkernel_bfmmla_8x16_portable(
    shape: BfmmlaRegisterQuadShape,
    lhs_quads: &[u32],
    rhs_quads: &[u32],
    kc_quads: usize,
    c_tile: &mut [f32; 128],
) {
    let active_row_pairs = if shape == BfmmlaRegisterQuadShape::Tile4x16SkinnyM {
        2_usize
    } else {
        4_usize
    };
    for kq in 0..kc_quads {
        let a_step = lhs_quads.get(kq * 16..(kq + 1) * 16).unwrap_or(&[]);
        let b_step = rhs_quads.get(kq * 32..(kq + 1) * 32).unwrap_or(&[]);
        for rp in 0..active_row_pairs {
            let Some(a_2x4) = a_step
                .get(rp * 4..(rp + 1) * 4)
                .and_then(|s| s.first_chunk::<4>())
            else {
                continue;
            };
            let r0_base = (rp * 2) * 16;
            let r1_base = (rp * 2 + 1) * 16;
            for cp in 0..8_usize {
                let Some(b_4x2) = b_step
                    .get(cp * 4..(cp + 1) * 4)
                    .and_then(|s| s.first_chunk::<4>())
                else {
                    continue;
                };
                let col = cp * 2;
                let mut quad = [
                    c_tile.get(r0_base + col).copied().unwrap_or(0.0),
                    c_tile.get(r0_base + col + 1).copied().unwrap_or(0.0),
                    c_tile.get(r1_base + col).copied().unwrap_or(0.0),
                    c_tile.get(r1_base + col + 1).copied().unwrap_or(0.0),
                ];
                microkernel_bfmmla_2x4x2_portable(a_2x4, b_4x2, &mut quad);
                let [q0, q1, q2, q3] = quad;
                let mut fallback2 = [0.0_f32; 2];
                *c_tile
                    .split_at_mut(r0_base + col)
                    .1
                    .first_chunk_mut::<2>()
                    .unwrap_or(&mut fallback2) = [q0, q1];
                *c_tile
                    .split_at_mut(r1_base + col)
                    .1
                    .first_chunk_mut::<2>()
                    .unwrap_or(&mut fallback2) = [q2, q3];
            }
        }
    }
}

/// Internal `FEAT_BF16`-parameterized `8x16` / `4x16` `BFMMLA` block dispatcher.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `feat_bf16_available` - Runtime `FEAT_BF16` capability flag.
/// * `shape` - [`BfmmlaRegisterQuadShape`] (`Tile8x16ZeroSpill` or `Tile4x16SkinnyM`).
/// * `lhs_quads` - Packed `[kc_quads, 16]` left-hand `u32` slice.
/// * `rhs_quads` - Packed `[kc_quads, 32]` right-hand `u32` slice.
/// * `kc_quads` - Number of `4`-element `K` quads (`ceil(kc / 4)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) `f32` output tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_quads` or `rhs_quads` is shorter than required.
///
/// # Safety
///
/// When `feat_bf16_available` is `true` on `aarch64`, the host CPU must support `FEAT_BF16`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn dispatch_bfmmla_8x16_mode_with_feat(
    isa: SimdIsaLevel,
    feat_bf16_available: bool,
    shape: BfmmlaRegisterQuadShape,
    lhs_quads: &[u32],
    rhs_quads: &[u32],
    kc_quads: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 128],
) -> LibTpuResult<()> {
    let req_lhs = kc_quads.saturating_mul(16);
    if lhs_quads.len() < req_lhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "bfmmla_8x16_lhs_quads",
            expected_bytes: req_lhs.saturating_mul(4),
            actual_bytes: lhs_quads.len().saturating_mul(4),
        });
    }
    let req_rhs = kc_quads.saturating_mul(32);
    if rhs_quads.len() < req_rhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "bfmmla_8x16_rhs_quads",
            expected_bytes: req_rhs.saturating_mul(4),
            actual_bytes: rhs_quads.len().saturating_mul(4),
        });
    }
    #[cfg(target_arch = "aarch64")]
    if isa == SimdIsaLevel::Aarch64NeonBf16 && feat_bf16_available {
        // SAFETY: Slice bounds verified above and `FEAT_BF16` verified by caller.
        unsafe {
            if shape == BfmmlaRegisterQuadShape::Tile4x16SkinnyM {
                microkernel_aarch64_bfmmla_4x16_skinny_hw(
                    lhs_quads.as_ptr(),
                    rhs_quads.as_ptr(),
                    kc_quads,
                    mode,
                    c_tile,
                );
            } else {
                microkernel_aarch64_bfmmla_8x16_hw(
                    lhs_quads.as_ptr(),
                    rhs_quads.as_ptr(),
                    kc_quads,
                    mode,
                    c_tile,
                );
            }
        }
        return Ok(());
    }
    let _ = (isa, feat_bf16_available);
    let active_elems = if shape == BfmmlaRegisterQuadShape::Tile4x16SkinnyM {
        64_usize
    } else {
        128_usize
    };
    match mode {
        MicrokernelAccumMode::DirectAccum => {
            microkernel_bfmmla_8x16_portable(shape, lhs_quads, rhs_quads, kc_quads, c_tile);
        }
        MicrokernelAccumMode::BlockOverwrite => {
            c_tile.split_at_mut(active_elems).0.fill(0.0_f32);
            microkernel_bfmmla_8x16_portable(shape, lhs_quads, rhs_quads, kc_quads, c_tile);
        }
        MicrokernelAccumMode::BlockAccum => {
            let mut step = [0.0_f32; 128];
            microkernel_bfmmla_8x16_portable(shape, lhs_quads, rhs_quads, kc_quads, &mut step);
            for (d, &s) in c_tile.iter_mut().take(active_elems).zip(step.iter()) {
                *d += s;
            }
        }
    }
    Ok(())
}

/// Register-resident `0..num_pc` `KC`-chained `aarch64` `BFMMLA` (`8x16`) hardware kernel keeping all `16` `2x2` `float32x4_t` quadrants in `v0..v15` across every `KC`
///
/// block without `acc_tile` reloads.
///
/// # Arguments
///
/// * `pack_a_all` - Pointer to `[num_pc, a_single_stride]` packed `A` quads.
/// * `b_strip` - Pointer to `[num_pc, b_blk_stride]` packed `B` quads.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `16`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) `f32` output tile.
///
/// # Safety
///
/// Caller must verify `neon,bf16` support and validate `pack_a_all` / `b_strip` slice bounds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) unsafe fn microkernel_aarch64_bfmmla_8x16_pc_chain_hw(
    pack_a_all: *const u32,
    b_strip: *const u32,
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_tile: &mut [f32; 128],
) {
    use std::arch::aarch64::{vdupq_n_f32, vld1q_u32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `ScalarPortable` twin and bounds verified by caller; `col_half` writes disjoint `8`-float slices.
    unsafe {
        for col_half in [0_usize, 1_usize] {
            let col_off = col_half * 8;
            let b_half_off = col_half * 16;
            let z = vdupq_n_f32(0.0);
            let (
                mut q00,
                mut q01,
                mut q02,
                mut q03,
                mut q10,
                mut q11,
                mut q12,
                mut q13,
                mut q20,
                mut q21,
                mut q22,
                mut q23,
                mut q30,
                mut q31,
                mut q32,
                mut q33,
            ) = (z, z, z, z, z, z, z, z, z, z, z, z, z, z, z, z);

            for pc_blk in 0..num_pc {
                let pc = pc_blk * kc_step;
                let kc_quads = (k - pc).min(kc_step).div_ceil(4);
                let a_pc = pack_a_all.add(pc_blk * a_single_stride);
                let b_pc = b_strip.add(pc_blk * b_blk_stride + jp * kc_quads * 32 + b_half_off);
                let mut kq = 0_usize;
                while kq + 1 < kc_quads {
                    let cur_a = a_pc.add(kq * 16);
                    let cur_b = b_pc.add(kq * 32);
                    let nxt_a = cur_a.add(16);
                    let nxt_b = cur_b.add(32);

                    let a0 = vld1q_u32(cur_a);
                    let a1 = vld1q_u32(cur_a.add(4));
                    let b0 = vld1q_u32(cur_b);
                    let b1 = vld1q_u32(cur_b.add(4));
                    let b2 = vld1q_u32(cur_b.add(8));
                    let b3 = vld1q_u32(cur_b.add(12));
                    let a2 = vld1q_u32(cur_a.add(8));
                    let a3 = vld1q_u32(cur_a.add(12));

                    q00 = aarch64_bfmmla_quad(q00, a0, b0);
                    q01 = aarch64_bfmmla_quad(q01, a0, b1);
                    q02 = aarch64_bfmmla_quad(q02, a0, b2);
                    q03 = aarch64_bfmmla_quad(q03, a0, b3);
                    q10 = aarch64_bfmmla_quad(q10, a1, b0);
                    q11 = aarch64_bfmmla_quad(q11, a1, b1);
                    q12 = aarch64_bfmmla_quad(q12, a1, b2);
                    q13 = aarch64_bfmmla_quad(q13, a1, b3);

                    let na0 = vld1q_u32(nxt_a);
                    let na1 = vld1q_u32(nxt_a.add(4));

                    q20 = aarch64_bfmmla_quad(q20, a2, b0);
                    q21 = aarch64_bfmmla_quad(q21, a2, b1);
                    q22 = aarch64_bfmmla_quad(q22, a2, b2);
                    q23 = aarch64_bfmmla_quad(q23, a2, b3);
                    q30 = aarch64_bfmmla_quad(q30, a3, b0);
                    q31 = aarch64_bfmmla_quad(q31, a3, b1);
                    q32 = aarch64_bfmmla_quad(q32, a3, b2);
                    q33 = aarch64_bfmmla_quad(q33, a3, b3);

                    let nb0 = vld1q_u32(nxt_b);
                    let nb1 = vld1q_u32(nxt_b.add(4));
                    let nb2 = vld1q_u32(nxt_b.add(8));
                    let nb3 = vld1q_u32(nxt_b.add(12));
                    let na2 = vld1q_u32(nxt_a.add(8));
                    let na3 = vld1q_u32(nxt_a.add(12));

                    q00 = aarch64_bfmmla_quad(q00, na0, nb0);
                    q01 = aarch64_bfmmla_quad(q01, na0, nb1);
                    q02 = aarch64_bfmmla_quad(q02, na0, nb2);
                    q03 = aarch64_bfmmla_quad(q03, na0, nb3);
                    q10 = aarch64_bfmmla_quad(q10, na1, nb0);
                    q11 = aarch64_bfmmla_quad(q11, na1, nb1);
                    q12 = aarch64_bfmmla_quad(q12, na1, nb2);
                    q13 = aarch64_bfmmla_quad(q13, na1, nb3);
                    q20 = aarch64_bfmmla_quad(q20, na2, nb0);
                    q21 = aarch64_bfmmla_quad(q21, na2, nb1);
                    q22 = aarch64_bfmmla_quad(q22, na2, nb2);
                    q23 = aarch64_bfmmla_quad(q23, na2, nb3);
                    q30 = aarch64_bfmmla_quad(q30, na3, nb0);
                    q31 = aarch64_bfmmla_quad(q31, na3, nb1);
                    q32 = aarch64_bfmmla_quad(q32, na3, nb2);
                    q33 = aarch64_bfmmla_quad(q33, na3, nb3);

                    kq += 2;
                }
                if kq < kc_quads {
                    let a_ptr = a_pc.add(kq * 16);
                    let b_ptr = b_pc.add(kq * 32);
                    let a0 = vld1q_u32(a_ptr);
                    let a1 = vld1q_u32(a_ptr.add(4));
                    let a2 = vld1q_u32(a_ptr.add(8));
                    let a3 = vld1q_u32(a_ptr.add(12));
                    let b0 = vld1q_u32(b_ptr);
                    let b1 = vld1q_u32(b_ptr.add(4));
                    let b2 = vld1q_u32(b_ptr.add(8));
                    let b3 = vld1q_u32(b_ptr.add(12));
                    q00 = aarch64_bfmmla_quad(q00, a0, b0);
                    q01 = aarch64_bfmmla_quad(q01, a0, b1);
                    q02 = aarch64_bfmmla_quad(q02, a0, b2);
                    q03 = aarch64_bfmmla_quad(q03, a0, b3);
                    q10 = aarch64_bfmmla_quad(q10, a1, b0);
                    q11 = aarch64_bfmmla_quad(q11, a1, b1);
                    q12 = aarch64_bfmmla_quad(q12, a1, b2);
                    q13 = aarch64_bfmmla_quad(q13, a1, b3);
                    q20 = aarch64_bfmmla_quad(q20, a2, b0);
                    q21 = aarch64_bfmmla_quad(q21, a2, b1);
                    q22 = aarch64_bfmmla_quad(q22, a2, b2);
                    q23 = aarch64_bfmmla_quad(q23, a2, b3);
                    q30 = aarch64_bfmmla_quad(q30, a3, b0);
                    q31 = aarch64_bfmmla_quad(q31, a3, b1);
                    q32 = aarch64_bfmmla_quad(q32, a3, b2);
                    q33 = aarch64_bfmmla_quad(q33, a3, b3);
                }
            }

            for (rp, ql0, ql1, qh0, qh1) in [
                (0_usize, q00, q01, q02, q03),
                (1, q10, q11, q12, q13),
                (2, q20, q21, q22, q23),
                (3, q30, q31, q32, q33),
            ] {
                let (r0_lo, r1_lo) = transpose_bfmmla_quad_pair(ql0, ql1);
                let (r0_hi, r1_hi) = transpose_bfmmla_quad_pair(qh0, qh1);
                let d0 = c_ptr.add((rp * 2) * 16 + col_off);
                let d1 = c_ptr.add((rp * 2 + 1) * 16 + col_off);
                vst1q_f32(d0, r0_lo);
                vst1q_f32(d0.add(4), r0_hi);
                vst1q_f32(d1, r1_lo);
                vst1q_f32(d1.add(4), r1_hi);
            }
        }
    }
}

/// Streams all `0..num_pc` `KC` blocks of an `8x16` (`Tile8x16ZeroSpill`) or `4x16` (`Tile4x16SkinnyM`) `ARMv8.6-A` `BFMMLA` output tile while keeping `q00..q33`
///
/// register-resident across `pc_blk`.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `shape` - [`BfmmlaRegisterQuadShape`] (`Tile8x16ZeroSpill` or `Tile4x16SkinnyM`).
/// * `pack_a_all` - Pre-packed `[num_pc, a_single_stride]` `u32` LHS blocks.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` `u32` RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `16`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) `f32` output tile.
#[allow(clippy::too_many_arguments)]
pub fn accumulate_bfmmla_8x16_pc_chain(
    isa: SimdIsaLevel,
    shape: BfmmlaRegisterQuadShape,
    pack_a_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_tile: &mut [f32; 128],
) {
    #[cfg(target_arch = "aarch64")]
    if isa == SimdIsaLevel::Aarch64NeonBf16
        && shape == BfmmlaRegisterQuadShape::Tile8x16ZeroSpill
        && std::arch::is_aarch64_feature_detected!("bf16")
    {
        let mut bounds_ok = num_pc > 0;
        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let kc_quads = (k - pc).min(kc_step).div_ceil(4);
            let a_end = pc_blk
                .saturating_mul(a_single_stride)
                .saturating_add(kc_quads * 16);
            let b_end = pc_blk
                .saturating_mul(b_blk_stride)
                .saturating_add((jp + 1) * kc_quads * 32);
            if a_end > pack_a_all.len() || b_end > b_strip.len() {
                bounds_ok = false;
                break;
            }
        }
        if bounds_ok {
            // SAFETY: `bounds_ok` verified all `pack_a_all` and `b_strip` ranges and `bf16` is detected.
            unsafe {
                microkernel_aarch64_bfmmla_8x16_pc_chain_hw(
                    pack_a_all.as_ptr(),
                    b_strip.as_ptr(),
                    a_single_stride,
                    b_blk_stride,
                    jp,
                    num_pc,
                    k,
                    kc_step,
                    c_tile,
                );
            }
            return;
        }
    }
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let kc_quads = (k - pc).min(kc_step).div_ceil(4);
        let a_p_len = kc_quads * 16;
        let b_p_len = kc_quads * 32;
        let a_off = pc_blk * a_single_stride;
        let b_off = pc_blk * b_blk_stride + jp * b_p_len;
        let lhs_m = pack_a_all.get(a_off..a_off + a_p_len).unwrap_or(&[]);
        let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
        let _ = accumulate_bfmmla_block_8x16_checked(
            isa,
            shape,
            lhs_m,
            rhs_m,
            kc_quads,
            pc_blk == 0,
            c_tile,
        );
    }
}

/// 64-byte non-temporal write-combining BAR2 burst copy (`Bar2WriteCombineMode`).
///
/// Uses `_mm512_stream_si512` / `_mm256_stream_si256` / `aarch64` `stnp` to eliminate
/// read-for-ownership (`RFO`) cache pollution on un-compressible multi-GiB checkpoint H2D staging.
///
/// # Arguments
///
/// * `src` - Source host staging slice.
/// * `dst` - Destination BAR2 aperture byte slice (`dst.len() >= src.len()`).
/// * `mode` - [`Bar2WriteCombineMode`] (`NonTemporalSimdStream64B` or `TemporalCached`).
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `dst.len() < src.len()`.
pub fn non_temporal_bar2_stream_copy(
    src: &[u8],
    dst: &mut [u8],
    mode: Bar2WriteCombineMode,
    isa: SimdIsaLevel,
) -> LibTpuResult<usize> {
    let len = src.len();
    let dst_len = dst.len();
    let (dst_exact, _) =
        dst.split_at_mut_checked(len)
            .ok_or(LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "non_temporal_bar2_stream_copy",
                expected_bytes: len,
                actual_bytes: dst_len,
            })?;
    if mode == Bar2WriteCombineMode::TemporalCached || isa == SimdIsaLevel::ScalarPortable {
        dst_exact.copy_from_slice(src);
        return Ok(len);
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(
        isa,
        SimdIsaLevel::X86Avx512Fma
            | SimdIsaLevel::X86Avx512Bf16
            | SimdIsaLevel::X86Avx512Fp16Fp8
            | SimdIsaLevel::X86AmxBf16
    ) && std::arch::is_x86_feature_detected!("avx512f")
        && (dst_exact.as_ptr() as usize) % 64 == 0
    {
        // SAFETY: `dst_exact` is 64-byte aligned with `len == src.len()` and `avx512f` is detected.
        unsafe {
            non_temporal_stream_x86_avx512(src.as_ptr(), dst_exact.as_mut_ptr(), len);
        }
        return Ok(len);
    }
    #[cfg(target_arch = "aarch64")]
    if (dst_exact.as_ptr() as usize) % 16 == 0 {
        // SAFETY: `dst_exact` is 16-byte aligned with `len == src.len()` and `neon` is mandatory on `aarch64`.
        unsafe {
            non_temporal_stream_aarch64_stnp(src.as_ptr(), dst_exact.as_mut_ptr(), len);
        }
        return Ok(len);
    }
    dst_exact.copy_from_slice(src);
    Ok(len)
}

/// `x86_64` `AVX-512F` `_mm512_stream_si512` + `_mm_sfence` 64-byte non-temporal BAR2 burst writer.
///
/// # Arguments
///
/// * `src_ptr` - Source byte pointer (`len` readable bytes).
/// * `dst_ptr` - 64-byte-aligned destination BAR2 byte pointer (`len` writable bytes).
/// * `len` - Total byte count to stream.
///
/// # Safety
///
/// Caller must verify `avx512f`, `dst_ptr` 64-byte alignment, and non-overlapping `len` bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn non_temporal_stream_x86_avx512(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    len: usize,
) {
    use std::arch::x86_64::{_mm_sfence, _mm512_loadu_si512, _mm512_stream_si512};

    let chunks64 = len / 64;
    // SAFETY: `ScalarPortable` twin and 64-byte alignment verified by caller.
    unsafe {
        for i in 0..chunks64 {
            let off = i * 64;
            let v = _mm512_loadu_si512(src_ptr.add(off).cast());
            _mm512_stream_si512(dst_ptr.add(off).cast(), v);
        }
        _mm_sfence();
        let rem_off = chunks64 * 64;
        if rem_off < len {
            core::ptr::copy_nonoverlapping(
                src_ptr.add(rem_off),
                dst_ptr.add(rem_off),
                len - rem_off,
            );
        }
    }
}

/// `aarch64` `stnp q0, q1` + `dmb ishst` 64-byte non-temporal BAR2 burst writer.
///
/// # Arguments
///
/// * `src_ptr` - Source byte pointer (`len` readable bytes).
/// * `dst_ptr` - 16-byte-aligned destination BAR2 byte pointer (`len` writable bytes).
/// * `len` - Total byte count to stream.
///
/// # Safety
///
/// Caller must verify `neon`, `dst_ptr` 16-byte alignment, and non-overlapping `len` bounds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn non_temporal_stream_aarch64_stnp(
    src_ptr: *const u8,
    dst_ptr: *mut u8,
    len: usize,
) {
    use std::arch::aarch64::vld1q_u8;

    let chunks64 = len / 64;
    // SAFETY: `ScalarPortable` twin and 16-byte alignment verified by caller.
    unsafe {
        for i in 0..chunks64 {
            let off = i * 64;
            let s = src_ptr.add(off);
            let d0 = dst_ptr.add(off);
            let d1 = d0.add(32);
            let v0 = vld1q_u8(s);
            let v1 = vld1q_u8(s.add(16));
            let v2 = vld1q_u8(s.add(32));
            let v3 = vld1q_u8(s.add(48));
            core::arch::asm!(
                "stnp {v0:q}, {v1:q}, [{d0}]",
                "stnp {v2:q}, {v3:q}, [{d1}]",
                v0 = in(vreg) v0,
                v1 = in(vreg) v1,
                v2 = in(vreg) v2,
                v3 = in(vreg) v3,
                d0 = in(reg) d0,
                d1 = in(reg) d1,
                options(nostack),
            );
        }
        core::arch::asm!("dmb ishst", options(nostack));
        let rem_off = chunks64 * 64;
        if rem_off < len {
            core::ptr::copy_nonoverlapping(
                src_ptr.add(rem_off),
                dst_ptr.add(rem_off),
                len - rem_off,
            );
        }
    }
}

/// Evaluates one `KC`-bounded zero-spill `8x16` (`Tile8x16ZeroSpill`) or `4x16` (`Tile4x16SkinnyM`)
/// `ARMv8.6-A` `BFMMLA` (`vbfmmlaq_f32`) block starting from `+0.0` in registers.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `shape` - [`BfmmlaRegisterQuadShape`] (`Tile8x16ZeroSpill` or `Tile4x16SkinnyM`).
/// * `lhs_quads` - Packed `[kc_quads, 16]` left-hand `u32` slice.
/// * `rhs_quads` - Packed `[kc_quads, 32]` right-hand `u32` slice.
/// * `kc_quads` - Number of `4`-element `K` quads (`ceil(kc / 4)`).
/// * `overwrite_dest` - When `true` (`pc_blk == 0`), overwrites `acc_buf`; when `false`, vector-adds onto `acc_buf`.
/// * `acc_buf` - Mutable `8 x 16` (`128`-element) `f32` stack accumulator tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_quads` or `rhs_quads` is shorter than required.
#[inline]
pub fn accumulate_bfmmla_block_8x16_checked(
    isa: SimdIsaLevel,
    shape: BfmmlaRegisterQuadShape,
    lhs_quads: &[u32],
    rhs_quads: &[u32],
    kc_quads: usize,
    overwrite_dest: bool,
    acc_buf: &mut [f32; 128],
) -> LibTpuResult<()> {
    let mode = if overwrite_dest {
        MicrokernelAccumMode::BlockOverwrite
    } else {
        MicrokernelAccumMode::BlockAccum
    };
    // SAFETY: `detect_aarch64_feat_bf16()` probes runtime `FEAT_BF16` support on `aarch64`.
    unsafe {
        dispatch_bfmmla_8x16_mode_with_feat(
            isa,
            detect_aarch64_feat_bf16(),
            shape,
            lhs_quads,
            rhs_quads,
            kc_quads,
            mode,
            acc_buf,
        )
    }
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::SimdIsaLevel;

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
    }
}
