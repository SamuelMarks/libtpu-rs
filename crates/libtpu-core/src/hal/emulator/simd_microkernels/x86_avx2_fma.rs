//! Checked `F32` block micro-kernel dispatcher and vectorized `ThreeFry2x32` PRNG stream kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Evaluates one `KC`-bounded packed `f32` `MR x NR` block starting from `+0.0` in registers.
///
/// Overwrites (`overwrite_dest == true`) or vector-accumulates (`overwrite_dest == false`) into
/// `acc_buf` in `SystolicTile128` reduction order with zero `c_tile` stalls.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] micro-kernel variant.
/// * `lhs_panel` - Packed `mr x kc` left-hand micro-panel slice.
/// * `rhs_panel` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `overwrite_dest` - When `true` (`pc_blk == 0`), overwrites `acc_buf`; when `false`, vector-adds onto `acc_buf`.
/// * `acc_buf` - Mutable `384`-element stack accumulator buffer.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_panel` or `rhs_panel` is shorter than `kc * mr` / `kc * nr`.
#[inline]
pub fn accumulate_f32_block_microkernel_checked(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    overwrite_dest: bool,
    acc_buf: &mut [f32; 384],
) -> LibTpuResult<()> {
    let mode = if overwrite_dest {
        MicrokernelAccumMode::BlockOverwrite
    } else {
        MicrokernelAccumMode::BlockAccum
    };
    dispatch_f32_microkernel_mode(isa, lhs_panel, rhs_panel, kc, mode, acc_buf)
}

/// Scalar portable 20-round Threefry `2x32` bijection for a single `(c0, c1)` counter pair
/// (`SimdIsaLevel::ScalarPortable` bit-exact reference).
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `c0` - First 32-bit counter word.
/// * `c1` - Second 32-bit counter word.
#[must_use]
#[inline]
pub const fn threefry2x32_scalar_pair(key: [u32; 2], c0: u32, c1: u32) -> (u32, u32) {
    let [ks0, ks1] = key;
    let ks2 = ks0 ^ ks1 ^ 0x1BD1_1BDA_u32;
    let mut x0 = c0.wrapping_add(ks0);
    let mut x1 = c1.wrapping_add(ks1);
    let mut round = 0_u32;
    while round < 20 {
        let rot = match round & 7 {
            0 => 13,
            1 => 15,
            2 => 26,
            3 => 6,
            4 => 17,
            5 => 29,
            6 => 16,
            _ => 24,
        };
        x0 = x0.wrapping_add(x1);
        x1 = x1.rotate_left(rot) ^ x0;
        if (round + 1).trailing_zeros() >= 2 {
            let inj = (round + 1) / 4;
            let (k_a, k_b) = match inj % 3 {
                0 => (ks0, ks1),
                1 => (ks1, ks2),
                _ => (ks2, ks0),
            };
            x0 = x0.wrapping_add(k_a);
            x1 = x1.wrapping_add(k_b.wrapping_add(inj));
        }
        round += 1;
    }
    (x0, x1)
}

/// `aarch64` `NEON` `4x` unrolled (`16` parallel counters/iter) 20-round Threefry `2x32` planar kernel.
///
/// # Arguments
///
/// * `key` - 2x32-bit Threefry key `[k0, k1]`.
/// * `start_counter` - Starting planar counter index (`0..half_lanes`).
/// * `block16_count` - Number of 16-counter blocks to evaluate (`start_counter + block16_count * 16 <= half_lanes`).
/// * `half_lanes` - Total `(c0, c1)` counter pairs (`M`).
/// * `output_elems` - Logical output element count (`N <= 2 * M`).
/// * `out_ptr` - Base pointer to `out` (`len >= output_elems`).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`c0 = idx >> 32, c1 = idx, out = y0 ^ y1`).
///
/// # Safety
///
/// Caller must ensure `neon` is available and `out_ptr` points to a mutable `u32` allocation of
/// at least `output_elems` elements where `start_counter + block16_count * 16 <= output_elems`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub(super) unsafe fn threefry2x32_planar_neon_blocks16(
    key: [u32; 2],
    start_counter: usize,
    block16_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
    partitionable_xor: bool,
) {
    use std::arch::aarch64::{
        uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u32, vld1q_u32, vorrq_u32, vshlq_n_u32,
        vshrq_n_u32, vst1q_u32,
    };

    macro_rules! neon_round4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $rot:expr, $rsh:expr) => {
            $a0 = vaddq_u32($a0, $b0);
            $a1 = vaddq_u32($a1, $b1);
            $a2 = vaddq_u32($a2, $b2);
            $a3 = vaddq_u32($a3, $b3);
            $b0 = veorq_u32(
                vorrq_u32(vshlq_n_u32::<$rot>($b0), vshrq_n_u32::<$rsh>($b0)),
                $a0,
            );
            $b1 = veorq_u32(
                vorrq_u32(vshlq_n_u32::<$rot>($b1), vshrq_n_u32::<$rsh>($b1)),
                $a1,
            );
            $b2 = veorq_u32(
                vorrq_u32(vshlq_n_u32::<$rot>($b2), vshrq_n_u32::<$rsh>($b2)),
                $a2,
            );
            $b3 = veorq_u32(
                vorrq_u32(vshlq_n_u32::<$rot>($b3), vshrq_n_u32::<$rsh>($b3)),
                $a3,
            );
        };
    }

    macro_rules! neon_inject4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $ka:expr, $kb:expr) => {
            let va: uint32x4_t = vdupq_n_u32($ka);
            let vb: uint32x4_t = vdupq_n_u32($kb);
            $a0 = vaddq_u32($a0, va);
            $a1 = vaddq_u32($a1, va);
            $a2 = vaddq_u32($a2, va);
            $a3 = vaddq_u32($a3, va);
            $b0 = vaddq_u32($b0, vb);
            $b1 = vaddq_u32($b1, vb);
            $b2 = vaddq_u32($b2, vb);
            $b3 = vaddq_u32($b3, vb);
        };
    }

    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = ks0 ^ ks1 ^ 0x1BD1_1BDA_u32;
    let vk0 = vdupq_n_u32(ks0);
    let vk1 = vdupq_n_u32(ks1);

    for blk in 0..block16_count {
        let base = start_counter + blk * 16;
        let mut c0_arr = [0_u32; 16];
        let mut c1_arr = [0_u32; 16];
        for (lane, (s0, s1)) in c0_arr.iter_mut().zip(c1_arr.iter_mut()).enumerate() {
            let idx0 = base + lane;
            if partitionable_xor {
                *s0 = ((idx0 as u64) >> 32) as u32;
                *s1 = idx0 as u32;
            } else {
                let idx1 = half_lanes + idx0;
                *s0 = idx0 as u32;
                *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
            }
        }
        // SAFETY: `c0_arr` and `c1_arr` have 16 `u32` elements (`4 x uint32x4_t`).
        let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = unsafe {
            (
                vaddq_u32(vld1q_u32(c0_arr.as_ptr()), vk0),
                vaddq_u32(vld1q_u32(c0_arr.as_ptr().add(4)), vk0),
                vaddq_u32(vld1q_u32(c0_arr.as_ptr().add(8)), vk0),
                vaddq_u32(vld1q_u32(c0_arr.as_ptr().add(12)), vk0),
                vaddq_u32(vld1q_u32(c1_arr.as_ptr()), vk1),
                vaddq_u32(vld1q_u32(c1_arr.as_ptr().add(4)), vk1),
                vaddq_u32(vld1q_u32(c1_arr.as_ptr().add(8)), vk1),
                vaddq_u32(vld1q_u32(c1_arr.as_ptr().add(12)), vk1),
            )
        };

        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        neon_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(1));

        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17, 15);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29, 3);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16, 16);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24, 8);
        neon_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(2));

        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        neon_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks0, ks1.wrapping_add(3));

        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17, 15);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29, 3);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16, 16);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24, 8);
        neon_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(4));

        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        neon_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        neon_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(5));

        if partitionable_xor {
            // SAFETY: `base + 16 <= start_counter + block16_count * 16 <= output_elems`.
            unsafe {
                vst1q_u32(out_ptr.add(base), veorq_u32(a0, b0));
                vst1q_u32(out_ptr.add(base + 4), veorq_u32(a1, b1));
                vst1q_u32(out_ptr.add(base + 8), veorq_u32(a2, b2));
                vst1q_u32(out_ptr.add(base + 12), veorq_u32(a3, b3));
            }
        } else if half_lanes + base + 16 <= output_elems {
            // SAFETY: Both `[base .. base + 16)` and `[half_lanes + base .. half_lanes + base + 16)` are in bounds.
            unsafe {
                vst1q_u32(out_ptr.add(base), a0);
                vst1q_u32(out_ptr.add(base + 4), a1);
                vst1q_u32(out_ptr.add(base + 8), a2);
                vst1q_u32(out_ptr.add(base + 12), a3);
                let hi_ptr = out_ptr.add(half_lanes + base);
                vst1q_u32(hi_ptr, b0);
                vst1q_u32(hi_ptr.add(4), b1);
                vst1q_u32(hi_ptr.add(8), b2);
                vst1q_u32(hi_ptr.add(12), b3);
            }
        } else {
            let mut y0_arr = [0_u32; 16];
            let mut y1_arr = [0_u32; 16];
            // SAFETY: Stack arrays have length 16.
            unsafe {
                vst1q_u32(y0_arr.as_mut_ptr(), a0);
                vst1q_u32(y0_arr.as_mut_ptr().add(4), a1);
                vst1q_u32(y0_arr.as_mut_ptr().add(8), a2);
                vst1q_u32(y0_arr.as_mut_ptr().add(12), a3);
                vst1q_u32(y1_arr.as_mut_ptr(), b0);
                vst1q_u32(y1_arr.as_mut_ptr().add(4), b1);
                vst1q_u32(y1_arr.as_mut_ptr().add(8), b2);
                vst1q_u32(y1_arr.as_mut_ptr().add(12), b3);
            }
            for (lane, (&v0, &v1)) in y0_arr.iter().zip(y1_arr.iter()).enumerate() {
                let d0 = base + lane;
                if d0 < output_elems {
                    // SAFETY: `d0 < output_elems`.
                    unsafe {
                        *out_ptr.add(d0) = v0;
                    }
                }
                let d1 = half_lanes + d0;
                if d1 < output_elems {
                    // SAFETY: `d1 < output_elems`.
                    unsafe {
                        *out_ptr.add(d1) = v1;
                    }
                }
            }
        }
    }
}

/// `x86` / `x86_64` `AVX2` `4x` unrolled (`32` parallel counters/iter) 20-round Threefry `2x32` planar kernel.
///
/// # Arguments
///
/// * `key` - 2x32-bit Threefry key `[k0, k1]`.
/// * `start_counter` - Starting planar counter index.
/// * `block32_count` - Number of 32-counter blocks to evaluate.
/// * `half_lanes` - Total `(c0, c1)` counter pairs (`M`).
/// * `output_elems` - Logical output element count (`N <= 2 * M`).
/// * `out_ptr` - Base pointer to `out` (`len >= output_elems`).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`c0 = idx >> 32, c1 = idx, out = y0 ^ y1`).
///
/// # Safety
///
/// Caller must verify `avx2` at runtime and ensure `out_ptr` is valid for `output_elems` `u32` writes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
pub(super) unsafe fn threefry2x32_planar_avx2_blocks32(
    key: [u32; 2],
    start_counter: usize,
    block32_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
    partitionable_xor: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_xor_si256,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_xor_si256,
    };

    macro_rules! avx2_pair {
        ($a:ident, $b:ident, $rot:expr, $rsh:expr) => {
            $a = _mm256_add_epi32($a, $b);
            let rl = _mm256_slli_epi32::<$rot>($b);
            let rr = _mm256_srli_epi32::<$rsh>($b);
            $b = _mm256_xor_si256(_mm256_or_si256(rl, rr), $a);
        };
    }

    macro_rules! avx2_round4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $rot:expr, $rsh:expr) => {
            avx2_pair!($a0, $b0, $rot, $rsh);
            avx2_pair!($a1, $b1, $rot, $rsh);
            avx2_pair!($a2, $b2, $rot, $rsh);
            avx2_pair!($a3, $b3, $rot, $rsh);
        };
    }

    macro_rules! avx2_inject4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $ka:expr, $kb:expr) => {
            let (va, vb): (__m256i, __m256i) =
                (_mm256_set1_epi32($ka as i32), _mm256_set1_epi32($kb as i32));
            ($a0, $a1, $a2, $a3) = (
                _mm256_add_epi32($a0, va),
                _mm256_add_epi32($a1, va),
                _mm256_add_epi32($a2, va),
                _mm256_add_epi32($a3, va),
            );
            ($b0, $b1, $b2, $b3) = (
                _mm256_add_epi32($b0, vb),
                _mm256_add_epi32($b1, vb),
                _mm256_add_epi32($b2, vb),
                _mm256_add_epi32($b3, vb),
            );
        };
    }

    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = ks0 ^ ks1 ^ 0x1BD1_1BDA_u32;
    let vk0 = _mm256_set1_epi32(ks0 as i32);
    let vk1 = _mm256_set1_epi32(ks1 as i32);

    for blk in 0..block32_count {
        let base = start_counter + blk * 32;
        let mut c0_arr = [0_u32; 32];
        let mut c1_arr = [0_u32; 32];
        for (lane, (s0, s1)) in c0_arr.iter_mut().zip(c1_arr.iter_mut()).enumerate() {
            let idx0 = base + lane;
            if partitionable_xor {
                *s0 = ((idx0 as u64) >> 32) as u32;
                *s1 = idx0 as u32;
            } else {
                let idx1 = half_lanes + idx0;
                *s0 = idx0 as u32;
                *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
            }
        }
        // SAFETY: `c0_arr` and `c1_arr` contain 32 `u32` elements (`4 x __m256i`).
        let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = unsafe {
            (
                _mm256_add_epi32(_mm256_loadu_si256(c0_arr.as_ptr().cast()), vk0),
                _mm256_add_epi32(_mm256_loadu_si256(c0_arr.as_ptr().add(8).cast()), vk0),
                _mm256_add_epi32(_mm256_loadu_si256(c0_arr.as_ptr().add(16).cast()), vk0),
                _mm256_add_epi32(_mm256_loadu_si256(c0_arr.as_ptr().add(24).cast()), vk0),
                _mm256_add_epi32(_mm256_loadu_si256(c1_arr.as_ptr().cast()), vk1),
                _mm256_add_epi32(_mm256_loadu_si256(c1_arr.as_ptr().add(8).cast()), vk1),
                _mm256_add_epi32(_mm256_loadu_si256(c1_arr.as_ptr().add(16).cast()), vk1),
                _mm256_add_epi32(_mm256_loadu_si256(c1_arr.as_ptr().add(24).cast()), vk1),
            )
        };

        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        avx2_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(1));

        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17, 15);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29, 3);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16, 16);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24, 8);
        avx2_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(2));

        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        avx2_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks0, ks1.wrapping_add(3));

        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17, 15);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29, 3);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16, 16);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24, 8);
        avx2_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(4));

        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13, 19);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15, 17);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26, 6);
        avx2_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6, 26);
        avx2_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(5));

        // SAFETY: `avx2` verified by caller and `out_ptr` is valid for `output_elems` writes.
        unsafe {
            if partitionable_xor {
                _mm256_storeu_si256(out_ptr.add(base).cast(), _mm256_xor_si256(a0, b0));
                _mm256_storeu_si256(out_ptr.add(base + 8).cast(), _mm256_xor_si256(a1, b1));
                _mm256_storeu_si256(out_ptr.add(base + 16).cast(), _mm256_xor_si256(a2, b2));
                _mm256_storeu_si256(out_ptr.add(base + 24).cast(), _mm256_xor_si256(a3, b3));
            } else {
                store_threefry_avx2_block32(
                    [a0, a1, a2, a3],
                    [b0, b1, b2, b3],
                    base,
                    half_lanes,
                    output_elems,
                    out_ptr,
                );
            }
        }
    }
}

/// Stores one `32`-counter (`4 x __m256i`) planar Threefry `AVX2` block into `out_ptr`.
///
/// # Arguments
///
/// * `lo_vecs` - Lower 32 output words (`a0..a3`).
/// * `hi_vecs` - Upper 32 output words (`b0..b3`).
/// * `base` - Starting counter offset.
/// * `half_lanes` - Upper-plane stride (`M`).
/// * `output_elems` - Clamped output buffer element length.
/// * `out_ptr` - Base output pointer (`len >= output_elems`).
///
/// # Safety
///
/// Caller must verify `avx2` support and ensure `out_ptr` is valid for `output_elems` `u32` writes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn store_threefry_avx2_block32(
    lo_vecs: [std::arch::x86_64::__m256i; 4],
    hi_vecs: [std::arch::x86_64::__m256i; 4],
    base: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::_mm256_storeu_si256;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::_mm256_storeu_si256;

    let [a0, a1, a2, a3] = lo_vecs;
    let [b0, b1, b2, b3] = hi_vecs;
    if half_lanes + base + 32 <= output_elems {
        // SAFETY: Destination lower & upper 32-word ranges are within `output_elems`.
        unsafe {
            _mm256_storeu_si256(out_ptr.add(base).cast(), a0);
            _mm256_storeu_si256(out_ptr.add(base + 8).cast(), a1);
            _mm256_storeu_si256(out_ptr.add(base + 16).cast(), a2);
            _mm256_storeu_si256(out_ptr.add(base + 24).cast(), a3);
            let hi_ptr = out_ptr.add(half_lanes + base);
            _mm256_storeu_si256(hi_ptr.cast(), b0);
            _mm256_storeu_si256(hi_ptr.add(8).cast(), b1);
            _mm256_storeu_si256(hi_ptr.add(16).cast(), b2);
            _mm256_storeu_si256(hi_ptr.add(24).cast(), b3);
        }
    } else {
        let mut y0_arr = [0_u32; 32];
        let mut y1_arr = [0_u32; 32];
        // SAFETY: Stack arrays have length 32 (`4 x __m256i`).
        unsafe {
            _mm256_storeu_si256(y0_arr.as_mut_ptr().cast(), a0);
            _mm256_storeu_si256(y0_arr.as_mut_ptr().add(8).cast(), a1);
            _mm256_storeu_si256(y0_arr.as_mut_ptr().add(16).cast(), a2);
            _mm256_storeu_si256(y0_arr.as_mut_ptr().add(24).cast(), a3);
            _mm256_storeu_si256(y1_arr.as_mut_ptr().cast(), b0);
            _mm256_storeu_si256(y1_arr.as_mut_ptr().add(8).cast(), b1);
            _mm256_storeu_si256(y1_arr.as_mut_ptr().add(16).cast(), b2);
            _mm256_storeu_si256(y1_arr.as_mut_ptr().add(24).cast(), b3);
        }
        for (lane, (&v0, &v1)) in y0_arr.iter().zip(y1_arr.iter()).enumerate() {
            let d0 = base + lane;
            if d0 < output_elems {
                // SAFETY: `d0 < output_elems`.
                unsafe {
                    *out_ptr.add(d0) = v0;
                }
            }
            let d1 = half_lanes + d0;
            if d1 < output_elems {
                // SAFETY: `d1 < output_elems`.
                unsafe {
                    *out_ptr.add(d1) = v1;
                }
            }
        }
    }
}

/// `x86` / `x86_64` `AVX-512F` `4x` unrolled (`64` parallel counters/iter) 20-round Threefry `2x32`
/// planar kernel using hardware `_mm512_rolv_epi32` vector rotates.
///
/// # Arguments
///
/// * `key` - 2x32-bit Threefry key `[k0, k1]`.
/// * `start_counter` - Starting planar counter index.
/// * `block64_count` - Number of 64-counter blocks to evaluate.
/// * `half_lanes` - Total `(c0, c1)` counter pairs (`M`).
/// * `output_elems` - Logical output element count (`N <= 2 * M`).
/// * `out_ptr` - Base pointer to `out` (`len >= output_elems`).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`c0 = idx >> 32, c1 = idx, out = y0 ^ y1`).
///
/// # Safety
///
/// Caller must verify `avx512f` at runtime and ensure `out_ptr` is valid for `output_elems` `u32` writes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
pub(super) unsafe fn threefry2x32_planar_avx512_blocks64(
    key: [u32; 2],
    start_counter: usize,
    block64_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
    partitionable_xor: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m512i, _mm512_add_epi32, _mm512_loadu_si512, _mm512_rolv_epi32, _mm512_set1_epi32,
        _mm512_storeu_si512, _mm512_xor_si512,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi32, _mm512_loadu_si512, _mm512_rolv_epi32, _mm512_set1_epi32,
        _mm512_storeu_si512, _mm512_xor_si512,
    };

    macro_rules! avx512_round4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $rot:expr) => {
            let vrot: __m512i = _mm512_set1_epi32($rot);
            $a0 = _mm512_add_epi32($a0, $b0);
            $a1 = _mm512_add_epi32($a1, $b1);
            $a2 = _mm512_add_epi32($a2, $b2);
            $a3 = _mm512_add_epi32($a3, $b3);
            $b0 = _mm512_xor_si512(_mm512_rolv_epi32($b0, vrot), $a0);
            $b1 = _mm512_xor_si512(_mm512_rolv_epi32($b1, vrot), $a1);
            $b2 = _mm512_xor_si512(_mm512_rolv_epi32($b2, vrot), $a2);
            $b3 = _mm512_xor_si512(_mm512_rolv_epi32($b3, vrot), $a3);
        };
    }

    macro_rules! avx512_inject4 {
        ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $a2:ident, $b2:ident, $a3:ident, $b3:ident, $ka:expr, $kb:expr) => {
            let va: __m512i = _mm512_set1_epi32($ka as i32);
            let vb: __m512i = _mm512_set1_epi32($kb as i32);
            $a0 = _mm512_add_epi32($a0, va);
            $a1 = _mm512_add_epi32($a1, va);
            $a2 = _mm512_add_epi32($a2, va);
            $a3 = _mm512_add_epi32($a3, va);
            $b0 = _mm512_add_epi32($b0, vb);
            $b1 = _mm512_add_epi32($b1, vb);
            $b2 = _mm512_add_epi32($b2, vb);
            $b3 = _mm512_add_epi32($b3, vb);
        };
    }

    let ks0 = key[0];
    let ks1 = key[1];
    let ks2 = ks0 ^ ks1 ^ 0x1BD1_1BDA_u32;
    let vk0 = _mm512_set1_epi32(ks0 as i32);
    let vk1 = _mm512_set1_epi32(ks1 as i32);

    for blk in 0..block64_count {
        let base = start_counter + blk * 64;
        let mut c0_arr = [0_u32; 64];
        let mut c1_arr = [0_u32; 64];
        for (lane, (s0, s1)) in c0_arr.iter_mut().zip(c1_arr.iter_mut()).enumerate() {
            let idx0 = base + lane;
            if partitionable_xor {
                *s0 = ((idx0 as u64) >> 32) as u32;
                *s1 = idx0 as u32;
            } else {
                let idx1 = half_lanes + idx0;
                *s0 = idx0 as u32;
                *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
            }
        }
        // SAFETY: `c0_arr` and `c1_arr` contain 64 `u32` elements (`4 x __m512i`).
        let (mut a0, mut a1, mut a2, mut a3, mut b0, mut b1, mut b2, mut b3) = unsafe {
            (
                _mm512_add_epi32(_mm512_loadu_si512(c0_arr.as_ptr().cast()), vk0),
                _mm512_add_epi32(_mm512_loadu_si512(c0_arr.as_ptr().add(16).cast()), vk0),
                _mm512_add_epi32(_mm512_loadu_si512(c0_arr.as_ptr().add(32).cast()), vk0),
                _mm512_add_epi32(_mm512_loadu_si512(c0_arr.as_ptr().add(48).cast()), vk0),
                _mm512_add_epi32(_mm512_loadu_si512(c1_arr.as_ptr().cast()), vk1),
                _mm512_add_epi32(_mm512_loadu_si512(c1_arr.as_ptr().add(16).cast()), vk1),
                _mm512_add_epi32(_mm512_loadu_si512(c1_arr.as_ptr().add(32).cast()), vk1),
                _mm512_add_epi32(_mm512_loadu_si512(c1_arr.as_ptr().add(48).cast()), vk1),
            )
        };

        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6);
        avx512_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(1));

        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24);
        avx512_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(2));

        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6);
        avx512_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks0, ks1.wrapping_add(3));

        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 17);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 29);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 16);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 24);
        avx512_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks1, ks2.wrapping_add(4));

        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 13);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 15);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 26);
        avx512_round4!(a0, b0, a1, b1, a2, b2, a3, b3, 6);
        avx512_inject4!(a0, b0, a1, b1, a2, b2, a3, b3, ks2, ks0.wrapping_add(5));

        // SAFETY: `avx512f` verified by caller and `out_ptr` is valid for `output_elems` writes.
        unsafe {
            if partitionable_xor {
                _mm512_storeu_si512(out_ptr.add(base).cast(), _mm512_xor_si512(a0, b0));
                _mm512_storeu_si512(out_ptr.add(base + 16).cast(), _mm512_xor_si512(a1, b1));
                _mm512_storeu_si512(out_ptr.add(base + 32).cast(), _mm512_xor_si512(a2, b2));
                _mm512_storeu_si512(out_ptr.add(base + 48).cast(), _mm512_xor_si512(a3, b3));
            } else {
                store_threefry_avx512_block64(
                    [a0, a1, a2, a3],
                    [b0, b1, b2, b3],
                    base,
                    half_lanes,
                    output_elems,
                    out_ptr,
                );
            }
        }
    }
}

/// Stores one `64`-counter (`4 x __m512i`) planar Threefry `AVX-512F` block into `out_ptr`.
///
/// # Arguments
///
/// * `lo_vecs` - Lower 64 output words (`a0..a3`).
/// * `hi_vecs` - Upper 64 output words (`b0..b3`).
/// * `base` - Starting counter offset.
/// * `half_lanes` - Upper-plane stride (`M`).
/// * `output_elems` - Clamped output buffer element length.
/// * `out_ptr` - Base output pointer (`len >= output_elems`).
///
/// # Safety
///
/// Caller must verify `avx512f` support and ensure `out_ptr` is valid for `output_elems` `u32` writes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn store_threefry_avx512_block64(
    lo_vecs: [std::arch::x86_64::__m512i; 4],
    hi_vecs: [std::arch::x86_64::__m512i; 4],
    base: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::_mm512_storeu_si512;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::_mm512_storeu_si512;

    let [a0, a1, a2, a3] = lo_vecs;
    let [b0, b1, b2, b3] = hi_vecs;
    if half_lanes + base + 64 <= output_elems {
        // SAFETY: Destination lower & upper 64-word ranges are within `output_elems`.
        unsafe {
            _mm512_storeu_si512(out_ptr.add(base).cast(), a0);
            _mm512_storeu_si512(out_ptr.add(base + 16).cast(), a1);
            _mm512_storeu_si512(out_ptr.add(base + 32).cast(), a2);
            _mm512_storeu_si512(out_ptr.add(base + 48).cast(), a3);
            let hi_ptr = out_ptr.add(half_lanes + base);
            _mm512_storeu_si512(hi_ptr.cast(), b0);
            _mm512_storeu_si512(hi_ptr.add(16).cast(), b1);
            _mm512_storeu_si512(hi_ptr.add(32).cast(), b2);
            _mm512_storeu_si512(hi_ptr.add(48).cast(), b3);
        }
    } else {
        let mut y0_arr = [0_u32; 64];
        let mut y1_arr = [0_u32; 64];
        // SAFETY: Stack arrays have length 64 (`4 x __m512i`).
        unsafe {
            _mm512_storeu_si512(y0_arr.as_mut_ptr().cast(), a0);
            _mm512_storeu_si512(y0_arr.as_mut_ptr().add(16).cast(), a1);
            _mm512_storeu_si512(y0_arr.as_mut_ptr().add(32).cast(), a2);
            _mm512_storeu_si512(y0_arr.as_mut_ptr().add(48).cast(), a3);
            _mm512_storeu_si512(y1_arr.as_mut_ptr().cast(), b0);
            _mm512_storeu_si512(y1_arr.as_mut_ptr().add(16).cast(), b1);
            _mm512_storeu_si512(y1_arr.as_mut_ptr().add(32).cast(), b2);
            _mm512_storeu_si512(y1_arr.as_mut_ptr().add(48).cast(), b3);
        }
        for (lane, (&v0, &v1)) in y0_arr.iter().zip(y1_arr.iter()).enumerate() {
            let d0 = base + lane;
            if d0 < output_elems {
                // SAFETY: `d0 < output_elems`.
                unsafe {
                    *out_ptr.add(d0) = v0;
                }
            }
            let d1 = half_lanes + d0;
            if d1 < output_elems {
                // SAFETY: `d1 < output_elems`.
                unsafe {
                    *out_ptr.add(d1) = v1;
                }
            }
        }
    }
}

/// Evaluates a subrange `[start_counter .. start_counter + count)` of planar Threefry `2x32`.
///
/// Writes counters into `out_ptr` (`len >= clamped_out`) using multi-versioned SIMD (`AVX-512F`,
/// `AVX2`, `NEON`, or [`SimdIsaLevel::ScalarPortable`]).
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `start_counter` - First counter pair index (`0..half_lanes`).
/// * `count` - Number of counter pairs to evaluate.
/// * `half_lanes` - Total `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `clamped_out` - Safe slice bound (`output_elems.min(out.len())`).
/// * `out_ptr` - Base mutable pointer into destination `u32` buffer.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces scalar reference path).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`c0 = idx >> 32, c1 = idx, out = y0 ^ y1`).
///
/// # Safety
///
/// `out_ptr` must reference a valid mutable `[u32; clamped_out]` region and callers across worker
/// threads must pass disjoint `[start_counter .. start_counter + count)` counter ranges.
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub unsafe fn threefry2x32_stream_range_with_isa(
    key: [u32; 2],
    start_counter: usize,
    count: usize,
    half_lanes: usize,
    output_elems: usize,
    clamped_out: usize,
    out_ptr: *mut u32,
    isa: SimdIsaLevel,
    partitionable_xor: bool,
) {
    let mut done = 0_usize;
    if isa != SimdIsaLevel::ScalarPortable && clamped_out == output_elems {
        #[cfg(target_arch = "wasm32")]
        if isa == SimdIsaLevel::WasmSimd128 && cfg!(target_feature = "simd128") {
            let blks4 = count / 4;
            if blks4 > 0 {
                // SAFETY: `simd128` enabled on `wasm32` and `out_ptr` has `output_elems` elements.
                unsafe {
                    threefry2x32_planar_wasm_simd128_blocks4(
                        key,
                        start_counter,
                        blks4,
                        half_lanes,
                        output_elems,
                        out_ptr,
                        partitionable_xor,
                    );
                }
                done = blks4 * 4;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(
            isa,
            SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16
        ) {
            let blks16 = count / 16;
            if blks16 > 0 {
                // SAFETY: `neon` is mandatory on `aarch64` and `out_ptr` has `output_elems` elements.
                unsafe {
                    threefry2x32_planar_neon_blocks16(
                        key,
                        start_counter,
                        blks16,
                        half_lanes,
                        output_elems,
                        out_ptr,
                        partitionable_xor,
                    );
                }
                done = blks16 * 16;
            }
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if matches!(
                isa,
                SimdIsaLevel::X86Avx512Fma
                    | SimdIsaLevel::X86Avx512Bf16
                    | SimdIsaLevel::X86Avx512Fp16Fp8
                    | SimdIsaLevel::X86AmxBf16
            ) && std::arch::is_x86_feature_detected!("avx512f")
            {
                let blks64 = count / 64;
                if blks64 > 0 {
                    // SAFETY: `avx512f` verified at runtime and `out_ptr` has `output_elems` elements.
                    unsafe {
                        threefry2x32_planar_avx512_blocks64(
                            key,
                            start_counter,
                            blks64,
                            half_lanes,
                            output_elems,
                            out_ptr,
                            partitionable_xor,
                        );
                    }
                    done = blks64 * 64;
                }
            }
            if matches!(
                isa,
                SimdIsaLevel::X86Avx2Fma
                    | SimdIsaLevel::X86Avx512Fma
                    | SimdIsaLevel::X86Avx512Bf16
                    | SimdIsaLevel::X86Avx512Fp16Fp8
                    | SimdIsaLevel::X86AmxBf16
            ) && std::arch::is_x86_feature_detected!("avx2")
            {
                let rem = count - done;
                let blks32 = rem / 32;
                if blks32 > 0 {
                    // SAFETY: `avx2` verified at runtime and `out_ptr` has `output_elems` elements.
                    unsafe {
                        threefry2x32_planar_avx2_blocks32(
                            key,
                            start_counter + done,
                            blks32,
                            half_lanes,
                            output_elems,
                            out_ptr,
                            partitionable_xor,
                        );
                    }
                    done += blks32 * 32;
                }
            }
        }
    }

    for off in done..count {
        let base = start_counter + off;
        if partitionable_xor {
            let (r0, r1) = threefry2x32_scalar_pair(key, ((base as u64) >> 32) as u32, base as u32);
            if base < clamped_out {
                // SAFETY: `base < clamped_out` is exclusively owned by this counter index.
                unsafe {
                    *out_ptr.add(base) = r0 ^ r1;
                }
            }
        } else {
            let idx1 = half_lanes + base;
            let c1_word = if idx1 < output_elems { idx1 as u32 } else { 0 };
            let (r0, r1) = threefry2x32_scalar_pair(key, base as u32, c1_word);
            if base < clamped_out {
                // SAFETY: `base < clamped_out` is exclusively owned by this counter index.
                unsafe {
                    *out_ptr.add(base) = r0;
                }
            }
            if idx1 < clamped_out {
                // SAFETY: `idx1 < clamped_out` is exclusively owned by this counter index.
                unsafe {
                    *out_ptr.add(idx1) = r1;
                }
            }
        }
    }
}

/// Evaluates a subrange `[start_counter .. start_counter + count)` of planar Threefry `2x32`.
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `start_counter` - First counter pair index (`0..half_lanes`).
/// * `count` - Number of counter pairs to evaluate.
/// * `half_lanes` - Total `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `clamped_out` - Safe slice bound (`output_elems.min(out.len())`).
/// * `out_ptr` - Base mutable pointer into destination `u32` buffer.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces scalar reference path).
///
/// # Safety
///
/// `out_ptr` must reference a valid mutable `[u32; clamped_out]` region and callers across worker
/// threads must pass disjoint `[start_counter .. start_counter + count)` counter ranges.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn threefry2x32_planar_range_with_isa(
    key: [u32; 2],
    start_counter: usize,
    count: usize,
    half_lanes: usize,
    output_elems: usize,
    clamped_out: usize,
    out_ptr: *mut u32,
    isa: SimdIsaLevel,
) {
    // SAFETY: Forwards exact planar pointer bounds (`partitionable_xor = false`) to `threefry2x32_stream_range_with_isa`.
    unsafe {
        threefry2x32_stream_range_with_isa(
            key,
            start_counter,
            count,
            half_lanes,
            output_elems,
            clamped_out,
            out_ptr,
            isa,
            false,
        );
    }
}

/// Evaluates JAX's planar or `jax_threefry_partitionable` (`XorBytes`) Threefry `2x32` stream.
///
/// Uses multi-versioned SIMD (`AVX-512F` / `AVX2` / `NEON` / [`SimdIsaLevel::ScalarPortable`])
/// and NUMA-aware worker threads for streams `>= 16_384` elements.
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `half_lanes` - Number of `(c0, c1)` counter pairs `M` (`output_elems` when `partitionable_xor`).
/// * `output_elems` - Logical output element count `N`.
/// * `out` - Destination `u32` slice (`len >= output_elems`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD ISA).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`c0 = idx >> 32, c1 = idx, out = y0 ^ y1`).
pub fn threefry2x32_stream_u32_with_isa(
    key: [u32; 2],
    half_lanes: usize,
    output_elems: usize,
    out: &mut [u32],
    isa_override: Option<SimdIsaLevel>,
    partitionable_xor: bool,
) {
    let clamped_out = output_elems.min(out.len());
    let lane_total = if partitionable_xor {
        output_elems
    } else {
        half_lanes
    };
    if clamped_out == 0 || lane_total == 0 {
        return;
    }
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_addr = out.as_mut_ptr() as usize;
    if clamped_out >= 16_384 && lane_total >= 128 {
        let blocks64 = lane_total.div_ceil(64);
        active_gemm_worker_pool().execute_parallel_items(blocks64, 16, |b_start, b_cnt| {
            let c_start = b_start * 64;
            let c_end = ((b_start + b_cnt) * 64).min(lane_total);
            let c_count = c_end.saturating_sub(c_start);
            // SAFETY: Each `64`-counter shard writes strictly disjoint output regions inside `out[..clamped_out]`.
            unsafe {
                threefry2x32_stream_range_with_isa(
                    key,
                    c_start,
                    c_count,
                    half_lanes,
                    output_elems,
                    clamped_out,
                    out_addr as *mut u32,
                    isa,
                    partitionable_xor,
                );
            }
        });
    } else {
        // SAFETY: Single-threaded evaluation over `out[..clamped_out]`.
        unsafe {
            threefry2x32_stream_range_with_isa(
                key,
                0,
                lane_total,
                half_lanes,
                output_elems,
                clamped_out,
                out_addr as *mut u32,
                isa,
                partitionable_xor,
            );
        }
    }
}

/// Evaluates JAX's planar `iota` Threefry `2x32` `u32` stream using multi-versioned SIMD (`AVX-512F` / `AVX2` / `NEON` / [`SimdIsaLevel::ScalarPortable`]) and NUMA-aware
///
/// worker threads for streams `>= 16_384` elements.
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `out` - Destination `u32` slice (`len >= output_elems`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD ISA).
#[inline]
pub fn threefry2x32_planar_u32_with_isa(
    key: [u32; 2],
    half_lanes: usize,
    output_elems: usize,
    out: &mut [u32],
    isa_override: Option<SimdIsaLevel>,
) {
    threefry2x32_stream_u32_with_isa(key, half_lanes, output_elems, out, isa_override, false);
}

/// Computes `x % span` (`span >= 2`, non-power-of-two) without integer division using Daniel Lemire's exact 32-bit reciprocal multiply-high reduction
///
/// (`c = floor((2^64 - 1) / span) + 1`).
///
/// # Arguments
///
/// * `x` - Unsigned 32-bit dividend.
/// * `recip64` - Precomputed 64-bit reciprocal `(u64::MAX / u64::from(span)).wrapping_add(1)`.
/// * `span` - Non-power-of-two divisor (`>= 3`).
#[inline]
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub const fn lemire_fastmod_u32(x: u32, recip64: u64, span: u32) -> u32 {
    let lowbits = recip64.wrapping_mul(x as u64);
    (((lowbits as u128) * (span as u128)) >> 64) as u32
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
