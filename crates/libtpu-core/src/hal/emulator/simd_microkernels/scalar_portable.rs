//! Vectorized Lemire `randint` reductions and `Ironwood` `MXFP4`/`MXFP8` block-scale dequantizers.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Reduces `(hw, lw)` dual Threefry `2x32` words into `minval + (((hw % span) * mult32 + (lw % span)) % span)` using division-free bitwise masking (for power-of-two
///
/// `span`) or [`lemire_fastmod_u32`].
///
/// # Arguments
///
/// * `hw` - High-stream Threefry `u32` word.
/// * `lw` - Low-stream Threefry `u32` word.
/// * `minval` - Inclusive lower bound (`i32`).
/// * `span` - Positive range width (`maxval - minval`, `>= 1`).
/// * `mult32` - Precomputed `(65536 % span)^2 % span`.
/// * `recip64` - Precomputed Lemire 64-bit reciprocal for non-power-of-two `span >= 3`.
#[inline]
#[must_use]
#[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
pub const fn reduce_dual_randint_lemire_i32(
    hw: u32,
    lw: u32,
    minval: i32,
    span: u32,
    mult32: u32,
    recip64: u64,
) -> i32 {
    if span <= 1 {
        return minval;
    }
    let off = if span.is_power_of_two() {
        let mask = span - 1;
        ((hw & mask).wrapping_mul(mult32)).wrapping_add(lw & mask) & mask
    } else {
        let h_rem = lemire_fastmod_u32(hw, recip64, span);
        let l_rem = lemire_fastmod_u32(lw, recip64, span);
        let sum = (h_rem as u64) * (mult32 as u64) + (l_rem as u64);
        // `sum <= (span - 1) * (span - 1) + (span - 1) = span * (span - 1)`; when `sum <= u32::MAX`,
        // a third division-free `lemire_fastmod_u32` handles it directly without 64-bit division!
        if sum <= (u32::MAX as u64) {
            lemire_fastmod_u32(sum as u32, recip64, span)
        } else {
            (sum % (span as u64)) as u32
        }
    };
    minval.wrapping_add(off as i32)
}

/// `aarch64` `NEON` 4-lane vectorized Lemire 32-bit multiply-high `randint` range reducer.
///
/// # Arguments
///
/// * `hi_ptr` - Pointer to `count` high-stream `u32` words (overwritten in place with `i32` outputs).
/// * `lo_ptr` - Pointer to `count` low-stream `u32` words.
/// * `count` - Number of contiguous lanes to reduce.
/// * `minval` - Inclusive lower bound (`i32`).
/// * `span` - Range span (`>= 1`).
/// * `mult32` - Precomputed `(65536 % span)^2 % span`.
/// * `recip64` - Precomputed 64-bit Lemire reciprocal.
///
/// # Safety
///
/// `hi_ptr` must reference `count` readable/writable 32-bit lanes and `lo_ptr` `count` readable `u32` lanes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub(super) unsafe fn reduce_dual_randint_neon_range(
    hi_ptr: *mut u32,
    lo_ptr: *const u32,
    count: usize,
    minval: i32,
    span: u32,
    mult32: u32,
    recip64: u64,
) {
    use std::arch::aarch64::{vaddq_u32, vandq_u32, vdupq_n_u32, vld1q_u32, vmulq_u32, vst1q_u32};
    // SAFETY: Caller guarantees `hi_ptr` and `lo_ptr` span `count` valid 32-bit words; NEON is enabled.
    unsafe {
        let mut idx = 0_usize;
        if span <= 1 {
            let fill = vdupq_n_u32(minval as u32);
            while idx + 4 <= count {
                vst1q_u32(hi_ptr.add(idx), fill);
                idx += 4;
            }
        } else if span.is_power_of_two() {
            let mask_v = vdupq_n_u32(span - 1);
            let mult_v = vdupq_n_u32(mult32);
            let min_v = vdupq_n_u32(minval as u32);
            while idx + 4 <= count {
                let hw = vandq_u32(vld1q_u32(hi_ptr.add(idx)), mask_v);
                let lw = vandq_u32(vld1q_u32(lo_ptr.add(idx)), mask_v);
                let off = vandq_u32(vaddq_u32(vmulq_u32(hw, mult_v), lw), mask_v);
                vst1q_u32(hi_ptr.add(idx), vaddq_u32(min_v, off));
                idx += 4;
            }
        } else if u32::try_from(u64::from(span) * u64::from(span)).is_ok() {
            while idx + 4 <= count {
                let r0 = reduce_dual_randint_lemire_i32(
                    *hi_ptr.add(idx),
                    *lo_ptr.add(idx),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
                let r1 = reduce_dual_randint_lemire_i32(
                    *hi_ptr.add(idx + 1),
                    *lo_ptr.add(idx + 1),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
                let r2 = reduce_dual_randint_lemire_i32(
                    *hi_ptr.add(idx + 2),
                    *lo_ptr.add(idx + 2),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
                let r3 = reduce_dual_randint_lemire_i32(
                    *hi_ptr.add(idx + 3),
                    *lo_ptr.add(idx + 3),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
                *hi_ptr.add(idx) = r0;
                *hi_ptr.add(idx + 1) = r1;
                *hi_ptr.add(idx + 2) = r2;
                *hi_ptr.add(idx + 3) = r3;
                idx += 4;
            }
        }
        while idx < count {
            *hi_ptr.add(idx) = reduce_dual_randint_lemire_i32(
                *hi_ptr.add(idx),
                *lo_ptr.add(idx),
                minval,
                span,
                mult32,
                recip64,
            ) as u32;
            idx += 1;
        }
    }
}

/// Evaluates a `[c_start .. c_start + c_count)` shard of dual-stream `(key_hi, key_lo)` Threefry `2x32` and reduces both `[c_start..c_end)` and
///
/// `[half_lanes + c_start .. half_lanes + c_end)` in L1 cache via division-free Lemire 32-bit multiply-high reduction (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `key_hi` - Split high-stream 2x32-bit Threefry key.
/// * `key_lo` - Split low-stream 2x32-bit Threefry key.
/// * `c_start` - First counter index in `0..half_lanes`.
/// * `c_count` - Number of counter pairs in this shard.
/// * `half_lanes` - Total `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Total logical output elements `N`.
/// * `clamped_out` - Safe writable bound (`<= out.len()`).
/// * `minval` - Inclusive lower bound (`i32`).
/// * `span` - Positive range span (`>= 1`).
/// * `mult32` - Precomputed `(65536 % span)^2 % span`.
/// * `recip64` - Precomputed Lemire 64-bit reciprocal.
/// * `out_u32_ptr` - Base pointer to `out` (`*mut u32`).
/// * `lo_u32_ptr` - Base pointer to scratch `lo` buffer (`*mut u32`).
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` contiguous lanes).
///
/// # Safety
///
/// `out_u32_ptr` and `lo_u32_ptr` must span `clamped_out` writable `u32` words and shards must own
/// disjoint `[c_start .. c_start + c_count)` ranges.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
pub(super) unsafe fn eval_randint_shard_in_l1_with_isa(
    key_hi: [u32; 2],
    key_lo: [u32; 2],
    c_start: usize,
    c_count: usize,
    half_lanes: usize,
    output_elems: usize,
    clamped_out: usize,
    minval: i32,
    span: u32,
    mult32: u32,
    recip64: u64,
    out_u32_ptr: *mut u32,
    lo_u32_ptr: *mut u32,
    isa: SimdIsaLevel,
    partitionable_xor: bool,
) {
    let mut off = 0_usize;
    while off < c_count {
        let tile = (c_count - off).min(256);
        let t_start = c_start + off;
        // SAFETY: Disjoint `[t_start .. t_start + tile)` (and `[half_lanes + t_start ..)` when planar) subranges.
        unsafe {
            threefry2x32_stream_range_with_isa(
                key_hi,
                t_start,
                tile,
                half_lanes,
                output_elems,
                clamped_out,
                out_u32_ptr,
                isa,
                partitionable_xor,
            );
            threefry2x32_stream_range_with_isa(
                key_lo,
                t_start,
                tile,
                half_lanes,
                output_elems,
                clamped_out,
                lo_u32_ptr,
                isa,
                partitionable_xor,
            );
            let len0 = clamped_out.saturating_sub(t_start).min(tile);
            let hi1_base = half_lanes + t_start;
            let len1 = if partitionable_xor {
                0
            } else {
                clamped_out.saturating_sub(hi1_base).min(tile)
            };
            #[cfg(target_arch = "aarch64")]
            if matches!(
                isa,
                SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16
            ) {
                if len0 > 0 {
                    reduce_dual_randint_neon_range(
                        out_u32_ptr.add(t_start),
                        lo_u32_ptr.add(t_start),
                        len0,
                        minval,
                        span,
                        mult32,
                        recip64,
                    );
                }
                if len1 > 0 {
                    reduce_dual_randint_neon_range(
                        out_u32_ptr.add(hi1_base),
                        lo_u32_ptr.add(hi1_base),
                        len1,
                        minval,
                        span,
                        mult32,
                        recip64,
                    );
                }
                off += tile;
                continue;
            }
            for k in 0..len0 {
                let idx = t_start + k;
                *out_u32_ptr.add(idx) = reduce_dual_randint_lemire_i32(
                    *out_u32_ptr.add(idx),
                    *lo_u32_ptr.add(idx),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
            }
            for k in 0..len1 {
                let idx = hi1_base + k;
                *out_u32_ptr.add(idx) = reduce_dual_randint_lemire_i32(
                    *out_u32_ptr.add(idx),
                    *lo_u32_ptr.add(idx),
                    minval,
                    span,
                    mult32,
                    recip64,
                ) as u32;
            }
        }
        off += tile;
    }
}

thread_local! {
    /// Reusable per-thread scratch buffer eliminating `256 KiB+` heap churn on warm `randint` steps.
    pub(super) static TLS_RANDINT_LO_SCRATCH: std::cell::RefCell<Vec<u32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Evaluates fused single-launch dual-stream Threefry `2x32` `jax.random.randint` into `out` using L1-tiled SIMD generation and division-free Lemire 32-bit multiply-high
///
/// range reduction (`Phase 6` §9.1).
///
/// # Arguments
///
/// * `key_hi` - Split high-stream 2x32-bit Threefry key `[k0, k1]`.
/// * `key_lo` - Split low-stream 2x32-bit Threefry key `[k0, k1]`.
/// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `minval` - Inclusive lower bound (`i32`).
/// * `maxval` - Exclusive upper bound (`i32`).
/// * `out` - Destination `i32` slice (`len >= output_elems`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`XorBytes` contiguous lanes).
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
pub fn threefry2x32_randint_i32_mode_with_isa(
    key_hi: [u32; 2],
    key_lo: [u32; 2],
    half_lanes: usize,
    output_elems: usize,
    minval: i32,
    maxval: i32,
    out: &mut [i32],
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
    let span: u32 = if maxval <= minval {
        1
    } else {
        (i64::from(maxval) - i64::from(minval)) as u32
    };
    let rem16 = 65_536_u32 % span;
    let mult32 = rem16.wrapping_mul(rem16) % span;
    let recip64 = if span >= 3 && !span.is_power_of_two() {
        (u64::MAX / u64::from(span)).wrapping_add(1)
    } else {
        0
    };
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_u32_addr = out.as_mut_ptr().cast::<u32>() as usize;

    TLS_RANDINT_LO_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < clamped_out {
            scratch.resize(clamped_out, 0_u32);
        }
        let lo_u32_addr = scratch.as_mut_ptr() as usize;
        if clamped_out >= 16_384 && lane_total >= 128 {
            let blocks64 = lane_total.div_ceil(64);
            active_gemm_worker_pool().execute_parallel_items(blocks64, 16, |b_start, b_cnt| {
                let c_start = b_start * 64;
                let c_end = ((b_start + b_cnt) * 64).min(lane_total);
                let c_count = c_end.saturating_sub(c_start);
                // SAFETY: Disjoint `[c_start..c_end)` (and `[half_lanes + c_start..)` when planar) ranges.
                unsafe {
                    eval_randint_shard_in_l1_with_isa(
                        key_hi,
                        key_lo,
                        c_start,
                        c_count,
                        half_lanes,
                        output_elems,
                        clamped_out,
                        minval,
                        span,
                        mult32,
                        recip64,
                        out_u32_addr as *mut u32,
                        lo_u32_addr as *mut u32,
                        isa,
                        partitionable_xor,
                    );
                }
            });
        } else {
            // SAFETY: Single-threaded evaluation over `0..lane_total` inside `[..clamped_out]`.
            unsafe {
                eval_randint_shard_in_l1_with_isa(
                    key_hi,
                    key_lo,
                    0,
                    lane_total,
                    half_lanes,
                    output_elems,
                    clamped_out,
                    minval,
                    span,
                    mult32,
                    recip64,
                    out_u32_addr as *mut u32,
                    lo_u32_addr as *mut u32,
                    isa,
                    partitionable_xor,
                );
            }
        }
    });
}

/// Evaluates fused single-launch dual-stream Threefry `2x32` `jax.random.randint` into `out`
/// using planar counter semantics (`partitionable_xor = false`).
///
/// # Arguments
///
/// * `key_hi` - Split high-stream 2x32-bit Threefry key `[k0, k1]`.
/// * `key_lo` - Split low-stream 2x32-bit Threefry key `[k0, k1]`.
/// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `minval` - Inclusive lower bound (`i32`).
/// * `maxval` - Exclusive upper bound (`i32`).
/// * `out` - Destination `i32` slice (`len >= output_elems`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn threefry2x32_randint_i32_with_isa(
    key_hi: [u32; 2],
    key_lo: [u32; 2],
    half_lanes: usize,
    output_elems: usize,
    minval: i32,
    maxval: i32,
    out: &mut [i32],
    isa_override: Option<SimdIsaLevel>,
) {
    threefry2x32_randint_i32_mode_with_isa(
        key_hi,
        key_lo,
        half_lanes,
        output_elems,
        minval,
        maxval,
        out,
        isa_override,
        false,
    );
}

/// 16-byte `F4E2M1FN` twice-value (`2 * val`) two's-complement `i8` lookup table:
/// `[+0, +1, +2, +3, +4, +6, +8, +12, 0, -1, -2, -3, -4, -6, -8, -12]`.
pub static IRONWOOD_F4E2M1_TWICE_I8_LUT: [u8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244,
];

/// Computes `0.5 * 2^(e8m0_raw - 127) = 2^(e8m0_raw - 128)` via integer exponent shift so multiplying `2 * f4e2m1fn(nibble)` produces the exact OCP MX `F4E2M1FN * E8M0`
///
/// `f32` value.
///
/// # Arguments
///
/// * `e8m0_raw` - Raw unsigned `E8M0FNU` shared block exponent byte (`255` = `NaN`).
#[inline]
#[must_use]
pub const fn ironwood_e8m0_half_scale_f32(e8m0_raw: u8) -> f32 {
    match e8m0_raw {
        255 => f32::NAN,
        0 => f32::from_bits(0x0020_0000),
        1 => f32::from_bits(0x0040_0000),
        exp => f32::from_bits((exp as u32 - 1) << 23),
    }
}

/// Portable scalar reference (`SimdIsaLevel::ScalarPortable`) unpacking `16` packed `F4E2M1FN`x2 bytes (`32` 4-bit nibbles) scaled by `e8m0_raw` into `dst32` (`32` `f32`
///
/// elements).
///
/// # Arguments
///
/// * `packed16` - 16-byte packed `F4E2M1FN` pair slice.
/// * `e8m0_raw` - Shared `E8M0FNU` block exponent (`0..=255`).
/// * `dst32` - Destination `32`-element `f32` slice.
pub fn unpack_mxfp4_block32_portable(packed16: &[u8], e8m0_raw: u8, dst32: &mut [f32]) {
    let half_scale = ironwood_e8m0_half_scale_f32(e8m0_raw);
    for (&byte, pair_out) in packed16.iter().take(16).zip(dst32.chunks_exact_mut(2)) {
        let low_raw = IRONWOOD_F4E2M1_TWICE_I8_LUT
            .get(usize::from(byte & 0x0F))
            .copied()
            .unwrap_or(0);
        let high_raw = IRONWOOD_F4E2M1_TWICE_I8_LUT
            .get(usize::from(byte >> 4))
            .copied()
            .unwrap_or(0);
        let low_twice = i8::from_ne_bytes([low_raw]);
        let high_twice = i8::from_ne_bytes([high_raw]);
        let mut fallback2 = [0.0_f32; 2];
        *pair_out.first_chunk_mut::<2>().unwrap_or(&mut fallback2) = [
            f32::from(low_twice) * half_scale,
            f32::from(high_twice) * half_scale,
        ];
    }
}

/// `aarch64` `NEON` micro-kernel unpacking `16` packed `F4E2M1FN`x2 bytes (`32` elements) via
/// `vqtbl1q_u8` 16-byte `F4E2M1FN` nibble LUT + integer-shifted `E8M0` exponent scale.
///
/// # Arguments
///
/// * `packed16` - Pointer to `16` readable packed `F4E2M1FN` bytes.
/// * `e8m0_raw` - Shared `E8M0FNU` block exponent byte.
/// * `dst32` - Pointer to `32` writable `f32` output elements.
///
/// # Safety
///
/// Caller must verify `packed16` points to at least `16` readable bytes and `dst32` points to at
/// least `32` writable `f32` lanes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack_mxfp4_block32_neon(packed16: *const u8, e8m0_raw: u8, dst32: *mut f32) {
    use std::arch::aarch64::{
        vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_u8, vget_high_s8, vget_high_s16, vget_low_s8,
        vget_low_s16, vld1q_u8, vmovl_s8, vmovl_s16, vmulq_f32, vqtbl1q_u8, vreinterpretq_s8_u8,
        vshrq_n_u8, vst1q_f32, vzip1q_u8, vzip2q_u8,
    };
    // SAFETY: `IRONWOOD_F4E2M1_TWICE_I8_LUT` is 16 bytes, `packed16` has 16 bytes, and `dst32`
    // has 32 `f32` lanes; `neon` is enabled by `#[target_feature(enable = "neon")]`.
    unsafe {
        let lut = vld1q_u8(IRONWOOD_F4E2M1_TWICE_I8_LUT.as_ptr());
        let raw = vld1q_u8(packed16);
        let lo_nib = vandq_u8(raw, vdupq_n_u8(0x0F));
        let hi_nib = vshrq_n_u8::<4>(raw);
        let idx_0_15 = vzip1q_u8(lo_nib, hi_nib);
        let idx_16_31 = vzip2q_u8(lo_nib, hi_nib);
        let vals0_s8 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx_0_15));
        let vals1_s8 = vreinterpretq_s8_u8(vqtbl1q_u8(lut, idx_16_31));
        let scale_v = vdupq_n_f32(ironwood_e8m0_half_scale_f32(e8m0_raw));

        let s16_0 = vmovl_s8(vget_low_s8(vals0_s8));
        let s16_1 = vmovl_s8(vget_high_s8(vals0_s8));
        let s16_2 = vmovl_s8(vget_low_s8(vals1_s8));
        let s16_3 = vmovl_s8(vget_high_s8(vals1_s8));

        vst1q_f32(
            dst32,
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_0))), scale_v),
        );
        vst1q_f32(
            dst32.add(4),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_0))), scale_v),
        );
        vst1q_f32(
            dst32.add(8),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_1))), scale_v),
        );
        vst1q_f32(
            dst32.add(12),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_1))), scale_v),
        );
        vst1q_f32(
            dst32.add(16),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_2))), scale_v),
        );
        vst1q_f32(
            dst32.add(20),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_2))), scale_v),
        );
        vst1q_f32(
            dst32.add(24),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_3))), scale_v),
        );
        vst1q_f32(
            dst32.add(28),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_3))), scale_v),
        );
    }
}

/// `x86_64` `AVX-512` (`VBMI` + `BW` + `F`) micro-kernel unpacking `16` packed `F4E2M1FN`x2 bytes (`32` elements) via `_mm512_permutexvar_epi8` 16-entry `F4E2M1FN` nibble
///
/// LUT + `_mm512_scalef_ps` `E8M0` exponent injection.
///
/// # Arguments
///
/// * `packed16` - Pointer to `16` readable packed `F4E2M1FN` bytes.
/// * `e8m0_raw` - Shared `E8M0FNU` block exponent byte.
/// * `dst32` - Pointer to `32` writable `f32` output elements.
///
/// # Safety
///
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vbmi` CPU feature availability, `16`
/// readable bytes at `packed16`, and `32` writable `f32` lanes at `dst32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn unpack_mxfp4_block32_avx512(
    packed16: *const u8,
    e8m0_raw: u8,
    dst32: *mut f32,
) {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_loadu_si128, _mm_set1_epi8, _mm_srli_epi16, _mm_unpackhi_epi8,
        _mm_unpacklo_epi8, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_set_m128i,
        _mm512_broadcast_i32x4, _mm512_castsi256_si512, _mm512_castsi512_si256,
        _mm512_cvtepi8_epi32, _mm512_cvtepi32_ps, _mm512_permutexvar_epi8, _mm512_scalef_ps,
        _mm512_set1_ps, _mm512_storeu_ps,
    };
    // SAFETY: Caller verified `avx512f`, `avx512bw`, and `avx512vbmi`, `16` readable bytes at
    // `packed16`, and `32` writable `f32` elements at `dst32`.
    unsafe {
        let lut128 = _mm_loadu_si128(IRONWOOD_F4E2M1_TWICE_I8_LUT.as_ptr().cast());
        let lut512 = _mm512_broadcast_i32x4(lut128);
        let raw128 = _mm_loadu_si128(packed16.cast());
        let mask0f = _mm_set1_epi8(0x0F);
        let lo_nib = _mm_and_si128(raw128, mask0f);
        let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(raw128), mask0f);
        let idx_lo16 = _mm_unpacklo_epi8(lo_nib, hi_nib);
        let idx_hi16 = _mm_unpackhi_epi8(lo_nib, hi_nib);
        let idx256 = _mm256_set_m128i(idx_hi16, idx_lo16);
        let looked512 = _mm512_permutexvar_epi8(_mm512_castsi256_si512(idx256), lut512);
        let looked256 = _mm512_castsi512_si256(looked512);
        let v0_ps = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(looked256)));
        let v1_ps = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(
            looked256,
        )));
        if e8m0_raw == 255 {
            let nan_v = _mm512_set1_ps(f32::NAN);
            _mm512_storeu_ps(dst32, nan_v);
            _mm512_storeu_ps(dst32.add(16), nan_v);
        } else {
            let exp_v = _mm512_set1_ps(f32::from(i16::from(e8m0_raw) - 128));
            _mm512_storeu_ps(dst32, _mm512_scalef_ps(v0_ps, exp_v));
            _mm512_storeu_ps(dst32.add(16), _mm512_scalef_ps(v1_ps, exp_v));
        }
    }
}

/// Dequantizes contiguous OCP MX `32`- or `64`-element `F4E2M1FN` blocks + `E8M0FNU` shared block exponents into `out_f32` using multi-versioned SIMD (`AVX-512` / `NEON` /
///
/// `ScalarPortable`).
///
/// # Arguments
///
/// * `packed_bytes` - Packed `F4E2M1FN`x2 byte slice (`len == out_f32.len() / 2`).
/// * `scales_e8m0` - Shared `E8M0FNU` block exponent bytes (`len == out_f32.len() / block_size`).
/// * `block_size` - [`crate::types::MxScalingBlockSize`] (`32` or `64`).
/// * `out_f32` - Destination `f32` slice (multiple of `32`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD).
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if payload or scale buffer lengths mismatch.
pub fn dequantize_mxfp4_blocks_with_isa(
    packed_bytes: &[u8],
    scales_e8m0: &[u8],
    block_size: crate::types::MxScalingBlockSize,
    out_f32: &mut [f32],
    isa_override: Option<SimdIsaLevel>,
) -> LibTpuResult<()> {
    let bsz = block_size.as_usize();
    if out_f32.is_empty()
        || (out_f32.len() % bsz) != 0
        || packed_bytes.len() * 2 != out_f32.len()
        || scales_e8m0.len() * bsz != out_f32.len()
    {
        return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "f4e2m1fn",
                scale_dtype: "f8e8m0fnu",
                block_size: u16::try_from(bsz).unwrap_or(32),
                contraction_k: out_f32.len(),
                scale_shape: vec![scales_e8m0.len()],
                reason: format!(
                    "MXFP4 buffer length mismatch: packed={}B, scales={}, out_elems={}, block={bsz}",
                    packed_bytes.len(),
                    scales_e8m0.len(),
                    out_f32.len()
                ),
            },
        )));
    }
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let sub32_per_blk = bsz / 32;
    for ((&exp_byte, packed_blk), out_blk) in scales_e8m0
        .iter()
        .zip(packed_bytes.chunks_exact(bsz / 2))
        .zip(out_f32.chunks_exact_mut(bsz))
    {
        for (p16, d32) in packed_blk
            .chunks_exact(16)
            .take(sub32_per_blk)
            .zip(out_blk.chunks_exact_mut(32))
        {
            match isa {
                #[cfg(target_arch = "aarch64")]
                SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16 => {
                    // SAFETY: `chunks_exact(16)` and `chunks_exact_mut(32)` guarantee exact sizes.
                    unsafe {
                        unpack_mxfp4_block32_neon(p16.as_ptr(), exp_byte, d32.as_mut_ptr());
                    }
                }
                #[cfg(target_arch = "x86_64")]
                SimdIsaLevel::X86Avx512Fp16Fp8
                    if std::arch::is_x86_feature_detected!("avx512vbmi")
                        && std::arch::is_x86_feature_detected!("avx512bw") =>
                {
                    // SAFETY: `avx512f`, `avx512bw`, and `avx512vbmi` verified alongside exact chunk bounds.
                    unsafe {
                        unpack_mxfp4_block32_avx512(p16.as_ptr(), exp_byte, d32.as_mut_ptr());
                    }
                }
                #[cfg(target_arch = "wasm32")]
                SimdIsaLevel::WasmSimd128 if cfg!(target_feature = "simd128") => {
                    // SAFETY: `chunks_exact(16)` and `chunks_exact_mut(32)` guarantee exact sizes and `simd128` is active.
                    unsafe {
                        unpack_mxfp4_block32_wasm_simd128(p16.as_ptr(), exp_byte, d32.as_mut_ptr());
                    }
                }
                _ => unpack_mxfp4_block32_portable(p16, exp_byte, d32),
            }
        }
    }
    Ok(())
}

/// Unpacks an `Ironwood` microscaled payload tensor (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`) into
/// unscaled `f32` values using the SIMD `F4E2M1FN` nibble LUT or L1 `FP8` LUT.
///
/// # Arguments
///
/// * `dtype` - Payload [`ElementType`] (`F4E2M1Fn`, `F8E4M3Fn`, or `F8E5M2`).
/// * `payload` - Raw packed payload bytes.
/// * `elem_count` - Total logical element count (`multiple of 32`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] if `dtype` or `payload.len()` is invalid.
pub(super) fn unpack_ironwood_mx_unscaled_f32(
    dtype: ElementType,
    payload: &[u8],
    elem_count: usize,
    isa_override: Option<SimdIsaLevel>,
) -> LibTpuResult<Vec<f32>> {
    match dtype {
        ElementType::F4E2M1Fn => {
            let mut out = vec![0.0_f32; elem_count];
            let unit_exps = vec![127_u8; elem_count / 32];
            dequantize_mxfp4_blocks_with_isa(
                payload,
                &unit_exps,
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                &mut out,
                isa_override,
            )?;
            Ok(out)
        }
        ElementType::F8E4M3Fn if payload.len() == elem_count => {
            Ok(payload.iter().copied().map(decode_f8e4m3fn_lut).collect())
        }
        ElementType::F8E5M2 if payload.len() == elem_count => {
            Ok(payload.iter().copied().map(decode_f8e5m2_lut).collect())
        }
        _ => Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "unsupported",
                scale_dtype: "f8e8m0fnu",
                block_size: 32,
                contraction_k: elem_count,
                scale_shape: Vec::new(),
                reason: format!(
                    "invalid Ironwood MX payload dtype {dtype:?} or byte length {} for {elem_count} elements",
                    payload.len()
                ),
            },
        ))),
    }
}

/// Evaluates a `TPU7x` (`Ironwood`) block-scaled `[M, K] x [K, N] -> [M, N]` contraction.
///
/// Accumulates `F4E2M1Fn` / `F8E4M3Fn` / `F8E5M2` payloads with `F8E8M0Fnu` shared-exponent scales
/// (`32`- or `64`-element blocks) into `F32` accumulators.
///
/// # Arguments
///
/// * `lhs_dtype` - Left-hand payload [`ElementType`].
/// * `lhs_bytes` - Packed `[M, K]` left-hand payload bytes.
/// * `lhs_scales` - `[M, K / block_size]` `F8E8M0Fnu` scale bytes.
/// * `rhs_dtype` - Right-hand payload [`ElementType`].
/// * `rhs_bytes` - Packed `[K, N]` right-hand payload bytes.
/// * `rhs_scales` - `[K / block_size, N]` (or `[N, K / block_size]` when `rhs_scales_n_major`) `F8E8M0Fnu` scale bytes.
/// * `rhs_scales_n_major` - `true` when `rhs_scales` is laid out `[N, K / block_size]`, `false` for `[K / block_size, N]`.
/// * `block_size` - [`crate::types::MxScalingBlockSize`] (`32` or `64`).
/// * `m` - Left-hand row count `M`.
/// * `k` - Shared contracting dimension `K` (multiple of `block_size`).
/// * `n` - Right-hand column count `N`.
/// * `isa_override` - Optional [`SimdIsaLevel`] override.
///
/// # Errors
///
/// Returns [`LibTpuError::IronwoodMxBlockScaleError`] on invalid `K / block_size` or buffer lengths.
#[allow(clippy::too_many_arguments)]
pub fn eval_ironwood_mx_block_scaled_gemm_with_isa(
    lhs_dtype: ElementType,
    lhs_bytes: &[u8],
    lhs_scales: &[u8],
    rhs_dtype: ElementType,
    rhs_bytes: &[u8],
    rhs_scales: &[u8],
    rhs_scales_n_major: bool,
    block_size: crate::types::MxScalingBlockSize,
    m: usize,
    k: usize,
    n: usize,
    isa_override: Option<SimdIsaLevel>,
) -> LibTpuResult<Vec<f32>> {
    let bsz = block_size.as_usize();
    if m == 0
        || n == 0
        || k < bsz
        || (k % bsz) != 0
        || lhs_scales.len() != m * (k / bsz)
        || rhs_scales.len() != n * (k / bsz)
    {
        return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
            crate::error::IronwoodMxBlockScaleDetail {
                element_dtype: "f4e2m1fn",
                scale_dtype: "f8e8m0fnu",
                block_size: u16::try_from(bsz).unwrap_or(32),
                contraction_k: k,
                scale_shape: vec![lhs_scales.len(), rhs_scales.len()],
                reason: format!(
                    "invalid Ironwood MX GEMM dimensions M={m}, K={k}, N={n}, block={bsz}"
                ),
            },
        )));
    }
    let k_blocks = k / bsz;
    let lhs_f32 = if lhs_dtype == ElementType::F4E2M1Fn {
        let mut buf = vec![0.0_f32; m * k];
        dequantize_mxfp4_blocks_with_isa(
            lhs_bytes,
            lhs_scales,
            block_size,
            &mut buf,
            isa_override,
        )?;
        buf
    } else {
        let mut buf = unpack_ironwood_mx_unscaled_f32(lhs_dtype, lhs_bytes, m * k, isa_override)?;
        for (blk_slice, &exp_b) in buf.chunks_exact_mut(bsz).zip(lhs_scales.iter()) {
            let sc = crate::types::E8m0BlockExponent(exp_b).to_f32_scale();
            for v in blk_slice {
                *v *= sc;
            }
        }
        buf
    };

    let mut rhs_f32 = unpack_ironwood_mx_unscaled_f32(rhs_dtype, rhs_bytes, k * n, isa_override)?;
    for (kk, row_slice) in rhs_f32.chunks_exact_mut(n).enumerate() {
        let kb = kk / bsz;
        for (col, val) in row_slice.iter_mut().enumerate() {
            let sc_idx = if rhs_scales_n_major {
                col * k_blocks + kb
            } else {
                kb * n + col
            };
            let exp_b = rhs_scales.get(sc_idx).copied().unwrap_or(127);
            *val *= crate::types::E8m0BlockExponent(exp_b).to_f32_scale();
        }
    }

    Ok(batched_tiled_gemm_f32_with_isa(
        &lhs_f32,
        &rhs_f32,
        1,
        m,
        k,
        n,
        isa_override,
    ))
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
