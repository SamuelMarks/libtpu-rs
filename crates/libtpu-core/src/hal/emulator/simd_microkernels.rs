//! Multi-versioned SIMD register-blocked GEMM micro-kernels and L1/L2 `FP8`/`BF16` lookup codecs.
//!
//! Provides checked-bounds micro-kernel dispatch across [`SimdIsaLevel`] (`ScalarPortable`,
//! `Aarch64Neon`, `Aarch64NeonBf16`, `X86Avx2Fma`, `X86Avx512Bf16`, `X86Avx512Fp16Fp8`) with
//! zero `clippy::indexing_slicing` suppressions, plus L1-resident `F8E4M3FN`/`F8E5M2` -> `f32`
//! tables and L2-resident `BF16` -> `F8E4M3FN` conversion tables.

use super::tiled_gemm::SimdIsaLevel;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::ElementType;
use std::sync::OnceLock;

/// Builds the 256-entry (`1 KiB`, L1-resident) `F8E4M3FN` -> `f32` lookup table.
#[must_use]
pub fn build_f8e4m3fn_to_f32_lut() -> [f32; 256] {
    std::array::from_fn(|idx| {
        let byte = u8::try_from(idx).unwrap_or(0);
        ElementType::f8e4m3_bits_to_f32(byte)
    })
}

/// Builds the 256-entry (`1 KiB`, L1-resident) `F8E5M2` -> `f32` lookup table.
#[must_use]
pub fn build_f8e5m2_to_f32_lut() -> [f32; 256] {
    std::array::from_fn(|idx| {
        let byte = u8::try_from(idx).unwrap_or(0);
        ElementType::f8e5m2_bits_to_f32(byte)
    })
}

/// Returns a reference to the process-global L1-resident `F8E4M3FN` -> `f32` lookup table.
#[must_use]
#[inline]
pub fn f8e4m3fn_to_f32_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(build_f8e4m3fn_to_f32_lut)
}

/// Returns a reference to the process-global L1-resident `F8E5M2` -> `f32` lookup table.
#[must_use]
#[inline]
pub fn f8e5m2_to_f32_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(build_f8e5m2_to_f32_lut)
}

/// Returns a reference to the process-global `64 KiB` L2-resident `BF16` (`u16`) -> `F8E4M3FN` (`u8`) lookup table.
#[must_use]
pub fn bf16_to_f8e4m3fn_lut() -> &'static [u8] {
    static LUT: OnceLock<Box<[u8]>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0_usize..65_536)
            .map(|bits16| {
                let word = u32::try_from(bits16).unwrap_or(0);
                float8::F8E4M3::from_f32(f32::from_bits(word << 16)).to_bits()
            })
            .collect::<Vec<u8>>()
            .into_boxed_slice()
    })
}

/// Decodes a single `F8E4M3FN` byte into `f32` via the L1-resident 256-entry lookup table.
///
/// # Arguments
///
/// * `bits` - Raw 8-bit `F8E4M3FN` value.
#[must_use]
#[inline]
pub fn decode_f8e4m3fn_lut(bits: u8) -> f32 {
    f8e4m3fn_to_f32_lut()
        .get(usize::from(bits))
        .copied()
        .unwrap_or(0.0_f32)
}

/// Decodes a single `F8E5M2` byte into `f32` via the L1-resident 256-entry lookup table.
///
/// # Arguments
///
/// * `bits` - Raw 8-bit `F8E5M2` value.
#[must_use]
#[inline]
pub fn decode_f8e5m2_lut(bits: u8) -> f32 {
    f8e5m2_to_f32_lut()
        .get(usize::from(bits))
        .copied()
        .unwrap_or(0.0_f32)
}

/// Builds a 64-byte `aarch64` `vqtbl4q_u8` sub-table of low or high `BF16` bytes for `FP8` codes `base .. base + 64`.
///
/// # Arguments
///
/// * `is_e5m2` - `true` for `F8E5M2`, `false` for `F8E4M3FN`.
/// * `base` - Starting unsigned 7-bit magnitude code (`0` or `64`).
/// * `high_byte` - `true` to extract bits `24..31` of IEEE-754 `f32`, `false` for bits `16..23`.
#[cfg(target_arch = "aarch64")]
const fn build_fp8_neon_tbl64(is_e5m2: bool, base: usize, high_byte: bool) -> [u8; 64] {
    let mut out = [0_u8; 64];
    let mut idx = 0_usize;
    let mut rest: &mut [u8] = &mut out;
    while let [dst_b, tail @ ..] = rest {
        let [code, ..] = (base + idx).to_le_bytes();
        let val = if is_e5m2 {
            ElementType::f8e5m2_bits_to_f32(code)
        } else {
            ElementType::f8e4m3_bits_to_f32(code)
        };
        let [_, _, b2, b3] = val.to_bits().to_le_bytes();
        *dst_b = if high_byte { b3 } else { b2 };
        rest = tail;
        idx += 1;
    }
    out
}

/// Loads a 64-byte static table into an `aarch64` `uint8x16x4_t` register quadruple.
///
/// # Arguments
///
/// * `table` - Reference to the 64-byte table.
///
/// # Safety
///
/// Caller must ensure `neon` is enabled.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn load_neon_tbl64(table: &[u8; 64]) -> std::arch::aarch64::uint8x16x4_t {
    use std::arch::aarch64::{uint8x16x4_t, vld1q_u8};
    let ptr = table.as_ptr();
    // SAFETY: `table` is a 64-byte array (`4 * 16` bytes) valid for four `vld1q_u8` loads.
    unsafe {
        uint8x16x4_t(
            vld1q_u8(ptr),
            vld1q_u8(ptr.add(16)),
            vld1q_u8(ptr.add(32)),
            vld1q_u8(ptr.add(48)),
        )
    }
}

/// `aarch64` `NEON` `vqtbl4q_u8` register-LUT decoder unpacking 16 `FP8` bytes per cycle into `f32`.
///
/// # Arguments
///
/// * `src_ptr` - Source `FP8` byte pointer (`>= count` readable bytes).
/// * `dst_ptr` - Destination `f32` pointer (`>= count` writable `f32` elements).
/// * `count` - Number of elements to decode (processes `count / 16 * 16` via `NEON` and returns processed count).
/// * `is_e5m2` - `true` for `F8E5M2`, `false` for `F8E4M3FN`.
///
/// # Safety
///
/// Caller must ensure `neon` is available, `src_ptr` is valid for `count` byte reads, and
/// `dst_ptr` is valid for `count` `f32` writes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_fp8_neon_chunks16(
    src_ptr: *const u8,
    dst_ptr: *mut f32,
    count: usize,
    is_e5m2: bool,
) -> usize {
    use std::arch::aarch64::{
        vandq_u8, vbicq_u8, vcgeq_u8, vdupq_n_u8, veorq_u8, vget_low_u16, vld1q_u8, vorrq_u8,
        vqtbl4q_u8, vreinterpretq_f32_u32, vreinterpretq_u16_u8, vshll_high_n_u16, vshll_n_u16,
        vst1q_f32, vzip1q_u8, vzip2q_u8,
    };

    const E4M3_LO_0: [u8; 64] = build_fp8_neon_tbl64(false, 0, false);
    const E4M3_LO_1: [u8; 64] = build_fp8_neon_tbl64(false, 64, false);
    const E4M3_HI_0: [u8; 64] = build_fp8_neon_tbl64(false, 0, true);
    const E4M3_HI_1: [u8; 64] = build_fp8_neon_tbl64(false, 64, true);

    const E5M2_LO_0: [u8; 64] = build_fp8_neon_tbl64(true, 0, false);
    const E5M2_LO_1: [u8; 64] = build_fp8_neon_tbl64(true, 64, false);
    const E5M2_HI_0: [u8; 64] = build_fp8_neon_tbl64(true, 0, true);
    const E5M2_HI_1: [u8; 64] = build_fp8_neon_tbl64(true, 64, true);

    const E4M3_NAN_SIGN_CLEAR: u8 =
        if (ElementType::f8e4m3_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
            0xFF
        } else {
            0x00
        };
    const E5M2_NAN_SIGN_CLEAR: u8 =
        if (ElementType::f8e5m2_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
            0xFF
        } else {
            0x00
        };

    let (lo0, lo1, hi0, hi1, nan_min, nan_sign_clear) = if is_e5m2 {
        (
            &E5M2_LO_0,
            &E5M2_LO_1,
            &E5M2_HI_0,
            &E5M2_HI_1,
            0x7D_u8,
            E5M2_NAN_SIGN_CLEAR,
        )
    } else {
        (
            &E4M3_LO_0,
            &E4M3_LO_1,
            &E4M3_HI_0,
            &E4M3_HI_1,
            0x7F_u8,
            E4M3_NAN_SIGN_CLEAR,
        )
    };

    // SAFETY: `neon` is enabled in this `#[target_feature(enable = "neon")]` function.
    let (tbl_lo0, tbl_lo1, tbl_hi0, tbl_hi1) = unsafe {
        (
            load_neon_tbl64(lo0),
            load_neon_tbl64(lo1),
            load_neon_tbl64(hi0),
            load_neon_tbl64(hi1),
        )
    };

    let abs_mask = vdupq_n_u8(0x7F);
    let sign_bit_mask = vdupq_n_u8(0x80);
    let xor_64 = vdupq_n_u8(0x40);
    let v_nan_min = vdupq_n_u8(nan_min);
    let v_nan_sign_clear = vdupq_n_u8(nan_sign_clear);

    let vec_end = (count / 16) * 16;
    let mut offset = 0_usize;
    while offset < vec_end {
        // SAFETY: `offset + 16 <= count`; `src_ptr` and `dst_ptr` bounds were verified by caller.
        unsafe {
            let raw = vld1q_u8(src_ptr.add(offset));
            let abs7 = vandq_u8(raw, abs_mask);
            let abs7_hi = veorq_u8(abs7, xor_64);
            let is_nan = vandq_u8(vcgeq_u8(abs7, v_nan_min), v_nan_sign_clear);
            let sign = vbicq_u8(vandq_u8(raw, sign_bit_mask), is_nan);
            let bf_lo = vorrq_u8(vqtbl4q_u8(tbl_lo0, abs7), vqtbl4q_u8(tbl_lo1, abs7_hi));
            let bf_hi = vorrq_u8(
                vorrq_u8(vqtbl4q_u8(tbl_hi0, abs7), vqtbl4q_u8(tbl_hi1, abs7_hi)),
                sign,
            );
            let bf16_0 = vreinterpretq_u16_u8(vzip1q_u8(bf_lo, bf_hi));
            let bf16_1 = vreinterpretq_u16_u8(vzip2q_u8(bf_lo, bf_hi));
            let out = dst_ptr.add(offset);
            vst1q_f32(
                out,
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(bf16_0))),
            );
            vst1q_f32(
                out.add(4),
                vreinterpretq_f32_u32(vshll_high_n_u16::<16>(bf16_0)),
            );
            vst1q_f32(
                out.add(8),
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(bf16_1))),
            );
            vst1q_f32(
                out.add(12),
                vreinterpretq_f32_u32(vshll_high_n_u16::<16>(bf16_1)),
            );
        }
        offset += 16;
    }
    vec_end
}

/// `x86_64` `AVX2` register-LUT and exponent-shift decoder unpacking 8 `FP8` bytes per vector step into `f32`.
///
/// # Arguments
///
/// * `src_ptr` - Source `FP8` byte pointer (`>= count` readable bytes).
/// * `dst_ptr` - Destination `f32` pointer (`>= count` writable `f32` elements).
/// * `count` - Number of elements to decode (processes `count / 8 * 8` via `AVX2` and returns processed count).
/// * `is_e5m2` - `true` for `F8E5M2`, `false` for `F8E4M3FN`.
///
/// # Safety
///
/// Caller must verify `avx2` CPU support at runtime, `src_ptr` must be valid for `count` byte reads,
/// and `dst_ptr` must be valid for `count` `f32` writes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_fp8_avx2_chunks8(
    src_ptr: *const u8,
    dst_ptr: *mut f32,
    count: usize,
    is_e5m2: bool,
) -> usize {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_cvtepu8_epi32, _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_slli_epi32, _mm256_storeu_ps,
    };

    let abs_mask = _mm256_set1_epi32(0x7F);
    let sign_bit_mask = _mm256_set1_epi32(0x80);
    let vec_end = (count / 8) * 8;
    let mut offset = 0_usize;

    if is_e5m2 {
        let sub_lut = _mm256_setr_epi32(
            ElementType::f8e5m2_bits_to_f32(0).to_bits().cast_signed(),
            ElementType::f8e5m2_bits_to_f32(1).to_bits().cast_signed(),
            ElementType::f8e5m2_bits_to_f32(2).to_bits().cast_signed(),
            ElementType::f8e5m2_bits_to_f32(3).to_bits().cast_signed(),
            0,
            0,
            0,
            0,
        );
        let bias_add = _mm256_set1_epi32(112 << 2);
        let sub_lim = _mm256_set1_epi32(4);
        let inf_code = _mm256_set1_epi32(0x7C);
        let inf_bits = _mm256_set1_epi32(0x7F80_0000_u32.cast_signed());
        let nan_bits = _mm256_set1_epi32(
            ElementType::f8e5m2_bits_to_f32(0x7F)
                .to_bits()
                .cast_signed(),
        );
        const E5M2_CLEAR_MASK: i32 =
            if (ElementType::f8e5m2_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
                -1_i32
            } else {
                0_i32
            };
        let nan_clear = _mm256_set1_epi32(E5M2_CLEAR_MASK);

        while offset < vec_end {
            // SAFETY: `offset + 8 <= count`; `avx2` was verified at runtime by caller.
            unsafe {
                let raw8 = _mm_loadl_epi64(src_ptr.add(offset).cast());
                let v32 = _mm256_cvtepu8_epi32(raw8);
                let abs7 = _mm256_and_si256(v32, abs_mask);
                let is_nan = _mm256_cmpgt_epi32(abs7, inf_code);
                let sign = _mm256_andnot_si256(
                    _mm256_and_si256(is_nan, nan_clear),
                    _mm256_slli_epi32(_mm256_and_si256(v32, sign_bit_mask), 24),
                );
                let norm = _mm256_slli_epi32(_mm256_add_epi32(abs7, bias_add), 21);
                let sub = _mm256_permutevar8x32_epi32(sub_lut, abs7);
                let is_sub = _mm256_cmpgt_epi32(sub_lim, abs7);
                let is_inf = _mm256_cmpeq_epi32(abs7, inf_code);
                let mag = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_blendv_epi8(norm, sub, is_sub), inf_bits, is_inf),
                    nan_bits,
                    is_nan,
                );
                let out_ps = _mm256_castsi256_ps(_mm256_or_si256(mag, sign));
                _mm256_storeu_ps(dst_ptr.add(offset), out_ps);
            }
            offset += 8;
        }
    } else {
        let sub_lut = _mm256_setr_epi32(
            ElementType::f8e4m3_bits_to_f32(0).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(1).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(2).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(3).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(4).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(5).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(6).to_bits().cast_signed(),
            ElementType::f8e4m3_bits_to_f32(7).to_bits().cast_signed(),
        );
        let bias_add = _mm256_set1_epi32(120 << 3);
        let sub_lim = _mm256_set1_epi32(8);
        let nan_code = _mm256_set1_epi32(0x7F);
        let nan_bits = _mm256_set1_epi32(
            ElementType::f8e4m3_bits_to_f32(0x7F)
                .to_bits()
                .cast_signed(),
        );
        const E4M3_CLEAR_MASK: i32 =
            if (ElementType::f8e4m3_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
                -1_i32
            } else {
                0_i32
            };
        let nan_clear = _mm256_set1_epi32(E4M3_CLEAR_MASK);

        while offset < vec_end {
            // SAFETY: `offset + 8 <= count`; `avx2` was verified at runtime by caller.
            unsafe {
                let raw8 = _mm_loadl_epi64(src_ptr.add(offset).cast());
                let v32 = _mm256_cvtepu8_epi32(raw8);
                let abs7 = _mm256_and_si256(v32, abs_mask);
                let is_nan = _mm256_cmpeq_epi32(abs7, nan_code);
                let sign = _mm256_andnot_si256(
                    _mm256_and_si256(is_nan, nan_clear),
                    _mm256_slli_epi32(_mm256_and_si256(v32, sign_bit_mask), 24),
                );
                let norm = _mm256_slli_epi32(_mm256_add_epi32(abs7, bias_add), 20);
                let sub = _mm256_permutevar8x32_epi32(sub_lut, abs7);
                let is_sub = _mm256_cmpgt_epi32(sub_lim, abs7);
                let mag =
                    _mm256_blendv_epi8(_mm256_blendv_epi8(norm, sub, is_sub), nan_bits, is_nan);
                let out_ps = _mm256_castsi256_ps(_mm256_or_si256(mag, sign));
                _mm256_storeu_ps(dst_ptr.add(offset), out_ps);
            }
            offset += 8;
        }
    }
    vec_end
}

/// Unpacks a contiguous `F8E4M3FN` byte slice into `dst` `f32` lanes using SIMD register LUTs
/// (`NEON` `vqtbl4q_u8` / `AVX2` `vpermd`) with L1-LUT scalar tail handling.
///
/// # Arguments
///
/// * `src` - Source `F8E4M3FN` byte slice.
/// * `dst` - Destination `f32` slice of matching length.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `dst.len() < src.len()`.
pub fn unpack_f8e4m3fn_slice_to_f32(src: &[u8], dst: &mut [f32]) -> LibTpuResult<()> {
    if dst.len() < src.len() {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "unpack_f8e4m3fn_slice_to_f32",
            expected_bytes: src.len().saturating_mul(4),
            actual_bytes: dst.len().saturating_mul(4),
        });
    }
    let done = {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `dst.len() >= src.len()` verified above, and `neon` is mandatory on `aarch64`.
            unsafe { unpack_fp8_neon_chunks16(src.as_ptr(), dst.as_mut_ptr(), src.len(), false) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `dst.len() >= src.len()` verified above, and `avx2` was detected at runtime.
                unsafe { unpack_fp8_avx2_chunks8(src.as_ptr(), dst.as_mut_ptr(), src.len(), false) }
            } else {
                0_usize
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            0_usize
        }
    };
    let lut = f8e4m3fn_to_f32_lut();
    for (&b, slot) in src
        .get(done..)
        .unwrap_or(&[])
        .iter()
        .zip(dst.get_mut(done..).unwrap_or(&mut []).iter_mut())
    {
        *slot = lut.get(usize::from(b)).copied().unwrap_or(0.0_f32);
    }
    Ok(())
}

/// Unpacks a contiguous `F8E5M2` byte slice into `dst` `f32` lanes using SIMD register LUTs
/// (`NEON` `vqtbl4q_u8` / `AVX2` `vpermd`) with L1-LUT scalar tail handling.
///
/// # Arguments
///
/// * `src` - Source `F8E5M2` byte slice.
/// * `dst` - Destination `f32` slice of matching length.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `dst.len() < src.len()`.
pub fn unpack_f8e5m2_slice_to_f32(src: &[u8], dst: &mut [f32]) -> LibTpuResult<()> {
    if dst.len() < src.len() {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "unpack_f8e5m2_slice_to_f32",
            expected_bytes: src.len().saturating_mul(4),
            actual_bytes: dst.len().saturating_mul(4),
        });
    }
    let done = {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `dst.len() >= src.len()` verified above, and `neon` is mandatory on `aarch64`.
            unsafe { unpack_fp8_neon_chunks16(src.as_ptr(), dst.as_mut_ptr(), src.len(), true) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `dst.len() >= src.len()` verified above, and `avx2` was detected at runtime.
                unsafe { unpack_fp8_avx2_chunks8(src.as_ptr(), dst.as_mut_ptr(), src.len(), true) }
            } else {
                0_usize
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            0_usize
        }
    };
    let lut = f8e5m2_to_f32_lut();
    for (&b, slot) in src
        .get(done..)
        .unwrap_or(&[])
        .iter()
        .zip(dst.get_mut(done..).unwrap_or(&mut []).iter_mut())
    {
        *slot = lut.get(usize::from(b)).copied().unwrap_or(0.0_f32);
    }
    Ok(())
}

/// Unpacks raw little-endian `BF16` bytes (`2` bytes per element) directly into `dst` `f32` lanes.
///
/// # Arguments
///
/// * `bf16_bytes` - Source little-endian `BF16` byte slice (`len == 2 * elems`).
/// * `dst` - Destination `f32` slice (`len >= elems`).
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `bf16_bytes.len() % 2 != 0` or `dst.len() < bf16_bytes.len() / 2`.
pub fn unpack_bf16_bytes_to_f32(bf16_bytes: &[u8], dst: &mut [f32]) -> LibTpuResult<()> {
    if (bf16_bytes.len() % 2) != 0 || dst.len() < bf16_bytes.len() / 2 {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "unpack_bf16_bytes_to_f32",
            expected_bytes: (bf16_bytes.len() / 2).saturating_mul(4),
            actual_bytes: dst.len().saturating_mul(4),
        });
    }
    for (pair, slot) in bf16_bytes.chunks_exact(2).zip(dst.iter_mut()) {
        let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
        *slot = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
    }
    Ok(())
}

/// Quantizes `F32` raw little-endian bytes (`4` bytes per element) into `BF16` raw little-endian bytes (`2` bytes per element) using IEEE round-to-nearest-even.
///
/// # Arguments
///
/// * `f32_bytes` - Raw little-endian `F32` byte buffer (`4` bytes per element).
#[must_use]
pub fn convert_f32_bytes_to_bf16_fast(f32_bytes: &[u8]) -> Vec<u8> {
    let elem_count = f32_bytes.len() / 4;
    let mut out = vec![0_u8; elem_count * 2];
    if elem_count >= 262_144 {
        let out_addr = out.as_mut_ptr() as usize;
        let out_total = out.len();
        super::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
            elem_count,
            65_536,
            |start_el, sub_cnt| {
                let byte_in_start = start_el * 4;
                let byte_in_end = (start_el + sub_cnt) * 4;
                let byte_out_start = start_el * 2;
                let sub_in = f32_bytes.get(byte_in_start..byte_in_end).unwrap_or(&[]);
                // SAFETY: Each parallel shard receives a strictly disjoint `[start_el*2 .. (start_el+sub_cnt)*2)`
                // slice of `out` (`byte_out_start + sub_cnt*2 <= out_total`).
                let sub_out = unsafe {
                    let ptr = (out_addr as *mut u8).add(byte_out_start);
                    let len = (sub_cnt * 2).min(out_total.saturating_sub(byte_out_start));
                    std::slice::from_raw_parts_mut(ptr, len)
                };
                for (quad, dst_pair) in sub_in.chunks_exact(4).zip(sub_out.chunks_exact_mut(2)) {
                    let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                    let bits = u32::from_le_bytes([b0, b1, b2, b3]);
                    let bf16_bits = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
                        u16::try_from((bits >> 16) | 0x0040).unwrap_or(0x7FC0)
                    } else {
                        let rne_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
                        u16::try_from(bits.wrapping_add(rne_bias) >> 16).unwrap_or(0)
                    };
                    dst_pair.copy_from_slice(&bf16_bits.to_le_bytes());
                }
            },
        );
        return out;
    }
    for (quad, dst_pair) in f32_bytes.chunks_exact(4).zip(out.chunks_exact_mut(2)) {
        let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        let bits = u32::from_le_bytes([b0, b1, b2, b3]);
        let bf16_bits = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            u16::try_from((bits >> 16) | 0x0040).unwrap_or(0x7FC0)
        } else {
            let rne_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
            u16::try_from(bits.wrapping_add(rne_bias) >> 16).unwrap_or(0)
        };
        dst_pair.copy_from_slice(&bf16_bits.to_le_bytes());
    }
    out
}

/// Converts raw little-endian `BF16` tensor bytes directly into `F8E4M3FN` bytes via the 64 KiB L2 LUT
/// without allocating intermediate `f32` or `f64` buffers.
///
/// # Arguments
///
/// * `bf16_bytes` - Raw little-endian `BF16` byte buffer (`2` bytes per element).
#[must_use]
pub fn convert_bf16_bytes_to_f8e4m3fn_fast(bf16_bytes: &[u8]) -> Vec<u8> {
    let lut = bf16_to_f8e4m3fn_lut();
    let elem_count = bf16_bytes.len() / 2;
    let mut out = Vec::with_capacity(elem_count);
    for pair in bf16_bytes.chunks_exact(2) {
        let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
        let bits16 = u16::from_le_bytes([b0, b1]);
        let fp8 = lut.get(usize::from(bits16)).copied().unwrap_or(0);
        out.push(fp8);
    }
    out
}

/// Converts raw little-endian `F32` tensor bytes directly into `F8E4M3FN` bytes without `Vec<f64>`.
///
/// # Arguments
///
/// * `f32_bytes` - Raw little-endian `F32` byte buffer (`4` bytes per element).
#[must_use]
pub fn convert_f32_bytes_to_f8e4m3fn_fast(f32_bytes: &[u8]) -> Vec<u8> {
    let elem_count = f32_bytes.len() / 4;
    let mut out = Vec::with_capacity(elem_count);
    for quad in f32_bytes.chunks_exact(4) {
        let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
        let val = f32::from_le_bytes([b0, b1, b2, b3]);
        out.push(float8::F8E4M3::from_f32(val).to_bits());
    }
    out
}

/// Validates packed micro-panel and accumulator slice lengths for `isa` and contraction depth `kc`.
///
/// # Arguments
///
/// * `isa` - Target [`SimdIsaLevel`] determining `(MR, NR)` tile dimensions.
/// * `lhs_panel` - Packed `MR x kc` left-hand `f32` micro-panel.
/// * `rhs_panel` - Packed `kc x NR` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction depth.
/// * `c_buf` - Output accumulator buffer requiring at least `MR * NR` `f32` elements.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if any slice is shorter than required by `(MR, NR, kc)`.
pub const fn validate_microkernel_panel_bounds(
    isa: SimdIsaLevel,
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    c_buf: &[f32],
) -> LibTpuResult<(usize, usize)> {
    let (mr, nr) = isa.microkernel_tile_mr_nr();
    let req_lhs = kc.saturating_mul(mr);
    if lhs_panel.len() < req_lhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "lhs_micro_panel",
            expected_bytes: req_lhs.saturating_mul(4),
            actual_bytes: lhs_panel.len().saturating_mul(4),
        });
    }
    let req_rhs = kc.saturating_mul(nr);
    if rhs_panel.len() < req_rhs {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "rhs_micro_panel",
            expected_bytes: req_rhs.saturating_mul(4),
            actual_bytes: rhs_panel.len().saturating_mul(4),
        });
    }
    let req_c = mr.saturating_mul(nr);
    if c_buf.len() < req_c {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "c_micro_tile",
            expected_bytes: req_c.saturating_mul(4),
            actual_bytes: c_buf.len().saturating_mul(4),
        });
    }
    Ok((mr, nr))
}

/// Portable safe `4x8` register-unrolled FMA micro-kernel (`SimdIsaLevel::ScalarPortable`).
///
/// # Arguments
///
/// * `pa` - Packed `4 x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x 8` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `4 x 8` (`32`-element) output accumulator tile.
#[inline]
pub fn microkernel_scalar_portable_4x8(pa: &[f32], pb: &[f32], kc: usize, c_tile: &mut [f32; 32]) {
    let [r0, r1, r2, r3]: &mut [[f32; 8]; 4] = bytemuck::cast_mut(c_tile);
    for (a_step, b_step) in pa.chunks_exact(4).zip(pb.chunks_exact(8)).take(kc) {
        let &[a0, a1, a2, a3] = a_step.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
        for ((((&bj, c0), c1), c2), c3) in b_step
            .iter()
            .zip(r0.iter_mut())
            .zip(r1.iter_mut())
            .zip(r2.iter_mut())
            .zip(r3.iter_mut())
        {
            *c0 = a0.mul_add(bj, *c0);
            *c1 = a1.mul_add(bj, *c1);
            *c2 = a2.mul_add(bj, *c2);
            *c3 = a3.mul_add(bj, *c3);
        }
    }
}

/// Portable safe `MR x NR` slice micro-kernel fallback for cross-architecture [`SimdIsaLevel`] testing.
///
/// # Arguments
///
/// * `pa` - Packed `mr x kc` left-hand micro-panel slice.
/// * `pb` - Packed `kc x nr` right-hand micro-panel slice.
/// * `kc` - Inner contraction panel depth.
/// * `mr` - Micro-tile row height.
/// * `nr` - Micro-tile column width.
/// * `c_tile` - Mutable `mr * nr` output accumulator slice.
#[inline]
pub fn microkernel_generic_portable(
    pa: &[f32],
    pb: &[f32],
    kc: usize,
    mr: usize,
    nr: usize,
    c_tile: &mut [f32],
) {
    for (a_step, b_step) in pa.chunks_exact(mr).zip(pb.chunks_exact(nr)).take(kc) {
        for (&av, c_row) in a_step.iter().zip(c_tile.chunks_exact_mut(nr)) {
            for (c_slot, &bv) in c_row.iter_mut().zip(b_step.iter()) {
                *c_slot = av.mul_add(bv, *c_slot);
            }
        }
    }
}

/// `aarch64` `NEON` `8x12` (`24` `float32x4_t` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 12` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `8 x 12` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `pa` points to at least
/// `kc * 8` readable `f32` elements, and `pb` points to at least `kc * 12` readable `f32` elements.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn microkernel_aarch64_neon_8x12(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    c_tile: &mut [f32; 96],
) {
    use std::arch::aarch64::{vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` is a stack-owned `[f32; 96]` array (`8 * 3 * 4` floats) and NEON is enabled.
    let [
        mut r0,
        mut r1,
        mut r2,
        mut r3,
        mut r4,
        mut r5,
        mut r6,
        mut r7,
    ] = std::array::from_fn(|row| unsafe {
        let base = c_ptr.add(row * 12);
        [
            vld1q_f32(base),
            vld1q_f32(base.add(4)),
            vld1q_f32(base.add(8)),
        ]
    });

    for ki in 0..kc {
        // SAFETY: Caller verified `pa` has `>= kc * 8` floats and `pb` has `>= kc * 12` floats.
        unsafe {
            let a_ptr = pa.add(ki * 8);
            let b_ptr = pb.add(ki * 12);
            let a_lo = vld1q_f32(a_ptr);
            let a_hi = vld1q_f32(a_ptr.add(4));
            let b0 = vld1q_f32(b_ptr);
            let b1 = vld1q_f32(b_ptr.add(4));
            let b2 = vld1q_f32(b_ptr.add(8));

            let [r00, r01, r02] = r0;
            r0 = [
                vfmaq_laneq_f32::<0>(r00, b0, a_lo),
                vfmaq_laneq_f32::<0>(r01, b1, a_lo),
                vfmaq_laneq_f32::<0>(r02, b2, a_lo),
            ];
            let [r10, r11, r12] = r1;
            r1 = [
                vfmaq_laneq_f32::<1>(r10, b0, a_lo),
                vfmaq_laneq_f32::<1>(r11, b1, a_lo),
                vfmaq_laneq_f32::<1>(r12, b2, a_lo),
            ];
            let [r20, r21, r22] = r2;
            r2 = [
                vfmaq_laneq_f32::<2>(r20, b0, a_lo),
                vfmaq_laneq_f32::<2>(r21, b1, a_lo),
                vfmaq_laneq_f32::<2>(r22, b2, a_lo),
            ];
            let [r30, r31, r32] = r3;
            r3 = [
                vfmaq_laneq_f32::<3>(r30, b0, a_lo),
                vfmaq_laneq_f32::<3>(r31, b1, a_lo),
                vfmaq_laneq_f32::<3>(r32, b2, a_lo),
            ];
            let [r40, r41, r42] = r4;
            r4 = [
                vfmaq_laneq_f32::<0>(r40, b0, a_hi),
                vfmaq_laneq_f32::<0>(r41, b1, a_hi),
                vfmaq_laneq_f32::<0>(r42, b2, a_hi),
            ];
            let [r50, r51, r52] = r5;
            r5 = [
                vfmaq_laneq_f32::<1>(r50, b0, a_hi),
                vfmaq_laneq_f32::<1>(r51, b1, a_hi),
                vfmaq_laneq_f32::<1>(r52, b2, a_hi),
            ];
            let [r60, r61, r62] = r6;
            r6 = [
                vfmaq_laneq_f32::<2>(r60, b0, a_hi),
                vfmaq_laneq_f32::<2>(r61, b1, a_hi),
                vfmaq_laneq_f32::<2>(r62, b2, a_hi),
            ];
            let [r70, r71, r72] = r7;
            r7 = [
                vfmaq_laneq_f32::<3>(r70, b0, a_hi),
                vfmaq_laneq_f32::<3>(r71, b1, a_hi),
                vfmaq_laneq_f32::<3>(r72, b2, a_hi),
            ];
        }
    }

    for (row, [v0, v1, v2]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
        // SAFETY: `row < 8`, so `row * 12 + 8 + 4 <= 96 == c_tile.len()`.
        unsafe {
            let base = c_ptr.add(row * 12);
            vst1q_f32(base, v0);
            vst1q_f32(base.add(4), v1);
            vst1q_f32(base.add(8), v2);
        }
    }
}

/// `x86_64` `AVX2` + `FMA` `6x16` (`12` `__m256` `ymm` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `6 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 16` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `6 x 16` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` CPU features at runtime, `pa` must point to `>= kc * 6`
/// readable `f32` elements, and `pb` must point to `>= kc * 16` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_x86_avx2_fma_6x16(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    c_tile: &mut [f32; 96],
) {
    use std::arch::x86_64::{
        _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `96 = 12 * 8` floats; AVX2 + FMA feature preconditions were verified by caller.
    unsafe {
        let mut c00 = _mm256_loadu_ps(c_ptr);
        let mut c01 = _mm256_loadu_ps(c_ptr.add(8));
        let mut c10 = _mm256_loadu_ps(c_ptr.add(16));
        let mut c11 = _mm256_loadu_ps(c_ptr.add(24));
        let mut c20 = _mm256_loadu_ps(c_ptr.add(32));
        let mut c21 = _mm256_loadu_ps(c_ptr.add(40));
        let mut c30 = _mm256_loadu_ps(c_ptr.add(48));
        let mut c31 = _mm256_loadu_ps(c_ptr.add(56));
        let mut c40 = _mm256_loadu_ps(c_ptr.add(64));
        let mut c41 = _mm256_loadu_ps(c_ptr.add(72));
        let mut c50 = _mm256_loadu_ps(c_ptr.add(80));
        let mut c51 = _mm256_loadu_ps(c_ptr.add(88));

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 6);
            let b_ptr = pb.add(ki * 16);
            let b0 = _mm256_loadu_ps(b_ptr);
            let b1 = _mm256_loadu_ps(b_ptr.add(8));

            let a0 = _mm256_broadcast_ss(&*a_ptr);
            c00 = _mm256_fmadd_ps(a0, b0, c00);
            c01 = _mm256_fmadd_ps(a0, b1, c01);

            let a1 = _mm256_broadcast_ss(&*a_ptr.add(1));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);

            let a2 = _mm256_broadcast_ss(&*a_ptr.add(2));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);

            let a3 = _mm256_broadcast_ss(&*a_ptr.add(3));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);

            let a4 = _mm256_broadcast_ss(&*a_ptr.add(4));
            c40 = _mm256_fmadd_ps(a4, b0, c40);
            c41 = _mm256_fmadd_ps(a4, b1, c41);

            let a5 = _mm256_broadcast_ss(&*a_ptr.add(5));
            c50 = _mm256_fmadd_ps(a5, b0, c50);
            c51 = _mm256_fmadd_ps(a5, b1, c51);
        }

        _mm256_storeu_ps(c_ptr, c00);
        _mm256_storeu_ps(c_ptr.add(8), c01);
        _mm256_storeu_ps(c_ptr.add(16), c10);
        _mm256_storeu_ps(c_ptr.add(24), c11);
        _mm256_storeu_ps(c_ptr.add(32), c20);
        _mm256_storeu_ps(c_ptr.add(40), c21);
        _mm256_storeu_ps(c_ptr.add(48), c30);
        _mm256_storeu_ps(c_ptr.add(56), c31);
        _mm256_storeu_ps(c_ptr.add(64), c40);
        _mm256_storeu_ps(c_ptr.add(72), c41);
        _mm256_storeu_ps(c_ptr.add(80), c50);
        _mm256_storeu_ps(c_ptr.add(88), c51);
    }
}

/// `x86_64` `AVX-512F` `6x32` (`12` `__m512` `zmm` accumulators, `384` FLOPs/step) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `6 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 32` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `c_tile` - Mutable `6 x 32` (`192`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx512f` CPU feature support at runtime, `pa` must point to `>= kc * 6`
/// readable `f32` elements, and `pb` must point to `>= kc * 32` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn microkernel_x86_avx512_6x32(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    c_tile: &mut [f32; 192],
) {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_storeu_ps};

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `192 = 12 * 16` floats; `avx512f` feature precondition was verified by caller.
    unsafe {
        let mut c00 = _mm512_loadu_ps(c_ptr);
        let mut c01 = _mm512_loadu_ps(c_ptr.add(16));
        let mut c10 = _mm512_loadu_ps(c_ptr.add(32));
        let mut c11 = _mm512_loadu_ps(c_ptr.add(48));
        let mut c20 = _mm512_loadu_ps(c_ptr.add(64));
        let mut c21 = _mm512_loadu_ps(c_ptr.add(80));
        let mut c30 = _mm512_loadu_ps(c_ptr.add(96));
        let mut c31 = _mm512_loadu_ps(c_ptr.add(112));
        let mut c40 = _mm512_loadu_ps(c_ptr.add(128));
        let mut c41 = _mm512_loadu_ps(c_ptr.add(144));
        let mut c50 = _mm512_loadu_ps(c_ptr.add(160));
        let mut c51 = _mm512_loadu_ps(c_ptr.add(176));

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 6);
            let b_ptr = pb.add(ki * 32);
            let b0 = _mm512_loadu_ps(b_ptr);
            let b1 = _mm512_loadu_ps(b_ptr.add(16));

            let a0 = _mm512_set1_ps(*a_ptr);
            c00 = _mm512_fmadd_ps(a0, b0, c00);
            c01 = _mm512_fmadd_ps(a0, b1, c01);

            let a1 = _mm512_set1_ps(*a_ptr.add(1));
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);

            let a2 = _mm512_set1_ps(*a_ptr.add(2));
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);

            let a3 = _mm512_set1_ps(*a_ptr.add(3));
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);

            let a4 = _mm512_set1_ps(*a_ptr.add(4));
            c40 = _mm512_fmadd_ps(a4, b0, c40);
            c41 = _mm512_fmadd_ps(a4, b1, c41);

            let a5 = _mm512_set1_ps(*a_ptr.add(5));
            c50 = _mm512_fmadd_ps(a5, b0, c50);
            c51 = _mm512_fmadd_ps(a5, b1, c51);
        }

        _mm512_storeu_ps(c_ptr, c00);
        _mm512_storeu_ps(c_ptr.add(16), c01);
        _mm512_storeu_ps(c_ptr.add(32), c10);
        _mm512_storeu_ps(c_ptr.add(48), c11);
        _mm512_storeu_ps(c_ptr.add(64), c20);
        _mm512_storeu_ps(c_ptr.add(80), c21);
        _mm512_storeu_ps(c_ptr.add(96), c30);
        _mm512_storeu_ps(c_ptr.add(112), c31);
        _mm512_storeu_ps(c_ptr.add(128), c40);
        _mm512_storeu_ps(c_ptr.add(144), c41);
        _mm512_storeu_ps(c_ptr.add(160), c50);
        _mm512_storeu_ps(c_ptr.add(176), c51);
    }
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
/// * `c_buf` - Mutable `192`-element stack accumulator buffer.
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
    c_buf: &mut [f32; 192],
) -> LibTpuResult<()> {
    let _ = validate_microkernel_panel_bounds(isa, lhs_panel, rhs_panel, kc, c_buf)?;
    match isa {
        SimdIsaLevel::ScalarPortable => {
            let mut fallback32 = [0.0_f32; 32];
            let c32 = c_buf.first_chunk_mut::<32>().unwrap_or(&mut fallback32);
            microkernel_scalar_portable_4x8(lhs_panel, rhs_panel, kc, c32);
        }
        SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16 => {
            let mut fallback96 = [0.0_f32; 96];
            let c96 = c_buf.first_chunk_mut::<96>().unwrap_or(&mut fallback96);
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: `validate_microkernel_panel_bounds` verified `lhs_panel.len() >= kc * 8`
                // and `rhs_panel.len() >= kc * 12`, and `neon` is mandatory on 64-bit `aarch64`.
                unsafe {
                    microkernel_aarch64_neon_8x12(lhs_panel.as_ptr(), rhs_panel.as_ptr(), kc, c96);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                microkernel_generic_portable(lhs_panel, rhs_panel, kc, 8, 12, c96);
            }
        }
        SimdIsaLevel::X86Avx2Fma => {
            let mut fallback96 = [0.0_f32; 96];
            let c96 = c_buf.first_chunk_mut::<96>().unwrap_or(&mut fallback96);
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    // SAFETY: `avx2` + `fma` detected and `validate_microkernel_panel_bounds`
                    // verified `lhs_panel.len() >= kc * 6` and `rhs_panel.len() >= kc * 16`.
                    unsafe {
                        microkernel_x86_avx2_fma_6x16(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            c96,
                        );
                    }
                    return Ok(());
                }
            }
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, 6, 16, c96);
        }
        SimdIsaLevel::X86Avx512Bf16 | SimdIsaLevel::X86Avx512Fp16Fp8 => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    // SAFETY: `avx512f` detected and `validate_microkernel_panel_bounds`
                    // verified `lhs_panel.len() >= kc * 6` and `rhs_panel.len() >= kc * 32`.
                    unsafe {
                        microkernel_x86_avx512_6x32(
                            lhs_panel.as_ptr(),
                            rhs_panel.as_ptr(),
                            kc,
                            c_buf,
                        );
                    }
                    return Ok(());
                }
            }
            microkernel_generic_portable(lhs_panel, rhs_panel, kc, 6, 32, c_buf);
        }
    }
    Ok(())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_and_bf16_lookup_tables_exact_parity_all_codes() {
        for code in 0_u8..=255 {
            let lut_e4m3 = decode_f8e4m3fn_lut(code);
            let ref_e4m3 = ElementType::f8e4m3_bits_to_f32(code);
            if ref_e4m3.is_nan() {
                assert!(lut_e4m3.is_nan());
            } else {
                assert_eq!(lut_e4m3.to_bits(), ref_e4m3.to_bits());
            }

            let lut_e5m2 = decode_f8e5m2_lut(code);
            let ref_e5m2 = ElementType::f8e5m2_bits_to_f32(code);
            if ref_e5m2.is_nan() {
                assert!(lut_e5m2.is_nan());
            } else {
                assert_eq!(lut_e5m2.to_bits(), ref_e5m2.to_bits());
            }
        }

        let all_259: Vec<u8> = (0_usize..259)
            .map(|i| u8::try_from(i & 0xFF).unwrap_or(0))
            .collect();
        let mut dst_e4m3 = [0.0_f32; 259];
        assert!(unpack_f8e4m3fn_slice_to_f32(&all_259, &mut dst_e4m3).is_ok());
        for (&b, &v) in all_259.iter().zip(dst_e4m3.iter()) {
            let ref_v = ElementType::f8e4m3_bits_to_f32(b);
            if ref_v.is_nan() {
                assert!(v.is_nan());
            } else {
                assert_eq!(
                    v.to_bits(),
                    ref_v.to_bits(),
                    "F8E4M3FN mismatch at code {b:#04x}"
                );
            }
        }
        let mut short_dst = [0.0_f32; 5];
        assert!(unpack_f8e4m3fn_slice_to_f32(&[0x38_u8; 5], &mut short_dst).is_ok());
        assert!(unpack_f8e5m2_slice_to_f32(&[0x3C_u8; 5], &mut short_dst).is_ok());
        assert!(unpack_f8e4m3fn_slice_to_f32(&all_259, &mut short_dst).is_err());

        let mut dst_e5m2 = [0.0_f32; 259];
        assert!(unpack_f8e5m2_slice_to_f32(&all_259, &mut dst_e5m2).is_ok());
        for (&b, &v) in all_259.iter().zip(dst_e5m2.iter()) {
            let ref_v = ElementType::f8e5m2_bits_to_f32(b);
            if ref_v.is_nan() {
                assert!(v.is_nan());
            } else {
                assert_eq!(
                    v.to_bits(),
                    ref_v.to_bits(),
                    "F8E5M2 mismatch at code {b:#04x}"
                );
            }
        }
        assert!(unpack_f8e5m2_slice_to_f32(&all_259, &mut short_dst).is_err());

        // BF16 <-> F32 & BF16 -> F8E4M3FN fast LUT and F32 -> F8E4M3FN fast converter
        let mut bf16_raw = Vec::new();
        let mut f32_raw = Vec::new();
        for val in [-3.5_f32, -0.125, 0.0, 0.75, 2.25, 16.0, f32::NAN] {
            let bf_bits = ElementType::f32_to_bf16_bits(val);
            bf16_raw.extend_from_slice(&bf_bits.to_le_bytes());
            f32_raw.extend_from_slice(&val.to_le_bytes());
        }
        let bf16_fast = convert_f32_bytes_to_bf16_fast(&f32_raw);
        assert_eq!(bf16_fast.len(), bf16_raw.len());
        let mut unpacked_bf16 = [0.0_f32; 7];
        assert!(unpack_bf16_bytes_to_f32(&bf16_fast, &mut unpacked_bf16).is_ok());
        assert!(
            unpacked_bf16
                .first()
                .is_some_and(|&v| (v - (-3.5)).abs() < 1e-5)
        );
        assert!(unpacked_bf16.last().is_some_and(|v| v.is_nan()));
        assert!(unpack_bf16_bytes_to_f32(&[0_u8; 3], &mut unpacked_bf16).is_err());
        let mut tiny_bf16 = [0.0_f32; 2];
        assert!(unpack_bf16_bytes_to_f32(&bf16_fast, &mut tiny_bf16).is_err());

        let fp8_from_bf16 = convert_bf16_bytes_to_f8e4m3fn_fast(bf16_raw.get(..12).unwrap_or(&[]));
        let fp8_from_f32 = convert_f32_bytes_to_f8e4m3fn_fast(f32_raw.get(..24).unwrap_or(&[]));
        assert_eq!(fp8_from_bf16, fp8_from_f32);
    }

    #[test]
    fn test_microkernel_bounds_validation_and_cross_isa_parity() {
        let mut c_buf = [0.0_f32; 192];
        assert!(
            validate_microkernel_panel_bounds(
                SimdIsaLevel::ScalarPortable,
                &[0.0_f32; 3],
                &[0.0_f32; 8],
                1,
                &c_buf,
            )
            .is_err()
        );
        assert!(
            validate_microkernel_panel_bounds(
                SimdIsaLevel::ScalarPortable,
                &[0.0_f32; 4],
                &[0.0_f32; 7],
                1,
                &c_buf,
            )
            .is_err()
        );
        assert!(
            validate_microkernel_panel_bounds(
                SimdIsaLevel::ScalarPortable,
                &[0.0_f32; 4],
                &[0.0_f32; 8],
                1,
                &[0.0_f32; 16],
            )
            .is_err()
        );
        assert!(
            dispatch_packed_microkernel_checked(
                SimdIsaLevel::ScalarPortable,
                &[0.0_f32; 2],
                &[0.0_f32; 8],
                1,
                &mut c_buf,
            )
            .is_err()
        );

        let kc = 5_usize;
        for isa in [
            SimdIsaLevel::ScalarPortable,
            SimdIsaLevel::Aarch64Neon,
            SimdIsaLevel::Aarch64NeonBf16,
            SimdIsaLevel::X86Avx2Fma,
            SimdIsaLevel::X86Avx512Bf16,
            SimdIsaLevel::X86Avx512Fp16Fp8,
        ] {
            let (mr, nr) = isa.microkernel_tile_mr_nr();
            let pa: Vec<f32> = (0..(kc * mr))
                .map(|i| {
                    let v = u16::try_from(i % 17).unwrap_or(0);
                    f32::from(v).mul_add(0.125, -1.0)
                })
                .collect();
            let pb: Vec<f32> = (0..(kc * nr))
                .map(|i| {
                    let v = u16::try_from(i % 19).unwrap_or(0);
                    f32::from(v).mul_add(0.25, -1.5)
                })
                .collect();
            c_buf.fill(0.25_f32);
            assert!(dispatch_packed_microkernel_checked(isa, &pa, &pb, kc, &mut c_buf).is_ok());

            let mut ref_buf = vec![0.25_f32; mr * nr];
            microkernel_generic_portable(&pa, &pb, kc, mr, nr, &mut ref_buf);
            for (&got, &exp) in c_buf.iter().zip(ref_buf.iter()) {
                assert!((got - exp).abs() <= 1e-5);
            }
        }

        // Cover `convert_f32_bytes_to_bf16_fast` small + parallel (`>= 262_144` elements) NaN and finite branches
        let mut small_f32 = Vec::with_capacity(12);
        small_f32.extend_from_slice(&f32::NAN.to_le_bytes());
        small_f32.extend_from_slice(&1.5_f32.to_le_bytes());
        small_f32.extend_from_slice(&(-2.25_f32).to_le_bytes());
        let small_bf16 = convert_f32_bytes_to_bf16_fast(&small_f32);
        assert_eq!(small_bf16.len(), 6);

        let mut large_f32 = vec![0_u8; 262_144 * 4];
        if let Some(s0) = large_f32.get_mut(0..4) {
            s0.copy_from_slice(&f32::NAN.to_le_bytes());
        }
        if let Some(s1) = large_f32.get_mut(4..8) {
            s1.copy_from_slice(&1.75_f32.to_le_bytes());
        }
        let large_bf16 = convert_f32_bytes_to_bf16_fast(&large_f32);
        assert_eq!(large_bf16.len(), 262_144 * 2);

        #[cfg(target_arch = "aarch64")]
        {
            let t0 = build_fp8_neon_tbl64(false, 0, false);
            let t1 = build_fp8_neon_tbl64(true, 64, true);
            assert_eq!(t0.len(), 64);
            assert_eq!(t1.len(), 64);
        }
    }
}
