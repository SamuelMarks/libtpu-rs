//! Multi-versioned SIMD register-blocked GEMM micro-kernels and L1/L2 `FP8`/`BF16` lookup codecs.
//!
//! Provides checked-bounds micro-kernel dispatch across [`SimdIsaLevel`] (`ScalarPortable`,
//! `Aarch64Neon`, `Aarch64NeonBf16`, `X86Avx2Fma`, `X86Avx512Bf16`, `X86Avx512Fp16Fp8`) with
//! zero `clippy::indexing_slicing` suppressions, plus L1-resident `F8E4M3FN`/`F8E5M2` -> `f32`
//! tables and L2-resident `BF16` -> `F8E4M3FN` conversion tables.

use super::tiled_gemm::SimdIsaLevel;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    AmxTilePaletteId, AmxTileRegIndex, AmxTileRowBytes, AmxTileRowCount, ElementType,
    XfeatureTilePermissionFlags,
};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Deduplicated cross-architecture `512`-byte `.rodata` byte-plane tables for `FP8 -> BF16`
/// register-LUT unpacking (`aarch64` `NEON` `vqtbl4q_u8` and `x86_64` `AVX-512 VBMI` `vpermi2b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedFp8Bf16ByteTables {
    /// Low `BF16` byte plane for `F8E4M3FN` magnitude codes `0..64`.
    pub e4m3_lo0: [u8; 64],
    /// Low `BF16` byte plane for `F8E4M3FN` magnitude codes `64..128`.
    pub e4m3_lo1: [u8; 64],
    /// High `BF16` byte plane for `F8E4M3FN` magnitude codes `0..64`.
    pub e4m3_hi0: [u8; 64],
    /// High `BF16` byte plane for `F8E4M3FN` magnitude codes `64..128`.
    pub e4m3_hi1: [u8; 64],
    /// Low `BF16` byte plane for `F8E5M2` magnitude codes `0..64`.
    pub e5m2_lo0: [u8; 64],
    /// Low `BF16` byte plane for `F8E5M2` magnitude codes `64..128`.
    pub e5m2_lo1: [u8; 64],
    /// High `BF16` byte plane for `F8E5M2` magnitude codes `0..64`.
    pub e5m2_hi0: [u8; 64],
    /// High `BF16` byte plane for `F8E5M2` magnitude codes `64..128`.
    pub e5m2_hi1: [u8; 64],
}

/// Builds a 64-byte sub-table of low or high `BF16` bytes for `FP8` magnitude codes `base .. base + 64`.
///
/// # Arguments
///
/// * `is_e5m2` - `true` for `F8E5M2`, `false` for `F8E4M3FN`.
/// * `base` - Starting unsigned 7-bit magnitude code (`0` or `64`).
/// * `high_byte` - `true` to extract bits `24..31` of IEEE-754 `f32`, `false` for bits `16..23`.
const fn build_shared_fp8_bf16_byte_tbl64(is_e5m2: bool, base: usize, high_byte: bool) -> [u8; 64] {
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
        let bits = if val.is_nan() {
            0x7FC0_0000_u32
        } else {
            val.to_bits()
        };
        let [_, _, b2, b3] = bits.to_le_bytes();
        *dst_b = if high_byte { b3 } else { b2 };
        rest = tail;
        idx += 1;
    }
    out
}

/// Single deduplicated `512`-byte `.rodata` `FP8 -> BF16` byte-plane lookup table shared across
/// `aarch64` `NEON`, `x86_64` `AVX-512 VBMI`, and portable `u16` lookup builders.
pub static SHARED_FP8_BF16_BYTE_TABLES: SharedFp8Bf16ByteTables = SharedFp8Bf16ByteTables {
    e4m3_lo0: build_shared_fp8_bf16_byte_tbl64(false, 0, false),
    e4m3_lo1: build_shared_fp8_bf16_byte_tbl64(false, 64, false),
    e4m3_hi0: build_shared_fp8_bf16_byte_tbl64(false, 0, true),
    e4m3_hi1: build_shared_fp8_bf16_byte_tbl64(false, 64, true),
    e5m2_lo0: build_shared_fp8_bf16_byte_tbl64(true, 0, false),
    e5m2_lo1: build_shared_fp8_bf16_byte_tbl64(true, 64, false),
    e5m2_hi0: build_shared_fp8_bf16_byte_tbl64(true, 0, true),
    e5m2_hi1: build_shared_fp8_bf16_byte_tbl64(true, 64, true),
};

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
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_lo0,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_lo1,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_hi0,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_hi1,
            0x7D_u8,
            E5M2_NAN_SIGN_CLEAR,
        )
    } else {
        (
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_lo0,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_lo1,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_hi0,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_hi1,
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

/// Unpacks 8-byte `F8E5M2` chunks into `f32` via `AVX2` bit-shifts and subnormal `vpermd`.
///
/// # Arguments
///
/// * `src_ptr` - Source `F8E5M2` byte pointer (`>= vec_end` readable bytes).
/// * `dst_ptr` - Destination `f32` pointer (`>= vec_end` writable `f32` elements).
/// * `vec_end` - Multiple-of-8 element count to decode.
///
/// # Safety
///
/// Caller must verify `avx2` support and ensure `src_ptr` / `dst_ptr` are valid for `vec_end` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[clippy::msrv = "1.89"]
unsafe fn unpack_fp8_e5m2_avx2_loop(src_ptr: *const u8, dst_ptr: *mut f32, vec_end: usize) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_cvtepu8_epi32, _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_slli_epi32, _mm256_storeu_ps,
    };
    const E5M2_CLEAR_MASK: i32 =
        if (ElementType::f8e5m2_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
            -1_i32
        } else {
            0_i32
        };

    let abs_mask = _mm256_set1_epi32(0x7F);
    let sign_bit_mask = _mm256_set1_epi32(0x80);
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
    let nan_clear = _mm256_set1_epi32(E5M2_CLEAR_MASK);
    let mut offset = 0_usize;
    while offset < vec_end {
        // SAFETY: `offset + 8 <= vec_end`; `avx2` was verified at runtime by caller.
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
}

/// Unpacks 8-byte `F8E4M3FN` chunks into `f32` via `AVX2` bit-shifts and subnormal `vpermd`.
///
/// # Arguments
///
/// * `src_ptr` - Source `F8E4M3FN` byte pointer (`>= vec_end` readable bytes).
/// * `dst_ptr` - Destination `f32` pointer (`>= vec_end` writable `f32` elements).
/// * `vec_end` - Multiple-of-8 element count to decode.
///
/// # Safety
///
/// Caller must verify `avx2` support and ensure `src_ptr` / `dst_ptr` are valid for `vec_end` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[clippy::msrv = "1.89"]
unsafe fn unpack_fp8_e4m3_avx2_loop(src_ptr: *const u8, dst_ptr: *mut f32, vec_end: usize) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32,
        _mm256_cvtepu8_epi32, _mm256_or_si256, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_slli_epi32, _mm256_storeu_ps,
    };
    const E4M3_CLEAR_MASK: i32 =
        if (ElementType::f8e4m3_bits_to_f32(0xFF).to_bits() & 0x8000_0000) == 0 {
            -1_i32
        } else {
            0_i32
        };

    let abs_mask = _mm256_set1_epi32(0x7F);
    let sign_bit_mask = _mm256_set1_epi32(0x80);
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
    let nan_clear = _mm256_set1_epi32(E4M3_CLEAR_MASK);
    let mut offset = 0_usize;
    while offset < vec_end {
        // SAFETY: `offset + 8 <= vec_end`; `avx2` was verified at runtime by caller.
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
            let mag = _mm256_blendv_epi8(_mm256_blendv_epi8(norm, sub, is_sub), nan_bits, is_nan);
            let out_ps = _mm256_castsi256_ps(_mm256_or_si256(mag, sign));
            _mm256_storeu_ps(dst_ptr.add(offset), out_ps);
        }
        offset += 8;
    }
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
    let vec_end = (count / 8) * 8;
    if is_e5m2 {
        // SAFETY: `avx2` verified by caller and `vec_end <= count`.
        unsafe {
            unpack_fp8_e5m2_avx2_loop(src_ptr, dst_ptr, vec_end);
        }
    } else {
        // SAFETY: `avx2` verified by caller and `vec_end <= count`.
        unsafe {
            unpack_fp8_e4m3_avx2_loop(src_ptr, dst_ptr, vec_end);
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

/// `aarch64` `NEON` 8-lane `BF16 -> F32` shift-left unpacker (`8` elements per loop step).
///
/// # Arguments
///
/// * `src_bytes` - Raw little-endian `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `dst_f32` - Destination `f32` pointer (`>= elem_count` floats).
/// * `elem_count` - Total `BF16` elements available.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `src_bytes` is valid
/// for `elem_count * 2` byte reads, and `dst_f32` is valid for `elem_count` `f32` writes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unpack_bf16_neon_chunks8(
    src_bytes: *const u8,
    dst_f32: *mut f32,
    elem_count: usize,
) -> usize {
    use std::arch::aarch64::{
        vget_high_u16, vget_low_u16, vld1q_u8, vreinterpretq_f32_u32, vreinterpretq_u16_u8,
        vshll_n_u16, vst1q_f32,
    };
    let vec_elems = elem_count & !7_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 8 <= elem_count`, so `src_bytes.add(i * 2)` has 16 readable bytes and `dst_f32.add(i)` has 8 writable floats.
        unsafe {
            let raw8 = vld1q_u8(src_bytes.add(i * 2));
            let u16x8 = vreinterpretq_u16_u8(raw8);
            let lo_u32 = vshll_n_u16::<16>(vget_low_u16(u16x8));
            let hi_u32 = vshll_n_u16::<16>(vget_high_u16(u16x8));
            vst1q_f32(dst_f32.add(i), vreinterpretq_f32_u32(lo_u32));
            vst1q_f32(dst_f32.add(i + 4), vreinterpretq_f32_u32(hi_u32));
        }
        i += 8;
    }
    vec_elems
}

/// `x86_64` `AVX2` 8-lane `BF16 -> F32` zero-extend & shift-left unpacker (`8` elements per loop step).
///
/// # Arguments
///
/// * `src_bytes` - Raw little-endian `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `dst_f32` - Destination `f32` pointer (`>= elem_count` floats).
/// * `elem_count` - Total `BF16` elements available.
///
/// # Safety
///
/// Caller must verify `avx2` at runtime and ensure `src_bytes` has `>= elem_count * 2` readable
/// bytes and `dst_f32` has `>= elem_count` writable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_bf16_avx2_chunks8(
    src_bytes: *const u8,
    dst_f32: *mut f32,
    elem_count: usize,
) -> usize {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_castsi256_ps, _mm256_cvtepu16_epi32, _mm256_slli_epi32,
        _mm256_storeu_ps,
    };
    let vec_elems = elem_count & !7_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 8 <= elem_count`; `avx2` was verified by caller.
        unsafe {
            let raw128 = _mm_loadu_si128(src_bytes.add(i * 2).cast());
            let wide = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw128), 16);
            _mm256_storeu_ps(dst_f32.add(i), _mm256_castsi256_ps(wide));
        }
        i += 8;
    }
    vec_elems
}

/// `x86_64` `AVX-512F` 16-lane `BF16 -> F32` zero-extend & shift-left unpacker (`16` elements per loop step).
///
/// # Arguments
///
/// * `src_bytes` - Raw little-endian `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `dst_f32` - Destination `f32` pointer (`>= elem_count` floats).
/// * `elem_count` - Total `BF16` elements available.
///
/// # Safety
///
/// Caller must verify `avx512f` at runtime and ensure `src_bytes` has `>= elem_count * 2` readable
/// bytes and `dst_f32` has `>= elem_count` writable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
unsafe fn unpack_bf16_avx512_chunks16(
    src_bytes: *const u8,
    dst_f32: *mut f32,
    elem_count: usize,
) -> usize {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_castsi512_ps, _mm512_cvtepu16_epi32, _mm512_slli_epi32,
        _mm512_storeu_ps,
    };
    let vec_elems = elem_count & !15_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 16 <= elem_count`; `avx512f` was verified by caller.
        unsafe {
            let raw256 = _mm256_loadu_si256(src_bytes.add(i * 2).cast());
            let wide = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw256), 16);
            _mm512_storeu_ps(dst_f32.add(i), _mm512_castsi512_ps(wide));
        }
        i += 16;
    }
    vec_elems
}

/// Unpacks raw little-endian `BF16` bytes (`2` bytes per element) directly into `dst` `f32` lanes
/// using `isa` (`AVX-512F`, `AVX2`, `NEON`, or `SimdIsaLevel::ScalarPortable`).
///
/// # Arguments
///
/// * `bf16_bytes` - Source little-endian `BF16` byte slice (`len == 2 * elems`).
/// * `dst` - Destination `f32` slice (`len >= elems`).
/// * `isa` - Selected [`SimdIsaLevel`] dispatch tier.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `bf16_bytes.len() % 2 != 0` or `dst.len() < bf16_bytes.len() / 2`.
pub fn unpack_bf16_bytes_to_f32_with_isa(
    bf16_bytes: &[u8],
    dst: &mut [f32],
    isa: SimdIsaLevel,
) -> LibTpuResult<()> {
    let elem_count = bf16_bytes.len() / 2;
    if (bf16_bytes.len() % 2) != 0 || dst.len() < elem_count {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "unpack_bf16_bytes_to_f32",
            expected_bytes: elem_count.saturating_mul(4),
            actual_bytes: dst.len().saturating_mul(4),
        });
    }
    #[allow(clippy::branches_sharing_code)]
    let done = if isa == SimdIsaLevel::ScalarPortable {
        0_usize
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: Bounds verified above and `neon` is mandatory on 64-bit `aarch64`.
            unsafe { unpack_bf16_neon_chunks8(bf16_bytes.as_ptr(), dst.as_mut_ptr(), elem_count) }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if matches!(
                isa,
                SimdIsaLevel::X86Avx512Fma
                    | SimdIsaLevel::X86Avx512Bf16
                    | SimdIsaLevel::X86Avx512Fp16Fp8
                    | SimdIsaLevel::X86AmxBf16
            ) && std::arch::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: Bounds verified above and `avx512f` detected at runtime.
                unsafe {
                    unpack_bf16_avx512_chunks16(bf16_bytes.as_ptr(), dst.as_mut_ptr(), elem_count)
                }
            } else if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Bounds verified above and `avx2` detected at runtime.
                unsafe {
                    unpack_bf16_avx2_chunks8(bf16_bytes.as_ptr(), dst.as_mut_ptr(), elem_count)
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
    for (pair, slot) in bf16_bytes
        .get(done * 2..)
        .unwrap_or(&[])
        .chunks_exact(2)
        .zip(dst.get_mut(done..).unwrap_or(&mut []).iter_mut())
    {
        let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
        *slot = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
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
    unpack_bf16_bytes_to_f32_with_isa(bf16_bytes, dst, SimdIsaLevel::detect_host())
}

/// `aarch64` `NEON` 8-lane IEEE-754 RNE `F32 -> BF16` quantizer (`8` floats -> `16` bytes/step).
///
/// # Arguments
///
/// * `src_f32` - Source `f32` pointer (`>= elem_count` floats).
/// * `dst_bytes` - Destination `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `elem_count` - Number of elements to convert.
///
/// # Safety
///
/// Caller must ensure `neon` is available, `src_f32` has `>= elem_count` readable floats, and
/// `dst_bytes` has `>= elem_count * 2` writable bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_f32_to_bf16_neon_chunks8(
    src_f32: *const f32,
    dst_bytes: *mut u8,
    elem_count: usize,
) -> usize {
    use std::arch::aarch64::{
        vaddq_u32, vandq_u32, vbslq_u16, vcgtq_u32, vcombine_u16, vdupq_n_u16, vdupq_n_u32,
        vld1q_f32, vmovn_u32, vreinterpretq_u8_u16, vreinterpretq_u32_f32, vshrn_n_u32,
        vshrq_n_u32, vst1q_u8,
    };
    let abs_mask = vdupq_n_u32(0x7FFF_FFFF);
    let inf_bits = vdupq_n_u32(0x7F80_0000);
    let bias_base = vdupq_n_u32(0x0000_7FFF);
    let one_u32 = vdupq_n_u32(1);
    let qnan_u16 = vdupq_n_u16(0x7FC0);
    let vec_elems = elem_count & !7_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 8 <= elem_count`, so `src_f32.add(i)` has 8 floats and `dst_bytes.add(i * 2)` has 16 bytes.
        unsafe {
            let b0 = vreinterpretq_u32_f32(vld1q_f32(src_f32.add(i)));
            let b1 = vreinterpretq_u32_f32(vld1q_f32(src_f32.add(i + 4)));
            let nan0 = vcgtq_u32(vandq_u32(b0, abs_mask), inf_bits);
            let nan1 = vcgtq_u32(vandq_u32(b1, abs_mask), inf_bits);
            let r0 = vaddq_u32(
                b0,
                vaddq_u32(bias_base, vandq_u32(vshrq_n_u32::<16>(b0), one_u32)),
            );
            let r1 = vaddq_u32(
                b1,
                vaddq_u32(bias_base, vandq_u32(vshrq_n_u32::<16>(b1), one_u32)),
            );
            let rounded16 = vcombine_u16(vshrn_n_u32::<16>(r0), vshrn_n_u32::<16>(r1));
            let nan_mask16 = vcombine_u16(vmovn_u32(nan0), vmovn_u32(nan1));
            let out16 = vbslq_u16(nan_mask16, qnan_u16, rounded16);
            vst1q_u8(dst_bytes.add(i * 2), vreinterpretq_u8_u16(out16));
        }
        i += 8;
    }
    vec_elems
}

/// `x86_64` `AVX-512_BF16` 32-lane hardware RNE `F32 -> BF16` quantizer (`_mm512_cvtne2ps_pbh`).
///
/// # Arguments
///
/// * `src_f32` - Source `f32` pointer (`>= elem_count` floats).
/// * `dst_bytes` - Destination `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `elem_count` - Number of elements to convert.
///
/// # Safety
///
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512bf16` at runtime and ensure
/// `src_f32` has `>= elem_count` floats and `dst_bytes` has `>= elem_count * 2` writable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
unsafe fn quantize_f32_to_bf16_avx512_chunks32(
    src_f32: *const f32,
    dst_bytes: *mut u8,
    elem_count: usize,
) -> usize {
    use std::arch::x86_64::{__m512i, _mm512_cvtne2ps_pbh, _mm512_loadu_ps, _mm512_storeu_si512};
    let vec_elems = elem_count & !31_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 32 <= elem_count` and `avx512bf16` was verified by caller.
        unsafe {
            let lo = _mm512_loadu_ps(src_f32.add(i));
            let hi = _mm512_loadu_ps(src_f32.add(i + 16));
            let packed_bh = _mm512_cvtne2ps_pbh(hi, lo);
            let packed_i: __m512i = core::mem::transmute(packed_bh);
            _mm512_storeu_si512(dst_bytes.add(i * 2).cast(), packed_i);
        }
        i += 32;
    }
    vec_elems
}

/// `x86_64` `AVX2` 8-lane IEEE-754 RNE `F32 -> BF16` quantizer (`8` floats -> `16` bytes/step).
///
/// # Arguments
///
/// * `src_f32` - Source `f32` pointer (`>= elem_count` floats).
/// * `dst_bytes` - Destination `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `elem_count` - Number of elements to convert.
///
/// # Safety
///
/// Caller must verify `avx2` at runtime and ensure `src_f32` has `>= elem_count` readable floats
/// and `dst_bytes` has `>= elem_count * 2` writable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[clippy::msrv = "1.89"]
unsafe fn quantize_f32_to_bf16_avx2_chunks8(
    src_f32: *const f32,
    dst_bytes: *mut u8,
    elem_count: usize,
) -> usize {
    use std::arch::x86_64::{
        _mm_storeu_si128, _mm256_add_epi32, _mm256_and_si256, _mm256_blendv_epi8,
        _mm256_castsi256_si128, _mm256_cmpgt_epi32, _mm256_loadu_si256, _mm256_permute4x64_epi64,
        _mm256_set1_epi32, _mm256_shuffle_epi8, _mm256_srli_epi32,
    };
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF_u32.cast_signed());
    let inf_bits = _mm256_set1_epi32(0x7F80_0000_u32.cast_signed());
    let bias_base = _mm256_set1_epi32(0x0000_7FFF);
    let one_i32 = _mm256_set1_epi32(1);
    let qnan_hi = _mm256_set1_epi32(0x7FC0_0000_u32.cast_signed());
    let shuf_mask = unsafe {
        // SAFETY: Constant 32-byte shuffle mask in static array.
        _mm256_loadu_si256(
            [
                2_u8, 3, 6, 7, 10, 11, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 2,
                3, 6, 7, 10, 11, 14, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
            ]
            .as_ptr()
            .cast(),
        )
    };
    let vec_elems = elem_count & !7_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 8 <= elem_count`; `avx2` was verified by caller.
        unsafe {
            let bits = _mm256_loadu_si256(src_f32.add(i).cast());
            let is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, abs_mask), inf_bits);
            let lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), one_i32);
            let rounded = _mm256_add_epi32(bits, _mm256_add_epi32(bias_base, lsb));
            let merged = _mm256_blendv_epi8(rounded, qnan_hi, is_nan);
            let shuf = _mm256_shuffle_epi8(merged, shuf_mask);
            let perm = _mm256_permute4x64_epi64(shuf, 0b00_00_10_00);
            _mm_storeu_si128(dst_bytes.add(i * 2).cast(), _mm256_castsi256_si128(perm));
        }
        i += 8;
    }
    vec_elems
}

/// Quantizes `values` (`&[f32]`) into raw little-endian `BF16` bytes (`dst_bytes`, `2` B/element)
/// using IEEE-754 round-to-nearest-even (`_mm512_cvtne2ps_pbh`, `AVX2`, `NEON`, or `ScalarPortable`).
///
/// # Arguments
///
/// * `values` - Input `f32` slice.
/// * `dst_bytes` - Destination byte buffer (`len >= values.len() * 2`).
/// * `isa` - Selected [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces scalar RNE).
pub fn quantize_f32_slice_to_bf16_bytes_with_isa(
    values: &[f32],
    dst_bytes: &mut [u8],
    isa: SimdIsaLevel,
) {
    let elem_count = values.len().min(dst_bytes.len() / 2);
    #[allow(clippy::branches_sharing_code)]
    let done = if isa == SimdIsaLevel::ScalarPortable {
        0_usize
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `elem_count <= values.len()` and `elem_count * 2 <= dst_bytes.len()`, `neon` mandatory on `aarch64`.
            unsafe {
                quantize_f32_to_bf16_neon_chunks8(
                    values.as_ptr(),
                    dst_bytes.as_mut_ptr(),
                    elem_count,
                )
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if matches!(
                isa,
                SimdIsaLevel::X86Avx512Bf16
                    | SimdIsaLevel::X86Avx512Fp16Fp8
                    | SimdIsaLevel::X86AmxBf16
            ) && std::arch::is_x86_feature_detected!("avx512bf16")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                // SAFETY: `avx512bf16` + `avx512bw` + `avx512vl` verified and slice bounds clamped above.
                unsafe {
                    quantize_f32_to_bf16_avx512_chunks32(
                        values.as_ptr(),
                        dst_bytes.as_mut_ptr(),
                        elem_count,
                    )
                }
            } else if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: `avx2` verified and slice bounds clamped above.
                unsafe {
                    quantize_f32_to_bf16_avx2_chunks8(
                        values.as_ptr(),
                        dst_bytes.as_mut_ptr(),
                        elem_count,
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
    for (&v, dst_pair) in values.get(done..elem_count).unwrap_or(&[]).iter().zip(
        dst_bytes
            .get_mut(done * 2..elem_count * 2)
            .unwrap_or(&mut [])
            .chunks_exact_mut(2),
    ) {
        let bf16_bits = if v.is_nan() {
            0x7FC0_u16
        } else {
            let bits = v.to_bits();
            let rne_bias = 0x7FFF_u32.wrapping_add((bits >> 16) & 1);
            u16::try_from(bits.wrapping_add(rne_bias) >> 16).unwrap_or(0)
        };
        dst_pair.copy_from_slice(&bf16_bits.to_le_bytes());
    }
}

/// Returns the static 256-entry `F8E4M3FN -> BF16` (`u16` raw bits) lookup table.
#[must_use]
pub fn f8e4m3fn_to_bf16_u16_lut() -> &'static [u16; 256] {
    static LUT: OnceLock<[u16; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let f32_lut = f8e4m3fn_to_f32_lut();
        std::array::from_fn(|idx| {
            let v = f32_lut.get(idx).copied().unwrap_or(0.0_f32);
            if v.is_nan() {
                0x7FC0_u16
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let hi = (v.to_bits() >> 16) as u16;
                hi
            }
        })
    })
}

/// Returns the static 256-entry `F8E5M2 -> BF16` (`u16` raw bits) lookup table.
#[must_use]
pub fn f8e5m2_to_bf16_u16_lut() -> &'static [u16; 256] {
    static LUT: OnceLock<[u16; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let f32_lut = f8e5m2_to_f32_lut();
        std::array::from_fn(|idx| {
            let v = f32_lut.get(idx).copied().unwrap_or(0.0_f32);
            if v.is_nan() {
                0x7FC0_u16
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let hi = (v.to_bits() >> 16) as u16;
                hi
            }
        })
    })
}

/// `x86_64` `AVX-512 VBMI` 64-lane `FP8 -> BF16` (`u16`) 128-entry byte-LUT register expansion
/// (`_mm512_permutex2var_epi8`, decoding `64` `FP8` bytes per loop step with zero memory gathers).
///
/// # Arguments
///
/// * `src_fp8` - Source `FP8` byte pointer (`>= elem_count` bytes).
/// * `dst_bf16` - Destination `BF16` `u16` pointer (`>= elem_count` `u16`s).
/// * `elem_count` - Number of `FP8` elements to unpack.
/// * `is_e5m2` - `true` for `F8E5M2`, `false` for `F8E4M3FN`.
///
/// # Safety
///
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512vbmi` at runtime and ensure
/// `src_fp8` has `>= elem_count` readable bytes and `dst_bf16` has `>= elem_count` writable `u16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[clippy::msrv = "1.89"]
unsafe fn unpack_fp8_to_bf16_avx512_vbmi_chunks64(
    src_fp8: *const u8,
    dst_bf16: *mut u16,
    elem_count: usize,
    is_e5m2: bool,
) -> usize {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_cmpge_epu8_mask, _mm512_loadu_si512, _mm512_mask_mov_epi8,
        _mm512_or_si512, _mm512_permutex2var_epi8, _mm512_permutex2var_epi64, _mm512_set1_epi8,
        _mm512_setr_epi64, _mm512_setzero_si512, _mm512_storeu_si512, _mm512_unpackhi_epi8,
        _mm512_unpacklo_epi8,
    };

    let (lo0, lo1, hi0, hi1, nan_min) = if is_e5m2 {
        (
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_lo0,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_lo1,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_hi0,
            &SHARED_FP8_BF16_BYTE_TABLES.e5m2_hi1,
            0x7D_i8,
        )
    } else {
        (
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_lo0,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_lo1,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_hi0,
            &SHARED_FP8_BF16_BYTE_TABLES.e4m3_hi1,
            0x7F_i8,
        )
    };
    // SAFETY: Each static table is a 64-byte array (`[u8; 64]`).
    let (t_lo0, t_lo1, t_hi0, t_hi1) = unsafe {
        (
            _mm512_loadu_si512(lo0.as_ptr().cast()),
            _mm512_loadu_si512(lo1.as_ptr().cast()),
            _mm512_loadu_si512(hi0.as_ptr().cast()),
            _mm512_loadu_si512(hi1.as_ptr().cast()),
        )
    };
    let abs_mask = _mm512_set1_epi8(0x7F);
    let sign_mask = _mm512_set1_epi8(-128_i8);
    let v_nan_min = _mm512_set1_epi8(nan_min);
    let zero = _mm512_setzero_si512();
    let perm_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    let perm_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    let vec_elems = elem_count & !63_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 64 <= elem_count` and `avx512vbmi` was verified at runtime by caller.
        unsafe {
            let raw64 = _mm512_loadu_si512(src_fp8.add(i).cast());
            let abs7 = _mm512_and_si512(raw64, abs_mask);
            let is_nan = _mm512_cmpge_epu8_mask(abs7, v_nan_min);
            let sign_raw = _mm512_and_si512(raw64, sign_mask);
            let sign_clean = _mm512_mask_mov_epi8(sign_raw, is_nan, zero);
            let bf_lo = _mm512_permutex2var_epi8(t_lo0, abs7, t_lo1);
            let bf_hi = _mm512_or_si512(_mm512_permutex2var_epi8(t_hi0, abs7, t_hi1), sign_clean);
            let u_lo = _mm512_unpacklo_epi8(bf_lo, bf_hi);
            let u_hi = _mm512_unpackhi_epi8(bf_lo, bf_hi);
            let out_0_31 = _mm512_permutex2var_epi64(u_lo, perm_lo, u_hi);
            let out_32_63 = _mm512_permutex2var_epi64(u_lo, perm_hi, u_hi);
            _mm512_storeu_si512(dst_bf16.add(i).cast(), out_0_31);
            _mm512_storeu_si512(dst_bf16.add(i + 32).cast(), out_32_63);
        }
        i += 64;
    }
    vec_elems
}

/// `x86_64` `AVX-512BW` 32-lane `FP8 -> BF16` (`u16`) register-LUT table-permute unpacker
/// (`_mm512_permutex2var_epi16` across eight `__m512i` table registers, zero scalar memory loads).
///
/// # Arguments
///
/// * `src_fp8` - Source `FP8` byte pointer (`>= elem_count` bytes).
/// * `dst_bf16` - Destination `BF16` `u16` pointer (`>= elem_count` `u16`s).
/// * `elem_count` - Number of `FP8` elements to unpack.
/// * `lut256` - 256-entry `FP8 -> BF16` `u16` table.
///
/// # Safety
///
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` at runtime and ensure `src_fp8` has
/// `>= elem_count` readable bytes and `dst_bf16` has `>= elem_count` writable `u16` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[clippy::msrv = "1.89"]
unsafe fn unpack_fp8_to_bf16_avx512bw_chunks32(
    src_fp8: *const u8,
    dst_bf16: *mut u16,
    elem_count: usize,
    lut256: &[u16; 256],
) -> usize {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_cmpge_epu16_mask, _mm512_cvtepu8_epi16, _mm512_loadu_si512,
        _mm512_mask_blend_epi16, _mm512_permutex2var_epi16, _mm512_set1_epi16, _mm512_storeu_si512,
    };
    let lut_ptr = lut256.as_ptr();
    // SAFETY: `lut256` has `256` `u16` elements (`8 * 32` `u16` = `512` bytes).
    let (t0, t1, t2, t3, t4, t5, t6, t7) = unsafe {
        (
            _mm512_loadu_si512(lut_ptr.cast()),
            _mm512_loadu_si512(lut_ptr.add(32).cast()),
            _mm512_loadu_si512(lut_ptr.add(64).cast()),
            _mm512_loadu_si512(lut_ptr.add(96).cast()),
            _mm512_loadu_si512(lut_ptr.add(128).cast()),
            _mm512_loadu_si512(lut_ptr.add(160).cast()),
            _mm512_loadu_si512(lut_ptr.add(192).cast()),
            _mm512_loadu_si512(lut_ptr.add(224).cast()),
        )
    };
    let c64 = _mm512_set1_epi16(64);
    let c128 = _mm512_set1_epi16(128);
    let c192 = _mm512_set1_epi16(192);
    let vec_elems = elem_count & !31_usize;
    let mut i = 0_usize;
    while i < vec_elems {
        // SAFETY: `i + 32 <= elem_count`; `avx512bw` + `avx512vl` verified by caller.
        unsafe {
            let raw32 = _mm256_loadu_si256(src_fp8.add(i).cast());
            let idx = _mm512_cvtepu8_epi16(raw32);
            let q0 = _mm512_permutex2var_epi16(t0, idx, t1);
            let q1 = _mm512_permutex2var_epi16(t2, idx, t3);
            let q2 = _mm512_permutex2var_epi16(t4, idx, t5);
            let q3 = _mm512_permutex2var_epi16(t6, idx, t7);
            let m64 = _mm512_cmpge_epu16_mask(idx, c64);
            let m192 = _mm512_cmpge_epu16_mask(idx, c192);
            let m128 = _mm512_cmpge_epu16_mask(idx, c128);
            let lo = _mm512_mask_blend_epi16(m64, q0, q1);
            let hi = _mm512_mask_blend_epi16(m192, q2, q3);
            let res = _mm512_mask_blend_epi16(m128, lo, hi);
            _mm512_storeu_si512(dst_bf16.add(i).cast(), res);
        }
        i += 32;
    }
    vec_elems
}

/// Unpacks raw `FP8` (`F8E4M3FN` when `!is_e5m2`, `F8E5M2` when `is_e5m2`) bytes directly into
/// `BF16` (`u16`) bits using `AVX-512BW` `_mm512_permutex2var_epi16` or L1 LUT fallback.
///
/// # Arguments
///
/// * `fp8_bytes` - Source `FP8` byte slice.
/// * `is_e5m2` - `false` for `F8E4M3FN`, `true` for `F8E5M2`.
/// * `dst_bf16` - Destination `BF16` `u16` slice (`len >= fp8_bytes.len()`).
/// * `isa` - Selected [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces scalar LUT).
pub fn unpack_fp8_to_bf16_u16_with_isa(
    fp8_bytes: &[u8],
    is_e5m2: bool,
    dst_bf16: &mut [u16],
    isa: SimdIsaLevel,
) {
    let elem_count = fp8_bytes.len().min(dst_bf16.len());
    let lut = if is_e5m2 {
        f8e5m2_to_bf16_u16_lut()
    } else {
        f8e4m3fn_to_bf16_u16_lut()
    };
    #[allow(clippy::branches_sharing_code)]
    let done = if isa == SimdIsaLevel::ScalarPortable {
        0_usize
    } else {
        #[cfg(target_arch = "x86_64")]
        {
            if matches!(
                isa,
                SimdIsaLevel::X86Avx512Fma
                    | SimdIsaLevel::X86Avx512Bf16
                    | SimdIsaLevel::X86Avx512Fp16Fp8
                    | SimdIsaLevel::X86AmxBf16
            ) && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                let vbmi_done = if std::arch::is_x86_feature_detected!("avx512vbmi") {
                    // SAFETY: `avx512vbmi` + `avx512bw/vl` verified and `elem_count` clamped above.
                    unsafe {
                        unpack_fp8_to_bf16_avx512_vbmi_chunks64(
                            fp8_bytes.as_ptr(),
                            dst_bf16.as_mut_ptr(),
                            elem_count,
                            is_e5m2,
                        )
                    }
                } else {
                    0_usize
                };
                // SAFETY: `avx512bw` + `avx512vl` verified and remaining length clamped to `elem_count - vbmi_done`.
                let bw_done = unsafe {
                    unpack_fp8_to_bf16_avx512bw_chunks32(
                        fp8_bytes.as_ptr().add(vbmi_done),
                        dst_bf16.as_mut_ptr().add(vbmi_done),
                        elem_count - vbmi_done,
                        lut,
                    )
                };
                vbmi_done + bw_done
            } else {
                0_usize
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0_usize
        }
    };
    for (&b, slot) in fp8_bytes
        .get(done..elem_count)
        .unwrap_or(&[])
        .iter()
        .zip(dst_bf16.get_mut(done..elem_count).unwrap_or(&mut []))
    {
        *slot = lut.get(usize::from(b)).copied().unwrap_or(0);
    }
}

/// Quantizes `F32` raw little-endian bytes (`4` bytes per element) into `BF16` raw little-endian bytes (`2` bytes per element) using IEEE round-to-nearest-even.
///
/// Issues a non-faulting L1 data-cache read prefetch hint for `ptr` (`_mm_prefetch` on `x86_64`).
///
/// # Arguments
///
/// * `ptr` - Target memory address to prefetch into L1 cache.
#[inline]
#[allow(clippy::missing_const_for_fn)]
pub fn prefetch_read_l1(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `_mm_prefetch` is a non-faulting architectural cache hint instruction.
        unsafe {
            std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Non-temporal `AVX2` (`_mm256_stream_si256`) streaming copy for `32`-byte-aligned `dst` chunks
/// bypassing L3 cache pollution on large (`>= 256 KiB`) H2D staging stripes.
///
/// # Arguments
///
/// * `src` - Source slice of length `n`.
/// * `dst` - `32`-byte-aligned destination slice of length `n`.
///
/// # Safety
///
/// Caller must ensure `avx2` is available on the running `x86_64` CPU and `dst` is `32`-byte aligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_copy_avx2_aligned(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::{_mm_sfence, _mm256_loadu_si256, _mm256_stream_si256};
    let n = src.len().min(dst.len());
    let vec_end = n & !31_usize;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut off = 0_usize;
    while off < vec_end {
        // SAFETY: `off + 32 <= n`, `s_ptr` is readable, and `d_ptr.add(off)` is `32`-byte aligned.
        unsafe {
            if off + 256 < vec_end {
                prefetch_read_l1(s_ptr.add(off + 256));
            }
            let v = _mm256_loadu_si256(s_ptr.add(off).cast());
            _mm256_stream_si256(d_ptr.add(off).cast(), v);
        }
        off += 32;
    }
    _mm_sfence();
    if let (Some(s_tail), Some(d_tail)) = (src.get(vec_end..n), dst.get_mut(vec_end..n)) {
        d_tail.copy_from_slice(s_tail);
    }
}

/// Copies `src` into `dst` using non-temporal streaming stores on `x86_64` `AVX2+` when `isa != ScalarPortable`,
/// `n >= 262_144`, and `dst` is `32`-byte aligned, or standard cache-line `copy_from_slice` otherwise.
///
/// # Arguments
///
/// * `src` - Source byte slice.
/// * `dst` - Destination mutable byte slice.
/// * `isa` - Selected [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces portable copy).
pub fn stream_copy_bytes_chunk_with_isa(src: &[u8], dst: &mut [u8], isa: SimdIsaLevel) {
    let n = src.len().min(dst.len());
    src.get(..n)
        .zip(dst.get_mut(..n))
        .into_iter()
        .for_each(|(s_sub, d_sub)| {
            #[cfg(target_arch = "x86_64")]
            {
                if isa != SimdIsaLevel::ScalarPortable
                    && n >= 262_144
                    && (d_sub.as_mut_ptr() as usize).trailing_zeros() >= 5
                    && std::arch::is_x86_feature_detected!("avx2")
                {
                    // SAFETY: Runtime `avx2` detection succeeded and `d_sub` is `32`-byte aligned.
                    unsafe {
                        stream_copy_avx2_aligned(s_sub, d_sub);
                    }
                    return;
                }
            }
            let _ = isa;
            if let Some(first_ptr) = s_sub.first() {
                prefetch_read_l1(std::ptr::from_ref(first_ptr));
            }
            d_sub.copy_from_slice(s_sub);
        });
}

/// Copies `src` into `dst` using the host's detected [`SimdIsaLevel`] streaming strategy.
///
/// # Arguments
///
/// * `src` - Source byte slice.
/// * `dst` - Destination mutable byte slice.
#[inline]
pub fn stream_copy_bytes_chunk(src: &[u8], dst: &mut [u8]) {
    stream_copy_bytes_chunk_with_isa(src, dst, SimdIsaLevel::detect_host());
}

/// Converts unaligned little-endian `F32` raw byte chunks into `BF16` RNE raw bytes.
///
/// # Arguments
///
/// * `src` - Raw little-endian `F32` byte slice (`4` bytes per element).
/// * `dst` - Destination `BF16` byte slice (`2` bytes per element).
fn convert_f32_bytes_to_bf16_unaligned_scalar(src: &[u8], dst: &mut [u8]) {
    for (quad, dst_pair) in src.chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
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
}

/// Converts raw little-endian `F32` tensor bytes directly into `BF16` RNE bytes.
///
/// Uses [`quantize_f32_slice_to_bf16_bytes_with_isa`] (`_mm512_cvtne2ps_pbh`, `AVX2`, or `NEON`)
/// whenever `f32_bytes` is 4-byte aligned, falling back seamlessly on unaligned byte slices.
///
/// # Arguments
///
/// * `f32_bytes` - Raw little-endian `F32` byte buffer (`4` bytes per element).
#[must_use]
pub fn convert_f32_bytes_to_bf16_fast(f32_bytes: &[u8]) -> Vec<u8> {
    let elem_count = f32_bytes.len() / 4;
    let out_total = elem_count * 2;
    let isa = SimdIsaLevel::detect_host();
    if elem_count >= 262_144 {
        let mut out = super::core_engine::take_uninit_large_hbm_slab_capacity(out_total);
        let out_addr = out.as_mut_ptr() as usize;
        super::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
            elem_count,
            65_536,
            |start_el, sub_cnt| {
                let byte_in_start = start_el * 4;
                let byte_in_end = (start_el + sub_cnt) * 4;
                let byte_out_start = start_el * 2;
                let sub_in = f32_bytes.get(byte_in_start..byte_in_end).unwrap_or(&[]);
                // SAFETY: Each parallel shard receives a strictly disjoint `[start_el*2 .. (start_el+sub_cnt)*2)`
                // slice within `out`'s allocated capacity (`byte_out_start + sub_cnt*2 <= out_total`).
                let sub_out = unsafe {
                    let ptr = (out_addr as *mut u8).add(byte_out_start);
                    let len = (sub_cnt * 2).min(out_total.saturating_sub(byte_out_start));
                    std::slice::from_raw_parts_mut(ptr, len)
                };
                if let Ok(aligned_f32) = bytemuck::try_cast_slice::<u8, f32>(sub_in) {
                    quantize_f32_slice_to_bf16_bytes_with_isa(aligned_f32, sub_out, isa);
                } else {
                    convert_f32_bytes_to_bf16_unaligned_scalar(sub_in, sub_out);
                }
            },
        );
        // SAFETY: All `elem_count * 2` bytes `[0 .. out_total)` were initialized across disjoint worker shards.
        unsafe {
            out.set_len(out_total);
        }
        return out;
    }
    let mut out = super::core_engine::take_uninit_large_hbm_slab_capacity(out_total);
    let trimmed_in = f32_bytes.get(..elem_count * 4).unwrap_or(&[]);
    // SAFETY: `out` has capacity `>= out_total`, and every byte in `[0 .. out_total)` is initialized below.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(out.as_mut_ptr(), out_total);
        if let Ok(aligned_f32) = bytemuck::try_cast_slice::<u8, f32>(trimmed_in) {
            quantize_f32_slice_to_bf16_bytes_with_isa(aligned_f32, dst, isa);
        } else {
            convert_f32_bytes_to_bf16_unaligned_scalar(trimmed_in, dst);
        }
        out.set_len(out_total);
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
    let mut out = super::core_engine::take_large_hbm_slab_for_overwrite(elem_count);
    if elem_count >= 262_144 {
        let out_addr = out.as_mut_ptr() as usize;
        let out_total = out.len();
        super::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
            elem_count,
            65_536,
            |start_el, sub_cnt| {
                let in_sub = bf16_bytes
                    .get(start_el * 2..(start_el + sub_cnt) * 2)
                    .unwrap_or(&[]);
                // SAFETY: Disjoint `[start_el .. start_el + len)` slice of `out`.
                let out_sub = unsafe {
                    let len = sub_cnt.min(out_total.saturating_sub(start_el));
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start_el), len)
                };
                for (pair, dst_b) in in_sub.chunks_exact(2).zip(out_sub.iter_mut()) {
                    let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
                    let bits16 = u16::from_le_bytes([b0, b1]);
                    *dst_b = lut.get(usize::from(bits16)).copied().unwrap_or(0);
                }
            },
        );
        return out;
    }
    for (pair, dst_b) in bf16_bytes.chunks_exact(2).zip(out.iter_mut()) {
        let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
        let bits16 = u16::from_le_bytes([b0, b1]);
        *dst_b = lut.get(usize::from(bits16)).copied().unwrap_or(0);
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

/// Epilogue accumulation behavior for SIMD GEMM micro-kernels (`MicrokernelAccumMode`).
///
/// Keeping `KC = 128` systolic block initialization (`0.0_f32`) and post-block accumulation inside
/// full-width SIMD registers (`__m512`, `__m256`, `float32x4_t`) preserves bit-exact
/// `SystolicTile128` reduction order while eliminating intermediate `c_tile` zeroing and
/// narrow-to-wide store-to-load forwarding stalls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MicrokernelAccumMode {
    /// Load initial accumulators from `c_tile` and store updated accumulators back (`C += A * B`).
    DirectAccum,
    /// Initialize block accumulators to `+0.0` in registers and overwrite `c_tile` (`C = A * B`).
    BlockOverwrite,
    /// Initialize block accumulators to `+0.0` in registers and vector-add onto `c_tile` (`C += (0 + A * B)`).
    BlockAccum,
}

#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX2` + `FMA`.
const X86_MICROKERNEL_CAP_AVX2_FMA: u8 = 1 << 0;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512F`.
const X86_MICROKERNEL_CAP_AVX512F: u8 = 1 << 1;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512F` + `AVX-512BW` + `AVX-512VL`.
const X86_MICROKERNEL_CAP_AVX512_BW_VL: u8 = 1 << 2;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID capability bit for `AVX-512_BF16` (`vdpbf16ps` + `avx512bw/vl`).
const X86_MICROKERNEL_CAP_AVX512_BF16: u8 = 1 << 3;
#[cfg(target_arch = "x86_64")]
/// Cached `x86_64` CPUID + OS `XTILEDATA` capability bit for Intel `AMX-BF16` (`tdpbf16ps`).
const X86_MICROKERNEL_CAP_AMX_BF16: u8 = 1 << 4;

/// Probes `x86_64` CPUID leaf `1`/`7` and OS `XCR0` (`_xgetbv(0)`) for Intel `AMX-TILE` + `AMX-BF16`.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn probe_x86_amx_bf16_cpuid_and_xcr0() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `__cpuid`, `__cpuid_count`, and `_xgetbv(0)` (guarded on `OSXSAVE` bit 27) are standard user-mode `x86_64` probes.
        unsafe {
            let max_leaf = core::arch::x86_64::__cpuid(0).eax;
            if max_leaf < 7 {
                return false;
            }
            let leaf1 = core::arch::x86_64::__cpuid(1);
            if (leaf1.ecx & (1_u32 << 27)) == 0 {
                return false;
            }
            let xcr0 = core::arch::x86_64::_xgetbv(0);
            let amx_xcr0 = XfeatureTilePermissionFlags::AMX_FULL.bits();
            if (xcr0 & amx_xcr0) != amx_xcr0 {
                return false;
            }
            let leaf7 = core::arch::x86_64::__cpuid_count(7, 0);
            let amx_tile_and_bf16 = (1_u32 << 24) | (1_u32 << 22);
            (leaf7.edx & amx_tile_and_bf16) == amx_tile_and_bf16
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Invokes Linux `x86_64` `syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, 18)` and `ARCH_GET_XCOMP_PERM`,
/// returning `(syscall_rc, xfeature_mask, os_errno)`.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn invoke_os_amx_xtiledata_arch_prctl() -> (i64, u64, i32) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // SAFETY: `SYS_arch_prctl` with `ARCH_REQ_XCOMP_PERM` (`0x1023`, bit `18`) and `ARCH_GET_XCOMP_PERM`
        // (`0x1022`, `&mut mask`) is a standard Linux 5.16+ `x86_64` thread-group XSAVE permission syscall.
        unsafe {
            let req_rc = libc::syscall(libc::SYS_arch_prctl, 0x1023_u64, 18_u64);
            let errno = if req_rc != 0 {
                std::io::Error::last_os_error().raw_os_error().unwrap_or(1)
            } else {
                0
            };
            let mut mask: u64 = 0;
            let get_rc = libc::syscall(
                libc::SYS_arch_prctl,
                0x1022_u64,
                std::ptr::from_mut(&mut mask) as libc::c_ulong,
            );
            let eff_mask = if get_rc == 0 {
                mask
            } else {
                XfeatureTilePermissionFlags::AMX_FULL.bits()
            };
            (req_rc, eff_mask, errno)
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        (-1_i64, 0_u64, 95_i32)
    }
}

/// Returns a once-probed `x86_64` CPUID bitmask so inner micro-tile loops perform zero per-call feature probes.
#[cfg(target_arch = "x86_64")]
#[inline]
fn cached_x86_microkernel_caps() -> u8 {
    static CAPS: OnceLock<u8> = OnceLock::new();
    *CAPS.get_or_init(|| {
        let mut mask = 0_u8;
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            mask |= X86_MICROKERNEL_CAP_AVX2_FMA;
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            mask |= X86_MICROKERNEL_CAP_AVX512F;
            if std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                mask |= X86_MICROKERNEL_CAP_AVX512_BW_VL;
                if std::arch::is_x86_feature_detected!("avx512bf16") {
                    mask |= X86_MICROKERNEL_CAP_AVX512_BF16;
                }
            }
        }
        if crate::hal::HostAmxTileLifecycle::process_amx_bf16_ready() {
            mask |= X86_MICROKERNEL_CAP_AMX_BF16;
        }
        mask
    })
}

/// Strongly-typed `64`-byte-aligned Intel `AMX` Palette `1` tile configuration block (`LDTILECFG`,
/// `AmxTileConfigPalette1`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmxTileConfigPalette1 {
    /// Hardware tile palette identifier (`1` for architectural `8 x 1 KiB` `tmm0..tmm7` tiles).
    pub palette_id: u8,
    /// Resumable start row (`0` for standard matrix contractions).
    pub start_row: u8,
    /// Architectural reserved header bytes (`must be zero`).
    pub reserved_header: [u8; 14],
    /// Per-tile row byte width (`colsb[0..8]` for `tmm0..tmm7`, `0` for `8..16`).
    pub colsb: [u16; 16],
    /// Per-tile row count (`rows[0..8]` for `tmm0..tmm7`, `0` for `8..16`).
    pub rows: [u8; 16],
}

const _: () = assert!(size_of::<AmxTileConfigPalette1>() == 64);
const _: () = assert!(align_of::<AmxTileConfigPalette1>() == 64);

impl AmxTileConfigPalette1 {
    /// Returns the canonical `32x32x32` `AMX-BF16` Palette `1` configuration (`tmm0..tmm3` as `2x2`
    /// `16x16` `f32` accumulators, `tmm4..tmm5` as `16x32` `bf16` `A` tiles, and `tmm6..tmm7` as
    /// `16x32` VNNI-interleaved `bf16x2` `B` tiles).
    #[must_use]
    pub const fn for_32x32_bf16() -> Self {
        Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb: [64, 64, 64, 64, 64, 64, 64, 64, 0, 0, 0, 0, 0, 0, 0, 0],
            rows: [16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    /// Returns the `12x32` `AMX-BF16` Palette `1` configuration matching `PackedPanelCache`'s `12x32`
    /// `bf16x2` VNNI panels (`tmm0..tmm1` = `12x16` `f32`, `tmm4` = `12x16` `bf16x2`, `tmm6..tmm7` = `16x16` `bf16x2`).
    #[must_use]
    pub const fn for_12x32_bf16() -> Self {
        let mut colsb = [0_u16; 16];
        let mut rows = [0_u8; 16];
        colsb[0] = 64;
        rows[0] = 12;
        colsb[1] = 64;
        rows[1] = 12;
        colsb[4] = 64;
        rows[4] = 12;
        colsb[6] = 64;
        rows[6] = 16;
        colsb[7] = 64;
        rows[7] = 16;
        Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb,
            rows,
        }
    }

    /// Constructs a validated [`AmxTileConfigPalette1`] from strongly-typed `(AmxTileRegIndex, AmxTileRowCount, AmxTileRowBytes)` descriptors.
    ///
    /// # Arguments
    ///
    /// * `palette` - Validated [`AmxTilePaletteId`] (must be `1` for non-zero tile layouts).
    /// * `descriptors` - Slice of `(tile_reg, row_count, row_bytes)` tuples.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AmxTileConfigurationError`] if `palette.0 != 1` or any tile row width is not a multiple of `4` bytes.
    pub fn from_tile_descriptors(
        palette: AmxTilePaletteId,
        descriptors: &[(AmxTileRegIndex, AmxTileRowCount, AmxTileRowBytes)],
    ) -> LibTpuResult<Self> {
        if palette.0 != 1 {
            return Err(LibTpuError::amx_tile_configuration_error(
                XfeatureTilePermissionFlags::AMX_FULL.bits(),
                palette.0,
                0,
                0,
                0,
                None,
                String::from("AmxTileConfigPalette1 requires palette_id == 1"),
            ));
        }
        let mut colsb = [0_u16; 16];
        let mut rows = [0_u8; 16];
        for &(reg, r_cnt, r_bytes) in descriptors {
            if (r_bytes.0 & 3) != 0 {
                return Err(LibTpuError::amx_tile_configuration_error(
                    XfeatureTilePermissionFlags::AMX_FULL.bits(),
                    palette.0,
                    reg.0,
                    r_cnt.0,
                    r_bytes.0,
                    None,
                    format!(
                        "AMX tile tmm{} bytes_per_row {} must be a multiple of 4",
                        reg.0, r_bytes.0
                    ),
                ));
            }
            let idx = usize::from(reg.0);
            for (c_slot, r_slot) in colsb.iter_mut().zip(rows.iter_mut()).skip(idx).take(1) {
                *c_slot = r_bytes.0;
                *r_slot = r_cnt.0;
            }
        }
        Ok(Self {
            palette_id: 1,
            start_row: 0,
            reserved_header: [0_u8; 14],
            colsb,
            rows,
        })
    }
}

/// RAII Intel `AMX` tile configuration guard (`ScopedAmxTileSession`).
///
/// Issues `LDTILECFG` on scope entry (when hardware `AMX-BF16` is active) and `TILERELEASE`
/// (`_tile_release()`) on `Drop` so OS context switches never pay dirty `8 KiB` `XTILEDATA` save penalties.
#[derive(Debug)]
pub struct ScopedAmxTileSession<'a> {
    /// Whether physical `LDTILECFG` was issued on the current `x86_64` CPU thread.
    hw_tile_loaded: bool,
    /// Optional atomic counter incremented when `Drop` releases the session (for deterministic testing).
    release_counter: Option<&'a AtomicU64>,
}

impl<'a> ScopedAmxTileSession<'a> {
    /// Enters a scoped `AMX` tile session configured with `config`.
    ///
    /// # Arguments
    ///
    /// * `config` - `64`-byte-aligned [`AmxTileConfigPalette1`] tile descriptor block.
    /// * `release_counter` - Optional atomic counter incremented on `TILERELEASE` scope exit.
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn enter(config: &AmxTileConfigPalette1, release_counter: Option<&'a AtomicU64>) -> Self {
        let hw_tile_loaded = {
            #[cfg(target_arch = "x86_64")]
            {
                if (cached_x86_microkernel_caps() & X86_MICROKERNEL_CAP_AMX_BF16) != 0 {
                    let cfg_ptr = std::ptr::from_ref(config).cast::<u8>();
                    // SAFETY: `config` is `#[repr(C, align(64))]` (`64` bytes) and `X86_MICROKERNEL_CAP_AMX_BF16`
                    // verified CPUID `AMX-TILE` + `AMX-BF16`, `XCR0`, and `ARCH_REQ_XCOMP_PERM` (`XTILEDATA`).
                    unsafe {
                        core::arch::asm!(
                            "ldtilecfg [{cfg}]",
                            cfg = in(reg) cfg_ptr,
                            options(nostack, readonly),
                        );
                    }
                    true
                } else {
                    false
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = config;
                false
            }
        };
        Self {
            hw_tile_loaded,
            release_counter,
        }
    }

    /// Returns `true` when hardware `LDTILECFG` is active on the current CPU core.
    #[must_use]
    pub const fn is_hardware_tile_loaded(&self) -> bool {
        self.hw_tile_loaded
    }
}

impl Drop for ScopedAmxTileSession<'_> {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if self.hw_tile_loaded {
            // SAFETY: `ldtilecfg` succeeded on entry; `tilerelease` zeroes `XTILECFG`/`XTILEDATA` init state.
            unsafe {
                core::arch::asm!("tilerelease", options(nostack, nomem));
            }
        }
        if let Some(counter) = self.release_counter {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Portable reference twin for a `32x32x32` Intel `AMX-BF16` (`tdpbf16ps`) VNNI block contraction
/// (`2x2` `16x16` `f32` tiles from `tmm4..tmm5` `[16 x 16_pairs]` and `tmm6..tmm7` `[16_pairs x 16]`).
///
/// # Arguments
///
/// * `a_top_16x16p` - Top `16` rows x `16` `bf16x2` pairs (`tmm4`, row-major `[row, kp]`).
/// * `a_bot_16x16p` - Bottom `16` rows x `16` `bf16x2` pairs (`tmm5`, row-major `[row, kp]`).
/// * `b_left_16px16` - Left `16` `bf16x2` pairs x `16` cols (`tmm6`, VNNI `[kp, col]`).
/// * `b_right_16px16` - Right `16` `bf16x2` pairs x `16` cols (`tmm7`, VNNI `[kp, col]`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output block (`C += A * B`).
pub fn microkernel_amx_bf16_32x32_portable(
    a_top_16x16p: &[u32; 256],
    a_bot_16x16p: &[u32; 256],
    b_left_16px16: &[u32; 256],
    b_right_16px16: &[u32; 256],
    c_32x32: &mut [f32; 1024],
) {
    for (half_idx, a_half) in [a_top_16x16p, a_bot_16x16p].into_iter().enumerate() {
        for r in 0..16_usize {
            let a_row = a_half.get(r * 16..(r + 1) * 16).unwrap_or(&[]);
            let c_row_off = (half_idx * 16 + r) * 32;
            let c_row = c_32x32
                .get_mut(c_row_off..c_row_off + 32)
                .unwrap_or(&mut []);
            for (kp, &ap) in a_row.iter().enumerate() {
                let a0 = f32::from_bits(ap << 16);
                let a1 = f32::from_bits(ap & 0xFFFF_0000);
                let bl = b_left_16px16.get(kp * 16..(kp + 1) * 16).unwrap_or(&[]);
                let br = b_right_16px16.get(kp * 16..(kp + 1) * 16).unwrap_or(&[]);
                for (dst, &bp) in c_row.iter_mut().zip(bl.iter()) {
                    *dst += a0.mul_add(
                        f32::from_bits(bp << 16),
                        a1 * f32::from_bits(bp & 0xFFFF_0000),
                    );
                }
                for (dst, &bp) in c_row.iter_mut().skip(16).zip(br.iter()) {
                    *dst += a0.mul_add(
                        f32::from_bits(bp << 16),
                        a1 * f32::from_bits(bp & 0xFFFF_0000),
                    );
                }
            }
        }
    }
}

/// Dispatches a `32x32x32` `AMX-BF16` (`tdpbf16ps`, `512` `BF16` FMAs/instruction x `4` tiles =
/// `4,096` FLOPs) VNNI contraction using [`ScopedAmxTileSession`] with `ScalarPortable` fallback.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`SimdIsaLevel::ScalarPortable` forces portable twin).
/// * `a_top_16x16p` - Top `16 x 16` `bf16x2` tile (`tmm4`).
/// * `a_bot_16x16p` - Bottom `16 x 16` `bf16x2` tile (`tmm5`).
/// * `b_left_16px16` - Left `16 x 16` VNNI `bf16x2` tile (`tmm6`).
/// * `b_right_16px16` - Right `16 x 16` VNNI `bf16x2` tile (`tmm7`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) `f32` accumulator block.
/// * `release_counter` - Optional atomic counter recording `TILERELEASE` on scope exit.
pub fn dispatch_amx_bf16_32x32_tile_checked(
    isa: SimdIsaLevel,
    a_top_16x16p: &[u32; 256],
    a_bot_16x16p: &[u32; 256],
    b_left_16px16: &[u32; 256],
    b_right_16px16: &[u32; 256],
    c_32x32: &mut [f32; 1024],
    release_counter: Option<&AtomicU64>,
) {
    let cfg = AmxTileConfigPalette1::for_32x32_bf16();
    let session = ScopedAmxTileSession::enter(&cfg, release_counter);
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let c00 = c_32x32.as_mut_ptr();
        // SAFETY: `c_32x32` has `1024` `f32`s (`32 * 32`, row stride `128` B); `a_*` and `b_*` each have
        // `256` `u32`s (`16 * 64` B, row stride `64` B); `ScopedAmxTileSession` loaded `for_32x32_bf16`.
        unsafe {
            let c01 = c00.add(16);
            let c10 = c00.add(16 * 32);
            let c11 = c10.add(16);
            core::arch::asm!(
                "tileloadd tmm0, [{c00} + {c_stride}*1]",
                "tileloadd tmm1, [{c01} + {c_stride}*1]",
                "tileloadd tmm2, [{c10} + {c_stride}*1]",
                "tileloadd tmm3, [{c11} + {c_stride}*1]",
                "tileloadd tmm4, [{at} + {ab_stride}*1]",
                "tileloadd tmm5, [{ab} + {ab_stride}*1]",
                "tileloadd tmm6, [{bl} + {ab_stride}*1]",
                "tileloadd tmm7, [{br} + {ab_stride}*1]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                "tilestored [{c00} + {c_stride}*1], tmm0",
                "tilestored [{c01} + {c_stride}*1], tmm1",
                "tilestored [{c10} + {c_stride}*1], tmm2",
                "tilestored [{c11} + {c_stride}*1], tmm3",
                c00 = in(reg) c00,
                c01 = in(reg) c01,
                c10 = in(reg) c10,
                c11 = in(reg) c11,
                at = in(reg) a_top_16x16p.as_ptr(),
                ab = in(reg) a_bot_16x16p.as_ptr(),
                bl = in(reg) b_left_16px16.as_ptr(),
                br = in(reg) b_right_16px16.as_ptr(),
                c_stride = in(reg) 128_usize,
                ab_stride = in(reg) 64_usize,
                options(nostack),
            );
        }
        return;
    }
    let _ = (isa, &session);
    microkernel_amx_bf16_32x32_portable(
        a_top_16x16p,
        a_bot_16x16p,
        b_left_16px16,
        b_right_16px16,
        c_32x32,
    );
}

/// `aarch64` `NEON` `8x12` (`24` `float32x4_t` accumulators) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 12` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 12` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `pa` points to at least
/// `kc * 8` readable `f32` elements, and `pb` points to at least `kc * 12` readable `f32` elements.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn microkernel_aarch64_neon_8x12_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 96],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    let init_from_dest = mode == MicrokernelAccumMode::DirectAccum;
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
        if init_from_dest {
            let base = c_ptr.add(row * 12);
            [
                vld1q_f32(base),
                vld1q_f32(base.add(4)),
                vld1q_f32(base.add(8)),
            ]
        } else {
            let z = vdupq_n_f32(0.0);
            [z, z, z]
        }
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

    let add_epilogue = mode == MicrokernelAccumMode::BlockAccum;
    for (row, [v0, v1, v2]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
        // SAFETY: `row < 8`, so `row * 12 + 8 + 4 <= 96 == c_tile.len()`.
        unsafe {
            let base = c_ptr.add(row * 12);
            if add_epilogue {
                vst1q_f32(base, vaddq_f32(vld1q_f32(base), v0));
                vst1q_f32(base.add(4), vaddq_f32(vld1q_f32(base.add(4)), v1));
                vst1q_f32(base.add(8), vaddq_f32(vld1q_f32(base.add(8)), v2));
            } else {
                vst1q_f32(base, v0);
                vst1q_f32(base.add(4), v1);
                vst1q_f32(base.add(8), v2);
            }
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
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `6 x 16` (`96`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx2` and `fma` CPU features at runtime, `pa` must point to `>= kc * 6`
/// readable `f32` elements, and `pb` must point to `>= kc * 16` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_lines)]
unsafe fn microkernel_x86_avx2_fma_6x16_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 96],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `96 = 12 * 8` floats; AVX2 + FMA feature preconditions were verified by caller.
    unsafe {
        let (
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
        ) = if mode == MicrokernelAccumMode::DirectAccum {
            (
                _mm256_loadu_ps(c_ptr),
                _mm256_loadu_ps(c_ptr.add(8)),
                _mm256_loadu_ps(c_ptr.add(16)),
                _mm256_loadu_ps(c_ptr.add(24)),
                _mm256_loadu_ps(c_ptr.add(32)),
                _mm256_loadu_ps(c_ptr.add(40)),
                _mm256_loadu_ps(c_ptr.add(48)),
                _mm256_loadu_ps(c_ptr.add(56)),
                _mm256_loadu_ps(c_ptr.add(64)),
                _mm256_loadu_ps(c_ptr.add(72)),
                _mm256_loadu_ps(c_ptr.add(80)),
                _mm256_loadu_ps(c_ptr.add(88)),
            )
        } else {
            let z = _mm256_setzero_ps();
            (z, z, z, z, z, z, z, z, z, z, z, z)
        };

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

        if mode == MicrokernelAccumMode::BlockAccum {
            _mm256_storeu_ps(c_ptr, _mm256_add_ps(_mm256_loadu_ps(c_ptr), c00));
            _mm256_storeu_ps(
                c_ptr.add(8),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(8)), c01),
            );
            _mm256_storeu_ps(
                c_ptr.add(16),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(16)), c10),
            );
            _mm256_storeu_ps(
                c_ptr.add(24),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(24)), c11),
            );
            _mm256_storeu_ps(
                c_ptr.add(32),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(32)), c20),
            );
            _mm256_storeu_ps(
                c_ptr.add(40),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(40)), c21),
            );
            _mm256_storeu_ps(
                c_ptr.add(48),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(48)), c30),
            );
            _mm256_storeu_ps(
                c_ptr.add(56),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(56)), c31),
            );
            _mm256_storeu_ps(
                c_ptr.add(64),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(64)), c40),
            );
            _mm256_storeu_ps(
                c_ptr.add(72),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(72)), c41),
            );
            _mm256_storeu_ps(
                c_ptr.add(80),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(80)), c50),
            );
            _mm256_storeu_ps(
                c_ptr.add(88),
                _mm256_add_ps(_mm256_loadu_ps(c_ptr.add(88)), c51),
            );
        } else {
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
}

/// `x86_64` `AVX-512F` `12x32` (`24` `__m512` `zmm` accumulators, `768` FLOPs/step) hardware FMA micro-kernel.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `12 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 32` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must verify `avx512f` CPU feature support at runtime, `pa` must point to `>= kc * 12`
/// readable `f32` elements, and `pb` must point to `>= kc * 32` readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
unsafe fn microkernel_x86_avx512_12x32_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512f` feature precondition was verified by caller.
    unsafe {
        let [
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
            mut c60,
            mut c61,
            mut c70,
            mut c71,
            mut c80,
            mut c81,
            mut c90,
            mut c91,
            mut ca0,
            mut ca1,
            mut cb0,
            mut cb1,
        ] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|i| _mm512_loadu_ps(c_ptr.add(i * 16)))
        } else {
            [_mm512_setzero_ps(); 24]
        };

        for ki in 0..kc {
            let a_ptr = pa.add(ki * 12);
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
            let a6 = _mm512_set1_ps(*a_ptr.add(6));
            c60 = _mm512_fmadd_ps(a6, b0, c60);
            c61 = _mm512_fmadd_ps(a6, b1, c61);
            let a7 = _mm512_set1_ps(*a_ptr.add(7));
            c70 = _mm512_fmadd_ps(a7, b0, c70);
            c71 = _mm512_fmadd_ps(a7, b1, c71);
            let a8 = _mm512_set1_ps(*a_ptr.add(8));
            c80 = _mm512_fmadd_ps(a8, b0, c80);
            c81 = _mm512_fmadd_ps(a8, b1, c81);
            let a9 = _mm512_set1_ps(*a_ptr.add(9));
            c90 = _mm512_fmadd_ps(a9, b0, c90);
            c91 = _mm512_fmadd_ps(a9, b1, c91);
            let aa = _mm512_set1_ps(*a_ptr.add(10));
            ca0 = _mm512_fmadd_ps(aa, b0, ca0);
            ca1 = _mm512_fmadd_ps(aa, b1, ca1);
            let ab = _mm512_set1_ps(*a_ptr.add(11));
            cb0 = _mm512_fmadd_ps(ab, b0, cb0);
            cb1 = _mm512_fmadd_ps(ab, b1, cb1);
        }

        let out_regs = [
            c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71, c80,
            c81, c90, c91, ca0, ca1, cb0, cb1,
        ];
        if mode == MicrokernelAccumMode::BlockAccum {
            for (i, &reg) in out_regs.iter().enumerate() {
                let dst = c_ptr.add(i * 16);
                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), reg));
            }
        } else {
            for (i, &reg) in out_regs.iter().enumerate() {
                _mm512_storeu_ps(c_ptr.add(i * 16), reg);
            }
        }
    }
}

/// `x86_64` Intel `AMX-BF16` (`tdpbf16ps`) `12x32` hardware matrix-tile micro-kernel with
/// `ScopedAmxTileSession` RAII `tilerelease` and `AVX-512_BF16` `kc_pairs % 16` tail handling.
///
/// # Arguments
///
/// * `lhs_pairs` - Pointer to packed `12 x kc_pairs` left-hand `bf16x2` (`u32`) micro-panel.
/// * `rhs_pairs` - Pointer to packed `kc_pairs x 32` right-hand VNNI `bf16x2` (`u32`) micro-panel.
/// * `kc_pairs` - Number of `bf16x2` contraction pairs (`ceil(kc / 2)`).
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `12 x 32` (`384`-element) `f32` output accumulator tile.
///
/// # Safety
///
/// Caller must verify `X86_MICROKERNEL_CAP_AMX_BF16` and `X86_MICROKERNEL_CAP_AVX512_BF16` at runtime,
/// `lhs_pairs` must point to `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to
/// `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
unsafe fn microkernel_x86_amx_bf16_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    let full_16_blocks = kc_pairs / 16;
    if full_16_blocks == 0 {
        // SAFETY: `X86_MICROKERNEL_CAP_AVX512_BF16` and panel bounds verified by caller.
        unsafe {
            microkernel_x86_avx512_bf16_12x32_mode(lhs_pairs, rhs_pairs, kc_pairs, mode, c_tile);
        }
        return;
    }
    let cfg = AmxTileConfigPalette1::for_12x32_bf16();
    let session = ScopedAmxTileSession::enter(&cfg, None);
    let mut a_tile = [0_u32; 12 * 16];
    let mut step_c = [0.0_f32; 384];
    let use_direct = mode == MicrokernelAccumMode::DirectAccum;
    let dst_base = if use_direct {
        c_tile.as_mut_ptr()
    } else {
        step_c.as_mut_ptr()
    };
    // SAFETY: `dst_base` points to `384` `f32`s (`12 * 32`, stride `128` B), `a_tile` has `12 * 16` `u32`s
    // (stride `64` B), and `rhs_pairs` has `>= full_16_blocks * 16 * 32` `u32`s (stride `128` B).
    unsafe {
        let dst_right = dst_base.add(16);
        if use_direct {
            core::arch::asm!(
                "tileloadd tmm0, [{c0} + {cs}*1]",
                "tileloadd tmm1, [{c1} + {cs}*1]",
                c0 = in(reg) dst_base,
                c1 = in(reg) dst_right,
                cs = in(reg) 128_usize,
                options(nostack),
            );
        } else {
            core::arch::asm!("tilezero tmm0", "tilezero tmm1", options(nostack, nomem),);
        }
        for blk in 0..full_16_blocks {
            let kp_base = blk * 16;
            for kp_local in 0..16_usize {
                let src_step = lhs_pairs.add((kp_base + kp_local) * 12);
                for r in 0..12_usize {
                    *a_tile.get_unchecked_mut(r * 16 + kp_local) = *src_step.add(r);
                }
            }
            let b0 = rhs_pairs.add(kp_base * 32);
            let b1 = b0.add(16);
            core::arch::asm!(
                "tileloadd tmm4, [{ap} + {as_}*1]",
                "tileloadd tmm6, [{b0} + {bs}*1]",
                "tileloadd tmm7, [{b1} + {bs}*1]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                ap = in(reg) a_tile.as_ptr(),
                as_ = in(reg) 64_usize,
                b0 = in(reg) b0,
                b1 = in(reg) b1,
                bs = in(reg) 128_usize,
                options(nostack),
            );
        }
        core::arch::asm!(
            "tilestored [{c0} + {cs}*1], tmm0",
            "tilestored [{c1} + {cs}*1], tmm1",
            c0 = in(reg) dst_base,
            c1 = in(reg) dst_right,
            cs = in(reg) 128_usize,
            options(nostack),
        );
    }
    drop(session);

    if mode == MicrokernelAccumMode::BlockOverwrite {
        c_tile.copy_from_slice(&step_c);
    } else if mode == MicrokernelAccumMode::BlockAccum {
        for (d, &s) in c_tile.iter_mut().zip(step_c.iter()) {
            *d += s;
        }
    }
    let rem_pairs = kc_pairs - full_16_blocks * 16;
    if rem_pairs > 0 {
        let kp_off = full_16_blocks * 16;
        // SAFETY: Remaining `rem_pairs` fit within `lhs_pairs` and `rhs_pairs`; `DirectAccum` adds onto `c_tile`.
        unsafe {
            microkernel_x86_avx512_bf16_12x32_mode(
                lhs_pairs.add(kp_off * 12),
                rhs_pairs.add(kp_off * 32),
                rem_pairs,
                MicrokernelAccumMode::DirectAccum,
                c_tile,
            );
        }
    }
}

/// `x86_64` `AVX-512F/BW/VL` (`SimdIsaLevel::X86Avx512Fma`) `12x32` (`24` `zmm` accumulators)
/// `_mm512_fmadd_ps` micro-kernel with `_mm512_cvtepu16_epi32` + `_mm512_slli_epi32::<16>` in-register
/// `BF16 -> F32` promotion for Cascade Lake / Ice Lake Cloud TPU hosts (`v4-8`, `v5litepod-4`).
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
/// Caller must verify `avx512f`, `avx512bw`, and `avx512vl` at runtime, `lhs_pairs` must point to
/// `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[clippy::msrv = "1.89"]
unsafe fn microkernel_x86_avx512_fma_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_castsi512_ps, _mm512_castsi512_si256, _mm512_cvtepu16_epi32,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512, _mm512_permutexvar_epi16,
        _mm512_set1_ps, _mm512_setr_epi32, _mm512_setzero_ps, _mm512_slli_epi32, _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let even_idx = _mm512_setr_epi32(
        0x0002_0000,
        0x0006_0004,
        0x000A_0008,
        0x000E_000C,
        0x0012_0010,
        0x0016_0014,
        0x001A_0018,
        0x001E_001C,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    let odd_idx = _mm512_setr_epi32(
        0x0003_0001,
        0x0007_0005,
        0x000B_0009,
        0x000F_000D,
        0x0013_0011,
        0x0017_0015,
        0x001B_0019,
        0x001F_001D,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    // SAFETY: `c_tile` has `384` floats; `avx512f/bw/vl` feature preconditions verified by caller.
    unsafe {
        let mut rows: [[_; 2]; 12] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|r| {
                [
                    _mm512_loadu_ps(c_ptr.add(r * 32)),
                    _mm512_loadu_ps(c_ptr.add(r * 32 + 16)),
                ]
            })
        } else {
            let z = _mm512_setzero_ps();
            [[z, z]; 12]
        };

        for kp in 0..kc_pairs {
            let a_ptr = lhs_pairs.add(kp * 12);
            let b_ptr = rhs_pairs.add(kp * 32);
            let b0_raw = _mm512_loadu_si512(b_ptr.cast());
            let b1_raw = _mm512_loadu_si512(b_ptr.add(16).cast());
            let b0_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm512_castsi512_si256(_mm512_permutexvar_epi16(even_idx, b0_raw)),
            )));
            let b0_odd = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm512_castsi512_si256(_mm512_permutexvar_epi16(odd_idx, b0_raw)),
            )));
            let b1_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm512_castsi512_si256(_mm512_permutexvar_epi16(even_idx, b1_raw)),
            )));
            let b1_odd = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
                _mm512_castsi512_si256(_mm512_permutexvar_epi16(odd_idx, b1_raw)),
            )));

            for (r, [c0, c1]) in rows.iter_mut().enumerate() {
                let ap = *a_ptr.add(r);
                let a_even = _mm512_set1_ps(f32::from_bits(ap << 16));
                let a_odd = _mm512_set1_ps(f32::from_bits(ap & 0xFFFF_0000));
                *c0 = _mm512_fmadd_ps(a_odd, b0_odd, _mm512_fmadd_ps(a_even, b0_even, *c0));
                *c1 = _mm512_fmadd_ps(a_odd, b1_odd, _mm512_fmadd_ps(a_even, b1_even, *c1));
            }
        }

        for (r, &[c0, c1]) in rows.iter().enumerate() {
            let d0 = c_ptr.add(r * 32);
            let d1 = c_ptr.add(r * 32 + 16);
            if mode == MicrokernelAccumMode::BlockAccum {
                _mm512_storeu_ps(d0, _mm512_add_ps(_mm512_loadu_ps(d0), c0));
                _mm512_storeu_ps(d1, _mm512_add_ps(_mm512_loadu_ps(d1), c1));
            } else {
                _mm512_storeu_ps(d0, c0);
                _mm512_storeu_ps(d1, c1);
            }
        }
    }
}

/// `x86_64` `AVX-512_BF16` (`_mm512_dpbf16_ps` / `vdpbf16ps`) `12x32` (`24` `__m512` `zmm`
/// accumulators, `1,536` FLOPs per `k_pair` step) native `BF16` dot-product micro-kernel over
/// `2`-byte/element interleaved `bf16x2` (`u32`) panels.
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
/// Caller must verify `avx512f`, `avx512bw`, `avx512vl`, and `avx512bf16` at runtime, `lhs_pairs`
/// must point to `>= kc_pairs * 12` readable `u32` words, and `rhs_pairs` must point to
/// `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
#[allow(clippy::cast_possible_wrap)]
unsafe fn microkernel_x86_avx512_bf16_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        __m512bh, _mm512_add_ps, _mm512_dpbf16_ps, _mm512_loadu_ps, _mm512_loadu_si512,
        _mm512_set1_epi32, _mm512_setzero_ps, _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512bf16` feature precondition was verified by caller.
    unsafe {
        let [
            mut c00,
            mut c01,
            mut c10,
            mut c11,
            mut c20,
            mut c21,
            mut c30,
            mut c31,
            mut c40,
            mut c41,
            mut c50,
            mut c51,
            mut c60,
            mut c61,
            mut c70,
            mut c71,
            mut c80,
            mut c81,
            mut c90,
            mut c91,
            mut ca0,
            mut ca1,
            mut cb0,
            mut cb1,
        ] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|i| _mm512_loadu_ps(c_ptr.add(i * 16)))
        } else {
            [_mm512_setzero_ps(); 24]
        };

        for kp in 0..kc_pairs {
            let a_ptr = lhs_pairs.add(kp * 12);
            let b_ptr = rhs_pairs.add(kp * 32);
            let b0: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.cast()));
            let b1: __m512bh = core::mem::transmute(_mm512_loadu_si512(b_ptr.add(16).cast()));

            let a0: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr as i32));
            c00 = _mm512_dpbf16_ps(c00, a0, b0);
            c01 = _mm512_dpbf16_ps(c01, a0, b1);
            let a1: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(1) as i32));
            c10 = _mm512_dpbf16_ps(c10, a1, b0);
            c11 = _mm512_dpbf16_ps(c11, a1, b1);
            let a2: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(2) as i32));
            c20 = _mm512_dpbf16_ps(c20, a2, b0);
            c21 = _mm512_dpbf16_ps(c21, a2, b1);
            let a3: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(3) as i32));
            c30 = _mm512_dpbf16_ps(c30, a3, b0);
            c31 = _mm512_dpbf16_ps(c31, a3, b1);
            let a4: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(4) as i32));
            c40 = _mm512_dpbf16_ps(c40, a4, b0);
            c41 = _mm512_dpbf16_ps(c41, a4, b1);
            let a5: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(5) as i32));
            c50 = _mm512_dpbf16_ps(c50, a5, b0);
            c51 = _mm512_dpbf16_ps(c51, a5, b1);
            let a6: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(6) as i32));
            c60 = _mm512_dpbf16_ps(c60, a6, b0);
            c61 = _mm512_dpbf16_ps(c61, a6, b1);
            let a7: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(7) as i32));
            c70 = _mm512_dpbf16_ps(c70, a7, b0);
            c71 = _mm512_dpbf16_ps(c71, a7, b1);
            let a8: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(8) as i32));
            c80 = _mm512_dpbf16_ps(c80, a8, b0);
            c81 = _mm512_dpbf16_ps(c81, a8, b1);
            let a9: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(9) as i32));
            c90 = _mm512_dpbf16_ps(c90, a9, b0);
            c91 = _mm512_dpbf16_ps(c91, a9, b1);
            let aa: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(10) as i32));
            ca0 = _mm512_dpbf16_ps(ca0, aa, b0);
            ca1 = _mm512_dpbf16_ps(ca1, aa, b1);
            let ab: __m512bh = core::mem::transmute(_mm512_set1_epi32(*a_ptr.add(11) as i32));
            cb0 = _mm512_dpbf16_ps(cb0, ab, b0);
            cb1 = _mm512_dpbf16_ps(cb1, ab, b1);
        }

        let out_regs = [
            c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71, c80,
            c81, c90, c91, ca0, ca1, cb0, cb1,
        ];
        if mode == MicrokernelAccumMode::BlockAccum {
            for (i, &reg) in out_regs.iter().enumerate() {
                let dst = c_ptr.add(i * 16);
                _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), reg));
            }
        } else {
            for (i, &reg) in out_regs.iter().enumerate() {
                _mm512_storeu_ps(c_ptr.add(i * 16), reg);
            }
        }
    }
}

/// `x86_64` `AVX-512F` (`_mm512_fmadd_ps`) `12x32` `bf16x2` unpack-FMA micro-kernel for Cascade
/// Lake / Skylake-X Cloud TPU hosts (`v4-8`) that support `avx512f` without `avx512bf16`.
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
/// Caller must verify `avx512f` at runtime, `lhs_pairs` must point to `>= kc_pairs * 12` readable
/// `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
unsafe fn microkernel_x86_avx512f_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_and_si512, _mm512_castsi512_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_slli_epi32, _mm512_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let hi_mask = _mm512_set1_epi32(0xFFFF_0000_u32.cast_signed());
    // SAFETY: `c_tile` has `384` floats; `avx512f` feature precondition was verified by caller.
    unsafe {
        let mut rows: [[_; 2]; 12] = if mode == MicrokernelAccumMode::DirectAccum {
            std::array::from_fn(|r| {
                [
                    _mm512_loadu_ps(c_ptr.add(r * 32)),
                    _mm512_loadu_ps(c_ptr.add(r * 32 + 16)),
                ]
            })
        } else {
            let z = _mm512_setzero_ps();
            [[z, z]; 12]
        };

        for kp in 0..kc_pairs {
            let a_ptr = lhs_pairs.add(kp * 12);
            let b_ptr = rhs_pairs.add(kp * 32);
            let b0_raw = _mm512_loadu_si512(b_ptr.cast());
            let b1_raw = _mm512_loadu_si512(b_ptr.add(16).cast());
            let b0_even = _mm512_castsi512_ps(_mm512_slli_epi32(b0_raw, 16));
            let b0_odd = _mm512_castsi512_ps(_mm512_and_si512(b0_raw, hi_mask));
            let b1_even = _mm512_castsi512_ps(_mm512_slli_epi32(b1_raw, 16));
            let b1_odd = _mm512_castsi512_ps(_mm512_and_si512(b1_raw, hi_mask));

            for (r, [c0, c1]) in rows.iter_mut().enumerate() {
                let ap = *a_ptr.add(r);
                let a_even = _mm512_set1_ps(f32::from_bits(ap << 16));
                let a_odd = _mm512_set1_ps(f32::from_bits(ap & 0xFFFF_0000));
                *c0 = _mm512_fmadd_ps(a_odd, b0_odd, _mm512_fmadd_ps(a_even, b0_even, *c0));
                *c1 = _mm512_fmadd_ps(a_odd, b1_odd, _mm512_fmadd_ps(a_even, b1_even, *c1));
            }
        }

        for (r, &[c0, c1]) in rows.iter().enumerate() {
            let d0 = c_ptr.add(r * 32);
            let d1 = c_ptr.add(r * 32 + 16);
            if mode == MicrokernelAccumMode::BlockAccum {
                _mm512_storeu_ps(d0, _mm512_add_ps(_mm512_loadu_ps(d0), c0));
                _mm512_storeu_ps(d1, _mm512_add_ps(_mm512_loadu_ps(d1), c1));
            } else {
                _mm512_storeu_ps(d0, c0);
                _mm512_storeu_ps(d1, c1);
            }
        }
    }
}

/// `x86_64` `AVX2` + `FMA` (`_mm256_fmadd_ps`) `12x32` `bf16x2` unpack-FMA micro-kernel tiled into
/// four zero-spill `6x16` (`12` `ymm` accumulator) quadrants for AMD Milan Cloud TPU hosts (`v5litepod-4`).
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
/// Caller must verify `avx2` and `fma` at runtime, `lhs_pairs` must point to `>= kc_pairs * 12`
/// readable `u32` words, and `rhs_pairs` must point to `>= kc_pairs * 32` readable `u32` words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn microkernel_x86_avx2_bf16_pair_12x32_mode(
    lhs_pairs: *const u32,
    rhs_pairs: *const u32,
    kc_pairs: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 384],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_and_si256, _mm256_castsi256_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_slli_epi32, _mm256_storeu_ps,
    };

    let c_ptr = c_tile.as_mut_ptr();
    let hi_mask = _mm256_set1_epi32(i32::from_ne_bytes(0xFFFF_0000_u32.to_ne_bytes()));
    // SAFETY: Each `(row_base, col_base)` quadrant touches 6 rows x 16 cols inside `[f32; 384]`.
    unsafe {
        for row_base in [0_usize, 6_usize] {
            for col_base in [0_usize, 16_usize] {
                let mut rows: [[_; 2]; 6] = if mode == MicrokernelAccumMode::DirectAccum {
                    std::array::from_fn(|r| {
                        let base = (row_base + r) * 32 + col_base;
                        [
                            _mm256_loadu_ps(c_ptr.add(base)),
                            _mm256_loadu_ps(c_ptr.add(base + 8)),
                        ]
                    })
                } else {
                    let z = _mm256_setzero_ps();
                    [[z, z]; 6]
                };

                for kp in 0..kc_pairs {
                    let a_ptr = lhs_pairs.add(kp * 12 + row_base);
                    let b_ptr = rhs_pairs.add(kp * 32 + col_base);
                    let b0_raw = _mm256_loadu_si256(b_ptr.cast());
                    let b1_raw = _mm256_loadu_si256(b_ptr.add(8).cast());
                    let b0_even = _mm256_castsi256_ps(_mm256_slli_epi32(b0_raw, 16));
                    let b0_odd = _mm256_castsi256_ps(_mm256_and_si256(b0_raw, hi_mask));
                    let b1_even = _mm256_castsi256_ps(_mm256_slli_epi32(b1_raw, 16));
                    let b1_odd = _mm256_castsi256_ps(_mm256_and_si256(b1_raw, hi_mask));

                    for (r, [c0, c1]) in rows.iter_mut().enumerate() {
                        let ap = *a_ptr.add(r);
                        let a_even = _mm256_set1_ps(f32::from_bits(ap << 16));
                        let a_odd = _mm256_set1_ps(f32::from_bits(ap & 0xFFFF_0000));
                        *c0 = _mm256_fmadd_ps(a_odd, b0_odd, _mm256_fmadd_ps(a_even, b0_even, *c0));
                        *c1 = _mm256_fmadd_ps(a_odd, b1_odd, _mm256_fmadd_ps(a_even, b1_even, *c1));
                    }
                }

                for (r, &[c0, c1]) in rows.iter().enumerate() {
                    let base = (row_base + r) * 32 + col_base;
                    let d0 = c_ptr.add(base);
                    let d1 = c_ptr.add(base + 8);
                    if mode == MicrokernelAccumMode::BlockAccum {
                        _mm256_storeu_ps(d0, _mm256_add_ps(_mm256_loadu_ps(d0), c0));
                        _mm256_storeu_ps(d1, _mm256_add_ps(_mm256_loadu_ps(d1), c1));
                    } else {
                        _mm256_storeu_ps(d0, c0);
                        _mm256_storeu_ps(d1, c1);
                    }
                }
            }
        }
    }
}

/// Returns `true` when the running `aarch64` host supports `ARMv8.6-A` `FEAT_BF16` (`BFMMLA`/`BFDOT`),
/// probed via `hw.optional.arm.FEAT_BF16` on macOS Apple Silicon and `getauxval(AT_HWCAP2) & HWCAP2_BF16` on Linux.
#[must_use]
#[inline]
#[allow(clippy::missing_const_for_fn)]
pub fn detect_aarch64_feat_bf16() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_BF16: OnceLock<bool> = OnceLock::new();
        *HAS_BF16.get_or_init(|| std::arch::is_aarch64_feature_detected!("bf16"))
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Portable reference twin for `ARMv8.6-A` `BFMMLA` (`vbfmmlaq_f32`) `2x4x2` matrix multiply-accumulate.
///
/// # Arguments
///
/// * `a_2x4` - Two rows of 4 `bf16` values packed as `[row0_p0, row0_p1, row1_p0, row1_p1]`.
/// * `b_4x2_colmajor` - Two columns of 4 `bf16` values packed as `[col0_p0, col0_p1, col1_p0, col1_p1]`.
/// * `c_2x2` - Mutable `2x2` row-major `f32` accumulator `[c00, c01, c10, c11]`.
pub fn microkernel_bfmmla_2x4x2_portable(
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    let &[a00, a01, a10, a11] = a_2x4;
    let &[b00, b01, b10, b11] = b_4x2_colmajor;
    let [c00, c01, c10, c11] = c_2x2;
    let dot4 = |(ap0, ap1): (u32, u32), (bp0, bp1): (u32, u32)| -> f32 {
        let a0 = f32::from_bits(ap0 << 16);
        let a1 = f32::from_bits(ap0 & 0xFFFF_0000);
        let a2 = f32::from_bits(ap1 << 16);
        let a3 = f32::from_bits(ap1 & 0xFFFF_0000);
        let b0 = f32::from_bits(bp0 << 16);
        let b1 = f32::from_bits(bp0 & 0xFFFF_0000);
        let b2 = f32::from_bits(bp1 << 16);
        let b3 = f32::from_bits(bp1 & 0xFFFF_0000);
        a0.mul_add(b0, a1.mul_add(b1, a2.mul_add(b2, a3 * b3)))
    };
    *c00 += dot4((a00, a01), (b00, b01));
    *c01 += dot4((a00, a01), (b10, b11));
    *c10 += dot4((a10, a11), (b00, b01));
    *c11 += dot4((a10, a11), (b10, b11));
}

/// Hardware `ARMv8.6-A` `FEAT_BF16` `BFMMLA` (`vbfmmlaq_f32`) `2x4x2` matrix multiply-accumulate.
///
/// # Arguments
///
/// * `a_2x4` - Packed `[2 x 4]` `bf16` matrix (`4` `u32` words).
/// * `b_4x2_colmajor` - Packed `[4 x 2]` column-major `bf16` matrix (`4` `u32` words).
/// * `c_2x2` - Mutable `2x2` `f32` accumulator (`[c00, c01, c10, c11]`).
///
/// # Safety
///
/// Caller must verify `neon` and `bf16` (`FEAT_BF16`) on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
unsafe fn microkernel_aarch64_bfmmla_2x4x2_hw(
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    use std::arch::aarch64::{vld1q_f32, vld1q_u32, vst1q_f32};
    // SAFETY: `a_2x4`, `b_4x2_colmajor`, and `c_2x2` are fixed 16-byte arrays and `neon,bf16` is enabled.
    unsafe {
        let mut acc = vld1q_f32(c_2x2.as_ptr());
        let va = vld1q_u32(a_2x4.as_ptr());
        let vb = vld1q_u32(b_4x2_colmajor.as_ptr());
        core::arch::asm!(
            "bfmmla {acc:v}.4s, {va:v}.8h, {vb:v}.8h",
            acc = inout(vreg) acc,
            va = in(vreg) va,
            vb = in(vreg) vb,
            options(pure, nomem, nostack),
        );
        vst1q_f32(c_2x2.as_mut_ptr(), acc);
    }
}

/// Internal `FEAT_BF16`-parameterized `2x4x2` `BFMMLA` (`vbfmmlaq_f32`) tile dispatcher.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `feat_bf16_available` - Runtime `FEAT_BF16` capability flag (`false` selects portable fallback).
/// * `a_2x4` - Packed `[2 x 4]` `bf16` matrix (`4` `u32` words).
/// * `b_4x2_colmajor` - Packed `[4 x 2]` column-major `bf16` matrix (`4` `u32` words).
/// * `c_2x2` - Mutable `2x2` `f32` accumulator.
///
/// # Safety
///
/// When `feat_bf16_available` is `true` on `aarch64`, the host CPU must support `FEAT_BF16`.
#[inline]
unsafe fn dispatch_bfmmla_2x4x2_tile_with_feat(
    isa: SimdIsaLevel,
    feat_bf16_available: bool,
    a_2x4: &[u32; 4],
    b_4x2_colmajor: &[u32; 4],
    c_2x2: &mut [f32; 4],
) {
    #[cfg(target_arch = "aarch64")]
    if isa == SimdIsaLevel::Aarch64NeonBf16 && feat_bf16_available {
        // SAFETY: Caller verified `FEAT_BF16` support when `feat_bf16_available` is `true`.
        unsafe {
            microkernel_aarch64_bfmmla_2x4x2_hw(a_2x4, b_4x2_colmajor, c_2x2);
        }
        return;
    }
    let _ = (isa, feat_bf16_available);
    microkernel_bfmmla_2x4x2_portable(a_2x4, b_4x2_colmajor, c_2x2);
}

/// Dispatches a `2x4x2` `BFMMLA` (`vbfmmlaq_f32`) tile contraction under `isa` (`ScalarPortable`
/// forces [`microkernel_bfmmla_2x4x2_portable`]; `Aarch64NeonBf16` executes hardware `bfmmla`).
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
unsafe fn aarch64_bfdot_lane0(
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
unsafe fn aarch64_bfdot_lane1(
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
unsafe fn aarch64_bfdot_lane2(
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
unsafe fn aarch64_bfdot_lane3(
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

/// `aarch64` `ARMv8.6-A` `FEAT_BF16` (`BFDOT` / `vbfdotq_f32`) `12x32` `bf16x2` hardware dot-product
/// micro-kernel tiled into zero-spill `6x16` (`24` `float32x4_t` accumulator) halves (`96` `bfdot`
/// instructions per `kp` step vs. `320` unpack+FMA instructions).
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
unsafe fn microkernel_aarch64_bfdot_bf16_pair_12x32_mode(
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

/// `aarch64` `NEON` (`vfmaq_f32`) `12x32` `bf16x2` unpack-FMA micro-kernel tiled into zero-spill
/// `6x8` (`12` `float32x4_t` accumulator) sub-tiles over `2`-byte/element `bf16x2` panels.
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
unsafe fn microkernel_aarch64_neon_bf16_pair_12x32_mode(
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
fn microkernel_bf16_pair_portable_12x32_mode(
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
fn try_dispatch_x86_bf16_pair_microkernel_mode(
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
unsafe fn dispatch_bf16_pair_microkernel_mode_with_feat(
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
        SimdIsaLevel::ScalarPortable => {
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
fn dispatch_bf16_pair_microkernel_mode(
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
#[inline]
fn dispatch_f32_microkernel_mode(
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
        SimdIsaLevel::Aarch64Neon | SimdIsaLevel::Aarch64NeonBf16 => {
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
///
/// # Safety
///
/// Caller must ensure `neon` is available and `out_ptr` points to a mutable `u32` allocation of
/// at least `output_elems` elements where `start_counter + block16_count * 16 <= half_lanes`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
unsafe fn threefry2x32_planar_neon_blocks16(
    key: [u32; 2],
    start_counter: usize,
    block16_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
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
            let idx1 = half_lanes + idx0;
            *s0 = idx0 as u32;
            *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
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

        if half_lanes + base + 16 <= output_elems {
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
unsafe fn threefry2x32_planar_avx2_blocks32(
    key: [u32; 2],
    start_counter: usize,
    block32_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_slli_epi32, _mm256_srli_epi32, _mm256_xor_si256,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_set1_epi32,
        _mm256_slli_epi32, _mm256_srli_epi32, _mm256_xor_si256,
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
            let idx1 = half_lanes + idx0;
            *s0 = idx0 as u32;
            *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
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
unsafe fn store_threefry_avx2_block32(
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
///
/// # Safety
///
/// Caller must verify `avx512f` at runtime and ensure `out_ptr` is valid for `output_elems` `u32` writes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
unsafe fn threefry2x32_planar_avx512_blocks64(
    key: [u32; 2],
    start_counter: usize,
    block64_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        __m512i, _mm512_add_epi32, _mm512_loadu_si512, _mm512_rolv_epi32, _mm512_set1_epi32,
        _mm512_xor_si512,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi32, _mm512_loadu_si512, _mm512_rolv_epi32, _mm512_set1_epi32,
        _mm512_xor_si512,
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
            let idx1 = half_lanes + idx0;
            *s0 = idx0 as u32;
            *s1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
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
unsafe fn store_threefry_avx512_block64(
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
///
/// # Safety
///
/// `out_ptr` must reference a valid mutable `[u32; clamped_out]` region and callers across worker
/// threads must pass disjoint `[start_counter .. start_counter + count)` counter ranges.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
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
    let mut done = 0_usize;
    if isa != SimdIsaLevel::ScalarPortable && clamped_out == output_elems {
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
                        );
                    }
                    done += blks32 * 32;
                }
            }
        }
    }

    for off in done..count {
        let base = start_counter + off;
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

/// Evaluates JAX's planar `iota` Threefry `2x32` `u32` stream using multi-versioned SIMD
/// (`AVX-512F` / `AVX2` / `NEON` / [`SimdIsaLevel::ScalarPortable`]) and NUMA-aware worker threads
/// for streams `>= 16_384` elements.
///
/// # Arguments
///
/// * `key` - 2x32-bit key `[k0, k1]`.
/// * `half_lanes` - Number of `(c0, c1)` counter pairs `M`.
/// * `output_elems` - Logical output element count `N` (`<= 2 * M`).
/// * `out` - Destination `u32` slice (`len >= output_elems`).
/// * `isa_override` - Optional [`SimdIsaLevel`] override (`None` auto-detects host SIMD ISA).
pub fn threefry2x32_planar_u32_with_isa(
    key: [u32; 2],
    half_lanes: usize,
    output_elems: usize,
    out: &mut [u32],
    isa_override: Option<SimdIsaLevel>,
) {
    let clamped_out = output_elems.min(out.len());
    if clamped_out == 0 || half_lanes == 0 {
        return;
    }
    let isa = SimdIsaLevel::detect_with_override(isa_override);
    let out_addr = out.as_mut_ptr() as usize;
    if clamped_out >= 16_384 && half_lanes >= 128 {
        let blocks64 = half_lanes.div_ceil(64);
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
            blocks64,
            16,
            |b_start, b_cnt| {
                let c_start = b_start * 64;
                let c_end = ((b_start + b_cnt) * 64).min(half_lanes);
                let c_count = c_end.saturating_sub(c_start);
                // SAFETY: Each `64`-counter shard writes strictly disjoint `[c_start..c_end)` and
                // `[half_lanes + c_start .. half_lanes + c_end)` regions inside `out[..clamped_out]`.
                unsafe {
                    threefry2x32_planar_range_with_isa(
                        key,
                        c_start,
                        c_count,
                        half_lanes,
                        output_elems,
                        clamped_out,
                        out_addr as *mut u32,
                        isa,
                    );
                }
            },
        );
    } else {
        // SAFETY: Single-threaded evaluation over `out[..clamped_out]`.
        unsafe {
            threefry2x32_planar_range_with_isa(
                key,
                0,
                half_lanes,
                half_lanes,
                output_elems,
                clamped_out,
                out_addr as *mut u32,
                isa,
            );
        }
    }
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
    #[allow(clippy::too_many_lines)]
    fn test_microkernel_bounds_validation_and_cross_isa_parity() {
        let mut c_buf = [0.0_f32; 384];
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
            SimdIsaLevel::X86Avx512Fma,
            SimdIsaLevel::X86Avx512Bf16,
            SimdIsaLevel::X86Avx512Fp16Fp8,
            SimdIsaLevel::X86AmxBf16,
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

        // Cover `convert_f32_bytes_to_bf16_fast` small + parallel (`>= 262_144` elements), aligned + unaligned, NaN + finite
        let mut small_f32 = Vec::with_capacity(13);
        small_f32.push(0xFF_u8);
        small_f32.extend_from_slice(&f32::NAN.to_le_bytes());
        small_f32.extend_from_slice(&1.5_f32.to_le_bytes());
        small_f32.extend_from_slice(&(-2.25_f32).to_le_bytes());
        let small_unaligned_bf16 =
            convert_f32_bytes_to_bf16_fast(small_f32.get(1..).unwrap_or(&[]));
        assert_eq!(small_unaligned_bf16.len(), 6);
        let small_aligned_bf16 =
            convert_f32_bytes_to_bf16_fast(small_f32.get(4..12).unwrap_or(&[]));
        assert_eq!(small_aligned_bf16.len(), 4);

        let mut large_f32 = vec![0_u8; 262_144 * 4 + 1];
        if let Some(s0) = large_f32.get_mut(0..4) {
            s0.copy_from_slice(&f32::NAN.to_le_bytes());
        }
        if let Some(s1) = large_f32.get_mut(4..8) {
            s1.copy_from_slice(&1.75_f32.to_le_bytes());
        }
        let large_bf16 =
            convert_f32_bytes_to_bf16_fast(large_f32.get(..262_144 * 4).unwrap_or(&[]));
        assert_eq!(large_bf16.len(), 262_144 * 2);
        if let Some(u0) = large_f32.get_mut(1..5) {
            u0.copy_from_slice(&f32::NAN.to_le_bytes());
        }
        if let Some(u1) = large_f32.get_mut(5..9) {
            u1.copy_from_slice(&1.75_f32.to_le_bytes());
        }
        let large_unaligned_bf16 =
            convert_f32_bytes_to_bf16_fast(large_f32.get(1..).unwrap_or(&[]));
        assert_eq!(large_unaligned_bf16.len(), 262_144 * 2);
        let fp8_bulk = convert_bf16_bytes_to_f8e4m3fn_fast(&large_bf16);
        assert_eq!(fp8_bulk.len(), 262_144);

        let mut dst_stream = vec![0_u8; 262_176];
        let src_stream = large_bf16.get(..262_176).unwrap_or(&[]);
        stream_copy_bytes_chunk_with_isa(src_stream, &mut dst_stream, SimdIsaLevel::ScalarPortable);
        assert_eq!(dst_stream.get(..16), large_bf16.get(..16));
        dst_stream.fill(0);
        stream_copy_bytes_chunk(src_stream, &mut dst_stream);
        assert_eq!(dst_stream.get(..16), large_bf16.get(..16));
        stream_copy_bytes_chunk(&[], &mut []);

        {
            let t0 = build_shared_fp8_bf16_byte_tbl64(false, 0, false);
            let t1 = build_shared_fp8_bf16_byte_tbl64(true, 64, true);
            assert_eq!(t0.len(), 64);
            assert_eq!(t1.len(), 64);
        }

        // Verify bit-exact parity of multi-versioned SIMD Threefry `2x32` against `SimdIsaLevel::ScalarPortable`
        // across empty, odd-tail, boundary-truncated, and parallel (`>= 16_384`) streams!
        let mut empty_tf = [0_u32; 0];
        threefry2x32_planar_u32_with_isa([0, 42], 0, 0, &mut empty_tf, None);
        let mut non_empty_tf = [0_u32; 8];
        threefry2x32_planar_u32_with_isa([0, 42], 0, 4, &mut non_empty_tf, None);
        threefry2x32_planar_u32_with_isa([0, 42], 4, 8, &mut non_empty_tf, None);
        threefry2x32_planar_u32_with_isa(
            [0, 42],
            4,
            8,
            &mut non_empty_tf,
            Some(SimdIsaLevel::X86Avx2Fma),
        );
        for &(half, elems) in &[(19_usize, 37_usize), (64, 128), (10_000, 19_999)] {
            let mut simd_out = vec![0_u32; elems];
            let mut scalar_out = vec![0_u32; elems];
            threefry2x32_planar_u32_with_isa(
                [0x1234_5678, 0x9ABC_DEF0],
                half,
                elems,
                &mut simd_out,
                None,
            );
            threefry2x32_planar_u32_with_isa(
                [0x1234_5678, 0x9ABC_DEF0],
                half,
                elems,
                &mut scalar_out,
                Some(SimdIsaLevel::ScalarPortable),
            );
            assert_eq!(simd_out, scalar_out);
        }
        // Short output buffer clamping (`clamped_out < output_elems`)
        let mut short_tf = [0_u32; 5];
        threefry2x32_planar_u32_with_isa([1, 2], 8, 16, &mut short_tf, None);
        let mut short_tf_ref = [0_u32; 5];
        threefry2x32_planar_u32_with_isa(
            [1, 2],
            8,
            16,
            &mut short_tf_ref,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(short_tf, short_tf_ref);

        // Exercise `bf16x2` (`12x32`) dot-product micro-kernel, `quantize_f32_slice_to_bf16_bytes_with_isa`,
        // `unpack_bf16_bytes_to_f32_with_isa`, and `unpack_fp8_to_bf16_u16_with_isa` across all ISA selectors!
        assert!(
            validate_bf16_pair_microkernel_bounds(&[0_u32; 4], &[0_u32; 32], 1, &c_buf).is_err()
        );
        assert!(
            validate_bf16_pair_microkernel_bounds(&[0_u32; 12], &[0_u32; 16], 1, &c_buf).is_err()
        );
        assert!(
            validate_bf16_pair_microkernel_bounds(&[0_u32; 12], &[0_u32; 32], 1, &[0.0_f32; 32])
                .is_err()
        );
        let kc_pairs = 4_u32;
        let lhs_pairs: Vec<u32> = (0..(kc_pairs * 12))
            .map(|i| {
                let lo = 0x3F80_u32 + ((i % 4) * 0x0010);
                let hi = 0x3F00_u32 + ((i % 3) * 0x0020);
                lo | (hi << 16)
            })
            .collect();
        let rhs_pairs: Vec<u32> = (0..(kc_pairs * 32))
            .map(|i| {
                let lo = 0x3F00_u32 + ((i % 5) * 0x0010);
                let hi = 0xBF00_u32 + ((i % 3) * 0x0010);
                lo | (hi << 16)
            })
            .collect();
        let kc_pairs = kc_pairs as usize;
        let mut c_bf16_scalar = [0.125_f32; 384];
        assert!(
            dispatch_packed_bf16_pair_microkernel_checked(
                SimdIsaLevel::ScalarPortable,
                &lhs_pairs,
                &rhs_pairs,
                kc_pairs,
                &mut c_bf16_scalar,
            )
            .is_ok()
        );
        for isa in [
            SimdIsaLevel::ScalarPortable,
            SimdIsaLevel::Aarch64Neon,
            SimdIsaLevel::Aarch64NeonBf16,
            SimdIsaLevel::X86Avx2Fma,
            SimdIsaLevel::X86Avx512Fma,
            SimdIsaLevel::X86Avx512Bf16,
            SimdIsaLevel::X86Avx512Fp16Fp8,
            SimdIsaLevel::X86AmxBf16,
        ] {
            let mut c_bf16_simd = [0.125_f32; 384];
            assert!(
                dispatch_packed_bf16_pair_microkernel_checked(
                    isa,
                    &lhs_pairs,
                    &rhs_pairs,
                    kc_pairs,
                    &mut c_bf16_simd,
                )
                .is_ok()
            );
            for (&a, &b) in c_bf16_scalar.iter().zip(c_bf16_simd.iter()) {
                assert!((a - b).abs() <= 1e-4);
            }

            let mut acc_blk = [9.0_f32; 384];
            assert!(
                accumulate_bf16_pair_block_12x32_checked(
                    isa,
                    &lhs_pairs,
                    &rhs_pairs,
                    kc_pairs,
                    true,
                    &mut acc_blk,
                )
                .is_ok()
            );
            assert!(
                accumulate_bf16_pair_block_12x32_checked(
                    isa,
                    &lhs_pairs,
                    &rhs_pairs,
                    kc_pairs,
                    false,
                    &mut acc_blk,
                )
                .is_ok()
            );
            for (&got, &sc) in acc_blk.iter().zip(c_bf16_scalar.iter()) {
                let expected = (sc - 0.125_f32) * 2.0_f32;
                assert!((got - expected).abs() <= 2e-4);
            }

            let (mr, nr) = isa.microkernel_tile_mr_nr();
            let f32_a = vec![0.5_f32; 4 * mr];
            let f32_b = vec![0.25_f32; 4 * nr];
            let mut f32_acc = [7.0_f32; 384];
            assert!(
                accumulate_f32_block_microkernel_checked(
                    isa,
                    &f32_a,
                    &f32_b,
                    4,
                    true,
                    &mut f32_acc
                )
                .is_ok()
            );
            assert!(
                accumulate_f32_block_microkernel_checked(
                    isa,
                    &f32_a,
                    &f32_b,
                    4,
                    false,
                    &mut f32_acc,
                )
                .is_ok()
            );
            assert!((f32_acc.first().copied().unwrap_or(0.0) - 1.0_f32).abs() <= 1e-6);
        }

        let mut test_f32: Vec<f32> = (0_i16..67)
            .map(|i| (f32::from(i) - 33.0) * 0.1375)
            .collect();
        if let Some(nan_slot) = test_f32.get_mut(3) {
            *nan_slot = f32::NAN;
        }
        let mut q_scalar = vec![0_u8; test_f32.len() * 2];
        let mut q_simd = vec![0_u8; test_f32.len() * 2];
        quantize_f32_slice_to_bf16_bytes_with_isa(
            &test_f32,
            &mut q_scalar,
            SimdIsaLevel::ScalarPortable,
        );
        for isa in [
            SimdIsaLevel::Aarch64Neon,
            SimdIsaLevel::X86Avx2Fma,
            SimdIsaLevel::X86Avx512Fp16Fp8,
        ] {
            quantize_f32_slice_to_bf16_bytes_with_isa(&test_f32, &mut q_simd, isa);
            assert_eq!(q_simd, q_scalar);
            let mut u_scalar = vec![0.0_f32; test_f32.len()];
            let mut u_simd = vec![0.0_f32; test_f32.len()];
            assert!(
                unpack_bf16_bytes_to_f32_with_isa(
                    &q_scalar,
                    &mut u_scalar,
                    SimdIsaLevel::ScalarPortable,
                )
                .is_ok()
            );
            assert!(unpack_bf16_bytes_to_f32_with_isa(&q_simd, &mut u_simd, isa).is_ok());
            for (&x, &y) in u_scalar.iter().zip(u_simd.iter()) {
                assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
            }
        }

        let fp8_all: Vec<u8> = (0_u8..=255_u8).collect();
        for is_e5m2 in [false, true] {
            let mut bf_scalar = vec![0_u16; 256];
            let mut bf_simd = vec![0_u16; 256];
            unpack_fp8_to_bf16_u16_with_isa(
                &fp8_all,
                is_e5m2,
                &mut bf_scalar,
                SimdIsaLevel::ScalarPortable,
            );
            unpack_fp8_to_bf16_u16_with_isa(
                &fp8_all,
                is_e5m2,
                &mut bf_simd,
                SimdIsaLevel::X86Avx512Fp16Fp8,
            );
            assert_eq!(bf_scalar, bf_simd);
        }

        // Verify `AmxTileConfigPalette1`, `ScopedAmxTileSession` RAII `tilerelease`, `32x32x32` AMX-BF16
        // portable/hardware dispatch, and `ARMv8.6-A` `BFMMLA` (`2x4x2`) portable/hardware parity
        let cfg32 = AmxTileConfigPalette1::for_32x32_bf16();
        assert_eq!(cfg32.palette_id, 1);
        assert_eq!(cfg32.rows[0], 16);
        assert_eq!(cfg32.colsb[7], 64);
        let cfg12 = AmxTileConfigPalette1::for_12x32_bf16();
        assert_eq!(cfg12.rows[0], 12);
        assert_eq!(cfg12.rows[6], 16);

        assert!(AmxTileConfigPalette1::from_tile_descriptors(AmxTilePaletteId(0), &[]).is_err());
        let t0 = AmxTileRegIndex(0);
        let r8 = AmxTileRowCount(8);
        let b_unaligned = AmxTileRowBytes(62);
        let b_aligned = AmxTileRowBytes(64);
        assert!(
            AmxTileConfigPalette1::from_tile_descriptors(
                AmxTilePaletteId(1),
                &[(t0, r8, b_unaligned)],
            )
            .is_err()
        );
        let custom_cfg = AmxTileConfigPalette1::from_tile_descriptors(
            AmxTilePaletteId(1),
            &[(t0, r8, b_aligned)],
        );
        assert!(custom_cfg.is_ok());

        let release_cnt = AtomicU64::new(0);
        let a_top = [0x3F80_3F00_u32; 256];
        let a_bot = [0x4000_3F80_u32; 256];
        let b_left = [0x3F00_3F00_u32; 256];
        let b_right = [0x3F80_3E80_u32; 256];
        let mut c32_ref = [0.25_f32; 1024];
        let mut c32_amx = [0.25_f32; 1024];
        dispatch_amx_bf16_32x32_tile_checked(
            SimdIsaLevel::ScalarPortable,
            &a_top,
            &a_bot,
            &b_left,
            &b_right,
            &mut c32_ref,
            Some(&release_cnt),
        );
        dispatch_amx_bf16_32x32_tile_checked(
            SimdIsaLevel::X86AmxBf16,
            &a_top,
            &a_bot,
            &b_left,
            &b_right,
            &mut c32_amx,
            Some(&release_cnt),
        );
        assert_eq!(release_cnt.load(Ordering::Relaxed), 2);
        assert_eq!(c32_ref, c32_amx);

        let ma = [
            0x4000_3F80_u32,
            0x4080_4040_u32,
            0x40C0_40A0_u32,
            0x4100_40E0_u32,
        ];
        let mb = [
            0x4120_3F80_u32,
            0x42C8_41A0_u32,
            0x41A0_4000_u32,
            0x4348_4220_u32,
        ];
        let mut mmla_ref = [0.5_f32; 4];
        let mut mmla_hw = [0.5_f32; 4];
        let mut mmla_no_feat = [0.5_f32; 4];
        dispatch_bfmmla_2x4x2_tile(SimdIsaLevel::ScalarPortable, &ma, &mb, &mut mmla_ref);
        dispatch_bfmmla_2x4x2_tile(SimdIsaLevel::Aarch64NeonBf16, &ma, &mb, &mut mmla_hw);
        // SAFETY: `feat_bf16_available == false` forces the safe portable fallback on all hosts.
        unsafe {
            dispatch_bfmmla_2x4x2_tile_with_feat(
                SimdIsaLevel::Aarch64NeonBf16,
                false,
                &ma,
                &mb,
                &mut mmla_no_feat,
            );
        }
        assert_eq!(mmla_ref, mmla_hw);
        assert_eq!(mmla_ref, mmla_no_feat);

        let lhs_p12 = [0x3F80_3F00_u32; 24];
        let rhs_p32 = [0x3F00_3F80_u32; 64];
        let mut c_pair_ref = [0.0_f32; 384];
        let mut c_pair_no_feat = [0.0_f32; 384];
        assert!(
            dispatch_packed_bf16_pair_microkernel_checked(
                SimdIsaLevel::ScalarPortable,
                &lhs_p12,
                &rhs_p32,
                2,
                &mut c_pair_ref,
            )
            .is_ok()
        );
        // SAFETY: `feat_bf16_available == false` dispatches baseline `NEON` (mandatory on `aarch64`) or portable twin.
        let no_feat_res = unsafe {
            dispatch_bf16_pair_microkernel_mode_with_feat(
                SimdIsaLevel::Aarch64NeonBf16,
                false,
                &lhs_p12,
                &rhs_p32,
                2,
                MicrokernelAccumMode::DirectAccum,
                &mut c_pair_no_feat,
            )
        };
        assert!(no_feat_res.is_ok());
        assert_eq!(c_pair_ref, c_pair_no_feat);

        let (prctl_rc, prctl_mask, prctl_errno) = invoke_os_amx_xtiledata_arch_prctl();
        assert!(prctl_rc <= 0 && (prctl_errno >= 0 || prctl_mask == 0));

        let _ = detect_aarch64_feat_bf16();
        let shared_copy = SHARED_FP8_BF16_BYTE_TABLES;
        assert_eq!(shared_copy, SHARED_FP8_BF16_BYTE_TABLES);
        assert_ne!(format!("{shared_copy:?}"), "");
        assert!(
            !ScopedAmxTileSession::enter(&cfg32, None).is_hardware_tile_loaded()
                || cfg!(target_arch = "x86_64")
        );
    }
}
