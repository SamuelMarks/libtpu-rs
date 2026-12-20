//! Multi-versioned SIMD register-blocked GEMM micro-kernels and L1/L2 `FP8`/`BF16` lookup codecs.
//!
//! Provides checked-bounds micro-kernel dispatch across [`SimdIsaLevel`] (`ScalarPortable`,
//! `Aarch64Neon`, `Aarch64NeonBf16`, `X86Avx2Fma`, `X86Avx512Bf16`, `X86Avx512Fp16Fp8`) with
//! zero `clippy::indexing_slicing` suppressions, plus L1-resident `F8E4M3FN`/`F8E5M2` -> `f32`
//! tables and L2-resident `BF16` -> `F8E4M3FN` conversion tables.

use super::tiled_gemm::SimdIsaLevel;
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    AmxTilePaletteId, AmxTileRegIndex, AmxTileRowBytes, AmxTileRowCount, Avx512Bf16Zen4TileShape,
    Bar2WriteCombineMode, BfmmlaRegisterQuadShape, ElementType, XfeatureTilePermissionFlags,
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
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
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

/// Streams `num_k32_blocks` `32x32x32` Intel `AMX-BF16` (`tdpbf16ps`) blocks inside an outer [`ScopedAmxTileSession`].
///
/// Executes zero inner-loop `ldtilecfg`/`tilerelease` transitions and zero `A`-panel transposes.
/// Each `32`-K block (`16` `bf16x2` pairs) occupies `512` `u32` words (`2 KiB`) in `lhs_k32_tiles`
/// (`[a_top_16x16p, a_bot_16x16p]`, `tmm4..tmm5`) and `512` `u32` words (`2 KiB`) in `rhs_k32_tiles`
/// (`[b_left_16px16, b_right_16px16]` VNNI, `tmm6..tmm7`).
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `lhs_k32_tiles` - Pre-packed `[num_k32_blocks, 2, 256]` `bf16x2` (`u32`) left-hand blocks.
/// * `rhs_k32_tiles` - Pre-packed `[num_k32_blocks, 2, 256]` VNNI `bf16x2` (`u32`) right-hand blocks.
/// * `num_k32_blocks` - Number of `32`-element (`16`-pair) `K` steps to accumulate.
/// * `overwrite_dest` - When `true`, initializes `tmm0..tmm3` via `tilezero`; when `false`, loads `c_32x32`.
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `lhs_k32_tiles` or `rhs_k32_tiles` has fewer
/// than `num_k32_blocks * 512` `u32` words.
#[allow(clippy::too_many_lines)]
pub fn accumulate_amx_bf16_32x32_kstream_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    lhs_k32_tiles: &[u32],
    rhs_k32_tiles: &[u32],
    num_k32_blocks: usize,
    overwrite_dest: bool,
    c_32x32: &mut [f32; 1024],
) -> LibTpuResult<()> {
    let req_words = num_k32_blocks.saturating_mul(512);
    if lhs_k32_tiles.len() < req_words {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "amx_32x32_lhs_kstream",
            expected_bytes: req_words.saturating_mul(4),
            actual_bytes: lhs_k32_tiles.len().saturating_mul(4),
        });
    }
    if rhs_k32_tiles.len() < req_words {
        return Err(LibTpuError::SimdKernelShapeMismatch {
            kernel_name: "amx_32x32_rhs_kstream",
            expected_bytes: req_words.saturating_mul(4),
            actual_bytes: rhs_k32_tiles.len().saturating_mul(4),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let c00 = c_32x32.as_mut_ptr();
        let a_base = lhs_k32_tiles.as_ptr();
        let b_base = rhs_k32_tiles.as_ptr();
        // SAFETY: `lhs_k32_tiles` and `rhs_k32_tiles` each hold `>= num_k32_blocks * 512` `u32`s (`2 KiB`/block),
        // `c_32x32` holds `1024` `f32`s (`stride = 128` B), and `session.is_hardware_tile_loaded()` guarantees
        // `AmxTileConfigPalette1::for_32x32_bf16()` is active on this CPU thread.
        unsafe {
            let c01 = c00.add(16);
            let c10 = c00.add(16 * 32);
            let c11 = c10.add(16);
            if overwrite_dest {
                core::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack, nomem),
                );
            } else {
                core::arch::asm!(
                    "tileloadd tmm0, [{c00} + {cs}*1]",
                    "tileloadd tmm1, [{c01} + {cs}*1]",
                    "tileloadd tmm2, [{c10} + {cs}*1]",
                    "tileloadd tmm3, [{c11} + {cs}*1]",
                    c00 = in(reg) c00,
                    c01 = in(reg) c01,
                    c10 = in(reg) c10,
                    c11 = in(reg) c11,
                    cs = in(reg) 128_usize,
                    options(nostack),
                );
            }
            for blk in 0..num_k32_blocks {
                let off = blk * 512;
                let at = a_base.add(off);
                let ab = at.add(256);
                let bl = b_base.add(off);
                let br = bl.add(256);
                core::arch::asm!(
                    "tileloadd tmm4, [{at} + {bs}*1]",
                    "tileloadd tmm5, [{ab} + {bs}*1]",
                    "tileloadd tmm6, [{bl} + {bs}*1]",
                    "tileloadd tmm7, [{br} + {bs}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    at = in(reg) at,
                    ab = in(reg) ab,
                    bl = in(reg) bl,
                    br = in(reg) br,
                    bs = in(reg) 64_usize,
                    options(nostack),
                );
            }
            core::arch::asm!(
                "tilestored [{c00} + {cs}*1], tmm0",
                "tilestored [{c01} + {cs}*1], tmm1",
                "tilestored [{c10} + {cs}*1], tmm2",
                "tilestored [{c11} + {cs}*1], tmm3",
                c00 = in(reg) c00,
                c01 = in(reg) c01,
                c10 = in(reg) c10,
                c11 = in(reg) c11,
                cs = in(reg) 128_usize,
                options(nostack),
            );
        }
        return Ok(());
    }
    let _ = (session, isa);
    if overwrite_dest {
        c_32x32.fill(0.0_f32);
    }
    for (a_blk, b_blk) in lhs_k32_tiles
        .chunks_exact(512)
        .zip(rhs_k32_tiles.chunks_exact(512))
        .take(num_k32_blocks)
    {
        let (a_hi, a_lo) = a_blk.split_at(256);
        let a_top = a_hi.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let a_bot = a_lo.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let (b_hi, b_lo) = b_blk.split_at(256);
        let b_left = b_hi.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        let b_right = b_lo.first_chunk::<256>().unwrap_or(&[0_u32; 256]);
        microkernel_amx_bf16_32x32_portable(a_top, a_bot, b_left, b_right, c_32x32);
    }
    Ok(())
}

/// Streams all `num_pc` `KC` blocks of a `32x32` output tile inside an outer [`ScopedAmxTileSession`],
/// keeping `tmm0..tmm3` resident across `pc_blk = 0..num_pc` without intermediate `acc_tile` spills.
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `pack_a_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) LHS blocks.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` VNNI `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all` (`(GEMM_KC / 32) * 512`).
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip` (`n_panels * (GEMM_KC / 32) * 512`).
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC` (`128`).
/// * `c_32x32` - Mutable `32 x 32` (`1024`-element) row-major `f32` output tile.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_amx_bf16_32x32_pc_chain_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    pack_a_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_32x32: &mut [f32; 1024],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        let mut bounds_ok = num_pc > 0;
        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let num_k32 = (k - pc).min(kc_step).div_ceil(32);
            let p_len = num_k32 * 512;
            let a_off = pc_blk * a_single_stride;
            let b_off = pc_blk * b_blk_stride + jp * p_len;
            if a_off.saturating_add(p_len) > pack_a_all.len()
                || b_off.saturating_add(p_len) > b_strip.len()
            {
                bounds_ok = false;
                break;
            }
        }
        if bounds_ok {
            let c00 = c_32x32.as_mut_ptr();
            let a_base = pack_a_all.as_ptr();
            let b_base = b_strip.as_ptr();
            // SAFETY: `bounds_ok` verified every `(a_off..a_off+p_len)` and `(b_off..b_off+p_len)` sub-slice
            // across `0..num_pc`, `c_32x32` has `1024` `f32`s (`stride = 128` B), and `for_32x32_bf16()` is loaded.
            unsafe {
                let c01 = c00.add(16);
                let c10 = c00.add(16 * 32);
                let c11 = c10.add(16);
                core::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack, nomem),
                );
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * kc_step;
                    let num_k32 = (k - pc).min(kc_step).div_ceil(32);
                    let p_len = num_k32 * 512;
                    let a_pc = a_base.add(pc_blk * a_single_stride);
                    let b_pc = b_base.add(pc_blk * b_blk_stride + jp * p_len);
                    for blk in 0..num_k32 {
                        let off = blk * 512;
                        let at = a_pc.add(off);
                        let ab = at.add(256);
                        let bl = b_pc.add(off);
                        let br = bl.add(256);
                        core::arch::asm!(
                            "tileloadd tmm4, [{at} + {bs}*1]",
                            "tileloadd tmm5, [{ab} + {bs}*1]",
                            "tileloadd tmm6, [{bl} + {bs}*1]",
                            "tileloadd tmm7, [{br} + {bs}*1]",
                            "tdpbf16ps tmm0, tmm4, tmm6",
                            "tdpbf16ps tmm1, tmm4, tmm7",
                            "tdpbf16ps tmm2, tmm5, tmm6",
                            "tdpbf16ps tmm3, tmm5, tmm7",
                            at = in(reg) at,
                            ab = in(reg) ab,
                            bl = in(reg) bl,
                            br = in(reg) br,
                            bs = in(reg) 64_usize,
                            options(nostack),
                        );
                    }
                }
                core::arch::asm!(
                    "tilestored [{c00} + {cs}*1], tmm0",
                    "tilestored [{c01} + {cs}*1], tmm1",
                    "tilestored [{c10} + {cs}*1], tmm2",
                    "tilestored [{c11} + {cs}*1], tmm3",
                    c00 = in(reg) c00,
                    c01 = in(reg) c01,
                    c10 = in(reg) c10,
                    c11 = in(reg) c11,
                    cs = in(reg) 128_usize,
                    options(nostack),
                );
            }
            return;
        }
    }
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let num_k32 = (k - pc).min(kc_step).div_ceil(32);
        let p_len = num_k32 * 512;
        let a_off = pc_blk * a_single_stride;
        let b_off = pc_blk * b_blk_stride + jp * p_len;
        let lhs_m = pack_a_all.get(a_off..a_off + p_len).unwrap_or(&[]);
        let rhs_m = b_strip.get(b_off..b_off + p_len).unwrap_or(&[]);
        let _ = accumulate_amx_bf16_32x32_kstream_in_session(
            session,
            isa,
            lhs_m,
            rhs_m,
            num_k32,
            pc_blk == 0,
            c_32x32,
        );
    }
}

/// Software-pipelined `64x32` (`Tile64x32x32SoftwarePipelined`) Intel `AMX-BF16` (`tdpbf16ps`)
/// dual-strip contraction chain inside an outer [`ScopedAmxTileSession`].
///
/// Prefetches `B` two `32`-K blocks ahead and reuses each `32`-column `B` panel across two
/// vertical `32x32` `A` strips (`pack_a0_all`, `pack_a1_all`).
///
/// # Arguments
///
/// * `session` - Active worker-scoped [`ScopedAmxTileSession`] configured with `for_32x32_bf16()`.
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `pack_a0_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) top `32`-row LHS strip.
/// * `pack_a1_all` - Pre-packed `[num_pc, a_single_stride]` `bf16x2` (`u32`) bottom `32`-row LHS strip.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` VNNI `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a0_all` and `pack_a1_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC` (`128`).
/// * `c0_32x32` - Mutable top `32 x 32` (`1024`-element) row-major `f32` output tile.
/// * `c1_32x32` - Mutable bottom `32 x 32` (`1024`-element) row-major `f32` output tile.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_amx_bf16_64x32_pc_chain_in_session(
    session: &ScopedAmxTileSession<'_>,
    isa: SimdIsaLevel,
    pack_a0_all: &[u32],
    pack_a1_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c0_32x32: &mut [f32; 1024],
    c1_32x32: &mut [f32; 1024],
) {
    #[cfg(target_arch = "x86_64")]
    if isa == SimdIsaLevel::X86AmxBf16 && session.is_hardware_tile_loaded() {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let mut bounds_ok = num_pc > 0;
        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let num_k32 = (k - pc).min(kc_step).div_ceil(32);
            let p_len = num_k32 * 512;
            let a_off = pc_blk * a_single_stride;
            let b_off = pc_blk * b_blk_stride + jp * p_len;
            if a_off.saturating_add(p_len) > pack_a0_all.len()
                || a_off.saturating_add(p_len) > pack_a1_all.len()
                || b_off.saturating_add(p_len) > b_strip.len()
            {
                bounds_ok = false;
                break;
            }
        }
        if bounds_ok {
            for (a_base, c_tile) in [
                (pack_a0_all.as_ptr(), c0_32x32),
                (pack_a1_all.as_ptr(), c1_32x32),
            ] {
                let c00 = c_tile.as_mut_ptr();
                let b_base = b_strip.as_ptr();
                // SAFETY: `bounds_ok` verified all `pack_a0_all`, `pack_a1_all`, and `b_strip` offsets
                // across `0..num_pc`; `c_tile` has `1024` `f32`s and `for_32x32_bf16()` is loaded.
                unsafe {
                    let c01 = c00.add(16);
                    let c10 = c00.add(16 * 32);
                    let c11 = c10.add(16);
                    core::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        "tilezero tmm3",
                        options(nostack, nomem),
                    );
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * kc_step;
                        let num_k32 = (k - pc).min(kc_step).div_ceil(32);
                        let p_len = num_k32 * 512;
                        let a_pc = a_base.add(pc_blk * a_single_stride);
                        let b_pc = b_base.add(pc_blk * b_blk_stride + jp * p_len);
                        for blk in 0..num_k32 {
                            let off = blk * 512;
                            if blk + 1 < num_k32 {
                                _mm_prefetch((b_pc.add(off + 512)).cast(), _MM_HINT_T0);
                                _mm_prefetch((a_pc.add(off + 512)).cast(), _MM_HINT_T0);
                            }
                            let at = a_pc.add(off);
                            let ab = at.add(256);
                            let bl = b_pc.add(off);
                            let br = bl.add(256);
                            core::arch::asm!(
                                "tileloadd tmm6, [{bl} + {bs}*1]",
                                "tileloadd tmm7, [{br} + {bs}*1]",
                                "tileloadd tmm4, [{at} + {bs}*1]",
                                "tileloadd tmm5, [{ab} + {bs}*1]",
                                "tdpbf16ps tmm0, tmm4, tmm6",
                                "tdpbf16ps tmm1, tmm4, tmm7",
                                "tdpbf16ps tmm2, tmm5, tmm6",
                                "tdpbf16ps tmm3, tmm5, tmm7",
                                at = in(reg) at,
                                ab = in(reg) ab,
                                bl = in(reg) bl,
                                br = in(reg) br,
                                bs = in(reg) 64_usize,
                                options(nostack),
                            );
                        }
                    }
                    core::arch::asm!(
                        "tilestored [{c00} + {cs}*1], tmm0",
                        "tilestored [{c01} + {cs}*1], tmm1",
                        "tilestored [{c10} + {cs}*1], tmm2",
                        "tilestored [{c11} + {cs}*1], tmm3",
                        c00 = in(reg) c00,
                        c01 = in(reg) c01,
                        c10 = in(reg) c10,
                        c11 = in(reg) c11,
                        cs = in(reg) 128_usize,
                        options(nostack),
                    );
                }
            }
            return;
        }
    }
    accumulate_amx_bf16_32x32_pc_chain_in_session(
        session,
        isa,
        pack_a0_all,
        b_strip,
        a_single_stride,
        b_blk_stride,
        jp,
        num_pc,
        k,
        kc_step,
        c0_32x32,
    );
    accumulate_amx_bf16_32x32_pc_chain_in_session(
        session,
        isa,
        pack_a1_all,
        b_strip,
        a_single_stride,
        b_blk_stride,
        jp,
        num_pc,
        k,
        kc_step,
        c1_32x32,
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

/// `aarch64` `NEON` `8x16` (`128`-element) zero-spill hardware `f32` FMA micro-kernel tiled into two
/// `8x8` (`16` `float32x4_t` accumulators + `2` `A` + `2` `B` = `20 <= 32` NEON registers) column halves.
///
/// # Arguments
///
/// * `pa` - Pointer to packed `8 x kc` left-hand `f32` micro-panel.
/// * `pb` - Pointer to packed `kc x 16` right-hand `f32` micro-panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing register zero-init vs load/add epilogue.
/// * `c_tile` - Mutable `8 x 16` (`128`-element) output accumulator tile.
///
/// # Safety
///
/// Caller must ensure `neon` is available (mandatory on 64-bit `aarch64`), `pa` points to `>= kc * 8`
/// readable `f32`s, and `pb` points to `>= kc * 16` readable `f32`s.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn microkernel_aarch64_neon_8x16_mode(
    pa: *const f32,
    pb: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c_tile: &mut [f32; 128],
) {
    use std::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    let c_ptr = c_tile.as_mut_ptr();
    let init_from_dest = mode == MicrokernelAccumMode::DirectAccum;
    let add_epilogue = mode == MicrokernelAccumMode::BlockAccum;
    // SAFETY: Each `col_base` (`0` and `8`) touches `8` rows x `8` cols inside `[f32; 128]`.
    unsafe {
        for col_base in [0_usize, 8_usize] {
            let [
                mut r0,
                mut r1,
                mut r2,
                mut r3,
                mut r4,
                mut r5,
                mut r6,
                mut r7,
            ] = std::array::from_fn(|row| {
                if init_from_dest {
                    let base = c_ptr.add(row * 16 + col_base);
                    [vld1q_f32(base), vld1q_f32(base.add(4))]
                } else {
                    let z = vdupq_n_f32(0.0);
                    [z, z]
                }
            });

            for ki in 0..kc {
                let a_ptr = pa.add(ki * 8);
                let b_ptr = pb.add(ki * 16 + col_base);
                let a_lo = vld1q_f32(a_ptr);
                let a_hi = vld1q_f32(a_ptr.add(4));
                let b0 = vld1q_f32(b_ptr);
                let b1 = vld1q_f32(b_ptr.add(4));

                r0 = [
                    vfmaq_laneq_f32::<0>(r0[0], b0, a_lo),
                    vfmaq_laneq_f32::<0>(r0[1], b1, a_lo),
                ];
                r1 = [
                    vfmaq_laneq_f32::<1>(r1[0], b0, a_lo),
                    vfmaq_laneq_f32::<1>(r1[1], b1, a_lo),
                ];
                r2 = [
                    vfmaq_laneq_f32::<2>(r2[0], b0, a_lo),
                    vfmaq_laneq_f32::<2>(r2[1], b1, a_lo),
                ];
                r3 = [
                    vfmaq_laneq_f32::<3>(r3[0], b0, a_lo),
                    vfmaq_laneq_f32::<3>(r3[1], b1, a_lo),
                ];
                r4 = [
                    vfmaq_laneq_f32::<0>(r4[0], b0, a_hi),
                    vfmaq_laneq_f32::<0>(r4[1], b1, a_hi),
                ];
                r5 = [
                    vfmaq_laneq_f32::<1>(r5[0], b0, a_hi),
                    vfmaq_laneq_f32::<1>(r5[1], b1, a_hi),
                ];
                r6 = [
                    vfmaq_laneq_f32::<2>(r6[0], b0, a_hi),
                    vfmaq_laneq_f32::<2>(r6[1], b1, a_hi),
                ];
                r7 = [
                    vfmaq_laneq_f32::<3>(r7[0], b0, a_hi),
                    vfmaq_laneq_f32::<3>(r7[1], b1, a_hi),
                ];
            }

            for (row, [v0, v1]) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
                let base = c_ptr.add(row * 16 + col_base);
                if add_epilogue {
                    vst1q_f32(base, vaddq_f32(vld1q_f32(base), v0));
                    vst1q_f32(base.add(4), vaddq_f32(vld1q_f32(base.add(4)), v1));
                } else {
                    vst1q_f32(base, v0);
                    vst1q_f32(base.add(4), v1);
                }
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
            for (r, dst_row) in a_tile
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .take(12)
                .enumerate()
            {
                for (kp_local, dst_slot) in dst_row.iter_mut().enumerate() {
                    *dst_slot = *lhs_pairs.add((kp_base + kp_local) * 12 + r);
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
#[allow(clippy::too_many_lines)]
unsafe fn microkernel_x86_avx512_fma_bf16_pair_12x32_mode(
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
    // SAFETY: `c_tile` has `384 = 24 * 16` floats; `avx512f/bw/vl` feature preconditions verified by caller.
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
            let b0_raw = _mm512_loadu_si512(b_ptr.cast());
            let b1_raw = _mm512_loadu_si512(b_ptr.add(16).cast());
            let b0_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(b0_raw));
            let b0_odd = _mm512_castsi512_ps(_mm512_and_si512(b0_raw, hi_mask));
            let b1_even = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(b1_raw));
            let b1_odd = _mm512_castsi512_ps(_mm512_and_si512(b1_raw, hi_mask));

            let ap0 = *a_ptr;
            let ae0 = _mm512_set1_ps(f32::from_bits(ap0 << 16));
            let ao0 = _mm512_set1_ps(f32::from_bits(ap0 & 0xFFFF_0000));
            c00 = _mm512_fmadd_ps(ao0, b0_odd, _mm512_fmadd_ps(ae0, b0_even, c00));
            c01 = _mm512_fmadd_ps(ao0, b1_odd, _mm512_fmadd_ps(ae0, b1_even, c01));
            let ap1 = *a_ptr.add(1);
            let ae1 = _mm512_set1_ps(f32::from_bits(ap1 << 16));
            let ao1 = _mm512_set1_ps(f32::from_bits(ap1 & 0xFFFF_0000));
            c10 = _mm512_fmadd_ps(ao1, b0_odd, _mm512_fmadd_ps(ae1, b0_even, c10));
            c11 = _mm512_fmadd_ps(ao1, b1_odd, _mm512_fmadd_ps(ae1, b1_even, c11));
            let ap2 = *a_ptr.add(2);
            let ae2 = _mm512_set1_ps(f32::from_bits(ap2 << 16));
            let ao2 = _mm512_set1_ps(f32::from_bits(ap2 & 0xFFFF_0000));
            c20 = _mm512_fmadd_ps(ao2, b0_odd, _mm512_fmadd_ps(ae2, b0_even, c20));
            c21 = _mm512_fmadd_ps(ao2, b1_odd, _mm512_fmadd_ps(ae2, b1_even, c21));
            let ap3 = *a_ptr.add(3);
            let ae3 = _mm512_set1_ps(f32::from_bits(ap3 << 16));
            let ao3 = _mm512_set1_ps(f32::from_bits(ap3 & 0xFFFF_0000));
            c30 = _mm512_fmadd_ps(ao3, b0_odd, _mm512_fmadd_ps(ae3, b0_even, c30));
            c31 = _mm512_fmadd_ps(ao3, b1_odd, _mm512_fmadd_ps(ae3, b1_even, c31));
            let ap4 = *a_ptr.add(4);
            let ae4 = _mm512_set1_ps(f32::from_bits(ap4 << 16));
            let ao4 = _mm512_set1_ps(f32::from_bits(ap4 & 0xFFFF_0000));
            c40 = _mm512_fmadd_ps(ao4, b0_odd, _mm512_fmadd_ps(ae4, b0_even, c40));
            c41 = _mm512_fmadd_ps(ao4, b1_odd, _mm512_fmadd_ps(ae4, b1_even, c41));
            let ap5 = *a_ptr.add(5);
            let ae5 = _mm512_set1_ps(f32::from_bits(ap5 << 16));
            let ao5 = _mm512_set1_ps(f32::from_bits(ap5 & 0xFFFF_0000));
            c50 = _mm512_fmadd_ps(ao5, b0_odd, _mm512_fmadd_ps(ae5, b0_even, c50));
            c51 = _mm512_fmadd_ps(ao5, b1_odd, _mm512_fmadd_ps(ae5, b1_even, c51));
            let ap6 = *a_ptr.add(6);
            let ae6 = _mm512_set1_ps(f32::from_bits(ap6 << 16));
            let ao6 = _mm512_set1_ps(f32::from_bits(ap6 & 0xFFFF_0000));
            c60 = _mm512_fmadd_ps(ao6, b0_odd, _mm512_fmadd_ps(ae6, b0_even, c60));
            c61 = _mm512_fmadd_ps(ao6, b1_odd, _mm512_fmadd_ps(ae6, b1_even, c61));
            let ap7 = *a_ptr.add(7);
            let ae7 = _mm512_set1_ps(f32::from_bits(ap7 << 16));
            let ao7 = _mm512_set1_ps(f32::from_bits(ap7 & 0xFFFF_0000));
            c70 = _mm512_fmadd_ps(ao7, b0_odd, _mm512_fmadd_ps(ae7, b0_even, c70));
            c71 = _mm512_fmadd_ps(ao7, b1_odd, _mm512_fmadd_ps(ae7, b1_even, c71));
            let ap8 = *a_ptr.add(8);
            let ae8 = _mm512_set1_ps(f32::from_bits(ap8 << 16));
            let ao8 = _mm512_set1_ps(f32::from_bits(ap8 & 0xFFFF_0000));
            c80 = _mm512_fmadd_ps(ao8, b0_odd, _mm512_fmadd_ps(ae8, b0_even, c80));
            c81 = _mm512_fmadd_ps(ao8, b1_odd, _mm512_fmadd_ps(ae8, b1_even, c81));
            let ap9 = *a_ptr.add(9);
            let ae9 = _mm512_set1_ps(f32::from_bits(ap9 << 16));
            let ao9 = _mm512_set1_ps(f32::from_bits(ap9 & 0xFFFF_0000));
            c90 = _mm512_fmadd_ps(ao9, b0_odd, _mm512_fmadd_ps(ae9, b0_even, c90));
            c91 = _mm512_fmadd_ps(ao9, b1_odd, _mm512_fmadd_ps(ae9, b1_even, c91));
            let apa = *a_ptr.add(10);
            let aea = _mm512_set1_ps(f32::from_bits(apa << 16));
            let aoa = _mm512_set1_ps(f32::from_bits(apa & 0xFFFF_0000));
            ca0 = _mm512_fmadd_ps(aoa, b0_odd, _mm512_fmadd_ps(aea, b0_even, ca0));
            ca1 = _mm512_fmadd_ps(aoa, b1_odd, _mm512_fmadd_ps(aea, b1_even, ca1));
            let apb = *a_ptr.add(11);
            let aeb = _mm512_set1_ps(f32::from_bits(apb << 16));
            let aob = _mm512_set1_ps(f32::from_bits(apb & 0xFFFF_0000));
            cb0 = _mm512_fmadd_ps(aob, b0_odd, _mm512_fmadd_ps(aeb, b0_even, cb0));
            cb1 = _mm512_fmadd_ps(aob, b1_odd, _mm512_fmadd_ps(aeb, b1_even, cb1));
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

/// Zero-spill `AMD Zen 4` / `AVX-512_BF16` (`_mm512_dpbf16_ps`) `8x32` hardware pass keeping all
/// `16` `__m512` accumulators in `zmm0..zmm15` across `num_pc` `KC` blocks without stack spills.
///
/// # Arguments
///
/// * `pack_a_all` - Pointer to `[num_pc, a_single_stride]` packed `16 x kc_pairs` `bf16x2` (`u32`) words.
/// * `row_half_offset` - Starting row inside each `16`-row `A` step (`0` for rows `0..7`, `8` for rows `8..15`).
/// * `b_strip` - Pointer to `[num_pc, b_blk_stride]` packed `kc_pairs x 32` `bf16x2` (`u32`) words.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all`.
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip`.
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_half` - Mutable `8 x 32` (`256`-element) `f32` output half-tile.
///
/// # Safety
///
/// Caller must verify `avx512f,avx512bw,avx512vl,avx512bf16` CPU feature support and slice bounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512bf16")]
#[clippy::msrv = "1.89"]
#[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
unsafe fn microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
    pack_a_all: *const u32,
    row_half_offset: usize,
    b_strip: *const u32,
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_half: &mut [f32; 256],
) {
    use std::arch::x86_64::{
        __m512bh, _mm512_dpbf16_ps, _mm512_loadu_si512, _mm512_set1_epi32, _mm512_setzero_ps,
        _mm512_storeu_ps,
    };

    // SAFETY: `c_half` has `256 = 16 * 16` floats; `ScalarPortable` twin and bounds verified by caller.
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
        ] = [_mm512_setzero_ps(); 16];

        for pc_blk in 0..num_pc {
            let pc = pc_blk * kc_step;
            let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
            let a_pc = pack_a_all.add(pc_blk * a_single_stride + row_half_offset);
            let b_pc = b_strip.add(pc_blk * b_blk_stride + jp * kc_pairs * 32);
            for kp in 0..kc_pairs {
                let a_ptr = a_pc.add(kp * 16);
                let b_ptr = b_pc.add(kp * 32);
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
            }
        }

        let out_regs = [
            c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71,
        ];
        let c_ptr = c_half.as_mut_ptr();
        for (i, &reg) in out_regs.iter().enumerate() {
            _mm512_storeu_ps(c_ptr.add(i * 16), reg);
        }
    }
}

/// Evaluates a full `0..num_pc` `KC`-chained `16x32` (`Tile16x32ZeroSpillZmm`) or `8x32`
/// (`Tile8x32SkinnyM`) `AMD Zen 4` `AVX-512_BF16` tile with `ScalarPortable` twin fallback.
///
/// # Arguments
///
/// * `isa` - Selected [`SimdIsaLevel`] (`ScalarPortable` forces portable twin).
/// * `shape` - [`Avx512Bf16Zen4TileShape`] (`Tile16x32ZeroSpillZmm` or `Tile8x32SkinnyM`).
/// * `pack_a_all` - Pre-packed `[num_pc, a_single_stride]` `16 x kc_pairs` `bf16x2` (`u32`) LHS blocks.
/// * `b_strip` - Pre-packed `[num_pc, b_blk_stride]` `kc_pairs x 32` `bf16x2` (`u32`) RHS strip.
/// * `a_single_stride` - `u32` stride per `pc_blk` in `pack_a_all` (`(GEMM_KC / 2) * 16`).
/// * `b_blk_stride` - `u32` stride per `pc_blk` in `b_strip` (`n_panels * (GEMM_KC / 2) * 32`).
/// * `jp` - Zero-based `32`-column RHS panel index within `b_strip`.
/// * `num_pc` - Number of `KC` blocks spanning `k`.
/// * `k` - Full inner contraction dimension `K`.
/// * `kc_step` - Blocking step `GEMM_KC`.
/// * `c_16x32` - Mutable `16 x 32` (`512`-element) row-major `f32` output tile.
///
/// # Errors
///
/// Returns [`LibTpuError::SimdKernelShapeMismatch`] if `pack_a_all` or `b_strip` is truncated.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn accumulate_avx512_bf16_16x32_pc_chain(
    isa: SimdIsaLevel,
    shape: Avx512Bf16Zen4TileShape,
    pack_a_all: &[u32],
    b_strip: &[u32],
    a_single_stride: usize,
    b_blk_stride: usize,
    jp: usize,
    num_pc: usize,
    k: usize,
    kc_step: usize,
    c_16x32: &mut [f32; 512],
) -> LibTpuResult<()> {
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
        let req_a = pc_blk
            .saturating_mul(a_single_stride)
            .saturating_add(kc_pairs.saturating_mul(16));
        if pack_a_all.len() < req_a {
            return Err(LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "avx512_bf16_16x32_lhs",
                expected_bytes: req_a.saturating_mul(4),
                actual_bytes: pack_a_all.len().saturating_mul(4),
            });
        }
        let req_b = pc_blk
            .saturating_mul(b_blk_stride)
            .saturating_add((jp + 1).saturating_mul(kc_pairs.saturating_mul(32)));
        if b_strip.len() < req_b {
            return Err(LibTpuError::SimdKernelShapeMismatch {
                kernel_name: "avx512_bf16_16x32_rhs",
                expected_bytes: req_b.saturating_mul(4),
                actual_bytes: b_strip.len().saturating_mul(4),
            });
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(isa, SimdIsaLevel::X86Avx512Bf16 | SimdIsaLevel::X86AmxBf16)
        && std::arch::is_x86_feature_detected!("avx512bf16")
    {
        let (top_half, bot_half) = c_16x32.split_at_mut(256);
        if let Some(top_arr) = top_half.first_chunk_mut::<256>() {
            // SAFETY: Bounds verified above and `avx512bf16` detected at runtime.
            unsafe {
                microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
                    pack_a_all.as_ptr(),
                    0,
                    b_strip.as_ptr(),
                    a_single_stride,
                    b_blk_stride,
                    jp,
                    num_pc,
                    k,
                    kc_step,
                    top_arr,
                );
            }
        }
        if shape == Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm
            && let Some(bot_arr) = bot_half.first_chunk_mut::<256>()
        {
            // SAFETY: Bounds verified above and `avx512bf16` detected at runtime.
            unsafe {
                microkernel_x86_avx512_bf16_8x32_pc_chain_hw(
                    pack_a_all.as_ptr(),
                    8,
                    b_strip.as_ptr(),
                    a_single_stride,
                    b_blk_stride,
                    jp,
                    num_pc,
                    k,
                    kc_step,
                    bot_arr,
                );
            }
        } else {
            bot_half.fill(0.0_f32);
        }
        return Ok(());
    }
    let _ = isa;
    let active_rows = if shape == Avx512Bf16Zen4TileShape::Tile8x32SkinnyM {
        8_usize
    } else {
        16_usize
    };
    c_16x32.fill(0.0_f32);
    for pc_blk in 0..num_pc {
        let pc = pc_blk * kc_step;
        let kc_pairs = (k - pc).min(kc_step).div_ceil(2);
        let a_off = pc_blk * a_single_stride;
        let b_off = pc_blk * b_blk_stride + jp * kc_pairs * 32;
        for kp in 0..kc_pairs {
            let a_step = pack_a_all
                .get(a_off + kp * 16..a_off + kp * 16 + active_rows)
                .unwrap_or(&[]);
            let b_step = b_strip
                .get(b_off + kp * 32..b_off + kp * 32 + 32)
                .unwrap_or(&[]);
            for (r, &aw) in a_step.iter().enumerate() {
                let a0 = f32::from_bits(aw << 16);
                let a1 = f32::from_bits(aw & 0xFFFF_0000);
                let c_row = c_16x32.get_mut(r * 32..r * 32 + 32).unwrap_or(&mut []);
                for (c_slot, &bw) in c_row.iter_mut().zip(b_step.iter()) {
                    let b0 = f32::from_bits(bw << 16);
                    let b1 = f32::from_bits(bw & 0xFFFF_0000);
                    *c_slot += a1.mul_add(b1, a0 * b0);
                }
            }
        }
    }
    Ok(())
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
/// six zero-spill `4x16` (`8` `ymm` accumulators + `4` `RHS` `ymm`s + `2` `LHS` `ymm`s + `1` mask =
/// `15 <= 16` `ymm` registers) register blocks for AMD Milan Cloud TPU hosts (`v5litepod-4`).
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
    // SAFETY: Each `(row_base, col_base)` block touches 4 rows x 16 cols inside `[f32; 384]`.
    unsafe {
        for row_base in [0_usize, 4_usize, 8_usize] {
            for col_base in [0_usize, 16_usize] {
                let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) =
                    if mode == MicrokernelAccumMode::DirectAccum {
                        let b0 = row_base * 32 + col_base;
                        let b1 = (row_base + 1) * 32 + col_base;
                        let b2 = (row_base + 2) * 32 + col_base;
                        let b3 = (row_base + 3) * 32 + col_base;
                        (
                            _mm256_loadu_ps(c_ptr.add(b0)),
                            _mm256_loadu_ps(c_ptr.add(b0 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b1)),
                            _mm256_loadu_ps(c_ptr.add(b1 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b2)),
                            _mm256_loadu_ps(c_ptr.add(b2 + 8)),
                            _mm256_loadu_ps(c_ptr.add(b3)),
                            _mm256_loadu_ps(c_ptr.add(b3 + 8)),
                        )
                    } else {
                        let z = _mm256_setzero_ps();
                        (z, z, z, z, z, z, z, z)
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

                    let ap0 = *a_ptr;
                    let ae0 = _mm256_set1_ps(f32::from_bits(ap0 << 16));
                    let ao0 = _mm256_set1_ps(f32::from_bits(ap0 & 0xFFFF_0000));
                    c00 = _mm256_fmadd_ps(ao0, b0_odd, _mm256_fmadd_ps(ae0, b0_even, c00));
                    c01 = _mm256_fmadd_ps(ao0, b1_odd, _mm256_fmadd_ps(ae0, b1_even, c01));

                    let ap1 = *a_ptr.add(1);
                    let ae1 = _mm256_set1_ps(f32::from_bits(ap1 << 16));
                    let ao1 = _mm256_set1_ps(f32::from_bits(ap1 & 0xFFFF_0000));
                    c10 = _mm256_fmadd_ps(ao1, b0_odd, _mm256_fmadd_ps(ae1, b0_even, c10));
                    c11 = _mm256_fmadd_ps(ao1, b1_odd, _mm256_fmadd_ps(ae1, b1_even, c11));

                    let ap2 = *a_ptr.add(2);
                    let ae2 = _mm256_set1_ps(f32::from_bits(ap2 << 16));
                    let ao2 = _mm256_set1_ps(f32::from_bits(ap2 & 0xFFFF_0000));
                    c20 = _mm256_fmadd_ps(ao2, b0_odd, _mm256_fmadd_ps(ae2, b0_even, c20));
                    c21 = _mm256_fmadd_ps(ao2, b1_odd, _mm256_fmadd_ps(ae2, b1_even, c21));

                    let ap3 = *a_ptr.add(3);
                    let ae3 = _mm256_set1_ps(f32::from_bits(ap3 << 16));
                    let ao3 = _mm256_set1_ps(f32::from_bits(ap3 & 0xFFFF_0000));
                    c30 = _mm256_fmadd_ps(ao3, b0_odd, _mm256_fmadd_ps(ae3, b0_even, c30));
                    c31 = _mm256_fmadd_ps(ao3, b1_odd, _mm256_fmadd_ps(ae3, b1_even, c31));
                }

                let row_regs = [
                    (0_usize, c00, c01),
                    (1, c10, c11),
                    (2, c20, c21),
                    (3, c30, c31),
                ];
                for (r, r_lo, r_hi) in row_regs {
                    let base = (row_base + r) * 32 + col_base;
                    let d0 = c_ptr.add(base);
                    let d1 = c_ptr.add(base + 8);
                    if mode == MicrokernelAccumMode::BlockAccum {
                        _mm256_storeu_ps(d0, _mm256_add_ps(_mm256_loadu_ps(d0), r_lo));
                        _mm256_storeu_ps(d1, _mm256_add_ps(_mm256_loadu_ps(d1), r_hi));
                    } else {
                        _mm256_storeu_ps(d0, r_lo);
                        _mm256_storeu_ps(d1, r_hi);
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
unsafe fn aarch64_bfmmla_quad(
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

/// De-interleaves two adjacent `2x2` `BFMMLA` quadrants `(q_left, q_right)` into two contiguous
/// `4`-element `f32` row vectors `(row_even, row_odd)` in registers (`vuzp1q_f64` / `vuzp2q_f64`).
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
unsafe fn transpose_bfmmla_quad_pair(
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
unsafe fn microkernel_aarch64_bfmmla_8x16_hw(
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

/// Zero-spill single-pass `aarch64` `ARMv8.6-A` `FEAT_BF16` (`BFMMLA`) `4x16` (`Tile4x16SkinnyM`)
/// micro-kernel for small-batch (`m <= 4`) autoregressive decode projections (`16` accumulators +
/// `2` `A` vectors + `8` `B` vectors = `26 <= 32` NEON registers in a single pass).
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
unsafe fn microkernel_aarch64_bfmmla_4x16_skinny_hw(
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
unsafe fn dispatch_bfmmla_8x16_mode_with_feat(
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

/// Register-resident `0..num_pc` `KC`-chained `aarch64` `BFMMLA` (`8x16`) hardware kernel keeping
/// all `16` `2x2` `float32x4_t` quadrants in `v0..v15` across every `KC` block without `acc_tile` reloads.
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
unsafe fn microkernel_aarch64_bfmmla_8x16_pc_chain_hw(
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

/// Streams all `0..num_pc` `KC` blocks of an `8x16` (`Tile8x16ZeroSpill`) or `4x16` (`Tile4x16SkinnyM`)
/// `ARMv8.6-A` `BFMMLA` output tile while keeping `q00..q33` register-resident across `pc_blk`.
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
unsafe fn non_temporal_stream_x86_avx512(src_ptr: *const u8, dst_ptr: *mut u8, len: usize) {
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
unsafe fn non_temporal_stream_aarch64_stnp(src_ptr: *const u8, dst_ptr: *mut u8, len: usize) {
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
#[allow(clippy::too_many_lines)]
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
unsafe fn threefry2x32_planar_neon_blocks16(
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
unsafe fn threefry2x32_planar_avx2_blocks32(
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
unsafe fn threefry2x32_planar_avx512_blocks64(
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
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
            blocks64,
            16,
            |b_start, b_cnt| {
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
            },
        );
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

/// Computes `x % span` (`span >= 2`, non-power-of-two) without integer division using Daniel
/// Lemire's exact 32-bit reciprocal multiply-high reduction (`c = floor((2^64 - 1) / span) + 1`).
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

/// Reduces `(hw, lw)` dual Threefry `2x32` words into `minval + (((hw % span) * mult32 + (lw % span)) % span)`
/// using division-free bitwise masking (for power-of-two `span`) or [`lemire_fastmod_u32`].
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
unsafe fn reduce_dual_randint_neon_range(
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

/// Evaluates a `[c_start .. c_start + c_count)` shard of dual-stream `(key_hi, key_lo)` Threefry `2x32`
/// and reduces both `[c_start..c_end)` and `[half_lanes + c_start .. half_lanes + c_end)` in L1 cache
/// via division-free Lemire 32-bit multiply-high reduction (`Phase 6` §9.1).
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
unsafe fn eval_randint_shard_in_l1_with_isa(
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
    static TLS_RANDINT_LO_SCRATCH: std::cell::RefCell<Vec<u32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Evaluates fused single-launch dual-stream Threefry `2x32` `jax.random.randint` into `out`
/// using L1-tiled SIMD generation and division-free Lemire 32-bit multiply-high range reduction
/// (`Phase 6` §9.1).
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
            super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
                blocks64,
                16,
                |b_start, b_cnt| {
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
                },
            );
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

/// Computes `0.5 * 2^(e8m0_raw - 127) = 2^(e8m0_raw - 128)` via integer exponent shift so
/// multiplying `2 * f4e2m1fn(nibble)` produces the exact OCP MX `F4E2M1FN * E8M0` `f32` value.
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

/// Portable scalar reference (`SimdIsaLevel::ScalarPortable`) unpacking `16` packed `F4E2M1FN`x2
/// bytes (`32` 4-bit nibbles) scaled by `e8m0_raw` into `dst32` (`32` `f32` elements).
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
unsafe fn unpack_mxfp4_block32_neon(packed16: *const u8, e8m0_raw: u8, dst32: *mut f32) {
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

/// `x86_64` `AVX-512` (`VBMI` + `BW` + `F`) micro-kernel unpacking `16` packed `F4E2M1FN`x2 bytes
/// (`32` elements) via `_mm512_permutexvar_epi8` 16-entry `F4E2M1FN` nibble LUT +
/// `_mm512_scalef_ps` `E8M0` exponent injection.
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
unsafe fn unpack_mxfp4_block32_avx512(packed16: *const u8, e8m0_raw: u8, dst32: *mut f32) {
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

/// Dequantizes contiguous OCP MX `32`- or `64`-element `F4E2M1FN` blocks + `E8M0FNU` shared block
/// exponents into `out_f32` using multi-versioned SIMD (`AVX-512` / `NEON` / `ScalarPortable`).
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
fn unpack_ironwood_mx_unscaled_f32(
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

    Ok(super::tiled_gemm::batched_tiled_gemm_f32_with_isa(
        &lhs_f32,
        &rhs_f32,
        1,
        m,
        k,
        n,
        isa_override,
    ))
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

        // Phase 1 §4.2: Verify outer-session `accumulate_amx_bf16_32x32_kstream_in_session`
        let outer_session = ScopedAmxTileSession::enter(&cfg32, Some(&release_cnt));
        let mut lhs_kstream = Vec::with_capacity(1024);
        lhs_kstream.extend_from_slice(&a_top);
        lhs_kstream.extend_from_slice(&a_bot);
        lhs_kstream.extend_from_slice(&a_top);
        lhs_kstream.extend_from_slice(&a_bot);
        let mut rhs_kstream = Vec::with_capacity(1024);
        rhs_kstream.extend_from_slice(&b_left);
        rhs_kstream.extend_from_slice(&b_right);
        rhs_kstream.extend_from_slice(&b_left);
        rhs_kstream.extend_from_slice(&b_right);
        let mut c32_stream_ref = [9.0_f32; 1024];
        let mut c32_stream_hw = [9.0_f32; 1024];
        assert!(
            accumulate_amx_bf16_32x32_kstream_in_session(
                &outer_session,
                SimdIsaLevel::ScalarPortable,
                lhs_kstream.get(..100).unwrap_or(&[]),
                &rhs_kstream,
                2,
                true,
                &mut c32_stream_ref,
            )
            .is_err()
        );
        assert!(
            accumulate_amx_bf16_32x32_kstream_in_session(
                &outer_session,
                SimdIsaLevel::ScalarPortable,
                &lhs_kstream,
                rhs_kstream.get(..100).unwrap_or(&[]),
                2,
                true,
                &mut c32_stream_ref,
            )
            .is_err()
        );
        assert!(
            accumulate_amx_bf16_32x32_kstream_in_session(
                &outer_session,
                SimdIsaLevel::ScalarPortable,
                &lhs_kstream,
                &rhs_kstream,
                2,
                true,
                &mut c32_stream_ref,
            )
            .is_ok()
        );
        assert!(
            accumulate_amx_bf16_32x32_kstream_in_session(
                &outer_session,
                SimdIsaLevel::X86AmxBf16,
                &lhs_kstream,
                &rhs_kstream,
                2,
                true,
                &mut c32_stream_hw,
            )
            .is_ok()
        );
        assert_eq!(c32_stream_ref, c32_stream_hw);
        assert!(
            accumulate_amx_bf16_32x32_kstream_in_session(
                &outer_session,
                SimdIsaLevel::X86AmxBf16,
                &lhs_kstream,
                &rhs_kstream,
                1,
                false,
                &mut c32_stream_hw,
            )
            .is_ok()
        );
        drop(outer_session);
        assert_eq!(release_cnt.load(Ordering::Relaxed), 3);

        // Phase 1 §4.3: Verify zero-spill `8x16` (`Tile8x16ZeroSpill`) and `4x16` (`Tile4x16SkinnyM`) `BFMMLA`
        let lhs_q: Vec<u32> = (0..32_u32)
            .map(|i| (0x3F80_u32 + (i % 4) * 0x10) | ((0x3F00_u32 + (i % 3) * 0x20) << 16))
            .collect();
        let rhs_q: Vec<u32> = (0..64_u32)
            .map(|i| (0x3F00_u32 + (i % 5) * 0x10) | ((0xBF00_u32 + (i % 3) * 0x10) << 16))
            .collect();
        let mut c_8x16_tmp = [0.0_f32; 128];
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::Aarch64NeonBf16,
                BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
                lhs_q.get(..8).unwrap_or(&[]),
                &rhs_q,
                2,
                true,
                &mut c_8x16_tmp,
            )
            .is_err()
        );
        assert!(
            accumulate_bfmmla_block_8x16_checked(
                SimdIsaLevel::Aarch64NeonBf16,
                BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
                &lhs_q,
                rhs_q.get(..16).unwrap_or(&[]),
                2,
                true,
                &mut c_8x16_tmp,
            )
            .is_err()
        );
        for shape in [
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            BfmmlaRegisterQuadShape::Tile4x16SkinnyM,
        ] {
            let mut c_ref = [0.25_f32; 128];
            let mut c_hw = [0.25_f32; 128];
            let mut c_nofeat = [0.25_f32; 128];
            assert!(
                dispatch_bfmmla_8x16_tile_checked(
                    SimdIsaLevel::ScalarPortable,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    &mut c_ref,
                )
                .is_ok()
            );
            assert!(
                dispatch_bfmmla_8x16_tile_checked(
                    SimdIsaLevel::Aarch64NeonBf16,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    &mut c_hw,
                )
                .is_ok()
            );
            // SAFETY: `feat_bf16_available == false` forces portable fallback on all hosts.
            let bfmmla_fallback_status = unsafe {
                dispatch_bfmmla_8x16_mode_with_feat(
                    SimdIsaLevel::Aarch64NeonBf16,
                    false,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    MicrokernelAccumMode::DirectAccum,
                    &mut c_nofeat,
                )
            };
            assert!(bfmmla_fallback_status.is_ok());
            for (&a, &b) in c_ref.iter().zip(c_hw.iter()) {
                assert!((a - b).abs() <= 1e-4);
            }
            assert_eq!(c_ref, c_nofeat);

            let mut blk_ref = [5.0_f32; 128];
            let mut blk_hw = [5.0_f32; 128];
            assert!(
                accumulate_bfmmla_block_8x16_checked(
                    SimdIsaLevel::ScalarPortable,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    true,
                    &mut blk_ref,
                )
                .is_ok()
            );
            assert!(
                accumulate_bfmmla_block_8x16_checked(
                    SimdIsaLevel::Aarch64NeonBf16,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    true,
                    &mut blk_hw,
                )
                .is_ok()
            );
            assert!(
                accumulate_bfmmla_block_8x16_checked(
                    SimdIsaLevel::ScalarPortable,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    false,
                    &mut blk_ref,
                )
                .is_ok()
            );
            assert!(
                accumulate_bfmmla_block_8x16_checked(
                    SimdIsaLevel::Aarch64NeonBf16,
                    shape,
                    &lhs_q,
                    &rhs_q,
                    2,
                    false,
                    &mut blk_hw,
                )
                .is_ok()
            );
            for (&a, &b) in blk_ref.iter().zip(blk_hw.iter()) {
                assert!((a - b).abs() <= 2e-4);
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_ironwood_mxfp4_and_mxfp8_block_scaled_simd_parity() {
        // 1. Exhaustive 16-nibble x representative E8M0 scale parity (`ScalarPortable` vs host SIMD)
        let packed16: [u8; 16] = std::array::from_fn(|i| {
            let lo = u8::try_from((i * 2) & 0x0F).unwrap_or(0);
            let hi = u8::try_from((i * 2 + 1) & 0x0F).unwrap_or(0);
            lo | (hi << 4)
        });
        for exp_raw in [0_u8, 1, 2, 120, 126, 127, 128, 134, 254, 255] {
            let mut ref_out = [0.0_f32; 32];
            let mut hw_out = [0.0_f32; 32];
            assert!(
                dequantize_mxfp4_blocks_with_isa(
                    &packed16,
                    &[exp_raw],
                    crate::types::MxScalingBlockSize::Block32OcpMxV1,
                    &mut ref_out,
                    Some(SimdIsaLevel::ScalarPortable),
                )
                .is_ok()
            );
            assert!(
                dequantize_mxfp4_blocks_with_isa(
                    &packed16,
                    &[exp_raw],
                    crate::types::MxScalingBlockSize::Block32OcpMxV1,
                    &mut hw_out,
                    None,
                )
                .is_ok()
            );
            for (&r, &h) in ref_out.iter().zip(hw_out.iter()) {
                if exp_raw == 255 {
                    assert!(r.is_nan() && h.is_nan());
                } else {
                    assert_eq!(r, h);
                }
            }
        }

        // 2. Block-scaled GEMM across `F4E2M1Fn`, `F8E4M3Fn`, `F8E5M2` and `32` / `64` block sizes
        for bsz in [
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            crate::types::MxScalingBlockSize::Block64IronwoodWide,
        ] {
            let k = 64_usize;
            let m = 2_usize;
            let n = 3_usize;
            let k_blks = k / bsz.as_usize();
            let lhs_fp4 = vec![0x32_u8; (m * k) / 2]; // (1.0, 1.5) pairs
            let rhs_fp4 = vec![0x22_u8; (k * n) / 2]; // (1.0, 1.0) pairs (`64 * 3 = 192`, non-multiple of 32!)
            let lhs_sc = vec![128_u8; m * k_blks]; // 2.0
            let rhs_sc = vec![127_u8; k_blks * n]; // 1.0
            let g_ref = eval_ironwood_mx_block_scaled_gemm_with_isa(
                ElementType::F4E2M1Fn,
                &lhs_fp4,
                &lhs_sc,
                ElementType::F4E2M1Fn,
                &rhs_fp4,
                &rhs_sc,
                false,
                bsz,
                m,
                k,
                n,
                Some(SimdIsaLevel::ScalarPortable),
            )
            .unwrap_or_default();
            let g_hw = eval_ironwood_mx_block_scaled_gemm_with_isa(
                ElementType::F4E2M1Fn,
                &lhs_fp4,
                &lhs_sc,
                ElementType::F4E2M1Fn,
                &rhs_fp4,
                &rhs_sc,
                true,
                bsz,
                m,
                k,
                n,
                None,
            )
            .unwrap_or_default();
            assert_eq!(g_ref, g_hw);
            // Each row sums 32 * (1.0 * 2.0) + 32 * (1.5 * 2.0) = 64 + 96 = 160.0!
            assert!(g_hw.iter().all(|&v| (v - 160.0_f32).abs() < 1.0e-5));
        }

        let lhs_e4 = vec![float8::F8E4M3::from_f32(1.5).to_bits(); 2 * 32];
        let rhs_e5 = vec![float8::F8E5M2::from_f32(2.0).to_bits(); 32 * 4];
        let g_fp8 = eval_ironwood_mx_block_scaled_gemm_with_isa(
            ElementType::F8E4M3Fn,
            &lhs_e4,
            &[127, 128],
            ElementType::F8E5M2,
            &rhs_e5,
            &[127; 4],
            false,
            crate::types::MxScalingBlockSize::Block32OcpMxV1,
            2,
            32,
            4,
            None,
        )
        .unwrap_or_default();
        assert_eq!(g_fp8.first().copied(), Some(96.0_f32));
        assert_eq!(g_fp8.get(4).copied(), Some(192.0_f32));

        // Error branches
        let mut bad_buf = [0.0_f32; 16];
        assert!(
            dequantize_mxfp4_blocks_with_isa(
                &[0_u8; 8],
                &[127],
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                &mut bad_buf,
                None,
            )
            .is_err()
        );
        assert!(
            eval_ironwood_mx_block_scaled_gemm_with_isa(
                ElementType::F4E2M1Fn,
                &[],
                &[],
                ElementType::F4E2M1Fn,
                &[],
                &[],
                false,
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                2,
                16,
                2,
                None,
            )
            .is_err()
        );
        assert!(
            eval_ironwood_mx_block_scaled_gemm_with_isa(
                ElementType::F32,
                &[0_u8; 128],
                &[127],
                ElementType::F8E4M3Fn,
                &[0_u8; 32],
                &[127],
                false,
                crate::types::MxScalingBlockSize::Block32OcpMxV1,
                1,
                32,
                1,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn test_lemire_fastmod_and_threefry_randint_exact_parity() {
        for span in [3_u32, 7, 10, 97, 100, 100_003, 0x7FFF_FFFE] {
            let recip = (u64::MAX / u64::from(span)).wrapping_add(1);
            for sample in [0_u32, 1, 2, span - 1, span, span + 1, 0x1234_5678, u32::MAX] {
                assert_eq!(lemire_fastmod_u32(sample, recip, span), sample % span);
            }
        }
        // Large `span = 100_003` (`span^2 > u32::MAX` exercises the 64-bit `sum > u32::MAX` branch!),
        // power-of-two `span = 16`, prime `span = 10`, and degenerate `maxval <= minval`!
        for (min_v, max_v, elems, hl) in [
            (5_i32, 5_i32, 19_usize, 10_usize),
            (-8, 8, 33, 17),
            (-5, 5, 65, 33),
            (0, 100_003, 129, 65),
            (-50, 50, 16_384, 8_192),
        ] {
            let mut ref_out = vec![0_i32; elems];
            let mut hw_out = vec![0_i32; elems];
            threefry2x32_randint_i32_with_isa(
                [0x11, 0x22],
                [0x33, 0x44],
                hl,
                elems,
                min_v,
                max_v,
                &mut ref_out,
                Some(SimdIsaLevel::ScalarPortable),
            );
            threefry2x32_randint_i32_with_isa(
                [0x11, 0x22],
                [0x33, 0x44],
                hl,
                elems,
                min_v,
                max_v,
                &mut hw_out,
                None,
            );
            assert_eq!(ref_out, hw_out);
        }
        let mut empty_out: [i32; 0] = [];
        threefry2x32_randint_i32_with_isa([1, 2], [3, 4], 0, 0, 0, 10, &mut empty_out, None);
        // Exercise `partitionable_xor = true` (`jax_threefry_partitionable`) across SIMD, scalar, short clamping, and parallel paths!
        let mut short_px = [0_u32; 5];
        threefry2x32_stream_u32_with_isa([1, 2], 16, 16, &mut short_px, None, true);
        // SAFETY: Verify planar range wrapper directly on a valid 8-word buffer.
        unsafe {
            let mut pr = [0_u32; 8];
            threefry2x32_planar_range_with_isa(
                [1, 2],
                0,
                4,
                4,
                8,
                8,
                pr.as_mut_ptr(),
                SimdIsaLevel::ScalarPortable,
            );
        }
        for elems in [33_usize, 16_384] {
            let mut px_hw = vec![0_u32; elems];
            let mut px_ref = vec![0_u32; elems];
            threefry2x32_stream_u32_with_isa([5, 9], elems, elems, &mut px_hw, None, true);
            threefry2x32_stream_u32_with_isa(
                [5, 9],
                elems,
                elems,
                &mut px_ref,
                Some(SimdIsaLevel::ScalarPortable),
                true,
            );
            assert_eq!(px_hw, px_ref);

            let mut ri_hw = vec![0_i32; elems];
            let mut ri_ref = vec![0_i32; elems];
            threefry2x32_randint_i32_mode_with_isa(
                [0x11, 0x22],
                [0x33, 0x44],
                elems,
                elems,
                -25,
                75,
                &mut ri_hw,
                None,
                true,
            );
            threefry2x32_randint_i32_mode_with_isa(
                [0x11, 0x22],
                [0x33, 0x44],
                elems,
                elems,
                -25,
                75,
                &mut ri_ref,
                Some(SimdIsaLevel::ScalarPortable),
                true,
            );
            assert_eq!(ri_hw, ri_ref);
        }
    }

    /// Covers short-panel portable `BFMMLA` guards, `bf16` pair bounds propagation, wide-span
    /// Lemire `u64` fallback, and multi-tile clamped `randint` `len0 == 0` / `lane_total == 0` guards.
    #[test]
    fn test_simd_microkernel_short_panels_and_wide_clamped_randint_branches() {
        let mut c_bfmmla = [1.0_f32; 128];
        microkernel_bfmmla_8x16_portable(
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &[0_u32; 4],
            &[],
            1,
            &mut c_bfmmla,
        );
        assert_eq!(
            c_bfmmla.first().copied().unwrap_or(0.0_f32).to_bits(),
            1.0_f32.to_bits()
        );

        let mut c_pair = [0.0_f32; 384];
        assert!(
            dispatch_packed_bf16_pair_microkernel_checked(
                SimdIsaLevel::ScalarPortable,
                &[],
                &[],
                1,
                &mut c_pair,
            )
            .is_err()
        );

        let wide_span = 100_000_u32;
        let wide_recip = (u64::MAX / u64::from(wide_span)).wrapping_add(1);
        let wide_reduced =
            reduce_dual_randint_lemire_i32(99_999, 99_999, -10, wide_span, 96_729, wide_recip);
        assert!((-10..99_990).contains(&wide_reduced));

        let mut zero_lane_out = [7_i32; 4];
        threefry2x32_randint_i32_with_isa([1, 2], [3, 4], 0, 4, 0, 10, &mut zero_lane_out, None);
        assert_eq!(zero_lane_out, [7, 7, 7, 7]);

        let mut clamped_neon = [0_i32; 100];
        let mut clamped_ref = [0_i32; 100];
        threefry2x32_randint_i32_with_isa(
            [5, 6],
            [7, 8],
            400,
            100,
            -5,
            25,
            &mut clamped_neon,
            Some(SimdIsaLevel::Aarch64Neon),
        );
        threefry2x32_randint_i32_with_isa(
            [5, 6],
            [7, 8],
            400,
            100,
            -5,
            25,
            &mut clamped_ref,
            Some(SimdIsaLevel::ScalarPortable),
        );
        assert_eq!(clamped_neon, clamped_ref);
    }

    /// Covers all `Ironwood` `MXFP4` and `FP8` block-scale validation and payload mismatch branches.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_ironwood_mx_dequantize_and_block_scaled_gemm_error_branches() {
        let b32 = crate::types::MxScalingBlockSize::Block32OcpMxV1;
        assert!(dequantize_mxfp4_blocks_with_isa(&[], &[], b32, &mut [], None).is_err());
        let mut out32 = [0.0_f32; 32];
        assert!(
            dequantize_mxfp4_blocks_with_isa(&[0_u8; 8], &[127_u8; 1], b32, &mut out32, None)
                .is_err()
        );
        assert!(
            dequantize_mxfp4_blocks_with_isa(&[0_u8; 16], &[127_u8; 2], b32, &mut out32, None)
                .is_err()
        );

        let p16 = [0_u8; 16];
        let s1 = [127_u8; 1];
        let p4 = [0_u8; 4];
        let empty: &[u8] = &[];
        let f4 = ElementType::F4E2M1Fn;
        for (ld, lb, ls, rd, rb, rs, m, k, n) in [
            (
                f4,
                empty,
                empty,
                f4,
                p16.as_slice(),
                s1.as_slice(),
                0_usize,
                32,
                1,
            ),
            (
                f4,
                p16.as_slice(),
                s1.as_slice(),
                f4,
                empty,
                empty,
                1,
                32,
                0,
            ),
            (
                f4,
                p16.as_slice(),
                s1.as_slice(),
                f4,
                p16.as_slice(),
                s1.as_slice(),
                1,
                48,
                1,
            ),
            (
                f4,
                p16.as_slice(),
                empty,
                f4,
                p16.as_slice(),
                s1.as_slice(),
                1,
                32,
                1,
            ),
            (
                f4,
                p16.as_slice(),
                s1.as_slice(),
                f4,
                p16.as_slice(),
                empty,
                1,
                32,
                1,
            ),
            (
                f4,
                p4.as_slice(),
                s1.as_slice(),
                f4,
                p16.as_slice(),
                s1.as_slice(),
                1,
                32,
                1,
            ),
            (
                ElementType::F8E4M3Fn,
                p4.as_slice(),
                s1.as_slice(),
                f4,
                p16.as_slice(),
                s1.as_slice(),
                1,
                32,
                1,
            ),
            (
                ElementType::F8E5M2,
                p4.as_slice(),
                s1.as_slice(),
                f4,
                p16.as_slice(),
                s1.as_slice(),
                1,
                32,
                1,
            ),
            (
                f4,
                p16.as_slice(),
                s1.as_slice(),
                f4,
                p4.as_slice(),
                s1.as_slice(),
                1,
                32,
                1,
            ),
        ] {
            assert!(
                eval_ironwood_mx_block_scaled_gemm_with_isa(
                    ld, lb, ls, rd, rb, rs, false, b32, m, k, n, None,
                )
                .is_err()
            );
        }
        let mut c128 = [0.0_f32; 128];
        microkernel_bfmmla_8x16_portable(
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &[0_u32; 16],
            &[0_u32; 4],
            1,
            &mut c128,
        );

        // Phase 1 & 2 new kernels: `64x32` AMX-BF16 pc_chain, `16x32` Zen 4 AVX-512_BF16 pc_chain,
        // `8x16` BFMMLA pc_chain, and `non_temporal_bar2_stream_copy` across `ScalarPortable` + detected ISA.
        let cfg32 = AmxTileConfigPalette1::for_32x32_bf16();
        let sess64 = ScopedAmxTileSession::enter(&cfg32, None);
        let one_pair = 0x3F80_3F80_u32; // `(1.0_bf16, 1.0_bf16)`
        let a0_pc = vec![one_pair; 2 * 512];
        let a1_pc = vec![0x4000_4000_u32; 2 * 512]; // `(2.0_bf16, 2.0_bf16)`
        let b_pc = vec![one_pair; 2 * 512];
        let mut c0_ref = [0.0_f32; 1024];
        let mut c1_ref = [0.0_f32; 1024];
        accumulate_amx_bf16_64x32_pc_chain_in_session(
            &sess64,
            SimdIsaLevel::ScalarPortable,
            &a0_pc,
            &a1_pc,
            &b_pc,
            512,
            512,
            0,
            2,
            64,
            32,
            &mut c0_ref,
            &mut c1_ref,
        );
        assert!(c0_ref.iter().all(|&v| (v - 64.0).abs() < 1e-4));
        assert!(c1_ref.iter().all(|&v| (v - 128.0).abs() < 1e-4));
        let mut c0_hw = [0.0_f32; 1024];
        let mut c1_hw = [0.0_f32; 1024];
        accumulate_amx_bf16_64x32_pc_chain_in_session(
            &sess64,
            SimdIsaLevel::X86AmxBf16,
            &a0_pc,
            &a1_pc,
            &b_pc,
            512,
            512,
            0,
            2,
            64,
            32,
            &mut c0_hw,
            &mut c1_hw,
        );
        assert_eq!(c0_hw, c0_ref);
        assert_eq!(c1_hw, c1_ref);
        // Short buffer fallback branch on `64x32`
        let mut c0_short = [0.0_f32; 1024];
        let mut c1_short = [0.0_f32; 1024];
        accumulate_amx_bf16_64x32_pc_chain_in_session(
            &sess64,
            SimdIsaLevel::X86AmxBf16,
            &[0_u32; 8],
            &a1_pc,
            &b_pc,
            512,
            512,
            0,
            1,
            32,
            32,
            &mut c0_short,
            &mut c1_short,
        );

        let a_zen = vec![one_pair; 2 * 4 * 16];
        let b_zen = vec![one_pair; 2 * 4 * 32];
        let mut c_zen_port = [0.0_f32; 512];
        assert!(
            accumulate_avx512_bf16_16x32_pc_chain(
                SimdIsaLevel::ScalarPortable,
                Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm,
                &a_zen,
                &b_zen,
                64,
                128,
                0,
                2,
                16,
                8,
                &mut c_zen_port,
            )
            .is_ok()
        );
        assert!(c_zen_port.iter().all(|&v| (v - 16.0).abs() < 1e-4));
        let mut c_zen_hw = [0.0_f32; 512];
        assert!(
            accumulate_avx512_bf16_16x32_pc_chain(
                SimdIsaLevel::X86Avx512Bf16,
                Avx512Bf16Zen4TileShape::Tile16x32ZeroSpillZmm,
                &a_zen,
                &b_zen,
                64,
                128,
                0,
                2,
                16,
                8,
                &mut c_zen_hw,
            )
            .is_ok()
        );
        assert_eq!(c_zen_hw, c_zen_port);
        let mut c_zen_skinny = [0.0_f32; 512];
        assert!(
            accumulate_avx512_bf16_16x32_pc_chain(
                SimdIsaLevel::X86Avx512Bf16,
                Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
                &a_zen,
                &b_zen,
                64,
                128,
                0,
                2,
                16,
                8,
                &mut c_zen_skinny,
            )
            .is_ok()
        );
        assert!(
            c_zen_skinny
                .iter()
                .take(256)
                .all(|&v| (v - 16.0).abs() < 1e-4)
        );
        assert!(c_zen_skinny.iter().skip(256).all(|&v| v == 0.0));
        assert!(
            accumulate_avx512_bf16_16x32_pc_chain(
                SimdIsaLevel::ScalarPortable,
                Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
                &[0_u32; 4],
                &b_zen,
                64,
                128,
                0,
                1,
                8,
                8,
                &mut c_zen_skinny,
            )
            .is_err()
        );
        assert!(
            accumulate_avx512_bf16_16x32_pc_chain(
                SimdIsaLevel::ScalarPortable,
                Avx512Bf16Zen4TileShape::Tile8x32SkinnyM,
                &a_zen,
                &[0_u32; 4],
                64,
                128,
                0,
                1,
                8,
                8,
                &mut c_zen_skinny,
            )
            .is_err()
        );

        // `accumulate_bfmmla_8x16_pc_chain`: `kc_quads = 3` (`k = 24, kc_step = 12, num_pc = 2`) exercises both
        // the `while kq + 1 < kc_quads` double-buffered pair AND the `kq < kc_quads` odd tail!
        let a_bfm = vec![one_pair; 2 * 3 * 16];
        let b_bfm = vec![one_pair; 2 * 3 * 32];
        let mut c_bfm_port = [0.0_f32; 128];
        accumulate_bfmmla_8x16_pc_chain(
            SimdIsaLevel::ScalarPortable,
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &a_bfm,
            &b_bfm,
            48,
            96,
            0,
            2,
            24,
            12,
            &mut c_bfm_port,
        );
        assert!(c_bfm_port.iter().all(|&v| (v - 24.0).abs() < 1e-4));
        let mut c_bfm_hw = [0.0_f32; 128];
        accumulate_bfmmla_8x16_pc_chain(
            SimdIsaLevel::detect_host(),
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &a_bfm,
            &b_bfm,
            48,
            96,
            0,
            2,
            24,
            12,
            &mut c_bfm_hw,
        );
        assert_eq!(c_bfm_hw, c_bfm_port);
        // Short buffer fallback + skinny `Tile4x16SkinnyM` branch
        let mut c_bfm_skinny = [0.0_f32; 128];
        accumulate_bfmmla_8x16_pc_chain(
            SimdIsaLevel::detect_host(),
            BfmmlaRegisterQuadShape::Tile4x16SkinnyM,
            &a_bfm,
            &b_bfm,
            48,
            96,
            0,
            2,
            24,
            12,
            &mut c_bfm_skinny,
        );
        assert!(
            c_bfm_skinny
                .iter()
                .take(64)
                .all(|&v| (v - 24.0).abs() < 1e-4)
        );
        let mut c_bfm_short = [0.0_f32; 128];
        accumulate_bfmmla_8x16_pc_chain(
            SimdIsaLevel::detect_host(),
            BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
            &[0_u32; 4],
            &b_bfm,
            48,
            96,
            0,
            1,
            12,
            12,
            &mut c_bfm_short,
        );

        // `non_temporal_bar2_stream_copy` aligned (140 B = 2x64 + 12 tail), unaligned, temporal, portable, and error
        {
            /// 64-byte-aligned 256-byte test buffer for BAR2 non-temporal streaming store tests.
            #[repr(align(64))]
            struct Aligned256([u8; 256]);

            let src_nt: Vec<u8> = (0_u8..140).collect();
            let mut dst_nt = Aligned256([0_u8; 256]);
            assert!(
                non_temporal_bar2_stream_copy(
                    &src_nt,
                    &mut dst_nt.0[..16],
                    Bar2WriteCombineMode::NonTemporalSimdStream64B,
                    SimdIsaLevel::detect_host(),
                )
                .is_err()
            );
            assert_eq!(
                non_temporal_bar2_stream_copy(
                    &src_nt,
                    &mut dst_nt.0,
                    Bar2WriteCombineMode::NonTemporalSimdStream64B,
                    SimdIsaLevel::detect_host(),
                ),
                Ok(140)
            );
            assert_eq!(&dst_nt.0[..140], src_nt.as_slice());
            // Unaligned destination (`+1`) fallback branch
            let mut dst_unaligned = Aligned256([0_u8; 256]);
            assert_eq!(
                non_temporal_bar2_stream_copy(
                    &src_nt,
                    &mut dst_unaligned.0[1..],
                    Bar2WriteCombineMode::NonTemporalSimdStream64B,
                    SimdIsaLevel::detect_host(),
                ),
                Ok(140)
            );
            assert_eq!(&dst_unaligned.0[1..141], src_nt.as_slice());
            // Exact multiple of 64 (128 B, `rem_off == len` branch) + TemporalCached + ScalarPortable
            let mut dst_128 = Aligned256([0_u8; 256]);
            let src_128 = src_nt.get(..128).unwrap_or(&[]);
            assert_eq!(
                non_temporal_bar2_stream_copy(
                    src_128,
                    &mut dst_128.0,
                    Bar2WriteCombineMode::NonTemporalSimdStream64B,
                    SimdIsaLevel::detect_host(),
                ),
                Ok(128)
            );
            assert_eq!(&dst_128.0[..128], src_128);
            assert_eq!(
                non_temporal_bar2_stream_copy(
                    &src_nt,
                    &mut dst_128.0,
                    Bar2WriteCombineMode::TemporalCached,
                    SimdIsaLevel::ScalarPortable,
                ),
                Ok(140)
            );
            assert_eq!(
                non_temporal_bar2_stream_copy(
                    &src_nt,
                    &mut dst_128.0,
                    Bar2WriteCombineMode::NonTemporalSimdStream64B,
                    SimdIsaLevel::ScalarPortable,
                ),
                Ok(140)
            );
            let mut short_tile = [0.0_f32; 128];
            accumulate_bfmmla_8x16_pc_chain(
                SimdIsaLevel::detect_host(),
                BfmmlaRegisterQuadShape::Tile8x16ZeroSpill,
                &[0_u32; 32],
                &[],
                16,
                32,
                0,
                1,
                4,
                4,
                &mut short_tile,
            );
        }
    }
}
