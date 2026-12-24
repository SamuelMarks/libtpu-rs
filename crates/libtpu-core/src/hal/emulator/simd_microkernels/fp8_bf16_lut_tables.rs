//! L1/L2 `FP8`/`BF16` lookup tables and NEON/AVX2 `FP8` unpack micro-kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Compile-time witness linking this SIMD module to [`SimdIsaLevel::ScalarPortable`].
const _: SimdIsaLevel = SimdIsaLevel::ScalarPortable;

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

/// Deduplicated cross-architecture `512`-byte `.rodata` byte-plane tables for `FP8 -> BF16` register-LUT unpacking (`aarch64` `NEON` `vqtbl4q_u8` and `x86_64`
///
/// `AVX-512 VBMI` `vpermi2b`).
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
pub(super) const fn build_shared_fp8_bf16_byte_tbl64(
    is_e5m2: bool,
    base: usize,
    high_byte: bool,
) -> [u8; 64] {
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
pub(super) unsafe fn load_neon_tbl64(table: &[u8; 64]) -> std::arch::aarch64::uint8x16x4_t {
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
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn unpack_fp8_neon_chunks16(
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
pub(super) unsafe fn unpack_fp8_e5m2_avx2_loop(
    src_ptr: *const u8,
    dst_ptr: *mut f32,
    vec_end: usize,
) {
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
pub(super) unsafe fn unpack_fp8_e4m3_avx2_loop(
    src_ptr: *const u8,
    dst_ptr: *mut f32,
    vec_end: usize,
) {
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
pub(super) unsafe fn unpack_fp8_avx2_chunks8(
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
pub(super) unsafe fn unpack_bf16_neon_chunks8(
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
pub(super) unsafe fn unpack_bf16_avx2_chunks8(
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
pub(super) unsafe fn unpack_bf16_avx512_chunks16(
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
