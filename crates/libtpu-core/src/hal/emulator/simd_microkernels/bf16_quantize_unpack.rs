//! NEON, AVX2, and AVX-512 `BF16`/`FP8` quantization and fast byte-cast micro-kernels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
        #[cfg(target_arch = "wasm32")]
        {
            if cfg!(target_feature = "simd128") {
                // SAFETY: Bounds verified above and `simd128` is enabled on `wasm32`.
                unsafe {
                    unpack_bf16_wasm_simd128_chunks8(
                        bf16_bytes.as_ptr(),
                        dst.as_mut_ptr(),
                        elem_count,
                    )
                }
            } else {
                0_usize
            }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            target_arch = "wasm32"
        )))]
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
pub(super) unsafe fn quantize_f32_to_bf16_neon_chunks8(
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
pub(super) unsafe fn quantize_f32_to_bf16_avx512_chunks32(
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
pub(super) unsafe fn quantize_f32_to_bf16_avx2_chunks8(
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

/// Quantizes `values` (`&[f32]`) into raw little-endian `BF16` bytes (`dst_bytes`, `2` B/element) using IEEE-754 round-to-nearest-even (`_mm512_cvtne2ps_pbh`, `AVX2`,
///
/// `NEON`, or `ScalarPortable`).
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
        #[cfg(target_arch = "wasm32")]
        {
            if cfg!(target_feature = "simd128") {
                // SAFETY: `elem_count` clamped above and `simd128` is enabled on `wasm32`.
                unsafe {
                    quantize_f32_to_bf16_wasm_simd128_chunks8(
                        values.as_ptr(),
                        dst_bytes.as_mut_ptr(),
                        elem_count,
                    )
                }
            } else {
                0_usize
            }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            target_arch = "wasm32"
        )))]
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

/// `x86_64` `AVX-512 VBMI` 64-lane `FP8 -> BF16` (`u16`) 128-entry byte-LUT register expansion (`_mm512_permutex2var_epi8`,
///
/// decoding `64` `FP8` bytes per loop step with zero memory gathers).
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
pub(super) unsafe fn unpack_fp8_to_bf16_avx512_vbmi_chunks64(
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

/// `x86_64` `AVX-512BW` 32-lane `FP8 -> BF16` (`u16`) register-LUT table-permute unpacker (`_mm512_permutex2var_epi16` across eight `__m512i` table registers,
///
/// zero scalar memory loads).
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
pub(super) unsafe fn unpack_fp8_to_bf16_avx512bw_chunks32(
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

/// Unpacks raw `FP8` (`F8E4M3FN` when `!is_e5m2`,
///
/// `F8E5M2` when `is_e5m2`) bytes directly into `BF16` (`u16`) bits using `AVX-512BW` `_mm512_permutex2var_epi16` or L1 LUT fallback.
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
pub(super) unsafe fn stream_copy_avx2_aligned(src: &[u8], dst: &mut [u8]) {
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
    dst.get_mut(vec_end..n)
        .unwrap_or(&mut [])
        .copy_from_slice(src.get(vec_end..n).unwrap_or(&[]));
}

/// Non-temporal `AVX-512F` (`_mm512_stream_si512` + `_mm_sfence`) 64-byte write-combining burst
/// copy for `64`-byte-aligned `dst` apertures (`>= 256 KiB` BAR2 / H2D staging stripes).
///
/// # Arguments
///
/// * `src` - Source slice of length `n`.
/// * `dst` - `64`-byte-aligned destination slice of length `n`.
///
/// # Safety
///
/// Caller must ensure `avx512f` is available on the running `x86_64` CPU and `dst` is `64`-byte aligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[clippy::msrv = "1.89"]
pub(super) unsafe fn stream_copy_avx512_aligned(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::{_mm_sfence, _mm512_loadu_si512, _mm512_stream_si512};
    let n = src.len().min(dst.len());
    let vec_end = n & !63_usize;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut off = 0_usize;
    while off < vec_end {
        // SAFETY: `off + 64 <= n`, `s_ptr` is readable, and `d_ptr.add(off)` is `64`-byte aligned.
        unsafe {
            if off + 256 < vec_end {
                prefetch_read_l1(s_ptr.add(off + 256));
            }
            let v = _mm512_loadu_si512(s_ptr.add(off).cast());
            _mm512_stream_si512(d_ptr.add(off).cast(), v);
        }
        off += 64;
    }
    _mm_sfence();
    dst.get_mut(vec_end..n)
        .unwrap_or(&mut [])
        .copy_from_slice(src.get(vec_end..n).unwrap_or(&[]));
}

/// Non-temporal `aarch64` (`stnp q0, q1` x2 + `dmb ishst`) 64-byte write-combining burst copy
/// for `16`-byte-aligned `dst` apertures (`>= 256 KiB` BAR2 / H2D staging stripes).
///
/// # Arguments
///
/// * `src` - Source slice of length `n`.
/// * `dst` - `16`-byte-aligned destination slice of length `n`.
///
/// # Safety
///
/// Caller must ensure `neon` is available on the running `aarch64` CPU and `dst` is `16`-byte aligned.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn stream_copy_aarch64_stnp_aligned(src: &[u8], dst: &mut [u8]) {
    let n = src.len().min(dst.len());
    let vec_end = n & !63_usize;
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut off = 0_usize;
    while off < vec_end {
        // SAFETY: `off + 64 <= n`, `s_ptr.add(off)` is readable for `64` B, and `d_ptr.add(off)`
        // is `16`-byte aligned as required by `stnp` of `128`-bit `Q` registers.
        unsafe {
            let sp = s_ptr.add(off);
            let dp = d_ptr.add(off);
            core::arch::asm!(
                "ldp q0, q1, [{sp}]",
                "ldp q2, q3, [{sp}, #32]",
                "stnp q0, q1, [{dp}]",
                "stnp q2, q3, [{dp}, #32]",
                sp = in(reg) sp,
                dp = in(reg) dp,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                options(nostack),
            );
        }
        off += 64;
    }
    // SAFETY: `dmb ishst` drains non-temporal write-combining buffers across the inner-shareable domain.
    unsafe {
        core::arch::asm!("dmb ishst", options(nostack, nomem));
    }
    dst.get_mut(vec_end..n)
        .unwrap_or(&mut [])
        .copy_from_slice(src.get(vec_end..n).unwrap_or(&[]));
}

/// Copies `src` into `dst` using 64-byte non-temporal write-combining bursts when `n >= 262_144`.
///
/// Dispatches `_mm512_stream_si512` / `_mm256_stream_si256` on `x86_64` and `stnp` + `dmb ishst`
/// on `aarch64` when `isa != ScalarPortable`, or standard cache-line `copy_from_slice` otherwise.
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
                let tz = (d_sub.as_mut_ptr() as usize).trailing_zeros();
                if isa != SimdIsaLevel::ScalarPortable
                    && n >= 262_144
                    && tz >= 6
                    && std::arch::is_x86_feature_detected!("avx512f")
                {
                    // SAFETY: Runtime `avx512f` detection succeeded and `d_sub` is `64`-byte aligned.
                    unsafe {
                        stream_copy_avx512_aligned(s_sub, d_sub);
                    }
                    return;
                }
                if isa != SimdIsaLevel::ScalarPortable
                    && n >= 262_144
                    && tz >= 5
                    && std::arch::is_x86_feature_detected!("avx2")
                {
                    // SAFETY: Runtime `avx2` detection succeeded and `d_sub` is `32`-byte aligned.
                    unsafe {
                        stream_copy_avx2_aligned(s_sub, d_sub);
                    }
                    return;
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if isa != SimdIsaLevel::ScalarPortable
                    && n >= 262_144
                    && (d_sub.as_mut_ptr() as usize).trailing_zeros() >= 4
                    && std::arch::is_aarch64_feature_detected!("neon")
                {
                    // SAFETY: Runtime `neon` detection succeeded and `d_sub` is `16`-byte aligned.
                    unsafe {
                        stream_copy_aarch64_stnp_aligned(s_sub, d_sub);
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

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{SimdIsaLevel, stream_copy_bytes_chunk_with_isa};

    #[repr(align(64))]
    #[derive(Clone, Copy)]
    struct Aligned64Chunk([u8; 64]);

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
        let len = 262_211_usize;
        let chunks = len.div_ceil(64);
        let mut src = vec![0_u8; len];
        for (i, b) in src.iter_mut().enumerate() {
            *b = u8::try_from(i % 251).unwrap_or(0);
        }
        let mut raw_simd = vec![Aligned64Chunk([0_u8; 64]); chunks];
        let mut raw_scalar = vec![Aligned64Chunk([0_u8; 64]); chunks];
        // SAFETY: `Aligned64Chunk` is `#[repr(align(64))]` over `[u8; 64]` (`size == 64`).
        let dst_simd =
            unsafe { std::slice::from_raw_parts_mut(raw_simd.as_mut_ptr().cast::<u8>(), len) };
        // SAFETY: `Aligned64Chunk` is `#[repr(align(64))]` over `[u8; 64]` (`size == 64`).
        let dst_scalar =
            unsafe { std::slice::from_raw_parts_mut(raw_scalar.as_mut_ptr().cast::<u8>(), len) };
        stream_copy_bytes_chunk_with_isa(&src, dst_simd, SimdIsaLevel::detect_host());
        stream_copy_bytes_chunk_with_isa(&src, dst_scalar, SimdIsaLevel::ScalarPortable);
        assert_eq!(dst_simd, dst_scalar);
        assert_eq!(dst_simd, src.as_slice());
        assert_eq!(
            raw_simd.first().map(|c| c.0),
            raw_scalar.first().map(|c| c.0)
        );
    }
}
