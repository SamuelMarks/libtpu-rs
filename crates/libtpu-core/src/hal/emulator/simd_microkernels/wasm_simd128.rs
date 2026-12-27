//! `WebAssembly` `simd128` (+ `relaxed-simd`) `4x12` GEMM, `BF16`, `FP8`/`MXFP4` LUT,
//! online-softmax dot/AXPY, and 20-round `ThreeFry2x32` micro-kernels (`SimdIsaLevel::WasmSimd128`)
//! with bit-exact `SimdIsaLevel::ScalarPortable` reference twins.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Compile-time witness linking this SIMD module to [`SimdIsaLevel::ScalarPortable`].
const _: SimdIsaLevel = SimdIsaLevel::ScalarPortable;

/// Architecture-independent `4x12` packed `f32` micro-kernel twin for [`SimdIsaLevel::WasmSimd128`].
///
/// Matches `(MR, NR) = (4, 12)` and [`SimdIsaLevel::ScalarPortable`] accumulation order.
///
/// # Arguments
///
/// * `lhs_panel` - Packed `4 x kc` left-hand `f32` panel (`len >= kc * 4`).
/// * `rhs_panel` - Packed `kc x 12` right-hand `f32` panel (`len >= kc * 12`).
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] governing accumulator initialization/epilogue.
/// * `c48` - Mutable `48`-element (`4 x 12` row-major) output tile buffer.
pub(super) fn microkernel_wasm_simd128_portable(
    lhs_panel: &[f32],
    rhs_panel: &[f32],
    kc: usize,
    mode: MicrokernelAccumMode,
    c48: &mut [f32; 48],
) {
    let mut acc = match mode {
        MicrokernelAccumMode::DirectAccum => *c48,
        MicrokernelAccumMode::BlockOverwrite | MicrokernelAccumMode::BlockAccum => [0.0_f32; 48],
    };
    for p in 0..kc {
        let a_sub = lhs_panel.get(p * 4..p * 4 + 4).unwrap_or(&[]);
        let b_sub = rhs_panel.get(p * 12..p * 12 + 12).unwrap_or(&[]);
        if let (Some(&[a0, a1, a2, a3]), Some(b12)) =
            (a_sub.first_chunk::<4>(), b_sub.first_chunk::<12>())
        {
            let rows = [a0, a1, a2, a3];
            for (r_idx, &av) in rows.iter().enumerate() {
                let row_dst = acc.get_mut(r_idx * 12..(r_idx + 1) * 12).unwrap_or(&mut []);
                for (dst, &bv) in row_dst.iter_mut().zip(b12.iter()) {
                    *dst = av.mul_add(bv, *dst);
                }
            }
        }
    }
    match mode {
        MicrokernelAccumMode::DirectAccum | MicrokernelAccumMode::BlockOverwrite => {
            *c48 = acc;
        }
        MicrokernelAccumMode::BlockAccum => {
            for (dst, &src) in c48.iter_mut().zip(acc.iter()) {
                *dst += src;
            }
        }
    }
}

/// Evaluates `a * b + c` across 4 `f32` lanes on `wasm32` `simd128`, automatically upgrading to
/// single-instruction `f32x4_relaxed_madd` when `+relaxed-simd` is enabled.
///
/// # Arguments
///
/// * `a` - Multiplier `v128` (`f32x4`).
/// * `b` - Multiplicand `v128` (`f32x4`).
/// * `c` - Accumulator `v128` (`f32x4`).
#[cfg(target_arch = "wasm32")]
#[inline]
fn wasm_f32x4_madd(
    a: core::arch::wasm32::v128,
    b: core::arch::wasm32::v128,
    c: core::arch::wasm32::v128,
) -> core::arch::wasm32::v128 {
    #[cfg(target_feature = "relaxed-simd")]
    {
        core::arch::wasm32::f32x4_relaxed_madd(a, b, c)
    }
    #[cfg(not(target_feature = "relaxed-simd"))]
    {
        core::arch::wasm32::f32x4_add(core::arch::wasm32::f32x4_mul(a, b), c)
    }
}

/// `wasm32` `simd128` `4x12` register-blocked `f32` GEMM micro-kernel (`12` `v128` accumulators
/// `c00..c32` + `3` `b` vectors + `1` broadcast `a` = `16` Wasm `v128` locals, zero stack spills).
///
/// # Arguments
///
/// * `lhs_ptr` - Pointer to `4 x kc` packed `f32` left-hand panel.
/// * `rhs_ptr` - Pointer to `kc x 12` packed `f32` right-hand panel.
/// * `kc` - Inner contraction panel depth.
/// * `mode` - [`MicrokernelAccumMode`] accumulator initialization/epilogue mode.
/// * `c48` - Mutable `48`-element (`4 x 12`) `f32` accumulator tile.
///
/// # Safety
///
/// Caller must ensure `simd128` is available, `lhs_ptr` is valid for `kc * 4` `f32` reads, and
/// `rhs_ptr` is valid for `kc * 12` `f32` reads.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
#[allow(clippy::too_many_lines)]
pub(super) unsafe fn microkernel_wasm_simd128_4x12_mode(
    lhs_ptr: *const f32,
    rhs_ptr: *const f32,
    kc: usize,
    mode: MicrokernelAccumMode,
    c48: &mut [f32; 48],
) {
    use core::arch::wasm32::{f32x4_add, f32x4_splat, v128_load, v128_store};
    let c_ptr = c48.as_mut_ptr();
    // SAFETY: `c48` has 48 valid `f32` elements (`12 x v128`) and caller verified `lhs_ptr`/`rhs_ptr` bounds.
    unsafe {
        let z = f32x4_splat(0.0_f32);
        let (
            mut c00,
            mut c01,
            mut c02,
            mut c10,
            mut c11,
            mut c12,
            mut c20,
            mut c21,
            mut c22,
            mut c30,
            mut c31,
            mut c32,
        ) = if mode == MicrokernelAccumMode::DirectAccum {
            (
                v128_load(c_ptr.cast()),
                v128_load(c_ptr.add(4).cast()),
                v128_load(c_ptr.add(8).cast()),
                v128_load(c_ptr.add(12).cast()),
                v128_load(c_ptr.add(16).cast()),
                v128_load(c_ptr.add(20).cast()),
                v128_load(c_ptr.add(24).cast()),
                v128_load(c_ptr.add(28).cast()),
                v128_load(c_ptr.add(32).cast()),
                v128_load(c_ptr.add(36).cast()),
                v128_load(c_ptr.add(40).cast()),
                v128_load(c_ptr.add(44).cast()),
            )
        } else {
            (z, z, z, z, z, z, z, z, z, z, z, z)
        };

        for p in 0..kc {
            let ap = lhs_ptr.add(p * 4);
            let bp = rhs_ptr.add(p * 12);
            let b0 = v128_load(bp.cast());
            let b1 = v128_load(bp.add(4).cast());
            let b2 = v128_load(bp.add(8).cast());

            let a0 = f32x4_splat(*ap);
            c00 = wasm_f32x4_madd(a0, b0, c00);
            c01 = wasm_f32x4_madd(a0, b1, c01);
            c02 = wasm_f32x4_madd(a0, b2, c02);

            let a1 = f32x4_splat(*ap.add(1));
            c10 = wasm_f32x4_madd(a1, b0, c10);
            c11 = wasm_f32x4_madd(a1, b1, c11);
            c12 = wasm_f32x4_madd(a1, b2, c12);

            let a2 = f32x4_splat(*ap.add(2));
            c20 = wasm_f32x4_madd(a2, b0, c20);
            c21 = wasm_f32x4_madd(a2, b1, c21);
            c22 = wasm_f32x4_madd(a2, b2, c22);

            let a3 = f32x4_splat(*ap.add(3));
            c30 = wasm_f32x4_madd(a3, b0, c30);
            c31 = wasm_f32x4_madd(a3, b1, c31);
            c32 = wasm_f32x4_madd(a3, b2, c32);
        }

        if mode == MicrokernelAccumMode::BlockAccum {
            c00 = f32x4_add(v128_load(c_ptr.cast()), c00);
            c01 = f32x4_add(v128_load(c_ptr.add(4).cast()), c01);
            c02 = f32x4_add(v128_load(c_ptr.add(8).cast()), c02);
            c10 = f32x4_add(v128_load(c_ptr.add(12).cast()), c10);
            c11 = f32x4_add(v128_load(c_ptr.add(16).cast()), c11);
            c12 = f32x4_add(v128_load(c_ptr.add(20).cast()), c12);
            c20 = f32x4_add(v128_load(c_ptr.add(24).cast()), c20);
            c21 = f32x4_add(v128_load(c_ptr.add(28).cast()), c21);
            c22 = f32x4_add(v128_load(c_ptr.add(32).cast()), c22);
            c30 = f32x4_add(v128_load(c_ptr.add(36).cast()), c30);
            c31 = f32x4_add(v128_load(c_ptr.add(40).cast()), c31);
            c32 = f32x4_add(v128_load(c_ptr.add(44).cast()), c32);
        }

        v128_store(c_ptr.cast(), c00);
        v128_store(c_ptr.add(4).cast(), c01);
        v128_store(c_ptr.add(8).cast(), c02);
        v128_store(c_ptr.add(12).cast(), c10);
        v128_store(c_ptr.add(16).cast(), c11);
        v128_store(c_ptr.add(20).cast(), c12);
        v128_store(c_ptr.add(24).cast(), c20);
        v128_store(c_ptr.add(28).cast(), c21);
        v128_store(c_ptr.add(32).cast(), c22);
        v128_store(c_ptr.add(36).cast(), c30);
        v128_store(c_ptr.add(40).cast(), c31);
        v128_store(c_ptr.add(44).cast(), c32);
    }
}

/// Portable `BF16 -> F32` 8-element chunk unpacker twin matching [`SimdIsaLevel::WasmSimd128`].
///
/// # Arguments
///
/// * `bf16_bytes` - Little-endian `BF16` byte slice (`len >= elem_count * 2`).
/// * `dst` - Destination `f32` slice (`len >= elem_count`).
///
/// # Returns
///
/// Number of `f32` elements unpacked in `8`-element vector chunks.
pub fn unpack_bf16_wasm_simd128_portable(bf16_bytes: &[u8], dst: &mut [f32]) -> usize {
    let elems = (bf16_bytes.len() / 2).min(dst.len());
    let vec_n = elems & !7_usize;
    for (chunk, out_chunk) in bf16_bytes
        .get(..vec_n * 2)
        .unwrap_or(&[])
        .chunks_exact(16)
        .zip(dst.get_mut(..vec_n).unwrap_or(&mut []).chunks_exact_mut(8))
    {
        for (pair, slot) in chunk.chunks_exact(2).zip(out_chunk.iter_mut()) {
            let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
            *slot = f32::from_bits(u32::from(u16::from_le_bytes([b0, b1])) << 16);
        }
    }
    vec_n
}

/// `wasm32` `simd128` `u16x8` shift-unpacking `BF16 -> F32` micro-kernel (`8` elements/step).
///
/// # Arguments
///
/// * `src_bytes` - Source little-endian `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `dst_f32` - Destination `f32` pointer (`>= elem_count` floats).
/// * `elem_count` - Number of elements available.
///
/// # Safety
///
/// Caller must ensure `simd128` is available, `src_bytes` has `>= elem_count * 2` readable bytes,
/// and `dst_f32` has `>= elem_count` writable `f32` slots.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn unpack_bf16_wasm_simd128_chunks8(
    src_bytes: *const u8,
    dst_f32: *mut f32,
    elem_count: usize,
) -> usize {
    use core::arch::wasm32::{
        u32x4_extend_high_u16x8, u32x4_extend_low_u16x8, u32x4_shl, v128_load, v128_store,
    };
    let vec_n = elem_count & !7_usize;
    let mut i = 0_usize;
    // SAFETY: Caller verified `src_bytes` (`>= vec_n * 2` bytes) and `dst_f32` (`>= vec_n` floats).
    unsafe {
        while i < vec_n {
            let raw8 = v128_load(src_bytes.add(i * 2).cast());
            let lo = u32x4_shl(u32x4_extend_low_u16x8(raw8), 16);
            let hi = u32x4_shl(u32x4_extend_high_u16x8(raw8), 16);
            v128_store(dst_f32.add(i).cast(), lo);
            v128_store(dst_f32.add(i + 4).cast(), hi);
            i += 8;
        }
    }
    vec_n
}

/// Portable IEEE-754 RNE `F32 -> BF16` 8-element chunk quantizer twin matching
/// [`SimdIsaLevel::WasmSimd128`] and [`SimdIsaLevel::ScalarPortable`].
///
/// # Arguments
///
/// * `values` - Input `f32` slice.
/// * `dst_bytes` - Destination little-endian `BF16` byte buffer (`len >= values.len() * 2`).
///
/// # Returns
///
/// Number of `f32` elements quantized in `8`-element chunks.
pub fn quantize_f32_slice_to_bf16_bytes_wasm_simd128_portable(
    values: &[f32],
    dst_bytes: &mut [u8],
) -> usize {
    let elems = values.len().min(dst_bytes.len() / 2);
    let vec_n = elems & !7_usize;
    for (&val, dst_pair) in values.get(..vec_n).unwrap_or(&[]).iter().zip(
        dst_bytes
            .get_mut(..vec_n * 2)
            .unwrap_or(&mut [])
            .chunks_exact_mut(2),
    ) {
        let bits = val.to_bits();
        #[allow(clippy::cast_possible_truncation)]
        let bf16_u16 = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            (((bits >> 16) | 0x0040) & 0xFFFF) as u16
        } else {
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7FFF + lsb);
            (rounded >> 16) as u16
        };
        let le = bf16_u16.to_le_bytes();
        dst_pair.copy_from_slice(&le);
    }
    vec_n
}

/// `wasm32` `simd128` 8-lane IEEE-754 RNE `F32 -> BF16` quantizer (`8` floats -> `16` bytes/step).
///
/// # Arguments
///
/// * `src_f32` - Source `f32` pointer (`>= elem_count` floats).
/// * `dst_bytes` - Destination `BF16` byte pointer (`>= elem_count * 2` bytes).
/// * `elem_count` - Number of elements available.
///
/// # Safety
///
/// Caller must ensure `simd128` is available, `src_f32` has `>= elem_count` readable floats, and
/// `dst_bytes` has `>= elem_count * 2` writable bytes.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn quantize_f32_to_bf16_wasm_simd128_chunks8(
    src_f32: *const f32,
    dst_bytes: *mut u8,
    elem_count: usize,
) -> usize {
    use core::arch::wasm32::{
        u16x8_shuffle, u32x4_add, u32x4_gt, u32x4_shr, u32x4_splat, v128_and, v128_bitselect,
        v128_load, v128_or, v128_store,
    };
    let abs_mask = u32x4_splat(0x7FFF_FFFF);
    let inf_bits = u32x4_splat(0x7F80_0000);
    let bias_base = u32x4_splat(0x0000_7FFF);
    let one = u32x4_splat(1);
    let qnan_bit = u32x4_splat(0x0040);
    let vec_n = elem_count & !7_usize;
    let mut i = 0_usize;
    // SAFETY: Caller verified `src_f32` (`>= vec_n` floats) and `dst_bytes` (`>= vec_n * 2` bytes).
    unsafe {
        while i < vec_n {
            let x0 = v128_load(src_f32.add(i).cast());
            let x1 = v128_load(src_f32.add(i + 4).cast());

            let nan0 = u32x4_gt(v128_and(x0, abs_mask), inf_bits);
            let lsb0 = v128_and(u32x4_shr(x0, 16), one);
            let rne0 = u32x4_shr(u32x4_add(x0, u32x4_add(bias_base, lsb0)), 16);
            let qn0 = v128_or(u32x4_shr(x0, 16), qnan_bit);
            let w0 = v128_bitselect(qn0, rne0, nan0);

            let nan1 = u32x4_gt(v128_and(x1, abs_mask), inf_bits);
            let lsb1 = v128_and(u32x4_shr(x1, 16), one);
            let rne1 = u32x4_shr(u32x4_add(x1, u32x4_add(bias_base, lsb1)), 16);
            let qn1 = v128_or(u32x4_shr(x1, 16), qnan_bit);
            let w1 = v128_bitselect(qn1, rne1, nan1);

            let packed = u16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(w0, w1);
            v128_store(dst_bytes.add(i * 2).cast(), packed);
            i += 8;
        }
    }
    vec_n
}

/// Canonical 16-entry signed `F4E2M1FN` magnitude lookup table in integer half-steps (`2 * |v|`).
///
/// Used by 8-bit `i8x16_swizzle` nibble decoding for `F4E2M1FN` (`[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`
/// and negative counterparts).
const F4E2M1FN_DOUBLED_SIGNED_LUT16: [i8; 16] =
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Portable `i8x16_swizzle`-equivalent `Ironwood` `MXFP4` (`F4E2M1FN` + `E8M0FNU`) `32`-element block
/// unpacker twin matching [`SimdIsaLevel::WasmSimd128`] and [`SimdIsaLevel::ScalarPortable`].
///
/// # Arguments
///
/// * `packed16` - `16` packed `F4E2M1FN`x2 bytes (`32` 4-bit nibbles).
/// * `e8m0_raw` - Raw `F8E8M0FNU` shared block exponent (`2^(e8m0_raw - 127)`, `0xFF` -> `NaN`).
/// * `dst32` - Destination `32`-element `f32` slice.
pub fn unpack_mxfp4_block32_wasm_simd128_portable(
    packed16: &[u8],
    e8m0_raw: u8,
    dst32: &mut [f32],
) {
    if e8m0_raw == 0xFF {
        for slot in dst32.iter_mut().take(32) {
            *slot = f32::NAN;
        }
        return;
    }
    let half_scale = f32::from_bits(u32::from(e8m0_raw) << 23) * 0.5_f32;
    for (&byte, pair_out) in packed16
        .iter()
        .take(16)
        .zip(dst32.chunks_exact_mut(2).take(16))
    {
        let lo_nib = usize::from(byte & 0x0F);
        let hi_nib = usize::from(byte >> 4);
        let lo_d = F4E2M1FN_DOUBLED_SIGNED_LUT16
            .get(lo_nib)
            .copied()
            .unwrap_or(0);
        let hi_d = F4E2M1FN_DOUBLED_SIGNED_LUT16
            .get(hi_nib)
            .copied()
            .unwrap_or(0);
        let lo_f = if (byte & 0x0F) == 0x08 {
            -0.0_f32
        } else {
            f32::from(lo_d) * half_scale
        };
        let hi_f = if (byte >> 4) == 0x08 {
            -0.0_f32
        } else {
            f32::from(hi_d) * half_scale
        };
        pair_out.copy_from_slice(&[lo_f, hi_f]);
    }
}

/// `wasm32` `simd128` `i8x16_swizzle` 16-entry nibble LUT `MXFP4` (`F4E2M1FN` + `E8M0FNU`)
/// 32-element block unpacker.
///
/// # Arguments
///
/// * `packed16_ptr` - Pointer to `16` packed `F4E2M1FN` bytes (`32` nibbles).
/// * `e8m0_raw` - Shared `F8E8M0FNU` block scale byte.
/// * `dst32_ptr` - Pointer to `32` writable `f32` elements.
///
/// # Safety
///
/// Caller must ensure `simd128` is available, `packed16_ptr` is valid for `16` byte reads, and
/// `dst32_ptr` is valid for `32` `f32` writes.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn unpack_mxfp4_block32_wasm_simd128(
    packed16_ptr: *const u8,
    e8m0_raw: u8,
    dst32_ptr: *mut f32,
) {
    use core::arch::wasm32::{
        f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_shuffle, i8x16_swizzle,
        i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_extend_high_i16x8,
        i32x4_extend_low_i16x8, u8x16_splat, u16x8_shr, v128_and, v128_load, v128_store,
    };
    // SAFETY: Caller verified `packed16_ptr` (`16` bytes) and `dst32_ptr` (`32` floats).
    unsafe {
        if e8m0_raw == 0xFF {
            let nan_v = f32x4_splat(f32::NAN);
            for k in 0..8 {
                v128_store(dst32_ptr.add(k * 4).cast(), nan_v);
            }
            return;
        }
        let lut_v = v128_load(F4E2M1FN_DOUBLED_SIGNED_LUT16.as_ptr().cast());
        let raw16 = v128_load(packed16_ptr.cast());
        let mask0f = u8x16_splat(0x0F);
        let lo_nibs = v128_and(raw16, mask0f);
        let hi_nibs = v128_and(u16x8_shr(raw16, 4), mask0f);

        let lo_i8 = i8x16_swizzle(lut_v, lo_nibs);
        let hi_i8 = i8x16_swizzle(lut_v, hi_nibs);
        let zip_0_15 =
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo_i8, hi_i8);
        let zip_16_31 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
            lo_i8, hi_i8,
        );

        let scale_v = f32x4_splat(f32::from_bits(u32::from(e8m0_raw) << 23) * 0.5_f32);
        let s16_a = i16x8_extend_low_i8x16(zip_0_15);
        let s16_b = i16x8_extend_high_i8x16(zip_0_15);
        let s16_c = i16x8_extend_low_i8x16(zip_16_31);
        let s16_d = i16x8_extend_high_i8x16(zip_16_31);

        v128_store(
            dst32_ptr.cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(s16_a)), scale_v),
        );
        v128_store(
            dst32_ptr.add(4).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(s16_a)), scale_v),
        );
        v128_store(
            dst32_ptr.add(8).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(s16_b)), scale_v),
        );
        v128_store(
            dst32_ptr.add(12).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(s16_b)), scale_v),
        );
        v128_store(
            dst32_ptr.add(16).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(s16_c)), scale_v),
        );
        v128_store(
            dst32_ptr.add(20).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(s16_c)), scale_v),
        );
        v128_store(
            dst32_ptr.add(24).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(s16_d)), scale_v),
        );
        v128_store(
            dst32_ptr.add(28).cast(),
            f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(s16_d)), scale_v),
        );
    }
}

/// Portable 4-lane online-softmax dot-product twin (`sum_d(q[d] * k[d])`) for
/// [`SimdIsaLevel::WasmSimd128`] `FlashAttention` and Ragged `PagedKvDecode`.
///
/// # Arguments
///
/// * `q_vec` - Query head slice.
/// * `k_vec` - Key token slice.
#[must_use]
pub fn dot_f32_wasm_simd128_portable(q_vec: &[f32], k_vec: &[f32]) -> f32 {
    let n = q_vec.len().min(k_vec.len());
    let vec_n = n & !3_usize;
    let mut sum4 = [0.0_f32; 4];
    for (q4, k4) in q_vec
        .get(..vec_n)
        .unwrap_or(&[])
        .chunks_exact(4)
        .zip(k_vec.get(..vec_n).unwrap_or(&[]).chunks_exact(4))
    {
        for ((acc, &qv), &kv) in sum4.iter_mut().zip(q4.iter()).zip(k4.iter()) {
            *acc = qv.mul_add(kv, *acc);
        }
    }
    let mut total = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
    for (&qv, &kv) in q_vec
        .get(vec_n..n)
        .unwrap_or(&[])
        .iter()
        .zip(k_vec.get(vec_n..n).unwrap_or(&[]).iter())
    {
        total = qv.mul_add(kv, total);
    }
    total
}

/// `wasm32` `simd128` 4-lane `f32x4` dot-product micro-kernel for `FlashAttention` / `PagedKvDecode`.
///
/// # Arguments
///
/// * `q_vec` - Query head slice.
/// * `k_vec` - Key token slice.
///
/// # Safety
///
/// Caller must ensure `simd128` is available on `wasm32`.
#[cfg(target_arch = "wasm32")]
#[must_use]
#[target_feature(enable = "simd128")]
pub unsafe fn dot_f32_wasm_simd128(q_vec: &[f32], k_vec: &[f32]) -> f32 {
    use core::arch::wasm32::{f32x4_extract_lane, f32x4_splat, v128_load};
    let n = q_vec.len().min(k_vec.len());
    let vec_n = n & !3_usize;
    let mut i = 0_usize;
    // SAFETY: `i + 4 <= vec_n <= n` is checked against `q_vec.len().min(k_vec.len())`.
    unsafe {
        let mut sum4 = f32x4_splat(0.0_f32);
        let qp = q_vec.as_ptr();
        let kp = k_vec.as_ptr();
        while i < vec_n {
            sum4 = wasm_f32x4_madd(
                v128_load(qp.add(i).cast()),
                v128_load(kp.add(i).cast()),
                sum4,
            );
            i += 4;
        }
        let mut total = (f32x4_extract_lane::<0>(sum4) + f32x4_extract_lane::<1>(sum4))
            + (f32x4_extract_lane::<2>(sum4) + f32x4_extract_lane::<3>(sum4));
        for (&qv, &kv) in q_vec
            .get(vec_n..n)
            .unwrap_or(&[])
            .iter()
            .zip(k_vec.get(vec_n..n).unwrap_or(&[]).iter())
        {
            total = qv.mul_add(kv, total);
        }
        total
    }
}

/// Portable 4-lane online-softmax rescale + AXPY twin (`acc[d] = acc[d] * alpha + weight * v[d]`)
/// for [`SimdIsaLevel::WasmSimd128`].
///
/// # Arguments
///
/// * `acc` - Running head numerator slice.
/// * `v_vec` - Value token slice.
/// * `alpha` - Rescaling factor `exp(prev_max - new_max)`.
/// * `weight` - Current token weight `exp(score - new_max)`.
pub fn rescale_and_axpy_wasm_simd128_portable(
    acc: &mut [f32],
    v_vec: &[f32],
    alpha: f32,
    weight: f32,
) {
    for (dst, &vv) in acc.iter_mut().zip(v_vec.iter()) {
        *dst = weight.mul_add(vv, *dst * alpha);
    }
}

/// `wasm32` `simd128` 4-lane `f32x4` online-softmax rescale + AXPY micro-kernel.
///
/// # Arguments
///
/// * `acc` - Running head numerator slice.
/// * `v_vec` - Value token slice.
/// * `alpha` - Rescaling factor.
/// * `weight` - Current token weight.
///
/// # Safety
///
/// Caller must ensure `simd128` is available on `wasm32`.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
pub unsafe fn rescale_and_axpy_wasm_simd128(
    acc: &mut [f32],
    v_vec: &[f32],
    alpha: f32,
    weight: f32,
) {
    use core::arch::wasm32::{f32x4_mul, f32x4_splat, v128_load, v128_store};
    let n = acc.len().min(v_vec.len());
    let vec_n = n & !3_usize;
    let mut i = 0_usize;
    // SAFETY: `i + 4 <= vec_n <= n` is checked against `acc.len().min(v_vec.len())`.
    unsafe {
        let va = f32x4_splat(alpha);
        let vw = f32x4_splat(weight);
        let ap = acc.as_mut_ptr();
        let vp = v_vec.as_ptr();
        while i < vec_n {
            let scaled = f32x4_mul(v128_load(ap.add(i).cast()), va);
            let next = wasm_f32x4_madd(v128_load(vp.add(i).cast()), vw, scaled);
            v128_store(ap.add(i).cast(), next);
            i += 4;
        }
    }
    rescale_and_axpy_wasm_simd128_portable(
        acc.get_mut(vec_n..n).unwrap_or(&mut []),
        v_vec.get(vec_n..n).unwrap_or(&[]),
        alpha,
        weight,
    );
}

/// Portable 4-lane 20-round `ThreeFry2x32` planar/XOR stream twin matching
/// [`SimdIsaLevel::WasmSimd128`] and [`SimdIsaLevel::ScalarPortable`].
///
/// # Arguments
///
/// * `key` - `2x32`-bit Threefry key `[k0, k1]`.
/// * `start_counter` - First counter pair index.
/// * `block4_count` - Number of 4-counter (`u32x4`) blocks to evaluate.
/// * `half_lanes` - Upper-plane stride `M`.
/// * `output_elems` - Logical output element count `N`.
/// * `out` - Mutable output `u32` slice (`len >= output_elems`).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`y0 ^ y1`).
pub fn threefry2x32_planar_wasm_simd128_portable(
    key: [u32; 2],
    start_counter: usize,
    block4_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out: &mut [u32],
    partitionable_xor: bool,
) {
    for blk in 0..block4_count {
        let base = start_counter + blk * 4;
        for lane in 0..4 {
            let idx0 = base + lane;
            if partitionable_xor {
                let c0 = u32::try_from((idx0 as u64) >> 32).unwrap_or(0);
                #[allow(clippy::cast_possible_truncation)]
                let c1 = idx0 as u32;
                let (r0, r1) = threefry2x32_scalar_pair(key, c0, c1);
                if let Some(slot) = out.get_mut(idx0) {
                    *slot = r0 ^ r1;
                }
            } else {
                let idx1 = half_lanes + idx0;
                #[allow(clippy::cast_possible_truncation)]
                let c0 = idx0 as u32;
                #[allow(clippy::cast_possible_truncation)]
                let c1 = if idx1 < output_elems { idx1 as u32 } else { 0 };
                let (r0, r1) = threefry2x32_scalar_pair(key, c0, c1);
                if idx0 < output_elems
                    && let Some(s0) = out.get_mut(idx0)
                {
                    *s0 = r0;
                }
                if idx1 < output_elems
                    && let Some(s1) = out.get_mut(idx1)
                {
                    *s1 = r1;
                }
            }
        }
    }
}

/// `wasm32` `simd128` `u32x4` 20-round `ThreeFry2x32` planar/XOR stream micro-kernel (`4` counters/iter).
///
/// # Arguments
///
/// * `key` - `2x32`-bit Threefry key `[k0, k1]`.
/// * `start_counter` - Starting planar counter index.
/// * `block4_count` - Number of 4-counter blocks to evaluate.
/// * `half_lanes` - Upper-plane stride `M`.
/// * `output_elems` - Logical output element count `N`.
/// * `out_ptr` - Destination `u32` buffer (`len >= output_elems`).
/// * `partitionable_xor` - True for `jax_threefry_partitionable` (`y0 ^ y1`).
///
/// # Safety
///
/// Caller must ensure `simd128` is available and `out_ptr` points to at least `output_elems`
/// writable `u32` slots where `start_counter + block4_count * 4 <= output_elems`.
#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub unsafe fn threefry2x32_planar_wasm_simd128_blocks4(
    key: [u32; 2],
    start_counter: usize,
    block4_count: usize,
    half_lanes: usize,
    output_elems: usize,
    out_ptr: *mut u32,
    partitionable_xor: bool,
) {
    use core::arch::wasm32::{
        u32x4_add, u32x4_shl, u32x4_shr, u32x4_splat, v128_load, v128_or, v128_store, v128_xor,
    };

    macro_rules! wasm_tf_round {
        ($a:ident, $b:ident, $rot:expr) => {
            $a = u32x4_add($a, $b);
            $b = v128_xor(v128_or(u32x4_shl($b, $rot), u32x4_shr($b, 32 - $rot)), $a);
        };
    }

    let [ks0, ks1] = key;
    let ks2 = ks0 ^ ks1 ^ 0x1BD1_1BDA_u32;
    let vk0 = u32x4_splat(ks0);
    let vk1 = u32x4_splat(ks1);

    for blk in 0..block4_count {
        let base = start_counter + blk * 4;
        let mut c0_arr = [0_u32; 4];
        let mut c1_arr = [0_u32; 4];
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
        // SAFETY: `c0_arr` / `c1_arr` have 4 `u32` lanes (`v128`) and caller verified `out_ptr` bounds.
        unsafe {
            let mut a = u32x4_add(v128_load(c0_arr.as_ptr().cast()), vk0);
            let mut b = u32x4_add(v128_load(c1_arr.as_ptr().cast()), vk1);

            for &(ka, kb) in &[
                (ks1, ks2.wrapping_add(1)),
                (ks2, ks0.wrapping_add(2)),
                (ks0, ks1.wrapping_add(3)),
                (ks1, ks2.wrapping_add(4)),
                (ks2, ks0.wrapping_add(5)),
            ] {
                if kb.wrapping_sub(ks2) == 1
                    || kb.wrapping_sub(ks1) == 3
                    || kb.wrapping_sub(ks0) == 5
                {
                    wasm_tf_round!(a, b, 13);
                    wasm_tf_round!(a, b, 15);
                    wasm_tf_round!(a, b, 26);
                    wasm_tf_round!(a, b, 6);
                } else {
                    wasm_tf_round!(a, b, 17);
                    wasm_tf_round!(a, b, 29);
                    wasm_tf_round!(a, b, 16);
                    wasm_tf_round!(a, b, 24);
                }
                a = u32x4_add(a, u32x4_splat(ka));
                b = u32x4_add(b, u32x4_splat(kb));
            }

            if partitionable_xor {
                v128_store(out_ptr.add(base).cast(), v128_xor(a, b));
            } else if half_lanes + base + 4 <= output_elems {
                v128_store(out_ptr.add(base).cast(), a);
                v128_store(out_ptr.add(half_lanes + base).cast(), b);
            } else {
                let mut y0 = [0_u32; 4];
                let mut y1 = [0_u32; 4];
                v128_store(y0.as_mut_ptr().cast(), a);
                v128_store(y1.as_mut_ptr().cast(), b);
                for (lane, (&v0, &v1)) in y0.iter().zip(y1.iter()).enumerate() {
                    let d0 = base + lane;
                    if d0 < output_elems {
                        *out_ptr.add(d0) = v0;
                    }
                    let d1 = half_lanes + d0;
                    if d1 < output_elems {
                        *out_ptr.add(d1) = v1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn wasm_simd128_portable_twins_match_scalar_portable() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);
        assert_eq!(SimdIsaLevel::WasmSimd128.as_raw(), 8);
        assert_eq!(SimdIsaLevel::WasmSimd128.microkernel_tile_mr_nr(), (4, 12));

        let kc = 5_usize;
        let lhs: Vec<f32> = (0_u16..20).map(|i| (f32::from(i) - 7.0) * 0.25).collect();
        let rhs: Vec<f32> = (0_u16..60).map(|i| (f32::from(i) - 21.0) * 0.125).collect();

        let mut c_overwrite = [3.0_f32; 48];
        microkernel_wasm_simd128_portable(
            &lhs,
            &rhs,
            kc,
            MicrokernelAccumMode::BlockOverwrite,
            &mut c_overwrite,
        );
        let mut c_direct = [0.0_f32; 48];
        microkernel_wasm_simd128_portable(
            &lhs,
            &rhs,
            kc,
            MicrokernelAccumMode::DirectAccum,
            &mut c_direct,
        );
        assert_eq!(c_overwrite, c_direct);

        let mut c_accum = c_direct;
        microkernel_wasm_simd128_portable(
            &lhs,
            &rhs,
            kc,
            MicrokernelAccumMode::BlockAccum,
            &mut c_accum,
        );
        for (acc_v, &base_v) in c_accum.iter().zip(c_direct.iter()) {
            assert!(2.0_f32.mul_add(-base_v, *acc_v).abs() <= 1.0e-6);
        }

        // Dispatch via `dispatch_f32_microkernel_mode` with `SimdIsaLevel::WasmSimd128`
        let mut c384_ov = [1.0_f32; 384];
        assert!(
            dispatch_f32_microkernel_mode(
                SimdIsaLevel::WasmSimd128,
                &lhs,
                &rhs,
                kc,
                MicrokernelAccumMode::BlockOverwrite,
                &mut c384_ov,
            )
            .is_ok()
        );
        assert_eq!(&c384_ov[..48], &c_direct[..]);

        // BF16 quantize + unpack RNE & NaN branches
        let src_f32 = [
            0.0_f32,
            -1.5,
            core::f32::consts::PI,
            -42.25,
            f32::NAN,
            1.0e-4,
            65504.0,
            -0.125,
            2.5,
        ];
        let mut bf16_buf = [0_u8; 18];
        let q_done =
            quantize_f32_slice_to_bf16_bytes_wasm_simd128_portable(&src_f32, &mut bf16_buf);
        assert_eq!(q_done, 8);
        let mut unpacked = [0.0_f32; 9];
        let u_done = unpack_bf16_wasm_simd128_portable(&bf16_buf, &mut unpacked);
        assert_eq!(u_done, 8);
        assert!((unpacked[1] - (-1.5)).abs() <= 1.0e-6);
        assert!(unpacked[4].is_nan());

        // MXFP4 block-32 LUT (finite scale, -0.0 nibble 0x08, and 0xFF NaN scale)
        let mut packed16 = [0_u8; 16];
        for (idx, slot) in packed16.iter_mut().enumerate() {
            let lo = u8::try_from(idx & 0x0F).unwrap_or(0);
            let hi = u8::try_from((15 - idx) & 0x0F).unwrap_or(0);
            *slot = lo | (hi << 4);
        }
        let mut out_wasm = [0.0_f32; 32];
        let mut out_port = [0.0_f32; 32];
        unpack_mxfp4_block32_wasm_simd128_portable(&packed16, 127, &mut out_wasm);
        unpack_mxfp4_block32_portable(&packed16, 127, &mut out_port);
        for (a, b) in out_wasm.iter().zip(out_port.iter()) {
            assert!((a - b).abs() <= 1.0e-6);
        }
        let mut out_nan = [0.0_f32; 32];
        unpack_mxfp4_block32_wasm_simd128_portable(&packed16, 0xFF, &mut out_nan);
        assert!(out_nan.iter().all(|v| v.is_nan()));

        // Online-softmax dot + rescale_and_axpy (including non-multiple-of-4 tail)
        let q = [0.5_f32, -1.0, 2.0, 0.25, 1.5, -0.75];
        let k = [1.0_f32, 0.5, -0.5, 4.0, 2.0, 1.0];
        let d_val = dot_f32_wasm_simd128_portable(&q, &k);
        assert!((d_val - 2.25_f32).abs() <= 1.0e-6);
        let mut acc = [1.0_f32; 6];
        rescale_and_axpy_wasm_simd128_portable(&mut acc, &k, 0.5, 0.25);
        assert!((acc[0] - 0.75).abs() <= 1.0e-6);

        // ThreeFry2x32 planar & partitionable_xor parity against `SimdIsaLevel::ScalarPortable`
        let key = [0xDEAD_BEEF_u32, 0x1234_5678_u32];
        let mut tf_wasm = vec![0_u32; 15];
        let mut tf_ref = vec![0_u32; 15];
        threefry2x32_planar_wasm_simd128_portable(key, 0, 2, 8, 15, &mut tf_wasm, false);
        threefry2x32_stream_u32_with_isa(
            key,
            8,
            15,
            &mut tf_ref,
            Some(SimdIsaLevel::ScalarPortable),
            false,
        );
        assert_eq!(&tf_wasm[..8], &tf_ref[..8]);

        let mut tf_xor_wasm = vec![0_u32; 8];
        let mut tf_xor_ref = vec![0_u32; 8];
        threefry2x32_planar_wasm_simd128_portable(key, 0, 2, 8, 8, &mut tf_xor_wasm, true);
        threefry2x32_stream_u32_with_isa(
            key,
            8,
            8,
            &mut tf_xor_ref,
            Some(SimdIsaLevel::ScalarPortable),
            true,
        );
        assert_eq!(tf_xor_wasm, tf_xor_ref);

        // Short-slice guard branches on micro-kernel & ThreeFry portable twins
        let mut c_short = [0.0_f32; 48];
        microkernel_wasm_simd128_portable(
            &[],
            &[],
            2,
            MicrokernelAccumMode::BlockOverwrite,
            &mut c_short,
        );
        assert_eq!(c_short, [0.0_f32; 48]);
        let mut short_xor = [0_u32; 1];
        threefry2x32_planar_wasm_simd128_portable(key, 0, 1, 2, 4, &mut short_xor, true);
        let mut short_planar = [0_u32; 1];
        threefry2x32_planar_wasm_simd128_portable(key, 0, 1, 2, 3, &mut short_planar, false);
    }
}
