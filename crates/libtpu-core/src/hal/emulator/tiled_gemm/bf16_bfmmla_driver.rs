//! `BF16`-pair panel packing and `aarch64` `BFMMLA` `8x16` tiled contraction driver.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Packs an `mc_len x kc_len` LHS block (`Bf16`, `F8E4M3Fn`, or `F8E5M2`) directly into a
/// caller-owned `[ceil(mc_len / 12), ceil(kc_len / 2), 12]` `bf16x2` (`u32`) slice.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `mc_len` - Valid row count in this `MC` block.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_slice` - Destination `bf16x2` (`u32`) slice of length `>= mc_len.div_ceil(12) * kc_len.div_ceil(2) * 12`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_panel_a_bf16_pairs_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    pack_panel_a_bf16_pairs_mr_into_slice(
        elem_type, raw, base_elem, row_stride, col_stride, mc_len, kc_len, 12, isa, dst_slice,
    );
}

/// Packs an `mc_len x kc_len` LHS block (`Bf16`, `F8E4M3Fn`,
///
/// or `F8E5M2`) into interleaved `[ceil(mc_len / 12), ceil(kc_len / 2), 12]` `bf16x2` (`u32`) panels (`2` bytes/element) for [`accumulate_bf16_pair_block_12x32_checked`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `mc_len` - Valid row count in this `MC` block.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_pairs` - Destination `bf16x2` (`u32`) panel buffer.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn pack_panel_a_bf16_pairs(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_pairs: &mut Vec<u32>,
) {
    let m_panels = mc_len.div_ceil(12);
    let kc_pairs = kc_len.min(GEMM_KC).div_ceil(2);
    let panel_words = kc_pairs * 12;
    dst_pairs.clear();
    dst_pairs.resize(m_panels * panel_words, 0_u32);
    pack_panel_a_bf16_pairs_into_slice(
        elem_type,
        raw,
        base_elem,
        row_stride,
        col_stride,
        mc_len,
        kc_len,
        isa,
        dst_pairs.as_mut_slice(),
    );
}

/// Packs a `kc_len x nc_len` RHS block (`Bf16`, `F8E4M3Fn`,
///
/// or `F8E5M2`) directly into a pre-allocated `[ceil(nc_len / 32), ceil(kc_len / 2), 32]` `bf16x2` (`u32`) slice (`dst_slice`) without intermediate heap allocation or `copy_from_slice` bounce.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian RHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `K` rows.
/// * `col_stride` - Element stride between `N` columns.
/// * `kc_len` - Contracting `K` depth in this `KC` block.
/// * `nc_len` - Valid column count in this `NC` block.
/// * `isa` - Selected [`SimdIsaLevel`] for `FP8 -> BF16` vector table unpacking.
/// * `dst_slice` - Destination `bf16x2` (`u32`) panel slice (`len >= ceil(nc_len / 32) * ceil(kc_len / 2) * 32`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn pack_panel_b_bf16_pairs_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let n_panels = nc_len.div_ceil(32);
    let kc_pairs = kc_len.div_ceil(2);
    let panel_words = kc_pairs * 32;
    if panel_words == 0 {
        return;
    }
    let mut row_even = [0_u16; 32];
    let mut row_odd = [0_u16; 32];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(n_panels)
        .enumerate()
    {
        let c_base = p * 32;
        let c_valid = (nc_len - c_base).min(32);
        for (kp, dst_row) in panel_dst.chunks_exact_mut(32).enumerate() {
            let k_even = kp * 2;
            let k_odd = k_even + 1;
            if c_valid < 32 {
                dst_row
                    .get_mut(c_valid..)
                    .into_iter()
                    .for_each(|t| t.fill(0));
            }
            for (k_idx, row_buf) in [(k_even, &mut row_even), (k_odd, &mut row_odd)] {
                if k_idx >= kc_len {
                    row_buf
                        .get_mut(..c_valid)
                        .into_iter()
                        .for_each(|t| t.fill(0));
                    continue;
                }
                let r_off = base_elem + k_idx * row_stride;
                if col_stride == 1 && elem_type == ElementType::Bf16 {
                    let b_off = (r_off + c_base) * 2;
                    if let (Some(src_b), Some(dst_sub)) = (
                        raw.get(b_off..b_off + c_valid * 2),
                        row_buf.get_mut(..c_valid),
                    ) {
                        bytemuck::cast_slice_mut::<u16, u8>(dst_sub).copy_from_slice(src_b);
                    } else {
                        for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                            *slot16 =
                                decode_raw_elem_to_bf16_bits(elem_type, raw, r_off + c_base + c);
                        }
                    }
                } else if col_stride == 1
                    && elem_type == ElementType::F32
                    && let Some(src_b) =
                        raw.get((r_off + c_base) * 4..(r_off + c_base + c_valid) * 4)
                {
                    let dst_sub = row_buf.get_mut(..c_valid).unwrap_or(&mut []);
                    quantize_f32_raw_bytes_into_bf16_slice(
                        src_b,
                        bytemuck::cast_slice_mut::<u16, u8>(dst_sub),
                        isa,
                    );
                } else if col_stride == 1
                    && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                    && let (Some(src_b), Some(dst_sub)) = (
                        raw.get(r_off + c_base..r_off + c_base + c_valid),
                        row_buf.get_mut(..c_valid),
                    )
                {
                    unpack_fp8_to_bf16_u16_with_isa(
                        src_b,
                        elem_type == ElementType::F8E5M2,
                        dst_sub,
                        isa,
                    );
                } else {
                    for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                        *slot16 = decode_raw_elem_to_bf16_bits(
                            elem_type,
                            raw,
                            r_off + (c_base + c) * col_stride,
                        );
                    }
                }
            }
            for ((slot32, &e16), &o16) in dst_row
                .iter_mut()
                .take(c_valid)
                .zip(row_even.iter())
                .zip(row_odd.iter())
            {
                *slot32 = u32::from(e16) | (u32::from(o16) << 16);
            }
        }
    }
}

/// Test helper wrapping [`pack_panel_b_bf16_pairs_into_slice`] into a resizable `Vec<u32>`.
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`].
/// * `raw` - Raw little-endian RHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `K` rows.
/// * `col_stride` - Element stride between `N` columns.
/// * `kc_len` - Contracting `K` depth.
/// * `nc_len` - Valid column count.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `dst_pairs` - Destination `Vec<u32>` panel buffer.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn pack_panel_b_bf16_pairs(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_pairs: &mut Vec<u32>,
) {
    let n_panels = nc_len.div_ceil(32);
    let kc_pairs = kc_len.div_ceil(2);
    dst_pairs.clear();
    dst_pairs.resize(n_panels * kc_pairs * 32, 0_u32);
    pack_panel_b_bf16_pairs_into_slice(
        elem_type,
        raw,
        base_elem,
        row_stride,
        col_stride,
        kc_len,
        nc_len,
        isa,
        dst_pairs.as_mut_slice(),
    );
}

/// Destination output buffer view for [`batched_bf16_pair_gemm_bytes_core`] (`Bf16PairGemmDest`).
pub(super) enum Bf16PairGemmDest<'a> {
    /// Native `f32` (`4` B/element) output slice.
    F32(&'a mut [f32]),
    /// Fused IEEE-754 RNE `BF16` (`2` B/element) output byte slice eliminating intermediate `Vec<f32>`.
    Bf16Bytes(&'a mut [u8]),
}

/// Packs up to `8` rows x `kc_len` columns (`Bf16`, `F8E4M3Fn`,
///
/// or `F8E5M2`) into `[ceil(kc_len / 4), 16]` `u32` words (`4` row-pairs x `4` `u32` `[2x4]` `BFMMLA` quads) for [`accumulate_bfmmla_block_8x16_checked`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian LHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `col_stride` - Element stride between `K` columns.
/// * `rows_valid` - Valid row count in this micro-panel (`1..=8`).
/// * `kc_len` - Contracting `K` depth in this `KC` block (`<= GEMM_KC`).
/// * `isa` - Active [`SimdIsaLevel`].
/// * `dst_quads` - Destination `u32` slice (`len >= ceil(kc_len / 4) * 16`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_lines)]
pub(super) fn pack_panel_a_bfmmla_8x4_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    rows_valid: usize,
    kc_len: usize,
    isa: SimdIsaLevel,
    dst_quads: &mut [u32],
) {
    let kc_clamped = kc_len.min(GEMM_KC);
    let kc_quads = kc_clamped.div_ceil(4);
    if kc_quads == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if col_stride == 1
        && elem_type == ElementType::Bf16
        && rows_valid >= 8
        && kc_clamped % 8 == 0
        && let Some(dst_valid) = dst_quads.get_mut(..kc_quads * 16)
    {
        let last_off = (base_elem + 7 * row_stride + kc_clamped) * 2;
        if last_off <= raw.len() {
            // SAFETY: `last_off <= raw.len()` guarantees all `8` rows have `kc_clamped * 2` readable bytes,
            // `kc_clamped % 8 == 0`, `dst_valid.len() == (kc_clamped / 4) * 16`, and `neon` is mandatory on `aarch64`.
            unsafe {
                pack_bfmmla_a_8x8_neon(
                    raw.as_ptr(),
                    base_elem,
                    row_stride,
                    kc_clamped,
                    dst_valid.as_mut_ptr(),
                );
            }
            return;
        }
    }
    let mut rows_u32 = [[0_u32; GEMM_KC / 2]; 8];
    let mut row_u16 = [0_u16; GEMM_KC];
    let r_cap = rows_valid.min(8);
    for (r, row_dst) in rows_u32.iter_mut().take(r_cap).enumerate() {
        let r_elem = base_elem + r * row_stride;
        if col_stride == 1 && elem_type == ElementType::Bf16 {
            let even_k = kc_clamped & !1_usize;
            let pair_cnt = even_k / 2;
            let b_off = r_elem * 2;
            if let (Some(src_b), Some(dst_p)) = (
                raw.get(b_off..b_off + kc_clamped * 2),
                row_dst.get_mut(..pair_cnt),
            ) {
                let even_b = src_b.get(..even_k * 2).unwrap_or(&[]);
                bytemuck::cast_slice_mut::<u32, u8>(dst_p).copy_from_slice(even_b);
                if (kc_clamped & 1) != 0 {
                    let &[lo_b, hi_b] = src_b
                        .get(even_k * 2..even_k * 2 + 2)
                        .and_then(|s| s.first_chunk::<2>())
                        .unwrap_or(&[0_u8; 2]);
                    let mut fallback1 = 0_u32;
                    *row_dst.get_mut(pair_cnt).unwrap_or(&mut fallback1) =
                        u32::from(u16::from_le_bytes([lo_b, hi_b]));
                }
                continue;
            }
        }
        row_u16
            .get_mut(..kc_quads * 4)
            .into_iter()
            .for_each(|s| s.fill(0_u16));
        if col_stride == 1
            && elem_type == ElementType::F32
            && let Some(src_b) = raw.get(r_elem * 4..(r_elem + kc_clamped) * 4)
        {
            let dst_sub = row_u16.get_mut(..kc_clamped).unwrap_or(&mut []);
            quantize_f32_raw_bytes_into_bf16_slice(
                src_b,
                bytemuck::cast_slice_mut::<u16, u8>(dst_sub),
                isa,
            );
        } else if col_stride == 1
            && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
            && let (Some(src_b), Some(dst_sub)) = (
                raw.get(r_elem..r_elem + kc_clamped),
                row_u16.get_mut(..kc_clamped),
            )
        {
            unpack_fp8_to_bf16_u16_with_isa(src_b, elem_type == ElementType::F8E5M2, dst_sub, isa);
        } else {
            for (ki, slot16) in row_u16.iter_mut().take(kc_clamped).enumerate() {
                *slot16 = decode_raw_elem_to_bf16_bits(elem_type, raw, r_elem + ki * col_stride);
            }
        }
        for (pair_chunk, dst_word) in row_u16
            .chunks_exact(2)
            .take(kc_quads * 2)
            .zip(row_dst.iter_mut())
        {
            let &[lo16, hi16] = pair_chunk.first_chunk::<2>().unwrap_or(&[0_u16; 2]);
            *dst_word = u32::from(lo16) | (u32::from(hi16) << 16);
        }
    }
    let empty_pair = [[0_u32; GEMM_KC / 2]; 2];
    for (kq, step_dst) in dst_quads.chunks_exact_mut(16).take(kc_quads).enumerate() {
        let p0 = kq * 2;
        let p1 = p0 + 1;
        for (pair_rows, rp_dst) in rows_u32.chunks_exact(2).zip(step_dst.chunks_exact_mut(4)) {
            let [r0, r1] = pair_rows.first_chunk::<2>().unwrap_or(&empty_pair);
            let w0 = r0.get(p0).copied().unwrap_or(0);
            let w1 = r0.get(p1).copied().unwrap_or(0);
            let w2 = r1.get(p0).copied().unwrap_or(0);
            let w3 = r1.get(p1).copied().unwrap_or(0);
            rp_dst.copy_from_slice(&[w0, w1, w2, w3]);
        }
    }
}

/// Fast `aarch64` `NEON` `vzip1q_u64`/`vzip2q_u64` `8 x kc_clamped` (`kc_clamped % 8 == 0`) `BF16` -> `[kc_quads, 4_row_pairs, 4_u32]` `BFMMLA` `A`-quad packer eliminating
///
/// `2 KiB` stack zeroing.
///
/// # Arguments
///
/// * `raw_ptr` - Base pointer of `raw` little-endian `BF16` tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `M` rows.
/// * `kc_clamped` - Multiple-of-8 contracting `K` depth (`<= GEMM_KC`).
/// * `dst_ptr` - Destination `u32` pointer (`(kc_clamped / 4) * 16` writable `u32` words).
///
/// # Safety
///
/// Caller must verify `neon` (`aarch64`), `kc_clamped % 8 == 0`, `(base_elem + 7 * row_stride + kc_clamped) * 2`
/// readable bytes in `raw_ptr`, and `(kc_clamped / 4) * 16` writable `u32` words in `dst_ptr`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pack_bfmmla_a_8x8_neon(
    raw_ptr: *const u8,
    base_elem: usize,
    row_stride: usize,
    kc_clamped: usize,
    dst_ptr: *mut u32,
) {
    use std::arch::aarch64::{
        vld1q_u8, vreinterpretq_u32_u64, vreinterpretq_u64_u8, vst1q_u32, vzip1q_u64, vzip2q_u64,
    };

    let k8_blocks = kc_clamped / 8;
    // SAFETY: `ScalarPortable` twin and all `8`-row byte offsets + `dst_ptr` capacity verified by caller.
    unsafe {
        for k8 in 0..k8_blocks {
            let k_elem = k8 * 8;
            let q0_dst = dst_ptr.add((k8 * 2) * 16);
            let q1_dst = q0_dst.add(16);
            for rp in 0..4_usize {
                let r0_ptr = raw_ptr.add((base_elem + (rp * 2) * row_stride + k_elem) * 2);
                let r1_ptr = raw_ptr.add((base_elem + (rp * 2 + 1) * row_stride + k_elem) * 2);
                let v0 = vreinterpretq_u64_u8(vld1q_u8(r0_ptr));
                let v1 = vreinterpretq_u64_u8(vld1q_u8(r1_ptr));
                vst1q_u32(
                    q0_dst.add(rp * 4),
                    vreinterpretq_u32_u64(vzip1q_u64(v0, v1)),
                );
                vst1q_u32(
                    q1_dst.add(rp * 4),
                    vreinterpretq_u32_u64(vzip2q_u64(v0, v1)),
                );
            }
        }
    }
}

/// Fast `aarch64` `NEON` `vzip` `4 x 16` `BF16` -> `[8_col_pairs, 4_u32]` `BFMMLA` `B`-quad packer.
///
/// # Arguments
///
/// * `r0_ptr` - Pointer to `16` contiguous `bf16`s (`32` B) for `k0`.
/// * `r1_ptr` - Pointer to `16` contiguous `bf16`s (`32` B) for `k1`.
/// * `r2_ptr` - Pointer to `16` contiguous `bf16`s (`32` B) for `k2`.
/// * `r3_ptr` - Pointer to `16` contiguous `bf16`s (`32` B) for `k3`.
/// * `dst_32` - Destination `32`-word (`128`-byte) `u32` buffer.
///
/// # Safety
///
/// Caller must ensure `neon` is available and each `r*_ptr` points to `>= 32` readable bytes.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
pub(super) unsafe fn pack_bfmmla_b_4x16_neon(
    r0_ptr: *const u8,
    r1_ptr: *const u8,
    r2_ptr: *const u8,
    r3_ptr: *const u8,
    dst_32: &mut [u32; 32],
) {
    use std::arch::aarch64::{
        vld1q_u8, vreinterpretq_u16_u8, vreinterpretq_u32_u16, vst1q_u32, vzip1q_u16, vzip1q_u32,
        vzip2q_u16, vzip2q_u32,
    };
    let d_ptr = dst_32.as_mut_ptr();
    // SAFETY: Each `half_bytes` (`0` and `16`) reads `16` B from `r0..r3` (`align = 1`) and writes `64` B into `dst_32`.
    unsafe {
        for (half_bytes, out_off) in [(0_usize, 0_usize), (16_usize, 16_usize)] {
            let v0 = vreinterpretq_u16_u8(vld1q_u8(r0_ptr.add(half_bytes)));
            let v1 = vreinterpretq_u16_u8(vld1q_u8(r1_ptr.add(half_bytes)));
            let v2 = vreinterpretq_u16_u8(vld1q_u8(r2_ptr.add(half_bytes)));
            let v3 = vreinterpretq_u16_u8(vld1q_u8(r3_ptr.add(half_bytes)));
            let p01_lo = vreinterpretq_u32_u16(vzip1q_u16(v0, v1));
            let p23_lo = vreinterpretq_u32_u16(vzip1q_u16(v2, v3));
            let p01_hi = vreinterpretq_u32_u16(vzip2q_u16(v0, v1));
            let p23_hi = vreinterpretq_u32_u16(vzip2q_u16(v2, v3));
            vst1q_u32(d_ptr.add(out_off), vzip1q_u32(p01_lo, p23_lo));
            vst1q_u32(d_ptr.add(out_off + 4), vzip2q_u32(p01_lo, p23_lo));
            vst1q_u32(d_ptr.add(out_off + 8), vzip1q_u32(p01_hi, p23_hi));
            vst1q_u32(d_ptr.add(out_off + 12), vzip2q_u32(p01_hi, p23_hi));
        }
    }
}

/// Packs a `kc_len x nc_len` RHS block (`Bf16`, `F8E4M3Fn`,
///
/// or `F8E5M2`) into `[ceil(nc_len / 16), ceil(kc_len / 4), 32]` `u32` words (`8` `[4x2]` `BFMMLA` column-pair quads) for [`accumulate_bfmmla_block_8x16_checked`].
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`] (`Bf16`, `F8E4M3Fn`, or `F8E5M2`).
/// * `raw` - Raw little-endian RHS tensor bytes.
/// * `base_elem` - Starting element offset in `raw`.
/// * `row_stride` - Element stride between `K` rows.
/// * `col_stride` - Element stride between `N` columns.
/// * `kc_len` - Contracting `K` depth (`<= GEMM_KC`).
/// * `nc_len` - Valid column count in this `NC` strip.
/// * `isa` - Selected [`SimdIsaLevel`].
/// * `dst_slice` - Destination `u32` panel slice (`len >= ceil(nc_len / 16) * ceil(kc_len / 4) * 32`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn pack_panel_b_bfmmla_4x16_into_slice(
    elem_type: ElementType,
    raw: &[u8],
    base_elem: usize,
    row_stride: usize,
    col_stride: usize,
    kc_len: usize,
    nc_len: usize,
    isa: SimdIsaLevel,
    dst_slice: &mut [u32],
) {
    let n_panels = nc_len.div_ceil(16);
    let kc_quads = kc_len.div_ceil(4);
    let panel_words = kc_quads * 32;
    if panel_words == 0 {
        return;
    }
    let mut rows4 = [[0_u16; 16]; 4];
    for (p, panel_dst) in dst_slice
        .chunks_exact_mut(panel_words)
        .take(n_panels)
        .enumerate()
    {
        let c_base = p * 16;
        let c_valid = (nc_len - c_base).min(16);
        for (kq, dst_quad) in panel_dst.chunks_exact_mut(32).take(kc_quads).enumerate() {
            let k_base = kq * 4;
            #[cfg(target_arch = "aarch64")]
            if col_stride == 1
                && elem_type == ElementType::Bf16
                && c_valid == 16
                && k_base + 4 <= kc_len
            {
                let off0 = (base_elem + k_base * row_stride + c_base) * 2;
                let off1 = (base_elem + (k_base + 1) * row_stride + c_base) * 2;
                let off2 = (base_elem + (k_base + 2) * row_stride + c_base) * 2;
                let off3 = (base_elem + (k_base + 3) * row_stride + c_base) * 2;
                if let (Some(s0), Some(s1), Some(s2), Some(s3), Some(d32)) = (
                    raw.get(off0..off0 + 32),
                    raw.get(off1..off1 + 32),
                    raw.get(off2..off2 + 32),
                    raw.get(off3..off3 + 32),
                    dst_quad.first_chunk_mut::<32>(),
                ) {
                    // SAFETY: `s0..s3` each have `32` readable bytes and `neon` is mandatory on `aarch64`.
                    unsafe {
                        pack_bfmmla_b_4x16_neon(
                            s0.as_ptr(),
                            s1.as_ptr(),
                            s2.as_ptr(),
                            s3.as_ptr(),
                            d32,
                        );
                    }
                    continue;
                }
            }
            for (local_k, row_buf) in rows4.iter_mut().enumerate() {
                row_buf.fill(0_u16);
                let k_idx = k_base + local_k;
                if k_idx >= kc_len {
                    continue;
                }
                let r_off = base_elem + k_idx * row_stride;
                if col_stride == 1 && elem_type == ElementType::Bf16 {
                    let b_off = (r_off + c_base) * 2;
                    if let (Some(src_b), Some(dst_sub)) = (
                        raw.get(b_off..b_off + c_valid * 2),
                        row_buf.get_mut(..c_valid),
                    ) {
                        bytemuck::cast_slice_mut::<u16, u8>(dst_sub).copy_from_slice(src_b);
                        continue;
                    }
                }
                if col_stride == 1
                    && elem_type == ElementType::F32
                    && let Some(src_b) =
                        raw.get((r_off + c_base) * 4..(r_off + c_base + c_valid) * 4)
                {
                    let dst_sub = row_buf.get_mut(..c_valid).unwrap_or(&mut []);
                    quantize_f32_raw_bytes_into_bf16_slice(
                        src_b,
                        bytemuck::cast_slice_mut::<u16, u8>(dst_sub),
                        isa,
                    );
                } else if col_stride == 1
                    && matches!(elem_type, ElementType::F8E4M3Fn | ElementType::F8E5M2)
                    && let (Some(src_b), Some(dst_sub)) = (
                        raw.get(r_off + c_base..r_off + c_base + c_valid),
                        row_buf.get_mut(..c_valid),
                    )
                {
                    unpack_fp8_to_bf16_u16_with_isa(
                        src_b,
                        elem_type == ElementType::F8E5M2,
                        dst_sub,
                        isa,
                    );
                } else {
                    for (c, slot16) in row_buf.iter_mut().take(c_valid).enumerate() {
                        *slot16 = decode_raw_elem_to_bf16_bits(
                            elem_type,
                            raw,
                            r_off + (c_base + c) * col_stride,
                        );
                    }
                }
            }
            let [rk0, rk1, rk2, rk3] = &rows4;
            for (cp, cp_dst) in dst_quad.chunks_exact_mut(4).enumerate() {
                let c0 = cp * 2;
                let c1 = c0 + 1;
                let e00 = rk0.get(c0).copied().unwrap_or(0);
                let e10 = rk1.get(c0).copied().unwrap_or(0);
                let e20 = rk2.get(c0).copied().unwrap_or(0);
                let e30 = rk3.get(c0).copied().unwrap_or(0);
                let e01 = rk0.get(c1).copied().unwrap_or(0);
                let e11 = rk1.get(c1).copied().unwrap_or(0);
                let e21 = rk2.get(c1).copied().unwrap_or(0);
                let e31 = rk3.get(c1).copied().unwrap_or(0);
                let w0 = u32::from(e00) | (u32::from(e10) << 16);
                let w1 = u32::from(e20) | (u32::from(e30) << 16);
                let w2 = u32::from(e01) | (u32::from(e11) << 16);
                let w3 = u32::from(e21) | (u32::from(e31) << 16);
                cp_dst.copy_from_slice(&[w0, w1, w2, w3]);
            }
        }
    }
}

/// Zero-spill `8x16` (`Tile8x16ZeroSpill`) / `4x16` (`Tile4x16SkinnyM`) `ARMv8.6-A` `BFMMLA`
/// cache-blocked GEMM core for [`SimdIsaLevel::Aarch64NeonBf16`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn batched_bfmmla_8x16_gemm_bytes_core(
    types: Bf16PairGemmTypes,
    lhs_bytes: &[u8],
    rhs_bytes: &[u8],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    lhs_strides: [usize; 3],
    rhs_strides: [usize; 3],
    isa: SimdIsaLevel,
    out_addr: usize,
    is_bf16_out: bool,
) {
    let [lbs, lrs, lcs] = lhs_strides;
    let [rbs, rrs, rcs] = rhs_strides;
    let mr = 8_usize;
    let nr = 16_usize;
    let kc_quads_max = GEMM_KC / 4;
    let a_single_stride = kc_quads_max * 16;
    let b_panel_max = kc_quads_max * 32;
    let nc_strip_step = n.clamp(GEMM_SHARED_B_NC_STRIP, 2048).div_ceil(nr).max(1) * nr;
    let num_pc = k.div_ceil(GEMM_KC);
    let total_work = batch.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let pool = active_gemm_worker_pool();
    let single_panel_l2 = num_pc <= 128;
    let m_panels_total = m.div_ceil(mr);

    let eval_2d_tile_range = |b_idx: usize,
                              jc: usize,
                              nc_len: usize,
                              n_panels: usize,
                              np_per_tile: usize,
                              n_tile_count: usize,
                              b_strip: &[u32],
                              tile_start: usize,
                              tile_cnt: usize| {
        let out_batch_off = b_idx * m * n;
        let b_blk_stride = n_panels * b_panel_max;
        let mut stack_a = AlignedL1PackScratch::<2048> {
            words: [0_u32; 2048],
        };
        let mut heap_a = if single_panel_l2 && num_pc > 4 {
            vec![0_u32; num_pc * a_single_stride]
        } else if !single_panel_l2 {
            vec![0_u32; a_single_stride]
        } else {
            Vec::new()
        };
        let pack_a_all: &mut [u32] = if single_panel_l2 && num_pc <= 4 {
            stack_a
                .words
                .get_mut(..num_pc * a_single_stride)
                .unwrap_or(&mut [])
        } else {
            heap_a.as_mut_slice()
        };
        let mut deep_bf16_acc = if !single_panel_l2 && is_bf16_out {
            vec![0.0_f32; mr * np_per_tile * nr]
        } else {
            Vec::new()
        };
        let mut acc_tile = [0.0_f32; 128];
        let mut cached_mt: Option<usize> = None;

        for local_t in 0..tile_cnt {
            let t_idx = tile_start + local_t;
            let mt = t_idx / n_tile_count;
            let nt = t_idx % n_tile_count;
            let row_start = mt * mr;
            let rows_valid = (m - row_start).min(mr);
            let quad_shape = if rows_valid <= 4 {
                BfmmlaRegisterQuadShape::Tile4x16SkinnyM
            } else {
                BfmmlaRegisterQuadShape::Tile8x16ZeroSpill
            };
            let jp_start = nt * np_per_tile;
            let jp_end = (jp_start + np_per_tile).min(n_panels);

            if single_panel_l2 {
                if cached_mt != Some(mt) {
                    for pc_blk in 0..num_pc {
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let kc_quads = kc_len.div_ceil(4);
                        let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                        let dst_off = pc_blk * a_single_stride;
                        let a_sub = pack_a_all
                            .get_mut(dst_off..dst_off + kc_quads * 16)
                            .unwrap_or(&mut []);
                        pack_panel_a_bfmmla_8x4_into_slice(
                            types.lhs_elem_type,
                            lhs_bytes,
                            lhs_base,
                            lrs,
                            lcs,
                            rows_valid,
                            kc_len,
                            isa,
                            a_sub,
                        );
                    }
                    cached_mt = Some(mt);
                }

                for jp in jp_start..jp_end {
                    let jr = jp * nr;
                    let cols_valid = (nc_len - jr).min(nr);
                    simd_microkernels::accumulate_bfmmla_8x16_pc_chain(
                        isa,
                        quad_shape,
                        pack_a_all,
                        b_strip,
                        a_single_stride,
                        b_blk_stride,
                        jp,
                        num_pc,
                        k,
                        GEMM_KC,
                        &mut acc_tile,
                    );
                    for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate() {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                        let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                        if is_bf16_out {
                            // SAFETY: Disjoint `[c_off*2 .. (c_off+cols_valid)*2)` output byte slice per `(mt, nt)`.
                            let dst_b = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut u8).add(c_off * 2),
                                    cols_valid * 2,
                                )
                            };
                            quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                        } else {
                            // SAFETY: Disjoint `[c_off .. c_off+cols_valid)` output float slice per `(mt, nt)`.
                            let dst_f = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(c_off),
                                    cols_valid,
                                )
                            };
                            dst_f.copy_from_slice(src_r);
                        }
                    }
                }
            } else {
                let local_cols_stride = (jp_end - jp_start) * nr;
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let kc_quads = kc_len.div_ceil(4);
                    let a_p_len = kc_quads * 16;
                    let b_p_len = kc_quads * 32;
                    let lhs_base = b_idx * lbs + row_start * lrs + pc * lcs;
                    let a_sub = pack_a_all.get_mut(..a_p_len).unwrap_or(&mut []);
                    pack_panel_a_bfmmla_8x4_into_slice(
                        types.lhs_elem_type,
                        lhs_bytes,
                        lhs_base,
                        lrs,
                        lcs,
                        rows_valid,
                        kc_len,
                        isa,
                        a_sub,
                    );
                    let lhs_m = pack_a_all.get(..a_p_len).unwrap_or(&[]);
                    for jp in jp_start..jp_end {
                        let jr = jp * nr;
                        let cols_valid = (nc_len - jr).min(nr);
                        let b_off = pc_blk * b_blk_stride + jp * b_p_len;
                        let rhs_m = b_strip.get(b_off..b_off + b_p_len).unwrap_or(&[]);
                        let _ = accumulate_bfmmla_block_8x16_checked(
                            isa,
                            quad_shape,
                            lhs_m,
                            rhs_m,
                            kc_quads,
                            true,
                            &mut acc_tile,
                        );
                        for (r, tile_row) in acc_tile.chunks_exact(nr).take(rows_valid).enumerate()
                        {
                            let src_r = tile_row.get(..cols_valid).unwrap_or(&[]);
                            if is_bf16_out {
                                let acc_off = r * local_cols_stride + (jp - jp_start) * nr;
                                let dst_acc = deep_bf16_acc
                                    .get_mut(acc_off..acc_off + cols_valid)
                                    .unwrap_or(&mut []);
                                if pc_blk == 0 {
                                    dst_acc.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_acc.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            } else {
                                let c_off = out_batch_off + (row_start + r) * n + (jc + jr);
                                // SAFETY: Disjoint `[c_off .. c_off+cols_valid)` output float slice per `(mt, nt)`.
                                let dst_f = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (out_addr as *mut f32).add(c_off),
                                        cols_valid,
                                    )
                                };
                                if pc_blk == 0 {
                                    dst_f.copy_from_slice(src_r);
                                } else {
                                    for (d, &s) in dst_f.iter_mut().zip(src_r.iter()) {
                                        *d += s;
                                    }
                                }
                            }
                        }
                    }
                }
                if is_bf16_out {
                    let valid_cols = ((jp_end - jp_start) * nr).min(nc_len - jp_start * nr);
                    for r in 0..rows_valid {
                        let c_off = out_batch_off + (row_start + r) * n + (jc + jp_start * nr);
                        let src_r = deep_bf16_acc
                            .get(r * local_cols_stride..r * local_cols_stride + valid_cols)
                            .unwrap_or(&[]);
                        // SAFETY: Disjoint `[c_off*2 .. (c_off+valid_cols)*2)` output byte slice per `(mt, nt)`.
                        let dst_b = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(c_off * 2),
                                valid_cols * 2,
                            )
                        };
                        quantize_f32_slice_to_bf16_bytes_with_isa(src_r, dst_b, isa);
                    }
                }
            }
        }
    };

    for b_idx in 0..batch {
        let can_cache_rhs = b_idx == 0
            && num_pc * (nc_strip_step / nr) * b_panel_max <= MAX_CACHED_PACKED_STRIP_F32_LEN;
        let mut jc = 0_usize;
        while jc < n {
            let nc_len = (n - jc).min(nc_strip_step);
            let n_panels = nc_len.div_ceil(nr);
            let b_blk_stride = n_panels * b_panel_max;
            let strip_words = num_pc * b_blk_stride;
            let (cache_key, cached_arc) = if can_cache_rhs {
                lookup_cached_packed_panel_fast(
                    rhs_bytes,
                    k,
                    n,
                    jc,
                    nc_len,
                    rrs,
                    rcs,
                    types.rhs_elem_type.as_raw(),
                    types.rhs_cast_fold,
                    isa.as_raw() | 0xA0,
                )
            } else {
                (None, None)
            };
            let held_arc: Arc<Vec<f32>>;
            let local_b_vec: Vec<f32>;
            let mut l2_scratch_b: Vec<u32> = Vec::new();
            let use_l1_l2_fast_path =
                cached_arc.is_none() && cache_key.is_none() && num_pc <= 2 && n_panels <= 16;
            let b_strip_u32: &[u32] = if let Some(arc_f32) = cached_arc {
                held_arc = arc_f32;
                bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
            } else if use_l1_l2_fast_path {
                l2_scratch_b = L2_PACK_B_SCRATCH.with(std::cell::Cell::take);
                if l2_scratch_b.len() < strip_words {
                    l2_scratch_b.resize(strip_words, 0_u32);
                }
                for pc_blk in 0..num_pc {
                    let pc = pc_blk * GEMM_KC;
                    let kc_len = (k - pc).min(GEMM_KC);
                    let rhs_base = b_idx * rbs + pc * rrs + jc * rcs;
                    let dst_blk = l2_scratch_b
                        .get_mut(pc_blk * b_blk_stride..(pc_blk + 1) * b_blk_stride)
                        .unwrap_or(&mut []);
                    pack_panel_b_bfmmla_4x16_into_slice(
                        types.rhs_elem_type,
                        rhs_bytes,
                        rhs_base,
                        rrs,
                        rcs,
                        kc_len,
                        nc_len,
                        isa,
                        dst_blk,
                    );
                }
                l2_scratch_b.get(..strip_words).unwrap_or(&[])
            } else {
                let mut packed_f32 = vec![0.0_f32; strip_words];
                let packed_addr = packed_f32.as_mut_ptr() as usize;
                let total_b_items = num_pc * n_panels;
                let min_b_per_shard =
                    if total_work >= effective_gemm_parallel_threshold() && total_b_items >= 4 {
                        total_b_items
                            .div_ceil((pool.worker_count() + 1).max(1))
                            .max(2)
                    } else {
                        total_b_items.max(1)
                    };
                pool.execute_parallel_items(total_b_items, min_b_per_shard, |b_start, b_cnt| {
                    for local_bi in 0..b_cnt {
                        let bi = b_start + local_bi;
                        let pc_blk = bi / n_panels;
                        let p_idx = bi % n_panels;
                        let pc = pc_blk * GEMM_KC;
                        let kc_len = (k - pc).min(GEMM_KC);
                        let kc_quads = kc_len.div_ceil(4);
                        let p_words = kc_quads * 32;
                        let c_off = p_idx * nr;
                        let c_len = (nc_len - c_off).min(nr);
                        let rhs_base = b_idx * rbs + pc * rrs + (jc + c_off) * rcs;
                        // SAFETY: Disjoint `[pc_blk * b_blk_stride + p_idx * p_words .. + p_words)` panel per `(pc_blk, p_idx)`.
                        let dst_blk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (packed_addr as *mut u32)
                                    .add(pc_blk * b_blk_stride + p_idx * p_words),
                                p_words,
                            )
                        };
                        pack_panel_b_bfmmla_4x16_into_slice(
                            types.rhs_elem_type,
                            rhs_bytes,
                            rhs_base,
                            rrs,
                            rcs,
                            kc_len,
                            c_len,
                            isa,
                            dst_blk,
                        );
                    }
                });
                if let Some(ck) = cache_key {
                    let arc_f32 = Arc::new(packed_f32);
                    global_packed_panel_cache()
                        .lock()
                        .insert(ck, Arc::clone(&arc_f32));
                    held_arc = arc_f32;
                    bytemuck::cast_slice::<f32, u32>(held_arc.as_slice())
                } else {
                    local_b_vec = packed_f32;
                    bytemuck::cast_slice::<f32, u32>(local_b_vec.as_slice())
                }
            };

            let small_l2_contraction = total_work <= 256 * 256 * 256;
            let max_small_cap = if m_panels_total >= 16 { 16 } else { 8 };
            let small_max_threads = (pool.worker_count() + 1)
                .min(total_work.div_ceil(262_144).max(2))
                .clamp(1, max_small_cap);
            let min_parallel_panels = if small_l2_contraction {
                small_max_threads
            } else {
                (pool.worker_count() + 1).saturating_mul(2).max(1)
            };
            let needed_n_tiles = if m_panels_total >= min_parallel_panels {
                1
            } else {
                min_parallel_panels
                    .div_ceil(m_panels_total.max(1))
                    .clamp(1, n_panels.max(1))
            };
            let np_per_tile = n_panels.div_ceil(needed_n_tiles).max(1);
            let n_tile_count = n_panels.div_ceil(np_per_tile).max(1);
            let total_2d_tiles = m_panels_total * n_tile_count;
            let target_chunks =
                (pool.worker_count() + 1).saturating_mul((total_work / 1_073_741_825) + 1);
            let min_tiles_per_worker: usize = if small_l2_contraction {
                total_2d_tiles.div_ceil(small_max_threads).max(1)
            } else {
                total_2d_tiles.div_ceil(target_chunks).max(1)
            };

            let skinny_n_parallel = crate::types::DecodeSkinnyRowCount::classify(m).is_some()
                && k.saturating_mul(n) >= 262_144
                && total_2d_tiles >= 2;
            if (total_work >= effective_gemm_parallel_threshold() || skinny_n_parallel)
                && total_2d_tiles >= 2
            {
                pool.execute_parallel_items(
                    total_2d_tiles,
                    min_tiles_per_worker,
                    |t_start, t_cnt| {
                        eval_2d_tile_range(
                            b_idx,
                            jc,
                            nc_len,
                            n_panels,
                            np_per_tile,
                            n_tile_count,
                            b_strip_u32,
                            t_start,
                            t_cnt,
                        );
                    },
                );
            } else {
                eval_2d_tile_range(
                    b_idx,
                    jc,
                    nc_len,
                    n_panels,
                    n_panels.max(1),
                    1,
                    b_strip_u32,
                    0,
                    m_panels_total,
                );
            }
            if !l2_scratch_b.is_empty() {
                L2_PACK_B_SCRATCH.with(|cell| cell.set(l2_scratch_b));
            }
            jc += nc_len;
        }
    }
}
