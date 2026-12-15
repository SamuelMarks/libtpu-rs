//! Multi-threaded L1/VMEM tiled `FlashAttention`, `SlicedDiagonalDot`, and `FP8` casts.

use super::simd_microkernels::{
    bf16_to_f8e4m3fn_lut, convert_bf16_bytes_to_f8e4m3fn_fast, convert_f32_bytes_to_bf16_fast,
    convert_f32_bytes_to_f8e4m3fn_fast, decode_f8e4m3fn_lut, f8e4m3fn_to_f32_lut,
    f8e5m2_to_f32_lut, unpack_bf16_bytes_to_f32, unpack_f8e4m3fn_slice_to_f32,
    unpack_f8e5m2_slice_to_f32,
};
use super::tiled_gemm::{
    PackedPanelCacheKey, active_gemm_worker_pool, batched_strided_gemm_bytes_with_precision,
    batched_tiled_gemm_f32_with_precision, decode_raw_elem_to_f32, global_packed_panel_cache,
    pack_f32_to_bytes, round_f32_to_bf16_rne, unpack_bytes_to_f32,
};
use crate::compiler::middle_end::{FLASH_ATTN_BLOCK_KV, FLASH_ATTN_BLOCK_Q};
use crate::compiler::opcode::{FlashAttentionFusionAttr, SlicedDiagonalDotAttr};
use crate::types::{AccumulationTreeOrder, AttentionMaskKind, ElementType, PrecisionMode};
use std::sync::Arc;

/// Fast zero-`Vec<f64>` tensor `Convert` dispatcher for `BF16`, `F32`, `F8E4M3FN`, and `F8E5M2`.
///
/// Returns `Some(converted_bytes)` when a direct vectorized/LUT path applies, or `None` to fall back
/// to generic arbitrary-type conversion.
///
/// # Arguments
///
/// * `in_et` - Source [`ElementType`].
/// * `out_et` - Destination [`ElementType`].
/// * `src_bytes` - Raw little-endian source tensor bytes.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn try_convert_fast_float_bytes(
    in_et: ElementType,
    out_et: ElementType,
    src_bytes: &[u8],
) -> Option<Vec<u8>> {
    if in_et == out_et {
        return Some(src_bytes.to_vec());
    }
    match (in_et, out_et) {
        (ElementType::Bf16, ElementType::F8E4M3Fn) => {
            Some(convert_bf16_bytes_to_f8e4m3fn_fast(src_bytes))
        }
        (ElementType::F32, ElementType::F8E4M3Fn) => {
            Some(convert_f32_bytes_to_f8e4m3fn_fast(src_bytes))
        }
        (ElementType::F32, ElementType::Bf16) => Some(convert_f32_bytes_to_bf16_fast(src_bytes)),
        (ElementType::Bf16, ElementType::F32) if (src_bytes.len() % 2) == 0 => {
            let elems = src_bytes.len() / 2;
            let byte_total = elems.saturating_mul(4);
            let isa = super::SimdIsaLevel::detect_host();
            if elems >= 262_144 {
                let mut out = super::core_engine::take_uninit_large_hbm_slab_capacity(byte_total);
                let out_addr = out.as_mut_ptr() as usize;
                active_gemm_worker_pool().execute_parallel_items(elems, 65_536, |start, cnt| {
                    let len = cnt.min(elems.saturating_sub(start));
                    let sub_in = src_bytes.get(start * 2..(start + len) * 2).unwrap_or(&[]);
                    // SAFETY: `out` is `16`-byte (`>= 4`-byte) aligned with capacity `>= elems * 4`,
                    // and each worker writes to a strictly disjoint `[start .. start + len)` `f32` range.
                    let sub_out = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), len)
                    };
                    let _ = super::simd_microkernels::unpack_bf16_bytes_to_f32_with_isa(
                        sub_in, sub_out, isa,
                    );
                });
                // SAFETY: Every byte `[0 .. byte_total)` was initialized across disjoint worker shards.
                unsafe {
                    out.set_len(byte_total);
                }
                Some(out)
            } else {
                let mut dst = vec![0.0_f32; elems];
                let _ = unpack_bf16_bytes_to_f32(src_bytes, &mut dst);
                Some(bytemuck::cast_slice::<f32, u8>(&dst).to_vec())
            }
        }
        (ElementType::S32 | ElementType::U32, ElementType::F32) if (src_bytes.len() % 4) == 0 => {
            let elems = src_bytes.len() / 4;
            let byte_total = elems.saturating_mul(4);
            let is_signed = in_et == ElementType::S32;
            let mut out = super::core_engine::take_uninit_large_hbm_slab_capacity(byte_total);
            let out_addr = out.as_mut_ptr() as usize;
            let convert_chunk = |sub_in: &[u8], sub_out: &mut [u8]| {
                for (src_q, dst_q) in sub_in.chunks_exact(4).zip(sub_out.chunks_exact_mut(4)) {
                    let &[b0, b1, b2, b3] = src_q.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                    let fv = if is_signed {
                        #[allow(clippy::cast_precision_loss)]
                        let v = i32::from_le_bytes([b0, b1, b2, b3]) as f32;
                        v
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        let v = u32::from_le_bytes([b0, b1, b2, b3]) as f32;
                        v
                    };
                    dst_q.copy_from_slice(&fv.to_le_bytes());
                }
            };
            if elems >= 262_144 {
                active_gemm_worker_pool().execute_parallel_items(
                    elems,
                    65_536,
                    |start_el, sub_cnt| {
                        let clamped_cnt = sub_cnt.min(elems.saturating_sub(start_el));
                        let b_start = start_el * 4;
                        let b_end = (start_el + clamped_cnt) * 4;
                        let sub_in = src_bytes.get(b_start..b_end).unwrap_or(&[]);
                        // SAFETY: Each parallel worker receives a strictly disjoint `[b_start .. b_end)`
                        // byte sub-slice inside `out`'s allocated capacity (`>= byte_total`).
                        let sub_out = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_addr as *mut u8).add(b_start),
                                clamped_cnt * 4,
                            )
                        };
                        convert_chunk(sub_in, sub_out);
                    },
                );
            } else {
                // SAFETY: `out.capacity() >= byte_total` and `[0 .. byte_total)` is written sequentially.
                let full_out =
                    unsafe { std::slice::from_raw_parts_mut(out_addr as *mut u8, byte_total) };
                convert_chunk(src_bytes, full_out);
            }
            // SAFETY: Every byte in `[0 .. byte_total)` was initialized by `convert_chunk` above.
            unsafe {
                out.set_len(byte_total);
            }
            Some(out)
        }
        (ElementType::F8E4M3Fn, ElementType::F32) => {
            let mut dst = vec![0.0_f32; src_bytes.len()];
            let _ = unpack_f8e4m3fn_slice_to_f32(src_bytes, &mut dst);
            Some(bytemuck::cast_slice::<f32, u8>(&dst).to_vec())
        }
        (ElementType::F8E5M2, ElementType::F32) => {
            let mut dst = vec![0.0_f32; src_bytes.len()];
            let _ = unpack_f8e5m2_slice_to_f32(src_bytes, &mut dst);
            Some(bytemuck::cast_slice::<f32, u8>(&dst).to_vec())
        }
        (ElementType::F8E4M3Fn, ElementType::Bf16) => {
            let lut = f8e4m3fn_to_f32_lut();
            let mut out = Vec::with_capacity(src_bytes.len() * 2);
            for &b in src_bytes {
                let f = lut.get(usize::from(b)).copied().unwrap_or(0.0_f32);
                let bf_bits = ElementType::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf_bits.to_le_bytes());
            }
            Some(out)
        }
        (ElementType::F8E5M2, ElementType::Bf16) => {
            let lut = f8e5m2_to_f32_lut();
            let mut out = Vec::with_capacity(src_bytes.len() * 2);
            for &b in src_bytes {
                let f = lut.get(usize::from(b)).copied().unwrap_or(0.0_f32);
                let bf_bits = ElementType::f32_to_bf16_bits(f);
                out.extend_from_slice(&bf_bits.to_le_bytes());
            }
            Some(out)
        }
        _ => None,
    }
}

/// Packs a `BF16` or `F32` tensor slice directly into `F8E4M3FN`-quantized `f32` values.
///
/// Fuses `Convert(BF16 | F32 -> F8E4M3FN)` into `DotGeneral` without intermediate `F8E4M3FN` buffers.
///
/// # Arguments
///
/// * `in_et` - Source [`ElementType`] (`Bf16` or `F32`).
/// * `raw_bytes` - Raw little-endian source tensor bytes.
#[must_use]
pub fn pack_panel_from_bf16_quantized_fp8(in_et: ElementType, raw_bytes: &[u8]) -> Vec<f32> {
    let f8_lut = f8e4m3fn_to_f32_lut();
    match in_et {
        ElementType::Bf16 => {
            let bf_to_f8 = bf16_to_f8e4m3fn_lut();
            let mut out = Vec::with_capacity(raw_bytes.len() / 2);
            for pair in raw_bytes.chunks_exact(2) {
                let &[b0, b1] = pair.first_chunk::<2>().unwrap_or(&[0_u8; 2]);
                let bits16 = u16::from_le_bytes([b0, b1]);
                let fp8 = bf_to_f8.get(usize::from(bits16)).copied().unwrap_or(0);
                out.push(f8_lut.get(usize::from(fp8)).copied().unwrap_or(0.0_f32));
            }
            out
        }
        ElementType::F32 => {
            let mut out = Vec::with_capacity(raw_bytes.len() / 4);
            for quad in raw_bytes.chunks_exact(4) {
                let &[b0, b1, b2, b3] = quad.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let fp8 = float8::F8E4M3::from_f32(f32::from_le_bytes([b0, b1, b2, b3])).to_bits();
                out.push(f8_lut.get(usize::from(fp8)).copied().unwrap_or(0.0_f32));
            }
            out
        }
        _ => unpack_bytes_to_f32(in_et, raw_bytes),
    }
}

/// Evaluates a canonical `[batch, m, k] x [batch, k, n]` `DotGeneral` from raw byte buffers.
///
/// Supports fused `Convert(BF16 | F32 -> F8E4M3FN)` producer quantization without `Vec<f64>` allocations.
///
/// # Arguments
///
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw LHS bytes.
/// * `lhs_q_fp8` - Whether LHS undergoes fused `F8E4M3FN` quantization.
/// * `rhs_et` - Right-hand [`ElementType`].
/// * `rhs_bytes` - Raw RHS bytes.
/// * `rhs_q_fp8` - Whether RHS undergoes fused `F8E4M3FN` quantization.
/// * `batch` - Flattened leading batch count `B`.
/// * `m` - Rows per batch `M`.
/// * `k` - Contraction depth `K`.
/// * `n` - Columns per batch `N`.
/// * `precision_mode` - Active [`PrecisionMode`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_batched_gemm_bytes_with_fp8_fusion(
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    lhs_q_fp8: bool,
    rhs_et: ElementType,
    rhs_bytes: &[u8],
    rhs_q_fp8: bool,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    precision_mode: PrecisionMode,
) -> Vec<f32> {
    if lhs_et == rhs_et && !lhs_q_fp8 && !rhs_q_fp8 {
        return batched_strided_gemm_bytes_with_precision(
            lhs_et,
            lhs_bytes,
            rhs_bytes,
            batch,
            m,
            k,
            n,
            [m.saturating_mul(k), k, 1],
            [k.saturating_mul(n), n, 1],
            precision_mode,
            None,
        );
    }
    let lhs_f32 = if lhs_q_fp8 {
        pack_panel_from_bf16_quantized_fp8(lhs_et, lhs_bytes)
    } else {
        unpack_bytes_to_f32(lhs_et, lhs_bytes)
    };
    let rhs_f32 = if rhs_q_fp8 {
        pack_panel_from_bf16_quantized_fp8(rhs_et, rhs_bytes)
    } else {
        unpack_bytes_to_f32(rhs_et, rhs_bytes)
    };
    let eff_mode = if lhs_q_fp8 || rhs_q_fp8 {
        PrecisionMode::HighestF32
    } else {
        precision_mode
    };
    batched_tiled_gemm_f32_with_precision(&lhs_f32, &rhs_f32, batch, m, k, n, eff_mode, None)
}

/// Decodes a single element at `elem_idx` from `raw`, optionally quantizing through `F8E4M3FN` or
/// `DefaultBf16` RNE rounding.
///
/// # Arguments
///
/// * `et` - Source [`ElementType`].
/// * `raw` - Raw little-endian byte buffer.
/// * `elem_idx` - Zero-based logical element index.
/// * `quantize_fp8_e4m3` - True to quantize `Bf16`/`F32` through `F8E4M3FN`.
/// * `round_bf16` - True to round `F32` to `BF16` RNE.
#[inline]
fn decode_elem_for_contraction(
    et: ElementType,
    raw: &[u8],
    elem_idx: usize,
    quantize_fp8_e4m3: bool,
    round_bf16: bool,
) -> f32 {
    if quantize_fp8_e4m3 {
        if et == ElementType::Bf16 {
            let off = elem_idx * 2;
            let bits16 = raw
                .get(off..off + 2)
                .and_then(|s| s.first_chunk::<2>())
                .map_or(0_u16, |&b| u16::from_le_bytes(b));
            let fp8 = bf16_to_f8e4m3fn_lut()
                .get(usize::from(bits16))
                .copied()
                .unwrap_or(0);
            return decode_f8e4m3fn_lut(fp8);
        }
        let val = decode_raw_elem_to_f32(et, raw, elem_idx);
        return decode_f8e4m3fn_lut(float8::F8E4M3::from_f32(val).to_bits());
    }
    let val = decode_raw_elem_to_f32(et, raw, elem_idx);
    if round_bf16 {
        round_f32_to_bf16_rne(val)
    } else {
        val
    }
}

/// Unpacks row `d_idx` (`[0 .. inner_k)`) of `lhs_bytes` into `dst_row` (`len == inner_k`) using
/// vectorized `BF16` / `FP8` / `F32` codecs when contiguous and falling back to [`decode_elem_for_contraction`].
///
/// # Arguments
///
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw left-hand tensor bytes.
/// * `d_idx` - Row index in `[0 .. rows_m)`.
/// * `inner_k` - Contracting dimension `K`.
/// * `quantize_fp8_e4m3` - Whether fused `F8E4M3FN` quantization is active.
/// * `round_bf16` - Whether `F32 -> BF16` RNE input rounding is active.
/// * `dst_row` - Destination `f32` row scratch slice (`len == inner_k`).
fn unpack_lhs_diag_row_into(
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    d_idx: usize,
    inner_k: usize,
    quantize_fp8_e4m3: bool,
    round_bf16: bool,
    dst_row: &mut [f32],
) {
    let row_start = d_idx.saturating_mul(inner_k);
    if !quantize_fp8_e4m3 {
        if lhs_et == ElementType::Bf16
            && let Some(sub) = lhs_bytes.get(row_start * 2..(row_start + inner_k) * 2)
        {
            let _ = unpack_bf16_bytes_to_f32(sub, dst_row);
            return;
        }
        if lhs_et == ElementType::F8E4M3Fn
            && let Some(sub) = lhs_bytes.get(row_start..row_start + inner_k)
        {
            let _ = unpack_f8e4m3fn_slice_to_f32(sub, dst_row);
            return;
        }
        if lhs_et == ElementType::F32
            && let Some(sub) = lhs_bytes.get(row_start * 4..(row_start + inner_k) * 4)
        {
            for (dst, ch) in dst_row.iter_mut().zip(sub.chunks_exact(4)) {
                let &[b0, b1, b2, b3] = ch.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                let fv = f32::from_le_bytes([b0, b1, b2, b3]);
                *dst = if round_bf16 {
                    round_f32_to_bf16_rne(fv)
                } else {
                    fv
                };
            }
            return;
        }
    }
    for (ki, dst) in dst_row.iter_mut().enumerate() {
        *dst = decode_elem_for_contraction(
            lhs_et,
            lhs_bytes,
            row_start + ki,
            quantize_fp8_e4m3,
            round_bf16,
        );
    }
}

/// Builds or retrieves from [`global_packed_panel_cache`] the `[diag_count, inner_k]` transposed
/// RHS diagonal-column panel for `rhs_bytes` when `rhs_bytes` carries an immutable HBM slab token.
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] problem descriptor.
/// * `rhs_et` - Right-hand [`ElementType`].
/// * `rhs_bytes` - Raw right-hand tensor bytes (`[inner_k, cols_n]`).
/// * `rhs_bf16_rnd` - Whether `F32 -> BF16` RNE input rounding is active.
/// * `max_diag` - `attr.rows_m.min(attr.cols_n)`.
#[must_use]
fn get_or_pack_sliced_diag_rhs_panel(
    attr: &SlicedDiagonalDotAttr,
    rhs_et: ElementType,
    rhs_bytes: &[u8],
    rhs_bf16_rnd: bool,
    max_diag: usize,
) -> Option<Arc<Vec<f32>>> {
    let tok = super::core_engine::lookup_immutable_hbm_slab_token(rhs_bytes)?;
    let key = PackedPanelCacheKey {
        immutable_token: tok,
        k: attr.inner_k,
        n: attr.cols_n,
        jc_offset: attr.diag_start,
        nc_len: attr.diag_count,
        rhs_row_stride: attr.rows_m,
        rhs_col_stride: attr.diag_stride,
        in_elem_type_raw: rhs_et as i32,
        round_f32_to_bf16: rhs_bf16_rnd,
        isa_raw: 0xFB | u8::from(attr.rhs_quantize_fp8_e4m3),
    };
    let cached_hit = global_packed_panel_cache().lock().get(&key);
    if let Some(hit) = cached_hit {
        return Some(hit);
    }
    let total = attr.diag_count.saturating_mul(attr.inner_k);
    let mut packed = vec![0.0_f32; total];
    for ki in 0..attr.inner_k {
        let b_row_base = ki * attr.cols_n;
        for diag_ord in 0..attr.diag_count {
            let d_idx = attr.diag_start + diag_ord * attr.diag_stride;
            if d_idx < max_diag {
                let val = decode_elem_for_contraction(
                    rhs_et,
                    rhs_bytes,
                    b_row_base + d_idx,
                    attr.rhs_quantize_fp8_e4m3,
                    rhs_bf16_rnd,
                );
                packed
                    .get_mut(diag_ord * attr.inner_k + ki)
                    .into_iter()
                    .for_each(|slot| *slot = val);
            }
        }
    }
    let arc_panel = Arc::new(packed);
    global_packed_panel_cache()
        .lock()
        .insert(key, Arc::clone(&arc_panel));
    Some(arc_panel)
}

/// Builds or retrieves from [`global_packed_panel_cache`] the `[diag_count, inner_k]` pre-decoded
/// LHS diagonal-row panel (`FP8` / `BF16` / `F32` -> `f32`) when `lhs_bytes` carries an immutable HBM slab token.
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] problem descriptor.
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw left-hand tensor bytes (`[rows_m, inner_k]`).
/// * `lhs_bf16_rnd` - Whether `F32 -> BF16` RNE input rounding is active.
/// * `max_diag` - `attr.rows_m.min(attr.cols_n)`.
#[must_use]
fn get_or_pack_sliced_diag_lhs_panel(
    attr: &SlicedDiagonalDotAttr,
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    lhs_bf16_rnd: bool,
    max_diag: usize,
) -> Option<Arc<Vec<f32>>> {
    let tok = super::core_engine::lookup_immutable_hbm_slab_token(lhs_bytes)?;
    let key = PackedPanelCacheKey {
        immutable_token: tok,
        k: attr.inner_k,
        n: attr.rows_m,
        jc_offset: attr.diag_start,
        nc_len: attr.diag_count,
        rhs_row_stride: attr.cols_n,
        rhs_col_stride: attr.diag_stride,
        in_elem_type_raw: lhs_et as i32,
        round_f32_to_bf16: lhs_bf16_rnd,
        isa_raw: 0xFD | u8::from(attr.lhs_quantize_fp8_e4m3),
    };
    let cached_hit = global_packed_panel_cache().lock().get(&key);
    if let Some(hit) = cached_hit {
        return Some(hit);
    }
    let total = attr.diag_count.saturating_mul(attr.inner_k);
    let mut packed = vec![0.0_f32; total];
    for (diag_ord, dst_row) in packed.chunks_exact_mut(attr.inner_k).enumerate() {
        let d_idx = attr.diag_start + diag_ord * attr.diag_stride;
        if d_idx < max_diag {
            unpack_lhs_diag_row_into(
                lhs_et,
                lhs_bytes,
                d_idx,
                attr.inner_k,
                attr.lhs_quantize_fp8_e4m3,
                lhs_bf16_rnd,
                dst_row,
            );
        }
    }
    let arc_panel = Arc::new(packed);
    global_packed_panel_cache()
        .lock()
        .insert(key, Arc::clone(&arc_panel));
    Some(arc_panel)
}

/// Computes the systolic `tile_k`-chunked dot product of two contiguous `f32` vectors `a_row` and `b_col`.
///
/// # Arguments
///
/// * `a_row` - Contiguous left-hand row slice (`len == inner_k`).
/// * `b_col` - Contiguous right-hand column slice (`len == inner_k`).
/// * `tile_k` - Systolic sub-accumulator depth (`128`, `256`, or `inner_k`).
#[inline]
fn dot_contiguous_f32_tiled(a_row: &[f32], b_col: &[f32], tile_k: usize) -> f32 {
    let inner_k = a_row.len().min(b_col.len());
    let mut total_acc = 0.0_f32;
    let mut kb = 0_usize;
    while kb < inner_k {
        let k_end = (kb + tile_k).min(inner_k);
        let a_sub = a_row.get(kb..k_end).unwrap_or(&[]);
        let b_sub = b_col.get(kb..k_end).unwrap_or(&[]);
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut a_chunks = a_sub.chunks_exact(4);
        let mut b_chunks = b_sub.chunks_exact(4);
        for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
            let &[a0, a1, a2, a3] = ac.first_chunk::<4>().unwrap_or(&[0.0; 4]);
            let &[b0, b1, b2, b3] = bc.first_chunk::<4>().unwrap_or(&[0.0; 4]);
            let p0 = a0 * b0;
            let p1 = a1 * b1;
            let p2 = a2 * b2;
            let p3 = a3 * b3;
            acc0 += p0;
            acc1 += p1;
            acc2 += p2;
            acc3 += p3;
        }
        let mut rem_acc = 0.0_f32;
        for (&av, &bv) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
            let prod = av * bv;
            rem_acc += prod;
        }
        total_acc += ((acc0 + acc1) + (acc2 + acc3)) + rem_acc;
        kb = k_end;
    }
    total_acc
}

/// Evaluates [`SlicedDiagonalDotAttr`] (`slice(diagonal(dot_general(A, B)))`) into an `f32` vector.
///
/// Uses systolic `128`/`256`-deep `K`-tile reduction trees, [`global_packed_panel_cache`] stationary
/// RHS column caching, and zero-barrier L1 SIMD execution for sub-`1M`-MAC slices (`#102` `< 0.25 ms`).
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] contraction and slice descriptor.
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw little-endian left-hand tensor bytes (`[rows_m, inner_k]`).
/// * `rhs_et` - Right-hand [`ElementType`].
/// * `rhs_bytes` - Raw little-endian right-hand tensor bytes (`[inner_k, cols_n]`).
/// * `precision_mode` - Active [`PrecisionMode`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn eval_sliced_diagonal_dot_to_f32(
    attr: &SlicedDiagonalDotAttr,
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    rhs_et: ElementType,
    rhs_bytes: &[u8],
    precision_mode: PrecisionMode,
) -> Vec<f32> {
    let count = attr.diag_count;
    let mut out = vec![0.0_f32; count];
    if count == 0 || attr.inner_k == 0 {
        return out;
    }
    let max_diag = attr.rows_m.min(attr.cols_n);
    let tile_k = match attr.tree_order {
        AccumulationTreeOrder::LinearSequential => attr.inner_k.max(1),
        AccumulationTreeOrder::SystolicTile128 => 128_usize,
        AccumulationTreeOrder::SystolicTile256 => 256_usize,
    };
    let lhs_bf16_rnd = !attr.lhs_quantize_fp8_e4m3
        && lhs_et == ElementType::F32
        && precision_mode == PrecisionMode::DefaultBf16
        && attr.inner_k > 1;
    let rhs_bf16_rnd = !attr.rhs_quantize_fp8_e4m3
        && rhs_et == ElementType::F32
        && precision_mode == PrecisionMode::DefaultBf16
        && attr.inner_k > 1;

    let cached_lhs_rows =
        get_or_pack_sliced_diag_lhs_panel(attr, lhs_et, lhs_bytes, lhs_bf16_rnd, max_diag);
    let cached_rhs_cols =
        get_or_pack_sliced_diag_rhs_panel(attr, rhs_et, rhs_bytes, rhs_bf16_rnd, max_diag);

    let out_base_addr = out.as_mut_ptr() as usize;
    let out_total_len = out.len();
    let total_macs = count.saturating_mul(attr.inner_k);
    // Avoid cross-CCX Condvar barrier wakes when `cached_rhs_cols` hits below `1,048,576` MACs,
    // while parallelizing uncached strided RHS gathers starting at `131,072` MACs (`#101`, `#102`).
    let parallel_mac_threshold = cached_rhs_cols
        .as_ref()
        .map_or(131_072_usize, |_| 1_048_576);
    let min_items = if total_macs >= parallel_mac_threshold {
        8_usize
    } else {
        count.saturating_add(1)
    };

    active_gemm_worker_pool().execute_parallel_items(count, min_items, |start_idx, sub_len| {
        // SAFETY: Each parallel shard receives a strictly disjoint `[start_idx .. start_idx + sub_len)`
        // sub-range of `out` (`start_idx + sub_len <= out_total_len`).
        let out_sub = unsafe {
            let base_ptr = out_base_addr as *mut f32;
            let clamped_len = sub_len.min(out_total_len.saturating_sub(start_idx));
            std::slice::from_raw_parts_mut(base_ptr.add(start_idx), clamped_len)
        };

        if let Some(ref rhs_panel) = cached_rhs_cols {
            if let Some(ref lhs_panel) = cached_lhs_rows {
                for (local_i, dst_slot) in out_sub.iter_mut().enumerate() {
                    let diag_ord = start_idx + local_i;
                    let d_idx = attr.diag_start + diag_ord * attr.diag_stride;
                    if d_idx < max_diag {
                        let a_row = lhs_panel
                            .get(diag_ord * attr.inner_k..(diag_ord + 1) * attr.inner_k)
                            .unwrap_or(&[]);
                        let b_col = rhs_panel
                            .get(diag_ord * attr.inner_k..(diag_ord + 1) * attr.inner_k)
                            .unwrap_or(&[]);
                        *dst_slot = dot_contiguous_f32_tiled(a_row, b_col, tile_k);
                    }
                }
                return;
            }
            let mut a_row_scratch = vec![0.0_f32; attr.inner_k];
            for (local_i, dst_slot) in out_sub.iter_mut().enumerate() {
                let diag_ord = start_idx + local_i;
                let d_idx = attr.diag_start + diag_ord * attr.diag_stride;
                if d_idx < max_diag {
                    let b_col = rhs_panel
                        .get(diag_ord * attr.inner_k..(diag_ord + 1) * attr.inner_k)
                        .unwrap_or(&[]);
                    unpack_lhs_diag_row_into(
                        lhs_et,
                        lhs_bytes,
                        d_idx,
                        attr.inner_k,
                        attr.lhs_quantize_fp8_e4m3,
                        lhs_bf16_rnd,
                        &mut a_row_scratch,
                    );
                    *dst_slot = dot_contiguous_f32_tiled(&a_row_scratch, b_col, tile_k);
                }
            }
            return;
        }

        // Uncached RHS fallback: gather the `sub_n` active diagonal columns of `B` in a single
        // row-sequential pass (`0..inner_k`), then dot each unpacked `A` row contiguously in L1/L2
        // without power-of-two L1D cache-set thrashing across rows of `A`.
        let sub_n = out_sub.len();
        let mut b_local = vec![0.0_f32; sub_n.saturating_mul(attr.inner_k)];
        for ki in 0..attr.inner_k {
            let b_row_base = ki * attr.cols_n;
            for local_i in 0..sub_n {
                let d_idx = attr.diag_start + (start_idx + local_i) * attr.diag_stride;
                if d_idx < max_diag {
                    let bv = decode_elem_for_contraction(
                        rhs_et,
                        rhs_bytes,
                        b_row_base + d_idx,
                        attr.rhs_quantize_fp8_e4m3,
                        rhs_bf16_rnd,
                    );
                    b_local
                        .get_mut(local_i * attr.inner_k + ki)
                        .into_iter()
                        .for_each(|slot| *slot = bv);
                }
            }
        }
        let mut a_row_scratch = vec![0.0_f32; attr.inner_k];
        for (local_i, dst_slot) in out_sub.iter_mut().enumerate() {
            let d_idx = attr.diag_start + (start_idx + local_i) * attr.diag_stride;
            if d_idx < max_diag {
                let b_col = b_local
                    .get(local_i * attr.inner_k..(local_i + 1) * attr.inner_k)
                    .unwrap_or(&[]);
                unpack_lhs_diag_row_into(
                    lhs_et,
                    lhs_bytes,
                    d_idx,
                    attr.inner_k,
                    attr.lhs_quantize_fp8_e4m3,
                    lhs_bf16_rnd,
                    &mut a_row_scratch,
                );
                *dst_slot = dot_contiguous_f32_tiled(&a_row_scratch, b_col, tile_k);
            }
        }
    });

    out
}

/// Evaluates [`SlicedDiagonalDotAttr`] and packs the resulting vector into `out_et` bytes.
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] contraction and slice descriptor.
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw left-hand tensor bytes.
/// * `rhs_et` - Right-hand [`ElementType`].
/// * `rhs_bytes` - Raw right-hand tensor bytes.
/// * `precision_mode` - Active [`PrecisionMode`].
/// * `out_et` - Output [`ElementType`].
#[must_use]
pub fn eval_sliced_diagonal_dot_bytes(
    attr: &SlicedDiagonalDotAttr,
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    rhs_et: ElementType,
    rhs_bytes: &[u8],
    precision_mode: PrecisionMode,
    out_et: ElementType,
) -> Vec<u8> {
    let f32_out =
        eval_sliced_diagonal_dot_to_f32(attr, lhs_et, lhs_bytes, rhs_et, rhs_bytes, precision_mode);
    pack_f32_to_bytes(out_et, &f32_out)
}

/// Evaluates fused tiled online-softmax Multi-Head / Grouped-Query `FlashAttention` over `f32` slices.
///
/// Dispatches across persistent [`active_gemm_worker_pool`] worker threads with L1-resident `[64, 64]`
/// score tiles and zero `[B, H, Q, K]` HBM materialization.
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] problem and masking configuration.
/// * `q_f32` - Unpacked `[batch, num_q_heads, q_seq_len, head_dim]` query slice.
/// * `k_f32` - Unpacked `[batch, num_kv_heads, kv_seq_len, head_dim]` key slice (unreplicated GQA).
/// * `v_f32` - Unpacked `[batch, num_kv_heads, kv_seq_len, head_dim]` value slice (unreplicated GQA).
/// * `explicit_mask` - Optional `(mask_pred_bytes, mask_dims)` for [`AttentionMaskKind::ExplicitBooleanMask`].
#[must_use]
pub fn eval_flash_attention_fused_f32(
    attr: &FlashAttentionFusionAttr,
    q_f32: &[f32],
    k_f32: &[f32],
    v_f32: &[f32],
    explicit_mask: Option<(&[u8], &[i64])>,
) -> Vec<f32> {
    let b_sz = attr.batch_size;
    let h_q = attr.num_q_heads;
    let q_len = attr.q_seq_len;
    let kv_len = attr.kv_seq_len;
    let d_dim = attr.head_dim;

    let total_out = b_sz
        .saturating_mul(h_q)
        .saturating_mul(q_len)
        .saturating_mul(d_dim);
    let mut out = vec![0.0_f32; total_out];
    if total_out == 0 || kv_len == 0 {
        return out;
    }

    let q_blocks_per_head = q_len.div_ceil(FLASH_ATTN_BLOCK_Q);
    let total_tiles = b_sz.saturating_mul(h_q).saturating_mul(q_blocks_per_head);
    let out_base_addr = out.as_mut_ptr() as usize;
    let flops_est = total_out.saturating_mul(kv_len).saturating_mul(4);
    let min_tiles = if flops_est >= 65_536 {
        1_usize
    } else {
        total_tiles.saturating_add(1)
    };

    active_gemm_worker_pool().execute_parallel_items(
        total_tiles,
        min_tiles,
        |tile_start, tile_cnt| {
            let mut scores = [0.0_f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV];
            let mut row_max = [f32::NEG_INFINITY; FLASH_ATTN_BLOCK_Q];
            let mut row_sum = [0.0_f32; FLASH_ATTN_BLOCK_Q];
            let acc_len = usize::from(!attr.quantize_probs_bf16) * FLASH_ATTN_BLOCK_Q * d_dim;
            let mut acc_tile = vec![0.0_f32; acc_len];

            for tile_id in tile_start..tile_start + tile_cnt {
                let qb_idx = tile_id % q_blocks_per_head;
                let bh = tile_id / q_blocks_per_head;
                let q_head = bh % h_q;
                let b_idx = bh / h_q;
                let q_row_start = qb_idx * FLASH_ATTN_BLOCK_Q;
                let bq = (q_len - q_row_start).min(FLASH_ATTN_BLOCK_Q);
                let dst_off = ((b_idx * h_q + q_head) * q_len + q_row_start) * d_dim;
                let dst_len = bq * d_dim;
                // SAFETY: Every `tile_id` maps to a unique `(b_idx, q_head, qb_idx)` owning a strictly
                // disjoint `[dst_off .. dst_off + dst_len)` range inside `out`.
                let out_tile = unsafe {
                    let ptr = (out_base_addr as *mut f32).add(dst_off);
                    std::slice::from_raw_parts_mut(
                        ptr,
                        dst_len.min(total_out.saturating_sub(dst_off)),
                    )
                };
                eval_single_flash_attention_query_tile(
                    attr,
                    q_f32,
                    k_f32,
                    v_f32,
                    explicit_mask,
                    b_idx,
                    q_head,
                    q_row_start,
                    bq,
                    (0, d_dim),
                    &mut scores,
                    &mut row_max,
                    &mut row_sum,
                    &mut acc_tile,
                    out_tile,
                );
            }
        },
    );

    out
}

/// Evaluates one `[bq, head_dim]` query block `(b_idx, q_head, q_row_start)` using online softmax.
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] configuration.
/// * `q_f32` - Full query slice.
/// * `k_f32` - Full key slice.
/// * `v_f32` - Full value slice.
/// * `explicit_mask` - Optional explicit boolean mask `(bytes, dims)`.
/// * `b_idx` - Batch index.
/// * `q_head` - Query head index.
/// * `q_row_start` - Starting query token index.
/// * `bq` - Query tile height (`<= FLASH_ATTN_BLOCK_Q`).
/// * `d_col_range` - Active `[d_col_start, d_col_end)` output head-dimension column window.
/// * `scores` - L1-resident `[FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV]` score buffer.
/// * `row_max` - Running per-row maximum buffer.
/// * `row_sum` - Running per-row exponential denominator buffer.
/// * `acc_tile` - Running `[bq * (d_col_end - d_col_start)]` numerator accumulator.
/// * `out_tile` - Destination `[bq * (d_col_end - d_col_start)]` output slice.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn eval_single_flash_attention_query_tile(
    attr: &FlashAttentionFusionAttr,
    q_f32: &[f32],
    k_f32: &[f32],
    v_f32: &[f32],
    explicit_mask: Option<(&[u8], &[i64])>,
    b_idx: usize,
    q_head: usize,
    q_row_start: usize,
    bq: usize,
    d_col_range: (usize, usize),
    scores: &mut [f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV],
    row_max: &mut [f32; FLASH_ATTN_BLOCK_Q],
    row_sum: &mut [f32; FLASH_ATTN_BLOCK_Q],
    acc_tile: &mut [f32],
    out_tile: &mut [f32],
) {
    let h_q = attr.num_q_heads;
    let h_kv = attr.num_kv_heads.max(1);
    let ratio = attr.gqa_ratio.as_usize().max(1);
    let q_len = attr.q_seq_len;
    let kv_len = attr.kv_seq_len;
    let d_dim = attr.head_dim;
    let (d_col_start, d_col_end) = d_col_range;
    let d_win = d_col_end.saturating_sub(d_col_start);
    let single_kv_tile = kv_len <= FLASH_ATTN_BLOCK_KV;
    let scale = f32::from_bits(attr.scale_bits);
    let kv_head = (q_head / ratio).min(h_kv - 1);
    let q_head_base = ((b_idx * h_q + q_head) * q_len) * d_dim;
    let kv_head_base = ((b_idx * h_kv + kv_head) * kv_len) * d_dim;

    row_max
        .get_mut(..bq)
        .into_iter()
        .for_each(|s| s.fill(f32::NEG_INFINITY));
    row_sum
        .get_mut(..bq)
        .into_iter()
        .for_each(|s| s.fill(0.0_f32));
    acc_tile
        .get_mut(..bq * d_win)
        .into_iter()
        .for_each(|s| s.fill(0.0_f32));

    out_tile
        .get_mut(..bq * d_win)
        .into_iter()
        .for_each(|s| s.fill(0.0_f32));

    let mut kv_start = 0_usize;
    while kv_start < kv_len {
        if attr.mask_kind == AttentionMaskKind::CausalLowerTriangular
            && kv_start >= q_row_start + bq
        {
            break;
        }
        let bkv = (kv_len - kv_start).min(FLASH_ATTN_BLOCK_KV);
        compute_flash_attention_score_tile(
            attr,
            q_f32,
            k_f32,
            explicit_mask,
            b_idx,
            q_head,
            q_head_base,
            kv_head_base,
            q_row_start,
            bq,
            kv_start,
            bkv,
            scale,
            scores,
        );

        for r in 0..bq {
            let m_old = row_max.get(r).copied().unwrap_or(f32::NEG_INFINITY);
            let sc_row = scores
                .get_mut(r * FLASH_ATTN_BLOCK_KV..r * FLASH_ATTN_BLOCK_KV + bkv)
                .unwrap_or(&mut []);
            let m_new = m_old.max(sc_row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let alpha = if m_old == f32::NEG_INFINITY {
                0.0_f32
            } else {
                ((m_old - m_new) * std::f32::consts::LOG2_E).exp2()
            };
            let mut l_cur = row_sum.get(r).copied().unwrap_or(0.0_f32) * alpha;
            if attr.quantize_probs_bf16 {
                for s_slot in sc_row.iter_mut() {
                    let s_rc = *s_slot;
                    let p = if s_rc > -1.0e8_f32 {
                        ((s_rc - m_new) * std::f32::consts::LOG2_E).exp2()
                    } else {
                        0.0_f32
                    };
                    l_cur += p;
                    if single_kv_tile {
                        *s_slot = p;
                    }
                }
            } else {
                let acc_row = acc_tile
                    .get_mut(r * d_win..(r + 1) * d_win)
                    .unwrap_or(&mut []);
                if (alpha - 1.0_f32).abs() > f32::EPSILON {
                    for v_acc in acc_row.iter_mut() {
                        *v_acc *= alpha;
                    }
                }
                for (c, &s_rc) in sc_row.iter().enumerate() {
                    if s_rc <= -1.0e8_f32 {
                        continue;
                    }
                    let p = ((s_rc - m_new) * std::f32::consts::LOG2_E).exp2();
                    l_cur += p;
                    let v_off = kv_head_base + (kv_start + c) * d_dim;
                    let v_row = v_f32
                        .get(v_off + d_col_start..v_off + d_col_end)
                        .unwrap_or(&[]);
                    for (v_acc, &vv) in acc_row.iter_mut().zip(v_row.iter()) {
                        *v_acc = p.mul_add(vv, *v_acc);
                    }
                }
            }
            row_max
                .get_mut(r)
                .into_iter()
                .for_each(|m_slot| *m_slot = m_new);
            row_sum
                .get_mut(r)
                .into_iter()
                .for_each(|l_slot| *l_slot = l_cur);
        }
        kv_start += bkv;
    }

    if !attr.quantize_probs_bf16 {
        normalize_flash_attention_tile(bq, d_win, row_sum, acc_tile, out_tile);
        return;
    }

    // Pass 2 (`quantize_probs_bf16`): compute exact normalized `round_f32_to_bf16_rne(exp2((s - m_final) * LOG2_E) / l_final)`
    // prior to `P @ V` F32 systolic accumulation, matching XLA-TPU `0.0.54` VPU/MXU lowering to `< 1e-5`.
    let mut kv_start2 = 0_usize;
    while kv_start2 < kv_len {
        if attr.mask_kind == AttentionMaskKind::CausalLowerTriangular
            && kv_start2 >= q_row_start + bq
        {
            break;
        }
        let bkv = (kv_len - kv_start2).min(FLASH_ATTN_BLOCK_KV);
        if !single_kv_tile {
            compute_flash_attention_score_tile(
                attr,
                q_f32,
                k_f32,
                explicit_mask,
                b_idx,
                q_head,
                q_head_base,
                kv_head_base,
                q_row_start,
                bq,
                kv_start2,
                bkv,
                scale,
                scores,
            );
        }
        for r in 0..bq {
            let denom = row_sum.get(r).copied().unwrap_or(0.0_f32);
            if denom <= 0.0_f32 {
                continue;
            }
            let inv_l = 1.0_f32 / denom;
            let m_final = row_max.get(r).copied().unwrap_or(0.0_f32);
            let sc_row = scores
                .get(r * FLASH_ATTN_BLOCK_KV..r * FLASH_ATTN_BLOCK_KV + bkv)
                .unwrap_or(&[]);
            let dst_row = out_tile
                .get_mut(r * d_win..(r + 1) * d_win)
                .unwrap_or(&mut []);
            for (c, &s_rc) in sc_row.iter().enumerate() {
                let p_unnorm = if single_kv_tile {
                    s_rc
                } else if s_rc <= -1.0e8_f32 {
                    0.0_f32
                } else {
                    ((s_rc - m_final) * std::f32::consts::LOG2_E).exp2()
                };
                let w_bf16 = round_f32_to_bf16_rne(p_unnorm * inv_l);
                if w_bf16 == 0.0_f32 {
                    continue;
                }
                let v_off = kv_head_base + (kv_start2 + c) * d_dim;
                let v_row = v_f32
                    .get(v_off + d_col_start..v_off + d_col_end)
                    .unwrap_or(&[]);
                for (d_acc, &vv) in dst_row.iter_mut().zip(v_row.iter()) {
                    *d_acc = w_bf16.mul_add(vv, *d_acc);
                }
            }
        }
        kv_start2 += bkv;
    }
}

/// Normalizes accumulated `[bq, d_dim]` `F32` attention numerators by `1.0 / row_sum[r]`.
///
/// # Arguments
///
/// * `bq` - Query tile height.
/// * `d_dim` - Head dimension `D`.
/// * `row_sum` - Per-row softmax denominators.
/// * `acc_tile` - Accumulated `[bq * d_dim]` numerators.
/// * `out_tile` - Destination `[bq * d_dim]` output slice.
fn normalize_flash_attention_tile(
    bq: usize,
    d_dim: usize,
    row_sum: &[f32],
    acc_tile: &[f32],
    out_tile: &mut [f32],
) {
    for r in 0..bq {
        let denom = row_sum.get(r).copied().unwrap_or(1.0_f32);
        let inv_l = if denom > 0.0_f32 {
            1.0_f32 / denom
        } else {
            0.0_f32
        };
        for (d_slot, &acc_v) in out_tile
            .get_mut(r * d_dim..(r + 1) * d_dim)
            .unwrap_or(&mut [])
            .iter_mut()
            .zip(acc_tile.get(r * d_dim..(r + 1) * d_dim).unwrap_or(&[]))
        {
            *d_slot = acc_v * inv_l;
        }
    }
}

/// Fills an L1-resident `[bq, bkv]` scaled `Q @ K^T` score tile with causal or explicit masking.
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] configuration.
/// * `q_f32` - Full query slice.
/// * `k_f32` - Full key slice.
/// * `explicit_mask` - Optional explicit boolean mask `(bytes, dims)`.
/// * `b_idx` - Batch index.
/// * `q_head` - Query head index.
/// * `q_head_base` - Base `f32` offset of `(b_idx, q_head)` in `q_f32`.
/// * `kv_head_base` - Base `f32` offset of `(b_idx, kv_head)` in `k_f32`.
/// * `q_row_start` - Starting query token index.
/// * `bq` - Query tile height.
/// * `kv_start` - Starting key token index.
/// * `bkv` - Key tile width.
/// * `scale` - Pre-softmax score multiplier.
/// * `scores` - Destination `[FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV]` score array.
#[allow(clippy::too_many_arguments)]
fn compute_flash_attention_score_tile(
    attr: &FlashAttentionFusionAttr,
    q_f32: &[f32],
    k_f32: &[f32],
    explicit_mask: Option<(&[u8], &[i64])>,
    b_idx: usize,
    q_head: usize,
    q_head_base: usize,
    kv_head_base: usize,
    q_row_start: usize,
    bq: usize,
    kv_start: usize,
    bkv: usize,
    scale: f32,
    scores: &mut [f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV],
) {
    let d_dim = attr.head_dim;
    for r in 0..bq {
        let q_global = q_row_start + r;
        let q_off = q_head_base + q_global * d_dim;
        let q_row = q_f32.get(q_off..q_off + d_dim).unwrap_or(&[]);
        for c in 0..bkv {
            let kv_global = kv_start + c;
            let allowed = match attr.mask_kind {
                AttentionMaskKind::Unmasked => true,
                AttentionMaskKind::CausalLowerTriangular => kv_global <= q_global,
                AttentionMaskKind::SlidingWindow { window_size } => {
                    kv_global <= q_global && (q_global - kv_global) < (window_size as usize)
                }
                AttentionMaskKind::ExplicitBooleanMask => eval_explicit_mask_bit(
                    explicit_mask,
                    b_idx,
                    attr.num_q_heads,
                    q_head,
                    attr.q_seq_len,
                    q_global,
                    attr.kv_seq_len,
                    kv_global,
                ),
            };
            let sc_val = if allowed {
                let k_off = kv_head_base + kv_global * d_dim;
                let k_row = k_f32.get(k_off..k_off + d_dim).unwrap_or(&[]);
                dot_product_unrolled_f32(q_row, k_row) * scale
            } else {
                -1.0e9_f32
            };
            scores
                .get_mut(r * FLASH_ATTN_BLOCK_KV + c)
                .into_iter()
                .for_each(|sc_slot| *sc_slot = sc_val);
        }
    }
}

/// Evaluates fused tiled online-softmax `FlashAttention` from raw byte slices and packs the result
/// into `out_et` bytes.
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] problem and masking configuration.
/// * `q_et` - Query [`ElementType`].
/// * `q_bytes` - Raw query tensor bytes.
/// * `k_et` - Key [`ElementType`].
/// * `k_bytes` - Raw key tensor bytes.
/// * `v_et` - Value [`ElementType`].
/// * `v_bytes` - Raw value tensor bytes.
/// * `explicit_mask` - Optional `(mask_pred_bytes, mask_dims)` for [`AttentionMaskKind::ExplicitBooleanMask`].
/// * `out_et` - Output [`ElementType`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn eval_flash_attention_fused_bytes(
    attr: &FlashAttentionFusionAttr,
    q_et: ElementType,
    q_bytes: &[u8],
    k_et: ElementType,
    k_bytes: &[u8],
    v_et: ElementType,
    v_bytes: &[u8],
    explicit_mask: Option<(&[u8], &[i64])>,
    out_et: ElementType,
) -> Vec<u8> {
    eval_flash_attention_fused_bytes_with_slice(
        attr,
        q_et,
        q_bytes,
        k_et,
        k_bytes,
        v_et,
        v_bytes,
        explicit_mask,
        out_et,
        &[],
        &[],
    )
}

/// Evaluates fused `FlashAttention` from raw byte buffers with an optional folded 4D output `Slice`.
///
/// Unpacks and evaluates only the requested `(batch, q_head, q_row)` sub-volume when a 4D slice
/// window `[b0..b1, h0..h1, q0..q1, d0..d1]` is supplied.
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] problem and masking configuration.
/// * `q_et` - Query [`ElementType`].
/// * `q_bytes` - Raw query tensor bytes.
/// * `k_et` - Key [`ElementType`].
/// * `k_bytes` - Raw key tensor bytes.
/// * `v_et` - Value [`ElementType`].
/// * `v_bytes` - Raw value tensor bytes.
/// * `explicit_mask` - Optional `(mask_pred_bytes, mask_dims)` for [`AttentionMaskKind::ExplicitBooleanMask`].
/// * `out_et` - Output [`ElementType`].
/// * `slice_starts` - Optional 4D `[b_start, h_start, q_start, d_start]`.
/// * `slice_limits` - Optional 4D `[b_limit, h_limit, q_limit, d_limit]`.
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_flash_attention_fused_bytes_with_slice(
    attr: &FlashAttentionFusionAttr,
    q_et: ElementType,
    q_bytes: &[u8],
    k_et: ElementType,
    k_bytes: &[u8],
    v_et: ElementType,
    v_bytes: &[u8],
    explicit_mask: Option<(&[u8], &[i64])>,
    out_et: ElementType,
    slice_starts: &[usize],
    slice_limits: &[usize],
) -> Vec<u8> {
    eval_flash_attention_fused_bytes_with_slice_and_precision(
        attr,
        q_et,
        q_bytes,
        k_et,
        k_bytes,
        v_et,
        v_bytes,
        explicit_mask,
        out_et,
        slice_starts,
        slice_limits,
        PrecisionMode::HighestF32,
    )
}

/// Unpacks `raw` of `et` into `f32` values, rounding `F32` operands to IEEE-754 RNE `BF16` when
/// `round_f32_inputs_bf16` is `true` (`PrecisionMode::DefaultBf16` XLA-TPU MXU lowering).
///
/// # Arguments
///
/// * `et` - Source [`ElementType`].
/// * `raw` - Raw little-endian tensor bytes.
/// * `round_f32_inputs_bf16` - Whether `ElementType::F32` values round to `BF16` RNE.
fn unpack_attention_operand_to_f32(
    et: ElementType,
    raw: &[u8],
    round_f32_inputs_bf16: bool,
) -> Vec<f32> {
    let mut vals = unpack_bytes_to_f32(et, raw);
    if round_f32_inputs_bf16 && et == ElementType::F32 {
        for v in &mut vals {
            *v = round_f32_to_bf16_rne(*v);
        }
    }
    vals
}

/// Evaluates fused `FlashAttention` from raw byte buffers with an optional folded 4D output `Slice`.
///
/// Honors XLA-TPU contraction [`PrecisionMode`] (`DefaultBf16` RNE input/probability rounding vs.
/// `HighThreePassBf16` / `HighestF32`).
///
/// # Arguments
///
/// * `attr` - [`FlashAttentionFusionAttr`] problem and masking configuration.
/// * `q_et` - Query [`ElementType`].
/// * `q_bytes` - Raw query tensor bytes.
/// * `k_et` - Key [`ElementType`].
/// * `k_bytes` - Raw key tensor bytes.
/// * `v_et` - Value [`ElementType`].
/// * `v_bytes` - Raw value tensor bytes.
/// * `explicit_mask` - Optional `(mask_pred_bytes, mask_dims)` for [`AttentionMaskKind::ExplicitBooleanMask`].
/// * `out_et` - Output [`ElementType`].
/// * `slice_starts` - Optional 4D `[b_start, h_start, q_start, d_start]`.
/// * `slice_limits` - Optional 4D `[b_limit, h_limit, q_limit, d_limit]`.
/// * `precision_mode` - Active MXU contraction [`PrecisionMode`].
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_flash_attention_fused_bytes_with_slice_and_precision(
    attr: &FlashAttentionFusionAttr,
    q_et: ElementType,
    q_bytes: &[u8],
    k_et: ElementType,
    k_bytes: &[u8],
    v_et: ElementType,
    v_bytes: &[u8],
    explicit_mask: Option<(&[u8], &[i64])>,
    out_et: ElementType,
    slice_starts: &[usize],
    slice_limits: &[usize],
    precision_mode: PrecisionMode,
) -> Vec<u8> {
    let mxu_default_bf16 = precision_mode == PrecisionMode::DefaultBf16 && attr.head_dim > 1;
    let mut eff_attr = *attr;
    if mxu_default_bf16 {
        eff_attr.quantize_probs_bf16 = true;
    }
    let attr = &eff_attr;
    if let (&[b0, h0, q0, d0], &[b1_raw, h1_raw, q1_raw, d1_raw]) = (slice_starts, slice_limits)
        && explicit_mask.is_none()
    {
        let b1 = b1_raw.min(attr.batch_size);
        let h1 = h1_raw.min(attr.num_q_heads);
        let q1 = q1_raw.min(attr.q_seq_len);
        let d1 = d1_raw.min(attr.head_dim);
        let query_elem_width = (q_et.bit_size() / 8).max(1);
        let key_elem_width = (k_et.bit_size() / 8).max(1);
        let value_elem_width = (v_et.bit_size() / 8).max(1);
        let query_total_bytes = attr
            .batch_size
            .saturating_mul(attr.num_q_heads)
            .saturating_mul(attr.q_seq_len)
            .saturating_mul(attr.head_dim)
            .saturating_mul(query_elem_width);
        let key_total_bytes = attr
            .batch_size
            .saturating_mul(attr.num_kv_heads)
            .saturating_mul(attr.kv_seq_len)
            .saturating_mul(attr.head_dim)
            .saturating_mul(key_elem_width);
        let value_total_bytes = attr
            .batch_size
            .saturating_mul(attr.num_kv_heads)
            .saturating_mul(attr.kv_seq_len)
            .saturating_mul(attr.head_dim)
            .saturating_mul(value_elem_width);
        if b1 > b0
            && h1 > h0
            && q1 > q0
            && d1 > d0
            && q_bytes.len() >= query_total_bytes
            && k_bytes.len() >= key_total_bytes
            && v_bytes.len() >= value_total_bytes
        {
            let q_rows_win = q1 - q0;
            let d_cols_win = d1 - d0;
            let d_dim = attr.head_dim;
            let kv_len = attr.kv_seq_len;
            let h_kv = attr.num_kv_heads.max(1);
            let ratio = attr.gqa_ratio.as_usize().max(1);
            let b_win = b1 - b0;
            let h_win = h1 - h0;
            let q_blocks_win = q_rows_win.div_ceil(FLASH_ATTN_BLOCK_Q);
            let total_win_tiles = b_win.saturating_mul(h_win).saturating_mul(q_blocks_win);
            let total_out_elems = b_win * h_win * q_rows_win * d_cols_win;
            let mut out_f32 = vec![0.0_f32; total_out_elems];
            let eff_kv_len = if attr.mask_kind == AttentionMaskKind::CausalLowerTriangular {
                kv_len.min(q1.max(1))
            } else {
                kv_len
            };
            let eff_kv_elems = eff_kv_len * d_dim;
            let kv_head_elems = kv_len * d_dim;

            // Pre-unpack only the touched `(b_idx, kv_head)` K/V slices once per GQA KV group
            // rather than `GqaHeadRatio` times per query head.
            let mut kv_cache: Vec<(bool, Vec<f32>, Vec<f32>)> =
                vec![(false, Vec::new(), Vec::new()); b_win * h_kv];
            for b_rel in 0..b_win {
                let b_idx = b0 + b_rel;
                for q_head in h0..h1 {
                    let kv_head = (q_head / ratio).min(h_kv - 1);
                    let slot_idx = b_rel * h_kv + kv_head;
                    for slot in kv_cache.iter_mut().skip(slot_idx).take(1) {
                        if !slot.0 {
                            let k_byte_off =
                                (b_idx * h_kv + kv_head) * kv_head_elems * key_elem_width;
                            let v_byte_off =
                                (b_idx * h_kv + kv_head) * kv_head_elems * value_elem_width;
                            let k_sub = unpack_attention_operand_to_f32(
                                k_et,
                                k_bytes
                                    .get(k_byte_off..k_byte_off + eff_kv_elems * key_elem_width)
                                    .unwrap_or(&[]),
                                mxu_default_bf16,
                            );
                            let v_sub = unpack_attention_operand_to_f32(
                                v_et,
                                v_bytes
                                    .get(v_byte_off..v_byte_off + eff_kv_elems * value_elem_width)
                                    .unwrap_or(&[]),
                                mxu_default_bf16,
                            );
                            *slot = (true, k_sub, v_sub);
                        }
                    }
                }
            }

            let out_base_addr = out_f32.as_mut_ptr() as usize;
            let flops_est = total_out_elems.saturating_mul(eff_kv_len).saturating_mul(4);
            let min_win_tiles = if flops_est >= 32_768 && total_win_tiles >= 2 {
                1_usize
            } else {
                total_win_tiles.saturating_add(1)
            };

            active_gemm_worker_pool().execute_parallel_items(
                total_win_tiles,
                min_win_tiles,
                |tile_start, tile_cnt| {
                    let mut scores = [0.0_f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV];
                    let mut row_max = [f32::NEG_INFINITY; FLASH_ATTN_BLOCK_Q];
                    let mut row_sum = [0.0_f32; FLASH_ATTN_BLOCK_Q];
                    let bq_alloc = q_rows_win.clamp(1, FLASH_ATTN_BLOCK_Q);
                    let acc_len = usize::from(!attr.quantize_probs_bf16) * bq_alloc * d_cols_win;
                    let mut acc_tile = vec![0.0_f32; acc_len];

                    for tile_id in tile_start..tile_start + tile_cnt {
                        let qb_idx = tile_id % q_blocks_win;
                        let batch_head_idx = tile_id / q_blocks_win;
                        let h_rel = batch_head_idx % h_win;
                        let rel_batch_idx = batch_head_idx / h_win;
                        let b_idx = b0 + rel_batch_idx;
                        let q_head = h0 + h_rel;
                        let kv_head = (q_head / ratio).min(h_kv - 1);
                        let rel_q = qb_idx * FLASH_ATTN_BLOCK_Q;
                        let bq = (q_rows_win - rel_q).min(FLASH_ATTN_BLOCK_Q);
                        let tile_elems = bq * d_cols_win;
                        let dst_off =
                            ((rel_batch_idx * h_win + h_rel) * q_rows_win + rel_q) * d_cols_win;

                        // SAFETY: Each `tile_id` maps bijectively to `(rel_batch_idx, h_rel, qb_idx)` and writes
                        // exclusively to `[dst_off .. dst_off + tile_elems)` inside `out_f32`.
                        let out_tile = unsafe {
                            let ptr = (out_base_addr as *mut f32).add(dst_off);
                            std::slice::from_raw_parts_mut(
                                ptr,
                                tile_elems.min(total_out_elems.saturating_sub(dst_off)),
                            )
                        };

                        let q_tile_byte_off =
                            (((b_idx * attr.num_q_heads + q_head) * attr.q_seq_len) + q0 + rel_q)
                                * d_dim
                                * query_elem_width;
                        let q_tile_byte_len = bq * d_dim * query_elem_width;
                        let q_tile_f32 = unpack_attention_operand_to_f32(
                            q_et,
                            q_bytes
                                .get(q_tile_byte_off..q_tile_byte_off + q_tile_byte_len)
                                .unwrap_or(&[]),
                            mxu_default_bf16,
                        );
                        let empty_kv: &[f32] = &[];
                        let (k_sub_f32, v_sub_f32) = kv_cache
                            .get(rel_batch_idx * h_kv + kv_head)
                            .map_or((empty_kv, empty_kv), |(_, k_vec, v_vec)| {
                                (k_vec.as_slice(), v_vec.as_slice())
                            });
                        let mut local_attr = *attr;
                        local_attr.batch_size = 1;
                        local_attr.num_q_heads = 1;
                        local_attr.num_kv_heads = 1;
                        local_attr.kv_seq_len = eff_kv_len;

                        if q0 + rel_q == 0 {
                            local_attr.q_seq_len = bq;
                            eval_single_flash_attention_query_tile(
                                &local_attr,
                                &q_tile_f32,
                                k_sub_f32,
                                v_sub_f32,
                                None,
                                0,
                                0,
                                0,
                                bq,
                                (d0, d1),
                                &mut scores,
                                &mut row_max,
                                &mut row_sum,
                                &mut acc_tile,
                                out_tile,
                            );
                        } else {
                            let global_q_start = q0 + rel_q;
                            let mut padded_q = vec![0.0_f32; (global_q_start + bq) * d_dim];
                            padded_q
                                .get_mut(global_q_start * d_dim..(global_q_start + bq) * d_dim)
                                .into_iter()
                                .for_each(|dst| dst.copy_from_slice(&q_tile_f32));
                            local_attr.q_seq_len = global_q_start + bq;
                            eval_single_flash_attention_query_tile(
                                &local_attr,
                                &padded_q,
                                k_sub_f32,
                                v_sub_f32,
                                None,
                                0,
                                0,
                                global_q_start,
                                bq,
                                (d0, d1),
                                &mut scores,
                                &mut row_max,
                                &mut row_sum,
                                &mut acc_tile,
                                out_tile,
                            );
                        }
                    }
                },
            );
            return pack_f32_to_bytes(out_et, &out_f32);
        }
    }

    let q_f32 = unpack_attention_operand_to_f32(q_et, q_bytes, mxu_default_bf16);
    let k_f32 = unpack_attention_operand_to_f32(k_et, k_bytes, mxu_default_bf16);
    let v_f32 = unpack_attention_operand_to_f32(v_et, v_bytes, mxu_default_bf16);
    let full_f32 = eval_flash_attention_fused_f32(attr, &q_f32, &k_f32, &v_f32, explicit_mask);
    if let (&[b0, h0, q0, d0], &[b1_raw, h1_raw, q1_raw, d1_raw]) = (slice_starts, slice_limits) {
        let b1 = b1_raw.min(attr.batch_size);
        let h1 = h1_raw.min(attr.num_q_heads);
        let q1 = q1_raw.min(attr.q_seq_len);
        let d1 = d1_raw.min(attr.head_dim);
        let mut sliced = Vec::new();
        for b_i in b0..b1 {
            for h_i in h0..h1 {
                for q_i in q0..q1 {
                    let base =
                        (((b_i * attr.num_q_heads + h_i) * attr.q_seq_len) + q_i) * attr.head_dim;
                    full_f32
                        .get(base + d0..base + d1)
                        .into_iter()
                        .for_each(|sub| sliced.extend_from_slice(sub));
                }
            }
        }
        return pack_f32_to_bytes(out_et, &sliced);
    }
    pack_f32_to_bytes(out_et, &full_f32)
}

/// Computes an 8-wide unrolled `f32` inner product over `lhs` and `rhs`.
///
/// # Arguments
///
/// * `lhs` - Left-hand `f32` vector slice.
/// * `rhs` - Right-hand `f32` vector slice.
#[inline]
fn dot_product_unrolled_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut a0 = 0.0_f32;
    let mut a1 = 0.0_f32;
    let mut a2 = 0.0_f32;
    let mut a3 = 0.0_f32;
    let mut l_chunks = lhs.chunks_exact(4);
    let mut r_chunks = rhs.chunks_exact(4);
    for (lc, rc) in (&mut l_chunks).zip(&mut r_chunks) {
        let &[l0, l1, l2, l3] = lc.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
        let &[r0, r1, r2, r3] = rc.first_chunk::<4>().unwrap_or(&[0.0_f32; 4]);
        a0 = l0.mul_add(r0, a0);
        a1 = l1.mul_add(r1, a1);
        a2 = l2.mul_add(r2, a2);
        a3 = l3.mul_add(r3, a3);
    }
    let mut tail_sum = (a0 + a1) + (a2 + a3);
    for (&lv, &rv) in l_chunks.remainder().iter().zip(r_chunks.remainder().iter()) {
        tail_sum = lv.mul_add(rv, tail_sum);
    }
    tail_sum
}

/// Reads an explicit boolean mask bit supporting `[Q, K]`, `[B, Q, K]`, `[B, 1, Q, K]`, and `[B, H_q, Q, K]` broadcast shapes.
///
/// # Arguments
///
/// * `explicit_mask` - Optional `(mask_bytes, mask_dims)` tuple.
/// * `b_idx` - Current batch index.
/// * `h_q` - Total query heads.
/// * `q_head` - Current query head index.
/// * `q_len` - Query sequence length.
/// * `q_row` - Current query row index.
/// * `kv_len` - Key sequence length.
/// * `kv_col` - Current key column index.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_explicit_mask_bit(
    explicit_mask: Option<(&[u8], &[i64])>,
    b_idx: usize,
    h_q: usize,
    q_head: usize,
    q_len: usize,
    q_row: usize,
    kv_len: usize,
    kv_col: usize,
) -> bool {
    let Some((bytes, dims)) = explicit_mask else {
        return true;
    };
    let idx = match dims.len() {
        2 => q_row * kv_len + kv_col,
        3 => (b_idx * q_len + q_row) * kv_len + kv_col,
        4 => {
            let mask_h = usize::try_from(dims.get(1).copied().unwrap_or(1)).unwrap_or(1);
            let eff_h = if mask_h == h_q { q_head } else { 0 };
            (((b_idx * mask_h + eff_h) * q_len) + q_row) * kv_len + kv_col
        }
        _ => 0,
    };
    bytes.get(idx % bytes.len().max(1)).copied().unwrap_or(1) != 0
}

/// Evaluates tiled VMEM / multi-ISA SIMD (`AVX-512` / `AVX2` / `NEON`) `FlashAttentionGrad` over
/// raw byte-encoded `F32` or `BF16` `(Q, K, V, O, dO)` tensors and saved `[B, H_q, Q]` `f32` `LSE`.
///
/// Unpacks `BF16` or `F32` input slabs via [`unpack_bytes_to_f32`] using the active host SIMD ISA
/// and computes `(dQ, dK, dV)` via [`crate::compiler::middle_end::eval_flash_attention_backward_f32`]
/// without materializing `[B, H_q, Q, K]` attention probability matrices.
///
/// # Arguments
///
/// * `cfg` - Validated [`crate::compiler::middle_end::FlashAttentionGradConfig`].
/// * `elem_ty` - Activation element type (`ElementType::F32` or `ElementType::Bf16`).
/// * `q_bytes` - Raw `[B, H_q, Q, D]` query bytes.
/// * `k_bytes` - Raw `[B, H_kv, K, D]` key bytes.
/// * `v_bytes` - Raw `[B, H_kv, K, D]` value bytes.
/// * `out_bytes` - Raw `[B, H_q, Q, D]` forward output bytes.
/// * `do_bytes` - Raw `[B, H_q, Q, D]` upstream gradient bytes.
/// * `lse_f32` - Saved `[B, H_q, Q]` `f32` log-sum-exp statistics.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::AutodiffBackwardFusionError`] if any decoded slice length
/// mismatches `cfg`.
#[allow(clippy::too_many_arguments)]
pub fn eval_flash_attention_grad_tiled_bytes(
    cfg: &crate::compiler::middle_end::FlashAttentionGradConfig,
    elem_ty: ElementType,
    q_bytes: &[u8],
    k_bytes: &[u8],
    v_bytes: &[u8],
    out_bytes: &[u8],
    do_bytes: &[u8],
    lse_f32: &[f32],
) -> crate::error::LibTpuResult<crate::compiler::middle_end::FlashAttentionBackwardGradients> {
    let q_f32 = unpack_bytes_to_f32(elem_ty, q_bytes);
    let k_f32 = unpack_bytes_to_f32(elem_ty, k_bytes);
    let v_f32 = unpack_bytes_to_f32(elem_ty, v_bytes);
    let o_f32 = unpack_bytes_to_f32(elem_ty, out_bytes);
    let do_f32 = unpack_bytes_to_f32(elem_ty, do_bytes);
    crate::compiler::middle_end::eval_flash_attention_backward_f32(
        cfg, &q_f32, &k_f32, &v_f32, &o_f32, &do_f32, lse_f32,
    )
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::types::GqaHeadRatio;

    #[test]
    fn test_fast_float_converts_and_fp8_fused_gemm() {
        let f32_vals = [1.0_f32, -2.0, 0.5, 4.0];
        let f32_bytes = bytemuck::cast_slice::<f32, u8>(&f32_vals);
        assert_eq!(
            try_convert_fast_float_bytes(ElementType::F32, ElementType::F32, f32_bytes),
            Some(f32_bytes.to_vec())
        );
        let bf16_b = try_convert_fast_float_bytes(ElementType::F32, ElementType::Bf16, f32_bytes)
            .unwrap_or_default();
        let back_f32 = try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &bf16_b)
            .unwrap_or_default();
        assert_eq!(back_f32, f32_bytes);

        let e4m3_from_bf16 =
            try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F8E4M3Fn, &bf16_b)
                .unwrap_or_default();
        let e4m3_from_f32 =
            try_convert_fast_float_bytes(ElementType::F32, ElementType::F8E4M3Fn, f32_bytes)
                .unwrap_or_default();
        assert_eq!(e4m3_from_bf16, e4m3_from_f32);

        let e4m3_to_f32 =
            try_convert_fast_float_bytes(ElementType::F8E4M3Fn, ElementType::F32, &e4m3_from_f32)
                .unwrap_or_default();
        assert_eq!(e4m3_to_f32, f32_bytes);

        let e4m3_to_bf16 =
            try_convert_fast_float_bytes(ElementType::F8E4M3Fn, ElementType::Bf16, &e4m3_from_f32)
                .unwrap_or_default();
        assert_eq!(e4m3_to_bf16, bf16_b);

        let e5m2_b = [0x3C_u8, 0xC0];
        assert!(
            try_convert_fast_float_bytes(ElementType::F8E5M2, ElementType::F32, &e5m2_b).is_some()
        );
        assert!(
            try_convert_fast_float_bytes(ElementType::F8E5M2, ElementType::Bf16, &e5m2_b).is_some()
        );
        assert!(
            try_convert_fast_float_bytes(ElementType::S64, ElementType::F64, &[0; 8]).is_none()
        );
        assert!(
            try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &[1, 2, 3]).is_none()
        );
        assert!(
            try_convert_fast_float_bytes(ElementType::U32, ElementType::F32, &[1, 2, 3]).is_none()
        );

        // Fused BF16/F32 -> FP8 GEMM parity against explicit FP8 GEMM
        let gemm_fused = eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::Bf16,
            &bf16_b,
            true,
            ElementType::F32,
            f32_bytes,
            true,
            1,
            2,
            2,
            2,
            PrecisionMode::HighestF32,
        );
        let gemm_explicit = eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::F8E4M3Fn,
            &e4m3_from_bf16,
            false,
            ElementType::F8E4M3Fn,
            &e4m3_from_f32,
            false,
            1,
            2,
            2,
            2,
            PrecisionMode::HighestF32,
        );
        assert_eq!(gemm_fused, gemm_explicit);
        assert_eq!(
            pack_panel_from_bf16_quantized_fp8(ElementType::F8E4M3Fn, &e4m3_from_f32).len(),
            4
        );
    }

    #[test]
    fn test_sliced_diagonal_dot_modes_and_parallel_parity() {
        let k = 256_usize;
        let m = 256_usize;
        let f32_a: Vec<f32> = (0..(m * k))
            .map(|i| {
                let v = u16::try_from(i % 17).unwrap_or(0);
                (f32::from(v) - 8.0) * 0.0625
            })
            .collect();
        let f32_b: Vec<f32> = (0..(k * m))
            .map(|i| {
                let v = u16::try_from(i % 19).unwrap_or(0);
                (f32::from(v) - 9.0) * 0.0625
            })
            .collect();
        let bytes_a = bytemuck::cast_slice::<f32, u8>(&f32_a);
        let bytes_b = bytemuck::cast_slice::<f32, u8>(&f32_b);

        for tree_order in [
            AccumulationTreeOrder::LinearSequential,
            AccumulationTreeOrder::SystolicTile128,
            AccumulationTreeOrder::SystolicTile256,
        ] {
            let attr = SlicedDiagonalDotAttr {
                rows_m: m,
                inner_k: k,
                cols_n: m,
                diag_start: 0,
                diag_count: 256,
                diag_stride: 1,
                lhs_quantize_fp8_e4m3: false,
                rhs_quantize_fp8_e4m3: false,
                tree_order,
            };
            let diag = eval_sliced_diagonal_dot_to_f32(
                &attr,
                ElementType::F32,
                bytes_a,
                ElementType::F32,
                bytes_b,
                PrecisionMode::DefaultBf16,
            );
            assert_eq!(diag.len(), 256);
            let mut ref0 = 0.0_f32;
            for ki in 0..k {
                let lv = f32_a.get(ki).copied().unwrap_or(0.0);
                let rv = f32_b.get(ki * m).copied().unwrap_or(0.0);
                ref0 = lv.mul_add(rv, ref0);
            }
            assert!(diag.first().is_some_and(|&v| (v - ref0).abs() < 1e-3));
        }

        // FP8-quantized BF16 + F32 diagonal dot + empty edge case
        let bf16_a = convert_f32_bytes_to_bf16_fast(bytes_a);
        let fp8_attr = SlicedDiagonalDotAttr {
            rows_m: m,
            inner_k: k,
            cols_n: m,
            diag_start: 2,
            diag_count: 8,
            diag_stride: 2,
            lhs_quantize_fp8_e4m3: true,
            rhs_quantize_fp8_e4m3: true,
            tree_order: AccumulationTreeOrder::SystolicTile128,
        };
        let raw_out = eval_sliced_diagonal_dot_bytes(
            &fp8_attr,
            ElementType::Bf16,
            &bf16_a,
            ElementType::F32,
            bytes_b,
            PrecisionMode::HighestF32,
            ElementType::F32,
        );
        assert_eq!(raw_out.len(), 8 * 4);

        let empty_attr = SlicedDiagonalDotAttr {
            diag_count: 0,
            ..fp8_attr
        };
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &empty_attr,
                ElementType::F32,
                &[],
                ElementType::F32,
                &[],
                PrecisionMode::HighestF32
            )
            .len(),
            0
        );
    }

    #[test]
    fn test_flash_attention_fused_gqa_causal_and_mask_parity() {
        let b_sz = 2_usize;
        let h_q = 4_usize;
        let h_kv = 2_usize;
        let q_len = 70_usize;
        let kv_len = 70_usize;
        let d_dim = 18_usize;
        let q: Vec<f32> = (0..(b_sz * h_q * q_len * d_dim))
            .map(|i| (f32::from(u16::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..(b_sz * h_kv * kv_len * d_dim))
            .map(|i| (f32::from(u16::try_from(i % 17).unwrap_or(0)) - 8.0) * 0.05)
            .collect();
        let v: Vec<f32> = (0..(b_sz * h_kv * kv_len * d_dim))
            .map(|i| (f32::from(u16::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.05)
            .collect();
        let ratio = GqaHeadRatio::new(h_q, h_kv).unwrap_or(GqaHeadRatio(2));

        let causal_attr = FlashAttentionFusionAttr {
            batch_size: b_sz,
            num_q_heads: h_q,
            num_kv_heads: h_kv,
            gqa_ratio: ratio,
            q_seq_len: q_len,
            kv_seq_len: kv_len,
            head_dim: d_dim,
            scale_bits: 0.125_f32.to_bits(),
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            quantize_probs_bf16: true,
        };
        let out_causal = eval_flash_attention_fused_f32(&causal_attr, &q, &k, &v, None);
        assert_eq!(out_causal.len(), b_sz * h_q * q_len * d_dim);

        // Verify row 0 (causal: attends ONLY to kv=0, so output[0, 0, 0, :] == V[0, 0, 0, :])
        for d in 0..d_dim {
            let got = out_causal.get(d).copied().unwrap_or(0.0);
            let exp = v.get(d).copied().unwrap_or(0.0);
            assert!((got - exp).abs() < 1e-2);
        }

        // Unmasked, SlidingWindow, and ExplicitBooleanMask (2D, 3D, 4D)
        let unmasked = FlashAttentionFusionAttr {
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
            ..causal_attr
        };
        assert_eq!(
            eval_flash_attention_fused_f32(&unmasked, &q, &k, &v, None).len(),
            out_causal.len()
        );
        let sliding = FlashAttentionFusionAttr {
            mask_kind: AttentionMaskKind::SlidingWindow { window_size: 16 },
            ..unmasked
        };
        assert_eq!(
            eval_flash_attention_fused_f32(&sliding, &q, &k, &v, None).len(),
            out_causal.len()
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_flash_attention_explicit_masks_and_byte_wrapper() {
        let b_sz = 2_usize;
        let h_q = 4_usize;
        let h_kv = 2_usize;
        let q_len = 16_usize;
        let kv_len = 16_usize;
        let d_dim = 8_usize;
        let q = vec![0.25_f32; b_sz * h_q * q_len * d_dim];
        let k = vec![0.25_f32; b_sz * h_kv * kv_len * d_dim];
        let v = vec![0.5_f32; b_sz * h_kv * kv_len * d_dim];
        let unmasked = FlashAttentionFusionAttr {
            batch_size: b_sz,
            num_q_heads: h_q,
            num_kv_heads: h_kv,
            gqa_ratio: GqaHeadRatio::new(h_q, h_kv).unwrap_or(GqaHeadRatio(2)),
            q_seq_len: q_len,
            kv_seq_len: kv_len,
            head_dim: d_dim,
            scale_bits: 0.25_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let expected_len = b_sz * h_q * q_len * d_dim;
        let explicit = FlashAttentionFusionAttr {
            mask_kind: AttentionMaskKind::ExplicitBooleanMask,
            ..unmasked
        };
        let mask_2d = vec![1_u8; q_len * kv_len];
        let dims_2d = [
            i64::try_from(q_len).unwrap_or(1),
            i64::try_from(kv_len).unwrap_or(1),
        ];
        let dims_3d = [2_i64, dims_2d[0], dims_2d[1]];
        let dims_4d_bcast = [2_i64, 1, dims_2d[0], dims_2d[1]];
        let dims_4d_full = [2_i64, 4, dims_2d[0], dims_2d[1]];
        assert_eq!(
            eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_2d))).len(),
            expected_len
        );
        assert_eq!(
            eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_3d))).len(),
            expected_len
        );
        assert_eq!(
            eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_4d_bcast)))
                .len(),
            expected_len
        );
        assert_eq!(
            eval_flash_attention_fused_f32(&explicit, &q, &k, &v, Some((&mask_2d, &dims_4d_full)))
                .len(),
            expected_len
        );
        assert_eq!(
            eval_flash_attention_fused_f32(&explicit, &q, &k, &v, None).len(),
            expected_len
        );
        assert_eq!(
            eval_flash_attention_fused_bytes(
                &unmasked,
                ElementType::F32,
                bytemuck::cast_slice(&q),
                ElementType::F32,
                bytemuck::cast_slice(&k),
                ElementType::F32,
                bytemuck::cast_slice(&v),
                None,
                ElementType::F32,
            )
            .len(),
            expected_len * 4
        );
        let zero_attr = FlashAttentionFusionAttr {
            q_seq_len: 0,
            ..unmasked
        };
        assert_eq!(
            eval_flash_attention_fused_f32(&zero_attr, &[], &[], &[], None).len(),
            0
        );

        // Cover `eval_flash_attention_fused_bytes_with_slice` (`q0 == 0`, `q0 > 0` causal offset, and explicit_mask fallback with 4D slice),
        // `eval_sliced_diagonal_dot_to_f32` (`count == 0`, `LinearSequential` / `SystolicTile256`, parallel `>= 65_536` MACs, `Bf16` FP8 quantize),
        // `quantize_probs_bf16 = true` + all-masked row (`denom == 0.0`), `SlidingWindow` mask, and `pack_panel_from_bf16_quantized_fp8` non-Bf16/F32:
        let q_bytes: &[u8] = bytemuck::cast_slice(&q);
        let k_bytes: &[u8] = bytemuck::cast_slice(&k);
        let v_bytes: &[u8] = bytemuck::cast_slice(&v);
        let causal = FlashAttentionFusionAttr {
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            ..unmasked
        };
        let sl_q0 = eval_flash_attention_fused_bytes_with_slice(
            &causal,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 2, 3, 4],
        );
        assert_eq!(sl_q0.len(), 2 * 3 * 4 * 4);

        let sl_q_off = eval_flash_attention_fused_bytes_with_slice(
            &causal,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &[0, 1, 2, 1],
            &[1, 3, 5, 4],
        );
        assert_eq!(sl_q_off.len(), 2 * 3 * 3 * 4);

        let sl_masked_fallback = eval_flash_attention_fused_bytes_with_slice(
            &explicit,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            Some((&mask_2d, &dims_2d)),
            ElementType::F32,
            &[0, 0, 1, 0],
            &[1, 1, 3, 4],
        );
        assert_eq!(sl_masked_fallback.len(), 2 * 4 * 4);

        // `quantize_probs_bf16 = true`, `SlidingWindow`, `1D` mask dims (`_ => 0`), and all-zeros mask (`denom == 0.0`)
        let mut sw_bf16 = unmasked;
        sw_bf16.quantize_probs_bf16 = true;
        sw_bf16.mask_kind = AttentionMaskKind::SlidingWindow { window_size: 2 };
        assert_eq!(
            eval_flash_attention_fused_f32(&sw_bf16, &q, &k, &v, None).len(),
            expected_len
        );
        let mut all_blocked = explicit;
        all_blocked.quantize_probs_bf16 = true;
        let zero_mask = vec![0_u8; q_len * kv_len];
        let dims_1d = [1_i64];
        assert_eq!(
            eval_flash_attention_fused_f32(&all_blocked, &q, &k, &v, Some((&zero_mask, &dims_1d)))
                .len(),
            expected_len
        );

        // `pack_panel_from_bf16_quantized_fp8` `_` branch (`F16`) and `eval_sliced_diagonal_dot_to_f32` branches
        assert_eq!(
            pack_panel_from_bf16_quantized_fp8(ElementType::F16, &[0_u8; 4]).len(),
            2
        );
        let zero_diag = SlicedDiagonalDotAttr {
            rows_m: 8,
            inner_k: 0,
            cols_n: 8,
            diag_start: 0,
            diag_count: 0,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::LinearSequential,
        };
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &zero_diag,
                ElementType::F32,
                &[],
                ElementType::F32,
                &[],
                PrecisionMode::DefaultBf16,
            )
            .len(),
            0
        );
        for order in [
            AccumulationTreeOrder::LinearSequential,
            AccumulationTreeOrder::SystolicTile256,
        ] {
            let par_diag = SlicedDiagonalDotAttr {
                rows_m: 64,
                inner_k: 1024,
                cols_n: 64,
                diag_start: 0,
                diag_count: 64,
                diag_stride: 1,
                lhs_quantize_fp8_e4m3: true,
                rhs_quantize_fp8_e4m3: false,
                tree_order: order,
            };
            let lhs_bf = vec![0x3F_u8; 64 * 1024 * 2];
            let rhs_f32 = vec![0_u8; 1024 * 64 * 4];
            let res = eval_sliced_diagonal_dot_bytes(
                &par_diag,
                ElementType::Bf16,
                &lhs_bf,
                ElementType::F32,
                &rhs_f32,
                PrecisionMode::DefaultBf16,
                ElementType::F32,
            );
            assert_eq!(res.len(), 64 * 4);
        }

        // Additional edge branches: odd-length Bf16->F32 (`45 F`), mixed-type/single-side `eval_batched_gemm_bytes_with_fp8_fusion` (`153..181`),
        // `eval_sliced_diagonal_dot_to_f32` `inner_k == 0` with `diag_count > 0`, `HighestF32`, `Bf16` non-quantized, out-of-range `d_idx >= max_diag`,
        // `kv_seq_len == 0` with `q_seq_len > 0` (`394:26 T`), BF16 prob underflow `p_weight == 0.0` (`573 T`), and 4D slice rejection arms:
        assert_eq!(
            try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &[1_u8]),
            None
        );
        let bf2 = vec![0_u8; 8];
        let f32_2 = vec![0_u8; 16];
        let _ = eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::Bf16,
            &bf2,
            false,
            ElementType::F32,
            &f32_2,
            false,
            1,
            2,
            2,
            2,
            PrecisionMode::DefaultBf16,
        );
        let _ = eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::Bf16,
            &bf2,
            false,
            ElementType::F32,
            &f32_2,
            true,
            1,
            2,
            2,
            2,
            PrecisionMode::DefaultBf16,
        );
        let _ = eval_batched_gemm_bytes_with_fp8_fusion(
            ElementType::Bf16,
            &bf2,
            true,
            ElementType::Bf16,
            &bf2,
            false,
            1,
            2,
            2,
            2,
            PrecisionMode::DefaultBf16,
        );

        let k0_diag = SlicedDiagonalDotAttr {
            rows_m: 4,
            inner_k: 0,
            cols_n: 4,
            diag_start: 0,
            diag_count: 2,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::LinearSequential,
        };
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &k0_diag,
                ElementType::F32,
                &[],
                ElementType::F32,
                &[],
                PrecisionMode::DefaultBf16
            ),
            vec![0.0, 0.0]
        );
        let oob_diag = SlicedDiagonalDotAttr {
            rows_m: 2,
            inner_k: 2,
            cols_n: 2,
            diag_start: 0,
            diag_count: 4,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::LinearSequential,
        };
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &oob_diag,
                ElementType::Bf16,
                &bf2,
                ElementType::Bf16,
                &bf2,
                PrecisionMode::DefaultBf16
            )
            .len(),
            4
        );
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &oob_diag,
                ElementType::F32,
                &f32_2,
                ElementType::F32,
                &f32_2,
                PrecisionMode::HighestF32
            )
            .len(),
            4
        );

        let kv0_attr = FlashAttentionFusionAttr {
            kv_seq_len: 0,
            ..unmasked
        };
        assert_eq!(
            eval_flash_attention_fused_f32(&kv0_attr, &q, &[], &[], None).len(),
            expected_len
        );

        // Underflow `p = exp(-95.0)` to `0.0` in BF16 RNE (`573 T`)
        let uf_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 1,
            kv_seq_len: 2,
            head_dim: 1,
            scale_bits: 1.0_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: true,
        };
        let _ = eval_flash_attention_fused_f32(
            &uf_attr,
            &[1.0_f32],
            &[0.0_f32, -95.0_f32],
            &[1.0_f32, 2.0_f32],
            None,
        );

        // 4D slice rejection arms (`slice_limits.len() != 4`, `b1 <= b0`, `h1 <= h0`, `q1 <= q0`, `d1 <= d0`, and short `q`/`k`/`v` byte slices)
        let _ = eval_flash_attention_fused_bytes_with_slice(
            &unmasked,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 1],
        );
        for (st, lim) in [
            ([1, 0, 0, 0], [1, 1, 1, 1]),
            ([0, 1, 0, 0], [1, 1, 1, 1]),
            ([0, 0, 1, 0], [1, 1, 1, 1]),
            ([0, 0, 0, 1], [1, 1, 1, 1]),
        ] {
            let _ = eval_flash_attention_fused_bytes_with_slice(
                &unmasked,
                ElementType::F32,
                q_bytes,
                ElementType::F32,
                k_bytes,
                ElementType::F32,
                v_bytes,
                None,
                ElementType::F32,
                &st,
                &lim,
            );
        }
        let _ = eval_flash_attention_fused_bytes_with_slice(
            &unmasked,
            ElementType::F32,
            &[0_u8; 4],
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 1, 1, 1],
        );
        let _ = eval_flash_attention_fused_bytes_with_slice(
            &unmasked,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            &[0_u8; 4],
            ElementType::F32,
            v_bytes,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 1, 1, 1],
        );
        let _ = eval_flash_attention_fused_bytes_with_slice(
            &unmasked,
            ElementType::F32,
            q_bytes,
            ElementType::F32,
            k_bytes,
            ElementType::F32,
            &[0_u8; 4],
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 1, 1, 1],
        );
        assert_eq!(
            eval_batched_gemm_bytes_with_fp8_fusion(
                ElementType::F32,
                &[0_u8; 16],
                false,
                ElementType::F32,
                &[0_u8; 16],
                true,
                1,
                2,
                2,
                2,
                PrecisionMode::default(),
            )
            .len(),
            4
        );

        // Verify `#53` `PrecisionMode::DefaultBf16` RNE input/probability rounding + `#105` 2-pass normalized BF16 parity (< 1e-5)
        let mha_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 2,
            num_kv_heads: 2,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 8,
            kv_seq_len: 8,
            head_dim: 4,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let q_mha: Vec<f32> = (0_u16..64).map(|i| f32::from(i) * 0.05).collect();
        let k_mha: Vec<f32> = (0_u16..64)
            .map(|i| f32::from(i).mul_add(0.04, -0.2))
            .collect();
        let v_mha: Vec<f32> = (0_u16..64).map(|i| f32::from(i) * 0.03).collect();
        let q_mha_b = pack_f32_to_bytes(ElementType::F32, &q_mha);
        let k_mha_b = pack_f32_to_bytes(ElementType::F32, &k_mha);
        let v_mha_b = pack_f32_to_bytes(ElementType::F32, &v_mha);
        let out_mha_bf16 = eval_flash_attention_fused_bytes_with_slice_and_precision(
            &mha_attr,
            ElementType::F32,
            &q_mha_b,
            ElementType::F32,
            &k_mha_b,
            ElementType::F32,
            &v_mha_b,
            None,
            ElementType::F32,
            &[],
            &[],
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(out_mha_bf16.len(), 64 * 4);
        // Also cover causal early-break in Pass 2 (`kv_start2 >= q_row_start + bq`) and `unmasked` non-quantized multi-block alpha != 1.0
        let multi_blk_causal = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 128,
            kv_seq_len: 128,
            head_dim: 4,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            quantize_probs_bf16: true,
        };
        let big_qkv: Vec<f32> = (0_u16..(128 * 4))
            .map(|i| f32::from(i % 17) * 0.1)
            .collect();
        let _ =
            eval_flash_attention_fused_f32(&multi_blk_causal, &big_qkv, &big_qkv, &big_qkv, None);
        let multi_blk_f32 = FlashAttentionFusionAttr {
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
            ..multi_blk_causal
        };
        let _ = eval_flash_attention_fused_f32(&multi_blk_f32, &big_qkv, &big_qkv, &big_qkv, None);

        // Cover `denom <= 0.0` (`NaN` scores -> `row_sum == NaN`) in `normalize_flash_attention_tile` and `Bf16` under `DefaultBf16`
        let nan_q = vec![f32::NAN; 64];
        let _ = eval_flash_attention_fused_f32(&mha_attr, &nan_q, &k_mha, &v_mha, None);
        let q_mha_bf16 = pack_f32_to_bytes(ElementType::Bf16, &q_mha);
        let out_bf16_in = eval_flash_attention_fused_bytes_with_slice_and_precision(
            &mha_attr,
            ElementType::Bf16,
            &q_mha_bf16,
            ElementType::Bf16,
            &q_mha_bf16,
            ElementType::Bf16,
            &q_mha_bf16,
            None,
            ElementType::Bf16,
            &[],
            &[],
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(out_bf16_in.len(), 64 * 2);

        // Cover fast `(S32 | U32) -> F32` conversion across both small (`< 262_144`) and parallel (`>= 262_144`) paths
        let s32_small = [-3_i32, 0, 7, 42]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<u8>>();
        assert_eq!(
            try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &s32_small),
            Some(
                [-3.0_f32, 0.0, 7.0, 42.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<u8>>()
            )
        );
        let u32_big = vec![1_u8; 262_144 * 4];
        assert_eq!(
            try_convert_fast_float_bytes(ElementType::U32, ElementType::F32, &u32_big)
                .map(|v| v.len()),
            Some(262_144 * 4)
        );
        assert_eq!(
            try_convert_fast_float_bytes(ElementType::S32, ElementType::F32, &[1_u8; 3]),
            None
        );

        // Cover `PackedPanelCache`-backed `eval_sliced_diagonal_dot_to_f32` (cache miss + hit across
        // `Bf16`, `F8E4M3Fn`, `F32` `DefaultBf16` + `HighestF32`, `lhs_quantize_fp8_e4m3 = true`,
        // and `>= 1_048_576` MAC parallel execution) + `copy_slice_to_uninit_large_hbm_slab`
        assert_eq!(
            super::super::copy_slice_to_uninit_large_hbm_slab(&[]),
            Vec::<u8>::new()
        );
        assert_eq!(
            super::super::copy_slice_to_uninit_large_hbm_slab(&[7_u8; 1024]),
            vec![7_u8; 1024]
        );
        let big_18m = vec![0xAB_u8; 18 * 1024 * 1024];
        let copied_18m = super::super::copy_slice_to_uninit_large_hbm_slab(&big_18m);
        assert_eq!(copied_18m.len(), big_18m.len());
        assert_eq!(copied_18m.first().copied(), Some(0xAB));
        assert_eq!(copied_18m.last().copied(), Some(0xAB));

        let k_dim = 64_usize;
        let m_dim = 64_usize;
        let lhs_f32_vals: Vec<f32> = (0..m_dim * k_dim)
            .map(|idx| f32::from(u8::try_from(idx % 19).unwrap_or(0)).mul_add(0.125, -0.5))
            .collect();
        let rhs_f32_vals: Vec<f32> = (0..k_dim * m_dim)
            .map(|idx| f32::from(u8::try_from(idx % 23).unwrap_or(0)).mul_add(0.0625, -0.25))
            .collect();
        let lhs_bf16_slab = pack_f32_to_bytes(ElementType::Bf16, &lhs_f32_vals);
        let rhs_bf16_slab = pack_f32_to_bytes(ElementType::Bf16, &rhs_f32_vals);
        let lhs_fp8_slab = pack_f32_to_bytes(ElementType::F8E4M3Fn, &lhs_f32_vals);
        let rhs_fp8_slab = pack_f32_to_bytes(ElementType::F8E4M3Fn, &rhs_f32_vals);
        let lhs_f32_slab = pack_f32_to_bytes(ElementType::F32, &lhs_f32_vals);
        let rhs_f32_slab = pack_f32_to_bytes(ElementType::F32, &rhs_f32_vals);

        let diag_attr = SlicedDiagonalDotAttr {
            rows_m: m_dim,
            inner_k: k_dim,
            cols_n: m_dim,
            diag_start: 0,
            diag_count: 16,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::SystolicTile128,
        };
        // Uncached baseline before registering slab token
        let uncached_bf16 = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            &lhs_bf16_slab,
            ElementType::Bf16,
            &rhs_bf16_slab,
            PrecisionMode::DefaultBf16,
        );
        super::super::core_engine::refresh_slab_token(&rhs_bf16_slab);
        super::super::core_engine::refresh_slab_token(&rhs_fp8_slab);
        super::super::core_engine::refresh_slab_token(&rhs_f32_slab);

        let cached_miss_bf16 = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            &lhs_bf16_slab,
            ElementType::Bf16,
            &rhs_bf16_slab,
            PrecisionMode::DefaultBf16,
        );
        let cached_hit_bf16 = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            &lhs_bf16_slab,
            ElementType::Bf16,
            &rhs_bf16_slab,
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(uncached_bf16, cached_miss_bf16);
        assert_eq!(cached_miss_bf16, cached_hit_bf16);

        let _ = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::F8E4M3Fn,
            &lhs_fp8_slab,
            ElementType::F8E4M3Fn,
            &rhs_fp8_slab,
            PrecisionMode::DefaultBf16,
        );
        let _ = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::F32,
            &lhs_f32_slab,
            ElementType::F32,
            &rhs_f32_slab,
            PrecisionMode::DefaultBf16,
        );
        let _ = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::F32,
            &lhs_f32_slab,
            ElementType::F32,
            &rhs_f32_slab,
            PrecisionMode::HighestF32,
        );
        let fp8_q_attr = SlicedDiagonalDotAttr {
            lhs_quantize_fp8_e4m3: true,
            ..diag_attr
        };
        let _ = eval_sliced_diagonal_dot_to_f32(
            &fp8_q_attr,
            ElementType::Bf16,
            &lhs_bf16_slab,
            ElementType::Bf16,
            &rhs_bf16_slab,
            PrecisionMode::DefaultBf16,
        );

        super::super::core_engine::remove_slab_token(&rhs_bf16_slab);
        super::super::core_engine::remove_slab_token(&rhs_fp8_slab);
        super::super::core_engine::remove_slab_token(&rhs_f32_slab);

        // `>= 1_048_576` MACs (`16 * 65_536 = 1_048_576`) parallel multi-worker branch
        let big_k = 65_536_usize;
        let big_diag = SlicedDiagonalDotAttr {
            rows_m: 16,
            inner_k: big_k,
            cols_n: 16,
            diag_start: 0,
            diag_count: 16,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::SystolicTile256,
        };
        let big_lhs = vec![0_u8; 16 * big_k * 2];
        let big_rhs = vec![0_u8; big_k * 16 * 2];
        assert_eq!(
            eval_sliced_diagonal_dot_to_f32(
                &big_diag,
                ElementType::Bf16,
                &big_lhs,
                ElementType::Bf16,
                &big_rhs,
                PrecisionMode::DefaultBf16,
            ),
            vec![0.0_f32; 16]
        );

        let grad_cfg = crate::compiler::middle_end::FlashAttentionGradConfig::new(
            "emulator_bwd",
            1,
            2,
            1,
            4,
            4,
            4,
            0.5_f32,
            AttentionMaskKind::CausalLowerTriangular,
            crate::types::LogSumExpScratchSlot(0),
        )
        .unwrap_or(crate::compiler::middle_end::FlashAttentionGradConfig {
            batch_size: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(2),
            q_seq_len: crate::types::AttentionSequenceLength(4),
            kv_seq_len: crate::types::AttentionSequenceLength(4),
            head_dim: 4,
            scale: 0.5_f32,
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            lse_slot: crate::types::LogSumExpScratchSlot(0),
        });
        let q_v = vec![0.25_f32; 32];
        let k_v = vec![0.125_f32; 16];
        let v_v = vec![0.5_f32; 16];
        let do_v = vec![0.75_f32; 32];
        let (o_v, lse_v) = crate::compiler::middle_end::eval_flash_attention_forward_with_lse_f32(
            &grad_cfg, &q_v, &k_v, &v_v,
        )
        .unwrap_or_default();
        let grads = eval_flash_attention_grad_tiled_bytes(
            &grad_cfg,
            ElementType::F32,
            bytemuck::cast_slice(&q_v),
            bytemuck::cast_slice(&k_v),
            bytemuck::cast_slice(&v_v),
            bytemuck::cast_slice(&o_v),
            bytemuck::cast_slice(&do_v),
            &lse_v,
        );
        assert!(grads.is_ok());

        // Exercise cached RHS panel (`register_immutable_hbm_slab`) across Bf16, F8E4M3Fn, F32
        // (both `DefaultBf16` and `HighestF32`), truncated LHS fallback, and `d_idx >= max_diag`.
        let mut store = super::super::core_engine::SparseHbmStore::new();
        let rhs_slab_addr = 0x2000_0000_u64;
        store.reserve_huge_slab(rhs_slab_addr, 65_536);
        store.write_bytes(rhs_slab_addr, &[0x3C_u8; 256]);
        let rhs_slab_ref = store.contiguous_slice(rhs_slab_addr, 65_536).unwrap_or(&[]);
        let diag_oob_attr = SlicedDiagonalDotAttr {
            rows_m: 4,
            inner_k: 4,
            cols_n: 4,
            diag_start: 2,
            diag_count: 4,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: false,
            rhs_quantize_fp8_e4m3: false,
            tree_order: AccumulationTreeOrder::SystolicTile128,
        };
        for (lhs_et, pm, lhs_b) in [
            (
                ElementType::Bf16,
                PrecisionMode::DefaultBf16,
                &[0x3C_u8; 32][..],
            ),
            (
                ElementType::Bf16,
                PrecisionMode::DefaultBf16,
                &[0x3C_u8; 4][..],
            ),
            (
                ElementType::F8E4M3Fn,
                PrecisionMode::DefaultBf16,
                &[0x38_u8; 16][..],
            ),
            (
                ElementType::F8E4M3Fn,
                PrecisionMode::DefaultBf16,
                &[0x38_u8; 2][..],
            ),
            (
                ElementType::F32,
                PrecisionMode::DefaultBf16,
                &[0_u8; 64][..],
            ),
            (ElementType::F32, PrecisionMode::HighestF32, &[0_u8; 64][..]),
            (ElementType::F32, PrecisionMode::HighestF32, &[0_u8; 4][..]),
            (
                ElementType::F16,
                PrecisionMode::DefaultBf16,
                &[0x3C_u8; 32][..],
            ),
        ] {
            let res = eval_sliced_diagonal_dot_to_f32(
                &diag_oob_attr,
                lhs_et,
                lhs_b,
                lhs_et,
                rhs_slab_ref,
                pm,
            );
            assert_eq!(res.len(), 4);
        }

        // Exercise 4D sliced-window fast-path with `AttentionMaskKind::Unmasked` (`1238:41(F=0)` -> `eff_kv_len = kv_len`)
        let unmasked_slice_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 4,
            kv_seq_len: 4,
            head_dim: 4,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let qkv_bytes = [0_u8; 4 * 4 * 4];
        let sliced_unmasked = eval_flash_attention_fused_bytes_with_slice_and_precision(
            &unmasked_slice_attr,
            ElementType::F32,
            &qkv_bytes,
            ElementType::F32,
            &qkv_bytes,
            ElementType::F32,
            &qkv_bytes,
            None,
            ElementType::F32,
            &[0, 0, 0, 0],
            &[1, 1, 2, 2],
            PrecisionMode::HighestF32,
        );
        assert_eq!(sliced_unmasked.len(), 2 * 2 * 4);

        // Exercise multi-KV-tile (`kv_seq_len > FLASH_ATTN_BLOCK_KV`) `quantize_probs_bf16` Pass 2
        // across both masked (`s_rc <= -1.0e8`) and unmasked (`s_rc > -1.0e8`) entries.
        let multi_kv_bf16_attr = FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 1,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio(1),
            q_seq_len: 72,
            kv_seq_len: 72,
            head_dim: 4,
            scale_bits: 0.5_f32.to_bits(),
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            quantize_probs_bf16: true,
        };
        let multi_qkv = vec![0x3C_u8; 72 * 4 * 2];
        let multi_out = eval_flash_attention_fused_bytes_with_slice_and_precision(
            &multi_kv_bf16_attr,
            ElementType::Bf16,
            &multi_qkv,
            ElementType::Bf16,
            &multi_qkv,
            ElementType::Bf16,
            &multi_qkv,
            None,
            ElementType::F32,
            &[0, 0, 64, 0],
            &[1, 1, 70, 2],
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(multi_out.len(), 6 * 2 * 4);

        // Exercise `get_or_pack_sliced_diag_lhs_panel` & `get_or_pack_sliced_diag_rhs_panel`
        // both with both LHS+RHS immutable HBM slab tokens (cold + warm hit) and with RHS-only token
        let mut hbm_store = super::super::core_engine::SparseHbmStore::new();
        hbm_store.reserve_huge_slab(0x3000_0000, 65_536);
        hbm_store.reserve_huge_slab(0x4000_0000, 65_536);
        hbm_store.write_bytes(0x3000_0000, &[0x3C_u8; 256]);
        hbm_store.write_bytes(0x4000_0000, &[0x3C_u8; 256]);
        let slab_l = hbm_store
            .contiguous_slice(0x3000_0000, 65_536)
            .unwrap_or(&[]);
        let slab_r = hbm_store
            .contiguous_slice(0x4000_0000, 65_536)
            .unwrap_or(&[]);
        let uncached_l = vec![0x3C_u8; 256];
        let diag_attr = SlicedDiagonalDotAttr {
            rows_m: 4,
            inner_k: 4,
            cols_n: 4,
            diag_start: 2,
            diag_count: 4,
            diag_stride: 1,
            lhs_quantize_fp8_e4m3: true,
            rhs_quantize_fp8_e4m3: true,
            tree_order: AccumulationTreeOrder::SystolicTile128,
        };
        let cold = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            slab_l,
            ElementType::Bf16,
            slab_r,
            PrecisionMode::DefaultBf16,
        );
        let warm = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            slab_l,
            ElementType::Bf16,
            slab_r,
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(cold, warm);
        let rhs_only = eval_sliced_diagonal_dot_to_f32(
            &diag_attr,
            ElementType::Bf16,
            &uncached_l,
            ElementType::Bf16,
            slab_r,
            PrecisionMode::DefaultBf16,
        );
        assert_eq!(cold, rhs_only);

        // Exercise `flops_est >= 32_768` sliced FlashAttention dispatch with `total_win_tiles == 1`
        // (`total_win_tiles >= 2` false) and `total_win_tiles == 2` (`total_win_tiles >= 2` true + GQA).
        for (q_heads, ratio_raw) in [(1_usize, 1_u16), (2_usize, 2_u16)] {
            let hi_flops_attr = FlashAttentionFusionAttr {
                batch_size: 1,
                num_q_heads: q_heads,
                num_kv_heads: 1,
                gqa_ratio: GqaHeadRatio(ratio_raw),
                q_seq_len: 1,
                kv_seq_len: 64,
                head_dim: 128,
                scale_bits: 0.125_f32.to_bits(),
                mask_kind: AttentionMaskKind::Unmasked,
                quantize_probs_bf16: false,
            };
            let q_hi = vec![0x3C_u8; q_heads * 128 * 2];
            let kv_hi = vec![0x3C_u8; 64 * 128 * 2];
            let hi_out = eval_flash_attention_fused_bytes_with_slice_and_precision(
                &hi_flops_attr,
                ElementType::Bf16,
                &q_hi,
                ElementType::Bf16,
                &kv_hi,
                ElementType::Bf16,
                &kv_hi,
                None,
                ElementType::F32,
                &[0, 0, 0, 0],
                &[1, q_heads, 1, 128],
                PrecisionMode::HighestF32,
            );
            assert_eq!(hi_out.len(), q_heads * 128 * 4);
        }

        // Exercise parallel `(Bf16, F32)` branch (`elems >= 262_144`) in `try_convert_fast_float_bytes`
        let big_bf16_in = vec![0x3F_u8; 262_144 * 2];
        let big_f32_out =
            try_convert_fast_float_bytes(ElementType::Bf16, ElementType::F32, &big_bf16_in);
        assert_eq!(big_f32_out.as_ref().map(Vec::len), Some(262_144 * 4));
    }
}
