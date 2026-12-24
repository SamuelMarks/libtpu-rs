//! Fast `BF16`/`FP8` tensor `Convert` dispatch, `FP8` GEMM fusion, and `SlicedDiagonalDot` panels.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
            let isa = SimdIsaLevel::detect_host();
            if elems >= 262_144 {
                let mut out = take_uninit_large_hbm_slab_capacity(byte_total);
                let out_addr = out.as_mut_ptr() as usize;
                active_gemm_worker_pool().execute_parallel_items(elems, 65_536, |start, cnt| {
                    let len = cnt.min(elems.saturating_sub(start));
                    let sub_in = src_bytes.get(start * 2..(start + len) * 2).unwrap_or(&[]);
                    // SAFETY: `out` is `16`-byte (`>= 4`-byte) aligned with capacity `>= elems * 4`,
                    // and each worker writes to a strictly disjoint `[start .. start + len)` `f32` range.
                    let sub_out = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), len)
                    };
                    let _ = unpack_bf16_bytes_to_f32_with_isa(sub_in, sub_out, isa);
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
            let mut out = take_uninit_large_hbm_slab_capacity(byte_total);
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
pub(super) fn decode_elem_for_contraction(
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

/// Unpacks row `d_idx` (`[0 .. inner_k)`) of `lhs_bytes` into `dst_row` (`len == inner_k`) using vectorized `BF16` / `FP8` / `F32` codecs when contiguous and falling back
///
/// to [`decode_elem_for_contraction`].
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
pub(super) fn unpack_lhs_diag_row_into(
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

/// Builds or retrieves from [`global_packed_panel_cache`] the `[diag_count, inner_k]` transposed RHS diagonal-column panel for `rhs_bytes` when `rhs_bytes` carries an
///
/// immutable HBM slab token.
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] problem descriptor.
/// * `rhs_et` - Right-hand [`ElementType`].
/// * `rhs_bytes` - Raw right-hand tensor bytes (`[inner_k, cols_n]`).
/// * `rhs_bf16_rnd` - Whether `F32 -> BF16` RNE input rounding is active.
/// * `max_diag` - `attr.rows_m.min(attr.cols_n)`.
#[must_use]
pub(super) fn get_or_pack_sliced_diag_rhs_panel(
    attr: &SlicedDiagonalDotAttr,
    rhs_et: ElementType,
    rhs_bytes: &[u8],
    rhs_bf16_rnd: bool,
    max_diag: usize,
) -> Option<Arc<Vec<f32>>> {
    let tok = lookup_immutable_hbm_slab_token(rhs_bytes)?;
    let key = PackedPanelCacheKey {
        immutable_token: tok,
        k: attr.inner_k,
        n: attr.cols_n,
        jc_offset: attr.diag_start,
        nc_len: attr.diag_count,
        rhs_row_stride: attr.rows_m,
        rhs_col_stride: attr.diag_stride,
        in_elem_type_raw: rhs_et as i32,
        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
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

/// Builds or retrieves from [`global_packed_panel_cache`] the `[diag_count, inner_k]` pre-decoded LHS diagonal-row panel (`FP8` / `BF16` / `F32` -> `f32`) when `lhs_bytes`
///
/// carries an immutable HBM slab token.
///
/// # Arguments
///
/// * `attr` - [`SlicedDiagonalDotAttr`] problem descriptor.
/// * `lhs_et` - Left-hand [`ElementType`].
/// * `lhs_bytes` - Raw left-hand tensor bytes (`[rows_m, inner_k]`).
/// * `lhs_bf16_rnd` - Whether `F32 -> BF16` RNE input rounding is active.
/// * `max_diag` - `attr.rows_m.min(attr.cols_n)`.
#[must_use]
pub(super) fn get_or_pack_sliced_diag_lhs_panel(
    attr: &SlicedDiagonalDotAttr,
    lhs_et: ElementType,
    lhs_bytes: &[u8],
    lhs_bf16_rnd: bool,
    max_diag: usize,
) -> Option<Arc<Vec<f32>>> {
    let tok = lookup_immutable_hbm_slab_token(lhs_bytes)?;
    let key = PackedPanelCacheKey {
        immutable_token: tok,
        k: attr.inner_k,
        n: attr.rows_m,
        jc_offset: attr.diag_start,
        nc_len: attr.diag_count,
        rhs_row_stride: attr.cols_n,
        rhs_col_stride: attr.diag_stride,
        in_elem_type_raw: lhs_et as i32,
        cast_fold_kind: crate::types::DotOperandCastFoldKind::NoCastFold,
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
pub(super) fn dot_contiguous_f32_tiled(a_row: &[f32], b_col: &[f32], tile_k: usize) -> f32 {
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
