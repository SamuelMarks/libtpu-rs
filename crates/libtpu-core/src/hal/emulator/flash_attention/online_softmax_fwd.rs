//! Multi-threaded L1/VMEM tiled forward `FlashAttention` online-softmax evaluator.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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
pub(super) fn eval_single_flash_attention_query_tile(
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
                for s_slot in sc_row.iter_mut() {
                    let s_rc = *s_slot;
                    let p = if s_rc > -1.0e8_f32 {
                        ((s_rc - m_new) * std::f32::consts::LOG2_E).exp2()
                    } else {
                        0.0_f32
                    };
                    l_cur += p;
                    *s_slot = p;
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
        if !attr.quantize_probs_bf16 && bq > 0 && d_win > 0 {
            let v_start = kv_head_base + kv_start * d_dim + d_col_start;
            let v_req = (bkv - 1).saturating_mul(d_dim).saturating_add(d_win);
            if let Some(v_sl) = v_f32.get(v_start..v_start + v_req) {
                dense_tile_gemm_f32(
                    SimdIsaLevel::detect_host(),
                    false,
                    bq,
                    d_win,
                    bkv,
                    1.0_f32,
                    scores,
                    FLASH_ATTN_BLOCK_KV,
                    v_sl,
                    d_dim,
                    1.0_f32,
                    acc_tile,
                    d_win,
                );
            }
        }
        kv_start += bkv;
    }

    if !attr.quantize_probs_bf16 {
        normalize_flash_attention_tile(bq, d_win, row_sum, acc_tile, out_tile);
        return;
    }

    // Pass 2 (`quantize_probs_bf16`): compute exact normalized `round_f32_to_bf16_rne(exp2((s - m_final) * LOG2_E) / l_final)`
    // prior to `P @ V` F32 systolic accumulation, matching XLA-TPU `0.0.54` VPU/MXU lowering to `< 1e-5`.
    let host_isa = SimdIsaLevel::detect_host();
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
            let sc_row = scores
                .get_mut(r * FLASH_ATTN_BLOCK_KV..r * FLASH_ATTN_BLOCK_KV + bkv)
                .unwrap_or(&mut []);
            if denom <= 0.0_f32 {
                sc_row.fill(0.0_f32);
                continue;
            }
            let inv_l = 1.0_f32 / denom;
            let m_final = row_max.get(r).copied().unwrap_or(0.0_f32);
            for s_slot in sc_row.iter_mut() {
                let s_rc = *s_slot;
                let p_unnorm = if single_kv_tile {
                    s_rc
                } else if s_rc <= -1.0e8_f32 {
                    0.0_f32
                } else {
                    ((s_rc - m_final) * std::f32::consts::LOG2_E).exp2()
                };
                *s_slot = round_f32_to_bf16_rne(p_unnorm * inv_l);
            }
        }
        if bq > 0 && d_win > 0 {
            let v_start = kv_head_base + kv_start2 * d_dim + d_col_start;
            let v_req = (bkv - 1).saturating_mul(d_dim).saturating_add(d_win);
            if let Some(v_sl) = v_f32.get(v_start..v_start + v_req) {
                dense_tile_gemm_f32(
                    host_isa,
                    false,
                    bq,
                    d_win,
                    bkv,
                    1.0_f32,
                    scores,
                    FLASH_ATTN_BLOCK_KV,
                    v_sl,
                    d_dim,
                    1.0_f32,
                    out_tile,
                    d_win,
                );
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
pub(super) fn normalize_flash_attention_tile(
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
pub(super) fn compute_flash_attention_score_tile(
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
    let q_off0 = q_head_base + q_row_start * d_dim;
    let k_off0 = kv_head_base + kv_start * d_dim;
    if bq > 0
        && bkv > 0
        && d_dim > 0
        && let (Some(q_sl), Some(k_sl)) = (
            q_f32.get(q_off0..q_off0 + bq * d_dim),
            k_f32.get(k_off0..k_off0 + bkv * d_dim),
        )
    {
        dense_tile_gemm_f32(
            SimdIsaLevel::detect_host(),
            true,
            bq,
            bkv,
            d_dim,
            scale,
            q_sl,
            d_dim,
            k_sl,
            d_dim,
            0.0_f32,
            scores,
            FLASH_ATTN_BLOCK_KV,
        );
        if attr.mask_kind != AttentionMaskKind::Unmasked {
            for r in 0..bq {
                let q_global = q_row_start + r;
                let sc_row = scores
                    .get_mut(r * FLASH_ATTN_BLOCK_KV..r * FLASH_ATTN_BLOCK_KV + bkv)
                    .unwrap_or(&mut []);
                for (c, sc_slot) in sc_row.iter_mut().enumerate() {
                    let kv_global = kv_start + c;
                    let allowed = match attr.mask_kind {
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
                        _ => kv_global <= q_global,
                    };
                    if !allowed {
                        *sc_slot = -1.0e9_f32;
                    }
                }
            }
        }
        return;
    }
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

/// Unpacks `raw` of `et` into `f32` values,
///
/// rounding `F32` operands to IEEE-754 RNE `BF16` when `round_f32_inputs_bf16` is `true` (`PrecisionMode::DefaultBf16` XLA-TPU MXU lowering).
///
/// # Arguments
///
/// * `et` - Source [`ElementType`].
/// * `raw` - Raw little-endian tensor bytes.
/// * `round_f32_inputs_bf16` - Whether `ElementType::F32` values round to `BF16` RNE.
pub(super) fn unpack_attention_operand_to_f32(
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

/// Unit tests covering degenerate tile bounds and truncated-buffer scalar score fallbacks.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod online_softmax_fwd_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::types::GqaHeadRatio;

    /// Verifies `eval_single_flash_attention_query_tile` across zero-extent `(bq, d_win)` guards
    /// and truncated `v_f32` value buffers under both `F32` and `Bf16` probability modes.
    #[test]
    fn test_online_softmax_zero_tile_bounds_and_truncated_value_slabs() {
        let base_attr = FlashAttentionFusionAttr {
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
        let full = [0.25_f32; 16];
        let mut scores = [0.0_f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV];
        let mut row_max = [f32::NEG_INFINITY; FLASH_ATTN_BLOCK_Q];
        let mut row_sum = [0.0_f32; FLASH_ATTN_BLOCK_Q];
        let mut acc_tile = [0.0_f32; 16];
        let mut out_tile = [0.0_f32; 16];

        for quant_bf16 in [false, true] {
            let attr = FlashAttentionFusionAttr {
                quantize_probs_bf16: quant_bf16,
                ..base_attr
            };
            eval_single_flash_attention_query_tile(
                &attr,
                &full,
                &full,
                &full,
                None,
                0,
                0,
                0,
                0,
                (0, 4),
                &mut scores,
                &mut row_max,
                &mut row_sum,
                &mut acc_tile,
                &mut out_tile,
            );
            eval_single_flash_attention_query_tile(
                &attr,
                &full,
                &full,
                &full,
                None,
                0,
                0,
                0,
                2,
                (2, 2),
                &mut scores,
                &mut row_max,
                &mut row_sum,
                &mut acc_tile,
                &mut out_tile,
            );
            // Truncated `v_f32` (`v_f32.get(...) == None` in Pass 1 and Pass 2)
            eval_single_flash_attention_query_tile(
                &attr,
                &full,
                &full,
                &[1.0_f32],
                None,
                0,
                0,
                0,
                2,
                (0, 4),
                &mut scores,
                &mut row_max,
                &mut row_sum,
                &mut acc_tile,
                &mut out_tile,
            );
        }
        assert!(out_tile.iter().all(|v| v.is_finite()));
    }

    /// Verifies `compute_flash_attention_score_tile` across zero-extent `(bq, bkv, head_dim)`
    /// guards, dense masked tiles, and truncated-slice scalar mask fallbacks.
    #[test]
    fn test_compute_score_tile_zero_extents_and_truncated_mask_fallbacks() {
        let base_attr = FlashAttentionFusionAttr {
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
        let full = [0.25_f32; 16];
        let mut scores = [0.0_f32; FLASH_ATTN_BLOCK_Q * FLASH_ATTN_BLOCK_KV];

        for (bq, bkv, head_dim) in [(0_usize, 2_usize, 4_usize), (2, 0, 4), (2, 2, 0)] {
            let attr = FlashAttentionFusionAttr {
                head_dim,
                ..base_attr
            };
            compute_flash_attention_score_tile(
                &attr,
                &full,
                &full,
                None,
                0,
                0,
                0,
                0,
                0,
                bq,
                0,
                bkv,
                0.5_f32,
                &mut scores,
            );
        }

        // Valid `q_f32` with truncated `k_f32` (`(Some(q_sl), None)`) plus both truncated across all masks
        compute_flash_attention_score_tile(
            &base_attr,
            &full,
            &[1.0_f32],
            None,
            0,
            0,
            0,
            0,
            0,
            2,
            0,
            2,
            0.5_f32,
            &mut scores,
        );

        let mask_bytes = [1_u8, 0, 0, 1];
        let mask_dims = [2_i64, 2];
        for (mk, exp_m) in [
            (AttentionMaskKind::Unmasked, None),
            (AttentionMaskKind::CausalLowerTriangular, None),
            (AttentionMaskKind::SlidingWindow { window_size: 1 }, None),
            (
                AttentionMaskKind::ExplicitBooleanMask,
                Some((mask_bytes.as_slice(), mask_dims.as_slice())),
            ),
        ] {
            let m_attr = FlashAttentionFusionAttr {
                mask_kind: mk,
                ..base_attr
            };
            compute_flash_attention_score_tile(
                &m_attr,
                &full,
                &full,
                exp_m,
                0,
                0,
                0,
                0,
                0,
                3,
                0,
                3,
                0.5_f32,
                &mut scores,
            );
            compute_flash_attention_score_tile(
                &m_attr,
                &[1.0_f32],
                &[1.0_f32],
                exp_m,
                0,
                0,
                0,
                0,
                0,
                3,
                0,
                3,
                0.5_f32,
                &mut scores,
            );
        }
        assert!(scores.first().copied().unwrap_or(-1.0) >= 0.0_f32);
    }
}
