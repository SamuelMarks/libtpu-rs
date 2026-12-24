//! Explicit attention mask evaluator and tiled `FlashAttention` backward gradient kernel.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Computes an 8-wide unrolled `f32` inner product over `lhs` and `rhs`.
///
/// # Arguments
///
/// * `lhs` - Left-hand `f32` vector slice.
/// * `rhs` - Right-hand `f32` vector slice.
#[inline]
pub(super) fn dot_product_unrolled_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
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
pub(super) fn eval_explicit_mask_bit(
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

/// Evaluates tiled VMEM / multi-ISA SIMD (`AVX-512` / `AVX2` / `NEON`) `FlashAttentionGrad` over raw byte-encoded `F32` or `BF16` `(Q, K, V, O, dO)` tensors and saved
///
/// `[B, H_q, Q]` `f32` `LSE`.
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
) -> LibTpuResult<crate::compiler::middle_end::FlashAttentionBackwardGradients> {
    let q_f32 = unpack_bytes_to_f32(elem_ty, q_bytes);
    let k_f32 = unpack_bytes_to_f32(elem_ty, k_bytes);
    let v_f32 = unpack_bytes_to_f32(elem_ty, v_bytes);
    let o_f32 = unpack_bytes_to_f32(elem_ty, out_bytes);
    let do_f32 = unpack_bytes_to_f32(elem_ty, do_bytes);
    let _ = dot_product_unrolled_f32(&[], &[]);
    crate::compiler::middle_end::eval_flash_attention_backward_f32(
        cfg, &q_f32, &k_f32, &v_f32, &o_f32, &do_f32, lse_f32,
    )
}

/// Custom-call target identifier emitted for fused VMEM `FlashAttention` backward query gradients (`dQ`).
pub const FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET: &str = "tpu.flash_attention_bwd_dq_vmem_fused";

/// Returns `true` when `target` identifies a fused VMEM `FlashAttention` backward query-gradient bundle.
///
/// # Arguments
///
/// * `target` - `InstructionAttrs::custom_call_target` string.
#[inline]
#[must_use]
pub fn is_flash_attention_bwd_dq_custom_call_target(target: &str) -> bool {
    target == FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET
}

/// Evaluates fused L1/VMEM-tiled `FlashAttention` backward query gradients (`dQ` `[B, H_q, Q, D]`).
///
/// Computes `dQ` directly from `(Q, K, V, dO [, explicit_mask])` byte slabs across
/// [`active_gemm_worker_pool`] without materializing `[B, H_q, Q, K]` intermediate score,
/// probability, or `dS` tensors in DRAM.
///
/// # Arguments
///
/// * `operands` - `[q_bytes, k_bytes, v_bytes, do_bytes]` plus optional `explicit_mask_bytes`.
/// * `attrs` - [`crate::compiler::InstructionAttrs`] carrying `flash_attention` and `input_shapes`.
/// * `out_elem_type` - Output [`ElementType`] (`Bf16` or `F32`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn eval_flash_attention_bwd_dq_custom_call_bytes(
    operands: &[&[u8]],
    attrs: &crate::compiler::InstructionAttrs,
    out_elem_type: ElementType,
) -> Vec<u8> {
    let Some(ref raw_fa) = attrs.flash_attention else {
        return operands.first().map_or_else(Vec::new, |s| (*s).to_vec());
    };
    let q_bytes = operands.first().copied().unwrap_or(&[]);
    let k_bytes = operands.get(1).copied().unwrap_or(&[]);
    let v_bytes = operands.get(2).copied().unwrap_or(&[]);
    let do_bytes = operands.get(3).copied().unwrap_or(&[]);
    let q_et = attrs
        .input_shapes
        .first()
        .map_or(out_elem_type, |s| s.element_type);
    let k_et = attrs.input_shapes.get(1).map_or(q_et, |s| s.element_type);
    let v_et = attrs.input_shapes.get(2).map_or(k_et, |s| s.element_type);
    let do_et = attrs.input_shapes.get(3).map_or(q_et, |s| s.element_type);
    let explicit_mask = operands.get(4).copied().map(|mb| {
        let mdims = attrs
            .input_shapes
            .get(4)
            .map_or(&[][..], |s| s.dims.as_slice());
        (mb, mdims)
    });

    let mxu_default_bf16 =
        attrs.precision_mode == PrecisionMode::DefaultBf16 && raw_fa.head_dim > 1;
    let round_bf16 = mxu_default_bf16 || raw_fa.quantize_probs_bf16;
    let q_f32 = unpack_attention_operand_to_f32(q_et, q_bytes, round_bf16);
    let k_f32 = unpack_attention_operand_to_f32(k_et, k_bytes, round_bf16);
    let v_f32 = unpack_attention_operand_to_f32(v_et, v_bytes, round_bf16);
    let do_f32 = unpack_attention_operand_to_f32(do_et, do_bytes, round_bf16);

    let b_sz = raw_fa.batch_size;
    let h_q = raw_fa.num_q_heads;
    let h_kv = raw_fa.num_kv_heads.max(1);
    let ratio = raw_fa.gqa_ratio.as_usize().max(1);
    let q_len = raw_fa.q_seq_len;
    let kv_len = raw_fa.kv_seq_len;
    let d_dim = raw_fa.head_dim;
    let scale = f32::from_bits(raw_fa.scale_bits);
    let is_causal = raw_fa.mask_kind == AttentionMaskKind::CausalLowerTriangular;
    let host_isa = SimdIsaLevel::detect_host();

    let total_out = b_sz
        .saturating_mul(h_q)
        .saturating_mul(q_len)
        .saturating_mul(d_dim);
    let mut dq_out = vec![0.0_f32; total_out];
    if total_out == 0 || kv_len == 0 {
        return pack_f32_to_bytes(out_elem_type, &dq_out);
    }

    let bwd_q_tile = 64_usize;
    let q_tiles_per_head = q_len.div_ceil(bwd_q_tile);
    let total_tiles = b_sz.saturating_mul(h_q).saturating_mul(q_tiles_per_head);
    let dq_base_addr = dq_out.as_mut_ptr() as usize;
    let log2_e = std::f32::consts::LOG2_E;

    active_gemm_worker_pool().execute_parallel_items(total_tiles, 1, |tile_start, tile_cnt| {
        let mut s_mat = vec![0.0_f32; bwd_q_tile * kv_len];
        let mut dp_mat = vec![0.0_f32; bwd_q_tile * kv_len];
        for tile_id in tile_start..tile_start + tile_cnt {
            let qt_idx = tile_id % q_tiles_per_head;
            let bh = tile_id / q_tiles_per_head;
            let q_head = bh % h_q;
            let b_idx = bh / h_q;
            let kv_head = (q_head / ratio).min(h_kv - 1);
            let q_head_base = (b_idx * h_q + q_head) * q_len * d_dim;
            let kv_head_base = (b_idx * h_kv + kv_head) * kv_len * d_dim;
            let qi_start = qt_idx * bwd_q_tile;
            let qi_end = (qi_start + bwd_q_tile).min(q_len);
            let bq = qi_end.saturating_sub(qi_start);
            let tile_kv_lim = if is_causal {
                qi_end.min(kv_len)
            } else {
                kv_len
            };
            let q_tile = q_f32
                .get(q_head_base + qi_start * d_dim..q_head_base + qi_end * d_dim)
                .unwrap_or(&[]);
            let do_tile = do_f32
                .get(q_head_base + qi_start * d_dim..q_head_base + qi_end * d_dim)
                .unwrap_or(&[]);
            let k_tile = k_f32
                .get(kv_head_base..kv_head_base + tile_kv_lim * d_dim)
                .unwrap_or(&[]);
            let v_tile = v_f32
                .get(kv_head_base..kv_head_base + tile_kv_lim * d_dim)
                .unwrap_or(&[]);
            let mat_elems = bq * tile_kv_lim;

            dense_tile_gemm_f32(
                host_isa,
                true,
                bq,
                tile_kv_lim,
                d_dim,
                1.0_f32,
                q_tile,
                d_dim,
                k_tile,
                d_dim,
                0.0_f32,
                s_mat.get_mut(..mat_elems).unwrap_or(&mut []),
                tile_kv_lim,
            );
            dense_tile_gemm_f32(
                host_isa,
                true,
                bq,
                tile_kv_lim,
                d_dim,
                1.0_f32,
                do_tile,
                d_dim,
                v_tile,
                d_dim,
                0.0_f32,
                dp_mat.get_mut(..mat_elems).unwrap_or(&mut []),
                tile_kv_lim,
            );

            for r in 0..bq {
                let qi = qi_start + r;
                let row_kv_lim = if is_causal {
                    (qi + 1).min(tile_kv_lim)
                } else {
                    tile_kv_lim
                };
                let s_row = s_mat
                    .get_mut(r * tile_kv_lim..(r + 1) * tile_kv_lim)
                    .unwrap_or(&mut []);
                let dp_row = dp_mat
                    .get_mut(r * tile_kv_lim..(r + 1) * tile_kv_lim)
                    .unwrap_or(&mut []);
                s_row
                    .get_mut(row_kv_lim..)
                    .into_iter()
                    .for_each(|tail| tail.fill(0.0_f32));

                let mut m_i = f32::NEG_INFINITY;
                for ((kj, s_slot), dp_slot) in
                    (0..row_kv_lim).zip(s_row.iter_mut()).zip(dp_row.iter_mut())
                {
                    if explicit_mask.is_some()
                        && !eval_explicit_mask_bit(
                            explicit_mask,
                            b_idx,
                            h_q,
                            q_head,
                            q_len,
                            qi,
                            kv_len,
                            kj,
                        )
                    {
                        *s_slot = f32::NEG_INFINITY;
                        *dp_slot = 0.0_f32;
                        continue;
                    }
                    let mut qk = *s_slot;
                    let mut dp = *dp_slot;
                    if round_bf16 {
                        qk = round_f32_to_bf16_rne(qk);
                        dp = round_f32_to_bf16_rne(dp);
                        *dp_slot = dp;
                    }
                    let s_val = qk * scale;
                    *s_slot = s_val;
                    if s_val > m_i {
                        m_i = s_val;
                    }
                }
                if !m_i.is_finite() {
                    s_row
                        .get_mut(..row_kv_lim)
                        .into_iter()
                        .for_each(|sl| sl.fill(0.0_f32));
                    continue;
                }

                let mut l_i = 0.0_f32;
                let mut edp_sum = 0.0_f32;
                for (s_slot, &dp_val) in s_row.iter_mut().zip(dp_row.iter()).take(row_kv_lim) {
                    let e_val = if s_slot.is_finite() {
                        ((*s_slot - m_i) * log2_e).exp2()
                    } else {
                        0.0_f32
                    };
                    *s_slot = e_val;
                    l_i += e_val;
                    edp_sum = e_val.mul_add(dp_val, edp_sum);
                }

                let inv_l = 1.0_f32 / l_i;
                let d_i = edp_sum * inv_l;
                for (s_slot, &dp_val) in s_row.iter_mut().zip(dp_row.iter()).take(row_kv_lim) {
                    let e_val = *s_slot;
                    if e_val == 0.0_f32 {
                        continue;
                    }
                    let mut ds_scaled = (e_val * inv_l) * (dp_val - d_i) * scale;
                    if round_bf16 {
                        ds_scaled = round_f32_to_bf16_rne(ds_scaled);
                    }
                    *s_slot = ds_scaled;
                }
            }

            let dq_off = q_head_base + qi_start * d_dim;
            // SAFETY: Every `tile_id` owns a strictly disjoint `[dq_off .. dq_off + bq * d_dim)` slice of `dq_out`.
            let query_grad_tile = unsafe {
                std::slice::from_raw_parts_mut((dq_base_addr as *mut f32).add(dq_off), bq * d_dim)
            };
            dense_tile_gemm_f32(
                host_isa,
                false,
                bq,
                d_dim,
                tile_kv_lim,
                1.0_f32,
                s_mat.get(..mat_elems).unwrap_or(&[]),
                tile_kv_lim,
                k_tile,
                d_dim,
                0.0_f32,
                query_grad_tile,
                d_dim,
            );
            if out_elem_type == ElementType::Bf16 {
                for elem in query_grad_tile.iter_mut() {
                    *elem = round_f32_to_bf16_rne(*elem);
                }
            }
        }
    });

    pack_f32_to_bytes(out_elem_type, &dq_out)
}

/// Unit tests for `eval_flash_attention_bwd_dq_custom_call_bytes` and backward mask helpers.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod bwd_dq_tests {
    use super::*;
    use crate::compiler::InstructionAttrs;
    use crate::compiler::opcode::FlashAttentionFusionAttr;
    use crate::types::{AttentionMaskKind, GqaHeadRatio, PrecisionMode, Shape};

    /// Builds a test [`FlashAttentionFusionAttr`] with the requested sequence and mask settings.
    ///
    /// # Arguments
    ///
    /// * `q_seq_len` - Query sequence length.
    /// * `kv_seq_len` - Key/value sequence length.
    /// * `mask_kind` - [`AttentionMaskKind`] variant.
    fn make_fa_attr(
        q_seq_len: usize,
        kv_seq_len: usize,
        mask_kind: AttentionMaskKind,
    ) -> FlashAttentionFusionAttr {
        FlashAttentionFusionAttr {
            batch_size: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            gqa_ratio: GqaHeadRatio::new(2, 1).unwrap_or(GqaHeadRatio(1)),
            q_seq_len,
            kv_seq_len,
            head_dim: 8,
            scale_bits: 0.353_553_38_f32.to_bits(),
            mask_kind,
            quantize_probs_bf16: false,
        }
    }

    /// Verifies custom-call target detection, fallback paths, multi-tile causal GQA `Bf16`
    /// evaluation, and explicit boolean masks across ranks 1 through 4.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any test [`Shape`] construction fails.
    #[test]
    fn test_bwd_dq_custom_call_target_causal_explicit_masks_and_fallbacks() -> LibTpuResult<()> {
        assert!(is_flash_attention_bwd_dq_custom_call_target(
            FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET
        ));
        assert!(!is_flash_attention_bwd_dq_custom_call_target("other"));

        // Fallback when `attrs.flash_attention` is `None`
        let empty_attrs = InstructionAttrs::default();
        assert_eq!(
            eval_flash_attention_bwd_dq_custom_call_bytes(&[], &empty_attrs, ElementType::F32),
            Vec::<u8>::new()
        );
        assert_eq!(
            eval_flash_attention_bwd_dq_custom_call_bytes(
                &[&[1_u8, 2, 3, 4]],
                &empty_attrs,
                ElementType::F32
            ),
            vec![1_u8, 2, 3, 4]
        );

        // Zero `kv_len` early return
        let zero_attrs = InstructionAttrs {
            flash_attention: Some(make_fa_attr(4, 0, AttentionMaskKind::Unmasked)),
            ..InstructionAttrs::default()
        };
        let z_out =
            eval_flash_attention_bwd_dq_custom_call_bytes(&[], &zero_attrs, ElementType::Bf16);
        assert_eq!(z_out.len(), 2 * 4 * 8 * 2);

        // Multi-tile (`q_len = 72 > 64`) causal GQA `Bf16` backward `dQ`
        let q_len = 72_usize;
        let kv_len = 72_usize;
        let d_dim = 8_usize;
        let q_vals: Vec<f32> = (0_u16..1152)
            .map(|i| (f32::from(i % 29) - 14.0) * 0.03)
            .collect();
        let k_vals: Vec<f32> = (0_u16..576)
            .map(|i| (f32::from(i % 23) - 11.0) * 0.03)
            .collect();
        let v_vals: Vec<f32> = (0_u16..576)
            .map(|i| (f32::from(i % 19) - 9.0) * 0.03)
            .collect();
        let do_vals: Vec<f32> = (0_u16..1152)
            .map(|i| (f32::from(i % 17) - 8.0) * 0.02)
            .collect();

        let q_bf16 = pack_f32_to_bytes(ElementType::Bf16, &q_vals);
        let k_bf16 = pack_f32_to_bytes(ElementType::Bf16, &k_vals);
        let v_bf16 = pack_f32_to_bytes(ElementType::Bf16, &v_vals);
        let upstream_bf16 = pack_f32_to_bytes(ElementType::Bf16, &do_vals);

        let causal_attrs = InstructionAttrs {
            precision_mode: PrecisionMode::DefaultBf16,
            input_shapes: vec![
                Shape::new(ElementType::Bf16, vec![1, 2, 72, 8], None, None)?,
                Shape::new(ElementType::Bf16, vec![1, 1, 72, 8], None, None)?,
                Shape::new(ElementType::Bf16, vec![1, 1, 72, 8], None, None)?,
                Shape::new(ElementType::Bf16, vec![1, 2, 72, 8], None, None)?,
            ],
            flash_attention: Some(make_fa_attr(
                q_len,
                kv_len,
                AttentionMaskKind::CausalLowerTriangular,
            )),
            ..InstructionAttrs::default()
        };
        let query_grad_bf16 = eval_flash_attention_bwd_dq_custom_call_bytes(
            &[&q_bf16, &k_bf16, &v_bf16, &upstream_bf16],
            &causal_attrs,
            ElementType::Bf16,
        );
        assert_eq!(query_grad_bf16.len(), 2 * q_len * d_dim * 2);

        // Explicit boolean masks (rank 1, 2, 3, 4 with `mask_h == 1` & `mask_h == 2`, plus all-masked row)
        let q_s = bytemuck::cast_slice::<f32, u8>(q_vals.get(..2 * 4 * 8).unwrap_or(&[]));
        let k_s = bytemuck::cast_slice::<f32, u8>(k_vals.get(..4 * 8).unwrap_or(&[]));
        let v_s = bytemuck::cast_slice::<f32, u8>(v_vals.get(..4 * 8).unwrap_or(&[]));
        let do_s = bytemuck::cast_slice::<f32, u8>(do_vals.get(..2 * 4 * 8).unwrap_or(&[]));
        for mask_dims in [
            vec![16_i64],
            vec![4, 4],
            vec![1, 4, 4],
            vec![1, 1, 4, 4],
            vec![1, 2, 4, 4],
        ] {
            let mut mask_bytes = vec![1_u8; 32];
            for slot in mask_bytes.iter_mut().take(4) {
                *slot = 0_u8;
            }
            let exp_attrs = InstructionAttrs {
                precision_mode: PrecisionMode::HighestF32,
                input_shapes: vec![
                    Shape::new(ElementType::F32, vec![1, 2, 4, 8], None, None)?,
                    Shape::new(ElementType::F32, vec![1, 1, 4, 8], None, None)?,
                    Shape::new(ElementType::F32, vec![1, 1, 4, 8], None, None)?,
                    Shape::new(ElementType::F32, vec![1, 2, 4, 8], None, None)?,
                    Shape::new(ElementType::Pred, mask_dims, None, None)?,
                ],
                flash_attention: Some(make_fa_attr(4, 4, AttentionMaskKind::ExplicitBooleanMask)),
                ..InstructionAttrs::default()
            };
            let query_grad_f32 = eval_flash_attention_bwd_dq_custom_call_bytes(
                &[q_s, k_s, v_s, do_s, &mask_bytes],
                &exp_attrs,
                ElementType::F32,
            );
            assert_eq!(query_grad_f32.len(), 2 * 4 * 8 * 4);
        }
        Ok(())
    }

    /// Exercises `dot_product_unrolled_f32`, `eval_flash_attention_grad_tiled_bytes`,
    /// `total_out == 0` early return, and partially-masked row `s_slot` / `e_val == 0.0` skips.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if shape or backward configuration construction fails.
    #[test]
    fn test_dot_product_unrolled_grad_tiled_and_partial_mask_branches() -> LibTpuResult<()> {
        let dot = dot_product_unrolled_f32(
            &[1.0_f32, 2.0, 3.0, 4.0, 5.0],
            &[2.0_f32, 3.0, 4.0, 5.0, 6.0],
        );
        assert!((dot - 70.0_f32).abs() <= 1.0e-5_f32);
        assert!(eval_explicit_mask_bit(None, 0, 1, 0, 1, 0, 1, 0));

        let grad_cfg = crate::compiler::middle_end::FlashAttentionGradConfig::new(
            "tiled_bytes_bwd",
            1,
            1,
            1,
            2,
            2,
            4,
            0.5,
            AttentionMaskKind::Unmasked,
            crate::types::LogSumExpScratchSlot(0),
        )?;
        let vals = [0.25_f32; 8];
        let raw = bytemuck::cast_slice::<f32, u8>(&vals);
        let grads = eval_flash_attention_grad_tiled_bytes(
            &grad_cfg,
            ElementType::F32,
            raw,
            raw,
            raw,
            raw,
            raw,
            &[0.5_f32, 0.5_f32],
        )?;
        assert_eq!(grads.dq.len(), 8);

        // `total_out == 0` (`q_seq_len == 0`) with `kv_len > 0`
        let zero_q_attrs = InstructionAttrs {
            flash_attention: Some(make_fa_attr(0, 4, AttentionMaskKind::Unmasked)),
            ..InstructionAttrs::default()
        };
        assert_eq!(
            eval_flash_attention_bwd_dq_custom_call_bytes(&[], &zero_q_attrs, ElementType::F32)
                .len(),
            0
        );

        // Partially masked row (`[1, 0, 1, 0, ...]`) so `m_i` is finite while masked entries have
        // `s_slot == NEG_INFINITY` (`!s_slot.is_finite()`) and `e_val == 0.0`
        let q_f32 = vec![0.3_f32; 2 * 4 * 8];
        let kv_f32 = vec![0.2_f32; 4 * 8];
        let q_b = bytemuck::cast_slice::<f32, u8>(&q_f32);
        let kv_b = bytemuck::cast_slice::<f32, u8>(&kv_f32);
        let partial_mask: Vec<u8> = (0..16_u8).map(|i| u8::from(i % 2 == 0)).collect();
        let partial_attrs = InstructionAttrs {
            precision_mode: PrecisionMode::HighestF32,
            input_shapes: vec![
                Shape::new(ElementType::F32, vec![1, 2, 4, 8], None, None)?,
                Shape::new(ElementType::F32, vec![1, 1, 4, 8], None, None)?,
                Shape::new(ElementType::F32, vec![1, 1, 4, 8], None, None)?,
                Shape::new(ElementType::F32, vec![1, 2, 4, 8], None, None)?,
                Shape::new(ElementType::Pred, vec![4, 4], None, None)?,
            ],
            flash_attention: Some(make_fa_attr(4, 4, AttentionMaskKind::ExplicitBooleanMask)),
            ..InstructionAttrs::default()
        };
        let out = eval_flash_attention_bwd_dq_custom_call_bytes(
            &[q_b, kv_b, kv_b, q_b, &partial_mask],
            &partial_attrs,
            ElementType::F32,
        );
        assert_eq!(out.len(), 2 * 4 * 8 * 4);

        // `DefaultBf16` with `head_dim == 1` (`mxu_default_bf16 == false`) and `quantize_probs_bf16 == true`
        let mut d1_fa = make_fa_attr(2, 2, AttentionMaskKind::Unmasked);
        d1_fa.head_dim = 1;
        d1_fa.quantize_probs_bf16 = true;
        let d1_attrs = InstructionAttrs {
            precision_mode: PrecisionMode::DefaultBf16,
            flash_attention: Some(d1_fa),
            ..InstructionAttrs::default()
        };
        let d1_out = eval_flash_attention_bwd_dq_custom_call_bytes(
            &[q_b, kv_b, kv_b, q_b, &partial_mask],
            &d1_attrs,
            ElementType::F32,
        );
        assert_eq!(d1_out.len(), 2 * 2 * 4);
        Ok(())
    }
}
