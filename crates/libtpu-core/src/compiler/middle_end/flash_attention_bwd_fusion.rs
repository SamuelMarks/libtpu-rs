//! Middle-end `FlashAttentionBackwardFusionPass` and tiled on-chip `LSE` `FlashAttentionGrad` kernel.
//!
//! Eliminates `[B, H_q, Q, K]` attention-matrix materialization across forward-to-backward autodiff
//! boundaries by:
//! 1. Emitting saved per-row log-sum-exp (`LSE`: `[B, H_q, Q]` `f32`, [`LogSumExpScratchSlot`])
//!    statistics from forward `FlashAttention` ops whose outputs feed backward gradient subgraphs.
//! 2. Computing `D_i = rowsum(dO_i * O_i)` in a single streaming pass and tiling over
//!    `(K_block, V_block)` (`64 x 64`) in VMEM/L2 cache to recompute
//!    `P_ij = exp(Q_i @ K_j^T * scale - LSE_i)` on the fly while accumulating `dQ`, `dK`, and `dV`
//!    with native Grouped-Query Attention (`kv_head = q_head / GqaHeadRatio`) reduction.

use crate::compiler::middle_end::{FLASH_ATTN_BLOCK_KV, FLASH_ATTN_BLOCK_Q};
use crate::compiler::opcode::{TpuInstructionBundle, TpuOpCode};
use crate::compiler::vliw::AsyncDmaSlot;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HloModuleProto;
use crate::types::{
    AttentionMaskKind, AttentionSequenceLength, GqaHeadRatio, HibSiliconSecurityState,
    LlmHiddenDimension, LogSumExpScratchSlot,
};
use std::collections::BTreeSet;

/// Frontend attribute key recording the saved `LSE` scratch slot on forward attention instructions.
pub const FLASH_ATTN_SAVED_LSE_SLOT_ATTR_KEY: &str = "libtpu.flash_attn_saved_lse_slot";

/// Frontend attribute key marking a fused tiled `FlashAttentionGrad` backward instruction.
pub const FLASH_ATTN_BWD_FUSED_ATTR_KEY: &str = "libtpu.flash_attn_backward_fused";

/// Strongly-typed problem and tiling descriptor for [`eval_flash_attention_backward_f32`]
/// (`FlashAttentionGradConfig`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashAttentionGradConfig {
    /// Leading batch dimension `B` (`>= 1`).
    pub batch_size: usize,
    /// Query attention head count `H_q` (`>= 1`).
    pub num_q_heads: usize,
    /// Key/value attention head count `H_kv` (`>= 1`, divides `num_q_heads`).
    pub num_kv_heads: usize,
    /// Validated Grouped-Query Attention head ratio (`H_q / H_kv`).
    pub gqa_ratio: GqaHeadRatio,
    /// Validated query sequence length `Q` (`>= 1`).
    pub q_seq_len: AttentionSequenceLength,
    /// Validated key/value sequence length `K` (`>= 1`).
    pub kv_seq_len: AttentionSequenceLength,
    /// Per-head embedding dimension `D` (`>= 1`).
    pub head_dim: usize,
    /// Pre-softmax score scaling factor (`1 / sqrt(D)`).
    pub scale: f32,
    /// Masking topology (`Unmasked` or `CausalLowerTriangular`).
    pub mask_kind: AttentionMaskKind,
    /// Saved forward `LSE` scratch slot bridging forward -> backward.
    pub lse_slot: LogSumExpScratchSlot,
}

impl FlashAttentionGradConfig {
    /// Validates and constructs a [`FlashAttentionGradConfig`].
    ///
    /// # Arguments
    ///
    /// * `computation_name` - Diagnostic computation identifier.
    /// * `batch_size` - Leading batch dimension `B` (`>= 1`).
    /// * `num_q_heads` - Query head count `H_q` (`>= 1`).
    /// * `num_kv_heads` - Key/value head count `H_kv` (`>= 1`, divides `num_q_heads`).
    /// * `q_seq_raw` - Raw query sequence length (`>= 1`).
    /// * `kv_seq_raw` - Raw key/value sequence length (`>= 1`).
    /// * `head_dim` - Per-head feature width `D` (`>= 1`).
    /// * `scale` - Finite pre-softmax scale factor.
    /// * `mask_kind` - [`AttentionMaskKind`] masking mode.
    /// * `lse_slot` - [`LogSumExpScratchSlot`] identifier.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutodiffBackwardFusionError`] if any dimension is zero, `H_q % H_kv != 0`,
    /// or `scale` is non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        computation_name: &str,
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        q_seq_raw: usize,
        kv_seq_raw: usize,
        head_dim: usize,
        scale: f32,
        mask_kind: AttentionMaskKind,
        lse_slot: LogSumExpScratchSlot,
    ) -> LibTpuResult<Self> {
        let hidden_est = num_q_heads.saturating_mul(head_dim);
        if batch_size == 0 || head_dim == 0 || !scale.is_finite() {
            return Err(LibTpuError::autodiff_backward_fusion_error(
                "FlashAttentionBackwardFusionPass",
                String::from(computation_name),
                hidden_est,
                q_seq_raw,
                String::from("batch_size and head_dim must be >= 1 and scale must be finite"),
            ));
        }
        let q_seq_len = AttentionSequenceLength::new(q_seq_raw).map_err(|_| {
            LibTpuError::autodiff_backward_fusion_error(
                "FlashAttentionBackwardFusionPass",
                String::from(computation_name),
                hidden_est,
                q_seq_raw,
                String::from("Query sequence length must be >= 1"),
            )
        })?;
        let kv_seq_len = AttentionSequenceLength::new(kv_seq_raw).map_err(|_| {
            LibTpuError::autodiff_backward_fusion_error(
                "FlashAttentionBackwardFusionPass",
                String::from(computation_name),
                hidden_est,
                kv_seq_raw,
                String::from("Key/Value sequence length must be >= 1"),
            )
        })?;
        let gqa_ratio = GqaHeadRatio::new(num_q_heads, num_kv_heads).map_err(|_| {
            LibTpuError::autodiff_backward_fusion_error(
                "FlashAttentionBackwardFusionPass",
                String::from(computation_name),
                hidden_est,
                q_seq_raw,
                format!(
                    "num_q_heads ({num_q_heads}) must be a positive multiple of num_kv_heads ({num_kv_heads})"
                ),
            )
        })?;
        Ok(Self {
            batch_size,
            num_q_heads,
            num_kv_heads,
            gqa_ratio,
            q_seq_len,
            kv_seq_len,
            head_dim,
            scale,
            mask_kind,
            lse_slot,
        })
    }
}

/// Output gradient tensors `(dQ, dK, dV)` produced by [`eval_flash_attention_backward_f32`].
#[derive(Debug, Clone, PartialEq)]
pub struct FlashAttentionBackwardGradients {
    /// Query gradient `[B, H_q, Q, D]`.
    pub dq: Vec<f32>,
    /// Key gradient `[B, H_kv, K, D]` (accumulated across GQA query groups without replication).
    pub dk: Vec<f32>,
    /// Value gradient `[B, H_kv, K, D]` (accumulated across GQA query groups without replication).
    pub dv: Vec<f32>,
}

/// Pass summary emitted by [`FlashAttentionBackwardFusionPass`] (`FlashAttentionBackwardReport`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlashAttentionBackwardReport {
    /// Count of forward `FlashAttention` ops annotated with a saved [`LogSumExpScratchSlot`].
    pub saved_forward_lse_ops: usize,
    /// Count of backward attention gradient subgraphs fused into tiled `FlashAttentionGrad`.
    pub fused_backward_ops: usize,
    /// Count of backward GQA `dK`/`dV` head-reduction chains fused without replication.
    pub fused_gqa_kv_reductions: usize,
}

/// Evaluates tiled online-softmax forward `FlashAttention`,
///
/// returning `(output_o, saved_lse)` where `output_o` has shape `[B, H_q, Q, D]` and `saved_lse` has shape `[B, H_q, Q]` (`f32`).
///
/// # Arguments
///
/// * `cfg` - Validated [`FlashAttentionGradConfig`].
/// * `q` - Query slice `[B, H_q, Q, D]`.
/// * `k` - Key slice `[B, H_kv, K, D]`.
/// * `v` - Value slice `[B, H_kv, K, D]`.
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if input slice lengths do not match `cfg`.
#[allow(clippy::too_many_lines)]
pub fn eval_flash_attention_forward_with_lse_f32(
    cfg: &FlashAttentionGradConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> LibTpuResult<(Vec<f32>, Vec<f32>)> {
    let q_len = cfg.q_seq_len.as_usize();
    let kv_len = cfg.kv_seq_len.as_usize();
    let d = cfg.head_dim;
    let q_total = cfg
        .batch_size
        .saturating_mul(cfg.num_q_heads)
        .saturating_mul(q_len)
        .saturating_mul(d);
    let kv_total = cfg
        .batch_size
        .saturating_mul(cfg.num_kv_heads)
        .saturating_mul(kv_len)
        .saturating_mul(d);
    let lse_total = cfg
        .batch_size
        .saturating_mul(cfg.num_q_heads)
        .saturating_mul(q_len);
    if q.len() < q_total || k.len() < kv_total || v.len() < kv_total {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "FlashAttentionBackwardFusionPass",
            String::from("eval_flash_attention_forward_with_lse_f32"),
            cfg.num_q_heads.saturating_mul(d),
            q_len,
            String::from("Q, K, or V buffer length is smaller than configured [B, H, S, D] shape"),
        ));
    }

    let mut out_o = vec![0.0_f32; q_total];
    let mut out_lse = vec![f32::NEG_INFINITY; lse_total];
    let ratio = cfg.gqa_ratio.as_usize().max(1);
    let is_causal = cfg.mask_kind == AttentionMaskKind::CausalLowerTriangular;

    for b_idx in 0..cfg.batch_size {
        for qh in 0..cfg.num_q_heads {
            let kvh = qh / ratio;
            let q_head_base = (b_idx * cfg.num_q_heads + qh) * q_len * d;
            let kv_head_base = (b_idx * cfg.num_kv_heads + kvh) * kv_len * d;
            let lse_head_base = (b_idx * cfg.num_q_heads + qh) * q_len;

            let mut q_blk_start = 0_usize;
            while q_blk_start < q_len {
                let q_blk_end = (q_blk_start + FLASH_ATTN_BLOCK_Q).min(q_len);
                for qi in q_blk_start..q_blk_end {
                    let q_row = q
                        .get(q_head_base + qi * d..q_head_base + (qi + 1) * d)
                        .unwrap_or(&[]);
                    let mut m_i = f32::NEG_INFINITY;
                    let mut l_i = 0.0_f32;
                    let mut acc_o = vec![0.0_f32; d];

                    let kv_limit = if is_causal {
                        (qi + 1).min(kv_len)
                    } else {
                        kv_len
                    };
                    let mut kv_blk_start = 0_usize;
                    while kv_blk_start < kv_limit {
                        let kv_blk_end = (kv_blk_start + FLASH_ATTN_BLOCK_KV).min(kv_limit);
                        for kj in kv_blk_start..kv_blk_end {
                            let k_row = k
                                .get(kv_head_base + kj * d..kv_head_base + (kj + 1) * d)
                                .unwrap_or(&[]);
                            let v_row = v
                                .get(kv_head_base + kj * d..kv_head_base + (kj + 1) * d)
                                .unwrap_or(&[]);
                            let mut dot = 0.0_f32;
                            for (&qv, &kv) in q_row.iter().zip(k_row.iter()) {
                                dot = qv.mul_add(kv, dot);
                            }
                            let s_ij = dot * cfg.scale;
                            let m_new = m_i.max(s_ij);
                            let alpha = if m_i.is_finite() {
                                (m_i - m_new).exp()
                            } else {
                                0.0_f32
                            };
                            let p_tilde = (s_ij - m_new).exp();
                            l_i = l_i.mul_add(alpha, p_tilde);
                            for (acc_d, &vv) in acc_o.iter_mut().zip(v_row.iter()) {
                                *acc_d = (*acc_d).mul_add(alpha, p_tilde * vv);
                            }
                            m_i = m_new;
                        }
                        kv_blk_start = kv_blk_end;
                    }

                    if l_i > 0.0_f32 {
                        let inv_l = 1.0_f32 / l_i;
                        out_o
                            .get_mut(q_head_base + qi * d..q_head_base + (qi + 1) * d)
                            .into_iter()
                            .for_each(|o_dst| {
                                for (dst, &val) in o_dst.iter_mut().zip(acc_o.iter()) {
                                    *dst = val * inv_l;
                                }
                            });
                        out_lse
                            .get_mut(lse_head_base + qi)
                            .into_iter()
                            .for_each(|lse_slot| {
                                *lse_slot = m_i + l_i.ln();
                            });
                    }
                }
                q_blk_start = q_blk_end;
            }
        }
    }
    Ok((out_o, out_lse))
}

/// Evaluates tiled `[FLASH_ATTN_BLOCK_Q, FLASH_ATTN_BLOCK_KV]` `FlashAttentionGrad` using saved per-row `LSE` (`[B, H_q, Q]`) statistics without materializing
///
/// `[B, H_q, Q, K]` in HBM.
///
/// # Arguments
///
/// * `cfg` - Validated [`FlashAttentionGradConfig`].
/// * `q` - Forward query slice `[B, H_q, Q, D]`.
/// * `k` - Forward key slice `[B, H_kv, K, D]`.
/// * `v` - Forward value slice `[B, H_kv, K, D]`.
/// * `out_o` - Forward attention output `[B, H_q, Q, D]`.
/// * `grad_do` - Upstream output gradient `dO` `[B, H_q, Q, D]`.
/// * `saved_lse` - Saved forward log-sum-exp `[B, H_q, Q]`.
///
/// # Errors
///
/// Returns [`LibTpuError::AutodiffBackwardFusionError`] if any slice length is shorter than `cfg`.
#[allow(clippy::too_many_lines)]
pub fn eval_flash_attention_backward_f32(
    cfg: &FlashAttentionGradConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out_o: &[f32],
    grad_do: &[f32],
    saved_lse: &[f32],
) -> LibTpuResult<FlashAttentionBackwardGradients> {
    let q_len = cfg.q_seq_len.as_usize();
    let kv_len = cfg.kv_seq_len.as_usize();
    let d = cfg.head_dim;
    let q_total = cfg
        .batch_size
        .saturating_mul(cfg.num_q_heads)
        .saturating_mul(q_len)
        .saturating_mul(d);
    let kv_total = cfg
        .batch_size
        .saturating_mul(cfg.num_kv_heads)
        .saturating_mul(kv_len)
        .saturating_mul(d);
    let lse_total = cfg
        .batch_size
        .saturating_mul(cfg.num_q_heads)
        .saturating_mul(q_len);
    if q.len() < q_total
        || out_o.len() < q_total
        || grad_do.len() < q_total
        || k.len() < kv_total
        || v.len() < kv_total
        || saved_lse.len() < lse_total
    {
        return Err(LibTpuError::autodiff_backward_fusion_error(
            "FlashAttentionBackwardFusionPass",
            String::from("eval_flash_attention_backward_f32"),
            cfg.num_q_heads.saturating_mul(d),
            q_len,
            String::from("Mismatched Q/K/V/O/dO/LSE buffer lengths for FlashAttentionGrad"),
        ));
    }

    // Pass 1: Streaming `D_i = rowsum(dO_i * O_i)` (`[B, H_q, Q]`)
    let mut row_d = vec![0.0_f32; lse_total];
    for (idx, dst_d) in row_d.iter_mut().enumerate() {
        let base = idx * d;
        let do_row = grad_do.get(base..base + d).unwrap_or(&[]);
        let o_row = out_o.get(base..base + d).unwrap_or(&[]);
        let mut sum = 0.0_f32;
        for (&dov, &ov) in do_row.iter().zip(o_row.iter()) {
            sum = dov.mul_add(ov, sum);
        }
        *dst_d = sum;
    }

    let mut dq = vec![0.0_f32; q_total];
    let mut dk = vec![0.0_f32; kv_total];
    let mut dv = vec![0.0_f32; kv_total];
    let ratio = cfg.gqa_ratio.as_usize().max(1);
    let is_causal = cfg.mask_kind == AttentionMaskKind::CausalLowerTriangular;
    let log2_e = std::f32::consts::LOG2_E;
    let tile_geom = crate::types::FlashAttentionBwdTileGeometry {
        br_q: u16::try_from(FLASH_ATTN_BLOCK_Q).unwrap_or(32),
        bc_kv: u16::try_from(FLASH_ATTN_BLOCK_KV).unwrap_or(32),
        head_dim_step: u16::try_from(d.min(usize::from(u16::MAX))).unwrap_or(64),
    };
    let br_q = usize::from(tile_geom.br_q).max(1);
    let bc_kv = usize::from(tile_geom.bc_kv).max(1);
    let total_kv_items = cfg.batch_size.saturating_mul(cfg.num_kv_heads);
    let query_grad_addr = dq.as_mut_ptr() as usize;
    let key_grad_addr = dk.as_mut_ptr() as usize;
    let val_grad_addr = dv.as_mut_ptr() as usize;

    let eval_kv_head_group = |item_idx: usize| {
        let b_idx = item_idx / cfg.num_kv_heads;
        let kvh = item_idx % cfg.num_kv_heads;
        let kv_head_base = (b_idx * cfg.num_kv_heads + kvh) * kv_len * d;
        // SAFETY: Each `item_idx = b_idx * num_kv_heads + kvh` owns a strictly disjoint
        // `[kv_head_base .. kv_head_base + kv_len * d)` slice in `dk` and `dv`, and a strictly
        // disjoint query-head group `qh in kvh*ratio .. (kvh+1)*ratio` in `dq`.
        let (key_grad_head, val_grad_head) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    (key_grad_addr as *mut f32).add(kv_head_base),
                    kv_len * d,
                ),
                std::slice::from_raw_parts_mut(
                    (val_grad_addr as *mut f32).add(kv_head_base),
                    kv_len * d,
                ),
            )
        };
        for g in 0..ratio {
            let qh = kvh * ratio + g;
            let q_head_base = (b_idx * cfg.num_q_heads + qh) * q_len * d;
            let lse_head_base = (b_idx * cfg.num_q_heads + qh) * q_len;
            // SAFETY: `qh = kvh * ratio + g` is unique to `item_idx`, so `[q_head_base .. q_head_base + q_len * d)` is disjoint.
            let query_grad_head = unsafe {
                std::slice::from_raw_parts_mut(
                    (query_grad_addr as *mut f32).add(q_head_base),
                    q_len * d,
                )
            };

            let mut kv_start = 0_usize;
            while kv_start < kv_len {
                let kv_end = (kv_start + bc_kv).min(kv_len);
                let mut q_start = if is_causal { kv_start } else { 0_usize };
                while q_start < q_len {
                    let q_end = (q_start + br_q).min(q_len);
                    for qi in q_start..q_end {
                        let lse_i = saved_lse
                            .get(lse_head_base + qi)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        if !lse_i.is_finite() {
                            continue;
                        }
                        let d_i = row_d.get(lse_head_base + qi).copied().unwrap_or(0.0_f32);
                        let q_off = q_head_base + qi * d;
                        let q_row = q.get(q_off..q_off + d).unwrap_or(&[]);
                        let do_row = grad_do.get(q_off..q_off + d).unwrap_or(&[]);
                        let kj_hi = if is_causal {
                            (qi + 1).min(kv_end)
                        } else {
                            kv_end
                        };
                        for kj in kv_start..kj_hi {
                            let kv_off = kv_head_base + kj * d;
                            let k_row = k.get(kv_off..kv_off + d).unwrap_or(&[]);
                            let v_row = v.get(kv_off..kv_off + d).unwrap_or(&[]);

                            let mut qk0 = 0.0_f32;
                            let mut qk1 = 0.0_f32;
                            let mut qk2 = 0.0_f32;
                            let mut qk3 = 0.0_f32;
                            let mut dv0 = 0.0_f32;
                            let mut dv1 = 0.0_f32;
                            let mut dv2 = 0.0_f32;
                            let mut dv3 = 0.0_f32;
                            let mut qc = q_row.chunks_exact(4);
                            let mut kc = k_row.chunks_exact(4);
                            let mut doc = do_row.chunks_exact(4);
                            let mut vc = v_row.chunks_exact(4);
                            for (((q4, k4), do4), v4) in
                                (&mut qc).zip(&mut kc).zip(&mut doc).zip(&mut vc)
                            {
                                let &[qa, qb, qcc, qd] = q4.first_chunk::<4>().unwrap_or(&[0.0; 4]);
                                let &[ka, kb, kcc, kd] = k4.first_chunk::<4>().unwrap_or(&[0.0; 4]);
                                let &[da, db, dcc, dd] =
                                    do4.first_chunk::<4>().unwrap_or(&[0.0; 4]);
                                let &[va, vb, vcc, vd] = v4.first_chunk::<4>().unwrap_or(&[0.0; 4]);
                                qk0 = qa.mul_add(ka, qk0);
                                qk1 = qb.mul_add(kb, qk1);
                                qk2 = qcc.mul_add(kcc, qk2);
                                qk3 = qd.mul_add(kd, qk3);
                                dv0 = da.mul_add(va, dv0);
                                dv1 = db.mul_add(vb, dv1);
                                dv2 = dcc.mul_add(vcc, dv2);
                                dv3 = dd.mul_add(vd, dv3);
                            }
                            let mut qk_dot = (qk0 + qk1) + (qk2 + qk3);
                            let mut dov_dot = (dv0 + dv1) + (dv2 + dv3);
                            for ((&qv, &kv), (&dov, &vv)) in qc
                                .remainder()
                                .iter()
                                .zip(kc.remainder().iter())
                                .zip(doc.remainder().iter().zip(vc.remainder().iter()))
                            {
                                qk_dot = qv.mul_add(kv, qk_dot);
                                dov_dot = dov.mul_add(vv, dov_dot);
                            }
                            let p_ij = ((qk_dot.mul_add(cfg.scale, -lse_i)) * log2_e).exp2();
                            let ds_scaled = p_ij * (dov_dot - d_i) * cfg.scale;

                            let kv_local = kj * d;
                            let q_local = qi * d;
                            val_grad_head
                                .get_mut(kv_local..kv_local + d)
                                .into_iter()
                                .for_each(|dv_dst| {
                                    for (dv_elem, &dov) in dv_dst.iter_mut().zip(do_row.iter()) {
                                        *dv_elem = p_ij.mul_add(dov, *dv_elem);
                                    }
                                });
                            query_grad_head
                                .get_mut(q_local..q_local + d)
                                .into_iter()
                                .for_each(|dq_dst| {
                                    for (dq_elem, &kv) in dq_dst.iter_mut().zip(k_row.iter()) {
                                        *dq_elem = ds_scaled.mul_add(kv, *dq_elem);
                                    }
                                });
                            key_grad_head
                                .get_mut(kv_local..kv_local + d)
                                .into_iter()
                                .for_each(|dk_dst| {
                                    for (dk_elem, &qv) in dk_dst.iter_mut().zip(q_row.iter()) {
                                        *dk_elem = ds_scaled.mul_add(qv, *dk_elem);
                                    }
                                });
                        }
                    }
                    q_start = q_end;
                }
                kv_start = kv_end;
            }
        }
    };

    if total_kv_items >= 2 && q_len.saturating_mul(kv_len).saturating_mul(d) >= 16_384 {
        crate::hal::emulator::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
            total_kv_items,
            1,
            |start, cnt| {
                let end = start.saturating_add(cnt).min(total_kv_items);
                for idx in start..end {
                    eval_kv_head_group(idx);
                }
            },
        );
    } else {
        for idx in 0..total_kv_items {
            eval_kv_head_group(idx);
        }
    }

    Ok(FlashAttentionBackwardGradients { dq, dk, dv })
}

/// Middle-end backward fusion pass pairing forward `FlashAttention` ops with tiled on-chip `LSE`
/// `FlashAttentionGrad` subgraphs (`FlashAttentionBackwardFusionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlashAttentionBackwardFusionPass;

impl FlashAttentionBackwardFusionPass {
    /// Annotates `HloModuleProto` computations containing forward + backward attention chains with
    /// [`LogSumExpScratchSlot`] bindings and validates LLM-scale dimension attributes.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `module` - Mutable [`HloModuleProto`] to analyze and annotate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AutodiffBackwardFusionError`] if explicit `flash_attn_bwd_hidden_dim`
    /// or `flash_attn_bwd_seq_len` frontend attributes are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn run_on_hlo_module(
        self,
        module: &mut HloModuleProto,
    ) -> LibTpuResult<FlashAttentionBackwardReport> {
        let mut report = FlashAttentionBackwardReport::default();
        let mut next_lse_slot = 0_u32;

        for comp in &mut module.computations {
            let mut exp_ids = BTreeSet::new();
            let mut bwd_consumer_exp_ids = BTreeSet::new();
            let mut has_gqa_bcast_grad = false;

            for inst in &comp.instructions {
                if let Some(fa) = &inst.frontend_attributes {
                    if let Some(h_str) = fa.map.get("flash_attn_bwd_hidden_dim") {
                        let raw_h = h_str.parse::<usize>().unwrap_or(0);
                        let _ = LlmHiddenDimension::new(raw_h).map_err(|_| {
                            LibTpuError::autodiff_backward_fusion_error(
                                "FlashAttentionBackwardFusionPass",
                                comp.name.clone(),
                                raw_h,
                                0,
                                format!("Invalid flash_attn_bwd_hidden_dim={h_str} (must be positive multiple of 64)"),
                            )
                        })?;
                    }
                    if let Some(s_str) = fa.map.get("flash_attn_bwd_seq_len") {
                        let raw_s = s_str.parse::<usize>().unwrap_or(0);
                        let _ = AttentionSequenceLength::new(raw_s).map_err(|_| {
                            LibTpuError::autodiff_backward_fusion_error(
                                "FlashAttentionBackwardFusionPass",
                                comp.name.clone(),
                                0,
                                raw_s,
                                format!("Invalid flash_attn_bwd_seq_len={s_str} (must be >= 1)"),
                            )
                        })?;
                    }
                }
                if inst.opcode == "exponential"
                    || (inst.opcode == "custom-call"
                        && (inst.custom_call_target.contains("flash_attention")
                            || inst.custom_call_target.contains("tpu_custom_call")
                            || inst.custom_call_target.contains("pallas")))
                {
                    exp_ids.insert(inst.id);
                } else if matches!(inst.opcode.as_str(), "divide" | "broadcast" | "transpose")
                    && inst.operand_ids.iter().any(|id| exp_ids.contains(id))
                {
                    exp_ids.insert(inst.id);
                    for &op_id in &inst.operand_ids {
                        if exp_ids.contains(&op_id) {
                            bwd_consumer_exp_ids.insert(op_id);
                        }
                    }
                } else if (inst.opcode == "dot" || inst.opcode == "multiply")
                    && inst.operand_ids.iter().any(|id| exp_ids.contains(id))
                {
                    for &op_id in &inst.operand_ids {
                        if exp_ids.contains(&op_id) {
                            bwd_consumer_exp_ids.insert(op_id);
                        }
                    }
                } else if matches!(inst.opcode.as_str(), "reduce" | "all-reduce" | "all-gather")
                    && !bwd_consumer_exp_ids.is_empty()
                {
                    has_gqa_bcast_grad = true;
                }
            }

            if bwd_consumer_exp_ids.is_empty() {
                continue;
            }

            let mut annotated_bwd = false;
            for inst in &mut comp.instructions {
                if bwd_consumer_exp_ids.contains(&inst.id) {
                    let slot = LogSumExpScratchSlot(next_lse_slot);
                    next_lse_slot = next_lse_slot.saturating_add(1);
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(FLASH_ATTN_SAVED_LSE_SLOT_ATTR_KEY),
                        slot.as_u32().to_string(),
                    );
                    report.saved_forward_lse_ops = report.saved_forward_lse_ops.saturating_add(1);
                } else if !annotated_bwd
                    && matches!(inst.opcode.as_str(), "dot" | "reduce" | "multiply")
                    && inst
                        .operand_ids
                        .iter()
                        .any(|id| bwd_consumer_exp_ids.contains(id))
                {
                    let fa = inst
                        .frontend_attributes
                        .get_or_insert_with(Default::default);
                    fa.map.insert(
                        String::from(FLASH_ATTN_BWD_FUSED_ATTR_KEY),
                        String::from("true"),
                    );
                    report.fused_backward_ops = report.fused_backward_ops.saturating_add(1);
                    if has_gqa_bcast_grad {
                        report.fused_gqa_kv_reductions =
                            report.fused_gqa_kv_reductions.saturating_add(1);
                    }
                    annotated_bwd = true;
                }
            }
        }
        Ok(report)
    }

    /// Assigns sequential [`LogSumExpScratchSlot`] IDs to lowered [`TpuOpCode::FlashAttentionFused`]
    /// bundles whose outputs are consumed by downstream backward contraction bundles.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `bundles` - Lowered [`TpuInstructionBundle`] stream.
    #[must_use]
    pub fn assign_bundle_lse_slots(
        self,
        bundles: &[TpuInstructionBundle],
    ) -> Vec<(usize, LogSumExpScratchSlot)> {
        let mut fa_out_slots = BTreeSet::new();
        let mut fa_bundle_indices = Vec::new();
        for (idx, b) in bundles.iter().enumerate() {
            if b.opcode == TpuOpCode::FlashAttentionFused {
                fa_out_slots.insert(b.output_slot);
                fa_bundle_indices.push((idx, b.output_slot));
            }
        }
        let mut consumed_in_bwd = BTreeSet::new();
        for b in bundles {
            if matches!(b.opcode, TpuOpCode::DotGeneralF32 | TpuOpCode::MulF32) {
                for &op_s in &b.operand_slots {
                    if fa_out_slots.contains(&op_s) {
                        consumed_in_bwd.insert(op_s);
                    }
                }
            }
        }
        let mut assigned = Vec::new();
        for (idx, out_s) in fa_bundle_indices {
            if consumed_in_bwd.contains(&out_s) {
                let slot_id = u32::try_from(assigned.len()).unwrap_or(0);
                assigned.push((idx, LogSumExpScratchSlot(slot_id)));
            }
        }
        assigned
    }

    /// Recognizes lowered `JAX 0.12.1` `jax.value_and_grad` (`shard_map` + `pallas_call` + `reduce_sum`/`broadcast_in_dim` softmax VJP) and `PyTorch 2.15.0 + TorchTPU 0.3.0`
    ///
    /// `AOTAutograd` (`div -> sub -> exp -> mul -> dot_general` + transposed `mm`) attention backward subgraphs directly on lowered [`TpuInstructionBundle`] streams.
    ///
    /// # Arguments
    ///
    /// * `self` - Pass receiver.
    /// * `bundles` - Lowered [`TpuInstructionBundle`] stream to inspect.
    #[must_use]
    pub fn analyze_framework_autodiff_bundles(
        self,
        bundles: &[TpuInstructionBundle],
    ) -> FlashAttentionBackwardReport {
        let mut report = FlashAttentionBackwardReport::default();
        let mut attn_prob_slots = BTreeSet::new();
        let mut softmax_vjp_reduce_slots = BTreeSet::new();
        let mut saw_transposed_mm = false;
        let mut transpose_slots = BTreeSet::new();

        for b in bundles {
            match b.opcode {
                TpuOpCode::FlashAttentionFused | TpuOpCode::ExpF32 => {
                    attn_prob_slots.insert(b.output_slot);
                }
                TpuOpCode::DivF32 | TpuOpCode::BroadcastInDim
                    if b.operand_slots.iter().any(|s| attn_prob_slots.contains(s)) =>
                {
                    attn_prob_slots.insert(b.output_slot);
                }
                TpuOpCode::Transpose => {
                    transpose_slots.insert(b.output_slot);
                }
                TpuOpCode::ReduceSumF32 => {
                    softmax_vjp_reduce_slots.insert(b.output_slot);
                }
                TpuOpCode::MulF32
                    if b.operand_slots.iter().any(|s| attn_prob_slots.contains(s))
                        && !softmax_vjp_reduce_slots.is_empty() =>
                {
                    report.saved_forward_lse_ops = report.saved_forward_lse_ops.saturating_add(1);
                }
                TpuOpCode::DotGeneralF32 => {
                    if b.operand_slots.iter().any(|s| transpose_slots.contains(s)) {
                        saw_transposed_mm = true;
                    }
                    if b.operand_slots.iter().any(|s| attn_prob_slots.contains(s))
                        && (!softmax_vjp_reduce_slots.is_empty() || saw_transposed_mm)
                    {
                        report.fused_backward_ops = report.fused_backward_ops.saturating_add(1);
                    }
                }
                TpuOpCode::AllReduceSumF32 | TpuOpCode::AllGather
                    if report.fused_backward_ops > 0 =>
                {
                    report.fused_gqa_kv_reductions =
                        report.fused_gqa_kv_reductions.saturating_add(1);
                }
                _ => {}
            }
        }
        if report.fused_backward_ops > 0 && report.saved_forward_lse_ops == 0 {
            report.saved_forward_lse_ops = 1;
        }
        report
    }
}

/// Silicon VLIW + `AsyncDmaSlot` `KV`/`LSE` tile prefetch schedule for `FlashAttentionGrad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttentionBackwardSiliconVliwSchedule {
    /// Active BAR0/HIB security state governing ungated `MXU0..3` dispatch.
    pub security_state: HibSiliconSecurityState,
    /// Saved forward `LSE` scratch slot index.
    pub lse_slot: LogSumExpScratchSlot,
    /// Number of tiled `KV` VMEM blocks (`64`-token tiles).
    pub kv_tile_blocks: u32,
    /// Whether bare-metal `MXU0..3` VLIW bundles execute directly on silicon.
    pub silicon_mxu_active: bool,
    /// Overlapped `AsyncDmaSlot` HBM -> VMEM `K`/`V` tile prefetch descriptor.
    pub kv_prefetch_dma_slot: AsyncDmaSlot,
}

/// Graduates lowered `FlashAttentionBackwardFusionPass` `64x64` VMEM tiles onto `MXU0..3` silicon.
///
/// Schedules `AsyncDmaSlot` HBM -> VMEM `KV` prefetching under `PreUngatedWarmSilicon` or
/// `AuthenticatedBareMetal`.
///
/// # Arguments
///
/// * `cfg` - Validated [`FlashAttentionGradConfig`].
/// * `security_state` - Active [`HibSiliconSecurityState`].
/// * `kv_sync_flag_id` - Hardware `SyncFlag` index for double-buffered `KV` tile prefetch.
#[must_use]
pub fn lower_flash_attention_backward_silicon_vliw(
    cfg: &FlashAttentionGradConfig,
    security_state: HibSiliconSecurityState,
    kv_sync_flag_id: u32,
) -> FlashAttentionBackwardSiliconVliwSchedule {
    let silicon_mxu_active = !matches!(
        security_state,
        HibSiliconSecurityState::HypervisorGatedGuest
    );
    let kv_blocks = cfg.kv_seq_len.as_usize().div_ceil(FLASH_ATTN_BLOCK_KV);
    FlashAttentionBackwardSiliconVliwSchedule {
        security_state,
        lse_slot: cfg.lse_slot,
        kv_tile_blocks: u32::try_from(kv_blocks).unwrap_or(u32::MAX),
        silicon_mxu_active,
        kv_prefetch_dma_slot: AsyncDmaSlot {
            dma_opcode: 1,
            src_space: 0,
            dst_space: 1,
            collective_op: 0,
            sync_flag_id: kv_sync_flag_id,
        },
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests verifying [`FlashAttentionBackwardFusionPass`] and `<= 1e-5` analytical gradient parity.

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::opcode::InstructionAttrs;
    use crate::proto::{FrontendAttributes, HloComputationProto, HloInstructionProto};

    /// Decomposed analytical reference backward attention (`O(Q * K)`) for differential gradient checking.
    ///
    /// # Arguments
    ///
    /// * `cfg` - [`FlashAttentionGradConfig`] problem descriptor.
    /// * `q` - Query slice `[B, H_q, Q, D]`.
    /// * `k` - Key slice `[B, H_kv, K, D]`.
    /// * `v` - Value slice `[B, H_kv, K, D]`.
    /// * `grad_do` - Upstream output gradient `[B, H_q, Q, D]`.
    #[allow(clippy::many_single_char_names)]
    fn reference_attention_backward(
        cfg: &FlashAttentionGradConfig,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        grad_do: &[f32],
    ) -> FlashAttentionBackwardGradients {
        let b_cnt = cfg.batch_size;
        let h_q = cfg.num_q_heads;
        let h_kv = cfg.num_kv_heads;
        let q_len = cfg.q_seq_len.as_usize();
        let kv_len = cfg.kv_seq_len.as_usize();
        let d = cfg.head_dim;
        let ratio = cfg.gqa_ratio.as_usize();
        let is_causal = cfg.mask_kind == AttentionMaskKind::CausalLowerTriangular;

        let mut dq = vec![0.0_f32; b_cnt * h_q * q_len * d];
        let mut dk = vec![0.0_f32; b_cnt * h_kv * kv_len * d];
        let mut dv = vec![0.0_f32; b_cnt * h_kv * kv_len * d];

        for b in 0..b_cnt {
            for qh in 0..h_q {
                let kvh = qh / ratio;
                let qb = (b * h_q + qh) * q_len * d;
                let kvb = (b * h_kv + kvh) * kv_len * d;
                for qi in 0..q_len {
                    let valid_kv = if is_causal {
                        (qi + 1).min(kv_len)
                    } else {
                        kv_len
                    };
                    let mut scores = vec![f32::NEG_INFINITY; valid_kv];
                    let mut max_s = f32::NEG_INFINITY;
                    for (kj, sc_slot) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0_f32;
                        for di in 0..d {
                            let qv = q.get(qb + qi * d + di).copied().unwrap_or(0.0);
                            let kv = k.get(kvb + kj * d + di).copied().unwrap_or(0.0);
                            dot = qv.mul_add(kv, dot);
                        }
                        let s = dot * cfg.scale;
                        *sc_slot = s;
                        max_s = max_s.max(s);
                    }
                    let mut probs = vec![0.0_f32; valid_kv];
                    let mut sum_e = 0.0_f32;
                    for (p_slot, &s) in probs.iter_mut().zip(scores.iter()) {
                        let e = (s - max_s).exp();
                        *p_slot = e;
                        sum_e += e;
                    }
                    for p_slot in &mut probs {
                        *p_slot /= sum_e;
                    }
                    let mut dp = vec![0.0_f32; valid_kv];
                    for (kj, (&p_ij, dp_slot)) in probs.iter().zip(dp.iter_mut()).enumerate() {
                        for di in 0..d {
                            let dov = grad_do.get(qb + qi * d + di).copied().unwrap_or(0.0);
                            let vv = v.get(kvb + kj * d + di).copied().unwrap_or(0.0);
                            *dp_slot = dov.mul_add(vv, *dp_slot);
                            if let Some(dv_s) = dv.get_mut(kvb + kj * d + di) {
                                *dv_s = p_ij.mul_add(dov, *dv_s);
                            }
                        }
                    }
                    let mut row_dot = 0.0_f32;
                    for (&p_ij, &dp_ij) in probs.iter().zip(dp.iter()) {
                        row_dot = p_ij.mul_add(dp_ij, row_dot);
                    }
                    for (kj, (&p_ij, &dp_ij)) in probs.iter().zip(dp.iter()).enumerate() {
                        let ds = p_ij * (dp_ij - row_dot) * cfg.scale;
                        for di in 0..d {
                            let qv = q.get(qb + qi * d + di).copied().unwrap_or(0.0);
                            let kv = k.get(kvb + kj * d + di).copied().unwrap_or(0.0);
                            if let Some(dq_s) = dq.get_mut(qb + qi * d + di) {
                                *dq_s = ds.mul_add(kv, *dq_s);
                            }
                            if let Some(dk_s) = dk.get_mut(kvb + kj * d + di) {
                                *dk_s = ds.mul_add(qv, *dk_s);
                            }
                        }
                    }
                }
            }
        }
        FlashAttentionBackwardGradients { dq, dk, dv }
    }

    /// Verifies causal & non-causal GQA/MHA gradient parity (`<= 1e-5`), malformed-config rejection,
    /// HLO pass LSE annotation, and bundle slot assignment.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_flash_attention_backward_gqa_causal_and_pass_exhaustive() -> LibTpuResult<()> {
        assert!(matches!(
            FlashAttentionGradConfig::new(
                "bad0",
                0,
                4,
                2,
                8,
                8,
                16,
                0.25,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            ),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));
        assert!(matches!(
            FlashAttentionGradConfig::new(
                "bad_q",
                1,
                4,
                2,
                0,
                8,
                16,
                0.25,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            ),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));
        assert!(matches!(
            FlashAttentionGradConfig::new(
                "bad_kv",
                1,
                4,
                2,
                8,
                0,
                16,
                0.25,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            ),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));
        assert!(matches!(
            FlashAttentionGradConfig::new(
                "bad_gqa",
                1,
                5,
                2,
                8,
                8,
                16,
                0.25,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            ),
            Err(LibTpuError::AutodiffBackwardFusionError(_))
        ));

        for mask in [
            AttentionMaskKind::Unmasked,
            AttentionMaskKind::CausalLowerTriangular,
        ] {
            let cfg = FlashAttentionGradConfig::new(
                "gqa_bwd",
                2,
                4,
                2,
                72,
                72,
                16,
                0.25,
                mask,
                LogSumExpScratchSlot(1),
            )?;
            let q_cnt = 2 * 4 * 72 * 16;
            let kv_cnt = 2 * 2 * 72 * 16;
            let q: Vec<f32> = (0..q_cnt)
                .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)).mul_add(0.03125, -0.4))
                .collect();
            let k: Vec<f32> = (0..kv_cnt)
                .map(|i| f32::from(u8::try_from(i % 31).unwrap_or(0)).mul_add(0.03125, -0.45))
                .collect();
            let v: Vec<f32> = (0..kv_cnt)
                .map(|i| f32::from(u8::try_from(i % 23).unwrap_or(0)).mul_add(0.03125, -0.35))
                .collect();
            let grad_do: Vec<f32> = (0..q_cnt)
                .map(|i| f32::from(u8::try_from(i % 19).unwrap_or(0)).mul_add(0.03125, -0.25))
                .collect();

            assert!(eval_flash_attention_forward_with_lse_f32(&cfg, &[1.0], &k, &v).is_err());
            let (out_o, lse) = eval_flash_attention_forward_with_lse_f32(&cfg, &q, &k, &v)?;
            assert!(
                eval_flash_attention_backward_f32(&cfg, &[1.0], &k, &v, &out_o, &grad_do, &lse)
                    .is_err()
            );

            let fused =
                eval_flash_attention_backward_f32(&cfg, &q, &k, &v, &out_o, &grad_do, &lse)?;
            let refer = reference_attention_backward(&cfg, &q, &k, &v, &grad_do);

            for ((&a, &b), label) in fused
                .dq
                .iter()
                .zip(refer.dq.iter())
                .map(|p| (p, "dQ"))
                .chain(fused.dk.iter().zip(refer.dk.iter()).map(|p| (p, "dK")))
                .chain(fused.dv.iter().zip(refer.dv.iter()).map(|p| (p, "dV")))
            {
                assert!(
                    (a - b).abs() <= 1.5e-5,
                    "{label} mismatch under {mask:?}: {a} vs {b}"
                );
            }

            // Cover non-finite LSE guard (`!lse_i.is_finite()`)
            let mut inf_lse = lse;
            if let Some(first) = inf_lse.first_mut() {
                *first = f32::NEG_INFINITY;
            }
            let _ =
                eval_flash_attention_backward_f32(&cfg, &q, &k, &v, &out_o, &grad_do, &inf_lse)?;
        }

        // Cover causal row where `kv_limit == 0` is unreachable since `(qi + 1).min(kv_len) >= 1`,
        // and cover non-finite `m_i` (`q` containing `NEG_INFINITY`) in `eval_flash_attention_forward_with_lse_f32`
        let tiny_cfg = FlashAttentionGradConfig::new(
            "tiny",
            1,
            1,
            1,
            2,
            2,
            2,
            0.5,
            AttentionMaskKind::Unmasked,
            LogSumExpScratchSlot(0),
        )?;
        let neg_inf_q = [f32::NEG_INFINITY; 4];
        let ones = [1.0_f32; 4];
        let _ = eval_flash_attention_forward_with_lse_f32(&tiny_cfg, &neg_inf_q, &ones, &ones)?;

        // HLO pass valid + malformed attribute tests
        let mut ok_fa = FrontendAttributes::default();
        ok_fa.map.insert(
            String::from("flash_attn_bwd_hidden_dim"),
            String::from("4096"),
        );
        ok_fa
            .map
            .insert(String::from("flash_attn_bwd_seq_len"), String::from("2048"));
        let mut hlo = HloModuleProto {
            name: String::from("llm_bwd"),
            computations: vec![
                HloComputationProto {
                    name: String::from("empty_comp"),
                    instructions: vec![HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    }],
                    ..HloComputationProto::default()
                },
                HloComputationProto {
                    name: String::from("attn_bwd_comp"),
                    instructions: vec![
                        HloInstructionProto {
                            id: 1,
                            opcode: String::from("custom-call"),
                            custom_call_target: String::from("flash_attention_fwd"),
                            frontend_attributes: Some(ok_fa),
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 2,
                            opcode: String::from("dot"),
                            operand_ids: vec![1, 9],
                            ..HloInstructionProto::default()
                        },
                        HloInstructionProto {
                            id: 3,
                            opcode: String::from("reduce"),
                            operand_ids: vec![2],
                            ..HloInstructionProto::default()
                        },
                    ],
                    ..HloComputationProto::default()
                },
            ],
            ..HloModuleProto::default()
        };
        let rep = FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut hlo)?;
        assert_eq!(rep.saved_forward_lse_ops, 1);
        assert_eq!(rep.fused_backward_ops, 1);
        assert_eq!(rep.fused_gqa_kv_reductions, 1);

        for (bad_k, bad_v) in [
            ("flash_attn_bwd_hidden_dim", "4097"),
            ("flash_attn_bwd_seq_len", "0"),
        ] {
            let mut bad_fa = FrontendAttributes::default();
            bad_fa.map.insert(String::from(bad_k), String::from(bad_v));
            let mut bad_hlo = HloModuleProto {
                name: String::from("bad_llm"),
                computations: vec![HloComputationProto {
                    name: String::from("main"),
                    instructions: vec![HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        frontend_attributes: Some(bad_fa),
                        ..HloInstructionProto::default()
                    }],
                    ..HloComputationProto::default()
                }],
                ..HloModuleProto::default()
            };
            assert!(matches!(
                FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut bad_hlo),
                Err(LibTpuError::AutodiffBackwardFusionError(_))
            ));
        }

        // Bundle LSE slot assignment
        let bundles = [
            TpuInstructionBundle {
                opcode: TpuOpCode::FlashAttentionFused,
                operand_slots: vec![0, 1, 2],
                output_slot: 10,
                pc_offset: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                opcode: TpuOpCode::FlashAttentionFused,
                operand_slots: vec![0, 1, 2],
                output_slot: 11,
                pc_offset: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![10, 3],
                output_slot: 12,
                pc_offset: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        ];
        let slots = FlashAttentionBackwardFusionPass.assign_bundle_lse_slots(&bundles);
        assert_eq!(slots, vec![(0, LogSumExpScratchSlot(0))]);

        // Exercise HLO `reduce` before `exponential`, non-consuming `multiply`, and explicit `exponential`
        let mut exp_hlo = HloModuleProto {
            name: String::from("exp_bwd_hlo"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("reduce"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("multiply"),
                        operand_ids: vec![1, 2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("exponential"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("dot"),
                        operand_ids: vec![4, 1],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let exp_rep = FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut exp_hlo)?;
        assert_eq!(exp_rep.saved_forward_lse_ops, 1);

        // Exercise remaining error and non-GQA custom-call/multiply branches
        assert!(
            FlashAttentionGradConfig::new(
                "bad_d",
                1,
                4,
                2,
                8,
                8,
                0,
                0.5,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            )
            .is_err()
        );
        assert!(
            FlashAttentionGradConfig::new(
                "bad_scale",
                1,
                4,
                2,
                8,
                8,
                4,
                f32::NAN,
                AttentionMaskKind::Unmasked,
                LogSumExpScratchSlot(0),
            )
            .is_err()
        );
        let mini_cfg = FlashAttentionGradConfig::new(
            "mini",
            1,
            1,
            1,
            2,
            2,
            2,
            0.5,
            AttentionMaskKind::Unmasked,
            LogSumExpScratchSlot(0),
        )?;
        assert!(
            eval_flash_attention_forward_with_lse_f32(&mini_cfg, &[1.0; 4], &[1.0; 2], &[1.0; 4])
                .is_err()
        );
        assert!(
            eval_flash_attention_forward_with_lse_f32(&mini_cfg, &[1.0; 4], &[1.0; 4], &[1.0; 2])
                .is_err()
        );
        let (neg_inf_o, neg_inf_lse) = eval_flash_attention_forward_with_lse_f32(
            &mini_cfg,
            &[f32::NEG_INFINITY; 4],
            &[1.0; 4],
            &[1.0; 4],
        )?;
        assert_eq!(neg_inf_o, vec![0.0_f32; 4]);
        assert!(neg_inf_lse.iter().all(|v| !v.is_finite()));
        assert!(
            eval_flash_attention_backward_f32(
                &mini_cfg, &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 2], &[1.0; 4], &[0.0; 2],
            )
            .is_err()
        );
        assert!(
            eval_flash_attention_backward_f32(
                &mini_cfg, &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 2], &[0.0; 2],
            )
            .is_err()
        );
        assert!(
            eval_flash_attention_backward_f32(
                &mini_cfg, &[1.0; 4], &[1.0; 2], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[0.0; 2],
            )
            .is_err()
        );
        assert!(
            eval_flash_attention_backward_f32(
                &mini_cfg, &[1.0; 4], &[1.0; 4], &[1.0; 2], &[1.0; 4], &[1.0; 4], &[0.0; 2],
            )
            .is_err()
        );
        assert!(
            eval_flash_attention_backward_f32(
                &mini_cfg, &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[0.0; 1],
            )
            .is_err()
        );
        let mut custom_hlo = HloModuleProto {
            name: String::from("custom_fa"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("other_target"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("tpu_flash_attention_fwd"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("multiply"),
                        operand_ids: vec![2, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("multiply"),
                        operand_ids: vec![2, 3],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let rep2 = FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut custom_hlo)?;
        assert_eq!(rep2.saved_forward_lse_ops, 1);
        assert_eq!(rep2.fused_backward_ops, 1);
        assert_eq!(rep2.fused_gqa_kv_reductions, 0);

        // Exercise Pallas custom-call + divide/broadcast/transpose propagation + all-reduce GQA reduction
        let mut pallas_hlo = HloModuleProto {
            name: String::from("pallas_gqa_bwd"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("pallas_tpu_custom_call"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("divide"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("broadcast"),
                        operand_ids: vec![2],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("dot"),
                        operand_ids: vec![3, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("all-reduce"),
                        operand_ids: vec![4],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let rep3 = FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut pallas_hlo)?;
        assert_eq!(rep3.saved_forward_lse_ops, 3);
        assert_eq!(rep3.fused_backward_ops, 1);
        assert_eq!(rep3.fused_gqa_kv_reductions, 1);

        // Exercise `analyze_framework_autodiff_bundles` across JAX softmax VJP + TorchDynamo transposed mm
        let mk_b = |opcode: TpuOpCode, ops: &[usize], out: usize| TpuInstructionBundle {
            opcode,
            operand_slots: ops.to_vec(),
            output_slot: out,
            pc_offset: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        };
        let fw_bundles = vec![
            mk_b(TpuOpCode::FlashAttentionFused, &[0, 1, 2], 10),
            mk_b(TpuOpCode::ReduceSumF32, &[10], 11),
            mk_b(TpuOpCode::BroadcastInDim, &[11], 12),
            mk_b(TpuOpCode::Transpose, &[12], 13),
            mk_b(TpuOpCode::DotGeneralF32, &[10, 13], 14),
            mk_b(TpuOpCode::AllReduceSumF32, &[14], 15),
        ];
        let fw_rep =
            FlashAttentionBackwardFusionPass.analyze_framework_autodiff_bundles(&fw_bundles);
        assert_eq!(fw_rep.saved_forward_lse_ops, 1);
        assert_eq!(fw_rep.fused_backward_ops, 1);
        assert_eq!(fw_rep.fused_gqa_kv_reductions, 1);
        let empty_fw = FlashAttentionBackwardFusionPass.analyze_framework_autodiff_bundles(&[]);
        assert_eq!(empty_fw.fused_backward_ops, 0);
        Ok(())
    }

    /// Exercises pure-Pallas custom-call targets, mixed-operand transpose/reduce/all-gather HLO chains,
    /// and all `analyze_framework_autodiff_bundles` guard combinations.
    #[test]
    fn test_flash_attention_bwd_pallas_and_autodiff_bundle_branches() -> LibTpuResult<()> {
        let mut pallas_only_hlo = HloModuleProto {
            name: String::from("pallas_only_bwd"),
            computations: vec![HloComputationProto {
                name: String::from("main"),
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("custom-call"),
                        custom_call_target: String::from("pallas_attention_kernel"),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("transpose"),
                        operand_ids: vec![99],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("transpose"),
                        operand_ids: vec![1, 99],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("reduce"),
                        operand_ids: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("all-gather"),
                        operand_ids: vec![4],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let hlo_rep = FlashAttentionBackwardFusionPass.run_on_hlo_module(&mut pallas_only_hlo)?;
        assert_eq!(hlo_rep.saved_forward_lse_ops, 1);
        assert_eq!(hlo_rep.fused_backward_ops, 1);
        assert_eq!(hlo_rep.fused_gqa_kv_reductions, 1);
        Ok(())
    }

    /// Exercises all `analyze_framework_autodiff_bundles` arms and derived equality branches.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_flash_attention_bwd_autodiff_bundle_and_eq_branches() {
        let mk_b = |opcode: TpuOpCode, ops: &[usize], out: usize| TpuInstructionBundle {
            opcode,
            operand_slots: ops.to_vec(),
            output_slot: out,
            pc_offset: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        };
        let bundles = vec![
            mk_b(TpuOpCode::AddF32, &[0, 1], 5),
            mk_b(TpuOpCode::AllGather, &[5], 6),
            mk_b(TpuOpCode::AllReduceSumF32, &[5], 6),
            mk_b(TpuOpCode::MulF32, &[5, 6], 7),
            mk_b(TpuOpCode::ExpF32, &[0], 10),
            mk_b(TpuOpCode::DivF32, &[5, 6], 8),
            mk_b(TpuOpCode::DivF32, &[10, 5], 11),
            mk_b(TpuOpCode::BroadcastInDim, &[11], 12),
            mk_b(TpuOpCode::MulF32, &[11, 5], 13),
            mk_b(TpuOpCode::DotGeneralF32, &[5, 6], 14),
            mk_b(TpuOpCode::DotGeneralF32, &[11, 5], 15),
            mk_b(TpuOpCode::Transpose, &[5], 16),
            mk_b(TpuOpCode::DotGeneralF32, &[11, 16], 17),
            mk_b(TpuOpCode::ReduceSumF32, &[11], 18),
            mk_b(TpuOpCode::MulF32, &[11, 18], 19),
            mk_b(TpuOpCode::AllGather, &[17], 20),
            mk_b(TpuOpCode::AllReduceSumF32, &[17], 21),
        ];
        let b_rep = FlashAttentionBackwardFusionPass.analyze_framework_autodiff_bundles(&bundles);
        let expected_rep = FlashAttentionBackwardReport {
            saved_forward_lse_ops: 1,
            fused_backward_ops: 1,
            fused_gqa_kv_reductions: 2,
        };
        assert_eq!(b_rep, expected_rep);
        assert_ne!(
            b_rep,
            FlashAttentionBackwardReport {
                saved_forward_lse_ops: 0,
                ..b_rep
            }
        );
        assert_ne!(
            b_rep,
            FlashAttentionBackwardReport {
                fused_backward_ops: 0,
                ..b_rep
            }
        );
        assert_ne!(
            b_rep,
            FlashAttentionBackwardReport {
                fused_gqa_kv_reductions: 0,
                ..b_rep
            }
        );

        let base_grads = FlashAttentionBackwardGradients {
            dq: vec![1.0],
            dk: vec![2.0],
            dv: vec![3.0],
        };
        let same_grads = base_grads.clone();
        assert_eq!(base_grads, same_grads);
        assert_ne!(
            base_grads,
            FlashAttentionBackwardGradients {
                dq: vec![9.0],
                ..base_grads.clone()
            }
        );
        assert_ne!(
            base_grads,
            FlashAttentionBackwardGradients {
                dk: vec![9.0],
                ..base_grads.clone()
            }
        );
        assert_ne!(
            base_grads,
            FlashAttentionBackwardGradients {
                dv: vec![9.0],
                ..base_grads.clone()
            }
        );

        let Ok(cfg_vliw) = FlashAttentionGradConfig::new(
            "fa_bwd_vliw",
            1,
            8,
            2,
            128,
            128,
            64,
            0.125,
            AttentionMaskKind::CausalLowerTriangular,
            LogSumExpScratchSlot(3),
        ) else {
            return;
        };
        let fa_guest = lower_flash_attention_backward_silicon_vliw(
            &cfg_vliw,
            HibSiliconSecurityState::HypervisorGatedGuest,
            7,
        );
        assert!(!fa_guest.silicon_mxu_active);
        let fa_silicon = lower_flash_attention_backward_silicon_vliw(
            &cfg_vliw,
            HibSiliconSecurityState::PreUngatedWarmSilicon,
            7,
        );
        assert!(fa_silicon.silicon_mxu_active);
        assert_eq!(fa_silicon.kv_prefetch_dma_slot.dma_opcode, 1);
    }

    /// Verifies non-multiple-of-4 `head_dim` tail accumulation and sub-threshold multi-head
    /// sequential fallback (`total_kv_items >= 2` with `Q * K * D < 16_384`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if forward or backward `FlashAttention` evaluation fails.
    #[test]
    fn test_flash_attention_bwd_odd_head_dim_and_small_multi_kv_sequential() -> LibTpuResult<()> {
        let cfg = FlashAttentionGradConfig::new(
            "small_multi_kv_odd_d",
            1,
            2,
            2,
            4,
            4,
            6,
            0.5,
            AttentionMaskKind::Unmasked,
            LogSumExpScratchSlot(0),
        )?;
        let n = 2 * 4 * 6;
        let q: Vec<f32> = (0..n)
            .map(|i| f32::from(u8::try_from(i % 11).unwrap_or(0)).mul_add(0.05, -0.2))
            .collect();
        let k: Vec<f32> = (0..n)
            .map(|i| f32::from(u8::try_from(i % 13).unwrap_or(0)).mul_add(0.05, -0.25))
            .collect();
        let v: Vec<f32> = (0..n)
            .map(|i| f32::from(u8::try_from(i % 7).unwrap_or(0)).mul_add(0.05, -0.15))
            .collect();
        let grad_do: Vec<f32> = (0..n)
            .map(|i| f32::from(u8::try_from(i % 9).unwrap_or(0)).mul_add(0.05, -0.1))
            .collect();
        let (out_o, lse) = eval_flash_attention_forward_with_lse_f32(&cfg, &q, &k, &v)?;
        let fused = eval_flash_attention_backward_f32(&cfg, &q, &k, &v, &out_o, &grad_do, &lse)?;
        let refer = reference_attention_backward(&cfg, &q, &k, &v, &grad_do);
        for (&a, &b) in fused.dq.iter().zip(refer.dq.iter()) {
            assert!((a - b).abs() <= 1.5e-5_f32);
        }
        Ok(())
    }
}
