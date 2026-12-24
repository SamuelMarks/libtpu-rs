//! Middle-end `FlashAttentionPatternFusionPass` matching decomposed Scaled Dot-Product Attention (`SDPA`), Multi-Head Attention (`MHA`),
//!
//! and Grouped-Query Attention (`GQA`) subgraphs.
//!
//! Collapses decomposed `(optional GQA repeat) -> Q @ K^T -> scale -> (optional causal/boolean mask)
//! -> Softmax(ReduceMax -> Sub -> Exp -> ReduceSum -> Div) -> (optional BF16 cast) -> P @ V` chains
//! into a single [`TpuOpCode::FlashAttentionFused`] instruction bundle with zero `[B, H, Q, K]` HBM
//! score materialization and zero `K`/`V` head-replication buffers.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::opcode::{
    FlashAttentionFusionAttr, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{AttentionMaskKind, ElementType, GqaHeadRatio, MemoryLayout, Shape};
use std::collections::BTreeMap;

/// Default on-chip `VMEM` / L1 query block tile rows (`B_r = 64`) for fused `FlashAttention`.
pub const FLASH_ATTN_BLOCK_Q: usize = 64;

/// Default on-chip `VMEM` / L1 key-value block tile rows (`B_c = 64`) for fused `FlashAttention`.
pub const FLASH_ATTN_BLOCK_KV: usize = 64;

/// Summary metrics produced by [`FlashAttentionPatternFusionPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlashAttentionFusionReport {
    /// Number of attention subgraphs collapsed into [`TpuOpCode::FlashAttentionFused`].
    pub fused_attention_ops: usize,
    /// Number of Grouped-Query Attention (`H_q > H_kv`) `K`/`V` head-replication chains elided.
    pub elided_gqa_kv_repeats: usize,
    /// Number of causal lower-triangular mask subgraphs folded analytically.
    pub folded_causal_masks: usize,
    /// Number of candidate subgraphs rejected cleanly due to `VMEM` scratchpad budget limits.
    pub vmem_fallback_count: usize,
}

/// Validates GQA head divisibility and double-buffered `VMEM` tile working-set capacity for a
/// candidate `FlashAttention` problem.
///
/// # Arguments
///
/// * `computation_name` - Diagnostic computation or kernel name.
/// * `num_q_heads` - Number of query heads `H_q` (`>= 1`).
/// * `num_kv_heads` - Number of key/value heads `H_kv` (`>= 1`, must divide `num_q_heads`).
/// * `q_seq_len` - Query sequence length `Q` (`>= 1`).
/// * `kv_seq_len` - Key/value sequence length `K` (`>= 1`).
/// * `head_dim` - Per-head feature dimension `D` (`>= 1`).
/// * `scoped_vmem_limit_kib` - Configured `--xla_tpu_scoped_vmem_limit_kib` budget (`0` = default `16384` KiB).
///
/// # Errors
///
/// Returns [`LibTpuError::FlashAttentionTilingError`] if `num_q_heads % num_kv_heads != 0`,
/// `head_dim == 0`, or the double-buffered tile working set exceeds `scoped_vmem_limit_kib * 1024`.
pub fn validate_flash_attention_tiling(
    computation_name: &str,
    num_q_heads: usize,
    num_kv_heads: usize,
    q_seq_len: usize,
    kv_seq_len: usize,
    head_dim: usize,
    scoped_vmem_limit_kib: u64,
) -> LibTpuResult<(GqaHeadRatio, usize, usize)> {
    if head_dim == 0 || q_seq_len == 0 || kv_seq_len == 0 {
        return Err(LibTpuError::flash_attention_tiling_error(
            String::from(computation_name),
            num_q_heads,
            num_kv_heads,
            head_dim,
            String::from("FlashAttention sequence lengths and head_dim must be >= 1"),
        ));
    }
    let ratio = GqaHeadRatio::new(num_q_heads, num_kv_heads).map_err(|_| {
        LibTpuError::flash_attention_tiling_error(
            String::from(computation_name),
            num_q_heads,
            num_kv_heads,
            head_dim,
            format!(
                "num_q_heads ({num_q_heads}) is not an integer multiple of num_kv_heads ({num_kv_heads})"
            ),
        )
    })?;
    let block_q = FLASH_ATTN_BLOCK_Q.min(q_seq_len);
    let block_kv = FLASH_ATTN_BLOCK_KV.min(kv_seq_len);
    // Double-buffered ping/pong Q, K, V tiles + F32 [block_q, block_kv] score tile + [block_q, D] acc + row stats
    let qkv_ping_pong_elems = 2_usize.saturating_mul(
        block_q
            .saturating_mul(head_dim)
            .saturating_add(2_usize.saturating_mul(block_kv.saturating_mul(head_dim))),
    );
    let score_and_acc_elems = block_q
        .saturating_mul(block_kv)
        .saturating_add(block_q.saturating_mul(head_dim))
        .saturating_add(block_q.saturating_mul(2));
    let working_set_bytes = u64::try_from(qkv_ping_pong_elems.saturating_add(score_and_acc_elems))
        .unwrap_or(u64::MAX)
        .saturating_mul(4);
    let effective_limit_bytes = if scoped_vmem_limit_kib == 0 {
        16_384_u64 * 1024
    } else {
        scoped_vmem_limit_kib.saturating_mul(1024)
    };
    if working_set_bytes > effective_limit_bytes {
        return Err(LibTpuError::flash_attention_tiling_error(
            String::from(computation_name),
            num_q_heads,
            num_kv_heads,
            head_dim,
            format!(
                "Tile working set ({working_set_bytes} B) exceeds scoped VMEM limit ({effective_limit_bytes} B)"
            ),
        ));
    }
    Ok((ratio, block_q, block_kv))
}

/// Middle-end pattern fusion pass recognizing decomposed `SDPA` / `MHA` / `GQA` subgraphs
/// (`FlashAttentionPatternFusionPass`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlashAttentionPatternFusionPass;

/// Helper table indexing lowered [`TpuInstructionBundle`] definitions by `output_slot`.
pub(super) struct BundleDefIndex<'a> {
    /// Map from SSA `output_slot` to bundle index in `bundles`.
    pub(super) by_slot: BTreeMap<usize, usize>,
    /// Reference to the lowered instruction stream.
    pub(super) bundles: &'a [TpuInstructionBundle],
}

impl<'a> BundleDefIndex<'a> {
    /// Builds an SSA `output_slot` lookup index over `bundles`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    pub(super) fn new(bundles: &'a [TpuInstructionBundle]) -> Self {
        let mut by_slot = BTreeMap::new();
        for (idx, b) in bundles.iter().enumerate() {
            by_slot.insert(b.output_slot, idx);
        }
        Self { by_slot, bundles }
    }

    /// Looks up the [`TpuInstructionBundle`] defining `slot`.
    ///
    /// # Arguments
    ///
    /// * `slot` - SSA register slot index.
    pub(super) fn get(&self, slot: usize) -> Option<&'a TpuInstructionBundle> {
        self.by_slot.get(&slot).and_then(|&i| self.bundles.get(i))
    }

    /// Peels unary `Identity` chains backwards to the underlying producer slot.
    ///
    /// # Arguments
    ///
    /// * `slot` - Starting SSA register slot index.
    pub(super) fn peel_identity(&self, mut slot: usize) -> usize {
        for _ in 0..8_usize {
            if let Some(b) = self.get(slot)
                && (b.opcode == TpuOpCode::Identity
                    || (b.opcode == TpuOpCode::CustomCall
                        && b.attrs.custom_call_target == "OptimizationBarrier"))
                && let Some(&src) = b.operand_slots.first()
            {
                slot = src;
            } else {
                break;
            }
        }
        slot
    }

    /// Peels `Identity`, `Convert`, and shape-expanding `BroadcastInDim` / `Reshape` wrappers
    /// used when broadcasting `[..., Q]` reduction results back to `[..., Q, K]`.
    ///
    /// # Arguments
    ///
    /// * `slot` - Starting SSA register slot index.
    pub(super) fn peel_bcast_or_reshape(&self, mut slot: usize) -> usize {
        for _ in 0..8_usize {
            let cur = self.peel_identity(slot);
            if let Some(b) = self.get(cur)
                && matches!(
                    b.opcode,
                    TpuOpCode::BroadcastInDim | TpuOpCode::Reshape | TpuOpCode::Convert
                )
                && let Some(&src) = b.operand_slots.first()
            {
                slot = src;
            } else {
                return cur;
            }
        }
        slot
    }

    /// Extracts a uniform scalar `f32` constant value if `slot` is produced by a splat `Constant`
    /// (optionally wrapped in `BroadcastInDim`, `Reshape`, `Convert`, or `Identity`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Candidate constant/broadcast SSA register slot index.
    pub(super) fn uniform_scalar_f32(&self, slot: usize) -> Option<f32> {
        let base = self.peel_bcast_or_reshape(slot);
        let b = self.get(base)?;
        if b.opcode != TpuOpCode::Constant || b.attrs.constant_bytes.is_empty() {
            return None;
        }
        let et = b
            .attrs
            .output_shape
            .as_ref()
            .map_or(ElementType::F32, |s| s.element_type);
        let vals = et.unpack_to_f64_vec(&b.attrs.constant_bytes);
        let &first = vals.first()?;
        if vals
            .iter()
            .all(|&v| v.to_bits() == first.to_bits() || (v - first).abs() <= 1e-9)
        {
            #[allow(clippy::cast_possible_truncation)]
            let f = first as f32;
            Some(f)
        } else {
            None
        }
    }

    /// Peels a multi-step `BroadcastInDim` / `Reshape` GQA head-replication chain (`jnp.repeat(kv, R, axis=1)`) from `[B, H_q, S, D]` back to its `[B, H_kv, S, D]` root tensor
    ///
    /// (`H_kv < H_q`, `H_q % H_kv == 0`).
    ///
    /// Verifies that every `BroadcastInDim` preserves relative axis order (`broadcast_dims` strictly
    /// increasing) and inserts non-unit (`> 1`) broadcast factors exclusively between `(B, H_kv)` and `(S, D)`.
    ///
    /// # Arguments
    ///
    /// * `start_slot` - Candidate post-repeat `K` or `V` SSA register slot.
    /// * `target_4d` - Expected 4D `[B, H_q, S, D]` shape at `start_slot`.
    pub(super) fn peel_gqa_head_repeat(
        &self,
        start_slot: usize,
        target_4d: &Shape,
    ) -> Option<(usize, Shape)> {
        if target_4d.dims.len() != 4 {
            return None;
        }
        let b_dim = *target_4d.dims.first()?;
        let hq_dim = *target_4d.dims.get(1)?;
        let s_dim = *target_4d.dims.get(2)?;
        let d_dim = *target_4d.dims.get(3)?;
        let sd_prod = s_dim.checked_mul(d_dim)?;
        let mut walk = start_slot;
        let mut walk_sh = target_4d.clone();
        for _ in 0..10_usize {
            let def_b = self.get(walk)?;
            match def_b.opcode {
                TpuOpCode::Reshape => {
                    let src = *def_b.operand_slots.first()?;
                    let in_sh = def_b.attrs.input_shapes.first()?.clone();
                    walk = self.peel_identity(src);
                    walk_sh = in_sh;
                }
                TpuOpCode::BroadcastInDim => {
                    let src = *def_b.operand_slots.first()?;
                    let in_sh = def_b.attrs.input_shapes.first()?.clone();
                    let out_sh = def_b.attrs.output_shape.as_ref().unwrap_or(&walk_sh);
                    let bdims = &def_b.attrs.broadcast_dims;
                    if bdims.len() != in_sh.dims.len()
                        || !bdims.windows(2).all(|w| w.first() < w.get(1))
                    {
                        return None;
                    }
                    for (ax, &out_d) in out_sh.dims.iter().enumerate() {
                        if out_d > 1 && !bdims.contains(&ax) {
                            let split = bdims.partition_point(|&d| d < ax);
                            let suffix_prod = in_sh
                                .dims
                                .get(split..)
                                .unwrap_or(&[])
                                .iter()
                                .copied()
                                .fold(1_i64, i64::saturating_mul);
                            if suffix_prod != sd_prod {
                                return None;
                            }
                        }
                    }
                    walk = self.peel_identity(src);
                    walk_sh = in_sh;
                }
                _ => return None,
            }
            if let [wb, hkv_dim, ws, wd] = walk_sh.dims.as_slice()
                && (*wb, *ws, *wd) == (b_dim, s_dim, d_dim)
                && *hkv_dim >= 1
                && *hkv_dim < hq_dim
                && (hq_dim % *hkv_dim) == 0
            {
                return Some((walk, walk_sh));
            }
        }
        None
    }

    /// Peels optional `Convert`, `Transpose`, and GQA `BroadcastInDim -> Reshape` head replication.
    ///
    /// Returns `(raw_kv_slot, raw_kv_shape, elided_repeat, transposed_2d)` from a `K` or `V` operand.
    ///
    /// # Arguments
    ///
    /// * `slot` - Input `K` or `V` operand slot feeding `DotGeneralF32`.
    /// * `fallback_shape` - Operand shape recorded on the consuming `DotGeneralF32`.
    pub(super) fn peel_kv_source(
        &self,
        slot: usize,
        fallback_shape: &Shape,
    ) -> (usize, Shape, bool, bool) {
        let mut cur = self.peel_identity(slot);
        let mut cur_shape = self
            .get(cur)
            .and_then(|b| b.attrs.output_shape.clone())
            .unwrap_or_else(|| fallback_shape.clone());
        let mut transposed_last_two = false;

        // Peel optional Convert(Bf16 -> F32)
        if let Some(b) = self.get(cur)
            && b.opcode == TpuOpCode::Convert
            && let Some(&src) = b.operand_slots.first()
        {
            cur_shape = b.attrs.input_shapes.first().cloned().unwrap_or(cur_shape);
            cur = self.peel_identity(src);
        }

        // Peel optional Transpose swapping the last two axes (e.g., `K^T` `[..., D, K]` from `[..., K, D]`)
        if let Some(b) = self.get(cur)
            && b.opcode == TpuOpCode::Transpose
            && let Some(&src) = b.operand_slots.first()
        {
            let rank = b.attrs.permutation.len();
            if rank >= 2
                && b.attrs.permutation.get(rank - 2) == Some(&(rank - 1))
                && b.attrs.permutation.get(rank - 1) == Some(&(rank - 2))
                && b.attrs
                    .permutation
                    .iter()
                    .take(rank - 2)
                    .enumerate()
                    .all(|(i, &p)| i == p)
            {
                transposed_last_two = true;
                cur_shape = b.attrs.input_shapes.first().cloned().unwrap_or(cur_shape);
                cur = self.peel_identity(src);
            }
        }

        // Peel optional GQA `jnp.repeat(kv, ratio, axis=1)` (both 2-op and multi-reshape JAX 0.12 chains)
        let elided_repeat =
            if let Some((orig_kv, orig_sh)) = self.peel_gqa_head_repeat(cur, &cur_shape) {
                cur = orig_kv;
                cur_shape = orig_sh;
                true
            } else {
                false
            };

        // Peel an inner Convert(Bf16 -> F32) if `astype` preceded `repeat`
        if let Some(b) = self.get(cur)
            && b.opcode == TpuOpCode::Convert
            && let Some(&src) = b.operand_slots.first()
            && let Some(in_sh) = b.attrs.input_shapes.first()
            && in_sh.dims == cur_shape.dims
        {
            cur = self.peel_identity(src);
            cur_shape = in_sh.clone();
        }

        (cur, cur_shape, elided_repeat, transposed_last_two)
    }

    /// Checks whether `mask_slot` is a statically provable causal lower-triangular (`row >= col`)
    /// boolean mask (`jnp.tril(jnp.ones((Q, K), bool))`).
    ///
    /// # Arguments
    ///
    /// * `mask_slot` - Candidate predicate mask slot feeding `Select(mask, scores, -inf)`.
    /// * `q_len` - Query sequence length `Q`.
    /// * `kv_len` - Key sequence length `K`.
    pub(super) fn is_static_causal_tril_mask(
        &self,
        mask_slot: usize,
        q_len: usize,
        kv_len: usize,
    ) -> bool {
        let mut cur = self.peel_bcast_or_reshape(mask_slot);
        // Unwrap `Select(cmp, all_ones, all_zeros)` or `And(cmp, all_ones)` emitted by `jnp.tril(jnp.ones(...))`
        for _ in 0..4_usize {
            let Some(b) = self.get(cur) else {
                return false;
            };
            if b.opcode == TpuOpCode::Select && b.operand_slots.len() == 3 {
                let cond_s = b.operand_slots.first().copied().unwrap_or(usize::MAX);
                let t_s = b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
                let f_s = b.operand_slots.get(2).copied().unwrap_or(usize::MAX);
                if self.uniform_scalar_f32(t_s).is_some_and(|v| v != 0.0)
                    && self.uniform_scalar_f32(f_s).is_some_and(|v| v == 0.0)
                {
                    cur = self.peel_bcast_or_reshape(cond_s);
                    continue;
                }
            } else if b.opcode == TpuOpCode::And && b.operand_slots.len() == 2 {
                let s0 = b.operand_slots.first().copied().unwrap_or(usize::MAX);
                let s1 = b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
                if self.uniform_scalar_f32(s0).is_some_and(|v| v != 0.0) {
                    cur = self.peel_bcast_or_reshape(s1);
                    continue;
                }
                if self.uniform_scalar_f32(s1).is_some_and(|v| v != 0.0) {
                    cur = self.peel_bcast_or_reshape(s0);
                    continue;
                }
            }
            break;
        }

        let Some(b) = self.get(cur) else {
            return false;
        };
        if b.opcode == TpuOpCode::Constant && b.attrs.constant_bytes.len() == q_len * kv_len {
            return b
                .attrs
                .constant_bytes
                .iter()
                .enumerate()
                .all(|(idx, &v)| (v != 0) == ((idx / kv_len) >= (idx % kv_len)));
        }
        if matches!(
            b.opcode,
            TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt
        ) && b.operand_slots.len() == 2
        {
            let lhs = self.iota_axis_of(b.operand_slots.first().copied().unwrap_or(usize::MAX));
            let rhs = self.iota_axis_of(b.operand_slots.get(1).copied().unwrap_or(usize::MAX));
            let dir = b.attrs.comparison_direction.as_str();
            if let (Some(ax_l), Some(ax_r)) = (lhs, rhs)
                && ((dir == "GE" && ax_l == 0 && ax_r == 1)
                    || (dir == "LE" && ax_l == 1 && ax_r == 0))
            {
                return true;
            }
        }
        false
    }

    /// Resolves whether `slot` represents a 2D row (`0`) or column (`1`) `Iota` index tensor
    /// (allowing zero-offset `AddS32`/`AddF32` and `BroadcastInDim`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Candidate `Iota` SSA slot index.
    pub(super) fn iota_axis_of(&self, mut slot: usize) -> Option<usize> {
        for _ in 0..6_usize {
            slot = self.peel_identity(slot);
            let b = self.get(slot)?;
            match b.opcode {
                TpuOpCode::Iota => {
                    let rank = b.attrs.output_shape.as_ref().map_or(2, |s| s.dims.len());
                    return if rank == 1 {
                        Some(0)
                    } else if b.attrs.iota_dim + 2 >= rank {
                        Some(b.attrs.iota_dim + 2 - rank)
                    } else {
                        None
                    };
                }
                TpuOpCode::BroadcastInDim => {
                    let src = b.operand_slots.first().copied()?;
                    let src_b = self.get(self.peel_identity(src))?;
                    if src_b.opcode == TpuOpCode::Iota
                        && src_b
                            .attrs
                            .output_shape
                            .as_ref()
                            .is_some_and(|s| s.dims.len() == 1)
                        && b.attrs.broadcast_dims.len() == 1
                    {
                        let out_rank = b.attrs.output_shape.as_ref().map_or(2, |s| s.dims.len());
                        let mapped = b.attrs.broadcast_dims.first().copied().unwrap_or(0);
                        if mapped + 2 >= out_rank {
                            return Some(mapped + 2 - out_rank);
                        }
                    }
                    slot = src;
                }
                TpuOpCode::AddS32 | TpuOpCode::AddF32 | TpuOpCode::SubF32 => {
                    if b.operand_slots.len() != 2 {
                        return None;
                    }
                    let s0 = b.operand_slots.first().copied().unwrap_or(usize::MAX);
                    let s1 = b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
                    if self.uniform_scalar_f32(s1) == Some(0.0) {
                        slot = s0;
                    } else if b.opcode != TpuOpCode::SubF32
                        && self.uniform_scalar_f32(s0) == Some(0.0)
                    {
                        slot = s1;
                    } else {
                        return None;
                    }
                }
                TpuOpCode::Convert | TpuOpCode::Reshape => {
                    slot = b.operand_slots.first().copied()?;
                }
                _ => return None,
            }
        }
        None
    }
}

/// `MatchedFlashAttention`, `FlashAttentionPatternFusionPass` matcher, and dead-bundle pruning.
///
mod tiled_bundle_emitter;
pub use self::tiled_bundle_emitter::*;

/// Unit tests for `FlashAttentionPatternFusionPass` (`SDPA`, `MHA`, and `GQA`).
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
