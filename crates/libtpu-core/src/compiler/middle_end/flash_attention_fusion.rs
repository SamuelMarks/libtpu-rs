//! Middle-end `FlashAttentionPatternFusionPass` matching decomposed Scaled Dot-Product Attention
//! (`SDPA`), Multi-Head Attention (`MHA`), and Grouped-Query Attention (`GQA`) subgraphs.
//!
//! Collapses decomposed `(optional GQA repeat) -> Q @ K^T -> scale -> (optional causal/boolean mask)
//! -> Softmax(ReduceMax -> Sub -> Exp -> ReduceSum -> Div) -> (optional BF16 cast) -> P @ V` chains
//! into a single [`TpuOpCode::FlashAttentionFused`] instruction bundle with zero `[B, H, Q, K]` HBM
//! score materialization and zero `K`/`V` head-replication buffers.

use crate::compiler::opcode::{
    FlashAttentionFusionAttr, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{AttentionMaskKind, ElementType, GqaHeadRatio, MemoryLayout, Shape};
use std::collections::{BTreeMap, BTreeSet};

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
struct BundleDefIndex<'a> {
    /// Map from SSA `output_slot` to bundle index in `bundles`.
    by_slot: BTreeMap<usize, usize>,
    /// Reference to the lowered instruction stream.
    bundles: &'a [TpuInstructionBundle],
}

impl<'a> BundleDefIndex<'a> {
    /// Builds an SSA `output_slot` lookup index over `bundles`.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Slice of lowered [`TpuInstructionBundle`]s.
    fn new(bundles: &'a [TpuInstructionBundle]) -> Self {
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
    fn get(&self, slot: usize) -> Option<&'a TpuInstructionBundle> {
        self.by_slot.get(&slot).and_then(|&i| self.bundles.get(i))
    }

    /// Peels unary `Identity` chains backwards to the underlying producer slot.
    ///
    /// # Arguments
    ///
    /// * `slot` - Starting SSA register slot index.
    fn peel_identity(&self, mut slot: usize) -> usize {
        for _ in 0..8_usize {
            if let Some(b) = self.get(slot)
                && b.opcode == TpuOpCode::Identity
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
    fn peel_bcast_or_reshape(&self, mut slot: usize) -> usize {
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
    fn uniform_scalar_f32(&self, slot: usize) -> Option<f32> {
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

    /// Peels a multi-step `BroadcastInDim` / `Reshape` GQA head-replication chain (`jnp.repeat(kv, R, axis=1)`)
    /// from `[B, H_q, S, D]` back to its `[B, H_kv, S, D]` root tensor (`H_kv < H_q`, `H_q % H_kv == 0`).
    ///
    /// Verifies that every `BroadcastInDim` preserves relative axis order (`broadcast_dims` strictly
    /// increasing) and inserts non-unit (`> 1`) broadcast factors exclusively between `(B, H_kv)` and `(S, D)`.
    ///
    /// # Arguments
    ///
    /// * `start_slot` - Candidate post-repeat `K` or `V` SSA register slot.
    /// * `target_4d` - Expected 4D `[B, H_q, S, D]` shape at `start_slot`.
    fn peel_gqa_head_repeat(&self, start_slot: usize, target_4d: &Shape) -> Option<(usize, Shape)> {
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
            if walk_sh.dims.len() == 4
                && walk_sh.dims.first() == Some(&b_dim)
                && walk_sh.dims.get(2) == Some(&s_dim)
                && walk_sh.dims.get(3) == Some(&d_dim)
                && let Some(&hkv_dim) = walk_sh.dims.get(1)
                && hkv_dim >= 1
                && hkv_dim < hq_dim
                && (hq_dim % hkv_dim) == 0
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
    fn peel_kv_source(&self, slot: usize, fallback_shape: &Shape) -> (usize, Shape, bool, bool) {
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
    fn is_static_causal_tril_mask(&self, mask_slot: usize, q_len: usize, kv_len: usize) -> bool {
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
    fn iota_axis_of(&self, mut slot: usize) -> Option<usize> {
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
                TpuOpCode::AddS32 | TpuOpCode::AddF32 | TpuOpCode::SubF32
                    if b.operand_slots.len() == 2 =>
                {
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

/// Matched attention subgraph candidate ready to fuse into [`TpuOpCode::FlashAttentionFused`].
struct MatchedFlashAttention {
    /// Index of the final `P @ V` `DotGeneralF32` bundle in `bundles`.
    dot2_bundle_idx: usize,
    /// Raw query tensor slot (`[B, H_q, Q, D]`, `[B, Q, D]`, or `[Q, D]`).
    q_slot: usize,
    /// Shape of `q_slot`.
    q_shape: Shape,
    /// Raw key tensor slot (`[B, H_kv, K, D]`, `[B, K, D]`, or `[K, D]`).
    k_slot: usize,
    /// Shape of `k_slot`.
    k_shape: Shape,
    /// Raw value tensor slot (`[B, H_kv, K, D]`, `[B, K, D]`, or `[K, D]`).
    v_slot: usize,
    /// Shape of `v_slot`.
    v_shape: Shape,
    /// Optional explicit boolean mask slot (`AttentionMaskKind::ExplicitBooleanMask`).
    explicit_mask_slot: Option<(usize, Shape)>,
    /// Populated [`FlashAttentionFusionAttr`].
    attr: FlashAttentionFusionAttr,
    /// Number of GQA `repeat` chains (`0`, `1`, or `2`) elided by this match.
    elided_repeats: usize,
}

impl FlashAttentionPatternFusionPass {
    /// Scans `bundles` for decomposed `SDPA` / `MHA` / `GQA` subgraphs, collapsing valid matches
    /// into [`TpuOpCode::FlashAttentionFused`] and eliminating dead intermediate score/repeat bundles.
    ///
    /// If a matched subgraph's tile working set exceeds `scoped_vmem_limit_kib`, increments
    /// `report.vmem_fallback_count` and leaves the tiled `DotGeneral` + softmax bundles intact.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] stream.
    /// * `output_slots` - Live-out program output slots that must remain defined.
    /// * `scoped_vmem_limit_kib` - Configured `--xla_tpu_scoped_vmem_limit_kib` budget.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn fuse_instruction_bundles(
        &self,
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
        scoped_vmem_limit_kib: u64,
    ) -> FlashAttentionFusionReport {
        let mut report = FlashAttentionFusionReport::default();
        if bundles.len() < 6 {
            return report;
        }

        let mut matches: Vec<MatchedFlashAttention> = Vec::new();
        {
            let index = BundleDefIndex::new(bundles);
            for (b_idx, dot2) in bundles.iter().enumerate() {
                if dot2.opcode != TpuOpCode::DotGeneralF32 || dot2.operand_slots.len() != 2 {
                    continue;
                }
                match Self::try_match_at_dot2(&index, b_idx, dot2, scoped_vmem_limit_kib) {
                    Ok(Some(m)) => matches.push(m),
                    Ok(None) => {}
                    Err(_) => {
                        report.vmem_fallback_count = report.vmem_fallback_count.saturating_add(1);
                    }
                }
            }
        }

        if matches.is_empty() {
            return report;
        }

        for m in matches {
            if let Some(target) = bundles.get_mut(m.dot2_bundle_idx) {
                let out_sh = target.attrs.output_shape.clone().unwrap_or_else(|| Shape {
                    element_type: ElementType::F32,
                    dims: m.q_shape.dims.clone(),
                    dynamic_dims: vec![false; m.q_shape.dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(m.q_shape.dims.len()),
                });
                let mut operands = vec![m.q_slot, m.k_slot, m.v_slot];
                let mut in_shapes = vec![m.q_shape, m.k_shape, m.v_shape];
                if let Some((ms, msh)) = m.explicit_mask_slot {
                    operands.push(ms);
                    in_shapes.push(msh);
                }
                if m.attr.mask_kind == AttentionMaskKind::CausalLowerTriangular {
                    report.folded_causal_masks = report.folded_causal_masks.saturating_add(1);
                }
                report.elided_gqa_kv_repeats = report
                    .elided_gqa_kv_repeats
                    .saturating_add(m.elided_repeats);
                report.fused_attention_ops = report.fused_attention_ops.saturating_add(1);

                target.opcode = TpuOpCode::FlashAttentionFused;
                target.operand_slots = operands;
                target.attrs = InstructionAttrs {
                    input_shapes: in_shapes,
                    output_shape: Some(out_sh),
                    custom_call_target: String::from("tpu.flash_attention_vmem_fused"),
                    flash_attention: Some(m.attr),
                    ..InstructionAttrs::default()
                };
            }
        }

        prune_dead_pure_bundles(bundles, output_slots);

        if !crate::config::global_init_config().disable_dead_output_elision() {
            Self::fold_single_consumer_4d_slices(bundles, output_slots);
            prune_dead_pure_bundles(bundles, output_slots);
        }
        report
    }

    /// Folds a single-consumer 4D unit-stride `TpuOpCode::Slice` directly into a preceding
    /// non-live-out `TpuOpCode::FlashAttentionFused` bundle so only queried `(batch, head, q_row)`
    /// tiles are computed.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable instruction bundle stream.
    /// * `output_slots` - Live-out program output slots.
    fn fold_single_consumer_4d_slices(
        bundles: &mut [TpuInstructionBundle],
        output_slots: &[usize],
    ) {
        let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for b in bundles.iter() {
            for &op in &b.operand_slots {
                *use_counts.entry(op).or_insert(0) += 1;
            }
        }
        let len = bundles.len();
        for fa_idx in 0..len {
            let Some(fa_b) = bundles.get(fa_idx) else {
                continue;
            };
            if fa_b.opcode != TpuOpCode::FlashAttentionFused
                || !fa_b.attrs.slice_limits.is_empty()
                || output_slots.contains(&fa_b.output_slot)
                || use_counts.get(&fa_b.output_slot).copied() != Some(1)
            {
                continue;
            }
            let fa_out_slot = fa_b.output_slot;
            let Some(sl_idx) = (fa_idx + 1..len).find(|&i| {
                bundles.get(i).is_some_and(|b| {
                    b.opcode == TpuOpCode::Slice && b.operand_slots == [fa_out_slot]
                })
            }) else {
                continue;
            };
            let fold_info = bundles.get(sl_idx).and_then(|sl_b| {
                let starts = &sl_b.attrs.slice_starts;
                let limits = &sl_b.attrs.slice_limits;
                let strides = &sl_b.attrs.slice_strides;
                let unit_strides = strides.is_empty() || strides.iter().all(|&s| s <= 1);
                if starts.len() == 4
                    && limits.len() == 4
                    && unit_strides
                    && starts.iter().zip(limits).all(|(&s, &l)| l > s)
                {
                    Some((
                        starts.clone(),
                        limits.clone(),
                        strides.clone(),
                        sl_b.attrs.output_shape.clone(),
                        sl_b.output_slot,
                    ))
                } else {
                    None
                }
            });
            if let Some((starts, limits, strides, sl_out_sh, sl_out_slot)) = fold_info {
                if let Some(fa_mut) = bundles.get_mut(fa_idx) {
                    fa_mut.attrs.slice_starts = starts;
                    fa_mut.attrs.slice_limits = limits;
                    fa_mut.attrs.slice_strides = strides;
                    if let Some(sh) = sl_out_sh {
                        fa_mut.attrs.output_shape = Some(sh);
                    }
                    fa_mut.output_slot = sl_out_slot;
                }
                if let Some(sl_mut) = bundles.get_mut(sl_idx) {
                    sl_mut.opcode = TpuOpCode::Identity;
                    sl_mut.operand_slots = vec![sl_out_slot];
                    sl_mut.output_slot = fa_out_slot;
                }
            }
        }
    }

    /// Attempts to match a complete `Q @ K^T -> scale -> mask -> Softmax -> P @ V` subgraph
    /// rooted at `dot2`.
    ///
    /// # Arguments
    ///
    /// * `index` - SSA bundle definition index.
    /// * `dot2_idx` - Index of `dot2` in `bundles`.
    /// * `dot2` - Candidate `P @ V` [`TpuInstructionBundle`].
    /// * `scoped_vmem_limit_kib` - Scoped VMEM limit in KiB.
    #[allow(clippy::too_many_lines)]
    fn try_match_at_dot2(
        index: &BundleDefIndex<'_>,
        dot2_idx: usize,
        dot2: &TpuInstructionBundle,
        scoped_vmem_limit_kib: u64,
    ) -> LibTpuResult<Option<MatchedFlashAttention>> {
        let p_in_slot = dot2.operand_slots.first().copied().unwrap_or(usize::MAX);
        let v_in_slot = dot2.operand_slots.get(1).copied().unwrap_or(usize::MAX);
        let Some(p_sh_dot2) = dot2.attrs.input_shapes.first() else {
            return Ok(None);
        };
        let Some(v_sh_dot2) = dot2.attrs.input_shapes.get(1) else {
            return Ok(None);
        };
        let rank = p_sh_dot2.dims.len();
        if !(2..=4).contains(&rank) || v_sh_dot2.dims.len() != rank {
            return Ok(None);
        }
        // `dot2` must contract `K` (last axis of `P` with second-to-last axis of `V`)
        let expected_batch: Vec<usize> = (0..rank - 2).collect();
        let pv_prob_axes = if dot2.attrs.dot_lhs_contracting_dims.is_empty() && rank == 2 {
            vec![1_usize]
        } else {
            dot2.attrs.dot_lhs_contracting_dims.clone()
        };
        let pv_val_axes = if dot2.attrs.dot_rhs_contracting_dims.is_empty() && rank == 2 {
            vec![0_usize]
        } else {
            dot2.attrs.dot_rhs_contracting_dims.clone()
        };
        if dot2.attrs.dot_lhs_batch_dims != expected_batch
            || dot2.attrs.dot_rhs_batch_dims != expected_batch
            || pv_prob_axes != [rank - 1]
            || pv_val_axes != [rank - 2]
        {
            return Ok(None);
        }

        // 1. Peel optional `Convert(F32 -> Bf16)` on softmax probabilities `w`
        let mut quantize_probs_bf16 = false;
        let mut div_slot = index.peel_identity(p_in_slot);
        if let Some(conv_b) = index.get(div_slot)
            && conv_b.opcode == TpuOpCode::Convert
            && let Some(&src) = conv_b.operand_slots.first()
        {
            if conv_b
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.element_type == ElementType::Bf16)
            {
                quantize_probs_bf16 = true;
            }
            div_slot = index.peel_identity(src);
        }

        // 2. Match `DivF32(exp_scores, ReduceSumF32(exp_scores, axis = rank - 1))`
        let Some(div_b) = index.get(div_slot) else {
            return Ok(None);
        };
        if div_b.opcode != TpuOpCode::DivF32 || div_b.operand_slots.len() != 2 {
            return Ok(None);
        }
        let exp_slot =
            index.peel_identity(div_b.operand_slots.first().copied().unwrap_or(usize::MAX));
        let denom_slot =
            index.peel_bcast_or_reshape(div_b.operand_slots.get(1).copied().unwrap_or(usize::MAX));
        let Some(denom_b) = index.get(denom_slot) else {
            return Ok(None);
        };
        if denom_b.opcode != TpuOpCode::ReduceSumF32
            || denom_b.attrs.reduce_dims != [rank - 1]
            || denom_b
                .operand_slots
                .first()
                .map(|&s| index.peel_identity(s))
                != Some(exp_slot)
        {
            return Ok(None);
        }

        // 3. Match `ExpF32(SubF32(masked_scores, ReduceMax(masked_scores, axis = rank - 1)))`
        let Some(exp_b) = index.get(exp_slot) else {
            return Ok(None);
        };
        if exp_b.opcode != TpuOpCode::ExpF32 {
            return Ok(None);
        }
        let shifted_slot =
            index.peel_identity(exp_b.operand_slots.first().copied().unwrap_or(usize::MAX));
        let Some(shifted_b) = index.get(shifted_slot) else {
            return Ok(None);
        };
        let scores_after_mask =
            if shifted_b.opcode == TpuOpCode::SubF32 && shifted_b.operand_slots.len() == 2 {
                let sc_s = index.peel_identity(
                    shifted_b
                        .operand_slots
                        .first()
                        .copied()
                        .unwrap_or(usize::MAX),
                );
                let mut max_s = index.peel_bcast_or_reshape(
                    shifted_b
                        .operand_slots
                        .get(1)
                        .copied()
                        .unwrap_or(usize::MAX),
                );
                if let Some(clamp_b) = index.get(max_s)
                    && clamp_b.opcode == TpuOpCode::MaxF32
                    && clamp_b.operand_slots.len() == 2
                {
                    let m0 = clamp_b.operand_slots.first().copied().unwrap_or(usize::MAX);
                    let m1 = clamp_b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
                    if index.uniform_scalar_f32(m0).is_some_and(|v| v <= -1.0e30) {
                        max_s = index.peel_bcast_or_reshape(m1);
                    } else if index.uniform_scalar_f32(m1).is_some_and(|v| v <= -1.0e30) {
                        max_s = index.peel_bcast_or_reshape(m0);
                    }
                }
                let Some(max_b) = index.get(max_s) else {
                    return Ok(None);
                };
                let is_reduce_max = max_b.opcode == TpuOpCode::ReduceMax
                    || (max_b.opcode == TpuOpCode::ReduceSumF32
                        && max_b.attrs.reduce_op_kind == crate::types::CollectiveReductionOp::Max);
                if !is_reduce_max
                    || max_b.attrs.reduce_dims != [rank - 1]
                    || max_b.operand_slots.first().map(|&s| index.peel_identity(s)) != Some(sc_s)
                {
                    return Ok(None);
                }
                sc_s
            } else {
                return Ok(None);
            };

        let q_seq_len =
            usize::try_from(p_sh_dot2.dims.get(rank - 2).copied().unwrap_or(0)).unwrap_or(0);
        let kv_seq_len =
            usize::try_from(p_sh_dot2.dims.get(rank - 1).copied().unwrap_or(0)).unwrap_or(0);

        // 4. Peel optional causal or boolean `Select(mask, scaled_scores, -large)`
        let mut mask_kind = AttentionMaskKind::Unmasked;
        let mut explicit_mask_slot: Option<(usize, Shape)> = None;
        let mut pre_mask_slot = scores_after_mask;
        if let Some(sel_b) = index.get(pre_mask_slot)
            && sel_b.opcode == TpuOpCode::Select
            && sel_b.operand_slots.len() == 3
        {
            let cond_s = sel_b.operand_slots.first().copied().unwrap_or(usize::MAX);
            let true_s = sel_b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            let false_s = sel_b.operand_slots.get(2).copied().unwrap_or(usize::MAX);
            if index
                .uniform_scalar_f32(false_s)
                .is_some_and(|v| v <= -1.0e4)
            {
                if index.is_static_causal_tril_mask(cond_s, q_seq_len, kv_seq_len) {
                    mask_kind = AttentionMaskKind::CausalLowerTriangular;
                } else {
                    mask_kind = AttentionMaskKind::ExplicitBooleanMask;
                    let mask_sh = sel_b
                        .attrs
                        .input_shapes
                        .first()
                        .cloned()
                        .unwrap_or_else(|| Shape {
                            element_type: ElementType::Pred,
                            dims: p_sh_dot2.dims.clone(),
                            dynamic_dims: vec![false; rank],
                            layout: MemoryLayout::default_tpu_tiled(rank),
                        });
                    explicit_mask_slot = Some((cond_s, mask_sh));
                }
                pre_mask_slot = index.peel_identity(true_s);
            }
        }

        // 5. Peel optional post-dot scalar scale (`MulF32(dot1, scale)` or `DivF32(dot1, inv_scale)`)
        let mut scale = 1.0_f32;
        let mut dot1_slot = pre_mask_slot;
        if let Some(sc_b) = index.get(dot1_slot)
            && matches!(sc_b.opcode, TpuOpCode::MulF32 | TpuOpCode::DivF32)
            && sc_b.operand_slots.len() == 2
        {
            let a = sc_b.operand_slots.first().copied().unwrap_or(usize::MAX);
            let b = sc_b.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if let Some(c) = index.uniform_scalar_f32(b) {
                scale = if sc_b.opcode == TpuOpCode::DivF32 {
                    1.0_f32 / c
                } else {
                    c
                };
                dot1_slot = index.peel_identity(a);
            } else if sc_b.opcode == TpuOpCode::MulF32
                && let Some(c) = index.uniform_scalar_f32(a)
            {
                scale = c;
                dot1_slot = index.peel_identity(b);
            }
        }

        // 6. Match `dot1 = DotGeneralF32(Q, K)`
        let Some(dot1) = index.get(dot1_slot) else {
            return Ok(None);
        };
        if dot1.opcode != TpuOpCode::DotGeneralF32 || dot1.operand_slots.len() != 2 {
            return Ok(None);
        }
        let Some(q_sh_dot1) = dot1.attrs.input_shapes.first() else {
            return Ok(None);
        };
        let Some(k_sh_dot1) = dot1.attrs.input_shapes.get(1) else {
            return Ok(None);
        };
        if q_sh_dot1.dims.len() != rank || k_sh_dot1.dims.len() != rank {
            return Ok(None);
        }
        let qk_query_axes = if dot1.attrs.dot_lhs_contracting_dims.is_empty() && rank == 2 {
            vec![1_usize]
        } else {
            dot1.attrs.dot_lhs_contracting_dims.clone()
        };
        let qk_key_axes = if dot1.attrs.dot_rhs_contracting_dims.is_empty() && rank == 2 {
            vec![0_usize]
        } else {
            dot1.attrs.dot_rhs_contracting_dims.clone()
        };
        if dot1.attrs.dot_lhs_batch_dims != expected_batch
            || dot1.attrs.dot_rhs_batch_dims != expected_batch
            || qk_query_axes != [rank - 1]
        {
            return Ok(None);
        }

        // Peel Q (including optional pre-scaled Q `MulF32(q, scale)` and optional `Convert(Bf16 -> F32)`)
        let mut q_slot =
            index.peel_identity(dot1.operand_slots.first().copied().unwrap_or(usize::MAX));
        let mut q_shape = q_sh_dot1.clone();
        if let Some(qb) = index.get(q_slot)
            && qb.opcode == TpuOpCode::MulF32
            && qb.operand_slots.len() == 2
        {
            let qa = qb.operand_slots.first().copied().unwrap_or(usize::MAX);
            let qk = qb.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if let Some(c) = index.uniform_scalar_f32(qk) {
                scale *= c;
                q_shape = qb.attrs.input_shapes.first().cloned().unwrap_or(q_shape);
                q_slot = index.peel_identity(qa);
            } else if let Some(c) = index.uniform_scalar_f32(qa) {
                scale *= c;
                q_shape = qb.attrs.input_shapes.get(1).cloned().unwrap_or(q_shape);
                q_slot = index.peel_identity(qk);
            }
        }
        if let Some(qb) = index.get(q_slot)
            && qb.opcode == TpuOpCode::Convert
            && let Some(&q_orig) = qb.operand_slots.first()
            && let Some(q_in_sh) = qb.attrs.input_shapes.first()
            && q_in_sh.dims == q_shape.dims
        {
            q_slot = index.peel_identity(q_orig);
            q_shape = q_in_sh.clone();
        }

        // Peel K & V (including optional Transpose and GQA `repeat`)
        let (k_slot, k_shape, k_rep, k_was_transposed) = index.peel_kv_source(
            dot1.operand_slots.get(1).copied().unwrap_or(usize::MAX),
            k_sh_dot1,
        );
        // Either `dot1` contracted `rank - 1` directly (`einsum('...qd,...kd->...qk')`),
        // or `dot1` contracted `rank - 2` on a transposed `K^T` (`matmul(Q, K.swapaxes(-1, -2))`).
        let k_layout_valid = (qk_key_axes == [rank - 1] && !k_was_transposed)
            || (qk_key_axes == [rank - 2] && k_was_transposed);
        if !k_layout_valid {
            return Ok(None);
        }
        let (v_slot, v_shape, v_rep, v_was_transposed) = index.peel_kv_source(v_in_slot, v_sh_dot2);
        if v_was_transposed || k_shape.dims != v_shape.dims {
            return Ok(None);
        }

        let (batch_size, num_q_heads, num_kv_heads, head_dim) = match rank {
            2 => (
                1_usize,
                1_usize,
                1_usize,
                usize::try_from(q_shape.dims.get(1).copied().unwrap_or(0)).unwrap_or(0),
            ),
            3 => (
                usize::try_from(q_shape.dims.first().copied().unwrap_or(0)).unwrap_or(0),
                1_usize,
                1_usize,
                usize::try_from(q_shape.dims.get(2).copied().unwrap_or(0)).unwrap_or(0),
            ),
            _ => (
                usize::try_from(q_shape.dims.first().copied().unwrap_or(0)).unwrap_or(0),
                usize::try_from(q_shape.dims.get(1).copied().unwrap_or(0)).unwrap_or(0),
                usize::try_from(k_shape.dims.get(1).copied().unwrap_or(0)).unwrap_or(0),
                usize::try_from(q_shape.dims.get(3).copied().unwrap_or(0)).unwrap_or(0),
            ),
        };
        let v_head_dim =
            usize::try_from(v_shape.dims.get(rank - 1).copied().unwrap_or(0)).unwrap_or(0);
        if batch_size == 0 || head_dim == 0 || v_head_dim != head_dim {
            return Ok(None);
        }

        let (gqa_ratio, _, _) = validate_flash_attention_tiling(
            "flash_attention_fusion",
            num_q_heads,
            num_kv_heads,
            q_seq_len,
            kv_seq_len,
            head_dim,
            scoped_vmem_limit_kib,
        )?;

        let elided_repeats = usize::from(k_rep) + usize::from(v_rep);
        Ok(Some(MatchedFlashAttention {
            dot2_bundle_idx: dot2_idx,
            q_slot,
            q_shape,
            k_slot,
            k_shape,
            v_slot,
            v_shape,
            explicit_mask_slot,
            attr: FlashAttentionFusionAttr {
                batch_size,
                num_q_heads,
                num_kv_heads,
                gqa_ratio,
                q_seq_len,
                kv_seq_len,
                head_dim,
                scale_bits: scale.to_bits(),
                mask_kind,
                quantize_probs_bf16,
            },
            elided_repeats,
        }))
    }
}

/// Prunes pure side-effect-free [`TpuInstructionBundle`]s that are no longer transitively reachable
/// from `output_slots` and renumbers `pc_offset` sequentially.
///
/// # Arguments
///
/// * `bundles` - Mutable instruction stream to prune.
/// * `output_slots` - Live-out program output slots.
pub fn prune_dead_pure_bundles(bundles: &mut Vec<TpuInstructionBundle>, output_slots: &[usize]) {
    if output_slots.is_empty() {
        return;
    }
    let mut live: BTreeSet<usize> = output_slots.iter().copied().collect();
    for b in bundles.iter().rev() {
        let out_live = (0..=b.attrs.extra_output_shapes.len())
            .any(|off| live.contains(&(b.output_slot + off)));
        if b.opcode.has_side_effects() || out_live {
            live.insert(b.output_slot);
            for &op in &b.operand_slots {
                live.insert(op);
            }
            for sub in &b.attrs.sub_computations {
                for sb in sub {
                    for &op in &sb.operand_slots {
                        live.insert(op);
                    }
                }
            }
        }
    }
    bundles.retain(|b| {
        b.opcode.has_side_effects()
            || (0..=b.attrs.extra_output_shapes.len())
                .any(|off| live.contains(&(b.output_slot + off)))
    });
    for (idx, b) in bundles.iter_mut().enumerate() {
        b.pc_offset = u32::try_from(idx).unwrap_or(0);
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::compiler::CompiledProgram;

    #[test]
    fn test_validate_flash_attention_tiling_ok_and_errors() {
        let ok_gqa = validate_flash_attention_tiling("gqa_ok", 8, 2, 256, 256, 64, 16_384);
        assert_eq!(
            ok_gqa.ok().map(|(r, bq, bkv)| (r.as_usize(), bq, bkv)),
            Some((4, 64, 64))
        );
        let ok_default_vmem = validate_flash_attention_tiling("def_vmem", 4, 4, 32, 32, 64, 0);
        assert_eq!(
            ok_default_vmem
                .ok()
                .map(|(r, bq, bkv)| (r.as_usize(), bq, bkv)),
            Some((1, 32, 32))
        );

        // Zero dim error
        assert!(matches!(
            validate_flash_attention_tiling("zero_dim", 8, 2, 256, 256, 0, 16_384),
            Err(LibTpuError::FlashAttentionTilingError(_))
        ));
        // Non-divisible GQA head ratio error
        assert!(matches!(
            validate_flash_attention_tiling("bad_ratio", 7, 2, 256, 256, 64, 16_384),
            Err(LibTpuError::FlashAttentionTilingError(_))
        ));
        // VMEM scratchpad overflow error (1 KiB limit vs ~132 KiB tile working set)
        assert!(matches!(
            validate_flash_attention_tiling("vmem_small", 8, 2, 256, 256, 64, 1),
            Err(LibTpuError::FlashAttentionTilingError(_))
        ));
    }

    #[test]
    fn test_gqa_causal_flash_attention_mlir_pattern_fusion_and_vmem_fallback() {
        let gqa_mlir = r"
module @gqa_flash_test {
  func.func @main(
    %qf: tensor<2x8x256x64xbf16>,
    %kf: tensor<2x2x256x64xbf16>,
    %vf: tensor<2x2x256x64xbf16>
  ) -> tensor<16x4xf32> {
    %kb = stablehlo.broadcast_in_dim %kf, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
    %kr = stablehlo.reshape %kb : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
    %vb = stablehlo.broadcast_in_dim %vf, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
    %vr = stablehlo.reshape %vb : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
    %raw_sc = stablehlo.dot_general %qf, %kr, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x8x256x64xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x256xf32>
    %c_scale = stablehlo.constant dense<0.125> : tensor<f32>
    %b_scale = stablehlo.broadcast_in_dim %c_scale, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
    %sc = stablehlo.multiply %raw_sc, %b_scale : tensor<2x8x256x256xf32>
    %i0 = stablehlo.iota dim = 0 : tensor<256x256xi32>
    %i1 = stablehlo.iota dim = 1 : tensor<256x256xi32>
    %tril = stablehlo.compare GE, %i0, %i1 : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
    %mask4 = stablehlo.broadcast_in_dim %tril, dims = [2, 3] : (tensor<256x256xi1>) -> tensor<2x8x256x256xi1>
    %c_neg = stablehlo.constant dense<-1.0e9> : tensor<f32>
    %b_neg = stablehlo.broadcast_in_dim %c_neg, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
    %msc = stablehlo.select %mask4, %sc, %b_neg : (tensor<2x8x256x256xi1>, tensor<2x8x256x256xf32>, tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xf32>
    %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %rmax0 = stablehlo.reduce(%msc init: %ninf) applies stablehlo.maximum across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
    %bninf = stablehlo.broadcast_in_dim %ninf, dims = [] : (tensor<f32>) -> tensor<2x8x256xf32>
    %rmax = stablehlo.maximum %bninf, %rmax0 : tensor<2x8x256xf32>
    %bmax = stablehlo.broadcast_in_dim %rmax, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x256xf32>
    %sh = stablehlo.subtract %msc, %bmax : tensor<2x8x256x256xf32>
    %ex = stablehlo.exponential %sh : tensor<2x8x256x256xf32>
    %cz = stablehlo.constant dense<0.0> : tensor<f32>
    %rsum = stablehlo.reduce(%ex init: %cz) applies stablehlo.add across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
    %bsum = stablehlo.broadcast_in_dim %rsum, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x256xf32>
    %probs = stablehlo.divide %ex, %bsum : tensor<2x8x256x256xf32>
    %w_bf16 = stablehlo.convert %probs : (tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xbf16>
    %o = stablehlo.dot_general %w_bf16, %vr, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x8x256x256xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x64xf32>
    %sl = stablehlo.slice %o [0:1, 0:1, 0:16, 0:4] : (tensor<2x8x256x64xf32>) -> tensor<1x1x16x4xf32>
    %out = stablehlo.reshape %sl : (tensor<1x1x16x4xf32>) -> tensor<16x4xf32>
    func.return %out : tensor<16x4xf32>
  }
}
";
        let prog = CompiledProgram::compile("mlir", gqa_mlir.as_bytes(), b"");
        assert!(prog.is_ok());
        if let Ok(mut p) = prog {
            let mut fallback_bundles = p.instruction_bundles.clone();
            let fb_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(
                &mut fallback_bundles,
                &p.output_slots,
                1,
            );
            // If `CompiledProgram::compile` already fused it, `p.instruction_bundles` has `FlashAttentionFused`;
            // otherwise `fuse_instruction_bundles` with `16_384` fuses it now!
            let already_fused = p
                .instruction_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::FlashAttentionFused);
            if !already_fused {
                assert_eq!(fb_rep.vmem_fallback_count, 1);
                let rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles(
                    &mut p.instruction_bundles,
                    &p.output_slots,
                    16_384,
                );
                assert_eq!(rep.fused_attention_ops, 1);
                assert_eq!(rep.elided_gqa_kv_repeats, 2);
                assert_eq!(rep.folded_causal_masks, 1);
            }
            assert!(
                p.instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::FlashAttentionFused)
            );
        }
    }

    #[test]
    fn test_jax_012_multifunc_call_tril_where_gqa_flash_attention_fusion() {
        let jax_012_gqa = r"
module @jit__gqa_flash {
  func.func public @main(%arg0: tensor<2x8x256x64xbf16>, %arg1: tensor<2x2x256x64xbf16>, %arg2: tensor<2x2x256x64xbf16>) -> tensor<16x4xf32> {
    %0 = stablehlo.broadcast_in_dim %arg1, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
    %1 = stablehlo.reshape %0 : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
    %2 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1, 3, 4] : (tensor<2x2x256x64xbf16>) -> tensor<2x2x4x256x64xbf16>
    %3 = stablehlo.reshape %2 : (tensor<2x2x4x256x64xbf16>) -> tensor<2x8x256x64xbf16>
    %4 = stablehlo.dot_general %arg0, %1, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<2x8x256x64xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x256xf32>
    %cst = stablehlo.constant dense<1.250000e-01> : tensor<f32>
    %5 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
    %6 = stablehlo.multiply %4, %5 : tensor<2x8x256x256xf32>
    %c = stablehlo.constant dense<true> : tensor<i1>
    %7 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<256x256xi1>
    %8 = call @tril(%7) : (tensor<256x256xi1>) -> tensor<256x256xi1>
    %cst_0 = stablehlo.constant dense<-1.000000e+09> : tensor<f32>
    %9 = call @_where(%8, %6, %cst_0) : (tensor<256x256xi1>, tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256x256xf32>
    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %10 = stablehlo.reduce(%9 init: %cst_1) applies stablehlo.maximum across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
    %cst_2 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %11 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<2x8x256xf32>
    %12 = stablehlo.maximum %11, %10 : tensor<2x8x256xf32>
    %13 = stablehlo.broadcast_in_dim %12, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x1xf32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2, 3] : (tensor<2x8x256x1xf32>) -> tensor<2x8x256x256xf32>
    %15 = stablehlo.subtract %9, %14 : tensor<2x8x256x256xf32>
    %16 = stablehlo.exponential %15 : tensor<2x8x256x256xf32>
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %17 = stablehlo.reduce(%16 init: %cst_3) applies stablehlo.add across dimensions = [3] : (tensor<2x8x256x256xf32>, tensor<f32>) -> tensor<2x8x256xf32>
    %18 = stablehlo.broadcast_in_dim %17, dims = [0, 1, 2] : (tensor<2x8x256xf32>) -> tensor<2x8x256x1xf32>
    %19 = stablehlo.broadcast_in_dim %18, dims = [0, 1, 2, 3] : (tensor<2x8x256x1xf32>) -> tensor<2x8x256x256xf32>
    %20 = stablehlo.divide %16, %19 : tensor<2x8x256x256xf32>
    %21 = stablehlo.convert %20 : (tensor<2x8x256x256xf32>) -> tensor<2x8x256x256xbf16>
    %22 = stablehlo.dot_general %21, %3, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<2x8x256x256xbf16>, tensor<2x8x256x64xbf16>) -> tensor<2x8x256x64xf32>
    %23 = stablehlo.slice %22 [0:1, 0:1, 0:16, 0:4] : (tensor<2x8x256x64xf32>) -> tensor<1x1x16x4xf32>
    %24 = stablehlo.reshape %23 : (tensor<1x1x16x4xf32>) -> tensor<16x4xf32>
    return %24 : tensor<16x4xf32>
  }
  func.func private @tril(%arg0: tensor<256x256xi1>) -> tensor<256x256xi1> {
    %0 = stablehlo.iota dim = 0 : tensor<256x256xi32>
    %c = stablehlo.constant dense<0> : tensor<i32>
    %1 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i32>) -> tensor<256x256xi32>
    %2 = stablehlo.add %0, %1 : tensor<256x256xi32>
    %3 = stablehlo.iota dim = 1 : tensor<256x256xi32>
    %4 = stablehlo.compare GE, %2, %3, SIGNED : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
    %c_0 = stablehlo.constant dense<false> : tensor<i1>
    %5 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i1>) -> tensor<256x256xi1>
    %6 = stablehlo.select %4, %arg0, %5 : tensor<256x256xi1>, tensor<256x256xi1>
    return %6 : tensor<256x256xi1>
  }
  func.func private @_where(%arg0: tensor<256x256xi1>, %arg1: tensor<2x8x256x256xf32>, %arg2: tensor<f32>) -> tensor<2x8x256x256xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [2, 3] : (tensor<256x256xi1>) -> tensor<2x8x256x256xi1>
    %1 = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f32>) -> tensor<2x8x256x256xf32>
    %2 = stablehlo.select %0, %arg1, %1 : tensor<256x256xi1>, tensor<2x8x256x256xf32>
    return %2 : tensor<2x8x256x256xf32>
  }
}
";
        let jax_prog = CompiledProgram::compile("mlir", jax_012_gqa.as_bytes(), b"");
        assert!(jax_prog.is_ok());
        if let Ok(jp) = jax_prog {
            assert!(jp.instruction_bundles.len() <= 3);
            assert_eq!(
                jp.instruction_bundles.first().map(|b| b.opcode),
                Some(TpuOpCode::FlashAttentionFused)
            );
        }
    }
}
