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
    pub fn fuse_instruction_bundles(
        &self,
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
        scoped_vmem_limit_kib: u64,
    ) -> FlashAttentionFusionReport {
        self.fuse_instruction_bundles_with_options(
            bundles,
            output_slots,
            scoped_vmem_limit_kib,
            !crate::config::resolved_global_init_config().disable_dead_output_elision(),
        )
    }

    /// Scans `bundles` for decomposed `SDPA` / `MHA` / `GQA` subgraphs with an explicit
    /// `fold_epilogue_slices` toggle controlling single-consumer 4D `Slice` folding.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable lowered [`TpuInstructionBundle`] stream.
    /// * `output_slots` - Live-out program output slots that must remain defined.
    /// * `scoped_vmem_limit_kib` - Configured `--xla_tpu_scoped_vmem_limit_kib` budget.
    /// * `fold_epilogue_slices` - Whether to fold single-consumer 4D `Slice` epilogues.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn fuse_instruction_bundles_with_options(
        &self,
        bundles: &mut Vec<TpuInstructionBundle>,
        output_slots: &[usize],
        scoped_vmem_limit_kib: u64,
        fold_epilogue_slices: bool,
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
                let candidate_res =
                    Self::try_match_at_dot2(&index, b_idx, dot2, scoped_vmem_limit_kib);
                match candidate_res {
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
            for target in bundles.iter_mut().skip(m.dot2_bundle_idx).take(1) {
                let out_sh = target.attrs.output_shape.clone().unwrap_or_else(|| Shape {
                    element_type: ElementType::F32,
                    dims: m.q_shape.dims.clone(),
                    dynamic_dims: vec![false; m.q_shape.dims.len()],
                    layout: MemoryLayout::default_tpu_tiled(m.q_shape.dims.len()),
                });
                let mut operands = vec![m.q_slot, m.k_slot, m.v_slot];
                let mut in_shapes = vec![m.q_shape.clone(), m.k_shape.clone(), m.v_shape.clone()];
                if let Some((ms, ref msh)) = m.explicit_mask_slot {
                    operands.push(ms);
                    in_shapes.push(msh.clone());
                }
                if m.attr.mask_kind == AttentionMaskKind::CausalLowerTriangular {
                    report.folded_causal_masks = report.folded_causal_masks.saturating_add(1);
                }
                report.elided_gqa_kv_repeats = report
                    .elided_gqa_kv_repeats
                    .saturating_add(m.elided_repeats);
                report.fused_attention_ops = report.fused_attention_ops.saturating_add(1);

                let prev_precision_mode = target.attrs.precision_mode;
                target.opcode = TpuOpCode::FlashAttentionFused;
                target.operand_slots = operands;
                target.attrs = InstructionAttrs {
                    input_shapes: in_shapes,
                    output_shape: Some(out_sh),
                    precision_mode: prev_precision_mode,
                    custom_call_target: String::from("tpu.flash_attention_vmem_fused"),
                    flash_attention: Some(m.attr),
                    ..InstructionAttrs::default()
                };
            }
        }

        prune_dead_pure_bundles(bundles, output_slots);

        if fold_epilogue_slices {
            Self::fold_single_consumer_4d_slices(bundles, output_slots);
            prune_dead_pure_bundles(bundles, output_slots);
        }
        report
    }

    /// Decodes a `TpuOpCode::Constant` integer (`S32` or `S64`) vector defining `slot`, peeling
    /// constant `Identity`, `Reshape`, `Convert`, `BroadcastInDim`, and `Concatenate` chains.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice.
    /// * `slot` - Register slot produced by a constant index expression.
    fn decode_const_nonneg_indices(
        bundles: &[TpuInstructionBundle],
        slot: usize,
    ) -> Option<Vec<usize>> {
        Self::decode_const_nonneg_indices_bounded(bundles, slot, 4)
    }

    /// Bounded recursive constant index decoder used by [`Self::decode_const_nonneg_indices`].
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice.
    /// * `slot` - Register slot produced by a constant index expression.
    /// * `depth` - Remaining recursion budget (`0` terminates cyclic or deep chains).
    fn decode_const_nonneg_indices_bounded(
        bundles: &[TpuInstructionBundle],
        slot: usize,
        depth: usize,
    ) -> Option<Vec<usize>> {
        if depth == 0 {
            return None;
        }
        let cb = bundles.iter().find(|b| b.output_slot == slot)?;
        let shape_elems = cb
            .attrs
            .output_shape
            .as_ref()
            .map_or(0, Shape::element_count);
        match cb.opcode {
            TpuOpCode::Constant => {
                let et = cb
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(ElementType::S32, |s| s.element_type);
                let raw = &cb.attrs.constant_bytes;
                let mut out = if et == ElementType::S64 && !raw.is_empty() && (raw.len() % 8) == 0 {
                    raw.chunks_exact(8)
                        .map(|ch| {
                            let &[b0, b1, b2, b3, b4, b5, b6, b7] =
                                ch.first_chunk::<8>().unwrap_or(&[0_u8; 8]);
                            usize::try_from(
                                i64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]).max(0),
                            )
                            .unwrap_or(0)
                        })
                        .collect::<Vec<usize>>()
                } else if et == ElementType::S32 && !raw.is_empty() && (raw.len() % 4) == 0 {
                    raw.chunks_exact(4)
                        .map(|ch| {
                            let &[b0, b1, b2, b3] = ch.first_chunk::<4>().unwrap_or(&[0_u8; 4]);
                            usize::try_from(i32::from_le_bytes([b0, b1, b2, b3]).max(0))
                                .unwrap_or(0)
                        })
                        .collect::<Vec<usize>>()
                } else {
                    return None;
                };
                if out.len() == 1 && shape_elems > 1 && shape_elems <= 16 {
                    let splat = out.first().copied().unwrap_or(0);
                    out.resize(shape_elems, splat);
                }
                Some(out)
            }
            TpuOpCode::Identity
            | TpuOpCode::Reshape
            | TpuOpCode::Convert
            | TpuOpCode::BroadcastInDim => {
                let &src = cb.operand_slots.first()?;
                let mut out = Self::decode_const_nonneg_indices_bounded(bundles, src, depth - 1)?;
                if out.len() == 1 && shape_elems > 1 && shape_elems <= 16 {
                    let splat = out.first().copied().unwrap_or(0);
                    out.resize(shape_elems, splat);
                }
                Some(out)
            }
            TpuOpCode::Concatenate if !cb.operand_slots.is_empty() => {
                let mut combined = Vec::new();
                for &op_s in &cb.operand_slots {
                    let part = Self::decode_const_nonneg_indices_bounded(bundles, op_s, depth - 1)?;
                    combined.extend_from_slice(&part);
                }
                Some(combined)
            }
            _ => None,
        }
    }

    /// Extracts a 4D unit-stride `(starts, limits, strides, out_shape, out_slot)` window from a
    /// consumer `Slice`, constant-offset `DynamicSlice`, or constant-index `Gather` bundle.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice.
    /// * `fa_dims` - 4D `[B, H_q, Q, D]` output extents of the producer `FlashAttentionFused`.
    /// * `sl_b` - Candidate consumer [`TpuInstructionBundle`].
    #[allow(clippy::type_complexity)]
    fn extract_4d_consumer_window(
        bundles: &[TpuInstructionBundle],
        fa_dims: [usize; 4],
        sl_b: &TpuInstructionBundle,
    ) -> Option<(Vec<usize>, Vec<usize>, Vec<usize>, Option<Shape>, usize)> {
        if sl_b.opcode == TpuOpCode::Slice && sl_b.operand_slots.len() == 1 {
            let starts = &sl_b.attrs.slice_starts;
            let limits = &sl_b.attrs.slice_limits;
            let strides = &sl_b.attrs.slice_strides;
            let unit_strides = strides.is_empty() || strides.iter().all(|&s| s <= 1);
            if starts.len() == 4
                && limits.len() == 4
                && unit_strides
                && starts.iter().zip(limits).all(|(&s, &l)| l > s)
            {
                return Some((
                    starts.clone(),
                    limits.clone(),
                    strides.clone(),
                    sl_b.attrs.output_shape.clone(),
                    sl_b.output_slot,
                ));
            }
            return None;
        }
        if sl_b.opcode == TpuOpCode::DynamicSlice && sl_b.operand_slots.len() == 5 {
            let out_sh = sl_b.attrs.output_shape.as_ref()?;
            if out_sh.dims.len() != 4 {
                return None;
            }
            let mut starts = Vec::with_capacity(4);
            let mut limits = Vec::with_capacity(4);
            for (ax, &in_ext) in fa_dims.iter().enumerate() {
                let out_ext = usize::try_from(out_sh.dims.get(ax).copied().unwrap_or(0))
                    .ok()
                    .filter(|&e| e > 0 && e <= in_ext)?;
                let idx_slot = sl_b.operand_slots.get(ax + 1).copied()?;
                let idx_val = *Self::decode_const_nonneg_indices(bundles, idx_slot)?.first()?;
                let st = idx_val.min(in_ext - out_ext);
                starts.push(st);
                limits.push(st + out_ext);
            }
            return Some((
                starts,
                limits,
                vec![1, 1, 1, 1],
                Some(out_sh.clone()),
                sl_b.output_slot,
            ));
        }
        if sl_b.opcode == TpuOpCode::Gather
            && sl_b.operand_slots.len() == 2
            && sl_b.attrs.gather_operand_batching_dims.is_empty()
            && sl_b.attrs.gather_slice_sizes.len() == 4
            && sl_b
                .attrs
                .gather_offset_dims
                .windows(2)
                .all(|w| w.first() < w.get(1))
        {
            let out_sh = sl_b.attrs.output_shape.as_ref()?;
            let idx_slot = sl_b.operand_slots.get(1).copied()?;
            let idx_vals = Self::decode_const_nonneg_indices(bundles, idx_slot)?;
            let start_map: Vec<usize> = if sl_b.attrs.gather_start_index_map.is_empty() {
                (0..idx_vals.len().min(4)).collect()
            } else {
                sl_b.attrs.gather_start_index_map.clone()
            };
            if idx_vals.len() != start_map.len() {
                return None;
            }
            let mut starts = Vec::with_capacity(4);
            let mut limits = Vec::with_capacity(4);
            let mut win_elems = 1_usize;
            for (ax, &in_ext) in fa_dims.iter().enumerate() {
                let sz = sl_b
                    .attrs
                    .gather_slice_sizes
                    .get(ax)
                    .copied()
                    .filter(|&e| e > 0 && e <= in_ext)?;
                let raw_st = start_map
                    .iter()
                    .position(|&m| m == ax)
                    .and_then(|pos| idx_vals.get(pos).copied())
                    .unwrap_or(0);
                let st = raw_st.min(in_ext - sz);
                starts.push(st);
                limits.push(st + sz);
                win_elems = win_elems.saturating_mul(sz);
            }
            if out_sh.element_count() == win_elems {
                return Some((
                    starts,
                    limits,
                    vec![1, 1, 1, 1],
                    Some(out_sh.clone()),
                    sl_b.output_slot,
                ));
            }
        }
        None
    }

    /// Refines an already-folded `[b0..b1, h0..h1, q0..q1, d0..d1]` window with a subsequent
    /// unit-stride 2D (`[sq0..sq1, sd0..sd1]` when `b1 - b0 == 1 && h1 - h0 == 1`) or 4D `Slice`.
    ///
    /// # Arguments
    ///
    /// * `cur_starts` - Existing 4D `[b0, h0, q0, d0]` inclusive starts.
    /// * `cur_limits` - Existing 4D `[b1, h1, q1, d1]` exclusive limits.
    /// * `sl_b` - Secondary consumer [`TpuInstructionBundle`] (`TpuOpCode::Slice`).
    #[allow(clippy::type_complexity)]
    fn refine_folded_4d_slice_window(
        cur_starts: &[usize],
        cur_limits: &[usize],
        sl_b: &TpuInstructionBundle,
    ) -> Option<(Vec<usize>, Vec<usize>, Option<Shape>, usize)> {
        if sl_b.opcode != TpuOpCode::Slice || sl_b.operand_slots.len() != 1 {
            return None;
        }
        let &[b0, h0, q0, d0] = cur_starts.first_chunk::<4>()?;
        let &[b1, h1, q1, d1] = cur_limits.first_chunk::<4>()?;
        let s2 = &sl_b.attrs.slice_starts;
        let l2 = &sl_b.attrs.slice_limits;
        let st2 = &sl_b.attrs.slice_strides;
        let unit_strides = st2.is_empty() || st2.iter().all(|&s| s <= 1);
        if !unit_strides || s2.len() != l2.len() || !s2.iter().zip(l2).all(|(&s, &l)| l > s) {
            return None;
        }
        if s2.len() == 2 && (b1 - b0) == 1 && (h1 - h0) == 1 {
            let &[sq0, sd0] = s2.first_chunk::<2>()?;
            let &[sq1, sd1] = l2.first_chunk::<2>()?;
            if sq1 <= (q1 - q0) && sd1 <= (d1 - d0) {
                return Some((
                    vec![b0, h0, q0 + sq0, d0 + sd0],
                    vec![b1, h1, q0 + sq1, d0 + sd1],
                    sl_b.attrs.output_shape.clone(),
                    sl_b.output_slot,
                ));
            }
        } else if s2.len() == 4 {
            let &[sb0, sh0, sq0, sd0] = s2.first_chunk::<4>()?;
            let &[sb1, sh1, sq1, sd1] = l2.first_chunk::<4>()?;
            if sb1 <= (b1 - b0) && sh1 <= (h1 - h0) && sq1 <= (q1 - q0) && sd1 <= (d1 - d0) {
                return Some((
                    vec![b0 + sb0, h0 + sh0, q0 + sq0, d0 + sd0],
                    vec![b0 + sb1, h0 + sh1, q0 + sq1, d0 + sd1],
                    sl_b.attrs.output_shape.clone(),
                    sl_b.output_slot,
                ));
            }
        }
        None
    }

    /// Composes a secondary `Slice`, constant `DynamicSlice`, or constant-index `Gather` window
    /// onto an already-folded 4D `[b0..b1, h0..h1, q0..q1, d0..d1]` attention window.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Instruction bundle slice for constant index resolution.
    /// * `cur_starts` - Existing 4D `[b0, h0, q0, d0]` inclusive starts.
    /// * `cur_limits` - Existing 4D `[b1, h1, q1, d1]` exclusive limits.
    /// * `sl_b` - Secondary consumer [`TpuInstructionBundle`].
    #[allow(clippy::type_complexity)]
    fn compose_secondary_4d_consumer_window(
        bundles: &[TpuInstructionBundle],
        cur_starts: &[usize],
        cur_limits: &[usize],
        sl_b: &TpuInstructionBundle,
    ) -> Option<(Vec<usize>, Vec<usize>, Option<Shape>, usize)> {
        if sl_b.opcode == TpuOpCode::Slice {
            return Self::refine_folded_4d_slice_window(cur_starts, cur_limits, sl_b);
        }
        let cur_dims = [
            cur_limits
                .first()
                .copied()?
                .saturating_sub(*cur_starts.first()?),
            cur_limits
                .get(1)
                .copied()?
                .saturating_sub(*cur_starts.get(1)?),
            cur_limits
                .get(2)
                .copied()?
                .saturating_sub(*cur_starts.get(2)?),
            cur_limits
                .get(3)
                .copied()?
                .saturating_sub(*cur_starts.get(3)?),
        ];
        let (sub_s, sub_l, _, out_sh, out_slot) =
            Self::extract_4d_consumer_window(bundles, cur_dims, sl_b)?;
        let starts = cur_starts
            .iter()
            .zip(&sub_s)
            .map(|(&base, &rel)| base + rel)
            .collect();
        let limits = cur_starts
            .iter()
            .zip(&sub_l)
            .map(|(&base, &rel)| base + rel)
            .collect();
        Some((starts, limits, out_sh, out_slot))
    }

    /// Folds a single-consumer 4D unit-stride `Slice`, constant `DynamicSlice`, or constant-index
    /// `Gather` (plus any chained secondary `Slice`/`DynamicSlice`/`Gather`, such as JAX `o[0, 0, :16, :4]`
    /// lowering to either `Gather([0, 0]) -> Slice([0:16, 0:4])` or `Slice([0:2, 0:8, 0:16, 0:4]) -> Gather([0, 0])`)
    /// directly into a preceding non-live-out `TpuOpCode::FlashAttentionFused` bundle so only queried
    /// `(batch, head, q_row)` tiles run.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable instruction bundle stream.
    /// * `output_slots` - Live-out program output slots.
    #[allow(clippy::too_many_lines)]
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
            let Some((fa_out_slot, fa_dims)) = bundles
                .get(fa_idx)
                .filter(|fa_b| {
                    fa_b.opcode == TpuOpCode::FlashAttentionFused
                        && fa_b.attrs.slice_limits.is_empty()
                        && !output_slots.contains(&fa_b.output_slot)
                        && use_counts.get(&fa_b.output_slot).copied() == Some(1)
                })
                .and_then(|fa_b| {
                    let fa = fa_b.attrs.flash_attention.as_ref()?;
                    Some((
                        fa_b.output_slot,
                        [
                            fa.batch_size.max(1),
                            fa.num_q_heads.max(1),
                            fa.q_seq_len.max(1),
                            fa.head_dim.max(1),
                        ],
                    ))
                })
            else {
                continue;
            };
            let Some(sl_idx) = (fa_idx + 1..len).find(|&i| {
                bundles.get(i).is_some_and(|b| {
                    b.operand_slots.first().copied() == Some(fa_out_slot)
                        && matches!(
                            b.opcode,
                            TpuOpCode::Slice | TpuOpCode::DynamicSlice | TpuOpCode::Gather
                        )
                })
            }) else {
                continue;
            };
            let fold_info = bundles
                .get(sl_idx)
                .and_then(|sl_b| Self::extract_4d_consumer_window(bundles, fa_dims, sl_b));
            if let Some((mut starts, mut limits, strides, mut cur_out_sh, mut cur_out_slot)) =
                fold_info
            {
                for fa_mut in bundles.iter_mut().skip(fa_idx).take(1) {
                    fa_mut.attrs.slice_starts.clone_from(&starts);
                    fa_mut.attrs.slice_limits.clone_from(&limits);
                    fa_mut.attrs.slice_strides.clone_from(&strides);
                    if cur_out_sh.is_some() {
                        fa_mut.attrs.output_shape.clone_from(&cur_out_sh);
                    }
                    fa_mut.output_slot = cur_out_slot;
                }
                for sl_mut in bundles.iter_mut().skip(sl_idx).take(1) {
                    sl_mut.opcode = TpuOpCode::Identity;
                    sl_mut.operand_slots = vec![cur_out_slot];
                    sl_mut.output_slot = fa_out_slot;
                }

                // Follow chained single-consumer `Reshape` + secondary `Slice`/`DynamicSlice`/`Gather` windows.
                let mut search_from = sl_idx + 1;
                while !output_slots.contains(&cur_out_slot)
                    && use_counts.get(&cur_out_slot).copied() == Some(1)
                {
                    let mut mid_reshape: Option<(usize, usize)> = None;
                    let mut probe_slot = cur_out_slot;
                    if let Some((r_idx, r_out)) = bundles
                        .iter()
                        .enumerate()
                        .skip(search_from)
                        .find_map(|(i, b)| {
                            if b.opcode == TpuOpCode::Reshape
                                && b.operand_slots.as_slice() == [probe_slot]
                                && !output_slots.contains(&b.output_slot)
                                && use_counts.get(&b.output_slot).copied() == Some(1)
                            {
                                Some((i, b.output_slot))
                            } else {
                                None
                            }
                        })
                    {
                        mid_reshape = Some((r_idx, probe_slot));
                        probe_slot = r_out;
                        search_from = r_idx + 1;
                    }
                    if let Some(sl2_idx) = (search_from..len).find(|&i| {
                        bundles.get(i).is_some_and(|b| {
                            b.operand_slots.first().copied() == Some(probe_slot)
                                && matches!(
                                    b.opcode,
                                    TpuOpCode::Slice | TpuOpCode::DynamicSlice | TpuOpCode::Gather
                                )
                        })
                    }) && let Some((n_starts, n_limits, n_sh, sl2_out)) =
                        bundles.get(sl2_idx).and_then(|sl2_b| {
                            Self::compose_secondary_4d_consumer_window(
                                bundles, &starts, &limits, sl2_b,
                            )
                        })
                    {
                        starts = n_starts;
                        limits = n_limits;
                        cur_out_sh = n_sh;
                        let prev_probe = probe_slot;
                        cur_out_slot = sl2_out;
                        search_from = sl2_idx + 1;
                        for fa_mut in bundles.iter_mut().skip(fa_idx).take(1) {
                            fa_mut.attrs.slice_starts.clone_from(&starts);
                            fa_mut.attrs.slice_limits.clone_from(&limits);
                            if cur_out_sh.is_some() {
                                fa_mut.attrs.output_shape.clone_from(&cur_out_sh);
                            }
                            fa_mut.output_slot = cur_out_slot;
                        }
                        if let Some((r_idx, orig_slot)) = mid_reshape {
                            for r_mut in bundles.iter_mut().skip(r_idx).take(1) {
                                r_mut.opcode = TpuOpCode::Identity;
                                r_mut.operand_slots = vec![cur_out_slot];
                                r_mut.output_slot = orig_slot;
                            }
                        }
                        for sl2_mut in bundles.iter_mut().skip(sl2_idx).take(1) {
                            sl2_mut.opcode = TpuOpCode::Identity;
                            sl2_mut.operand_slots = vec![cur_out_slot];
                            sl2_mut.output_slot = prev_probe;
                        }
                    } else {
                        break;
                    }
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
                if let Some(sel_max_b) = index.get(max_s)
                    && sel_max_b.opcode == TpuOpCode::Select
                    && sel_max_b.operand_slots.len() == 3
                {
                    let t_slot = sel_max_b
                        .operand_slots
                        .get(1)
                        .copied()
                        .unwrap_or(usize::MAX);
                    let f_slot = sel_max_b
                        .operand_slots
                        .get(2)
                        .copied()
                        .unwrap_or(usize::MAX);
                    if index.uniform_scalar_f32(f_slot) == Some(0.0_f32) {
                        max_s = index.peel_bcast_or_reshape(t_slot);
                    }
                }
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

        let tiling_res = validate_flash_attention_tiling(
            "flash_attention_fusion",
            num_q_heads,
            num_kv_heads,
            q_seq_len,
            kv_seq_len,
            head_dim,
            scoped_vmem_limit_kib,
        );
        let (gqa_ratio, _, _) = tiling_res?;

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
    #[allow(clippy::too_many_lines)]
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

        // Cover `validate_flash_attention_tiling` zero-dim / bad-ratio / VMEM-limit rejections,
        // `BundleDefIndex` helpers (`peel_identity`, `uniform_scalar_f32` non-uniform, `peel_gqa_head_repeat` guards,
        // `is_static_causal_tril_mask` `And`/const/LE, `iota_axis_of` 1D/SubF32), rank-2/rank-3 SDPA, explicit boolean mask,
        // `MaxF32` clamp on `ReduceMax`, `DivF32` post-dot scale, pre-scaled Q `c * Q`, and `prune_dead_pure_bundles` empty output_slots:
        assert!(validate_flash_attention_tiling("t", 4, 2, 0, 16, 16, 0).is_err());
        assert!(validate_flash_attention_tiling("t", 3, 2, 16, 16, 16, 0).is_err());
        assert!(validate_flash_attention_tiling("t", 4, 2, 64, 64, 64, 1).is_err());

        let mut empty_prune = Vec::new();
        prune_dead_pure_bundles(&mut empty_prune, &[]);

        // Rank-2 SDPA with `DivF32(dot1, inv_scale)`, explicit boolean mask, `MaxF32(-1e37, ReduceMax)`, and VMEM overflow fallback
        let rank2_explicit_sdpa = r"
module @sdpa_r2 {
  func.func public @main(%q: tensor<8x16xf32>, %k: tensor<8x16xf32>, %v: tensor<8x16xf32>, %m: tensor<8x8xi1>) -> tensor<8x16xf32> {
    %sc = stablehlo.constant dense<4.0> : tensor<8x16xf32>
    %qs = stablehlo.multiply %sc, %q : tensor<8x16xf32>
    %kt = stablehlo.transpose %k, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
    %d1 = stablehlo.dot_general %qs, %kt, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %dv = stablehlo.constant dense<2.0> : tensor<8x8xf32>
    %ds = stablehlo.divide %d1, %dv : tensor<8x8xf32>
    %ninf = stablehlo.constant dense<-1.0e9> : tensor<8x8xf32>
    %ms = stablehlo.select %m, %ds, %ninf : tensor<8x8xi1>, tensor<8x8xf32>
    %init_min = stablehlo.constant dense<-3.4e38> : tensor<f32>
    %rmax = stablehlo.reduce(%ms init: %init_min) applies stablehlo.maximum across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
    %rb = stablehlo.broadcast_in_dim %rmax, dims = [0] : (tensor<8xf32>) -> tensor<8x8xf32>
    %clamp_c = stablehlo.constant dense<-1.0e32> : tensor<8x8xf32>
    %rc = stablehlo.maximum %clamp_c, %rb : tensor<8x8xf32>
    %sh = stablehlo.subtract %ms, %rc : tensor<8x8xf32>
    %ex = stablehlo.exponential %sh : tensor<8x8xf32>
    %init_z = stablehlo.constant dense<0.0> : tensor<f32>
    %rsum = stablehlo.reduce(%ex init: %init_z) applies stablehlo.add across dimensions = [1] : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
    %sb = stablehlo.broadcast_in_dim %rsum, dims = [0] : (tensor<8xf32>) -> tensor<8x8xf32>
    %pr = stablehlo.divide %ex, %sb : tensor<8x8xf32>
    %out = stablehlo.dot_general %pr, %v, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
    return %out : tensor<8x16xf32>
  }
}
";
        let r2_prog = CompiledProgram::compile("mlir", rank2_explicit_sdpa.as_bytes(), b"");
        assert!(r2_prog.is_ok());

        // Rank-3 SDPA with constant lower-triangular causal mask wrapped in `And(all_ones, mask)` and VMEM fallback (`scoped_vmem_limit_kib = 1`)
        let rank3_const_tril = r"
module @sdpa_r3 {
  func.func public @main(%q: tensor<2x4x8xf32>, %k: tensor<2x4x8xf32>, %v: tensor<2x4x8xf32>) -> tensor<2x4x8xf32> {
    %d1 = stablehlo.dot_general %q, %k, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<2x4x8xf32>, tensor<2x4x8xf32>) -> tensor<2x4x4xf32>
    %tr = stablehlo.constant dense<[[true, false, false, false], [true, true, false, false], [true, true, true, false], [true, true, true, true]]> : tensor<4x4xi1>
    %ones = stablehlo.constant dense<true> : tensor<4x4xi1>
    %and_m = stablehlo.and %ones, %tr : tensor<4x4xi1>
    %mb = stablehlo.broadcast_in_dim %and_m, dims = [1, 2] : (tensor<4x4xi1>) -> tensor<2x4x4xi1>
    %ninf = stablehlo.constant dense<-1.0e9> : tensor<2x4x4xf32>
    %ms = stablehlo.select %mb, %d1, %ninf : tensor<2x4x4xi1>, tensor<2x4x4xf32>
    %init_min = stablehlo.constant dense<-3.4e38> : tensor<f32>
    %rmax = stablehlo.reduce(%ms init: %init_min) applies stablehlo.maximum across dimensions = [2] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x4xf32>
    %rb = stablehlo.broadcast_in_dim %rmax, dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4x4xf32>
    %sh = stablehlo.subtract %ms, %rb : tensor<2x4x4xf32>
    %ex = stablehlo.exponential %sh : tensor<2x4x4xf32>
    %init_z = stablehlo.constant dense<0.0> : tensor<f32>
    %rsum = stablehlo.reduce(%ex init: %init_z) applies stablehlo.add across dimensions = [2] : (tensor<2x4x4xf32>, tensor<f32>) -> tensor<2x4xf32>
    %sb = stablehlo.broadcast_in_dim %rsum, dims = [0, 1] : (tensor<2x4xf32>) -> tensor<2x4x4xf32>
    %pr = stablehlo.divide %ex, %sb : tensor<2x4x4xf32>
    %out = stablehlo.dot_general %pr, %v, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
    return %out : tensor<2x4x8xf32>
  }
}
";
        let r3_prog = CompiledProgram::compile("mlir", rank3_const_tril.as_bytes(), b"");
        assert!(r3_prog.is_ok());

        // Direct `BundleDefIndex` unit checks on edge branches
        let fallback_sh2 = Shape {
            element_type: ElementType::F32,
            dims: vec![2],
            dynamic_dims: vec![false],
            layout: MemoryLayout::default_tpu_tiled(1),
        };
        let sh_2 = Shape::new(ElementType::F32, vec![2], None, None).unwrap_or(fallback_sh2);
        let sh_4d = Shape::new(ElementType::F32, vec![1, 4, 2, 2], None, None)
            .unwrap_or_else(|_| sh_2.clone());
        let mut non_unif_bytes = Vec::new();
        non_unif_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        non_unif_bytes.extend_from_slice(&2.0_f32.to_le_bytes());
        let idx_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: non_unif_bytes,
                    output_shape: Some(sh_2.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![1],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_4d.clone()],
                    output_shape: Some(sh_4d.clone()),
                    broadcast_dims: vec![1, 0, 2, 3], // non-monotonic `broadcast_dims`
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Iota,
                operand_slots: Vec::new(),
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    iota_dim: 0,
                    output_shape: Some(sh_2.clone()), // 1D Iota
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![4],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    broadcast_dims: vec![1],
                    output_shape: Some(
                        Shape::new(ElementType::F32, vec![2, 2], None, None)
                            .unwrap_or_else(|_| sh_2.clone()),
                    ),
                    ..InstructionAttrs::default()
                },
            },
        ];
        let def_idx = BundleDefIndex::new(&idx_bundles);
        assert_eq!(def_idx.peel_identity(2), 1);
        assert_eq!(def_idx.uniform_scalar_f32(2), None);
        assert_eq!(def_idx.peel_gqa_head_repeat(2, &sh_2), None);
        assert_eq!(def_idx.peel_gqa_head_repeat(3, &sh_4d), None);
        assert_eq!(def_idx.iota_axis_of(4), Some(0));
        assert_eq!(def_idx.iota_axis_of(5), Some(1));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        clippy::large_stack_arrays,
        clippy::similar_names
    )]
    fn test_flash_attention_fusion_exhaustive_branch_and_guard_matrix() {
        /// Single-step mutation callback applied to an instruction bundle list under test.
        type BundleMutator = Box<dyn FnOnce(&mut Vec<TpuInstructionBundle>)>;
        let mk_sh = |et: ElementType, dims: &[i64]| -> Shape {
            Shape {
                element_type: et,
                dynamic_dims: vec![false; dims.len()],
                layout: MemoryLayout::default_tpu_tiled(dims.len()),
                dims: dims.to_vec(),
            }
        };
        let mk_b = |op: TpuOpCode,
                    ops: &[usize],
                    out: usize,
                    attrs: InstructionAttrs|
         -> TpuInstructionBundle {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: ops.to_vec(),
                output_slot: out,
                sync_flag_id: 0,
                attrs,
            }
        };
        let mk_const_f32 = |out: usize, v: f32| -> TpuInstructionBundle {
            mk_b(
                TpuOpCode::Constant,
                &[],
                out,
                InstructionAttrs {
                    constant_bytes: v.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::F32, &[1])),
                    ..InstructionAttrs::default()
                },
            )
        };

        // 1. `validate_flash_attention_tiling` `kv_seq_len == 0`
        assert!(validate_flash_attention_tiling("kv_zero", 4, 2, 16, 0, 16, 0).is_err());

        // 2. `BundleDefIndex` exhaustive helper coverage (`peel_identity`, `peel_bcast_or_reshape`,
        // `uniform_scalar_f32`, `peel_gqa_head_repeat`, `peel_kv_source`, `is_static_causal_tril_mask`, `iota_axis_of`)
        let sh_4d_q = mk_sh(ElementType::F32, &[2, 4, 4, 8]);
        let sh_4d_kv = mk_sh(ElementType::F32, &[2, 2, 4, 8]);
        let sh_4d_kv_bf16 = mk_sh(ElementType::Bf16, &[2, 2, 4, 8]);
        let sh_5d_mid = mk_sh(ElementType::F32, &[2, 2, 2, 4, 8]);
        let mut helper_bundles = vec![
            mk_b(TpuOpCode::Identity, &[], 10, InstructionAttrs::default()),
            mk_b(TpuOpCode::Reshape, &[], 11, InstructionAttrs::default()),
            mk_b(TpuOpCode::NegF32, &[0], 12, InstructionAttrs::default()),
            mk_b(TpuOpCode::Constant, &[], 13, InstructionAttrs::default()),
        ];
        // 9-step `Reshape` chain `20 -> 21 -> ... -> 29` hitting loop exhaustion `L191`
        for step in 0..9_usize {
            helper_bundles.push(mk_b(
                TpuOpCode::Reshape,
                &[20 + step],
                21 + step,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_q.clone()],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ));
        }
        // GQA repeat rejection cases
        helper_bundles.extend([
            // slot 30: BroadcastInDim with `bdims.len() != in_sh.dims.len()`
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[0],
                30,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_kv.clone()],
                    output_shape: Some(sh_5d_mid.clone()),
                    broadcast_dims: vec![0, 1],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 31: BroadcastInDim with `out_d == 1` AND `suffix_prod != sd_prod`
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[0],
                31,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[1, 2, 4, 8])],
                    output_shape: Some(mk_sh(ElementType::F32, &[1, 2, 4, 8, 2])),
                    broadcast_dims: vec![0, 1, 2, 3],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 32..37: Reshape into various mismatched 4D shapes (`b`, `s`, `d`, `hkv=0`, `hkv=hq`, `hq%hkv!=0`)
            mk_b(
                TpuOpCode::Reshape,
                &[12],
                32,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[1, 2, 4, 8])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[32],
                33,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 2, 3, 8])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[33],
                34,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 2, 4, 7])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[34],
                35,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 0, 4, 8])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[35],
                36,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 4, 4, 8])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[36],
                37,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 3, 4, 8])],
                    ..InstructionAttrs::default()
                },
            ),
        ]);
        // 11-step Reshape chain `40..51` for `peel_gqa_head_repeat` loop exhaustion `L297`
        for step in 0..11_usize {
            helper_bundles.push(mk_b(
                TpuOpCode::Reshape,
                &[40 + step],
                41 + step,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 3, 4, 8])],
                    ..InstructionAttrs::default()
                },
            ));
        }
        // `peel_kv_source`: inner Convert(Bf16->F32) -> GQA repeat -> Transpose -> outer Convert
        helper_bundles.extend([
            // slot 60: inner Convert(Bf16 -> F32) from param slot 1
            mk_b(
                TpuOpCode::Convert,
                &[1],
                60,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_kv_bf16],
                    output_shape: Some(sh_4d_kv.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 61: BroadcastInDim `[2,2,4,8] -> [2,2,2,4,8]` (with axis 0 = 1 test in another)
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[60],
                61,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_kv],
                    output_shape: Some(sh_5d_mid.clone()),
                    broadcast_dims: vec![0, 1, 3, 4],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 62: Reshape `[2,2,2,4,8] -> [2,4,4,8]`
            mk_b(
                TpuOpCode::Reshape,
                &[61],
                62,
                InstructionAttrs {
                    input_shapes: vec![sh_5d_mid],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 63: Transpose `[2,4,4,8] -> [2,4,8,4]` (`[0, 1, 3, 2]`)
            mk_b(
                TpuOpCode::Transpose,
                &[62],
                63,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_q.clone()],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 4, 8, 4])),
                    permutation: vec![0, 1, 3, 2],
                    ..InstructionAttrs::default()
                },
            ),
            // slot 64: outer Convert
            mk_b(
                TpuOpCode::Convert,
                &[63],
                64,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 4, 8, 4])],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 4, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            // Extra `peel_kv_source` edge cases: empty Convert, bad Transposes, mismatched inner Convert
            mk_b(TpuOpCode::Convert, &[], 65, InstructionAttrs::default()),
            mk_b(TpuOpCode::Transpose, &[], 66, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Transpose,
                &[1],
                67,
                InstructionAttrs {
                    permutation: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Transpose,
                &[1],
                68,
                InstructionAttrs {
                    permutation: vec![0, 1, 2, 3],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Transpose,
                &[1],
                69,
                InstructionAttrs {
                    permutation: vec![0, 1, 3, 3],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Transpose,
                &[1],
                70,
                InstructionAttrs {
                    permutation: vec![1, 0, 3, 2],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Convert,
                &[1],
                71,
                InstructionAttrs {
                    input_shapes: Vec::new(),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[71],
                72,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_q.clone()],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Convert,
                &[1],
                73,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::Bf16, &[2, 4, 4, 9])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[73],
                74,
                InstructionAttrs {
                    input_shapes: vec![sh_4d_q.clone()],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
        ]);
        // Causal mask & `iota_axis_of` edge cases (`80..115`)
        helper_bundles.extend([
            mk_const_f32(80, 0.0),
            mk_const_f32(81, 1.0),
            // slot 82: 2D row Iota, slot 83: 2D col Iota
            mk_b(
                TpuOpCode::Iota,
                &[],
                82,
                InstructionAttrs {
                    iota_dim: 0,
                    output_shape: Some(mk_sh(ElementType::S32, &[4, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Iota,
                &[],
                83,
                InstructionAttrs {
                    iota_dim: 1,
                    output_shape: Some(mk_sh(ElementType::S32, &[4, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 84: `AddS32(0, col_iota)` (`s0 == 0` branch), slot 85: `Reshape(row_iota)`
            mk_b(
                TpuOpCode::AddS32,
                &[80, 83],
                84,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::Reshape, &[82], 85, InstructionAttrs::default()),
            // slot 86: `CompareLt` with `LE` on `(col, row)` (`ax_l == 1, ax_r == 0`)
            mk_b(
                TpuOpCode::CompareLt,
                &[84, 85],
                86,
                InstructionAttrs {
                    comparison_direction: String::from("LE"),
                    ..InstructionAttrs::default()
                },
            ),
            // slot 87: `And(cmp, ones)` (`s1 != 0.0` branch!)
            mk_b(TpuOpCode::And, &[86, 81], 87, InstructionAttrs::default()),
            // Rejection masks (`88..105`)
            mk_b(
                TpuOpCode::Select,
                &[86, 81],
                88,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Select,
                &[86, 80, 80],
                89,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Select,
                &[86, 81, 81],
                90,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::And, &[86], 91, InstructionAttrs::default()),
            mk_b(TpuOpCode::And, &[86, 80], 92, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Constant,
                &[],
                93,
                InstructionAttrs {
                    constant_bytes: vec![1_u8; 3],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::CompareEq, &[82], 94, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::CompareEq,
                &[12, 83],
                95,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::CompareGt,
                &[83, 83],
                96,
                InstructionAttrs {
                    comparison_direction: String::from("GE"),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::CompareGt,
                &[82, 82],
                97,
                InstructionAttrs {
                    comparison_direction: String::from("GE"),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::CompareLt,
                &[82, 83],
                98,
                InstructionAttrs {
                    comparison_direction: String::from("LE"),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::CompareLt,
                &[83, 83],
                99,
                InstructionAttrs {
                    comparison_direction: String::from("LE"),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::CompareEq,
                &[82, 83],
                100,
                InstructionAttrs {
                    comparison_direction: String::from("EQ"),
                    ..InstructionAttrs::default()
                },
            ),
            // `iota_axis_of` rejections: 4D `iota_dim=0`, non-iota bcast, 2D-iota bcast, 2-dim bcast, `mapped=0` on 4D, 1-arg Add, `SubF32(0, x)`, `AddS32(1, x)`
            mk_b(
                TpuOpCode::Iota,
                &[],
                101,
                InstructionAttrs {
                    iota_dim: 0,
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[12],
                102,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[82],
                103,
                InstructionAttrs {
                    broadcast_dims: vec![0, 1],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Iota,
                &[],
                104,
                InstructionAttrs {
                    iota_dim: 0,
                    output_shape: Some(mk_sh(ElementType::S32, &[4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[104],
                105,
                InstructionAttrs {
                    broadcast_dims: vec![0, 1],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[104],
                106,
                InstructionAttrs {
                    broadcast_dims: vec![0],
                    output_shape: Some(sh_4d_q.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::AddS32, &[82], 107, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::SubF32,
                &[80, 82],
                108,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::AddS32,
                &[81, 82],
                109,
                InstructionAttrs::default(),
            ),
        ]);
        for step in 0..7_usize {
            helper_bundles.push(mk_b(
                TpuOpCode::Reshape,
                &[110 + step],
                111 + step,
                InstructionAttrs::default(),
            ));
        }

        let h_idx = BundleDefIndex::new(&helper_bundles);
        assert_eq!(h_idx.peel_identity(10), 10);
        assert_eq!(h_idx.peel_bcast_or_reshape(11), 11);
        assert_eq!(h_idx.peel_bcast_or_reshape(29), 21);
        assert_eq!(h_idx.uniform_scalar_f32(12), None);
        assert_eq!(h_idx.uniform_scalar_f32(13), None);
        for s in [30, 31, 32, 37, 51] {
            assert_eq!(h_idx.peel_gqa_head_repeat(s, &sh_4d_q), None);
        }
        let (kv_s, kv_sh, kv_rep, kv_tr) =
            h_idx.peel_kv_source(64, &mk_sh(ElementType::F32, &[2, 4, 8, 4]));
        assert_eq!(
            (kv_s, kv_sh.element_type, kv_rep, kv_tr),
            (1, ElementType::Bf16, true, true)
        );
        for s in [65, 66, 67, 68, 69, 70, 72, 74] {
            let _ = h_idx.peel_kv_source(s, &sh_4d_q);
        }
        // `peel_kv_source` inner `Convert` with empty `input_shapes` (`358 F`) and mismatched `in_sh.dims` (`359 F`),
        // plus 4-deep `And(1.0, ... -> 999)` in `is_static_causal_tril_mask` (`408 F -> 409`):
        let kv_and_mask_edges = vec![
            mk_const_f32(1, 1.0),
            mk_b(TpuOpCode::Convert, &[0], 2, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Convert,
                &[0],
                3,
                InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::Bf16, &[1, 1, 9, 9])],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::And, &[1, 999], 4, InstructionAttrs::default()),
            mk_b(TpuOpCode::And, &[1, 4], 5, InstructionAttrs::default()),
            mk_b(TpuOpCode::And, &[1, 5], 6, InstructionAttrs::default()),
            mk_b(TpuOpCode::And, &[1, 6], 7, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Transpose,
                &[2],
                8,
                InstructionAttrs {
                    permutation: vec![0, 1, 3, 2],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Transpose,
                &[3],
                9,
                InstructionAttrs {
                    permutation: vec![0, 1, 3, 2],
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let km_idx = BundleDefIndex::new(&kv_and_mask_edges);
        let _ = km_idx.peel_kv_source(8, &sh_4d_q);
        let _ = km_idx.peel_kv_source(9, &sh_4d_q);
        assert!(!km_idx.is_static_causal_tril_mask(7, 4, 4));

        assert!(h_idx.is_static_causal_tril_mask(87, 4, 4));
        assert!(!h_idx.is_static_causal_tril_mask(999, 4, 4));
        for s in [88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100] {
            assert!(!h_idx.is_static_causal_tril_mask(s, 4, 4));
        }
        for s in [103, 105, 106] {
            assert_eq!(h_idx.iota_axis_of(s), Some(0));
        }
        for s in [101, 102, 107, 108, 109, 117] {
            assert_eq!(h_idx.iota_axis_of(s), None);
        }
        // `BroadcastInDim` with `out_d == 1` succeeding in `peel_gqa_head_repeat`
        let bcast_unit_bundles = vec![mk_b(
            TpuOpCode::BroadcastInDim,
            &[1],
            2,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[1, 1, 4, 8])],
                output_shape: Some(mk_sh(ElementType::F32, &[1, 2, 4, 8])),
                broadcast_dims: vec![0, 1, 2, 3],
                ..InstructionAttrs::default()
            },
        )];
        let bu_idx = BundleDefIndex::new(&bcast_unit_bundles);
        // `out_d == 1` on axis 0 when `bdims` omits axis 0
        let bcast_unit_ax0 = vec![mk_b(
            TpuOpCode::BroadcastInDim,
            &[1],
            2,
            InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[1, 4, 8])],
                output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 4, 8])),
                broadcast_dims: vec![1, 2, 3],
                ..InstructionAttrs::default()
            },
        )];
        let _ = bu_idx.peel_gqa_head_repeat(2, &mk_sh(ElementType::F32, &[1, 2, 4, 8]));
        let _ = BundleDefIndex::new(&bcast_unit_ax0)
            .peel_gqa_head_repeat(2, &mk_sh(ElementType::F32, &[1, 2, 4, 8]));

        // 3. Direct bundle-level `FlashAttentionPatternFusionPass` tests:
        // Build a canonical rank-2 SDPA bundle list (slots 0=Q_bf16, 1=K, 2=V, 3=Mask) exercising:
        // - `Convert(Bf16 -> F32)` on Q (`962-969`)
        // - `MulF32(Q, scale_const)` (`952-955`)
        // - `DotGeneralF32` rank-2 with EMPTY contracting_dims (`726-732`, `925-931`)
        // - `MulF32(scale_const, dot1)` (`901-906`)
        // - Explicit mask `Select` with empty `input_shapes` (`874-878`)
        // - `ReduceSumF32` with `CollectiveReductionOp::Max` (`831-832`)
        // - `MaxF32(reduce_max, -1e32)` (`m1 <= -1e30` at `823-825`)
        // - `dot2` with `output_shape = None` (`578-582`)
        // - VMEM overflow fallback (`565`, `1023`)
        let sh_2d_qd = mk_sh(ElementType::F32, &[4, 8]);
        let sh_2d_qd_bf16 = mk_sh(ElementType::Bf16, &[4, 8]);
        let sh_2d_qk = mk_sh(ElementType::F32, &[4, 4]);
        let sh_2d_kd = mk_sh(ElementType::F32, &[8, 4]);
        let make_r2_bundles = || -> Vec<TpuInstructionBundle> {
            vec![
                mk_const_f32(10, 0.5),
                mk_const_f32(11, -1.0e9),
                mk_const_f32(12, -1.0e32),
                // slot 13: Convert Q (slot 0, Bf16 -> F32)
                mk_b(
                    TpuOpCode::Convert,
                    &[0],
                    13,
                    InstructionAttrs {
                        input_shapes: vec![sh_2d_qd_bf16.clone()],
                        output_shape: Some(sh_2d_qd.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 14: MulF32(Q, c)
                mk_b(
                    TpuOpCode::MulF32,
                    &[13, 10],
                    14,
                    InstructionAttrs {
                        input_shapes: vec![sh_2d_qd.clone(), mk_sh(ElementType::F32, &[1])],
                        output_shape: Some(sh_2d_qd.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 15: Transpose K (slot 1 `[4, 8] -> [8, 4]`)
                mk_b(
                    TpuOpCode::Transpose,
                    &[1],
                    15,
                    InstructionAttrs {
                        input_shapes: vec![sh_2d_qd.clone()],
                        output_shape: Some(sh_2d_kd.clone()),
                        permutation: vec![1, 0],
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 16: dot1 = DotGeneralF32(14, 15) with EMPTY contracting dims on rank-2
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[14, 15],
                    16,
                    InstructionAttrs {
                        input_shapes: vec![sh_2d_qd.clone(), sh_2d_kd.clone()],
                        output_shape: Some(sh_2d_qk.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 17: MulF32(scale_const, dot1)
                mk_b(
                    TpuOpCode::MulF32,
                    &[10, 16],
                    17,
                    InstructionAttrs {
                        output_shape: Some(sh_2d_qk.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 18: Select(mask=3, 17, -1e9) with empty `input_shapes`
                mk_b(
                    TpuOpCode::Select,
                    &[3, 17, 11],
                    18,
                    InstructionAttrs::default(),
                ),
                // slot 19: ReduceSumF32 with CollectiveReductionOp::Max
                mk_b(
                    TpuOpCode::ReduceSumF32,
                    &[18],
                    19,
                    InstructionAttrs {
                        reduce_dims: vec![1],
                        reduce_op_kind: crate::types::CollectiveReductionOp::Max,
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 20: MaxF32(19, -1e32) (`m1` scalar clamp)
                mk_b(
                    TpuOpCode::MaxF32,
                    &[19, 12],
                    20,
                    InstructionAttrs::default(),
                ),
                // slot 21: SubF32(18, 20)
                mk_b(
                    TpuOpCode::SubF32,
                    &[18, 20],
                    21,
                    InstructionAttrs::default(),
                ),
                // slot 22: ExpF32(21)
                mk_b(TpuOpCode::ExpF32, &[21], 22, InstructionAttrs::default()),
                // slot 23: ReduceSumF32(22)
                mk_b(
                    TpuOpCode::ReduceSumF32,
                    &[22],
                    23,
                    InstructionAttrs {
                        reduce_dims: vec![1],
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 24: DivF32(22, 23)
                mk_b(
                    TpuOpCode::DivF32,
                    &[22, 23],
                    24,
                    InstructionAttrs::default(),
                ),
                // slot 25: F32 Convert on probs (`quantize_probs_bf16 = false` branch at `751`)
                mk_b(
                    TpuOpCode::Convert,
                    &[24],
                    25,
                    InstructionAttrs {
                        output_shape: Some(sh_2d_qk.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                // slot 26: dot2 = DotGeneralF32(25, V=2) with EMPTY contracting dims & `output_shape = None`
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[25, 2],
                    26,
                    InstructionAttrs {
                        input_shapes: vec![sh_2d_qk.clone(), sh_2d_qd.clone()],
                        output_shape: None,
                        ..InstructionAttrs::default()
                    },
                ),
            ]
        };

        // Short bundle stream `< 6`
        let mut short_b = vec![mk_const_f32(0, 1.0)];
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut short_b, &[0], 16_384)
                .fused_attention_ops,
            0
        );

        // VMEM fallback (`scoped_vmem_limit_kib = 1` vs `head_dim = 256`)
        let mut vmem_fb = make_r2_bundles();
        for b in &mut vmem_fb {
            for sh in &mut b.attrs.input_shapes {
                if sh.dims == [4, 8] {
                    sh.dims = vec![64, 256];
                } else if sh.dims == [8, 4] {
                    sh.dims = vec![256, 64];
                } else if sh.dims == [4, 4] {
                    sh.dims = vec![64, 64];
                }
            }
        }
        let fb_rep =
            FlashAttentionPatternFusionPass.fuse_instruction_bundles(&mut vmem_fb, &[26], 1);
        assert_eq!(fb_rep.vmem_fallback_count, 1);

        // Full rank-2 fusion with `fold_epilogue_slices = false`
        let mut ok_r2 = make_r2_bundles();
        let ok_rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles_with_options(
            &mut ok_r2,
            &[26],
            16_384,
            false,
        );
        assert_eq!(ok_rep.fused_attention_ops, 1);

        // Rejection mutations across `try_match_at_dot2` (`714..1013`)
        let set_b = |idx: usize, f: Box<dyn FnOnce(&mut TpuInstructionBundle)>| -> BundleMutator {
            Box::new(move |bs: &mut Vec<TpuInstructionBundle>| {
                if let Some(b) = bs.get_mut(idx) {
                    f(b);
                }
            })
        };
        let mut_cases: Vec<BundleMutator> = vec![
            set_b(16, Box::new(|b| b.operand_slots = vec![25])), // `dot2.operand_slots.len() != 2`
            set_b(16, Box::new(|b| b.attrs.input_shapes.clear())), // `715`
            set_b(16, Box::new(|b| b.attrs.input_shapes.truncate(1))), // `718`
            set_b(
                16,
                Box::new(move |b| {
                    if let Some(s0) = b.attrs.input_shapes.first_mut() {
                        *s0 = mk_sh(ElementType::F32, &[4]);
                    }
                }),
            ), // `721: rank == 1`
            set_b(
                16,
                Box::new(move |b| {
                    if let Some(s1) = b.attrs.input_shapes.get_mut(1) {
                        *s1 = mk_sh(ElementType::F32, &[1, 4, 8]);
                    }
                }),
            ), // `721: v_sh rank != rank`
            set_b(16, Box::new(|b| b.attrs.dot_lhs_batch_dims = vec![0])), // `736`
            set_b(16, Box::new(|b| b.attrs.dot_rhs_batch_dims = vec![0])), // `737`
            set_b(16, Box::new(|b| b.attrs.dot_lhs_contracting_dims = vec![0])), // `738`
            set_b(16, Box::new(|b| b.attrs.dot_rhs_contracting_dims = vec![1])), // `739`
            set_b(15, Box::new(|b| b.operand_slots.clear())), // `749: conv_b empty ops -> div_b is Convert -> 766`
            set_b(
                16,
                Box::new(|b| {
                    if let Some(s0) = b.operand_slots.first_mut() {
                        *s0 = 999;
                    }
                }),
            ), // `764: div_slot missing`
            set_b(14, Box::new(|b| b.operand_slots = vec![22])), // `766: div_b len != 2`
            set_b(
                14,
                Box::new(|b| {
                    if let Some(s1) = b.operand_slots.get_mut(1) {
                        *s1 = 999;
                    }
                }),
            ), // `774: denom_slot missing`
            set_b(13, Box::new(|b| b.opcode = TpuOpCode::NegF32)), // `776: denom_b opcode`
            set_b(13, Box::new(|b| b.attrs.reduce_dims = vec![0])), // `777: denom_b reduce_dims`
            set_b(13, Box::new(|b| b.operand_slots = vec![18])), // `782: denom_b operand != exp_slot`
            Box::new(|bs| {
                if let Some(b14) = bs.get_mut(14)
                    && let Some(s0) = b14.operand_slots.first_mut()
                {
                    *s0 = 999;
                }
                if let Some(b13) = bs.get_mut(13) {
                    b13.operand_slots = vec![999];
                }
            }), // `789: exp_slot missing`
            set_b(12, Box::new(|b| b.opcode = TpuOpCode::NegF32)), // `792: exp_b opcode`
            set_b(12, Box::new(|b| b.operand_slots = vec![999])), // `797: shifted_slot missing`
            set_b(11, Box::new(|b| b.opcode = TpuOpCode::AddF32)), // `800/841: shifted_b != SubF32`
            set_b(11, Box::new(|b| b.operand_slots = vec![18])), // `800/841: shifted_b len != 2`
            set_b(10, Box::new(|b| b.operand_slots = vec![19])), // `817: clamp_b len != 2 -> max_b is MaxF32 -> 833`
            set_b(10, Box::new(|b| b.operand_slots = vec![19, 10])), // `823 F: neither clamp arg <= -1e30`
            set_b(
                11,
                Box::new(|b| {
                    if let Some(s1) = b.operand_slots.get_mut(1) {
                        *s1 = 999;
                    }
                }),
            ), // `828: max_b missing`
            set_b(
                9,
                Box::new(|b| b.attrs.reduce_op_kind = crate::types::CollectiveReductionOp::Sum),
            ), // `832 F, 833 T`
            set_b(9, Box::new(|b| b.attrs.reduce_dims = vec![0])),   // `834`
            set_b(9, Box::new(|b| b.operand_slots = vec![17])),      // `835`
            Box::new(|bs| {
                if let Some(b8) = bs.get_mut(8) {
                    b8.operand_slots = vec![3, 17];
                }
                if let Some(b9) = bs.get_mut(9) {
                    b9.operand_slots = vec![18];
                }
            }), // `855 F -> dot1_slot = 18 (Select) -> 913`
            set_b(8, Box::new(|b| b.operand_slots = vec![3, 17, 10])), // `860 F (-0.5 > -1e4)`
            set_b(7, Box::new(|b| b.operand_slots = vec![16])), // `890 F -> dot1_slot = 17 (Mul) -> 913`
            set_b(
                7,
                Box::new(|b| {
                    b.opcode = TpuOpCode::DivF32;
                    b.operand_slots = vec![10, 16];
                }),
            ), // `901 F`
            set_b(7, Box::new(|b| b.operand_slots = vec![16, 16])), // `902 F`
            set_b(7, Box::new(|b| b.operand_slots = vec![10, 999])), // `911: dot1 missing`
            set_b(6, Box::new(|b| b.operand_slots = vec![14])), // `913: dot1 len != 2`
            set_b(6, Box::new(|b| b.attrs.input_shapes.clear())), // `917`
            set_b(6, Box::new(|b| b.attrs.input_shapes.truncate(1))), // `920`
            set_b(
                6,
                Box::new(move |b| {
                    if let Some(s0) = b.attrs.input_shapes.first_mut() {
                        *s0 = mk_sh(ElementType::F32, &[4]);
                    }
                }),
            ), // `922: q_sh rank`
            set_b(
                6,
                Box::new(move |b| {
                    if let Some(s1) = b.attrs.input_shapes.get_mut(1) {
                        *s1 = mk_sh(ElementType::F32, &[4]);
                    }
                }),
            ), // `922: k_sh rank`
            set_b(6, Box::new(|b| b.attrs.dot_lhs_batch_dims = vec![0])), // `935`
            set_b(6, Box::new(|b| b.attrs.dot_rhs_batch_dims = vec![0])), // `936`
            set_b(6, Box::new(|b| b.attrs.dot_lhs_contracting_dims = vec![0])), // `937`
            set_b(6, Box::new(|b| b.attrs.dot_rhs_contracting_dims = vec![1])), // `981: !k_layout_valid`
            set_b(
                16,
                Box::new(|b| {
                    // `v_was_transposed = true` (`985`)
                    if let Some(s1) = b.operand_slots.get_mut(1) {
                        *s1 = 15;
                    }
                }),
            ),
            set_b(
                5,
                Box::new(move |b| {
                    // `k_shape.dims != v_shape.dims` (`985`)
                    b.attrs.input_shapes = vec![mk_sh(ElementType::F32, &[5, 8])];
                }),
            ),
            Box::new(move |bs| {
                // `head_dim == 0` (`1011`)
                if let Some(b3) = bs.get_mut(3) {
                    b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 0])];
                }
                if let Some(b4) = bs.get_mut(4)
                    && let Some(s0) = b4.attrs.input_shapes.first_mut()
                {
                    *s0 = mk_sh(ElementType::F32, &[4, 0]);
                }
            }),
        ];
        for mutate in mut_cases {
            let mut cand = make_r2_bundles();
            mutate(&mut cand);
            assert_eq!(
                FlashAttentionPatternFusionPass
                    .fuse_instruction_bundles(&mut cand, &[26], 16_384)
                    .fused_attention_ops,
                0
            );
        }

        // Optional Q-peel non-matching guards (`972 F`, `980 F`, `988 F`, `989 F`, `990 F`) that
        // leave `q_slot` unpeeled and still fuse cleanly into `FlashAttentionFused`.
        let q_unpeeled_cases: Vec<BundleMutator> = vec![
            set_b(4, Box::new(|b| b.operand_slots = vec![13])),
            set_b(4, Box::new(|b| b.operand_slots = vec![13, 13])),
            set_b(3, Box::new(|b| b.operand_slots.clear())),
            set_b(3, Box::new(|b| b.attrs.input_shapes.clear())),
            set_b(
                3,
                Box::new(move |b| {
                    b.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 9])];
                }),
            ),
        ];
        for mutate in q_unpeeled_cases {
            let mut cand = make_r2_bundles();
            mutate(&mut cand);
            assert_eq!(
                FlashAttentionPatternFusionPass
                    .fuse_instruction_bundles(&mut cand, &[26], 16_384)
                    .fused_attention_ops,
                1
            );
        }

        // Rank-3 `batch_size == 0` (`1011`) and `v_head_dim != head_dim` (`1011`)
        let mut r3_zero_batch = make_r2_bundles();
        let sh_3d_0 = mk_sh(ElementType::F32, &[0, 4, 8]);
        let sh_3d_qk = mk_sh(ElementType::F32, &[0, 4, 4]);
        if let Some(b3) = r3_zero_batch.get_mut(3) {
            b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[0, 4, 8])];
        }
        if let Some(b4) = r3_zero_batch.get_mut(4)
            && let Some(s0) = b4.attrs.input_shapes.first_mut()
        {
            *s0 = sh_3d_0.clone();
        }
        if let Some(b5) = r3_zero_batch.get_mut(5) {
            b5.attrs.input_shapes = vec![sh_3d_0.clone()];
            b5.attrs.permutation = vec![0, 2, 1];
        }
        if let Some(b6) = r3_zero_batch.get_mut(6) {
            b6.attrs.input_shapes = vec![sh_3d_0.clone(), mk_sh(ElementType::F32, &[0, 8, 4])];
            b6.attrs.dot_lhs_batch_dims = vec![0];
            b6.attrs.dot_rhs_batch_dims = vec![0];
            b6.attrs.dot_lhs_contracting_dims = vec![2];
            b6.attrs.dot_rhs_contracting_dims = vec![1];
        }
        if let Some(b9) = r3_zero_batch.get_mut(9) {
            b9.attrs.reduce_dims = vec![2];
        }
        if let Some(b13) = r3_zero_batch.get_mut(13) {
            b13.attrs.reduce_dims = vec![2];
        }
        if let Some(b16) = r3_zero_batch.get_mut(16) {
            b16.attrs.input_shapes = vec![sh_3d_qk, sh_3d_0];
            b16.attrs.dot_lhs_batch_dims = vec![0];
            b16.attrs.dot_rhs_batch_dims = vec![0];
            b16.attrs.dot_lhs_contracting_dims = vec![2];
            b16.attrs.dot_rhs_contracting_dims = vec![1];
        }
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut r3_zero_batch, &[26], 16_384)
                .fused_attention_ops,
            0
        );

        let mut r2_v_dim_mis = make_r2_bundles();
        if let Some(b3) = r2_v_dim_mis.get_mut(3) {
            b3.attrs.input_shapes = vec![mk_sh(ElementType::Bf16, &[4, 16])];
        }
        if let Some(b4) = r2_v_dim_mis.get_mut(4)
            && let Some(s0) = b4.attrs.input_shapes.first_mut()
        {
            *s0 = mk_sh(ElementType::F32, &[4, 16]);
        }
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut r2_v_dim_mis, &[26], 16_384)
                .fused_attention_ops,
            0
        );

        // Unmasked, unscaled SDPA (`878 F`, `971 F`), missing `scores_after_mask` in `index` (`877 F`, `912 F`),
        // and rank-3 empty `dot_*_contracting_dims` rejections (`750 F`, `755 F`, `949 F`, `954 F`):
        let sh_3d_qd = mk_sh(ElementType::F32, &[1, 4, 8]);
        let sh_3d_qk_ok = mk_sh(ElementType::F32, &[1, 4, 4]);
        let make_r3_minimal = || -> Vec<TpuInstructionBundle> {
            vec![
                mk_b(
                    TpuOpCode::Convert,
                    &[0],
                    9,
                    InstructionAttrs {
                        input_shapes: vec![mk_sh(ElementType::Bf16, &[1, 4, 8])],
                        output_shape: Some(sh_3d_qd.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[9, 1],
                    10,
                    InstructionAttrs {
                        input_shapes: vec![sh_3d_qd.clone(), sh_3d_qd.clone()],
                        output_shape: Some(sh_3d_qk_ok.clone()),
                        dot_lhs_batch_dims: vec![0],
                        dot_rhs_batch_dims: vec![0],
                        dot_lhs_contracting_dims: vec![2],
                        dot_rhs_contracting_dims: vec![2],
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::ReduceMax,
                    &[10],
                    11,
                    InstructionAttrs {
                        reduce_dims: vec![2],
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::SubF32,
                    &[10, 11],
                    12,
                    InstructionAttrs::default(),
                ),
                mk_b(TpuOpCode::ExpF32, &[12], 13, InstructionAttrs::default()),
                mk_b(
                    TpuOpCode::ReduceSumF32,
                    &[13],
                    14,
                    InstructionAttrs {
                        reduce_dims: vec![2],
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::DivF32,
                    &[13, 14],
                    15,
                    InstructionAttrs::default(),
                ),
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[15, 2],
                    16,
                    InstructionAttrs {
                        input_shapes: vec![sh_3d_qk_ok.clone(), sh_3d_qd.clone()],
                        output_shape: Some(sh_3d_qd.clone()),
                        dot_lhs_batch_dims: vec![0],
                        dot_rhs_batch_dims: vec![0],
                        dot_lhs_contracting_dims: vec![2],
                        dot_rhs_contracting_dims: vec![1],
                        ..InstructionAttrs::default()
                    },
                ),
            ]
        };
        let mut r3_ok = make_r3_minimal();
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles(&mut r3_ok, &[16], 16_384)
                .fused_attention_ops,
            1
        );
        for r3_mut in [
            |bs: &mut Vec<TpuInstructionBundle>| {
                if let Some(b7) = bs.get_mut(7) {
                    b7.attrs.dot_lhs_contracting_dims.clear();
                    b7.attrs.dot_rhs_contracting_dims.clear();
                }
            },
            |bs: &mut Vec<TpuInstructionBundle>| {
                if let Some(b1) = bs.get_mut(1) {
                    b1.attrs.dot_lhs_contracting_dims.clear();
                    b1.attrs.dot_rhs_contracting_dims.clear();
                }
            },
            |bs: &mut Vec<TpuInstructionBundle>| {
                if let Some(b2) = bs.get_mut(2) {
                    b2.operand_slots = vec![0];
                }
                if let Some(b3) = bs.get_mut(3) {
                    b3.operand_slots = vec![0, 11];
                }
            },
        ] {
            let mut r3_bad = make_r3_minimal();
            r3_mut(&mut r3_bad);
            assert_eq!(
                FlashAttentionPatternFusionPass
                    .fuse_instruction_bundles(&mut r3_bad, &[16], 16_384)
                    .fused_attention_ops,
                0
            );
        }

        // 4. `fold_single_consumer_4d_slices` & `prune_dead_pure_bundles` edge branches (`641..692`, `1067..1085`)
        let fa_base = mk_b(
            TpuOpCode::FlashAttentionFused,
            &[0, 1, 2],
            10,
            InstructionAttrs::default(),
        );
        let mut slice_test = vec![
            // Already has `slice_limits` (`642`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                8,
                InstructionAttrs {
                    slice_limits: vec![1, 1, 1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            // Multi-consumer `use_counts != Some(1)` (`644`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                9,
                InstructionAttrs::default(),
            ),
            mk_b(TpuOpCode::AddF32, &[9, 9], 90, InstructionAttrs::default()),
            // Single consumer that is NOT `Slice` (`649 F`)
            fa_base,
            mk_b(TpuOpCode::NegF32, &[10], 91, InstructionAttrs::default()),
            // Single consumer `Slice` with invalid starts/limits/strides (`661..674`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                11,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Slice,
                &[11],
                92,
                InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                12,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Slice,
                &[12],
                93,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                13,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Slice,
                &[13],
                94,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 1, 1],
                    slice_strides: vec![2, 1, 1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                14,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Slice,
                &[14],
                95,
                InstructionAttrs {
                    slice_starts: vec![1, 0, 0, 0],
                    slice_limits: vec![1, 1, 1, 1],
                    slice_strides: vec![1, 1, 1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            // Valid 4D `Slice` with EMPTY `slice_strides` AND `output_shape = None` (`660 T`, `682 F`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                15,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Slice,
                &[15],
                96,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 1, 1],
                    slice_strides: Vec::new(),
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            ),
        ];
        FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
            &mut slice_test,
            &[8, 90, 91, 92, 93, 94, 95, 96],
        );

        // Chained secondary `Slice` refinement (`refine_folded_4d_slice_window` + `Reshape` peeling)
        let fa_2x8 = FlashAttentionFusionAttr {
            batch_size: 2,
            num_q_heads: 8,
            num_kv_heads: 2,
            gqa_ratio: GqaHeadRatio::new(8, 2).unwrap_or(GqaHeadRatio(4)),
            q_seq_len: 32,
            kv_seq_len: 32,
            head_dim: 16,
            scale_bits: 0.25_f32.to_bits(),
            mask_kind: AttentionMaskKind::CausalLowerTriangular,
            quantize_probs_bf16: true,
        };
        let sh_2d_sub = mk_sh(ElementType::F32, &[8, 4]);
        let sh_4d_sub = mk_sh(ElementType::F32, &[1, 1, 8, 4]);
        // Direct unit tests for `refine_folded_4d_slice_window` guard branches
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0],
                &[1, 1, 8, 8],
                &mk_b(TpuOpCode::Slice, &[1], 2, InstructionAttrs::default()),
            )
            .is_none()
        );
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[1, 1],
                &mk_b(TpuOpCode::Slice, &[1], 2, InstructionAttrs::default()),
            )
            .is_none()
        );
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[1, 1, 16, 16],
                &mk_b(TpuOpCode::NegF32, &[1], 2, InstructionAttrs::default()),
            )
            .is_none()
        );
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[1, 1, 16, 16],
                &mk_b(TpuOpCode::Slice, &[1, 2], 3, InstructionAttrs::default()),
            )
            .is_none()
        );
        for bad_attrs in [
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                slice_strides: vec![2, 1],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![4, 0],
                slice_limits: vec![4, 4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![20, 4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 20],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0, 0],
                slice_limits: vec![1, 1, 1],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![2, 1, 4, 4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 2, 4, 4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 20, 4],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                slice_starts: vec![0, 0, 0, 0],
                slice_limits: vec![1, 1, 4, 20],
                ..InstructionAttrs::default()
            },
        ] {
            assert!(
                FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                    &[0, 0, 0, 0],
                    &[1, 1, 16, 16],
                    &mk_b(TpuOpCode::Slice, &[1], 2, bad_attrs),
                )
                .is_none()
            );
        }
        // 2D slice when `b1 - b0 > 1` or `h1 - h0 > 1`
        let valid_2d_sl = mk_b(
            TpuOpCode::Slice,
            &[1],
            2,
            InstructionAttrs {
                slice_starts: vec![0, 0],
                slice_limits: vec![4, 4],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        );
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[2, 1, 16, 16],
                &valid_2d_sl,
            )
            .is_none()
        );
        assert!(
            FlashAttentionPatternFusionPass::refine_folded_4d_slice_window(
                &[0, 0, 0, 0],
                &[1, 2, 16, 16],
                &valid_2d_sl,
            )
            .is_none()
        );

        let mut chained_bundles = vec![
            // Case A: `FA -> Slice(4D) -> Reshape -> Slice(2D)` with `Some(output_shape)`
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                10,
                InstructionAttrs {
                    flash_attention: Some(fa_2x8),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[10],
                11,
                InstructionAttrs {
                    slice_starts: vec![1, 2, 0, 0],
                    slice_limits: vec![2, 3, 32, 16],
                    slice_strides: vec![1, 1, 1, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 32, 16])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[11],
                12,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[32, 16])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[12],
                13,
                InstructionAttrs {
                    slice_starts: vec![4, 2],
                    slice_limits: vec![12, 6],
                    slice_strides: Vec::new(),
                    output_shape: Some(sh_2d_sub),
                    ..InstructionAttrs::default()
                },
            ),
            // Case B: `FA -> Slice(4D) -> Slice(4D)` with `output_shape = None`
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                20,
                InstructionAttrs {
                    flash_attention: Some(fa_2x8),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[20],
                21,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![2, 4, 32, 16],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[21],
                22,
                InstructionAttrs {
                    slice_starts: vec![0, 1, 0, 0],
                    slice_limits: vec![1, 2, 8, 4],
                    slice_strides: vec![1, 1, 1, 1],
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            ),
            // Case C: `FA -> Slice(4D)` consumed by multi-use (`!single_consumer`) and non-Slice
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                30,
                InstructionAttrs {
                    flash_attention: Some(fa_2x8),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[30],
                31,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    output_shape: Some(sh_4d_sub),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::NegF32, &[31], 32, InstructionAttrs::default()),
        ];
        FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
            &mut chained_bundles,
            &[13, 22, 32],
        );
        assert_eq!(
            chained_bundles.first().map(|b| &b.attrs.slice_limits),
            Some(&vec![2, 3, 12, 6])
        );
        assert_eq!(
            chained_bundles.get(4).map(|b| &b.attrs.slice_limits),
            Some(&vec![1, 2, 8, 4])
        );

        // `prune_dead_pure_bundles` with side-effecting `Send` and nested `sub_computations`
        let mut prune_list = vec![
            mk_const_f32(1, 2.0),
            mk_const_f32(2, 3.0),
            mk_b(TpuOpCode::Send, &[1], 3, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::While,
                &[],
                4,
                InstructionAttrs {
                    sub_computations: vec![vec![mk_b(
                        TpuOpCode::NegF32,
                        &[2],
                        5,
                        InstructionAttrs::default(),
                    )]],
                    ..InstructionAttrs::default()
                },
            ),
        ];
        prune_dead_pure_bundles(&mut prune_list, &[4]);
        assert_eq!(prune_list.len(), 4);
    }

    /// Exercises `OptimizationBarrier` peeling, `S32`/`S64`/splat/`BroadcastInDim`/`Concatenate`
    /// constant index decoding, `Slice`/`DynamicSlice`/`Gather` 4D window extraction,
    /// `fold_single_consumer_4d_slices` fallback arms, and `Select(mask, ReduceMax, 0.0)` unwrapping.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_flash_attention_fusion_barrier_const_indices_dynamic_gather_and_select_max() {
        let mk_sh = |et: ElementType, dims: &[i64]| -> Shape {
            Shape {
                element_type: et,
                dynamic_dims: vec![false; dims.len()],
                layout: MemoryLayout::default_tpu_tiled(dims.len()),
                dims: dims.to_vec(),
            }
        };
        let mk_b = |op: TpuOpCode,
                    ops: &[usize],
                    out: usize,
                    attrs: InstructionAttrs|
         -> TpuInstructionBundle {
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: op,
                operand_slots: ops.to_vec(),
                output_slot: out,
                sync_flag_id: 0,
                attrs,
            }
        };
        let mk_const_f32 = |out: usize, v: f32| -> TpuInstructionBundle {
            mk_b(
                TpuOpCode::Constant,
                &[],
                out,
                InstructionAttrs {
                    constant_bytes: v.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::F32, &[1])),
                    ..InstructionAttrs::default()
                },
            )
        };

        // 1. `peel_identity` with `CustomCall` ("OptimizationBarrier" vs non-barrier target)
        let barrier_bundles = vec![
            mk_const_f32(1, 1.0),
            mk_b(
                TpuOpCode::CustomCall,
                &[1],
                2,
                InstructionAttrs {
                    custom_call_target: String::from("OptimizationBarrier"),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::CustomCall,
                &[1],
                3,
                InstructionAttrs {
                    custom_call_target: String::from("OtherCustomTarget"),
                    ..InstructionAttrs::default()
                },
            ),
        ];
        let b_idx = BundleDefIndex::new(&barrier_bundles);
        assert_eq!(b_idx.peel_identity(2), 1);
        assert_eq!(b_idx.peel_identity(3), 3);

        // 2. `decode_const_nonneg_indices` across S64, S32, splat, BroadcastInDim, Concatenate, cyclic, and invalid cases
        let mut s64_bytes = Vec::with_capacity(16);
        s64_bytes.extend_from_slice(&3_i64.to_le_bytes());
        s64_bytes.extend_from_slice(&(-2_i64).to_le_bytes());
        let mut s32_pair_bytes = Vec::with_capacity(8);
        s32_pair_bytes.extend_from_slice(&1_i32.to_le_bytes());
        s32_pair_bytes.extend_from_slice(&(-4_i32).to_le_bytes());

        let const_bundles = vec![
            mk_b(TpuOpCode::NegF32, &[0], 10, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Constant,
                &[],
                11,
                InstructionAttrs {
                    constant_bytes: s64_bytes,
                    output_shape: Some(mk_sh(ElementType::S64, &[2])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                12,
                InstructionAttrs {
                    constant_bytes: Vec::new(),
                    output_shape: Some(mk_sh(ElementType::S64, &[0])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                13,
                InstructionAttrs {
                    constant_bytes: vec![1, 2, 3],
                    output_shape: Some(mk_sh(ElementType::S64, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                14,
                InstructionAttrs {
                    constant_bytes: s32_pair_bytes.clone(),
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                15,
                InstructionAttrs {
                    constant_bytes: Vec::new(),
                    output_shape: Some(mk_sh(ElementType::S32, &[0])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                16,
                InstructionAttrs {
                    constant_bytes: vec![1, 2],
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_const_f32(17, 1.0),
            mk_b(TpuOpCode::Identity, &[18], 18, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Constant,
                &[],
                19,
                InstructionAttrs {
                    constant_bytes: 5_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[32])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                20,
                InstructionAttrs {
                    constant_bytes: 5_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[2])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Reshape, &[], 21, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[999],
                22,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[11],
                23,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::S64, &[2])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Reshape,
                &[100],
                24,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[100],
                25,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::S32, &[32])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                &[100],
                26,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::S32, &[2])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Concatenate, &[], 27, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Concatenate,
                &[100, 999],
                28,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Concatenate,
                &[100, 101],
                29,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                100,
                InstructionAttrs {
                    constant_bytes: 1_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                101,
                InstructionAttrs {
                    constant_bytes: 2_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                102,
                InstructionAttrs {
                    constant_bytes: 28_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                103,
                InstructionAttrs {
                    constant_bytes: 0_i32.to_le_bytes().to_vec(),
                    output_shape: Some(mk_sh(ElementType::S32, &[1])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Constant,
                &[],
                110,
                InstructionAttrs {
                    constant_bytes: s32_pair_bytes,
                    output_shape: Some(mk_sh(ElementType::S32, &[2])),
                    ..InstructionAttrs::default()
                },
            ),
        ];
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 999),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 10),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 11),
            Some(vec![3, 0])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 12),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 13),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 14),
            Some(vec![1, 0])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 15),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 16),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 17),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 18),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 19),
            Some(vec![5])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 20),
            Some(vec![5, 5])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 21),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 22),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 23),
            Some(vec![3, 0])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 24),
            Some(vec![1])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 25),
            Some(vec![1])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 26),
            Some(vec![1, 1])
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 27),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 28),
            None
        );
        assert_eq!(
            FlashAttentionPatternFusionPass::decode_const_nonneg_indices(&const_bundles, 29),
            Some(vec![1, 2])
        );

        // 3. `extract_4d_consumer_window` across `Slice`, `DynamicSlice`, `Gather`, and fallback opcodes
        let fa_dims = [2_usize, 8, 32, 16];
        for bad_sl in vec![
            mk_b(TpuOpCode::Slice, &[1, 2], 50, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Slice,
                &[1],
                50,
                InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[1],
                50,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[1],
                50,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    slice_strides: vec![1, 2, 1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[1],
                50,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 8, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 100],
                50,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 100, 101, 102, 103],
                50,
                InstructionAttrs::default(),
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 100, 101, 102, 103],
                50,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 100, 101, 102, 103],
                50,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[0, 1, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 100, 101, 102, 103],
                50,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[99, 1, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::DynamicSlice,
                &[1, 999, 101, 102, 103],
                50,
                InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Gather, &[1], 50, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_operand_batching_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1, 8, 4],
                    gather_offset_dims: vec![1, 0],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    output_shape: None,
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 999],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    gather_start_index_map: vec![0, 1, 2],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![0, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![99, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Gather,
                &[1, 110],
                50,
                InstructionAttrs {
                    gather_slice_sizes: vec![1, 1, 8, 4],
                    gather_offset_dims: vec![0, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 5])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::NegF32, &[1], 50, InstructionAttrs::default()),
        ] {
            assert!(
                FlashAttentionPatternFusionPass::extract_4d_consumer_window(
                    &const_bundles,
                    fa_dims,
                    &bad_sl,
                )
                .is_none()
            );
        }

        let valid_dyn_sl = mk_b(
            TpuOpCode::DynamicSlice,
            &[1, 100, 101, 102, 103],
            51,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::F32, &[1, 1, 8, 4])),
                ..InstructionAttrs::default()
            },
        );
        let dyn_win = FlashAttentionPatternFusionPass::extract_4d_consumer_window(
            &const_bundles,
            fa_dims,
            &valid_dyn_sl,
        );
        assert_eq!(
            dyn_win.map(|(s, l, _, _, slot)| (s, l, slot)),
            Some((vec![1, 2, 24, 0], vec![2, 3, 32, 4], 51))
        );

        let valid_gather = mk_b(
            TpuOpCode::Gather,
            &[1, 110],
            52,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 8, 4],
                gather_offset_dims: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 4])),
                ..InstructionAttrs::default()
            },
        );
        let gather_win = FlashAttentionPatternFusionPass::extract_4d_consumer_window(
            &const_bundles,
            fa_dims,
            &valid_gather,
        );
        assert_eq!(
            gather_win.map(|(s, l, _, _, slot)| (s, l, slot)),
            Some((vec![1, 0, 0, 0], vec![2, 1, 8, 4], 52))
        );

        // 4. `fold_single_consumer_4d_slices` missing branches (`897 F`, `899 F`, `911 F`, `932 F`, `933 F`, `940 F`, `955 F`)
        let fa_attr = FlashAttentionFusionAttr {
            batch_size: 2,
            num_q_heads: 8,
            num_kv_heads: 2,
            gqa_ratio: GqaHeadRatio(4),
            q_seq_len: 32,
            kv_seq_len: 32,
            head_dim: 16,
            scale_bits: 0.25_f32.to_bits(),
            mask_kind: AttentionMaskKind::Unmasked,
            quantize_probs_bf16: false,
        };
        let mut fold_edges = vec![
            // (a) Single consumer is `NegF32` (not Slice/DynamicSlice/Gather -> `899 F`, `897 F`, `906 continue`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                10,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::NegF32, &[10], 11, InstructionAttrs::default()),
            // (b) Single consumer is non-unit-stride `Slice` (`extract_4d_consumer_window == None` -> `911 F`, `986`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                20,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[20],
                21,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    slice_strides: vec![1, 2, 1, 1],
                    ..InstructionAttrs::default()
                },
            ),
            // (c) `cur_out_slot` (`31`) IS live-out (`932 F`, `985`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                30,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[30],
                31,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    ..InstructionAttrs::default()
                },
            ),
            // (d) `cur_out_slot` (`41`) is non-live-out with 2 consumers (`932 T`, `933 F`, `985`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                40,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[40],
                41,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::AddF32,
                &[41, 41],
                42,
                InstructionAttrs::default(),
            ),
            // (e) Unrelated `Reshape(&[0])` (`940 F`) + non-unit-stride secondary `Slice(&[51])` (`955 F`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                50,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[50],
                51,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 16, 8],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Reshape, &[0], 58, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Slice,
                &[51],
                52,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    slice_strides: vec![1, 1, 2, 1],
                    ..InstructionAttrs::default()
                },
            ),
            // (f) `Reshape(&[61], 62)` whose output slot `62` has 2 uses (`use_counts == Some(2)` -> `998 F`)
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                60,
                InstructionAttrs {
                    flash_attention: Some(fa_attr),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[60],
                61,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![1, 1, 8, 4],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(TpuOpCode::Reshape, &[61], 62, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::AddF32,
                &[62, 62],
                63,
                InstructionAttrs::default(),
            ),
        ];
        FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
            &mut fold_edges,
            &[11, 21, 31, 42, 52, 58, 63],
        );
        assert!(
            fold_edges
                .first()
                .is_some_and(|b| b.attrs.slice_limits.is_empty())
        );

        // 5. `Select(cond, ReduceMax, f_slot)` around `ReduceMax` in `try_match_at_dot2` (`1110..1125`)
        let build_select_max_sdpa = |sel_ops: &[usize]| -> Vec<TpuInstructionBundle> {
            vec![
                mk_const_f32(10, 0.0),
                mk_const_f32(11, 1.0),
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[0, 1],
                    12,
                    InstructionAttrs {
                        dot_lhs_contracting_dims: vec![1],
                        dot_rhs_contracting_dims: vec![1],
                        input_shapes: vec![
                            mk_sh(ElementType::F32, &[4, 8]),
                            mk_sh(ElementType::F32, &[4, 8]),
                        ],
                        output_shape: Some(mk_sh(ElementType::F32, &[4, 4])),
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::ReduceMax,
                    &[12],
                    13,
                    InstructionAttrs {
                        reduce_dims: vec![1],
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(TpuOpCode::Select, sel_ops, 14, InstructionAttrs::default()),
                mk_b(
                    TpuOpCode::SubF32,
                    &[12, 14],
                    15,
                    InstructionAttrs::default(),
                ),
                mk_b(TpuOpCode::ExpF32, &[15], 16, InstructionAttrs::default()),
                mk_b(
                    TpuOpCode::ReduceSumF32,
                    &[16],
                    17,
                    InstructionAttrs {
                        reduce_dims: vec![1],
                        ..InstructionAttrs::default()
                    },
                ),
                mk_b(
                    TpuOpCode::DivF32,
                    &[16, 17],
                    18,
                    InstructionAttrs::default(),
                ),
                mk_b(
                    TpuOpCode::DotGeneralF32,
                    &[18, 2],
                    19,
                    InstructionAttrs {
                        dot_lhs_contracting_dims: vec![1],
                        dot_rhs_contracting_dims: vec![0],
                        input_shapes: vec![
                            mk_sh(ElementType::F32, &[4, 4]),
                            mk_sh(ElementType::F32, &[4, 8]),
                        ],
                        output_shape: Some(mk_sh(ElementType::F32, &[4, 8])),
                        ..InstructionAttrs::default()
                    },
                ),
            ]
        };

        let mut bad_arity = build_select_max_sdpa(&[3, 13]);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles_with_options(&mut bad_arity, &[19], 16_384, false)
                .fused_attention_ops,
            0
        );
        let mut nonzero_false = build_select_max_sdpa(&[3, 13, 11]);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles_with_options(&mut nonzero_false, &[19], 16_384, false)
                .fused_attention_ops,
            0
        );
        let mut zero_false = build_select_max_sdpa(&[3, 13, 10]);
        assert_eq!(
            FlashAttentionPatternFusionPass
                .fuse_instruction_bundles_with_options(&mut zero_false, &[19], 16_384, false)
                .fused_attention_ops,
            1
        );

        // Cover `compose_secondary_4d_consumer_window` (non-`Slice` `Gather` success + failure + short starts/limits)
        let idx_zero_b = mk_b(
            TpuOpCode::Constant,
            &[],
            50,
            InstructionAttrs {
                output_shape: Some(mk_sh(ElementType::S32, &[2])),
                constant_bytes: vec![0_u8; 8],
                ..InstructionAttrs::default()
            },
        );
        let gather_2nd = mk_b(
            TpuOpCode::Gather,
            &[51, 50],
            52,
            InstructionAttrs {
                gather_slice_sizes: vec![1, 1, 16, 4],
                gather_offset_dims: vec![0, 1],
                gather_start_index_map: vec![0, 1],
                output_shape: Some(mk_sh(ElementType::F32, &[16, 4])),
                ..InstructionAttrs::default()
            },
        );
        for (bad_s, bad_l) in [
            (&[][..], &[2_usize, 8, 16, 4][..]),
            (&[0_usize, 0, 0, 0][..], &[][..]),
            (&[0_usize][..], &[2_usize, 8, 16, 4][..]),
            (&[0_usize, 0, 0, 0][..], &[2_usize][..]),
            (&[0_usize, 0][..], &[2_usize, 8, 16, 4][..]),
            (&[0_usize, 0, 0, 0][..], &[2_usize, 8][..]),
            (&[0_usize, 0, 0][..], &[2_usize, 8, 16, 4][..]),
            (&[0_usize, 0, 0, 0][..], &[2_usize, 8, 16][..]),
        ] {
            assert!(
                FlashAttentionPatternFusionPass::compose_secondary_4d_consumer_window(
                    std::slice::from_ref(&idx_zero_b),
                    bad_s,
                    bad_l,
                    &gather_2nd,
                )
                .is_none()
            );
        }
        assert!(
            FlashAttentionPatternFusionPass::compose_secondary_4d_consumer_window(
                &[],
                &[0, 0, 0, 0],
                &[2, 8, 16, 4],
                &gather_2nd,
            )
            .is_none()
        );
        let mut slice_then_gather = vec![
            idx_zero_b,
            mk_b(
                TpuOpCode::FlashAttentionFused,
                &[0, 1, 2],
                49,
                InstructionAttrs {
                    flash_attention: Some(FlashAttentionFusionAttr {
                        batch_size: 2,
                        num_q_heads: 8,
                        num_kv_heads: 2,
                        gqa_ratio: GqaHeadRatio(4),
                        q_seq_len: 256,
                        kv_seq_len: 256,
                        head_dim: 64,
                        scale_bits: 0.125_f32.to_bits(),
                        mask_kind: AttentionMaskKind::CausalLowerTriangular,
                        quantize_probs_bf16: true,
                    }),
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 8, 256, 64])),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::Slice,
                &[49],
                51,
                InstructionAttrs {
                    slice_starts: vec![0, 0, 0, 0],
                    slice_limits: vec![2, 8, 16, 4],
                    slice_strides: vec![1, 1, 1, 1],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 8, 16, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            gather_2nd,
        ];
        FlashAttentionPatternFusionPass::fold_single_consumer_4d_slices(
            &mut slice_then_gather,
            &[52],
        );
        assert_eq!(
            slice_then_gather
                .get(1)
                .map(|b| b.attrs.slice_limits.as_slice()),
            Some(&[1_usize, 1, 16, 4][..])
        );
    }
}
