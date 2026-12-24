//! Transitive multi-hop elementwise DAG fusion, reduction/dot-epilogue fusion,
//!
//! and algebraic basis/diagonal/trace/outer-product folding over lowered [`TpuInstructionBundle`] streams.
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use crate::compiler::opcode::{
    FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
    InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::types::{CollectiveReductionOp, ElementType, FusionKind, FusionRegionId, Shape};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of micro-instructions packed into a single [`FusedElementwiseDag`].
pub(super) const MAX_DAG_MICRO_OPS: usize = 60;

/// Maximum square matrix dimension `N` for compile-time constant folding of structural `eye(N)` graphs.
pub(super) const MAX_CONST_FOLD_EYE_DIM: usize = 128;

/// Encodes a StableHLO/HLO comparison direction string into the compact `0..=5` [`FusedMicroInstruction::cmp_dir`] code.
///
/// # Arguments
///
/// * `opcode` - Comparison [`TpuOpCode`] (`CompareEq`, `CompareLt`, or `CompareGt`).
/// * `dir` - Optional direction string (`"EQ"`, `"NE"`, `"LT"`, `"LE"`, `"GT"`, `"GE"`).
#[must_use]
pub fn encode_fused_cmp_dir(opcode: TpuOpCode, dir: &str) -> u8 {
    match (opcode, dir) {
        (_, "NE") => 1,
        (_, "LT") => 2,
        (_, "LE") => 3,
        (_, "GT") => 4,
        (_, "GE") => 5,
        (_, "EQ") | (TpuOpCode::CompareEq, _) => 0,
        (TpuOpCode::CompareLt, _) => 2,
        _ => 4,
    }
}

/// Evaluates a compact `0..=5` comparison code on two `f32` scalars, returning `1.0` for `true` and `0.0` for `false`.
///
/// # Arguments
///
/// * `cmp_dir` - Encoded comparison direction (`0 = EQ`, `1 = NE`, `2 = LT`, `3 = LE`, `4 = GT`, `5 = GE`).
/// * `lhs` - Left-hand `f32` operand.
/// * `rhs` - Right-hand `f32` operand.
#[inline]
#[must_use]
#[allow(clippy::float_cmp)]
pub fn eval_fused_cmp_f32(cmp_dir: u8, lhs: f32, rhs: f32) -> f32 {
    let bit = match cmp_dir {
        0 => lhs == rhs,
        1 => lhs != rhs,
        2 => lhs < rhs,
        3 => lhs <= rhs,
        4 => lhs > rhs,
        _ => lhs >= rhs,
    };
    if bit { 1.0_f32 } else { 0.0_f32 }
}

/// Simplifies lowered [`TpuInstructionBundle`] graphs for Jacobian basis contractions (`dot(x, eye(N))`, `dot(eye(N), x)`), nested broadcasts, identity slices,
///
/// `OuterProductF32`, `DiagonalExtract`, and `TraceSum`.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots that must remain defined.
#[allow(clippy::too_many_lines)]
pub fn simplify_algebraic_basis_and_linalg_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    let mut rewrites = 0_usize;
    let mut bypassed_candidate_slots: BTreeSet<usize> = BTreeSet::new();

    // Map `slot -> (src_slot, broadcast_dims, src_shape)` for nested BroadcastInDim composition.
    let mut bcast_chain: BTreeMap<usize, (usize, Vec<usize>, Option<Shape>)> = BTreeMap::new();
    // Map `slot -> (square_dim_n, iota_axis)` for 2D `[N, N]` Iota streams.
    let mut iota_2d_slots: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    // Map `slot -> len_k` for 1D `[K]` `0..K` index streams (including negative-index wrap select).
    let mut iota_1d_slots: BTreeMap<usize, usize> = BTreeMap::new();
    // Set of `[K, 2]` `[i, i]` diagonal gather index tensors.
    let mut diag_gather_idx_slots: BTreeSet<usize> = BTreeSet::new();
    // Map `slot -> square_dim_n` for `[N, N]` `Pred` identity masks (`iota0 == iota1`).
    let mut eye_pred_slots: BTreeMap<usize, usize> = BTreeMap::new();
    // Map `slot -> square_dim_n` for `[N, N]` `F32` identity matrices `eye(N)`.
    let mut eye_f32_slots: BTreeMap<usize, usize> = BTreeMap::new();
    // Set of zero-valued constant / broadcast slots.
    let mut zero_slots: BTreeSet<usize> = BTreeSet::new();
    // Map `slot -> (vec_1d_slot, vec_1d_shape, axis)` for 1D->2D row/col broadcasts.
    let mut bcast_1d_to_2d: BTreeMap<usize, (usize, Shape, usize)> = BTreeMap::new();
    // Map `slot -> (x_slot, x_shape, y_slot, y_shape)` for `OuterProductF32` outputs.
    let mut outer_slots: BTreeMap<usize, (usize, Shape, usize, Shape)> = BTreeMap::new();
    // Map `slot -> (mat_slot, mat_shape)` for `Select(eye_pred, mat, 0.0)` and `DiagonalExtract(mat)`.
    let mut diag_masked_slots: BTreeMap<usize, (usize, Shape)> = BTreeMap::new();
    let mut diag_vec_slots: BTreeMap<usize, (usize, Shape)> = BTreeMap::new();
    // Alias map for newly-folded `Slice` / `DotGeneral(x, eye)` `Identity` ops (`id_out_slot -> src_slot`).
    let mut identity_aliases: BTreeMap<usize, usize> = BTreeMap::new();

    for bundle in bundles.iter_mut() {
        let mut newly_folded_identity = false;
        for op_mut in &mut bundle.operand_slots {
            if let Some(&canon) = identity_aliases.get(op_mut) {
                bypassed_candidate_slots.insert(*op_mut);
                *op_mut = canon;
            }
        }

        // 1. Compose nested BroadcastInDim chains (`[N] -> [N, 1] -> [N, M]` => `[N] -> [N, M]`).
        if bundle.opcode == TpuOpCode::BroadcastInDim
            && let Some(&src_slot) = bundle.operand_slots.first()
            && let Some((orig_slot, prev_dims, orig_sh)) = bcast_chain.get(&src_slot).cloned()
        {
            let composed: Vec<usize> = prev_dims
                .iter()
                .filter_map(|&d| bundle.attrs.broadcast_dims.get(d).copied())
                .collect();
            if composed.len() == prev_dims.len() {
                bypassed_candidate_slots.insert(src_slot);
                bundle.operand_slots = vec![orig_slot];
                bundle.attrs.broadcast_dims = composed;
                if let Some(sh) = orig_sh {
                    bundle.attrs.input_shapes = vec![sh];
                }
                rewrites = rewrites.saturating_add(1);
            }
        }

        // 2. Fold full-range identity Slice `[0..D_i : 1]` into Identity.
        if bundle.opcode == TpuOpCode::Slice
            && let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            )
            && in_sh.element_type == out_sh.element_type
            && in_sh.dims == out_sh.dims
            && bundle.attrs.slice_starts.iter().all(|&s| s == 0)
            && bundle.attrs.slice_strides.iter().all(|&st| st <= 1)
        {
            bundle.opcode = TpuOpCode::Identity;
            newly_folded_identity = true;
            rewrites = rewrites.saturating_add(1);
        }

        // 3. Track zero constants and constant `eye(N)` matrices.
        if bundle.opcode == TpuOpCode::Constant && !bundle.attrs.constant_bytes.is_empty() {
            if bundle.attrs.constant_bytes.iter().all(|&b| b == 0) {
                zero_slots.insert(bundle.output_slot);
            } else if let Some(out_sh) = bundle.attrs.output_shape.as_ref()
                && out_sh.element_type == ElementType::F32
                && out_sh.dims.len() == 2
                && out_sh.dims.first() == out_sh.dims.get(1)
            {
                let n = usize::try_from(out_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                if n > 0 && is_f32_identity_bytes(&bundle.attrs.constant_bytes, n) {
                    eye_f32_slots.insert(bundle.output_slot, n);
                }
            }
        }

        // 4. Track 1D and 2D Iota streams, diagonal index builders, and structural `eye(N)`.
        if bundle.opcode == TpuOpCode::Iota
            && let Some(out_sh) = bundle.attrs.output_shape.as_ref()
        {
            if out_sh.dims.len() == 2 && out_sh.dims.first() == out_sh.dims.get(1) {
                let n = usize::try_from(out_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                if n > 0 {
                    iota_2d_slots.insert(bundle.output_slot, (n, bundle.attrs.iota_dim));
                }
            } else if out_sh.dims.len() == 1 && bundle.attrs.iota_dim == 0 {
                let k = usize::try_from(out_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                if k > 0 {
                    iota_1d_slots.insert(bundle.output_slot, k);
                }
            }
        }

        if bundle.opcode == TpuOpCode::BroadcastInDim
            && let Some(&src_slot) = bundle.operand_slots.first()
        {
            if zero_slots.contains(&src_slot) {
                zero_slots.insert(bundle.output_slot);
            }
            bcast_chain.insert(
                bundle.output_slot,
                (
                    src_slot,
                    bundle.attrs.broadcast_dims.clone(),
                    bundle.attrs.input_shapes.first().cloned(),
                ),
            );
            if let (Some(in_sh), Some(out_sh)) = (
                bundle.attrs.input_shapes.first(),
                bundle.attrs.output_shape.as_ref(),
            ) {
                if in_sh.dims.len() == 1
                    && out_sh.dims.len() == 2
                    && bundle.attrs.broadcast_dims.len() == 1
                {
                    let ax = bundle.attrs.broadcast_dims.first().copied().unwrap_or(0);
                    if in_sh.element_type == ElementType::F32 {
                        bcast_1d_to_2d.insert(bundle.output_slot, (src_slot, in_sh.clone(), ax));
                    }
                    if ax == 0
                        && out_sh.dims.get(1) == Some(&1)
                        && let Some(&k) = iota_1d_slots.get(&src_slot)
                    {
                        iota_1d_slots.insert(bundle.output_slot, k);
                    }
                }
            }
        }

        if matches!(bundle.opcode, TpuOpCode::Reshape | TpuOpCode::Convert)
            && let Some(&src_slot) = bundle.operand_slots.first()
            && let Some(&k) = iota_1d_slots.get(&src_slot)
        {
            iota_1d_slots.insert(bundle.output_slot, k);
        }

        if matches!(bundle.opcode, TpuOpCode::AddF32 | TpuOpCode::AddS32)
            && bundle.operand_slots.len() == 2
        {
            let s0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let s1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if zero_slots.contains(&s1) {
                if let Some(&info) = iota_2d_slots.get(&s0) {
                    iota_2d_slots.insert(bundle.output_slot, info);
                }
                if let Some(&k) = iota_1d_slots.get(&s0) {
                    iota_1d_slots.insert(bundle.output_slot, k);
                }
            } else if zero_slots.contains(&s0) {
                if let Some(&info) = iota_2d_slots.get(&s1) {
                    iota_2d_slots.insert(bundle.output_slot, info);
                }
                if let Some(&k) = iota_1d_slots.get(&s1) {
                    iota_1d_slots.insert(bundle.output_slot, k);
                }
            }
        }

        // Negative-index wrap guard in JAX `jnp.diagonal`: `select(iota < 0, iota + K, iota)` -> `iota`.
        if bundle.opcode == TpuOpCode::Select && bundle.operand_slots.len() == 3 {
            let cond_s = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let true_s = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            let false_s = bundle.operand_slots.get(2).copied().unwrap_or(usize::MAX);
            if let Some(&k) = iota_1d_slots.get(&false_s) {
                iota_1d_slots.insert(bundle.output_slot, k);
            }
            if eye_pred_slots.contains_key(&cond_s)
                && zero_slots.contains(&false_s)
                && let Some(mat_sh) = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .cloned()
                    .or_else(|| bundle.attrs.output_shape.clone())
                && mat_sh.element_type == ElementType::F32
                && mat_sh.dims.len() == 2
            {
                diag_masked_slots.insert(bundle.output_slot, (true_s, mat_sh));
            }
        }

        if bundle.opcode == TpuOpCode::Concatenate
            && bundle.attrs.concat_dim == 1
            && bundle.operand_slots.len() == 2
        {
            let c0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let c1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if let (Some(&k0), Some(&k1)) = (iota_1d_slots.get(&c0), iota_1d_slots.get(&c1))
                && k0 == k1
            {
                diag_gather_idx_slots.insert(bundle.output_slot);
            }
        }

        if bundle.opcode == TpuOpCode::CompareEq
            && (bundle.attrs.comparison_direction.is_empty()
                || bundle.attrs.comparison_direction == "EQ")
            && bundle.operand_slots.len() == 2
        {
            let s0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let s1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if let (Some(&(n0, ax0)), Some(&(n1, ax1))) =
                (iota_2d_slots.get(&s0), iota_2d_slots.get(&s1))
                && n0 == n1
                && ((ax0 == 0 && ax1 == 1) || (ax0 == 1 && ax1 == 0))
            {
                eye_pred_slots.insert(bundle.output_slot, n0);
            }
        }

        if bundle.opcode == TpuOpCode::Convert
            && let Some(&src_slot) = bundle.operand_slots.first()
            && let Some(&n) = eye_pred_slots.get(&src_slot)
            && bundle
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.element_type == ElementType::F32)
        {
            eye_f32_slots.insert(bundle.output_slot, n);
            if n <= MAX_CONST_FOLD_EYE_DIM {
                bypassed_candidate_slots.insert(src_slot);
                bundle.opcode = TpuOpCode::Constant;
                bundle.operand_slots.clear();
                bundle.attrs.constant_bytes = build_f32_identity_bytes(n);
                rewrites = rewrites.saturating_add(1);
            }
        }

        // 5. Fold `dot(x, eye(N))` and `dot(eye(N), x)` into `Identity` or `Transpose([1, 0])`.
        if bundle.opcode == TpuOpCode::DotGeneralF32
            && bundle.operand_slots.len() == 2
            && bundle.attrs.dot_lhs_batch_dims.is_empty()
            && bundle.attrs.dot_rhs_batch_dims.is_empty()
            && bundle.attrs.input_shapes.len() >= 2
        {
            let lhs = bundle.operand_slots.first().copied().unwrap_or(0);
            let rhs = bundle.operand_slots.get(1).copied().unwrap_or(0);
            let lhs_sh = bundle.attrs.input_shapes.first().cloned();
            let rhs_sh = bundle.attrs.input_shapes.get(1).cloned();
            let both_2d = lhs_sh.as_ref().is_some_and(|s| s.dims.len() == 2)
                && rhs_sh.as_ref().is_some_and(|s| s.dims.len() == 2);
            if both_2d {
                if eye_f32_slots.contains_key(&rhs) {
                    if bundle.attrs.dot_lhs_contracting_dims == [1] {
                        bypassed_candidate_slots.insert(rhs);
                        bundle.opcode = TpuOpCode::Identity;
                        bundle.operand_slots = vec![lhs];
                        bundle.attrs.input_shapes = lhs_sh.into_iter().collect();
                        newly_folded_identity = true;
                        rewrites = rewrites.saturating_add(1);
                    } else if bundle.attrs.dot_lhs_contracting_dims == [0] {
                        bypassed_candidate_slots.insert(rhs);
                        bundle.opcode = TpuOpCode::Transpose;
                        bundle.operand_slots = vec![lhs];
                        bundle.attrs.permutation = vec![1, 0];
                        bundle.attrs.input_shapes = lhs_sh.into_iter().collect();
                        rewrites = rewrites.saturating_add(1);
                    }
                } else if eye_f32_slots.contains_key(&lhs) {
                    if bundle.attrs.dot_rhs_contracting_dims == [0] {
                        bypassed_candidate_slots.insert(lhs);
                        bundle.opcode = TpuOpCode::Identity;
                        bundle.operand_slots = vec![rhs];
                        bundle.attrs.input_shapes = rhs_sh.into_iter().collect();
                        newly_folded_identity = true;
                        rewrites = rewrites.saturating_add(1);
                    } else if bundle.attrs.dot_rhs_contracting_dims == [1] {
                        bypassed_candidate_slots.insert(lhs);
                        bundle.opcode = TpuOpCode::Transpose;
                        bundle.operand_slots = vec![rhs];
                        bundle.attrs.permutation = vec![1, 0];
                        bundle.attrs.input_shapes = rhs_sh.into_iter().collect();
                        rewrites = rewrites.saturating_add(1);
                    }
                }
            }
        }

        // 6. Fold `MulF32(Broadcast(x, [0]), Broadcast(y, [1]))` into `OuterProductF32(x, y)`.
        if bundle.opcode == TpuOpCode::MulF32
            && bundle.operand_slots.len() == 2
            && bundle
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.element_type == ElementType::F32 && s.dims.len() == 2)
        {
            let s0 = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let s1 = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            let pair = match (bcast_1d_to_2d.get(&s0), bcast_1d_to_2d.get(&s1)) {
                (Some((vx, shx, 0)), Some((vy, shy, 1)))
                | (Some((vy, shy, 1)), Some((vx, shx, 0))) => {
                    Some((*vx, shx.clone(), *vy, shy.clone()))
                }
                _ => None,
            };
            if let Some((vx, shx, vy, shy)) = pair {
                bypassed_candidate_slots.insert(s0);
                bypassed_candidate_slots.insert(s1);
                bundle.opcode = TpuOpCode::OuterProductF32;
                bundle.operand_slots = vec![vx, vy];
                bundle.attrs.input_shapes = vec![shx.clone(), shy.clone()];
                outer_slots.insert(bundle.output_slot, (vx, shx, vy, shy));
                rewrites = rewrites.saturating_add(1);
            }
        }

        // 7. Fold diagonal `Gather(mat, [i, i])` into `MulF32(x, y)` (on `outer`) or `DiagonalExtract(mat)`.
        if bundle.opcode == TpuOpCode::Gather
            && bundle.operand_slots.len() == 2
            && bundle.attrs.gather_slice_sizes == [1, 1]
            && bundle.attrs.collapsed_slice_dims == [0, 1]
        {
            let mat_slot = bundle.operand_slots.first().copied().unwrap_or(usize::MAX);
            let idx_slot = bundle.operand_slots.get(1).copied().unwrap_or(usize::MAX);
            if diag_gather_idx_slots.contains(&idx_slot)
                && let Some(mat_sh) = bundle.attrs.input_shapes.first().cloned()
                && mat_sh.element_type == ElementType::F32
                && mat_sh.dims.len() == 2
            {
                bypassed_candidate_slots.insert(idx_slot);
                if let Some((vx, shx, vy, shy)) = outer_slots.get(&mat_slot).cloned()
                    && shx.dims == shy.dims
                {
                    bypassed_candidate_slots.insert(mat_slot);
                    bundle.opcode = TpuOpCode::MulF32;
                    bundle.operand_slots = vec![vx, vy];
                    bundle.attrs.input_shapes = vec![shx, shy];
                } else {
                    bundle.opcode = TpuOpCode::DiagonalExtract;
                    bundle.operand_slots = vec![mat_slot];
                    bundle.attrs.input_shapes = vec![mat_sh.clone()];
                    diag_vec_slots.insert(bundle.output_slot, (mat_slot, mat_sh));
                }
                rewrites = rewrites.saturating_add(1);
            }
        }

        // 8. Fold `ReduceSumF32(Select(eye_pred, mat, 0.0), [0, 1])` and `ReduceSumF32(DiagonalExtract(mat), [0])` into `TraceSum(mat)`.
        if bundle.opcode == TpuOpCode::ReduceSumF32
            && bundle.attrs.reduce_op_kind == CollectiveReductionOp::Sum
            && let Some(&src_slot) = bundle.operand_slots.first()
        {
            let matched_mat = if bundle.attrs.reduce_dims == [0, 1] {
                diag_masked_slots.get(&src_slot).cloned()
            } else if bundle.attrs.reduce_dims == [0] {
                diag_vec_slots.get(&src_slot).cloned()
            } else {
                None
            };
            if let Some((mat_slot, mat_sh)) = matched_mat {
                bypassed_candidate_slots.insert(src_slot);
                bundle.opcode = TpuOpCode::TraceSum;
                bundle.operand_slots = vec![mat_slot];
                bundle.attrs.input_shapes = vec![mat_sh];
                bundle.attrs.reduce_dims.clear();
                rewrites = rewrites.saturating_add(1);
            }
        }

        // 9. Propagate newly-folded `Identity` aliases so downstream consumers bypass intermediate copies.
        if bundle.opcode == TpuOpCode::Identity
            && let Some(&src_slot) = bundle.operand_slots.first()
        {
            if let Some(&n) = eye_f32_slots.get(&src_slot) {
                eye_f32_slots.insert(bundle.output_slot, n);
            }
            if newly_folded_identity
                && !output_slots.is_empty()
                && !output_slots.contains(&bundle.output_slot)
            {
                identity_aliases.insert(bundle.output_slot, src_slot);
                bypassed_candidate_slots.insert(bundle.output_slot);
            }
        }
    }

    if !bypassed_candidate_slots.is_empty() {
        prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_candidate_slots);
    }

    rewrites
}

/// Rank-2 prefix-slice pushdown, `FP8` convert folding, and sliced diagonal dot fusion.
///
mod rank2_dot_contraction;
pub use self::rank2_dot_contraction::*;
/// 2D slice-across-`AllReduce` pushdown, Trillium `BF16` dot promotion, and `BF16` FMA.
///
mod cast_epilogue_folding;
pub use self::cast_epilogue_folding::fold_narrow_precision_casts_into_dot_general;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::cast_epilogue_folding::*;
/// Transitive elementwise DAG fusion, dot epilogues, and Ironwood MX block-scaled dots.
///
mod elementwise_mx_fusion;
pub use self::elementwise_mx_fusion::*;

/// Unit tests for transitive DAG fusion, reduction/dot epilogues, and basis/diagonal/trace folding.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
