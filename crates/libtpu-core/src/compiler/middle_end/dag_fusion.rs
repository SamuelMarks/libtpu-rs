//! Transitive multi-hop elementwise DAG fusion, reduction/dot-epilogue fusion, and algebraic
//! basis/diagonal/trace/outer-product folding over lowered [`TpuInstructionBundle`] streams.

use crate::compiler::opcode::{
    FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction, FusedOperandSource,
    InstructionAttrs, TpuInstructionBundle, TpuOpCode,
};
use crate::types::{CollectiveReductionOp, ElementType, FusionKind, FusionRegionId, Shape};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum number of micro-instructions packed into a single [`FusedElementwiseDag`].
const MAX_DAG_MICRO_OPS: usize = 60;

/// Maximum square matrix dimension `N` for compile-time constant folding of structural `eye(N)` graphs.
const MAX_CONST_FOLD_EYE_DIM: usize = 128;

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

/// Simplifies lowered [`TpuInstructionBundle`] graphs for Jacobian basis contractions (`dot(x, eye(N))`,
/// `dot(eye(N), x)`), nested broadcasts, identity slices, `OuterProductF32`, `DiagonalExtract`,
/// and `TraceSum`.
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

/// Returns `(m, k, n)` when `bundle` is a canonical 2-operand rank-2 `DotGeneralF32`
/// (`[M, K] x [K, N] -> [M, N]`) with no batch dimensions and contracting dimensions `(1, 0)`.
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
fn canonical_rank2_dot_dims(bundle: &TpuInstructionBundle) -> Option<(usize, usize, usize)> {
    if bundle.opcode != TpuOpCode::DotGeneralF32
        || bundle.operand_slots.len() != 2
        || !bundle.attrs.dot_lhs_batch_dims.is_empty()
        || !bundle.attrs.dot_rhs_batch_dims.is_empty()
        || !(bundle.attrs.dot_lhs_contracting_dims.is_empty()
            || bundle.attrs.dot_lhs_contracting_dims == [1])
        || !(bundle.attrs.dot_rhs_contracting_dims.is_empty()
            || bundle.attrs.dot_rhs_contracting_dims == [0])
    {
        return None;
    }
    let l_sh = bundle.attrs.input_shapes.first()?;
    let r_sh = bundle.attrs.input_shapes.get(1)?;
    let o_sh = bundle.attrs.output_shape.as_ref()?;
    if l_sh.dims.len() != 2 || r_sh.dims.len() != 2 || o_sh.dims.len() != 2 {
        return None;
    }
    let m = usize::try_from(l_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
    let k_l = usize::try_from(l_sh.dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
    let k_r = usize::try_from(r_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
    let n = usize::try_from(r_sh.dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
    (m > 0 && n > 0 && k_l > 0 && k_l == k_r).then_some((m, k_l, n))
}

/// Builds a rank-2 [`Shape`] with `element_type` and extents `[rows, cols]`.
///
/// # Arguments
///
/// * `element_type` - Tensor [`ElementType`].
/// * `rows` - Outer dimension extent.
/// * `cols` - Inner dimension extent.
fn make_rank2_shape(element_type: ElementType, rows: usize, cols: usize) -> Shape {
    Shape {
        element_type,
        dims: vec![
            i64::try_from(rows).unwrap_or(1),
            i64::try_from(cols).unwrap_or(1),
        ],
        dynamic_dims: vec![false, false],
        layout: crate::types::MemoryLayout::default_tpu_tiled_for_type(2, element_type),
    }
}

/// Builds a stride-1 2D prefix [`TpuOpCode::Slice`] bundle `[0..r_lim, 0..c_lim]` on `src_slot`.
///
/// # Arguments
///
/// * `src_slot` - Source SSA slot.
/// * `in_shape` - Input rank-2 [`Shape`].
/// * `r_lim` - Row slice upper bound (`> 0`).
/// * `c_lim` - Column slice upper bound (`> 0`).
/// * `out_slot` - Fresh destination SSA slot.
fn make_rank2_prefix_slice_bundle(
    src_slot: usize,
    in_shape: Shape,
    r_lim: usize,
    c_lim: usize,
    out_slot: usize,
) -> TpuInstructionBundle {
    let out_shape = make_rank2_shape(in_shape.element_type, r_lim, c_lim);
    TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Slice,
        operand_slots: vec![src_slot],
        output_slot: out_slot,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![in_shape],
            output_shape: Some(out_shape),
            slice_starts: vec![0, 0],
            slice_limits: vec![r_lim, c_lim],
            slice_strides: vec![1, 1],
            ..InstructionAttrs::default()
        },
    }
}

/// Returns `true` when `opcode` is pointwise elementwise across an `[M, K]` rank-2 matrix.
///
/// # Arguments
///
/// * `opcode` - Candidate [`TpuOpCode`].
const fn is_rank2_pointwise_opcode(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::AddF32
            | TpuOpCode::AddS32
            | TpuOpCode::SubF32
            | TpuOpCode::MulF32
            | TpuOpCode::DivF32
            | TpuOpCode::Rem
            | TpuOpCode::MaxF32
            | TpuOpCode::MinF32
            | TpuOpCode::TanhF32
            | TpuOpCode::ExpF32
            | TpuOpCode::Log
            | TpuOpCode::Sine
            | TpuOpCode::Cosine
            | TpuOpCode::Sqrt
            | TpuOpCode::Rsqrt
            | TpuOpCode::Abs
            | TpuOpCode::NegF32
            | TpuOpCode::Logistic
            | TpuOpCode::Erf
            | TpuOpCode::Convert
            | TpuOpCode::Identity
            | TpuOpCode::FusedElementwise
    )
}

/// Discovers a single-exit `[m, k]` pointwise elementwise cone (such as `BF16`/`F32` `GeLU` or
/// `SwiGLU` activation DAGs with scalar-splat `BroadcastInDim` constants) rooted at a canonical
/// rank-2 `DotGeneralF32` (`d1`) and exiting solely into `h_slot` (`d2`'s LHS operand).
///
/// # Arguments
///
/// * `bundles` - Instruction stream being rewritten.
/// * `slot_def_idx` - Map from register slot to defining bundle index.
/// * `use_counts` - Total consumer reference count per register slot (including program outputs).
/// * `d2_idx` - Bundle index of downstream `DotGeneralF32` `d2`.
/// * `h_slot` - Register slot feeding `d2`'s LHS (`[m, k]`).
/// * `m` - Original row count `M` of `d2`'s LHS.
/// * `k` - Contracting column count `K` of `d2`'s LHS.
fn collect_upstream_rank2_dot_cone(
    bundles: &[TpuInstructionBundle],
    slot_def_idx: &BTreeMap<usize, usize>,
    use_counts: &BTreeMap<usize, usize>,
    d2_idx: usize,
    h_slot: usize,
    m: usize,
    k: usize,
) -> Option<(usize, usize, usize, Shape, ElementType, Vec<usize>)> {
    let mk_dims = [i64::try_from(m).unwrap_or(0), i64::try_from(k).unwrap_or(0)];
    let mut stack = vec![h_slot];
    let mut cone_indices = BTreeSet::new();
    let mut found_d1: Option<(usize, usize)> = None;

    while let Some(slot) = stack.pop() {
        let def_idx = slot_def_idx.get(&slot).copied().filter(|&i| i < d2_idx)?;
        if cone_indices.contains(&def_idx) || found_d1.is_some_and(|(d1_i, _)| d1_i == def_idx) {
            continue;
        }
        for b in bundles.iter().skip(def_idx).take(1) {
            if let Some((m1, k0, k1)) = canonical_rank2_dot_dims(b) {
                if (m1, k1) != (m, k) || found_d1.is_some() {
                    return None;
                }
                found_d1 = Some((def_idx, k0));
            } else if b
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.dims.as_slice() == mk_dims)
                && (b.opcode == TpuOpCode::Constant
                    || (b.opcode == TpuOpCode::BroadcastInDim
                        && b.operand_slots.len() == 1
                        && b.attrs.broadcast_dims.is_empty()
                        && b.attrs
                            .input_shapes
                            .first()
                            .is_some_and(|s| s.element_count() == 1)))
            {
                cone_indices.insert(def_idx);
            } else if is_rank2_pointwise_opcode(b.opcode)
                && !b.operand_slots.is_empty()
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.dims.as_slice() == mk_dims)
                && b.attrs.input_shapes.len() == b.operand_slots.len()
                && b.attrs
                    .input_shapes
                    .iter()
                    .all(|s| s.dims.as_slice() == mk_dims)
            {
                cone_indices.insert(def_idx);
                stack.extend(b.operand_slots.iter().copied());
            } else {
                return None;
            }
        }
    }

    let (d1_idx, k0) = found_d1?;
    let mut internal_uses: BTreeMap<usize, usize> = BTreeMap::new();
    bundles
        .get(d2_idx)
        .and_then(|b| b.operand_slots.first())
        .into_iter()
        .for_each(|&d2_lhs| {
            *internal_uses.entry(d2_lhs).or_insert(0) += 1;
        });
    for &c_idx in &cone_indices {
        let mut c_reads = BTreeSet::new();
        for cb in bundles.iter().skip(c_idx).take(1) {
            collect_all_read_slots(cb, &mut c_reads);
        }
        for op_s in c_reads {
            *internal_uses.entry(op_s).or_insert(0) += 1;
        }
    }
    for idx in cone_indices.iter().copied().chain(std::iter::once(d1_idx)) {
        let out_s = bundles.get(idx).map_or(0, |b| b.output_slot);
        if internal_uses.get(&out_s) != use_counts.get(&out_s) {
            return None;
        }
    }

    let mut out_res = None;
    for d1 in bundles.iter().skip(d1_idx).take(1) {
        for (&xf_s, xf_sh) in d1
            .operand_slots
            .iter()
            .take(1)
            .zip(d1.attrs.input_shapes.iter().take(1))
        {
            let d1_et = d1
                .attrs
                .output_shape
                .as_ref()
                .map_or(xf_sh.element_type, |s| s.element_type);
            out_res = Some((
                d1_idx,
                k0,
                xf_s,
                xf_sh.clone(),
                d1_et,
                cone_indices.iter().copied().collect(),
            ));
        }
    }
    out_res
}

/// Pushes trailing stride-1 2D prefix slices (`[:R, :C]`) upstream across rank-2 contractions.
///
/// Propagates slices through `AllReduceSumF32`, replicated `SPMDShardToFullShape`, and 2-layer
/// Megatron column-parallel -> activation -> row-parallel TP blocks when dead-output elision is enabled.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots.
#[allow(clippy::too_many_lines)]
pub fn pushdown_rank2_dot_prefix_slices(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    if bundles.len() < 2 {
        return 0;
    }
    let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut slot_def_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_slot = 0_usize;
    for (idx, b) in bundles.iter().enumerate() {
        max_slot = max_slot.max(b.output_slot);
        slot_def_idx.insert(b.output_slot, idx);
        let mut reads = BTreeSet::new();
        collect_all_read_slots(b, &mut reads);
        for s in reads {
            max_slot = max_slot.max(s);
            let entry = use_counts.entry(s).or_insert(0);
            *entry = (*entry).saturating_add(1);
        }
    }
    for &out_s in output_slots {
        max_slot = max_slot.max(out_s);
        let entry = use_counts.entry(out_s).or_insert(0);
        *entry = (*entry).saturating_add(1);
    }
    let mut next_slot = max_slot.saturating_add(1);
    let mut insertions: Vec<(usize, TpuInstructionBundle)> = Vec::new();
    let mut rewrites = 0_usize;

    for s_idx in 0..bundles.len() {
        let Some((mut cur_slot, r_lim, c_lim)) = bundles.get(s_idx).and_then(|sb| {
            let valid_strides =
                sb.attrs.slice_strides.is_empty() || sb.attrs.slice_strides == [1, 1];
            if sb.opcode == TpuOpCode::Slice
                && sb.operand_slots.len() == 1
                && sb.attrs.slice_starts == [0, 0]
                && sb.attrs.slice_limits.len() == 2
                && valid_strides
            {
                let r = sb.attrs.slice_limits.first().copied().unwrap_or(0);
                let c = sb.attrs.slice_limits.get(1).copied().unwrap_or(0);
                let src = sb.operand_slots.first().copied().unwrap_or(0);
                (r > 0 && c > 0).then_some((src, r, c))
            } else {
                None
            }
        }) else {
            continue;
        };

        let mut passthrough_indices: Vec<usize> = Vec::new();
        while use_counts.get(&cur_slot) == Some(&1)
            && let Some((p_idx, pb)) = slot_def_idx
                .get(&cur_slot)
                .copied()
                .filter(|&i| i < s_idx)
                .and_then(|i| bundles.get(i).map(|b| (i, b)))
        {
            let resolved_in_sh = pb.attrs.input_shapes.first().or_else(|| {
                pb.operand_slots
                    .first()
                    .and_then(|s| slot_def_idx.get(s))
                    .and_then(|&di| bundles.get(di))
                    .and_then(|db| db.attrs.output_shape.as_ref())
            });
            let same_2d = resolved_in_sh
                .zip(pb.attrs.output_shape.as_ref())
                .is_some_and(|(i_sh, o_sh)| i_sh.dims.len() == 2 && i_sh.dims == o_sh.dims);
            let is_pass = same_2d
                && pb.operand_slots.len() == 1
                && (pb.opcode == TpuOpCode::Identity
                    || pb.opcode == TpuOpCode::Convert
                    || pb.opcode == TpuOpCode::FusedElementwise
                    || (pb.opcode == TpuOpCode::AllReduceSumF32
                        && matches!(
                            pb.attrs.custom_call_target.as_str(),
                            "" | "sum" | "megatron.out_proj_hardware_async_dma_ring"
                        ))
                    || (pb.opcode == TpuOpCode::CustomCall
                        && matches!(
                            pb.attrs.custom_call_target.as_str(),
                            "SPMDShardToFullShape"
                                | "Sharding"
                                | "SPMDFullToShardShape"
                                | "xla.sdy.LocalToGlobalShape"
                                | "xla.sdy.GlobalToLocalShape"
                        )));
            if is_pass {
                passthrough_indices.push(p_idx);
                cur_slot = pb.operand_slots.first().copied().unwrap_or(0);
            } else {
                break;
            }
        }

        let Some(&d2_idx) = slot_def_idx
            .get(&cur_slot)
            .filter(|&&i| i < s_idx && use_counts.get(&cur_slot) == Some(&1))
        else {
            continue;
        };
        let Some((m, k, n, h_slot, wr_slot, h_sh, wr_sh, d2_out_et)) =
            bundles.get(d2_idx).and_then(|d2| {
                let (m, k, n) = canonical_rank2_dot_dims(d2)?;
                if d2.attrs.fused_dag.is_some()
                    || r_lim > m
                    || c_lim > n
                    || r_lim.saturating_mul(c_lim) >= m.saturating_mul(n)
                {
                    return None;
                }
                let h_s = d2.operand_slots.first().copied()?;
                let wr_s = d2.operand_slots.get(1).copied()?;
                let h_shape = d2.attrs.input_shapes.first()?.clone();
                let wr_shape = d2.attrs.input_shapes.get(1)?.clone();
                let out_et = d2.attrs.output_shape.as_ref()?.element_type;
                Some((m, k, n, h_s, wr_s, h_shape, wr_shape, out_et))
            })
        else {
            continue;
        };

        // Check for upstream single-exit `[M, K]` pointwise cone (e.g. `GeLU`/`SwiGLU` + `Convert`) rooted at `d1`
        let upstream_d1 = if r_lim < m {
            collect_upstream_rank2_dot_cone(
                bundles,
                &slot_def_idx,
                &use_counts,
                d2_idx,
                h_slot,
                m,
                k,
            )
        } else {
            None
        };

        if let Some((d1_idx, k0, xf_slot, xf_sh, d1_et, mid_cone_indices)) = upstream_d1 {
            let xf_sliced_slot = next_slot;
            next_slot = next_slot.saturating_add(1);
            let xf_new_sh = make_rank2_shape(xf_sh.element_type, r_lim, k0);
            insertions.push((
                d1_idx,
                make_rank2_prefix_slice_bundle(xf_slot, xf_sh, r_lim, k0, xf_sliced_slot),
            ));
            let new_mk_elems = r_lim.saturating_mul(k);
            bundles.get_mut(d1_idx).into_iter().for_each(|d1| {
                d1.operand_slots
                    .first_mut()
                    .into_iter()
                    .for_each(|s0| *s0 = xf_sliced_slot);
                d1.attrs
                    .input_shapes
                    .first_mut()
                    .into_iter()
                    .for_each(|sh0| *sh0 = xf_new_sh.clone());
                d1.attrs.output_shape = Some(make_rank2_shape(d1_et, r_lim, k));
                d1.attrs.fused_dag.as_mut().into_iter().for_each(|dag| {
                    dag.output_elems = new_mk_elems;
                    dag.external_strides = vec![FusedExternalInputStride::contiguous(new_mk_elems)];
                });
            });
            for u_idx in mid_cone_indices {
                bundles.get_mut(u_idx).into_iter().for_each(|ub| {
                    if ub.opcode == TpuOpCode::Constant {
                        let new_bytes =
                            ub.attrs
                                .output_shape
                                .as_ref()
                                .map_or(new_mk_elems * 4, |s| {
                                    make_rank2_shape(s.element_type, r_lim, k)
                                        .unpadded_byte_size()
                                        .0
                                });
                        let prefix = ub
                            .attrs
                            .constant_payload()
                            .get(..new_bytes)
                            .unwrap_or(&[])
                            .to_vec();
                        ub.attrs.constant_bytes = prefix;
                        ub.attrs.constant_slab = None;
                    } else if ub.opcode != TpuOpCode::BroadcastInDim {
                        for in_sh in &mut ub.attrs.input_shapes {
                            *in_sh = make_rank2_shape(in_sh.element_type, r_lim, k);
                        }
                    }
                    ub.attrs
                        .output_shape
                        .as_mut()
                        .into_iter()
                        .for_each(|out0| *out0 = make_rank2_shape(out0.element_type, r_lim, k));
                    ub.attrs.fused_dag.as_mut().into_iter().for_each(|dag| {
                        dag.output_elems = new_mk_elems;
                        dag.external_strides =
                            vec![FusedExternalInputStride::contiguous(new_mk_elems)];
                    });
                });
            }
        } else if r_lim < m {
            let h_sliced_slot = next_slot;
            next_slot = next_slot.saturating_add(1);
            insertions.push((
                d2_idx,
                make_rank2_prefix_slice_bundle(h_slot, h_sh.clone(), r_lim, k, h_sliced_slot),
            ));
            bundles.get_mut(d2_idx).into_iter().for_each(|d2| {
                d2.operand_slots
                    .first_mut()
                    .into_iter()
                    .for_each(|s0| *s0 = h_sliced_slot);
            });
        }

        if c_lim < n {
            let wr_sliced_slot = next_slot;
            next_slot = next_slot.saturating_add(1);
            insertions.push((
                d2_idx,
                make_rank2_prefix_slice_bundle(wr_slot, wr_sh.clone(), k, c_lim, wr_sliced_slot),
            ));
            bundles.get_mut(d2_idx).into_iter().for_each(|d2| {
                d2.operand_slots
                    .get_mut(1)
                    .into_iter()
                    .for_each(|s1| *s1 = wr_sliced_slot);
            });
        }

        let new_h_sh = make_rank2_shape(h_sh.element_type, r_lim, k);
        let new_wr_sh = make_rank2_shape(wr_sh.element_type, k, c_lim);
        let new_out_sh = make_rank2_shape(d2_out_et, r_lim, c_lim);
        bundles.get_mut(d2_idx).into_iter().for_each(|d2| {
            d2.attrs.input_shapes = vec![new_h_sh.clone(), new_wr_sh.clone()];
            d2.attrs.output_shape = Some(new_out_sh.clone());
        });
        let new_rc_elems = r_lim.saturating_mul(c_lim);
        let mut cur_pass_et = d2_out_et;
        for &p_idx in passthrough_indices.iter().rev() {
            bundles.get_mut(p_idx).into_iter().for_each(|pb| {
                let pb_in_et = pb
                    .attrs
                    .input_shapes
                    .first()
                    .map_or(cur_pass_et, |s| s.element_type);
                let pb_out_et = pb
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(pb_in_et, |s| s.element_type);
                pb.attrs.input_shapes = vec![make_rank2_shape(pb_in_et, r_lim, c_lim)];
                pb.attrs.output_shape = Some(make_rank2_shape(pb_out_et, r_lim, c_lim));
                pb.attrs.fused_dag.as_mut().into_iter().for_each(|dag| {
                    dag.output_elems = new_rc_elems;
                    dag.external_strides = vec![FusedExternalInputStride::contiguous(new_rc_elems)];
                });
                cur_pass_et = pb_out_et;
            });
        }
        let final_slice_sh = make_rank2_shape(cur_pass_et, r_lim, c_lim);
        bundles.get_mut(s_idx).into_iter().for_each(|sb| {
            sb.opcode = TpuOpCode::Identity;
            sb.attrs.input_shapes = vec![final_slice_sh.clone()];
            sb.attrs.output_shape = Some(final_slice_sh.clone());
            sb.attrs.slice_starts.clear();
            sb.attrs.slice_limits.clear();
            sb.attrs.slice_strides.clear();
        });
        rewrites = rewrites.saturating_add(1);
    }

    insertions.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (ins_idx, b) in insertions {
        bundles.insert(ins_idx.min(bundles.len()), b);
    }
    rewrites
}

/// Captured rank-2 `DotGeneralF32` producer metadata for `SlicedDiagonalDot` folding.
#[derive(Debug, Clone)]
struct Rank2DotCandidate {
    /// Left-hand SSA register slot.
    lhs_slot: usize,
    /// Left-hand tensor shape.
    lhs_shape: Shape,
    /// Right-hand SSA register slot.
    rhs_slot: usize,
    /// Right-hand tensor shape.
    rhs_shape: Shape,
    /// Row extent `M`.
    rows_m: usize,
    /// Shared contraction depth `K`.
    inner_k: usize,
    /// Column extent `N`.
    cols_n: usize,
    /// Fused `F8E4M3FN` operand quantization selector.
    fp8_quantize: crate::compiler::opcode::DotFp8QuantizeOperands,
    /// Contraction precision mode.
    precision_mode: crate::types::PrecisionMode,
}

/// Fuses `Convert(Bf16 | F32 -> F8E4M3Fn)` into `DotGeneralF32` and folds `SlicedDiagonalDot`.
///
/// When `allow_sliced_diagonal_elision` is `true`, single-consumer rank-2
/// `DotGeneralF32(A, B) -> DiagonalExtract [-> 1D Slice]` chains collapse into [`TpuOpCode::SlicedDiagonalDot`].
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots that must remain defined.
/// * `allow_sliced_diagonal_elision` - `false` when `--xla_tpu_disable_dead_output_elision=true` is set.
/// * `generation` - Target [`crate::types::TpuGeneration`] selecting `128` vs `256` systolic tree depth.
#[allow(clippy::too_many_lines)]
pub fn fuse_fp8_converts_and_sliced_diagonal_dots(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
    allow_sliced_diagonal_elision: bool,
    generation: crate::types::TpuGeneration,
) -> usize {
    if bundles.len() < 2 {
        return 0;
    }

    let mut rewrites = 0_usize;
    let mut bypassed_slots: BTreeSet<usize> = BTreeSet::new();

    // Count total uses of every SSA slot (treating live-out `output_slots` as an external use).
    let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for b in bundles.iter() {
        let mut reads = BTreeSet::new();
        collect_all_read_slots(b, &mut reads);
        for s in reads {
            let entry = use_counts.entry(s).or_insert(0);
            *entry = (*entry).saturating_add(1);
        }
    }
    for &out_s in output_slots {
        let entry = use_counts.entry(out_s).or_insert(0);
        *entry = (*entry).saturating_add(1);
    }

    // 1. Producer `Convert(Bf16 | F32 -> F8E4M3Fn) [-> Convert(F8E4M3Fn -> Bf16 | F32)]` and
    //    `Convert(F8E4M3Fn | F8E5M2 -> Bf16 | F32)` -> `DotGeneralF32` fusion (`#103` `8192_fp8`).
    let mut fp8_convert_sources: BTreeMap<usize, (usize, Shape, Vec<usize>, bool)> =
        BTreeMap::new();
    for b in bundles.iter() {
        if b.opcode == TpuOpCode::Convert
            && let [src_slot] = *b.operand_slots.as_slice()
            && use_counts.get(&b.output_slot) == Some(&1)
            && !output_slots.contains(&b.output_slot)
            && let (Some(in_sh), Some(out_sh)) =
                (b.attrs.input_shapes.first(), b.attrs.output_shape.as_ref())
        {
            if out_sh.element_type == ElementType::F8E4M3Fn
                && matches!(in_sh.element_type, ElementType::Bf16 | ElementType::F32)
            {
                fp8_convert_sources.insert(
                    b.output_slot,
                    (src_slot, in_sh.clone(), vec![b.output_slot], true),
                );
            } else if matches!(
                in_sh.element_type,
                ElementType::F8E4M3Fn | ElementType::F8E5M2
            ) && matches!(out_sh.element_type, ElementType::Bf16 | ElementType::F32)
            {
                if let Some((orig_slot, orig_sh, prev_bypass, quant_flag)) =
                    fp8_convert_sources.get(&src_slot).cloned()
                {
                    let mut chain = prev_bypass;
                    chain.push(b.output_slot);
                    fp8_convert_sources
                        .insert(b.output_slot, (orig_slot, orig_sh, chain, quant_flag));
                } else {
                    fp8_convert_sources.insert(
                        b.output_slot,
                        (src_slot, in_sh.clone(), vec![b.output_slot], false),
                    );
                }
            }
        }
    }

    if !fp8_convert_sources.is_empty() {
        for b in bundles.iter_mut() {
            if b.opcode == TpuOpCode::DotGeneralF32
                && let [op0, op1] = b.operand_slots.as_mut_slice()
                && let [sh0, sh1, ..] = b.attrs.input_shapes.as_mut_slice()
            {
                let lhs_s = *op0;
                let rhs_s = *op1;
                if let Some((orig_lhs, orig_sh, chain, quant_fp8)) =
                    fp8_convert_sources.get(&lhs_s).cloned()
                {
                    *op0 = orig_lhs;
                    *sh0 = orig_sh;
                    if quant_fp8 {
                        b.attrs.dot_fp8_quantize = b.attrs.dot_fp8_quantize.with_lhs();
                    }
                    bypassed_slots.extend(chain);
                    rewrites = rewrites.saturating_add(1);
                }
                if let Some((orig_rhs, orig_sh, chain, quant_fp8)) =
                    fp8_convert_sources.get(&rhs_s).cloned()
                {
                    *op1 = orig_rhs;
                    *sh1 = orig_sh;
                    if quant_fp8 {
                        b.attrs.dot_fp8_quantize = b.attrs.dot_fp8_quantize.with_rhs();
                    }
                    bypassed_slots.extend(chain);
                    rewrites = rewrites.saturating_add(1);
                }
            }
        }
    }

    // 2. `SlicedDiagonalDot` folding (`DotGeneralF32(A, B) -> DiagonalExtract [-> 1D Slice]`).
    if allow_sliced_diagonal_elision {
        let tree_order = match generation {
            crate::types::TpuGeneration::V6e | crate::types::TpuGeneration::V7x => {
                crate::types::AccumulationTreeOrder::SystolicTile256
            }
            _ => crate::types::AccumulationTreeOrder::SystolicTile128,
        };

        // Record single-consumer canonical rank-2 `DotGeneralF32` definitions.
        let mut dot2d_defs: BTreeMap<usize, Rank2DotCandidate> = BTreeMap::new();
        for b in bundles.iter() {
            if b.opcode == TpuOpCode::DotGeneralF32
                && b.operand_slots.len() == 2
                && use_counts.get(&b.output_slot) == Some(&1)
                && !output_slots.contains(&b.output_slot)
                && b.attrs.dot_lhs_batch_dims.is_empty()
                && b.attrs.dot_rhs_batch_dims.is_empty()
                && (b.attrs.dot_lhs_contracting_dims.is_empty()
                    || b.attrs.dot_lhs_contracting_dims == [1])
                && (b.attrs.dot_rhs_contracting_dims.is_empty()
                    || b.attrs.dot_rhs_contracting_dims == [0])
                && let (Some(l_sh), Some(r_sh)) =
                    (b.attrs.input_shapes.first(), b.attrs.input_shapes.get(1))
                && l_sh.dims.len() == 2
                && r_sh.dims.len() == 2
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_type == ElementType::F32)
            {
                let m = usize::try_from(l_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                let k_l = usize::try_from(l_sh.dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
                let k_r = usize::try_from(r_sh.dims.first().copied().unwrap_or(0)).unwrap_or(0);
                let n = usize::try_from(r_sh.dims.get(1).copied().unwrap_or(0)).unwrap_or(0);
                if m > 0 && n > 0 && k_l > 0 && k_l == k_r {
                    let lhs_s = b.operand_slots.first().copied().unwrap_or(0);
                    let rhs_s = b.operand_slots.get(1).copied().unwrap_or(0);
                    dot2d_defs.insert(
                        b.output_slot,
                        Rank2DotCandidate {
                            lhs_slot: lhs_s,
                            lhs_shape: l_sh.clone(),
                            rhs_slot: rhs_s,
                            rhs_shape: r_sh.clone(),
                            rows_m: m,
                            inner_k: k_l,
                            cols_n: n,
                            fp8_quantize: b.attrs.dot_fp8_quantize,
                            precision_mode: b.attrs.precision_mode,
                        },
                    );
                }
            }
        }

        // Map `diag_slot -> (dot_slot, diag_extent)` for `DiagonalExtract(dot_slot)`.
        let mut diag_from_dot: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for b in bundles.iter() {
            if b.opcode == TpuOpCode::DiagonalExtract
                && let Some(&mat_s) = b.operand_slots.first()
                && let Some(cand) = dot2d_defs.get(&mat_s)
            {
                let max_d = cand.rows_m.min(cand.cols_n);
                let diag_ext = b
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(max_d, |s| s.element_count().min(max_d));
                diag_from_dot.insert(b.output_slot, (mat_s, diag_ext));
            }
        }

        // Track which `DiagonalExtract` slots are folded into a downstream `Slice`.
        let mut sliced_diag_slots: BTreeSet<usize> = BTreeSet::new();
        for b in bundles.iter_mut() {
            if b.opcode == TpuOpCode::Slice
                && let [diag_s] = *b.operand_slots.as_slice()
                && b.attrs.slice_starts.len() == 1
                && b.attrs.slice_limits.len() == 1
                && use_counts.get(&diag_s) == Some(&1)
                && let Some((dot_s, diag_ext, cand)) = diag_from_dot
                    .get(&diag_s)
                    .and_then(|&(ds, de)| dot2d_defs.get(&ds).cloned().map(|c| (ds, de, c)))
            {
                let st = b
                    .attrs
                    .slice_starts
                    .first()
                    .copied()
                    .unwrap_or(0)
                    .min(diag_ext);
                let lim = b
                    .attrs
                    .slice_limits
                    .first()
                    .copied()
                    .unwrap_or(diag_ext)
                    .min(diag_ext)
                    .max(st);
                let stride = b.attrs.slice_strides.first().copied().unwrap_or(1).max(1);
                let count = if lim > st {
                    (lim - st).div_ceil(stride)
                } else {
                    0
                };
                b.opcode = TpuOpCode::SlicedDiagonalDot;
                b.operand_slots = vec![cand.lhs_slot, cand.rhs_slot];
                let out_sh = b.attrs.output_shape.clone();
                b.attrs = InstructionAttrs {
                    input_shapes: vec![cand.lhs_shape, cand.rhs_shape],
                    output_shape: out_sh,
                    precision_mode: cand.precision_mode,
                    sliced_diagonal_dot: Some(crate::compiler::opcode::SlicedDiagonalDotAttr {
                        rows_m: cand.rows_m,
                        inner_k: cand.inner_k,
                        cols_n: cand.cols_n,
                        diag_start: st,
                        diag_count: count,
                        diag_stride: stride,
                        lhs_quantize_fp8_e4m3: cand.fp8_quantize.lhs(),
                        rhs_quantize_fp8_e4m3: cand.fp8_quantize.rhs(),
                        tree_order,
                    }),
                    ..InstructionAttrs::default()
                };
                sliced_diag_slots.insert(diag_s);
                bypassed_slots.insert(diag_s);
                bypassed_slots.insert(dot_s);
                rewrites = rewrites.saturating_add(1);
            }
        }

        // Also fold unsliced `DiagonalExtract(dot_s)` whose `dot_s` was not already consumed above.
        for b in bundles.iter_mut() {
            if b.opcode == TpuOpCode::DiagonalExtract
                && !sliced_diag_slots.contains(&b.output_slot)
                && let Some(&dot_s) = b.operand_slots.first()
                && let Some((diag_ext, cand)) = diag_from_dot
                    .get(&b.output_slot)
                    .and_then(|&(_, de)| dot2d_defs.get(&dot_s).cloned().map(|c| (de, c)))
            {
                b.opcode = TpuOpCode::SlicedDiagonalDot;
                b.operand_slots = vec![cand.lhs_slot, cand.rhs_slot];
                let out_sh = b.attrs.output_shape.clone();
                b.attrs = InstructionAttrs {
                    input_shapes: vec![cand.lhs_shape, cand.rhs_shape],
                    output_shape: out_sh,
                    precision_mode: cand.precision_mode,
                    sliced_diagonal_dot: Some(crate::compiler::opcode::SlicedDiagonalDotAttr {
                        rows_m: cand.rows_m,
                        inner_k: cand.inner_k,
                        cols_n: cand.cols_n,
                        diag_start: 0,
                        diag_count: diag_ext,
                        diag_stride: 1,
                        lhs_quantize_fp8_e4m3: cand.fp8_quantize.lhs(),
                        rhs_quantize_fp8_e4m3: cand.fp8_quantize.rhs(),
                        tree_order,
                    }),
                    ..InstructionAttrs::default()
                };
                bypassed_slots.insert(dot_s);
                rewrites = rewrites.saturating_add(1);
            }
        }
    }

    if !bypassed_slots.is_empty() {
        prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_slots);
    }

    if matches!(
        generation,
        crate::types::TpuGeneration::V6e | crate::types::TpuGeneration::V7x
    ) {
        rewrites = rewrites.saturating_add(promote_trillium_bf16_dot_convert_f32_in_bundles(
            bundles,
            output_slots,
        ));
    }

    rewrites = rewrites.saturating_add(promote_bf16_fma_to_f32_in_bundles(bundles, output_slots));

    if allow_sliced_diagonal_elision {
        rewrites = rewrites.saturating_add(push_down_2d_slice_across_allreduce_dot_in_bundles(
            bundles,
            output_slots,
        ));
    }

    rewrites
}

/// Returns `true` when `bundle` is a standard 2D `[M, K] x [K, N] -> [M, N]` contraction
/// (`dot_lhs_contracting_dims == [1]`, `dot_rhs_contracting_dims == [0]`, zero batch dims).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
fn is_standard_2d_row_col_dot(bundle: &TpuInstructionBundle) -> bool {
    bundle.opcode == TpuOpCode::DotGeneralF32
        && bundle.operand_slots.len() == 2
        && bundle.attrs.dot_lhs_batch_dims.is_empty()
        && bundle.attrs.dot_rhs_batch_dims.is_empty()
        && matches!(bundle.attrs.dot_lhs_contracting_dims.as_slice(), [] | [1])
        && matches!(bundle.attrs.dot_rhs_contracting_dims.as_slice(), [] | [0])
        && bundle.attrs.ironwood_mx_dot.is_none()
        && bundle.attrs.dual_gemm_backward.is_none()
        && bundle
            .attrs
            .input_shapes
            .first()
            .zip(bundle.attrs.input_shapes.get(1))
            .zip(bundle.attrs.output_shape.as_ref())
            .is_some_and(|((l, r), o)| l.dims.len() == 2 && r.dims.len() == 2 && o.dims.len() == 2)
}

/// Rewrites `[m_old, cols]` shapes on `bundle` (and any attached `OutputDotEpilogue` /
/// `FusedElementwise` DAG) to `[m_new, cols]`.
///
/// # Arguments
///
/// * `bundle` - Mutable [`TpuInstructionBundle`] whose leading row extent is narrowed.
/// * `m_old` - Original leading row dimension (`> 0`).
/// * `m_new` - Narrowed leading row dimension (`1..=m_old`).
fn rewrite_bundle_leading_rows_2d(bundle: &mut TpuInstructionBundle, m_old: i64, m_new: i64) {
    for sh in &mut bundle.attrs.input_shapes {
        if sh.dims.len() == 2 && sh.dims.first().copied() == Some(m_old) {
            for d0 in sh.dims.iter_mut().take(1) {
                *d0 = m_new;
            }
        }
    }
    let new_out_elems = if let Some(ref mut out_sh) = bundle.attrs.output_shape
        && out_sh.dims.len() == 2
        && out_sh.dims.first().copied() == Some(m_old)
    {
        for d0 in out_sh.dims.iter_mut().take(1) {
            *d0 = m_new;
        }
        Some(out_sh.element_count())
    } else {
        None
    };
    if let (Some(elems), Some(dag)) = (new_out_elems, bundle.attrs.fused_dag.as_mut()) {
        dag.output_elems = elems;
    }
}

/// Returns `true` when `bundle` is a single-input same-shape SPMD sharding or identity pass-through
/// (`Identity`, `Reshape`, or `SPMDShardToFullShape` / `SPMDFullToShardShape` / `Sharding`).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`] between an `AllReduce` or `DotGeneral` and a `Slice`.
/// * `producer_dims` - Known output dimensions of `bundle`'s producer when `bundle.attrs.input_shapes` is empty.
fn is_same_shape_spmd_passthrough(
    bundle: &TpuInstructionBundle,
    producer_dims: Option<&[i64]>,
) -> bool {
    bundle.operand_slots.len() == 1
        && bundle.attrs.extra_output_shapes.is_empty()
        && matches!(
            bundle.opcode,
            TpuOpCode::Identity | TpuOpCode::Reshape | TpuOpCode::CustomCall
        )
        && matches!(
            bundle.attrs.custom_call_target.as_str(),
            "" | "SPMDShardToFullShape"
                | "SPMDFullToShardShape"
                | "Sharding"
                | "xla.sdy.LocalToGlobalShape"
                | "xla.sdy.GlobalToLocalShape"
        )
        && bundle.attrs.output_shape.as_ref().is_some_and(|o_s| {
            bundle
                .attrs
                .input_shapes
                .first()
                .map_or(producer_dims, |i_s| Some(i_s.dims.as_slice()))
                == Some(o_s.dims.as_slice())
        })
}

/// Pushes a live-out unit-stride 2D `Slice([r0..r1, c0..c1])` backward across a single-use
/// `AllReduceSumF32([M, N])` and its producer 2D `DotGeneralF32` (and across a pure `[M, K]`
/// Megatron TP activation chain to an upstream 2D `DotGeneralF32` when present), eliminating
/// dead row/column FLOPs and `AllReduce` payload bytes while preserving exact `0 ULP` outputs.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots.
#[allow(clippy::too_many_lines)]
fn push_down_2d_slice_across_allreduce_dot_in_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    let &[live_out_slot] = output_slots else {
        return 0;
    };
    let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut def_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_slot = live_out_slot;
    for (idx, b) in bundles.iter().enumerate() {
        def_idx.insert(b.output_slot, idx);
        max_slot = max_slot.max(b.output_slot);
        let mut reads = BTreeSet::new();
        collect_all_read_slots(b, &mut reads);
        for s in reads {
            max_slot = max_slot.max(s);
            *use_counts.entry(s).or_insert(0) += 1;
        }
    }
    *use_counts.entry(live_out_slot).or_insert(0) += 1;

    let Some(&slice_idx) = def_idx.get(&live_out_slot) else {
        return 0;
    };
    let Some((ar_slot, r0, r1, c0, c1, slice_out_sh)) = bundles.get(slice_idx).and_then(|sb| {
        if sb.opcode != TpuOpCode::Slice
            || sb.operand_slots.len() != 1
            || sb.attrs.slice_starts.len() != 2
            || sb.attrs.slice_limits.len() != 2
            || sb.attrs.slice_strides.iter().any(|&st| st != 1)
        {
            return None;
        }
        let rs = *sb.attrs.slice_starts.first()?;
        let rl = *sb.attrs.slice_limits.first()?;
        let cs = *sb.attrs.slice_starts.get(1)?;
        let cl = *sb.attrs.slice_limits.get(1)?;
        let out_sh = sb.attrs.output_shape.clone()?;
        (rl > rs && cl > cs && out_sh.dims.len() == 2).then(|| {
            (
                sb.operand_slots.first().copied().unwrap_or(0),
                rs,
                rl,
                cs,
                cl,
                out_sh,
            )
        })
    }) else {
        return 0;
    };
    let mut passthrough_between: smallvec::SmallVec<[usize; 4]> = smallvec::SmallVec::new();
    let mut cur_ar_slot = ar_slot;
    let mut upper_idx = slice_idx;
    while let Some((p_idx, pb)) = def_idx
        .get(&cur_ar_slot)
        .copied()
        .filter(|&i| i < upper_idx && use_counts.get(&cur_ar_slot) == Some(&1))
        .and_then(|i| bundles.get(i).map(|b| (i, b)))
    {
        let prod_dims = pb
            .operand_slots
            .first()
            .and_then(|s| def_idx.get(s))
            .and_then(|&di| bundles.get(di))
            .and_then(|db| db.attrs.output_shape.as_ref())
            .map(|sh| sh.dims.as_slice());
        if !is_same_shape_spmd_passthrough(pb, prod_dims) {
            break;
        }
        passthrough_between.push(p_idx);
        cur_ar_slot = pb.operand_slots.first().copied().unwrap_or(0);
        upper_idx = p_idx;
    }
    let Some(&ar_idx) = def_idx
        .get(&cur_ar_slot)
        .filter(|&&i| i < upper_idx && use_counts.get(&cur_ar_slot) == Some(&1))
    else {
        return 0;
    };
    let Some(dot2_slot) = bundles.get(ar_idx).and_then(|ab| {
        (ab.opcode == TpuOpCode::AllReduceSumF32
            && ab.operand_slots.len() == 1
            && ab.attrs.reduce_op_kind == CollectiveReductionOp::Sum)
            .then(|| ab.operand_slots.first().copied().unwrap_or(0))
    }) else {
        return 0;
    };
    let Some(&dot2_idx) = def_idx
        .get(&dot2_slot)
        .filter(|&&i| i < ar_idx && use_counts.get(&dot2_slot) == Some(&1))
    else {
        return 0;
    };
    let Some((left_slot2, right_slot2, left_shape2, right_shape2, m_full, k2_i64, k2_usz)) =
        bundles.get(dot2_idx).and_then(|db| {
            if !is_standard_2d_row_col_dot(db) || db.attrs.fused_dag.is_some() {
                return None;
            }
            let l_sh = db.attrs.input_shapes.first()?.clone();
            let r_sh = db.attrs.input_shapes.get(1)?.clone();
            let mf_i64 = *l_sh.dims.first()?;
            let k_i64 = *l_sh.dims.get(1)?;
            let nf_i64 = *r_sh.dims.get(1)?;
            let mf = usize::try_from(mf_i64).ok()?;
            let ku = usize::try_from(k_i64).ok()?;
            let nf = usize::try_from(nf_i64).ok()?;
            (r1 <= mf && c1 <= nf && ((r1 - r0) < mf || (c1 - c0) < nf)).then(|| {
                (
                    db.operand_slots.first().copied().unwrap_or(0),
                    db.operand_slots.get(1).copied().unwrap_or(0),
                    l_sh,
                    r_sh,
                    mf_i64,
                    k_i64,
                    ku,
                )
            })
        })
    else {
        return 0;
    };

    // Check whether `[0..dot2_idx)` contains a single-use `[m_full, k2_i64]` elementwise forward
    // cone from an upstream 2D `dot1: [m_full, k1] x [k1, k2] -> [m_full, k2]` to `left_slot2`
    // (allowing disjoint sibling bundles such as `right_slot2`'s `@SPMDFullToShardShape`).
    let upstream_dot1 = def_idx.get(&left_slot2).and_then(|&lhs_def| {
        let mut dot1_found = None;
        for (bi, b) in bundles.iter().enumerate().take(lhs_def + 1) {
            if is_standard_2d_row_col_dot(b)
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.dims.as_slice() == [m_full, k2_i64])
            {
                if dot1_found.is_some() {
                    return None;
                }
                dot1_found = Some(bi);
            }
        }
        let d1_idx = dot1_found?;
        let d1_bundle = bundles.get(d1_idx)?;
        let d1_lhs_sh = d1_bundle.attrs.input_shapes.first()?.clone();
        let k1_i64 = *d1_lhs_sh.dims.get(1)?;
        let k1_usz = usize::try_from(k1_i64).ok()?;
        let mut d1_cone: BTreeSet<usize> = BTreeSet::from([d1_bundle.output_slot]);
        for b in bundles.get(d1_idx + 1..dot2_idx).unwrap_or(&[]) {
            let mut b_reads = BTreeSet::new();
            collect_all_read_slots(b, &mut b_reads);
            if b_reads.is_disjoint(&d1_cone) {
                d1_cone.remove(&b.output_slot);
                continue;
            }
            let prod_dims = b
                .operand_slots
                .first()
                .and_then(|s| def_idx.get(s))
                .and_then(|&di| bundles.get(di))
                .and_then(|db| db.attrs.output_shape.as_ref())
                .map(|sh| sh.dims.as_slice());
            let is_elem = matches!(
                b.opcode,
                TpuOpCode::Convert
                    | TpuOpCode::FusedElementwise
                    | TpuOpCode::BroadcastInDim
                    | TpuOpCode::Constant
                    | TpuOpCode::NegF32
                    | TpuOpCode::ExpF32
                    | TpuOpCode::AddF32
                    | TpuOpCode::DivF32
                    | TpuOpCode::MulF32
                    | TpuOpCode::Logistic
            ) || is_same_shape_spmd_passthrough(b, prod_dims);
            let out_ok = b
                .attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| s.dims.as_slice() == [m_full, k2_i64]);
            if !is_elem || !out_ok || output_slots.contains(&b.output_slot) {
                return None;
            }
            d1_cone.insert(b.output_slot);
        }
        let external_cone_use = bundles
            .get(dot2_idx + 1..)
            .unwrap_or(&[])
            .iter()
            .any(|later| {
                let mut r = BTreeSet::new();
                collect_all_read_slots(later, &mut r);
                !r.is_disjoint(&d1_cone)
            });
        (d1_cone.contains(&left_slot2) && !external_cone_use)
            .then_some((d1_idx, d1_lhs_sh, k1_i64, k1_usz, d1_cone))
    });

    let r_len_i64 = i64::try_from(r1 - r0).unwrap_or(0);
    let c_len_i64 = i64::try_from(c1 - c0).unwrap_or(0);
    let rhs_slice_slot = max_slot + 1;
    let mut new_rhs_sh = right_shape2.clone();
    new_rhs_sh.dims = vec![k2_i64, c_len_i64];
    let rhs_slice_bundle = TpuInstructionBundle {
        pc_offset: 0,
        opcode: TpuOpCode::Slice,
        operand_slots: vec![right_slot2],
        output_slot: rhs_slice_slot,
        sync_flag_id: 0,
        attrs: InstructionAttrs {
            input_shapes: vec![right_shape2],
            output_shape: Some(new_rhs_sh.clone()),
            slice_starts: vec![0, c0],
            slice_limits: vec![k2_usz, c1],
            slice_strides: vec![1, 1],
            ..InstructionAttrs::default()
        },
    };

    let mut new_d2_lhs_sh = left_shape2.clone();
    new_d2_lhs_sh.dims = vec![r_len_i64, k2_i64];
    for ar_b in bundles.iter_mut().skip(ar_idx).take(1) {
        ar_b.output_slot = live_out_slot;
        ar_b.attrs.input_shapes = vec![slice_out_sh.clone()];
        ar_b.attrs.output_shape = Some(slice_out_sh.clone());
    }
    let _ = bundles.remove(slice_idx);
    for &p_idx in &passthrough_between {
        let _ = bundles.remove(p_idx);
    }

    if let Some((d1_idx, d1_lhs_sh, k1_i64, k1_usz, d1_cone)) = upstream_dot1 {
        let d1_slice_slot = max_slot + 2;
        let d1_lhs_orig_slot = bundles
            .get(d1_idx)
            .and_then(|b| b.operand_slots.first().copied())
            .unwrap_or(0);
        let mut new_d1_lhs_sh = d1_lhs_sh.clone();
        new_d1_lhs_sh.dims = vec![r_len_i64, k1_i64];
        for (bi, b) in bundles
            .iter_mut()
            .enumerate()
            .take(dot2_idx + 1)
            .skip(d1_idx)
        {
            if bi == d1_idx || bi == dot2_idx || d1_cone.contains(&b.output_slot) {
                rewrite_bundle_leading_rows_2d(b, m_full, r_len_i64);
            }
        }
        for d1_b in bundles.iter_mut().skip(d1_idx).take(1) {
            for op0 in d1_b.operand_slots.iter_mut().take(1) {
                *op0 = d1_slice_slot;
            }
        }
        for d2_b in bundles.iter_mut().skip(dot2_idx).take(1) {
            for op1 in d2_b.operand_slots.iter_mut().skip(1).take(1) {
                *op1 = rhs_slice_slot;
            }
            d2_b.attrs.input_shapes = vec![new_d2_lhs_sh.clone(), new_rhs_sh.clone()];
            d2_b.attrs.output_shape = Some(slice_out_sh.clone());
        }
        let d1_slice_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![d1_lhs_orig_slot],
            output_slot: d1_slice_slot,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![d1_lhs_sh],
                output_shape: Some(new_d1_lhs_sh),
                slice_starts: vec![r0, 0],
                slice_limits: vec![r1, k1_usz],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        };
        bundles.insert(dot2_idx, rhs_slice_bundle);
        bundles.insert(d1_idx, d1_slice_bundle);
    } else {
        let lhs_slice_slot = max_slot + 2;
        for d2_b in bundles.iter_mut().skip(dot2_idx).take(1) {
            d2_b.operand_slots = vec![lhs_slice_slot, rhs_slice_slot];
            d2_b.attrs.input_shapes = vec![new_d2_lhs_sh.clone(), new_rhs_sh.clone()];
            d2_b.attrs.output_shape = Some(slice_out_sh.clone());
        }
        let lhs_slice_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Slice,
            operand_slots: vec![left_slot2],
            output_slot: lhs_slice_slot,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![left_shape2],
                output_shape: Some(new_d2_lhs_sh),
                slice_starts: vec![r0, 0],
                slice_limits: vec![r1, k2_usz],
                slice_strides: vec![1, 1],
                ..InstructionAttrs::default()
            },
        };
        bundles.insert(dot2_idx, rhs_slice_bundle);
        bundles.insert(dot2_idx, lhs_slice_bundle);
    }
    for (pc_i, b) in bundles.iter_mut().enumerate() {
        b.pc_offset = u32::try_from(pc_i).unwrap_or(0);
    }
    1
}

/// Promotes `DotGeneralF32(Bf16, Bf16) -> Bf16` followed by a single-use `Convert(Bf16 -> F32)`
/// on Trillium (`TpuGeneration::V6e`) and Ironwood (`TpuGeneration::V7x`) directly into an
/// `F32`-output `DotGeneralF32` bundle, matching `Ghostfish`/`Ironwood` `256x256` `MXU` fusion
/// where the native `F32` systolic accumulator feeds downstream `F32` ops without an intermediate
/// `BF16` truncation round-trip (`#49` `matmul_2d_f32_and_bf16`, `Max |Δ| = 0.00e+00` on `v6e-4`).
///
/// # Arguments
///
/// * `bundles` - Mutable instruction bundle sequence.
/// * `output_slots` - Program live-out register slots.
fn promote_trillium_bf16_dot_convert_f32_in_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    if bundles.len() < 2 {
        return 0;
    }
    let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut def_idx: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, b) in bundles.iter().enumerate() {
        def_idx.insert(b.output_slot, idx);
        let mut reads = BTreeSet::new();
        collect_all_read_slots(b, &mut reads);
        for s in reads {
            *use_counts.entry(s).or_insert(0) += 1;
        }
    }
    for &out_s in output_slots {
        *use_counts.entry(out_s).or_insert(0) += 1;
    }

    let mut matches_to_promote: Vec<(usize, usize, Shape)> = Vec::new();
    for (conv_idx, cb) in bundles.iter().enumerate() {
        if cb.opcode != TpuOpCode::Convert || cb.operand_slots.len() != 1 {
            continue;
        }
        let Some(f32_out_sh) = cb
            .attrs
            .output_shape
            .as_ref()
            .filter(|s| s.element_type == ElementType::F32)
        else {
            continue;
        };
        let dot_slot = cb.operand_slots.first().copied().unwrap_or(usize::MAX);
        let Some(&dot_idx) = def_idx
            .get(&dot_slot)
            .filter(|_| use_counts.get(&dot_slot) == Some(&1))
        else {
            continue;
        };
        if dot_idx < conv_idx
            && bundles.get(dot_idx).is_some_and(|db| {
                db.opcode == TpuOpCode::DotGeneralF32
                    && db.attrs.fused_dag.is_none()
                    && db
                        .attrs
                        .output_shape
                        .as_ref()
                        .is_some_and(|s| s.element_type == ElementType::Bf16)
            })
        {
            matches_to_promote.push((conv_idx, dot_idx, f32_out_sh.clone()));
        }
    }
    if matches_to_promote.is_empty() {
        return 0;
    }

    let mut bypassed_dot_slots: BTreeSet<usize> = BTreeSet::new();
    for (conv_idx, dot_idx, f32_out_sh) in matches_to_promote {
        let _ = bundles.get(dot_idx).cloned().map(|dot_clone| {
            bundles.get_mut(conv_idx).map(|cb| {
                bypassed_dot_slots.insert(dot_clone.output_slot);
                cb.opcode = TpuOpCode::DotGeneralF32;
                cb.operand_slots = dot_clone.operand_slots;
                cb.attrs = dot_clone.attrs;
                cb.attrs.output_shape = Some(f32_out_sh);
            })
        });
    }
    let promoted = bypassed_dot_slots.len();
    prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_dot_slots);
    promoted
}

/// Candidate `(conv_idx, add_idx, mul_idx, mul_is_lhs, f32_shape)` tuple for BF16 FMA promotion.
type Bf16FmaCandidate = (usize, usize, usize, bool, Shape);

/// Scans `bundles` for `(conv_idx, add_idx, mul_idx, mul_is_lhs, f32_shape)`
/// `Mul(Bf16) -> Add/Sub(Bf16) -> Convert(F32)` chains together with the maximum register slot
/// index in `bundles`.
///
/// # Arguments
///
/// * `bundles` - Instruction bundle slice.
/// * `output_slots` - Program live-out register slots.
fn collect_bf16_fma_candidates(
    bundles: &[TpuInstructionBundle],
    output_slots: &[usize],
) -> (Vec<Bf16FmaCandidate>, usize) {
    let mut use_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut def_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut max_slot = 0_usize;
    for (idx, b) in bundles.iter().enumerate() {
        max_slot = max_slot.max(b.output_slot);
        def_idx.insert(b.output_slot, idx);
        let mut reads = BTreeSet::new();
        collect_all_read_slots(b, &mut reads);
        for s in reads {
            max_slot = max_slot.max(s);
            *use_counts.entry(s).or_insert(0) += 1;
        }
    }
    for &out_s in output_slots {
        max_slot = max_slot.max(out_s);
        *use_counts.entry(out_s).or_insert(0) += 1;
    }

    let mut candidates: Vec<Bf16FmaCandidate> = Vec::new();
    for (conv_idx, cb) in bundles.iter().enumerate() {
        if cb.opcode != TpuOpCode::Convert || cb.operand_slots.len() != 1 {
            continue;
        }
        let Some(conv_out_sh) = cb
            .attrs
            .output_shape
            .as_ref()
            .filter(|s| s.element_type == ElementType::F32)
        else {
            continue;
        };
        let add_slot = cb.operand_slots.first().copied().unwrap_or(usize::MAX);
        if use_counts.get(&add_slot) != Some(&1) {
            continue;
        }
        let Some(&add_idx) = def_idx.get(&add_slot) else {
            continue;
        };
        if add_idx >= conv_idx {
            continue;
        }
        let ab_valid = bundles.get(add_idx).filter(|ab| {
            matches!(ab.opcode, TpuOpCode::AddF32 | TpuOpCode::SubF32)
                && ab.operand_slots.len() == 2
                && ab
                    .attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_type == ElementType::Bf16)
        });
        let Some(ab) = ab_valid else {
            continue;
        };
        let a0 = ab.operand_slots.first().copied().unwrap_or(usize::MAX);
        let a1 = ab.operand_slots.get(1).copied().unwrap_or(usize::MAX);
        for (is_lhs, cand_s) in [(true, a0), (false, a1)] {
            if use_counts.get(&cand_s) == Some(&1)
                && let Some(&m_idx) = def_idx.get(&cand_s)
                && m_idx < add_idx
                && bundles.get(m_idx).is_some_and(|mb| {
                    mb.opcode == TpuOpCode::MulF32
                        && mb.operand_slots.len() == 2
                        && mb
                            .attrs
                            .output_shape
                            .as_ref()
                            .is_some_and(|s| s.element_type == ElementType::Bf16)
                })
            {
                candidates.push((conv_idx, add_idx, m_idx, is_lhs, conv_out_sh.clone()));
                break;
            }
        }
    }
    (candidates, max_slot)
}

/// Promotes XLA-TPU VPU `Mul(Bf16) -> Add/Sub(Bf16) -> Convert(Bf16 -> F32)` patterns
/// (`(a_bf16 * b_bf16 ± c_bf16).astype(f32)`, as in `#18` `bf16_cast_and_arith`) into single-precision
/// `F32` FMA arithmetic so intermediate `BF16` products/sums are not prematurely RNE-truncated before
/// the `F32` cast.
///
/// # Arguments
///
/// * `bundles` - Mutable instruction bundle sequence.
/// * `output_slots` - Program live-out register slots.
fn promote_bf16_fma_to_f32_in_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    if bundles.len() < 3 {
        return 0;
    }
    let (candidates, max_slot) = collect_bf16_fma_candidates(bundles, output_slots);
    if candidates.is_empty() {
        return 0;
    }

    let mut next_slot = max_slot.saturating_add(1);
    let mut leaf_f32_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut insertions: Vec<(usize, TpuInstructionBundle)> = Vec::new();
    let mut bypassed_add_slots: BTreeSet<usize> = BTreeSet::new();

    for &(conv_idx, add_idx, mul_idx, mul_is_lhs, ref f32_sh) in &candidates {
        let mut bf16_sh = f32_sh.clone();
        bf16_sh.element_type = ElementType::Bf16;

        let (m0, m1) = bundles.get(mul_idx).map_or((0, 0), |mb| {
            (
                mb.operand_slots.first().copied().unwrap_or(0),
                mb.operand_slots.get(1).copied().unwrap_or(0),
            )
        });
        let (add_op, add_slot, other_leaf) =
            bundles
                .get(add_idx)
                .map_or((TpuOpCode::AddF32, 0, 0), |ab| {
                    let other = if mul_is_lhs {
                        ab.operand_slots.get(1).copied().unwrap_or(0)
                    } else {
                        ab.operand_slots.first().copied().unwrap_or(0)
                    };
                    (ab.opcode, ab.output_slot, other)
                });

        let mut map_leaf = |leaf_s: usize| -> usize {
            if let Some(&mapped) = leaf_f32_map.get(&leaf_s) {
                return mapped;
            }
            let fresh = next_slot;
            next_slot = next_slot.saturating_add(1);
            leaf_f32_map.insert(leaf_s, fresh);
            insertions.push((
                mul_idx,
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Convert,
                    operand_slots: vec![leaf_s],
                    output_slot: fresh,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![bf16_sh.clone()],
                        output_shape: Some(f32_sh.clone()),
                        ..InstructionAttrs::default()
                    },
                },
            ));
            fresh
        };
        let f_m0 = map_leaf(m0);
        let f_m1 = map_leaf(m1);
        let f_other = map_leaf(other_leaf);

        let mul_out_slot = bundles.get(mul_idx).map_or(0, |mb| mb.output_slot);
        bundles.get_mut(mul_idx).into_iter().for_each(|mb| {
            mb.operand_slots = vec![f_m0, f_m1];
            mb.attrs.input_shapes = vec![f32_sh.clone(), f32_sh.clone()];
            mb.attrs.output_shape = Some(f32_sh.clone());
        });
        bundles.get_mut(conv_idx).into_iter().for_each(|cb| {
            cb.opcode = add_op;
            cb.operand_slots = if mul_is_lhs {
                vec![mul_out_slot, f_other]
            } else {
                vec![f_other, mul_out_slot]
            };
            cb.attrs.input_shapes = vec![f32_sh.clone(), f32_sh.clone()];
        });
        bypassed_add_slots.insert(add_slot);
    }

    insertions.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (ins_idx, b) in insertions {
        bundles.insert(ins_idx.min(bundles.len()), b);
    }
    prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_add_slots);
    candidates.len()
}

/// Collapses multi-hop chains and diamonds of `F32` elementwise bundles into single
/// [`TpuOpCode::FusedElementwise`] or [`FusionKind::OutputDotEpilogue`] bundles.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots.
#[allow(clippy::too_many_lines)]
pub fn fuse_elementwise_dags_in_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    if bundles.len() < 2 {
        return 0;
    }

    let mut def_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut slot_def_idx: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, b) in bundles.iter().enumerate() {
        let entry = def_counts.entry(b.output_slot).or_insert(0);
        *entry = (*entry).saturating_add(1);
        slot_def_idx.insert(b.output_slot, idx);
    }
    slot_def_idx.retain(|slot, idx| {
        def_counts.get(slot) == Some(&1)
            && bundles.get(*idx).is_some_and(|b| {
                b.attrs.extra_output_shapes.is_empty() && !b.opcode.has_side_effects()
            })
    });

    // Pre-extract scalar/uniform F32 constants and scalar broadcasts for inline immediate folding.
    let mut const_f32_bits: BTreeMap<usize, u32> = BTreeMap::new();
    for b in bundles.iter() {
        if let Some(bits) = extract_uniform_f32_const_bits(b, &const_f32_bits) {
            const_f32_bits.insert(b.output_slot, bits);
        }
    }

    let mut users_by_slot: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (idx, b) in bundles.iter().enumerate() {
        let mut read_slots = BTreeSet::new();
        collect_all_read_slots(b, &mut read_slots);
        for s in read_slots {
            users_by_slot.entry(s).or_default().insert(idx);
        }
    }
    for &out_s in output_slots {
        users_by_slot.entry(out_s).or_default().insert(usize::MAX);
    }

    let mut absorbed_indices: BTreeSet<usize> = BTreeSet::new();
    let mut inlined_const_slots: BTreeSet<usize> = BTreeSet::new();
    let mut region_counter: u32 = 0;
    let mut fused_regions = 0_usize;

    for root_idx in (0..bundles.len()).rev() {
        let Some(root_b) = (!absorbed_indices.contains(&root_idx))
            .then(|| bundles.get(root_idx))
            .flatten()
        else {
            continue;
        };
        if const_f32_bits.contains_key(&root_b.output_slot)
            || !is_fusable_f32_compute_op(root_b.opcode)
            || !root_b.attrs.reduce_dims.is_empty()
            || !root_b.attrs.sub_computations.is_empty()
            || !root_b.attrs.extra_output_shapes.is_empty()
        {
            continue;
        }
        let Some(root_sh) = root_b.attrs.output_shape.clone() else {
            continue;
        };
        if root_sh.element_type != ElementType::F32 {
            continue;
        }
        let root_elems = root_sh.element_count();
        if root_elems == 0 || !operands_shapes_known_and_compatible(root_b, root_elems) {
            continue;
        }

        let mut region_indices: BTreeSet<usize> = BTreeSet::new();
        region_indices.insert(root_idx);

        loop {
            let mut added = false;
            let members: Vec<usize> = region_indices.iter().copied().collect();
            for (m_idx, m_b) in members
                .iter()
                .filter_map(|&idx| bundles.get(idx).map(|b| (idx, b)))
            {
                for &op_slot in &m_b.operand_slots {
                    if const_f32_bits.contains_key(&op_slot) {
                        continue;
                    }
                    let Some((prod_idx, prod_b)) = slot_def_idx
                        .get(&op_slot)
                        .copied()
                        .and_then(|idx| bundles.get(idx).map(|b| (idx, b)))
                    else {
                        continue;
                    };
                    if prod_idx >= m_idx
                        || region_indices.contains(&prod_idx)
                        || region_indices.len() >= MAX_DAG_MICRO_OPS
                    {
                        continue;
                    }
                    let all_users_internal = users_by_slot
                        .get(&prod_b.output_slot)
                        .is_some_and(|u| u.iter().all(|uid| region_indices.contains(uid)));
                    if !all_users_internal {
                        continue;
                    }
                    if can_absorb_producer_bundle(prod_b, &root_sh, root_elems) {
                        region_indices.insert(prod_idx);
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Map pure BroadcastInDim / Reshape / Identity wrappers inside `region_indices` directly to
        // their upstream slot + broadcast stride relative to `root_sh`.
        let ordered_indices: Vec<usize> = region_indices.iter().copied().collect();
        let mut wrapper_forwarding: BTreeMap<usize, (usize, Shape, FusedExternalInputStride)> =
            BTreeMap::new();
        let mut compute_indices: Vec<usize> = Vec::new();

        for (b_idx, b) in ordered_indices
            .iter()
            .filter_map(|&idx| bundles.get(idx).map(|b| (idx, b)))
        {
            if b_idx != root_idx
                && matches!(
                    b.opcode,
                    TpuOpCode::BroadcastInDim | TpuOpCode::Reshape | TpuOpCode::Identity
                )
            {
                let src_s = b.operand_slots.first().copied().unwrap_or(0);
                if let Some(forwarded) = wrapper_forwarding.get(&src_s).cloned() {
                    wrapper_forwarding.insert(b.output_slot, forwarded);
                    continue;
                }
                let src_is_internal = region_indices
                    .iter()
                    .any(|&ri| bundles.get(ri).is_some_and(|rb| rb.output_slot == src_s));
                if !src_is_internal {
                    wrapper_forwarding.extend(
                        resolve_wrapper_stride(b, &root_sh, root_elems)
                            .map(|(src_sh, stride)| (b.output_slot, (src_s, src_sh, stride))),
                    );
                    continue;
                }
            }
            compute_indices.push(b_idx);
        }

        // Check whether a single-op DAG (e.g. `ReLU` = `MaxF32(dot, 0.0)`) or multi-op DAG can attach
        // as an `OutputDotEpilogue` onto an upstream single-use `DotGeneralF32`.
        let mut ext_slots: Vec<usize> = Vec::new();
        let mut ext_shapes: Vec<Shape> = Vec::new();
        let mut ext_strides: Vec<FusedExternalInputStride> = Vec::new();
        let mut slot_to_local_reg: BTreeMap<usize, u16> = BTreeMap::new();
        let mut micro_ops: Vec<FusedMicroInstruction> = Vec::with_capacity(compute_indices.len());

        for cb in compute_indices.iter().filter_map(|&idx| bundles.get(idx)) {
            let mut operand_sources = [FusedOperandSource::from_const_f32(0.0); 3];
            for (pos, (target, &raw_slot)) in operand_sources
                .iter_mut()
                .zip(cb.operand_slots.iter())
                .enumerate()
            {
                if let Some(&bits) = const_f32_bits.get(&raw_slot) {
                    inlined_const_slots.insert(raw_slot);
                    *target = FusedOperandSource::InlineConstF32(bits);
                } else if let Some(&lreg) = slot_to_local_reg.get(&raw_slot) {
                    *target = FusedOperandSource::LocalReg(lreg);
                } else if let Some((orig_s, orig_sh, stride)) =
                    wrapper_forwarding.get(&raw_slot).cloned()
                {
                    let ext_idx = register_external_input(
                        orig_s,
                        orig_sh,
                        stride,
                        &mut ext_slots,
                        &mut ext_shapes,
                        &mut ext_strides,
                    );
                    *target = FusedOperandSource::ExternalInput(ext_idx);
                } else {
                    let op_sh = cb.attrs.input_shapes.get(pos).unwrap_or(&root_sh);
                    let stride = if op_sh.element_count() == 1 {
                        FusedExternalInputStride::scalar(root_elems)
                    } else {
                        FusedExternalInputStride::contiguous(root_elems)
                    };
                    let ext_idx = register_external_input(
                        raw_slot,
                        op_sh.clone(),
                        stride,
                        &mut ext_slots,
                        &mut ext_shapes,
                        &mut ext_strides,
                    );
                    *target = FusedOperandSource::ExternalInput(ext_idx);
                }
            }
            let dst_reg = u16::try_from(micro_ops.len()).unwrap_or(0);
            let [src0, src1, src2] = operand_sources;
            micro_ops.push(FusedMicroInstruction {
                opcode: cb.opcode,
                dst_reg,
                src0,
                src1,
                src2,
                cmp_dir: encode_fused_cmp_dir(cb.opcode, &cb.attrs.comparison_direction),
            });
            slot_to_local_reg.insert(cb.output_slot, dst_reg);
        }

        let dot_epilogue_target = find_fusable_dot_epilogue_producer(
            bundles,
            root_idx,
            &region_indices,
            &ext_slots,
            &ext_strides,
            root_elems,
            &slot_def_idx,
            &users_by_slot,
            output_slots,
        );

        if micro_ops.len() < 2 && dot_epilogue_target.is_none() {
            continue;
        }

        let num_local_regs = u16::try_from(micro_ops.len()).unwrap_or(1);
        let output_reg = num_local_regs.saturating_sub(1);
        let has_reduce_input = ext_slots.iter().any(|s| {
            slot_def_idx
                .get(s)
                .and_then(|&i| bundles.get(i))
                .is_some_and(|b| {
                    matches!(
                        b.opcode,
                        TpuOpCode::ReduceSumF32 | TpuOpCode::ReduceMax | TpuOpCode::ReduceMin
                    )
                })
        });
        let kind = if dot_epilogue_target.is_some() {
            FusionKind::OutputDotEpilogue
        } else if has_reduce_input {
            FusionKind::InputReduction
        } else {
            FusionKind::LoopElementwise
        };
        let region_id = FusionRegionId(region_counter);
        region_counter = region_counter.saturating_add(1);

        if let Some((dot_idx, dot_ext_pos)) = dot_epilogue_target {
            // Remap `ExternalInput` so `0` is the GEMM result and `1..` are extra operands on `dot_bundle`.
            let mut remap_ext: Vec<u16> = vec![0; ext_slots.len()];
            let mut reordered_strides = Vec::with_capacity(ext_strides.len());
            reordered_strides.push(FusedExternalInputStride::contiguous(root_elems));
            let mut extra_slots = Vec::new();
            let mut extra_shapes = Vec::new();
            let mut next_ext: u16 = 1;
            for (i, (r, (&s, (sh, &st)))) in remap_ext
                .iter_mut()
                .zip(
                    ext_slots
                        .iter()
                        .zip(ext_shapes.iter().zip(ext_strides.iter())),
                )
                .enumerate()
            {
                if i == dot_ext_pos {
                    *r = 0;
                } else {
                    *r = next_ext;
                    next_ext = next_ext.saturating_add(1);
                    extra_slots.push(s);
                    extra_shapes.push(sh.clone());
                    reordered_strides.push(st);
                }
            }
            for op in &mut micro_ops {
                op.src0 = remap_operand_ext(op.src0, &remap_ext);
                op.src1 = remap_operand_ext(op.src1, &remap_ext);
                op.src2 = remap_operand_ext(op.src2, &remap_ext);
            }
            let root_out_slot = bundles.get(root_idx).map_or(0, |rb| rb.output_slot);
            let root_opcode = bundles
                .get(root_idx)
                .map_or(TpuOpCode::AddF32, |rb| rb.opcode);
            bundles.get_mut(dot_idx).into_iter().for_each(|dot_b| {
                dot_b.output_slot = root_out_slot;
                dot_b.operand_slots.extend(extra_slots.clone());
                dot_b.attrs.input_shapes.extend(extra_shapes.clone());
                dot_b.attrs.output_shape = Some(root_sh.clone());
                dot_b.attrs.fused_epilogue_op = Some(root_opcode);
                dot_b.attrs.fused_dag = Some(FusedElementwiseDag {
                    kind: FusionKind::OutputDotEpilogue,
                    region_id,
                    output_elems: root_elems,
                    num_local_regs,
                    output_reg,
                    external_strides: reordered_strides.clone(),
                    ops: micro_ops.clone(),
                });
            });
            absorbed_indices.extend(region_indices.iter().copied());
        } else {
            let dag = FusedElementwiseDag {
                kind,
                region_id,
                output_elems: root_elems,
                num_local_regs,
                output_reg,
                external_strides: ext_strides,
                ops: micro_ops,
            };
            bundles.get_mut(root_idx).into_iter().for_each(|root_mut| {
                let prev_sharding = root_mut.attrs.sharding_spec.clone();
                root_mut.opcode = TpuOpCode::FusedElementwise;
                root_mut.operand_slots.clone_from(&ext_slots);
                root_mut.attrs = InstructionAttrs {
                    input_shapes: ext_shapes.clone(),
                    output_shape: Some(root_sh.clone()),
                    sharding_spec: prev_sharding,
                    fused_dag: Some(dag.clone()),
                    ..InstructionAttrs::default()
                };
            });
            for &idx in &region_indices {
                if idx != root_idx {
                    absorbed_indices.insert(idx);
                }
            }
        }
        fused_regions = fused_regions.saturating_add(1);
    }

    if !absorbed_indices.is_empty() {
        let mut retained = Vec::with_capacity(bundles.len().saturating_sub(absorbed_indices.len()));
        for (idx, b) in bundles.drain(..).enumerate() {
            if !absorbed_indices.contains(&idx) {
                retained.push(b);
            }
        }
        *bundles = retained;
    }

    if !inlined_const_slots.is_empty() {
        prune_transitive_bypassed_bundles(bundles, output_slots, &inlined_const_slots);
    }

    for (idx, b) in bundles.iter_mut().enumerate() {
        b.pc_offset = u32::try_from(idx).unwrap_or(0);
    }

    fused_regions
}

/// Checks whether `raw` contains an `[n, n]` IEEE-754 `f32` identity matrix (`1.0` on diagonal, `0.0` elsewhere).
///
/// # Arguments
///
/// * `raw` - Raw little-endian byte slice.
/// * `n` - Matrix dimension (`n x n`).
fn is_f32_identity_bytes(raw: &[u8], n: usize) -> bool {
    if raw.len() != n.saturating_mul(n).saturating_mul(4) {
        return false;
    }
    raw.chunks_exact(4).enumerate().all(|(idx, chunk)| {
        let mut b4 = [0_u8; 4];
        b4.copy_from_slice(chunk);
        let val = f32::from_le_bytes(b4);
        let expected = if idx / n == idx % n { 1.0_f32 } else { 0.0_f32 };
        (val - expected).abs() <= 1e-6
    })
}

/// Builds raw little-endian bytes for an `[n, n]` `f32` identity matrix.
///
/// # Arguments
///
/// * `n` - Square matrix dimension.
fn build_f32_identity_bytes(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * n * 4);
    for r in 0..n {
        for c in 0..n {
            let v: f32 = if r == c { 1.0 } else { 0.0 };
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Extracts uniform IEEE-754 `f32` bits if `bundle` is a scalar or uniform-splat `F32` constant
/// or a pure broadcast/reshape/identity of one.
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
/// * `known_consts` - Already-discovered `slot -> f32_bits` table.
fn extract_uniform_f32_const_bits(
    bundle: &TpuInstructionBundle,
    known_consts: &BTreeMap<usize, u32>,
) -> Option<u32> {
    let out_sh = bundle.attrs.output_shape.as_ref()?;
    if out_sh.element_type == ElementType::Pred {
        return match bundle.opcode {
            TpuOpCode::Constant => {
                let first = bundle.attrs.constant_bytes.first().copied()?;
                let first_flag = first != 0;
                let all_same = bundle
                    .attrs
                    .constant_bytes
                    .iter()
                    .all(|&b| (b != 0) == first_flag);
                all_same.then_some(if first_flag {
                    1.0_f32.to_bits()
                } else {
                    0.0_f32.to_bits()
                })
            }
            TpuOpCode::BroadcastInDim | TpuOpCode::Identity | TpuOpCode::Reshape => bundle
                .operand_slots
                .first()
                .and_then(|src| known_consts.get(src).copied()),
            _ => None,
        };
    }
    if out_sh.element_type != ElementType::F32 {
        return None;
    }
    match bundle.opcode {
        TpuOpCode::Constant => {
            let [b0, b1, b2, b3, ..] = *bundle.attrs.constant_bytes.as_slice() else {
                return None;
            };
            if (bundle.attrs.constant_bytes.len() % 4) != 0 {
                return None;
            }
            let first_bits = u32::from_le_bytes([b0, b1, b2, b3]);
            let all_same = bundle.attrs.constant_bytes.chunks_exact(4).all(|ch| {
                let mut arr = [0_u8; 4];
                arr.copy_from_slice(ch);
                u32::from_le_bytes(arr) == first_bits
            });
            all_same.then_some(first_bits)
        }
        TpuOpCode::BroadcastInDim | TpuOpCode::Identity | TpuOpCode::Reshape => bundle
            .operand_slots
            .first()
            .and_then(|src| known_consts.get(src).copied()),
        _ => None,
    }
}

/// Returns `true` if `opcode` is a supported `F32`-producing micro-instruction inside [`FusedElementwiseDag`].
///
/// # Arguments
///
/// * `opcode` - Candidate [`TpuOpCode`].
const fn is_fusable_f32_compute_op(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::AddF32
            | TpuOpCode::SubF32
            | TpuOpCode::MulF32
            | TpuOpCode::DivF32
            | TpuOpCode::Rem
            | TpuOpCode::MaxF32
            | TpuOpCode::MinF32
            | TpuOpCode::Pow
            | TpuOpCode::Atan2
            | TpuOpCode::NegF32
            | TpuOpCode::Abs
            | TpuOpCode::Floor
            | TpuOpCode::Ceil
            | TpuOpCode::RoundNearestEven
            | TpuOpCode::RoundNearestAfz
            | TpuOpCode::Sign
            | TpuOpCode::Sqrt
            | TpuOpCode::Rsqrt
            | TpuOpCode::Cbrt
            | TpuOpCode::ExpF32
            | TpuOpCode::Expm1
            | TpuOpCode::Log
            | TpuOpCode::Log1p
            | TpuOpCode::TanhF32
            | TpuOpCode::Logistic
            | TpuOpCode::Sine
            | TpuOpCode::Cosine
            | TpuOpCode::Tan
            | TpuOpCode::Erf
            | TpuOpCode::Erfc
            | TpuOpCode::ErfInv
            | TpuOpCode::Sinh
            | TpuOpCode::Cosh
            | TpuOpCode::Asinh
            | TpuOpCode::Acosh
            | TpuOpCode::Atanh
            | TpuOpCode::Asin
            | TpuOpCode::Acos
            | TpuOpCode::Atan
            | TpuOpCode::Select
            | TpuOpCode::Clamp
    )
}

/// Returns `true` if `opcode` is a `F32 -> Pred` comparison absorbable as an internal node of [`FusedElementwiseDag`].
///
/// # Arguments
///
/// * `opcode` - Candidate [`TpuOpCode`].
const fn is_fusable_f32_cmp_op(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::CompareEq | TpuOpCode::CompareLt | TpuOpCode::CompareGt
    )
}

/// Returns `true` if `opcode` is a `Pred -> Pred` boolean logic or equality op absorbable inside [`FusedElementwiseDag`].
///
/// # Arguments
///
/// * `opcode` - Candidate [`TpuOpCode`].
const fn is_fusable_pred_logic_op(opcode: TpuOpCode) -> bool {
    matches!(
        opcode,
        TpuOpCode::And
            | TpuOpCode::Or
            | TpuOpCode::XorBytes
            | TpuOpCode::Not
            | TpuOpCode::CompareEq
            | TpuOpCode::CompareLt
            | TpuOpCode::CompareGt
    )
}

/// Checks that `bundle`'s operand count and known `input_shapes` match elementwise/scalar `expected_et` (or `Pred` for `Select` cond).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
/// * `target_elems` - Expected element count of the enclosing fused region.
/// * `expected_et` - Expected operand [`ElementType`] (`F32` or `Pred`).
fn operands_shapes_known_and_compatible_for_type(
    bundle: &TpuInstructionBundle,
    target_elems: usize,
    expected_et: ElementType,
) -> bool {
    let arity = bundle.opcode.arity();
    if bundle.operand_slots.len() != arity || bundle.attrs.input_shapes.len() < arity {
        return false;
    }
    for (idx, sh) in bundle.attrs.input_shapes.iter().take(arity).enumerate() {
        let count = sh.element_count();
        if count != target_elems && count != 1 {
            return false;
        }
        let type_ok = if bundle.opcode == TpuOpCode::Select && idx == 0 {
            sh.element_type == ElementType::Pred
        } else {
            sh.element_type == expected_et
        };
        if !type_ok {
            return false;
        }
    }
    true
}

/// Checks that `bundle`'s operand count and known `input_shapes` match elementwise/scalar `F32` (or `Pred` for `Select` cond).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
/// * `target_elems` - Expected element count of the enclosing fused region.
fn operands_shapes_known_and_compatible(
    bundle: &TpuInstructionBundle,
    target_elems: usize,
) -> bool {
    operands_shapes_known_and_compatible_for_type(bundle, target_elems, ElementType::F32)
}

/// Checks whether `prod` can be absorbed into a [`FusedElementwiseDag`] whose root produces `root_sh`.
///
/// # Arguments
///
/// * `prod` - Candidate producer [`TpuInstructionBundle`].
/// * `root_sh` - Output [`Shape`] of the DAG root.
/// * `root_elems` - Element count of `root_sh`.
fn can_absorb_producer_bundle(
    prod: &TpuInstructionBundle,
    root_sh: &Shape,
    root_elems: usize,
) -> bool {
    if !prod.attrs.reduce_dims.is_empty()
        || !prod.attrs.sub_computations.is_empty()
        || !prod.attrs.extra_output_shapes.is_empty()
    {
        return false;
    }
    let Some(p_out) = prod.attrs.output_shape.as_ref() else {
        return false;
    };
    if p_out.element_count() != root_elems {
        return false;
    }
    if matches!(
        prod.opcode,
        TpuOpCode::BroadcastInDim | TpuOpCode::Reshape | TpuOpCode::Identity
    ) {
        return prod.operand_slots.len() == 1
            && resolve_wrapper_stride(prod, root_sh, root_elems).is_some();
    }
    if is_fusable_f32_compute_op(prod.opcode) && p_out.element_type == ElementType::F32 {
        return operands_shapes_known_and_compatible(prod, root_elems);
    }
    if p_out.element_type == ElementType::Pred {
        if is_fusable_f32_cmp_op(prod.opcode)
            && operands_shapes_known_and_compatible(prod, root_elems)
        {
            return true;
        }
        if is_fusable_pred_logic_op(prod.opcode) {
            return operands_shapes_known_and_compatible_for_type(
                prod,
                root_elems,
                ElementType::Pred,
            );
        }
    }
    false
}

/// Resolves a `BroadcastInDim` / `Reshape` / `Identity` wrapper bundle producing `root_elems`
/// elements into `(source_shape, FusedExternalInputStride)` if expressible as `(idx / repeat_inner) % mod_len`.
///
/// # Arguments
///
/// * `bundle` - Wrapper [`TpuInstructionBundle`].
/// * `root_sh` - Root output [`Shape`] of the DAG.
/// * `root_elems` - Element count of `root_sh`.
fn resolve_wrapper_stride(
    bundle: &TpuInstructionBundle,
    root_sh: &Shape,
    root_elems: usize,
) -> Option<(Shape, FusedExternalInputStride)> {
    let in_sh = bundle.attrs.input_shapes.first()?.clone();
    if !matches!(in_sh.element_type, ElementType::F32 | ElementType::Pred) {
        return None;
    }
    let in_elems = in_sh.element_count();
    if in_elems == 0 {
        return None;
    }
    if matches!(bundle.opcode, TpuOpCode::Identity | TpuOpCode::Reshape) {
        return (in_elems == root_elems)
            .then_some((in_sh, FusedExternalInputStride::contiguous(root_elems)));
    }
    if in_elems == 1 {
        return Some((in_sh, FusedExternalInputStride::scalar(root_elems)));
    }
    if in_elems == root_elems
        && bundle.attrs.broadcast_dims == (0..root_sh.dims.len()).collect::<Vec<_>>()
    {
        return Some((in_sh, FusedExternalInputStride::contiguous(root_elems)));
    }
    // Rank-2 row/column broadcast patterns (`[R] -> [R, C]`, `[R, 1] -> [R, C]`, `[C] -> [R, C]`, `[1, C] -> [R, C]`).
    if let [d0, d1] = *root_sh.dims.as_slice() {
        let rows = usize::try_from(d0).unwrap_or(0);
        let cols = usize::try_from(d1).unwrap_or(0);
        if root_elems == 0 || rows.saturating_mul(cols) != root_elems {
            return None;
        }
        let is_row_bcast =
            (in_sh.dims.len() == 1 && bundle.attrs.broadcast_dims == [0] && in_elems == rows)
                || (in_sh.dims.len() == 2
                    && bundle.attrs.broadcast_dims == [0, 1]
                    && in_sh.dims.first().copied() == root_sh.dims.first().copied()
                    && in_sh.dims.get(1) == Some(&1));
        if is_row_bcast {
            return Some((
                in_sh,
                FusedExternalInputStride {
                    repeat_inner: cols,
                    mod_len: rows,
                },
            ));
        }
        let is_col_bcast =
            (in_sh.dims.len() == 1 && bundle.attrs.broadcast_dims == [1] && in_elems == cols)
                || (in_sh.dims.len() == 2
                    && bundle.attrs.broadcast_dims == [0, 1]
                    && in_sh.dims.first() == Some(&1)
                    && in_sh.dims.get(1).copied() == root_sh.dims.get(1).copied());
        if is_col_bcast {
            return Some((
                in_sh,
                FusedExternalInputStride {
                    repeat_inner: 1,
                    mod_len: cols,
                },
            ));
        }
    }
    None
}

/// Deduplicates or appends `(slot, stride)` into `(ext_slots, ext_shapes, ext_strides)` and returns its `u16` index.
///
/// # Arguments
///
/// * `slot` - External VM register slot index.
/// * `shape` - External operand [`Shape`].
/// * `stride` - Broadcast stride descriptor.
/// * `ext_slots` - Accumulator of external operand slots.
/// * `ext_shapes` - Accumulator of external operand shapes.
/// * `ext_strides` - Accumulator of external operand broadcast strides.
fn register_external_input(
    slot: usize,
    shape: Shape,
    stride: FusedExternalInputStride,
    ext_slots: &mut Vec<usize>,
    ext_shapes: &mut Vec<Shape>,
    ext_strides: &mut Vec<FusedExternalInputStride>,
) -> u16 {
    if let Some(pos) = ext_slots
        .iter()
        .zip(ext_strides.iter())
        .position(|(&s, &st)| s == slot && st == stride)
    {
        return u16::try_from(pos).unwrap_or(0);
    }
    let idx = u16::try_from(ext_slots.len()).unwrap_or(0);
    ext_slots.push(slot);
    ext_shapes.push(shape);
    ext_strides.push(stride);
    idx
}

/// Checks whether one of `ext_slots` is a single-use [`TpuOpCode::DotGeneralF32`] bundle onto which
/// the current DAG can be fused at `dot_idx` without violating topological order.
///
/// # Arguments
///
/// * `bundles` - Current bundle slice.
/// * `root_idx` - Index of the DAG root bundle.
/// * `region_indices` - Indices absorbed into the current DAG.
/// * `ext_slots` - External operand slots of the DAG.
/// * `ext_strides` - External broadcast strides of the DAG.
/// * `root_elems` - Output element count of the DAG.
/// * `slot_def_idx` - Map from SSA slot to defining bundle index.
/// * `users_by_slot` - Map from SSA slot to consumer bundle indices.
/// * `output_slots` - Live-out program result slots.
#[allow(clippy::too_many_arguments)]
fn find_fusable_dot_epilogue_producer(
    bundles: &[TpuInstructionBundle],
    root_idx: usize,
    region_indices: &BTreeSet<usize>,
    ext_slots: &[usize],
    ext_strides: &[FusedExternalInputStride],
    root_elems: usize,
    slot_def_idx: &BTreeMap<usize, usize>,
    users_by_slot: &BTreeMap<usize, BTreeSet<usize>>,
    output_slots: &[usize],
) -> Option<(usize, usize)> {
    for (ext_pos, (&slot, &stride)) in ext_slots.iter().zip(ext_strides.iter()).enumerate() {
        if stride != FusedExternalInputStride::contiguous(root_elems)
            || output_slots.contains(&slot)
        {
            continue;
        }
        let Some((dot_idx, dot_b)) = slot_def_idx
            .get(&slot)
            .copied()
            .and_then(|idx| bundles.get(idx).map(|b| (idx, b)))
        else {
            continue;
        };
        if dot_idx >= root_idx {
            continue;
        }
        if dot_b.opcode != TpuOpCode::DotGeneralF32
            || dot_b.attrs.fused_dag.is_some()
            || dot_b.operand_slots.len() != 2
            || dot_b.attrs.output_shape.as_ref().is_none_or(|s| {
                s.element_type != ElementType::F32 || s.element_count() != root_elems
            })
        {
            continue;
        }
        let sole_consumer = users_by_slot
            .get(&slot)
            .is_some_and(|u| u.iter().all(|uid| region_indices.contains(uid)));
        if !sole_consumer {
            continue;
        }
        // Every other external input of the epilogue must be available before `dot_idx`.
        let others_ready = ext_slots.iter().enumerate().all(|(i, &other_s)| {
            i == ext_pos
                || slot_def_idx
                    .get(&other_s)
                    .is_none_or(|&def_i| def_i < dot_idx)
        });
        if others_ready {
            return Some((dot_idx, ext_pos));
        }
    }
    None
}

/// Remaps `FusedOperandSource::ExternalInput(idx)` through `remap_ext`.
///
/// # Arguments
///
/// * `src` - Original [`FusedOperandSource`].
/// * `remap_ext` - Old-to-new external input index table.
fn remap_operand_ext(src: FusedOperandSource, remap_ext: &[u16]) -> FusedOperandSource {
    match src {
        FusedOperandSource::ExternalInput(old) => FusedOperandSource::ExternalInput(
            remap_ext.get(usize::from(old)).copied().unwrap_or(old),
        ),
        other => other,
    }
}

/// Collects every register slot read by `bundle` and any nested `sub_computations`.
///
/// # Arguments
///
/// * `bundle` - [`TpuInstructionBundle`] to inspect.
/// * `out` - Destination set of read slot indices.
fn collect_all_read_slots(bundle: &TpuInstructionBundle, out: &mut BTreeSet<usize>) {
    out.extend(bundle.operand_slots.iter().copied());
    if let Some(cs) = bundle.attrs.while_cond_slot {
        out.insert(cs);
    }
    out.extend(bundle.attrs.while_body_slots.iter().copied());
    for br in &bundle.attrs.branch_output_slots {
        out.extend(br.iter().copied());
    }
    for sub in &bundle.attrs.sub_computations {
        for sb in sub {
            collect_all_read_slots(sb, out);
        }
    }
}

/// Transitively removes side-effect-free bundles whose `output_slot` became dead strictly as a
/// result of bypassing `seed_dead_slots` (leaving unrelated standalone unreferenced bundles intact).
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] vector to prune.
/// * `output_slots` - Live-out program result slots that must never be pruned.
/// * `seed_dead_slots` - Slots directly bypassed or inlined during simplification/fusion.
fn prune_transitive_bypassed_bundles(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
    seed_dead_slots: &BTreeSet<usize>,
) {
    if output_slots.is_empty() || bundles.len() <= 1 {
        return;
    }
    let live_out: BTreeSet<usize> = output_slots.iter().copied().collect();
    let mut candidates = seed_dead_slots.clone();
    loop {
        if bundles.len() <= 1 {
            break;
        }
        let mut active_reads = live_out.clone();
        for b in bundles.iter() {
            collect_all_read_slots(b, &mut active_reads);
        }
        let mut newly_dropped_operands = Vec::new();
        let before = bundles.len();
        let mut remaining = before;
        bundles.retain(|b| {
            let can_drop = remaining > 1
                && !b.opcode.has_side_effects()
                && b.attrs.extra_output_shapes.is_empty()
                && candidates.contains(&b.output_slot)
                && !active_reads.contains(&b.output_slot);
            if can_drop {
                remaining = remaining.saturating_sub(1);
                newly_dropped_operands.extend(b.operand_slots.iter().copied());
                false
            } else {
                true
            }
        });
        if bundles.len() == before {
            break;
        }
        candidates.extend(newly_dropped_operands);
    }
}

/// Returns the canonical lowercase HLO dtype label for [`crate::error::IronwoodMxBlockScaleDetail`] diagnostics.
///
/// # Arguments
///
/// * `et` - [`ElementType`] to label.
const fn mx_dtype_label(et: ElementType) -> &'static str {
    match et {
        ElementType::F4E2M1Fn => "f4e2m1fn",
        ElementType::F8E4M3Fn => "f8e4m3fn",
        ElementType::F8E5M2 => "f8e5m2",
        ElementType::F8E8M0Fnu => "f8e8m0fnu",
        _ => "unsupported",
    }
}

/// Validates that `scale_sh` has [`ElementType::F8E8M0Fnu`] and `outer_dim * (inner_k / block_size)`
/// elements for either `32`-element (`Block32OcpMxV1`) or `64`-element (`Block64IronwoodWide`)
/// `TPU7x` (`Ironwood`) microscaling.
///
/// # Arguments
///
/// * `outer_dim` - Non-contracting matrix extent (`M` for LHS, `N` for RHS).
/// * `inner_k` - Shared contraction extent `K`.
/// * `payload_et` - Low-precision payload [`ElementType`].
/// * `scale_sh` - Shared block-exponent [`Shape`].
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::IronwoodMxBlockScaleError`] if `scale_sh` is not
/// `F8E8M0Fnu` or its element count does not match `outer_dim * (inner_k / 32)` or `(inner_k / 64)`.
fn resolve_ironwood_mx_scale_block_size(
    outer_dim: usize,
    inner_k: usize,
    payload_et: ElementType,
    scale_sh: &Shape,
) -> crate::error::LibTpuResult<crate::types::MxScalingBlockSize> {
    let scale_elems = scale_sh.element_count();
    if scale_sh.element_type == ElementType::F8E8M0Fnu && outer_dim > 0 && inner_k >= 32 {
        if inner_k % 32 == 0 && scale_elems == outer_dim * (inner_k / 32) {
            return Ok(crate::types::MxScalingBlockSize::Block32OcpMxV1);
        }
        if inner_k >= 64 && inner_k % 64 == 0 && scale_elems == outer_dim * (inner_k / 64) {
            return Ok(crate::types::MxScalingBlockSize::Block64IronwoodWide);
        }
    }
    Err(crate::error::LibTpuError::IronwoodMxBlockScaleError(
        Box::new(crate::error::IronwoodMxBlockScaleDetail {
            element_dtype: mx_dtype_label(payload_et),
            scale_dtype: mx_dtype_label(scale_sh.element_type),
            block_size: 32,
            contraction_k: inner_k,
            scale_shape: scale_sh
                .dims
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(0))
                .collect(),
            reason: format!(
                "scale count {scale_elems} does not match {outer_dim} * ({inner_k} / 32 or 64) with f8e8m0fnu"
            ),
        }),
    ))
}

/// Fuses `TPU7x` (`Ironwood`) block-scaled `dot_general` patterns into `F32` accumulators.
///
/// Supports `lhs: F4E2M1Fn | F8E4M3Fn | F8E5M2`, `lhs_scale: F8E8M0Fnu`,
/// `rhs: F4E2M1Fn | F8E4M3Fn | F8E5M2`, and `rhs_scale: F8E8M0Fnu` across both direct 4-operand
/// `DotGeneralF32([lhs, lhs_scale, rhs, rhs_scale])` bundles and producer
/// `Convert + BroadcastInDim/Reshape + MulF32 -> DotGeneralF32` dequantize subgraphs.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots that must remain defined.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::IronwoodMxBlockScaleError`] on mismatched `K / block_size`
/// scale dimensions or mismatched LHS vs. RHS `block_size`.
#[allow(clippy::too_many_lines)]
pub fn fuse_ironwood_mx_block_scaled_dot_general(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> crate::error::LibTpuResult<usize> {
    let mut payload_converts: BTreeMap<usize, (usize, Shape, Vec<usize>)> = BTreeMap::new();
    let mut scale_converts: BTreeMap<usize, (usize, Shape, Vec<usize>)> = BTreeMap::new();
    let mut mx_dequant_muls: BTreeMap<usize, (usize, Shape, usize, Shape, Vec<usize>)> =
        BTreeMap::new();

    for b in bundles.iter() {
        if b.opcode == TpuOpCode::Convert
            && let [src_s] = *b.operand_slots.as_slice()
            && let (Some(in_sh), Some(out_sh)) =
                (b.attrs.input_shapes.first(), b.attrs.output_shape.as_ref())
            && out_sh.element_type == ElementType::F32
        {
            if matches!(
                in_sh.element_type,
                ElementType::F4E2M1Fn | ElementType::F8E4M3Fn | ElementType::F8E5M2
            ) {
                payload_converts.insert(b.output_slot, (src_s, in_sh.clone(), vec![b.output_slot]));
            } else if in_sh.element_type == ElementType::F8E8M0Fnu {
                scale_converts.insert(b.output_slot, (src_s, in_sh.clone(), vec![b.output_slot]));
            }
        } else if matches!(
            b.opcode,
            TpuOpCode::BroadcastInDim | TpuOpCode::Reshape | TpuOpCode::Identity
        ) && let [src_s] = *b.operand_slots.as_slice()
        {
            if let Some((orig_s, orig_sh, prev)) = scale_converts.get(&src_s).cloned() {
                let mut chain = prev;
                chain.push(b.output_slot);
                scale_converts.insert(b.output_slot, (orig_s, orig_sh, chain));
            } else if let Some((orig_s, orig_sh, prev)) = payload_converts.get(&src_s).cloned() {
                let mut chain = prev;
                chain.push(b.output_slot);
                payload_converts.insert(b.output_slot, (orig_s, orig_sh, chain));
            }
        } else if b.opcode == TpuOpCode::MulF32
            && let [a_s, c_s] = *b.operand_slots.as_slice()
        {
            let matched = payload_converts
                .get(&a_s)
                .zip(scale_converts.get(&c_s))
                .or_else(|| payload_converts.get(&c_s).zip(scale_converts.get(&a_s)));
            if let Some(((p_s, p_sh, p_ch), (sc_s, sc_sh, sc_ch))) = matched {
                let mut chain = p_ch.clone();
                chain.extend(sc_ch.iter().copied());
                chain.push(b.output_slot);
                mx_dequant_muls.insert(
                    b.output_slot,
                    (*p_s, p_sh.clone(), *sc_s, sc_sh.clone(), chain),
                );
            }
        }
    }

    let mut fused_count = 0_usize;
    let mut bypassed_slots = BTreeSet::new();

    for b in bundles.iter_mut() {
        if b.opcode != TpuOpCode::DotGeneralF32
            || b.attrs.ironwood_mx_dot.is_some()
            || !b.attrs.dot_lhs_batch_dims.is_empty()
            || !b.attrs.dot_rhs_batch_dims.is_empty()
            || !matches!(b.attrs.dot_lhs_contracting_dims.as_slice(), [] | [1])
            || !matches!(b.attrs.dot_rhs_contracting_dims.as_slice(), [] | [0])
            || b.attrs
                .output_shape
                .as_ref()
                .is_none_or(|s| s.element_type != ElementType::F32)
        {
            continue;
        }

        let resolved = if let ([l_s, l_sc_s, r_s, r_sc_s], [l_sh, l_sc_sh, r_sh, r_sc_sh]) =
            (b.operand_slots.as_slice(), b.attrs.input_shapes.as_slice())
            && matches!(
                l_sh.element_type,
                ElementType::F4E2M1Fn | ElementType::F8E4M3Fn | ElementType::F8E5M2
            )
            && matches!(
                r_sh.element_type,
                ElementType::F4E2M1Fn | ElementType::F8E4M3Fn | ElementType::F8E5M2
            ) {
            Some((
                *l_s,
                l_sh.clone(),
                *l_sc_s,
                l_sc_sh.clone(),
                *r_s,
                r_sh.clone(),
                *r_sc_s,
                r_sc_sh.clone(),
                Vec::new(),
            ))
        } else if let [op0, op1] = *b.operand_slots.as_slice()
            && let (Some(lhs_d), Some(rhs_d)) =
                (mx_dequant_muls.get(&op0), mx_dequant_muls.get(&op1))
        {
            let mut chain = lhs_d.4.clone();
            chain.extend(rhs_d.4.iter().copied());
            Some((
                lhs_d.0,
                lhs_d.1.clone(),
                lhs_d.2,
                lhs_d.3.clone(),
                rhs_d.0,
                rhs_d.1.clone(),
                rhs_d.2,
                rhs_d.3.clone(),
                chain,
            ))
        } else {
            None
        };

        let Some((l_s, l_sh, l_sc_s, l_sc_sh, r_s, r_sh, r_sc_s, r_sc_sh, chain)) = resolved else {
            continue;
        };
        let ([m_i, k_lhs], [k_rhs, n_i]) = (l_sh.dims.as_slice(), r_sh.dims.as_slice()) else {
            return Err(crate::error::LibTpuError::IronwoodMxBlockScaleError(
                Box::new(crate::error::IronwoodMxBlockScaleDetail {
                    element_dtype: mx_dtype_label(l_sh.element_type),
                    scale_dtype: mx_dtype_label(l_sc_sh.element_type),
                    block_size: 32,
                    contraction_k: 0,
                    scale_shape: Vec::new(),
                    reason: "Ironwood MX DotGeneralF32 requires rank-2 [M, K] x [K, N] payloads"
                        .to_owned(),
                }),
            ));
        };
        let m = usize::try_from(*m_i).unwrap_or(0);
        let lhs_k_dim = usize::try_from(*k_lhs).unwrap_or(0);
        let rhs_k_dim = usize::try_from(*k_rhs).unwrap_or(0);
        let n = usize::try_from(*n_i).unwrap_or(0);
        if lhs_k_dim != rhs_k_dim {
            return Err(crate::error::LibTpuError::IronwoodMxBlockScaleError(
                Box::new(crate::error::IronwoodMxBlockScaleDetail {
                    element_dtype: mx_dtype_label(l_sh.element_type),
                    scale_dtype: mx_dtype_label(l_sc_sh.element_type),
                    block_size: 32,
                    contraction_k: lhs_k_dim,
                    scale_shape: Vec::new(),
                    reason: format!(
                        "mismatched contracting K dimensions {lhs_k_dim} vs {rhs_k_dim}"
                    ),
                }),
            ));
        }
        let lhs_bsz =
            resolve_ironwood_mx_scale_block_size(m, lhs_k_dim, l_sh.element_type, &l_sc_sh)?;
        let rhs_bsz =
            resolve_ironwood_mx_scale_block_size(n, lhs_k_dim, r_sh.element_type, &r_sc_sh)?;
        if lhs_bsz != rhs_bsz {
            return Err(crate::error::LibTpuError::IronwoodMxBlockScaleError(
                Box::new(crate::error::IronwoodMxBlockScaleDetail {
                    element_dtype: mx_dtype_label(r_sh.element_type),
                    scale_dtype: mx_dtype_label(r_sc_sh.element_type),
                    block_size: u16::try_from(lhs_bsz.as_usize()).unwrap_or(32),
                    contraction_k: lhs_k_dim,
                    scale_shape: r_sc_sh
                        .dims
                        .iter()
                        .map(|&d| usize::try_from(d).unwrap_or(0))
                        .collect(),
                    reason: format!(
                        "LHS block_size {} != RHS block_size {}",
                        lhs_bsz.as_usize(),
                        rhs_bsz.as_usize()
                    ),
                }),
            ));
        }
        let lhs_et = l_sh.element_type;
        let rhs_et = r_sh.element_type;
        b.operand_slots = vec![l_s, l_sc_s, r_s, r_sc_s];
        b.attrs.input_shapes = vec![l_sh, l_sc_sh, r_sh, r_sc_sh];
        b.attrs.ironwood_mx_dot = Some(crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs {
            lhs_payload_dtype: lhs_et,
            rhs_payload_dtype: rhs_et,
            block_size: lhs_bsz,
            rows_m: m,
            inner_k: lhs_k_dim,
            cols_n: n,
        });
        bypassed_slots.extend(chain);
        fused_count = fused_count.saturating_add(1);
    }

    if !bypassed_slots.is_empty() {
        prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_slots);
    }
    Ok(fused_count)
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for transitive DAG fusion, reduction/dot epilogues, and basis/diagonal/trace folding.

    use super::*;
    use crate::compiler::{
        AlgebraicSimplifierPass, BroadcastSimplifierPass, CompiledProgram, HloCsePass, HloDcePass,
        TpuProducerConsumerFusionPass,
    };
    use crate::hal::{SimulatedTpuHal, TpuCoreVmState};
    use crate::proto::{
        AlgebraicSimplifierOptionsProto, DotDimensionNumbers, HloComputationProto,
        HloInstructionProto, HloModuleProto, LiteralProto, PrimitiveType, ShapeProto,
    };
    use crate::types::TpuGeneration;

    /// Builds a test [`ShapeProto`] with `F32` elements and `dims`.
    ///
    /// # Arguments
    ///
    /// * `dims` - Tensor dimensions.
    fn make_f32_proto_shape(dims: &[i64]) -> ShapeProto {
        ShapeProto {
            element_type: PrimitiveType::F32 as i32,
            dimensions: dims.to_vec(),
            is_dynamic_dimension: vec![false; dims.len()],
            ..ShapeProto::default()
        }
    }

    #[test]
    fn test_multi_hop_dag_fusion_strip_mining_and_dot_epilogue() {
        // 1. Multi-hop activation diamond (`elu + celu + hard_swish`-style >4096 elements for strip-mining!)
        let mlir_act = br"module @act_dag {
          func.func @main(%arg0: tensor<5000xf32>) -> tensor<5000xf32> {
            %c0 = stablehlo.constant dense<0.0> : tensor<f32>
            %c1 = stablehlo.constant dense<1.0> : tensor<f32>
            %c3 = stablehlo.constant dense<3.0> : tensor<f32>
            %c6 = stablehlo.constant dense<6.0> : tensor<f32>
            %b0 = stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<5000xf32>
            %b1 = stablehlo.broadcast_in_dim %c1, dims = [] : (tensor<f32>) -> tensor<5000xf32>
            %b3 = stablehlo.broadcast_in_dim %c3, dims = [] : (tensor<f32>) -> tensor<5000xf32>
            %b6 = stablehlo.broadcast_in_dim %c6, dims = [] : (tensor<f32>) -> tensor<5000xf32>
            %gt = stablehlo.compare GT, %arg0, %b0 : (tensor<5000xf32>, tensor<5000xf32>) -> tensor<5000xi1>
            %em1 = stablehlo.exponential_minus_one %arg0 : tensor<5000xf32>
            %elu = stablehlo.select %gt, %arg0, %em1 : (tensor<5000xi1>, tensor<5000xf32>, tensor<5000xf32>) -> tensor<5000xf32>
            %sh = stablehlo.add %arg0, %b3 : tensor<5000xf32>
            %cl = stablehlo.clamp %b0, %sh, %b6 : tensor<5000xf32>
            %hs = stablehlo.divide %cl, %b6 : tensor<5000xf32>
            %prod = stablehlo.multiply %arg0, %hs : tensor<5000xf32>
            %sum = stablehlo.add %elu, %prod : tensor<5000xf32>
            %fin = stablehlo.add %sum, %b1 : tensor<5000xf32>
            return %fin : tensor<5000xf32>
          }
        }";
        let prog_res = CompiledProgram::compile("mlir", mlir_act, b"");
        assert!(prog_res.is_ok());
        if let Ok(prog) = prog_res {
            assert_eq!(prog.instruction_bundles.len(), 1);
            assert_eq!(
                prog.instruction_bundles.first().map(|b| b.opcode),
                Some(TpuOpCode::FusedElementwise)
            );
            let mut in_f32 = Vec::with_capacity(5000);
            for i in 0..5000_i32 {
                #[allow(clippy::cast_precision_loss)]
                let v = ((i % 41) - 20) as f32 * 0.2;
                in_f32.push(v);
            }
            let in_bytes = bytemuck::cast_slice::<f32, u8>(&in_f32).to_vec();
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(&prog, vec![in_bytes.clone()], 1);
            let out_raw = outs.first().map_or(&[][..], Vec::as_slice);
            assert_eq!(out_raw.len(), 5000 * 4);
            // Also verify raw byte fallback `SimulatedTpuHal::eval_bundle_with_attrs` matches 100%!
            if let Some(fb) = prog.instruction_bundles.first() {
                let fallback_raw =
                    SimulatedTpuHal::eval_bundle_with_attrs(fb, ElementType::F32, &[&in_bytes]);
                assert_eq!(out_raw, fallback_raw.as_slice());
            }
        }

        // 2. DotGeneralF32 + bias + ReLU `OutputDotEpilogue` fusion!
        let mlir_dot_ep = br"module @dot_epilogue {
          func.func @main(%arg0: tensor<4x4xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<8xf32>) -> tensor<4x8xf32> {
            %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
            %1 = stablehlo.broadcast_in_dim %arg2, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
            %2 = stablehlo.add %0, %1 : tensor<4x8xf32>
            %c0 = stablehlo.constant dense<0.0> : tensor<f32>
            %3 = stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
            %4 = stablehlo.maximum %2, %3 : tensor<4x8xf32>
            return %4 : tensor<4x8xf32>
          }
        }";
        let dot_res = CompiledProgram::compile("mlir", mlir_dot_ep, b"");
        assert!(dot_res.is_ok());
        if let Ok(dot_prog) = dot_res {
            assert_eq!(dot_prog.instruction_bundles.len(), 1);
            if let Some(b0) = dot_prog.instruction_bundles.first() {
                assert_eq!(b0.opcode, TpuOpCode::DotGeneralF32);
                assert_eq!(
                    b0.attrs.fused_dag.as_ref().map(|d| d.kind),
                    Some(FusionKind::OutputDotEpilogue)
                );
                let a_bytes = bytemuck::cast_slice::<f32, u8>(&[1.0_f32; 16]).to_vec();
                let b_bytes = bytemuck::cast_slice::<f32, u8>(&[0.5_f32; 32]).to_vec();
                let bias_bytes = bytemuck::cast_slice::<f32, u8>(&[
                    -3.0_f32, 1.0, -1.0, 2.0, 0.0, -5.0, 0.5, 1.5,
                ])
                .to_vec();
                let mut vm = TpuCoreVmState::new();
                let vm_out = vm.execute_compiled_program(
                    &dot_prog,
                    vec![a_bytes.clone(), b_bytes.clone(), bias_bytes.clone()],
                    1,
                );
                let hal_out = SimulatedTpuHal::eval_bundle_with_attrs(
                    b0,
                    ElementType::F32,
                    &[&a_bytes, &b_bytes, &bias_bytes],
                );
                assert_eq!(vm_out.first().map(Vec::as_slice), Some(hal_out.as_slice()));
            }
        }
    }

    #[test]
    fn test_basis_eye_folding_and_outer_diag_trace() {
        // 1. Structural `eye(N)` + `dot(x, eye(N))` and `dot(eye(N), x^T)` folding!
        let mlir_eye = br"module @jac_eye {
          func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xf32>) -> tensor<2x3xf32> {
            %i0 = stablehlo.iota dim = 0 : tensor<3x3xi32>
            %i1 = stablehlo.iota dim = 1 : tensor<3x3xi32>
            %eq3 = stablehlo.compare EQ, %i0, %i1 : (tensor<3x3xi32>, tensor<3x3xi32>) -> tensor<3x3xi1>
            %eye3 = stablehlo.convert %eq3 : (tensor<3x3xi1>) -> tensor<3x3xf32>
            %s_eye3 = stablehlo.slice %eye3 [0:3, 0:3] : (tensor<3x3xf32>) -> tensor<3x3xf32>
            %d0 = stablehlo.dot_general %arg0, %s_eye3, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x3xf32>) -> tensor<2x3xf32>
            %j0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
            %j1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
            %eq2 = stablehlo.compare EQ, %j0, %j1 : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
            %eye2 = stablehlo.convert %eq2 : (tensor<2x2xi1>) -> tensor<2x2xf32>
            %d1 = stablehlo.dot_general %eye2, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
            %res = stablehlo.add %d0, %d1 : tensor<2x3xf32>
            return %res : tensor<2x3xf32>
          }
        }";
        let eye_prog_res = CompiledProgram::compile("mlir", mlir_eye, b"");
        assert!(eye_prog_res.is_ok());
        if let Ok(eye_prog) = eye_prog_res {
            assert!(
                !eye_prog
                    .instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::DotGeneralF32)
            );
            let x_vals = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
            let y_vals = [10.0_f32, 20.0, 30.0, 40.0, 50.0, 60.0];
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(
                &eye_prog,
                vec![
                    bytemuck::cast_slice::<f32, u8>(&x_vals).to_vec(),
                    bytemuck::cast_slice::<f32, u8>(&y_vals).to_vec(),
                ],
                1,
            );
            let expected = [11.0_f32, 22.0, 33.0, 44.0, 55.0, 66.0];
            assert_eq!(
                outs.first().map(Vec::as_slice),
                Some(bytemuck::cast_slice::<f32, u8>(&expected))
            );
        }

        // 2. OuterProductF32, DiagonalExtract, and TraceSum fast paths (both VM typed and eval bytes)!
        let mlir_outer_trace = br#"module @outer_trace {
          func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<4x4xf32>) -> tensor<4xf32> {
            %b0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<4xf32>) -> tensor<4x1xf32>
            %b1 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<4xf32>) -> tensor<1x4xf32>
            %m0 = stablehlo.broadcast_in_dim %b0, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x4xf32>
            %m1 = stablehlo.broadcast_in_dim %b1, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<4x4xf32>
            %outer = stablehlo.multiply %m0, %m1 : tensor<4x4xf32>
            %sum_mat = stablehlo.add %outer, %arg2 : tensor<4x4xf32>
            %idx = stablehlo.iota dim = 0 : tensor<4xi32>
            %c0 = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<4xi32>) -> tensor<4x1xi32>
            %coords = stablehlo.concatenate %c0, %c0, dim = 1 : (tensor<4x1xi32>, tensor<4x1xi32>) -> tensor<4x2xi32>
            %diag = "stablehlo.gather"(%sum_mat, %coords) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x4xf32>, tensor<4x2xi32>) -> tensor<4xf32>
            %i0 = stablehlo.iota dim = 0 : tensor<4x4xi32>
            %i1 = stablehlo.iota dim = 1 : tensor<4x4xi32>
            %eq = stablehlo.compare EQ, %i0, %i1 : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
            %z0 = stablehlo.constant dense<0.0> : tensor<f32>
            %zb = stablehlo.broadcast_in_dim %z0, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
            %ms = stablehlo.select %eq, %sum_mat, %zb : (tensor<4x4xi1>, tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
            %tr = stablehlo.reduce(%ms init: %z0) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<f32>
            %tr_b = stablehlo.broadcast_in_dim %tr, dims = [] : (tensor<f32>) -> tensor<4xf32>
            %out = stablehlo.add %diag, %tr_b : tensor<4xf32>
            return %out : tensor<4xf32>
          }
        }"#;
        let ot_res = CompiledProgram::compile("mlir", mlir_outer_trace, b"");
        assert!(ot_res.is_ok());
        if let Ok(ot_prog) = ot_res {
            assert!(
                ot_prog
                    .instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::OuterProductF32)
            );
            assert!(
                ot_prog
                    .instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::DiagonalExtract)
            );
            assert!(
                ot_prog
                    .instruction_bundles
                    .iter()
                    .any(|b| b.opcode == TpuOpCode::TraceSum)
            );
            let a = [1.0_f32, 2.0, 3.0, 4.0];
            let b = [0.5_f32, -1.0, 1.5, 2.0];
            let mut m = [0.0_f32; 16];
            m[0] = 1.0;
            m[5] = 2.0;
            m[10] = 3.0;
            m[15] = 4.0;
            let mut vm = TpuCoreVmState::new();
            let outs = vm.execute_compiled_program(
                &ot_prog,
                vec![
                    bytemuck::cast_slice::<f32, u8>(&a).to_vec(),
                    bytemuck::cast_slice::<f32, u8>(&b).to_vec(),
                    bytemuck::cast_slice::<f32, u8>(&m).to_vec(),
                ],
                1,
            );
            // diag(outer + m) = [0.5+1, -2+2, 4.5+3, 8+4] = [1.5, 0.0, 7.5, 12.0], trace = 21.0
            let expected = [22.5_f32, 21.0, 28.5, 33.0];
            assert_eq!(
                outs.first().map(Vec::as_slice),
                Some(bytemuck::cast_slice::<f32, u8>(&expected))
            );
        }
    }

    #[test]
    fn test_hlo_middle_end_kinput_fusion_and_simplifiers() {
        // 3. HLO Middle-End: multi-hop + `reduce` epilogue (`kInput`), HLO `dot(x, eye)`, `BroadcastSimplifierPass`, `HloCsePass`!
        let mut hlo_mod = HloModuleProto {
            entry_computation_id: 1,
            computations: vec![HloComputationProto {
                id: 1,
                root_id: 10,
                instructions: vec![
                    HloInstructionProto {
                        id: 1,
                        opcode: String::from("parameter"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 2,
                        opcode: String::from("constant"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        literal: Some(LiteralProto {
                            f32s: vec![
                                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                0.0, 0.0, 1.0,
                            ],
                            ..LiteralProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 3,
                        opcode: String::from("dot"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        operand_ids: vec![1, 2],
                        dot_dimension_numbers: Some(DotDimensionNumbers {
                            lhs_contracting_dimensions: vec![1],
                            rhs_contracting_dimensions: vec![0],
                            ..DotDimensionNumbers::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 4,
                        opcode: String::from("multiply"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        operand_ids: vec![3, 1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 5,
                        opcode: String::from("multiply"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        operand_ids: vec![1, 3],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 6,
                        opcode: String::from("add"),
                        shape: Some(make_f32_proto_shape(&[4, 4])),
                        operand_ids: vec![4, 5],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 7,
                        opcode: String::from("reduce"),
                        shape: Some(make_f32_proto_shape(&[4])),
                        operand_ids: vec![6],
                        dimensions: vec![1],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 8,
                        opcode: String::from("constant"),
                        shape: Some(make_f32_proto_shape(&[])),
                        literal: Some(LiteralProto {
                            f32s: vec![1e-5],
                            ..LiteralProto::default()
                        }),
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 9,
                        opcode: String::from("broadcast"),
                        shape: Some(make_f32_proto_shape(&[8])),
                        operand_ids: vec![8],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 99,
                        opcode: String::from("slice"),
                        shape: Some(make_f32_proto_shape(&[4])),
                        operand_ids: vec![9],
                        ..HloInstructionProto::default()
                    },
                    HloInstructionProto {
                        id: 10,
                        opcode: String::from("add"),
                        shape: Some(make_f32_proto_shape(&[4])),
                        operand_ids: vec![7, 99],
                        ..HloInstructionProto::default()
                    },
                ],
                ..HloComputationProto::default()
            }],
            ..HloModuleProto::default()
        };
        let alg_rewrites = AlgebraicSimplifierPass::new(AlgebraicSimplifierOptionsProto::default())
            .run(&mut hlo_mod);
        assert!(alg_rewrites >= 1);
        let bc_rewrites = BroadcastSimplifierPass.run(&mut hlo_mod);
        assert!(bc_rewrites >= 1);
        let cse_rewrites = HloCsePass.run(&mut hlo_mod);
        assert!(cse_rewrites >= 1);
        let dce_removed = HloDcePass.run(&mut hlo_mod);
        assert!(dce_removed >= 1);
        let fus_rep =
            TpuProducerConsumerFusionPass::for_generation(TpuGeneration::V6e).run(&mut hlo_mod);
        assert_eq!(fus_rep.created_fusion_computations, 1);
        assert!(
            hlo_mod
                .computations
                .first()
                .is_some_and(|c| c.instructions.iter().any(|i| i.fusion_kind == "kInput"))
        );
    }

    /// Builds a test [`Shape`] with `et` and `dims`.
    fn mk_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    /// Builds a minimal [`TpuInstructionBundle`] for unit testing middle-end passes.
    fn mk_bundle(
        opcode: TpuOpCode,
        operand_slots: Vec<usize>,
        output_slot: usize,
        input_shapes: Vec<Shape>,
        output_shape: Option<Shape>,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots,
            output_slot,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes,
                output_shape,
                ..InstructionAttrs::default()
            },
        }
    }

    #[test]
    fn test_cmp_encoding_and_evaluation_all_arms() {
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "NE"), 1);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "LT"), 2);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "LE"), 3);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "GT"), 4);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, "GE"), 5);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareGt, "EQ"), 0);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareEq, ""), 0);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareLt, ""), 2);
        assert_eq!(encode_fused_cmp_dir(TpuOpCode::CompareGt, ""), 4);

        assert!((eval_fused_cmp_f32(0, 2.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(0, 2.0, 3.0).abs() < 1e-6);
        assert!((eval_fused_cmp_f32(1, 2.0, 3.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(1, 2.0, 2.0).abs() < 1e-6);
        assert!((eval_fused_cmp_f32(2, 1.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(2, 2.0, 1.0).abs() < 1e-6);
        assert!((eval_fused_cmp_f32(3, 2.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(3, 3.0, 2.0).abs() < 1e-6);
        assert!((eval_fused_cmp_f32(4, 3.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(4, 2.0, 3.0).abs() < 1e-6);
        assert!((eval_fused_cmp_f32(5, 2.0, 2.0) - 1.0).abs() < 1e-6);
        assert!(eval_fused_cmp_f32(5, 1.0, 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_algebraic_basis_and_linalg_bundle_edge_cases() {
        let f22 = mk_shape(ElementType::F32, &[2, 2]);
        let f23 = mk_shape(ElementType::F32, &[2, 3]);
        let f2 = mk_shape(ElementType::F32, &[2]);
        let f3 = mk_shape(ElementType::F32, &[3]);
        let s22 = mk_shape(ElementType::S32, &[2, 2]);
        let s2 = mk_shape(ElementType::S32, &[2]);
        let s3 = mk_shape(ElementType::S32, &[3]);
        let p22 = mk_shape(ElementType::Pred, &[2, 2]);

        let mut bundles = Vec::new();

        // 0. BroadcastInDim with empty operands, missing output_shape, and nested chain with orig_sh = None + short outer dims
        bundles.push(mk_bundle(
            TpuOpCode::BroadcastInDim,
            Vec::new(),
            1,
            Vec::new(),
            None,
        ));
        let mut bc_no_in_sh = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![100],
            2,
            Vec::new(),
            Some(f2.clone()),
        );
        bc_no_in_sh.attrs.broadcast_dims = vec![1];
        bundles.push(bc_no_in_sh);
        let mut bc_short_outer = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![2],
            3,
            vec![f2.clone()],
            Some(f22.clone()),
        );
        bc_short_outer.attrs.broadcast_dims = vec![0]; // index 1 out of bounds -> composed.len() != prev_dims.len()
        bundles.push(bc_short_outer);
        let mut bc_valid_no_orig = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![2],
            4,
            vec![f2.clone()],
            None,
        );
        bc_valid_no_orig.attrs.broadcast_dims = vec![0, 1]; // orig_sh == None branch!
        bundles.push(bc_valid_no_orig);
        let mut bc_1d_bad_dims = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![100],
            5,
            vec![f2.clone()],
            Some(f22.clone()),
        );
        bc_1d_bad_dims.attrs.broadcast_dims = vec![0, 1];
        bundles.push(bc_1d_bad_dims);

        // 1. Slice edge cases: missing shapes, type mismatch, non-zero start, stride > 1
        bundles.push(mk_bundle(TpuOpCode::Slice, vec![100], 6, Vec::new(), None));
        bundles.push(mk_bundle(
            TpuOpCode::Slice,
            vec![100],
            7,
            vec![s22.clone()],
            Some(f22.clone()),
        ));
        let mut sl_start = mk_bundle(
            TpuOpCode::Slice,
            vec![100],
            8,
            vec![f22.clone()],
            Some(f22.clone()),
        );
        sl_start.attrs.slice_starts = vec![1, 0];
        bundles.push(sl_start);
        let mut sl_stride = mk_bundle(
            TpuOpCode::Slice,
            vec![100],
            9,
            vec![f22.clone()],
            Some(f22.clone()),
        );
        sl_stride.attrs.slice_starts = vec![0, 0];
        sl_stride.attrs.slice_strides = vec![2, 1];
        bundles.push(sl_stride);

        // 2. Constants: zero, [0, 0] non-zero, [2, 2] eye(2), [2, 2] non-eye, [2, 2] short bytes
        let mut c_zero = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            10,
            Vec::new(),
            Some(s22.clone()),
        );
        c_zero.attrs.constant_bytes = vec![0; 16];
        bundles.push(c_zero);
        let mut c_00 = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            11,
            Vec::new(),
            Some(mk_shape(ElementType::F32, &[0, 0])),
        );
        c_00.attrs.constant_bytes = vec![1; 4];
        bundles.push(c_00);
        let mut c_eye = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            12,
            Vec::new(),
            Some(f22.clone()),
        );
        c_eye.attrs.constant_bytes = build_f32_identity_bytes(2);
        bundles.push(c_eye);
        let mut c_non_eye = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            13,
            Vec::new(),
            Some(f22.clone()),
        );
        c_non_eye.attrs.constant_bytes = vec![1; 16];
        bundles.push(c_non_eye);
        let mut c_short = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            14,
            Vec::new(),
            Some(f22.clone()),
        );
        c_short.attrs.constant_bytes = vec![1; 4];
        bundles.push(c_short);

        // 3. Iota edge cases: None shape, [2, 3], [0, 0], [2, 2, 2], 1D dim=1, 1D [0], valid 1D [2]/[3] and 2D [2,2]/[3,3]/[129,129]
        bundles.push(mk_bundle(TpuOpCode::Iota, Vec::new(), 15, Vec::new(), None));
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            16,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[2, 3])),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            17,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[0, 0])),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            18,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[2, 2, 2])),
        ));
        let mut iota_1d_ax1 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            19,
            Vec::new(),
            Some(s2.clone()),
        );
        iota_1d_ax1.attrs.iota_dim = 1;
        bundles.push(iota_1d_ax1);
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            20,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[0])),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            21,
            Vec::new(),
            Some(s2.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            22,
            Vec::new(),
            Some(s3),
        ));

        let mut i2_ax0 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            23,
            Vec::new(),
            Some(s22.clone()),
        );
        i2_ax0.attrs.iota_dim = 0;
        bundles.push(i2_ax0);
        let mut i2_ax1 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            24,
            Vec::new(),
            Some(s22.clone()),
        );
        i2_ax1.attrs.iota_dim = 1;
        bundles.push(i2_ax1);
        let mut i2_ax2 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            25,
            Vec::new(),
            Some(s22.clone()),
        );
        i2_ax2.attrs.iota_dim = 2;
        bundles.push(i2_ax2);
        let mut i3_ax0 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            26,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[3, 3])),
        );
        i3_ax0.attrs.iota_dim = 0;
        bundles.push(i3_ax0);

        // AddS32: 1 operand, (iota, zero), (non_iota, zero), (zero, iota), (zero, non_iota)
        bundles.push(mk_bundle(
            TpuOpCode::AddS32,
            vec![23],
            27,
            Vec::new(),
            Some(s22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::AddS32,
            vec![23, 10],
            28,
            Vec::new(),
            Some(s22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::AddS32,
            vec![100, 10],
            29,
            Vec::new(),
            Some(s22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::AddS32,
            vec![10, 24],
            30,
            Vec::new(),
            Some(s22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::AddS32,
            vec![10, 100],
            31,
            Vec::new(),
            Some(s22.clone()),
        ));

        // CompareEq: "NE", "EQ" 1-op, n0 != n1, (ax1, ax0), (ax0, ax0), (ax1, ax1), (ax2, ax0)
        let mut cmp_ne = mk_bundle(
            TpuOpCode::CompareEq,
            vec![28, 30],
            32,
            Vec::new(),
            Some(p22.clone()),
        );
        cmp_ne.attrs.comparison_direction = String::from("NE");
        bundles.push(cmp_ne);
        let mut cmp_1op = mk_bundle(
            TpuOpCode::CompareEq,
            vec![28],
            33,
            Vec::new(),
            Some(p22.clone()),
        );
        cmp_1op.attrs.comparison_direction = String::from("EQ");
        bundles.push(cmp_1op);
        bundles.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![28, 26],
            34,
            Vec::new(),
            Some(p22.clone()),
        ));
        let mut cmp_rev = mk_bundle(
            TpuOpCode::CompareEq,
            vec![30, 28],
            35,
            Vec::new(),
            Some(p22.clone()),
        );
        cmp_rev.attrs.comparison_direction = String::from("EQ");
        bundles.push(cmp_rev);
        bundles.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![28, 28],
            36,
            Vec::new(),
            Some(p22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![30, 30],
            37,
            Vec::new(),
            Some(p22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![25, 28],
            38,
            Vec::new(),
            Some(p22),
        ));

        // Select: 2-op, wrap iota_1d, eye_pred with non-zero, None shape, S32 shape, 1D F32 shape, and valid fallback output_shape
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100],
            39,
            Vec::new(),
            None,
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![100, 101, 21],
            40,
            Vec::new(),
            Some(s2),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100, 101],
            41,
            Vec::new(),
            Some(f22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100, 10],
            42,
            Vec::new(),
            None,
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100, 10],
            43,
            Vec::new(),
            Some(s22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100, 10],
            44,
            Vec::new(),
            Some(f2.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Select,
            vec![35, 100, 10],
            45,
            Vec::new(),
            Some(f22.clone()),
        ));

        // Concatenate: 1-op, k0 != k1, and valid k0 == k1
        let mut cat_1op = mk_bundle(TpuOpCode::Concatenate, vec![40], 46, Vec::new(), None);
        cat_1op.attrs.concat_dim = 1;
        bundles.push(cat_1op);
        let mut cat_mis = mk_bundle(TpuOpCode::Concatenate, vec![40, 22], 47, Vec::new(), None);
        cat_mis.attrs.concat_dim = 1;
        bundles.push(cat_mis);
        let mut cat_ok = mk_bundle(
            TpuOpCode::Concatenate,
            vec![40, 21],
            48,
            Vec::new(),
            Some(s22.clone()),
        );
        cat_ok.attrs.concat_dim = 1;
        bundles.push(cat_ok);

        // Convert: empty ops, S32 out, and 129x129 (> MAX_CONST_FOLD_EYE_DIM)
        bundles.push(mk_bundle(
            TpuOpCode::Convert,
            Vec::new(),
            49,
            Vec::new(),
            None,
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Convert,
            vec![35],
            50,
            Vec::new(),
            Some(s22.clone()),
        ));
        let mut i129_0 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            51,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[129, 129])),
        );
        i129_0.attrs.iota_dim = 0;
        bundles.push(i129_0);
        let mut i129_1 = mk_bundle(
            TpuOpCode::Iota,
            Vec::new(),
            52,
            Vec::new(),
            Some(mk_shape(ElementType::S32, &[129, 129])),
        );
        i129_1.attrs.iota_dim = 1;
        bundles.push(i129_1);
        bundles.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![51, 52],
            53,
            Vec::new(),
            Some(mk_shape(ElementType::Pred, &[129, 129])),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Convert,
            vec![53],
            54,
            Vec::new(),
            Some(mk_shape(ElementType::F32, &[129, 129])),
        ));

        // Identity: empty ops, and wrapping eye_f32
        bundles.push(mk_bundle(
            TpuOpCode::Identity,
            Vec::new(),
            55,
            Vec::new(),
            None,
        ));
        bundles.push(mk_bundle(
            TpuOpCode::Identity,
            vec![12],
            56,
            vec![f22.clone()],
            Some(f22.clone()),
        ));

        // DotGeneralF32: rhs_batch non-empty, rhs=eye contracting=[0] & [2], lhs=eye contracting=[1] & [2]
        let mut dot_rb = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![100, 56],
            57,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        );
        dot_rb.attrs.dot_rhs_batch_dims = vec![0];
        bundles.push(dot_rb);

        let mut dot_rhs_c0 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![100, 56],
            58,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        );
        dot_rhs_c0.attrs.dot_lhs_contracting_dims = vec![0];
        bundles.push(dot_rhs_c0);

        let mut dot_rhs_c2 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![100, 56],
            59,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        );
        dot_rhs_c2.attrs.dot_lhs_contracting_dims = vec![2];
        bundles.push(dot_rhs_c2);

        let mut left_eye_c1 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![56, 100],
            60,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        );
        left_eye_c1.attrs.dot_rhs_contracting_dims = vec![1];
        bundles.push(left_eye_c1);

        let mut left_eye_c2 = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![56, 100],
            61,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        );
        left_eye_c2.attrs.dot_rhs_contracting_dims = vec![2];
        bundles.push(left_eye_c2);

        // OuterProductF32: 1-op MulF32, non-broadcast MulF32, reversed (axis 1, axis 0) [2,2], and rectangular [2,3]
        bundles.push(mk_bundle(
            TpuOpCode::MulF32,
            vec![100],
            62,
            Vec::new(),
            Some(f22.clone()),
        ));
        bundles.push(mk_bundle(
            TpuOpCode::MulF32,
            vec![100, 101],
            63,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        ));
        let mut bx2 = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![200],
            64,
            vec![f2.clone()],
            Some(f22.clone()),
        );
        bx2.attrs.broadcast_dims = vec![0];
        bundles.push(bx2);
        let mut by2 = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![201],
            65,
            vec![f2.clone()],
            Some(f22.clone()),
        );
        by2.attrs.broadcast_dims = vec![1];
        bundles.push(by2);
        let mut by3 = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![202],
            66,
            vec![f3],
            Some(f23.clone()),
        );
        by3.attrs.broadcast_dims = vec![1];
        bundles.push(by3);
        let mut bx23 = mk_bundle(
            TpuOpCode::BroadcastInDim,
            vec![200],
            67,
            vec![f2.clone()],
            Some(f23.clone()),
        );
        bx23.attrs.broadcast_dims = vec![0];
        bundles.push(bx23);
        // Reversed (axis 1, axis 0) -> OuterProductF32 [2, 2]
        bundles.push(mk_bundle(
            TpuOpCode::MulF32,
            vec![65, 64],
            68,
            vec![f22.clone(), f22.clone()],
            Some(f22.clone()),
        ));
        // Rectangular [2, 3] OuterProductF32
        bundles.push(mk_bundle(
            TpuOpCode::MulF32,
            vec![67, 66],
            69,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));

        // Gather: 1-op, bad collapsed_slice_dims, non-diag idx, empty input_shapes, S32 matrix, 3D matrix,
        // square outer -> MulF32, rectangular outer -> DiagonalExtract!
        let mk_gather = |ops: Vec<usize>, out: usize, in_sh: Vec<Shape>, col_dims: Vec<usize>| {
            let mut g = mk_bundle(TpuOpCode::Gather, ops, out, in_sh, Some(f2.clone()));
            g.attrs.gather_slice_sizes = vec![1, 1];
            g.attrs.collapsed_slice_dims = col_dims;
            g
        };
        bundles.push(mk_gather(vec![68], 70, vec![f22.clone()], vec![0, 1]));
        bundles.push(mk_gather(vec![68, 48], 71, vec![f22.clone()], vec![0]));
        bundles.push(mk_gather(vec![68, 999], 72, vec![f22.clone()], vec![0, 1]));
        bundles.push(mk_gather(vec![68, 48], 73, Vec::new(), vec![0, 1]));
        bundles.push(mk_gather(vec![68, 48], 74, vec![s22], vec![0, 1]));
        bundles.push(mk_gather(
            vec![68, 48],
            75,
            vec![mk_shape(ElementType::F32, &[2, 2, 2])],
            vec![0, 1],
        ));
        bundles.push(mk_gather(vec![68, 48], 76, vec![f22.clone()], vec![0, 1]));
        bundles.push(mk_gather(vec![69, 48], 77, vec![f23], vec![0, 1]));

        // ReduceSumF32: empty ops, [0] over DiagonalExtract -> TraceSum, and [1] -> unchanged
        bundles.push(mk_bundle(
            TpuOpCode::ReduceSumF32,
            Vec::new(),
            78,
            Vec::new(),
            None,
        ));
        let mut red_diag = mk_bundle(
            TpuOpCode::ReduceSumF32,
            vec![77],
            79,
            vec![f2.clone()],
            Some(mk_shape(ElementType::F32, &[])),
        );
        red_diag.attrs.reduce_dims = vec![0];
        red_diag.attrs.reduce_op_kind = CollectiveReductionOp::Sum;
        bundles.push(red_diag);
        let mut red_other = mk_bundle(
            TpuOpCode::ReduceSumF32,
            vec![77],
            80,
            vec![f2.clone()],
            Some(mk_shape(ElementType::F32, &[])),
        );
        red_other.attrs.reduce_dims = vec![1];
        red_other.attrs.reduce_op_kind = CollectiveReductionOp::Sum;
        bundles.push(red_other);

        // Also test identity Slice folding when `output_slots` is empty (`&[]`)
        let mut sl_ident = mk_bundle(
            TpuOpCode::Slice,
            vec![100],
            81,
            vec![f22.clone()],
            Some(f22),
        );
        sl_ident.attrs.slice_starts = vec![0, 0];
        sl_ident.attrs.slice_strides = vec![1, 1];
        bundles.push(sl_ident);

        let rewrites = simplify_algebraic_basis_and_linalg_bundles(&mut bundles, &[]);
        assert!(rewrites >= 7);
        assert!(
            bundles
                .iter()
                .any(|b| b.output_slot == 76 && b.opcode == TpuOpCode::MulF32)
        );
        assert!(
            bundles
                .iter()
                .any(|b| b.output_slot == 79 && b.opcode == TpuOpCode::TraceSum)
        );
    }

    #[test]
    fn test_dag_fusion_edge_cases_strides_dot_epilogue_and_pruning() {
        let f23 = mk_shape(ElementType::F32, &[2, 3]);
        let f2 = mk_shape(ElementType::F32, &[2]);
        let f3 = mk_shape(ElementType::F32, &[3]);
        let f1 = mk_shape(ElementType::F32, &[1]);
        let s23 = mk_shape(ElementType::S32, &[2, 3]);
        let p23 = mk_shape(ElementType::Pred, &[2, 3]);

        // 0. < 2 bundles returns 0
        let mut single = vec![mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            1,
            vec![f23.clone()],
            Some(f23.clone()),
        )];
        assert_eq!(fuse_elementwise_dags_in_bundles(&mut single, &[1]), 0);

        // 1. Direct helper coverage: `extract_uniform_f32_const_bits`, `operands_shapes_known_and_compatible`,
        //    `can_absorb_producer_bundle`, `resolve_wrapper_stride`, `collect_all_read_slots`, `prune_transitive_bypassed_bundles`.
        let known = BTreeMap::new();
        let mut c_s32 = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            1,
            Vec::new(),
            Some(s23.clone()),
        );
        c_s32.attrs.constant_bytes = vec![0; 4];
        assert_eq!(extract_uniform_f32_const_bits(&c_s32, &known), None);
        let mut c_3b = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            1,
            Vec::new(),
            Some(f1.clone()),
        );
        c_3b.attrs.constant_bytes = vec![1, 2, 3];
        assert_eq!(extract_uniform_f32_const_bits(&c_3b, &known), None);
        let mut c_5b = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            1,
            Vec::new(),
            Some(f1.clone()),
        );
        c_5b.attrs.constant_bytes = vec![1, 2, 3, 4, 5];
        assert_eq!(extract_uniform_f32_const_bits(&c_5b, &known), None);
        let mut c_non_unif = mk_bundle(
            TpuOpCode::Constant,
            Vec::new(),
            1,
            Vec::new(),
            Some(f2.clone()),
        );
        c_non_unif.attrs.constant_bytes = [1.0_f32.to_le_bytes(), 2.0_f32.to_le_bytes()].concat();
        assert_eq!(extract_uniform_f32_const_bits(&c_non_unif, &known), None);

        // `operands_shapes_known_and_compatible` rejections
        assert!(!operands_shapes_known_and_compatible(
            &mk_bundle(
                TpuOpCode::AddF32,
                vec![1],
                2,
                vec![f23.clone()],
                Some(f23.clone())
            ),
            6
        ));
        assert!(!operands_shapes_known_and_compatible(
            &mk_bundle(
                TpuOpCode::AddF32,
                vec![1, 2],
                3,
                vec![f23.clone()],
                Some(f23.clone())
            ),
            6
        ));
        assert!(!operands_shapes_known_and_compatible(
            &mk_bundle(
                TpuOpCode::AddF32,
                vec![1, 2],
                3,
                vec![f2.clone(), f23.clone()],
                Some(f23.clone())
            ),
            6
        ));
        assert!(!operands_shapes_known_and_compatible(
            &mk_bundle(
                TpuOpCode::Select,
                vec![1, 2, 3],
                4,
                vec![f23.clone(), f23.clone(), f23.clone()],
                Some(f23.clone())
            ),
            6
        ));
        assert!(!operands_shapes_known_and_compatible(
            &mk_bundle(
                TpuOpCode::AddF32,
                vec![1, 2],
                3,
                vec![s23.clone(), f23.clone()],
                Some(f23.clone())
            ),
            6
        ));

        // `can_absorb_producer_bundle` rejections
        let mut p_red = mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        );
        p_red.attrs.reduce_dims = vec![0];
        assert!(!can_absorb_producer_bundle(&p_red, &f23, 6));
        let mut p_sub = mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        );
        p_sub.attrs.sub_computations = vec![Vec::new()];
        assert!(!can_absorb_producer_bundle(&p_sub, &f23, 6));
        let mut p_ext = mk_bundle(
            TpuOpCode::AddF32,
            vec![1, 2],
            3,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        );
        p_ext.attrs.extra_output_shapes = vec![f23.clone()];
        assert!(!can_absorb_producer_bundle(&p_ext, &f23, 6));
        assert!(!can_absorb_producer_bundle(
            &mk_bundle(TpuOpCode::AddF32, vec![1, 2], 3, Vec::new(), None),
            &f23,
            6
        ));
        assert!(!can_absorb_producer_bundle(
            &mk_bundle(
                TpuOpCode::Reshape,
                Vec::new(),
                3,
                vec![f23.clone()],
                Some(f23.clone())
            ),
            &f23,
            6
        ));
        assert!(!can_absorb_producer_bundle(
            &mk_bundle(
                TpuOpCode::AddF32,
                vec![1, 2],
                3,
                vec![f23.clone(), f23.clone()],
                Some(s23.clone())
            ),
            &f23,
            6
        ));
        assert!(!can_absorb_producer_bundle(
            &mk_bundle(
                TpuOpCode::CompareEq,
                vec![1, 2],
                3,
                vec![f23.clone(), f23.clone()],
                Some(f23.clone())
            ),
            &f23,
            6
        ));
        assert!(!can_absorb_producer_bundle(
            &mk_bundle(
                TpuOpCode::Iota,
                Vec::new(),
                3,
                Vec::new(),
                Some(f23.clone())
            ),
            &f23,
            6
        ));

        // `resolve_wrapper_stride` all branches
        let mk_bcast = |in_s: Vec<Shape>, dims: Vec<usize>| {
            let mut b = mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![1],
                2,
                in_s,
                Some(f23.clone()),
            );
            b.attrs.broadcast_dims = dims;
            b
        };
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(Vec::new(), vec![0]), &f23, 6),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![s23.clone()], vec![0, 1]), &f23, 6),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[0])], vec![0]),
                &f23,
                6
            ),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bundle(
                    TpuOpCode::Reshape,
                    vec![1],
                    2,
                    vec![f2.clone()],
                    Some(f23.clone())
                ),
                &f23,
                6
            ),
            None
        );
        assert!(resolve_wrapper_stride(&mk_bcast(vec![f1.clone()], Vec::new()), &f23, 6).is_some());
        assert!(
            resolve_wrapper_stride(&mk_bcast(vec![f23.clone()], vec![0, 1]), &f23, 6).is_some()
        );
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![f23.clone()], vec![1, 0]), &f23, 6),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![f2.clone()], vec![0]),
                &mk_shape(ElementType::F32, &[2, 2, 2]),
                8
            ),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 0),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 99),
            None
        );
        // Row & col broadcasts (1D and 2D `[R, 1]` / `[1, C]`, plus mismatches)
        assert!(resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![0]), &f23, 6).is_some());
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![f3], vec![0]), &f23, 6),
            None
        );
        assert!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 1])], vec![0, 1]),
                &f23,
                6
            )
            .is_some()
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 1])], vec![1, 0]),
                &f23,
                6
            ),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[4, 1])], vec![0, 1]),
                &f23,
                6
            ),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[2, 2])], vec![0, 1]),
                &f23,
                6
            ),
            None
        );
        assert!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 3])], vec![0, 1]),
                &f23,
                6
            )
            .is_some()
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 2])], vec![0, 1]),
                &f23,
                6
            ),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(&mk_bcast(vec![f2.clone()], vec![1]), &f23, 6),
            None
        );
        assert_eq!(
            resolve_wrapper_stride(
                &mk_bcast(vec![mk_shape(ElementType::F32, &[1, 3])], vec![1, 0]),
                &f23,
                6
            ),
            None
        );

        // 2. End-to-end bundle sequence exercising:
        //    - root rejections (`reduce_dims`, `sub_computations`, `output_shape: None`, `S32`, `root_elems == 0`)
        //    - `InputReduction` (`ReduceSumF32` -> chained wrappers `Identity -> Reshape` -> `AddF32(scalar [1])` -> internal `Reshape` -> `NegF32`)
        //    - `prod_idx >= m_idx` out-of-order rejection & multi-user rejection
        //    - `DotGeneralF32` epilogue rejections (`dot_idx >= root_idx`, already has `fused_dag`, 3 operands, bad shape, 2 consumers, `others_ready == false`)
        //    - `DotGeneralF32` epilogue success where extra input IS defined by an earlier bundle (`def_i < dot_idx`)!
        let mut seq = Vec::new();
        // Rejected roots
        let mut r_red = mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            500,
            vec![f23.clone()],
            Some(f23.clone()),
        );
        r_red.attrs.reduce_dims = vec![0];
        seq.push(r_red);
        let mut r_sub = mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            501,
            vec![f23.clone()],
            Some(f23.clone()),
        );
        r_sub.attrs.sub_computations = vec![Vec::new()];
        seq.push(r_sub);
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            502,
            vec![f23.clone()],
            None,
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            503,
            vec![s23.clone()],
            Some(s23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![0],
            504,
            vec![mk_shape(ElementType::F32, &[0])],
            Some(mk_shape(ElementType::F32, &[0])),
        ));

        // InputReduction + chained external wrappers + direct scalar [1] input + internal wrapper + out-of-order operand
        seq.push(mk_bundle(
            TpuOpCode::ReduceSumF32,
            vec![1],
            10,
            vec![mk_shape(ElementType::F32, &[2, 3, 4])],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::Identity,
            vec![10],
            11,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::Reshape,
            vec![11],
            12,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        // Direct runtime scalar `[1]` (not in `const_f32_bits`) + out-of-order slot `15` (defined AFTER slot 13!)
        seq.push(mk_bundle(
            TpuOpCode::AddF32,
            vec![12, 2],
            13,
            vec![f23.clone(), f1],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::Reshape,
            vec![13],
            14,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::AddF32,
            vec![14, 16],
            15,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![1],
            16,
            vec![f23.clone()],
            Some(f23.clone()),
        ));

        // Dot epilogue cases:
        // Case A: extra bias bundle defined BEFORE dot -> `def_i < dot_idx` is TRUE!
        seq.push(mk_bundle(
            TpuOpCode::Abs,
            vec![1],
            20,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            21,
            vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::AddF32,
            vec![21, 20],
            22,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));

        // Case B: extra bias bundle defined AFTER dot -> `def_i < dot_idx` is FALSE!
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            30,
            vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::Abs,
            vec![1],
            31,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::AddF32,
            vec![30, 31],
            32,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));

        // Case C: dot with 2 consumers (`!sole_consumer`), dot with 3 operands, dot with `fused_dag` already set,
        // dot with bad output_shape, and dot placed AFTER consumer (`dot_idx >= root_idx`)
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            40,
            vec![mk_shape(ElementType::F32, &[2, 2]), f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![40],
            41,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::ExpF32,
            vec![40],
            42,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        let mut dot_3op = mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4, 5],
            43,
            vec![f23.clone(), f23.clone(), f23.clone()],
            Some(f23.clone()),
        );
        seq.push(dot_3op.clone());
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![43],
            44,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        dot_3op.operand_slots = vec![3, 4];
        dot_3op.output_slot = 45;
        dot_3op.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(99),
            output_elems: 6,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: Vec::new(),
            ops: Vec::new(),
        });
        seq.push(dot_3op);
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![45],
            46,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            47,
            vec![f23.clone(), f23.clone()],
            Some(s23),
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![47],
            48,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            49,
            vec![f23.clone(), f23.clone()],
            Some(f2),
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![49],
            50,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            53,
            vec![f23.clone(), f23.clone()],
            None,
        ));
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![53],
            54,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        // Consumer BEFORE dot (`dot_idx >= root_idx`)
        seq.push(mk_bundle(
            TpuOpCode::NegF32,
            vec![52],
            51,
            vec![f23.clone()],
            Some(f23.clone()),
        ));
        seq.push(mk_bundle(
            TpuOpCode::DotGeneralF32,
            vec![3, 4],
            52,
            vec![f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));

        let fused = fuse_elementwise_dags_in_bundles(
            &mut seq,
            &[15, 16, 22, 32, 41, 42, 44, 46, 48, 50, 51, 52, 54],
        );
        assert!(fused >= 2);
        assert!(seq.iter().any(|b| {
            b.output_slot == 15
                && b.attrs.fused_dag.as_ref().map(|d| d.kind) == Some(FusionKind::InputReduction)
        }));
        assert!(seq.iter().any(|b| {
            b.output_slot == 22
                && b.opcode == TpuOpCode::DotGeneralF32
                && b.attrs.fused_dag.as_ref().map(|d| d.kind) == Some(FusionKind::OutputDotEpilogue)
        }));

        // 3. `MAX_DAG_MICRO_OPS` cap (62 chained unary ops) & `CompareEq` absorbed into `Select`
        let mut long_chain = Vec::new();
        long_chain.push(mk_bundle(
            TpuOpCode::CompareEq,
            vec![0, 1],
            100,
            vec![f23.clone(), f23.clone()],
            Some(p23.clone()),
        ));
        long_chain.push(mk_bundle(
            TpuOpCode::Select,
            vec![100, 0, 1],
            101,
            vec![p23, f23.clone(), f23.clone()],
            Some(f23.clone()),
        ));
        for step in 0..62_usize {
            long_chain.push(mk_bundle(
                TpuOpCode::NegF32,
                vec![101 + step],
                102 + step,
                vec![f23.clone()],
                Some(f23.clone()),
            ));
        }
        let long_fused = fuse_elementwise_dags_in_bundles(&mut long_chain, &[163]);
        assert!(long_fused >= 2);

        // 4. `collect_all_read_slots` (control flow attrs) & `prune_transitive_bypassed_bundles` edge cases
        let mut cf_b = mk_bundle(TpuOpCode::While, vec![1], 2, Vec::new(), None);
        cf_b.attrs.while_cond_slot = Some(3);
        cf_b.attrs.while_body_slots = vec![4];
        cf_b.attrs.branch_output_slots = vec![vec![5]];
        cf_b.attrs.sub_computations = vec![vec![mk_bundle(
            TpuOpCode::NegF32,
            vec![6],
            7,
            Vec::new(),
            None,
        )]];
        let mut reads = BTreeSet::new();
        collect_all_read_slots(&cf_b, &mut reads);
        assert!(
            reads.contains(&3) && reads.contains(&4) && reads.contains(&5) && reads.contains(&6)
        );

        let mut prune_vec = vec![cf_b];
        let mut seeds = BTreeSet::new();
        seeds.insert(2);
        seeds.insert(8);
        seeds.insert(9);
        // Empty output_slots & len <= 1 early return
        prune_transitive_bypassed_bundles(&mut prune_vec, &[], &seeds);
        prune_transitive_bypassed_bundles(&mut prune_vec, &[99], &seeds);
        assert_eq!(prune_vec.len(), 1);
        // Side-effecting bundle + extra_output_shapes bundle + droppable bundle draining down to 1
        let mut extra_b = mk_bundle(TpuOpCode::NegF32, vec![1], 8, Vec::new(), None);
        extra_b.attrs.extra_output_shapes = vec![f23.clone()];
        let drop_b = mk_bundle(TpuOpCode::NegF32, vec![1], 9, Vec::new(), Some(f23));
        let mut two_droppable = vec![
            mk_bundle(TpuOpCode::NegF32, vec![1], 8, Vec::new(), None),
            drop_b.clone(),
        ];
        prune_transitive_bypassed_bundles(&mut two_droppable, &[99], &seeds);
        assert_eq!(two_droppable.len(), 1);
        prune_vec.push(extra_b);
        prune_vec.push(drop_b);
        prune_transitive_bypassed_bundles(&mut prune_vec, &[99], &seeds);
        assert_eq!(prune_vec.len(), 2);

        // 5. `OutputDotEpilogue` 1-op epilogue, out-of-order `dot_idx >= root_idx`, and bundle-defined `other_s` before vs after `dot_idx`
        let f4 = mk_shape(ElementType::F32, &[2, 2]);
        let mut one_op_ep = vec![
            mk_bundle(
                TpuOpCode::NegF32,
                vec![0],
                10,
                vec![f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![1, 2],
                11,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![11, 10],
                12,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
        ];
        assert_eq!(fuse_elementwise_dags_in_bundles(&mut one_op_ep, &[12]), 1);

        // True single-micro-op `OutputDotEpilogue` (`micro_ops.len() == 1 < 2 && dot_epilogue_target.is_some()`)
        let mut single_micro_op_ep = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![1, 2],
                11,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![11, 0],
                12,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
        ];
        assert_eq!(
            fuse_elementwise_dags_in_bundles(&mut single_micro_op_ep, &[12]),
            1
        );

        // Bundle-defined `other_s` (`Slice` slot 21) placed AFTER `DotGeneralF32` (`def_i = 1 >= dot_idx = 0` -> `others_ready == false`)
        let mut late_other = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![1, 2],
                20,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::Slice,
                vec![0],
                21,
                vec![f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![20, 21],
                22,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
        ];
        assert_eq!(fuse_elementwise_dags_in_bundles(&mut late_other, &[22]), 0);

        // Out-of-order `dot_idx >= root_idx` (`AddF32` at index 0 reading slot 31 defined by `DotGeneralF32` at index 1)
        let mut out_of_order_dot = vec![
            mk_bundle(
                TpuOpCode::AddF32,
                vec![31, 0],
                32,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![1, 2],
                31,
                vec![f4.clone(), f4.clone()],
                Some(f4.clone()),
            ),
        ];
        assert_eq!(
            fuse_elementwise_dags_in_bundles(&mut out_of_order_dot, &[32]),
            0
        );

        // Cover `simplify_algebraic_basis_and_linalg_bundles` 1D iota `Reshape`/`Convert` & `Add(iota_1d, 0)` / `Add(0, iota_1d)`,
        // `fuse_fp8_converts_and_sliced_diagonal_dots` (`DotGeneralF32 -> DiagonalExtract -> Slice`, unsliced `DiagonalExtract`,
        // `allow_sliced_diagonal_elision = false`, `V6e` vs `V4`), `promote_bf16_fma_to_f32_in_bundles` (`rhs` `Mul` + shared leaf),
        // and `Pred` constant / logic absorption in `fuse_elementwise_dags_in_bundles`:
        let i32_4 = mk_shape(ElementType::S32, &[4]);
        let i32_4x1 = mk_shape(ElementType::S32, &[4, 1]);
        let f32_4x4 = mk_shape(ElementType::F32, &[4, 4]);
        let f8_4x4 = mk_shape(ElementType::F8E4M3Fn, &[4, 4]);
        let bf16_4 = mk_shape(ElementType::Bf16, &[4]);
        let bf16_4x4 = mk_shape(ElementType::Bf16, &[4, 4]);
        let pred_4 = mk_shape(ElementType::Pred, &[4]);

        // 1. 1D iota propagation through `Convert`, `Add(iota, 0)`, `Add(0, iota)` -> `Concatenate` -> `Gather` (`DiagonalExtract`)
        let mut iota_1d_diag = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: vec![0_u8; 16],
                    output_shape: Some(i32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Iota,
                operand_slots: Vec::new(),
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    iota_dim: 0,
                    output_shape: Some(i32_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::Convert,
                vec![2],
                3,
                vec![i32_4.clone()],
                Some(i32_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddS32,
                vec![3, 1],
                4,
                vec![i32_4.clone(), i32_4.clone()],
                Some(i32_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddS32,
                vec![1, 4],
                5,
                vec![i32_4.clone(), i32_4.clone()],
                Some(i32_4),
            ),
            mk_bundle(TpuOpCode::Reshape, vec![5], 6, Vec::new(), Some(i32_4x1)),
        ];
        let _ = simplify_algebraic_basis_and_linalg_bundles(&mut iota_1d_diag, &[6]);

        // 2. `fuse_fp8_converts_and_sliced_diagonal_dots`: sliced (`Dot -> DiagonalExtract -> Slice`) & unsliced (`Dot -> DiagonalExtract`)
        let mut diag_slice_bundles = vec![
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                10,
                vec![bf16_4x4.clone()],
                Some(f8_4x4.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![1],
                11,
                vec![bf16_4x4],
                Some(f8_4x4.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![10, 11],
                12,
                vec![f8_4x4.clone(), f8_4x4],
                Some(f32_4x4.clone()),
            ),
            mk_bundle(
                TpuOpCode::DiagonalExtract,
                vec![12],
                13,
                vec![f32_4x4.clone()],
                Some(f4.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![13],
                output_slot: 14,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f4.clone()],
                    output_shape: Some(f4.clone()),
                    slice_starts: vec![0],
                    slice_limits: vec![2],
                    slice_strides: vec![1],
                    ..InstructionAttrs::default()
                },
            },
            // Second independent `Dot -> DiagonalExtract` without `Slice`
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![2, 3],
                15,
                vec![f32_4x4.clone(), f32_4x4.clone()],
                Some(f32_4x4),
            ),
            mk_bundle(
                TpuOpCode::DiagonalExtract,
                vec![15],
                16,
                Vec::new(),
                None, // exercises `output_shape == None` (`map_or(max_d, ...)`)
            ),
        ];
        // Also test `allow_sliced_diagonal_elision = false` on a clone first (`588:8 F`)
        let mut no_elide_clone = diag_slice_bundles.clone();
        assert!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut no_elide_clone,
                &[14, 16],
                false,
                TpuGeneration::V4,
            ) >= 2
        );
        assert!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut diag_slice_bundles,
                &[14, 16],
                true,
                TpuGeneration::V6e,
            ) >= 4
        );
        assert!(
            diag_slice_bundles
                .iter()
                .any(|b| b.opcode == TpuOpCode::SlicedDiagonalDot)
        );

        // 3. `promote_bf16_fma_to_f32_in_bundles`: `Add(c_bf16, Mul(a_bf16, a_bf16)) -> Convert(F32)` (`mul_is_lhs == false` + shared leaf `a_bf16`)
        let mut bf16_fma_rhs = vec![
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0, 0],
                10,
                vec![bf16_4.clone(), bf16_4.clone()],
                Some(bf16_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::SubF32,
                vec![1, 10],
                11,
                vec![bf16_4.clone(), bf16_4.clone()],
                Some(bf16_4),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![11],
                12,
                Vec::new(),
                Some(f4.clone()),
            ),
        ];
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut bf16_fma_rhs,
                &[12],
                false,
                TpuGeneration::V5e,
            ),
            1
        );

        // 4. `Pred` constant (`true` & `false`) + `Pred` logic (`And`) + `F32 -> Pred` (`CompareLt`) absorbed into `Select` DAG
        let mut pred_dag = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: vec![1, 1, 1, 1],
                    output_shape: Some(pred_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: vec![0, 0, 0, 0],
                    output_shape: Some(pred_4.clone()),
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![10],
                12,
                vec![pred_4.clone()],
                Some(pred_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::CompareLt,
                vec![0, 1],
                13,
                vec![f4.clone(), f4.clone()],
                Some(pred_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::Or,
                vec![13, 11],
                14,
                vec![pred_4.clone(), pred_4.clone()],
                Some(pred_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::And,
                vec![14, 12],
                15,
                vec![pred_4.clone(), pred_4.clone()],
                Some(pred_4.clone()),
            ),
            mk_bundle(
                TpuOpCode::Select,
                vec![15, 0, 1],
                16,
                vec![pred_4, f4.clone(), f4.clone()],
                Some(f4),
            ),
        ];
        assert!(fuse_elementwise_dags_in_bundles(&mut pred_dag, &[16]) >= 1);

        // Exercise remaining negative guards across `fuse_fp8_converts_and_sliced_diagonal_dots`,
        // `collect_bf16_fma_candidates`, and `can_absorb_producer_into_dag` (`Pred` non-logic/bad-shape):
        let f4_2 = mk_shape(ElementType::F32, &[4]);
        let p4_2 = mk_shape(ElementType::Pred, &[4]);
        let bf4_2 = mk_shape(ElementType::Bf16, &[4]);
        let fp8_22 = mk_shape(ElementType::F8E4M3Fn, &[2, 2]);
        let bf_22 = mk_shape(ElementType::Bf16, &[2, 2]);
        let f_22 = mk_shape(ElementType::F32, &[2, 2]);
        let f_32 = mk_shape(ElementType::F32, &[3, 2]);
        let f_02 = mk_shape(ElementType::F32, &[0, 2]);
        let f_20 = mk_shape(ElementType::F32, &[2, 0]);
        let mut neg_fp8_diag = vec![
            // Convert guards: 2 operands (`536 F`), 2 consumers (`537 F`), empty input_shapes (`543 F`), valid fp8 convert (slot 13)
            mk_bundle(
                TpuOpCode::Convert,
                vec![0, 1],
                10,
                vec![bf_22.clone()],
                Some(fp8_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                11,
                vec![bf_22.clone()],
                Some(fp8_22.clone()),
            ),
            mk_bundle(TpuOpCode::NegF32, vec![11], 90, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![11], 91, Vec::new(), None),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                12,
                Vec::new(),
                Some(fp8_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                13,
                vec![bf_22.clone()],
                Some(fp8_22.clone()),
            ),
            // DotGeneralF32 guards with `fp8_convert_sources` non-empty: 1 operand (`554 F`), 1 input_shape (`555 F`)
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![13],
                14,
                vec![fp8_22.clone(), fp8_22.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![13, 1],
                15,
                vec![fp8_22],
                Some(f_22.clone()),
            ),
            // Rank-2 dot guards (`604..622`) + DiagonalExtract empty operands (`647 F`) + Slice guards (`664..689`)
            {
                let mut d = mk_bundle(
                    TpuOpCode::DotGeneralF32,
                    vec![0, 1],
                    20,
                    vec![f_22.clone(), f_22.clone()],
                    Some(f_22.clone()),
                );
                d.attrs.dot_rhs_batch_dims = vec![0];
                d
            },
            {
                let mut d = mk_bundle(
                    TpuOpCode::DotGeneralF32,
                    vec![0, 1],
                    21,
                    vec![f_22.clone(), f_22.clone()],
                    Some(f_22.clone()),
                );
                d.attrs.dot_lhs_contracting_dims = vec![0];
                d
            },
            {
                let mut d = mk_bundle(
                    TpuOpCode::DotGeneralF32,
                    vec![0, 1],
                    22,
                    vec![f_22.clone(), f_22.clone()],
                    Some(f_22.clone()),
                );
                d.attrs.dot_lhs_contracting_dims = vec![1];
                d.attrs.dot_rhs_contracting_dims = vec![1];
                d
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                23,
                vec![f4_2.clone(), f_22.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                24,
                vec![f_22.clone(), f4_2.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                25,
                vec![f_22.clone(), f_22.clone()],
                Some(bf_22),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                26,
                vec![f_02, f_22.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                27,
                vec![f_22.clone(), f_20.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                28,
                vec![f_20, f_22.clone()],
                Some(f_22.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                29,
                vec![f_22.clone(), f_32],
                Some(f_22.clone()),
            ),
            // Single-use consumers for 20..29 so `use_counts == Some(&1)` is reached!
            mk_bundle(TpuOpCode::NegF32, vec![20], 120, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![21], 121, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![22], 122, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![23], 123, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![24], 124, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![25], 125, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![26], 126, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![27], 127, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![28], 128, Vec::new(), None),
            mk_bundle(TpuOpCode::NegF32, vec![29], 129, Vec::new(), None),
            // Empty-operand DiagonalExtract (`647 F`)
            mk_bundle(TpuOpCode::DiagonalExtract, Vec::new(), 30, Vec::new(), None),
            // Valid dot -> DiagonalExtract -> empty Slice (`lim == st`, `689 F -> 692`) + multi-use/live-out Slice guards (`664..669`)
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                31,
                vec![f_22.clone(), f_22.clone()],
                Some(f_22),
            ),
            mk_bundle(TpuOpCode::DiagonalExtract, vec![31], 32, Vec::new(), None),
            {
                let mut sl0 = mk_bundle(TpuOpCode::Slice, vec![32], 33, Vec::new(), None);
                sl0.attrs.slice_starts = vec![1];
                sl0.attrs.slice_limits = vec![1];
                sl0
            },
            mk_bundle(TpuOpCode::Slice, vec![0, 1], 34, Vec::new(), None),
            {
                let mut sl_bad_lim = mk_bundle(TpuOpCode::Slice, vec![0], 35, Vec::new(), None);
                sl_bad_lim.attrs.slice_starts = vec![0];
                sl_bad_lim
            },
            {
                let mut sl_live_diag = mk_bundle(TpuOpCode::Slice, vec![36], 37, Vec::new(), None);
                sl_live_diag.attrs.slice_starts = vec![0];
                sl_live_diag.attrs.slice_limits = vec![1];
                sl_live_diag
            },
        ];
        let _ = fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut neg_fp8_diag,
            &[33, 36, 37, 90, 91],
            true,
            TpuGeneration::V5e,
        );

        // `collect_bf16_fma_candidates` negative guards (`798..845`)
        let mut fma_guards = vec![
            // 2-operand Convert (`798 T`)
            mk_bundle(
                TpuOpCode::Convert,
                vec![0, 1],
                10,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            // External param `add_slot` (`811 F`)
            mk_bundle(
                TpuOpCode::Convert,
                vec![99],
                11,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            // Multi-use `add_slot` (`808 T1`) and live-out `add_slot` (`808 T2`)
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                12,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![12],
                13,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(TpuOpCode::NegF32, vec![12], 14, Vec::new(), None),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                15,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![15],
                16,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            // `add_idx >= conv_idx` (`814 T1`)
            mk_bundle(
                TpuOpCode::Convert,
                vec![18],
                17,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                18,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            // Non-Add/Sub (`820 T`), 1-op Add (`821 T`), F32 Add (`822 T`)
            mk_bundle(
                TpuOpCode::NegF32,
                vec![0],
                19,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![19],
                20,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0],
                21,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![21],
                22,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                23,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![23],
                24,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            // `cand_s` guards (`833..845`): multi-use mul, live-out mul, `m_idx > add_idx`, non-Mul, 1-op Mul, F32 Mul
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0, 1],
                30,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(TpuOpCode::NegF32, vec![30], 31, Vec::new(), None),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0, 1],
                32,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![30, 32],
                33,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![33],
                34,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![36, 0],
                35,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0, 1],
                36,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![35],
                37,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::NegF32,
                vec![0],
                38,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0],
                39,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![38, 39],
                40,
                Vec::new(),
                Some(bf4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![40],
                41,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![0, 1],
                42,
                Vec::new(),
                Some(f4_2.clone()),
            ),
            mk_bundle(TpuOpCode::AddF32, vec![42, 0], 43, Vec::new(), Some(bf4_2)),
            mk_bundle(
                TpuOpCode::Convert,
                vec![43],
                44,
                Vec::new(),
                Some(f4_2.clone()),
            ),
        ];
        let _ = promote_bf16_fma_to_f32_in_bundles(&mut fma_guards, &[15, 32, 34, 37, 41, 44]);

        // `Pred` producer with unknown operand shapes (`1597 F`) and non-cmp/non-logic `Pred` producer (`1601 F -> 1609`)
        let mut pred_bad = vec![
            mk_bundle(
                TpuOpCode::CompareLt,
                vec![0, 1],
                10,
                Vec::new(),
                Some(p4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                11,
                vec![f4_2.clone()],
                Some(p4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Select,
                vec![10, 0, 1],
                12,
                vec![p4_2.clone(), f4_2.clone(), f4_2.clone()],
                Some(f4_2.clone()),
            ),
            mk_bundle(
                TpuOpCode::Select,
                vec![11, 12, 1],
                13,
                vec![p4_2, f4_2.clone(), f4_2.clone()],
                Some(f4_2),
            ),
        ];
        let _ = fuse_elementwise_dags_in_bundles(&mut pred_bad, &[13]);

        // Cover `fp8_convert_sources` missing `input_shapes` (`543 F`) and malformed `DotGeneralF32`
        // operand/shape arity (`553 F`, `554 F`).
        let fp8_sh = Shape {
            element_type: ElementType::F8E4M3Fn,
            dims: vec![4, 4],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        let f32_4x4 = Shape {
            element_type: ElementType::F32,
            dims: vec![4, 4],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        let mut fp8_edges = vec![
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                10,
                Vec::new(),
                Some(fp8_sh.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                11,
                vec![f32_4x4.clone()],
                Some(fp8_sh.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![10],
                12,
                vec![fp8_sh.clone()],
                Some(f32_4x4.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![11, 1],
                13,
                vec![fp8_sh],
                Some(f32_4x4),
            ),
        ];
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut fp8_edges,
                &[12, 13],
                false,
                TpuGeneration::V5e,
            ),
            0
        );

        // Cover `pushdown_rank2_dot_prefix_slices` across 2-layer Megatron TP (`d1 + fused_dag -> FusedElementwise -> Convert -> d2 -> AllReduce -> ShardToFull -> Slice`)
        // plus single-layer `d2 -> Slice`, guard rejections, and `< 2` early return:
        assert_eq!(pushdown_rank2_dot_prefix_slices(&mut Vec::new(), &[]), 0);
        let bf16_64x32 = make_rank2_shape(ElementType::Bf16, 64, 32);
        let bf16_32x16 = make_rank2_shape(ElementType::Bf16, 32, 16);
        let bf16_64x16 = make_rank2_shape(ElementType::Bf16, 64, 16);
        let bf16_16x64 = make_rank2_shape(ElementType::Bf16, 16, 64);
        let f32_64x16 = make_rank2_shape(ElementType::F32, 64, 16);
        let f32_64x64 = make_rank2_shape(ElementType::F32, 64, 64);
        let f32_8x8 = make_rank2_shape(ElementType::F32, 8, 8);
        let dummy_dag = FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(1),
            output_elems: 64 * 16,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: vec![FusedExternalInputStride::contiguous(64 * 16)],
            ops: Vec::new(),
        };
        let mut tp_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_64x32.clone(), bf16_32x16],
                    output_shape: Some(f32_64x16.clone()),
                    fused_dag: Some(dummy_dag.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::FusedElementwise,
                operand_slots: vec![10],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x16.clone()],
                    output_shape: Some(f32_64x16.clone()),
                    fused_dag: Some(dummy_dag.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![11],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x16],
                    output_shape: Some(bf16_64x16.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![12, 2],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_64x16.clone(), bf16_16x64.clone()],
                    output_shape: Some(f32_64x64.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![13],
                output_slot: 14,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x64.clone()],
                    output_shape: Some(f32_64x64.clone()),
                    custom_call_target: String::from("sum"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![14],
                output_slot: 15,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: Vec::new(),
                    output_shape: Some(f32_64x64.clone()),
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![15],
                output_slot: 16,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x64.clone()],
                    output_shape: Some(f32_64x64.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![16],
                output_slot: 17,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x64.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    slice_starts: vec![0, 0],
                    slice_limits: vec![8, 8],
                    slice_strides: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            },
            // Single-layer `DotGeneralF32 -> Slice` (`upstream_d1 == None`, empty `slice_strides`, `c_lim == n`)
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![3, 2],
                output_slot: 18,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_64x16.clone(), bf16_16x64.clone()],
                    output_shape: Some(f32_64x64.clone()),
                    dot_lhs_contracting_dims: vec![1],
                    dot_rhs_contracting_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![18],
                output_slot: 19,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x64.clone()],
                    output_shape: Some(make_rank2_shape(ElementType::F32, 8, 64)),
                    slice_starts: vec![0, 0],
                    slice_limits: vec![8, 64],
                    ..InstructionAttrs::default()
                },
            },
            // `r_lim == m && c_lim < n` + rejected slices (stride != 1, full extent, external slot, 3D shape, batch dot, d2 with fused_dag)
            TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![3, 2],
                output_slot: 20,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_64x16, bf16_16x64],
                    output_shape: Some(f32_64x64.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 11,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![20],
                output_slot: 21,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_64x64.clone()],
                    output_shape: Some(make_rank2_shape(ElementType::F32, 64, 8)),
                    slice_starts: vec![0, 0],
                    slice_limits: vec![64, 8],
                    slice_strides: vec![1, 1],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 12,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![99],
                output_slot: 22,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 13,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0],
                output_slot: 23,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![0, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 14,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 24,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![bf16_64x32, f32_8x8.clone()],
                    output_shape: Some(f32_64x64),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 15,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![24],
                output_slot: 25,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 16,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 0],
                output_slot: 26,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone(), f32_8x8.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    fused_dag: Some(dummy_dag.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 17,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![26],
                output_slot: 27,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![8, 8],
                    ..InstructionAttrs::default()
                },
            },
        ];
        let rank1_sh = Shape {
            element_type: ElementType::F32,
            dims: vec![8],
            dynamic_dims: vec![false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(1),
        };
        assert_eq!(
            canonical_rank2_dot_dims(&mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                1,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            )),
            None
        );
        assert_eq!(
            canonical_rank2_dot_dims(&TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![rank1_sh.clone(), f32_8x8.clone()],
                    output_shape: Some(rank1_sh.clone()),
                    ..InstructionAttrs::default()
                },
            }),
            None
        );
        assert_eq!(
            canonical_rank2_dot_dims(&TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone(), rank1_sh.clone()],
                    output_shape: Some(rank1_sh.clone()),
                    ..InstructionAttrs::default()
                },
            }),
            None
        );
        assert_eq!(
            canonical_rank2_dot_dims(&TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone(), f32_8x8.clone()],
                    output_shape: Some(rank1_sh),
                    ..InstructionAttrs::default()
                },
            }),
            None
        );
        for bad_attrs in [
            InstructionAttrs {
                dot_lhs_batch_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                dot_rhs_batch_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                dot_lhs_contracting_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                dot_rhs_contracting_dims: vec![1],
                ..InstructionAttrs::default()
            },
            InstructionAttrs::default(),
            InstructionAttrs {
                input_shapes: vec![f32_8x8.clone()],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![f32_8x8.clone(), f32_8x8],
                ..InstructionAttrs::default()
            },
        ] {
            assert_eq!(
                canonical_rank2_dot_dims(&TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::DotGeneralF32,
                    operand_slots: vec![0, 1],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: bad_attrs,
                }),
                None
            );
        }
        assert_eq!(
            pushdown_rank2_dot_prefix_slices(&mut tp_bundles, &[17, 19, 21, 22, 23, 25, 27]),
            3
        );

        // Exhaustive guard & passthrough branch coverage for `canonical_rank2_dot_dims` and
        // `pushdown_rank2_dot_prefix_slices`
        let f32_8x8 = make_rank2_shape(ElementType::F32, 8, 8);
        let f32_8x4 = make_rank2_shape(ElementType::F32, 8, 4);
        let f32_4x8 = make_rank2_shape(ElementType::F32, 4, 8);
        let f32_0x8 = make_rank2_shape(ElementType::F32, 0, 8);
        let f32_8x0 = make_rank2_shape(ElementType::F32, 8, 0);
        let f32_0x0 = make_rank2_shape(ElementType::F32, 0, 0);
        assert_eq!(
            canonical_rank2_dot_dims(&mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1, 2],
                3,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            )),
            None
        );
        for (l_bad, r_bad) in [
            (f32_0x8.clone(), f32_8x8.clone()),
            (f32_8x8.clone(), f32_8x0.clone()),
            (f32_8x0.clone(), f32_0x8),
            (f32_8x0, f32_0x0),
            (f32_8x4.clone(), f32_8x8.clone()),
        ] {
            assert_eq!(
                canonical_rank2_dot_dims(&mk_bundle(
                    TpuOpCode::DotGeneralF32,
                    vec![0, 1],
                    2,
                    vec![l_bad, r_bad],
                    Some(f32_8x8.clone()),
                )),
                None
            );
        }

        let mut edge_bundles = vec![
            // 0: Slice with 2 operands (`operand_slots.len() != 1`), limits len != 2, stride != 1
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0, 1],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![0],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    slice_strides: vec![2, 1],
                    ..InstructionAttrs::default()
                },
            },
            // 3: Out-of-order slice referencing slot 14 defined AFTER it (`i < s_idx` false)
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![14],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                14,
                vec![f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            // 5: Passthroughs with mismatched shape, empty-target AllReduceSumF32, "max" AllReduceSumF32, and non-SPMD CustomCall
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                20,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            mk_bundle(
                TpuOpCode::Identity,
                vec![20],
                21,
                vec![f32_8x4.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![21],
                output_slot: 22,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                23,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            mk_bundle(
                TpuOpCode::AllReduceSumF32,
                vec![23],
                24,
                vec![f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![24],
                output_slot: 25,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 11,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![0],
                output_slot: 26,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    custom_call_target: String::from("max"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 12,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![26],
                output_slot: 27,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 13,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0],
                output_slot: 28,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    custom_call_target: String::from("OtherTarget"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 14,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![28],
                output_slot: 29,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            // Multi-use d2 (`use_counts == 2`) + `r_lim > m`, `c_lim > n`, `r_lim * c_lim == m * n`
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                30,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 16,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![30],
                output_slot: 31,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                32,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 18,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![32],
                output_slot: 33,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![9, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                34,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 20,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![34],
                output_slot: 35,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 9],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                36,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 22,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![36],
                output_slot: 37,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![8, 8],
                    ..InstructionAttrs::default()
                },
            },
            // 2-layer chain with non-unary producer (`AddF32` -> `break;`), mismatched `d1` (`k1 != k`), and out-of-order `u_idx > d2_idx`
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                40,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![40],
                41,
                vec![f32_8x8.clone()],
                Some(f32_8x4),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![41, 1],
                42,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 26,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![42],
                output_slot: 43,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 8],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                44,
                vec![f32_4x8.clone(), f32_8x8.clone()],
                Some(f32_4x8),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![44, 1],
                45,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 29,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![45],
                output_slot: 46,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![2, 8],
                    ..InstructionAttrs::default()
                },
            },
            // Out-of-order upstream producer `u_idx > d2_idx` (`48` defined after `47`)
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![48, 1],
                47,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                48,
                vec![f32_8x8.clone()],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 32,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![47],
                output_slot: 49,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 8],
                    ..InstructionAttrs::default()
                },
            },
            // Passthrough Convert -> FusedElementwise -> CustomCall("Sharding") -> CustomCall("SPMDFullToShardShape") -> Slice
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                50,
                vec![f32_8x8.clone(), f32_8x8.clone()],
                Some(make_rank2_shape(ElementType::Bf16, 8, 8)),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![50],
                51,
                vec![make_rank2_shape(ElementType::Bf16, 8, 8)],
                Some(f32_8x8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 35,
                opcode: TpuOpCode::FusedElementwise,
                operand_slots: vec![51],
                output_slot: 52,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    fused_dag: Some(dummy_dag),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 36,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![52],
                output_slot: 53,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone()],
                    output_shape: Some(f32_8x8.clone()),
                    custom_call_target: String::from("Sharding"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 37,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![53],
                output_slot: 54,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f32_8x8.clone()],
                    output_shape: Some(f32_8x8),
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 38,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![54],
                output_slot: 55,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            // Rank-1 Identity passthrough (`i_sh.dims.len() == 2` false)
            mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                56,
                vec![Shape {
                    element_type: ElementType::F32,
                    dims: vec![8],
                    dynamic_dims: vec![false],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(1),
                }],
                Some(Shape {
                    element_type: ElementType::F32,
                    dims: vec![8],
                    dynamic_dims: vec![false],
                    layout: crate::types::MemoryLayout::default_tpu_tiled(1),
                }),
            ),
            TpuInstructionBundle {
                pc_offset: 40,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![56],
                output_slot: 57,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(
            pushdown_rank2_dot_prefix_slices(
                &mut edge_bundles,
                &[
                    10, 11, 12, 13, 22, 25, 27, 29, 30, 31, 33, 35, 37, 43, 46, 49, 55, 57
                ],
            ) >= 5
        );

        // Cover diamond GeLU-style `[M, K]` cone + scalar-splat `BroadcastInDim` + all cone rejection guards
        let f8 = make_rank2_shape(ElementType::Bf16, 8, 8);
        let f1 = Shape {
            element_type: ElementType::Bf16,
            dims: Vec::new(),
            dynamic_dims: Vec::new(),
            layout: crate::types::MemoryLayout::default_tpu_tiled(0),
        };
        let mut gelu_cone = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                10,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![10, 10],
                11,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![2],
                12,
                vec![f1.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![11, 12],
                13,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![10, 11],
                14,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                vec![14],
                15,
                vec![f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 19,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(f8.clone()),
                    constant_bytes: vec![0_u8; 8 * 8 * 2],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::AddF32,
                vec![15, 19],
                20,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::MulF32,
                vec![13, 20],
                16,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![16, 1],
                17,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![17],
                output_slot: 21,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![f8.clone()],
                    output_shape: Some(f8.clone()),
                    custom_call_target: String::from("megatron.out_proj_hardware_async_dma_ring"),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 10,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![21],
                output_slot: 18,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(pushdown_rank2_dot_prefix_slices(&mut gelu_cone, &[18]), 1);
        assert_eq!(
            gelu_cone
                .iter()
                .find(|b| b.output_slot == 19)
                .map_or(0, |b| b.attrs.constant_bytes.len()),
            4 * 8 * 2
        );
        let mut bad_const_cone = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                10,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(f1.clone()),
                    constant_bytes: vec![0_u8; 2],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::AddF32,
                vec![10, 11],
                12,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![12, 1],
                13,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![13],
                output_slot: 14,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            pushdown_rank2_dot_prefix_slices(&mut bad_const_cone, &[14]),
            1
        );
        let mut leak_cone = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                10,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                vec![10],
                11,
                vec![f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![11, 1],
                12,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![12],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                20,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                21,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::AddF32,
                vec![20, 21],
                22,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![22, 1],
                23,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![23],
                output_slot: 24,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![2],
                30,
                vec![f1.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![30, 1],
                31,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 11,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![31],
                output_slot: 32,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    slice_starts: vec![0, 0],
                    slice_limits: vec![4, 4],
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            pushdown_rank2_dot_prefix_slices(&mut leak_cone, &[11, 13, 24, 32]),
            3
        );
        for bad_mid in vec![
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![0, 1],
                10,
                vec![f1.clone()],
                Some(f8.clone()),
            ),
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![0],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    broadcast_dims: vec![0],
                    input_shapes: vec![f1.clone()],
                    output_shape: Some(f8.clone()),
                    ..InstructionAttrs::default()
                },
            },
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![0],
                10,
                vec![f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::BroadcastInDim,
                vec![0],
                10,
                vec![f1],
                Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
            ),
            mk_bundle(
                TpuOpCode::AllToAll,
                vec![0],
                10,
                vec![f8.clone()],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                Vec::new(),
                10,
                Vec::new(),
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                vec![0],
                10,
                vec![f8.clone()],
                Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                vec![0],
                10,
                Vec::new(),
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::TanhF32,
                vec![0],
                10,
                vec![make_rank2_shape(ElementType::Bf16, 4, 8)],
                Some(f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                10,
                vec![make_rank2_shape(ElementType::Bf16, 4, 8), f8.clone()],
                Some(make_rank2_shape(ElementType::Bf16, 4, 8)),
            ),
        ] {
            let d2_b = mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![10, 1],
                11,
                vec![f8.clone(), f8.clone()],
                Some(f8.clone()),
            );
            let stream = [bad_mid, d2_b];
            let mut defs = BTreeMap::new();
            defs.insert(10, 0);
            defs.insert(11, 1);
            let mut uses = BTreeMap::new();
            uses.insert(10, 1);
            uses.insert(11, 1);
            assert!(collect_upstream_rank2_dot_cone(&stream, &defs, &uses, 1, 10, 8, 8).is_none());
        }

        // End-to-end `#107` MLIR check: pretty-printed `stablehlo.custom_call @Sharding` + `BF16` GeLU cone
        let mlir_107 = br#"module @jit_tp_step attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
          func.func public @main(%arg0: tensor<64x1024xbf16> {mhlo.sharding = "{replicated}"}, %arg1: tensor<1024x4096xbf16> {mhlo.sharding = "{devices=[1,4]<=[4]}"}, %arg2: tensor<4096x1024xbf16> {mhlo.sharding = "{devices=[4,1]<=[4]}"}) -> tensor<4x4xf32> {
            %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<64x1024xbf16>, tensor<1024x4096xbf16>) -> tensor<64x4096xbf16>
            %1 = stablehlo.multiply %0, %0 : tensor<64x4096xbf16>
            %cst = stablehlo.constant dense<5.000000e-01> : tensor<bf16>
            %2 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<bf16>) -> tensor<64x4096xbf16>
            %3 = stablehlo.tanh %1 : tensor<64x4096xbf16>
            %4 = stablehlo.multiply %2, %3 : tensor<64x4096xbf16>
            %5 = stablehlo.multiply %0, %4 : tensor<64x4096xbf16>
            %6 = stablehlo.dot_general %5, %arg2, contracting_dims = [1] x [0] : (tensor<64x4096xbf16>, tensor<4096x1024xbf16>) -> tensor<64x1024xbf16>
            %7 = stablehlo.custom_call @Sharding(%6) {mhlo.sharding = "{replicated}"} : (tensor<64x1024xbf16>) -> tensor<64x1024xbf16>
            %8 = stablehlo.convert %7 : (tensor<64x1024xbf16>) -> tensor<64x1024xf32>
            %9 = stablehlo.slice %8 [0:4, 0:4] : (tensor<64x1024xf32>) -> tensor<4x4xf32>
            return %9 : tensor<4x4xf32>
          }
        }"#;
        let compiled_107 = CompiledProgram::compile("mlir", mlir_107, &[]);
        assert!(compiled_107.is_ok());
        if let Ok(prog_107) = compiled_107 {
            assert_eq!(prog_107.cost_analysis.transcendentals, 16_384.0);
        }

        // Verify Trillium `TpuGeneration::V6e` / `V7x` `promote_trillium_bf16_dot_convert_f32_in_bundles`
        // (`#49` `matmul_2d_f32_and_bf16` parity: `0.00e+00` on `v6e-4` and `v5p-8`)
        let mut single_b = vec![mk_bundle(
            TpuOpCode::Convert,
            vec![0],
            1,
            Vec::new(),
            Some(f8),
        )];
        assert_eq!(
            promote_trillium_bf16_dot_convert_f32_in_bundles(&mut single_b, &[1]),
            0
        );
        let bf8 = make_rank2_shape(ElementType::Bf16, 8, 8);
        let f32_8 = make_rank2_shape(ElementType::F32, 8, 8);
        let mut guard_bundles = vec![
            // Convert with != 1 operands
            mk_bundle(
                TpuOpCode::Convert,
                vec![0, 1],
                20,
                Vec::new(),
                Some(f32_8.clone()),
            ),
            // Convert whose output is not F32
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                21,
                Vec::new(),
                Some(bf8.clone()),
            ),
            // Convert before producer (`dot_idx > conv_idx`)
            mk_bundle(
                TpuOpCode::Convert,
                vec![23],
                22,
                Vec::new(),
                Some(f32_8.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                23,
                Vec::new(),
                Some(bf8.clone()),
            ),
            // Non-dot producer -> Convert(F32)
            mk_bundle(
                TpuOpCode::AddF32,
                vec![0, 1],
                24,
                Vec::new(),
                Some(bf8.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![24],
                25,
                Vec::new(),
                Some(f32_8.clone()),
            ),
            // Dot with `fused_dag.is_some()` -> Convert(F32)
            {
                let mut b = mk_bundle(
                    TpuOpCode::DotGeneralF32,
                    vec![0, 1],
                    26,
                    Vec::new(),
                    Some(bf8.clone()),
                );
                b.attrs.fused_dag = Some(FusedElementwiseDag {
                    kind: FusionKind::OutputDotEpilogue,
                    region_id: FusionRegionId(0),
                    output_elems: 64,
                    num_local_regs: 1,
                    output_reg: 0,
                    external_strides: Vec::new(),
                    ops: Vec::new(),
                });
                b
            },
            mk_bundle(
                TpuOpCode::Convert,
                vec![26],
                27,
                Vec::new(),
                Some(f32_8.clone()),
            ),
        ];
        assert_eq!(
            promote_trillium_bf16_dot_convert_f32_in_bundles(
                &mut guard_bundles,
                &[20, 21, 22, 25, 27],
            ),
            0
        );
        let mut v6_bundles = vec![
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![0, 1],
                10,
                vec![bf8.clone(), bf8.clone()],
                Some(bf8.clone()),
            ),
            mk_bundle(TpuOpCode::Convert, vec![10], 11, vec![bf8], Some(f32_8)),
        ];
        // Multi-use `dot_slot` (`output_slots = [10, 11]`) must NOT promote
        assert_eq!(
            promote_trillium_bf16_dot_convert_f32_in_bundles(&mut v6_bundles, &[10, 11]),
            0
        );
        // Single-use `dot_slot` (`output_slots = [11]`) on `V6e` MUST promote `Convert` -> `DotGeneralF32(F32)`
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut v6_bundles,
                &[11],
                true,
                TpuGeneration::V6e,
            ),
            1
        );
        assert_eq!(v6_bundles.len(), 1);
        assert_eq!(
            v6_bundles.first().map(|b| b.opcode),
            Some(TpuOpCode::DotGeneralF32)
        );
        assert_eq!(
            v6_bundles
                .first()
                .and_then(|b| b.attrs.output_shape.as_ref())
                .map(|s| s.element_type),
            Some(ElementType::F32)
        );

        // Verify 2-step `Convert(BF16 -> F8E4M3Fn) -> Convert(F8E4M3Fn -> BF16)` and 1-step
        // `Convert(F8E4M3Fn -> BF16)` producer fusion into `DotGeneralF32` (`#103` `llm_gemm_8192_fp8`)
        let mk_2x2 = |et: ElementType| Shape {
            element_type: et,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        let shape_bf = mk_2x2(ElementType::Bf16);
        let shape_f8 = mk_2x2(ElementType::F8E4M3Fn);
        let shape_f32 = mk_2x2(ElementType::F32);
        let mut two_step_fp8 = vec![
            mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                10,
                vec![shape_bf.clone()],
                Some(shape_f8.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![10],
                11,
                vec![shape_f8.clone()],
                Some(shape_bf.clone()),
            ),
            mk_bundle(
                TpuOpCode::Convert,
                vec![1],
                12,
                vec![shape_f8],
                Some(shape_bf.clone()),
            ),
            mk_bundle(
                TpuOpCode::DotGeneralF32,
                vec![11, 12],
                13,
                vec![shape_bf.clone(), shape_bf],
                Some(shape_f32),
            ),
        ];
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut two_step_fp8,
                &[13],
                true,
                TpuGeneration::V6e,
            ),
            2
        );
        assert_eq!(two_step_fp8.len(), 1);
        assert_eq!(
            two_step_fp8.first().map(|b| b.operand_slots.as_slice()),
            Some([0_usize, 1_usize].as_slice())
        );
        assert_eq!(
            two_step_fp8.first().map(|b| b.attrs.dot_fp8_quantize),
            Some(crate::compiler::opcode::DotFp8QuantizeOperands::LhsOnly)
        );
    }

    /// Exercises pre-quantized `F8E5M2 -> Bf16` `Convert` fusion on `DotGeneralF32` LHS and arity/shape guards.
    #[test]
    fn test_fp8_prequantized_lhs_convert_fusion_into_dot() {
        let mk_2x2 = |et: ElementType| Shape {
            element_type: et,
            dims: vec![2, 2],
            dynamic_dims: vec![false, false],
            layout: crate::types::MemoryLayout::default_tpu_tiled(2),
        };
        let shape_bf = mk_2x2(ElementType::Bf16);
        let shape_f8 = mk_2x2(ElementType::F8E5M2);
        let shape_f32 = mk_2x2(ElementType::F32);
        let mut bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![0],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![shape_f8],
                    output_shape: Some(shape_bf.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![2],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![2, 3],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![shape_bf.clone()],
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![10, 1],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![shape_bf.clone(), shape_bf],
                    output_shape: Some(shape_f32),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut bundles,
                &[11, 12, 13],
                false,
                TpuGeneration::V6e,
            ),
            1
        );
        assert_eq!(
            bundles.get(2).map(|b| b.operand_slots.as_slice()),
            Some([0_usize, 1_usize].as_slice())
        );
        assert_eq!(
            bundles.get(2).map(|b| b.attrs.dot_fp8_quantize),
            Some(crate::compiler::opcode::DotFp8QuantizeOperands::None)
        );
    }

    #[test]
    fn test_fuse_ironwood_mx_block_scaled_dot_general_and_vm_eval() {
        let mk_sh = |et: ElementType, dims: &[i64]| Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: crate::types::MemoryLayout::default_tpu_tiled(dims.len()),
        };

        // 1. Producer dequantize pattern (`Convert + BroadcastInDim + MulF32 -> DotGeneralF32`)
        let l_pay_sh = mk_sh(ElementType::F4E2M1Fn, &[2, 32]);
        let l_sc_sh = mk_sh(ElementType::F8E8M0Fnu, &[2, 1]);
        let l_f32_sh = mk_sh(ElementType::F32, &[2, 32]);
        let r_pay_sh = mk_sh(ElementType::F8E4M3Fn, &[32, 4]);
        let r_sc_sh = mk_sh(ElementType::F8E8M0Fnu, &[1, 4]);
        let r_f32_sh = mk_sh(ElementType::F32, &[32, 4]);
        let out_sh = mk_sh(ElementType::F32, &[2, 4]);

        let mut deq_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![0],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![l_pay_sh],
                    output_shape: Some(l_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![4],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![l_f32_sh.clone()],
                    output_shape: Some(l_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![1],
                output_slot: 6,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![l_sc_sh],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 1])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![6],
                output_slot: 7,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[2, 1])],
                    output_shape: Some(l_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![5, 7],
                output_slot: 8,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![l_f32_sh.clone(), l_f32_sh.clone()],
                    output_shape: Some(l_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 5,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![2],
                output_slot: 9,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![r_pay_sh],
                    output_shape: Some(r_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 6,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![3],
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![r_sc_sh],
                    output_shape: Some(mk_sh(ElementType::F32, &[1, 4])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 7,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![10],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[1, 4])],
                    output_shape: Some(r_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 8,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![11, 9],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![r_f32_sh.clone(), r_f32_sh.clone()],
                    output_shape: Some(r_f32_sh.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 9,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![8, 12],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![l_f32_sh, r_f32_sh],
                    output_shape: Some(out_sh),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            fuse_ironwood_mx_block_scaled_dot_general(&mut deq_bundles, &[13]),
            Ok(1)
        );
        assert_eq!(deq_bundles.len(), 1);
        let fused_b = deq_bundles
            .first()
            .cloned()
            .unwrap_or_else(|| TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: Vec::new(),
                output_slot: 0,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            });
        assert_eq!(fused_b.operand_slots, vec![0, 1, 2, 3]);
        let l_bytes = vec![0x22_u8; 32]; // 1.0 across [2, 32]
        let l_scales = vec![128_u8, 129_u8]; // 2.0, 4.0
        let r_bytes = vec![float8::F8E4M3::from_f32(1.5).to_bits(); 32 * 4];
        let r_scales = vec![127_u8; 4]; // 1.0
        let eval_bytes = SimulatedTpuHal::eval_bundle_with_attrs(
            &fused_b,
            ElementType::F32,
            &[&l_bytes, &l_scales, &r_bytes, &r_scales],
        );
        let eval_f32: &[f32] = bytemuck::cast_slice(&eval_bytes);
        assert_eq!(
            eval_f32,
            &[96.0_f32, 96.0, 96.0, 96.0, 192.0, 192.0, 192.0, 192.0]
        );

        // 2. Direct 4-operand `Block64IronwoodWide` + error cases (`K / block_size` mismatch, K mismatch, block mismatch, rank!=2)
        let mut direct64 = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F8E5M2, &[2, 64]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
                    mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                    mk_sh(ElementType::F8E8M0Fnu, &[1, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        }];
        assert_eq!(
            fuse_ironwood_mx_block_scaled_dot_general(&mut direct64, &[4]),
            Ok(1)
        );
        // Second call skips already-fused bundle cleanly (`Ok(0)`).
        assert_eq!(
            fuse_ironwood_mx_block_scaled_dot_general(&mut direct64, &[4]),
            Ok(0)
        );

        let mut bad_scale_len = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F4E2M1Fn, &[2, 64]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 3]), // wrong: neither 64/32=2 nor 64/64=1!
                    mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        }];
        assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_scale_len, &[4]).is_err());

        let mut bad_bsz_mismatch = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F4E2M1Fn, &[2, 64]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 2]), // block_size = 32
                    mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                    mk_sh(ElementType::F8E8M0Fnu, &[1, 2]), // block_size = 64
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        }];
        assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_bsz_mismatch, &[4]).is_err());

        let mut bad_k_mismatch = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F4E2M1Fn, &[2, 32]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
                    mk_sh(ElementType::F4E2M1Fn, &[64, 2]),
                    mk_sh(ElementType::F8E8M0Fnu, &[2, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        }];
        assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_k_mismatch, &[4]).is_err());

        let mut bad_rank = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0, 1, 2, 3],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![
                    mk_sh(ElementType::F32, &[2, 2, 32]),
                    mk_sh(ElementType::F32, &[2, 2, 1]),
                    mk_sh(ElementType::F8E4M3Fn, &[32, 2]),
                    mk_sh(ElementType::F8E8M0Fnu, &[1, 2]),
                ],
                output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                ..InstructionAttrs::default()
            },
        }];
        // Non-MX F32 lhs skips cleanly (`Ok(0)`).
        assert_eq!(
            fuse_ironwood_mx_block_scaled_dot_general(&mut bad_rank, &[4]),
            Ok(0)
        );
        if let Some(first_b) = bad_rank.first_mut()
            && let Some(sh0) = first_b.attrs.input_shapes.first_mut()
        {
            *sh0 = mk_sh(ElementType::F4E2M1Fn, &[2, 2, 32]);
        }
        assert!(fuse_ironwood_mx_block_scaled_dot_general(&mut bad_rank, &[4]).is_err());

        // Cover `fuse_elementwise_dags_in_bundles` root incompatible operand shapes (`L1655:31 T`)
        let mut incompat_dag = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![0, 1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[4])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![2, 1],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[4])),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(fuse_elementwise_dags_in_bundles(&mut incompat_dag, &[3]), 0);

        // Cover all branches of `resolve_ironwood_mx_scale_block_size` & `mx_dtype_label`
        assert!(
            resolve_ironwood_mx_scale_block_size(
                2,
                64,
                ElementType::F8E4M3Fn,
                &mk_sh(ElementType::F8E5M2, &[2, 2]),
            )
            .is_err()
        );
        assert!(
            resolve_ironwood_mx_scale_block_size(
                0,
                64,
                ElementType::F8E5M2,
                &mk_sh(ElementType::F8E8M0Fnu, &[0, 2]),
            )
            .is_err()
        );
        assert!(
            resolve_ironwood_mx_scale_block_size(
                2,
                16,
                ElementType::F4E2M1Fn,
                &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
            )
            .is_err()
        );
        assert!(
            resolve_ironwood_mx_scale_block_size(
                2,
                48,
                ElementType::F4E2M1Fn,
                &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
            )
            .is_err()
        );
        assert!(
            resolve_ironwood_mx_scale_block_size(
                2,
                96,
                ElementType::F4E2M1Fn,
                &mk_sh(ElementType::F8E8M0Fnu, &[2, 1]),
            )
            .is_err()
        );

        // Cover `fuse_ironwood_mx_block_scaled_dot_general` guard branches (`Convert`, `MulF32`, `DotGeneralF32`)
        let mut guard_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Convert,
                operand_slots: Vec::new(),
                output_slot: 10,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![0],
                output_slot: 11,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::MulF32,
                operand_slots: vec![0],
                output_slot: 12,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 3,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 13,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    dot_rhs_batch_dims: vec![0],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![0, 1],
                output_slot: 14,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    dot_lhs_contracting_dims: vec![1],
                    dot_rhs_contracting_dims: vec![1],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            fuse_ironwood_mx_block_scaled_dot_general(&mut guard_bundles, &[14]),
            Ok(0)
        );

        // Exercise `push_down_2d_slice_across_allreduce_dot_in_bundles` (2-dot Megatron TP chain,
        // 1-dot fallback, and guard rejections):
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[13, 14]),
            0
        );
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[999]),
            0
        );
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut guard_bundles, &[14]),
            0
        );
        let mk_dot2d = |pc: u32, l_s: usize, r_s: usize, out_s: usize, m: i64, k: i64, n: i64| {
            TpuInstructionBundle {
                pc_offset: pc,
                opcode: TpuOpCode::DotGeneralF32,
                operand_slots: vec![l_s, r_s],
                output_slot: out_s,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![
                        mk_sh(ElementType::Bf16, &[m, k]),
                        mk_sh(ElementType::Bf16, &[k, n]),
                    ],
                    output_shape: Some(mk_sh(ElementType::F32, &[m, n])),
                    dot_lhs_contracting_dims: vec![1],
                    dot_rhs_contracting_dims: vec![0],
                    ..InstructionAttrs::default()
                },
            }
        };
        let build_ar = |pc: u32, in_s: usize, out_s: usize, m: i64, n: i64| TpuInstructionBundle {
            pc_offset: pc,
            opcode: TpuOpCode::AllReduceSumF32,
            operand_slots: vec![in_s],
            output_slot: out_s,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[m, n])],
                output_shape: Some(mk_sh(ElementType::F32, &[m, n])),
                reduce_op_kind: CollectiveReductionOp::Sum,
                ..InstructionAttrs::default()
            },
        };
        let build_slice =
            |pc: u32, in_s: usize, out_s: usize, m: i64, n: i64, st: usize| TpuInstructionBundle {
                pc_offset: pc,
                opcode: TpuOpCode::Slice,
                operand_slots: vec![in_s],
                output_slot: out_s,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[m, n])],
                    output_shape: Some(mk_sh(ElementType::F32, &[2, 2])),
                    slice_starts: vec![0, 0],
                    slice_limits: vec![2, 2],
                    slice_strides: vec![st, st],
                    ..InstructionAttrs::default()
                },
            };
        // Rejection guards: stride != 1, non-AllReduce producer, non-dot producer, full-bounds slice
        let mut strided = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 8),
            build_ar(1, 3, 4, 8, 8),
            build_slice(2, 4, 5, 8, 8, 2),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut strided, &[5]),
            0
        );
        let mut no_ar_def = vec![build_slice(0, 42, 5, 8, 8, 1)];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut no_ar_def, &[5]),
            0
        );
        let mut bad_ar = vec![mk_dot2d(0, 0, 1, 3, 8, 4, 8), build_slice(1, 3, 5, 8, 8, 1)];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut bad_ar, &[5]),
            0
        );
        let mut no_dot_def = vec![build_ar(0, 42, 4, 8, 8), build_slice(1, 4, 5, 8, 8, 1)];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut no_dot_def, &[5]),
            0
        );
        let mut non_dot_prod = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![0],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                    ..InstructionAttrs::default()
                },
            },
            build_ar(1, 3, 4, 8, 8),
            build_slice(2, 4, 5, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut non_dot_prod, &[5]),
            0
        );
        let mut full_sl = vec![
            mk_dot2d(0, 0, 1, 3, 2, 4, 2),
            build_ar(1, 3, 4, 2, 2),
            build_slice(2, 4, 5, 2, 2, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut full_sl, &[5]),
            0
        );

        // 1-dot fallback (`dot2` directly on parameter `0` + multi-dot upstream rejection):
        let mut one_dot = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 8),
            build_ar(1, 3, 4, 8, 8),
            build_slice(2, 4, 5, 8, 8, 1),
        ];
        assert_eq!(
            fuse_fp8_converts_and_sliced_diagonal_dots(
                &mut one_dot,
                &[5],
                true,
                TpuGeneration::V5e,
            ),
            1
        );
        let mut multi_up_dots = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            mk_dot2d(1, 0, 1, 4, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![4],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                    output_shape: Some(mk_sh(ElementType::Bf16, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(3, 5, 2, 6, 8, 6, 8),
            build_ar(4, 6, 7, 8, 8),
            build_slice(5, 7, 8, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut multi_up_dots, &[8]),
            1
        );

        // 2-dot Megatron TP chain (`dot1` with `fused_dag` + `Convert` -> `dot2` -> `AllReduce` -> `Slice`):
        let mut d1_with_dag = mk_dot2d(0, 0, 1, 3, 8, 4, 6);
        d1_with_dag.attrs.fused_dag = Some(FusedElementwiseDag {
            kind: FusionKind::OutputDotEpilogue,
            region_id: FusionRegionId(0),
            output_elems: 48,
            num_local_regs: 1,
            output_reg: 0,
            external_strides: Vec::new(),
            ops: Vec::new(),
        });
        let mut two_dot_tp = vec![
            d1_with_dag,
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Convert,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                    output_shape: Some(mk_sh(ElementType::Bf16, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 4, 2, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            TpuInstructionBundle {
                pc_offset: 4,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![6],
                output_slot: 7,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDShardToFullShape"),
                    input_shapes: Vec::new(),
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                    ..InstructionAttrs::default()
                },
            },
            build_slice(5, 7, 8, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut two_dot_tp, &[8]),
            1
        );
        // Exercise `is_same_shape_spmd_passthrough` rejection branches (arity != 1, extra_output_shapes, target, shape mismatch):
        let base_pt = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("SPMDShardToFullShape"),
                input_shapes: vec![mk_sh(ElementType::F32, &[8, 8])],
                output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                ..InstructionAttrs::default()
            },
        };
        assert!(is_same_shape_spmd_passthrough(&base_pt, None));
        let mut empty_in_pt = base_pt.clone();
        empty_in_pt.attrs.input_shapes.clear();
        assert!(is_same_shape_spmd_passthrough(
            &empty_in_pt,
            Some(&[8_i64, 8_i64])
        ));
        assert!(!is_same_shape_spmd_passthrough(&empty_in_pt, None));
        let mut bad_arity = base_pt.clone();
        bad_arity.operand_slots = vec![0, 1];
        assert!(!is_same_shape_spmd_passthrough(&bad_arity, None));
        let mut bad_extra = base_pt.clone();
        bad_extra.attrs.extra_output_shapes = vec![mk_sh(ElementType::F32, &[8, 8])];
        assert!(!is_same_shape_spmd_passthrough(&bad_extra, None));
        let mut bad_target = base_pt.clone();
        bad_target.attrs.custom_call_target = String::from("UnknownCustomTarget");
        assert!(!is_same_shape_spmd_passthrough(&bad_target, None));
        let mut bad_dims = base_pt;
        bad_dims.attrs.output_shape = Some(mk_sh(ElementType::F32, &[16, 8]));
        assert!(!is_same_shape_spmd_passthrough(&bad_dims, None));

        // Exhaustive guard coverage for `is_standard_2d_row_col_dot`, `rewrite_bundle_leading_rows_2d`,
        // and `push_down_2d_slice_across_allreduce_dot_in_bundles`:
        let std_dot = mk_dot2d(0, 0, 1, 2, 8, 6, 8);
        assert!(is_standard_2d_row_col_dot(&std_dot));
        let mut dot_arity1 = std_dot.clone();
        dot_arity1.operand_slots = vec![0];
        assert!(!is_standard_2d_row_col_dot(&dot_arity1));
        let mut dot_left_batch = std_dot.clone();
        dot_left_batch.attrs.dot_lhs_batch_dims = vec![0];
        assert!(!is_standard_2d_row_col_dot(&dot_left_batch));
        let mut dot_right_batch = std_dot.clone();
        dot_right_batch.attrs.dot_rhs_batch_dims = vec![0];
        assert!(!is_standard_2d_row_col_dot(&dot_right_batch));
        let mut dot_mx = std_dot.clone();
        dot_mx.attrs.ironwood_mx_dot =
            Some(crate::compiler::opcode::IronwoodMxBlockScaledDotAttrs {
                lhs_payload_dtype: ElementType::F8E4M3Fn,
                rhs_payload_dtype: ElementType::F8E4M3Fn,
                block_size: crate::types::MxScalingBlockSize::Block32OcpMxV1,
                rows_m: 8,
                inner_k: 32,
                cols_n: 8,
            });
        assert!(!is_standard_2d_row_col_dot(&dot_mx));
        let mut dot_dual = std_dot.clone();
        dot_dual.attrs.dual_gemm_backward = Some(crate::compiler::opcode::DualGemmBackwardAttrs {
            kind: crate::types::DualGemmBackwardKind::default(),
            dw_output_slot: 3,
            async_dw_all_reduce_overlap: false,
        });
        assert!(!is_standard_2d_row_col_dot(&dot_dual));
        let mut dot_rank1_lhs = std_dot.clone();
        dot_rank1_lhs.attrs.input_shapes = vec![
            mk_sh(ElementType::F32, &[8]),
            mk_sh(ElementType::F32, &[6, 8]),
        ];
        assert!(!is_standard_2d_row_col_dot(&dot_rank1_lhs));
        let mut dot_rank1_in = std_dot.clone();
        dot_rank1_in.attrs.input_shapes = vec![
            mk_sh(ElementType::F32, &[8, 6]),
            mk_sh(ElementType::F32, &[6]),
        ];
        assert!(!is_standard_2d_row_col_dot(&dot_rank1_in));
        let mut dot_rank1_out = std_dot.clone();
        dot_rank1_out.attrs.output_shape = Some(mk_sh(ElementType::F32, &[8]));
        assert!(!is_standard_2d_row_col_dot(&dot_rank1_out));

        let mut rw_none = std_dot.clone();
        rw_none.attrs.output_shape = None;
        rewrite_bundle_leading_rows_2d(&mut rw_none, 8, 4);
        let mut rw_mismatch = std_dot;
        rw_mismatch.attrs.output_shape = Some(mk_sh(ElementType::F32, &[16, 8]));
        rewrite_bundle_leading_rows_2d(&mut rw_mismatch, 8, 4);

        // Slice arity != 1, limits len != 2, empty ranges (`rl <= rs`, `cl <= cs`), 1D slice out_sh:
        let mut sl_bad_ar = vec![build_slice(0, 0, 1, 8, 8, 1)];
        for b in &mut sl_bad_ar {
            b.operand_slots = vec![0, 1];
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_bad_ar, &[1]),
            0
        );
        let mut sl_bad_lim = vec![build_slice(0, 0, 1, 8, 8, 1)];
        for b in &mut sl_bad_lim {
            b.attrs.slice_limits = vec![4];
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_bad_lim, &[1]),
            0
        );
        for (lims, out_d) in [
            (vec![0_usize, 4_usize], vec![4_i64, 4_i64]),
            (vec![4, 0], vec![4, 4]),
            (vec![4, 4], vec![16]),
        ] {
            let mut sl_e = vec![build_slice(0, 0, 1, 8, 8, 1)];
            for b in &mut sl_e {
                b.attrs.slice_starts = vec![0, 0];
                b.attrs.slice_limits = lims.clone();
                b.attrs.output_shape = Some(mk_sh(ElementType::F32, &out_d));
            }
            assert_eq!(
                push_down_2d_slice_across_allreduce_dot_in_bundles(&mut sl_e, &[1]),
                0
            );
        }

        // Ordering (`i >= upper_idx`) and multi-use (`use_counts > 1`) rejections on passthrough, AR, and dot2,
        // AR arity != 1, dot2 with fused_dag, and `r1 > mf` / `c1 > nf` bounds:
        let mut rev_pt = vec![
            build_slice(0, 1, 2, 8, 8, 1),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 8])),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_pt, &[2]),
            0
        );
        let mut rev_ar = vec![build_slice(0, 1, 2, 8, 8, 1), build_ar(1, 0, 1, 8, 8)];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_ar, &[2]),
            0
        );
        let mut ar_ar2 = vec![build_ar(0, 0, 1, 8, 8), build_slice(1, 1, 2, 8, 8, 1)];
        for b in ar_ar2.iter_mut().take(1) {
            b.operand_slots = vec![0, 0];
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut ar_ar2, &[2]),
            0
        );
        let mut rev_dot = vec![
            build_ar(0, 1, 2, 8, 8),
            mk_dot2d(1, 0, 0, 1, 8, 6, 8),
            build_slice(2, 2, 3, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut rev_dot, &[3]),
            0
        );

        let mut dot_with_dag = vec![
            mk_dot2d(0, 0, 1, 2, 8, 6, 8),
            build_ar(1, 2, 3, 8, 8),
            build_slice(2, 3, 4, 8, 8, 1),
        ];
        for b in dot_with_dag.iter_mut().take(1) {
            b.attrs.fused_dag = Some(FusedElementwiseDag {
                kind: FusionKind::LoopElementwise,
                region_id: FusionRegionId(0),
                output_elems: 64,
                num_local_regs: 1,
                output_reg: 0,
                external_strides: Vec::new(),
                ops: Vec::new(),
            });
        }
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut dot_with_dag, &[4]),
            0
        );

        for bad_lims in [vec![9_usize, 4_usize], vec![4, 9]] {
            let mut oob_sl = vec![
                mk_dot2d(0, 0, 1, 2, 8, 6, 8),
                build_ar(1, 2, 3, 8, 8),
                build_slice(2, 3, 4, 8, 8, 1),
            ];
            for b in oob_sl.iter_mut().skip(2) {
                b.attrs.slice_limits = bad_lims.clone();
            }
            assert_eq!(
                push_down_2d_slice_across_allreduce_dot_in_bundles(&mut oob_sl, &[4]),
                0
            );
        }

        // Upstream dot1 with `SPMDShardToFullShape` passthrough (line 1602), mismatched dot1 shape (`L1563 F`),
        // non-elementwise op (`L1607 is_elem F`), wrong intermediate shape (`L1607 out_ok F`), and live-out intermediate:
        let mut tp_with_pt_and_mismatch_d0 = vec![
            mk_dot2d(0, 0, 1, 9, 4, 4, 4),
            mk_dot2d(1, 0, 1, 3, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("Sharding"),
                    input_shapes: vec![mk_sh(ElementType::F32, &[8, 6])],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(3, 4, 2, 5, 8, 6, 8),
            build_ar(4, 5, 6, 8, 8),
            build_slice(5, 6, 7, 8, 8, 1),
        ];
        let mut tp_inter_live_out = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![3],
                output_slot: 7,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 3, 2, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_inter_live_out, &[7]),
            1
        );
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(
                &mut tp_with_pt_and_mismatch_d0,
                &[7]
            ),
            1
        );
        let mut tp_unconnected_dot1 = vec![
            mk_dot2d(0, 0, 1, 9, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![0],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    input_shapes: vec![mk_sh(ElementType::F32, &[32, 6])],
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 3, 2, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_unconnected_dot1, &[7]),
            1
        );
        let mut tp_bad_inter_op = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::Transpose,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 4, 2, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_bad_inter_op, &[7]),
            1
        );
        let mut tp_bad_inter_sh = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[4, 6])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 3, 2, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_bad_inter_sh, &[7]),
            1
        );
        let mut tp_disjoint_rhs_shard = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::CustomCall,
                operand_slots: vec![2],
                output_slot: 8,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    input_shapes: vec![mk_sh(ElementType::F32, &[24, 8])],
                    output_shape: Some(mk_sh(ElementType::F32, &[6, 8])),
                    ..InstructionAttrs::default()
                },
            },
            mk_dot2d(2, 3, 8, 5, 8, 6, 8),
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_disjoint_rhs_shard, &[7]),
            1
        );
        let mut tp_ext_cone_leak = vec![
            mk_dot2d(0, 0, 1, 3, 8, 4, 6),
            mk_dot2d(1, 3, 2, 5, 8, 6, 8),
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::NegF32,
                operand_slots: vec![3],
                output_slot: 9,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    output_shape: Some(mk_sh(ElementType::F32, &[8, 6])),
                    ..InstructionAttrs::default()
                },
            },
            build_ar(3, 5, 6, 8, 8),
            build_slice(4, 6, 7, 8, 8, 1),
        ];
        assert_eq!(
            push_down_2d_slice_across_allreduce_dot_in_bundles(&mut tp_ext_cone_leak, &[7]),
            1
        );
        let mut non_2d_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::NegF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![mk_sh(ElementType::F32, &[8])],
                output_shape: Some(mk_sh(ElementType::F32, &[8])),
                ..InstructionAttrs::default()
            },
        };
        rewrite_bundle_leading_rows_2d(&mut non_2d_bundle, 8, 1);
        assert_eq!(
            non_2d_bundle.attrs.output_shape.map(|s| s.dims),
            Some(vec![8])
        );
    }
}
