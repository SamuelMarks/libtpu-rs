//! 2D slice-across-`AllReduce` pushdown, Trillium `BF16` dot promotion, and `BF16` FMA.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Returns `true` when `bundle` is a standard 2D `[M, K] x [K, N] -> [M, N]` contraction
/// (`dot_lhs_contracting_dims == [1]`, `dot_rhs_contracting_dims == [0]`, zero batch dims).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
pub(super) fn is_standard_2d_row_col_dot(bundle: &TpuInstructionBundle) -> bool {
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
pub(super) fn rewrite_bundle_leading_rows_2d(
    bundle: &mut TpuInstructionBundle,
    m_old: i64,
    m_new: i64,
) {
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

/// Returns `true` when `bundle` is a single-input same-shape SPMD sharding or identity pass-through (`Identity`, `Reshape`,
///
/// or `SPMDShardToFullShape` / `SPMDFullToShardShape` / `Sharding`).
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`] between an `AllReduce` or `DotGeneral` and a `Slice`.
/// * `producer_dims` - Known output dimensions of `bundle`'s producer when `bundle.attrs.input_shapes` is empty.
pub(super) fn is_same_shape_spmd_passthrough(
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

/// Pushes a live-out unit-stride 2D `Slice([r0..r1, c0..c1])` backward across a single-use `AllReduceSumF32([M, N])` and its producer 2D `DotGeneralF32` (and across a pure
///
/// `[M, K]` Megatron TP activation chain to an upstream 2D `DotGeneralF32` when present), eliminating dead row/column FLOPs and `AllReduce` payload bytes while preserving exact `0 ULP` outputs.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots.
#[allow(clippy::too_many_lines)]
pub(super) fn push_down_2d_slice_across_allreduce_dot_in_bundles(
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

/// Promotes `DotGeneralF32(Bf16, Bf16) -> Bf16` followed by a single-use `Convert(Bf16 -> F32)` on Trillium (`TpuGeneration::V6e`) and Ironwood (`TpuGeneration::V7x`)
///
/// directly into an `F32`-output `DotGeneralF32` bundle, matching `Ghostfish`/`Ironwood` `256x256` `MXU` fusion where the native `F32` systolic accumulator feeds downstream `F32` ops without an intermediate `BF16` truncation round-trip (`#49` `matmul_2d_f32_and_bf16`, `Max |Δ| = 0.00e+00` on `v6e-4`).
///
/// # Arguments
///
/// * `bundles` - Mutable instruction bundle sequence.
/// * `output_slots` - Program live-out register slots.
pub(super) fn promote_trillium_bf16_dot_convert_f32_in_bundles(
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
pub(super) type Bf16FmaCandidate = (usize, usize, usize, bool, Shape);

/// Scans `bundles` for `(conv_idx, add_idx, mul_idx, mul_is_lhs, f32_shape)` `Mul(Bf16) -> Add/Sub(Bf16) -> Convert(F32)` chains together with the maximum register slot
///
/// index in `bundles`.
///
/// # Arguments
///
/// * `bundles` - Instruction bundle slice.
/// * `output_slots` - Program live-out register slots.
pub(super) fn collect_bf16_fma_candidates(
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

/// Promotes XLA-TPU VPU `Mul(Bf16) -> Add/Sub(Bf16) -> Convert(Bf16 -> F32)` patterns (`(a_bf16 * b_bf16 ± c_bf16).astype(f32)`,
///
/// as in `#18` `bf16_cast_and_arith`) into single-precision `F32` FMA arithmetic so intermediate `BF16` products/sums are not prematurely RNE-truncated before the `F32` cast.
///
/// # Arguments
///
/// * `bundles` - Mutable instruction bundle sequence.
/// * `output_slots` - Program live-out register slots.
pub(super) fn promote_bf16_fma_to_f32_in_bundles(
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

/// Classifies a single-operand `TpuOpCode::Convert` `(in_et -> out_et)` pair into a
/// [`crate::types::DotOperandCastFoldKind`] eligible for fused `DotGeneral` panel packing.
///
/// # Arguments
///
/// * `in_et` - Producer `Convert` input [`ElementType`].
/// * `out_et` - Producer `Convert` output [`ElementType`].
pub(super) const fn classify_dot_operand_cast_fold(
    in_et: ElementType,
    out_et: ElementType,
) -> Option<crate::types::DotOperandCastFoldKind> {
    use crate::types::DotOperandCastFoldKind;
    match (in_et, out_et) {
        (ElementType::F8E4M3Fn, ElementType::Bf16 | ElementType::F32) => {
            Some(DotOperandCastFoldKind::Fp8E4m3ToBf16Pair)
        }
        (ElementType::F8E5M2, ElementType::Bf16 | ElementType::F32) => {
            Some(DotOperandCastFoldKind::Fp8E5m2ToBf16Pair)
        }
        (ElementType::Bf16, ElementType::F32) => Some(DotOperandCastFoldKind::Bf16ToF32Accum),
        (ElementType::F32, ElementType::Bf16) => {
            Some(DotOperandCastFoldKind::F32MasterWeightToBf16Pair)
        }
        _ => None,
    }
}

/// Folds single-consumer narrow-precision and master-weight `Convert` producers directly into
/// downstream `TpuOpCode::DotGeneralF32` operands (`lhs_cast_fold` / `rhs_cast_fold`).
///
/// Eliminates intermediate `F32`/`BF16` conversion buffer allocations and preserves stationary
/// HBM parameter slab tokens so `PackedPanelCache` + SIMD `bf16x2` (`BFMMLA`, `AMX-BF16`,
/// `AVX-512_BF16`, `NEON` `vqtbl4q_u8`, `AVX-512 VBMI` `vpermi2b`) micro-kernels execute directly.
///
/// # Arguments
///
/// * `bundles` - Mutable lowered [`TpuInstructionBundle`] sequence.
/// * `output_slots` - Live-out program result slots that must remain materialized.
pub fn fold_narrow_precision_casts_into_dot_general(
    bundles: &mut Vec<TpuInstructionBundle>,
    output_slots: &[usize],
) -> usize {
    if bundles.len() < 2 {
        return 0;
    }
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

    let mut cast_defs: BTreeMap<usize, (usize, Shape, crate::types::DotOperandCastFoldKind)> =
        BTreeMap::new();
    for b in bundles.iter() {
        if b.opcode == TpuOpCode::Convert
            && b.operand_slots.len() == 1
            && use_counts.get(&b.output_slot) == Some(&1)
            && !output_slots.contains(&b.output_slot)
            && let Some((in_sh, out_sh)) = b
                .attrs
                .input_shapes
                .first()
                .zip(b.attrs.output_shape.as_ref())
            && in_sh.dims == out_sh.dims
            && let Some(fold_kind) =
                classify_dot_operand_cast_fold(in_sh.element_type, out_sh.element_type)
        {
            let src_slot = b.operand_slots.first().copied().unwrap_or(0);
            cast_defs.insert(b.output_slot, (src_slot, in_sh.clone(), fold_kind));
        }
    }
    if cast_defs.is_empty() {
        return 0;
    }

    let mut bypassed_slots = BTreeSet::new();
    let mut folded_operands = 0_usize;
    for b in bundles.iter_mut() {
        let is_foldable_dot = b.opcode == TpuOpCode::DotGeneralF32
            && !b.attrs.dot_fp8_quantize.any()
            && b.attrs.ironwood_mx_dot.is_none()
            && b.attrs.dual_gemm_backward.is_none()
            && !matches!(
                b.attrs.precision_mode,
                crate::types::PrecisionMode::HighBf16ThreePass
                    | crate::types::PrecisionMode::ExactF64
            )
            && b.attrs
                .output_shape
                .as_ref()
                .is_some_and(|s| matches!(s.element_type, ElementType::F32 | ElementType::Bf16));
        if !is_foldable_dot {
            continue;
        }
        if let ([op0, op1, ..], [sh0, sh1, ..]) = (
            b.operand_slots.as_mut_slice(),
            b.attrs.input_shapes.as_mut_slice(),
        ) {
            let lhs_cur = *op0;
            if !b.attrs.lhs_cast_fold.is_folded()
                && let Some((orig_lhs, orig_sh, kind)) = cast_defs.get(&lhs_cur).cloned()
            {
                *op0 = orig_lhs;
                *sh0 = orig_sh;
                b.attrs.lhs_cast_fold = kind;
                bypassed_slots.insert(lhs_cur);
                folded_operands = folded_operands.saturating_add(1);
            }
            let rhs_cur = *op1;
            if !b.attrs.rhs_cast_fold.is_folded()
                && let Some((orig_rhs, orig_sh, kind)) = cast_defs.get(&rhs_cur).cloned()
            {
                *op1 = orig_rhs;
                *sh1 = orig_sh;
                b.attrs.rhs_cast_fold = kind;
                bypassed_slots.insert(rhs_cur);
                folded_operands = folded_operands.saturating_add(1);
            }
        }
    }

    if !bypassed_slots.is_empty() {
        prune_transitive_bypassed_bundles(bundles, output_slots, &bypassed_slots);
    }
    folded_operands
}
