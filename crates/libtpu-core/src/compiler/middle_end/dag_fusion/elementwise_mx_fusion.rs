//! Transitive elementwise DAG fusion, dot epilogues, and Ironwood MX block-scaled dots.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Collapses multi-hop chains and diamonds of `F32` and `BF16` elementwise bundles into single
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
        if !matches!(root_sh.element_type, ElementType::F32 | ElementType::Bf16) {
            continue;
        }
        let root_elems = root_sh.element_count();
        if root_elems == 0
            || !operands_shapes_known_and_compatible_for_type(
                root_b,
                root_elems,
                root_sh.element_type,
            )
        {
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

        let dot_epilogue_target = (root_sh.element_type == ElementType::F32)
            .then(|| {
                find_fusable_dot_epilogue_producer(
                    bundles,
                    root_idx,
                    &region_indices,
                    &ext_slots,
                    &ext_strides,
                    root_elems,
                    &slot_def_idx,
                    &users_by_slot,
                    output_slots,
                )
            })
            .flatten();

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
pub(super) fn is_f32_identity_bytes(raw: &[u8], n: usize) -> bool {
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
pub(super) fn build_f32_identity_bytes(n: usize) -> Vec<u8> {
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
pub(super) fn extract_uniform_f32_const_bits(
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
    if out_sh.element_type == ElementType::Bf16 {
        return match bundle.opcode {
            TpuOpCode::Constant => {
                let [b0, b1, ..] = *bundle.attrs.constant_bytes.as_slice() else {
                    return None;
                };
                if (bundle.attrs.constant_bytes.len() & 1) != 0 {
                    return None;
                }
                let first_u16 = u16::from_le_bytes([b0, b1]);
                let all_same = bundle.attrs.constant_bytes.chunks_exact(2).all(|ch| {
                    let mut arr = [0_u8; 2];
                    arr.copy_from_slice(ch);
                    u16::from_le_bytes(arr) == first_u16
                });
                all_same.then_some(u32::from(first_u16) << 16)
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
pub(super) const fn is_fusable_f32_compute_op(opcode: TpuOpCode) -> bool {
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
pub(super) const fn is_fusable_f32_cmp_op(opcode: TpuOpCode) -> bool {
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
pub(super) const fn is_fusable_pred_logic_op(opcode: TpuOpCode) -> bool {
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
pub(super) fn operands_shapes_known_and_compatible_for_type(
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
#[cfg(test)]
pub(super) fn operands_shapes_known_and_compatible(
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
pub(super) fn can_absorb_producer_bundle(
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
    if is_fusable_f32_compute_op(prod.opcode) && p_out.element_type == root_sh.element_type {
        return operands_shapes_known_and_compatible_for_type(
            prod,
            root_elems,
            root_sh.element_type,
        );
    }
    if p_out.element_type == ElementType::Pred {
        if is_fusable_f32_cmp_op(prod.opcode)
            && operands_shapes_known_and_compatible_for_type(prod, root_elems, root_sh.element_type)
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

/// Resolves a `BroadcastInDim` / `Reshape` / `Identity` wrapper bundle producing `root_elems` elements into `(source_shape, FusedExternalInputStride)` if expressible as
///
/// `(idx / repeat_inner) % mod_len`.
///
/// # Arguments
///
/// * `bundle` - Wrapper [`TpuInstructionBundle`].
/// * `root_sh` - Root output [`Shape`] of the DAG.
/// * `root_elems` - Element count of `root_sh`.
pub(super) fn resolve_wrapper_stride(
    bundle: &TpuInstructionBundle,
    root_sh: &Shape,
    root_elems: usize,
) -> Option<(Shape, FusedExternalInputStride)> {
    let in_sh = bundle.attrs.input_shapes.first()?.clone();
    if in_sh.element_type != root_sh.element_type && in_sh.element_type != ElementType::Pred {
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
pub(super) fn register_external_input(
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
pub(super) fn find_fusable_dot_epilogue_producer(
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
pub(super) fn remap_operand_ext(src: FusedOperandSource, remap_ext: &[u16]) -> FusedOperandSource {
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
pub(super) fn collect_all_read_slots(bundle: &TpuInstructionBundle, out: &mut BTreeSet<usize>) {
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

/// Transitively removes side-effect-free bundles whose `output_slot` became dead strictly as a result of bypassing `seed_dead_slots` (leaving unrelated standalone
///
/// unreferenced bundles intact).
///
/// # Arguments
///
/// * `bundles` - Mutable [`TpuInstructionBundle`] vector to prune.
/// * `output_slots` - Live-out program result slots that must never be pruned.
/// * `seed_dead_slots` - Slots directly bypassed or inlined during simplification/fusion.
pub(super) fn prune_transitive_bypassed_bundles(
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
pub(super) const fn mx_dtype_label(et: ElementType) -> &'static str {
    match et {
        ElementType::F4E2M1Fn => "f4e2m1fn",
        ElementType::F8E4M3Fn => "f8e4m3fn",
        ElementType::F8E5M2 => "f8e5m2",
        ElementType::F8E8M0Fnu => "f8e8m0fnu",
        _ => "unsupported",
    }
}

/// Validates that `scale_sh` has [`ElementType::F8E8M0Fnu`] and `outer_dim * (inner_k / block_size)` elements for either `32`-element (`Block32OcpMxV1`) or `64`-element
///
/// (`Block64IronwoodWide`) `TPU7x` (`Ironwood`) microscaling.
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
pub(super) fn resolve_ironwood_mx_scale_block_size(
    outer_dim: usize,
    inner_k: usize,
    payload_et: ElementType,
    scale_sh: &Shape,
) -> LibTpuResult<crate::types::MxScalingBlockSize> {
    let scale_elems = scale_sh.element_count();
    if scale_sh.element_type == ElementType::F8E8M0Fnu && outer_dim > 0 && inner_k >= 32 {
        if inner_k % 32 == 0 && scale_elems == outer_dim * (inner_k / 32) {
            return Ok(crate::types::MxScalingBlockSize::Block32OcpMxV1);
        }
        if inner_k >= 64 && inner_k % 64 == 0 && scale_elems == outer_dim * (inner_k / 64) {
            return Ok(crate::types::MxScalingBlockSize::Block64IronwoodWide);
        }
    }
    Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
        crate::error::IronwoodMxBlockScaleDetail {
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
        },
    )))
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
) -> LibTpuResult<usize> {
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
            return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
                crate::error::IronwoodMxBlockScaleDetail {
                    element_dtype: mx_dtype_label(l_sh.element_type),
                    scale_dtype: mx_dtype_label(l_sc_sh.element_type),
                    block_size: 32,
                    contraction_k: 0,
                    scale_shape: Vec::new(),
                    reason: "Ironwood MX DotGeneralF32 requires rank-2 [M, K] x [K, N] payloads"
                        .to_owned(),
                },
            )));
        };
        let m = usize::try_from(*m_i).unwrap_or(0);
        let lhs_k_dim = usize::try_from(*k_lhs).unwrap_or(0);
        let rhs_k_dim = usize::try_from(*k_rhs).unwrap_or(0);
        let n = usize::try_from(*n_i).unwrap_or(0);
        if lhs_k_dim != rhs_k_dim {
            return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
                crate::error::IronwoodMxBlockScaleDetail {
                    element_dtype: mx_dtype_label(l_sh.element_type),
                    scale_dtype: mx_dtype_label(l_sc_sh.element_type),
                    block_size: 32,
                    contraction_k: lhs_k_dim,
                    scale_shape: Vec::new(),
                    reason: format!(
                        "mismatched contracting K dimensions {lhs_k_dim} vs {rhs_k_dim}"
                    ),
                },
            )));
        }
        let lhs_bsz =
            resolve_ironwood_mx_scale_block_size(m, lhs_k_dim, l_sh.element_type, &l_sc_sh)?;
        let rhs_bsz =
            resolve_ironwood_mx_scale_block_size(n, lhs_k_dim, r_sh.element_type, &r_sc_sh)?;
        if lhs_bsz != rhs_bsz {
            return Err(LibTpuError::IronwoodMxBlockScaleError(Box::new(
                crate::error::IronwoodMxBlockScaleDetail {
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
                },
            )));
        }
        let lhs_et = l_sh.element_type;
        let rhs_et = r_sh.element_type;
        b.operand_slots = vec![l_s, l_sc_s, r_s, r_sc_s];
        b.attrs.input_shapes = vec![l_sh, l_sc_sh, r_sh, r_sc_sh];
        b.attrs.ironwood_mx_dot = Some(opcode::IronwoodMxBlockScaledDotAttrs {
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
