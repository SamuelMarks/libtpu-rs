//! Rank-2 prefix-slice pushdown, `FP8` convert folding, and sliced diagonal dot fusion.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Returns `(m, k, n)` when `bundle` is a canonical 2-operand rank-2 `DotGeneralF32`
/// (`[M, K] x [K, N] -> [M, N]`) with no batch dimensions and contracting dimensions `(1, 0)`.
///
/// # Arguments
///
/// * `bundle` - Candidate [`TpuInstructionBundle`].
pub(super) fn canonical_rank2_dot_dims(
    bundle: &TpuInstructionBundle,
) -> Option<(usize, usize, usize)> {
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
pub(super) fn make_rank2_shape(element_type: ElementType, rows: usize, cols: usize) -> Shape {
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
pub(super) fn make_rank2_prefix_slice_bundle(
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
pub(super) const fn is_rank2_pointwise_opcode(opcode: TpuOpCode) -> bool {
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

/// Discovers a single-exit `[m, k]` pointwise elementwise cone (such as `BF16`/`F32` `GeLU` or `SwiGLU` activation DAGs with scalar-splat `BroadcastInDim` constants)
///
/// rooted at a canonical rank-2 `DotGeneralF32` (`d1`) and exiting solely into `h_slot` (`d2`'s LHS operand).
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
#[allow(clippy::too_many_lines)]
pub(super) fn collect_upstream_rank2_dot_cone(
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
pub(super) struct Rank2DotCandidate {
    /// Left-hand SSA register slot.
    pub(super) lhs_slot: usize,
    /// Left-hand tensor shape.
    pub(super) lhs_shape: Shape,
    /// Right-hand SSA register slot.
    pub(super) rhs_slot: usize,
    /// Right-hand tensor shape.
    pub(super) rhs_shape: Shape,
    /// Row extent `M`.
    pub(super) rows_m: usize,
    /// Shared contraction depth `K`.
    pub(super) inner_k: usize,
    /// Column extent `N`.
    pub(super) cols_n: usize,
    /// Fused `F8E4M3FN` operand quantization selector.
    pub(super) fp8_quantize: opcode::DotFp8QuantizeOperands,
    /// Contraction precision mode.
    pub(super) precision_mode: crate::types::PrecisionMode,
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
    generation: TpuGeneration,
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
                    if !quant_fp8 {
                        b.attrs.lhs_cast_fold = match orig_sh.element_type {
                            ElementType::F8E5M2 => {
                                crate::types::DotOperandCastFoldKind::Fp8E5m2ToBf16Pair
                            }
                            _ => crate::types::DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
                        };
                    }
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
                    if !quant_fp8 {
                        b.attrs.rhs_cast_fold = match orig_sh.element_type {
                            ElementType::F8E5M2 => {
                                crate::types::DotOperandCastFoldKind::Fp8E5m2ToBf16Pair
                            }
                            _ => crate::types::DotOperandCastFoldKind::Fp8E4m3ToBf16Pair,
                        };
                    }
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
            TpuGeneration::V6e | TpuGeneration::V7x => {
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
                    sliced_diagonal_dot: Some(opcode::SlicedDiagonalDotAttr {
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
                    sliced_diagonal_dot: Some(opcode::SlicedDiagonalDotAttr {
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

    if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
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

/// Unit tests covering empty-operand `DiagonalExtract` guards in [`fuse_fp8_converts_and_sliced_diagonal_dots`].
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod rank2_dot_contraction_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `fuse_fp8_converts_and_sliced_diagonal_dots` safely skips malformed
    /// empty-operand `DiagonalExtract` bundles across both scan passes.
    #[test]
    fn test_empty_operand_diagonal_extract_skipped() {
        let mut bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::DiagonalExtract,
                operand_slots: Vec::new(),
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 2,
                opcode: TpuOpCode::DiagonalExtract,
                operand_slots: vec![1],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        ];
        let rewrites = fuse_fp8_converts_and_sliced_diagonal_dots(
            &mut bundles,
            &[2, 3],
            true,
            TpuGeneration::V5p,
        );
        assert_eq!(rewrites, 0);
        assert_eq!(bundles.len(), 3);
    }
}
