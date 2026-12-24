//! `MatchedFlashAttention`, `FlashAttentionPatternFusionPass` matcher, and dead-bundle pruning.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Matched attention subgraph candidate ready to fuse into [`TpuOpCode::FlashAttentionFused`].
pub(super) struct MatchedFlashAttention {
    /// Index of the final `P @ V` `DotGeneralF32` bundle in `bundles`.
    pub(super) dot2_bundle_idx: usize,
    /// SSA slot of the forward unnormalized `exp(S - m)` tensor (`%29`), used to pair autodiff `dQ`.
    pub(super) exp_slot: usize,
    /// Raw query tensor slot (`[B, H_q, Q, D]`, `[B, Q, D]`, or `[Q, D]`).
    pub(super) q_slot: usize,
    /// Shape of `q_slot`.
    pub(super) q_shape: Shape,
    /// Raw key tensor slot (`[B, H_kv, K, D]`, `[B, K, D]`, or `[K, D]`).
    pub(super) k_slot: usize,
    /// Shape of `k_slot`.
    pub(super) k_shape: Shape,
    /// Raw value tensor slot (`[B, H_kv, K, D]`, `[B, K, D]`, or `[K, D]`).
    pub(super) v_slot: usize,
    /// Shape of `v_slot`.
    pub(super) v_shape: Shape,
    /// Optional explicit boolean mask slot (`AttentionMaskKind::ExplicitBooleanMask`).
    pub(super) explicit_mask_slot: Option<(usize, Shape)>,
    /// Populated [`FlashAttentionFusionAttr`].
    pub(super) attr: FlashAttentionFusionAttr,
    /// Number of GQA `repeat` chains (`0`, `1`, or `2`) elided by this match.
    pub(super) elided_repeats: usize,
}

impl FlashAttentionPatternFusionPass {
    /// Scans `bundles` for decomposed `SDPA` / `MHA` / `GQA` subgraphs,
    ///
    /// collapsing valid matches into [`TpuOpCode::FlashAttentionFused`] and eliminating dead intermediate score/repeat bundles.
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

        let mut bwd_dq_rewrites: Vec<(usize, usize, Shape, usize)> = Vec::new();
        {
            let index = BundleDefIndex::new(bundles);
            for (m_idx, m) in matches.iter().enumerate() {
                for (bwd_idx, cand) in bundles.iter().enumerate().skip(m.dot2_bundle_idx + 1) {
                    if cand.opcode == TpuOpCode::DotGeneralF32
                        && cand.operand_slots.len() == 2
                        && let Some((do_slot, do_sh)) =
                            Self::try_match_autodiff_dq_at_dot(&index, m, cand)
                    {
                        bwd_dq_rewrites.push((bwd_idx, do_slot, do_sh, m_idx));
                    }
                }
            }
        }

        for (bwd_idx, do_slot, do_sh, m_idx) in bwd_dq_rewrites {
            for m in matches.iter().skip(m_idx).take(1) {
                for target in bundles.iter_mut().skip(bwd_idx).take(1) {
                    let out_sh = target.attrs.output_shape.clone().unwrap_or_else(|| Shape {
                        element_type: ElementType::F32,
                        dims: m.q_shape.dims.clone(),
                        dynamic_dims: vec![false; m.q_shape.dims.len()],
                        layout: MemoryLayout::default_tpu_tiled(m.q_shape.dims.len()),
                    });
                    let mut operands = vec![m.q_slot, m.k_slot, m.v_slot, do_slot];
                    let mut in_shapes = vec![
                        m.q_shape.clone(),
                        m.k_shape.clone(),
                        m.v_shape.clone(),
                        do_sh.clone(),
                    ];
                    if let Some((ms, ref msh)) = m.explicit_mask_slot {
                        operands.push(ms);
                        in_shapes.push(msh.clone());
                    }
                    let prev_precision_mode = target.attrs.precision_mode;
                    target.opcode = TpuOpCode::CustomCall;
                    target.operand_slots = operands;
                    target.attrs = InstructionAttrs {
                        input_shapes: in_shapes,
                        output_shape: Some(out_sh),
                        precision_mode: prev_precision_mode,
                        custom_call_target: String::from(
                            crate::hal::emulator::FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET,
                        ),
                        flash_attention: Some(m.attr),
                        ..InstructionAttrs::default()
                    };
                }
            }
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
    pub(super) fn decode_const_nonneg_indices(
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
    pub(super) fn decode_const_nonneg_indices_bounded(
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
    pub(super) fn extract_4d_consumer_window(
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

    /// Refines an already-folded `[b0..b1, h0..h1, q0..q1, d0..d1]` window with a subsequent unit-stride 2D (`[sq0..sq1, sd0..sd1]` when `b1 - b0 == 1 && h1 - h0 == 1`) or 4D
    ///
    /// `Slice`.
    ///
    /// # Arguments
    ///
    /// * `cur_starts` - Existing 4D `[b0, h0, q0, d0]` inclusive starts.
    /// * `cur_limits` - Existing 4D `[b1, h1, q1, d1]` exclusive limits.
    /// * `sl_b` - Secondary consumer [`TpuInstructionBundle`] (`TpuOpCode::Slice`).
    #[allow(clippy::type_complexity)]
    pub(super) fn refine_folded_4d_slice_window(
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
    pub(super) fn compose_secondary_4d_consumer_window(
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

    /// Folds a single-consumer 4D unit-stride `Slice`, constant `DynamicSlice`, or constant-index `Gather` (plus any chained secondary `Slice`/`DynamicSlice`/`Gather`,
    ///
    /// such as JAX `o[0, 0, :16, :4]` lowering to either `Gather([0, 0]) -> Slice([0:16, 0:4])` or `Slice([0:2, 0:8, 0:16, 0:4]) -> Gather([0, 0])`) directly into a preceding non-live-out `TpuOpCode::FlashAttentionFused` bundle so only queried `(batch, head, q_row)` tiles run.
    ///
    /// # Arguments
    ///
    /// * `bundles` - Mutable instruction bundle stream.
    /// * `output_slots` - Live-out program output slots.
    #[allow(clippy::too_many_lines)]
    pub(super) fn fold_single_consumer_4d_slices(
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
    pub(super) fn try_match_at_dot2(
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

        // 6. Match `dot1 = DotGeneralF32(Q, K)` (peeling optional `Convert(Bf16 -> F32)`)
        if let Some(conv_dot1) = index.get(dot1_slot)
            && conv_dot1.opcode == TpuOpCode::Convert
            && let Some(&raw_dot1) = conv_dot1.operand_slots.first()
        {
            if conv_dot1
                .attrs
                .input_shapes
                .first()
                .is_some_and(|s| s.element_type == ElementType::Bf16)
            {
                quantize_probs_bf16 = true;
            }
            dot1_slot = index.peel_identity(raw_dot1);
        }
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
            exp_slot,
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

    /// Matches a JAX autodiff backward query-gradient contraction `dQ = (mask(P * (dO @ V^T - D)) * scale) @ K`
    /// paired with a forward [`MatchedFlashAttention`] `m`, returning `(do_slot, do_shape)` when matched.
    ///
    /// # Arguments
    ///
    /// * `index` - SSA bundle definition index.
    /// * `m` - Paired forward [`MatchedFlashAttention`].
    /// * `dot_bwd2` - Candidate `dS_scaled @ K` [`TpuInstructionBundle`].
    pub(super) fn try_match_autodiff_dq_at_dot(
        index: &BundleDefIndex<'_>,
        m: &MatchedFlashAttention,
        dot_bwd2: &TpuInstructionBundle,
    ) -> Option<(usize, Shape)> {
        let rank = m.q_shape.dims.len();
        let expected_batch: Vec<usize> = (0..rank.saturating_sub(2)).collect();
        let ds_in_slot = *dot_bwd2.operand_slots.first()?;
        let k_in_slot = *dot_bwd2.operand_slots.get(1)?;
        let k_sh_bwd = dot_bwd2.attrs.input_shapes.get(1)?;
        if dot_bwd2.attrs.dot_lhs_batch_dims != expected_batch
            || dot_bwd2.attrs.dot_rhs_batch_dims != expected_batch
            || dot_bwd2.attrs.dot_lhs_contracting_dims != [rank - 1]
            || dot_bwd2.attrs.dot_rhs_contracting_dims != [rank - 2]
        {
            return None;
        }
        let (bwd_k_slot, _, _, bwd_k_trans) = index.peel_kv_source(k_in_slot, k_sh_bwd);
        if bwd_k_trans || bwd_k_slot != m.k_slot {
            return None;
        }

        // Peel optional `Convert(F32 -> Bf16)` on `dS_scaled`
        let mut cur = index.peel_identity(ds_in_slot);
        if let Some(cb) = index.get(cur)
            && cb.opcode == TpuOpCode::Convert
            && let Some(&src) = cb.operand_slots.first()
        {
            cur = index.peel_identity(src);
        }

        // Peel `* scale` (if `scale != 1.0`)
        let fwd_scale = f32::from_bits(m.attr.scale_bits);
        if (fwd_scale - 1.0_f32).abs() > 1.0e-6 {
            let mul_b = index.get(cur)?;
            if mul_b.opcode != TpuOpCode::MulF32 || mul_b.operand_slots.len() != 2 {
                return None;
            }
            let a = *mul_b.operand_slots.first()?;
            let b = *mul_b.operand_slots.get(1)?;
            if index
                .uniform_scalar_f32(b)
                .is_some_and(|c| (c - fwd_scale).abs() <= 1.0e-5)
            {
                cur = index.peel_identity(a);
            } else if index
                .uniform_scalar_f32(a)
                .is_some_and(|c| (c - fwd_scale).abs() <= 1.0e-5)
            {
                cur = index.peel_identity(b);
            } else {
                return None;
            }
        }

        // Peel optional causal/mask `Select(mask, raw_ds, 0.0)`
        if let Some(sel_b) = index.get(cur)
            && sel_b.opcode == TpuOpCode::Select
            && sel_b.operand_slots.len() == 3
            && index.uniform_scalar_f32(*sel_b.operand_slots.get(2)?) == Some(0.0_f32)
        {
            cur = index.peel_identity(*sel_b.operand_slots.get(1)?);
        }

        // Match `MulF32(diff_term, m.exp_slot)`
        let exp_mul = index.get(cur)?;
        if exp_mul.opcode != TpuOpCode::MulF32 || exp_mul.operand_slots.len() != 2 {
            return None;
        }
        let em0 = index.peel_identity(*exp_mul.operand_slots.first()?);
        let em1 = index.peel_identity(*exp_mul.operand_slots.get(1)?);
        let diff_slot = if em1 == m.exp_slot {
            em0
        } else if em0 == m.exp_slot {
            em1
        } else {
            return None;
        };

        // Match `AddF32` / `SubF32` combining `DivF32(dp, denom)` with `-D_i / denom`
        let add_b = index.get(diff_slot)?;
        if !matches!(add_b.opcode, TpuOpCode::AddF32 | TpuOpCode::SubF32)
            || add_b.operand_slots.len() != 2
        {
            return None;
        }
        for &term_raw in &add_b.operand_slots {
            let term_s = index.peel_identity(term_raw);
            if let Some(div_b) = index.get(term_s)
                && matches!(div_b.opcode, TpuOpCode::DivF32 | TpuOpCode::MulF32)
                && let Some(&dp_raw) = div_b.operand_slots.first()
            {
                let mut dp_s = index.peel_identity(dp_raw);
                if let Some(cb) = index.get(dp_s)
                    && cb.opcode == TpuOpCode::Convert
                    && let Some(&src) = cb.operand_slots.first()
                {
                    dp_s = index.peel_identity(src);
                }
                if let Some(dot_bwd1) = index.get(dp_s)
                    && dot_bwd1.opcode == TpuOpCode::DotGeneralF32
                    && let &[do_raw, v_raw] = dot_bwd1.operand_slots.as_slice()
                    && dot_bwd1.attrs.dot_lhs_batch_dims == expected_batch
                    && dot_bwd1.attrs.dot_rhs_batch_dims == expected_batch
                    && dot_bwd1.attrs.dot_lhs_contracting_dims == [rank - 1]
                    && dot_bwd1.attrs.dot_rhs_contracting_dims == [rank - 1]
                    && let [do_sh, v_sh, ..] = dot_bwd1.attrs.input_shapes.as_slice()
                {
                    let (val_src_slot, _, _, val_src_trans) = index.peel_kv_source(v_raw, v_sh);
                    if !val_src_trans && val_src_slot == m.v_slot && do_sh.dims == m.q_shape.dims {
                        return Some((index.peel_identity(do_raw), do_sh.clone()));
                    }
                }
            }
        }
        None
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
    let _ = eliminate_dead_bundles_bitvec(bundles, output_slots, false);
}

/// Unit tests covering `dot1` `Convert` peeling and autodiff backward `dQ` pattern fusion.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tiled_bundle_emitter_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::types::GqaHeadRatio;

    /// Builds a static TPU-tiled [`Shape`] for `et` and `dims`.
    ///
    /// # Arguments
    ///
    /// * `et` - Tensor [`ElementType`].
    /// * `dims` - Static dimension extents.
    fn mk_test_shape(et: ElementType, dims: &[i64]) -> Shape {
        Shape {
            element_type: et,
            dims: dims.to_vec(),
            dynamic_dims: vec![false; dims.len()],
            layout: MemoryLayout::default_tpu_tiled(dims.len()),
        }
    }

    /// Builds a [`TpuInstructionBundle`] with the given `opcode`, `ops`, `out`, and `attrs`.
    ///
    /// # Arguments
    ///
    /// * `opcode` - [`TpuOpCode`] variant.
    /// * `ops` - Input operand register slots.
    /// * `out` - Output register slot.
    /// * `attrs` - [`InstructionAttrs`] payload.
    fn mk_test_bundle(
        opcode: TpuOpCode,
        ops: &[usize],
        out: usize,
        attrs: InstructionAttrs,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: ops.to_vec(),
            output_slot: out,
            sync_flag_id: 0,
            attrs,
        }
    }

    /// Builds a scalar `ElementType::F32` `Constant` bundle defining `out` with value `val`.
    ///
    /// # Arguments
    ///
    /// * `out` - Output register slot.
    /// * `val` - Scalar `f32` constant value.
    fn mk_const_scalar_f32(out: usize, val: f32) -> TpuInstructionBundle {
        mk_test_bundle(
            TpuOpCode::Constant,
            &[],
            out,
            InstructionAttrs {
                constant_bytes: val.to_le_bytes().to_vec(),
                output_shape: Some(mk_test_shape(ElementType::F32, &[1])),
                ..InstructionAttrs::default()
            },
        )
    }

    /// Builds [`InstructionAttrs`] for a `DotGeneralF32` contraction.
    ///
    /// # Arguments
    ///
    /// * `in_lhs` - Left-hand operand [`Shape`].
    /// * `in_rhs` - Right-hand operand [`Shape`].
    /// * `out` - Optional output [`Shape`].
    /// * `batch` - Shared LHS/RHS batch axes.
    /// * `lhs_c` - LHS contracting axes.
    /// * `rhs_c` - RHS contracting axes.
    fn mk_dot_attrs(
        in_lhs: &Shape,
        in_rhs: &Shape,
        out: Option<Shape>,
        batch: &[usize],
        lhs_c: &[usize],
        rhs_c: &[usize],
    ) -> InstructionAttrs {
        InstructionAttrs {
            input_shapes: vec![in_lhs.clone(), in_rhs.clone()],
            output_shape: out,
            dot_lhs_batch_dims: batch.to_vec(),
            dot_rhs_batch_dims: batch.to_vec(),
            dot_lhs_contracting_dims: lhs_c.to_vec(),
            dot_rhs_contracting_dims: rhs_c.to_vec(),
            ..InstructionAttrs::default()
        }
    }

    /// Builds a 4D `[1, 2, 4, 8]` [`MatchedFlashAttention`] fixture with `scale`.
    ///
    /// # Arguments
    ///
    /// * `scale` - Forward score multiplier stored in `scale_bits`.
    fn mk_matched_fa_4d(scale: f32) -> MatchedFlashAttention {
        let qkv_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 8]);
        MatchedFlashAttention {
            dot2_bundle_idx: 0,
            exp_slot: 29,
            q_slot: 1,
            q_shape: qkv_sh.clone(),
            k_slot: 2,
            k_shape: qkv_sh.clone(),
            v_slot: 3,
            v_shape: qkv_sh,
            explicit_mask_slot: None,
            attr: FlashAttentionFusionAttr {
                batch_size: 1,
                num_q_heads: 2,
                num_kv_heads: 2,
                gqa_ratio: GqaHeadRatio(1),
                q_seq_len: 4,
                kv_seq_len: 4,
                head_dim: 8,
                scale_bits: scale.to_bits(),
                mask_kind: AttentionMaskKind::Unmasked,
                quantize_probs_bf16: false,
            },
            elided_repeats: 0,
        }
    }

    /// Builds a [`TpuInstructionBundle`] with default [`InstructionAttrs`].
    ///
    /// # Arguments
    ///
    /// * `opcode` - [`TpuOpCode`] variant.
    /// * `ops` - Input operand register slots.
    /// * `out` - Output register slot.
    fn mk_op_bundle(opcode: TpuOpCode, ops: &[usize], out: usize) -> TpuInstructionBundle {
        mk_test_bundle(opcode, ops, out, InstructionAttrs::default())
    }

    /// Builds a 1D last-axis reduction [`TpuInstructionBundle`] (`ReduceMax` or `ReduceSumF32`).
    ///
    /// # Arguments
    ///
    /// * `opcode` - Reduction [`TpuOpCode`].
    /// * `src` - Input score register slot.
    /// * `out` - Output reduced register slot.
    /// * `red_sh` - Output reduced [`Shape`].
    fn mk_reduce_last_axis(
        opcode: TpuOpCode,
        src: usize,
        out: usize,
        red_sh: &Shape,
    ) -> TpuInstructionBundle {
        mk_test_bundle(
            opcode,
            &[src],
            out,
            InstructionAttrs {
                reduce_dims: vec![1],
                output_shape: Some(red_sh.clone()),
                ..InstructionAttrs::default()
            },
        )
    }

    /// Exercises `dot1` `Convert` peeling (`Bf16`, `F32`, and empty operands) inside `try_match_at_dot2`.
    #[test]
    fn test_fuse_bundles_dot1_convert_peeling() {
        let q_sh = mk_test_shape(ElementType::F32, &[4, 8]);
        let sc_sh = mk_test_shape(ElementType::F32, &[4, 4]);
        let red_sh = mk_test_shape(ElementType::F32, &[4]);

        for (conv_ops, conv_et, expect_fused, expect_quant) in [
            (vec![20_usize], ElementType::Bf16, 1_usize, true),
            (vec![20_usize], ElementType::F32, 1_usize, false),
            (Vec::new(), ElementType::Bf16, 0_usize, false),
        ] {
            let mut bundles = vec![
                mk_const_scalar_f32(10, 0.5_f32),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[1, 2],
                    20,
                    mk_dot_attrs(&q_sh, &q_sh, Some(sc_sh.clone()), &[], &[1], &[1]),
                ),
                mk_test_bundle(
                    TpuOpCode::Convert,
                    &conv_ops,
                    21,
                    InstructionAttrs {
                        input_shapes: vec![mk_test_shape(conv_et, &[4, 4])],
                        output_shape: Some(sc_sh.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                mk_op_bundle(TpuOpCode::MulF32, &[21, 10], 22),
                mk_reduce_last_axis(TpuOpCode::ReduceMax, 22, 24, &red_sh),
                mk_op_bundle(TpuOpCode::SubF32, &[22, 24], 25),
                mk_op_bundle(TpuOpCode::ExpF32, &[25], 26),
                mk_reduce_last_axis(TpuOpCode::ReduceSumF32, 26, 27, &red_sh),
                mk_op_bundle(TpuOpCode::DivF32, &[26, 27], 28),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[28, 3],
                    29,
                    mk_dot_attrs(&sc_sh, &q_sh, Some(q_sh.clone()), &[], &[1], &[0]),
                ),
            ];
            let rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles_with_options(
                &mut bundles,
                &[29],
                16_384,
                false,
            );
            assert_eq!(rep.fused_attention_ops, expect_fused);
            if expect_fused == 1 {
                assert_eq!(
                    bundles
                        .first()
                        .and_then(|b| b.attrs.flash_attention.as_ref())
                        .map(|a| a.quantize_probs_bf16),
                    Some(expect_quant)
                );
            }
        }
    }

    /// Exercises end-to-end `fuse_instruction_bundles_with_options` autodiff `dQ` rewrites across
    /// unmasked (`Some(out_sh)`) and explicit-boolean-masked (`None` `out_sh`) subgraphs.
    #[test]
    fn test_fuse_bundles_autodiff_dq_rewrites() {
        let q_sh = mk_test_shape(ElementType::F32, &[4, 8]);
        let sc_sh = mk_test_shape(ElementType::F32, &[4, 4]);
        let red_sh = mk_test_shape(ElementType::F32, &[4]);
        let mask_sh = mk_test_shape(ElementType::Pred, &[4, 4]);

        for use_explicit_mask in [false, true] {
            let pre_softmax_slot = if use_explicit_mask {
                23_usize
            } else {
                22_usize
            };
            let bwd_out_shape = if use_explicit_mask {
                None
            } else {
                Some(q_sh.clone())
            };
            let mut bundles = vec![
                mk_const_scalar_f32(10, 0.5_f32),
                mk_const_scalar_f32(11, -1.0e9_f32),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[1, 2],
                    20,
                    mk_dot_attrs(&q_sh, &q_sh, Some(sc_sh.clone()), &[], &[1], &[1]),
                ),
                mk_op_bundle(TpuOpCode::MulF32, &[20, 10], 22),
                mk_test_bundle(
                    TpuOpCode::Select,
                    &[5, 22, 11],
                    23,
                    InstructionAttrs {
                        input_shapes: vec![mask_sh.clone(), sc_sh.clone(), sc_sh.clone()],
                        output_shape: Some(sc_sh.clone()),
                        ..InstructionAttrs::default()
                    },
                ),
                mk_reduce_last_axis(TpuOpCode::ReduceMax, pre_softmax_slot, 24, &red_sh),
                mk_op_bundle(TpuOpCode::SubF32, &[pre_softmax_slot, 24], 25),
                mk_op_bundle(TpuOpCode::ExpF32, &[25], 26),
                mk_reduce_last_axis(TpuOpCode::ReduceSumF32, 26, 27, &red_sh),
                mk_op_bundle(TpuOpCode::DivF32, &[26, 27], 28),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[28, 3],
                    29,
                    mk_dot_attrs(&sc_sh, &q_sh, Some(q_sh.clone()), &[], &[1], &[0]),
                ),
                mk_op_bundle(TpuOpCode::DotGeneralF32, &[1], 40),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[4, 3],
                    30,
                    mk_dot_attrs(&q_sh, &q_sh, Some(sc_sh.clone()), &[], &[1], &[1]),
                ),
                mk_op_bundle(TpuOpCode::DivF32, &[30, 27], 31),
                mk_op_bundle(TpuOpCode::SubF32, &[31, 99], 32),
                mk_op_bundle(TpuOpCode::MulF32, &[32, 26], 33),
                mk_op_bundle(TpuOpCode::MulF32, &[33, 10], 34),
                mk_test_bundle(
                    TpuOpCode::DotGeneralF32,
                    &[34, 2],
                    35,
                    mk_dot_attrs(&sc_sh, &q_sh, bwd_out_shape, &[], &[1], &[0]),
                ),
            ];
            let rep = FlashAttentionPatternFusionPass.fuse_instruction_bundles_with_options(
                &mut bundles,
                &[29, 35],
                16_384,
                false,
            );
            assert_eq!(rep.fused_attention_ops, 1);
            let bwd_b = bundles.iter().find(|b| b.output_slot == 35);
            assert!(bwd_b.is_some_and(|b| {
                b.opcode == TpuOpCode::CustomCall
                    && b.attrs.custom_call_target
                        == crate::hal::emulator::FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET
                    && b.operand_slots.len() == if use_explicit_mask { 5 } else { 4 }
            }));
        }
    }

    /// Exercises positive pattern variants of `try_match_autodiff_dq_at_dot` (RHS vs LHS scale,
    /// `scale == 1.0`, optional `Convert` on `dS` and `dp`, optional `Select`, `AddF32`/`SubF32`,
    /// `DivF32`/`MulF32`, and `exp_slot` on RHS vs LHS).
    #[test]
    fn test_try_match_autodiff_dq_positive_variants() {
        let qkv_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 8]);
        let sc_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 4]);

        // Variant P1: `scale = 0.5` on RHS, `Convert` on `dS`, `Select(..., 0.0)`, `em1 == exp_slot`,
        // `AddF32(ext_term, DivF32(Convert(dot_bwd1), denom))`
        let m_scaled = mk_matched_fa_4d(0.5_f32);
        let dot_bwd2_p1 = mk_test_bundle(
            TpuOpCode::DotGeneralF32,
            &[36, 2],
            37,
            mk_dot_attrs(&sc_sh, &qkv_sh, Some(qkv_sh.clone()), &[0, 1], &[3], &[2]),
        );
        let bundles_p1 = vec![
            mk_const_scalar_f32(10, 0.5_f32),
            mk_const_scalar_f32(12, 0.0_f32),
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 3],
                30,
                mk_dot_attrs(&qkv_sh, &qkv_sh, Some(sc_sh.clone()), &[0, 1], &[3], &[3]),
            ),
            mk_test_bundle(TpuOpCode::Convert, &[30], 31, InstructionAttrs::default()),
            mk_test_bundle(
                TpuOpCode::DivF32,
                &[31, 98],
                32,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::AddF32,
                &[99, 32],
                33,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[33, 29],
                34,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::Select,
                &[97, 34, 12],
                35,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[35, 10],
                38,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(TpuOpCode::Convert, &[38], 36, InstructionAttrs::default()),
            dot_bwd2_p1.clone(),
        ];
        let idx_p1 = BundleDefIndex::new(&bundles_p1);
        assert_eq!(
            FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                &idx_p1,
                &m_scaled,
                &dot_bwd2_p1
            )
            .map(|(s, _)| s),
            Some(4)
        );

        // Variant P2: `scale = 0.5` on LHS, no `Convert`, no `Select`, `em0 == exp_slot`,
        // `SubF32(NegF32, MulF32(dot_bwd1, inv_denom))`
        let dot_bwd2_p2 = mk_test_bundle(
            TpuOpCode::DotGeneralF32,
            &[35, 2],
            36,
            mk_dot_attrs(&sc_sh, &qkv_sh, Some(qkv_sh.clone()), &[0, 1], &[3], &[2]),
        );
        let bundles_p2 = vec![
            mk_const_scalar_f32(10, 0.5_f32),
            mk_test_bundle(TpuOpCode::NegF32, &[99], 28, InstructionAttrs::default()),
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 3],
                30,
                mk_dot_attrs(&qkv_sh, &qkv_sh, Some(sc_sh.clone()), &[0, 1], &[3], &[3]),
            ),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[30, 98],
                32,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::SubF32,
                &[28, 32],
                33,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[29, 33],
                34,
                InstructionAttrs::default(),
            ),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[10, 34],
                35,
                InstructionAttrs::default(),
            ),
            dot_bwd2_p2.clone(),
        ];
        let idx_p2 = BundleDefIndex::new(&bundles_p2);
        assert_eq!(
            FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                &idx_p2,
                &m_scaled,
                &dot_bwd2_p2
            )
            .map(|(s, _)| s),
            Some(4)
        );

        // Variant P3: `scale = 1.0` (skips scale `MulF32` peeling)
        let m_unit = mk_matched_fa_4d(1.0_f32);
        let dot_bwd2_p3 = mk_test_bundle(
            TpuOpCode::DotGeneralF32,
            &[34, 2],
            36,
            mk_dot_attrs(&sc_sh, &qkv_sh, Some(qkv_sh.clone()), &[0, 1], &[3], &[2]),
        );
        let idx_p3 = BundleDefIndex::new(&bundles_p2);
        assert_eq!(
            FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                &idx_p3,
                &m_unit,
                &dot_bwd2_p3
            )
            .map(|(s, _)| s),
            Some(4)
        );
    }

    /// Exercises early rejection branches in `try_match_autodiff_dq_at_dot` covering `dot_bwd2`
    /// axes, transposed/mismatched `K`, `Convert`/`MulF32` scale peeling, `Select`, and `exp_mul`.
    #[test]
    fn test_try_match_autodiff_dq_rejection_branches_head() {
        let qkv_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 8]);
        let sc_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 4]);
        let m_scaled = mk_matched_fa_4d(0.5_f32);
        let m_unit = mk_matched_fa_4d(1.0_f32);

        let base_bundles = vec![
            mk_const_scalar_f32(10, 0.5_f32),
            mk_const_scalar_f32(11, 2.0_f32),
            mk_test_bundle(
                TpuOpCode::Transpose,
                &[2],
                20,
                InstructionAttrs {
                    permutation: vec![0, 1, 3, 2],
                    output_shape: Some(mk_test_shape(ElementType::F32, &[1, 2, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            // Empty `Convert` on `dS`
            mk_test_bundle(TpuOpCode::Convert, &[], 21, InstructionAttrs::default()),
            // 1-operand `MulF32` for scale
            mk_test_bundle(TpuOpCode::MulF32, &[1], 22, InstructionAttrs::default()),
            // Wrong scale scalar on both operands
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[11, 11],
                23,
                InstructionAttrs::default(),
            ),
            // Valid scale `MulF32` wrapping undefined external `cur = 999`
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[999, 10],
                24,
                InstructionAttrs::default(),
            ),
            // 2-operand `Select` and non-zero false-branch `Select`
            mk_test_bundle(TpuOpCode::Select, &[1, 2], 25, InstructionAttrs::default()),
            mk_test_bundle(
                TpuOpCode::Select,
                &[1, 2, 11],
                26,
                InstructionAttrs::default(),
            ),
            // 1-operand `exp_mul` and `exp_mul` missing `m.exp_slot`
            mk_test_bundle(TpuOpCode::MulF32, &[29], 27, InstructionAttrs::default()),
            mk_test_bundle(
                TpuOpCode::MulF32,
                &[998, 999],
                28,
                InstructionAttrs::default(),
            ),
        ];
        let index = BundleDefIndex::new(&base_bundles);

        // `dot_bwd2` axis mismatches
        for (lhs_b, rhs_b, lhs_c, rhs_c) in [
            (vec![0_usize], vec![0, 1], vec![3], vec![2]),
            (vec![0, 1], vec![0], vec![3], vec![2]),
            (vec![0, 1], vec![0, 1], vec![2], vec![2]),
            (vec![0, 1], vec![0, 1], vec![3], vec![3]),
        ] {
            let mut attrs = mk_dot_attrs(&sc_sh, &qkv_sh, None, &[0, 1], &lhs_c, &rhs_c);
            attrs.dot_lhs_batch_dims = lhs_b;
            attrs.dot_rhs_batch_dims = rhs_b;
            let cand = mk_test_bundle(TpuOpCode::DotGeneralF32, &[21, 2], 50, attrs);
            assert!(
                FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                    &index, &m_scaled, &cand
                )
                .is_none()
            );
        }

        // Transposed `K` (`slot = 20`) and wrong `K` (`slot = 999`)
        for bad_k in [20_usize, 999] {
            let cand = mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[21, bad_k],
                50,
                mk_dot_attrs(&sc_sh, &qkv_sh, None, &[0, 1], &[3], &[2]),
            );
            assert!(
                FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                    &index, &m_scaled, &cand
                )
                .is_none()
            );
        }

        // Undefined `ds_in_slot`, empty `Convert`, 1-op scale `MulF32`, wrong scale, undefined post-scale
        for ds_slot in [999_usize, 21, 22, 23, 24] {
            let cand = mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[ds_slot, 2],
                50,
                mk_dot_attrs(&sc_sh, &qkv_sh, None, &[0, 1], &[3], &[2]),
            );
            assert!(
                FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                    &index, &m_scaled, &cand
                )
                .is_none()
            );
        }

        // `scale == 1.0`: 2-op `Select`, non-zero `Select`, 1-op `exp_mul`, mismatched `exp_slot`
        for ds_slot in [25_usize, 26, 27, 28] {
            let cand = mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[ds_slot, 2],
                50,
                mk_dot_attrs(&sc_sh, &qkv_sh, None, &[0, 1], &[3], &[2]),
            );
            assert!(
                FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                    &index, &m_unit, &cand
                )
                .is_none()
            );
        }
    }

    /// Exercises tail rejection branches in `try_match_autodiff_dq_at_dot` covering `add_b`,
    /// `div_b`, `Convert` on `dp`, `dot_bwd1` operands/axes/shapes, and `V` / `dO` validation.
    #[test]
    fn test_try_match_autodiff_dq_rejection_branches_tail() {
        let qkv_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 8]);
        let bad_do_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 4]);
        let sc_sh = mk_test_shape(ElementType::F32, &[1, 2, 4, 4]);
        let m_unit = mk_matched_fa_4d(1.0_f32);

        let mut bad_dots: Vec<TpuInstructionBundle> = vec![
            // 1-operand `DotGeneralF32`
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4],
                60,
                mk_dot_attrs(&qkv_sh, &qkv_sh, None, &[0, 1], &[3], &[3]),
            ),
            // `< 2` `input_shapes`
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 3],
                61,
                InstructionAttrs {
                    input_shapes: vec![qkv_sh.clone()],
                    dot_lhs_batch_dims: vec![0, 1],
                    dot_rhs_batch_dims: vec![0, 1],
                    dot_lhs_contracting_dims: vec![3],
                    dot_rhs_contracting_dims: vec![3],
                    ..InstructionAttrs::default()
                },
            ),
            // Transposed `V` (`slot = 19`), wrong `V` (`slot = 999`), wrong `do_sh.dims`
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 19],
                62,
                mk_dot_attrs(&qkv_sh, &qkv_sh, None, &[0, 1], &[3], &[3]),
            ),
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 999],
                63,
                mk_dot_attrs(&qkv_sh, &qkv_sh, None, &[0, 1], &[3], &[3]),
            ),
            mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 3],
                64,
                mk_dot_attrs(&bad_do_sh, &qkv_sh, None, &[0, 1], &[3], &[3]),
            ),
        ];
        for (idx_off, (lb, rb, lc, rc)) in [
            (vec![0_usize], vec![0, 1], vec![3], vec![3]),
            (vec![0, 1], vec![0], vec![3], vec![3]),
            (vec![0, 1], vec![0, 1], vec![2], vec![3]),
            (vec![0, 1], vec![0, 1], vec![3], vec![2]),
        ]
        .into_iter()
        .enumerate()
        {
            let mut attrs = mk_dot_attrs(&qkv_sh, &qkv_sh, None, &[0, 1], &lc, &rc);
            attrs.dot_lhs_batch_dims = lb;
            attrs.dot_rhs_batch_dims = rb;
            bad_dots.push(mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[4, 3],
                65 + idx_off,
                attrs,
            ));
        }

        let mut bundles = vec![
            mk_test_bundle(
                TpuOpCode::Transpose,
                &[3],
                19,
                InstructionAttrs {
                    permutation: vec![0, 1, 3, 2],
                    output_shape: Some(mk_test_shape(ElementType::F32, &[1, 2, 8, 4])),
                    ..InstructionAttrs::default()
                },
            ),
            // `diff_slot` with non-Add/Sub (`MaxF32`) and 1-operand `AddF32`
            mk_op_bundle(TpuOpCode::MaxF32, &[1, 2], 40),
            mk_op_bundle(TpuOpCode::MulF32, &[40, 29], 41),
            mk_op_bundle(TpuOpCode::AddF32, &[1], 42),
            mk_op_bundle(TpuOpCode::MulF32, &[42, 29], 43),
            // Empty `DivF32`, `DivF32` over undefined `dp_raw = 999`, and `DivF32` over empty `Convert`
            mk_op_bundle(TpuOpCode::DivF32, &[], 44),
            mk_op_bundle(TpuOpCode::DivF32, &[999, 998], 45),
            mk_op_bundle(TpuOpCode::AddF32, &[44, 45], 46),
            mk_op_bundle(TpuOpCode::MulF32, &[46, 29], 47),
            mk_op_bundle(TpuOpCode::Convert, &[], 48),
            mk_op_bundle(TpuOpCode::DivF32, &[48, 998], 49),
            mk_op_bundle(TpuOpCode::AddF32, &[49, 997], 50),
            mk_op_bundle(TpuOpCode::MulF32, &[50, 29], 51),
        ];
        bundles.extend(bad_dots);
        for dot_slot in 60..69_usize {
            let div_s = dot_slot + 20;
            let add_s = dot_slot + 40;
            let mul_s = dot_slot + 60;
            bundles.push(mk_op_bundle(TpuOpCode::DivF32, &[dot_slot, 998], div_s));
            bundles.push(mk_op_bundle(TpuOpCode::AddF32, &[div_s, 997], add_s));
            bundles.push(mk_op_bundle(TpuOpCode::MulF32, &[add_s, 29], mul_s));
        }

        let index = BundleDefIndex::new(&bundles);
        for ds_slot in [
            41_usize, 43, 47, 51, 120, 121, 122, 123, 124, 125, 126, 127, 128,
        ] {
            let cand = mk_test_bundle(
                TpuOpCode::DotGeneralF32,
                &[ds_slot, 2],
                200,
                mk_dot_attrs(&sc_sh, &qkv_sh, None, &[0, 1], &[3], &[2]),
            );
            assert!(
                FlashAttentionPatternFusionPass::try_match_autodiff_dq_at_dot(
                    &index, &m_unit, &cand
                )
                .is_none()
            );
        }
    }
}
