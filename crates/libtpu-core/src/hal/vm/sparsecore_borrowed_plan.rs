//! Demand-driven probed `SparseCore` optimizer step evaluation and borrowed register execution planner.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Evaluates a demand-driven [`ProbedSparseStepPlan`],
    ///
    /// validating all `n_rows` scatter IDs upfront while executing the deferred `Gather` + `FusedElementwise` optimizer step strictly on scatter positions matching `probe_ids`.
    ///
    /// # Arguments
    ///
    /// * `program` - Enclosing [`CompiledProgram`].
    /// * `plan` - Matched [`ProbedSparseStepPlan`] descriptor.
    /// * `sc_attr` - Fused [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`].
    /// * `idx_et` - Scatter index [`ElementType`].
    /// * `probe_et` - Probe index [`ElementType`].
    /// * `sc_op_refs` - Borrowed `[table, ids, step_placeholder, probe_ids]` slices.
    /// * `reg_borrowed` - Live borrowed register table.
    /// * `reduce_op` - Scatter combiner reduction op.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any scatter or probe index falls
    /// outside `0 .. sc_attr.table_rows`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn eval_probed_sparse_step_plan(
        program: &CompiledProgram,
        plan: &ProbedSparseStepPlan,
        sc_attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
        idx_et: ElementType,
        probe_et: ElementType,
        sc_op_refs: &[&[u8]],
        reg_borrowed: &[std::borrow::Cow<'_, [u8]>],
        reduce_op: CollectiveReductionOp,
    ) -> LibTpuResult<Vec<u8>> {
        let table_raw = sc_op_refs.first().copied().unwrap_or(&[]);
        let ids_raw = sc_op_refs.get(1).copied().unwrap_or(&[]);
        let probe_raw = sc_op_refs.get(3).copied().unwrap_or(&[]);
        let validated_ids =
            SimulatedTpuHal::decode_and_validate_sparsecore_ids(sc_attr, idx_et, ids_raw)?;
        let probe_ids = SimulatedTpuHal::decode_signed_index_vec(probe_et, probe_raw);
        let active_probe_ids: std::collections::HashSet<i64> = probe_ids.iter().copied().collect();
        let mut bloom = 0_u64;
        for &p in &probe_ids {
            let h = u64::from_ne_bytes(p.to_ne_bytes()).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
            bloom |= 1_u64 << h;
        }
        let mut matching_pos: Vec<usize> =
            Vec::with_capacity(probe_ids.len().min(validated_ids.len()));
        let mut sub_ids: Vec<i64> = Vec::with_capacity(probe_ids.len().min(validated_ids.len()));
        for (pos, &id_v) in validated_ids.iter().enumerate() {
            let h =
                u64::from_ne_bytes(id_v.to_ne_bytes()).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58;
            if (bloom & (1_u64 << h)) != 0 && active_probe_ids.contains(&id_v) {
                matching_pos.push(pos);
                sub_ids.push(id_v);
            }
        }
        let k_rows = matching_pos.len();
        let row_bytes = plan.width.saturating_mul(4);
        let sub_step_bytes = if k_rows == 0 {
            Vec::new()
        } else {
            let step_b = bundle_at(&program.instruction_bundles, plan.step_b_idx);
            let sub_elems = k_rows.saturating_mul(plan.width);
            let mut mini_step = step_b.clone();
            if let Some(ref mut out_sh) = mini_step.attrs.output_shape {
                out_sh.dims = vec![
                    i64::try_from(k_rows).unwrap_or(1),
                    i64::try_from(plan.width).unwrap_or(1),
                ];
                out_sh.dynamic_dims = vec![false, false];
            }
            if let Some(ref mut dag) = mini_step.attrs.fused_dag {
                let full_elems = dag.output_elems;
                dag.output_elems = sub_elems;
                for st in &mut dag.external_strides {
                    if st.repeat_inner == 1 && st.mod_len == full_elems {
                        st.mod_len = sub_elems;
                    }
                }
            }
            let mut mini_owned_ops: Vec<Vec<u8>> = Vec::with_capacity(step_b.operand_slots.len());
            for (ext_i, &op_slot) in step_b.operand_slots.iter().enumerate() {
                if let Some(&(_, g_b_idx)) =
                    plan.deferred_gathers.iter().find(|&&(ei, _)| ei == ext_i)
                {
                    let g_b = bundle_at(&program.instruction_bundles, g_b_idx);
                    let g_tbl = borrowed_reg_bytes(reg_borrowed, val_at(&g_b.operand_slots, 0, 0));
                    if let Some(ref g_sc_attr) = g_b.attrs.sparsecore_embedding_update {
                        let g_step_full =
                            borrowed_reg_bytes(reg_borrowed, val_at(&g_b.operand_slots, 2, 0));
                        let mut sub_g_step = vec![0_u8; k_rows.saturating_mul(row_bytes)];
                        for (d_sl, &src_pos) in
                            sub_g_step.chunks_exact_mut(row_bytes).zip(&matching_pos)
                        {
                            let s_off = src_pos.saturating_mul(row_bytes);
                            let s_sl = g_step_full.get(s_off..s_off + row_bytes).unwrap_or(&[]);
                            d_sl.get_mut(..s_sl.len())
                                .unwrap_or(&mut [])
                                .copy_from_slice(s_sl);
                        }
                        let mut sub_probe_raw = Vec::with_capacity(k_rows.saturating_mul(4));
                        for &sid in &sub_ids {
                            sub_probe_raw
                                .extend_from_slice(&i32::try_from(sid).unwrap_or(0).to_le_bytes());
                        }
                        let sub_sc_out = SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
                            g_sc_attr,
                            ElementType::F32,
                            ElementType::S32,
                            g_tbl,
                            &sub_ids,
                            &sub_g_step,
                            &sub_probe_raw,
                            g_b.attrs.reduce_op_kind,
                        )
                        .unwrap_or_default();
                        mini_owned_ops.push(sub_sc_out);
                    } else {
                        let g_idx_raw =
                            borrowed_reg_bytes(reg_borrowed, val_at(&g_b.operand_slots, 1, 0));
                        let g_rows = usize::try_from(val_at(
                            &shape_at(&g_b.attrs.input_shapes, 0).dims,
                            0,
                            0,
                        ))
                        .unwrap_or(1)
                        .max(1);
                        let max_r = g_rows.saturating_sub(1);
                        let mut sub_g_out = vec![0_u8; k_rows.saturating_mul(row_bytes)];
                        for (d_sl, &src_pos) in
                            sub_g_out.chunks_exact_mut(row_bytes).zip(&matching_pos)
                        {
                            let raw_r = g_idx_raw
                                .get(src_pos * 4..src_pos * 4 + 4)
                                .and_then(|s| s.first_chunk::<4>())
                                .map_or(0_i32, |&b4| i32::from_le_bytes(b4));
                            let clamped_r =
                                usize::try_from(raw_r.max(0)).unwrap_or(max_r).min(max_r);
                            let s_off = clamped_r.saturating_mul(row_bytes);
                            if let Some(s_sl) = g_tbl.get(s_off..s_off + row_bytes) {
                                d_sl.copy_from_slice(s_sl);
                            }
                        }
                        mini_owned_ops.push(sub_g_out);
                    }
                } else {
                    let full_raw = borrowed_reg_bytes(reg_borrowed, op_slot);
                    let is_scalar = step_b
                        .attrs
                        .fused_dag
                        .as_ref()
                        .and_then(|d| d.external_strides.get(ext_i))
                        .is_some_and(|st| st.mod_len == 1);
                    if is_scalar {
                        mini_owned_ops.push(full_raw.to_vec());
                    } else {
                        let mut sub_op = vec![0_u8; k_rows.saturating_mul(row_bytes)];
                        for (d_sl, &src_pos) in
                            sub_op.chunks_exact_mut(row_bytes).zip(&matching_pos)
                        {
                            let s_off = src_pos.saturating_mul(row_bytes);
                            if let Some(s_sl) = full_raw.get(s_off..s_off + row_bytes) {
                                d_sl.copy_from_slice(s_sl);
                            }
                        }
                        mini_owned_ops.push(sub_op);
                    }
                }
            }
            let mini_refs: Vec<&[u8]> = mini_owned_ops.iter().map(Vec::as_slice).collect();
            SimulatedTpuHal::eval_bundle_with_attrs(&mini_step, ElementType::F32, &mini_refs)
        };
        SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
            sc_attr,
            ElementType::F32,
            probe_et,
            table_raw,
            &sub_ids,
            &sub_step_bytes,
            probe_raw,
            reduce_op,
        )
    }

    /// Returns a zero-copy byte sub-slice of `src_sl` when `attrs` describes a unit-stride
    /// leading-axis slice (`[start0..limit0, 0..d1, ..., 0..dk]`) over byte-aligned elements.
    ///
    /// # Arguments
    ///
    /// * `src_sl` - Contiguous source operand byte slice.
    /// * `attrs` - `Slice` [`crate::compiler::InstructionAttrs`].
    pub(super) fn try_contiguous_leading_slice<'a>(
        src_sl: &'a [u8],
        attrs: &crate::compiler::InstructionAttrs,
    ) -> Option<&'a [u8]> {
        let in_sh = attrs.input_shapes.first()?;
        let out_sh = attrs.output_shape.as_ref()?;
        let elem_bits = in_sh.element_type.bit_size();
        let lead_dim = usize::try_from(*in_sh.dims.first()?).ok()?.max(1);
        let start0 = *attrs.slice_starts.first()?;
        let limit0 = *attrs.slice_limits.first()?;
        let is_contiguous_rows = attrs.slice_starts.len() == in_sh.dims.len()
            && attrs.slice_limits.len() == in_sh.dims.len()
            && attrs.slice_strides.iter().all(|&s| s == 1)
            && in_sh.element_type == out_sh.element_type
            && elem_bits >= 8
            && start0 <= limit0
            && limit0 <= lead_dim
            && in_sh
                .dims
                .iter()
                .skip(1)
                .zip(attrs.slice_starts.iter().skip(1))
                .zip(attrs.slice_limits.iter().skip(1))
                .all(|((&d, &st), &lim)| st == 0 && i64::try_from(lim).ok() == Some(d));
        if !is_contiguous_rows {
            return None;
        }
        let row_bytes = (in_sh.element_count() / lead_dim) * (elem_bits / 8);
        src_sl.get(start0 * row_bytes..limit0 * row_bytes)
    }

    /// Evaluates or fetches from a 16-slot thread-local cache an immutable non-contiguous `Slice` over a stationary HBM slab (`src_tok`),
    ///
    /// registering its output slab token for GEMM panel hits.
    ///
    /// # Arguments
    ///
    /// * `program_hash64` - Non-zero sealed program hash (`CompiledProgram::sealed_resident_hash64`).
    /// * `src_tok` - Source [`super::emulator::core_engine::lookup_immutable_hbm_slab_token`] ID.
    /// * `b_idx` - Instruction bundle index within `program.instruction_bundles`.
    /// * `bundle` - `Slice` [`TpuInstructionBundle`].
    /// * `bundle_et` - Output [`ElementType`].
    /// * `src_sl` - Borrowed source HBM byte slice.
    pub(super) fn resolve_stationary_borrowed_slice(
        program_hash64: u64,
        src_tok: u64,
        b_idx: usize,
        bundle: &TpuInstructionBundle,
        bundle_et: ElementType,
        src_sl: &[u8],
    ) -> std::rc::Rc<RegisteredStationarySlice> {
        thread_local! {
            /// Direct-mapped 16-slot thread-local cache of stationary `Slice` outputs.
            pub(super) static SLICE_TLS_CACHE: RefCell<[StationarySliceCacheSlot; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let key = (program_hash64, src_tok, b_idx);
        let slot_idx =
            usize::try_from((program_hash64 ^ src_tok ^ u64::try_from(b_idx).unwrap_or(0)) & 15)
                .unwrap_or(0);
        SLICE_TLS_CACHE.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let built = std::rc::Rc::new(RegisteredStationarySlice::new(
                SimulatedTpuHal::eval_bundle_with_attrs(bundle, bundle_et, &[src_sl]),
            ));
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&built)));
            }
            built
        })
    }

    /// Resolves (and memoizes in thread-local storage for sealed resident programs) the borrowed
    /// register execution plan computed by [`Self::compute_borrowed_exec_plan`].
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being evaluated.
    /// * `num_inputs` - Entry parameter count (`0 .. num_inputs` are never recycled early).
    /// * `reg_len` - Total register table capacity.
    #[allow(clippy::type_complexity)]
    pub(super) fn resolve_borrowed_exec_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        reg_len: usize,
    ) -> std::rc::Rc<(Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>)> {
        type PlanTuple = (Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>);
        type PlanCacheKey = (u64, usize, usize, usize);
        thread_local! {
            /// Direct-mapped 16-slot thread-local cache of borrowed execution plans for sealed programs.
            pub(super) static PLAN_TLS_CACHE: RefCell<[Option<(PlanCacheKey, std::rc::Rc<PlanTuple>)>; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let hash = program.sealed_resident_hash64;
        if hash == 0 {
            return std::rc::Rc::new(Self::compute_borrowed_exec_plan(
                program, num_inputs, reg_len,
            ));
        }
        let key: PlanCacheKey = (hash, program.instruction_bundles.len(), num_inputs, reg_len);
        let slot_idx = usize::try_from(hash & 15).unwrap_or(0);
        PLAN_TLS_CACHE.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let built = std::rc::Rc::new(Self::compute_borrowed_exec_plan(
                program, num_inputs, reg_len,
            ));
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&built)));
            }
            built
        })
    }

    /// Computes `(elide_splat_bcast, last_use_bundle_idx, deferred_bundle_mask, probed_step_plans)`
    /// for [`Self::execute_compiled_program_borrowed_slices_with_donations`]:
    ///
    /// 1. `elide_splat_bcast[b_idx]`: `true` when bundle `b_idx` is a `>= 16`-element scalar
    ///    `BroadcastInDim` (`F32 | S32 | U32 | Pred`) whose consumers all natively broadcast `1`-element
    ///    operands alongside a full-length (`>= 16`) non-elided sibling operand.
    /// 2. `last_use_bundle_idx[slot]`: last bundle index reading temporary register `slot` (`>= num_inputs`),
    ///    enabling immediate intra-program `>= 64 MiB` slab recycling.
    /// 3. `deferred_bundle_mask` & `probed_step_plans`: demand-driven probed-row evaluation of
    ///    single-consumer `Gather` + `FusedElementwise` optimizer steps feeding a probed
    ///    `SparseCoreEmbeddingUpdateFused` (`has_probe_gather == true`).
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being evaluated.
    /// * `num_inputs` - Entry parameter count (`0 .. num_inputs` are never recycled early).
    /// * `reg_len` - Total register table capacity.
    #[allow(clippy::too_many_lines, clippy::type_complexity)]
    pub(super) fn compute_borrowed_exec_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        reg_len: usize,
    ) -> (Vec<bool>, Vec<usize>, Vec<bool>, Vec<ProbedSparseStepPlan>) {
        use crate::compiler::TpuOpCode;
        let bundles = &program.instruction_bundles;
        let mut last_use = vec![usize::MAX; reg_len];
        let mut use_counts = vec![0_usize; reg_len];
        let mut def_bundle = vec![None; reg_len];
        for (b_idx, b) in bundles.iter().enumerate() {
            set_val_at(&mut def_bundle, b.output_slot, Some(b_idx));
            for &op_s in &b.operand_slots {
                let prev_uc = val_at(&use_counts, op_s, 0);
                set_val_at(&mut use_counts, op_s, prev_uc + 1);
                if op_s >= num_inputs {
                    set_val_at(&mut last_use, op_s, b_idx);
                }
            }
        }
        for &out_s in &program.output_slots {
            set_val_at(&mut last_use, out_s, usize::MAX);
        }
        bundles.last().into_iter().for_each(|last_b| {
            set_val_at(&mut last_use, last_b.output_slot, usize::MAX);
        });

        let mut elide_splat = vec![false; bundles.len()];
        let mut elided_slots = std::collections::BTreeSet::new();
        for (b_idx, b) in bundles.iter().enumerate() {
            let is_candidate = b.opcode == TpuOpCode::BroadcastInDim
                && b.operand_slots.len() == 1
                && b.attrs.broadcast_dims.is_empty()
                && !program.output_slots.contains(&b.output_slot)
                && b.attrs
                    .input_shapes
                    .first()
                    .is_some_and(|s| s.element_count() == 1)
                && b.attrs.output_shape.as_ref().is_some_and(|s| {
                    s.element_count() >= 16
                        && matches!(
                            s.element_type,
                            ElementType::F32
                                | ElementType::S32
                                | ElementType::U32
                                | ElementType::Pred
                        )
                });
            if is_candidate {
                let slot = b.output_slot;
                let mut has_consumer = false;
                let all_safe = bundles.get(b_idx + 1..).unwrap_or(&[]).iter().all(|cb| {
                    if !cb.operand_slots.contains(&slot) {
                        return true;
                    }
                    has_consumer = true;
                    let op_ok = matches!(
                        cb.opcode,
                        TpuOpCode::AddF32
                            | TpuOpCode::AddS32
                            | TpuOpCode::SubF32
                            | TpuOpCode::MulF32
                            | TpuOpCode::DivF32
                            | TpuOpCode::Rem
                            | TpuOpCode::MaxF32
                            | TpuOpCode::MinF32
                            | TpuOpCode::And
                            | TpuOpCode::Or
                            | TpuOpCode::XorBytes
                            | TpuOpCode::CompareEq
                            | TpuOpCode::CompareLt
                            | TpuOpCode::CompareGt
                    );
                    let sibling_full = cb.operand_slots.len() == 2
                        && cb.operand_slots.iter().enumerate().any(|(pos, &os)| {
                            os != slot
                                && !elided_slots.contains(&os)
                                && cb
                                    .attrs
                                    .input_shapes
                                    .get(pos)
                                    .is_some_and(|sh| sh.element_count() >= 16)
                        });
                    op_ok && sibling_full
                });
                if has_consumer && all_safe {
                    set_val_at(&mut elide_splat, b_idx, true);
                    elided_slots.insert(slot);
                }
            }
        }

        let mut deferred_mask = vec![false; bundles.len()];
        let mut probed_plans: Vec<ProbedSparseStepPlan> = Vec::new();
        for (sc_idx, sc_b) in bundles.iter().enumerate() {
            if sc_b.opcode != TpuOpCode::SparseCoreEmbeddingUpdateFused {
                continue;
            }
            let Some(ref sc_attr) = sc_b.attrs.sparsecore_embedding_update else {
                continue;
            };
            let tbl_is_f32 = sc_b
                .attrs
                .input_shapes
                .first()
                .is_some_and(|s| s.element_type == ElementType::F32);
            if !sc_attr.has_probe_gather || !tbl_is_f32 || sc_attr.feature_width == 0 {
                continue;
            }
            let width = sc_attr.feature_width;
            let Some(&step_slot) = sc_b.operand_slots.get(2) else {
                continue;
            };
            if step_slot < num_inputs
                || program.output_slots.contains(&step_slot)
                || use_counts.get(step_slot).copied() != Some(1)
            {
                continue;
            }
            let Some(step_b_idx) = def_bundle.get(step_slot).copied().flatten() else {
                continue;
            };
            if step_b_idx >= sc_idx {
                continue;
            }
            let step_b = bundle_at(bundles, step_b_idx);
            if step_b.opcode != TpuOpCode::FusedElementwise
                || step_b
                    .attrs
                    .output_shape
                    .as_ref()
                    .is_none_or(|s| s.element_type != ElementType::F32)
            {
                continue;
            }
            let Some(ref dag) = step_b.attrs.fused_dag else {
                continue;
            };
            if (dag.output_elems % width) != 0 {
                continue;
            }
            let n_rows = dag.output_elems / width;
            if n_rows < 32
                || !dag.external_strides.iter().all(|st| {
                    st.mod_len == 1 || (st.repeat_inner == 1 && st.mod_len == dag.output_elems)
                })
                || !step_b.attrs.input_shapes.iter().all(|s| {
                    s.element_type == ElementType::F32
                        && (s.element_count() == 1 || s.element_count() == dag.output_elems)
                })
            {
                continue;
            }
            let sc_ids_slot = val_at(&sc_b.operand_slots, 1, usize::MAX);
            let mut deferred_gathers: Vec<(usize, usize)> = Vec::new();
            for (ext_i, &op_s) in step_b.operand_slots.iter().enumerate() {
                if op_s >= num_inputs
                    && !program.output_slots.contains(&op_s)
                    && use_counts.get(op_s).copied() == Some(1)
                    && let Some(g_idx) = def_bundle.get(op_s).copied().flatten()
                    && g_idx < step_b_idx
                {
                    let g_b = bundle_at(bundles, g_idx);
                    let is_2d_f32_row_gather = g_b.opcode == TpuOpCode::Gather
                        && g_b.operand_slots.len() == 2
                        && g_b.attrs.gather_operand_batching_dims.is_empty()
                        && matches!(g_b.attrs.collapsed_slice_dims.as_slice(), [] | [0])
                        && matches!(g_b.attrs.gather_start_index_map.as_slice(), [] | [0])
                        && g_b.attrs.gather_slice_sizes.first().copied().unwrap_or(1) == 1
                        && g_b
                            .attrs
                            .gather_slice_sizes
                            .get(1)
                            .copied()
                            .unwrap_or(width)
                            == width
                        && g_b.attrs.input_shapes.first().is_some_and(|s| {
                            s.element_type == ElementType::F32
                                && s.dims.len() == 2
                                && usize::try_from(s.dims.get(1).copied().unwrap_or(0)).ok()
                                    == Some(width)
                        })
                        && g_b.attrs.input_shapes.get(1).is_some_and(|s| {
                            s.element_type == ElementType::S32 && s.element_count() == n_rows
                        });
                    let is_self_probed_f32_sc = g_b.opcode
                        == TpuOpCode::SparseCoreEmbeddingUpdateFused
                        && (
                            g_b.operand_slots.len(),
                            val_at(&g_b.operand_slots, 1, usize::MAX),
                            val_at(&g_b.operand_slots, 3, usize::MAX),
                            shape_at(&g_b.attrs.input_shapes, 0).element_type,
                        ) == (4, sc_ids_slot, sc_ids_slot, ElementType::F32)
                        && g_b
                            .attrs
                            .sparsecore_embedding_update
                            .as_ref()
                            .is_some_and(|ga| {
                                (
                                    ga.has_probe_gather,
                                    ga.table_rows,
                                    ga.feature_width,
                                    ga.probe_col_start,
                                    ga.probe_col_limit,
                                    ga.probe_col_stride,
                                ) == (true, sc_attr.table_rows, width, 0, width, 1)
                            });
                    if is_2d_f32_row_gather || is_self_probed_f32_sc {
                        deferred_gathers.push((ext_i, g_idx));
                    }
                }
            }
            for &op_s in step_b.operand_slots.iter().chain(
                deferred_gathers
                    .iter()
                    .flat_map(|&(_, g_idx)| bundle_at(bundles, g_idx).operand_slots.iter()),
            ) {
                if op_s >= num_inputs {
                    let cur = val_at(&last_use, op_s, usize::MAX);
                    set_val_at(&mut last_use, op_s, cur.max(sc_idx));
                }
            }
            for &(_, g_idx) in &deferred_gathers {
                set_val_at(&mut deferred_mask, g_idx, true);
            }
            set_val_at(&mut deferred_mask, step_b_idx, true);
            probed_plans.push(ProbedSparseStepPlan {
                sc_b_idx: sc_idx,
                step_b_idx,
                deferred_gathers,
                width,
            });
        }
        (elide_splat, last_use, deferred_mask, probed_plans)
    }

    /// Validates `[0, table_rows)` index bounds for any [`crate::compiler::opcode::TpuOpCode::SparseCoreEmbeddingUpdateFused`] instruction whose scatter `ids` / `probe_ids`
    ///
    /// come directly from entry parameter buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] being executed.
    /// * `input_slices` - Entry parameter byte slices.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any parameter-supplied scatter or
    /// probe index falls outside `0 .. attr.table_rows`.
    pub fn validate_program_embedding_bounds(
        program: &CompiledProgram,
        input_slices: &[&[u8]],
    ) -> LibTpuResult<()> {
        for bundle in &program.instruction_bundles {
            if bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                && emulator::is_paged_kv_decode_custom_call_target(
                    bundle.attrs.custom_call_target.as_str(),
                )
            {
                let (spec, is_combined_kv) =
                    emulator::PagedKvDecodeAttentionSpec::from_instruction_attrs(&bundle.attrs)?;
                let bt_ord = if is_combined_kv { 2 } else { 3 };
                let cl_ord = if is_combined_kv { 3 } else { 4 };
                if let (Some(&bt_slot), Some(&cl_slot)) = (
                    bundle.operand_slots.get(bt_ord),
                    bundle.operand_slots.get(cl_ord),
                ) && let (Some(&bt_raw), Some(&cl_raw)) =
                    (input_slices.get(bt_slot), input_slices.get(cl_slot))
                {
                    let bt_vec = emulator::decode_le_i32_vec(bt_raw);
                    let cl_vec = emulator::decode_le_i32_vec(cl_raw);
                    emulator::validate_paged_kv_block_tables(&spec, &bt_vec, &cl_vec)?;
                }
                continue;
            }
            if bundle.opcode != crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused {
                continue;
            }
            let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update else {
                continue;
            };
            let rows_i64 = i64::try_from(sc_attr.table_rows).unwrap_or(i64::MAX);
            if let Some(&ids_slot) = bundle.operand_slots.get(1)
                && let Some(&ids_raw) = input_slices.get(ids_slot)
            {
                let idx_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(ElementType::S32, |s| s.element_type);
                for idx in SimulatedTpuHal::decode_signed_index_vec(idx_et, ids_raw) {
                    if idx < 0 || idx >= rows_i64 {
                        return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                            crate::error::EmbeddingScatterBoundsDetail {
                                table_rows: sc_attr.table_rows,
                                feature_width: sc_attr.feature_width,
                                offending_index: idx,
                                reason: String::from(
                                    "Scatter row index out of embedding table bounds",
                                ),
                            },
                        )));
                    }
                }
            }
            if sc_attr.has_probe_gather
                && let Some(&probe_slot) = bundle.operand_slots.get(3)
                && let Some(&probe_raw) = input_slices.get(probe_slot)
            {
                let probe_et = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(ElementType::S32, |s| s.element_type);
                for p_idx in SimulatedTpuHal::decode_signed_index_vec(probe_et, probe_raw) {
                    if p_idx < 0 || p_idx >= rows_i64 {
                        return Err(LibTpuError::EmbeddingScatterBoundsError(Box::new(
                            crate::error::EmbeddingScatterBoundsDetail {
                                table_rows: sc_attr.table_rows,
                                feature_width: sc_attr.feature_width,
                                offending_index: p_idx,
                                reason: String::from(
                                    "Probe gather index out of embedding table bounds",
                                ),
                            },
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Executes a [`CompiledProgram`] across `input_buffers` and returns `output_count` output buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] containing VLIW instruction bundles and output slot mappings.
    /// * `input_buffers` - Input HBM tensor byte buffers transferred into VMEM slots `0..inputs.len()`.
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    pub fn execute_compiled_program(
        &mut self,
        program: &CompiledProgram,
        input_buffers: Vec<Vec<u8>>,
        output_count: usize,
    ) -> Vec<Vec<u8>> {
        let typed_inputs: Vec<TypedRegisterSlot> = input_buffers
            .into_iter()
            .map(TypedRegisterSlot::Bytes)
            .collect();
        self.execute_compiled_program_typed_slots(program, typed_inputs, output_count)
    }

    /// Executes a [`CompiledProgram`] with strict output-slot validation, returning
    /// [`LibTpuError::ExecutionFailed`] if any declared `output_slots` index is out of bounds or empty.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `input_buffers` - Input HBM tensor byte buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ExecutionFailed`] if `program.output_slots` is empty or references an
    /// unpopulated register slot.
    pub fn execute(
        &mut self,
        program: &CompiledProgram,
        input_buffers: Vec<Vec<u8>>,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        if program.output_slots.is_empty() {
            return Err(LibTpuError::ExecutionFailed {
                device_id: 0,
                reason: String::from("CompiledProgram has no declared output_slots"),
            });
        }
        let max_produced_slot = Self::max_slot_in_bundles(&program.instruction_bundles);
        for &slot in &program.output_slots {
            if slot > max_produced_slot.max(input_buffers.len().saturating_sub(1)) {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: 0,
                    reason: format!(
                        "Output slot {slot} exceeds maximum populated VM register slot {max_produced_slot}"
                    ),
                });
            }
        }
        Ok(self.execute_compiled_program(program, input_buffers, program.output_slots.len()))
    }
}
