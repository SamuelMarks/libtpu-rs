//! Top-level `CompiledProgram` typed-slot and zero-copy borrowed-slice HBM execution engines.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl TpuCoreVmState {
    /// Executes a [`CompiledProgram`] across pre-staged [`TypedRegisterSlot`] inputs and returns
    /// `output_count` output buffers, reusing thread-local [`ExecutionScratchPool`] buffers.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to execute.
    /// * `typed_inputs` - Pre-staged [`TypedRegisterSlot`] parameter slots (`0..inputs.len()`).
    /// * `output_count` - Number of output tensor buffers requested by the caller.
    #[allow(clippy::too_many_lines)]
    pub fn execute_compiled_program_typed_slots(
        &mut self,
        program: &CompiledProgram,
        typed_inputs: Vec<TypedRegisterSlot>,
        output_count: usize,
    ) -> Vec<Vec<u8>> {
        record_host_vm_bundle_executions(
            u64::try_from(program.instruction_bundles.len().max(1)).unwrap_or(1),
        );
        let default_elem_type = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let needs_fallback = output_count > program.output_slots.len();
        let liveness_plan =
            Self::resolve_typed_liveness_plan(program, typed_inputs.len(), output_count);
        let (total_slots, ref slot_last_uses) = *liveness_plan;

        ExecutionScratchPool::with_thread_local(|pool| {
            let mut typed_regs = typed_inputs;
            for (in_slot, slot_val) in typed_regs.iter().enumerate() {
                let word0 = Self::read_typed_reg_u32_word(slot_val, 0);
                set_val_at(&mut self.vreg_words, in_slot & 63, word0);
                set_val_at(&mut self.vmem_words, in_slot & 255, word0);
            }
            typed_regs.resize_with(total_slots, TypedRegisterSlot::default);
            let mut last_result = Vec::new();

            self.step_typed_bundle_list_with_liveness(
                &program.instruction_bundles,
                default_elem_type,
                &mut typed_regs,
                pool,
                &mut last_result,
                Some((0, slot_last_uses)),
            );

            if needs_fallback && last_result.is_empty() {
                let fallback_slot = program
                    .instruction_bundles
                    .last()
                    .map_or(0, |b| b.output_slot);
                last_result = typed_regs
                    .get(fallback_slot)
                    .map_or_else(Vec::new, |reg_val| reg_val.to_le_bytes_pooled(pool));
            }

            let mut outputs = Vec::with_capacity(output_count);
            for out_idx in 0..output_count {
                if let Some((&slot, reg)) = program
                    .output_slots
                    .get(out_idx)
                    .and_then(|s| typed_regs.get_mut(*s).map(|r| (s, r)))
                {
                    let remaining = program.output_slots.get(out_idx + 1..).unwrap_or(&[]);
                    if out_idx + 1 == output_count || !remaining.contains(&slot) {
                        let taken = std::mem::take(reg);
                        outputs.push(taken.into_le_bytes_vec(pool));
                    } else {
                        outputs.push(reg.to_le_bytes_pooled(pool));
                    }
                } else {
                    outputs.push(last_result.clone());
                }
            }
            pool.recycle_bytes(last_result);
            for rem in typed_regs {
                pool.recycle_slot(rem);
            }
            outputs
        })
    }

    /// Resolves `(total_slots, slot_last_uses)` for [`Self::execute_compiled_program_typed_slots`],
    /// memoizing liveness vectors in a 16-slot thread-local cache for sealed programs.
    ///
    /// # Arguments
    ///
    /// * `program` - Executed [`CompiledProgram`].
    /// * `num_inputs` - Count of staged input [`TypedRegisterSlot`]s.
    /// * `output_count` - Number of output buffers requested by the caller.
    pub(super) fn resolve_typed_liveness_plan(
        program: &CompiledProgram,
        num_inputs: usize,
        output_count: usize,
    ) -> std::rc::Rc<(usize, Vec<usize>)> {
        /// Cached `(total_slots, slot_last_uses)` liveness vector pair.
        type LivenessPlan = (usize, Vec<usize>);
        /// Cache key `(sealed_hash64, bundle_count, num_inputs, output_count)`.
        type LivenessKey = (u64, usize, usize, usize);
        /// Single direct-mapped TLS cache slot entry.
        type LivenessCacheSlot = Option<(LivenessKey, std::rc::Rc<LivenessPlan>)>;
        thread_local! {
            /// Direct-mapped 16-slot thread-local liveness cache for sealed typed-register programs.
            pub(super) static TYPED_LIVENESS_TLS: RefCell<[LivenessCacheSlot; 16]> =
                const { RefCell::new([const { None }; 16]) };
        }
        let build = || -> LivenessPlan {
            let max_slot = Self::max_slot_in_bundles(&program.instruction_bundles)
                .max(program.output_slots.iter().copied().max().unwrap_or(0));
            let total_slots = (max_slot + 1).max(num_inputs);
            let mut slot_last_uses = Self::compute_top_level_slot_last_uses(
                &program.instruction_bundles,
                &program.output_slots,
                total_slots,
            );
            if output_count > program.output_slots.len() {
                slot_last_uses
                    .iter_mut()
                    .take(1)
                    .for_each(|cell0| *cell0 = usize::MAX);
                if let Some(cell_last) = program
                    .instruction_bundles
                    .last()
                    .and_then(|last_b| slot_last_uses.get_mut(last_b.output_slot))
                {
                    *cell_last = usize::MAX;
                }
            }
            (total_slots, slot_last_uses)
        };
        let hash = program.sealed_resident_hash64;
        if hash == 0 {
            return std::rc::Rc::new(build());
        }
        let key: LivenessKey = (
            hash,
            program.instruction_bundles.len(),
            num_inputs,
            output_count,
        );
        let slot_idx = usize::try_from(hash & 15).unwrap_or(0);
        TYPED_LIVENESS_TLS.with(|cell| {
            if let Some(Some((cached_key, cached_rc))) = cell.borrow().get(slot_idx)
                && *cached_key == key
            {
                return std::rc::Rc::clone(cached_rc);
            }
            let plan_rc = std::rc::Rc::new(build());
            for slot in cell.borrow_mut().iter_mut().skip(slot_idx).take(1) {
                *slot = Some((key, std::rc::Rc::clone(&plan_rc)));
            }
            plan_rc
        })
    }

    /// Checks whether `program` can execute zero-copy over borrowed `&[u8]` parameter slices via [`Self::execute_compiled_program_borrowed_slices`] without cloning
    ///
    /// multi-gigabyte inputs.
    ///
    /// # Arguments
    ///
    /// * `program` - Candidate [`CompiledProgram`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn can_execute_program_with_borrowed_slices(program: &CompiledProgram) -> bool {
        use crate::compiler::TpuOpCode;
        if program.instruction_bundles.is_empty()
            || program.instruction_bundles.iter().any(|b| {
                !b.attrs.extra_output_shapes.is_empty()
                    || (!b.attrs.sub_computations.is_empty()
                        && !matches!(
                            b.opcode,
                            TpuOpCode::AllReduceSumF32
                                | TpuOpCode::ReduceScatter
                                | TpuOpCode::ReduceSumF32
                                | TpuOpCode::ReduceMax
                                | TpuOpCode::ReduceMin
                                | TpuOpCode::Scatter
                                | TpuOpCode::SparseCoreEmbeddingUpdateFused
                                | TpuOpCode::SelectAndScatter
                        ))
                    || matches!(
                        b.opcode,
                        TpuOpCode::While
                            | TpuOpCode::Conditional
                            | TpuOpCode::Send
                            | TpuOpCode::Recv
                            | TpuOpCode::Sort
                            | TpuOpCode::TopK
                            | TpuOpCode::RngBitGenerator
                    )
            })
        {
            return false;
        }
        if program.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::SparseCoreEmbeddingUpdateFused
                    | TpuOpCode::SlicedDiagonalDot
                    | TpuOpCode::FlashAttentionFused
            )
        }) {
            return true;
        }
        let default_et = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        program.instruction_bundles.iter().all(|b| {
            if b.attrs.reduce_dims.is_empty()
                && b.attrs
                    .output_shape
                    .as_ref()
                    .is_some_and(|s| s.element_count() <= 16)
            {
                return true;
            }
            let out_et = b
                .attrs
                .output_shape
                .as_ref()
                .map_or(default_et, |s| s.element_type);
            match b.opcode {
                TpuOpCode::Reshape
                | TpuOpCode::Identity
                | TpuOpCode::OutboundDma
                | TpuOpCode::WaitDma
                | TpuOpCode::FusedElementwise
                | TpuOpCode::Threefry2x32Fused
                | TpuOpCode::BitcastConvert
                | TpuOpCode::Constant
                | TpuOpCode::BroadcastInDim
                | TpuOpCode::AddF32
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
                | TpuOpCode::Select
                | TpuOpCode::Clamp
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
                | TpuOpCode::ReduceSumF32
                | TpuOpCode::ReduceMax
                | TpuOpCode::ReduceMin => true,
                TpuOpCode::Iota => {
                    matches!(
                        out_et,
                        ElementType::F32 | ElementType::S32 | ElementType::U32
                    )
                }
                TpuOpCode::DotGeneralF32 => {
                    let in_et = b
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(out_et, |s| s.element_type);
                    let dag_ok = b.attrs.fused_dag.as_ref().is_none_or(|d| {
                        out_et == ElementType::F32
                            && d.kind == crate::types::FusionKind::OutputDotEpilogue
                            && !d.ops.is_empty()
                    });
                    dag_ok
                        && b.attrs.ironwood_mx_dot.is_none()
                        && matches!(
                            (in_et, out_et),
                            (
                                ElementType::F32
                                    | ElementType::Bf16
                                    | ElementType::F16
                                    | ElementType::F8E4M3Fn
                                    | ElementType::F8E5M2
                                    | ElementType::S8,
                                ElementType::F32 | ElementType::Bf16
                            )
                        )
                }
                TpuOpCode::Convert => {
                    let in_et = b
                        .attrs
                        .input_shapes
                        .first()
                        .map_or(out_et, |s| s.element_type);
                    matches!(
                        (in_et, out_et),
                        (
                            ElementType::F32
                                | ElementType::Bf16
                                | ElementType::F8E4M3Fn
                                | ElementType::F8E5M2,
                            ElementType::F32 | ElementType::Bf16 | ElementType::F8E4M3Fn
                        ) | (ElementType::S32 | ElementType::U32, ElementType::F32)
                    )
                }
                TpuOpCode::Slice | TpuOpCode::Transpose => (out_et.bit_size() % 8) == 0,
                TpuOpCode::CustomCall => {
                    matches!(
                        b.attrs.custom_call_target.as_str(),
                        "Sharding"
                            | "SPMDFullToShardShape"
                            | "SPMDShardToFullShape"
                            | "xla.sdy.GlobalToLocalShape"
                            | "xla.sdy.LocalToGlobalShape"
                    ) || emulator::is_paged_kv_decode_custom_call_target(
                        b.attrs.custom_call_target.as_str(),
                    ) || emulator::is_flash_attention_bwd_dq_custom_call_target(
                        b.attrs.custom_call_target.as_str(),
                    )
                }
                _ => false,
            }
        })
    }

    /// Returns `true` when zero-copy borrowed-slice execution should be preferred over the pooled [`TypedRegisterSlot`] SIMD VM — specifically when `program` contains a fused
    ///
    /// huge-slab op (`SparseCoreEmbeddingUpdateFused`, `SlicedDiagonalDot`, `FlashAttentionFused`) or borrows at least one `>= 64 KiB` parameter (`max_input_bytes >= 65_536`).
    ///
    /// # Arguments
    ///
    /// * `program` - Candidate [`CompiledProgram`].
    /// * `max_input_bytes` - Largest parameter byte extent for the current invocation.
    #[must_use]
    pub fn prefers_borrowed_slice_execution(
        program: &CompiledProgram,
        max_input_bytes: usize,
    ) -> bool {
        let has_slab_or_fused_op = max_input_bytes >= 65_536
            || program.instruction_bundles.iter().any(|b| {
                matches!(
                    b.opcode,
                    crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
                        | crate::compiler::TpuOpCode::SlicedDiagonalDot
                        | crate::compiler::TpuOpCode::FlashAttentionFused
                ) || (b.opcode == crate::compiler::TpuOpCode::CustomCall
                    && (emulator::is_paged_kv_decode_custom_call_target(
                        b.attrs.custom_call_target.as_str(),
                    ) || emulator::is_flash_attention_bwd_dq_custom_call_target(
                        b.attrs.custom_call_target.as_str(),
                    )))
            });
        has_slab_or_fused_op && Self::can_execute_program_with_borrowed_slices(program)
    }

    /// Executes a [`CompiledProgram`] directly over borrowed input byte slices (`input_slices`),
    ///
    /// avoiding multi-megabyte / multi-gigabyte input buffer copies for `SlicedDiagonalDot` and `SparseCoreEmbeddingUpdateFused` workloads while validating embedding scatter bounds.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to evaluate.
    /// * `input_slices` - Borrowed `&[u8]` slices referencing parameter storage in HBM.
    /// * `output_count` - Number of output buffers expected by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any `SparseCoreEmbeddingUpdateFused`
    /// instruction encounters an out-of-bounds row or probe index.
    #[allow(clippy::too_many_lines)]
    pub fn execute_compiled_program_borrowed_slices(
        &mut self,
        program: &CompiledProgram,
        input_slices: &[&[u8]],
        output_count: usize,
    ) -> LibTpuResult<Vec<Vec<u8>>> {
        let (outs, _) = self.execute_compiled_program_borrowed_slices_with_donations(
            program,
            input_slices,
            output_count,
            &[],
        )?;
        Ok(outs)
    }

    /// Executes `program` over borrowed `input_slices` while deferring un-elided donated [`crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused`] full-table mutations
    ///
    /// into [`PendingInPlaceSparseCoreMutation`] descriptors so `64 MiB+` HBM slabs update in-place with **zero** full-table clones.
    ///
    /// # Arguments
    ///
    /// * `program` - Lowered [`CompiledProgram`] to evaluate.
    /// * `input_slices` - Borrowed `&[u8]` slices referencing parameter storage in HBM.
    /// * `output_count` - Number of output buffers expected by the caller.
    /// * `donated_param_to_out` - Per-parameter mapping `donated_param_to_out[p_idx] == Some(out_idx)`
    ///   indicating `inputs[p_idx]` shares its HBM address/length 1:1 with donated `outputs[out_idx]`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmbeddingScatterBoundsError`] if any `SparseCoreEmbeddingUpdateFused`
    /// instruction encounters an out-of-bounds row or probe index.
    #[allow(clippy::too_many_lines)]
    pub fn execute_compiled_program_borrowed_slices_with_donations(
        &mut self,
        program: &CompiledProgram,
        input_slices: &[&[u8]],
        output_count: usize,
        donated_param_to_out: &[Option<usize>],
    ) -> LibTpuResult<(Vec<Vec<u8>>, Vec<PendingInPlaceSparseCoreMutation>)> {
        record_host_vm_bundle_executions(
            u64::try_from(program.instruction_bundles.len().max(1)).unwrap_or(1),
        );
        let default_et = program
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let max_slot = Self::max_slot_in_bundles(&program.instruction_bundles)
            .max(program.output_slots.iter().copied().max().unwrap_or(0));
        let reg_len = (max_slot + 2).max(input_slices.len());
        let mut held_stationary_slices: smallvec::SmallVec<
            [std::rc::Rc<RegisteredStationarySlice>; 4],
        > = smallvec::SmallVec::new();
        let mut reg_borrowed: Vec<std::borrow::Cow<'_, [u8]>> = Vec::with_capacity(reg_len);
        for &sl in input_slices {
            reg_borrowed.push(std::borrow::Cow::Borrowed(sl));
        }
        reg_borrowed.resize_with(reg_len, || std::borrow::Cow::Borrowed(&[][..]));

        let mut pending_in_place: Vec<PendingInPlaceSparseCoreMutation> = Vec::new();
        let mut ephemeral_overlays: Vec<PendingInPlaceSparseCoreMutation> = Vec::new();
        let mut pending_overlay_by_slot: Vec<Option<usize>> = vec![None; reg_len];
        let mut ephemeral_overlay_by_slot: Vec<Option<usize>> = vec![None; reg_len];
        let mut in_place_out_mask = vec![false; output_count];
        let mut last_slot: Option<usize> = None;
        let plan_rc = Self::resolve_borrowed_exec_plan(program, input_slices.len(), reg_len);
        let (elide_splat_bcast, last_use_b_idx, deferred_b_mask, probed_step_plans) = &*plan_rc;

        for (b_idx, bundle) in program.instruction_bundles.iter().enumerate() {
            if deferred_b_mask.get(b_idx).copied().unwrap_or(false) {
                continue;
            }
            if matches!(
                bundle.opcode,
                crate::compiler::TpuOpCode::OutboundDma | crate::compiler::TpuOpCode::WaitDma
            ) && bundle.operand_slots.as_slice() == [bundle.output_slot]
            {
                self.pc = bundle.pc_offset;
                self.cycles_executed = self.cycles_executed.saturating_add(1);
                continue;
            }
            if bundle.opcode == crate::compiler::TpuOpCode::Constant {
                let c_payload = bundle.attrs.constant_payload();
                if !c_payload.is_empty() {
                    if c_payload.len() >= emulator::core_engine::HBM_TOKEN_MIN_BYTES
                        && lookup_immutable_hbm_slab_token(c_payload).is_none()
                    {
                        emulator::core_engine::refresh_slab_token(c_payload);
                    }
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = std::borrow::Cow::Borrowed(c_payload);
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
            }
            let is_zero_copy_passthrough = matches!(
                bundle.opcode,
                crate::compiler::TpuOpCode::Reshape
                    | crate::compiler::TpuOpCode::Identity
                    | crate::compiler::TpuOpCode::OutboundDma
                    | crate::compiler::TpuOpCode::WaitDma
                    | crate::compiler::TpuOpCode::BitcastConvert
            ) || (bundle.opcode
                == crate::compiler::TpuOpCode::BroadcastInDim
                && bundle
                    .attrs
                    .broadcast_dims
                    .windows(2)
                    .all(|w| w.first() < w.get(1))
                && bundle
                    .attrs
                    .input_shapes
                    .first()
                    .zip(bundle.attrs.output_shape.as_ref())
                    .is_some_and(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.element_count() == o_sh.element_count()
                    }))
                || (bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                    && matches!(
                        bundle.attrs.custom_call_target.as_str(),
                        "Sharding"
                            | "SPMDFullToShardShape"
                            | "SPMDShardToFullShape"
                            | "xla.sdy.GlobalToLocalShape"
                            | "xla.sdy.LocalToGlobalShape"
                    ));

            if is_zero_copy_passthrough
                && let [src_slot] = bundle.operand_slots.as_slice()
                && bundle.attrs.output_shape.as_ref().is_none_or(|s| {
                    let src_len = reg_borrowed.get(*src_slot).map_or(0, |c| c.len());
                    s.unpadded_byte_size().0 == src_len
                })
            {
                let can_move_owned = bundle.output_slot == *src_slot
                    || last_use_b_idx.get(*src_slot).copied() == Some(b_idx);
                let fast_cow = match reg_borrowed.get(*src_slot) {
                    Some(std::borrow::Cow::Borrowed(src_sl)) => {
                        Some(std::borrow::Cow::Borrowed(*src_sl))
                    }
                    Some(std::borrow::Cow::Owned(_)) if can_move_owned => reg_borrowed
                        .get_mut(*src_slot)
                        .map(|cell| std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))),
                    _ => None,
                };
                if let Some(moved_cow) = fast_cow {
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    let mut out_opt = Some(moved_cow);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = out_opt.take().unwrap_or_default();
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
            }

            if bundle.opcode == crate::compiler::TpuOpCode::Slice
                && let Some(&src_slot) = bundle.operand_slots.first()
                && let Some(std::borrow::Cow::Borrowed(src_sl)) = reg_borrowed.get(src_slot)
            {
                let src_borrowed = *src_sl;
                if let Some(sub_sl) =
                    Self::try_contiguous_leading_slice(src_borrowed, &bundle.attrs)
                {
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = std::borrow::Cow::Borrowed(sub_sl);
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
                let out_bytes = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(usize::MAX, |s| s.unpadded_byte_size().0);
                if program.sealed_resident_hash64 != 0
                    && out_bytes <= MAX_MEMOIZED_STATIONARY_SLICE_BYTES
                    && let Some(src_tok) = lookup_immutable_hbm_slab_token(src_borrowed)
                {
                    let bundle_et = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_et, |s| s.element_type);
                    let memo_rc = Self::resolve_stationary_borrowed_slice(
                        program.sealed_resident_hash64,
                        src_tok,
                        b_idx,
                        bundle,
                        bundle_et,
                        src_borrowed,
                    );
                    let ptr_len = (memo_rc.as_slice().as_ptr(), memo_rc.as_slice().len());
                    held_stationary_slices.push(memo_rc);
                    // SAFETY: `memo_rc` is retained inside `held_stationary_slices`, which is
                    // declared before `reg_borrowed` and never mutated in place (`Rc<Vec<u8>>` heap
                    // storage does not move when `SmallVec` grows), so `(ptr, len)` outlives `reg_borrowed`.
                    let memo_sl = unsafe { std::slice::from_raw_parts(ptr_len.0, ptr_len.1) };
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = std::borrow::Cow::Borrowed(memo_sl);
                        last_slot = Some(bundle.output_slot);
                    }
                    continue;
                }
            }

            let mut op_refs: smallvec::SmallVec<[&[u8]; 8]> =
                smallvec::SmallVec::with_capacity(bundle.operand_slots.len());
            for &op_slot in &bundle.operand_slots {
                let slice_ref: &[u8] = reg_borrowed.get(op_slot).map_or(&[], |c| c.as_ref());
                op_refs.push(slice_ref);
            }
            let out_cow: std::borrow::Cow<'_, [u8]> = if elide_splat_bcast
                .get(b_idx)
                .copied()
                .unwrap_or(false)
            {
                let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                std::borrow::Cow::Owned(
                    reg_borrowed
                        .get(src_slot)
                        .map_or_else(Vec::new, |c| c.as_ref().to_vec()),
                )
            } else if bundle.opcode == crate::compiler::TpuOpCode::SparseCoreEmbeddingUpdateFused
                && let Some(ref sc_attr) = bundle.attrs.sparsecore_embedding_update
            {
                let in_et = bundle
                    .attrs
                    .input_shapes
                    .first()
                    .or(bundle.attrs.output_shape.as_ref())
                    .map_or(default_et, |s| s.element_type);
                let idx_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(ElementType::S32, |s| s.element_type);
                let probe_et = bundle
                    .attrs
                    .input_shapes
                    .get(3)
                    .map_or(idx_et, |s| s.element_type);

                let table_slot_opt = bundle.operand_slots.first().copied();
                let donated_out_opt = table_slot_opt
                    .and_then(|t_slot| donated_param_to_out.get(t_slot).copied().flatten())
                    .filter(|&o_idx| {
                        !sc_attr.has_probe_gather
                            && o_idx < output_count
                            && program.output_slots.get(o_idx) == Some(&bundle.output_slot)
                            && program.output_slots.iter().enumerate().all(|(idx, &s)| {
                                idx == o_idx
                                    || (Some(s) != table_slot_opt && s != bundle.output_slot)
                            })
                            && program
                                .instruction_bundles
                                .get((b_idx + 1)..)
                                .unwrap_or(&[])
                                .iter()
                                .all(|later| {
                                    let is_noop_dma = matches!(
                                        later.opcode,
                                        crate::compiler::TpuOpCode::OutboundDma
                                            | crate::compiler::TpuOpCode::WaitDma
                                    ) && later.operand_slots.as_slice()
                                        == [later.output_slot];
                                    is_noop_dma
                                        || (later
                                            .operand_slots
                                            .iter()
                                            .all(|&s| Some(s) != table_slot_opt)
                                            && (!later.operand_slots.contains(&bundle.output_slot)
                                                || Self::is_compatible_pending_sparsecore_row_gather(
                                                    later,
                                                    bundle.output_slot,
                                                    sc_attr,
                                                )))
                                })
                    });

                if let (Some(t_slot), Some(o_idx)) = (table_slot_opt, donated_out_opt) {
                    let orig_tbl_slice = input_slices.get(t_slot).copied().unwrap_or(&[]);
                    let ids_raw = op_refs.get(1).copied().unwrap_or(&[]);
                    let step_raw = op_refs.get(2).copied().unwrap_or(&[]);
                    let validated_ids = SimulatedTpuHal::decode_and_validate_sparsecore_ids(
                        sc_attr, idx_et, ids_raw,
                    )?;
                    let pending_idx = pending_in_place.len();
                    pending_in_place.push(PendingInPlaceSparseCoreMutation {
                        donated_output_index: o_idx,
                        donated_input_param_index: t_slot,
                        attr: (**sc_attr).clone(),
                        elem_type: in_et,
                        validated_ids,
                        step_bytes: step_raw.to_vec(),
                        reduce_op: bundle.attrs.reduce_op_kind,
                    });
                    pending_overlay_by_slot
                        .get_mut(bundle.output_slot)
                        .into_iter()
                        .for_each(|ov_cell| *ov_cell = Some(pending_idx));
                    in_place_out_mask
                        .get_mut(o_idx)
                        .into_iter()
                        .for_each(|m| *m = true);
                    std::borrow::Cow::Borrowed(orig_tbl_slice)
                } else if !sc_attr.has_probe_gather
                    && !program.output_slots.contains(&bundle.output_slot)
                    && let Some((t_slot, &orig_tbl_slice)) =
                        table_slot_opt.and_then(|t| input_slices.get(t).map(|sl| (t, sl)))
                    && matches!(
                        reg_borrowed.get(t_slot),
                        Some(std::borrow::Cow::Borrowed(_))
                    )
                    && program
                        .instruction_bundles
                        .get((b_idx + 1)..)
                        .unwrap_or(&[])
                        .iter()
                        .all(|later| {
                            !later.operand_slots.contains(&bundle.output_slot)
                                || Self::is_compatible_pending_sparsecore_row_gather(
                                    later,
                                    bundle.output_slot,
                                    sc_attr,
                                )
                        })
                {
                    let ids_raw = op_refs.get(1).copied().unwrap_or(&[]);
                    let step_raw = op_refs.get(2).copied().unwrap_or(&[]);
                    let validated_ids = SimulatedTpuHal::decode_and_validate_sparsecore_ids(
                        sc_attr, idx_et, ids_raw,
                    )?;
                    let eph_idx = ephemeral_overlays.len();
                    ephemeral_overlays.push(PendingInPlaceSparseCoreMutation {
                        donated_output_index: usize::MAX,
                        donated_input_param_index: t_slot,
                        attr: (**sc_attr).clone(),
                        elem_type: in_et,
                        validated_ids,
                        step_bytes: step_raw.to_vec(),
                        reduce_op: bundle.attrs.reduce_op_kind,
                    });
                    ephemeral_overlay_by_slot
                        .get_mut(bundle.output_slot)
                        .into_iter()
                        .for_each(|ov_cell| *ov_cell = Some(eph_idx));
                    std::borrow::Cow::Borrowed(orig_tbl_slice)
                } else if let Some(plan) = probed_step_plans.iter().find(|p| p.sc_b_idx == b_idx) {
                    std::borrow::Cow::Owned(Self::eval_probed_sparse_step_plan(
                        program,
                        plan,
                        sc_attr,
                        idx_et,
                        probe_et,
                        &op_refs,
                        &reg_borrowed,
                        bundle.attrs.reduce_op_kind,
                    )?)
                } else if !sc_attr.has_probe_gather
                    && let Some(t_slot) = table_slot_opt
                    && (bundle.output_slot == t_slot
                        || last_use_b_idx.get(t_slot).copied() == Some(b_idx))
                    && matches!(reg_borrowed.get(t_slot), Some(std::borrow::Cow::Owned(_)))
                {
                    let ids_vec = op_refs.get(1).copied().unwrap_or(&[]).to_vec();
                    let step_vec = op_refs.get(2).copied().unwrap_or(&[]).to_vec();
                    drop(op_refs);
                    let validated_ids = SimulatedTpuHal::decode_and_validate_sparsecore_ids(
                        sc_attr, idx_et, &ids_vec,
                    )?;
                    let mut owned_tbl = reg_borrowed
                        .get_mut(t_slot)
                        .map(|cell| {
                            std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))
                                .into_owned()
                        })
                        .unwrap_or_default();
                    SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                        sc_attr,
                        in_et,
                        &mut owned_tbl,
                        &validated_ids,
                        &step_vec,
                        bundle.attrs.reduce_op_kind,
                    );
                    self.pc = bundle.pc_offset;
                    self.cycles_executed = self.cycles_executed.saturating_add(1);
                    let mut out_opt = Some(std::borrow::Cow::Owned(owned_tbl));
                    for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                        *dst = out_opt.take().unwrap_or_default();
                        last_slot = Some(bundle.output_slot);
                    }
                    for &op_slot in &bundle.operand_slots {
                        if op_slot != bundle.output_slot
                            && last_use_b_idx.get(op_slot).copied() == Some(b_idx)
                        {
                            reg_borrowed.get_mut(op_slot).into_iter().for_each(|cell| {
                                if let std::borrow::Cow::Owned(dead_vec) =
                                    std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))
                                {
                                    recycle_large_hbm_slab(dead_vec);
                                }
                            });
                        }
                    }
                    continue;
                } else {
                    std::borrow::Cow::Owned(
                        SimulatedTpuHal::eval_sparsecore_embedding_update_checked(
                            sc_attr,
                            in_et,
                            idx_et,
                            probe_et,
                            &op_refs,
                            bundle.attrs.reduce_op_kind,
                        )?,
                    )
                }
            } else if bundle.opcode == crate::compiler::TpuOpCode::Gather
                && let Some(pend) = bundle.operand_slots.first().and_then(|&s| {
                    pending_overlay_by_slot
                        .get(s)
                        .copied()
                        .flatten()
                        .and_then(|pend_idx| pending_in_place.get(pend_idx))
                        .or_else(|| {
                            ephemeral_overlay_by_slot
                                .get(s)
                                .copied()
                                .flatten()
                                .and_then(|eph_idx| ephemeral_overlays.get(eph_idx))
                        })
                })
            {
                let orig_tbl = op_refs.first().copied().unwrap_or(&[]);
                let probe_raw = op_refs.get(1).copied().unwrap_or(&[]);
                let probe_idx_et = bundle
                    .attrs
                    .input_shapes
                    .get(1)
                    .map_or(ElementType::S32, |s| s.element_type);
                let mut probe_attr = pend.attr.clone();
                probe_attr.has_probe_gather = true;
                probe_attr.probe_col_start = 0;
                probe_attr.probe_col_limit = pend.attr.feature_width;
                probe_attr.probe_col_stride = 1;
                std::borrow::Cow::Owned(SimulatedTpuHal::eval_probed_sparsecore_embedding_update(
                    &probe_attr,
                    pend.elem_type,
                    probe_idx_et,
                    orig_tbl,
                    &pend.validated_ids,
                    &pend.step_bytes,
                    probe_raw,
                    pend.reduce_op,
                )?)
            } else if bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                && emulator::is_flash_attention_bwd_dq_custom_call_target(
                    bundle.attrs.custom_call_target.as_str(),
                )
            {
                let bundle_et = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(default_et, |s| s.element_type);
                std::borrow::Cow::Owned(emulator::eval_flash_attention_bwd_dq_custom_call_bytes(
                    &op_refs,
                    &bundle.attrs,
                    bundle_et,
                ))
            } else if bundle.opcode == crate::compiler::TpuOpCode::CustomCall
                && emulator::is_paged_kv_decode_custom_call_target(
                    bundle.attrs.custom_call_target.as_str(),
                )
            {
                let bundle_et = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(default_et, |s| s.element_type);
                std::borrow::Cow::Owned(emulator::eval_paged_kv_decode_custom_call_bytes(
                    &op_refs,
                    &bundle.attrs,
                    bundle_et,
                )?)
            } else {
                let bundle_et = bundle
                    .attrs
                    .output_shape
                    .as_ref()
                    .map_or(default_et, |s| s.element_type);
                std::borrow::Cow::Owned(SimulatedTpuHal::eval_bundle_with_attrs(
                    bundle, bundle_et, &op_refs,
                ))
            };
            drop(op_refs);
            self.pc = bundle.pc_offset;
            self.cycles_executed = self.cycles_executed.saturating_add(1);
            let mut out_opt = Some(out_cow);
            for dst in reg_borrowed.iter_mut().skip(bundle.output_slot).take(1) {
                *dst = out_opt.take().unwrap_or_default();
                last_slot = Some(bundle.output_slot);
            }
            for &op_slot in &bundle.operand_slots {
                if op_slot != bundle.output_slot
                    && last_use_b_idx.get(op_slot).copied() == Some(b_idx)
                {
                    reg_borrowed.get_mut(op_slot).into_iter().for_each(|cell| {
                        if let std::borrow::Cow::Owned(dead_vec) =
                            std::mem::replace(cell, std::borrow::Cow::Borrowed(&[][..]))
                        {
                            recycle_large_hbm_slab(dead_vec);
                        }
                    });
                }
            }
        }

        let clone_fast = |sl: &[u8]| -> Vec<u8> {
            if sl.len() >= PARALLEL_MEMCPY_THRESHOLD_BYTES {
                emulator::copy_slice_to_uninit_large_hbm_slab(sl)
            } else {
                sl.to_vec()
            }
        };
        let mut outs = Vec::with_capacity(output_count);
        for out_idx in 0..output_count {
            if in_place_out_mask.get(out_idx).copied().unwrap_or(false) {
                outs.push(Vec::new());
                continue;
            }
            let bytes = program
                .output_slots
                .get(out_idx)
                .copied()
                .or(last_slot)
                .and_then(|slot| reg_borrowed.get_mut(slot).map(std::mem::take))
                .map_or_else(
                    || {
                        input_slices
                            .first()
                            .map_or_else(Vec::new, |sl| clone_fast(sl))
                    },
                    |c| match c {
                        std::borrow::Cow::Owned(v) => v,
                        std::borrow::Cow::Borrowed(sl) => clone_fast(sl),
                    },
                );
            outs.push(bytes);
        }
        Ok((outs, pending_in_place))
    }

    /// Returns `true` when `later` reads `updated_table_slot` exclusively as a full-row 2D
    /// [`crate::compiler::TpuOpCode::Gather`] table operand eligible for zero-clone overlay evaluation.
    ///
    /// # Arguments
    ///
    /// * `later` - Downstream [`TpuInstructionBundle`] inspecting `updated_table_slot`.
    /// * `updated_table_slot` - Output register slot of the donated `SparseCoreEmbeddingUpdateFused`.
    /// * `sc_attr` - Fused [`crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr`] descriptor.
    pub(super) fn is_compatible_pending_sparsecore_row_gather(
        later: &TpuInstructionBundle,
        updated_table_slot: usize,
        sc_attr: &crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr,
    ) -> bool {
        later.opcode == crate::compiler::TpuOpCode::Gather
            && later.operand_slots.len() == 2
            && later.operand_slots.first() == Some(&updated_table_slot)
            && later.operand_slots.get(1) != Some(&updated_table_slot)
            && (later.attrs.gather_start_index_map.is_empty()
                || later.attrs.gather_start_index_map.as_slice() == [0])
            && (later.attrs.collapsed_slice_dims.is_empty()
                || later.attrs.collapsed_slice_dims.as_slice() == [0])
            && later.attrs.gather_operand_batching_dims.is_empty()
            && (later.attrs.gather_slice_sizes.is_empty()
                || (later.attrs.gather_slice_sizes.first().copied() == Some(1)
                    && later.attrs.gather_slice_sizes.get(1).copied()
                        == Some(sc_attr.feature_width)))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod compiled_program_exec_cov_tests {
    //! Unit tests covering borrowed-slice `CustomCall` eligibility, `FlashAttention` backward `dQ`
    //! dispatch, and ephemeral `SparseCore` overlay row-gather evaluation in [`TpuCoreVmState`].

    #[allow(clippy::wildcard_imports)]
    use super::*;
    use crate::compiler::opcode::{InstructionAttrs, SparseCoreEmbeddingUpdateAttr, TpuOpCode};
    use crate::types::Shape;

    /// Exercises `can_execute_program_with_borrowed_slices` and `prefers_borrowed_slice_execution`
    /// across `pallas_ragged_paged_attention`, `FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET`, and
    /// `"Sharding"` `CustomCall`s, plus borrowed-slice `FlashAttention` backward `dQ` execution.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if test program compilation or borrowed execution fails.
    #[test]
    fn test_borrowed_slice_custom_call_predicates_and_flash_bwd_dq() -> LibTpuResult<()> {
        let base_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<32xf32>) -> tensor<32xf32> { return %x : tensor<32xf32> } }",
            &[],
        )?;
        let wide_f32 = Shape::new(ElementType::F32, vec![32], None, None)?;

        let mut paged_prog = base_prog;
        paged_prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::CustomCall,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                custom_call_target: String::from("pallas_ragged_paged_attention"),
                output_shape: Some(wide_f32),
                ..InstructionAttrs::default()
            },
        }];
        assert!(TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &paged_prog
        ));

        let mut fa_prog = paged_prog.clone();
        for b in &mut fa_prog.instruction_bundles {
            b.attrs.custom_call_target =
                String::from(emulator::FLASH_ATTENTION_BWD_DQ_CUSTOM_CALL_TARGET);
        }
        assert!(TpuCoreVmState::prefers_borrowed_slice_execution(
            &fa_prog, 128
        ));

        let mut shard_prog = paged_prog;
        for b in &mut shard_prog.instruction_bundles {
            b.attrs.custom_call_target = String::from("Sharding");
        }
        assert!(!TpuCoreVmState::prefers_borrowed_slice_execution(
            &shard_prog,
            128
        ));

        let mut fa_exec_prog = fa_prog;
        let scalar_f32 = Shape::new(ElementType::F32, vec![1], None, None)?;
        fa_exec_prog.output_shapes = vec![scalar_f32.clone()];
        fa_exec_prog.output_slots = vec![1];
        for b in &mut fa_exec_prog.instruction_bundles {
            b.attrs.output_shape = Some(scalar_f32.clone());
        }
        let mut vm = TpuCoreVmState::default();
        let outs =
            vm.execute_compiled_program_borrowed_slices(&fa_exec_prog, &[&[1_u8, 2, 3, 4]], 1)?;
        assert_eq!(outs, vec![vec![1_u8, 2, 3, 4]]);
        Ok(())
    }

    /// Exercises the non-donated ephemeral `SparseCoreEmbeddingUpdateFused` overlay path (both
    /// compatible downstream `Identity` + `Gather` overlay consumption and incompatible downstream
    /// `AddF32` materialization fallback).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if shape construction or borrowed execution fails.
    #[test]
    fn test_ephemeral_sparsecore_overlay_gather_and_fallback() -> LibTpuResult<()> {
        let mut prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> { return %x : tensor<2xf32> } }",
            &[],
        )?;
        let tbl_sh = Shape::new(ElementType::F32, vec![4, 2], None, None)?;
        let idx_sh = Shape::new(ElementType::S32, vec![1], None, None)?;
        let row_sh = Shape::new(ElementType::F32, vec![1, 2], None, None)?;
        let sc_attr = SparseCoreEmbeddingUpdateAttr {
            table_rows: 4,
            feature_width: 2,
            scatter_overwrite: false,
            has_probe_gather: false,
            probe_col_start: 0,
            probe_col_limit: 2,
            probe_col_stride: 1,
        };
        let sc_bundle = TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 4,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![tbl_sh.clone(), idx_sh.clone(), row_sh.clone()],
                output_shape: Some(tbl_sh.clone()),
                reduce_op_kind: CollectiveReductionOp::Sum,
                sparsecore_embedding_update: Some(Box::new(sc_attr)),
                ..InstructionAttrs::default()
            },
        };
        let id_bundle = TpuInstructionBundle {
            pc_offset: 1,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![3],
            output_slot: 5,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![idx_sh.clone()],
                output_shape: Some(idx_sh.clone()),
                ..InstructionAttrs::default()
            },
        };
        let gather_bundle = TpuInstructionBundle {
            pc_offset: 2,
            opcode: TpuOpCode::Gather,
            operand_slots: vec![4, 5],
            output_slot: 6,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![tbl_sh.clone(), idx_sh.clone()],
                output_shape: Some(row_sh.clone()),
                gather_index_vector_dim: 1,
                gather_slice_sizes: vec![1, 2],
                collapsed_slice_dims: vec![0],
                gather_offset_dims: vec![1],
                gather_start_index_map: vec![0],
                ..InstructionAttrs::default()
            },
        };
        prog.parameter_shapes = vec![tbl_sh.clone(), idx_sh.clone(), row_sh.clone(), idx_sh];
        prog.output_shapes = vec![row_sh];
        prog.output_slots = vec![6];
        prog.instruction_bundles = vec![sc_bundle.clone(), id_bundle, gather_bundle];

        let mut tbl_bytes = Vec::with_capacity(32);
        for _ in 0..8_usize {
            tbl_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        let ids_bytes = 2_i32.to_le_bytes();
        let mut step_bytes = Vec::with_capacity(8);
        step_bytes.extend_from_slice(&3.0_f32.to_le_bytes());
        step_bytes.extend_from_slice(&5.0_f32.to_le_bytes());

        let mut vm = TpuCoreVmState::default();
        let outs = vm.execute_compiled_program_borrowed_slices(
            &prog,
            &[&tbl_bytes, &ids_bytes, &step_bytes, &ids_bytes],
            1,
        )?;
        let mut expected = Vec::with_capacity(8);
        expected.extend_from_slice(&4.0_f32.to_le_bytes());
        expected.extend_from_slice(&6.0_f32.to_le_bytes());
        assert_eq!(outs, vec![expected]);

        // Incompatible downstream `AddF32` consumer forces full table materialization
        let mut fallback_prog = prog;
        fallback_prog.output_shapes = vec![tbl_sh.clone()];
        fallback_prog.output_slots = vec![5];
        fallback_prog.instruction_bundles = vec![
            sc_bundle,
            TpuInstructionBundle {
                pc_offset: 1,
                opcode: TpuOpCode::AddF32,
                operand_slots: vec![4, 0],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![tbl_sh.clone(), tbl_sh.clone()],
                    output_shape: Some(tbl_sh),
                    ..InstructionAttrs::default()
                },
            },
        ];
        let fb_outs = vm.execute_compiled_program_borrowed_slices(
            &fallback_prog,
            &[&tbl_bytes, &ids_bytes, &step_bytes, &ids_bytes],
            1,
        )?;
        assert_eq!(fb_outs.first().map(Vec::len), Some(32));
        Ok(())
    }
}
