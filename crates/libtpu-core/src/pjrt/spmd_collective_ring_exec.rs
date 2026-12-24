//! Fused multi-device SPMD collective ring and stationary-alias execution engine.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};

impl PjrtCoreLoadedExecutable {
    /// Executes multi-device SPMD collective spans across `self.addressable_devices`.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Destination [`MemorySpaceId`] for output buffers.
    /// * `per_device_inputs` - Per-device parameter buffer slices.
    /// * `non_donatable_input_indices` - Parameter indices excluded from donation.
    /// * `has_manual_spmd_body` - Whether manual `SPMDFullToShardShape` ops are present.
    /// * `vpu_profile` - Active [`crate::hal::VpuTranscendentalProfile`].
    #[allow(clippy::too_many_lines)]
    pub(super) fn execute_host_spmd_collective_ring(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
        non_donatable_input_indices: &[usize],
        has_manual_spmd_body: bool,
        vpu_profile: crate::hal::VpuTranscendentalProfile,
    ) -> LibTpuResult<Vec<Vec<PjrtCoreBuffer>>> {
        let prog = &self.executable.program;
        let num_devs = self.addressable_devices.len();
        let is_hardware_collective_barrier = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::AllReduceSumF32
                    | crate::compiler::TpuOpCode::AllGather
                    | crate::compiler::TpuOpCode::ReduceScatter
                    | crate::compiler::TpuOpCode::AllToAll
                    | crate::compiler::TpuOpCode::CollectivePermute
                    | crate::compiler::TpuOpCode::ReplicaId
                    | crate::compiler::TpuOpCode::PartitionId
            )
        };
        let is_collective_or_spmd_barrier = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            b.attrs.custom_call_target == "SPMDFullToShardShape"
                || b.attrs.custom_call_target == "SPMDShardToFullShape"
                || is_hardware_collective_barrier(b)
        };
        let mut per_dev_donations = Vec::with_capacity(num_devs);
        for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
            let dev_in = per_device_inputs.get(dev_idx).copied().unwrap_or(&[]);
            let plan =
                self.resolve_device_donation_plan(dev_id, dev_in, non_donatable_input_indices);
            per_dev_donations.push(plan?);
        }
        let spmd_memo_key = if self.pure_small_spmd_eligible {
            Self::build_spmd_pure_lineage_key(
                num_devs,
                prog.parameter_shapes.len(),
                per_device_inputs,
                &per_dev_donations,
            )
        } else {
            None
        };
        if let Some(ref key) = spmd_memo_key {
            let cur_ep = crate::runtime_state::current_hal_hbm_write_epoch();
            if let Some(hit) = self.try_hit_pure_small_spmd_cache(memory_id, cur_ep, key, true) {
                return Ok(hit);
            }
        }
        if let Some(fast_coll) = self.try_execute_zero_copy_large_single_collective(
            memory_id,
            per_device_inputs,
            &per_dev_donations,
        )? {
            if let Some(key) = spmd_memo_key {
                self.store_pure_small_spmd_cache(memory_id, key, &fast_coll);
            }
            return Ok(fast_coll);
        }

        let default_elem_type = prog
            .output_shapes
            .first()
            .map_or(ElementType::F32, |s| s.element_type);
        let max_slot = crate::hal::TpuCoreVmState::max_slot_in_bundles(&prog.instruction_bundles)
            .max(prog.output_slots.iter().copied().max().unwrap_or(0));
        let mut shard_states = std::mem::take(&mut *self.spmd_shard_states.lock());
        while shard_states.len() < num_devs {
            shard_states.push(Mutex::new(AlignedSpmdDeviceShardState {
                vm: crate::hal::TpuCoreVmState::new(),
                registers: Vec::new(),
                register_buf_ids: Vec::new(),
                register_slab_extents: Vec::new(),
                last_result: Vec::new(),
            }));
        }
        shard_states.truncate(num_devs);
        for (idx, shard_mtx) in shard_states.iter_mut().enumerate() {
            let dev_inputs = per_device_inputs.get(idx).copied().unwrap_or(&[]);
            let dev_plan = per_dev_donations.get(idx);
            let req_slots = (max_slot + 2).max(dev_inputs.len());
            let st = shard_mtx.get_mut();
            if st.registers.len() < req_slots {
                st.registers.resize_with(req_slots, Vec::new);
                st.register_buf_ids.resize(req_slots, 0_u64);
                st.register_slab_extents
                    .resize(req_slots, (0_usize, 0_usize));
            }
            for (p_idx, &buf) in dev_inputs.iter().enumerate() {
                if buf.is_deleted() {
                    *self.spmd_shard_states.lock() = shard_states;
                    return Err(LibTpuError::BufferDeleted {
                        buffer_id: buf.id.0,
                    });
                }
                let is_donated =
                    dev_plan.is_some_and(|plan| plan.iter().flatten().any(|&(dp, _)| dp == p_idx));
                let lineage_id = buf.content_lineage_id.load(Ordering::Acquire);
                if !is_donated && st.register_buf_ids.get(p_idx).copied() == Some(lineage_id) {
                    continue;
                }
                st.clear_slot_token(p_idx);
                if is_donated && let Some(moved_vec) = buf.take_deferred_hbm_vec_for_donation() {
                    let old = st
                        .registers
                        .get_mut(p_idx)
                        .map(std::mem::take)
                        .unwrap_or_default();
                    Self::write_register_slot(&mut st.registers, p_idx, moved_vec);
                    crate::hal::emulator::recycle_large_hbm_slab(old);
                    continue;
                }
                let fetched = match buf.to_host_bytes() {
                    Ok(b) => b,
                    Err(e) => {
                        *self.spmd_shard_states.lock() = shard_states;
                        return Err(e);
                    }
                };
                let old = st
                    .registers
                    .get_mut(p_idx)
                    .map(std::mem::take)
                    .unwrap_or_default();
                Self::write_register_slot(&mut st.registers, p_idx, fetched);
                crate::hal::emulator::recycle_large_hbm_slab(old);
                if !is_donated {
                    st.record_slot_token(p_idx, lineage_id);
                }
            }
            if prog.output_slots.is_empty() {
                st.last_result.clear();
                st.registers
                    .first()
                    .into_iter()
                    .for_each(|first| st.last_result.extend_from_slice(first));
            }
        }

        let is_noop_dma_marker = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            matches!(
                b.opcode,
                crate::compiler::TpuOpCode::OutboundDma | crate::compiler::TpuOpCode::WaitDma
            ) && b.operand_slots.len() == 1
                && b.operand_slots.first().copied() == Some(b.output_slot)
        };
        let is_zero_copy_spmd_alias = |b: &crate::compiler::TpuInstructionBundle| -> bool {
            !is_collective_or_spmd_barrier(b)
                && b.operand_slots.len() == 1
                && b.attrs.extra_output_shapes.is_empty()
                && b.attrs.fused_dag.is_none()
                && b.attrs
                    .input_shapes
                    .first()
                    .zip(b.attrs.output_shape.as_ref())
                    .is_some_and(|(i_sh, o_sh)| {
                        i_sh.element_type == o_sh.element_type
                            && i_sh.unpadded_byte_size() == o_sh.unpadded_byte_size()
                    })
                && match b.attrs.custom_call_target.as_str() {
                    "" => matches!(
                        b.opcode,
                        crate::compiler::TpuOpCode::Identity | crate::compiler::TpuOpCode::Reshape
                    ),
                    "Sharding" | "xla.sdy.GlobalToLocalShape" | "xla.sdy.LocalToGlobalShape" => {
                        matches!(
                            b.opcode,
                            crate::compiler::TpuOpCode::Identity
                                | crate::compiler::TpuOpCode::CustomCall
                        )
                    }
                    _ => false,
                }
        };
        let spmd_pool = global_spmd_device_worker_pool();
        let first_regs: &[Vec<u8>] = shard_states
            .first_mut()
            .map_or(&[], |m| m.get_mut().registers.as_slice());
        let raw_manual_reshard = has_manual_spmd_body
            && Self::needs_manual_spmd_reshard(&prog.instruction_bundles, first_regs);
        let needs_manual_reshard = raw_manual_reshard
            && !(num_devs >= 4
                && Self::preextract_stationary_spmd_param_shards(
                    &prog.instruction_bundles,
                    num_devs,
                    &mut shard_states,
                ));
        let span_work = Self::estimate_spmd_span_work(&prog.instruction_bundles);
        let can_fuse_single_launch_dma_ring =
            num_devs <= 16 && !needs_manual_reshard && (span_work >= 65_536 || num_devs >= 4);
        let mut shared_broadcast_out: Option<Arc<Vec<u8>>> = None;
        if can_fuse_single_launch_dma_ring {
            let derive_slice_bid = |src_bid: u64, pc: u32| -> u64 {
                (src_bid
                    ^ u64::from(pc)
                        .wrapping_add(1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    | 1
            };
            let mut written_slots: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
            let mut kept_bundle_indices: smallvec::SmallVec<[usize; 24]> =
                smallvec::SmallVec::new();
            let mut pending_slice_tokens: smallvec::SmallVec<[(usize, usize, u32); 4]> =
                smallvec::SmallVec::new();
            let mut slot_aliases: smallvec::SmallVec<[(usize, usize); 8]> =
                smallvec::SmallVec::new();
            let resolve_alias = |aliases: &[(usize, usize)], raw_slot: usize| -> usize {
                aliases
                    .iter()
                    .rev()
                    .find(|&&(from_s, _)| from_s == raw_slot)
                    .map_or(raw_slot, |&(_, to_s)| to_s)
            };
            for (b_pos, b) in prog.instruction_bundles.iter().enumerate() {
                if is_noop_dma_marker(b) {
                    continue;
                }
                let raw_src_s = b.operand_slots.first().copied().unwrap_or(0);
                let src_s = resolve_alias(&slot_aliases, raw_src_s);
                let overwritten_later = prog
                    .instruction_bundles
                    .iter()
                    .skip(b_pos + 1)
                    .filter(|later| !is_noop_dma_marker(later))
                    .any(|later| {
                        (0..=later.attrs.extra_output_shapes.len())
                            .any(|off| later.output_slot.saturating_add(off) == b.output_slot)
                    });
                let stationary_src = !written_slots.contains(&src_s)
                    && !overwritten_later
                    && shard_states.iter_mut().all(|m| {
                        m.get_mut()
                            .register_buf_ids
                            .get(src_s)
                            .copied()
                            .unwrap_or(0)
                            != 0
                    });
                if stationary_src
                    && b.attrs.custom_call_target == "SPMDFullToShardShape"
                    && shard_states.first_mut().is_some_and(|m| {
                        let r = &m.get_mut().registers;
                        let o_len = r.get(b.output_slot).map_or(0, Vec::len);
                        o_len > 0 && o_len < r.get(src_s).map_or(0, Vec::len)
                    })
                {
                    written_slots.push(b.output_slot);
                    continue;
                }
                let is_manual_shape_passthrough = matches!(
                    b.attrs.custom_call_target.as_str(),
                    "SPMDFullToShardShape" | "SPMDShardToFullShape"
                );
                if stationary_src && (is_zero_copy_spmd_alias(b) || is_manual_shape_passthrough) {
                    if b.output_slot != src_s {
                        if !prog.output_slots.is_empty()
                            && !prog.output_slots.contains(&b.output_slot)
                        {
                            slot_aliases.push((b.output_slot, src_s));
                            continue;
                        }
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            let src_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                            if st.register_buf_ids.get(b.output_slot).copied() != Some(src_bid) {
                                st.clear_slot_token(b.output_slot);
                                let cloned = st.registers.get(src_s).map_or_else(Vec::new, |v| {
                                    crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(v)
                                });
                                Self::write_register_slot(&mut st.registers, b.output_slot, cloned);
                                st.record_slot_token(b.output_slot, src_bid);
                            }
                        }
                    }
                    continue;
                }
                if stationary_src && b.opcode == crate::compiler::TpuOpCode::Slice {
                    let already_memoized = shard_states.iter_mut().all(|m| {
                        let st = m.get_mut();
                        let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                        st.register_buf_ids.get(b.output_slot).copied()
                            == Some(derive_slice_bid(s_bid, b.pc_offset))
                    });
                    if already_memoized {
                        continue;
                    }
                    for shard_mtx in &mut shard_states {
                        shard_mtx.get_mut().clear_slot_token(b.output_slot);
                    }
                    pending_slice_tokens.push((b.output_slot, src_s, b.pc_offset));
                    written_slots.push(b.output_slot);
                    kept_bundle_indices.push(b_pos);
                    continue;
                }
                slot_aliases.retain(|&mut (_, to_s)| {
                    !(0..=b.attrs.extra_output_shapes.len())
                        .any(|off| to_s == b.output_slot.saturating_add(off))
                });
                for shard_mtx in &mut shard_states {
                    let st = shard_mtx.get_mut();
                    for off in 0..=b.attrs.extra_output_shapes.len() {
                        st.clear_slot_token(b.output_slot.saturating_add(off));
                    }
                }
                for off in 0..=b.attrs.extra_output_shapes.len() {
                    written_slots.push(b.output_slot.saturating_add(off));
                }
                kept_bundle_indices.push(b_pos);
            }

            let req_reg_len = shard_states
                .first_mut()
                .map_or(max_slot + 2, |m| m.get_mut().registers.len());
            let mut pinned_slots: smallvec::SmallVec<[usize; 16]> = smallvec::SmallVec::new();
            for s_idx in 0..req_reg_len {
                let has_token = shard_states.iter_mut().any(|m| {
                    m.get_mut()
                        .register_buf_ids
                        .get(s_idx)
                        .copied()
                        .unwrap_or(0)
                        != 0
                }) || pending_slice_tokens
                    .iter()
                    .any(|&(out_s, _, _)| out_s == s_idx);
                if has_token {
                    pinned_slots.push(s_idx);
                }
            }
            let plan_sig: SpmdFilteredPlanSignature =
                (req_reg_len, kept_bundle_indices, pinned_slots, slot_aliases);
            let plan_arc: SpmdFilteredPlanArc = {
                let mut plan_guard = self.cached_spmd_plan.lock();
                if let Some(hit) = plan_guard
                    .as_ref()
                    .filter(|(sig, _)| *sig == plan_sig)
                    .map(|(_, arc)| Arc::clone(arc))
                {
                    hit
                } else {
                    let filtered_bundles: Vec<crate::compiler::TpuInstructionBundle> = plan_sig
                        .1
                        .iter()
                        .filter_map(|&idx| {
                            let mut fb = prog.instruction_bundles.get(idx)?.clone();
                            if !plan_sig.3.is_empty() {
                                for op_s in &mut fb.operand_slots {
                                    *op_s = resolve_alias(&plan_sig.3, *op_s);
                                }
                            }
                            Some(fb)
                        })
                        .collect();
                    let mut slot_last_uses =
                        crate::hal::TpuCoreVmState::compute_top_level_slot_last_uses(
                            &filtered_bundles,
                            &prog.output_slots,
                            req_reg_len,
                        );
                    if prog.output_slots.is_empty() {
                        for cell0 in slot_last_uses.iter_mut().take(1) {
                            *cell0 = usize::MAX;
                        }
                        let last_out = filtered_bundles.last().map_or(0, |b| b.output_slot);
                        for cell_last in slot_last_uses.iter_mut().skip(last_out).take(1) {
                            *cell_last = usize::MAX;
                        }
                    }
                    for &s_idx in &plan_sig.2 {
                        for lu in slot_last_uses.iter_mut().skip(s_idx).take(1) {
                            *lu = usize::MAX;
                        }
                    }
                    let built = Arc::new((filtered_bundles, slot_last_uses));
                    *plan_guard = Some((plan_sig, Arc::clone(&built)));
                    built
                }
            };
            let (ref filtered_bundles, ref slot_last_uses) = *plan_arc;

            if span_work < 786_432 {
                let mut per_dev_regs: Vec<Mutex<Vec<crate::hal::TypedRegisterSlot>>> = shard_states
                    .iter_mut()
                    .map(|m| {
                        Mutex::new(
                            m.get_mut()
                                .registers
                                .iter_mut()
                                .map(|r| crate::hal::TypedRegisterSlot::Bytes(std::mem::take(r)))
                                .collect(),
                        )
                    })
                    .collect();
                let mut cur = 0_usize;
                let bundles = filtered_bundles.as_slice();
                while cur < bundles.len() {
                    let mut span_end = cur;
                    while let Some(b) = bundles.get(span_end) {
                        if is_hardware_collective_barrier(b) {
                            break;
                        }
                        span_end += 1;
                    }
                    let span_slice = bundles.get(cur..span_end).unwrap_or(&[]);
                    if span_work >= 131_072 {
                        spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                            let _subteam_scope =
                                crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                            for (shard_mtx, regs_mtx) in
                                shard_states.iter().zip(&per_dev_regs).skip(dev_idx).take(1)
                            {
                                let AlignedSpmdDeviceShardState {
                                    vm, last_result, ..
                                } = &mut *shard_mtx.lock();
                                vm.step_bundles_on_typed_registers_span(
                                    span_slice,
                                    cur,
                                    default_elem_type,
                                    &mut regs_mtx.lock(),
                                    last_result,
                                    Some(slot_last_uses),
                                );
                            }
                        });
                    } else {
                        let _subteam_scope = crate::hal::SpmdWorkerSubteamScope::enter(0, num_devs);
                        for (shard_mtx, regs_mtx) in shard_states.iter_mut().zip(&mut per_dev_regs)
                        {
                            let AlignedSpmdDeviceShardState {
                                vm, last_result, ..
                            } = shard_mtx.get_mut();
                            vm.step_bundles_on_typed_registers_span(
                                span_slice,
                                cur,
                                default_elem_type,
                                regs_mtx.get_mut(),
                                last_result,
                                Some(slot_last_uses),
                            );
                        }
                    }
                    cur = span_end;
                    let Some(cb) = bundles.get(cur) else {
                        break;
                    };
                    let _ = spmd_pool.advance_epoch();
                    crate::runtime_state::global_shared_runtime_state()
                        .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                    let src_slot = cb.operand_slots.first().copied().unwrap_or(0);
                    let elem_ty = cb
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_elem_type, |s| s.element_type);
                    let synced = {
                        let views: smallvec::SmallVec<[&[u8]; 8]> = per_dev_regs
                            .iter_mut()
                            .map(|regs_mtx| {
                                regs_mtx.get_mut().get(src_slot).map_or(
                                    &[][..],
                                    crate::hal::TypedRegisterSlot::as_le_bytes_slice,
                                )
                            })
                            .collect();
                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                            cb.opcode, elem_ty, &views, &cb.attrs,
                        )
                    };
                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                        for ((shard_mtx, regs_mtx), out_b) in
                            shard_states.iter_mut().zip(&mut per_dev_regs).zip(synced)
                        {
                            let st = shard_mtx.get_mut();
                            let typed_regs = regs_mtx.get_mut();
                            if prog.output_slots.is_empty() {
                                st.last_result.clone_from(&out_b);
                            }
                            let mut new_slot = Some(crate::hal::TypedRegisterSlot::Bytes(out_b));
                            for slot_ref in typed_regs.iter_mut().skip(cb.output_slot).take(1) {
                                let prev = std::mem::replace(
                                    slot_ref,
                                    new_slot.take().unwrap_or_default(),
                                );
                                pool.recycle_slot(prev);
                            }
                        }
                    });
                    cur += 1;
                }
                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                    for (shard_mtx, regs_mtx) in shard_states.iter_mut().zip(per_dev_regs) {
                        let st = shard_mtx.get_mut();
                        let typed_regs = regs_mtx.into_inner();
                        for (dst, slot) in st.registers.iter_mut().zip(typed_regs) {
                            *dst = slot.into_le_bytes_vec(pool);
                        }
                        st.sync_active_slot_tokens();
                    }
                });
            } else {
                let max_ar_bytes = filtered_bundles
                    .iter()
                    .filter(|b| {
                        matches!(
                            b.opcode,
                            crate::compiler::TpuOpCode::AllReduceSumF32
                                | crate::compiler::TpuOpCode::AllGather
                        )
                    })
                    .filter_map(|b| b.attrs.output_shape.as_ref())
                    .map(|s| s.unpadded_byte_size().0)
                    .max()
                    .unwrap_or(0);
                let barrier = SenseReversingCollectiveBarrier::new();
                let dma_ring: Vec<HardwareAsyncDmaRingSlot> = (0..num_devs)
                    .map(|_| HardwareAsyncDmaRingSlot::default())
                    .collect();
                let mut shared_reduce_slab = if max_ar_bytes > 0 {
                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                        max_ar_bytes.div_ceil(4) * 4,
                    )
                } else {
                    Vec::new()
                };
                let shared_reduce_addr = shared_reduce_slab.as_ptr() as usize;
                let shared_reduce_len = shared_reduce_slab.capacity();
                let terminal_bcast_len = AtomicUsize::new(0);
                let fallback_coll_outs: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
                let flush_mode = crate::hal::vpu_eup_rom::active_vpu_denormal_flush_mode();

                spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                    let _worker_vpu_guard =
                        crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
                    let _subteam_scope =
                        crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                    for shard_mtx in shard_states.iter().skip(dev_idx).take(1) {
                        let mut st = shard_mtx.lock();
                        let mut typed_regs: Vec<crate::hal::TypedRegisterSlot> = st
                            .registers
                            .iter_mut()
                            .map(|r| crate::hal::TypedRegisterSlot::Bytes(std::mem::take(r)))
                            .collect();
                        let mut cur = 0_usize;
                        let bundles = filtered_bundles.as_slice();
                        while cur < bundles.len() {
                            let mut span_end = cur;
                            while let Some(b) = bundles.get(span_end) {
                                if is_hardware_collective_barrier(b) {
                                    break;
                                }
                                span_end += 1;
                            }
                            if span_end > cur {
                                let span_slice = bundles.get(cur..span_end).unwrap_or(&[]);
                                {
                                    let AlignedSpmdDeviceShardState {
                                        vm, last_result, ..
                                    } = &mut *st;
                                    vm.step_bundles_on_typed_registers_span(
                                        span_slice,
                                        cur,
                                        default_elem_type,
                                        &mut typed_regs,
                                        last_result,
                                        Some(slot_last_uses),
                                    );
                                }
                                cur = span_end;
                            }
                            let Some(cb) = bundles.get(cur) else {
                                break;
                            };
                            let src_slot = cb.operand_slots.first().copied().unwrap_or(0);
                            let (src_ptr, src_len) = typed_regs
                                .get(src_slot)
                                .map(crate::hal::TypedRegisterSlot::as_le_bytes_slice)
                                .map_or((0_usize, 0_usize), |sl| (sl.as_ptr() as usize, sl.len()));
                            for ring_slot in dma_ring.iter().skip(dev_idx).take(1) {
                                ring_slot.ptr_addr.store(src_ptr, Ordering::Relaxed);
                                ring_slot.byte_len.store(src_len, Ordering::Release);
                            }
                            let _ = barrier.wait(num_devs);
                            if dev_idx == 0 {
                                let _ = spmd_pool.advance_epoch();
                                crate::runtime_state::global_shared_runtime_state()
                                    .record_hardware_ici_ring_collective(
                                        u16::try_from(num_devs).unwrap_or(4),
                                    );
                            }

                            let elem_ty = cb
                                .attrs
                                .output_shape
                                .as_ref()
                                .map_or(default_elem_type, |s| s.element_type);
                            let ordered_n_group = match cb.attrs.replica_groups.as_slice() {
                                [] => true,
                                [g] => {
                                    g.len() == num_devs
                                        && g.iter().enumerate().all(|(idx, &v)| v == idx)
                                }
                                _ => false,
                            };
                            let uniform_n_ring = num_devs >= 4
                                && src_len > 0
                                && dma_ring
                                    .iter()
                                    .all(|r| r.byte_len.load(Ordering::Acquire) == src_len);
                            let fast_f32_sum_n = uniform_n_ring
                                && cb.opcode == crate::compiler::TpuOpCode::AllReduceSumF32
                                && elem_ty == ElementType::F32
                                && cb.attrs.reduce_op_kind == crate::types::CollectiveReductionOp::Sum
                                && Self::is_full_world_n_replica_sum_groups(
                                    &cb.attrs.replica_groups,
                                    num_devs,
                                )
                                && (src_len % 4) == 0
                                && src_len <= shared_reduce_len;
                            let fast_byte_ag_a2a_n = uniform_n_ring
                                && ordered_n_group
                                && cb.attrs.concat_dim == 0
                                && (cb.opcode == crate::compiler::TpuOpCode::AllGather
                                    || (cb.opcode == crate::compiler::TpuOpCode::AllToAll
                                        && (src_len % num_devs) == 0));
                            let fast_f32_rs_n = uniform_n_ring
                                && ordered_n_group
                                && cb.opcode == crate::compiler::TpuOpCode::ReduceScatter
                                && cb.attrs.concat_dim == 0
                                && elem_ty == ElementType::F32
                                && cb.attrs.reduce_op_kind == crate::types::CollectiveReductionOp::Sum
                                && (src_len % (num_devs * 4)) == 0;
                            let can_bcast_terminal = Self::terminal_replicated_bcast_ok(
                                cb.output_slot,
                                bundles.get(cur + 1..).unwrap_or(&[]),
                                &prog.output_slots,
                                prog.output_shapes.len(),
                            );
                            let mut skip_remaining = false;
                            if fast_f32_sum_n {
                                let total_f32 = src_len / 4;
                                let chunk = total_f32.div_ceil(num_devs);
                                let f_start = (dev_idx * chunk).min(total_f32);
                                let f_end = ((dev_idx + 1) * chunk).min(total_f32);
                                if f_end > f_start {
                                    let ptrs: smallvec::SmallVec<[*const f32; 16]> = dma_ring
                                        .iter()
                                        .map(|slot| {
                                            slot.ptr_addr.load(Ordering::Acquire) as *const f32
                                        })
                                        .collect();
                                    let dst_p = shared_reduce_addr as *mut f32;
                                    let stripe_len = f_end - f_start;
                                    // SAFETY: All `num_devs` shards published `src_len` (`total_f32 * 4`)
                                    // bytes before `barrier.wait`, and `[f_start..f_end)` is disjoint per worker.
                                    let dst_stripe = unsafe {
                                        std::slice::from_raw_parts_mut(dst_p.add(f_start), stripe_len)
                                    };
                                    for (tile_idx, dst_tile) in
                                        dst_stripe.chunks_mut(4096).enumerate()
                                    {
                                        let t_len = dst_tile.len();
                                        let base = f_start + tile_idx * 4096;
                                        if flush_mode
                                            == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                                        {
                                            for (p_idx, &p) in ptrs.iter().enumerate() {
                                                if p_idx == 0 {
                                                    // SAFETY: `p.add(base)` has `t_len` readable `f32` values.
                                                    unsafe {
                                                        std::ptr::copy_nonoverlapping(
                                                            p.add(base),
                                                            dst_tile.as_mut_ptr(),
                                                            t_len,
                                                        );
                                                    }
                                                } else {
                                                    // SAFETY: `p.add(base)` has `t_len` aligned `f32` values in shard `p_idx`.
                                                    let src_tile = unsafe {
                                                        std::slice::from_raw_parts(p.add(base), t_len)
                                                    };
                                                    for (acc_f, &v) in
                                                        dst_tile.iter_mut().zip(src_tile.iter())
                                                    {
                                                        *acc_f += v;
                                                    }
                                                }
                                            }
                                        } else {
                                            dst_tile.fill(0.0_f32);
                                            for &p in &ptrs {
                                                for (k, slot_f) in dst_tile.iter_mut().enumerate() {
                                                    // SAFETY: `base + k < f_end <= total_f32` within each shard's buffer.
                                                    let v = unsafe {
                                                        flush_mode.apply_f32(
                                                            p.add(base + k).read_unaligned(),
                                                        )
                                                    };
                                                    *slot_f = flush_mode.apply_f32(*slot_f + v);
                                                }
                                            }
                                        }
                                    }
                                }
                                let _ = barrier.wait(num_devs);
                                if can_bcast_terminal && src_len > MAX_INLINE_SMALL_TENSOR_BYTES {
                                    if dev_idx == 0 {
                                        terminal_bcast_len.store(src_len, Ordering::Release);
                                    }
                                    skip_remaining = true;
                                } else {
                                    // SAFETY: `shared_reduce_addr` points to `shared_reduce_slab` (`capacity >= src_len` bytes)
                                    // completely written by all `num_devs` workers before `barrier.wait` above.
                                    let src_bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            shared_reduce_addr as *const u8,
                                            src_len,
                                        )
                                    };
                                    let copied = copy_slice_to_uninit_slab_inline(src_bytes);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(&copied);
                                    }
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(copied));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                }
                            } else if fast_byte_ag_a2a_n {
                                let is_ag = cb.opcode == crate::compiler::TpuOpCode::AllGather;
                                let out_total = if is_ag { src_len * num_devs } else { src_len };
                                let seg_len = if is_ag { src_len } else { src_len / num_devs };
                                let src_off = if is_ag { 0 } else { dev_idx * seg_len };
                                if can_bcast_terminal
                                    && is_ag
                                    && out_total > MAX_INLINE_SMALL_TENSOR_BYTES
                                    && out_total <= shared_reduce_len
                                {
                                    for own_slot in dma_ring.iter().skip(dev_idx).take(1) {
                                        let p = own_slot.ptr_addr.load(Ordering::Acquire)
                                            as *const u8;
                                        // SAFETY: Worker `dev_idx` writes exclusively to disjoint
                                        // `[dev_idx * seg_len .. (dev_idx + 1) * seg_len)` inside `shared_reduce_slab`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                p,
                                                (shared_reduce_addr as *mut u8)
                                                    .add(dev_idx * seg_len),
                                                seg_len,
                                            );
                                        }
                                    }
                                    if dev_idx == 0 {
                                        terminal_bcast_len.store(out_total, Ordering::Release);
                                    }
                                    skip_remaining = true;
                                } else {
                                    let mut dst_b =
                                        crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                                            out_total,
                                        );
                                    let dst_ptr = dst_b.as_mut_ptr();
                                    for step in 0..num_devs {
                                        let r_idx = (dev_idx + step) % num_devs;
                                        for r_slot in dma_ring.iter().skip(r_idx).take(1) {
                                            let p = r_slot.ptr_addr.load(Ordering::Acquire)
                                                as *const u8;
                                            // SAFETY: Each of the `num_devs` shards published `src_len` immutable bytes
                                            // before `barrier.wait`, `src_off + seg_len <= src_len`, and `dst_b` has
                                            // capacity `>= num_devs * seg_len == out_total`.
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    p.add(src_off),
                                                    dst_ptr.add(r_idx * seg_len),
                                                    seg_len,
                                                );
                                            }
                                        }
                                    }
                                    // SAFETY: All `[0 .. out_total)` bytes were initialized across `0..num_devs` above.
                                    unsafe {
                                        dst_b.set_len(out_total);
                                    }
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(&dst_b);
                                    }
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(dst_b));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                }
                            } else if fast_f32_rs_n {
                                let shard_f32 = (src_len / 4) / num_devs;
                                let f_base = dev_idx * shard_f32;
                                let ptrs: smallvec::SmallVec<[*const f32; 16]> = dma_ring
                                    .iter()
                                    .map(|slot| slot.ptr_addr.load(Ordering::Acquire) as *const f32)
                                    .collect();
                                let out_bytes_len = shard_f32 * 4;
                                let mut dst_b =
                                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(
                                        out_bytes_len,
                                    );
                                let dst_ptr = dst_b.as_mut_ptr();
                                let mut tile_buf = [0.0_f32; 4096];
                                let mut tile_off = 0_usize;
                                while tile_off < shard_f32 {
                                    let t_len = (shard_f32 - tile_off).min(4096);
                                    let base = f_base + tile_off;
                                    if flush_mode
                                        == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                                    {
                                        for (p_idx, &p) in ptrs.iter().enumerate() {
                                            if p_idx == 0 {
                                                // SAFETY: `p.add(base)` has `t_len <= 4096` readable `f32` values.
                                                unsafe {
                                                    std::ptr::copy_nonoverlapping(
                                                        p.add(base),
                                                        tile_buf.as_mut_ptr(),
                                                        t_len,
                                                    );
                                                }
                                            } else {
                                                // SAFETY: `p.add(base)` has `t_len <= 4096` aligned `f32` values.
                                                let src_sub = unsafe {
                                                    std::slice::from_raw_parts(p.add(base), t_len)
                                                };
                                                let dst_sub =
                                                    tile_buf.get_mut(..t_len).unwrap_or(&mut []);
                                                for (acc_f, &v) in
                                                    dst_sub.iter_mut().zip(src_sub.iter())
                                                {
                                                    *acc_f += v;
                                                }
                                            }
                                        }
                                    } else {
                                        for slot_f in tile_buf.iter_mut().take(t_len) {
                                            *slot_f = 0.0_f32;
                                        }
                                        for &p in &ptrs {
                                            for (k, slot_f) in
                                                tile_buf.iter_mut().take(t_len).enumerate()
                                            {
                                                // SAFETY: Each shard published `num_devs * shard_f32` `f32` elements.
                                                let v = unsafe {
                                                    flush_mode
                                                        .apply_f32(p.add(base + k).read_unaligned())
                                                };
                                                *slot_f = flush_mode.apply_f32(*slot_f + v);
                                            }
                                        }
                                    }
                                    #[cfg(target_endian = "little")]
                                    {
                                        let tile_le = bytemuck::cast_slice::<f32, u8>(&tile_buf);
                                        // SAFETY: `tile_off * 4 + t_len * 4 <= out_bytes_len <= dst_b.capacity()`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                tile_le.as_ptr(),
                                                dst_ptr.add(tile_off * 4),
                                                t_len * 4,
                                            );
                                        }
                                    }
                                    #[cfg(not(target_endian = "little"))]
                                    for (k, &val) in tile_buf.iter().take(t_len).enumerate() {
                                        let le = val.to_le_bytes();
                                        // SAFETY: `(tile_off + k) * 4 + 4 <= out_bytes_len <= dst_b.capacity()`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                le.as_ptr(),
                                                dst_ptr.add((tile_off + k) * 4),
                                                4,
                                            );
                                        }
                                    }
                                    tile_off += t_len;
                                }
                                // SAFETY: Every byte in `[0 .. out_bytes_len)` was initialized across tiles above.
                                unsafe {
                                    dst_b.set_len(out_bytes_len);
                                }
                                if prog.output_slots.is_empty() {
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(&dst_b);
                                }
                                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                    let mut new_slot =
                                        Some(crate::hal::TypedRegisterSlot::Bytes(dst_b));
                                    for slot_ref in typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                    {
                                        let prev = std::mem::replace(
                                            slot_ref,
                                            new_slot.take().unwrap_or_default(),
                                        );
                                        pool.recycle_slot(prev);
                                    }
                                });
                            } else {
                                if dev_idx == 0 {
                                    let mut views: smallvec::SmallVec<[&[u8]; 8]> =
                                        smallvec::SmallVec::with_capacity(num_devs);
                                    for r in &dma_ring {
                                        let p = r.ptr_addr.load(Ordering::Acquire) as *const u8;
                                        let l = r.byte_len.load(Ordering::Acquire);
                                        let sl = if l == 0 {
                                            &[][..]
                                        } else {
                                            // SAFETY: `l > 0` implies `p` came from a non-empty register slice
                                            // in `typed_regs` that remains immutable until the second barrier.
                                            unsafe { std::slice::from_raw_parts(p, l) }
                                        };
                                        views.push(sl);
                                    }
                                    *fallback_coll_outs.lock() =
                                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                                            cb.opcode,
                                            elem_ty,
                                            &views,
                                            &cb.attrs,
                                        );
                                }
                                let _ = barrier.wait(num_devs);
                                for out_slice in
                                    fallback_coll_outs.lock().iter().skip(dev_idx).take(1)
                                {
                                    let copied =
                                        crate::hal::emulator::copy_slice_to_uninit_large_hbm_slab(
                                            out_slice,
                                        );
                                    crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                        let mut new_slot =
                                            Some(crate::hal::TypedRegisterSlot::Bytes(copied));
                                        for slot_ref in
                                            typed_regs.iter_mut().skip(cb.output_slot).take(1)
                                        {
                                            let prev = std::mem::replace(
                                                slot_ref,
                                                new_slot.take().unwrap_or_default(),
                                            );
                                            pool.recycle_slot(prev);
                                        }
                                    });
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(out_slice);
                                    }
                                }
                            }
                            let _ = barrier.wait(num_devs);
                            if src_slot != cb.output_slot
                                && slot_last_uses.get(src_slot) == Some(&cur)
                            {
                                crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                                    for dead_reg in typed_regs.iter_mut().skip(src_slot).take(1) {
                                        let dead = std::mem::take(dead_reg);
                                        pool.recycle_slot(dead);
                                    }
                                });
                            }
                            cur = if skip_remaining {
                                bundles.len()
                            } else {
                                cur + 1
                            };
                        }
                        crate::hal::ExecutionScratchPool::with_thread_local(|pool| {
                            for (dst, slot) in st.registers.iter_mut().zip(typed_regs) {
                                *dst = slot.into_le_bytes_vec(pool);
                            }
                        });
                        st.sync_active_slot_tokens();
                        drop(st);
                    }
                });
                let bcast_bytes_len = terminal_bcast_len.load(Ordering::Acquire);
                if bcast_bytes_len > 0 {
                    // SAFETY: All `[0 .. bcast_bytes_len)` bytes (`<= shared_reduce_slab.capacity()`)
                    // were initialized across all `num_devs` workers before the collective barrier.
                    unsafe {
                        shared_reduce_slab.set_len(bcast_bytes_len);
                    }
                    shared_broadcast_out = Some(Arc::new(shared_reduce_slab));
                } else if shared_reduce_slab.capacity() > 0 {
                    crate::hal::recycle_large_hbm_slab(shared_reduce_slab);
                }
            }
            for &(out_s, src_s, pc) in &pending_slice_tokens {
                for shard_mtx in &mut shard_states {
                    let st = shard_mtx.get_mut();
                    let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                    st.record_slot_token(out_s, derive_slice_bid(s_bid, pc));
                }
            }
        } else {
            let mut cursor = 0_usize;
            loop {
                while let Some(alias_b) = prog
                    .instruction_bundles
                    .get(cursor)
                    .filter(|b| is_zero_copy_spmd_alias(b))
                {
                    let src_slot = alias_b.operand_slots.first().copied().unwrap_or(0);
                    if alias_b.output_slot != src_slot {
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            let src_bid = st.register_buf_ids.get(src_slot).copied().unwrap_or(0);
                            if src_bid != 0
                                && st.register_buf_ids.get(alias_b.output_slot).copied()
                                    == Some(src_bid)
                            {
                                continue;
                            }
                            st.clear_slot_token(alias_b.output_slot);
                            let lo = src_slot.min(alias_b.output_slot);
                            let hi = src_slot.max(alias_b.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < alias_b.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(hi_vec);
                                    }
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                    if prog.output_slots.is_empty() {
                                        st.last_result.clear();
                                        st.last_result.extend_from_slice(lo_vec);
                                    }
                                }
                            }
                            if src_bid != 0 {
                                st.record_slot_token(alias_b.output_slot, src_bid);
                            }
                        }
                    }
                    cursor += 1;
                }
                let mut span_end = cursor;
                while let Some(b) = prog.instruction_bundles.get(span_end) {
                    if is_collective_or_spmd_barrier(b) {
                        break;
                    }
                    span_end += 1;
                }
                if span_end > cursor {
                    let raw_span = prog
                        .instruction_bundles
                        .get(cursor..span_end)
                        .unwrap_or(&[]);
                    let mut written_in_span: smallvec::SmallVec<[usize; 16]> =
                        smallvec::SmallVec::new();
                    let mut kept_in_span: smallvec::SmallVec<[usize; 16]> =
                        smallvec::SmallVec::with_capacity(raw_span.len());
                    let mut any_skipped_in_span = false;
                    let mut pending_slice_tokens: smallvec::SmallVec<[(usize, usize, u32); 4]> =
                        smallvec::SmallVec::new();
                    for (b_pos, b) in raw_span.iter().enumerate() {
                        let src_s = b.operand_slots.first().copied().unwrap_or(0);
                        let overwritten_later = raw_span.iter().skip(b_pos + 1).any(|later| {
                            (0..=later.attrs.extra_output_shapes.len())
                                .any(|off| later.output_slot.saturating_add(off) == b.output_slot)
                        });
                        let stationary_slice = b.opcode == crate::compiler::TpuOpCode::Slice
                            && b.operand_slots.len() == 1
                            && b.attrs.extra_output_shapes.is_empty()
                            && !written_in_span.contains(&src_s)
                            && !overwritten_later
                            && shard_states.iter_mut().all(|m| {
                                m.get_mut()
                                    .register_buf_ids
                                    .get(src_s)
                                    .copied()
                                    .unwrap_or(0)
                                    != 0
                            });
                        let derive_slice_bid = |src_bid: u64, pc: u32| -> u64 {
                            (src_bid
                                ^ u64::from(pc)
                                    .wrapping_add(1)
                                    .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                | 1
                        };
                        let already_memoized = stationary_slice
                            && shard_states.iter_mut().all(|m| {
                                let st = m.get_mut();
                                let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                                st.register_buf_ids.get(b.output_slot).copied()
                                    == Some(derive_slice_bid(s_bid, b.pc_offset))
                            });
                        for off in 0..=b.attrs.extra_output_shapes.len() {
                            written_in_span.push(b.output_slot.saturating_add(off));
                        }
                        if already_memoized {
                            any_skipped_in_span = true;
                            continue;
                        }
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            for off in 0..=b.attrs.extra_output_shapes.len() {
                                st.clear_slot_token(b.output_slot.saturating_add(off));
                            }
                        }
                        if stationary_slice {
                            pending_slice_tokens.push((b.output_slot, src_s, b.pc_offset));
                        }
                        kept_in_span.push(b_pos);
                    }
                    if !kept_in_span.is_empty() {
                        let filtered_storage: Vec<crate::compiler::TpuInstructionBundle>;
                        let bundle_span: &[crate::compiler::TpuInstructionBundle] =
                            if any_skipped_in_span {
                                filtered_storage = kept_in_span
                                    .iter()
                                    .filter_map(|&pos| raw_span.get(pos).cloned())
                                    .collect();
                                filtered_storage.as_slice()
                            } else {
                                raw_span
                            };
                        if Self::is_lightweight_spmd_span(bundle_span) {
                            let _subteam_scope =
                                crate::hal::SpmdWorkerSubteamScope::enter(0, num_devs);
                            for shard_mtx in &mut shard_states {
                                let st = shard_mtx.get_mut();
                                {
                                    let AlignedSpmdDeviceShardState {
                                        vm,
                                        registers,
                                        last_result,
                                        ..
                                    } = st;
                                    vm.step_bundles_on_registers_typed(
                                        bundle_span,
                                        default_elem_type,
                                        registers,
                                        last_result,
                                    );
                                }
                                st.sync_active_slot_tokens();
                            }
                        } else {
                            spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                                let _worker_vpu_guard =
                                    crate::hal::ScopedVpuTranscendentalProfile::enter(vpu_profile);
                                let _subteam_scope =
                                    crate::hal::SpmdWorkerSubteamScope::enter(dev_idx, num_devs);
                                for shard_mtx in shard_states.iter().skip(dev_idx).take(1) {
                                    let mut st = shard_mtx.lock();
                                    {
                                        let AlignedSpmdDeviceShardState {
                                            vm,
                                            registers,
                                            last_result,
                                            ..
                                        } = &mut *st;
                                        vm.step_bundles_on_registers_typed(
                                            bundle_span,
                                            default_elem_type,
                                            registers,
                                            last_result,
                                        );
                                    }
                                    st.sync_active_slot_tokens();
                                    drop(st);
                                }
                            });
                        }
                        for &(out_s, src_s, pc) in &pending_slice_tokens {
                            for shard_mtx in &mut shard_states {
                                let st = shard_mtx.get_mut();
                                let s_bid = st.register_buf_ids.get(src_s).copied().unwrap_or(0);
                                let derived = (s_bid
                                    ^ u64::from(pc)
                                        .wrapping_add(1)
                                        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    | 1;
                                st.record_slot_token(out_s, derived);
                            }
                        }
                    }
                    cursor = span_end;
                }

                let Some(bundle) = prog.instruction_bundles.get(cursor) else {
                    break;
                };
                if bundle.attrs.custom_call_target == "SPMDFullToShardShape" {
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let out_sh_opt = bundle.attrs.output_shape.as_ref();
                    let out_bytes = out_sh_opt.map_or(0, |s| s.unpadded_byte_size().0);
                    for (dev_idx, shard_mtx) in shard_states.iter_mut().enumerate() {
                        let st = shard_mtx.get_mut();
                        let src_len = st.registers.get(src_slot).map_or(0, Vec::len);
                        if let Some(out_sh) = out_sh_opt
                            && out_bytes > 0
                            && src_len > out_bytes
                        {
                            st.clear_slot_token(bundle.output_slot);
                            let src_bytes = st.registers.get(src_slot).cloned().unwrap_or_default();
                            let inferred_global = bundle
                                .attrs
                                .input_shapes
                                .first()
                                .filter(|s| s.unpadded_byte_size().0 == src_bytes.len())
                                .cloned()
                                .unwrap_or_else(|| {
                                    let mut g = out_sh.clone();
                                    let factor =
                                        i64::try_from((src_bytes.len() / out_bytes).max(1))
                                            .unwrap_or(1);
                                    if let Some(d0) = g.dims.first_mut() {
                                        *d0 = d0.saturating_mul(factor);
                                    }
                                    g
                                });
                            let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                                &bundle.attrs.sharding_spec,
                                &inferred_global,
                                out_sh,
                                num_devs,
                            );
                            let mut extracted = Self::extract_device_shard_from_global(
                                &inferred_global,
                                out_sh,
                                &sh_proto,
                                &src_bytes,
                                dev_idx,
                            );
                            extracted.resize(out_bytes, 0);
                            st.last_result.clone_from(&extracted);
                            Self::write_register_slot(
                                &mut st.registers,
                                bundle.output_slot,
                                extracted,
                            );
                        } else if bundle.output_slot != src_slot {
                            let src_bid = st.register_buf_ids.get(src_slot).copied().unwrap_or(0);
                            if src_bid != 0
                                && st.register_buf_ids.get(bundle.output_slot).copied()
                                    == Some(src_bid)
                            {
                                continue;
                            }
                            st.clear_slot_token(bundle.output_slot);
                            let lo = src_slot.min(bundle.output_slot);
                            let hi = src_slot.max(bundle.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < bundle.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                }
                            }
                            if src_bid != 0 {
                                st.record_slot_token(bundle.output_slot, src_bid);
                            }
                        }
                    }
                } else if bundle.attrs.custom_call_target == "SPMDShardToFullShape" {
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let first_len = shard_states
                        .first_mut()
                        .and_then(|m| m.get_mut().registers.get(src_slot))
                        .map_or(0, Vec::len);
                    if let Some(out_sh) = bundle.attrs.output_shape.as_ref()
                        && first_len > 0
                        && out_sh.unpadded_byte_size().0 > first_len
                    {
                        let per_dev_shards: Vec<Vec<u8>> = shard_states
                            .iter_mut()
                            .map(|m| {
                                m.get_mut()
                                    .registers
                                    .get(src_slot)
                                    .cloned()
                                    .unwrap_or_default()
                            })
                            .collect();
                        let out_bytes = out_sh.unpadded_byte_size().0;
                        let local_sh = bundle
                            .attrs
                            .input_shapes
                            .first()
                            .cloned()
                            .unwrap_or_else(|| out_sh.clone());
                        let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                            &bundle.attrs.sharding_spec,
                            out_sh,
                            &local_sh,
                            num_devs,
                        );
                        let mut full_b = Self::stitch_global_input_from_shards(
                            out_sh,
                            &sh_proto,
                            &per_dev_shards,
                        );
                        full_b.resize(out_bytes, 0);
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            st.clear_slot_token(bundle.output_slot);
                            st.last_result.clone_from(&full_b);
                            Self::write_register_slot(
                                &mut st.registers,
                                bundle.output_slot,
                                full_b.clone(),
                            );
                        }
                    } else {
                        for shard_mtx in &mut shard_states {
                            let st = shard_mtx.get_mut();
                            if bundle.output_slot == src_slot {
                                st.last_result.clear();
                                st.last_result.extend_from_slice(
                                    st.registers.get(src_slot).map_or(&[], Vec::as_slice),
                                );
                                continue;
                            }
                            st.clear_slot_token(bundle.output_slot);
                            let lo = src_slot.min(bundle.output_slot);
                            let hi = src_slot.max(bundle.output_slot);
                            let (left, right) = st.registers.split_at_mut(hi);
                            for (lo_vec, hi_vec) in left
                                .iter_mut()
                                .skip(lo)
                                .take(1)
                                .zip(right.iter_mut().take(1))
                            {
                                if src_slot < bundle.output_slot {
                                    hi_vec.clear();
                                    hi_vec.extend_from_slice(lo_vec);
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(hi_vec);
                                } else {
                                    lo_vec.clear();
                                    lo_vec.extend_from_slice(hi_vec);
                                    st.last_result.clear();
                                    st.last_result.extend_from_slice(lo_vec);
                                }
                            }
                        }
                    }
                } else {
                    let _epoch = spmd_pool.advance_epoch();
                    let elem_ty = bundle
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(default_elem_type, |s| s.element_type);
                    let src_slot = bundle.operand_slots.first().copied().unwrap_or(0);
                    let synced = {
                        let shard_views: smallvec::SmallVec<[&[u8]; 8]> = shard_states
                            .iter_mut()
                            .map(|m| {
                                m.get_mut()
                                    .registers
                                    .get(src_slot)
                                    .map_or(&[][..], Vec::as_slice)
                            })
                            .collect();
                        crate::hal::SpmdCollectiveRendezvousEngine::execute_rendezvous_slices(
                            bundle.opcode,
                            elem_ty,
                            &shard_views,
                            &bundle.attrs,
                        )
                    };
                    for (shard_mtx, out_b) in shard_states.iter_mut().zip(synced) {
                        let st = shard_mtx.get_mut();
                        st.clear_slot_token(bundle.output_slot);
                        if prog.output_slots.is_empty() {
                            st.last_result.clone_from(&out_b);
                        }
                        Self::write_register_slot(&mut st.registers, bundle.output_slot, out_b);
                    }
                }
                cursor += 1;
            }
        }

        let mut staged_outputs = Vec::with_capacity(num_devs);
        let cur_epoch = crate::runtime_state::current_hal_hbm_write_epoch();
        for (idx, (&dev_id, shard_mtx)) in self
            .addressable_devices
            .iter()
            .zip(shard_states.iter_mut())
            .enumerate()
        {
            let st = shard_mtx.get_mut();
            let out_to_donor = per_dev_donations.get(idx);
            let mut dev_outs = Vec::with_capacity(prog.output_shapes.len());
            for (out_idx, out_shape) in prog.output_shapes.iter().enumerate() {
                let can_take_slot = prog.output_slots.get(out_idx).copied().filter(|&s| {
                    prog.output_slots
                        .get(out_idx + 1..)
                        .is_none_or(|rest| !rest.contains(&s))
                });
                let raw_bytes = if let Some(unique_s) = can_take_slot {
                    st.clear_slot_token(unique_s);
                    st.registers
                        .get_mut(unique_s)
                        .map(std::mem::take)
                        .unwrap_or_default()
                } else {
                    prog.output_slots
                        .get(out_idx)
                        .and_then(|&s| st.registers.get(s))
                        .unwrap_or(&st.last_result)
                        .clone()
                };
                let unpadded = out_shape.unpadded_byte_size().0;
                let mut clipped = if unpadded > 0 && raw_bytes.len() > unpadded {
                    let inferred_glob;
                    let glob_sh = match prog.global_output_shapes.get(out_idx) {
                        Some(gs) if gs.unpadded_byte_size().0 == raw_bytes.len() => gs,
                        _ => {
                            inferred_glob = prog
                                .output_slots
                                .get(out_idx)
                                .and_then(|&s| {
                                    prog.instruction_bundles
                                        .iter()
                                        .rev()
                                        .find(|b| b.output_slot == s)
                                        .and_then(|b| b.attrs.output_shape.clone())
                                })
                                .filter(|s| s.unpadded_byte_size().0 == raw_bytes.len())
                                .unwrap_or_else(|| {
                                    let mut g = out_shape.clone();
                                    let factor = i64::try_from((raw_bytes.len() / unpadded).max(1))
                                        .unwrap_or(1);
                                    if let Some(d0) = g.dims.first_mut() {
                                        *d0 = d0.saturating_mul(factor);
                                    }
                                    g
                                });
                            &inferred_glob
                        }
                    };
                    let default_sh = crate::proto::OpShardingProto::default();
                    let out_sh_proto = prog.output_shardings.get(out_idx).unwrap_or(&default_sh);
                    if out_sh_proto.r#type == 3 {
                        Self::extract_device_shard_from_global(
                            glob_sh,
                            out_shape,
                            out_sh_proto,
                            &raw_bytes,
                            idx,
                        )
                    } else {
                        let sh_proto = Self::resolve_spmd_manual_sharding_proto(
                            "", glob_sh, out_shape, num_devs,
                        );
                        Self::extract_device_shard_from_global(
                            glob_sh, out_shape, &sh_proto, &raw_bytes, idx,
                        )
                    }
                } else {
                    raw_bytes
                };
                let shared_arc_for_slot = shared_broadcast_out.as_ref().map(Arc::clone);
                if shared_arc_for_slot.is_none() {
                    clipped.resize(unpadded, 0);
                }
                let staged = match self.stage_spmd_output_slot(
                    dev_id,
                    memory_id,
                    out_shape,
                    out_to_donor.and_then(|plan| plan.get(out_idx).copied().flatten()),
                    &prog.name,
                    out_idx,
                    clipped,
                    shared_arc_for_slot,
                    cur_epoch,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        *self.spmd_shard_states.lock() = shard_states;
                        return Err(e);
                    }
                };
                dev_outs.push(staged);
            }
            staged_outputs.push(dev_outs);
        }
        let all_outputs = Self::finalize_staged_spmd_outputs(staged_outputs);
        *self.spmd_shard_states.lock() = shard_states;
        if let Some(key) = spmd_memo_key {
            self.store_pure_small_spmd_cache(memory_id, key, &all_outputs);
        }
        Ok(all_outputs)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `execute_host_spmd_collective_ring` zero-copy dispatch and empty-`output_slots` sub-768K ring path.

    use super::*;
    use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::types::CollectiveReductionOp;

    /// Verifies `execute_host_spmd_collective_ring` hits the `>= 1 MiB` zero-copy fast path
    /// (both with and without `spmd_memo_key`) and the `< 786_432` empty-`output_slots` ring update.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compilation, buffer allocation, or SPMD execution fails.
    #[test]
    fn test_spmd_collective_ring_zero_copy_memo_and_light_empty_output_slots() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let base_prog = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let devs = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];

        // 1) `>= 1 MiB` single-collective launch with `spmd_memo_key = Some(...)` AND `spmd_memo_key = None`
        let sh_256k_f32 = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let raw_1mib = vec![1.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let b0 = client.buffer_from_host(DeviceId(0), sh_256k_f32.clone(), &raw_1mib)?;
        let b1 = client.buffer_from_host(DeviceId(1), sh_256k_f32.clone(), &raw_1mib)?;
        let b2 = client.buffer_from_host(DeviceId(2), sh_256k_f32.clone(), &raw_1mib)?;
        let b3 = client.buffer_from_host(DeviceId(3), sh_256k_f32.clone(), &raw_1mib)?;
        let large_ar_prog = CompiledProgram {
            name: String::from("zero_copy_ring_entry_1mib"),
            parameter_shapes: vec![sh_256k_f32.clone()],
            output_shapes: vec![sh_256k_f32.clone()],
            output_slots: vec![1],
            instruction_bundles: vec![TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::AllReduceSumF32,
                operand_slots: vec![0],
                output_slot: 1,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_256k_f32.clone()],
                    output_shape: Some(sh_256k_f32),
                    reduce_op_kind: CollectiveReductionOp::Sum,
                    ..InstructionAttrs::default()
                },
            }],
            ..base_prog.clone()
        };
        let loaded_memo = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(large_ar_prog.clone()),
            devs.clone(),
            Arc::clone(&client.hal),
        );
        let outs_memo =
            loaded_memo.execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?;
        assert_eq!(outs_memo.len(), 4);

        let mut loaded_no_memo = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(large_ar_prog),
            devs.clone(),
            Arc::clone(&client.hal),
        );
        loaded_no_memo.pure_small_spmd_eligible = false;
        let outs_no_memo = loaded_no_memo
            .execute_all_devices(MemorySpaceId(0), &[&[&b0], &[&b1], &[&b2], &[&b3]])?;
        assert_eq!(outs_no_memo.len(), 4);
        for buf in [b0, b1, b2, b3] {
            buf.delete()?;
        }

        // 2) `span_work < 786_432` fused ring collective with `prog.output_slots.is_empty()`
        let sh_4_f32 = Shape::new(ElementType::F32, vec![4], None, None)?;
        let raw_16b = [1.0_f32, 2.0, 3.0, 4.0].map(f32::to_le_bytes).concat();
        let s0 = client.buffer_from_host(DeviceId(0), sh_4_f32.clone(), &raw_16b)?;
        let s1 = client.buffer_from_host(DeviceId(1), sh_4_f32.clone(), &raw_16b)?;
        let s2 = client.buffer_from_host(DeviceId(2), sh_4_f32.clone(), &raw_16b)?;
        let s3 = client.buffer_from_host(DeviceId(3), sh_4_f32.clone(), &raw_16b)?;
        let mut light_empty_slots = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(CompiledProgram {
                name: String::from("light_span_empty_output_slots_ar"),
                parameter_shapes: vec![sh_4_f32.clone()],
                output_shapes: vec![sh_4_f32.clone()],
                output_slots: Vec::new(),
                instruction_bundles: vec![TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::AllReduceSumF32,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_4_f32.clone()],
                        output_shape: Some(sh_4_f32),
                        reduce_op_kind: CollectiveReductionOp::Sum,
                        ..InstructionAttrs::default()
                    },
                }],
                ..base_prog
            }),
            devs,
            Arc::clone(&client.hal),
        );
        light_empty_slots.pure_small_spmd_eligible = false;
        let light_outs = light_empty_slots
            .execute_all_devices(MemorySpaceId(0), &[&[&s0], &[&s1], &[&s2], &[&s3]])?;
        assert_eq!(light_outs.len(), 4);
        for buf in [s0, s1, s2, s3] {
            buf.delete()?;
        }
        Ok(())
    }
}
