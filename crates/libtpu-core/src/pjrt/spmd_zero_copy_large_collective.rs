//! Zero-copy borrowed-slab fast path for `>= 1 MiB` single-collective SPMD launches.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

impl PjrtCoreLoadedExecutable {
    /// Executes single-collective (`AllReduceSumF32`, `ReduceScatter`, `AllGather`, `AllToAll`)
    /// `>= 1 MiB` SPMD programs directly over borrowed `Arc<Vec<u8>>` input buffers without copying
    /// multi-GiB parameters into `spmd_shard_states` or reading back across `PCIe` BAR2 MMIO.
    ///
    /// # Arguments
    ///
    /// * `memory_id` - Destination [`MemorySpaceId`] for output buffers.
    /// * `per_device_inputs` - Per-device parameter buffer slices.
    /// * `per_dev_donations` - Resolved per-device donation plans.
    #[allow(clippy::too_many_lines)]
    pub(super) fn try_execute_zero_copy_large_single_collective(
        &self,
        memory_id: MemorySpaceId,
        per_device_inputs: &[&[&PjrtCoreBuffer]],
        per_dev_donations: &[DeviceDonationPlan<'_>],
    ) -> LibTpuResult<Option<Vec<Vec<PjrtCoreBuffer>>>> {
        let prog = &self.executable.program;
        let num_devs = self.addressable_devices.len();
        let [out_shape] = prog.output_shapes.as_slice() else {
            return Ok(None);
        };
        if !(4..=16).contains(&num_devs)
            || per_dev_donations
                .iter()
                .any(|plan| plan.iter().any(Option::is_some))
        {
            return Ok(None);
        }
        let resolve_alias = |aliases: &[(usize, usize)], raw_slot: usize| -> usize {
            aliases
                .iter()
                .rev()
                .find(|&&(from_s, _)| from_s == raw_slot)
                .map_or(raw_slot, |&(_, to_s)| to_s)
        };
        let mut slot_aliases: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
        let mut single_cb: Option<&crate::compiler::TpuInstructionBundle> = None;
        let mut single_src_slot = usize::MAX;
        for b in &prog.instruction_bundles {
            if matches!(
                b.opcode,
                crate::compiler::TpuOpCode::OutboundDma | crate::compiler::TpuOpCode::WaitDma
            ) && b.operand_slots.len() == 1
                && b.operand_slots.first().copied() == Some(b.output_slot)
            {
                continue;
            }
            let is_spmd_shape_cast = matches!(
                b.attrs.custom_call_target.as_str(),
                "SPMDFullToShardShape"
                    | "SPMDShardToFullShape"
                    | "xla.sdy.GlobalToLocalShape"
                    | "xla.sdy.LocalToGlobalShape"
            );
            let is_alias = b.operand_slots.len() == 1
                && b.attrs.extra_output_shapes.is_empty()
                && b.attrs.fused_dag.is_none()
                && b.attrs
                    .input_shapes
                    .first()
                    .zip(b.attrs.output_shape.as_ref())
                    .is_some_and(|(i_sh, o_sh)| {
                        let i_b = i_sh.unpadded_byte_size().0;
                        let o_b = o_sh.unpadded_byte_size().0;
                        let max_b = i_b.max(o_b);
                        let min_b = i_b.min(o_b);
                        i_sh.element_type == o_sh.element_type
                            && (i_b == o_b
                                || (is_spmd_shape_cast && max_b == min_b.saturating_mul(num_devs)))
                    })
                && match b.attrs.custom_call_target.as_str() {
                    "" => matches!(
                        b.opcode,
                        crate::compiler::TpuOpCode::Identity | crate::compiler::TpuOpCode::Reshape
                    ),
                    "Sharding"
                    | "SPMDFullToShardShape"
                    | "SPMDShardToFullShape"
                    | "xla.sdy.GlobalToLocalShape"
                    | "xla.sdy.LocalToGlobalShape" => {
                        matches!(
                            b.opcode,
                            crate::compiler::TpuOpCode::Identity
                                | crate::compiler::TpuOpCode::CustomCall
                        )
                    }
                    _ => false,
                };
            if is_alias {
                let raw_src = b.operand_slots.first().copied().unwrap_or(0);
                let resolved = resolve_alias(&slot_aliases, raw_src);
                if b.output_slot != resolved {
                    slot_aliases.push((b.output_slot, resolved));
                }
                continue;
            }
            if single_cb.is_some()
                || !matches!(
                    b.opcode,
                    crate::compiler::TpuOpCode::AllReduceSumF32
                        | crate::compiler::TpuOpCode::ReduceScatter
                        | crate::compiler::TpuOpCode::AllGather
                        | crate::compiler::TpuOpCode::AllToAll
                )
            {
                return Ok(None);
            }
            let raw_src = b.operand_slots.first().copied().unwrap_or(usize::MAX);
            single_src_slot = resolve_alias(&slot_aliases, raw_src);
            slot_aliases.retain(|&mut (from_s, _)| from_s != b.output_slot);
            single_cb = Some(b);
        }
        let Some(cb) = single_cb else {
            return Ok(None);
        };
        if single_src_slot >= prog.parameter_shapes.len() {
            return Ok(None);
        }
        if let Some(&out_s) = prog.output_slots.first()
            && resolve_alias(&slot_aliases, out_s) != cb.output_slot
        {
            return Ok(None);
        }
        let elem_ty = cb
            .attrs
            .output_shape
            .as_ref()
            .unwrap_or(out_shape)
            .element_type;
        let ordered_n_group = match cb.attrs.replica_groups.as_slice() {
            [] => true,
            [g] => g.len() == num_devs && g.iter().enumerate().all(|(idx, &v)| v == idx),
            _ => false,
        };
        let mut sources: Vec<Arc<Vec<u8>>> = Vec::with_capacity(num_devs);
        let mut src_len = 0_usize;
        for dev_idx in 0..num_devs {
            let Some(&buf) = per_device_inputs
                .get(dev_idx)
                .and_then(|s| s.get(single_src_slot))
            else {
                return Ok(None);
            };
            if buf.is_deleted() {
                return Err(LibTpuError::BufferDeleted {
                    buffer_id: buf.id.0,
                });
            }
            let Some(arc_v) = buf.borrow_deferred_hbm_arc() else {
                return Ok(None);
            };
            let len = arc_v.len();
            if len < 1_048_576 {
                return Ok(None);
            }
            if dev_idx == 0 {
                src_len = len;
            } else if len != src_len {
                return Ok(None);
            }
            sources.push(arc_v);
        }
        let out_unpadded = out_shape.unpadded_byte_size().0;
        let on_dev_sz = out_shape.on_device_byte_size();
        let spmd_pool = global_spmd_device_worker_pool();
        match cb.opcode {
            crate::compiler::TpuOpCode::AllToAll => {
                if !ordered_n_group
                    || cb.attrs.concat_dim != 0
                    || (src_len % num_devs) != 0
                    || out_unpadded != src_len
                {
                    return Ok(None);
                }
                let _ = spmd_pool.advance_epoch();
                crate::runtime_state::global_shared_runtime_state()
                    .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                let seg_len = src_len / num_devs;
                let shared_sources = Arc::new(sources);
                let mut all_outs = Vec::with_capacity(num_devs);
                for (dev_idx, &dev_id) in self.addressable_devices.iter().enumerate() {
                    let addr = self.hal.allocate_device_memory(
                        dev_id,
                        MemoryKind::DeviceHbm,
                        on_dev_sz,
                    )?;
                    let buf = PjrtCoreBuffer::new_deferred_segmented_gather(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        DeferredSegmentedGather {
                            sources: Arc::clone(&shared_sources),
                            src_offset: dev_idx * seg_len,
                            seg_len,
                        },
                        Arc::clone(&self.hal),
                    );
                    all_outs.push(vec![buf]);
                }
                Ok(Some(all_outs))
            }
            crate::compiler::TpuOpCode::AllGather => {
                let out_total = src_len.saturating_mul(num_devs);
                if !ordered_n_group || cb.attrs.concat_dim != 0 || out_unpadded != out_total {
                    return Ok(None);
                }
                let _ = spmd_pool.advance_epoch();
                crate::runtime_state::global_shared_runtime_state()
                    .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                let mut shared_out =
                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(out_total);
                let dst_addr = shared_out.as_mut_ptr() as usize;
                spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                    for src_arc in sources.iter().skip(dev_idx).take(1) {
                        // SAFETY: Worker `dev_idx` writes exclusively to disjoint
                        // `[dev_idx * src_len .. (dev_idx + 1) * src_len)` inside `shared_out`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_arc.as_ptr(),
                                (dst_addr as *mut u8).add(dev_idx * src_len),
                                src_len,
                            );
                        }
                    }
                });
                // SAFETY: Every byte in `[0 .. out_total)` was initialized across `0..num_devs`.
                unsafe {
                    shared_out.set_len(out_total);
                }
                let shared_arc = Arc::new(shared_out);
                let mut all_outs = Vec::with_capacity(num_devs);
                for &dev_id in &self.addressable_devices {
                    let addr = self.hal.allocate_device_memory(
                        dev_id,
                        MemoryKind::DeviceHbm,
                        on_dev_sz,
                    )?;
                    all_outs.push(vec![PjrtCoreBuffer::new_deferred_hbm_arc(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        Arc::clone(&shared_arc),
                        Arc::clone(&self.hal),
                    )]);
                }
                Ok(Some(all_outs))
            }
            crate::compiler::TpuOpCode::AllReduceSumF32 => {
                if elem_ty != ElementType::F32
                    || cb.attrs.reduce_op_kind != crate::types::CollectiveReductionOp::Sum
                    || !Self::is_full_world_n_replica_sum_groups(&cb.attrs.replica_groups, num_devs)
                    || (src_len % 4) != 0
                    || out_unpadded != src_len
                {
                    return Ok(None);
                }
                let _ = spmd_pool.advance_epoch();
                crate::runtime_state::global_shared_runtime_state()
                    .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                let total_f32 = src_len / 4;
                let chunk = total_f32.div_ceil(num_devs);
                let mut shared_out =
                    crate::hal::emulator::take_uninit_large_hbm_slab_capacity(src_len);
                let dst_addr = shared_out.as_mut_ptr() as usize;
                let flush_mode = crate::hal::vpu_eup_rom::active_vpu_denormal_flush_mode();
                let ptrs: smallvec::SmallVec<[usize; 16]> =
                    sources.iter().map(|a| a.as_ptr() as usize).collect();
                spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                    let f_start = (dev_idx * chunk).min(total_f32);
                    let f_end = ((dev_idx + 1) * chunk).min(total_f32);
                    let dst_p = dst_addr as *mut f32;
                    let stripe_len = f_end.saturating_sub(f_start);
                    // SAFETY: `[f_start .. f_end)` is disjoint per worker inside `shared_out`.
                    let dst_stripe =
                        unsafe { std::slice::from_raw_parts_mut(dst_p.add(f_start), stripe_len) };
                    for (tile_idx, dst_tile) in dst_stripe.chunks_mut(4096).enumerate() {
                        let t_len = dst_tile.len();
                        let base = f_start + tile_idx * 4096;
                        if flush_mode == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                        {
                            for (p_idx, &p_raw) in ptrs.iter().enumerate() {
                                let p = p_raw as *const f32;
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
                                    for (k, acc_f) in dst_tile.iter_mut().enumerate() {
                                        // SAFETY: `base + k < total_f32` within shard `p_idx`.
                                        *acc_f += unsafe { p.add(base + k).read_unaligned() };
                                    }
                                }
                            }
                        } else {
                            dst_tile.fill(0.0_f32);
                            for &p_raw in &ptrs {
                                let p = p_raw as *const f32;
                                for (k, slot_f) in dst_tile.iter_mut().enumerate() {
                                    // SAFETY: `base + k < total_f32` within each shard buffer.
                                    let v = unsafe {
                                        flush_mode.apply_f32(p.add(base + k).read_unaligned())
                                    };
                                    *slot_f = flush_mode.apply_f32(*slot_f + v);
                                }
                            }
                        }
                    }
                });
                // SAFETY: Every byte in `[0 .. src_len)` was initialized across `0..num_devs`.
                unsafe {
                    shared_out.set_len(src_len);
                }
                let shared_arc = Arc::new(shared_out);
                let mut all_outs = Vec::with_capacity(num_devs);
                for &dev_id in &self.addressable_devices {
                    let addr = self.hal.allocate_device_memory(
                        dev_id,
                        MemoryKind::DeviceHbm,
                        on_dev_sz,
                    )?;
                    all_outs.push(vec![PjrtCoreBuffer::new_deferred_hbm_arc(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        Arc::clone(&shared_arc),
                        Arc::clone(&self.hal),
                    )]);
                }
                Ok(Some(all_outs))
            }
            _ => {
                let shard_f32 = (src_len / 4) / num_devs;
                let out_bytes_len = shard_f32 * 4;
                if !ordered_n_group
                    || cb.attrs.concat_dim != 0
                    || elem_ty != ElementType::F32
                    || cb.attrs.reduce_op_kind != crate::types::CollectiveReductionOp::Sum
                    || (src_len % (num_devs * 4)) != 0
                    || out_unpadded != out_bytes_len
                {
                    return Ok(None);
                }
                let _ = spmd_pool.advance_epoch();
                crate::runtime_state::global_shared_runtime_state()
                    .record_hardware_ici_ring_collective(u16::try_from(num_devs).unwrap_or(4));
                let per_dev_vecs: Vec<Mutex<Vec<u8>>> =
                    (0..num_devs).map(|_| Mutex::new(Vec::new())).collect();
                let flush_mode = crate::hal::vpu_eup_rom::active_vpu_denormal_flush_mode();
                let ptrs: smallvec::SmallVec<[usize; 16]> =
                    sources.iter().map(|a| a.as_ptr() as usize).collect();
                spmd_pool.execute_device_shards(num_devs, |dev_idx| {
                    let f_base = dev_idx * shard_f32;
                    let mut dst_b =
                        crate::hal::emulator::take_uninit_large_hbm_slab_capacity(out_bytes_len);
                    let dst_ptr = dst_b.as_mut_ptr();
                    let mut tile_buf = [0.0_f32; 4096];
                    let mut tile_off = 0_usize;
                    while tile_off < shard_f32 {
                        let t_len = (shard_f32 - tile_off).min(4096);
                        let base = f_base + tile_off;
                        if flush_mode == crate::types::VpuDenormalFlushMode::PreserveIeeeSubnormals
                        {
                            for (p_idx, &p_raw) in ptrs.iter().enumerate() {
                                let p = p_raw as *const f32;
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
                                    let dst_sub = tile_buf.get_mut(..t_len).unwrap_or(&mut []);
                                    for (k, acc_f) in dst_sub.iter_mut().enumerate() {
                                        // SAFETY: `base + k < num_devs * shard_f32` in shard `p_idx`.
                                        *acc_f += unsafe { p.add(base + k).read_unaligned() };
                                    }
                                }
                            }
                        } else {
                            for slot_f in tile_buf.iter_mut().take(t_len) {
                                *slot_f = 0.0_f32;
                            }
                            for &p_raw in &ptrs {
                                let p = p_raw as *const f32;
                                for (k, slot_f) in tile_buf.iter_mut().take(t_len).enumerate() {
                                    // SAFETY: `base + k < num_devs * shard_f32` in each shard.
                                    let v = unsafe {
                                        flush_mode.apply_f32(p.add(base + k).read_unaligned())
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
                    // SAFETY: Every byte in `[0 .. out_bytes_len)` was initialized across tiles.
                    unsafe {
                        dst_b.set_len(out_bytes_len);
                    }
                    for slot_mtx in per_dev_vecs.iter().skip(dev_idx).take(1) {
                        *slot_mtx.lock() = std::mem::take(&mut dst_b);
                    }
                });
                let mut all_outs = Vec::with_capacity(num_devs);
                for (&dev_id, vec_mtx) in self.addressable_devices.iter().zip(per_dev_vecs) {
                    let addr = self.hal.allocate_device_memory(
                        dev_id,
                        MemoryKind::DeviceHbm,
                        on_dev_sz,
                    )?;
                    all_outs.push(vec![PjrtCoreBuffer::new_deferred_hbm_arc(
                        dev_id,
                        memory_id,
                        out_shape.clone(),
                        addr,
                        Arc::new(vec_mtx.into_inner()),
                        Arc::clone(&self.hal),
                    )]);
                }
                Ok(Some(all_outs))
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Exhaustive unit tests for `try_execute_zero_copy_large_single_collective` across all four collectives and guard arms.

    use super::*;
    use crate::compiler::{FusedElementwiseDag, InstructionAttrs, TpuInstructionBundle, TpuOpCode};
    use crate::types::{CollectiveReductionOp, FusionKind, FusionRegionId, VpuDenormalFlushMode};

    /// Constructs a baseline 4-device `PjrtCoreLoadedExecutable` from `prog` on `client`.
    ///
    /// # Arguments
    ///
    /// * `client` - Active `PjrtCoreClient` under test.
    /// * `prog` - Custom `CompiledProgram` under test.
    fn make_4dev_loaded(
        client: &PjrtCoreClient,
        prog: CompiledProgram,
    ) -> PjrtCoreLoadedExecutable {
        PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(prog),
            vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            Arc::clone(&client.hal),
        )
    }

    /// Constructs an empty per-device donation plan slice for 4 devices with 1 output each.
    fn empty_4dev_donations<'a>() -> [DeviceDonationPlan<'a>; 4] {
        [
            smallvec::smallvec![None],
            smallvec::smallvec![None],
            smallvec::smallvec![None],
            smallvec::smallvec![None],
        ]
    }

    /// Allocates 4 uniform `PjrtCoreBuffer`s of `shape` populated with `host_bytes`.
    ///
    /// # Arguments
    ///
    /// * `client` - Active `PjrtCoreClient`.
    /// * `shape` - Per-device buffer `Shape`.
    /// * `host_bytes` - Initial host byte payload.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if buffer allocation fails.
    fn alloc_4dev_buffers(
        client: &PjrtCoreClient,
        shape: &Shape,
        host_bytes: &[u8],
    ) -> LibTpuResult<[PjrtCoreBuffer; 4]> {
        let shared = Arc::new(host_bytes.to_vec());
        let mk_one = |dev_id: DeviceId| -> LibTpuResult<PjrtCoreBuffer> {
            let addr = client.hal.allocate_device_memory(
                dev_id,
                MemoryKind::DeviceHbm,
                shape.on_device_byte_size(),
            )?;
            Ok(PjrtCoreBuffer::new_deferred_hbm_arc(
                dev_id,
                MemorySpaceId(0),
                shape.clone(),
                addr,
                Arc::clone(&shared),
                Arc::clone(&client.hal),
            ))
        };
        Ok([
            mk_one(DeviceId(0))?,
            mk_one(DeviceId(1))?,
            mk_one(DeviceId(2))?,
            mk_one(DeviceId(3))?,
        ])
    }

    /// Builds a single-bundle `TpuInstructionBundle` for testing alias and collective classification.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Bundle `TpuOpCode`.
    /// * `operands` - Source slot indices.
    /// * `output_slot` - Destination slot index.
    /// * `attrs` - Bundle `InstructionAttrs`.
    const fn mk_bundle(
        opcode: TpuOpCode,
        operands: Vec<usize>,
        output_slot: usize,
        attrs: InstructionAttrs,
    ) -> TpuInstructionBundle {
        TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: operands,
            output_slot,
            sync_flag_id: 0,
            attrs,
        }
    }

    /// Verifies top-level device/output/donation guards, DMA marker skips, and attribute rejection guards.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if template compilation or buffer creation fails.
    #[test]
    fn test_zero_copy_large_collective_top_and_dma_guards() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_1m = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_s32 = Shape::new(ElementType::S32, vec![262_144], None, None)?;
        let raw_1m = vec![1.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_1m, &raw_1m)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let no_don = empty_4dev_donations();

        let two_out = make_4dev_loaded(
            &client,
            CompiledProgram {
                output_shapes: vec![sh_1m.clone(), sh_1m.clone()],
                ..tpl.clone()
            },
        );
        assert!(
            two_out
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &per_dev, &no_don)?
                .is_none()
        );
        let two_dev = PjrtCoreLoadedExecutable::new(
            PjrtCoreExecutable::new(tpl.clone()),
            vec![DeviceId(0), DeviceId(1)],
            Arc::clone(&client.hal),
        );
        assert!(
            two_dev
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &per_dev, &no_don)?
                .is_none()
        );
        {
            let with_don: [DeviceDonationPlan<'_>; 4] = [
                smallvec::smallvec![Some((0, &b0))],
                smallvec::smallvec![None],
                smallvec::smallvec![None],
                smallvec::smallvec![None],
            ];
            let base_4 = make_4dev_loaded(&client, tpl.clone());
            assert!(
                base_4
                    .try_execute_zero_copy_large_single_collective(
                        MemorySpaceId(0),
                        &per_dev,
                        &with_don
                    )?
                    .is_none()
            );
        }

        let same_attrs = InstructionAttrs {
            input_shapes: vec![sh_1m.clone()],
            output_shape: Some(sh_1m.clone()),
            ..InstructionAttrs::default()
        };
        let dma_and_attr_rejects: [Vec<TpuInstructionBundle>; 6] = [
            vec![mk_bundle(
                TpuOpCode::OutboundDma,
                Vec::new(),
                0,
                InstructionAttrs::default(),
            )],
            vec![mk_bundle(
                TpuOpCode::WaitDma,
                vec![0],
                1,
                InstructionAttrs::default(),
            )],
            vec![mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                1,
                InstructionAttrs {
                    extra_output_shapes: vec![sh_1m.clone()],
                    ..same_attrs.clone()
                },
            )],
            vec![mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                1,
                InstructionAttrs {
                    fused_dag: Some(FusedElementwiseDag {
                        kind: FusionKind::LoopElementwise,
                        region_id: FusionRegionId(0),
                        output_elems: 4,
                        num_local_regs: 1,
                        output_reg: 0,
                        external_strides: Vec::new(),
                        ops: Vec::new(),
                    }),
                    ..same_attrs
                },
            )],
            vec![mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                1,
                InstructionAttrs::default(),
            )],
            vec![mk_bundle(
                TpuOpCode::Convert,
                vec![0],
                1,
                InstructionAttrs {
                    input_shapes: vec![sh_1m.clone()],
                    output_shape: Some(sh_s32),
                    ..InstructionAttrs::default()
                },
            )],
        ];
        for bundles in dma_and_attr_rejects {
            let ex = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_1m.clone()],
                    output_shapes: vec![sh_1m.clone()],
                    output_slots: vec![1],
                    instruction_bundles: bundles,
                    ..tpl.clone()
                },
            );
            assert!(
                ex.try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &per_dev,
                    &no_don
                )?
                .is_none()
            );
        }
        for buf in [b0, b1, b2, b3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies non-alias target rejections, multi-collective/no-collective rejection, and out-of-range operand slot rejection.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if template compilation or buffer creation fails.
    #[test]
    fn test_zero_copy_large_collective_alias_reject_guards() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_1m = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_4m = Shape::new(ElementType::F32, vec![1_048_576], None, None)?;
        let sh_2m = Shape::new(ElementType::F32, vec![524_288], None, None)?;
        let raw_1m = vec![1.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_1m, &raw_1m)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let no_don = empty_4dev_donations();
        let same_attrs = InstructionAttrs {
            input_shapes: vec![sh_1m.clone()],
            output_shape: Some(sh_1m.clone()),
            ..InstructionAttrs::default()
        };
        let ar_bundle = mk_bundle(TpuOpCode::AllReduceSumF32, vec![0], 1, same_attrs.clone());

        let alias_rejects: [Vec<TpuInstructionBundle>; 8] = [
            vec![mk_bundle(
                TpuOpCode::Reshape,
                vec![0],
                1,
                InstructionAttrs {
                    input_shapes: vec![sh_1m.clone()],
                    output_shape: Some(sh_4m),
                    ..InstructionAttrs::default()
                },
            )],
            vec![mk_bundle(
                TpuOpCode::CustomCall,
                vec![0],
                1,
                InstructionAttrs {
                    input_shapes: vec![sh_1m.clone()],
                    output_shape: Some(sh_2m),
                    custom_call_target: String::from("SPMDFullToShardShape"),
                    ..InstructionAttrs::default()
                },
            )],
            vec![mk_bundle(TpuOpCode::NegF32, vec![0], 1, same_attrs.clone())],
            vec![mk_bundle(
                TpuOpCode::NegF32,
                vec![0],
                1,
                InstructionAttrs {
                    custom_call_target: String::from("Sharding"),
                    ..same_attrs.clone()
                },
            )],
            vec![mk_bundle(
                TpuOpCode::CustomCall,
                vec![0],
                1,
                InstructionAttrs {
                    custom_call_target: String::from("OpaqueExternalCall"),
                    ..same_attrs.clone()
                },
            )],
            vec![ar_bundle.clone(), ar_bundle],
            vec![mk_bundle(
                TpuOpCode::Identity,
                vec![0],
                0,
                same_attrs.clone(),
            )],
            vec![mk_bundle(
                TpuOpCode::AllReduceSumF32,
                vec![5],
                1,
                same_attrs,
            )],
        ];
        for bundles in alias_rejects {
            let ex = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_1m.clone()],
                    output_shapes: vec![sh_1m.clone()],
                    output_slots: vec![1],
                    instruction_bundles: bundles,
                    ..tpl.clone()
                },
            );
            assert!(
                ex.try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &per_dev,
                    &no_don
                )?
                .is_none()
            );
        }
        for buf in [b0, b1, b2, b3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies live-out `output_slots` mismatch rejection and multi-hop DMA/shape-cast/alias slot resolution.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if template compilation or buffer creation fails.
    #[test]
    fn test_zero_copy_large_collective_chained_slot_aliases() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_1m = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_4m = Shape::new(ElementType::F32, vec![1_048_576], None, None)?;
        let raw_1m = vec![1.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_1m, &raw_1m)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let no_don = empty_4dev_donations();
        let same_attrs = InstructionAttrs {
            input_shapes: vec![sh_1m.clone()],
            output_shape: Some(sh_1m.clone()),
            ..InstructionAttrs::default()
        };

        let mismatch_out_ex = make_4dev_loaded(
            &client,
            CompiledProgram {
                parameter_shapes: vec![sh_1m.clone()],
                output_shapes: vec![sh_1m.clone()],
                output_slots: vec![0],
                instruction_bundles: vec![mk_bundle(
                    TpuOpCode::AllReduceSumF32,
                    vec![0],
                    2,
                    same_attrs.clone(),
                )],
                ..tpl.clone()
            },
        );
        assert!(
            mismatch_out_ex
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &per_dev, &no_don)?
                .is_none()
        );

        let chained_alias_ex = make_4dev_loaded(
            &client,
            CompiledProgram {
                parameter_shapes: vec![sh_1m.clone()],
                output_shapes: vec![sh_1m],
                output_slots: vec![4],
                instruction_bundles: vec![
                    mk_bundle(
                        TpuOpCode::OutboundDma,
                        vec![0],
                        0,
                        InstructionAttrs::default(),
                    ),
                    mk_bundle(TpuOpCode::WaitDma, vec![0], 0, InstructionAttrs::default()),
                    mk_bundle(TpuOpCode::Identity, vec![0], 0, same_attrs.clone()),
                    mk_bundle(
                        TpuOpCode::CustomCall,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![sh_4m],
                            output_shape: same_attrs.output_shape.clone(),
                            custom_call_target: String::from("SPMDFullToShardShape"),
                            ..InstructionAttrs::default()
                        },
                    ),
                    mk_bundle(TpuOpCode::Reshape, vec![1], 2, same_attrs.clone()),
                    mk_bundle(TpuOpCode::AllReduceSumF32, vec![1], 2, same_attrs.clone()),
                    mk_bundle(
                        TpuOpCode::CustomCall,
                        vec![2],
                        4,
                        InstructionAttrs {
                            custom_call_target: String::from("Sharding"),
                            ..same_attrs
                        },
                    ),
                ],
                ..tpl
            },
        );
        assert!(
            chained_alias_ex
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &per_dev, &no_don)?
                .is_some()
        );
        for buf in [b0, b1, b2, b3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies input slice presence, deleted-buffer error propagation, `< 1 MiB` thresholds, and replica-group checks.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compilation or buffer allocation fails.
    #[test]
    fn test_zero_copy_large_collective_input_and_group_guards() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_1m = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_2m = Shape::new(ElementType::F32, vec![524_288], None, None)?;
        let sh_small = Shape::new(ElementType::F32, vec![16], None, None)?;
        let sh_128k = Shape::new(ElementType::U8, vec![131_072], None, None)?;
        let no_don = empty_4dev_donations();

        let sh_4m = Shape::new(ElementType::F32, vec![1_048_576], None, None)?;
        let mk_ag_exec = |groups: Vec<Vec<usize>>| {
            make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_1m.clone()],
                    output_shapes: vec![sh_4m.clone()],
                    output_slots: vec![1],
                    instruction_bundles: vec![mk_bundle(
                        TpuOpCode::AllGather,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![sh_1m.clone()],
                            output_shape: Some(sh_4m.clone()),
                            replica_groups: groups,
                            ..InstructionAttrs::default()
                        },
                    )],
                    ..tpl.clone()
                },
            )
        };
        let exec_default = mk_ag_exec(Vec::new());

        // Missing device input slices (`&[]` and `&[&[]]`)
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &[], &no_don)?
                .is_none()
        );
        let empty_dev0: [&PjrtCoreBuffer; 0] = [];
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &[&empty_dev0],
                    &no_don
                )?
                .is_none()
        );

        // Deleted buffer -> `Err(BufferDeleted)`
        let zeros_1m = vec![0_u8; 1_048_576];
        let del_buf = client.buffer_from_host(DeviceId(0), sh_1m.clone(), &zeros_1m)?;
        del_buf.delete()?;
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &[&[&del_buf], &[&del_buf], &[&del_buf], &[&del_buf]],
                    &no_don,
                )
                .is_err()
        );

        // `< 64 KiB` inline buffer (`borrow_deferred_hbm_arc() == None`) and `128 KiB` (`< 1_048_576`)
        let small_b = client.buffer_from_host(DeviceId(0), sh_small, &[0_u8; 64])?;
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &[&[&small_b], &[&small_b], &[&small_b], &[&small_b]],
                    &no_don,
                )?
                .is_none()
        );
        small_b.delete()?;

        let addr_med = client.hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            sh_128k.on_device_byte_size(),
        )?;
        let med_b = PjrtCoreBuffer::new_deferred_hbm_arc(
            DeviceId(0),
            MemorySpaceId(0),
            sh_128k,
            addr_med,
            Arc::new(vec![1_u8; 131_072]),
            Arc::clone(&client.hal),
        );
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &[&[&med_b], &[&med_b], &[&med_b], &[&med_b]],
                    &no_don,
                )?
                .is_none()
        );
        med_b.delete()?;

        // Non-uniform lengths across shards (`1 MiB` on dev 0 vs `2 MiB` on dev 1)
        let ones_1m = vec![1_u8; 1_048_576];
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_1m, &ones_1m)?;
        let addr_big = client.hal.allocate_device_memory(
            DeviceId(1),
            MemoryKind::DeviceHbm,
            sh_2m.on_device_byte_size(),
        )?;
        let big_dev1 = PjrtCoreBuffer::new_deferred_hbm_arc(
            DeviceId(1),
            MemorySpaceId(0),
            sh_2m,
            addr_big,
            Arc::new(vec![1_u8; 2_097_152]),
            Arc::clone(&client.hal),
        );
        assert!(
            exec_default
                .try_execute_zero_copy_large_single_collective(
                    MemorySpaceId(0),
                    &[&[&b0], &[&big_dev1], &[&b2], &[&b3]],
                    &no_don,
                )?
                .is_none()
        );
        big_dev1.delete()?;

        // `ordered_n_group` variants: `[0, 1, 2, 3]` (ordered -> Some), `[0, 1]` (short -> None),
        // `[0, 2, 1, 3]` (permuted -> None), `[[0, 1], [2, 3]]` (multi-group -> None)
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        assert!(
            mk_ag_exec(vec![vec![0, 1, 2, 3]])
                .try_execute_zero_copy_large_single_collective(MemorySpaceId(0), &per_dev, &no_don)?
                .is_some()
        );
        for non_ordered in [
            vec![vec![0, 1]],
            vec![vec![0, 2, 1, 3]],
            vec![vec![0, 1], vec![2, 3]],
        ] {
            assert!(
                mk_ag_exec(non_ordered)
                    .try_execute_zero_copy_large_single_collective(
                        MemorySpaceId(0),
                        &per_dev,
                        &no_don
                    )?
                    .is_none()
            );
        }
        for buf in [b0, b1, b2, b3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies `AllToAll` and `AllGather` guard rejections and `>= 1 MiB` zero-copy execution outputs.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compilation, allocation, or host readback fails.
    #[test]
    fn test_zero_copy_large_all_to_all_and_all_gather() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_1m_u8 = Shape::new(ElementType::U8, vec![1_048_576], None, None)?;
        let sh_4m_u8 = Shape::new(ElementType::U8, vec![4_194_304], None, None)?;
        let sh_odd_u8 = Shape::new(ElementType::U8, vec![1_048_578], None, None)?;
        let sevens_1m = vec![7_u8; 1_048_576];
        let threes_odd = vec![3_u8; 1_048_578];
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_1m_u8, &sevens_1m)?;
        let [o0, o1, o2, o3] = alloc_4dev_buffers(&client, &sh_odd_u8, &threes_odd)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let odd_dev: [&[&PjrtCoreBuffer]; 4] = [&[&o0], &[&o1], &[&o2], &[&o3]];
        let no_don = empty_4dev_donations();

        // `AllToAll` guards: `!ordered_n_group`, `concat_dim != 0`, `(src_len % num_devs) != 0`, `out_unpadded != src_len`, plus happy path with empty `output_slots`
        for (groups, concat_dim, out_sh, use_odd, expect_some) in [
            (
                vec![vec![0, 2, 1, 3]],
                0_usize,
                sh_1m_u8.clone(),
                false,
                false,
            ),
            (Vec::new(), 1, sh_1m_u8.clone(), false, false),
            (Vec::new(), 0, sh_odd_u8.clone(), true, false),
            (Vec::new(), 0, sh_4m_u8.clone(), false, false),
            (Vec::new(), 0, sh_1m_u8.clone(), false, true),
        ] {
            let in_sh = if use_odd {
                sh_odd_u8.clone()
            } else {
                sh_1m_u8.clone()
            };
            let exec = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![in_sh.clone()],
                    output_shapes: vec![out_sh.clone()],
                    output_slots: Vec::new(),
                    instruction_bundles: vec![mk_bundle(
                        TpuOpCode::AllToAll,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![in_sh],
                            output_shape: Some(out_sh),
                            replica_groups: groups,
                            concat_dim,
                            ..InstructionAttrs::default()
                        },
                    )],
                    ..tpl.clone()
                },
            );
            let inputs = if use_odd { &odd_dev } else { &per_dev };
            let res = exec.try_execute_zero_copy_large_single_collective(
                MemorySpaceId(0),
                inputs,
                &no_don,
            )?;
            assert_eq!(res.is_some(), expect_some);
            if let Some(outs) = res {
                let first_bytes = outs
                    .first()
                    .and_then(|v| v.first())
                    .ok_or(LibTpuError::NullPointer { parameter: "a2a" })?
                    .to_host_bytes()?;
                assert_eq!(first_bytes.len(), 1_048_576);
                assert_eq!(first_bytes.first().copied(), Some(7_u8));
            }
        }

        // `AllGather` guards: `concat_dim != 0`, `out_unpadded != out_total`, and happy path
        for (concat_dim, out_sh, expect_some) in [
            (1_usize, sh_4m_u8.clone(), false),
            (0, sh_1m_u8.clone(), false),
            (0, sh_4m_u8, true),
        ] {
            let exec = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_1m_u8.clone()],
                    output_shapes: vec![out_sh.clone()],
                    output_slots: vec![1],
                    instruction_bundles: vec![mk_bundle(
                        TpuOpCode::AllGather,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![sh_1m_u8.clone()],
                            output_shape: Some(out_sh),
                            concat_dim,
                            ..InstructionAttrs::default()
                        },
                    )],
                    ..tpl.clone()
                },
            );
            let res = exec.try_execute_zero_copy_large_single_collective(
                MemorySpaceId(0),
                &per_dev,
                &no_don,
            )?;
            assert_eq!(res.is_some(), expect_some);
            if let Some(outs) = res {
                let first_bytes = outs
                    .first()
                    .and_then(|v| v.first())
                    .ok_or(LibTpuError::NullPointer { parameter: "ag" })?
                    .to_host_bytes()?;
                assert_eq!(first_bytes.len(), 4_194_304);
            }
        }
        for buf in [b0, b1, b2, b3, o0, o1, o2, o3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies `AllReduceSumF32` guard rejections plus IEEE and FTZ subnormal execution.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compilation, allocation, or host readback fails.
    #[test]
    fn test_zero_copy_large_all_reduce_sum_f32() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_256k_f32 = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_64k_f32 = Shape::new(ElementType::F32, vec![65_536], None, None)?;
        let int32_256k_shape = Shape::new(ElementType::S32, vec![262_144], None, None)?;
        let sh_odd_u8 = Shape::new(ElementType::U8, vec![1_048_578], None, None)?;

        let raw_f32 = vec![2.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let raw_odd = vec![1_u8; 1_048_578];
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_256k_f32, &raw_f32)?;
        let [u0, u1, u2, u3] = alloc_4dev_buffers(&client, &sh_odd_u8, &raw_odd)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let odd_u8_dev: [&[&PjrtCoreBuffer]; 4] = [&[&u0], &[&u1], &[&u2], &[&u3]];
        let no_don = empty_4dev_donations();
        let expected_eight = 8.0_f32.to_le_bytes();

        for (out_sh, red_op, groups, use_odd_u8, expect_some) in [
            (
                int32_256k_shape,
                CollectiveReductionOp::Sum,
                Vec::new(),
                false,
                false,
            ),
            (
                sh_256k_f32.clone(),
                CollectiveReductionOp::Max,
                Vec::new(),
                false,
                false,
            ),
            (
                sh_256k_f32.clone(),
                CollectiveReductionOp::Sum,
                vec![vec![0, 1], vec![2, 3]],
                false,
                false,
            ),
            (
                sh_256k_f32.clone(),
                CollectiveReductionOp::Sum,
                Vec::new(),
                true,
                false,
            ),
            (
                sh_64k_f32,
                CollectiveReductionOp::Sum,
                Vec::new(),
                false,
                false,
            ),
            (
                sh_256k_f32.clone(),
                CollectiveReductionOp::Sum,
                Vec::new(),
                false,
                true,
            ),
        ] {
            let exec = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_256k_f32.clone()],
                    output_shapes: vec![out_sh.clone()],
                    output_slots: vec![1],
                    instruction_bundles: vec![mk_bundle(
                        TpuOpCode::AllReduceSumF32,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![sh_256k_f32.clone()],
                            output_shape: Some(out_sh),
                            reduce_op_kind: red_op,
                            replica_groups: groups,
                            ..InstructionAttrs::default()
                        },
                    )],
                    ..tpl.clone()
                },
            );
            let inputs = if use_odd_u8 { &odd_u8_dev } else { &per_dev };
            let res = exec.try_execute_zero_copy_large_single_collective(
                MemorySpaceId(0),
                inputs,
                &no_don,
            )?;
            assert_eq!(res.is_some(), expect_some);
            if expect_some {
                let _ftz = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(
                    VpuDenormalFlushMode::FlushSignPreservingZero,
                );
                let ftz_outs = exec
                    .try_execute_zero_copy_large_single_collective(
                        MemorySpaceId(0),
                        inputs,
                        &no_don,
                    )?
                    .ok_or(LibTpuError::NullPointer {
                        parameter: "ar_ftz",
                    })?;
                let bytes = ftz_outs
                    .first()
                    .and_then(|v| v.first())
                    .ok_or(LibTpuError::NullPointer {
                        parameter: "ar_buf",
                    })?
                    .to_host_bytes()?;
                assert_eq!(bytes.get(..4), Some(expected_eight.as_slice()));
            }
        }
        for buf in [b0, b1, b2, b3, u0, u1, u2, u3] {
            buf.delete()?;
        }
        Ok(())
    }

    /// Verifies `ReduceScatter` guard rejections plus IEEE and FTZ subnormal execution.
    ///
    /// # Errors
    ///
    /// Returns `LibTpuError` if compilation, allocation, or host readback fails.
    #[test]
    fn test_zero_copy_large_reduce_scatter() -> LibTpuResult<()> {
        let client = PjrtCoreClient::from_simulated(&TpuInitConfig::default());
        let tpl = CompiledProgram::compile(
            "mlir",
            br"module @m { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            b"",
        )?;
        let sh_256k_f32 = Shape::new(ElementType::F32, vec![262_144], None, None)?;
        let sh_64k_f32 = Shape::new(ElementType::F32, vec![65_536], None, None)?;
        let int32_64k_shape = Shape::new(ElementType::S32, vec![65_536], None, None)?;
        let sh_unaligned_rs = Shape::new(ElementType::F32, vec![262_145], None, None)?;

        let raw_f32 = vec![2.0_f32; 262_144]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<u8>>();
        let raw_unaligned = vec![0_u8; 1_048_580];
        let [b0, b1, b2, b3] = alloc_4dev_buffers(&client, &sh_256k_f32, &raw_f32)?;
        let [r0, r1, r2, r3] = alloc_4dev_buffers(&client, &sh_unaligned_rs, &raw_unaligned)?;
        let per_dev: [&[&PjrtCoreBuffer]; 4] = [&[&b0], &[&b1], &[&b2], &[&b3]];
        let odd_rs_dev: [&[&PjrtCoreBuffer]; 4] = [&[&r0], &[&r1], &[&r2], &[&r3]];
        let no_don = empty_4dev_donations();
        let expected_eight = 8.0_f32.to_le_bytes();

        for (groups, concat_dim, out_sh, red_op, use_odd_rs, expect_some) in [
            (
                vec![vec![0, 2, 1, 3]],
                0_usize,
                sh_64k_f32.clone(),
                CollectiveReductionOp::Sum,
                false,
                false,
            ),
            (
                Vec::new(),
                1,
                sh_64k_f32.clone(),
                CollectiveReductionOp::Sum,
                false,
                false,
            ),
            (
                Vec::new(),
                0,
                int32_64k_shape,
                CollectiveReductionOp::Sum,
                false,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_64k_f32.clone(),
                CollectiveReductionOp::Max,
                false,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_64k_f32.clone(),
                CollectiveReductionOp::Sum,
                true,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_256k_f32.clone(),
                CollectiveReductionOp::Sum,
                false,
                false,
            ),
            (
                Vec::new(),
                0,
                sh_64k_f32,
                CollectiveReductionOp::Sum,
                false,
                true,
            ),
        ] {
            let exec = make_4dev_loaded(
                &client,
                CompiledProgram {
                    parameter_shapes: vec![sh_256k_f32.clone()],
                    output_shapes: vec![out_sh.clone()],
                    output_slots: vec![1],
                    instruction_bundles: vec![mk_bundle(
                        TpuOpCode::ReduceScatter,
                        vec![0],
                        1,
                        InstructionAttrs {
                            input_shapes: vec![sh_256k_f32.clone()],
                            output_shape: Some(out_sh),
                            replica_groups: groups,
                            concat_dim,
                            reduce_op_kind: red_op,
                            ..InstructionAttrs::default()
                        },
                    )],
                    ..tpl.clone()
                },
            );
            let inputs = if use_odd_rs { &odd_rs_dev } else { &per_dev };
            let res = exec.try_execute_zero_copy_large_single_collective(
                MemorySpaceId(0),
                inputs,
                &no_don,
            )?;
            assert_eq!(res.is_some(), expect_some);
            if expect_some {
                let _ftz = crate::hal::vpu_eup_rom::ScopedVpuDenormalFlushMode::enter(
                    VpuDenormalFlushMode::FlushSignPreservingZero,
                );
                let ftz_outs = exec
                    .try_execute_zero_copy_large_single_collective(
                        MemorySpaceId(0),
                        inputs,
                        &no_don,
                    )?
                    .ok_or(LibTpuError::NullPointer {
                        parameter: "rs_ftz",
                    })?;
                let bytes = ftz_outs
                    .first()
                    .and_then(|v| v.first())
                    .ok_or(LibTpuError::NullPointer {
                        parameter: "rs_buf",
                    })?
                    .to_host_bytes()?;
                assert_eq!(bytes.len(), 262_144);
                assert_eq!(bytes.get(..4), Some(expected_eight.as_slice()));
            }
        }
        for buf in [b0, b1, b2, b3, r0, r1, r2, r3] {
            buf.delete()?;
        }
        Ok(())
    }
}
