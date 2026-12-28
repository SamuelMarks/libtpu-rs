//! [`TpuHal`] trait implementation and multi-chip BAR0 readiness inspection for [`LinuxDeviceHal`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl TpuHal for LinuxDeviceHal {
    fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
        Ok(self.topology.clone())
    }

    fn allocate_device_memory(
        &self,
        device_id: DeviceId,
        memory_kind: MemoryKind,
        size: ByteSize,
    ) -> LibTpuResult<DeviceAddress> {
        let _ = memory_kind;
        let _dispatch_guard = self.dispatch_lock.lock();
        let min_granule = if !self.syscalls.is_hardware_emulated_device()
            && self.syscalls.is_real_posix_kernel_driver()
        {
            4096
        } else {
            256
        };
        let req_bytes = size.0.max(min_granule);
        let is_emulated_dev = self.syscalls.is_hardware_emulated_device();
        let (addr, aligned_bytes) = {
            let mut guard = self.buddy_allocators.lock();
            let alloc = guard
                .get_mut(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            let in_use_u64 = u64::try_from(alloc.stats().bytes_in_use.max(0)).unwrap_or(0);
            if is_emulated_dev
                && let Some(quota) = self
                    .emulated_hbm_quota_override
                    .or_else(crate::config::resolved_emulated_hbm_quota_override_fast)
            {
                let _ = quota.checked_reserve(
                    device_id.0,
                    self.topology.generation.short_name(),
                    in_use_u64,
                    u64::try_from(req_bytes).unwrap_or(u64::MAX),
                )?;
            }
            let gen_quota =
                crate::types::EmulatedHbmQuotaBytes::for_generation(self.topology.generation);
            let a = match alloc.allocate(req_bytes) {
                Ok(addr_ok) => addr_ok,
                Err(LibTpuError::OutOfMemory { .. }) if is_emulated_dev => {
                    return Err(LibTpuError::emulated_hbm_quota_exceeded_error(
                        device_id.0,
                        self.topology.generation.short_name(),
                        u64::try_from(req_bytes).unwrap_or(u64::MAX),
                        in_use_u64,
                        gen_quota.0,
                        format!(
                            "Emulated TPU HBM allocation ({req_bytes} B) exceeds {} device capacity ({} B)",
                            self.topology.generation.short_name(),
                            gen_quota.0
                        ),
                    ));
                }
                Err(e) => return Err(e),
            };
            let aligned = alloc
                .allocated_block_bytes(a)
                .and_then(|b| usize::try_from(b).ok())
                .unwrap_or(req_bytes);
            drop(guard);
            (a, aligned)
        };
        let _ = self
            .iommu_allocators
            .lock()
            .get_mut(&device_id)
            .map(|alloc| alloc.allocate(req_bytes));

        let init_mirror = if self.syscalls.is_hardware_emulated_device()
            || req_bytes >= LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES
        {
            Vec::new()
        } else {
            vec![0_u8; req_bytes]
        };
        self.pinned_dma_buffers
            .lock()
            .insert((device_id, addr), init_mirror);
        let pt_mode = if aligned_bytes >= 268_435_456 {
            GasketPageTableMode::ExtendedTwoLevel
        } else {
            GasketPageTableMode::SimpleLinear
        };
        let _ = self
            .page_tables
            .lock()
            .get_mut(&device_id)
            .map(|pt| pt.map_pages(addr.0, addr.0, aligned_bytes as u64, pt_mode));
        if aligned_bytes < LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES
            && !self.skip_eager_posix_iommu(device_id)
        {
            self.ensure_host_dma_staging_mapped(device_id, addr, aligned_bytes)?;
        }
        let cap_u64 = u64::try_from(self.topology.generation.hbm_capacity_bytes().0).unwrap_or(0);
        self.runtime_state.record_hbm_alloc(
            device_id,
            self.telemetry_address(addr),
            u64::try_from(aligned_bytes).unwrap_or(0),
            cap_u64,
        );
        Ok(addr)
    }

    #[allow(clippy::too_many_lines)]
    fn deallocate_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> LibTpuResult<()> {
        let _dispatch_guard = self.dispatch_lock.lock();
        let unmap_size = {
            let mut guard = self.buddy_allocators.lock();
            let alloc = guard
                .get_mut(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            let sz = alloc.deallocate(address)?;
            drop(guard);
            sz
        };
        let _ = self.dealloc_epoch.fetch_add(1, Ordering::AcqRel);
        let _ = self
            .iommu_allocators
            .lock()
            .get_mut(&device_id)
            .map(|alloc| alloc.deallocate(address));
        let _ = self
            .page_tables
            .lock()
            .get_mut(&device_id)
            .map(|pt| pt.unmap_pages(address.0));
        let staged = if self.active_hugepage_stagings.load(Ordering::Acquire) > 0 {
            let taken = self.hugepage_pool.lock().take_buffer(device_id, address);
            if taken.is_some() {
                self.active_hugepage_stagings.fetch_sub(1, Ordering::AcqRel);
            }
            taken
        } else {
            None
        };
        let staged_was_mapped = staged.is_some();
        let should_unmap_iommu = !self.device_closed.load(Ordering::Acquire)
            && (staged_was_mapped
                || (unmap_size < (LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES as u64)
                    && !self.skip_eager_posix_iommu(device_id)));
        let (host_vaddr, mapped_size) = staged.as_ref().map_or((address.0, unmap_size), |buf| {
            (buf.host_vaddr(), buf.capacity() as u64)
        });
        let _ = self.pinned_dma_buffers.lock().remove(&(device_id, address));
        self.sriov_host_staged_dirty
            .lock()
            .remove(&(device_id, address.0));
        self.sriov_device_resident_dirty
            .lock()
            .remove(&(device_id, address.0));
        let vf_hbm_opt = self.sriov_vf_hbms.lock().get(&device_id).cloned();
        if let Some(dev_hbm) = vf_hbm_opt {
            let free_len = usize::try_from(unmap_size).unwrap_or(usize::MAX);
            dev_hbm.lock().deallocate_range(address.0, free_len);
        }

        if should_unmap_iommu {
            let dev_iova = self.kernel_iommu_device_iova(device_id, address.0);
            let target_fd = self.chip_fd_for_device(device_id);
            let target_mode = self.chip_mode_for_device(device_id);
            let unmap_res = match target_mode {
                KernelDriverMode::Gasket => {
                    let mut payload = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: mapped_size,
                        host_address: host_vaddr,
                        device_address: dev_iova,
                    };
                    let cmd = GASKET_IOCTL_UNMAP_BUFFER;
                    let r = self.syscalls.ioctl_pod(target_fd, cmd, &mut payload);
                    if r.is_ok() {
                        self.mmio
                            .apply_typed_ioctl(cmd, IoctlPayload::GasketPageTable(&payload));
                    }
                    r
                }
                KernelDriverMode::Vfio => {
                    let mut payload = VfioDmaUnmapIoctl {
                        argsz: 24,
                        flags: 0,
                        iova: dev_iova,
                        size: mapped_size,
                    };
                    let cmd = VFIO_IOMMU_UNMAP_DMA_IOCTL;
                    let r = self.syscalls.ioctl_pod(target_fd, cmd, &mut payload);
                    if r.is_ok() {
                        self.mmio
                            .apply_typed_ioctl(cmd, IoctlPayload::VfioDmaUnmap(&payload));
                    }
                    r
                }
            };
            if let Some(buf) = staged {
                if unmap_res.is_ok() {
                    self.hugepage_pool.lock().recycle_buffer(buf);
                } else {
                    drop(buf);
                }
            }
            unmap_res?;
        }
        if unmap_size >= (LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES as u64)
            && self.syscalls.is_hardware_emulated_device()
            && staged_was_mapped
        {
            let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
            let free_desc = HardwareDmaCommandDescriptor::new_with_flags(
                5,
                0,
                0,
                seq,
                0,
                encode_device_hbm_iova(device_id, address.0),
                unmap_size,
                0,
                0,
                seq,
            );
            let _ = self.dispatch_hardware_ring_packet(&free_desc);
        }
        self.runtime_state.record_hbm_dealloc(
            device_id,
            self.telemetry_address(address),
            unmap_size,
        );
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn write_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        data: &[u8],
    ) -> LibTpuResult<()> {
        let (alloc_base, intra_off, block_bytes) = {
            let guard = self.buddy_allocators.lock();
            let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let resolved = alloc.resolve_range(address, data.len()).ok_or_else(|| {
                LibTpuError::TransferFailed {
                    direction: "H2D",
                    reason: format!(
                        "Address {address} + {} bytes not allocated on device {}",
                        data.len(),
                        device_id.0
                    ),
                }
            })?;
            drop(guard);
            resolved
        };
        let base_addr = DeviceAddress(alloc_base);
        let can_direct_stream = (data.len() >= LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES
            || self.syscalls.is_real_posix_kernel_driver())
            && self.syscalls.is_hardware_emulated_device()
            && !self.should_use_physical_hw_dispatch(device_id)
            && (self.active_hugepage_stagings.load(Ordering::Acquire) == 0
                || self
                    .hugepage_pool
                    .lock()
                    .lookup_buffer_info(device_id, base_addr)
                    .is_none());
        let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        if can_direct_stream
            && let Some(observed_sync) = self
                .syscalls
                .try_fast_dma_h2d(device_id, address.0, data, seq)
        {
            self.submit_dma_descriptor(data.as_ptr() as u64, address.0, data.len(), 0);
            let _ = self
                .completion_reactor
                .pump_completions(0, observed_sync, 1);
            self.runtime_state
                .record_dma_h2d(u64::try_from(data.len()).unwrap_or(0));
            return Ok(());
        }
        let _dispatch_guard = self.dispatch_lock.lock();
        if !can_direct_stream
            && self.try_write_striped_bar2_p2p(device_id, address, base_addr, intra_off, data)?
        {
            return Ok(());
        }
        let (src_host_vaddr, desc_flags) = if can_direct_stream {
            (data.as_ptr() as u64, 0x02_u8)
        } else {
            let min_stage = intra_off.saturating_add(data.len());
            let stage_len = usize::try_from(block_bytes).unwrap_or(min_stage);
            self.ensure_host_dma_staging_mapped(device_id, base_addr, stage_len)?;
            let vaddr = self
                .hugepage_pool
                .lock()
                .write_staging(device_id, base_addr, intra_off, data)?;
            (vaddr, 0x00_u8)
        };
        self.submit_dma_descriptor(src_host_vaddr, address.0, data.len(), 0);
        let desc = HardwareDmaCommandDescriptor::new_with_flags(
            1,
            desc_flags,
            0,
            seq,
            src_host_vaddr,
            encode_device_hbm_iova(device_id, address.0),
            data.len() as u64,
            0,
            0,
            seq,
        );
        let _ = self.dispatch_hardware_ring_packet(&desc)?;
        let mut guard = self.pinned_dma_buffers.lock();
        if let Some(buf) = guard.get_mut(&(device_id, base_addr)) {
            let end_off = intra_off.saturating_add(data.len());
            for dst in buf.chunks_mut(end_off.max(1)).take(1) {
                let (_, sub) = dst.split_at_mut(intra_off.min(dst.len()));
                let copy_n = sub.len().min(data.len());
                sub.split_at_mut(copy_n)
                    .0
                    .copy_from_slice(data.split_at(copy_n).0);
            }
        }
        drop(guard);
        if !self.syscalls.is_hardware_emulated_device() {
            if let Some(dev_hbm) = self.sriov_vf_hbms.lock().get(&device_id).cloned()
                && self
                    .sriov_device_resident_dirty
                    .lock()
                    .contains(&(device_id, base_addr.0))
            {
                dev_hbm.lock().write_bytes(address.0, data);
            } else {
                self.sriov_host_staged_dirty
                    .lock()
                    .insert((device_id, base_addr.0));
            }
        }
        self.runtime_state
            .record_dma_h2d(u64::try_from(data.len()).unwrap_or(0));
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn read_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        out: &mut [u8],
    ) -> LibTpuResult<()> {
        let (alloc_base, intra_off, block_bytes) = {
            let guard = self.buddy_allocators.lock();
            let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let resolved = alloc.resolve_range(address, out.len()).ok_or_else(|| {
                LibTpuError::TransferFailed {
                    direction: "D2H",
                    reason: format!(
                        "Address {address} + {} bytes not allocated on device {}",
                        out.len(),
                        device_id.0
                    ),
                }
            })?;
            drop(guard);
            resolved
        };
        let base_addr = DeviceAddress(alloc_base);
        let can_direct_stream = (out.len() >= LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES
            || self.syscalls.is_real_posix_kernel_driver())
            && self.syscalls.is_hardware_emulated_device()
            && !self.should_use_physical_hw_dispatch(device_id)
            && (self.active_hugepage_stagings.load(Ordering::Acquire) == 0
                || self
                    .hugepage_pool
                    .lock()
                    .lookup_buffer_info(device_id, base_addr)
                    .is_none());
        let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        if !self.syscalls.is_hardware_emulated_device()
            && self
                .sriov_device_resident_dirty
                .lock()
                .contains(&(device_id, base_addr.0))
            && let Some(dev_hbm) = self.sriov_vf_hbms.lock().get(&device_id).cloned()
        {
            dev_hbm.lock().read_into(address.0, out);
            self.submit_dma_descriptor(address.0, out.as_mut_ptr() as u64, out.len(), 1);
            self.runtime_state
                .record_dma_d2h(u64::try_from(out.len()).unwrap_or(0));
            return Ok(());
        }
        if can_direct_stream
            && let Some(observed_sync) = self
                .syscalls
                .try_fast_dma_d2h(device_id, address.0, out, seq)
        {
            self.submit_dma_descriptor(address.0, out.as_mut_ptr() as u64, out.len(), 1);
            let _ = self
                .completion_reactor
                .pump_completions(0, observed_sync, 1);
            self.runtime_state
                .record_dma_d2h(u64::try_from(out.len()).unwrap_or(0));
            return Ok(());
        }
        let _dispatch_guard = self.dispatch_lock.lock();
        let (dst_host_vaddr, desc_flags) = if can_direct_stream {
            (out.as_mut_ptr() as u64, 0x02_u8)
        } else {
            let min_stage = intra_off.saturating_add(out.len());
            let stage_len = usize::try_from(block_bytes).unwrap_or(min_stage);
            self.ensure_host_dma_staging_mapped(device_id, base_addr, stage_len)?;
            let vaddr_res = self.hugepage_pool.lock().d2h_target_vaddr(
                device_id,
                base_addr,
                intra_off,
                out.len(),
            );
            let vaddr = vaddr_res?;
            (vaddr, 0x00_u8)
        };
        self.submit_dma_descriptor(address.0, dst_host_vaddr, out.len(), 1);
        let desc = HardwareDmaCommandDescriptor::new_with_flags(
            2,
            desc_flags,
            0,
            seq,
            encode_device_hbm_iova(device_id, address.0),
            dst_host_vaddr,
            out.len() as u64,
            0,
            0,
            seq,
        );
        let _ = self.dispatch_hardware_ring_packet(&desc)?;
        if !can_direct_stream {
            self.hugepage_pool
                .lock()
                .read_staging(device_id, base_addr, intra_off, out)?;
        }
        self.runtime_state
            .record_dma_d2h(u64::try_from(out.len()).unwrap_or(0));
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn copy_device_to_device(
        &self,
        src_device: DeviceId,
        src_addr: DeviceAddress,
        dst_device: DeviceId,
        dst_addr: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        let ((src_base, src_off, src_blk), (dst_base, dst_off, dst_blk)) = {
            let guard = self.buddy_allocators.lock();
            let src_alloc = guard.get(&src_device).ok_or(LibTpuError::DeviceNotFound {
                device_id: src_device.0,
            })?;
            let (sb, so, s_bytes) = src_alloc.resolve_range(src_addr, size.0).ok_or_else(|| {
                LibTpuError::TransferFailed {
                    direction: "D2D",
                    reason: format!("Source address {src_addr} out of bounds"),
                }
            })?;
            let dst_alloc = guard.get(&dst_device).ok_or(LibTpuError::DeviceNotFound {
                device_id: dst_device.0,
            })?;
            let (db, d_off, d_bytes) =
                dst_alloc.resolve_range(dst_addr, size.0).ok_or_else(|| {
                    LibTpuError::TransferFailed {
                        direction: "D2D",
                        reason: format!("Destination address {dst_addr} out of bounds"),
                    }
                })?;
            drop(guard);
            (
                (DeviceAddress(sb), so, s_bytes),
                (DeviceAddress(db), d_off, d_bytes),
            )
        };

        self.submit_dma_descriptor(src_addr.0, dst_addr.0, size.0, 2);
        let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        if self.syscalls.is_real_posix_kernel_driver()
            && let Some(observed_sync) = self
                .syscalls
                .try_fast_dma_d2d(src_device, src_addr.0, dst_device, dst_addr.0, size.0, seq)
        {
            let _ = self
                .completion_reactor
                .pump_completions(0, observed_sync, 1);
            self.runtime_state
                .record_dma_d2d(u64::try_from(size.0).unwrap_or(0));
            return Ok(());
        }
        let _dispatch_guard = self.dispatch_lock.lock();
        let desc = HardwareDmaCommandDescriptor::new_with_flags(
            4,
            0,
            0,
            seq,
            encode_device_hbm_iova(src_device, src_addr.0),
            encode_device_hbm_iova(dst_device, dst_addr.0),
            size.0 as u64,
            0,
            0,
            seq,
        );
        let _ = self.dispatch_hardware_ring_packet(&desc)?;

        if !self.syscalls.is_hardware_emulated_device() {
            let mut tmp = vec![0_u8; size.0];
            if self
                .sriov_device_resident_dirty
                .lock()
                .contains(&(src_device, src_base.0))
                && let Some(src_hbm) = self.sriov_vf_hbms.lock().get(&src_device).cloned()
            {
                src_hbm.lock().read_into(src_addr.0, &mut tmp);
            } else {
                let min_src = src_off.saturating_add(size.0);
                let src_len = usize::try_from(src_blk).unwrap_or(min_src);
                self.ensure_host_dma_staging_mapped(src_device, src_base, src_len)?;
                self.hugepage_pool
                    .lock()
                    .read_staging(src_device, src_base, src_off, &mut tmp)?;
            }
            let min_dst = dst_off.saturating_add(size.0);
            let dst_len = usize::try_from(dst_blk).unwrap_or(min_dst);
            self.ensure_host_dma_staging_mapped(dst_device, dst_base, dst_len)?;
            let _ = self
                .hugepage_pool
                .lock()
                .write_staging(dst_device, dst_base, dst_off, &tmp)?;
            self.sriov_device_resident_dirty
                .lock()
                .remove(&(dst_device, dst_base.0));
            self.sriov_host_staged_dirty
                .lock()
                .insert((dst_device, dst_base.0));
        }
        let copied_slice = self
            .pinned_dma_buffers
            .lock()
            .get(&(src_device, src_base))
            .map(|src| {
                src.iter()
                    .skip(src_off)
                    .take(size.0)
                    .copied()
                    .collect::<Vec<u8>>()
            })
            .unwrap_or_default();
        self.pinned_dma_buffers
            .lock()
            .get_mut(&(dst_device, dst_base))
            .into_iter()
            .for_each(|dst| {
                for (d, &s) in dst.iter_mut().skip(dst_off).zip(&copied_slice) {
                    *d = s;
                }
            });
        self.runtime_state
            .record_dma_d2d(u64::try_from(size.0).unwrap_or(0));
        Ok(())
    }

    fn execute_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        let _ = self.execute_program_with_cached_outputs(device_id, program, inputs, outputs, 0)?;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn execute_program_with_cached_outputs(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<CachedProgramOutputs>> {
        let _vpu_profile_guard =
            ScopedVpuTranscendentalProfile::enter(self.hardware_vpu_transcendental_profile());
        if outputs.is_empty() {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: String::from("execute_program requires at least one output buffer"),
            });
        }
        if inputs.len() < program.parameter_shapes.len() {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!(
                    "Expected {} inputs, got {}",
                    program.parameter_shapes.len(),
                    inputs.len()
                ),
            });
        }
        if self.should_use_physical_hw_dispatch(device_id) {
            let _dispatch_guard = self.dispatch_lock.lock();
            self.submit_physical_asic_program(
                device_id,
                program,
                inputs,
                outputs,
                self.hw_dispatch_timeout_ms,
            )?;
            return Ok(None);
        }
        if self.execution_target_mode
            == crate::config::TpuExecutionTargetMode::PhysicalSiliconStrict
        {
            return Err(self.real_hardware_compute_unavailable_error(
                device_id,
                "PhysicalSiliconStrict forbids host-CPU bitstream fallback (`execute_sriov_vf_iommu_staged_bitstream` / `VirtualVfioGasketDevice`); physical TensorCore/MXU sequencer is not ungated and active",
            ));
        }
        let poison_entry = self.device_poisons.lock().get(&device_id).cloned();
        if let Some(Some(poison_msg)) = poison_entry {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!("Device {} is poisoned: {poison_msg}", device_id.0),
            });
        }

        let generation = self.topology.generation;
        let prog_hash64 = compute_program_resident_hash64(program);
        let cur_dealloc_epoch = self.dealloc_epoch.load(Ordering::Acquire);
        let cached_resident = {
            let res_guard = self.resident_programs.lock();
            res_guard.get(&device_id).map(|r| {
                let prog_eq = r.program_hash64 == prog_hash64;
                let scalars = (r.imem_iova, r.imem_len, r.cmem_len, r.sc_len);
                if prog_eq
                    && r.verified_dealloc_epoch == cur_dealloc_epoch
                    && r.inputs.as_slice() == inputs
                    && r.outputs.as_slice() == outputs
                {
                    (
                        true,
                        true,
                        scalars,
                        Some((r.in_lengths.clone(), r.out_lengths.clone())),
                    )
                } else {
                    (prog_eq, false, scalars, None)
                }
            })
        };

        let (same_program, same_bindings, resident_scalars, in_lengths, out_lengths) =
            if let Some((p_eq, true, scalars, Some((in_l, out_l)))) = cached_resident {
                (p_eq, true, Some(scalars), in_l, out_l)
            } else {
                let (in_lens, out_lens) = {
                    let guard = self.buddy_allocators.lock();
                    let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                        device_id: device_id.0,
                    })?;
                    let mut il: smallvec::SmallVec<[usize; 4]> =
                        smallvec::SmallVec::with_capacity(inputs.len());
                    for (idx, &in_addr) in inputs.iter().enumerate() {
                        let alloc_sz = alloc
                            .allocated_block_bytes(in_addr)
                            .and_then(|b| usize::try_from(b).ok())
                            .ok_or_else(|| LibTpuError::ExecutionFailed {
                                device_id: device_id.0,
                                reason: format!("Input buffer {in_addr} not allocated on device"),
                            })?;
                        let shape_sz = program
                            .parameter_shapes
                            .get(idx)
                            .map_or(alloc_sz, |s| s.unpadded_byte_size().0.max(1).min(alloc_sz));
                        il.push(shape_sz);
                    }
                    let mut ol: smallvec::SmallVec<[usize; 4]> =
                        smallvec::SmallVec::with_capacity(outputs.len());
                    for (idx, &out_addr) in outputs.iter().enumerate() {
                        let alloc_sz = alloc
                            .allocated_block_bytes(out_addr)
                            .and_then(|b| usize::try_from(b).ok())
                            .ok_or_else(|| LibTpuError::ExecutionFailed {
                                device_id: device_id.0,
                                reason: format!("Output buffer {out_addr} not allocated on device"),
                            })?;
                        let shape_sz = program
                            .output_shapes
                            .get(idx)
                            .map_or(alloc_sz, |s| s.unpadded_byte_size().0.max(1).min(alloc_sz));
                        ol.push(shape_sz);
                    }
                    drop(guard);
                    (il, ol)
                };
                let (p_eq, scalars_opt) =
                    cached_resident.map_or((false, None), |(pe, _, sc, _)| (pe, Some(sc)));
                (p_eq, false, scalars_opt, in_lens, out_lens)
            };

        let (active_imem_iova, imem_len_usize, cmem_len_usize, sc_len_usize, imem_len) =
            if let (true, Some((imem_iova, imem_l, cmem_l, sc_l))) =
                (same_bindings, resident_scalars)
            {
                (imem_iova, imem_l, cmem_l, sc_l, imem_l as u64)
            } else {
                let (slot_iova, imem_l, cmem_l, sc_l) = if let (true, Some(scalars)) =
                    (same_program, resident_scalars)
                {
                    scalars
                } else {
                    let enc_key = (generation as u8, prog_hash64);
                    let cached_enc = self.encoded_program_cache.lock().get(&enc_key).cloned();
                    let encoded = cached_enc.unwrap_or_else(|| {
                        let slot_seq = NEXT_RESIDENT_IMEM_SLOT.fetch_add(1, Ordering::Relaxed);
                        let slot_off = (u64::from(slot_seq % 508) + 1) * 0x1000;
                        let imem_slot_iova = HBM_IMEM_TENSORCORE_BASE + slot_off;
                        let _imem_64b =
                            self.upload_and_relocate_executable(program, inputs, outputs);
                        let gen_bitstream =
                            program.relocate_generation_bitstream(generation, inputs, outputs);
                        let sc_bitstream = self.encode_sparse_core_bitstream_for_program(program);
                        let cmem_rodata = program.serialize();
                        emulator::core_engine::register_precompiled_cmem_rodata(
                            &cmem_rodata,
                            program,
                        );
                        emulator::core_engine::register_resident_imem_slot_entry(
                            imem_slot_iova,
                            generation,
                            &gen_bitstream,
                            program,
                        );
                        let entry = Arc::new(CachedEncodedDeviceProgram {
                            imem_slot_iova,
                            gen_bitstream,
                            cmem_rodata,
                            sc_bitstream,
                        });
                        self.encoded_program_cache
                            .lock()
                            .insert(enc_key, Arc::clone(&entry));
                        entry
                    });

                    let use_slot = encoded.imem_slot_iova;
                    let already_resident = {
                        let mut slots = self.uploaded_imem_slots.lock();
                        let tc_match =
                            slots.get(&(device_id, use_slot)).copied() == Some(prog_hash64);
                        let sc_match = encoded.sc_bitstream.is_empty()
                            || slots.get(&(device_id, HBM_IMEM_SPARSECORE_BASE)).copied()
                                == Some(prog_hash64);
                        if tc_match && sc_match {
                            true
                        } else {
                            slots.insert((device_id, use_slot), prog_hash64);
                            if !encoded.sc_bitstream.is_empty() {
                                slots.insert((device_id, HBM_IMEM_SPARSECORE_BASE), prog_hash64);
                            }
                            false
                        }
                    };
                    if !already_resident {
                        let upload_guard = self.dispatch_lock.lock();
                        emulator::core_engine::register_resident_imem_slot_entry(
                            use_slot,
                            generation,
                            &encoded.gen_bitstream,
                            program,
                        );
                        self.submit_dma_descriptor(
                            encoded.gen_bitstream.as_ptr() as u64,
                            use_slot,
                            encoded.gen_bitstream.len(),
                            0,
                        );
                        let imem_upload = self.upload_bytes_to_device_hbm(
                            device_id,
                            use_slot,
                            &encoded.gen_bitstream,
                        );
                        imem_upload?;
                        if use_slot == HBM_IMEM_TENSORCORE_BASE {
                            let cmem_upload = self.upload_bytes_to_device_hbm(
                                device_id,
                                HBM_CMEM_RODATA_BASE,
                                &encoded.cmem_rodata,
                            );
                            cmem_upload?;
                        }
                        if !encoded.sc_bitstream.is_empty() {
                            self.submit_dma_descriptor(
                                encoded.sc_bitstream.as_ptr() as u64,
                                HBM_IMEM_SPARSECORE_BASE,
                                encoded.sc_bitstream.len(),
                                0,
                            );
                            let r_sc = self.upload_bytes_to_device_hbm(
                                device_id,
                                HBM_IMEM_SPARSECORE_BASE,
                                &encoded.sc_bitstream,
                            );
                            r_sc?;
                        }
                        drop(upload_guard);
                    }
                    (
                        use_slot,
                        encoded.gen_bitstream.len(),
                        encoded.cmem_rodata.len(),
                        encoded.sc_bitstream.len(),
                    )
                };
                let new_state = ResidentImemProgramState {
                    program_hash64: prog_hash64,
                    inputs: smallvec::SmallVec::from_slice(inputs),
                    outputs: smallvec::SmallVec::from_slice(outputs),
                    in_lengths: smallvec::SmallVec::from_slice(&in_lengths),
                    out_lengths: smallvec::SmallVec::from_slice(&out_lengths),
                    imem_iova: slot_iova,
                    imem_len: imem_l,
                    cmem_len: cmem_l,
                    sc_len: sc_l,
                    verified_dealloc_epoch: cur_dealloc_epoch,
                };
                self.resident_programs.lock().insert(device_id, new_state);
                (slot_iova, imem_l, cmem_l, sc_l, imem_l as u64)
            };

        let rmap = ChipRegisterMap::for_generation(generation);
        let exec_seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        let bundle_count = u32::try_from(program.instruction_bundles.len().max(1)).unwrap_or(1);
        let signal_irq = self.completion_reactor.pending_count() > 0;
        let in_descs: smallvec::SmallVec<[(u64, usize); 8]> = inputs
            .iter()
            .zip(in_lengths.iter())
            .map(|(&a, &l)| (a.0, l))
            .collect();
        let out_descs: smallvec::SmallVec<[(u64, usize); 8]> = outputs
            .iter()
            .zip(out_lengths.iter())
            .map(|(&a, &l)| (a.0, l))
            .collect();

        let (observed_sync, cached_outputs) = if let Some((fast_sync, fast_cached)) =
            self.syscalls.try_fast_execute_imem_with_cached_outputs(
                device_id,
                active_imem_iova,
                imem_len_usize,
                cmem_len_usize,
                sc_len_usize,
                &in_descs,
                &out_descs,
                exec_seq,
                signal_irq,
                max_cached_bytes,
            )? {
            if signal_irq {
                self.os_eventfd_pair.into_iter().for_each(|(read_fd, _)| {
                    let posix = PosixKernelDriverBackend::new();
                    let _ = posix.wait_for_interrupt_eventfd(read_fd, 250);
                });
                let _ = self.completion_reactor.pump_completions(0, fast_sync, 1);
            }
            let sync_nz = fast_sync.max(1);
            if same_bindings {
                self.mmio
                    .record_fast_execute_sync_only(rmap.tc0_vwait_sync_flag_state_csr, sync_nz);
            } else {
                let in_raw: smallvec::SmallVec<[u64; 8]> = inputs.iter().map(|a| a.0).collect();
                let out_raw: smallvec::SmallVec<[u64; 8]> = outputs.iter().map(|a| a.0).collect();
                self.mmio.record_fast_execute_csrs(
                    &[
                        (rmap.tc0_program_location_csr, active_imem_iova),
                        (rmap.tc0_pc_csr, imem_len),
                        (rmap.tc0_run_status_csr, 1),
                        (rmap.tc1_program_location_csr(), active_imem_iova),
                        (rmap.tc1_pc_csr(), imem_len),
                        (rmap.tc1_run_status_csr(), 1),
                        (rmap.sc0_run_status_csr, 1_u64 + u64::from(sc_len_usize > 0)),
                        (rmap.tc0_vwait_sync_flag_state_csr, sync_nz),
                        (BAR0_CSR_TENSORCORE_RUN_CONTROL, 1),
                        (BAR0_CSR_TENSORCORE_PC, imem_len),
                        (BAR0_CSR_TENSORCORE_STATUS, 1),
                        (BAR0_CSR_SYNC_FLAG_BASE, sync_nz),
                    ],
                    &in_raw,
                    &out_raw,
                    sync_nz,
                );
            }
            (fast_sync, fast_cached)
        } else {
            let dispatch_guard = self.dispatch_lock.lock();
            if !same_bindings {
                for (idx, &in_addr) in inputs.iter().enumerate() {
                    let a_off = BAR2_INPUT_ADDR_TABLE_OFFSET + (idx as u64) * 8;
                    let _ = self.mmio.write_mmio_u64(2, MmioOffset(a_off), in_addr.0);
                }
                for (idx, &out_addr) in outputs.iter().enumerate() {
                    let a_off = BAR2_OUTPUT_ADDR_TABLE_OFFSET + (idx as u64) * 8;
                    let _ = self.mmio.write_mmio_u64(2, MmioOffset(a_off), out_addr.0);
                }
            }
            self.write_bar0_csr(rmap.tc0_program_location_csr, active_imem_iova);
            self.write_bar0_csr(rmap.tc0_pc_csr, 0);
            self.write_bar0_csr(rmap.tc0_run_status_csr, 1);
            self.write_bar0_csr(rmap.tc1_program_location_csr(), active_imem_iova);
            self.write_bar0_csr(rmap.tc1_pc_csr(), 0);
            self.write_bar0_csr(rmap.tc1_run_status_csr(), 1);
            self.write_bar0_csr(rmap.sc0_run_status_csr, 1_u64 + u64::from(sc_len_usize > 0));
            self.write_bar0_csr(BAR0_CSR_TENSORCORE_RUN_CONTROL, 1);

            let exec_desc = HardwareDmaCommandDescriptor::new_with_flags(
                3,
                u8::from(signal_irq),
                0,
                exec_seq,
                0,
                0,
                imem_len,
                encode_device_hbm_iova(device_id, active_imem_iova),
                bundle_count,
                exec_seq,
            );
            let sync = self.dispatch_hardware_ring_packet(&exec_desc)?;
            drop(dispatch_guard);
            // Execute device-local SR-IOV bitstream outside global `dispatch_lock` so 4-chip SPMD
            // replicas run concurrently in parallel across all 4 chips!
            let sriov_cached = if !self.syscalls.is_hardware_emulated_device()
                && self.syscalls.is_real_posix_kernel_driver()
            {
                self.execute_sriov_vf_iommu_staged_bitstream(
                    device_id,
                    active_imem_iova,
                    imem_len_usize,
                    cmem_len_usize,
                    sc_len_usize,
                    &in_descs,
                    &out_descs,
                    max_cached_bytes,
                )?
            } else {
                None
            };
            let post_guard = self.dispatch_lock.lock();
            self.write_bar0_csr(rmap.tc0_pc_csr, imem_len);
            self.write_bar0_csr(rmap.tc1_pc_csr(), imem_len);
            self.write_bar0_csr(rmap.tc0_vwait_sync_flag_state_csr, sync.max(1));
            self.write_bar0_csr(BAR0_CSR_TENSORCORE_PC, imem_len);
            self.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 1);
            self.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, sync.max(1));
            self.mmio.record_execution_telemetry(sync.max(1));
            drop(post_guard);
            (sync, sriov_cached)
        };

        // Step 4: Mark D2H mirror dirty for lazy `inspect_pinned_dma_buffer`
        if self.syscalls.is_hardware_emulated_device() {
            let mut mirror_guard = self.pinned_dma_buffers.lock();
            for &out_addr in outputs {
                if let Some(buf) = mirror_guard.get_mut(&(device_id, out_addr)) {
                    buf.clear();
                }
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let flops = program.cost_analysis.flops.max(0.0) as u64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bytes_accessed = program.cost_analysis.bytes_accessed.max(0.0) as u64;
        let has_sc = sc_len_usize > 0;
        let core_idx = crate::types::CoreIndex(u8::try_from(device_id.0 % 2).unwrap_or(0));
        self.runtime_state.record_execution(
            device_id,
            core_idx,
            has_sc,
            &program.name,
            u64::from(bundle_count),
            observed_sync.max(1),
            flops,
            bytes_accessed,
        );
        Ok(cached_outputs)
    }

    fn memory_stats(&self, device_id: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        let mut stats = {
            let guard = self.buddy_allocators.lock();
            let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let st = alloc.stats();
            drop(guard);
            st
        };
        let idle_pooled = i64::try_from(
            self.ephemeral_small_hbm_pool
                .idle_bytes_for_device(device_id),
        )
        .unwrap_or(0);
        stats.bytes_in_use = stats.bytes_in_use.saturating_sub(idle_pooled);
        Ok(stats)
    }

    fn clear_memory_stats(&self, device_id: DeviceId) -> LibTpuResult<()> {
        self.buddy_allocators
            .lock()
            .get_mut(&device_id)
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?
            .clear_peak_stats();
        self.runtime_state.reset_device_peak_hbm(device_id);
        Ok(())
    }

    fn poison_device(&self, device_id: DeviceId, reason: String) -> LibTpuResult<()> {
        *self
            .device_poisons
            .lock()
            .get_mut(&device_id)
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })? = Some(reason);
        let _ = crate::runtime_state::bump_hal_hbm_write_epoch();
        Ok(())
    }

    fn release_hardware_resources(&self) {
        if self.syscalls.is_real_posix_kernel_driver()
            && !self.device_closed.load(Ordering::Acquire)
        {
            let mut cache_guard = ACTIVE_HOST_PHYSICAL_HAL.lock();
            let strong_refs = self
                .shared_weak_self
                .as_ref()
                .map_or(1, std::sync::Weak::strong_count);
            let leases = self
                .active_client_leases
                .load(Ordering::Acquire)
                .min(strong_refs);
            if leases > 1 {
                self.active_client_leases
                    .store(leases - 1, Ordering::Release);
                return;
            }
            self.active_client_leases.store(0, Ordering::Release);
            self.drain_ephemeral_small_hbm_pool();
            let _ = self.close();
            *cache_guard = None;
        } else {
            self.drain_ephemeral_small_hbm_pool();
        }
    }

    fn checkout_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        size: ByteSize,
    ) -> LibTpuResult<(DeviceAddress, Option<u8>)> {
        if (self.syscalls.is_hardware_emulated_device()
            || self.syscalls.is_real_posix_kernel_driver())
            && let Some((bucket, aligned_sz)) = ephemeral_small_hbm_bucket(size)
        {
            if let Some(reused) = self
                .ephemeral_small_hbm_pool
                .try_checkout(bucket, device_id)
            {
                let cap_u64 =
                    u64::try_from(self.topology.generation.hbm_capacity_bytes().0).unwrap_or(0);
                self.runtime_state.record_hbm_alloc(
                    device_id,
                    self.telemetry_address(reused),
                    u64::try_from(aligned_sz.0).unwrap_or(0),
                    cap_u64,
                );
                return Ok((reused, Some(bucket)));
            }
            let fresh =
                self.allocate_device_memory(device_id, MemoryKind::DeviceHbm, aligned_sz)?;
            return Ok((fresh, Some(bucket)));
        }
        self.allocate_device_memory(device_id, MemoryKind::DeviceHbm, size)
            .map(|addr| (addr, None))
    }

    fn recycle_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        bucket: u8,
    ) -> LibTpuResult<()> {
        if self
            .ephemeral_small_hbm_pool
            .try_recycle(bucket, device_id, address)
        {
            self.runtime_state
                .record_hbm_dealloc(device_id, self.telemetry_address(address), 0);
            return Ok(());
        }
        self.deallocate_device_memory(device_id, address)
    }

    fn hardware_vpu_transcendental_profile(&self) -> VpuTranscendentalProfile {
        VpuTranscendentalProfile::for_physical_generation(
            self.topology.generation,
            self.syscalls.is_real_posix_kernel_driver(),
        )
    }

    fn execution_backend_provenance(&self) -> crate::config::ExecutionBackendProvenance {
        if !self.syscalls.is_hardware_emulated_device()
            && self.syscalls.is_real_posix_kernel_driver()
        {
            crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon
        } else {
            crate::config::ExecutionBackendProvenance::VirtualEmulator
        }
    }

    fn pci_device_attachment(&self) -> crate::types::PciDeviceAttachmentKind {
        if self.syscalls.is_real_posix_kernel_driver() {
            match self.mode {
                KernelDriverMode::Vfio => crate::types::PciDeviceAttachmentKind::LinuxVfioPci,
                KernelDriverMode::Gasket => crate::types::PciDeviceAttachmentKind::LinuxGasketAccel,
            }
        } else {
            crate::types::PciDeviceAttachmentKind::OfflineUnattached
        }
    }

    fn compute_execution_provenance(
        &self,
        device_id: DeviceId,
    ) -> crate::types::ComputeExecutionProvenance {
        if !self.syscalls.is_hardware_emulated_device()
            && self.execution_target_mode
                != crate::config::TpuExecutionTargetMode::PciAttachedHostCpu
            && self.should_use_physical_hw_dispatch(device_id)
        {
            crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
        } else {
            crate::types::ComputeExecutionProvenance::HostCpuSimdRuntime
        }
    }

    fn execution_target_mode(&self) -> crate::config::TpuExecutionTargetMode {
        self.execution_target_mode
    }

    fn output_memoization_policy(&self) -> crate::types::OutputMemoizationPolicy {
        self.output_memoization_policy
    }

    fn uses_bare_metal_physical_ici(&self, device_id: DeviceId) -> bool {
        self.compute_execution_provenance(device_id)
            == crate::types::ComputeExecutionProvenance::PhysicalAsicTensorCore
    }

    fn load_file_slice_to_device_p2p(
        &self,
        device_id: DeviceId,
        dst_address: DeviceAddress,
        file_path: &std::path::Path,
        file_offset_bytes: u64,
        byte_len: usize,
        strict_p2p: bool,
    ) -> LibTpuResult<P2pTransferReport> {
        use super::P2pDmaBufStreamPort as _;
        let tpu_bdf = format!("0000:00:{:02x}.0", 4_u32.saturating_add(device_id.0));
        let slot =
            crate::types::IoUringFixedBufferSlot(u16::try_from(device_id.0 & 0xFFFF).unwrap_or(0));
        let req = P2pFileStreamRequest {
            device_id,
            file_path,
            file_offset_bytes,
            transfer_bytes: byte_len,
            sysfs_root: std::path::Path::new("/sys"),
            peer_bdf: "0000:00:01.0",
            tpu_bdf: &tpu_bdf,
            numa_node: 0,
            fixed_buffer_slot: slot,
            strict_p2p,
        };
        let (bytes, rep) = {
            let mut reg = self.bar2_p2p_registry.lock();
            let mut pool = self.hugepage_pool.lock();
            let mut peers = self.dmabuf_registry.lock();
            reg.stream_nvme_file_slice_to_bar2(self.syscalls.as_ref(), &mut pool, &mut peers, &req)?
        };
        if !bytes.is_empty() {
            self.write_device_memory(device_id, dst_address, &bytes)?;
        }
        Ok(rep)
    }
}

impl LinuxDeviceHal {
    /// Builds a [`LibTpuError::RealHardwareComputeUnavailable`] diagnostic for `device_id` when
    /// `PhysicalSiliconStrict` forbids host-CPU fallback.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `reason` - Human-readable diagnostic explanation.
    pub(super) fn real_hardware_compute_unavailable_error(
        &self,
        device_id: DeviceId,
        reason: &str,
    ) -> LibTpuError {
        let hib_state = self
            .hib_security_states
            .lock()
            .get(&device_id)
            .copied()
            .unwrap_or_default();
        let hib_str = if hib_state.is_silicon_ungated() {
            "BareMetalUngated"
        } else {
            "HypervisorGatedGuest"
        };
        LibTpuError::real_hardware_compute_unavailable(
            device_id.0,
            self.topology.generation.short_name(),
            self.pci_device_attachment().as_str(),
            hib_str,
            self.execution_target_mode.as_str(),
            String::from(reason),
        )
    }

    /// Validates Linux `>= 6.2` `ACS`-cleared `PCIe` switch P2PDMA, `NVMe` CMB BAR reachability,
    /// and `RDMA` `ibv_reg_dmabuf_mr` peer capability for `device_id` under `sysfs_root`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (`"/sys"`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `strict_bare_metal_p2p` - When `true`, returns [`LibTpuError::PcieAcsP2pTopologyError`]
    ///   if an upstream bridge enforces blocking `ACS` redirect/translation bits.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is absent or
    /// [`LibTpuError::PcieAcsP2pTopologyError`] when `strict_bare_metal_p2p` fails.
    pub fn probe_bare_metal_pcie_acs_p2p_topology(
        &self,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        device_id: DeviceId,
        strict_bare_metal_p2p: bool,
    ) -> LibTpuResult<PcieAcsP2pTopologyReport> {
        use super::P2pDmaBufStreamPort as _;
        if !self
            .topology
            .devices
            .iter()
            .any(|spec| spec.device_id == device_id)
        {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let tpu_bdf = format!("0000:00:{:02x}.0", 4_u32.saturating_add(device_id.0));
        self.bar2_p2p_registry
            .lock()
            .validate_bare_metal_acs_p2p_topology(
                sysfs_root,
                peer_bdf,
                &tpu_bdf,
                strict_bare_metal_p2p,
            )
    }

    /// Drives a physical `SC0..SC3` BAR0 hardware descriptor-ring doorbell (`16`-byte V2 on `v4`/`v5e`/`v5p`;
    ///
    /// `24`-byte V3 on `v6e`/`v7x`) under ungated bare-metal silicon state, programming the subcore's 8-bank `SPMEM` ping-pong window (`0x0F` / `0xF0`), writing [`crate::types::TcScOverlapSemaphorePair`] into `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE`, and ringing `BAR0_CSR_SPARSECORE_RUN_CONTROL`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `subcore_id` - Physical `SparseCore` subcore ordinal (`0..4` = `SC0..SC3`).
    /// * `spmem_bank_mask` - Active 8-bank `SPMEM` ping-pong mask (`0x0F` ping or `0xF0` pong).
    /// * `optimizer_opcode` - Hardware `TEC` optimizer opcode (`0..=18`).
    /// * `max_queue_depth` - Maximum hardware descriptor ring capacity (`>= 1`).
    /// * `descriptor_bytes` - Encoded V2 (`16` B) or V3 (`24` B) descriptor ring payload.
    /// * `sem_pair` - Coupled `TC0`/`TC1` <-> `SC0..SC3` [`crate::types::TcScOverlapSemaphorePair`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is absent, or
    /// [`LibTpuError::SparseCoreHardwareDoorbellError`] if `device_id` is hypervisor-gated,
    /// `subcore_id >= 4`, `descriptor_bytes` is empty/misaligned, or `queue_depth > max_queue_depth`.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub fn submit_authenticated_sparsecore_doorbell_ring(
        &self,
        device_id: DeviceId,
        subcore_id: u8,
        spmem_bank_mask: u8,
        optimizer_opcode: u8,
        max_queue_depth: u32,
        descriptor_bytes: &[u8],
        sem_pair: crate::types::TcScOverlapSemaphorePair,
    ) -> LibTpuResult<u32> {
        if !self
            .topology
            .devices
            .iter()
            .any(|spec| spec.device_id == device_id)
        {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let is_v3 = matches!(
            self.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        );
        let descriptor_version = if is_v3 { 3_u8 } else { 2_u8 };
        let stride = if is_v3 { 24_usize } else { 16_usize };
        let hib_state = self
            .hib_security_states
            .lock()
            .get(&device_id)
            .copied()
            .unwrap_or_default();
        if !hib_state.is_silicon_ungated()
            || subcore_id >= 4
            || max_queue_depth == 0
            || descriptor_bytes.is_empty()
            || (descriptor_bytes.len() % stride) != 0
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                device_id.0,
                subcore_id,
                descriptor_version,
                u32::try_from(descriptor_bytes.len() / stride).unwrap_or(u32::MAX),
                spmem_bank_mask,
                format!(
                    "Invalid SC{subcore_id} BAR0 doorbell on {} (hib_state={hib_state}, \
                     bytes={}, stride={stride}, max_depth={max_queue_depth})",
                    self.topology.generation,
                    descriptor_bytes.len()
                ),
            ));
        }
        let queue_depth = u32::try_from(descriptor_bytes.len() / stride).unwrap_or(u32::MAX);
        if queue_depth > max_queue_depth
            || self
                .device_poisons
                .lock()
                .get(&device_id)
                .is_some_and(Option::is_some)
        {
            return Err(LibTpuError::sparse_core_hardware_doorbell_error(
                device_id.0,
                subcore_id,
                descriptor_version,
                queue_depth,
                spmem_bank_mask,
                format!(
                    "SC{subcore_id} BAR0 descriptor ring overflow or poisoned device \
                     (depth={queue_depth}, max_depth={max_queue_depth})"
                ),
            ));
        }

        let spmem_half_base = if (spmem_bank_mask & 0xF0) != 0 {
            if is_v3 { 262_144_u64 } else { 131_072_u64 }
        } else {
            0_u64
        };
        let window_csr = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + u64::from(subcore_id) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        let window_word = ((u64::from(spmem_bank_mask) << 48)
            | (u64::from(queue_depth).saturating_mul(stride as u64) << 32))
            | spmem_half_base;
        self.write_bar0_csr(window_csr, window_word);

        let prefetch_flag = sem_pair.sc_done_flag.0.saturating_add(1);
        let handshake_word = u64::from(sem_pair.tc_ready_flag.0 & 0xFFFF)
            | (u64::from(sem_pair.sc_done_flag.0 & 0xFFFF) << 16)
            | (u64::from(prefetch_flag & 0xFFFF) << 32);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, handshake_word);

        let run_ctrl = 1_u64
            | (u64::from(1_u8 << subcore_id) << 8)
            | (u64::from(subcore_id) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, run_ctrl);
        Ok(queue_depth)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod trait_impl_cov_tests {
    //! Unit tests covering SR-IOV dirty-set fallback branches in [`LinuxDeviceHal`].

    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Verifies `read_device_memory` and `copy_device_to_device` fall back cleanly to host
    /// staging when `sriov_device_resident_dirty` is set without an active `sriov_vf_hbms` store.
    #[test]
    fn test_sriov_dirty_without_vf_hbm_falls_back_to_host_staging() {
        let mut hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            EmulatedKernelDriverBackend::default(),
            3,
            &TpuInitConfig::default(),
        );
        hal.isolate_runtime_state_for_test();
        let dev = DeviceId(0);
        let src = hal
            .allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        let dst = hal
            .allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(256))
            .unwrap_or(DeviceAddress(0));
        assert_ne!(src.0, 0);
        assert_ne!(dst.0, 0);

        let payload = [0x42_u8; 16];
        assert!(hal.write_device_memory(dev, src, &payload).is_ok());

        let _ = hal.sriov_device_resident_dirty.lock().insert((dev, src.0));
        let mut read_back = [0_u8; 16];
        assert!(hal.read_device_memory(dev, src, &mut read_back).is_ok());
        assert_eq!(read_back, payload);

        let _ = hal.sriov_device_resident_dirty.lock().insert((dev, src.0));
        assert!(
            hal.copy_device_to_device(dev, src, dev, dst, ByteSize(16))
                .is_ok()
        );
        let mut copied_back = [0_u8; 16];
        assert!(hal.read_device_memory(dev, dst, &mut copied_back).is_ok());
        assert_eq!(copied_back, payload);

        assert!(hal.deallocate_device_memory(dev, src).is_ok());
        assert!(hal.deallocate_device_memory(dev, dst).is_ok());
    }
}
