//! [`LinuxDeviceHal`] physical ASIC `IMEM`/`CMEM` dispatch, doorbell execution, and interrupt polling.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl LinuxDeviceHal {
    /// Resolves the `DeepSea` `TensorCore` / `SparseCore` / `ICI` GCSR [`MappedBarAperture`] for `device_id`.
    ///
    /// Routes `Gasket` (`v4`) through `2 GiB` `BAR2` and `VFIO` (`v5e`, `v5p`, `v6e`, where `BAR2`
    /// is `0` B) through the unified `4 GiB` `BAR0` aperture.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn resolve_deepsea_gcsr_aperture(&self, device_id: DeviceId) -> Option<MappedBarAperture> {
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let min_csr_span = rmap
            .tc0_run_status_csr
            .max(rmap.tc0_pc_csr)
            .max(rmap.tc0_program_location_csr)
            .max(rmap.tc0_vwait_sync_flag_state_csr)
            .saturating_add(8);
        let (bar0_ap, bar2_ap) = self.chip_handles.lock().get(&device_id).map_or_else(
            || (*self.bar0_aperture.lock(), *self.bar2_aperture.lock()),
            |h| (h.bar0_aperture, h.bar2_aperture),
        );
        bar2_ap
            .or_else(|| bar0_ap.filter(|ap| u64::try_from(ap.size.0).unwrap_or(0) >= min_csr_span))
    }

    /// Resolves the HIB/PCIe host-management queue [`MappedBarAperture`] for `device_id`.
    ///
    /// Routes `VFIO` (`v5e`, `v5p`, `v6e`) through the `16 MiB` `BAR4` aperture when mapped,
    /// falling back to `64 MiB` `BAR0` on `Gasket` (`v4`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn resolve_hib_mgmt_aperture(&self, device_id: DeviceId) -> Option<MappedBarAperture> {
        let (bar0_ap, bar4_ap) = self.chip_handles.lock().get(&device_id).map_or_else(
            || (*self.bar0_aperture.lock(), *self.bar4_aperture.lock()),
            |h| (h.bar0_aperture, h.bar4_aperture),
        );
        bar4_ap.or(bar0_ap)
    }

    /// Probes BAR0/BAR2/BAR4 aperture state and `TensorCore` (`TC0`) sequencer readiness for `device_id`.
    ///
    /// On real POSIX kernel character devices (`is_real_posix_kernel_driver() == true`), avoids
    /// issuing raw MMIO reads to potentially clock-gated `PXC_CSRS` tile blocks after
    /// `reset_on_open`, reporting `sequencer_ready = false` until firmware unclocking completes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn probe_physical_hardware_readiness(
        &self,
        device_id: DeviceId,
    ) -> HardwareReadinessReport {
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let chip_aps = self
            .chip_handles
            .lock()
            .get(&device_id)
            .map(|h| (h.bar0_aperture, h.bar2_aperture));
        let (has_chip_handle, bar0_ap, bar2_ap) = chip_aps.map_or_else(
            || {
                (
                    false,
                    *self.bar0_aperture.lock(),
                    *self.bar2_aperture.lock(),
                )
            },
            |(ap0, ap2)| (true, ap0, ap2),
        );
        let min_csr_span = rmap
            .tc0_run_status_csr
            .max(rmap.tc0_pc_csr)
            .max(rmap.tc0_program_location_csr)
            .max(rmap.tc0_vwait_sync_flag_state_csr)
            .saturating_add(8);
        let effective_gcsr_ap = bar2_ap
            .or_else(|| bar0_ap.filter(|ap| u64::try_from(ap.size.0).unwrap_or(0) >= min_csr_span));
        let bar2_status = effective_gcsr_ap.map_or(Bar2ApertureStatus::Unmapped, |ap| {
            if ap.writable && u64::try_from(ap.size.0).unwrap_or(0) >= min_csr_span {
                Bar2ApertureStatus::MappedWritable
            } else {
                Bar2ApertureStatus::MappedReadOnly
            }
        });
        let bar2_writable = bar2_status == Bar2ApertureStatus::MappedWritable;
        let marked_ready = self.sequencer_ready_devices.lock().contains(&device_id);
        let (tc0_run_status, tc0_pc, tc0_vwait_sync, sequencer_ready) =
            if (!self.syscalls.is_real_posix_kernel_driver() || marked_ready)
                && let Some(ap2) = effective_gcsr_ap
                && u64::try_from(ap2.size.0).unwrap_or(0) >= min_csr_span
            {
                let status = ap2
                    .read_csr_u64(MmioOffset(rmap.tc0_run_status_csr))
                    .unwrap_or(0);
                let pc = ap2.read_csr_u64(MmioOffset(rmap.tc0_pc_csr)).unwrap_or(0);
                let vwait = ap2
                    .read_csr_u64(MmioOffset(rmap.tc0_vwait_sync_flag_state_csr))
                    .unwrap_or(0);
                let ready = bar2_writable && ((status & 0x3) == 0x1 || marked_ready);
                (status, pc, vwait, ready)
            } else {
                (0, 0, 0, false)
            };
        HardwareReadinessReport {
            device_id,
            has_chip_handle,
            bar0_mapped: bar0_ap.is_some(),
            bar2_status,
            tc0_run_status,
            tc0_pc,
            tc0_vwait_sync,
            sequencer_ready,
        }
    }

    /// Validates that `device_id` is healthy and all `inputs` and `outputs` are allocated on HBM.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    pub(super) fn validate_asic_dispatch_buffers(
        &self,
        device_id: DeviceId,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        let poison_entry = self.device_poisons.lock().get(&device_id).cloned();
        if let Some(Some(poison_msg)) = poison_entry {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!("Device {} is poisoned: {poison_msg}", device_id.0),
            });
        }
        let guard = self.buddy_allocators.lock();
        let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
            device_id: device_id.0,
        })?;
        for &in_addr in inputs {
            if alloc.allocated_block_bytes(in_addr).is_none() {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: device_id.0,
                    reason: format!("Input buffer {in_addr} not allocated on device"),
                });
            }
        }
        for &out_addr in outputs {
            if alloc.allocated_block_bytes(out_addr).is_none() {
                return Err(LibTpuError::ExecutionFailed {
                    device_id: device_id.0,
                    reason: format!("Output buffer {out_addr} not allocated on device"),
                });
            }
        }
        drop(guard);
        Ok(())
    }

    /// Decodes `BAR0_CSR_TENSORCORE_STATUS` (`HBM_ECC_ERROR`, `MXU_OVERFLOW`, `SYNC_FLAG_TIMEOUT`,
    ///
    /// `POISONED`) and `BAR0_CSR_ERROR_COLLECTOR_SOURCES` (`*_error_collector_error_sources.br`) into a structured [`LibTpuError`] payload without wedging the host process.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `status_csr` - Sampled `BAR0_CSR_TENSORCORE_STATUS` 64-bit register word.
    /// * `error_collector_csr` - Sampled `BAR0_CSR_ERROR_COLLECTOR_SOURCES` 64-bit register word.
    #[must_use]
    pub fn decode_hardware_fault_csrs(
        &self,
        device_id: DeviceId,
        status_csr: u64,
        error_collector_csr: u64,
    ) -> Option<LibTpuError> {
        let flags = TensorCoreStatusFlags::from_bits_retain(status_csr);
        if flags.contains(TensorCoreStatusFlags::HBM_ECC_ERROR) {
            return Some(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!(
                    "Uncorrectable HBM_ECC_ERROR fault on device {} (status={status_csr:#010x}, collector={error_collector_csr:#010x})",
                    device_id.0
                ),
            });
        }
        if flags.contains(TensorCoreStatusFlags::MXU_OVERFLOW) {
            return Some(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!(
                    "MXU_OVERFLOW systolic arithmetic fault on device {} (status={status_csr:#010x})",
                    device_id.0
                ),
            });
        }
        if flags.contains(TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT) {
            return Some(LibTpuError::DmaRingSubmissionError {
                device_id: device_id.0,
                queue_index: 0,
                head: self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_HEAD),
                tail: self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_TAIL),
                reason: format!(
                    "Hardware SYNC_FLAG_TIMEOUT fault (status={status_csr:#010x}, collector={error_collector_csr:#010x})"
                ),
            });
        }
        if flags.contains(TensorCoreStatusFlags::POISONED) || error_collector_csr != 0 {
            return Some(LibTpuError::DmaRingSubmissionError {
                device_id: device_id.0,
                queue_index: 0,
                head: self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_HEAD),
                tail: self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_TAIL),
                reason: format!(
                    "Hardware error_collector / POISONED fault (status={status_csr:#010x}, collector={error_collector_csr:#010x})"
                ),
            });
        }
        None
    }

    /// Recovers `device_id` from a sampled hardware fault (`HBM_ECC_ERROR`, `MXU_OVERFLOW`, `SYNC_FLAG_TIMEOUT`,
    ///
    /// `POISONED`) by issuing `GASKET_IOCTL_RESET` or `VFIO_DEVICE_RESET`, clearing sequencer readiness and sticky fault CSRs, verifying `is_device_owned == 0` when `sysfs_accel_root` is provided, and returning the decoded [`LibTpuError`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `is_device_owned == 0` verification.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if no hardware fault was latched, if the kernel reset `ioctl` fails,
    /// or if `is_device_owned` remains non-zero after reset.
    pub fn recover_from_hardware_fault(
        &self,
        device_id: DeviceId,
        sysfs_accel_root: Option<&std::path::Path>,
    ) -> LibTpuResult<LibTpuError> {
        let st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let ec = self.read_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES);
        let fault = self
            .decode_hardware_fault_csrs(device_id, st, ec)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "BAR0_CSR_TENSORCORE_STATUS",
                reason: format!(
                    "No hardware fault latched on device {} (status={st:#010x}, collector={ec:#010x})",
                    device_id.0
                ),
            })?;

        let fd = self.chip_fd_for_device(device_id);
        match self.chip_mode_for_device(device_id) {
            KernelDriverMode::Gasket => {
                let mut reset_arg = 0_u64;
                self.syscalls
                    .ioctl_pod(fd, GASKET_IOCTL_RESET, &mut reset_arg)?;
            }
            KernelDriverMode::Vfio => {
                let mut reset_arg = 0_u32;
                self.syscalls
                    .ioctl_pod(fd, VFIO_DEVICE_RESET, &mut reset_arg)?;
            }
        }

        self.sequencer_ready_devices.lock().remove(&device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, false);
        self.device_poisons.lock().insert(device_id, None);
        self.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 1);
        self.write_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES, 0);
        if let Some(root) = sysfs_accel_root {
            verify_sysfs_devices_unowned(root, device_id.0.saturating_add(1))?;
        }
        Ok(fault)
    }

    /// Rings the `BAR2` `TensorCore` (`TC0`) doorbell and completes via hybrid short spin (`<= 50 us`) followed by interrupt-driven OS `poll()` sleep on `os_eventfd_pair` and
    ///
    /// [`MsiXInterruptReactor::pump_completions`].
    ///
    /// # Arguments
    ///
    /// * `ap2` - Writable `BAR2` [`super::MappedBarAperture`].
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `program` - Dispatched [`CompiledProgram`].
    /// * `target_sync` - Expected completion `SyncFlag` threshold.
    /// * `timeout_ms` - Maximum poll duration in milliseconds.
    #[allow(clippy::too_many_lines)]
    pub(super) fn ring_and_poll_bar2_tensorcore(
        &self,
        ap2: MappedBarAperture,
        device_id: DeviceId,
        program: &CompiledProgram,
        target_sync: u64,
        timeout_ms: u64,
    ) -> LibTpuResult<()> {
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let _ = ap2.write_csr_u64(
            MmioOffset(rmap.tc0_program_location_csr),
            HBM_IMEM_TENSORCORE_BASE,
        );
        let _ = ap2.write_csr_u64(MmioOffset(rmap.tc0_pc_csr), 0);
        fence(Ordering::Release);
        let _ = ap2.write_csr_u64(MmioOffset(rmap.tc0_run_status_csr), 1);

        let start_inst = crate::types::MonotonicInstant::now();
        let spin_deadline = start_inst + std::time::Duration::from_micros(HYBRID_SPIN_MAX_US);
        let deadline = start_inst + std::time::Duration::from_millis(timeout_ms.max(1));

        let mut observed_sync = ap2
            .read_csr_u64(MmioOffset(rmap.tc0_vwait_sync_flag_state_csr))
            .unwrap_or(0);
        while observed_sync < target_sync
            && crate::types::MonotonicInstant::now() < spin_deadline.min(deadline)
        {
            std::hint::spin_loop();
            let st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
            let ec = self.read_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES);
            if let Some(hw_err) = self.decode_hardware_fault_csrs(device_id, st, ec) {
                let _ = self
                    .completion_reactor
                    .pump_completions(0, observed_sync, st);
                return Err(hw_err);
            }
            observed_sync = ap2
                .read_csr_u64(MmioOffset(rmap.tc0_vwait_sync_flag_state_csr))
                .unwrap_or(0);
        }

        let posix = PosixKernelDriverBackend::new();
        while observed_sync < target_sync && crate::types::MonotonicInstant::now() < deadline {
            if let Some((read_fd, _)) = self.os_eventfd_pair {
                let rem_ms = i32::try_from(
                    deadline
                        .saturating_duration_since(crate::types::MonotonicInstant::now())
                        .as_millis(),
                )
                .unwrap_or(5)
                .clamp(1, 5);
                let _ = posix.wait_for_interrupt_eventfd(read_fd, rem_ms);
            } else {
                std::thread::yield_now();
            }
            let st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
            let ec = self.read_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES);
            if let Some(hw_err) = self.decode_hardware_fault_csrs(device_id, st, ec) {
                let _ = self
                    .completion_reactor
                    .pump_completions(0, observed_sync, st);
                return Err(hw_err);
            }
            observed_sync = ap2
                .read_csr_u64(MmioOffset(rmap.tc0_vwait_sync_flag_state_csr))
                .unwrap_or(0);
        }

        fence(Ordering::Acquire);
        let final_st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let final_ec = self.read_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES);
        let _ = self
            .completion_reactor
            .pump_completions(0, observed_sync, final_st);
        if let Some(hw_err) = self.decode_hardware_fault_csrs(device_id, final_st, final_ec) {
            return Err(hw_err);
        }
        if observed_sync >= target_sync {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let flops = program.cost_analysis.flops.max(0.0) as u64;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let bytes_accessed = program.cost_analysis.bytes_accessed.max(0.0) as u64;
            let core_idx = crate::types::CoreIndex(u8::try_from(device_id.0 % 2).unwrap_or(0));
            let has_sc = self
                .persistent_asic_programs
                .lock()
                .get(&device_id)
                .is_some_and(|st| st.sc_subcore_mask != 0);
            self.runtime_state.record_execution(
                device_id,
                core_idx,
                has_sc,
                &program.name,
                target_sync,
                observed_sync,
                flops,
                bytes_accessed,
            );
            Ok(())
        } else {
            let pc_now = ap2.read_csr_u64(MmioOffset(rmap.tc0_pc_csr)).unwrap_or(0);
            let status_now = ap2
                .read_csr_u64(MmioOffset(rmap.tc0_run_status_csr))
                .unwrap_or(0);
            Err(LibTpuError::HardwareTimeout {
                device_id: device_id.0,
                timeout_ms: timeout_ms.max(1),
                pc_csr: pc_now,
                run_status_csr: status_now,
                vwait_sync_csr: observed_sync,
                diagnostic: format!(
                    "TensorCore sync_flag stalled below target {target_sync} (observed {observed_sync})"
                ),
            })
        }
    }

    /// Ensures a persistent [`HugepageStagingPool`] region at `(device_id, key_addr)` is mapped via Gasket or VFIO with at least `payload.len()` capacity and copies `payload`
    ///
    /// into it.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `key_addr` - Logical HBM [`DeviceAddress`] key (`IMEM` or `CMEM`).
    /// * `raw_base` - Unencoded HBM base offset (`HBM_IMEM_TENSORCORE_BASE` or `HBM_CMEM_RODATA_BASE`).
    /// * `payload` - Relocated bitstream or serialized `CMEM` byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if hugepage registration or staging write fails.
    #[allow(clippy::too_many_lines)]
    pub(super) fn stage_persistent_program_region(
        &self,
        device_id: DeviceId,
        key_addr: DeviceAddress,
        raw_base: u64,
        payload: &[u8],
    ) -> LibTpuResult<(u64, usize)> {
        let target_fd = self.chip_fd_for_device(device_id);
        let target_mode = self.chip_mode_for_device(device_id);
        let req_cap = payload.len().max(4096).div_ceil(4096) * 4096;
        let dev_iova = self.kernel_iommu_device_iova(device_id, raw_base);
        let existing_info = self
            .hugepage_pool
            .lock()
            .lookup_buffer_info(device_id, key_addr);
        let (host_vaddr, mapped_len) = if let Some((vaddr, cap)) = existing_info
            && cap >= req_cap
        {
            (vaddr, cap)
        } else {
            let previous_buf = self.hugepage_pool.lock().take_buffer(device_id, key_addr);
            if let Some(old_buf) = previous_buf {
                match target_mode {
                    KernelDriverMode::Gasket => {
                        let mut unmap_req = GasketPageTableIoctl {
                            page_table_index: 0,
                            size: old_buf.capacity() as u64,
                            host_address: old_buf.host_vaddr(),
                            device_address: dev_iova,
                        };
                        let _ = self.syscalls.ioctl_pod(
                            target_fd,
                            GASKET_IOCTL_UNMAP_BUFFER,
                            &mut unmap_req,
                        );
                    }
                    KernelDriverMode::Vfio => {
                        let mut unmap_req = VfioDmaUnmapIoctl {
                            argsz: 24,
                            flags: 0,
                            iova: dev_iova,
                            size: old_buf.capacity() as u64,
                        };
                        let _ = self.syscalls.ioctl_pod(
                            target_fd,
                            VFIO_IOMMU_UNMAP_DMA_IOCTL,
                            &mut unmap_req,
                        );
                    }
                }
                self.hugepage_pool.lock().recycle_buffer(old_buf);
            }
            let (vaddr, cap) = self
                .hugepage_pool
                .lock()
                .register_buffer(device_id, key_addr, req_cap)?;
            match target_mode {
                KernelDriverMode::Gasket => {
                    let mut map_req = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: cap as u64,
                        host_address: vaddr,
                        device_address: dev_iova,
                    };
                    let _ =
                        self.syscalls
                            .ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut map_req);
                }
                KernelDriverMode::Vfio => {
                    let mut map_req = VfioDmaMapIoctl {
                        argsz: 32,
                        flags: 0x3,
                        vaddr,
                        iova: dev_iova,
                        size: cap as u64,
                    };
                    let _ =
                        self.syscalls
                            .ioctl_pod(target_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut map_req);
                }
            }
            (vaddr, cap)
        };
        if !payload.is_empty() {
            let _ = self
                .hugepage_pool
                .lock()
                .write_staging(device_id, key_addr, 0, payload)?;
        }
        Ok((host_vaddr, mapped_len))
    }

    /// Pre-stages relocated `IMEM` and `CMEM` bitstreams in [`HugepageStagingPool`] mapped once via `GASKET_IOCTL_MAP_BUFFER` / `VFIO_IOMMU_MAP_DMA_IOCTL`,
    ///
    /// returning `(imem_host_vaddr, cmem_host_vaddr)`.
    ///
    /// Subsequent invocations with matching program hash and parameter bindings reuse the mapped
    /// hugepage staging buffers with zero `MAP_BUFFER` / `UNMAP_BUFFER` syscall churn.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `program` - Compiled [`CompiledProgram`] executable.
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if staging buffer allocation fails.
    pub fn preload_physical_asic_executable(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<(u64, u64)> {
        let prog_hash64 = compute_program_resident_hash64(program);
        let imem_key_addr = DeviceAddress(HBM_IMEM_TENSORCORE_BASE);
        let cmem_key_addr = DeviceAddress(HBM_CMEM_RODATA_BASE);
        if let Some(existing) = self
            .persistent_asic_programs
            .lock()
            .get(&device_id)
            .cloned()
            && existing.program_hash64 == prog_hash64
            && existing.inputs.as_slice() == inputs
            && existing.outputs.as_slice() == outputs
        {
            let (imem_vaddr, cmem_vaddr) = {
                let pool = self.hugepage_pool.lock();
                (
                    pool.lookup_buffer_info(device_id, imem_key_addr)
                        .map_or(0, |(v, _)| v),
                    pool.lookup_buffer_info(device_id, cmem_key_addr)
                        .map_or(0, |(v, _)| v),
                )
            };
            return Ok((imem_vaddr, cmem_vaddr));
        }

        let gen_bitstream =
            program.relocate_generation_bitstream(self.topology.generation, inputs, outputs);
        let cmem_blob = program.serialize();
        let sc_bitstream = self.encode_sparse_core_bitstream_for_program(program);

        let (imem_vaddr, imem_cap) = {
            let r = self.stage_persistent_program_region(
                device_id,
                imem_key_addr,
                HBM_IMEM_TENSORCORE_BASE,
                &gen_bitstream,
            );
            r?
        };
        let (cmem_vaddr, cmem_cap) = {
            let r = self.stage_persistent_program_region(
                device_id,
                cmem_key_addr,
                HBM_CMEM_RODATA_BASE,
                &cmem_blob,
            );
            r?
        };
        let (sc_mapped_bytes, sc_subcore_mask) =
            if !sc_bitstream.is_empty() && self.topology.generation.sparse_cores_per_chip() > 0 {
                let sc_key_addr = DeviceAddress(HBM_IMEM_SPARSECORE_BASE);
                let (_, sc_cap) = {
                    let r = self.stage_persistent_program_region(
                        device_id,
                        sc_key_addr,
                        HBM_IMEM_SPARSECORE_BASE,
                        &sc_bitstream,
                    );
                    r?
                };
                let mask = self.program_sparsecore_subcore_csrs(&sc_bitstream)?;
                (sc_cap, mask)
            } else {
                (0_usize, 0_u8)
            };
        self.persistent_asic_programs.lock().insert(
            device_id,
            PersistentAsicProgramStaging {
                program_hash64: prog_hash64,
                inputs: smallvec::SmallVec::from_slice(inputs),
                outputs: smallvec::SmallVec::from_slice(outputs),
                imem_mapped_bytes: imem_cap,
                cmem_mapped_bytes: cmem_cap,
                sc_mapped_bytes,
                sc_subcore_mask,
            },
        );
        Ok((imem_vaddr, cmem_vaddr))
    }

    /// Programs `SparseCore` V2 (`16`-byte bundles) or V3 (`24`-byte bundles) subcore CSRs across `SC0..SC3`, configuring `SpMemAddress` scratchpad tile windows,
    ///
    /// `HBM_IMEM_SPARSECORE_BASE` program locations, `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE`, and `BAR0_CSR_SPARSECORE_RUN_CONTROL`.
    ///
    /// # Arguments
    ///
    /// * `sc_bitstream` - Encoded `SparseCore` V2 or V3 binary instruction stream.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCodecError`] if SPMEM tile planning fails.
    pub fn program_sparsecore_subcore_csrs(&self, sc_bitstream: &[u8]) -> LibTpuResult<u8> {
        let sc_count = self.topology.generation.sparse_cores_per_chip().min(4);
        if sc_count == 0 || sc_bitstream.is_empty() {
            return Ok(0);
        }
        let spmem_cap = if matches!(
            self.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        ) {
            524_288_u32
        } else {
            262_144_u32
        };
        let tiler = SpmemScratchpadTiler::new(spmem_cap);
        let planned_windows = tiler.plan_tiles(1024, 64, 1)?;
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let _ = self.write_bar2_u64(BAR2_SC_IMEM_LEN_CSR_OFFSET, sc_bitstream.len() as u64);
        let _ = self.mmio.write_mmio_u64(
            2,
            MmioOffset(BAR2_SC_IMEM_LEN_CSR_OFFSET),
            sc_bitstream.len() as u64,
        );

        for sc_idx in 0..sc_count {
            #[allow(clippy::cast_possible_truncation)]
            let subcore_u8 = sc_idx as u8;
            let tile = planned_windows.get(sc_idx as usize % planned_windows.len().max(1));
            let (win_base, win_bytes) = tile.map_or((SpmemAddress(0), 65_536_u32), |t| {
                (SpmemAddress(t.spmem_base_offset), t.spmem_size_bytes)
            });
            let win_csr = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
                .saturating_add(u64::from(sc_idx) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE);
            self.write_bar0_csr(win_csr, u64::from(win_base.0));
            self.write_bar0_csr(win_csr.saturating_add(8), u64::from(win_bytes));
            let sc_base = rmap
                .sc_subcore_soft_reset_csr(subcore_u8)
                .unwrap_or(0x0484_1000);
            let _ = self.write_bar2_u64(sc_base.saturating_add(0xA0), HBM_IMEM_SPARSECORE_BASE);
            let _ = self.write_bar2_u64(sc_base.saturating_add(0x58), 0);
        }
        #[allow(clippy::cast_possible_truncation)]
        let subcore_mask = ((1_u32 << sc_count) - 1) as u8;
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, 2);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, u64::from(subcore_mask));
        Ok(subcore_mask)
    }

    /// Programs a multi-subcore (`SC0..SC3`) [`crate::compiler::sparsecore::UnelidedSparseCoreDmaPlan`] into double-buffered `BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE` scratchpad
    ///
    /// CSRs and wires bidirectional `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` <-> `BAR0_CSR_SYNC_FLAG_BASE` overlap so step `t + 1` embedding lookups and step `t` gradient scatters overlap asynchronously with `TC0`/`TC1` dense `MXU` execution.
    ///
    /// # Arguments
    ///
    /// * `plan` - Validated [`crate::compiler::sparsecore::UnelidedSparseCoreDmaPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SparseCoreCooDmaQueueError`] if the active generation exposes zero
    /// `SparseCore` units or `plan.subcore_descriptors` is empty.
    pub fn stage_unelided_sparsecore_coo_dma_plan(
        &self,
        plan: &crate::compiler::sparsecore::UnelidedSparseCoreDmaPlan,
    ) -> LibTpuResult<u8> {
        let sc_count = self.topology.generation.sparse_cores_per_chip().min(4);
        if sc_count == 0 || plan.subcore_descriptors.is_empty() {
            return Err(LibTpuError::sparse_core_coo_dma_queue_error(
                0,
                0,
                0,
                0,
                0,
                0,
                format!(
                    "Cannot stage un-elided SparseCore COO DMA plan on {} (descriptors={})",
                    self.topology.generation,
                    plan.subcore_descriptors.len()
                ),
            ));
        }
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let mut total_bitstream_len = 0_u64;
        for desc in &plan.subcore_descriptors {
            let win_csr = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE.saturating_add(
                u64::from(desc.subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE,
            );
            let packed_ping_pong =
                u64::from(desc.spmem_ping_window.0) | (u64::from(desc.spmem_pong_window.0) << 32);
            self.write_bar0_csr(win_csr, packed_ping_pong);
            self.write_bar0_csr(win_csr.saturating_add(8), desc.spmem_tile_bytes as u64);
            let sc_base = rmap
                .sc_subcore_soft_reset_csr(desc.subcore_index)
                .unwrap_or(0x0484_1000);
            let _ = self.write_bar2_u64(
                sc_base.saturating_add(0xA0),
                HBM_IMEM_SPARSECORE_BASE.saturating_add(total_bitstream_len),
            );
            let _ = self.write_bar2_u64(
                sc_base.saturating_add(0x58),
                u64::from(desc.dma_queue_id.as_u8()),
            );
            total_bitstream_len =
                total_bitstream_len.saturating_add(desc.encoded_bitstream.len() as u64);
        }
        let _ = self.write_bar2_u64(BAR2_SC_IMEM_LEN_CSR_OFFSET, total_bitstream_len);

        // Program bidirectional producer-consumer SyncFlags (`fwd`, `bwd`, `next_step_prefetch`)
        for sf in [
            plan.forward_tc_sync_flag,
            plan.backward_sc_sync_flag,
            plan.next_step_prefetch_sync_flag,
        ] {
            let sf_off =
                BAR0_CSR_SYNC_FLAG_BASE.saturating_add(u64::from(sf.0 & 63).saturating_mul(8));
            self.write_bar0_csr(sf_off, 1);
        }
        let handshake_word = u64::from(plan.forward_tc_sync_flag.0)
            | (u64::from(plan.backward_sc_sync_flag.0) << 16)
            | (u64::from(plan.next_step_prefetch_sync_flag.0) << 32);
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, handshake_word);
        let mask_bits = plan.active_subcore_mask.bits();
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, u64::from(mask_bits));
        Ok(mask_bits)
    }

    /// Initializes per-port BAR0 optical/electrical ICI link-health CSRs (`BAR0_CSR_ICI_PORT_HEALTH_BASE`) to their generation-nominal healthy lock mask
    ///
    /// (`IciLinkHealthFlags::nominal_healthy_for_generation`).
    pub(super) fn initialize_default_ici_port_health_csrs(&self) {
        let nominal =
            IciLinkHealthFlags::nominal_healthy_for_generation(self.topology.generation).bits();
        let num_ports = self.topology.generation.ici_link_count().min(6);
        for port in 0..num_ports {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
                .saturating_add(u64::from(port) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
            self.mmio.set_csr(base, nominal);
        }
        self.runtime_state
            .record_ici_link_telemetry(nominal, 0, 0, 0);
    }

    /// Programs `DeepseaRoutingTableProto` (`DeepseaUnicastRoutingTableProto` + `VC0`/`VC1` dateline `DeepseaVirtualChannelControlProto`) entries from `router` into BAR2 ICI
    ///
    /// switch CSRs (`BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`) and commits `BAR0_CSR_ICI_ROUTING_TABLE_CTRL`.
    ///
    /// # Arguments
    ///
    /// * `router` - [`DeadlockFreeIciRouter`] encapsulating the active 2D/3D torus mesh and link faults.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciRoutingError`] if any active non-faulty chip pair is disconnected.
    pub fn program_optical_ici_router_tables(
        &self,
        router: &DeadlockFreeIciRouter,
    ) -> LibTpuResult<usize> {
        let mut local_coords: Vec<ChipCoordinates> = self
            .topology
            .devices
            .iter()
            .filter(|d| d.is_addressable && d.core_on_chip.0 == 0)
            .map(|d| d.chip_coords)
            .collect();
        if local_coords.is_empty() {
            local_coords.push(ChipCoordinates::new(0, 0, 0));
        }
        let mut total_entries = 0_usize;
        for (chip_slot, &coord) in local_coords.iter().enumerate() {
            if router.faulted_chips.contains(&coord) {
                continue;
            }
            let (_, csr_words) = router.encode_hardware_switch_csr_table(coord)?;
            let table_base = BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET
                .saturating_add((chip_slot as u64).saturating_mul(0x1000));
            for (idx, word) in csr_words.iter().enumerate() {
                let off = table_base.saturating_add((idx as u64).saturating_mul(8));
                let _ = self.mmio.write_mmio_u64(2, MmioOffset(off), word.0);
                let _ = self.write_bar2_u64(off, word.0);
                if self.syscalls.is_hardware_emulated_device() {
                    let _ = self.syscalls.mmio_write_u64(2, MmioOffset(off), word.0);
                }
            }
            total_entries = total_entries.saturating_add(csr_words.len());
        }
        let ctrl_word = (total_entries as u64) | (1_u64 << 32) | (1_u64 << 33);
        self.write_bar0_csr(BAR0_CSR_ICI_ROUTING_TABLE_CTRL, ctrl_word);
        self.write_bar0_csr(BAR0_CSR_ICI_ROUTER_LINK_STATE, 0x0F);
        Ok(total_entries)
    }

    /// Polls per-port optical ICI link-health telemetry CSRs (`IciLinkHealthFlags`:
    ///
    /// PCS lock, FEC symbol error counters, virtual-channel credit stall counters), feeds samples into `router` for live BFS fault-bypass re-routing, re-programs BAR2 ICI switch CSRs on link changes, and updates [`crate::runtime_state::SharedTpuRuntimeState`] (`tpumonitoring`).
    ///
    /// # Arguments
    ///
    /// * `router` - Mutable [`DeadlockFreeIciRouter`] updated with live port link health.
    /// * `local_coord` - 3D [`ChipCoordinates`] of the polled local chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciOpticalLinkError`] if uncorrectable optical link faults isolate `local_coord`,
    /// or [`LibTpuError::IciRoutingError`] if re-programming bypass routes fails.
    pub fn poll_ici_link_health_and_reroute(
        &self,
        router: &mut DeadlockFreeIciRouter,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<Vec<IciPortHealthTelemetry>> {
        let num_ports = self.topology.generation.ici_link_count().min(6);
        let mut samples = Vec::with_capacity(num_ports as usize);
        let mut combined_bits = u64::MAX;
        let mut total_fec_errors = 0_u64;
        let mut total_credit_stalls = 0_u64;

        for port in 0..num_ports {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
                .saturating_add(u64::from(port) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
            let raw_flags = self.read_bar0_csr(base);
            let fec_errors = self.read_bar0_csr(base.saturating_add(8));
            let credit_stalls = self.read_bar0_csr(base.saturating_add(16));
            let flags = IciLinkHealthFlags::from_bits_retain(raw_flags);
            combined_bits &= raw_flags;
            total_fec_errors = total_fec_errors.saturating_add(fec_errors);
            total_credit_stalls = total_credit_stalls.saturating_add(credit_stalls);
            #[allow(clippy::cast_possible_truncation)]
            let port_id = IciPortId(port as u8);
            samples.push(IciPortHealthTelemetry {
                port_id,
                health_flags: flags,
                fec_symbol_errors: fec_errors,
                credit_stall_cycles: credit_stalls,
            });
        }
        if combined_bits == u64::MAX {
            combined_bits = 0;
        }

        let newly_faulted = router.ingest_port_health_telemetry(local_coord, &samples)?;
        if newly_faulted > 0 {
            let _ = self.program_optical_ici_router_tables(router)?;
        }
        self.runtime_state.record_ici_link_telemetry(
            combined_bits,
            total_fec_errors,
            total_credit_stalls,
            newly_faulted as u64,
        );
        Ok(samples)
    }
}
