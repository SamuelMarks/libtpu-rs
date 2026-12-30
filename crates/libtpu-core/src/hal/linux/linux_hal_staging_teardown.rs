//! [`LinuxDeviceHal`] IOVA unmapping, ASIC teardown, and BAR2 pinned `dma-buf` transfers.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl LinuxDeviceHal {
    /// Unmaps all active [`HugepageStagingPool`] IOVA allocations via Gasket or VFIO `ioctl`s
    /// and returns the count of drained active staging buffers.
    ///
    /// # Arguments
    ///
    /// * `already_closed` - Whether the device descriptors were already closed prior to this call.
    pub(super) fn unmap_all_active_staging_iovas(&self, already_closed: bool) -> usize {
        let active_iovas = self.hugepage_pool.lock().take_all_active_buffers();
        self.active_hugepage_stagings.store(0, Ordering::Release);
        let unmapped_iova_buffers = active_iovas.len();
        if !already_closed {
            let _ = VfioP2pDmaPort::unpin_all_bar2_windows(
                &mut *self.bar2_p2p_registry.lock(),
                self.syscalls.as_ref(),
            );
            for (dev_id, iova_addr, buf) in active_iovas {
                let target_fd = self.chip_fd_for_device(dev_id);
                let target_mode = self.chip_mode_for_device(dev_id);
                let dev_iova = self.kernel_iommu_device_iova(dev_id, iova_addr.0);
                match target_mode {
                    KernelDriverMode::Gasket => {
                        let mut unmap_req = GasketPageTableIoctl {
                            page_table_index: 0,
                            size: buf.capacity() as u64,
                            host_address: buf.host_vaddr(),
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
                            size: buf.capacity() as u64,
                        };
                        let _ = self.syscalls.ioctl_pod(
                            target_fd,
                            VFIO_IOMMU_UNMAP_DMA_IOCTL,
                            &mut unmap_req,
                        );
                    }
                }
                drop(buf);
            }
        }
        for pt in self.page_tables.lock().values_mut() {
            pt.entries.clear();
        }
        unmapped_iova_buffers
    }

    /// Drains all retained idle slots in `ephemeral_small_hbm_pool` back to the buddy allocator.
    pub(super) fn drain_ephemeral_small_hbm_pool(&self) {
        let cap_u64 = u64::try_from(self.topology.generation.hbm_capacity_bytes().0).unwrap_or(0);
        for (dev_id, addr, slot_bytes) in self.ephemeral_small_hbm_pool.drain_all() {
            self.runtime_state.record_hbm_alloc(
                dev_id,
                self.telemetry_address(addr),
                slot_bytes,
                cap_u64,
            );
            let _ = self.deallocate_device_memory(dev_id, addr);
        }
    }

    /// Executes deterministic graceful hardware teardown:
    ///
    /// halts active queues, drains in-flight HIB DMA rings, unmaps all Gasket/VFIO IOVAs, unmaps BAR0/BAR2 (`<= 2` VMAs per chip), closes kernel device descriptors, and optionally verifies `/sys/class/accel/accel*/device/is_device_owned == 0`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `is_device_owned == 0` verification.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if closing the primary device file descriptor fails or any present
    /// `is_device_owned` attribute remains non-zero.
    #[allow(clippy::too_many_lines)]
    pub fn graceful_teardown_with_sysfs(
        &self,
        sysfs_accel_root: Option<&std::path::Path>,
    ) -> LibTpuResult<AsicTeardownSummary> {
        let already_closed = self.device_closed.swap(true, Ordering::AcqRel);
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);

        // 1. Halt active TC0, TC1, and SC0..SC3 compute queues & assert HIB DRAIN_INFLIGHT_DMA
        self.write_bar0_csr(
            BAR0_CSR_TENSORCORE_RUN_CONTROL,
            TensorCoreControlFlags::HALT.bits(),
        );
        self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, 0);
        self.write_bar0_csr(
            rmap.hib_init_control_csr,
            HibInitControlFlags::DRAIN_INFLIGHT_DMA.bits(),
        );
        let halted_queues = self
            .topology
            .generation
            .tensor_cores_per_chip()
            .saturating_add(self.topology.generation.sparse_cores_per_chip());

        // 2. Drain in-flight HIB DMA descriptor rings
        let mut drained_dma_entries = 0_usize;
        for ring in self.doorbell_rings.lock().values_mut() {
            drained_dma_entries = drained_dma_entries
                .saturating_add(ring.process_completions_and_signal_eventfd())
                .saturating_add(ring.complete_zero_copy_packets());
        }
        let ring_tail = self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_TAIL);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_HEAD, ring_tail);

        // 3. Unmap all remaining active Gasket/VFIO IOVAs before dropping host-pinned buffers
        self.persistent_asic_programs.lock().clear();
        self.resident_programs.lock().clear();
        self.encoded_program_cache.lock().clear();
        self.uploaded_imem_slots.lock().clear();
        self.sriov_host_staged_dirty.lock().clear();
        self.sriov_device_resident_dirty.lock().clear();
        self.sequencer_ready_devices.lock().clear();
        self.hib_security_states.lock().clear();
        self.sriov_vf_hbms.lock().clear();
        self.sriov_host_staged_dirty.lock().clear();
        self.sriov_device_resident_dirty.lock().clear();
        for dev in &self.topology.devices {
            self.runtime_state
                .record_sequencer_readiness(dev.device_id, false);
        }
        self.drain_ephemeral_small_hbm_pool();
        self.continuation_engines.lock().clear();
        let phys_dma_map = std::mem::take(&mut *self.physical_chip_dma_sessions.lock());
        for sess in phys_dma_map.into_values() {
            let _ = sess.lock().close();
        }
        let unmapped_iova_buffers = self.unmap_all_active_staging_iovas(already_closed);

        // 4. Unmap BAR0/BAR2 (`<= 2` VMAs per chip) and close kernel device descriptors
        let mut unmapped_bar_vmas = 0_u32;
        let chip_map = std::mem::take(&mut *self.chip_handles.lock());
        if self.syscalls.is_real_posix_kernel_driver() {
            let primary_bar0 = self.bar0_aperture.lock().take();
            let primary_bar2 = self.bar2_aperture.lock().take();
            let primary_bar4 = self.bar4_aperture.lock().take();
            let mut unique_apertures = BTreeMap::new();
            for ap in [primary_bar0, primary_bar2, primary_bar4]
                .into_iter()
                .flatten()
                .chain(chip_map.values().flat_map(|h| {
                    [h.bar0_aperture, h.bar2_aperture, h.bar4_aperture]
                        .into_iter()
                        .flatten()
                }))
            {
                unique_apertures
                    .entry((ap.base_vaddr, ap.size.0))
                    .or_insert(ap);
            }
            for ap in unique_apertures.into_values() {
                let _ = self.syscalls.munmap_device_region(ap);
                unmapped_bar_vmas += 1;
            }
        }
        let mut res = Ok(());
        if !already_closed {
            let mut closed_fds = std::collections::BTreeSet::new();
            closed_fds.insert(self.device_fd);
            res = self.syscalls.close_device(self.device_fd);
            for handle in chip_map.values() {
                if closed_fds.insert(handle.fd.0) {
                    let _ = self.syscalls.close_device(handle.fd.0);
                }
            }
        }
        for handle in chip_map.values() {
            if !handle.claimed_path.is_empty() {
                release_claimed_posix_device_node(&handle.claimed_path);
            }
        }
        if let Some(ref path) = self.claimed_posix_path {
            release_claimed_posix_device_node(path);
        }
        res?;

        let verified_sysfs_unowned = if let Some(sysfs_root) = sysfs_accel_root {
            verify_sysfs_devices_unowned(sysfs_root, self.topology.chips_per_host.max(1))?;
            true
        } else {
            false
        };

        Ok(AsicTeardownSummary {
            halted_queues,
            drained_dma_entries,
            unmapped_iova_buffers,
            unmapped_bar_vmas,
            verified_sysfs_unowned,
        })
    }

    /// Closes the underlying kernel device file descriptor and executes graceful queue/IOVA/BAR teardown.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if closing the file descriptor fails.
    pub fn close(&self) -> LibTpuResult<()> {
        let _ = self.graceful_teardown_with_sysfs(None)?;
        Ok(())
    }

    /// Executes the complete 7-step Linux VFIO container, IOMMU group, BAR region, and MSI-X IRQ
    /// initialization handshake (`VFIO_GET_API_VERSION` .. `VFIO_DEVICE_GET_IRQ_INFO`).
    ///
    /// # Arguments
    ///
    /// * `iommu_group_id` - Linux IOMMU group number (`e.g. 0` for `"/dev/vfio/0"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any `open_device` or VFIO `ioctl` step fails.
    pub fn initialize_vfio_container_and_group(&self, iommu_group_id: u32) -> LibTpuResult<i32> {
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_GET_API_VERSION, 0)?;
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_CHECK_EXTENSION, 4)?;
        let grp_path = format!("/dev/vfio/{iommu_group_id}");
        let grp_fd = self.syscalls.open_device(&grp_path)?;
        self.syscalls
            .ioctl_device(grp_fd, VFIO_GROUP_GET_STATUS, 8)?;
        self.syscalls
            .ioctl_device(grp_fd, VFIO_GROUP_SET_CONTAINER, 4)?;
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_SET_IOMMU, 4)?;
        let _ = self
            .syscalls
            .ioctl_device(grp_fd, VFIO_GROUP_GET_DEVICE_FD, 16)?;
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_DEVICE_GET_INFO, 16)?;
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_DEVICE_GET_REGION_INFO, 32)?;
        self.syscalls
            .ioctl_device(self.device_fd, VFIO_DEVICE_GET_IRQ_INFO, 16)?;
        Ok(grp_fd)
    }

    /// Executes the complete Gasket accelerator reset, page-table partitioning, and interrupt
    /// vector `eventfd` binding sequence (`GASKET_IOCTL_RESET` .. `GASKET_IOCTL_SET_EVENTFD`).
    ///
    /// # Arguments
    ///
    /// * `event_fd` - Linux `eventfd` handle to bind to interrupt vector `0`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any Gasket `ioctl` step fails.
    pub fn initialize_gasket_device(&self, event_fd: i32) -> LibTpuResult<()> {
        self.syscalls
            .ioctl_device(self.device_fd, GASKET_IOCTL_RESET, 8)?;
        self.resident_programs.lock().clear();
        self.encoded_program_cache.lock().clear();
        self.uploaded_imem_slots.lock().clear();
        self.sriov_host_staged_dirty.lock().clear();
        self.sriov_device_resident_dirty.lock().clear();
        self.mmio
            .reset_csrs_for_generation(self.topology.generation);
        let pt_sz = size_of::<GasketPageTableIoctl>();
        let _ = self
            .syscalls
            .ioctl_device(self.device_fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, pt_sz);
        let _ =
            self.syscalls
                .ioctl_device(self.device_fd, GASKET_IOCTL_PARTITION_PAGE_TABLE, pt_sz);
        let res = self.register_interrupt_eventfd(event_fd);
        if let Some((_, write_fd)) = self.os_eventfd_pair {
            let _ = self.bind_os_interrupt_fd_silent(0, write_fd.0);
        }
        if let Some(scratch) = self.scratch_staging.lock().as_ref() {
            let _ = self.map_host_dma_range_ioctl(
                scratch.host_vaddr(),
                SCRATCH_STAGING_IOVA,
                scratch.capacity() as u64,
            );
        }
        res
    }

    /// Enqueues a serialized [`crate::proto::HostCommandEnvelopeProto`] into the hardware continuation queue (`TN_QUEUE_CONTINUATION`) and updates the BAR0 continuation
    ///
    /// `SyncFlag` CSR.
    ///
    /// # Arguments
    ///
    /// * `envelope` - [`crate::proto::HostCommandEnvelopeProto`] host command emitted by `TensorCore`.
    pub fn enqueue_host_command_envelope(&self, envelope: &crate::proto::HostCommandEnvelopeProto) {
        let encoded = envelope.encode();
        self.submit_dma_descriptor(
            encoded.as_ptr() as u64,
            0x00F0_0000 + envelope.continuation_id.saturating_mul(256),
            encoded.len(),
            1,
        );
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let sync_off = u64::from(rmap.completion_state_sync_flag_word_offset).saturating_mul(4);
        self.write_bar0_csr(sync_off, envelope.continuation_id.max(1));
    }

    /// Services a [`crate::proto::HostCommandEnvelopeProto`] from `TN_QUEUE_CONTINUATION`, dispatching `HostCommandOpcodeProto` (`SEND = 1`, `RECV = 2`, `SDC = 3`, `LOG = 4`,
    ///
    /// `MEGASCALE_SEND = 5`, `MEGASCALE_RECV = 6`, `HOST_EXECUTION = 7`, `PROGRAM_CHANGE = 8`) and signaling the continuation completion `SyncFlag` CSR on BAR0.
    ///
    /// # Arguments
    ///
    /// * `envelope_bytes` - Wire-encoded [`crate::proto::HostCommandEnvelopeProto`] bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `envelope_bytes` cannot be decoded.
    pub fn service_continuation_queue(&self, envelope_bytes: &[u8]) -> LibTpuResult<u64> {
        let env = crate::proto::HostCommandEnvelopeProto::decode(envelope_bytes)?;
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let payload_len = env.payload.len() as u64;
        let opcode_bonus: u64 = match env.opcode {
            1 | 5 => {
                self.submit_dma_descriptor(
                    env.payload.as_ptr() as u64,
                    0x00F4_0000 + env.handler_id.saturating_mul(256),
                    env.payload.len().max(8),
                    1,
                );
                1
            }
            2 | 6 => {
                self.submit_dma_descriptor(
                    0x00F8_0000 + env.handler_id.saturating_mul(256),
                    env.payload.as_ptr() as u64,
                    env.payload.len().max(8),
                    0,
                );
                2
            }
            3 => {
                let mut hash = 0x811c_9dc5_u32;
                for &b in &env.payload {
                    hash ^= u32::from(b);
                    hash = hash.wrapping_mul(0x0100_0193);
                }
                self.write_bar0_csr(rmap.tc0_vwait_sync_flag_state_csr, u64::from(hash));
                3
            }
            4 | 7 => {
                self.mmio
                    .record_execution_telemetry(env.continuation_id.saturating_add(payload_len));
                4
            }
            8 => {
                let new_pc = env.handler_id.saturating_mul(64);
                self.write_bar0_csr(rmap.tc0_pc_csr, new_pc);
                self.write_bar0_csr(BAR0_CSR_TENSORCORE_PC, new_pc);
                8
            }
            _ => 0,
        };
        let ack_sync = env
            .continuation_id
            .wrapping_add(1)
            .max(1)
            .saturating_add(opcode_bonus);
        let sync_off = u64::from(rmap.completion_state_sync_flag_word_offset).saturating_mul(4);
        self.write_bar0_csr(sync_off, ack_sync);
        self.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, ack_sync);
        Ok(ack_sync)
    }

    /// Spawns a dedicated host continuation service thread processing queued [`crate::proto::HostCommandEnvelopeProto`] payloads (`HostCallback`, `Infeed`,
    ///
    /// `Outfeed`) and returning the vector of acknowledged `SyncFlag` values.
    ///
    /// # Arguments
    ///
    /// * `hal` - Shared `Arc<LinuxDeviceHal>`.
    /// * `envelopes` - Batch of wire-encoded [`crate::proto::HostCommandEnvelopeProto`] messages.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any envelope fails to decode or the service thread faults.
    #[allow(clippy::needless_pass_by_value)]
    pub fn run_host_continuation_service_thread(
        hal: Arc<Self>,
        envelopes: Vec<Vec<u8>>,
    ) -> LibTpuResult<Vec<u64>> {
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            envelopes
                .into_iter()
                .map(|raw| hal.service_continuation_queue(&raw))
                .collect()
        }
        #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
        {
            let out: parking_lot::Mutex<LibTpuResult<Vec<u64>>> =
                parking_lot::Mutex::new(Ok(Vec::new()));
            std::thread::scope(|s| {
                let out_ref = &out;
                s.spawn(move || {
                    let res: LibTpuResult<Vec<u64>> = envelopes
                        .into_iter()
                        .map(|raw| hal.service_continuation_queue(&raw))
                        .collect();
                    *out_ref.lock() = res;
                });
            });
            out.into_inner()
        }
    }

    /// Maps a Linux `dma_buf` file descriptor (`dmabuf_fd`) at `device_address` via `GASKET_IOCTL_MAP_DMABUF`.
    ///
    /// # Arguments
    ///
    /// * `dmabuf_fd` - Open Linux `dma_buf` file descriptor (`>= 0`).
    /// * `device_address` - Target device IOVA address.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `dmabuf_fd < 0` or the `ioctl` fails.
    pub fn import_dmabuf_fd(&self, dmabuf_fd: i32, device_address: u64) -> LibTpuResult<()> {
        if dmabuf_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "dmabuf_fd",
                reason: String::from("dmabuf_fd must be non-negative"),
            });
        }
        let mut payload = GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address,
            dma_buf_fd: dmabuf_fd,
            flags: 0x3,
        };
        self.syscalls
            .ioctl_pod(self.device_fd, GASKET_IOCTL_MAP_DMABUF, &mut payload)?;
        self.mmio.apply_typed_ioctl(
            GASKET_IOCTL_MAP_DMABUF,
            IoctlPayload::GasketDmaBuf(&payload),
        );
        Ok(())
    }

    /// Polls for `SyncFlag` completion on BAR0;
    ///
    /// if the `TensorCore` status CSR indicates a fault/timeout (`SYNC_FLAG_TIMEOUT | HBM_ECC_ERROR | POISONED`) or `expected_sync_val` is not reached, snapshots all BAR0 CSRs into Riegeli-framed `(CoreDump, AllCoreStateSummaries)` diagnostic byte blobs.
    ///
    /// # Arguments
    ///
    /// * `expected_sync_val` - Target `SyncFlag` completion counter value.
    ///
    /// # Errors
    ///
    /// Returns `Err((CoreDump bytes, AllCoreStateSummaries bytes))` if a hardware fault or timeout is detected.
    pub fn poll_completion_or_snapshot_coredump(
        &self,
        expected_sync_val: u64,
    ) -> Result<u64, (Vec<u8>, Vec<u8>)> {
        let cur_sync = self.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE);
        let status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let fault_mask = TensorCoreStatusFlags::HBM_ECC_ERROR.bits()
            | TensorCoreStatusFlags::MXU_OVERFLOW.bits()
            | TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits()
            | TensorCoreStatusFlags::POISONED.bits();
        if (status & fault_mask) == 0 && cur_sync >= expected_sync_val {
            return Ok(cur_sync);
        }
        let pc = self.read_bar0_csr(BAR0_CSR_TENSORCORE_PC);
        let coredump = crate::proto::CoreDumpProto {
            generic_results: Some(crate::proto::CoredumpResultsProto {
                general: Some(crate::proto::CoredumpGeneralInfoProto {
                    machine_name: Some(String::from("tpu-host-0")),
                    kernel_version: Some(String::from("6.6.0-tpu")),
                    ..crate::proto::CoredumpGeneralInfoProto::default()
                }),
                anomalies: vec![crate::proto::CoredumpInfoProto {
                    category: Some(1),
                    description: Some(format!(
                        "Core 0 stalled at PC={pc} waiting for sync={expected_sync_val} (status=0x{status:x}, cur={cur_sync})"
                    )),
                    tag: vec![String::from("SYNC_FLAG_TIMEOUT"), String::from("VWAIT")],
                    print: Some(true),
                }],
                ..crate::proto::CoredumpResultsProto::default()
            }),
            chip_specific: None,
        };
        let mut core_states = BTreeMap::new();
        core_states.insert(
            0,
            crate::proto::CoreStallSummaryProto {
                core_id: Some(crate::proto::TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(0),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(format!("SYNC_FLAG_TIMEOUT at PC={pc}")),
                ..crate::proto::CoreStallSummaryProto::default()
            },
        );
        let stall = crate::proto::AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(crate::proto::StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_700_000_000_000_000),
                harvest_end_time_unix_micros: Some(1_700_000_000_001_000),
                hostname: Some(String::from("tpu-host-0")),
                ..crate::proto::StallArtifactMetadataProto::default()
            }),
        };
        let cd_riegeli = crate::proto::encode_riegeli_record_container(&coredump.encode_proto());
        let st_riegeli = crate::proto::encode_riegeli_record_container(&stall.encode_proto());
        Err((cd_riegeli, st_riegeli))
    }

    /// Encodes `program` into a generation-relocated `IMEM` binary image, writes relocated 8-byte words into BAR2 HBM (`0x0080_0000`),
    ///
    /// initializes `BAR0_CSR_SYNC_FLAG_BASE` counters, and programs `SparseCore` (`BAR0_CSR_SPARSECORE_RUN_CONTROL`) when sparse ops are present.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled TPU program to relocate and upload.
    /// * `inputs` - Live input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Live output buffer [`DeviceAddress`] handles.
    pub fn upload_and_relocate_executable(
        &self,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> Vec<u8> {
        let mut imem_bytes = program.encode_architectural_imem();
        let param_iovas: Vec<u64> = inputs.iter().map(|a| a.0).collect();
        let output_iovas: Vec<u64> = outputs.iter().map(|a| a.0).collect();
        let isa_proto = program.build_isa_program_proto();
        for reloc in &isa_proto.relocations {
            reloc.apply_to_imem(&mut imem_bytes, &param_iovas, &output_iovas);
        }
        for (idx, _) in param_iovas.iter().enumerate() {
            let reloc = crate::proto::ProgramRelocationProto {
                bundle: 0,
                slot: 3,
                kind: 0,
                memory_space: 0,
                memory_sub_space: i32::try_from(idx).unwrap_or(0),
            };
            reloc.apply_to_imem(&mut imem_bytes, &param_iovas, &output_iovas);
        }
        for (idx, _) in output_iovas.iter().enumerate() {
            let reloc = crate::proto::ProgramRelocationProto {
                bundle: 0,
                slot: 3,
                kind: 1,
                memory_space: 0,
                memory_sub_space: i32::try_from(idx).unwrap_or(0),
            };
            reloc.apply_to_imem(&mut imem_bytes, &param_iovas, &output_iovas);
        }
        for (word_idx, chunk) in imem_bytes.chunks_exact(8).enumerate() {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(chunk);
            let word = u64::from_le_bytes(arr);
            let off = (word_idx as u64).saturating_mul(8);
            let _ = self
                .mmio
                .write_mmio_u64(2, MmioOffset(0x0080_0000 + off), word);
            let _ = self.write_bar2_u64(off, word);
        }
        for b in &program.instruction_bundles {
            let sf_off = BAR0_CSR_SYNC_FLAG_BASE
                .saturating_add(u64::from(b.sync_flag_id & 31).saturating_mul(8));
            self.write_bar0_csr(sf_off, 1);
        }
        if program.instruction_bundles.iter().any(|b| {
            matches!(
                b.opcode,
                TpuOpCode::Gather | TpuOpCode::Scatter | TpuOpCode::SparseCoreEmbeddingUpdateFused
            )
        }) || program.mosaic_metadata.core_type == "sparse_core"
        {
            self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, 1);
        }
        imem_bytes
    }

    /// Reads a cloned copy of the host-pinned DMA buffer for `(device_id, address)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device identifier.
    /// * `address` - Allocated device IOVA address.
    #[must_use]
    pub fn inspect_pinned_dma_buffer(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> Option<Vec<u8>> {
        let cached = self
            .pinned_dma_buffers
            .lock()
            .get(&(device_id, address))
            .cloned()?;
        let sriov_dirty = !self.syscalls.is_hardware_emulated_device()
            && self
                .sriov_device_resident_dirty
                .lock()
                .contains(&(device_id, address.0));
        if !sriov_dirty && (!cached.is_empty() || !self.syscalls.is_hardware_emulated_device()) {
            return Some(cached);
        }
        let block_len = self
            .buddy_allocators
            .lock()
            .get(&device_id)
            .and_then(|a| a.allocated_block_bytes(address))
            .and_then(|b| usize::try_from(b).ok())?;
        let mut synced = vec![0_u8; block_len.max(1)];
        let _ = self.read_device_memory(device_id, address, &mut synced);
        self.pinned_dma_buffers
            .lock()
            .insert((device_id, address), synced.clone());
        Some(synced)
    }

    /// Translates `iova` through the device's 2-level [`GasketTwoLevelPageTable`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device identifier.
    /// * `iova` - Device IOVA address to translate.
    #[must_use]
    pub fn translate_device_iova(&self, device_id: DeviceId, iova: u64) -> Option<u64> {
        self.page_tables
            .lock()
            .get(&device_id)
            .and_then(|pt| pt.translate_iova(iova).map(|(pa, _)| pa))
    }

    /// Executes `program` directly via `PCIe` BAR0/BAR2 MMIO apertures, relocated generation bitstreams, H2D DMA ring descriptors,
    ///
    /// and `TC0`/`TC1`/`SC0` CSR doorbells — with **zero** `SimulatedTpuHal`, `MultiCoreChipVmState`, or `SparseCoreVmState` calls.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical TPU device identifier.
    /// * `program` - Compiled TPU program to execute.
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any input IOVA buffer is not mapped on `device_id` or hardware execution faults.
    pub fn execute_hardware_direct_mode(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<u64> {
        let generation = self.topology.generation;
        let mut valid_outputs = Vec::new();
        {
            let alloc_guard = self.buddy_allocators.lock();
            let alloc = alloc_guard
                .get(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            for &in_addr in inputs {
                if alloc.allocated_block_bytes(in_addr).is_none() {
                    return Err(LibTpuError::DmaMappingNotFound {
                        host_address: in_addr.0,
                    });
                }
            }
            for &out_addr in outputs {
                if alloc.allocated_block_bytes(out_addr).is_some() {
                    valid_outputs.push(out_addr);
                }
            }
            drop(alloc_guard);
        }
        let gen_bitstream =
            program.relocate_generation_bitstream(generation, inputs, &valid_outputs);
        self.submit_dma_descriptor(
            gen_bitstream.as_ptr() as u64,
            HBM_IMEM_TENSORCORE_BASE,
            gen_bitstream.len(),
            0,
        );
        if !valid_outputs.is_empty() {
            self.execute_program(device_id, program, inputs, &valid_outputs)?;
        }
        let rmap = ChipRegisterMap::for_generation(generation);
        let total_cycles = (program.instruction_bundles.len() as u64).max(1);
        self.write_bar0_csr(rmap.tc0_program_location_csr, gen_bitstream.len() as u64);
        self.write_bar0_csr(rmap.tc0_run_status_csr, 1);
        self.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 1);
        let _ = self.completion_reactor.pump_completions(0, total_cycles, 1);
        Ok(total_cycles)
    }
}
