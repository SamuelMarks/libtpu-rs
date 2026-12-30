//! [`LinuxDeviceHal`] optical SerDes link training, ICI collective rings, and fault diagnosis.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl LinuxDeviceHal {
    /// Verifies physical optical `SerDes` PCS/PMA link training and credit-ring readiness across all generation ICI ports (`+X, -X, +Y, -Y, +Z, -Z`) via
    ///
    /// `BAR0_CSR_ICI_PORT_HEALTH_BASE`.
    ///
    /// # Arguments
    ///
    /// * `chip_id` - Physical global chip identifier for error reporting.
    /// * `max_poll_iterations` - Maximum MMIO poll attempts per port (`>= 1`).
    /// * `timeout_ms` - Training deadline in milliseconds reported on timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OpticalSerdesTrainingTimeout`] if any port fails to settle
    /// `OpticalPcsLockFlags::PCS_ALIGNED | LANE_DESKEWED | CREDIT_READY` within `max_poll_iterations`.
    pub fn verify_optical_serdes_link_training(
        &self,
        chip_id: u32,
        max_poll_iterations: u32,
        timeout_ms: u64,
    ) -> LibTpuResult<Vec<OpticalPcsLockFlags>> {
        use super::OpticalPcsLockFlags;
        let num_ports = self.topology.generation.ici_link_count().min(6);
        let required_pcs = OpticalPcsLockFlags::PCS_ALIGNED
            | OpticalPcsLockFlags::LANE_DESKEWED
            | OpticalPcsLockFlags::CREDIT_READY;
        let max_iters = max_poll_iterations.max(1);
        let mut locked_ports = Vec::with_capacity(num_ports as usize);

        for port in 0..num_ports {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
                .saturating_add(u64::from(port) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
            let mut last_raw = 0_u64;
            let mut settled = None;
            for _ in 0..max_iters {
                last_raw = self.read_bar0_csr(base);
                let direct_pcs = OpticalPcsLockFlags::from_bits_retain(last_raw);
                let health_view = IciLinkHealthFlags::from_bits_retain(last_raw);
                let mapped_pcs = if direct_pcs.contains(required_pcs)
                    && !direct_pcs.contains(OpticalPcsLockFlags::LINK_FAULT)
                {
                    Some(direct_pcs)
                } else if health_view.contains(
                    IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::LLR_CREDITS_READY,
                ) && !health_view.contains(IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT)
                {
                    Some(OpticalPcsLockFlags::required_ready_mask())
                } else {
                    None
                };
                if let Some(ok_flags) = mapped_pcs {
                    settled = Some(ok_flags);
                    break;
                }
            }
            let Some(ok_pcs) = settled else {
                let fec_uncorr =
                    u32::try_from(self.read_bar0_csr(base.saturating_add(8))).unwrap_or(u32::MAX);
                #[allow(clippy::cast_possible_truncation)]
                let port_u8 = port as u8;
                return Err(LibTpuError::OpticalSerdesTrainingTimeout(Box::new(
                    crate::error::OpticalSerdesTrainingDetail {
                        chip_id,
                        port_id: port_u8,
                        pcs_status_csr: last_raw,
                        fec_uncorrectable_count: fec_uncorr,
                        timeout_ms,
                    },
                )));
            };
            locked_ports.push(ok_pcs);
        }
        Ok(locked_ports)
    }

    /// Polls live `IciLinkHealthFlags` (`FEC_SYMBOL_WARN`, `UNCORRECTABLE_CRC_FAULT`, missing `PCS_ALIGN_LOCKED`, `CREDIT_STALL_FAULT`),
    ///
    /// executes `DeadlockFreeIciRouter` BFS fault-bypass routing updates, synthesizes a `Stepwatch`-compatible [`crate::proto::AllCoreStateSummariesProto`] stall summary (`libtpu.sdk.diagnostics.read_stall_summaries`), and emits a [`crate::proto::DeviceDebugEventProto`] (`MegascaleErrorDigestEvent`) when faults or stalls occur.
    ///
    /// # Arguments
    ///
    /// * `router` - Mutable [`DeadlockFreeIciRouter`] updated with live port telemetry.
    /// * `local_coord` - 3D [`ChipCoordinates`] of the polled local chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if uncorrectable optical link faults isolate `local_coord` or
    /// re-programming BAR2 ICI switch CSRs fails.
    pub fn handle_ici_link_fault_and_emit_diagnostics(
        &self,
        router: &mut DeadlockFreeIciRouter,
        local_coord: ChipCoordinates,
    ) -> LibTpuResult<IciFaultDiagnosisReport> {
        let samples = self.poll_ici_link_health_and_reroute(router, local_coord)?;
        let degraded_ports: Vec<&IciPortHealthTelemetry> = samples
            .iter()
            .filter(|s| {
                !s.health_flags
                    .contains(IciLinkHealthFlags::PCS_ALIGN_LOCKED)
                    || s.health_flags.intersects(
                        IciLinkHealthFlags::FEC_SYMBOL_WARN
                            | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT
                            | IciLinkHealthFlags::CREDIT_STALL_FAULT,
                    )
                    || s.credit_stall_cycles > 0
            })
            .collect();

        let mut core_states = BTreeMap::new();
        let status_msg = if degraded_ports.is_empty() {
            String::from("NOMINAL: all optical ICI ports locked with zero credit stalls")
        } else {
            let summary_parts: Vec<String> = degraded_ports
                .iter()
                .map(|p| {
                    format!(
                        "port={} flags={:#x} fec_err={} credit_stalls={}",
                        p.port_id.0,
                        p.health_flags.bits(),
                        p.fec_symbol_errors,
                        p.credit_stall_cycles
                    )
                })
                .collect();
            format!(
                "ICI_DEGRADED ({}): {}",
                local_coord,
                summary_parts.join("; ")
            )
        };
        core_states.insert(
            0,
            crate::proto::CoreStallSummaryProto {
                core_id: Some(crate::proto::TelemetryCoreIdentifierProto {
                    global_core_id: Some(0),
                    chip_id: Some(i32::try_from(local_coord.x).unwrap_or(0)),
                    core_on_chip: None,
                }),
                xdb_server_running: Some(false),
                error_message: Some(status_msg.clone()),
                ..crate::proto::CoreStallSummaryProto::default()
            },
        );
        let stall_summary = crate::proto::AllCoreStateSummariesProto {
            core_states,
            artifact_metadata: Some(crate::proto::StallArtifactMetadataProto {
                harvest_start_time_unix_micros: Some(1_762_600_000_000_000),
                harvest_end_time_unix_micros: Some(1_762_600_000_000_500),
                hostname: Some(format!("tpu-chip-{local_coord}")),
                ..crate::proto::StallArtifactMetadataProto::default()
            }),
        };

        let megascale_error_digest = if degraded_ports.is_empty() {
            None
        } else {
            let evt = crate::runtime_state::build_megascale_error_digest_event_with_cause(
                "OPTICAL_ICI_LINK_DEGRADED",
                &status_msg,
            );
            let _ = self
                .runtime_state
                .trigger_debug_callbacks(14, &status_msg, None);
            Some(evt)
        };

        Ok(IciFaultDiagnosisReport {
            newly_faulted_links: degraded_ports.len(),
            samples,
            stall_summary,
            megascale_error_digest,
        })
    }

    /// Emits and stages a generation-specific [`IciOpticalRdmaRingProgram`] (`PufferfishOpticalDmaDescriptor` / `AsyncDmaSlot`) executing direct HBM-to-HBM RDMA collective
    ///
    /// transfers across optical ICI ports (`+X, -X, +Y, -Y, +Z, -Z`) synchronized via hardware `SyncFlag` barriers.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Local executing [`DeviceId`].
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `collective_kind` - [`IciHardwareCollectiveKind`] (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `CollectivePermute`, `RaggedAllToAll`).
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    /// * `local_rank` - Zero-based rank of `device_id` in `rank_coords`.
    /// * `rank_coords` - Ordered [`ChipCoordinates`] of all participating ranks.
    /// * `payload_bytes` - Per-rank HBM tensor byte length transferred over optical ICI.
    /// * `base_sync_flag` - Starting hardware [`SyncFlagIndex`] barrier counter.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if collective program synthesis or persistent HBM `IMEM` staging fails.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_optical_ici_collective_rdma(
        &self,
        device_id: DeviceId,
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        payload_bytes: u64,
        base_sync_flag: SyncFlagIndex,
    ) -> LibTpuResult<IciOpticalRdmaRingProgram> {
        let prog = {
            let r = IciCollectiveEngine::emit_optical_rdma_collective_program(
                router,
                collective_kind,
                reduction_op,
                local_rank,
                rank_coords,
                base_sync_flag,
            );
            r?
        };
        let stage_res = self.stage_persistent_program_region(
            device_id,
            DeviceAddress(HBM_IMEM_TENSORCORE_BASE),
            HBM_IMEM_TENSORCORE_BASE,
            &prog.encoded_imem,
        );
        let _ = stage_res?;
        self.write_bar0_csr(
            BAR0_CSR_SYNC_FLAG_BASE,
            u64::from(prog.completion_sync_flag.0),
        );
        self.runtime_state
            .record_collective("ici_optical_rdma_ring", payload_bytes);
        Ok(prog)
    }

    /// Executes a pipelined `N - 1` `ReduceScatter` + `N - 1` `AllGather` HBM-to-HBM `AsyncDmaSlot` peer-IOVA (`dma-buf` / `VFIO` P2P) ICI collective ring on `device_id`,
    ///
    /// synchronizing remote `BAR0_CSR_SYNC_FLAG_BASE` (`RemoteSyncFlagTarget`) completion barriers.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Local logical [`DeviceId`].
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU combiner [`CollectiveReductionOp`].
    /// * `ring_epoch` - Monotonic [`crate::types::IciRingEpochId`].
    /// * `local_rank` - Zero-based rank of `device_id` inside `rank_coords`.
    /// * `rank_coords` - Ordered 3D [`ChipCoordinates`] of all participating chips.
    /// * `peer_base_iovas` - Per-rank peer HBM / `dma-buf` base IOVAs.
    /// * `payload_bytes` - Per-rank tensor byte size.
    /// * `base_sync_flag` - Base [`SyncFlagIndex`] barrier counter.
    /// * `sync_deadline_expired` - Simulated or observed remote `SyncFlag` deadline expiration flag.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IciHardwareRingCollectiveError`] on sync-flag timeout or DMA ring fault.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_hardware_ici_ring_collective(
        &self,
        device_id: DeviceId,
        router: &DeadlockFreeIciRouter,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: crate::types::IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        payload_bytes: u64,
        base_sync_flag: SyncFlagIndex,
        sync_deadline_expired: bool,
    ) -> LibTpuResult<crate::distributed::IciHardwareRingSchedule> {
        let tc_status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let dma_fault = tc_status
            & (TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits()
                | TensorCoreStatusFlags::POISONED.bits());
        let sched = IciCollectiveEngine::build_hardware_ring_schedule(
            router,
            collective_kind,
            reduction_op,
            ring_epoch,
            local_rank,
            rank_coords,
            peer_base_iovas,
            payload_bytes,
            base_sync_flag,
            dma_fault,
            sync_deadline_expired,
        )?;
        let stage_res = self.stage_persistent_program_region(
            device_id,
            DeviceAddress(HBM_IMEM_TENSORCORE_BASE),
            HBM_IMEM_TENSORCORE_BASE,
            &sched.rdma_program.encoded_imem,
        );
        let _ = stage_res?;
        self.write_bar0_csr(
            BAR0_CSR_SYNC_FLAG_BASE,
            u64::from(sched.rdma_program.completion_sync_flag.0),
        );
        self.runtime_state
            .record_collective("ici_hw_async_dma_ring", payload_bytes);
        Ok(sched)
    }

    /// Stages and triggers a `K_chunks`-pipelined `MXU0..3` contraction <-> BAR2 `AsyncDmaSlot` ICI collective ring overlap schedule on `device_id`,
    ///
    /// ringing per-chunk `BAR0_CSR_SYNC_FLAG_BASE` doorbells so `>= 85%` of ICI collective latency hides behind subsequent `MXU` panels.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `router` - Active [`DeadlockFreeIciRouter`].
    /// * `granularity` - [`crate::types::ComputeCollectiveOverlapGranularity`] mode.
    /// * `collective_kind` - Target [`IciHardwareCollectiveKind`].
    /// * `reduction_op` - VPU collective combiner (`Sum`, `Product`, `Min`, `Max`).
    /// * `ring_epoch` - Monotonic [`crate::types::IciRingEpochId`].
    /// * `local_rank` - Local rank ordinal (`0..rank_coords.len()`).
    /// * `rank_coords` - Ordered ring [`ChipCoordinates`].
    /// * `peer_base_iovas` - Per-rank base HBM / `dma-buf` IOVAs.
    /// * `contraction_rows_m` - Total contraction output rows `M` (`>= 1`).
    /// * `payload_bytes` - Total collective payload bytes (`>= 4`).
    /// * `base_sync_flag` - Starting [`SyncFlagIndex`].
    /// * `chunk_timeout_index` - Optional 0-based chunk index simulating a hardware ring timeout.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if schedule generation or persistent `IMEM` staging fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_pipelined_mxu_ici_collective_overlap(
        &self,
        device_id: DeviceId,
        router: &DeadlockFreeIciRouter,
        granularity: crate::types::ComputeCollectiveOverlapGranularity,
        collective_kind: IciHardwareCollectiveKind,
        reduction_op: CollectiveReductionOp,
        ring_epoch: crate::types::IciRingEpochId,
        local_rank: usize,
        rank_coords: &[ChipCoordinates],
        peer_base_iovas: &[u64],
        contraction_rows_m: usize,
        payload_bytes: u64,
        base_sync_flag: SyncFlagIndex,
        chunk_timeout_index: Option<u32>,
    ) -> LibTpuResult<crate::distributed::PipelinedComputeCollectiveSchedule> {
        let sched = IciCollectiveEngine::schedule_pipelined_compute_collective_overlap(
            router,
            granularity,
            collective_kind,
            reduction_op,
            ring_epoch,
            local_rank,
            rank_coords,
            peer_base_iovas,
            contraction_rows_m,
            payload_bytes,
            base_sync_flag,
            chunk_timeout_index,
        )?;
        let mut combined_imem = Vec::new();
        for ch in &sched.chunks {
            combined_imem.extend_from_slice(&ch.ring_schedule.rdma_program.encoded_imem);
            self.write_bar0_csr(
                BAR0_CSR_SYNC_FLAG_BASE,
                u64::from(ch.ring_schedule.rdma_program.completion_sync_flag.0),
            );
        }
        let stage_res = self.stage_persistent_program_region(
            device_id,
            DeviceAddress(HBM_IMEM_TENSORCORE_BASE),
            HBM_IMEM_TENSORCORE_BASE,
            &combined_imem,
        );
        let _ = stage_res?;
        self.runtime_state
            .record_collective("ici_pipelined_mxu_async_dma_overlap", payload_bytes);
        Ok(sched)
    }

    /// Executes gated opt-in or `--xla_tpu_hw_dispatch=auto` physical TPU ASIC `TensorCore` / DMA submission.
    ///
    /// Caches relocated `IMEM` and `CMEM` bundles in [`HugepageStagingPool`] mapped once via IOMMU
    /// and awaits `tc0_vwait_sync_flag_state_csr` using hybrid short spin (`<= 50 us`) + OS `poll()`
    /// sleep with bounded `timeout_ms` deadline.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `program` - Compiled VLIW program to dispatch.
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    /// * `timeout_ms` - Maximum completion poll duration in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareTimeout`] if the ASIC sequencer is not ready or stalls past
    /// `timeout_ms`, or [`LibTpuError`] if buffer validation, DMA staging, or hardware fault decoding fails.
    pub fn submit_physical_asic_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
        timeout_ms: u64,
    ) -> LibTpuResult<()> {
        self.validate_asic_dispatch_buffers(device_id, inputs, outputs)?;
        if let (Some(dma_arc), Some(eng_arc)) = (
            self.physical_chip_dma_session(device_id),
            self.continuation_engine(device_id),
        ) {
            let generation = self.topology.generation;
            let prog_hash64 = compute_program_resident_hash64(program);
            let enc_key = (generation as u8, prog_hash64);
            let cached_enc = self.encoded_program_cache.lock().get(&enc_key).cloned();
            let encoded = if let Some(entry) = cached_enc {
                entry
            } else {
                let slot_seq = NEXT_RESIDENT_IMEM_SLOT.fetch_add(1, Ordering::Relaxed);
                let slot_off = (u64::from(slot_seq % 508) + 1) * 0x1000;
                let imem_slot_iova = HBM_IMEM_TENSORCORE_BASE + slot_off;
                let silicon_art = program.encode_physical_silicon_imem(generation)?;
                let sc_bitstream = self.encode_sparse_core_bitstream_for_program(program);
                let entry = Arc::new(CachedEncodedDeviceProgram {
                    imem_slot_iova,
                    gen_bitstream: silicon_art.imem_bytes,
                    cmem_rodata: silicon_art.cmem_bytes,
                    sc_bitstream,
                    scratch_hbm_bytes: silicon_art.scratch_hbm_bytes,
                    scratch_slot_offsets: silicon_art.scratch_slot_offsets,
                });
                self.encoded_program_cache
                    .lock()
                    .insert(enc_key, Arc::clone(&entry));
                entry
            };
            let core_u8 = self
                .topology
                .devices
                .iter()
                .find(|d| d.device_id == device_id)
                .map_or(0_u8, |d| u8::try_from(d.core_on_chip.0).unwrap_or(0));
            let scratch_alloc = if encoded.scratch_hbm_bytes > 0 {
                Some(self.allocate_device_memory(
                    device_id,
                    MemoryKind::DeviceHbm,
                    ByteSize(encoded.scratch_hbm_bytes),
                )?)
            } else {
                None
            };
            let mut param_addrs: smallvec::SmallVec<[u64; 16]> = outputs
                .first()
                .into_iter()
                .chain(inputs.iter())
                .chain(outputs.iter().skip(1))
                .map(|a| a.0)
                .collect();
            if let Some(scratch_base) = scratch_alloc {
                for &off in &encoded.scratch_slot_offsets {
                    param_addrs.push(scratch_base.0.saturating_add(off));
                }
            }
            let exec_res = {
                let mut dma = dma_arc.lock();
                let mut eng = eng_arc.lock();
                eng.execute_cached_or_upload_program(
                    &mut dma,
                    core_u8,
                    prog_hash64,
                    &encoded.gen_bitstream,
                    &encoded.cmem_rodata,
                    &param_addrs,
                    std::time::Duration::from_millis(timeout_ms.max(1)),
                )
            };
            if let Some(scratch_base) = scratch_alloc {
                let _ = self.deallocate_device_memory(device_id, scratch_base);
            }
            let (_, _, receipt) = exec_res?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let flops = program.cost_analysis.flops.max(0.0) as u64;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let bytes_accessed = program.cost_analysis.bytes_accessed.max(0.0) as u64;
            self.runtime_state.record_execution(
                device_id,
                crate::types::CoreIndex(core_u8),
                !encoded.sc_bitstream.is_empty(),
                &program.name,
                receipt.run_id,
                u64::from(receipt.observed_completion_sync & 0x3FFF_FFFF),
                flops,
                bytes_accessed,
            );
            return Ok(());
        }
        let _ = self.preload_physical_asic_executable(device_id, program, inputs, outputs)?;

        let readiness = self.probe_physical_hardware_readiness(device_id);
        let target_sync = u64::try_from(program.instruction_bundles.len())
            .unwrap_or(1)
            .max(1);
        let bar2_ap = self
            .chip_handles
            .lock()
            .get(&device_id)
            .and_then(|h| h.bar2_aperture)
            .or_else(|| *self.bar2_aperture.lock());
        if let (true, Some(ap2)) = (readiness.sequencer_ready, bar2_ap) {
            let sc_mask = self
                .persistent_asic_programs
                .lock()
                .get(&device_id)
                .map_or(0_u8, |st| st.sc_subcore_mask);
            if sc_mask != 0 {
                self.write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, u64::from(sc_mask));
                self.runtime_state
                    .record_sparsecore_dispatch(sc_mask, target_sync.saturating_mul(4));
            }
            self.ring_and_poll_bar2_tensorcore(ap2, device_id, program, target_sync, timeout_ms)
        } else {
            Err(LibTpuError::HardwareTimeout {
                device_id: device_id.0,
                timeout_ms: timeout_ms.max(1),
                pc_csr: readiness.tc0_pc,
                run_status_csr: readiness.tc0_run_status,
                vwait_sync_csr: readiness.tc0_vwait_sync,
                diagnostic: format!(
                    "TensorCore sequencer handshake not active (bar2_status={:?}); safely aborted before doorbell",
                    readiness.bar2_status
                ),
            })
        }
    }

    /// Returns `true` when `execute_program` should route `device_id` through [`Self::submit_physical_asic_program`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn should_use_physical_hw_dispatch(&self, device_id: DeviceId) -> bool {
        match self.hw_dispatch_mode {
            crate::config::HardwareDispatchMode::ForceEnable => true,
            crate::config::HardwareDispatchMode::ForceDisable => self.hw_dispatch_enabled,
            crate::config::HardwareDispatchMode::Auto => {
                if self.sequencer_ready_devices.lock().contains(&device_id) {
                    true
                } else if self.syscalls.is_real_posix_kernel_driver() {
                    false
                } else {
                    self.probe_physical_hardware_readiness(device_id)
                        .sequencer_ready
                }
            }
        }
    }

    /// Submits a zero-copy host-to-HBM (`is_h2d == true`) or HBM-to-host (`is_h2d == false`) 64-byte [`HardwareDmaCommandDescriptor`] through `self.doorbell_rings`
    ///
    /// (`BAR0_CSR_HBM_DMA_RING_TAIL` / `HEAD`) with `Ordering::Release` and `Ordering::Acquire` memory fences.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `host_vaddr` - Host-pinned DMA virtual address.
    /// * `hbm_address` - Target or source HBM [`DeviceAddress`].
    /// * `size_bytes` - Transfer byte length.
    /// * `is_h2d` - `true` for `PJRT_Client_BufferFromHostBuffer`, `false` for `PJRT_Buffer_ToHostBuffer`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is unknown, the descriptor ring is full, or BAR2 dispatch faults.
    pub fn submit_zero_copy_dma_ring_transfer(
        &self,
        device_id: DeviceId,
        host_vaddr: u64,
        hbm_address: DeviceAddress,
        size_bytes: usize,
        is_h2d: bool,
    ) -> LibTpuResult<u64> {
        let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        let encoded_hbm = encode_device_hbm_iova(device_id, hbm_address.0);
        let (opcode, src_iova, dst_iova) = if is_h2d {
            (1_u8, host_vaddr, encoded_hbm)
        } else {
            (2_u8, encoded_hbm, host_vaddr)
        };
        let pkt = HardwareDmaCommandDescriptor::new_with_flags(
            opcode,
            0,
            0,
            seq,
            src_iova,
            dst_iova,
            size_bytes as u64,
            0,
            0,
            seq,
        );
        let new_tail = {
            let mut rings = self.doorbell_rings.lock();
            let Some(ring) = rings.get_mut(&device_id) else {
                drop(rings);
                return Err(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                });
            };
            let res = ring.submit_zero_copy_packet(device_id.0, pkt);
            drop(rings);
            res?
        };
        self.write_bar0_csr(BAR0_CSR_HBM_DMA_RING_TAIL, new_tail);
        let _ = self.dispatch_hardware_ring_packet(&pkt)?;
        self.doorbell_rings
            .lock()
            .get_mut(&device_id)
            .into_iter()
            .for_each(|ring| {
                let _ = ring.complete_zero_copy_packets();
            });
        self.write_bar0_csr(BAR0_CSR_HBM_DMA_RING_HEAD, new_tail);
        Ok(new_tail)
    }

    /// Registers a multi-gigabyte (`4 GiB`–`192 GiB`) LLM weight tensor into `device_id`'s [`GasketTwoLevelPageTable`] (`ExtendedTwoLevel` L0/L1 page directory),
    ///
    /// issuing `GASKET_IOCTL_MAP_DMABUF` when `dmabuf_fd` is provided or `GASKET_IOCTL_MAP_BUFFER` / `VFIO_IOMMU_MAP_DMA_IOCTL` for host-pinned hugepages.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `iova` - Target 64-bit HBM [`DeviceAddress`] (`up to 192 GiB`).
    /// * `host_vaddr` - Host-pinned virtual address (`0` when pure `dma-buf`).
    /// * `size_bytes` - Tensor byte size (`4 GiB`–`192 GiB`).
    /// * `dmabuf_fd` - Optional zero-copy `dma-buf` file descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `device_id` is unknown or the kernel mapping `ioctl` fails.
    pub fn register_large_llm_weight_tensor(
        &self,
        device_id: DeviceId,
        iova: DeviceAddress,
        host_vaddr: u64,
        size_bytes: u64,
        dmabuf_fd: Option<i32>,
    ) -> LibTpuResult<GasketPageTableEntry> {
        let target_fd = self.chip_fd_for_device(device_id);
        let target_mode = self.chip_mode_for_device(device_id);
        let dev_iova = self.kernel_iommu_device_iova(device_id, iova.0);
        if let Some(fd) = dmabuf_fd {
            self.import_dmabuf_fd(fd, dev_iova)?;
            self.dmabuf_registry.lock().insert(DmaBufPeerRecord {
                dmabuf_fd: fd,
                device_id,
                device_iova: iova,
                size_bytes: size_bytes.max(4096),
                is_exported: false,
            });
        } else {
            match target_mode {
                KernelDriverMode::Gasket => {
                    let mut req = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: size_bytes.max(4096),
                        host_address: host_vaddr,
                        device_address: dev_iova,
                    };
                    self.syscalls
                        .ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut req)?;
                }
                KernelDriverMode::Vfio => {
                    let mut req = VfioDmaMapIoctl {
                        argsz: 32,
                        flags: 0x3,
                        vaddr: host_vaddr,
                        iova: dev_iova,
                        size: size_bytes.max(4096),
                    };
                    self.syscalls
                        .ioctl_pod(target_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)?;
                }
            }
        }
        let mut pts = self.page_tables.lock();
        let Some(pt) = pts.get_mut(&device_id) else {
            drop(pts);
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        };
        let entry = pt.register_large_weight_tensor(iova.0, host_vaddr, size_bytes, dmabuf_fd);
        drop(pts);
        Ok(entry)
    }

    /// Executes an un-elided bare-metal `SC0..SC3` COO/CSR sort-and-dedup silicon queue step on
    /// `device_id` overlapped with `dense_tc_overlap` (`Phase 4` / `TODO_PLAN.md` §7.1).
    ///
    /// Programs `BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE`, `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE`, and
    /// `BAR0_CSR_SPARSECORE_RUN_CONTROL`, mutates `(table, slot0, slot1, slot2)` in-place across
    /// any of the `19` `SparseCore` optimizer schedules, and polls `BAR0_CSR_SYNC_FLAG_BASE` up to
    /// `spec.timeout_us` (returning [`LibTpuError::SparseCoreSiliconQueueTimeout`] on deadline expiration).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `spec` - [`crate::compiler::sparsecore::OverlappedSparseCoreStepSpec`] batch & optimizer descriptor.
    /// * `simulate_queue_hang` - Test/diagnostic override forcing `SyncFlag` poll timeout when `true`.
    /// * `dense_tc_overlap` - Callback executing `TC0`/`TC1` dense `MXU` work concurrently.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is out of range, or
    /// [`LibTpuError::SparseCoreSiliconQueueTimeout`] / [`LibTpuError::SparseCoreCooDmaQueueError`]
    /// if queue validation or completion fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_bare_metal_sparsecore_silicon_queue<F>(
        &self,
        device_id: DeviceId,
        spec: &crate::compiler::sparsecore::OverlappedSparseCoreStepSpec<'_>,
        simulate_queue_hang: bool,
        dense_tc_overlap: F,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<crate::compiler::sparsecore::SparseCoreSiliconExecutionReport>
    where
        F: FnOnce() -> LibTpuResult<()>,
    {
        let mut cb_opt = Some(dense_tc_overlap);
        self.execute_bare_metal_sparsecore_silicon_queue_dyn(
            device_id,
            spec,
            simulate_queue_hang,
            &mut || cb_opt.take().map_or(Ok(()), |cb| cb()),
            table,
            slot0,
            slot1,
            slot2,
        )
    }

    /// Type-erased implementation of [`Self::execute_bare_metal_sparsecore_silicon_queue`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `spec` - [`crate::compiler::sparsecore::OverlappedSparseCoreStepSpec`] descriptor.
    /// * `simulate_queue_hang` - Diagnostic flag forcing `SyncFlag` poll timeout when `true`.
    /// * `dense_tc_overlap` - Dynamic `TC0`/`TC1` dense `MXU` overlap callback.
    /// * `table` - Mutable `[table_rows * embedding_dim]` donated HBM embedding table.
    /// * `slot0` - Mutable primary optimizer state buffer.
    /// * `slot1` - Mutable secondary optimizer state buffer.
    /// * `slot2` - Mutable tertiary optimizer state buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_bare_metal_sparsecore_silicon_queue_dyn(
        &self,
        device_id: DeviceId,
        spec: &crate::compiler::sparsecore::OverlappedSparseCoreStepSpec<'_>,
        simulate_queue_hang: bool,
        dense_tc_overlap: &mut dyn FnMut() -> LibTpuResult<()>,
        table: &mut [f32],
        slot0: &mut [f32],
        slot1: &mut [f32],
        slot2: &mut [f32],
    ) -> LibTpuResult<crate::compiler::sparsecore::SparseCoreSiliconExecutionReport> {
        if (device_id.0 as usize) >= self.topology.devices.len() {
            return Err(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            });
        }
        let mut port = LinuxHalSparseCoreSiliconPort {
            hal: self,
            device_id,
            simulate_queue_hang,
        };
        let executor = crate::compiler::sparsecore::SparseCoreSiliconQueueExecutor::new(
            self.topology.generation,
            device_id.0,
        );
        executor.execute_overlapped_silicon_step(
            &mut port,
            spec,
            dense_tc_overlap,
            table,
            slot0,
            slot1,
            slot2,
        )
    }
}
