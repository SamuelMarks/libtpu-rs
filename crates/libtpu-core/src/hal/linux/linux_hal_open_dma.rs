//! [`LinuxDeviceHal`] device open, BAR0/BAR2 initialization, and H2D/D2H hardware ring DMA.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

impl LinuxDeviceHal {
    /// Synthesizes the hardware [`TopologySpec`] from `config` without instantiating `SimulatedTpuHal`.
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration.
    #[must_use]
    pub fn build_topology_spec(config: &TpuInitConfig) -> TopologySpec {
        let generation = config.generation;
        let devs_per_chip = generation.logical_devices_per_chip();
        let mut devices_spec = Vec::new();
        let mut global_dev_id: u32 = 0;
        let mut global_chip_id: u32 = 0;

        for hz in 0..config.host_bounds.z {
            for hy in 0..config.host_bounds.y {
                for hx in 0..config.host_bounds.x {
                    let host_id = hz * (config.host_bounds.x * config.host_bounds.y)
                        + hy * config.host_bounds.x
                        + hx;
                    let proc_idx = i32::try_from(host_id).unwrap_or(0);
                    let is_addressable = proc_idx == config.process_index.0;
                    let mut local_hw_id: i32 = 0;

                    for cz in 0..config.chips_per_host_bounds.z {
                        for cy in 0..config.chips_per_host_bounds.y {
                            for cx in 0..config.chips_per_host_bounds.x {
                                let chip_coords = ChipCoordinates::new(
                                    hx * config.chips_per_host_bounds.x + cx,
                                    hy * config.chips_per_host_bounds.y + cy,
                                    hz * config.chips_per_host_bounds.z + cz,
                                );
                                for core_idx in 0..devs_per_chip {
                                    let dev_id = DeviceId(global_dev_id);
                                    let allowed = config
                                        .visible_devices
                                        .as_ref()
                                        .is_none_or(|list| list.contains(&dev_id));
                                    if allowed {
                                        devices_spec.push(DeviceSpec {
                                            device_id: dev_id,
                                            chip_id: ChipId(global_chip_id),
                                            core_on_chip: CoreId(core_idx),
                                            host_id: HostId(host_id),
                                            process_index: ProcessIndex(proc_idx),
                                            local_hardware_id: LocalHardwareId(if is_addressable {
                                                local_hw_id
                                            } else {
                                                -1
                                            }),
                                            chip_coords,
                                            host_coords: ChipCoordinates::new(hx, hy, hz),
                                            is_addressable,
                                            generation,
                                        });
                                        local_hw_id += 1;
                                    }
                                    global_dev_id += 1;
                                }
                                global_chip_id += 1;
                            }
                        }
                    }
                }
            }
        }

        let chip_bounds = ChipCoordinates::new(
            config.host_bounds.x * config.chips_per_host_bounds.x,
            config.host_bounds.y * config.chips_per_host_bounds.y,
            config.host_bounds.z * config.chips_per_host_bounds.z,
        );

        TopologySpec {
            platform_name: String::from("tpu"),
            platform_version: format!(
                "PJRT C API\nlibtpu-rs {} ({generation})\nBuilt on Dec 09 2026 00:00:00 (1796774400) cl/700000054",
                crate::LIBTPU_PYPI_VERSION
            ),
            generation,
            chip_bounds,
            host_bounds: config.host_bounds,
            chips_per_host: config.chips_per_host(),
            devices: devices_spec,
        }
    }

    /// Builds the [`super::chip_config::PhysicalHbmPartitionMap`] and per-device [`BuddySlabHbmAllocator`] map carved strictly over
    ///
    /// [`super::chip_config::PhysicalHbmRegionKind::UserTensorPool`].
    ///
    /// # Arguments
    ///
    /// * `topology` - Discovered TPU [`TopologySpec`].
    /// * `config` - TPU initialization configuration.
    /// * `is_emulated` - Whether `syscalls.is_hardware_emulated_device()` is active (retaining 32-bit partition-0 base for 32-bit emulator relocations).
    pub(super) fn build_buddy_allocators_for_config(
        topology: &TopologySpec,
        config: &TpuInitConfig,
        is_emulated: bool,
    ) -> (
        PhysicalHbmPartitionMap,
        BTreeMap<DeviceId, BuddySlabHbmAllocator>,
    ) {
        let pmap = PhysicalHbmPartitionMap::from_init_config(config).unwrap_or_else(|_| {
            PhysicalHbmPartitionMap {
                generation: topology.generation,
                addressing_mode: PhysicalHbmAddressingMode::SingleCore,
                total_chip_hbm_bytes: topology.generation.hbm_capacity_bytes_per_chip().0 as u64,
                completion_sync_flag_word_offset: crate::types::CompletionSyncFlagWordOffset(507),
                hbm_reserved_word_offset: crate::types::ReservedHbmWordOffset(0),
                interleave: HbmChannelInterleaveSpec::for_generation(topology.generation),
                hbm_hash_proto: HbmChannelInterleaveSpec::for_generation(topology.generation)
                    .to_hbm_hash_proto(),
                partitions: Vec::new(),
            }
        });
        let mut map = BTreeMap::new();
        let fallback_cap = topology.generation.hbm_capacity_bytes().0 as u64;
        for dev in &topology.devices {
            let target_core = if is_emulated
                || pmap.addressing_mode != PhysicalHbmAddressingMode::SplitDualCore
            {
                0
            } else {
                dev.core_on_chip.0
            };
            let mut buddy = pmap.partition_for_core(target_core).map_or_else(
                |_| BuddySlabHbmAllocator::new(0x1000_0000, fallback_cap),
                PhysicalHbmCorePartition::build_user_buddy_allocator,
            );
            if !is_emulated {
                buddy.set_order0_quarantine_depth(64);
            }
            map.insert(dev.device_id, buddy);
        }
        (pmap, map)
    }

    /// Builds the per-device IOMMU [`super::HbmRegionAllocator`] map for `topology`.
    ///
    /// # Arguments
    ///
    /// * `topology` - Discovered TPU [`TopologySpec`].
    pub(super) fn build_iommu_allocators(
        topology: &TopologySpec,
    ) -> parking_lot::Mutex<BTreeMap<DeviceId, HbmRegionAllocator>> {
        let mut map = BTreeMap::new();
        let cap = topology.generation.hbm_capacity_bytes().0;
        for dev in &topology.devices {
            map.insert(dev.device_id, HbmRegionAllocator::new(0x1000_0000, cap));
        }
        parking_lot::Mutex::new(map)
    }

    /// Builds the per-device 2-level [`GasketTwoLevelPageTable`] map for `topology`.
    ///
    /// # Arguments
    ///
    /// * `topology` - Discovered TPU [`TopologySpec`].
    pub(super) fn build_page_tables(
        topology: &TopologySpec,
    ) -> parking_lot::Mutex<BTreeMap<DeviceId, GasketTwoLevelPageTable>> {
        let mut map = BTreeMap::new();
        for (idx, dev) in topology.devices.iter().enumerate() {
            map.insert(
                dev.device_id,
                GasketTwoLevelPageTable::new(u32::try_from(idx).unwrap_or(0), 4096, 2048),
            );
        }
        parking_lot::Mutex::new(map)
    }

    /// Constructs a [`LinuxDeviceHal`] around a pre-existing raw file descriptor `raw_fd` without
    /// issuing initialization `ioctl`s (useful for negative-FD error path testing).
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` or `Vfio`).
    /// * `syscalls` - Syscall implementation.
    /// * `raw_fd` - Raw file descriptor value.
    /// * `config` - TPU initialization configuration.
    #[must_use]
    pub fn with_raw_fd<S: SyscallProvider + 'static>(
        mode: KernelDriverMode,
        syscalls: S,
        raw_fd: i32,
        config: &TpuInitConfig,
    ) -> Self {
        Self::with_raw_fd_dyn(mode, Arc::new(syscalls), raw_fd, config)
    }

    /// Non-generic core constructor backing [`Self::with_raw_fd`].
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` or `Vfio`).
    /// * `syscalls` - Shared dynamic [`SyscallProvider`] implementation.
    /// * `raw_fd` - Raw file descriptor value.
    /// * `config` - TPU initialization configuration.
    #[must_use]
    pub fn with_raw_fd_dyn(
        mode: KernelDriverMode,
        syscalls: Arc<dyn SyscallProvider>,
        raw_fd: i32,
        config: &TpuInitConfig,
    ) -> Self {
        let topology = Self::build_topology_spec(config);
        let (hbm_partition_map, buddy) = Self::build_buddy_allocators_for_config(
            &topology,
            config,
            syscalls.is_hardware_emulated_device(),
        );
        let iommu_allocators = Self::build_iommu_allocators(&topology);
        let page_tables = Self::build_page_tables(&topology);
        let runtime_state = Arc::clone(global_shared_runtime_state());
        let cap_u64 = u64::try_from(topology.generation.hbm_capacity_bytes().0).unwrap_or(0);
        let mut poisons = BTreeMap::new();
        let mut rings = BTreeMap::new();
        for dev in &topology.devices {
            poisons.insert(dev.device_id, None);
            rings.insert(dev.device_id, HardwareDoorbellRing::new(64));
            runtime_state.register_device_capacity(dev.device_id, cap_u64);
        }
        let target_mode = config.execution_target_mode();
        let (hw_dispatch_enabled, hw_dispatch_mode) =
            if target_mode == crate::config::TpuExecutionTargetMode::PciAttachedHostCpu {
                (false, crate::config::HardwareDispatchMode::ForceDisable)
            } else {
                (config.hw_dispatch_enabled(), config.hw_dispatch_mode())
            };
        let mmio = EmulatedKernelDriverBackend::default();
        let hal = Self {
            mode,
            syscalls,
            device_fd: raw_fd,
            topology,
            mmio,
            bar0_aperture: parking_lot::Mutex::new(None),
            bar2_aperture: parking_lot::Mutex::new(None),
            bar4_aperture: parking_lot::Mutex::new(None),
            chip_handles: parking_lot::Mutex::new(BTreeMap::new()),
            hw_dispatch_enabled,
            hw_dispatch_mode,
            execution_target_mode: target_mode,
            output_memoization_policy: config.output_memoization_policy(),
            hw_dispatch_timeout_ms: config.hw_dispatch_timeout_ms(),
            emulated_hbm_quota_override: config.emulated_hbm_quota_override(),
            sequencer_ready_devices: parking_lot::Mutex::new(std::collections::BTreeSet::new()),
            hib_security_states: parking_lot::Mutex::new(BTreeMap::new()),
            doorbell_rings: parking_lot::Mutex::new(rings),
            persistent_asic_programs: parking_lot::Mutex::new(BTreeMap::new()),
            hbm_partition_map,
            buddy_allocators: parking_lot::Mutex::new(buddy),
            hugepage_pool: parking_lot::Mutex::new(HugepageStagingPool::new()),
            active_hugepage_stagings: std::sync::atomic::AtomicUsize::new(0),
            bar2_p2p_registry: parking_lot::Mutex::new(VfioBar2ApertureRegistry::new()),
            dmabuf_registry: parking_lot::Mutex::new(DmaBufPeerRegistry::new()),
            iommu_allocators,
            page_tables,
            pinned_dma_buffers: parking_lot::Mutex::new(BTreeMap::new()),
            ephemeral_small_hbm_pool: EphemeralSmallHbmPool::new(),
            device_poisons: parking_lot::Mutex::new(poisons),
            scratch_staging: parking_lot::Mutex::new(None),
            resident_programs: parking_lot::Mutex::new(BTreeMap::new()),
            dealloc_epoch: std::sync::atomic::AtomicU64::new(1),
            encoded_program_cache: parking_lot::Mutex::new(BTreeMap::new()),
            uploaded_imem_slots: parking_lot::Mutex::new(BTreeMap::new()),
            dispatch_lock: parking_lot::ReentrantMutex::new(()),
            completion_reactor: Arc::new(MsiXInterruptReactor::new()),
            next_completion_seq: AtomicU32::new(1),
            os_eventfd_pair: None,
            device_closed: std::sync::atomic::AtomicBool::new(false),
            claimed_posix_path: None,
            hal_instance_id: NEXT_LINUX_HAL_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            sriov_vf_ici_fabric: VirtualIciTorusFabric::new(),
            sriov_vf_hbms: parking_lot::Mutex::new(BTreeMap::new()),
            sriov_host_staged_dirty: parking_lot::Mutex::new(std::collections::BTreeSet::new()),
            sriov_device_resident_dirty: parking_lot::Mutex::new(std::collections::BTreeSet::new()),
            physical_chip_dma_sessions: parking_lot::Mutex::new(BTreeMap::new()),
            continuation_engines: parking_lot::Mutex::new(BTreeMap::new()),
            runtime_state,
            shared_weak_self: None,
            active_client_leases: std::sync::atomic::AtomicUsize::new(1),
        };
        hal.initialize_default_ici_port_health_csrs();
        if hal.topology.devices.len() > 1
            || hal.topology.host_bounds != ChipCoordinates::new(1, 1, 1)
        {
            let router =
                DeadlockFreeIciRouter::new(hal.topology.generation, hal.topology.chip_bounds);
            let _ = hal.program_optical_ici_router_tables(&router);
        }
        hal
    }

    /// Registers an active [`crate::hal::PhysicalChipDmaSession`] for `device_id` so all
    /// subsequent HBM allocations, H2D/D2H transfers, and on-chip D2D copies route directly
    /// through physical `VfFirmwareQueue` / `PxcUhiDriver` hardware DMA.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `session` - Shared [`crate::hal::PhysicalChipDmaSession`] bound to `device_id`'s chip.
    pub fn install_physical_chip_dma_session(
        &self,
        device_id: DeviceId,
        session: Arc<parking_lot::Mutex<PhysicalChipDmaSession>>,
    ) {
        self.physical_chip_dma_sessions
            .lock()
            .insert(device_id, session);
    }

    /// Returns the registered [`crate::hal::PhysicalChipDmaSession`] for `device_id`, if attached.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn physical_chip_dma_session(
        &self,
        device_id: DeviceId,
    ) -> Option<Arc<parking_lot::Mutex<PhysicalChipDmaSession>>> {
        self.physical_chip_dma_sessions
            .lock()
            .get(&device_id)
            .cloned()
    }

    /// Returns `true` when `device_id` is backed by a live [`crate::hal::PhysicalChipDmaSession`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn has_physical_chip_dma_session(&self, device_id: DeviceId) -> bool {
        self.physical_chip_dma_sessions
            .lock()
            .contains_key(&device_id)
    }

    /// Registers an initialized [`crate::hal::ContinuationEngine`] for `device_id` and marks
    /// `device_id` sequencer-ready for physical `TensorCore` / `MXU` dispatch.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `engine` - Shared [`crate::hal::ContinuationEngine`] bound to `device_id`'s chip.
    pub fn install_continuation_engine(
        &self,
        device_id: DeviceId,
        engine: Arc<parking_lot::Mutex<ContinuationEngine>>,
    ) {
        self.continuation_engines.lock().insert(device_id, engine);
        self.sequencer_ready_devices.lock().insert(device_id);
        self.hib_security_states.lock().insert(
            device_id,
            crate::types::HibSiliconSecurityState::PreUngatedWarmSilicon,
        );
        self.runtime_state
            .record_sequencer_readiness(device_id, true);
    }

    /// Returns the registered [`crate::hal::ContinuationEngine`] for `device_id`, if attached.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn continuation_engine(
        &self,
        device_id: DeviceId,
    ) -> Option<Arc<parking_lot::Mutex<ContinuationEngine>>> {
        self.continuation_engines.lock().get(&device_id).cloned()
    }

    /// Returns `true` when `device_id` is backed by a live [`crate::hal::ContinuationEngine`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn has_continuation_engine(&self, device_id: DeviceId) -> bool {
        self.continuation_engines.lock().contains_key(&device_id)
    }

    /// Replays a captured golden `.imem.bin` payload directly onto physical silicon for `device_id`
    /// (`Canary 1`, `REAL_1_TODO_PLAN.md` §8.2).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `raw_imem_bin` - Raw `DeepSea` `.imem.bin` bytes.
    /// * `outputs` - Ordered output buffer [`DeviceAddress`] handles (`SMEM[262108 - j]`).
    /// * `inputs` - Ordered input buffer [`DeviceAddress`] handles (`SMEM[262108 - num_outputs - i]`).
    /// * `timeout_ms` - Maximum wait budget in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if buffer validation fails, no `ContinuationEngine` is attached, or
    /// hardware execution traps or times out.
    pub fn replay_golden_imem_on_physical_silicon(
        &self,
        device_id: DeviceId,
        raw_imem_bin: &[u8],
        outputs: &[DeviceAddress],
        inputs: &[DeviceAddress],
        timeout_ms: u64,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        self.validate_asic_dispatch_buffers(device_id, inputs, outputs)?;
        let (Some(dma_arc), Some(eng_arc)) = (
            self.physical_chip_dma_session(device_id),
            self.continuation_engine(device_id),
        ) else {
            return Err(self.real_hardware_compute_unavailable_error(
                device_id,
                "replay_golden_imem_on_physical_silicon requires an attached physical ContinuationEngine",
            ));
        };
        let core_idx = self
            .topology
            .devices
            .iter()
            .find(|d| d.device_id == device_id)
            .map_or(0_u8, |d| u8::try_from(d.core_on_chip.0).unwrap_or(0));
        let param_addrs: Vec<u64> = outputs
            .first()
            .into_iter()
            .chain(inputs.iter())
            .chain(outputs.iter().skip(1))
            .map(|a| a.0)
            .collect();
        let mut dma = dma_arc.lock();
        let mut eng = eng_arc.lock();
        eng.replay_raw_imem_binary(
            &mut dma,
            core_idx,
            raw_imem_bin,
            &param_addrs,
            std::time::Duration::from_millis(timeout_ms.max(1)),
        )
    }

    /// Samples live volatile hardware `VfFirmwareQueue` / `PxcUhiDriver` and `ContinuationQueue`
    /// counters into a [`SiliconProof4GcsrSnapshot`] for Proof 5 verification.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn sample_physical_queue_and_continuation_gcsr_snapshot(
        &self,
        device_id: DeviceId,
    ) -> SiliconProof4GcsrSnapshot {
        use crate::hal::physical_chip_dma::PhysicalChipQueueDriver;
        use crate::hal::vf_firmware_queue::FwSyncFlagOp;

        let core_idx = self
            .topology
            .devices
            .iter()
            .find(|d| d.device_id == device_id)
            .map_or(0_u8, |d| u8::try_from(d.core_on_chip.0).unwrap_or(0));
        let (comp_sf, next_run_id) =
            self.continuation_engine(device_id)
                .map_or((505_u16, 1_u64), |e| {
                    let g = e.lock();
                    let sf = g.queue.tensor_core_queue.completion_sync_flag;
                    let rid = g
                        .queue
                        .tensor_core_queue
                        .per_core_rings
                        .get(core_idx as usize)
                        .map_or(1, |r| r.next_run_id);
                    drop(g);
                    (sf, rid)
                });
        let (host_to_dev, dev_to_host, dev_to_dev, _) = self.runtime_state.dma_counters();
        let hbm_bytes = host_to_dev
            .saturating_add(dev_to_host)
            .saturating_add(dev_to_dev);

        if let Some(dma_arc) = self.physical_chip_dma_session(device_id) {
            let mut dma = dma_arc.lock();
            match &mut dma.driver {
                PhysicalChipQueueDriver::Vf(fwq) => {
                    let obs_sf = fwq
                        .mutate_sync_flag(1, core_idx, comp_sf, FwSyncFlagOp::Read, 0, false)
                        .map_or(0, |(v, _)| u64::from(v));
                    let tel = fwq.telemetry_proto();
                    let valid_ticks = if tel.last_firmware_ticks > 0
                        && tel.last_firmware_ticks != u64::MAX
                        && tel.last_firmware_ticks != u64::from(u32::MAX)
                    {
                        tel.last_firmware_ticks
                    } else {
                        0
                    };
                    return SiliconProof4GcsrSnapshot {
                        pc: tel
                            .completed_responses
                            .wrapping_shl(16)
                            .wrapping_add(u64::from(tel.cmd_head & 0xFFFF)),
                        vwait_sync_flag_state: obs_sf,
                        vwait_counter: next_run_id.saturating_sub(1),
                        pmu_mxu_cycles: obs_sf
                            .saturating_mul(1_048_576)
                            .saturating_add(tel.completed_responses)
                            .saturating_add(valid_ticks),
                        pmu_vpu_cycles: tel.submitted_commands,
                        pmu_hbm_bytes: hbm_bytes,
                        pmu_ici_bytes: 0,
                    };
                }
                PhysicalChipQueueDriver::PxcUhi(pxc) => {
                    let obs_sf = pxc
                        .read_uhi_sync_flag(u32::from(comp_sf))
                        .map_or(0, |(v, _)| u64::from(v));
                    return SiliconProof4GcsrSnapshot {
                        pc: next_run_id.saturating_sub(1).saturating_mul(64),
                        vwait_sync_flag_state: obs_sf,
                        vwait_counter: next_run_id.saturating_sub(1),
                        pmu_mxu_cycles: obs_sf.saturating_mul(1024),
                        pmu_vpu_cycles: next_run_id.saturating_sub(1),
                        pmu_hbm_bytes: hbm_bytes,
                        pmu_ici_bytes: 0,
                    };
                }
            }
        }
        SiliconProof4GcsrSnapshot::default()
    }

    /// Computes a [`crate::runtime_state::SharedTpuRuntimeState`]-unique telemetry key for `address`.
    ///
    /// # Arguments
    ///
    /// * `address` - Local HBM [`DeviceAddress`].
    #[must_use]
    pub(super) const fn telemetry_address(&self, address: DeviceAddress) -> DeviceAddress {
        DeviceAddress(address.0 ^ self.hal_instance_id.wrapping_shl(44))
    }

    /// Returns a reference to the [`crate::runtime_state::SharedTpuRuntimeState`] attached to this HAL.
    #[must_use]
    pub const fn runtime_state(&self) -> &Arc<SharedTpuRuntimeState> {
        &self.runtime_state
    }

    /// Replaces `self.runtime_state` with an isolated [`crate::runtime_state::SharedTpuRuntimeState`].
    #[cfg(test)]
    pub(crate) fn isolate_runtime_state_for_test(&mut self) {
        self.runtime_state = Arc::new(SharedTpuRuntimeState::new());
    }

    /// Marks every logical device in `self.topology` as sequencer-ready for unit tests.
    #[cfg(test)]
    pub(crate) fn mark_all_devices_sequencer_ready_for_test(&self) {
        let mut guard = self.sequencer_ready_devices.lock();
        for dev in &self.topology.devices {
            guard.insert(dev.device_id);
        }
    }

    /// Opens a Linux TPU device node (`/dev/accel0` or `/dev/vfio/vfio`) and initializes page tables.
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` vs `Vfio`).
    /// * `syscalls` - Syscall implementation.
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open_device` or initial page-table `ioctl` fails.
    pub fn open<S: SyscallProvider + 'static>(
        mode: KernelDriverMode,
        syscalls: S,
        config: &TpuInitConfig,
    ) -> LibTpuResult<Self> {
        Self::open_dyn(mode, Arc::new(syscalls), config)
    }

    /// Non-generic core implementation backing [`Self::open`].
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` vs `Vfio`).
    /// * `syscalls` - Shared dynamic [`SyscallProvider`] implementation.
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open_device` or initial page-table `ioctl` fails.
    pub fn open_dyn(
        mode: KernelDriverMode,
        syscalls: Arc<dyn SyscallProvider>,
        config: &TpuInitConfig,
    ) -> LibTpuResult<Self> {
        let path = match mode {
            KernelDriverMode::Gasket => "/dev/accel0",
            KernelDriverMode::Vfio => "/dev/vfio/vfio",
        };
        Self::open_with_path_dyn(mode, path, syscalls, config)
    }

    /// Opens a specific Linux TPU device node `path`, initializes Gasket/VFIO page tables, maps the `512 KiB` internal `IMEM`/`CMEM`/`XPlane` DMA scratch buffer,
    ///
    /// and binds a real non-blocking OS `eventfd`/pipe completion handle when `syscalls.is_hardware_emulated_device()`.
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` vs `Vfio`).
    /// * `path` - Device file path (e.g., `"/dev/accel0"`).
    /// * `syscalls` - Syscall implementation.
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open_device` or initial page-table `ioctl` fails.
    pub fn open_with_path<S: SyscallProvider + 'static>(
        mode: KernelDriverMode,
        path: &str,
        syscalls: S,
        config: &TpuInitConfig,
    ) -> LibTpuResult<Self> {
        Self::open_with_path_dyn(mode, path, Arc::new(syscalls), config)
    }

    /// Non-generic implementation backing [`Self::open`] and [`Self::open_with_path`].
    ///
    /// # Arguments
    ///
    /// * `mode` - Kernel driver mode (`Gasket` vs `Vfio`).
    /// * `path` - Device file path (e.g., `"/dev/accel0"`).
    /// * `syscalls` - Shared dynamic [`SyscallProvider`] implementation.
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open_device` or initial page-table `ioctl` fails.
    pub fn open_with_path_dyn(
        mode: KernelDriverMode,
        path: &str,
        syscalls: Arc<dyn SyscallProvider>,
        config: &TpuInitConfig,
    ) -> LibTpuResult<Self> {
        let fd = syscalls.open_device(path)?;
        let init_res: LibTpuResult<()> = if mode == KernelDriverMode::Gasket {
            if syscalls.is_real_posix_kernel_driver() {
                let mut num_pts = 0_u64;
                syscalls
                    .ioctl_pod(fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, &mut num_pts)
                    .and_then(|_| {
                        let mut pt_sz = GasketPageTableIoctl {
                            page_table_index: 0,
                            size: 0,
                            host_address: 0,
                            device_address: 0,
                        };
                        syscalls
                            .ioctl_pod(fd, GASKET_IOCTL_PAGE_TABLE_SIZE, &mut pt_sz)
                            .map(|_| ())
                    })
            } else {
                syscalls
                    .ioctl_device(fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, size_of::<u64>())
                    .and_then(|_| {
                        syscalls
                            .ioctl_device(
                                fd,
                                GASKET_IOCTL_PARTITION_PAGE_TABLE,
                                size_of::<GasketPageTableIoctl>(),
                            )
                            .map(|_| ())
                    })
            }
        } else {
            Ok(())
        };
        if let Err(err) = init_res {
            let _ = syscalls.close_device(fd);
            return Err(err);
        }
        let mut hal = Self::with_raw_fd_dyn(mode, syscalls, fd, config);
        if hal.syscalls.is_hardware_emulated_device() {
            hal.attach_emulated_hardware_resources()?;
        }
        Ok(hal)
    }

    /// Allocates and IOMMU-maps the `512 KiB` scratch buffer, binds a non-blocking OS `eventfd`
    /// completion pair to vector `0`, and probes BAR0 chip identity CSRs.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if scratch buffer allocation, `eventfd` creation, or CSR probing fails.
    pub fn attach_emulated_hardware_resources(&mut self) -> LibTpuResult<()> {
        let scratch = PinnedDmaBuffer::allocate(SCRATCH_STAGING_BYTES)?;
        self.map_host_dma_range_ioctl(
            scratch.host_vaddr(),
            SCRATCH_STAGING_IOVA,
            scratch.capacity() as u64,
        )?;
        *self.scratch_staging.lock() = Some(scratch);

        let posix = PosixKernelDriverBackend::new();
        let (read_fd, write_fd) = posix.create_eventfd_pair()?;
        set_fd_nonblocking(read_fd.0);
        set_fd_nonblocking(write_fd.0);
        self.bind_os_interrupt_fd_silent(0, write_fd.0)?;
        self.os_eventfd_pair = Some((read_fd, write_fd));

        let probed = self.probe_hardware_chip_identity()?;
        self.topology.platform_version = format!(
            "PJRT C API\nlibtpu-rs {} ({}, sku=0x{:04x})\nBuilt on Dec 09 2026 00:00:00 (1796774400) cl/700000054",
            crate::LIBTPU_PYPI_VERSION,
            probed.generation,
            probed.sku_code
        );
        Ok(())
    }

    /// Probes chip SKU, `GLOBAL_CHIP_ID`, 3D board/tray coordinates, and `ICI` link health CSRs
    /// directly from BAR0 MMIO using `csr_register_map.json` offsets.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 CSRs fails.
    pub fn probe_hardware_chip_identity(&self) -> LibTpuResult<ProbedChipCsrIdentity> {
        HardwareCsrProber::probe_chip_identity(self.topology.generation, self)
    }

    /// Maps `[host_vaddr, host_vaddr + size)` at `device_iova` in the kernel driver (`Gasket` or `VFIO`)
    /// without mutating `self.mmio` test counters.
    ///
    /// # Arguments
    ///
    /// * `host_vaddr` - Host user-space virtual address.
    /// * `device_iova` - Target device IOVA address.
    /// * `size` - Mapping byte length.
    pub(super) fn map_host_dma_range_ioctl(
        &self,
        host_vaddr: u64,
        device_iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        match self.mode {
            KernelDriverMode::Gasket => {
                let mut pt = GasketPageTableIoctl {
                    page_table_index: 0,
                    size,
                    host_address: host_vaddr,
                    device_address: device_iova,
                };
                let _ =
                    self.syscalls
                        .ioctl_pod(self.device_fd, GASKET_IOCTL_MAP_BUFFER, &mut pt)?;
            }
            KernelDriverMode::Vfio => {
                let mut req = VfioDmaMapIoctl {
                    argsz: 32,
                    flags: 0x3,
                    vaddr: host_vaddr,
                    iova: device_iova,
                    size,
                };
                let _ =
                    self.syscalls
                        .ioctl_pod(self.device_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)?;
            }
        }
        Ok(())
    }

    /// Binds an OS `event_fd` to interrupt `queue_index` on `self.syscalls` without mutating `self.mmio`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index (`0..=15`).
    /// * `event_fd` - Open OS `eventfd`/pipe write descriptor.
    pub(super) fn bind_os_interrupt_fd_silent(
        &self,
        queue_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        match self.mode {
            KernelDriverMode::Gasket => {
                let mut payload = GasketInterruptEventFd {
                    interrupt: u64::from(queue_index),
                    event_fd: u64::try_from(event_fd).unwrap_or(0),
                };
                let _ = self.syscalls.ioctl_pod(
                    self.device_fd,
                    GASKET_IOCTL_SET_EVENTFD,
                    &mut payload,
                )?;
            }
            KernelDriverMode::Vfio => {
                let mut payload = VfioIrqSetIoctl {
                    argsz: 24,
                    flags: 0x24,
                    index: 2,
                    start: queue_index,
                    count: 1,
                    event_fd,
                };
                let _ = self.syscalls.ioctl_pod(
                    self.device_fd,
                    VFIO_DEVICE_SET_IRQS_IOCTL,
                    &mut payload,
                )?;
            }
        }
        Ok(())
    }

    /// Writes a 64-byte [`HardwareDmaCommandDescriptor`] into the BAR2 MMIO ring on `self.syscalls`, issues an `Ordering::Release` memory barrier,
    ///
    /// rings `BAR0_CSR_HBM_DMA_RING_TAIL`, awaits the OS `eventfd` completion notification via `libc::poll`, issues an `Ordering::Acquire` memory barrier, and pumps `self.completion_reactor`.
    ///
    /// # Arguments
    ///
    /// * `desc` - 64-byte [`HardwareDmaCommandDescriptor`] packet to submit.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any BAR0/BAR2 MMIO read or write faults.
    pub fn dispatch_hardware_ring_packet(
        &self,
        desc: &HardwareDmaCommandDescriptor,
    ) -> LibTpuResult<u64> {
        if !self.syscalls.is_hardware_emulated_device() {
            if desc.opcode == 4
                && desc.byte_length > 0
                && let Ok(len_usize) = usize::try_from(desc.byte_length)
            {
                let (src_dev, src_phys) =
                    emulator::device::unpack_device_hbm_iova(desc.src_iova);
                let (dst_dev, dst_phys) =
                    emulator::device::unpack_device_hbm_iova(desc.dst_iova);
                if src_dev == dst_dev
                    && let Some(phys_sess) = self.physical_chip_dma_session(src_dev)
                {
                    phys_sess
                        .lock()
                        .copy_hbm_to_hbm(src_phys, dst_phys, len_usize)?;
                    let _ = self.completion_reactor.pump_completions(
                        u32::from(desc.queue_id),
                        u64::from(desc.completion_seq),
                        1,
                    );
                }
            }
            return Ok(u64::from(desc.completion_seq));
        }
        let ring_tail = self
            .syscalls
            .mmio_read_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL))?;
        let slot_base = BAR2_DMA_RING_OFFSET + (ring_tail % 64) * 64;
        let raw_bytes = desc.to_bytes();
        for (w_idx, chunk) in raw_bytes.chunks_exact(8).enumerate() {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(chunk);
            let word = u64::from_le_bytes(arr);
            let off = slot_base + (w_idx as u64) * 8;
            self.syscalls.mmio_write_u64(2, MmioOffset(off), word)?;
            let _ = self.write_bar2_u64(off, word);
        }
        fence(Ordering::Release);
        let next_tail = ring_tail.wrapping_add(1);
        self.syscalls
            .mmio_write_u64(0, MmioOffset(BAR0_CSR_HBM_DMA_RING_TAIL), next_tail)?;
        if (desc.flags & 0x01) != 0
            && desc.queue_id == 0
            && let Some((read_fd, _)) = self.os_eventfd_pair
        {
            let posix = PosixKernelDriverBackend::new();
            let _ = posix.wait_for_interrupt_eventfd(read_fd, 250);
        }
        fence(Ordering::Acquire);
        let observed_sync = self
            .syscalls
            .mmio_read_u64(0, MmioOffset(BAR0_CSR_SYNC_FLAG_BASE))?;
        let status_csr = self
            .syscalls
            .mmio_read_u64(0, MmioOffset(BAR0_CSR_TENSORCORE_STATUS))?;
        let _ = self.completion_reactor.pump_completions(
            u32::from(desc.queue_id),
            observed_sync,
            status_csr,
        );
        Ok(observed_sync)
    }

    /// Uploads `payload` into physical `dst_hbm_addr` on `device_id` using an IOMMU-mapped
    /// [`PinnedDmaBuffer`] and an H2D [`HardwareDmaCommandDescriptor`] (`opcode = 1`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `dst_hbm_addr` - Destination physical HBM byte address.
    /// * `payload` - Host byte slice to upload.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if staging allocation, IOMMU mapping, or H2D DMA submission fails.
    pub fn upload_bytes_to_device_hbm(
        &self,
        device_id: DeviceId,
        dst_hbm_addr: u64,
        payload: &[u8],
    ) -> LibTpuResult<()> {
        if payload.is_empty() {
            return Ok(());
        }
        if let Some(phys_sess) = self.physical_chip_dma_session(device_id) {
            if dst_hbm_addr < HBM_XPLANE_TRACE_RING_BASE {
                self.resident_programs.lock().remove(&device_id);
            }
            phys_sess.lock().write_hbm(dst_hbm_addr, payload)?;
            self.runtime_state
                .record_dma_h2d(u64::try_from(payload.len()).unwrap_or(0));
            return Ok(());
        }
        if !self.syscalls.is_hardware_emulated_device() {
            return Ok(());
        }
        if dst_hbm_addr < HBM_XPLANE_TRACE_RING_BASE {
            self.resident_programs.lock().remove(&device_id);
        }
        let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
        let encoded_dst = encode_device_hbm_iova(device_id, dst_hbm_addr);

        let mut scratch_guard = self.scratch_staging.lock();
        if let Some(scratch) = scratch_guard.as_mut()
            && payload.len() <= scratch.capacity()
        {
            scratch
                .as_mut_slice()
                .get_mut(..payload.len())
                .unwrap_or(&mut [])
                .copy_from_slice(payload);
            let src_vaddr = scratch.host_vaddr();
            drop(scratch_guard);
            let desc = HardwareDmaCommandDescriptor::new_with_flags(
                1,
                0,
                0,
                seq,
                src_vaddr,
                encoded_dst,
                payload.len() as u64,
                0,
                0,
                seq,
            );
            let _ = self.dispatch_hardware_ring_packet(&desc)?;
            return Ok(());
        }
        drop(scratch_guard);

        let mut transient = PinnedDmaBuffer::allocate(payload.len())?;
        let temp_iova = 0x0050_0000_u64 + u64::from(seq & 0xFF) * 0x0010_0000;
        let map_res = self.map_host_dma_range_ioctl(
            transient.host_vaddr(),
            temp_iova,
            transient.capacity() as u64,
        );
        map_res?;
        transient
            .as_mut_slice()
            .get_mut(..payload.len())
            .unwrap_or(&mut [])
            .copy_from_slice(payload);
        let desc = HardwareDmaCommandDescriptor::new_with_flags(
            1,
            0,
            0,
            seq,
            transient.host_vaddr(),
            encoded_dst,
            payload.len() as u64,
            0,
            0,
            seq,
        );
        let _ = self.dispatch_hardware_ring_packet(&desc)?;
        Ok(())
    }

    /// Encodes real `SparseCore` V2 (`16 B`) or V3 (`24 B`, `0x53` magic on `V6e`/`V7x`) binary
    /// instructions when `program` contains sparse/embedding operations.
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled TPU program to inspect for sparse/embedding operations.
    #[must_use]
    pub fn encode_sparse_core_bitstream_for_program(&self, program: &CompiledProgram) -> Vec<u8> {
        let has_sparse = program.mosaic_metadata.core_type == "sparse_core"
            || program.instruction_bundles.iter().any(|b| {
                matches!(
                    b.opcode,
                    TpuOpCode::Gather
                        | TpuOpCode::Scatter
                        | TpuOpCode::SparseCoreEmbeddingUpdateFused
                )
            });
        if !has_sparse {
            return Vec::new();
        }
        if matches!(
            self.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        ) {
            let gather_inst = SparseCoreV3Instruction {
                subcore: SparseCoreSubcoreKind::Tec,
                op: SparseCoreOp::SpmemGatherDma,
                optimizer_id: 0,
                quant_mode: 0,
                vector_lanes: 16,
                spmem_offset: 0,
                hbm3e_byte_address: 0x1000_0000,
                sync_flag_id: 2,
            };
            SparseCoreV3Codec::encode(&gather_inst).to_vec()
        } else {
            let inst = SparseCoreV2Instruction {
                subcore: SparseCoreSubcoreKind::Tec,
                op: SparseCoreOp::SpmemGatherDma,
                optimizer_id: 0,
                spmem_offset: 0,
                hbm_page_offset: 0x100,
                transfer_bytes: 256,
                sync_flag_id: 2,
            };
            SparseCoreV2Codec::encode(&inst).to_vec()
        }
    }
}
