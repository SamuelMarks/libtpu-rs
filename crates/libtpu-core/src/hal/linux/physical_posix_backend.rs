//! [`PhysicalSiliconDriverSession`], [`PhysicalPosixHardwareBackend`], and fallible HAL constructors.
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Active kernel driver family backing [`PhysicalPosixHardwareBackend`].
#[derive(Debug)]
pub enum PhysicalSiliconDriverSession {
    /// Linux `VFIO` (`0x3B`) multi-chip driver (`v5e`, `v5p`, `v6e`, `v7x`).
    Vfio(VfioMultiChipDriver),
    /// Linux `Gasket` (`0xDC`) multi-chip driver (`v2`, `v3`, `v4`).
    Gasket(GasketMultiChipDriver),
}

impl PhysicalSiliconDriverSession {
    /// Tears down all owned hardware sessions across every attached TPU chip.
    pub fn teardown_all(&self) {
        match self {
            Self::Vfio(v) => v.teardown_all(),
            Self::Gasket(g) => g.teardown_all(),
        }
    }
}

/// Pure-hardware [`SyscallProvider`] talking **exclusively** to the Linux `VFIO` (`0x3B`) or
/// `Gasket` (`0xDC`) kernel driver and physical `PCIe` BAR MMIO apertures.
///
/// Contains **zero** [`VirtualVfioGasketDevice`] fields, **zero** [`super::SparseHbmStore`]
/// host-RAM HBM backing, and **zero** host-CPU [`super::GemmWorkerPool`] fallback, and reports
/// `is_hardware_emulated_device() == false` and `is_real_posix_kernel_driver() == true`.
#[derive(Debug)]
pub struct PhysicalPosixHardwareBackend {
    /// Underlying OS kernel syscall provider.
    pub(super) posix: Arc<dyn SyscallProvider>,
    /// Multi-chip `VFIO` or `Gasket` hardware session.
    pub driver: PhysicalSiliconDriverSession,
    /// Per-chip MMIO transports ([`super::syscall::PhysicalMmioTransport`] or [`super::syscall::GoldenTraceReplayMmioTransport`]).
    pub(super) mmio_transports: Vec<Arc<dyn SiliconMmioTransport>>,
    /// Primary chip file descriptor exposed to [`LinuxDeviceHal`].
    pub primary_fd: i32,
    /// Kernel driver family (`Vfio` or `Gasket`).
    pub mode: KernelDriverMode,
    /// Tracks whether explicit teardown has already been executed.
    pub(super) closed: std::sync::atomic::AtomicBool,
}

impl PhysicalPosixHardwareBackend {
    /// Constructs a pure-hardware [`PhysicalPosixHardwareBackend`] from an initialized
    /// [`super::iommu::VfioMultiChipDriver`].
    ///
    /// # Arguments
    ///
    /// * `posix` - Underlying OS [`SyscallProvider`].
    /// * `vfio` - Attached [`super::iommu::VfioMultiChipDriver`] with `>= 1` chips.
    #[must_use]
    pub fn from_vfio_driver(posix: Arc<dyn SyscallProvider>, vfio: VfioMultiChipDriver) -> Self {
        let primary_fd = vfio.chips.first().map_or(-1, |c| c.device_fd.as_raw_fd());
        let mmio_transports: Vec<Arc<dyn SiliconMmioTransport>> = vfio
            .chips
            .iter()
            .map(|c| Arc::new(c.physical_mmio_transport()) as Arc<dyn SiliconMmioTransport>)
            .collect();
        Self {
            posix,
            driver: PhysicalSiliconDriverSession::Vfio(vfio),
            mmio_transports,
            primary_fd,
            mode: KernelDriverMode::Vfio,
            closed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Constructs a pure-hardware [`PhysicalPosixHardwareBackend`] from an initialized
    /// [`GasketMultiChipDriver`].
    ///
    /// # Arguments
    ///
    /// * `posix` - Underlying OS [`SyscallProvider`].
    /// * `gasket` - Attached [`GasketMultiChipDriver`] with `>= 1` chips.
    #[must_use]
    pub fn from_gasket_driver(
        posix: Arc<dyn SyscallProvider>,
        gasket: GasketMultiChipDriver,
    ) -> Self {
        let primary_fd = gasket.chips.first().map_or(-1, |c| c.accel_fd.as_raw_fd());
        let mmio_transports: Vec<Arc<dyn SiliconMmioTransport>> = gasket
            .chips
            .iter()
            .map(|c| Arc::new(c.physical_mmio_transport()) as Arc<dyn SiliconMmioTransport>)
            .collect();
        Self {
            posix,
            driver: PhysicalSiliconDriverSession::Gasket(gasket),
            mmio_transports,
            primary_fd,
            mode: KernelDriverMode::Gasket,
            closed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Replaces chip `chip_index`'s MMIO transport (e.g.
    ///
    /// installing [`super::syscall::GoldenTraceReplayMmioTransport`] for deterministic Phase 0 Cloud TPU golden trace replay verification).
    ///
    /// # Arguments
    ///
    /// * `chip_index` - Zero-based chip index (`0..mmio_transports.len()`).
    /// * `transport` - Custom [`super::syscall::SiliconMmioTransport`] implementation.
    pub fn set_chip_mmio_transport(
        &mut self,
        chip_index: usize,
        transport: Arc<dyn SiliconMmioTransport>,
    ) {
        if let Some(slot) = self.mmio_transports.get_mut(chip_index) {
            *slot = transport;
        }
    }

    /// Returns the number of physical TPU chips managed by this backend.
    #[must_use]
    pub fn chip_count(&self) -> usize {
        self.mmio_transports.len()
    }

    /// Executes [`super::pcie::PhysicalChipBringUpSequencer`] across all attached physical chips in
    /// ascending chip ordinal order.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `megacore_enabled` - Whether unified Megacore / Megachip crossbar mode is active.
    /// * `host_mode` - [`super::pcie::PhysicalBringUpHostMode`] (`ColdResetBareMetal` or `CloudVmAutoDetect`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any attached chip fails HIB, PLL, clock-island, or GCSR bring-up.
    pub fn bring_up_all_chips(
        &self,
        generation: TpuGeneration,
        megacore_enabled: bool,
        host_mode: PhysicalBringUpHostMode,
    ) -> LibTpuResult<Vec<PhysicalChipBringUpReport>> {
        let mut reports = Vec::with_capacity(self.mmio_transports.len());
        for (chip_idx, transport) in self.mmio_transports.iter().enumerate() {
            let primary_dev = match &self.driver {
                PhysicalSiliconDriverSession::Vfio(vfio) => vfio
                    .chips
                    .get(chip_idx)
                    .and_then(|c| c.device_ids.first().copied())
                    .unwrap_or_else(|| DeviceId(u32::try_from(chip_idx).unwrap_or(0))),
                PhysicalSiliconDriverSession::Gasket(gasket) => gasket
                    .chips
                    .get(chip_idx)
                    .and_then(|c| c.device_ids.first().copied())
                    .unwrap_or_else(|| DeviceId(u32::try_from(chip_idx).unwrap_or(0))),
            };
            let mut cfg = PhysicalChipBringUpConfig::for_chip(primary_dev, generation, self.mode);
            cfg.megacore_enabled = megacore_enabled;
            cfg.host_mode = host_mode;
            let rep = PhysicalChipBringUpSequencer::new(cfg).bring_up_chip(transport.as_ref())?;
            reports.push(rep);
        }
        Ok(reports)
    }

    /// Builds `(Vec<DeviceId>, PhysicalChipHandle)` entries for `populate_chip_handle_map`.
    #[must_use]
    pub fn build_physical_chip_handles(&self) -> Vec<(Vec<DeviceId>, PhysicalChipHandle)> {
        match &self.driver {
            PhysicalSiliconDriverSession::Vfio(vfio) => vfio
                .chips
                .iter()
                .map(|c| {
                    let dev0 = c.device_ids.first().copied().unwrap_or(DeviceId(0));
                    (
                        c.device_ids.clone(),
                        PhysicalChipHandle {
                            device_id: dev0,
                            fd: crate::types::FileDescriptor(c.device_fd.as_raw_fd()),
                            mode: KernelDriverMode::Vfio,
                            bar0_aperture: Some(c.bar0_aperture),
                            bar2_aperture: c.bar2_aperture,
                            bar4_aperture: c.bar4_aperture,
                            bar0_phys_addr: 0,
                            bar2_phys_addr: 0,
                            bar4_phys_addr: 0,
                            numa_node: 0,
                            iommu_group: c.iommu_group_id,
                            claimed_path: format!("/dev/vfio/{}", c.iommu_group_id),
                        },
                    )
                })
                .collect(),
            PhysicalSiliconDriverSession::Gasket(gasket) => gasket
                .chips
                .iter()
                .map(|c| {
                    let dev0 = c.device_ids.first().copied().unwrap_or(DeviceId(0));
                    (
                        c.device_ids.clone(),
                        PhysicalChipHandle {
                            device_id: dev0,
                            fd: crate::types::FileDescriptor(c.accel_fd.as_raw_fd()),
                            mode: KernelDriverMode::Gasket,
                            bar0_aperture: Some(c.bar0_aperture),
                            bar2_aperture: Some(c.bar2_aperture),
                            bar4_aperture: None,
                            bar0_phys_addr: 0,
                            bar2_phys_addr: 0,
                            bar4_phys_addr: 0,
                            numa_node: 0,
                            iommu_group: c.chip_ordinal,
                            claimed_path: c.accel_path.clone(),
                        },
                    )
                })
                .collect(),
        }
    }

    /// Attaches per-chip [`super::iommu::PhysicalHibDmaEngine`] instances across all discovered physical chips (`VFIO` container IOMMU or `Gasket` `/dev/accel*` IOMMU) bound
    ///
    /// to each chip's NUMA socket (`chip_numa_nodes`) and partitioned according to `init_config`.
    ///
    /// # Arguments
    ///
    /// * `init_config` - Runtime [`TpuInitConfig`] (`TPU_PREMAPPED_BUFFER_SIZE`, `PARTITION_COUNT`, `TRANSFER_THRESHOLD_BYTES`).
    /// * `chip_numa_nodes` - Per-chip host NUMA node IDs (`-1` when unspecified).
    /// * `reactor` - Shared [`MsiXInterruptReactor`] resolving `PJRT_Event_OnReady` callbacks.
    /// * `ring_mmio_doorbell_enabled` - Whether direct BAR0 HIB PF doorbell CSR writes are unmasked.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if HBM partitioning or IOMMU staging arena pinning fails on any chip.
    pub fn attach_hib_dma_engines(
        &self,
        init_config: &TpuInitConfig,
        chip_numa_nodes: &[i32],
        reactor: &Arc<MsiXInterruptReactor>,
        ring_mmio_doorbell_enabled: bool,
    ) -> LibTpuResult<(PhysicalHbmPartitionMap, Vec<PhysicalHibDmaEngine>)> {
        let pmap = PhysicalHbmPartitionMap::from_init_config(init_config)?;
        let part0 = pmap.partition_for_core(0)?.clone();
        let chip_descriptors: Vec<(DeviceId, i32, Option<MappedBarAperture>)> = match &self.driver {
            PhysicalSiliconDriverSession::Vfio(vfio) => vfio
                .chips
                .iter()
                .enumerate()
                .map(|(idx, chip)| {
                    let d = chip
                        .device_ids
                        .first()
                        .copied()
                        .unwrap_or_else(|| DeviceId(u32::try_from(idx).unwrap_or(0)));
                    (d, chip.container_fd.as_raw_fd(), chip.bar2_aperture)
                })
                .collect(),
            PhysicalSiliconDriverSession::Gasket(gasket) => gasket
                .chips
                .iter()
                .enumerate()
                .map(|(idx, chip)| {
                    let d = chip
                        .device_ids
                        .first()
                        .copied()
                        .unwrap_or_else(|| DeviceId(u32::try_from(idx).unwrap_or(0)));
                    (d, chip.accel_fd.as_raw_fd(), None)
                })
                .collect(),
        };
        let mut engines = Vec::with_capacity(self.mmio_transports.len());
        for (chip_idx, (transport, (dev_id, iommu_fd, direct_ap))) in self
            .mmio_transports
            .iter()
            .zip(chip_descriptors)
            .enumerate()
        {
            let numa_node = chip_numa_nodes.get(chip_idx).copied().unwrap_or(-1);
            let mut st_cfg = HibDmaStagingConfig::from_init_config(
                init_config,
                dev_id,
                self.mode,
                iommu_fd,
                numa_node,
            );
            st_cfg.ring_mmio_doorbell_enabled = ring_mmio_doorbell_enabled;
            let engine = PhysicalHibDmaEngine::attach(
                Arc::clone(&self.posix),
                Arc::clone(transport),
                Arc::clone(reactor),
                st_cfg,
                part0.clone(),
                direct_ap,
            )?;
            engines.push(engine);
        }
        Ok((pmap, engines))
    }

    /// Constructs a [`super::physical_dispatcher::PhysicalLinuxSiliconExecutionPort`] binding chip `chip_idx`'s MMIO transport, kernel FD,
    ///
    /// [`super::iommu::PhysicalHibDmaEngine`], and [`MsiXInterruptReactor`] (§10.2 & §10.3).
    ///
    /// # Arguments
    ///
    /// * `chip_idx` - Zero-based chip index (`0..self.chip_count()`).
    /// * `dma_engine` - Mutable per-chip [`super::iommu::PhysicalHibDmaEngine`].
    /// * `reactor` - Shared [`MsiXInterruptReactor`].
    /// * `generation` - Target [`TpuGeneration`].
    /// * `megacore_enabled` - Whether dual-core Megacore (`TC0` + `TC1`) mode is active.
    /// * `host_mode` - [`super::pcie::PhysicalBringUpHostMode`] used on hardware reset recovery.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `chip_idx >= self.chip_count()`.
    pub fn execution_port_for_chip<'a>(
        &self,
        chip_idx: usize,
        dma_engine: &'a mut PhysicalHibDmaEngine,
        reactor: &'a MsiXInterruptReactor,
        generation: TpuGeneration,
        megacore_enabled: bool,
        host_mode: PhysicalBringUpHostMode,
    ) -> LibTpuResult<PhysicalLinuxSiliconExecutionPort<'a>> {
        let transport = self.mmio_transports.get(chip_idx).cloned().ok_or_else(|| {
            LibTpuError::DeviceNotFound {
                device_id: u32::try_from(chip_idx).unwrap_or(u32::MAX),
            }
        })?;
        let fallback_dev = DeviceId(u32::try_from(chip_idx).unwrap_or(0));
        let (device_id, chip_fd) = match &self.driver {
            PhysicalSiliconDriverSession::Vfio(vfio) => {
                vfio.chips
                    .get(chip_idx)
                    .map_or((fallback_dev, self.primary_fd), |c| {
                        (
                            c.device_ids.first().copied().unwrap_or(DeviceId(0)),
                            c.device_fd.as_raw_fd(),
                        )
                    })
            }
            PhysicalSiliconDriverSession::Gasket(gasket) => {
                gasket
                    .chips
                    .get(chip_idx)
                    .map_or((fallback_dev, self.primary_fd), |c| {
                        (
                            c.device_ids.first().copied().unwrap_or(DeviceId(0)),
                            c.accel_fd.as_raw_fd(),
                        )
                    })
            }
        };
        Ok(PhysicalLinuxSiliconExecutionPort {
            syscalls: Arc::clone(&self.posix),
            transport,
            dma_engine,
            reactor,
            chip_fd,
            device_id,
            generation,
            megacore_enabled,
            host_mode,
        })
    }

    /// Opens per-chip `VfFirmwareQueue` (`v5e`–`v7x`) or `PxcUhiDriver` (`v4`/`v4lite`) transports,
    ///
    /// pins `PhysicalChipDmaSession` bounce arenas, initializes `ReservedSmem`, and launches
    /// `continuation_bootloader` (`ContinuationEngine`) across all attached physical TPU chips
    /// (`REAL_1_TODO_PLAN.md` §11.1).
    ///
    /// # Arguments
    ///
    /// * `hal` - Target [`LinuxDeviceHal`] receiving the initialized DMA & continuation sessions.
    /// * `config` - Active [`TpuInitConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `FirmwareQueue` / `PxcUhiDriver` open, VF discovery, DMA bounce
    /// mapping, or `continuation_bootloader` launch fails on any attached chip.
    pub fn attach_firmware_queues_and_continuation_engines(
        &self,
        hal: &LinuxDeviceHal,
        config: &TpuInitConfig,
    ) -> LibTpuResult<()> {
        use crate::hal::continuation_engine::{
            ContinuationBootloaderLaunchConfig, ContinuationEngine,
        };
        use crate::hal::physical_chip_dma::{
            DEFAULT_PHYSICAL_DMA_BOUNCE_BYTES, PHYSICAL_DMA_BOUNCE_IOVA, PhysicalChipDmaSession,
            PhysicalChipQueueDriver,
        };
        use crate::hal::pxc_uhi_driver::PxcUhiDriver;
        use crate::hal::vf_firmware_queue::{VfFirmwareQueue, VfFirmwareQueueConfig};

        let generation = config.generation;
        let megacore_enabled = config.megacore_enabled();
        let packed_bounds = (hal.topology.chip_bounds.z << 20)
            | (hal.topology.chip_bounds.y << 10)
            | hal.topology.chip_bounds.x;
        let queue_timeout =
            std::time::Duration::from_millis(config.hw_dispatch_timeout_ms().max(2_000));

        match &self.driver {
            PhysicalSiliconDriverSession::Vfio(vfio) => {
                for (chip_idx, chip) in vfio.chips.iter().enumerate() {
                    let Some(transport) = self.mmio_transports.get(chip_idx).cloned() else {
                        continue;
                    };
                    let primary_dev = chip.device_ids.first().copied().unwrap_or(DeviceId(0));
                    let mut fwq_cfg = VfFirmwareQueueConfig::new(
                        primary_dev,
                        generation,
                        chip.container_fd.as_raw_fd(),
                        chip.device_fd.as_raw_fd(),
                    );
                    fwq_cfg.timeout = queue_timeout;
                    let mut fwq = VfFirmwareQueue::open(
                        Arc::clone(&self.posix),
                        transport,
                        fwq_cfg,
                    )?;
                    let vf_attrs = fwq.discover_chip_and_vf_attributes()?;
                    let fallback_chip_id = u32::try_from(chip_idx).unwrap_or(0);
                    let global_chip_id = if vf_attrs.global_chip_id != 0 || chip_idx == 0 {
                        vf_attrs.global_chip_id
                    } else {
                        fallback_chip_id
                    };

                    let mut dma_sess = PhysicalChipDmaSession::attach(
                        Arc::clone(&self.posix),
                        PhysicalChipQueueDriver::Vf(fwq),
                        chip.container_fd.as_raw_fd(),
                        PHYSICAL_DMA_BOUNCE_IOVA,
                        DEFAULT_PHYSICAL_DMA_BOUNCE_BYTES,
                    )?;
                    let launch_cfg = ContinuationBootloaderLaunchConfig {
                        device_id: primary_dev,
                        generation,
                        global_chip_id,
                        packed_chip_bounds: packed_bounds,
                        host_sync_flag_base: vf_attrs.host_sync_flag_start,
                        megacore_enabled,
                        launch_sparsecores: false,
                    };
                    let engine = ContinuationEngine::launch_and_attach(
                        &mut dma_sess,
                        &hal.hbm_partition_map,
                        &launch_cfg,
                    )?;
                    let dma_arc = Arc::new(parking_lot::Mutex::new(dma_sess));
                    let eng_arc = Arc::new(parking_lot::Mutex::new(engine));
                    for &dev_id in &chip.device_ids {
                        hal.install_physical_chip_dma_session(dev_id, Arc::clone(&dma_arc));
                        hal.install_continuation_engine(dev_id, Arc::clone(&eng_arc));
                    }
                }
            }
            PhysicalSiliconDriverSession::Gasket(gasket) => {
                for (chip_idx, chip) in gasket.chips.iter().enumerate() {
                    let Some(transport) = self.mmio_transports.get(chip_idx).cloned() else {
                        continue;
                    };
                    let primary_dev = chip.device_ids.first().copied().unwrap_or(DeviceId(0));
                    let pxc = PxcUhiDriver::attach(
                        Arc::clone(&self.posix),
                        transport,
                        primary_dev,
                        generation,
                        chip.accel_fd.as_raw_fd(),
                        None,
                    )?;
                    let mut dma_sess = PhysicalChipDmaSession::attach(
                        Arc::clone(&self.posix),
                        PhysicalChipQueueDriver::PxcUhi(pxc),
                        chip.accel_fd.as_raw_fd(),
                        PHYSICAL_DMA_BOUNCE_IOVA,
                        DEFAULT_PHYSICAL_DMA_BOUNCE_BYTES,
                    )?;
                    let launch_cfg = ContinuationBootloaderLaunchConfig {
                        device_id: primary_dev,
                        generation,
                        global_chip_id: u32::try_from(chip_idx).unwrap_or(0),
                        packed_chip_bounds: packed_bounds,
                        host_sync_flag_base: 0,
                        megacore_enabled,
                        launch_sparsecores: false,
                    };
                    let engine = ContinuationEngine::launch_and_attach(
                        &mut dma_sess,
                        &hal.hbm_partition_map,
                        &launch_cfg,
                    )?;
                    let dma_arc = Arc::new(parking_lot::Mutex::new(dma_sess));
                    let eng_arc = Arc::new(parking_lot::Mutex::new(engine));
                    for &dev_id in &chip.device_ids {
                        hal.install_physical_chip_dma_session(dev_id, Arc::clone(&dma_arc));
                        hal.install_continuation_engine(dev_id, Arc::clone(&eng_arc));
                    }
                }
            }
        }
        Ok(())
    }
}

impl SyscallProvider for PhysicalPosixHardwareBackend {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        self.posix.open_device(path)
    }

    fn ioctl_device(&self, fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        self.posix.ioctl_device(fd, request, payload_size)
    }

    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        let target_fd = match &self.driver {
            PhysicalSiliconDriverSession::Vfio(vfio) => {
                if matches!(
                    request,
                    VFIO_IOMMU_MAP_DMA_IOCTL | VFIO_IOMMU_UNMAP_DMA_IOCTL
                ) {
                    vfio.chips
                        .iter()
                        .find(|c| c.device_fd.as_raw_fd() == fd || c.container_fd.as_raw_fd() == fd)
                        .or_else(|| vfio.chips.first())
                        .map_or(fd, |c| c.container_fd.as_raw_fd())
                } else {
                    fd
                }
            }
            PhysicalSiliconDriverSession::Gasket(gasket) => {
                if matches!(request, GASKET_IOCTL_MAP_BUFFER | GASKET_IOCTL_UNMAP_BUFFER)
                    && payload.len() == size_of::<GasketPageTableIoctl>()
                    && let Some(chip) = gasket
                        .chips
                        .iter()
                        .find(|c| c.accel_fd.as_raw_fd() == fd)
                        .or_else(|| gasket.chips.first())
                {
                    let req: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                    if request == GASKET_IOCTL_MAP_BUFFER {
                        chip.map_dma_buffer(
                            crate::types::HardwareIova(req.device_address),
                            req.host_address,
                            ByteSize(usize::try_from(req.size).unwrap_or(0)),
                        )?;
                    } else {
                        let _ =
                            chip.unmap_dma_buffer(crate::types::HardwareIova(req.device_address))?;
                    }
                    return Ok(0);
                }
                fd
            }
        };
        self.posix.ioctl_bytes(target_fd, request, payload)
    }

    fn ioctl_int(&self, fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
        self.posix.ioctl_int(fd, request, arg_val)
    }

    fn pread_device(&self, fd: i32, buf: &mut [u8], offset: u64) -> LibTpuResult<usize> {
        self.posix.pread_device(fd, buf, offset)
    }

    fn pwrite_device(&self, fd: i32, buf: &[u8], offset: u64) -> LibTpuResult<usize> {
        self.posix.pwrite_device(fd, buf, offset)
    }

    fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.driver.teardown_all();
        }
        Ok(())
    }

    fn munmap_device_region(&self, _aperture: MappedBarAperture) -> LibTpuResult<()> {
        Ok(())
    }

    fn mmio_read_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.closed.load(Ordering::Acquire) {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        let transport = self
            .mmio_transports
            .first()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            })?;
        transport.read_gcsr_u64(bar_index, offset)
    }

    fn mmio_write_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            });
        }
        let transport = self
            .mmio_transports
            .first()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index,
                offset: offset.0,
                size: 8,
            })?;
        transport.write_gcsr_u64(bar_index, offset, value)
    }

    fn is_hardware_emulated_device(&self) -> bool {
        false
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }
}

/// Process-wide weak handle to the active physical [`LinuxDeviceHal`] bound to `/dev/vfio/*` or `/dev/accel*`,
///
/// allowing multiple `PJRT_Client` / `TpuDriver` handles within the same OS process to share exclusive kernel VFIO/Gasket descriptors and release them deterministically once all client leases close.
pub(super) static ACTIVE_HOST_PHYSICAL_HAL: parking_lot::Mutex<
    Option<std::sync::Weak<LinuxDeviceHal>>,
> = parking_lot::Mutex::new(None);

/// Fallible factory creating a [`TpuHal`] from host `/sys/bus/pci/devices` and `/dev`.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
///
/// # Errors
///
/// Returns [`LibTpuError`] if `PhysicalSiliconStrict` is set and hardware discovery or attach fails.
pub fn try_create_default_hal(config: &TpuInitConfig) -> LibTpuResult<Arc<dyn TpuHal>> {
    try_create_default_hal_with_syscalls_and_cache(
        config,
        std::path::Path::new("/sys/bus/pci/devices"),
        std::path::Path::new("/dev"),
        Arc::new(PosixKernelDriverBackend::new()),
        is_character_special_device,
        Some(&ACTIVE_HOST_PHYSICAL_HAL),
    )
}

/// Fallible factory creating a [`TpuHal`] from `sysfs_pci_dir` and `dev_root` with an injectable
/// [`SyscallProvider`] and character-device predicate.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
/// * `dev_root` - Path to `/dev` (or a synthetic test directory).
///
/// # Errors
///
/// Returns [`LibTpuError`] if `PhysicalSiliconStrict` is active and attaching [`PhysicalPosixHardwareBackend`] fails.
pub fn try_create_default_hal_with_sysfs(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
) -> LibTpuResult<Arc<dyn TpuHal>> {
    try_create_default_hal_with_syscalls(
        config,
        sysfs_pci_dir,
        dev_root,
        Arc::new(PosixKernelDriverBackend::new()),
        is_character_special_device,
    )
}

/// Internal fallible factory supporting custom `syscalls` and `char_dev_check` injection for 100% deterministic branch testing across `PhysicalSiliconStrict`,
///
/// `PhysicalSiliconOrOfflineEmulator`, and `VirtualEmulatorOnly`.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
/// * `dev_root` - Path to `/dev`.
/// * `syscalls` - Shared [`SyscallProvider`] used by [`PhysicalPosixHardwareBackend`].
/// * `char_dev_check` - Predicate returning `true` when a device path is a real character device.
///
/// # Errors
///
/// Returns [`LibTpuError`] when `PhysicalSiliconStrict` cannot attach physical TPU hardware.
pub(crate) fn try_create_default_hal_with_syscalls(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
    syscalls: Arc<dyn SyscallProvider>,
    char_dev_check: fn(&str) -> bool,
) -> LibTpuResult<Arc<dyn TpuHal>> {
    try_create_default_hal_with_syscalls_and_cache(
        config,
        sysfs_pci_dir,
        dev_root,
        syscalls,
        char_dev_check,
        None,
    )
}

/// Internal fallible factory supporting custom `syscalls`, `char_dev_check`, and an optional
/// weak singleton `cache_slot` for in-process physical VFIO/Gasket descriptor sharing.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
/// * `dev_root` - Path to `/dev`.
/// * `syscalls` - Shared [`SyscallProvider`] used by [`PhysicalPosixHardwareBackend`].
/// * `char_dev_check` - Predicate returning `true` when a device path is a real character device.
/// * `cache_slot` - Optional weak reference cache for the active physical [`TpuHal`].
///
/// # Errors
///
/// Returns [`LibTpuError`] when `PhysicalSiliconStrict` cannot attach physical TPU hardware.
#[allow(clippy::too_many_lines)]
pub(crate) fn try_create_default_hal_with_syscalls_and_cache(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
    syscalls: Arc<dyn SyscallProvider>,
    char_dev_check: fn(&str) -> bool,
    cache_slot: Option<&parking_lot::Mutex<Option<std::sync::Weak<LinuxDeviceHal>>>>,
) -> LibTpuResult<Arc<dyn TpuHal>> {
    use crate::config::TpuExecutionTargetMode;

    let target_mode = config.execution_target_mode();
    if target_mode == TpuExecutionTargetMode::VirtualEmulatorOnly {
        return Ok(Arc::new(HalBackend::Simulated(SimulatedTpuHal::new(
            config,
        ))));
    }

    let topology = LinuxDeviceHal::build_topology_spec(config);
    let chip_groups = addressable_chip_device_groups(&topology);
    let req_addressable = topology.devices.iter().filter(|d| d.is_addressable).count();

    let mut cache_guard = cache_slot.map(parking_lot::Mutex::lock);
    if let Some(ref guard) = cache_guard
        && let Some(existing) = guard.as_ref().and_then(std::sync::Weak::upgrade)
    {
        let same_count = existing
            .topology
            .devices
            .iter()
            .filter(|d| d.is_addressable)
            .count()
            == req_addressable;
        let mode_compatible = existing.execution_target_mode == target_mode;
        if mode_compatible
            && (same_count || target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict)
        {
            existing.active_client_leases.fetch_add(1, Ordering::AcqRel);
            let arc_existing: Arc<dyn TpuHal> = existing;
            return Ok(arc_existing);
        }
        return Ok(Arc::new(HalBackend::from_config(config)));
    }

    let discovered = PciDeviceEnumerator::scan_sysfs(sysfs_pci_dir, dev_root);
    let eligible: Vec<DiscoveredPciTpuDevice> = discovered
        .into_iter()
        .filter(|d| {
            !d.is_device_owned
                && (target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict
                    || char_dev_check(&d.device_node_path))
        })
        .collect();

    if eligible.is_empty() {
        if target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict {
            return if matches!(
                config.generation,
                TpuGeneration::V5e | TpuGeneration::V5p | TpuGeneration::V6e | TpuGeneration::V7x
            ) {
                Err(LibTpuError::vfio_container_attach_error(
                    0,
                    -1,
                    String::new(),
                    String::from("sysfs_pci_discovery"),
                    Some(19),
                    format!(
                        "PhysicalSiliconStrict: no Google Cloud TPU PCIe 0x1ae0 VFIO devices found in '{}'",
                        sysfs_pci_dir.display()
                    ),
                ))
            } else {
                Err(LibTpuError::HardwareIoError {
                    operation: "gasket_sysfs_pci_discovery",
                    errno: 19,
                    message: format!(
                        "PhysicalSiliconStrict: no Google Cloud TPU PCIe 0x1ae0 Gasket devices found in '{}'",
                        sysfs_pci_dir.display()
                    ),
                })
            };
        }
        return Ok(Arc::new(HalBackend::from_config(config)));
    }

    let first_mode = eligible
        .first()
        .map_or(KernelDriverMode::Vfio, |d| d.driver_mode);

    let phys_res = if first_mode == KernelDriverMode::Vfio {
        let mut specs = Vec::new();
        for (ord, dev) in eligible.iter().enumerate() {
            let Some((_, dev_ids)) = chip_groups.get(ord) else {
                break;
            };
            let ord_u32 = u32::try_from(ord).unwrap_or(0);
            specs.push(VfioChipAttachSpec {
                chip_ordinal: ord_u32,
                device_ids: dev_ids.clone(),
                iommu_group_id: dev.iommu_group_id.unwrap_or(ord_u32),
                pci_bdf: dev.bdf_slot.clone(),
                requested_msix_vectors: 5,
            });
        }
        VfioMultiChipDriver::attach_chips(&syscalls, &specs)
            .map(|vfio_drv| PhysicalPosixHardwareBackend::from_vfio_driver(syscalls, vfio_drv))
    } else {
        let mut specs = Vec::new();
        for (ord, dev) in eligible.iter().enumerate() {
            let Some((_, dev_ids)) = chip_groups.get(ord) else {
                break;
            };
            let ord_u32 = u32::try_from(ord).unwrap_or(0);
            specs.push(GasketChipAttachSpec {
                chip_ordinal: ord_u32,
                device_ids: dev_ids.clone(),
                accel_path: dev.device_node_path.clone(),
                sysfs_accel_dir: None,
                requested_interrupt_vectors: 4,
                requested_simple_entries: None,
            });
        }
        GasketMultiChipDriver::attach_chips(&syscalls, &specs).map(|gasket_drv| {
            PhysicalPosixHardwareBackend::from_gasket_driver(syscalls, gasket_drv)
        })
    };
    let phys_backend = match phys_res {
        Ok(backend) => backend,
        Err(err) if target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict => {
            return Err(err);
        }
        Err(_) => return Ok(Arc::new(HalBackend::from_config(config))),
    };

    let handle_entries = phys_backend.build_physical_chip_handles();
    let primary_bar0 = handle_entries.first().and_then(|(_, h)| h.bar0_aperture);
    let primary_bar2 = handle_entries.first().and_then(|(_, h)| h.bar2_aperture);
    let primary_bar4 = handle_entries.first().and_then(|(_, h)| h.bar4_aperture);
    let primary_fd = phys_backend.primary_fd;
    let driver_mode = phys_backend.mode;
    let phys_backend_arc = Arc::new(phys_backend);
    let syscalls_dyn: Arc<dyn SyscallProvider> =
        Arc::<PhysicalPosixHardwareBackend>::clone(&phys_backend_arc);
    let arc_concrete: Arc<LinuxDeviceHal> = Arc::new_cyclic(|weak_self| {
        let mut hal =
            LinuxDeviceHal::with_raw_fd_dyn(driver_mode, syscalls_dyn, primary_fd, config);
        hal.shared_weak_self = Some(std::sync::Weak::clone(weak_self));
        *hal.bar0_aperture.lock() = primary_bar0;
        *hal.bar2_aperture.lock() = primary_bar2;
        *hal.bar4_aperture.lock() = primary_bar4;
        populate_chip_handle_map(&hal, handle_entries);
        hal
    });
    if target_mode != TpuExecutionTargetMode::PciAttachedHostCpu
        && config.hw_dispatch_mode() != crate::config::HardwareDispatchMode::ForceDisable
        && let Err(err) =
            phys_backend_arc.attach_firmware_queues_and_continuation_engines(&arc_concrete, config)
        && target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict
    {
        let _ = arc_concrete.close();
        return Err(err);
    }
    if let Some(ref mut guard) = cache_guard {
        **guard = Some(Arc::downgrade(&arc_concrete));
    }
    let arc_hal: Arc<dyn TpuHal> = arc_concrete;
    drop(cache_guard);
    Ok(arc_hal)
}
