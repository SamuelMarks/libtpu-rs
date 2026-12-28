//! `sysfs` HAL constructors, [`MsiXInterruptReactor`], and [`LinuxHalSparseCoreSpmemOverlapPort`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Groups addressable logical [`DeviceId`]s in `topology` by physical [`ChipId`] in ascending order.
///
/// # Arguments
///
/// * `topology` - Hardware [`TopologySpec`] built from `config`.
pub(super) fn addressable_chip_device_groups(
    topology: &TopologySpec,
) -> Vec<(ChipId, Vec<DeviceId>)> {
    let mut grouped: BTreeMap<ChipId, Vec<DeviceId>> = BTreeMap::new();
    for spec in &topology.devices {
        if spec.is_addressable {
            grouped
                .entry(spec.chip_id)
                .or_default()
                .push(spec.device_id);
        }
    }
    grouped.into_iter().collect()
}

/// Primary physical chip context accumulated while scanning multi-chip `sysfs` nodes.
pub(super) struct PrimaryChipContext {
    /// Primary chip OS file descriptor.
    pub(super) real_fd: i32,
    /// Primary chip kernel driver mode.
    pub(super) mode: KernelDriverMode,
    /// Primary chip claimed device node path.
    pub(super) claimed_path: String,
    /// Primary chip mapped BAR0 aperture.
    pub(super) bar0_aperture: Option<MappedBarAperture>,
    /// Primary chip mapped BAR2 aperture.
    pub(super) bar2_aperture: Option<MappedBarAperture>,
    /// Primary chip mapped BAR4 aperture (`16 MiB` HIB/PCIe management on `v5e`/`v5p`/`v6e`).
    pub(super) bar4_aperture: Option<MappedBarAperture>,
    /// Shared multi-chip [`HybridPosixHardwareBackend`].
    pub(super) hybrid: HybridPosixHardwareBackend,
}

/// Inserts acquired `(device_ids, PhysicalChipHandle)` bindings into `hal.chip_handles`.
///
/// # Arguments
///
/// * `hal` - Newly constructed [`LinuxDeviceHal`].
/// * `handle_entries` - Acquired per-chip [`PhysicalChipHandle`] records paired with hosted [`DeviceId`]s.
pub(super) fn populate_chip_handle_map(
    hal: &LinuxDeviceHal,
    handle_entries: Vec<(Vec<DeviceId>, PhysicalChipHandle)>,
) {
    let mut map = hal.chip_handles.lock();
    for (dev_ids, handle) in handle_entries {
        for (idx, dev_id) in dev_ids.into_iter().enumerate() {
            let (bar0_ap, bar2_ap, bar4_ap, path) = if idx == 0 {
                (
                    handle.bar0_aperture,
                    handle.bar2_aperture,
                    handle.bar4_aperture,
                    handle.claimed_path.clone(),
                )
            } else {
                (None, None, None, String::new())
            };
            map.insert(
                dev_id,
                PhysicalChipHandle {
                    device_id: dev_id,
                    fd: handle.fd,
                    mode: handle.mode,
                    bar0_aperture: bar0_ap,
                    bar2_aperture: bar2_ap,
                    bar4_aperture: bar4_ap,
                    bar0_phys_addr: handle.bar0_phys_addr,
                    bar2_phys_addr: handle.bar2_phys_addr,
                    bar4_phys_addr: handle.bar4_phys_addr,
                    numa_node: handle.numa_node,
                    iommu_group: handle.iommu_group,
                    claimed_path: path,
                },
            );
        }
    }
}

/// Opens a claimed `sysfs` [`super::DiscoveredPciTpuDevice`] and appends its [`PhysicalChipHandle`].
///
/// # Arguments
///
/// * `posix` - [`PosixKernelDriverBackend`] for BAR0/BAR2/BAR4 `mmap`.
/// * `config` - TPU initialization configuration.
/// * `dev` - Discovered `sysfs` chip metadata.
/// * `chip_dev_ids` - Logical [`DeviceId`]s hosted on `dev`.
/// * `primary_ctx` - Mutable primary chip context (`None` for the first acquired chip).
/// * `handle_entries` - Accumulated per-chip [`PhysicalChipHandle`] records.
pub(super) fn try_open_sysfs_chip(
    posix: PosixKernelDriverBackend,
    config: &TpuInitConfig,
    dev: DiscoveredPciTpuDevice,
    chip_dev_ids: Vec<DeviceId>,
    primary_ctx: &mut Option<PrimaryChipContext>,
    handle_entries: &mut Vec<(Vec<DeviceId>, PhysicalChipHandle)>,
) {
    let primary_dev_id = chip_dev_ids.first().copied().unwrap_or(DeviceId(0));
    if let Some(ctx) = primary_ctx.as_mut() {
        if let Ok(sec_fd) = ctx.hybrid.register_secondary_chip(
            &dev.device_node_path,
            dev.driver_mode,
            &chip_dev_ids,
        ) {
            let (bar0_ap, bar2_ap, bar4_ap) =
                map_chip_bar_apertures_with_bar4(posix, crate::types::FileDescriptor(sec_fd), &dev);
            handle_entries.push((
                chip_dev_ids,
                PhysicalChipHandle {
                    device_id: primary_dev_id,
                    fd: crate::types::FileDescriptor(sec_fd),
                    mode: dev.driver_mode,
                    bar0_aperture: bar0_ap,
                    bar2_aperture: bar2_ap,
                    bar4_aperture: bar4_ap,
                    bar0_phys_addr: dev.bar0_phys_addr,
                    bar2_phys_addr: dev.bar2_phys_addr,
                    bar4_phys_addr: dev.bar4_phys_addr,
                    numa_node: dev.numa_node,
                    iommu_group: dev.iommu_group_id.unwrap_or(primary_dev_id.0),
                    claimed_path: dev.device_node_path,
                },
            ));
        } else {
            release_claimed_posix_device_node(&dev.device_node_path);
        }
    } else if let Ok((real_fd, mut hybrid)) =
        HybridPosixHardwareBackend::open(&dev.device_node_path, dev.driver_mode, config)
    {
        hybrid.register_primary_chip_devices(real_fd, &chip_dev_ids);
        let (bar0_ap, bar2_ap, bar4_ap) =
            map_chip_bar_apertures_with_bar4(posix, crate::types::FileDescriptor(real_fd), &dev);
        handle_entries.push((
            chip_dev_ids,
            PhysicalChipHandle {
                device_id: primary_dev_id,
                fd: crate::types::FileDescriptor(real_fd),
                mode: dev.driver_mode,
                bar0_aperture: bar0_ap,
                bar2_aperture: bar2_ap,
                bar4_aperture: bar4_ap,
                bar0_phys_addr: dev.bar0_phys_addr,
                bar2_phys_addr: dev.bar2_phys_addr,
                bar4_phys_addr: dev.bar4_phys_addr,
                numa_node: dev.numa_node,
                iommu_group: dev.iommu_group_id.unwrap_or(primary_dev_id.0),
                claimed_path: dev.device_node_path.clone(),
            },
        ));
        *primary_ctx = Some(PrimaryChipContext {
            real_fd,
            mode: dev.driver_mode,
            claimed_path: dev.device_node_path,
            bar0_aperture: bar0_ap,
            bar2_aperture: bar2_ap,
            bar4_aperture: bar4_ap,
            hybrid,
        });
    } else {
        release_claimed_posix_device_node(&dev.device_node_path);
    }
}

/// Creates a [`TpuHal`] instance for `config`, scanning `sysfs_pci_dir` and `dev_root`.
///
/// Uses [`super::PciDeviceEnumerator::scan_sysfs`] to acquire **all** addressable unowned
/// physical `/dev/accel0..N-1` (or `/dev/vfio/*`) chips in multi-chip topologies.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
/// * `dev_root` - Path to `/dev` (or a synthetic test directory).
#[must_use]
pub fn create_default_hal_with_sysfs(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
) -> Arc<dyn TpuHal> {
    create_default_hal_with_syscalls(
        config,
        sysfs_pci_dir,
        dev_root,
        Arc::new(PosixKernelDriverBackend::new()),
        is_character_special_device,
    )
}

/// Internal infallible HAL factory with injectable `syscalls` and `char_dev_check` for
/// deterministic testing of physical silicon vs. offline emulator selection.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
/// * `dev_root` - Path to `/dev`.
/// * `syscalls` - Shared [`SyscallProvider`] for physical silicon attach.
/// * `char_dev_check` - Predicate returning `true` for real character special device nodes.
pub(super) fn create_default_hal_with_syscalls(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
    syscalls: Arc<dyn SyscallProvider>,
    char_dev_check: fn(&str) -> bool,
) -> Arc<dyn TpuHal> {
    create_default_hal_with_syscalls_and_cache(
        config,
        sysfs_pci_dir,
        dev_root,
        syscalls,
        char_dev_check,
        None,
    )
}

/// Internal infallible HAL factory supporting an optional weak singleton cache slot so multiple in-process `PJRT_Client` / `TpuDriver` handles share exclusive kernel
///
/// VFIO/Gasket descriptors.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
/// * `dev_root` - Path to `/dev`.
/// * `syscalls` - Shared [`SyscallProvider`] for physical silicon attach.
/// * `char_dev_check` - Predicate returning `true` for real character special device nodes.
/// * `cache_slot` - Optional weak reference cache for the active physical [`TpuHal`].
pub(super) fn create_default_hal_with_syscalls_and_cache(
    config: &TpuInitConfig,
    sysfs_pci_dir: &std::path::Path,
    dev_root: &std::path::Path,
    syscalls: Arc<dyn SyscallProvider>,
    char_dev_check: fn(&str) -> bool,
    cache_slot: Option<&parking_lot::Mutex<Option<std::sync::Weak<LinuxDeviceHal>>>>,
) -> Arc<dyn TpuHal> {
    if let Ok(physical_hal) = try_create_default_hal_with_syscalls_and_cache(
        config,
        sysfs_pci_dir,
        dev_root,
        syscalls,
        char_dev_check,
        cache_slot,
    ) && (config.execution_target_mode()
        == crate::config::TpuExecutionTargetMode::VirtualEmulatorOnly
        || physical_hal.execution_backend_provenance()
            == crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon)
    {
        return physical_hal;
    }
    let discovered = PciDeviceEnumerator::scan_sysfs(sysfs_pci_dir, dev_root);
    if !discovered.is_empty() {
        let topology = LinuxDeviceHal::build_topology_spec(config);
        let chip_groups = addressable_chip_device_groups(&topology);
        let posix = PosixKernelDriverBackend::new();
        let mut primary_ctx: Option<PrimaryChipContext> = None;
        let mut handle_entries: Vec<(Vec<DeviceId>, PhysicalChipHandle)> = Vec::new();
        let discovered_len = u32::try_from(discovered.len()).unwrap_or(1).max(1);

        for (disc_idx, dev) in discovered.into_iter().enumerate() {
            let target_devs: Option<Vec<DeviceId>> = if config.visible_devices.is_some() {
                let idx_u32 = u32::try_from(disc_idx).unwrap_or(0);
                chip_groups
                    .iter()
                    .find(|(cid, _)| (cid.0 % discovered_len) == idx_u32)
                    .map(|(_, devs)| devs.clone())
            } else {
                chip_groups
                    .get(handle_entries.len())
                    .map(|(_, devs)| devs.clone())
            };
            let Some(chip_dev_ids) = target_devs else {
                if config.visible_devices.is_none() {
                    break;
                }
                continue;
            };
            if dev.is_device_owned || !try_claim_posix_device_node(&dev.device_node_path) {
                continue;
            }
            try_open_sysfs_chip(
                posix,
                config,
                dev,
                chip_dev_ids,
                &mut primary_ctx,
                &mut handle_entries,
            );
        }

        if let Some(ctx) = primary_ctx {
            let arc_concrete: Arc<LinuxDeviceHal> = Arc::new_cyclic(|weak_self| {
                let mut hal =
                    LinuxDeviceHal::with_raw_fd(ctx.mode, ctx.hybrid, ctx.real_fd, config);
                hal.claimed_posix_path = Some(ctx.claimed_path);
                hal.shared_weak_self = Some(std::sync::Weak::clone(weak_self));
                if let Some(ap0) = ctx.bar0_aperture {
                    *hal.bar0_aperture.lock() = Some(ap0);
                }
                if let Some(ap2) = ctx.bar2_aperture {
                    *hal.bar2_aperture.lock() = Some(ap2);
                }
                if let Some(ap4) = ctx.bar4_aperture {
                    *hal.bar4_aperture.lock() = Some(ap4);
                }
                populate_chip_handle_map(&hal, handle_entries);
                let _ = hal.attach_emulated_hardware_resources();
                hal
            });
            return arc_concrete;
        }
    }
    Arc::new(HalBackend::from_config(config))
}

/// Type alias for the `(queue_index, target_sync_flag)` -> [`crate::pjrt::PjrtCoreEvent`] waiter map.
pub(super) type ReactorWaiterMap = BTreeMap<(u32, u64), Vec<Arc<crate::pjrt::PjrtCoreEvent>>>;

/// Asynchronous MSI-X `eventfd` and BAR0 `SyncFlag` completion reactor (`MsiXInterruptReactor`).
#[derive(Debug, Default)]
pub struct MsiXInterruptReactor {
    /// Map from `(queue_index, target_sync_flag)` to waiting [`crate::pjrt::PjrtCoreEvent`] handles.
    pub(super) waiters: parking_lot::Mutex<ReactorWaiterMap>,
}

impl MsiXInterruptReactor {
    /// Creates an empty [`MsiXInterruptReactor`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            waiters: parking_lot::Mutex::new(BTreeMap::new()),
        }
    }

    /// Registers a [`crate::pjrt::PjrtCoreEvent`] to be marked ready when `queue_index` reaches
    /// `target_sync_flag`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - MSI-X interrupt queue index (`0..=15`).
    /// * `target_sync_flag` - Monotonic hardware `SyncFlag` threshold.
    /// * `event` - Event handle to signal upon completion.
    pub fn register_event_on_sync_flag(
        &self,
        queue_index: u32,
        target_sync_flag: u64,
        event: Arc<crate::pjrt::PjrtCoreEvent>,
    ) {
        self.waiters
            .lock()
            .entry((queue_index, target_sync_flag))
            .or_default()
            .push(event);
    }

    /// Returns the number of currently pending `(queue_index, target_sync_flag)` event registrations.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.waiters.lock().values().map(Vec::len).sum()
    }

    /// Polls `observed_sync_flag` and `status_csr` for `queue_index` and signals all registered [`crate::pjrt::PjrtCoreEvent`] handles whose
    ///
    /// `target_sync_flag <= observed_sync_flag`, returning the number of events completed.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - MSI-X interrupt queue index (`0..=15`).
    /// * `observed_sync_flag` - Current hardware `BAR0_CSR_TENSORCORE_SYNC_FLAG` counter value.
    /// * `status_csr` - Current hardware `BAR0_CSR_TENSORCORE_STATUS` register value (`u64`).
    #[must_use]
    pub fn pump_completions(
        &self,
        queue_index: u32,
        observed_sync_flag: u64,
        status_csr: u64,
    ) -> usize {
        let mut guard = self.waiters.lock();
        let fault_mask = TensorCoreStatusFlags::HBM_ECC_ERROR.bits()
            | TensorCoreStatusFlags::MXU_OVERFLOW.bits()
            | TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits()
            | TensorCoreStatusFlags::POISONED.bits();
        let has_fault = (status_csr & fault_mask) != 0;
        let completed_keys: Vec<(u32, u64)> = guard
            .keys()
            .copied()
            .filter(|&(q, target)| q == queue_index && (has_fault || target <= observed_sync_flag))
            .collect();
        let mut signaled = 0_usize;
        for key in completed_keys {
            for ev in guard.remove(&key).into_iter().flatten() {
                if has_fault {
                    ev.set(Some(LibTpuError::ExecutionFailed {
                        device_id: queue_index,
                        reason: format!(
                            "TensorCore fault on queue {queue_index} (status=0x{status_csr:08x})"
                        ),
                    }));
                } else {
                    ev.set(None);
                }
                signaled += 1;
            }
        }
        signaled
    }
}

/// BAR0 MMIO implementation of [`crate::compiler::sparsecore::SparseCoreSpmemOverlapPort`]
/// backed by [`LinuxDeviceHal`] (`Phase 4` §7.1, `LinuxHalSparseCoreSpmemOverlapPort`).
#[derive(Debug)]
pub struct LinuxHalSparseCoreSpmemOverlapPort<'a> {
    /// Backing [`LinuxDeviceHal`] managing BAR0/BAR2 MMIO apertures.
    pub hal: &'a LinuxDeviceHal,
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Optional deterministic `SyncFlag` deadlock fault-injection toggle.
    pub simulate_sync_deadlock: bool,
}

impl LinuxHalSparseCoreSpmemOverlapPort<'_> {
    /// Returns a copy of this port configured to simulate or clear a `SyncFlag` deadlock.
    ///
    /// # Arguments
    ///
    /// * `deadlock` - When `true`, `signal_and_await_tc_sc_overlap` returns [`LibTpuError::SparseCoreSpmemOverlapError`].
    #[must_use]
    pub const fn with_simulated_sync_deadlock(mut self, deadlock: bool) -> Self {
        self.simulate_sync_deadlock = deadlock;
        self
    }
}

impl crate::compiler::sparsecore::SparseCoreSpmemOverlapPort
    for LinuxHalSparseCoreSpmemOverlapPort<'_>
{
    fn stage_banked_subcore_spmem(
        &mut self,
        subcore_index: u8,
        spmem_offset: crate::types::SpmemByteOffset,
        tile_bytes: u32,
        descriptor_ring_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        let cap = if matches!(
            self.hal.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        ) {
            524_288_u32
        } else {
            262_144_u32
        };
        if subcore_index >= 4 || spmem_offset.as_u32().saturating_add(tile_bytes) > cap {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                self.device_id.0,
                1_u8 << (subcore_index & 3),
                u64::from(spmem_offset.as_u32()),
                0,
                0,
                0,
                format!(
                    "LinuxDeviceHal SC{subcore_index} SPMEM window overflow (offset={:#x}, tile={tile_bytes}, cap={cap})",
                    spmem_offset.as_u32()
                ),
            ));
        }
        let csr_off = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        let win_word = (u64::from(tile_bytes) << 32) | u64::from(spmem_offset.as_u32());
        self.hal.write_bar0_csr(csr_off, win_word);
        if !descriptor_ring_bitstream.is_empty() {
            let imem_off = 0x00C0_0000_u64 + u64::from(subcore_index) * 0x1_0000;
            self.hal.upload_bytes_to_device_hbm(
                self.device_id,
                imem_off,
                descriptor_ring_bitstream,
            )?;
        }
        Ok(())
    }

    fn signal_and_await_tc_sc_overlap(
        &mut self,
        sem_pair: crate::types::TcScOverlapSemaphorePair,
        active_subcores: crate::types::SparseCoreSubcoreMask,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        if self.simulate_sync_deadlock {
            return Err(LibTpuError::sparse_core_spmem_overlap_error(
                self.device_id.0,
                active_subcores.bits(),
                0,
                sem_pair.tc_ready_flag.0,
                sem_pair.sc_done_flag.0,
                0,
                format!("LinuxDeviceHal BAR0 SyncFlag deadlock on {sem_pair}"),
            ));
        }
        let prefetch_flag = sem_pair.sc_done_flag.0.saturating_add(1);
        let handshake_word = u64::from(sem_pair.tc_ready_flag.0 & 0xFFFF)
            | (u64::from(sem_pair.sc_done_flag.0 & 0xFFFF) << 16)
            | (u64::from(prefetch_flag & 0xFFFF) << 32);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, handshake_word);
        let run_word =
            1_u64 | (u64::from(active_subcores.bits()) << 8) | (u64::from(optimizer_opcode) << 24);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, run_word);
        let done_csr = BAR0_CSR_SYNC_FLAG_BASE + u64::from(sem_pair.sc_done_flag.0 & 0xFF) * 8;
        self.hal.write_bar0_csr(done_csr, 1);
        Ok(handshake_word)
    }
}

/// Parses Gasket `/sys/class/accel/accel<N>/bar_offsets` or `bar_sizes` text (`"0: 0x0\n2: 0x10000000\n"`).
///
/// # Arguments
///
/// * `text` - Raw `sysfs` attribute contents mapping `<bar_idx>: <hex_or_dec_value>`.
#[must_use]
pub fn parse_gasket_sysfs_bar_map(text: &str) -> BTreeMap<u8, u64> {
    let mut out = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((lhs, rhs)) = line.split_once(':') else {
            continue;
        };
        let Ok(bar_idx) = lhs.trim().parse::<u8>() else {
            continue;
        };
        let rhs_trim = rhs.trim();
        let val_opt = rhs_trim
            .strip_prefix("0x")
            .or_else(|| rhs_trim.strip_prefix("0X"))
            .map_or_else(
                || rhs_trim.parse::<u64>().ok(),
                |hex| u64::from_str_radix(hex, 16).ok(),
            );
        if let Some(val) = val_opt {
            out.insert(bar_idx, val);
        }
    }
    out
}
