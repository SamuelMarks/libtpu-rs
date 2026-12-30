//! [`HardwareDmaCommandDescriptor`], [`HalBackend`], and [`HybridPosixHardwareBackend`].
#![allow(variant_size_differences)]
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Combined live optical ICI fault-bypass, `Stepwatch` stall summary,
///
/// and `MegascaleErrorDigestEvent` diagnostic report emitted by [`LinuxDeviceHal::handle_ici_link_fault_and_emit_diagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub struct IciFaultDiagnosisReport {
    /// Per-port optical ICI link-health telemetry sampled from `BAR0_CSR_ICI_PORT_HEALTH_BASE`.
    pub samples: Vec<IciPortHealthTelemetry>,
    /// Count of degraded or faulted optical ICI ports observed during the poll.
    pub newly_faulted_links: usize,
    /// Wire-compatible `AllCoreStateSummaries` (`libtpu.sdk.diagnostics.read_stall_summaries`) snapshot.
    pub stall_summary: crate::proto::AllCoreStateSummariesProto,
    /// Synthesized `DeviceDebugEventProto` (`MegascaleErrorDigestEvent`) when link degradation occurred.
    pub megascale_error_digest: Option<crate::proto::DeviceDebugEventProto>,
}

/// 64-byte hardware command ring packet (`HardwareDmaCommandDescriptor`) submitted to BAR2 MMIO
/// command queues and signaled via `BAR0_CSR_HBM_DMA_RING_TAIL` (`0x0000_8008`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareDmaCommandDescriptor {
    /// Hardware command opcode (`1 = DmaHostToHbm`, `2 = DmaHbmToHost`, `3 = ExecuteImem`, `4 = DmaD2dIci`).
    pub opcode: u8,
    /// Descriptor control flags (`0x01 = InterruptOnComplete`).
    pub flags: u8,
    /// Hardware command ring queue identifier (`0..15`).
    pub queue_id: u16,
    /// Hardware `SyncFlag` ID incremented upon completion (`0..4095`).
    pub sync_flag_id: u32,
    /// Source device IOVA or host virtual address.
    pub src_iova: u64,
    /// Destination device IOVA or host virtual address.
    pub dst_iova: u64,
    /// Transfer or `IMEM` bitstream byte length.
    pub byte_length: u64,
    /// Relocated `IMEM` bundle stream base IOVA.
    pub imem_iova: u64,
    /// Number of VLIW bundles in `imem_iova`.
    pub imem_bundle_count: u32,
    /// Monotonic ring sequence number awaited by [`MsiXInterruptReactor`].
    pub completion_seq: u32,
    /// Reserved alignment padding bytes (`12` bytes).
    pub reserved: [u8; 12],
    /// 32-bit FNV-1a integrity checksum over the preceding 60 bytes.
    pub crc32c: u32,
}

const _: () = assert!(size_of::<HardwareDmaCommandDescriptor>() == 64);

impl HardwareDmaCommandDescriptor {
    /// Creates a new 64-byte [`HardwareDmaCommandDescriptor`] with explicit `flags` and its `crc32c`
    /// integrity word populated.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Command opcode (`1..=4`).
    /// * `flags` - Descriptor control flags (`0x00 = PolledSyncFlag`, `0x01 = InterruptOnComplete`).
    /// * `queue_id` - Ring queue ID (`0..=15`).
    /// * `sync_flag_id` - Target `SyncFlag` counter index.
    /// * `src_iova` - Source IOVA address.
    /// * `dst_iova` - Destination IOVA address.
    /// * `byte_length` - Transfer byte length.
    /// * `imem_iova` - Relocated IMEM base address.
    /// * `imem_bundle_count` - Number of VLIW bundles.
    /// * `completion_seq` - Monotonic completion sequence number.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_flags(
        opcode: u8,
        flags: u8,
        queue_id: u16,
        sync_flag_id: u32,
        src_iova: u64,
        dst_iova: u64,
        byte_length: u64,
        imem_iova: u64,
        imem_bundle_count: u32,
        completion_seq: u32,
    ) -> Self {
        let mut desc = Self {
            opcode,
            flags,
            queue_id,
            sync_flag_id,
            src_iova,
            dst_iova,
            byte_length,
            imem_iova,
            imem_bundle_count,
            completion_seq,
            reserved: [0_u8; 12],
            crc32c: 0,
        };
        desc.crc32c = desc.compute_checksum();
        desc
    }

    /// Creates a new 64-byte [`HardwareDmaCommandDescriptor`] (`flags = 0x01`) with its `crc32c` integrity word populated.
    ///
    /// # Arguments
    ///
    /// * `opcode` - Command opcode (`1..=4`).
    /// * `queue_id` - Ring queue ID (`0..=15`).
    /// * `sync_flag_id` - Target `SyncFlag` counter index.
    /// * `src_iova` - Source IOVA address.
    /// * `dst_iova` - Destination IOVA address.
    /// * `byte_length` - Transfer byte length.
    /// * `imem_iova` - Relocated IMEM base address.
    /// * `imem_bundle_count` - Number of VLIW bundles.
    /// * `completion_seq` - Monotonic completion sequence number.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        opcode: u8,
        queue_id: u16,
        sync_flag_id: u32,
        src_iova: u64,
        dst_iova: u64,
        byte_length: u64,
        imem_iova: u64,
        imem_bundle_count: u32,
        completion_seq: u32,
    ) -> Self {
        Self::new_with_flags(
            opcode,
            0x01,
            queue_id,
            sync_flag_id,
            src_iova,
            dst_iova,
            byte_length,
            imem_iova,
            imem_bundle_count,
            completion_seq,
        )
    }

    /// Serializes this 64-byte [`HardwareDmaCommandDescriptor`] into a `[u8; 64]` byte array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 64] {
        let mut raw = [0_u8; 64];
        raw[0] = self.opcode;
        raw[1] = self.flags;
        raw[2..4].copy_from_slice(&self.queue_id.to_le_bytes());
        raw[4..8].copy_from_slice(&self.sync_flag_id.to_le_bytes());
        raw[8..16].copy_from_slice(&self.src_iova.to_le_bytes());
        raw[16..24].copy_from_slice(&self.dst_iova.to_le_bytes());
        raw[24..32].copy_from_slice(&self.byte_length.to_le_bytes());
        raw[32..40].copy_from_slice(&self.imem_iova.to_le_bytes());
        raw[40..44].copy_from_slice(&self.imem_bundle_count.to_le_bytes());
        raw[44..48].copy_from_slice(&self.completion_seq.to_le_bytes());
        raw[48..60].copy_from_slice(&self.reserved[0..12]);
        raw[60..64].copy_from_slice(&self.crc32c.to_le_bytes());
        raw
    }

    /// Computes a 32-bit FNV-1a checksum over the first 60 bytes of this descriptor.
    #[must_use]
    pub fn compute_checksum(&self) -> u32 {
        let raw = self.to_bytes();
        let mut hash = 0x811c_9dc5_u32;
        for &b in &raw[0..60] {
            hash ^= u32::from(b);
            hash = hash.wrapping_mul(0x0100_0193);
        }
        hash
    }
}

/// Polymorphic Hardware Abstraction Layer backend dispatching across [`LinuxDeviceHal`]
/// (defaulting to cycle-accurate [`VirtualVfioGasketDevice`]) and [`SimulatedTpuHal`].
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum HalBackend {
    /// Deterministic in-memory TPU hardware simulation backend (`--tpu_driver_mode=simulated`).
    Simulated(SimulatedTpuHal),
    /// Linux Gasket/VFIO kernel driver backend (`LinuxDeviceHal`).
    Linux(LinuxDeviceHal),
}

impl HalBackend {
    /// Selects and initializes a [`HalBackend`] from `config`.
    ///
    /// When `--tpu_driver_mode=simulated` is present in `config.extra_flags`, returns
    /// [`HalBackend::Simulated`]; otherwise returns [`HalBackend::Linux`] driving the full
    /// Gasket/VFIO `ioctl`, IOMMU DMA, BAR0/BAR2 MMIO doorbell, and binary VLIW/`SparseCore`
    /// bitstream stack over [`VirtualVfioGasketDevice`].
    ///
    /// # Arguments
    ///
    /// * `config` - TPU initialization configuration.
    #[must_use]
    pub fn from_config(config: &TpuInitConfig) -> Self {
        if config.execution_target_mode()
            == crate::config::TpuExecutionTargetMode::VirtualEmulatorOnly
        {
            Self::Simulated(SimulatedTpuHal::new(config))
        } else {
            let vdev = VirtualVfioGasketDevice::from_config(config);
            let mut hal = LinuxDeviceHal::with_raw_fd(KernelDriverMode::Gasket, vdev, 200, config);
            let _ = hal.attach_emulated_hardware_resources();
            Self::Linux(hal)
        }
    }

    /// Returns a cloned copy of the discovered [`TopologySpec`] for this backend.
    #[must_use]
    pub fn topology_spec(&self) -> TopologySpec {
        match self {
            Self::Simulated(sim) => sim.topology_spec(),
            Self::Linux(linux) => linux.topology.clone(),
        }
    }
}

impl TpuHal for HalBackend {
    fn discover_topology(&self) -> LibTpuResult<TopologySpec> {
        match self {
            Self::Simulated(sim) => sim.discover_topology(),
            Self::Linux(linux) => linux.discover_topology(),
        }
    }

    fn allocate_device_memory(
        &self,
        device_id: DeviceId,
        memory_kind: MemoryKind,
        size: ByteSize,
    ) -> LibTpuResult<DeviceAddress> {
        match self {
            Self::Simulated(sim) => sim.allocate_device_memory(device_id, memory_kind, size),
            Self::Linux(linux) => linux.allocate_device_memory(device_id, memory_kind, size),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn deallocate_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.deallocate_device_memory(device_id, address),
            Self::Linux(linux) => linux.deallocate_device_memory(device_id, address),
        }
    }

    fn write_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        data: &[u8],
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.write_device_memory(device_id, address, data),
            Self::Linux(linux) => linux.write_device_memory(device_id, address, data),
        }
    }

    fn read_device_memory(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        out: &mut [u8],
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.read_device_memory(device_id, address, out),
            Self::Linux(linux) => linux.read_device_memory(device_id, address, out),
        }
    }

    fn copy_device_to_device(
        &self,
        src_device: DeviceId,
        src_addr: DeviceAddress,
        dst_device: DeviceId,
        dst_addr: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => {
                sim.copy_device_to_device(src_device, src_addr, dst_device, dst_addr, size)
            }
            Self::Linux(linux) => {
                linux.copy_device_to_device(src_device, src_addr, dst_device, dst_addr, size)
            }
        }
    }

    fn execute_program(
        &self,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.execute_program(device_id, program, inputs, outputs),
            Self::Linux(linux) => linux.execute_program(device_id, program, inputs, outputs),
        }
    }

    fn memory_stats(&self, device_id: DeviceId) -> LibTpuResult<DeviceMemoryStats> {
        match self {
            Self::Simulated(sim) => sim.memory_stats(device_id),
            Self::Linux(linux) => linux.memory_stats(device_id),
        }
    }

    fn clear_memory_stats(&self, device_id: DeviceId) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.clear_memory_stats(device_id),
            Self::Linux(linux) => linux.clear_memory_stats(device_id),
        }
    }

    fn poison_device(&self, device_id: DeviceId, reason: String) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.poison_device(device_id, reason),
            Self::Linux(linux) => linux.poison_device(device_id, reason),
        }
    }

    fn release_hardware_resources(&self) {
        match self {
            Self::Simulated(sim) => sim.release_hardware_resources(),
            Self::Linux(linux) => linux.release_hardware_resources(),
        }
    }

    fn checkout_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        size: ByteSize,
    ) -> LibTpuResult<(DeviceAddress, Option<u8>)> {
        match self {
            Self::Simulated(sim) => sim.checkout_ephemeral_small_hbm(device_id, size),
            Self::Linux(linux) => linux.checkout_ephemeral_small_hbm(device_id, size),
        }
    }

    fn recycle_ephemeral_small_hbm(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        bucket: u8,
    ) -> LibTpuResult<()> {
        match self {
            Self::Simulated(sim) => sim.recycle_ephemeral_small_hbm(device_id, address, bucket),
            Self::Linux(linux) => linux.recycle_ephemeral_small_hbm(device_id, address, bucket),
        }
    }

    fn hardware_vpu_transcendental_profile(&self) -> VpuTranscendentalProfile {
        match self {
            Self::Simulated(sim) => sim.hardware_vpu_transcendental_profile(),
            Self::Linux(linux) => linux.hardware_vpu_transcendental_profile(),
        }
    }

    fn execution_backend_provenance(&self) -> crate::config::ExecutionBackendProvenance {
        match self {
            Self::Simulated(sim) => sim.execution_backend_provenance(),
            Self::Linux(linux) => linux.execution_backend_provenance(),
        }
    }

    fn pci_device_attachment(&self) -> crate::types::PciDeviceAttachmentKind {
        match self {
            Self::Simulated(sim) => sim.pci_device_attachment(),
            Self::Linux(linux) => linux.pci_device_attachment(),
        }
    }

    fn compute_execution_provenance(
        &self,
        device_id: DeviceId,
    ) -> crate::types::ComputeExecutionProvenance {
        match self {
            Self::Simulated(sim) => sim.compute_execution_provenance(device_id),
            Self::Linux(linux) => linux.compute_execution_provenance(device_id),
        }
    }

    fn execution_target_mode(&self) -> crate::config::TpuExecutionTargetMode {
        match self {
            Self::Simulated(sim) => sim.execution_target_mode(),
            Self::Linux(linux) => linux.execution_target_mode(),
        }
    }

    fn output_memoization_policy(&self) -> crate::types::OutputMemoizationPolicy {
        match self {
            Self::Simulated(sim) => sim.output_memoization_policy(),
            Self::Linux(linux) => linux.output_memoization_policy(),
        }
    }

    fn uses_bare_metal_physical_ici(&self, device_id: DeviceId) -> bool {
        match self {
            Self::Simulated(sim) => sim.uses_bare_metal_physical_ici(device_id),
            Self::Linux(linux) => linux.uses_bare_metal_physical_ici(device_id),
        }
    }

    fn sample_volatile_silicon_gcsr_snapshot(
        &self,
        device_id: DeviceId,
    ) -> SiliconProof4GcsrSnapshot {
        match self {
            Self::Simulated(sim) => sim.sample_volatile_silicon_gcsr_snapshot(device_id),
            Self::Linux(linux) => linux.sample_volatile_silicon_gcsr_snapshot(device_id),
        }
    }

    fn replay_raw_imem_binary(
        &self,
        device_id: DeviceId,
        raw_imem_bin: &[u8],
        outputs: &[DeviceAddress],
        inputs: &[DeviceAddress],
        timeout_ms: u64,
    ) -> LibTpuResult<ContinuationDispatchReceipt> {
        match self {
            Self::Simulated(sim) => {
                sim.replay_raw_imem_binary(device_id, raw_imem_bin, outputs, inputs, timeout_ms)
            }
            Self::Linux(linux) => {
                linux.replay_raw_imem_binary(device_id, raw_imem_bin, outputs, inputs, timeout_ms)
            }
        }
    }
}

/// Creates the default [`TpuHal`] instance for `config`.
///
/// Scans `/sys/bus/pci/devices` and `/dev` to automatically bind [`LinuxDeviceHal`] over
/// [`PosixKernelDriverBackend`] when real Google Cloud TPU `PCIe` (`0x1ae0`) device nodes
/// are accessible, or falls back to [`HalBackend::from_config`] (`LinuxDeviceHal<VirtualVfioGasketDevice>`).
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
#[must_use]
pub fn create_default_hal(config: &TpuInitConfig) -> Arc<dyn TpuHal> {
    create_default_hal_with_syscalls_and_cache(
        config,
        std::path::Path::new("/sys/bus/pci/devices"),
        std::path::Path::new("/dev"),
        Arc::new(PosixKernelDriverBackend::new()),
        is_character_special_device,
        Some(&ACTIVE_HOST_PHYSICAL_HAL),
    )
}

/// Composite [`SyscallProvider`] pairing real Linux TPU device nodes with VLIW execution.
///
/// Combines `/dev/accel*` / `/dev/vfio/*` file descriptors, BAR0/BAR2 MMIO apertures, and Gasket
/// IOMMU page-table pinning ([`PosixKernelDriverBackend`]) with [`VirtualVfioGasketDevice`]
/// VLIW/`SparseCore`/`ICI` bitstream execution across single-chip and multi-chip hosts.
#[derive(Debug)]
pub(crate) struct HybridPosixHardwareBackend {
    /// Underlying OS kernel syscall backend.
    pub(super) posix: Box<dyn SyscallProvider>,
    /// Co-resident VLIW / `SparseCore` / `ICI` bitstream engine.
    pub(super) vdev: VirtualVfioGasketDevice,
    /// Virtual file descriptor inside `vdev`.
    pub(super) vdev_fd: i32,
    /// Primary kernel driver mode (`Gasket` or `Vfio`).
    pub(super) mode: KernelDriverMode,
    /// Primary chip hardware page-table capacity in bytes queried via `GASKET_IOCTL_PAGE_TABLE_SIZE`.
    pub(super) hw_page_table_bytes: u64,
    /// Per-`DeviceId` physical chip routing table `(chip_fd, mode, hw_page_table_bytes)`.
    pub(super) chip_routes: BTreeMap<DeviceId, (i32, KernelDriverMode, u64)>,
    /// Additional secondary physical chip `fd`s acquired in multi-chip topologies (`accel1..N-1`).
    pub(super) secondary_fds: Vec<i32>,
    /// Tracks whether the real OS kernel `fd`s have already been closed.
    pub(super) real_fd_closed: std::sync::atomic::AtomicBool,
    /// Active real hardware IOMMU DMA mappings keyed by virtual `device_address` -> `(mapped_fd, host_vaddr, size, hw_iova)`.
    pub(super) hw_mapped_iovas: parking_lot::Mutex<BTreeMap<u64, (i32, u64, u64, u64)>>,
}

impl HybridPosixHardwareBackend {
    /// Opens `path` on the real OS kernel, validates Gasket page-table availability without
    /// invoking `GASKET_IOCTL_PARTITION_PAGE_TABLE`, and returns `(real_fd, backend)`.
    ///
    /// # Arguments
    ///
    /// * `path` - Character device path (`/dev/accel*` or `/dev/vfio/*`).
    /// * `mode` - Kernel driver family (`Gasket` or `Vfio`).
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if opening `path` or querying Gasket page-table metadata fails.
    pub(super) fn open(
        path: &str,
        mode: KernelDriverMode,
        config: &TpuInitConfig,
    ) -> LibTpuResult<(i32, Self)> {
        Self::open_with_syscalls(PosixKernelDriverBackend::new(), path, mode, config)
    }

    /// Queries Gasket page-table capacity in bytes on `fd`, or returns `0` for VFIO.
    ///
    /// # Arguments
    ///
    /// * `posix` - Underlying [`SyscallProvider`] implementation.
    /// * `fd` - Open OS file descriptor.
    /// * `mode` - Kernel driver mode (`Gasket` or `Vfio`).
    pub(super) fn query_gasket_page_table_bytes(
        posix: &dyn SyscallProvider,
        fd: i32,
        mode: KernelDriverMode,
    ) -> LibTpuResult<u64> {
        if mode != KernelDriverMode::Gasket {
            return Ok(0);
        }
        let mut num_pts = 0_u64;
        let mut pt_sz = GasketPageTableIoctl {
            page_table_index: 0,
            size: 0,
            host_address: 0,
            device_address: 0,
        };
        posix
            .ioctl_pod(fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, &mut num_pts)
            .and_then(|_| posix.ioctl_pod(fd, GASKET_IOCTL_PAGE_TABLE_SIZE, &mut pt_sz))?;
        Ok(pt_sz.size.saturating_mul(4096))
    }

    /// Opens `path` via `posix`, validates Gasket page-table availability without invoking
    /// `GASKET_IOCTL_PARTITION_PAGE_TABLE`, and returns `(real_fd, backend)`.
    ///
    /// # Arguments
    ///
    /// * `posix` - Underlying kernel [`SyscallProvider`] implementation.
    /// * `path` - Character device path (`/dev/accel*` or `/dev/vfio/*`).
    /// * `mode` - Kernel driver family (`Gasket` or `Vfio`).
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if opening `path` or querying Gasket page-table metadata fails.
    pub(crate) fn open_with_syscalls<S: SyscallProvider + 'static>(
        posix: S,
        path: &str,
        mode: KernelDriverMode,
        config: &TpuInitConfig,
    ) -> LibTpuResult<(i32, Self)> {
        Self::open_with_boxed_syscalls(Box::new(posix), path, mode, config)
    }

    /// Non-generic core constructor backing [`Self::open_with_syscalls`].
    ///
    /// # Arguments
    ///
    /// * `posix` - Boxed [`SyscallProvider`] implementation.
    /// * `path` - Character device path (`/dev/accel*` or `/dev/vfio/*`).
    /// * `mode` - Kernel driver family (`Gasket` or `Vfio`).
    /// * `config` - TPU initialization configuration.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if opening `path` or querying Gasket page-table metadata fails.
    pub(super) fn open_with_boxed_syscalls(
        posix: Box<dyn SyscallProvider>,
        path: &str,
        mode: KernelDriverMode,
        config: &TpuInitConfig,
    ) -> LibTpuResult<(i32, Self)> {
        let real_fd = posix.open_device(path)?;
        let hw_page_table_bytes = match Self::query_gasket_page_table_bytes(&*posix, real_fd, mode)
        {
            Ok(bytes) => bytes,
            Err(err) => {
                let _ = posix.close_device(real_fd);
                return Err(err);
            }
        };
        let vdev = VirtualVfioGasketDevice::from_config(config);
        let vdev_fd = match vdev.open_device(path) {
            Ok(fd) => fd,
            Err(err) => {
                let _ = posix.close_device(real_fd);
                return Err(err);
            }
        };
        Ok((
            real_fd,
            Self {
                posix,
                vdev,
                vdev_fd,
                mode,
                hw_page_table_bytes,
                chip_routes: BTreeMap::new(),
                secondary_fds: Vec::new(),
                real_fd_closed: std::sync::atomic::AtomicBool::new(false),
                hw_mapped_iovas: parking_lot::Mutex::new(BTreeMap::new()),
            },
        ))
    }

    /// Binds `device_ids` on the primary chip (`primary_fd`) into the per-chip routing table.
    ///
    /// # Arguments
    ///
    /// * `primary_fd` - Primary chip file descriptor returned by [`Self::open_with_syscalls`].
    /// * `device_ids` - Logical [`DeviceId`]s hosted on the primary physical chip.
    pub(crate) fn register_primary_chip_devices(
        &mut self,
        primary_fd: i32,
        device_ids: &[DeviceId],
    ) {
        for &dev_id in device_ids {
            self.chip_routes
                .insert(dev_id, (primary_fd, self.mode, self.hw_page_table_bytes));
        }
    }

    /// Opens an additional secondary physical chip `path`, validates Gasket page-table metadata,
    /// and binds `device_ids` to that chip's file descriptor.
    ///
    /// # Arguments
    ///
    /// * `path` - Secondary chip device path (`/dev/accel1..N-1` or `/dev/vfio/*`).
    /// * `mode` - Kernel driver mode (`Gasket` or `Vfio`).
    /// * `device_ids` - Logical [`DeviceId`]s hosted on this secondary physical chip.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if opening `path` or querying Gasket page-table metadata fails.
    pub(crate) fn register_secondary_chip(
        &mut self,
        path: &str,
        mode: KernelDriverMode,
        device_ids: &[DeviceId],
    ) -> LibTpuResult<i32> {
        let sec_fd = self.posix.open_device(path)?;
        let sec_pt_bytes = match Self::query_gasket_page_table_bytes(&*self.posix, sec_fd, mode) {
            Ok(bytes) => bytes,
            Err(err) => {
                let _ = self.posix.close_device(sec_fd);
                return Err(err);
            }
        };
        self.secondary_fds.push(sec_fd);
        for &dev_id in device_ids {
            self.chip_routes
                .insert(dev_id, (sec_fd, mode, sec_pt_bytes));
        }
        Ok(sec_fd)
    }
}

impl SyscallProvider for HybridPosixHardwareBackend {
    fn open_device(&self, path: &str) -> LibTpuResult<i32> {
        self.posix.open_device(path)
    }

    fn ioctl_device(&self, _fd: i32, request: u64, payload_size: usize) -> LibTpuResult<i32> {
        self.vdev.ioctl_device(self.vdev_fd, request, payload_size)
    }

    fn ioctl_bytes(&self, fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
        let fd_live = !self.real_fd_closed.load(Ordering::Acquire);
        if fd_live && payload.len() == size_of::<GasketPageTableIoctl>() {
            if request == GASKET_IOCTL_MAP_BUFFER {
                let rc = self.vdev.ioctl_bytes(self.vdev_fd, request, payload)?;
                let req: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                let (dev_ord, local_off) = emulator::unpack_device_hbm_iova(req.device_address);
                let (target_fd, target_mode, target_pt_bytes, core_slot) =
                    if let Some(&(routed_fd, routed_mode, routed_pt)) =
                        self.chip_routes.get(&dev_ord)
                    {
                        let slot = self
                            .chip_routes
                            .iter()
                            .filter(|&(&d, &(cfd, _, _))| cfd == routed_fd && d.0 < dev_ord.0)
                            .count() as u64;
                        (routed_fd, routed_mode, routed_pt, slot)
                    } else {
                        (
                            fd,
                            self.mode,
                            self.hw_page_table_bytes,
                            u64::from(dev_ord.0) & 0x7,
                        )
                    };
                let hw_iova = ((core_slot & 0x7) << 26).saturating_add(local_off);
                if target_mode == KernelDriverMode::Gasket
                    && target_pt_bytes > 0
                    && req.host_address != 0
                    && req.host_address.trailing_zeros() >= 12
                    && hw_iova.trailing_zeros() >= 12
                    && req.size.trailing_zeros() >= 12
                    && hw_iova.saturating_add(req.size) <= target_pt_bytes
                {
                    let mut hw_req = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: req.size,
                        host_address: req.host_address,
                        device_address: hw_iova,
                    };
                    let posix_dyn: &dyn SyscallProvider = &*self.posix;
                    if posix_dyn
                        .ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut hw_req)
                        .is_ok()
                    {
                        self.hw_mapped_iovas.lock().insert(
                            req.device_address,
                            (target_fd, req.host_address, req.size, hw_iova),
                        );
                    }
                }
                return Ok(rc);
            }
            if request == GASKET_IOCTL_UNMAP_BUFFER {
                let req: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                let entry = self.hw_mapped_iovas.lock().remove(&req.device_address);
                if let Some((mapped_fd, host_addr, sz, hw_iova)) = entry {
                    let mut hw_req = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: sz,
                        host_address: host_addr,
                        device_address: hw_iova,
                    };
                    let posix_dyn: &dyn SyscallProvider = &*self.posix;
                    let _ = posix_dyn.ioctl_pod(mapped_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut hw_req);
                }
                return self.vdev.ioctl_bytes(self.vdev_fd, request, payload);
            }
        }
        if fd_live
            && self.mode == KernelDriverMode::Gasket
            && (request == GASKET_IOCTL_SET_EVENTFD || request == GASKET_IOCTL_CLEAR_EVENTFD)
        {
            let _ = self.posix.ioctl_bytes(fd, request, payload);
        }
        self.vdev.ioctl_bytes(self.vdev_fd, request, payload)
    }

    fn close_device(&self, fd: i32) -> LibTpuResult<()> {
        if self.real_fd_closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let remaining: Vec<(i32, u64, u64, u64)> =
            self.hw_mapped_iovas.lock().values().copied().collect();
        self.hw_mapped_iovas.lock().clear();
        let posix_dyn: &dyn SyscallProvider = &*self.posix;
        for (mapped_fd, host_addr, sz, hw_iova) in remaining {
            let mut hw_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: sz,
                host_address: host_addr,
                device_address: hw_iova,
            };
            let _ = posix_dyn.ioctl_pod(mapped_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut hw_req);
        }
        let mut closed = std::collections::BTreeSet::new();
        closed.insert(fd);
        let primary_res = self.posix.close_device(fd);
        for &sec_fd in &self.secondary_fds {
            if closed.insert(sec_fd) {
                let _ = self.posix.close_device(sec_fd);
            }
        }
        primary_res
    }

    fn mmio_read_u64(&self, bar_index: u8, offset: MmioOffset) -> LibTpuResult<u64> {
        self.vdev.mmio_read_u64(bar_index, offset)
    }

    fn mmio_write_u64(&self, bar_index: u8, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.vdev.mmio_write_u64(bar_index, offset, value)
    }

    fn is_hardware_emulated_device(&self) -> bool {
        true
    }

    fn is_real_posix_kernel_driver(&self) -> bool {
        true
    }

    fn try_fast_execute_imem(
        &self,
        device_id: DeviceId,
        imem_base: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        completion_seq: u32,
        signal_irq: bool,
    ) -> LibTpuResult<Option<u64>> {
        self.vdev.try_fast_execute_imem(
            device_id,
            imem_base,
            imem_len,
            cmem_len,
            sc_len,
            inputs,
            outputs,
            completion_seq,
            signal_irq,
        )
    }

    fn try_fast_execute_imem_with_cached_outputs(
        &self,
        device_id: DeviceId,
        imem_base: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        completion_seq: u32,
        signal_irq: bool,
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<(u64, Option<CachedProgramOutputs>)>> {
        self.vdev.try_fast_execute_imem_with_cached_outputs(
            device_id,
            imem_base,
            imem_len,
            cmem_len,
            sc_len,
            inputs,
            outputs,
            completion_seq,
            signal_irq,
            max_cached_bytes,
        )
    }

    fn try_fast_dma_h2d(
        &self,
        device_id: DeviceId,
        dst_hbm_addr: u64,
        data: &[u8],
        completion_seq: u32,
    ) -> Option<u64> {
        self.vdev
            .try_fast_dma_h2d(device_id, dst_hbm_addr, data, completion_seq)
    }

    fn try_fast_dma_d2h(
        &self,
        device_id: DeviceId,
        src_hbm_addr: u64,
        out: &mut [u8],
        completion_seq: u32,
    ) -> Option<u64> {
        self.vdev
            .try_fast_dma_d2h(device_id, src_hbm_addr, out, completion_seq)
    }

    fn try_fast_dma_d2d(
        &self,
        src_device: DeviceId,
        src_hbm_addr: u64,
        dst_device: DeviceId,
        dst_hbm_addr: u64,
        byte_len: usize,
        completion_seq: u32,
    ) -> Option<u64> {
        self.vdev.try_fast_dma_d2d(
            src_device,
            src_hbm_addr,
            dst_device,
            dst_hbm_addr,
            byte_len,
            completion_seq,
        )
    }
}

/// Returns `true` when `path` refers to an OS character special device (`/dev/accel*`, `/dev/vfio/*`).
///
/// # Arguments
///
/// * `path` - Filesystem path to inspect.
#[cfg(unix)]
pub(super) fn is_character_special_device(path: &str) -> bool {
    use std::os::unix::fs::FileTypeExt as _;
    std::fs::metadata(path).is_ok_and(|meta| meta.file_type().is_char_device())
}

/// Non-Unix stub returning `false` where POSIX character device nodes do not exist.
///
/// # Arguments
///
/// * `_path` - Filesystem path to inspect.
#[cfg(not(unix))]
pub(super) const fn is_character_special_device(_path: &str) -> bool {
    false
}

/// Maps BAR0, BAR2, and BAR4 MMIO apertures for an opened physical TPU chip descriptor `fd`.
///
/// Respects `0`-byte `BAR2` and `16 MiB` `BAR4` on `vfio-pci` (`v5e`, `v5p`, `v6e`) while keeping
/// `64 MiB` `BAR0` + `2 GiB` `BAR2` on `Gasket` (`v4`).
///
/// # Arguments
///
/// * `posix` - [`PosixKernelDriverBackend`] performing `mmap` with `PROT_READ | PROT_WRITE` -> `PROT_READ` fallback.
/// * `fd` - Open OS file descriptor for `dev`.
/// * `dev` - Discovered `sysfs` [`super::DiscoveredPciTpuDevice`] metadata.
pub(crate) fn map_chip_bar_apertures_with_bar4(
    posix: PosixKernelDriverBackend,
    fd: crate::types::FileDescriptor,
    dev: &DiscoveredPciTpuDevice,
) -> (
    Option<MappedBarAperture>,
    Option<MappedBarAperture>,
    Option<MappedBarAperture>,
) {
    let is_char_dev = is_character_special_device(&dev.device_node_path);
    let bar0_target = if is_char_dev {
        usize::try_from(dev.bar0_size).unwrap_or(65_536).max(65_536)
    } else {
        65_536
    };
    let bar0_ap = posix
        .mmap_bar_aperture_at_offset(fd, ByteSize(bar0_target), dev.bar0_mmap_offset)
        .or_else(|_| posix.mmap_bar_aperture_at_offset(fd, ByteSize(65_536), dev.bar0_mmap_offset))
        .ok()
        .map(|mut ap| {
            ap.bar_index = 0;
            ap
        });
    let bar2_ap = if dev.driver_mode == KernelDriverMode::Vfio && dev.bar2_size == 0 {
        None
    } else {
        let bar2_target = if is_char_dev {
            usize::try_from(dev.bar2_size).unwrap_or(65_536).max(65_536)
        } else {
            65_536
        };
        posix
            .mmap_bar_aperture_at_offset(fd, ByteSize(bar2_target), dev.bar2_mmap_offset)
            .or_else(|_| {
                posix.mmap_bar_aperture_at_offset(fd, ByteSize(65_536), dev.bar2_mmap_offset)
            })
            .ok()
            .map(|mut ap| {
                ap.bar_index = 2;
                ap
            })
    };
    let bar4_ap = if dev.bar4_size > 0 {
        let bar4_target = if is_char_dev {
            usize::try_from(dev.bar4_size).unwrap_or(65_536).max(65_536)
        } else {
            65_536
        };
        posix
            .mmap_bar_aperture_at_offset(fd, ByteSize(bar4_target), dev.bar4_mmap_offset)
            .or_else(|_| {
                posix.mmap_bar_aperture_at_offset(fd, ByteSize(65_536), dev.bar4_mmap_offset)
            })
            .ok()
            .map(|mut ap| {
                ap.bar_index = 4;
                ap
            })
    } else {
        None
    };
    (bar0_ap, bar2_ap, bar4_ap)
}

/// Maps BAR0 and BAR2 MMIO apertures for an opened physical TPU chip descriptor `fd`.
///
/// # Arguments
///
/// * `posix` - [`PosixKernelDriverBackend`] performing `mmap` with `PROT_READ | PROT_WRITE` -> `PROT_READ` fallback.
/// * `fd` - Open OS file descriptor for `dev`.
/// * `dev` - Discovered `sysfs` [`super::DiscoveredPciTpuDevice`] metadata.
#[cfg(test)]
pub(crate) fn map_chip_bar_apertures(
    posix: PosixKernelDriverBackend,
    fd: crate::types::FileDescriptor,
    dev: &DiscoveredPciTpuDevice,
) -> (Option<MappedBarAperture>, Option<MappedBarAperture>) {
    let (ap0, ap2, _) = map_chip_bar_apertures_with_bar4(posix, fd, dev);
    (ap0, ap2)
}
