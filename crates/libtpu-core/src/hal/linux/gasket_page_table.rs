//! `HardwareDoorbellRing`, `GasketTwoLevelPageTable`, `PhysicalChipHandle`, and [`LinuxDeviceHal`] state.
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};

/// Reserved device IOVA base address for the internal `IMEM` / `CMEM` / `XPlane` DMA scratch buffer (`4 MiB`).
pub(super) const SCRATCH_STAGING_IOVA: u64 = 0x0040_0000;

/// Default byte capacity of the internal `IMEM` / `CMEM` / `XPlane` DMA scratch buffer (`512 KiB`).
pub(super) const SCRATCH_STAGING_BYTES: usize = 512 * 1024;

/// `PCIe` BAR0 MMIO offset for the hardware error-collector fault sources CSR (`*_error_collector_error_sources.br`).
pub const BAR0_CSR_ERROR_COLLECTOR_SOURCES: u64 = 0x0000_1020;

/// Threshold (`4 GiB`) above which [`GasketTwoLevelPageTable::register_large_weight_tensor`] selects
/// `ExtendedTwoLevel` L0/L1 page tables up to `192 GiB`.
pub const GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum hybrid short-spin window (`50` microseconds) before sleeping on MSI-X `eventfd` `poll()`.
pub(super) const HYBRID_SPIN_MAX_US: u64 = 50;

/// Discovers attached Google Cloud TPU `PCIe` functions (`0x1ae0`) from a `sysfs` PCI devices directory.
///
/// # Arguments
///
/// * `sysfs_root` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
#[must_use]
pub fn discover_pcie_tpu_devices_from_sysfs(
    sysfs_root: &std::path::Path,
) -> Vec<DiscoveredPciTpuDevice> {
    PciDeviceEnumerator::discover_from_sysfs_root(sysfs_root)
}

/// Hardware DMA & `TensorCore` command-ring queue state machine (`HardwareDoorbellRing`).
///
/// Models producer (`tail`) and consumer (`head`) ring pointers, in-flight [`HbmDmaRingDescriptor`]
/// queue entries, and `eventfd` completion notification counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareDoorbellRing {
    /// Ring buffer capacity (power-of-two descriptor count).
    pub capacity: u32,
    /// Producer tail pointer (`BAR0_CSR_HBM_DMA_RING_TAIL`).
    pub tail: u64,
    /// Consumer head pointer (`BAR0_CSR_HBM_DMA_RING_HEAD`).
    pub head: u64,
    /// Monotonic `TensorCore` doorbell ring counter.
    pub doorbell_count: u64,
    /// Monotonic `eventfd` interrupt completion signal counter.
    pub eventfd_signal_count: u64,
    /// Queued [`HbmDmaRingDescriptor`] entries awaiting completion.
    pub pending_descriptors: std::collections::VecDeque<HbmDmaRingDescriptor>,
    /// Queued 64-byte zero-copy [`HardwareDmaCommandDescriptor`] packets awaiting hardware completion.
    pub pending_packets: std::collections::VecDeque<HardwareDmaCommandDescriptor>,
}

impl Default for HardwareDoorbellRing {
    fn default() -> Self {
        Self::new(64)
    }
}

/// Gasket Address Translation Table (`ATT`) partitioning mode (`GasketPageTableMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GasketPageTableMode {
    /// Simple 1-level linear page table (`0..simple_entries`).
    SimpleLinear,
    /// Extended 2-level hierarchical L0/L1 page directory (`simple_entries..total_entries`).
    ExtendedTwoLevel,
}

/// Individual virtual-to-physical page mapping in a [`GasketTwoLevelPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GasketPageTableEntry {
    /// Device I/O Virtual Address (`IOVA`).
    pub iova: u64,
    /// Host user-space virtual address (`vaddr`) or `dma_buf` backing token.
    pub host_vaddr: u64,
    /// Mapped byte length (page-aligned to `4096` bytes).
    pub size_bytes: u64,
    /// Level-0 directory index (`0..num_total_entries`).
    pub l0_index: u32,
    /// Level-1 leaf index (`0` for simple linear entries, `0..512` for extended 2-level entries).
    pub l1_index: u32,
    /// Reference count (incremented by `dma_buf` exports).
    pub ref_count: u32,
    /// Optional exported/imported Linux `dma_buf` file descriptor.
    pub dmabuf_fd: Option<i32>,
}

/// Hierarchical 2-level Gasket Address Translation Table (`GasketTwoLevelPageTable`) managing simple linear and extended 2-level L0/L1 page mappings and `dma_buf`
///
/// zero-copy file descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GasketTwoLevelPageTable {
    /// Page table index (`0` for `TensorCore 0`).
    pub page_table_index: u32,
    /// Total L0 directory capacity (`e.g. 4096`).
    pub total_entries: u32,
    /// Partition split index: `[0..simple_entries)` are simple linear, `[simple_entries..total_entries)` are extended 2-level.
    pub simple_entries: u32,
    /// Active mappings keyed by starting `iova`.
    pub entries: BTreeMap<u64, GasketPageTableEntry>,
}

impl GasketTwoLevelPageTable {
    /// Creates a new [`GasketTwoLevelPageTable`] partitioned with `simple_entries` linear slots
    /// out of `total_entries`.
    ///
    /// # Arguments
    ///
    /// * `page_table_index` - Hardware page table index.
    /// * `total_entries` - Total L0 entries.
    /// * `simple_entries` - Number of simple linear entries (`<= total_entries`).
    #[must_use]
    pub fn new(page_table_index: u32, total_entries: u32, simple_entries: u32) -> Self {
        let total = total_entries.max(64);
        let simple = simple_entries.min(total);
        Self {
            page_table_index,
            total_entries: total,
            simple_entries: simple,
            entries: BTreeMap::new(),
        }
    }

    /// Repartitions the split between simple linear and extended 2-level entries (`GASKET_IOCTL_PARTITION_PAGE_TABLE`).
    ///
    /// # Arguments
    ///
    /// * `simple_entries` - New simple linear slot count (`<= self.total_entries`).
    pub fn partition(&mut self, simple_entries: u32) {
        self.simple_entries = simple_entries.min(self.total_entries);
    }

    /// Maps a virtual `iova` range of `size_bytes` to `host_vaddr` in either the simple linear
    /// or extended 2-level L0/L1 table (`mode`).
    ///
    /// # Arguments
    ///
    /// * `iova` - Target device IOVA address.
    /// * `host_vaddr` - Host user-space virtual address.
    /// * `size_bytes` - Mapping byte size.
    /// * `mode` - [`GasketPageTableMode`] (`SimpleLinear` vs `ExtendedTwoLevel`).
    pub fn map_pages(
        &mut self,
        iova: u64,
        host_vaddr: u64,
        size_bytes: u64,
        mode: GasketPageTableMode,
    ) -> GasketPageTableEntry {
        let page_num64 = iova >> 12;
        let (l0_index, l1_index) = match mode {
            GasketPageTableMode::SimpleLinear => {
                let cap = u64::from(self.simple_entries.max(1));
                #[allow(clippy::cast_possible_truncation)]
                let l0 = (page_num64 % cap) as u32;
                (l0, 0)
            }
            GasketPageTableMode::ExtendedTwoLevel => {
                let ext_cap = u64::from(
                    self.total_entries
                        .saturating_sub(self.simple_entries)
                        .max(1),
                );
                #[allow(clippy::cast_possible_truncation)]
                let l0 = self.simple_entries + ((page_num64 / 512) % ext_cap) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let l1 = (page_num64 & 511) as u32;
                (l0, l1)
            }
        };
        let entry = GasketPageTableEntry {
            iova,
            host_vaddr,
            size_bytes: size_bytes.max(4096),
            l0_index,
            l1_index,
            ref_count: 1,
            dmabuf_fd: None,
        };
        self.entries.insert(iova, entry);
        entry
    }

    /// Unmaps the entry at `iova`, returning the removed [`GasketPageTableEntry`] if present.
    ///
    /// # Arguments
    ///
    /// * `iova` - Device IOVA address to unmap.
    pub fn unmap_pages(&mut self, iova: u64) -> Option<GasketPageTableEntry> {
        self.entries.remove(&iova)
    }

    /// Translates a virtual `iova` (plus optional intra-buffer offset) to `(host_vaddr, GasketPageTableEntry)`.
    ///
    /// # Arguments
    ///
    /// * `iova_query` - Device IOVA address to translate.
    #[must_use]
    pub fn translate_iova(&self, iova_query: u64) -> Option<(u64, GasketPageTableEntry)> {
        let (&base_iova, &entry) = self.entries.range(..=iova_query).next_back()?;
        let delta = iova_query.saturating_sub(base_iova);
        if delta < entry.size_bytes {
            Some((entry.host_vaddr.saturating_add(delta), entry))
        } else {
            None
        }
    }

    /// Exports an existing `iova` mapping as a Linux `dma_buf` file descriptor (`dmabuf_fd`),
    /// incrementing its `ref_count` and recording `dmabuf_fd` in the page table entry.
    ///
    /// # Arguments
    ///
    /// * `iova` - Mapped device IOVA base address.
    /// * `dmabuf_fd` - Non-negative Linux `dma_buf` file descriptor.
    #[must_use]
    pub fn export_dmabuf(&mut self, iova: u64, dmabuf_fd: i32) -> Option<GasketPageTableEntry> {
        let entry = self.entries.get_mut(&iova)?;
        entry.ref_count = entry.ref_count.saturating_add(1);
        entry.dmabuf_fd = Some(dmabuf_fd);
        Some(*entry)
    }

    /// Imports an external Linux `dma_buf` file descriptor (`dmabuf_fd`) into the page table
    /// at `iova` with `size_bytes`, recording `dmabuf_fd` and setting `ref_count = 1`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target device IOVA address.
    /// * `dmabuf_fd` - Non-negative Linux `dma_buf` file descriptor.
    /// * `size_bytes` - Mapping byte size.
    /// * `mode` - [`GasketPageTableMode`] (`SimpleLinear` vs `ExtendedTwoLevel`).
    pub fn import_dmabuf(
        &mut self,
        iova: u64,
        dmabuf_fd: i32,
        size_bytes: u64,
        mode: GasketPageTableMode,
    ) -> GasketPageTableEntry {
        let host_token =
            0xD000_0000_u64.saturating_add(u64::try_from(dmabuf_fd.max(0)).unwrap_or(0));
        let mut entry = self.map_pages(iova, host_token, size_bytes, mode);
        entry.dmabuf_fd = Some(dmabuf_fd);
        self.entries.insert(iova, entry);
        entry
    }

    /// Registers a host-pinned or `dma-buf` peer-to-peer multi-gigabyte weight tensor (`4 GiB`–`192 GiB`) into this [`GasketTwoLevelPageTable`],
    ///
    /// automatically selecting `ExtendedTwoLevel` L0/L1 page directories when `size_bytes >= GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES` or `dmabuf_fd.is_some()`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target 64-bit device IOVA address (`0 .. 192 GiB`).
    /// * `host_vaddr` - Host-pinned `MAP_HUGETLB` virtual address (`0` when backed purely by `dmabuf_fd`).
    /// * `size_bytes` - Tensor byte size (`up to 192 GiB`).
    /// * `dmabuf_fd` - Optional zero-copy Linux `dma_buf` file descriptor.
    pub fn register_large_weight_tensor(
        &mut self,
        iova: u64,
        host_vaddr: u64,
        size_bytes: u64,
        dmabuf_fd: Option<i32>,
    ) -> GasketPageTableEntry {
        let mode =
            if size_bytes >= GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES || dmabuf_fd.is_some() {
                GasketPageTableMode::ExtendedTwoLevel
            } else {
                GasketPageTableMode::SimpleLinear
            };
        if let Some(fd) = dmabuf_fd {
            let mut imported = self.import_dmabuf(iova, fd, size_bytes, mode);
            if host_vaddr != 0 {
                imported.host_vaddr = host_vaddr;
                self.entries.insert(iova, imported);
            }
            imported
        } else {
            self.map_pages(iova, host_vaddr, size_bytes, mode)
        }
    }
}

impl HardwareDoorbellRing {
    /// Creates a new [`HardwareDoorbellRing`] with the given `capacity`.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of descriptors in the ring (`>= 1`).
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity: capacity.max(1),
            tail: 0,
            head: 0,
            doorbell_count: 0,
            eventfd_signal_count: 0,
            pending_descriptors: std::collections::VecDeque::new(),
            pending_packets: std::collections::VecDeque::new(),
        }
    }

    /// Submits a 64-byte [`HardwareDmaCommandDescriptor`] into this ring with an `Ordering::Release` memory fence,
    ///
    /// returning the updated producer `tail` or [`LibTpuError::DmaRingSubmissionError`] on checksum corruption or ring overflow.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical device ordinal for error reporting.
    /// * `packet` - 64-byte [`HardwareDmaCommandDescriptor`] to enqueue.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaRingSubmissionError`] if `packet` has a mismatched `crc32c`
    /// checksum or if `self.pending_packets.len() >= self.capacity as usize`.
    pub fn submit_zero_copy_packet(
        &mut self,
        device_id: u32,
        packet: HardwareDmaCommandDescriptor,
    ) -> LibTpuResult<u64> {
        if packet.crc32c != packet.compute_checksum() {
            return Err(LibTpuError::DmaRingSubmissionError {
                device_id,
                queue_index: u32::from(packet.queue_id),
                head: self.head,
                tail: self.tail,
                reason: String::from("corrupted HardwareDmaCommandDescriptor crc32c checksum"),
            });
        }
        if self.pending_packets.len() >= self.capacity as usize {
            return Err(LibTpuError::DmaRingSubmissionError {
                device_id,
                queue_index: u32::from(packet.queue_id),
                head: self.head,
                tail: self.tail,
                reason: format!("DMA descriptor ring full (capacity={})", self.capacity),
            });
        }
        fence(Ordering::Release);
        self.pending_packets.push_back(packet);
        self.tail = self.tail.wrapping_add(1);
        self.doorbell_count = self.doorbell_count.wrapping_add(1);
        Ok(self.tail)
    }

    /// Completes all queued 64-byte [`HardwareDmaCommandDescriptor`] packets with an `Ordering::Acquire`
    /// memory fence, advancing `head = tail` and returning the retired packet count.
    pub fn complete_zero_copy_packets(&mut self) -> usize {
        let count = self.pending_packets.len();
        self.pending_packets.clear();
        self.head = self.tail;
        fence(Ordering::Acquire);
        if count > 0 {
            self.eventfd_signal_count = self.eventfd_signal_count.wrapping_add(1);
        }
        count
    }

    /// Enqueues a [`HbmDmaRingDescriptor`] into the producer ring and increments `tail` and `doorbell_count`.
    ///
    /// # Arguments
    ///
    /// * `desc` - 32-byte [`HbmDmaRingDescriptor`] to submit.
    pub fn enqueue_and_ring_doorbell(&mut self, desc: HbmDmaRingDescriptor) -> u64 {
        if self.pending_descriptors.len() >= self.capacity as usize {
            let _ = self.pending_descriptors.pop_front();
            self.head = self.head.wrapping_add(1);
        }
        self.pending_descriptors.push_back(desc);
        self.tail = self.tail.wrapping_add(1);
        self.doorbell_count = self.doorbell_count.wrapping_add(1);
        self.tail
    }

    /// Drains all in-flight descriptors, advances `head` to `tail`, and increments `eventfd_signal_count`.
    pub fn process_completions_and_signal_eventfd(&mut self) -> usize {
        let completed = self.pending_descriptors.len();
        self.pending_descriptors.clear();
        self.head = self.tail;
        if completed > 0 {
            self.eventfd_signal_count = self.eventfd_signal_count.wrapping_add(1);
        }
        completed
    }
}

/// Configures a POSIX file descriptor with `O_NONBLOCK` so high-rate hardware interrupt signaling
/// never blocks the device ring processor.
///
/// # Arguments
///
/// * `fd` - Open POSIX file descriptor.
#[cfg(unix)]
pub(super) fn set_fd_nonblocking(fd: i32) {
    // SAFETY: `fcntl(fd, F_GETFL)` and `fcntl(fd, F_SETFL, ...)` are safe on any file descriptor (returning -1 on invalid fd).
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL).max(0);
        let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
    }
}

/// No-op nonblocking descriptor configuration on non-Unix hosts where event pipes are synchronized in-process.
///
/// # Arguments
///
/// * `_fd` - Virtual event descriptor handle.
#[cfg(not(unix))]
pub(super) const fn set_fd_nonblocking(_fd: i32) {}

/// Per-chip physical kernel device handle (`PhysicalChipHandle`) owned by [`LinuxDeviceHal`]
/// across multi-chip `/dev/accel0..N-1` or `/dev/vfio/*` topologies.
#[derive(Debug)]
pub struct PhysicalChipHandle {
    /// Primary logical [`DeviceId`] bound to this physical chip.
    pub device_id: DeviceId,
    /// Open OS kernel file descriptor (`FileDescriptor`).
    pub fd: crate::types::FileDescriptor,
    /// Kernel driver mode (`Gasket` or `Vfio`).
    pub mode: KernelDriverMode,
    /// Optional `mmap`-backed BAR0 CSR aperture (`MappedBarAperture`; `4 GiB` GCSR/HBM on `v5e`/`v5p`/`v6e`, `64 MiB` on `v4`).
    pub bar0_aperture: Option<MappedBarAperture>,
    /// Optional `mmap`-backed BAR2 HBM/DeepSea CSR aperture (`MappedBarAperture`; `2 GiB` on `v4`, `None` on `v5e`/`v5p`/`v6e`).
    pub bar2_aperture: Option<MappedBarAperture>,
    /// Optional `mmap`-backed BAR4 HIB/PCIe management aperture (`MappedBarAperture`; `16 MiB` on `v5e`/`v5p`/`v6e`).
    pub bar4_aperture: Option<MappedBarAperture>,
    /// Physical BAR0 base address parsed from `/sys/bus/pci/devices/<bdf>/resource`.
    pub bar0_phys_addr: u64,
    /// Physical BAR2 base address parsed from `/sys/bus/pci/devices/<bdf>/resource`.
    pub bar2_phys_addr: u64,
    /// Physical BAR4 base address parsed from `/sys/bus/pci/devices/<bdf>/resource`.
    pub bar4_phys_addr: u64,
    /// Host NUMA socket index parsed from `/sys/bus/pci/devices/<bdf>/numa_node` (`0` default).
    pub numa_node: i32,
    /// Linux IOMMU group ID parsed from `/sys/bus/pci/devices/<bdf>/iommu_group`.
    pub iommu_group: u32,
    /// Claimed POSIX device path (`/dev/accel*` or `/dev/vfio/*`).
    pub claimed_path: String,
}

/// `BAR2` aperture mapping state observed by [`LinuxDeviceHal::probe_physical_hardware_readiness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bar2ApertureStatus {
    /// `BAR2` is not currently mapped.
    Unmapped,
    /// `BAR2` is mapped read-only or smaller than the `TensorCore` CSR window.
    MappedReadOnly,
    /// `BAR2` is mapped writable (`PROT_WRITE`) and covers the `TensorCore` CSR window.
    MappedWritable,
}

/// Diagnostic readiness snapshot returned by [`LinuxDeviceHal::probe_physical_hardware_readiness`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareReadinessReport {
    /// Target logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Whether a per-chip physical handle is bound for `device_id`.
    pub has_chip_handle: bool,
    /// Whether BAR0 CSR aperture is mapped.
    pub bar0_mapped: bool,
    /// Observed `BAR2` aperture state (`Unmapped`, `MappedReadOnly`, or `MappedWritable`).
    pub bar2_status: Bar2ApertureStatus,
    /// Sampled `tc0_run_status_csr` register value.
    pub tc0_run_status: u64,
    /// Sampled `tc0_pc_csr` register value.
    pub tc0_pc: u64,
    /// Sampled `tc0_vwait_sync_flag_state_csr` register value.
    pub tc0_vwait_sync: u64,
    /// `true` when the `TensorCore` firmware sequencer reports an active/ready handshake.
    pub sequencer_ready: bool,
}

/// Monotonic slot counter assigning dedicated `4 KiB` resident `IMEM` slots (`0x0080_1000..0x009F_F000`).
pub(super) static NEXT_RESIDENT_IMEM_SLOT: AtomicU32 = AtomicU32::new(0);

/// Cached pre-encoded `TensorCore` VLIW, `.rodata` CMEM, and `SparseCore` bitstreams for a `(TpuGeneration, program_hash64)` pair,
///
/// eliminating per-step re-encoding across multi-kernel `TorchTPU` / `JAX` / `TensorFlow` training loops.
#[derive(Debug, Clone)]
pub(super) struct CachedEncodedDeviceProgram {
    /// Dedicated 4 KiB-aligned resident `IMEM` slot address inside `[0x0080_1000, 0x009F_F000]`.
    pub(super) imem_slot_iova: u64,
    /// Generation-specific relocated `TensorCore` binary VLIW bitstream.
    pub(super) gen_bitstream: Vec<u8>,
    /// Serialized `.rodata` CMEM [`CompiledProgram`] descriptor payload.
    pub(super) cmem_rodata: Vec<u8>,
    /// Optional `SparseCore` V2/V3 binary bitstream payload.
    pub(super) sc_bitstream: Vec<u8>,
    /// Required temporary HBM scratch slab byte size (`0` if none).
    pub(super) scratch_hbm_bytes: usize,
    /// Ordered `4,096`-byte aligned byte offsets within the scratch HBM slab appended to `parameter_hbm_addrs`.
    pub(super) scratch_slot_offsets: Vec<u64>,
}

/// Non-simulated Linux `Gasket` (`0xDC`) / `VFIO` (`0x3B`) Hardware Driver HAL (`LinuxDeviceHal`).
///
/// Owns per-device [`BuddySlabHbmAllocator`] physical HBM allocators, [`HugepageStagingPool`]
/// OS page-aligned host DMA staging memory, [`DmaBufPeerRegistry`] zero-copy peer imports/exports,
/// [`GasketTwoLevelPageTable`] IOVA translation tables, BAR0/BAR2 MMIO apertures, and an OS
/// `poll` + `eventfd` [`MsiXInterruptReactor`].
#[derive(Debug)]
pub struct LinuxDeviceHal {
    /// Kernel driver mode (`Gasket` or `Vfio`).
    pub mode: KernelDriverMode,
    /// Injectable syscall / `PCIe` MMIO provider (`PosixKernelDriverBackend` or `VirtualVfioGasketDevice`).
    pub syscalls: Arc<dyn SyscallProvider>,
    /// Open kernel file descriptor.
    pub device_fd: i32,
    /// Discovered hardware [`TopologySpec`].
    pub topology: TopologySpec,
    /// Mirror `PCIe` BAR0 MMIO CSR & DMA ring audit bank.
    pub mmio: EmulatedKernelDriverBackend,
    /// Optional real `mmap`-backed BAR0 [`super::MappedBarAperture`].
    pub bar0_aperture: parking_lot::Mutex<Option<MappedBarAperture>>,
    /// Optional real `mmap`-backed BAR2 HBM/VMEM [`super::MappedBarAperture`].
    pub bar2_aperture: parking_lot::Mutex<Option<MappedBarAperture>>,
    /// Optional real `mmap`-backed BAR4 `16 MiB` HIB/PCIe [`super::MappedBarAperture`] (`v5e`/`v5p`/`v6e`).
    pub bar4_aperture: parking_lot::Mutex<Option<MappedBarAperture>>,
    /// Per-device physical chip handles (`(DeviceId, fd, mode, BAR0, BAR2, claimed_path)`).
    pub chip_handles: parking_lot::Mutex<BTreeMap<DeviceId, PhysicalChipHandle>>,
    /// Whether gated opt-in physical ASIC `TensorCore`/DMA submission (`--xla_tpu_hw_dispatch=true`) is enabled.
    pub hw_dispatch_enabled: bool,
    /// Tri-state hardware dispatch policy (`ForceDisable`, `Auto`, or `ForceEnable`).
    pub hw_dispatch_mode: crate::config::HardwareDispatchMode,
    /// Configured execution target mode (`PhysicalSiliconStrict`, `PhysicalSiliconOrOfflineEmulator`, `PciAttachedHostCpu`, or `VirtualEmulatorOnly`).
    pub execution_target_mode: crate::config::TpuExecutionTargetMode,
    /// Configured pure-lineage output memoization policy (`Disabled` by default).
    pub output_memoization_policy: crate::types::OutputMemoizationPolicy,
    /// Timeout budget in milliseconds for gated physical ASIC `TensorCore` completion polling.
    pub hw_dispatch_timeout_ms: u64,
    /// Optional explicit emulated HBM capacity quota (`--xla_tpu_emulated_hbm_limit_mib=<MiB>`).
    pub emulated_hbm_quota_override: Option<crate::types::EmulatedHbmQuotaBytes>,
    /// Logical devices whose HIB/PLL/`PXC_CSRS` sequencer bring-up completed (`sequencer_ready == true`).
    pub sequencer_ready_devices: parking_lot::Mutex<std::collections::BTreeSet<DeviceId>>,
    /// Per-device classified [`crate::types::HibSiliconSecurityState`] recorded by authenticated HIB graduation.
    pub hib_security_states:
        parking_lot::Mutex<BTreeMap<DeviceId, crate::types::HibSiliconSecurityState>>,
    /// Per-device 64-byte zero-copy [`HardwareDoorbellRing`] instances for H2D/D2H transfers.
    pub doorbell_rings: parking_lot::Mutex<BTreeMap<DeviceId, HardwareDoorbellRing>>,
    /// Per-device persistent IOMMU-mapped `IMEM`/`CMEM` staging state eliminating per-`Execute` `MAP_BUFFER` churn.
    pub(super) persistent_asic_programs:
        parking_lot::Mutex<BTreeMap<DeviceId, PersistentAsicProgramStaging>>,
    /// Authentic 6-region physical HBM address-space partition map (`PhysicalHbmPartitionMap`, Phase 4 §7.1).
    pub hbm_partition_map: PhysicalHbmPartitionMap,
    /// Per-device power-of-two buddy + slab physical HBM allocators (`BuddySlabHbmAllocator`).
    pub buddy_allocators: parking_lot::Mutex<BTreeMap<DeviceId, BuddySlabHbmAllocator>>,
    /// Host `MAP_HUGETLB` / page-aligned pinned DMA staging buffer pool (`HugepageStagingPool`).
    pub hugepage_pool: parking_lot::Mutex<HugepageStagingPool>,
    /// Atomic count of currently active host-mapped staging entries inside `hugepage_pool`,
    ///
    /// enabling lock-free fast-path bypass during small H2D/D2H/dealloc operations when zero entries are active.
    pub(super) active_hugepage_stagings: std::sync::atomic::AtomicUsize,
    /// Persistent `2 MiB`-hugepage-aligned `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` BAR2 P2P window registry.
    pub bar2_p2p_registry: parking_lot::Mutex<VfioBar2ApertureRegistry>,
    /// Peer-to-peer `dma-buf` import/export registry (`DmaBufPeerRegistry`).
    pub dmabuf_registry: parking_lot::Mutex<DmaBufPeerRegistry>,
    /// Per-device IOMMU [`super::HbmRegionAllocator`] tracking mapped IOVA blocks.
    pub iommu_allocators: parking_lot::Mutex<BTreeMap<DeviceId, HbmRegionAllocator>>,
    /// Per-device 2-level [`GasketTwoLevelPageTable`] tracking mapped IOVA -> host-pinned page ranges.
    pub page_tables: parking_lot::Mutex<BTreeMap<DeviceId, GasketTwoLevelPageTable>>,
    /// Host-pinned DMA byte cache keyed by `(DeviceId, DeviceAddress)`.
    pub pinned_dma_buffers: parking_lot::Mutex<BTreeMap<(DeviceId, DeviceAddress), Vec<u8>>>,
    /// Per-HAL recycled small (`<= 64 KiB`) HBM address pool avoiding warm-step allocator lock churn.
    pub(super) ephemeral_small_hbm_pool: EphemeralSmallHbmPool,
    /// Per-device hardware poison reason (`None` = healthy, `Some(reason)` = halted/poisoned).
    pub device_poisons: parking_lot::Mutex<BTreeMap<DeviceId, Option<String>>>,
    /// Pre-mapped host DMA staging buffer (`512 KiB`) for `IMEM` / `CMEM` / `XPlane` transfers.
    pub scratch_staging: parking_lot::Mutex<Option<PinnedDmaBuffer>>,
    /// Per-device resident `IMEM`/`CMEM`/`SparseCore` bitstream tracking avoiding redundant re-uploads.
    pub(super) resident_programs: parking_lot::Mutex<BTreeMap<DeviceId, ResidentImemProgramState>>,
    /// Monotonic counter incremented on every HBM buffer deallocation to validate cached `(inputs, outputs)` lengths.
    pub(super) dealloc_epoch: std::sync::atomic::AtomicU64,
    /// Multi-kernel `(generation_code, program_hash64)` cache retaining up to `256` pre-encoded bitstreams.
    pub(super) encoded_program_cache:
        parking_lot::Mutex<BTreeMap<(u8, u64), Arc<CachedEncodedDeviceProgram>>>,
    /// Tracks `(device_id, imem_slot_iova) -> program_hash64` currently resident in device HBM.
    pub(super) uploaded_imem_slots: parking_lot::Mutex<BTreeMap<(DeviceId, u64), u64>>,
    /// Reentrant hardware command-ring, staging-pool, and BAR2 table serialization lock for multi-threaded PJRT hosts (`TorchTPU`).
    pub(super) dispatch_lock: parking_lot::ReentrantMutex<()>,
    /// Asynchronous MSI-X `eventfd` & `SyncFlag` completion reactor.
    pub completion_reactor: Arc<MsiXInterruptReactor>,
    /// Monotonic hardware command ring completion sequence generator.
    pub next_completion_seq: AtomicU32,
    /// Optional non-blocking OS `(read_fd, write_fd)` `eventfd`/pipe pair bound to MSI-X vector `0`.
    pub os_eventfd_pair: Option<(EventFdHandle, EventFdHandle)>,
    /// Tracks whether `self.device_fd` has already been closed via [`Self::close`].
    pub(super) device_closed: std::sync::atomic::AtomicBool,
    /// Optional real POSIX `/dev/accel*` or `/dev/vfio/*` path claimed in [`CLAIMED_POSIX_DEVICE_NODES`].
    pub(crate) claimed_posix_path: Option<String>,
    /// Unique HAL instance tag preventing cross-HAL address collisions in [`crate::runtime_state::SharedTpuRuntimeState`].
    pub(super) hal_instance_id: u64,
    /// Shared virtual `ICI` torus fabric backing SR-IOV guest VF bitstream execution over IOMMU-pinned staging buffers.
    pub(super) sriov_vf_ici_fabric: Arc<VirtualIciTorusFabric>,
    /// Per-device [`super::SparseHbmStore`] mirror backing SR-IOV guest VF bitstream execution over IOMMU-pinned staging buffers.
    pub(super) sriov_vf_hbms:
        parking_lot::Mutex<BTreeMap<DeviceId, Arc<parking_lot::Mutex<SparseHbmStore>>>>,
    /// `(DeviceId, base_addr)` buffers modified via host H2D DMA awaiting lazy sync into `sriov_vf_hbms`.
    pub(super) sriov_host_staged_dirty:
        parking_lot::Mutex<std::collections::BTreeSet<(DeviceId, u64)>>,
    /// `(DeviceId, base_addr)` buffers modified in-place inside `sriov_vf_hbms` awaiting lazy D2H sync.
    pub(super) sriov_device_resident_dirty:
        parking_lot::Mutex<std::collections::BTreeSet<(DeviceId, u64)>>,
    /// Per-device physical VF `FirmwareQueue` (`v5e`–`v7x`) or `Gasket` `UHI` (`v4`) HBM DMA sessions
    /// streaming multi-GiB H2D/D2H/D2D transfers through a fixed reusable bounce arena.
    pub(crate) physical_chip_dma_sessions:
        parking_lot::Mutex<BTreeMap<DeviceId, Arc<parking_lot::Mutex<PhysicalChipDmaSession>>>>,
    /// Per-device live `ContinuationEngine` (`continuation_bootloader`, `TpuProgramCache`, and
    /// `ContinuationQueueEngine`) dispatching `TensorCore` / `SparseCore` programs on physical silicon.
    pub(crate) continuation_engines:
        parking_lot::Mutex<BTreeMap<DeviceId, Arc<parking_lot::Mutex<ContinuationEngine>>>>,
    /// Process-wide [`crate::runtime_state::SharedTpuRuntimeState`] receiving live HBM, DMA, and execution telemetry.
    pub(super) runtime_state: Arc<SharedTpuRuntimeState>,
    /// Optional self-referential weak handle tracking active in-process `Arc` owners sharing this physical HAL.
    pub(super) shared_weak_self: Option<std::sync::Weak<Self>>,
    /// Number of active client/HAL leases sharing this physical HAL (excluding derived buffer/executable `Arc` clones).
    pub(super) active_client_leases: std::sync::atomic::AtomicUsize,
}

/// Cached resident `IMEM`/`CMEM`/`SparseCore` bitstream metadata on a logical [`DeviceId`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResidentImemProgramState {
    /// 64-bit FNV-1a structural fingerprint of the uploaded [`CompiledProgram`].
    pub(super) program_hash64: u64,
    /// Input parameter [`DeviceAddress`] bindings encoded in `HBM_IMEM_TENSORCORE_BASE`.
    pub(super) inputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Output [`DeviceAddress`] bindings encoded in `HBM_IMEM_TENSORCORE_BASE`.
    pub(super) outputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Input byte lengths programmed into `BAR2_INPUT_LEN_TABLE_OFFSET`.
    pub(super) in_lengths: smallvec::SmallVec<[usize; 4]>,
    /// Output byte lengths programmed into `BAR2_OUTPUT_LEN_TABLE_OFFSET`.
    pub(super) out_lengths: smallvec::SmallVec<[usize; 4]>,
    /// Active resident `IMEM` physical slot address (`HBM_IMEM_TENSORCORE_BASE` or dedicated slot).
    pub(super) imem_iova: u64,
    /// Uploaded generation-encoded `TensorCore` `IMEM` byte length.
    pub(super) imem_len: usize,
    /// Uploaded serialized `CMEM` `.rodata` byte length.
    pub(super) cmem_len: usize,
    /// Uploaded `SparseCore` V2/V3 `IMEM` byte length (`0` when dense-only).
    pub(super) sc_len: usize,
    /// Snapshot of [`LinuxDeviceHal::dealloc_epoch`] when `inputs` and `outputs` were verified in `buddy_allocators`.
    pub(super) verified_dealloc_epoch: u64,
}

/// Persistent IOMMU-mapped `IMEM` and `CMEM` staging metadata cached per [`DeviceId`] inside [`LinuxDeviceHal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PersistentAsicProgramStaging {
    /// 64-bit FNV-1a fingerprint of the compiled executable.
    pub(super) program_hash64: u64,
    /// Relocated input [`DeviceAddress`] bindings baked into `IMEM`.
    pub(super) inputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Relocated output [`DeviceAddress`] bindings baked into `IMEM`.
    pub(super) outputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Mapped `IMEM` staging capacity in bytes at `HBM_IMEM_TENSORCORE_BASE`.
    pub(super) imem_mapped_bytes: usize,
    /// Mapped `CMEM` staging capacity in bytes at `HBM_CMEM_RODATA_BASE`.
    pub(super) cmem_mapped_bytes: usize,
    /// Mapped `SparseCore` V2/V3 `IMEM` staging capacity in bytes at `HBM_IMEM_SPARSECORE_BASE` (`0` when dense-only).
    pub(super) sc_mapped_bytes: usize,
    /// Active `SparseCore` subcore bitmask (`SC0..SC3` in bits `0..4`) configured for this executable.
    pub(super) sc_subcore_mask: u8,
}

/// Deterministic graceful teardown audit summary returned by [`LinuxDeviceHal::graceful_teardown_with_sysfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsicTeardownSummary {
    /// Number of hardware compute queues (`TC0`, `TC1`, `SC0..SC3`) halted cleanly.
    pub halted_queues: u32,
    /// Number of in-flight HIB DMA ring entries drained before unmapping IOVAs.
    pub drained_dma_entries: usize,
    /// Number of active Gasket/VFIO IOVA staging mappings unmapped from the kernel IOMMU.
    pub unmapped_iova_buffers: usize,
    /// Number of `BAR0` + `BAR2` kernel VMAs unmapped (`<= 2` per chip = `<= 8` on 4-chip `v4-8`).
    pub unmapped_bar_vmas: u32,
    /// Whether `/sys/class/accel/accel*/device/is_device_owned` was verified at `0`.
    pub verified_sysfs_unowned: bool,
}

/// Computes a fast 64-bit FNV-1a structural fingerprint of `program` for resident `IMEM`/`CMEM` reuse.
///
/// # Arguments
///
/// * `program` - Compiled VLIW [`CompiledProgram`] executable.
pub(super) fn compute_program_resident_hash64(program: &CompiledProgram) -> u64 {
    if program.sealed_resident_hash64 != 0 {
        program.sealed_resident_hash64
    } else {
        program.compute_unsealed_resident_hash64()
    }
}

/// Monotonic counter assigning a unique namespace tag to each [`LinuxDeviceHal`] instance.
pub(super) static NEXT_LINUX_HAL_INSTANCE_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x0001_0000);

/// Process-wide set of currently claimed physical `/dev/accel*` and `/dev/vfio/*` device paths,
///
/// preventing concurrent [`LinuxDeviceHal`] instances within the same process (`tgid`) from colliding on the same hardware Gasket page table.
pub(super) static CLAIMED_POSIX_DEVICE_NODES: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeSet<String>>,
> = std::sync::OnceLock::new();

/// Returns the process-wide registry of claimed POSIX device node paths.
pub(super) fn claimed_posix_device_nodes()
-> &'static parking_lot::Mutex<std::collections::BTreeSet<String>> {
    CLAIMED_POSIX_DEVICE_NODES
        .get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeSet::new()))
}

/// Atomically claims `path` if not already held in-process, returning `true` on success.
///
/// # Arguments
///
/// * `path` - Filesystem path to `/dev/accel*` or `/dev/vfio/*`.
pub(crate) fn try_claim_posix_device_node(path: &str) -> bool {
    claimed_posix_device_nodes()
        .lock()
        .insert(String::from(path))
}

/// Releases a previously claimed physical device node `path`.
///
/// # Arguments
///
/// * `path` - Filesystem path previously claimed via [`try_claim_posix_device_node`].
pub(crate) fn release_claimed_posix_device_node(path: &str) {
    claimed_posix_device_nodes().lock().remove(path);
}

impl Drop for LinuxDeviceHal {
    fn drop(&mut self) {
        let tag = self.hal_instance_id.wrapping_shl(44);
        let buddy_map = self.buddy_allocators.get_mut();
        for (&(dev_id, addr), buf) in self.pinned_dma_buffers.get_mut() {
            let block_bytes = buddy_map
                .get(&dev_id)
                .and_then(|a| a.allocated_block_bytes(addr))
                .unwrap_or(buf.len() as u64);
            self.runtime_state
                .record_hbm_dealloc(dev_id, DeviceAddress(addr.0 ^ tag), block_bytes);
        }
        let _ = self.close();
        if let Some((read_fd, write_fd)) = self.os_eventfd_pair.take() {
            let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_fd, write_fd);
        }
    }
}

impl Bar0CsrReader for LinuxDeviceHal {
    fn read_chip_csr_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.syscalls.is_hardware_emulated_device() {
            self.syscalls.mmio_read_u64(0, offset)
        } else {
            Ok(self.read_bar0_csr(offset.0))
        }
    }
}
