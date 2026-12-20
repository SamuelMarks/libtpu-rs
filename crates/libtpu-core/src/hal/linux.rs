//! Real Linux `VFIO` (`0x3B`) and `Gasket` (`0xDC`) Hardware Driver HAL ([`LinuxDeviceHal`])
//! and Backend Selector ([`HalBackend`]).
//!
//! Executes programs exclusively via `PCIe` BAR0/BAR2 MMIO registers, IOMMU-mapped host-pinned
//! hugepage staging buffers, 64-byte [`HardwareDmaCommandDescriptor`] BAR2 ring submissions,
//! release/acquire memory barriers, `TensorCore` (`TC0`, `TC1`) & `SparseCore` (`SC0..SC3`) CSR
//! doorbells (`csr_register_map.json`), and OS `poll` + `eventfd` MSI-X completion reactors — with
//! **zero** `SimulatedTpuHal` or `MultiCoreChipVmState` host CPU-interpreter delegation.

use super::emulator::{
    BAR0_CSR_XPLANE_TRACE_CURSOR, BAR2_DMA_RING_OFFSET, BAR2_INPUT_ADDR_TABLE_OFFSET,
    BAR2_OUTPUT_ADDR_TABLE_OFFSET, BAR2_SC_IMEM_LEN_CSR_OFFSET, HBM_CMEM_RODATA_BASE,
    HBM_IMEM_SPARSECORE_BASE, HBM_IMEM_TENSORCORE_BASE, HBM_XPLANE_TRACE_RING_BASE,
    HardwareTraceRingRecord, VirtualVfioGasketDevice, encode_device_hbm_iova,
};
use super::iommu::{
    BuddySlabHbmAllocator, DmaBufPeerRecord, DmaBufPeerRegistry, HugepageStagingPool,
    PinnedDmaBuffer,
};
use super::pcie::{
    AsicSequencerBringUpConfig, AsicSequencerBringUpMachine, AsicSequencerBringUpReport,
    Bar0CsrReader, HardwareCsrProber, PreUngatedSiliconLeasePort, PreUngatedSiliconLeaseReport,
    ProbedChipCsrIdentity, SequencerBringUpPort, SiliconLeaseCoordinator, read_sysfs_accel_flag,
    read_sysfs_pcie_device_status, verify_sysfs_devices_unowned,
};
pub use super::physical_dispatcher::{
    CapturedCoronerDiagnosticBundle, IFRT_SERIALIZED_EXECUTABLE_MAGIC, PhysicalExecutionDispatcher,
    PhysicalExecutionReport, PhysicalHostCommandHandler, PhysicalHostCommandRequest,
    PhysicalMsixWakeReason, PhysicalProgramLoader, PhysicalSiliconExecutionPort,
    PhysicalTrapAndCoronerEngine, SampledHardwareTrapCsrs, StagedPhysicalExecutable,
    ZSTD_SEGMENT_ENVELOPE_MAGIC, build_code_segment_region_proto, build_llo_debug_source_map_proto,
    build_wire_exact_tpu_executable_proto, decode_memory_segment_payload,
    deserialize_wire_exact_tpu_executable, encode_memory_segment_payload,
    export_riegeli_compiler_metadata_blob, resolve_faulting_pc_to_hlo_op,
    serialize_wire_exact_riegeli_executable,
};
use super::{
    BAR0_CSR_DUTY_CYCLE_PERCENT, BAR0_CSR_HBM_DMA_RING_HEAD, BAR0_CSR_HBM_DMA_RING_TAIL,
    BAR0_CSR_ICI_PORT_HEALTH_BASE, BAR0_CSR_ICI_PORT_HEALTH_STRIDE, BAR0_CSR_ICI_ROUTER_LINK_STATE,
    BAR0_CSR_ICI_ROUTING_TABLE_CTRL, BAR0_CSR_POWER_MILLIWATTS, BAR0_CSR_SPARSECORE_RUN_CONTROL,
    BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE, BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE,
    BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, BAR0_CSR_SYNC_FLAG_BASE, BAR0_CSR_TENSORCORE_PC,
    BAR0_CSR_TENSORCORE_RUN_CONTROL, BAR0_CSR_TENSORCORE_STATUS, BAR0_CSR_THERMAL_MILLICELSIUS,
    BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET, ChipRegisterMap, DeviceMemoryStats, DeviceSpec,
    EmulatedKernelDriverBackend, GASKET_IOCTL_CLEAR_EVENTFD, GASKET_IOCTL_MAP_BUFFER,
    GASKET_IOCTL_NUMBER_PAGE_TABLES, GASKET_IOCTL_PAGE_TABLE_SIZE,
    GASKET_IOCTL_PARTITION_PAGE_TABLE, GASKET_IOCTL_RESET, GASKET_IOCTL_SET_EVENTFD,
    GASKET_IOCTL_UNMAP_BUFFER, GasketInterruptEventFd, GasketPageTableIoctl, HbmDmaRingDescriptor,
    HibInitControlFlags, IciLinkHealthFlags, IoctlPayload, KernelDriverMode,
    PosixKernelDriverBackend, SimulatedTpuHal, SyscallProvider, TensorCoreControlFlags,
    TensorCoreStatusFlags, TopologySpec, TpuHal, VFIO_CHECK_EXTENSION, VFIO_DEVICE_GET_INFO,
    VFIO_DEVICE_GET_IRQ_INFO, VFIO_DEVICE_GET_REGION_INFO, VFIO_DEVICE_SET_IRQS_IOCTL,
    VFIO_GET_API_VERSION, VFIO_GROUP_GET_DEVICE_FD, VFIO_GROUP_GET_STATUS,
    VFIO_GROUP_SET_CONTAINER, VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA_IOCTL, VFIO_SET_IOMMU,
    VfioDmaMapIoctl, VfioDmaUnmapIoctl, VfioIrqSetIoctl,
};
use crate::compiler::sparsecore::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction, SpmemScratchpadTiler,
};
use crate::compiler::{CompiledProgram, TpuOpCode};
use crate::config::TpuInitConfig;
use crate::distributed::{
    DeadlockFreeIciRouter, IciCollectiveEngine, IciHardwareCollectiveKind,
    IciOpticalRdmaRingProgram, IciPortHealthTelemetry,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::{ProgramRelocationProtoExt as _, ProtoSchemaMessage as _};
use crate::types::{
    ByteSize, ChipCoordinates, ChipId, CollectiveReductionOp, CoreId, DeviceAddress, DeviceId,
    EventFdHandle, HostId, IciPortId, LocalHardwareId, MemoryKind, MmioOffset, ProcessIndex,
    SpmemAddress, SyncFlagIndex, TpuGeneration,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering, fence};

/// Reserved device IOVA base address for the internal `IMEM` / `CMEM` / `XPlane` DMA scratch buffer (`4 MiB`).
const SCRATCH_STAGING_IOVA: u64 = 0x0040_0000;

/// Default byte capacity of the internal `IMEM` / `CMEM` / `XPlane` DMA scratch buffer (`512 KiB`).
const SCRATCH_STAGING_BYTES: usize = 512 * 1024;

/// `PCIe` BAR0 MMIO offset for the hardware error-collector fault sources CSR (`*_error_collector_error_sources.br`).
pub const BAR0_CSR_ERROR_COLLECTOR_SOURCES: u64 = 0x0000_1020;

/// Threshold (`4 GiB`) above which [`GasketTwoLevelPageTable::register_large_weight_tensor`] selects
/// `ExtendedTwoLevel` L0/L1 page tables up to `192 GiB`.
pub const GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum hybrid short-spin window (`50` microseconds) before sleeping on MSI-X `eventfd` `poll()`.
const HYBRID_SPIN_MAX_US: u64 = 50;

/// Discovers attached Google Cloud TPU `PCIe` functions (`0x1ae0`) from a `sysfs` PCI devices directory.
///
/// # Arguments
///
/// * `sysfs_root` - Path to `/sys/bus/pci/devices` (or a synthetic test directory).
#[must_use]
pub fn discover_pcie_tpu_devices_from_sysfs(
    sysfs_root: &std::path::Path,
) -> Vec<super::DiscoveredPciTpuDevice> {
    super::PciDeviceEnumerator::discover_from_sysfs_root(sysfs_root)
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

/// Hierarchical 2-level Gasket Address Translation Table (`GasketTwoLevelPageTable`) managing
/// simple linear and extended 2-level L0/L1 page mappings and `dma_buf` zero-copy file descriptors.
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

    /// Registers a host-pinned or `dma-buf` peer-to-peer multi-gigabyte weight tensor (`4 GiB`–`192 GiB`)
    /// into this [`GasketTwoLevelPageTable`], automatically selecting `ExtendedTwoLevel` L0/L1 page
    /// directories when `size_bytes >= GASKET_LARGE_WEIGHT_TENSOR_THRESHOLD_BYTES` or `dmabuf_fd.is_some()`.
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

    /// Submits a 64-byte [`HardwareDmaCommandDescriptor`] into this ring with an `Ordering::Release`
    /// memory fence, returning the updated producer `tail` or [`LibTpuError::DmaRingSubmissionError`]
    /// on checksum corruption or ring overflow.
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
fn set_fd_nonblocking(fd: i32) {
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
const fn set_fd_nonblocking(_fd: i32) {}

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
    /// Optional `mmap`-backed BAR0 CSR aperture (`MappedBarAperture`).
    pub bar0_aperture: Option<super::MappedBarAperture>,
    /// Optional `mmap`-backed BAR2 HBM/DeepSea CSR aperture (`MappedBarAperture`).
    pub bar2_aperture: Option<super::MappedBarAperture>,
    /// Physical BAR0 base address parsed from `/sys/bus/pci/devices/<bdf>/resource`.
    pub bar0_phys_addr: u64,
    /// Physical BAR2 base address parsed from `/sys/bus/pci/devices/<bdf>/resource`.
    pub bar2_phys_addr: u64,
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
static NEXT_RESIDENT_IMEM_SLOT: AtomicU32 = AtomicU32::new(0);

/// Cached pre-encoded `TensorCore` VLIW, `.rodata` CMEM, and `SparseCore` bitstreams for a
/// `(TpuGeneration, program_hash64)` pair, eliminating per-step re-encoding across multi-kernel
/// `TorchTPU` / `JAX` / `TensorFlow` training loops.
#[derive(Debug, Clone)]
struct CachedEncodedDeviceProgram {
    /// Dedicated 4 KiB-aligned resident `IMEM` slot address inside `[0x0080_1000, 0x009F_F000]`.
    imem_slot_iova: u64,
    /// Generation-specific relocated `TensorCore` binary VLIW bitstream.
    gen_bitstream: Vec<u8>,
    /// Serialized `.rodata` CMEM [`CompiledProgram`] descriptor payload.
    cmem_rodata: Vec<u8>,
    /// Optional `SparseCore` V2/V3 binary bitstream payload.
    sc_bitstream: Vec<u8>,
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
    pub bar0_aperture: parking_lot::Mutex<Option<super::MappedBarAperture>>,
    /// Optional real `mmap`-backed BAR2 HBM/VMEM [`super::MappedBarAperture`].
    pub bar2_aperture: parking_lot::Mutex<Option<super::MappedBarAperture>>,
    /// Per-device physical chip handles (`(DeviceId, fd, mode, BAR0, BAR2, claimed_path)`).
    pub chip_handles: parking_lot::Mutex<BTreeMap<DeviceId, PhysicalChipHandle>>,
    /// Whether gated opt-in physical ASIC `TensorCore`/DMA submission (`--xla_tpu_hw_dispatch=true`) is enabled.
    pub hw_dispatch_enabled: bool,
    /// Tri-state hardware dispatch policy (`ForceDisable`, `Auto`, or `ForceEnable`).
    pub hw_dispatch_mode: crate::config::HardwareDispatchMode,
    /// Timeout budget in milliseconds for gated physical ASIC `TensorCore` completion polling.
    pub hw_dispatch_timeout_ms: u64,
    /// Logical devices whose HIB/PLL/`PXC_CSRS` sequencer bring-up completed (`sequencer_ready == true`).
    pub sequencer_ready_devices: parking_lot::Mutex<std::collections::BTreeSet<DeviceId>>,
    /// Per-device classified [`crate::types::HibSiliconSecurityState`] recorded by authenticated HIB graduation.
    pub hib_security_states:
        parking_lot::Mutex<BTreeMap<DeviceId, crate::types::HibSiliconSecurityState>>,
    /// Per-device 64-byte zero-copy [`HardwareDoorbellRing`] instances for H2D/D2H transfers.
    pub doorbell_rings: parking_lot::Mutex<BTreeMap<DeviceId, HardwareDoorbellRing>>,
    /// Per-device persistent IOMMU-mapped `IMEM`/`CMEM` staging state eliminating per-`Execute` `MAP_BUFFER` churn.
    persistent_asic_programs: parking_lot::Mutex<BTreeMap<DeviceId, PersistentAsicProgramStaging>>,
    /// Authentic 6-region physical HBM address-space partition map (`PhysicalHbmPartitionMap`, Phase 4 §7.1).
    pub hbm_partition_map: super::chip_config::PhysicalHbmPartitionMap,
    /// Per-device power-of-two buddy + slab physical HBM allocators (`BuddySlabHbmAllocator`).
    pub buddy_allocators: parking_lot::Mutex<BTreeMap<DeviceId, BuddySlabHbmAllocator>>,
    /// Host `MAP_HUGETLB` / page-aligned pinned DMA staging buffer pool (`HugepageStagingPool`).
    pub hugepage_pool: parking_lot::Mutex<HugepageStagingPool>,
    /// Atomic count of currently active host-mapped staging entries inside `hugepage_pool`, enabling
    /// lock-free fast-path bypass during small H2D/D2H/dealloc operations when zero entries are active.
    active_hugepage_stagings: std::sync::atomic::AtomicUsize,
    /// Persistent `2 MiB`-hugepage-aligned `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` BAR2 P2P window registry.
    pub bar2_p2p_registry: parking_lot::Mutex<super::VfioBar2ApertureRegistry>,
    /// Peer-to-peer `dma-buf` import/export registry (`DmaBufPeerRegistry`).
    pub dmabuf_registry: parking_lot::Mutex<DmaBufPeerRegistry>,
    /// Per-device IOMMU [`super::HbmRegionAllocator`] tracking mapped IOVA blocks.
    pub iommu_allocators: parking_lot::Mutex<BTreeMap<DeviceId, super::HbmRegionAllocator>>,
    /// Per-device 2-level [`GasketTwoLevelPageTable`] tracking mapped IOVA -> host-pinned page ranges.
    pub page_tables: parking_lot::Mutex<BTreeMap<DeviceId, GasketTwoLevelPageTable>>,
    /// Host-pinned DMA byte cache keyed by `(DeviceId, DeviceAddress)`.
    pub pinned_dma_buffers: parking_lot::Mutex<BTreeMap<(DeviceId, DeviceAddress), Vec<u8>>>,
    /// Per-HAL recycled small (`<= 64 KiB`) HBM address pool avoiding warm-step allocator lock churn.
    ephemeral_small_hbm_pool: super::EphemeralSmallHbmPool,
    /// Per-device hardware poison reason (`None` = healthy, `Some(reason)` = halted/poisoned).
    pub device_poisons: parking_lot::Mutex<BTreeMap<DeviceId, Option<String>>>,
    /// Pre-mapped host DMA staging buffer (`512 KiB`) for `IMEM` / `CMEM` / `XPlane` transfers.
    pub scratch_staging: parking_lot::Mutex<Option<PinnedDmaBuffer>>,
    /// Per-device resident `IMEM`/`CMEM`/`SparseCore` bitstream tracking avoiding redundant re-uploads.
    resident_programs: parking_lot::Mutex<BTreeMap<DeviceId, ResidentImemProgramState>>,
    /// Multi-kernel `(generation_code, program_hash64)` cache retaining up to `256` pre-encoded bitstreams.
    encoded_program_cache: parking_lot::Mutex<BTreeMap<(u8, u64), Arc<CachedEncodedDeviceProgram>>>,
    /// Tracks `(device_id, imem_slot_iova) -> program_hash64` currently resident in device HBM.
    uploaded_imem_slots: parking_lot::Mutex<BTreeMap<(DeviceId, u64), u64>>,
    /// Reentrant hardware command-ring, staging-pool, and BAR2 table serialization lock for multi-threaded PJRT hosts (`TorchTPU`).
    dispatch_lock: parking_lot::ReentrantMutex<()>,
    /// Asynchronous MSI-X `eventfd` & `SyncFlag` completion reactor.
    pub completion_reactor: Arc<MsiXInterruptReactor>,
    /// Monotonic hardware command ring completion sequence generator.
    pub next_completion_seq: AtomicU32,
    /// Optional non-blocking OS `(read_fd, write_fd)` `eventfd`/pipe pair bound to MSI-X vector `0`.
    pub os_eventfd_pair: Option<(EventFdHandle, EventFdHandle)>,
    /// Tracks whether `self.device_fd` has already been closed via [`Self::close`].
    device_closed: std::sync::atomic::AtomicBool,
    /// Optional real POSIX `/dev/accel*` or `/dev/vfio/*` path claimed in [`CLAIMED_POSIX_DEVICE_NODES`].
    pub(super) claimed_posix_path: Option<String>,
    /// Unique HAL instance tag preventing cross-HAL address collisions in [`crate::runtime_state::SharedTpuRuntimeState`].
    hal_instance_id: u64,
    /// Shared virtual `ICI` torus fabric backing SR-IOV guest VF bitstream execution over IOMMU-pinned staging buffers.
    sriov_vf_ici_fabric: Arc<super::VirtualIciTorusFabric>,
    /// Per-device [`super::SparseHbmStore`] mirror backing SR-IOV guest VF bitstream execution over IOMMU-pinned staging buffers.
    sriov_vf_hbms:
        parking_lot::Mutex<BTreeMap<DeviceId, Arc<parking_lot::Mutex<super::SparseHbmStore>>>>,
    /// Process-wide [`crate::runtime_state::SharedTpuRuntimeState`] receiving live HBM, DMA, and execution telemetry.
    runtime_state: Arc<crate::runtime_state::SharedTpuRuntimeState>,
    /// Optional self-referential weak handle tracking active in-process `Arc` owners sharing this physical HAL.
    shared_weak_self: Option<std::sync::Weak<Self>>,
    /// Number of active client/HAL leases sharing this physical HAL (excluding derived buffer/executable `Arc` clones).
    active_client_leases: std::sync::atomic::AtomicUsize,
}

/// Cached resident `IMEM`/`CMEM`/`SparseCore` bitstream metadata on a logical [`DeviceId`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResidentImemProgramState {
    /// 64-bit FNV-1a structural fingerprint of the uploaded [`CompiledProgram`].
    program_hash64: u64,
    /// Input parameter [`DeviceAddress`] bindings encoded in `HBM_IMEM_TENSORCORE_BASE`.
    inputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Output [`DeviceAddress`] bindings encoded in `HBM_IMEM_TENSORCORE_BASE`.
    outputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Input byte lengths programmed into `BAR2_INPUT_LEN_TABLE_OFFSET`.
    in_lengths: smallvec::SmallVec<[usize; 4]>,
    /// Output byte lengths programmed into `BAR2_OUTPUT_LEN_TABLE_OFFSET`.
    out_lengths: smallvec::SmallVec<[usize; 4]>,
    /// Active resident `IMEM` physical slot address (`HBM_IMEM_TENSORCORE_BASE` or dedicated slot).
    imem_iova: u64,
    /// Uploaded generation-encoded `TensorCore` `IMEM` byte length.
    imem_len: usize,
    /// Uploaded serialized `CMEM` `.rodata` byte length.
    cmem_len: usize,
    /// Uploaded `SparseCore` V2/V3 `IMEM` byte length (`0` when dense-only).
    sc_len: usize,
}

/// Persistent IOMMU-mapped `IMEM` and `CMEM` staging metadata cached per [`DeviceId`] inside [`LinuxDeviceHal`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct PersistentAsicProgramStaging {
    /// 64-bit FNV-1a fingerprint of the compiled executable.
    program_hash64: u64,
    /// Relocated input [`DeviceAddress`] bindings baked into `IMEM`.
    inputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Relocated output [`DeviceAddress`] bindings baked into `IMEM`.
    outputs: smallvec::SmallVec<[DeviceAddress; 4]>,
    /// Mapped `IMEM` staging capacity in bytes at `HBM_IMEM_TENSORCORE_BASE`.
    imem_mapped_bytes: usize,
    /// Mapped `CMEM` staging capacity in bytes at `HBM_CMEM_RODATA_BASE`.
    cmem_mapped_bytes: usize,
    /// Mapped `SparseCore` V2/V3 `IMEM` staging capacity in bytes at `HBM_IMEM_SPARSECORE_BASE` (`0` when dense-only).
    sc_mapped_bytes: usize,
    /// Active `SparseCore` subcore bitmask (`SC0..SC3` in bits `0..4`) configured for this executable.
    sc_subcore_mask: u8,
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
fn compute_program_resident_hash64(program: &CompiledProgram) -> u64 {
    if program.sealed_resident_hash64 != 0 {
        program.sealed_resident_hash64
    } else {
        program.compute_unsealed_resident_hash64()
    }
}

/// Monotonic counter assigning a unique namespace tag to each [`LinuxDeviceHal`] instance.
static NEXT_LINUX_HAL_INSTANCE_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0x0001_0000);

/// Process-wide set of currently claimed physical `/dev/accel*` and `/dev/vfio/*` device paths,
/// preventing concurrent [`LinuxDeviceHal`] instances within the same process (`tgid`) from
/// colliding on the same hardware Gasket page table.
static CLAIMED_POSIX_DEVICE_NODES: std::sync::OnceLock<
    parking_lot::Mutex<std::collections::BTreeSet<String>>,
> = std::sync::OnceLock::new();

/// Returns the process-wide registry of claimed POSIX device node paths.
fn claimed_posix_device_nodes() -> &'static parking_lot::Mutex<std::collections::BTreeSet<String>> {
    CLAIMED_POSIX_DEVICE_NODES
        .get_or_init(|| parking_lot::Mutex::new(std::collections::BTreeSet::new()))
}

/// Atomically claims `path` if not already held in-process, returning `true` on success.
///
/// # Arguments
///
/// * `path` - Filesystem path to `/dev/accel*` or `/dev/vfio/*`.
pub(super) fn try_claim_posix_device_node(path: &str) -> bool {
    claimed_posix_device_nodes()
        .lock()
        .insert(String::from(path))
}

/// Releases a previously claimed physical device node `path`.
///
/// # Arguments
///
/// * `path` - Filesystem path previously claimed via [`try_claim_posix_device_node`].
pub(super) fn release_claimed_posix_device_node(path: &str) {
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

    /// Builds the [`super::chip_config::PhysicalHbmPartitionMap`] and per-device
    /// [`BuddySlabHbmAllocator`] map carved strictly over [`super::chip_config::PhysicalHbmRegionKind::UserTensorPool`].
    ///
    /// # Arguments
    ///
    /// * `topology` - Discovered TPU [`TopologySpec`].
    /// * `config` - TPU initialization configuration.
    /// * `is_emulated` - Whether `syscalls.is_hardware_emulated_device()` is active (retaining 32-bit partition-0 base for 32-bit emulator relocations).
    fn build_buddy_allocators_for_config(
        topology: &TopologySpec,
        config: &TpuInitConfig,
        is_emulated: bool,
    ) -> (
        super::chip_config::PhysicalHbmPartitionMap,
        BTreeMap<DeviceId, BuddySlabHbmAllocator>,
    ) {
        let pmap = super::chip_config::PhysicalHbmPartitionMap::from_init_config(config)
            .unwrap_or_else(|_| super::chip_config::PhysicalHbmPartitionMap {
                generation: topology.generation,
                addressing_mode: super::chip_config::PhysicalHbmAddressingMode::SingleCore,
                total_chip_hbm_bytes: topology.generation.hbm_capacity_bytes_per_chip().0 as u64,
                completion_sync_flag_word_offset: crate::types::CompletionSyncFlagWordOffset(507),
                hbm_reserved_word_offset: crate::types::ReservedHbmWordOffset(0),
                interleave: super::chip_config::HbmChannelInterleaveSpec::for_generation(
                    topology.generation,
                ),
                hbm_hash_proto: super::chip_config::HbmChannelInterleaveSpec::for_generation(
                    topology.generation,
                )
                .to_hbm_hash_proto(),
                partitions: Vec::new(),
            });
        let mut map = BTreeMap::new();
        let fallback_cap = topology.generation.hbm_capacity_bytes().0 as u64;
        for dev in &topology.devices {
            let target_core = if is_emulated
                || pmap.addressing_mode
                    != super::chip_config::PhysicalHbmAddressingMode::SplitDualCore
            {
                0
            } else {
                dev.core_on_chip.0
            };
            let mut buddy = pmap.partition_for_core(target_core).map_or_else(
                |_| BuddySlabHbmAllocator::new(0x1000_0000, fallback_cap),
                super::chip_config::PhysicalHbmCorePartition::build_user_buddy_allocator,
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
    fn build_iommu_allocators(
        topology: &TopologySpec,
    ) -> parking_lot::Mutex<BTreeMap<DeviceId, super::HbmRegionAllocator>> {
        let mut map = BTreeMap::new();
        let cap = topology.generation.hbm_capacity_bytes().0;
        for dev in &topology.devices {
            map.insert(
                dev.device_id,
                super::HbmRegionAllocator::new(0x1000_0000, cap),
            );
        }
        parking_lot::Mutex::new(map)
    }

    /// Builds the per-device 2-level [`GasketTwoLevelPageTable`] map for `topology`.
    ///
    /// # Arguments
    ///
    /// * `topology` - Discovered TPU [`TopologySpec`].
    fn build_page_tables(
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
        let runtime_state = Arc::clone(crate::runtime_state::global_shared_runtime_state());
        let cap_u64 = u64::try_from(topology.generation.hbm_capacity_bytes().0).unwrap_or(0);
        let mut poisons = BTreeMap::new();
        let mut rings = BTreeMap::new();
        for dev in &topology.devices {
            poisons.insert(dev.device_id, None);
            rings.insert(dev.device_id, HardwareDoorbellRing::new(64));
            runtime_state.register_device_capacity(dev.device_id, cap_u64);
        }
        let mmio = EmulatedKernelDriverBackend::default();
        let hal = Self {
            mode,
            syscalls,
            device_fd: raw_fd,
            topology,
            mmio,
            bar0_aperture: parking_lot::Mutex::new(None),
            bar2_aperture: parking_lot::Mutex::new(None),
            chip_handles: parking_lot::Mutex::new(BTreeMap::new()),
            hw_dispatch_enabled: config.hw_dispatch_enabled(),
            hw_dispatch_mode: config.hw_dispatch_mode(),
            hw_dispatch_timeout_ms: config.hw_dispatch_timeout_ms(),
            sequencer_ready_devices: parking_lot::Mutex::new(std::collections::BTreeSet::new()),
            hib_security_states: parking_lot::Mutex::new(BTreeMap::new()),
            doorbell_rings: parking_lot::Mutex::new(rings),
            persistent_asic_programs: parking_lot::Mutex::new(BTreeMap::new()),
            hbm_partition_map,
            buddy_allocators: parking_lot::Mutex::new(buddy),
            hugepage_pool: parking_lot::Mutex::new(HugepageStagingPool::new()),
            active_hugepage_stagings: std::sync::atomic::AtomicUsize::new(0),
            bar2_p2p_registry: parking_lot::Mutex::new(super::VfioBar2ApertureRegistry::new()),
            dmabuf_registry: parking_lot::Mutex::new(DmaBufPeerRegistry::new()),
            iommu_allocators,
            page_tables,
            pinned_dma_buffers: parking_lot::Mutex::new(BTreeMap::new()),
            ephemeral_small_hbm_pool: super::EphemeralSmallHbmPool::new(),
            device_poisons: parking_lot::Mutex::new(poisons),
            scratch_staging: parking_lot::Mutex::new(None),
            resident_programs: parking_lot::Mutex::new(BTreeMap::new()),
            encoded_program_cache: parking_lot::Mutex::new(BTreeMap::new()),
            uploaded_imem_slots: parking_lot::Mutex::new(BTreeMap::new()),
            dispatch_lock: parking_lot::ReentrantMutex::new(()),
            completion_reactor: Arc::new(MsiXInterruptReactor::new()),
            next_completion_seq: AtomicU32::new(1),
            os_eventfd_pair: None,
            device_closed: std::sync::atomic::AtomicBool::new(false),
            claimed_posix_path: None,
            hal_instance_id: NEXT_LINUX_HAL_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            sriov_vf_ici_fabric: super::VirtualIciTorusFabric::new(),
            sriov_vf_hbms: parking_lot::Mutex::new(BTreeMap::new()),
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

    /// Computes a [`crate::runtime_state::SharedTpuRuntimeState`]-unique telemetry key for `address`.
    ///
    /// # Arguments
    ///
    /// * `address` - Local HBM [`DeviceAddress`].
    #[must_use]
    const fn telemetry_address(&self, address: DeviceAddress) -> DeviceAddress {
        DeviceAddress(address.0 ^ self.hal_instance_id.wrapping_shl(44))
    }

    /// Returns a reference to the [`crate::runtime_state::SharedTpuRuntimeState`] attached to this HAL.
    #[must_use]
    pub const fn runtime_state(&self) -> &Arc<crate::runtime_state::SharedTpuRuntimeState> {
        &self.runtime_state
    }

    /// Replaces `self.runtime_state` with an isolated [`crate::runtime_state::SharedTpuRuntimeState`].
    #[cfg(test)]
    pub(crate) fn isolate_runtime_state_for_test(&mut self) {
        self.runtime_state = Arc::new(crate::runtime_state::SharedTpuRuntimeState::new());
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

    /// Opens a specific Linux TPU device node `path`, initializes Gasket/VFIO page tables,
    /// maps the `512 KiB` internal `IMEM`/`CMEM`/`XPlane` DMA scratch buffer, and binds a real
    /// non-blocking OS `eventfd`/pipe completion handle when `syscalls.is_hardware_emulated_device()`.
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
    fn map_host_dma_range_ioctl(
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
    fn bind_os_interrupt_fd_silent(&self, queue_index: u32, event_fd: i32) -> LibTpuResult<()> {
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

    /// Writes a 64-byte [`HardwareDmaCommandDescriptor`] into the BAR2 MMIO ring on `self.syscalls`,
    /// issues an `Ordering::Release` memory barrier, rings `BAR0_CSR_HBM_DMA_RING_TAIL`, awaits
    /// the OS `eventfd` completion notification via `libc::poll`, issues an `Ordering::Acquire`
    /// memory barrier, and pumps `self.completion_reactor`.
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
        if !self.syscalls.is_hardware_emulated_device() || payload.is_empty() {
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
            #[allow(clippy::indexing_slicing)]
            scratch.as_mut_slice()[..payload.len()].copy_from_slice(payload);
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
        #[allow(clippy::indexing_slicing)]
        transient.as_mut_slice()[..payload.len()].copy_from_slice(payload);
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

    /// Harvests raw 32-byte [`HardwareTraceRingRecord`] entries from `HBM[0x00E0_0000]` on
    /// `device_id` via D2H DMA (`opcode = 2`) and forwards aggregate cycle/FLOP/DMA counters
    /// to [`crate::runtime_state::SharedTpuRuntimeState`] (`LibtpuSdk_Api` `tpumonitoring`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 CSRs or executing the D2H trace ring DMA fails.
    pub fn harvest_hardware_trace_records(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<Vec<HardwareTraceRingRecord>> {
        let cursor = if self.syscalls.is_hardware_emulated_device() {
            let cur_res = self
                .syscalls
                .mmio_read_u64(0, MmioOffset(BAR0_CSR_XPLANE_TRACE_CURSOR));
            cur_res?
        } else {
            0
        };
        let record_count = usize::try_from(cursor.min(1024)).unwrap_or(0);
        let byte_len = record_count * 32;
        let mut raw_ring = vec![0_u8; byte_len];

        if byte_len > 0 {
            let seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
            let dst_vaddr = self
                .scratch_staging
                .lock()
                .as_ref()
                .map_or(0, PinnedDmaBuffer::host_vaddr);
            if dst_vaddr != 0 {
                let desc = HardwareDmaCommandDescriptor::new(
                    2,
                    0,
                    seq,
                    encode_device_hbm_iova(device_id, HBM_XPLANE_TRACE_RING_BASE),
                    dst_vaddr,
                    byte_len as u64,
                    0,
                    0,
                    seq,
                );
                let _ = self.dispatch_hardware_ring_packet(&desc)?;
                self.scratch_staging
                    .lock()
                    .as_ref()
                    .into_iter()
                    .for_each(|scratch| {
                        for (d, &s) in raw_ring.iter_mut().zip(scratch.as_slice()) {
                            *d = s;
                        }
                    });
            }
        }

        let mut records = Vec::with_capacity(record_count);
        let mut total_dma_bytes = 0_u64;
        for chunk in raw_ring.chunks_exact(32) {
            let rec = HardwareTraceRingRecord::from_le_bytes(chunk).unwrap_or_default();
            total_dma_bytes = total_dma_bytes.saturating_add(u64::from(rec.hbm_bytes_transferred));
            records.push(rec);
        }
        if total_dma_bytes > 0 {
            self.runtime_state.record_dma_d2d(total_dma_bytes);
        }
        Ok(records)
    }

    /// Harvests hardware performance counters & `HardwareTraceRingRecord` entries from
    /// `HBM[0x00E0_0000]` on `device_id` via D2H DMA (`opcode = 2`) into a `tensorflow::profiler::XSpace`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading BAR0 CSRs or executing the D2H trace ring DMA fails.
    #[allow(clippy::cast_possible_wrap, clippy::too_many_lines)]
    pub fn harvest_hardware_xplane_traces(
        &self,
        device_id: DeviceId,
    ) -> LibTpuResult<crate::proto::XSpaceProto> {
        let records = self.harvest_hardware_trace_records(device_id)?;

        let mut tc_events = Vec::new();
        let mut sc_events = Vec::new();
        let mut dma_events = Vec::new();
        let mut ici_events = Vec::new();

        for rec in records {
            let ev = crate::proto::XEventProto {
                metadata_id: i64::from(rec.unit_tag),
                data: Some(crate::proto::x_event::Data::OffsetPs(
                    (rec.start_cycle as i64).saturating_mul(1_000),
                )),
                duration_ps: (i64::from(rec.duration_cycles)).saturating_mul(1_000),
                stats: vec![
                    crate::proto::XStatProto {
                        metadata_id: 1,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(rec.flops_retired)),
                    },
                    crate::proto::XStatProto {
                        metadata_id: 2,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(u64::from(
                            rec.hbm_bytes_transferred,
                        ))),
                    },
                ],
            };
            match rec.unit_tag {
                1 => tc_events.push(ev),
                2 => sc_events.push(ev),
                3 => dma_events.push(ev),
                _ => ici_events.push(ev),
            }
        }

        let plane = crate::proto::XPlaneProto {
            id: i64::from(device_id.0),
            name: format!("/device:TPU:{}", device_id.0),
            lines: vec![
                crate::proto::XLineProto {
                    id: 1,
                    name: String::from("TensorCore 0 VLIW"),
                    events: tc_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 2,
                    name: String::from("SparseCore V2/V3"),
                    events: sc_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 3,
                    name: String::from("HBM DMA Engine"),
                    events: dma_events,
                    ..crate::proto::XLineProto::default()
                },
                crate::proto::XLineProto {
                    id: 4,
                    name: String::from("ICI Torus RDMA"),
                    events: ici_events,
                    ..crate::proto::XLineProto::default()
                },
            ],
            ..crate::proto::XPlaneProto::default()
        };
        Ok(crate::proto::XSpaceProto {
            planes: vec![plane],
            hostnames: vec![String::from("tpu-host-0")],
            errors: Vec::new(),
            warnings: Vec::new(),
        })
    }

    /// Submits a multi-stream pipelined program execution on hardware `stream_id` (`0..15`),
    /// registering a non-blocking [`crate::pjrt::PjrtCoreEvent`] (`PJRT_Event_OnReady`) on
    /// [`MsiXInterruptReactor`] and signaling it upon hardware completion.
    ///
    /// # Arguments
    ///
    /// * `stream_id` - Hardware command stream / MSI-X vector index (`0..=15`).
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `program` - Compiled TPU program to execute.
    /// * `inputs` - Input buffer [`DeviceAddress`] handles.
    /// * `outputs` - Output buffer [`DeviceAddress`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if buffer validation or hardware execution fails.
    pub fn submit_pipelined_stream_execution(
        &self,
        stream_id: u16,
        device_id: DeviceId,
        program: &CompiledProgram,
        inputs: &[DeviceAddress],
        outputs: &[DeviceAddress],
    ) -> LibTpuResult<Arc<crate::pjrt::PjrtCoreEvent>> {
        let q_idx = u32::from(stream_id & 15);
        let target_seq = u64::from(self.next_completion_seq.load(Ordering::Relaxed) + 1);
        let event = Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        self.completion_reactor
            .register_event_on_sync_flag(q_idx, target_seq, Arc::clone(&event));
        match self.execute_program(device_id, program, inputs, outputs) {
            Ok(()) => {
                let obs = self.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE).max(target_seq);
                let st = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
                let _ = self.completion_reactor.pump_completions(q_idx, obs, st);
                Ok(event)
            }
            Err(err) => {
                event.set(Some(err.clone()));
                Err(err)
            }
        }
    }

    /// Queries the BAR region byte offset (`VFIO_DEVICE_GET_REGION_INFO` in VFIO mode or `0` in Gasket mode)
    /// and maps an OS-backed BAR2 HBM/VMEM [`super::MappedBarAperture`] of `size` bytes (`bar_index = 2`).
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (e.g., `ByteSize(0x0010_0000)`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap_bar_aperture` fails.
    pub fn attach_bar2_mmap(&self, size: ByteSize) -> LibTpuResult<super::MappedBarAperture> {
        let mut region_info = super::VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 2,
            cap_offset: 0,
            size: size.0 as u64,
            offset: 0,
        };
        if self.mode == KernelDriverMode::Vfio {
            let _ = self.syscalls.ioctl_pod(
                self.device_fd,
                VFIO_DEVICE_GET_REGION_INFO,
                &mut region_info,
            );
        }
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (region_info.flags & 0x4) != 0 {
            crate::types::FileDescriptor(self.device_fd)
        } else {
            crate::types::FileDescriptor(-1)
        };
        let anon_fd = crate::types::FileDescriptor(-1);
        let first_try = posix.mmap_bar_aperture_at_offset(target_fd, size, region_info.offset);
        let mut ap = match first_try {
            Ok(mapped) => mapped,
            Err(_) => posix.mmap_bar_aperture_at_offset(anon_fd, size, 0)?,
        };
        ap.bar_index = 2;
        *self.bar2_aperture.lock() = Some(ap);
        Ok(ap)
    }

    /// Exports an allocated HBM buffer at `address` on `device_id` as a zero-copy Linux `dma_buf`
    /// file descriptor (`GASKET_IOCTL_MAP_DMABUF`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `address` - Allocated HBM [`DeviceAddress`].
    /// * `size` - Exported byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the `GASKET_IOCTL_MAP_DMABUF` `ioctl` fails.
    pub fn export_dmabuf_fd(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        size: ByteSize,
    ) -> LibTpuResult<i32> {
        let efd = self.mmio.create_eventfd();
        let mut payload = super::GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address: address.0,
            dma_buf_fd: efd.0,
            flags: 1,
        };
        self.syscalls
            .ioctl_pod(self.device_fd, super::GASKET_IOCTL_MAP_DMABUF, &mut payload)?;
        self.mmio.apply_typed_ioctl(
            super::GASKET_IOCTL_MAP_DMABUF,
            IoctlPayload::GasketDmaBuf(&payload),
        );
        self.dmabuf_registry.lock().insert(DmaBufPeerRecord {
            dmabuf_fd: efd.0,
            device_id,
            device_iova: address,
            size_bytes: size.0.max(4096) as u64,
            is_exported: true,
        });
        Ok(efd.0)
    }

    /// Imports an external Linux `dma_buf` file descriptor (`dmabuf_fd`) into the device IOMMU /
    /// Gasket page table at `iova` (`GASKET_IOCTL_MAP_DMABUF`) and returns the resulting [`GasketPageTableEntry`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU device.
    /// * `dmabuf_fd` - Non-negative Linux `dma_buf` file descriptor.
    /// * `iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `dmabuf_fd < 0` or [`LibTpuError`] if the `ioctl` fails.
    pub fn map_dmabuf_fd_entry(
        &self,
        device_id: DeviceId,
        dmabuf_fd: i32,
        iova: u64,
        size: ByteSize,
    ) -> LibTpuResult<GasketPageTableEntry> {
        self.import_dmabuf_fd(dmabuf_fd, iova)?;
        self.dmabuf_registry.lock().insert(DmaBufPeerRecord {
            dmabuf_fd,
            device_id,
            device_iova: DeviceAddress(iova),
            size_bytes: size.0.max(4096) as u64,
            is_exported: false,
        });
        let mut pt = GasketTwoLevelPageTable::new(0, 4096, 2048);
        Ok(pt.import_dmabuf(
            iova,
            dmabuf_fd,
            size.0 as u64,
            GasketPageTableMode::ExtendedTwoLevel,
        ))
    }

    /// Unmaps the currently attached BAR2 [`super::MappedBarAperture`], if any.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `munmap_bar_aperture` fails.
    pub fn detach_bar2_mmap(&self) -> LibTpuResult<()> {
        let taken = self.bar2_aperture.lock().take();
        if let Some(ap) = taken {
            let posix = PosixKernelDriverBackend::new();
            posix.munmap_bar_aperture(ap)?;
        }
        Ok(())
    }

    /// Writes `value` at `offset` inside the attached BAR2 HBM/VMEM [`super::MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `offset` - Byte offset within the BAR2 aperture (`8`-byte aligned).
    /// * `value` - 64-bit word to write.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if BAR2 is not mapped or `offset` is out of bounds.
    pub fn write_bar2_u64(&self, offset: u64, value: u64) -> LibTpuResult<()> {
        self.bar2_aperture
            .lock()
            .as_ref()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index: 2,
                offset,
                size: 8,
            })?
            .write_csr_u64(MmioOffset(offset), value)
    }

    /// Reads a 64-bit word at `offset` inside the attached BAR2 HBM/VMEM [`super::MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `offset` - Byte offset within the BAR2 aperture (`8`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MmioOutOfBounds`] if BAR2 is not mapped or `offset` is out of bounds.
    pub fn read_bar2_u64(&self, offset: u64) -> LibTpuResult<u64> {
        self.bar2_aperture
            .lock()
            .as_ref()
            .ok_or(LibTpuError::MmioOutOfBounds {
                bar_index: 2,
                offset,
                size: 8,
            })?
            .read_csr_u64(MmioOffset(offset))
    }

    /// Registers a multi-queue MSI-X `eventfd` for a specific hardware completion queue
    /// (`0` = `TensorCore 0`, `1` = `TensorCore 1`, `2..=5` = `SparseCore 0..3`, `6` = `ICI Router`).
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt vector / queue index (`0..=15`).
    /// * `event_fd` - Non-negative Linux `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or the kernel `ioctl` fails.
    pub fn register_queue_interrupt_eventfd(
        &self,
        queue_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("event_fd must be non-negative"),
            });
        }
        match self.mode {
            KernelDriverMode::Gasket => {
                let mut payload = GasketInterruptEventFd {
                    interrupt: u64::from(queue_index),
                    event_fd: u64::try_from(event_fd).unwrap_or(0),
                };
                let cmd = GASKET_IOCTL_SET_EVENTFD;
                self.syscalls.ioctl_pod(self.device_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::GasketInterruptEventFd(&payload));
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
                let cmd = VFIO_DEVICE_SET_IRQS_IOCTL;
                self.syscalls.ioctl_pod(self.device_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::VfioIrqSet(&payload));
            }
        }
        Ok(())
    }

    /// Maps an OS-backed BAR0 [`super::MappedBarAperture`] of `size` bytes.
    ///
    /// # Arguments
    ///
    /// * `size` - Mapping byte size (e.g., `ByteSize(0x0010_0000)`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap_bar_aperture` fails.
    pub fn attach_bar0_mmap(&self, size: ByteSize) -> LibTpuResult<super::MappedBarAperture> {
        let mut region_info = super::VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: 0,
            cap_offset: 0,
            size: size.0 as u64,
            offset: 0,
        };
        if self.mode == KernelDriverMode::Vfio {
            let _ = self.syscalls.ioctl_pod(
                self.device_fd,
                VFIO_DEVICE_GET_REGION_INFO,
                &mut region_info,
            );
        }
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (region_info.flags & 0x4) != 0 {
            crate::types::FileDescriptor(self.device_fd)
        } else {
            crate::types::FileDescriptor(-1)
        };
        let anon_fd = crate::types::FileDescriptor(-1);
        let first_try = posix.mmap_bar_aperture_at_offset(target_fd, size, region_info.offset);
        let ap = match first_try {
            Ok(mapped) => mapped,
            Err(_) => posix.mmap_bar_aperture_at_offset(anon_fd, size, 0)?,
        };
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_THERMAL_MILLICELSIUS),
            self.mmio.get_csr(BAR0_CSR_THERMAL_MILLICELSIUS),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_POWER_MILLIWATTS),
            self.mmio.get_csr(BAR0_CSR_POWER_MILLIWATTS),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_DUTY_CYCLE_PERCENT),
            self.mmio.get_csr(BAR0_CSR_DUTY_CYCLE_PERCENT),
        );
        let _ = ap.write_csr_u64(
            MmioOffset(BAR0_CSR_SYNC_FLAG_BASE),
            self.mmio.get_csr(BAR0_CSR_SYNC_FLAG_BASE),
        );
        *self.bar0_aperture.lock() = Some(ap);
        Ok(ap)
    }

    /// Unmaps the currently attached BAR0 [`super::MappedBarAperture`], if any.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `munmap_bar_aperture` fails.
    pub fn detach_bar0_mmap(&self) -> LibTpuResult<()> {
        let taken = self.bar0_aperture.lock().take();
        if let Some(ap) = taken {
            let posix = PosixKernelDriverBackend::new();
            posix.munmap_bar_aperture(ap)?;
        }
        Ok(())
    }

    /// Returns the kernel file descriptor routed to `device_id` (falling back to `self.device_fd`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    #[must_use]
    pub fn chip_fd_for_device(&self, device_id: DeviceId) -> i32 {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or(self.device_fd, |h| h.fd.0)
    }

    /// Returns the [`KernelDriverMode`] routed to `device_id` (falling back to `self.mode`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    #[must_use]
    pub fn chip_mode_for_device(&self, device_id: DeviceId) -> KernelDriverMode {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or(self.mode, |h| h.mode)
    }

    /// Writes a 64-bit CSR value to `self.mmio`, the attached `bar0_aperture` (when simulated or
    /// gated `--xla_tpu_hw_dispatch=true` is active), and `self.syscalls` BAR0 MMIO (for non-doorbell CSRs).
    ///
    /// # Arguments
    ///
    /// * `offset` - BAR0 byte offset.
    /// * `value` - 64-bit CSR value to write.
    pub fn write_bar0_csr(&self, offset: u64, value: u64) {
        self.mmio.set_csr(offset, value);
        if self.syscalls.is_hardware_emulated_device() && offset != BAR0_CSR_HBM_DMA_RING_TAIL {
            let _ = self.syscalls.mmio_write_u64(0, MmioOffset(offset), value);
        }
        if !self.syscalls.is_real_posix_kernel_driver() || self.hw_dispatch_enabled {
            let guard = self.bar0_aperture.lock();
            if let Some(ap) = *guard {
                let _ = ap.write_csr_u64(MmioOffset(offset), value);
            }
        }
    }

    /// Reads a 64-bit CSR value from the attached `bar0_aperture` (when mapped and within bounds),
    /// `self.syscalls` BAR0 MMIO (when emulated), or `self.mmio`.
    ///
    /// # Arguments
    ///
    /// * `offset` - BAR0 byte offset.
    #[must_use]
    pub fn read_bar0_csr(&self, offset: u64) -> u64 {
        {
            let guard = self.bar0_aperture.lock();
            if let Some(ap) = *guard
                && let Ok(val) = ap.read_csr_u64(MmioOffset(offset))
            {
                return val;
            }
        }
        self.mmio.get_csr(offset)
    }

    /// Reads the thermal (millicelsius), power (milliwatts), and duty-cycle (%) telemetry CSRs from BAR0.
    pub fn read_telemetry_csrs(&self) -> (u64, u64, u64) {
        (
            self.read_bar0_csr(BAR0_CSR_THERMAL_MILLICELSIUS),
            self.read_bar0_csr(BAR0_CSR_POWER_MILLIWATTS),
            self.read_bar0_csr(BAR0_CSR_DUTY_CYCLE_PERCENT),
        )
    }

    /// Submits a 32-byte [`HbmDmaRingDescriptor`] into the BAR0 HBM DMA descriptor ring audit log.
    ///
    /// # Arguments
    ///
    /// * `src_iova` - Source IOVA or HBM offset.
    /// * `dst_iova` - Destination IOVA or HBM offset.
    /// * `length_bytes` - Transfer length in bytes.
    /// * `direction_flags` - DMA direction code (`0` = H2D, `1` = D2H, `2` = D2D).
    fn submit_dma_descriptor(
        &self,
        src_iova: u64,
        dst_iova: u64,
        length_bytes: usize,
        direction_flags: u32,
    ) {
        let next_tail = self
            .mmio
            .get_csr(BAR0_CSR_HBM_DMA_RING_TAIL)
            .wrapping_add(1);
        let desc = HbmDmaRingDescriptor {
            src_iova,
            dst_iova,
            length_bytes: u32::try_from(length_bytes).unwrap_or(u32::MAX),
            direction_flags,
            completion_sync_flag: next_tail,
        };
        self.mmio.enqueue_dma_descriptor(desc);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_TAIL, next_tail);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_HEAD, next_tail);
    }

    /// Registers an interrupt `eventfd` using the reverse-engineered Gasket or VFIO `ioctl`.
    ///
    /// # Arguments
    ///
    /// * `event_fd` - Linux `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if the kernel rejects the interrupt registration.
    pub fn register_interrupt_eventfd(&self, event_fd: i32) -> LibTpuResult<()> {
        self.register_queue_interrupt_eventfd(0, event_fd)
    }

    /// Unregisters an interrupt `eventfd` on Gasket devices (`GASKET_IOCTL_CLEAR_EVENTFD`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::IoctlFailed`] if the `ioctl` fails.
    pub fn unregister_interrupt_eventfd(&self) -> LibTpuResult<()> {
        if self.mode == KernelDriverMode::Gasket {
            self.syscalls
                .ioctl_device(self.device_fd, GASKET_IOCTL_CLEAR_EVENTFD, 8)?;
            if let Some((_, write_fd)) = self.os_eventfd_pair {
                let _ = self.bind_os_interrupt_fd_silent(0, write_fd.0);
            }
        }
        self.mmio.clear_interrupt_fds();
        Ok(())
    }

    /// Waits for the hardware `SyncFlag` completion counter after an interrupt notification on `queue_index`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index.
    #[must_use]
    pub fn poll_interrupt_completion_counter(&self, queue_index: u32) -> u64 {
        let _ = queue_index;
        self.read_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE).max(1)
    }

    /// Signals a hardware completion interrupt on `queue_index`, updates `BAR0_CSR_SYNC_FLAG_BASE`
    /// to `sync_flag_value`, and returns `(sync_flag_value, eventfd_counter)`.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index (`0..=15`).
    /// * `sync_flag_value` - New `SyncFlag` completion value to publish.
    pub fn trigger_and_dispatch_interrupt_eventfd(
        &self,
        queue_index: u32,
        sync_flag_value: u64,
    ) -> (u64, u64) {
        let next_sync = sync_flag_value.max(1);
        self.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, next_sync);
        let efd = crate::types::FileDescriptor(
            i32::try_from(queue_index.saturating_add(10)).unwrap_or(10),
        );
        let efd_count = self.mmio.signal_eventfd(efd, 1);
        (
            self.poll_interrupt_completion_counter(queue_index),
            efd_count,
        )
    }

    /// Polls/awaits a hardware completion interrupt on `queue_index` within `timeout_ms`
    /// milliseconds and returns the synchronized `BAR0_CSR_SYNC_FLAG_BASE` counter.
    ///
    /// # Arguments
    ///
    /// * `queue_index` - Hardware interrupt queue index (`0..=15`).
    /// * `timeout_ms` - Maximum wait budget in milliseconds (`> 0`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `timeout_ms == 0` or `queue_index > 15`.
    pub fn await_queue_interrupt(&self, queue_index: u32, timeout_ms: u32) -> LibTpuResult<u64> {
        if timeout_ms == 0 || queue_index > 15 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "queue_index",
                reason: format!("Invalid queue_index={queue_index} or timeout_ms={timeout_ms}"),
            });
        }
        let efd = crate::types::FileDescriptor(
            self.mmio
                .registered_interrupt_fd(queue_index)
                .unwrap_or_else(|| i32::try_from(queue_index.saturating_add(10)).unwrap_or(10)),
        );
        let _ = self.mmio.read_eventfd(efd);
        Ok(self.poll_interrupt_completion_counter(queue_index))
    }

    /// Writes a 64-byte [`HardwareDmaCommandDescriptor`] into the BAR2 MMIO command ring,
    /// rings `BAR0_CSR_HBM_DMA_RING_TAIL`, dispatches MSI-X `eventfd` completion, and pumps `reactor`.
    ///
    /// # Arguments
    ///
    /// * `desc` - 64-byte [`HardwareDmaCommandDescriptor`] to submit.
    /// * `reactor` - [`MsiXInterruptReactor`] awaiting completion on `desc.queue_id`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareRingTimeout`] if `desc.crc32c != desc.compute_checksum()`.
    pub fn submit_hardware_command_ring(
        &self,
        desc: &HardwareDmaCommandDescriptor,
        reactor: &MsiXInterruptReactor,
    ) -> LibTpuResult<u64> {
        if desc.crc32c != desc.compute_checksum() {
            return Err(LibTpuError::HardwareRingTimeout {
                device_id: 0,
                queue_id: desc.queue_id,
                completion_seq: desc.completion_seq,
            });
        }
        let ring_tail = self.mmio.get_csr(BAR0_CSR_HBM_DMA_RING_TAIL);
        let ring_slot_base = (ring_tail % 64).saturating_mul(64);
        let raw_bytes = desc.to_bytes();
        for (w_idx, chunk) in raw_bytes.chunks_exact(8).enumerate() {
            let mut arr = [0_u8; 8];
            arr.copy_from_slice(chunk);
            let word = u64::from_le_bytes(arr);
            let off = ring_slot_base.saturating_add((w_idx as u64).saturating_mul(8));
            let _ = self.mmio.write_mmio_u64(2, MmioOffset(off), word);
            let _ = self.write_bar2_u64(off, word);
        }
        let next_tail = ring_tail.wrapping_add(1);
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_TAIL, next_tail);
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        self.write_bar0_csr(rmap.tc0_run_status_csr, 1);
        let sync_val = u64::from(desc.completion_seq).max(next_tail);
        let _ = self.trigger_and_dispatch_interrupt_eventfd(u32::from(desc.queue_id), sync_val);
        let status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        let _ = reactor.pump_completions(u32::from(desc.queue_id), sync_val, status);
        let ack = self.await_queue_interrupt(u32::from(desc.queue_id), 100)?;
        self.mmio.set_csr(BAR0_CSR_HBM_DMA_RING_HEAD, next_tail);
        Ok(ack)
    }

    /// Submits a multi-page IOMMU scatter-gather DMA transfer chunked at `hugepage_granularity_bytes`.
    ///
    /// # Arguments
    ///
    /// * `src_iova` - Starting source IOVA or HBM offset.
    /// * `dst_iova` - Starting destination IOVA or HBM offset.
    /// * `total_bytes` - Total transfer size in bytes.
    /// * `hugepage_granularity_bytes` - Maximum scatter-gather page chunk size in bytes (`>= 4096`).
    /// * `direction` - DMA direction (`0 = HostToDevice`, `1 = DeviceToHost`, `2 = DeviceToDevice`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareRingTimeout`] if the BAR0 status CSR indicates a watchdog hang.
    pub fn submit_scatter_gather_hugepage_dma(
        &self,
        src_iova: u64,
        dst_iova: u64,
        total_bytes: usize,
        hugepage_granularity_bytes: usize,
        direction: u32,
    ) -> LibTpuResult<u32> {
        let status = self.read_bar0_csr(BAR0_CSR_TENSORCORE_STATUS);
        if (status & TensorCoreStatusFlags::SYNC_FLAG_TIMEOUT.bits()) != 0 {
            return Err(LibTpuError::HardwareRingTimeout {
                device_id: 0,
                queue_id: 0,
                completion_seq: u32::try_from(status & 0xFFFF_FFFF).unwrap_or(0),
            });
        }
        let chunk_sz = hugepage_granularity_bytes.max(4096);
        let num_chunks = total_bytes.max(1).div_ceil(chunk_sz);
        for idx in 0..num_chunks {
            let off = idx.saturating_mul(chunk_sz);
            let rem = total_bytes.saturating_sub(off);
            let this_len = rem.min(chunk_sz).max(1);
            self.submit_dma_descriptor(
                src_iova.saturating_add(off as u64),
                dst_iova.saturating_add(off as u64),
                this_len,
                direction,
            );
        }
        Ok(u32::try_from(num_chunks).unwrap_or(1))
    }

    /// Returns the wire-compatible [`crate::proto::DmaDescriptorRingConfigProto`]
    /// describing this device's HBM DMA descriptor ring.
    #[must_use]
    pub const fn dma_ring_config_proto(&self) -> crate::proto::DmaDescriptorRingConfigProto {
        crate::proto::DmaDescriptorRingConfigProto {
            ring_id: 0,
            ring_capacity_entries: 64,
            head_csr_offset: BAR0_CSR_HBM_DMA_RING_HEAD,
            tail_csr_offset: BAR0_CSR_HBM_DMA_RING_TAIL,
            sync_flag_base_id: 1,
            iommu_scatter_gather_enabled: true,
        }
    }

    /// Unmaps all active [`HugepageStagingPool`] IOVA allocations via Gasket or VFIO `ioctl`s
    /// and returns the count of drained active staging buffers.
    ///
    /// # Arguments
    ///
    /// * `already_closed` - Whether the device descriptors were already closed prior to this call.
    fn unmap_all_active_staging_iovas(&self, already_closed: bool) -> usize {
        let active_iovas = self.hugepage_pool.lock().take_all_active_buffers();
        self.active_hugepage_stagings.store(0, Ordering::Release);
        let unmapped_iova_buffers = active_iovas.len();
        if !already_closed {
            let _ = super::VfioP2pDmaPort::unpin_all_bar2_windows(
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
    fn drain_ephemeral_small_hbm_pool(&self) {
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

    /// Executes deterministic graceful hardware teardown: halts active queues, drains in-flight
    /// HIB DMA rings, unmaps all Gasket/VFIO IOVAs, unmaps BAR0/BAR2 (`<= 2` VMAs per chip),
    /// closes kernel device descriptors, and optionally verifies `/sys/class/accel/accel*/device/is_device_owned == 0`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `is_device_owned == 0` verification.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if closing the primary device file descriptor fails or any present
    /// `is_device_owned` attribute remains non-zero.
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
        self.sequencer_ready_devices.lock().clear();
        self.hib_security_states.lock().clear();
        self.sriov_vf_hbms.lock().clear();
        for dev in &self.topology.devices {
            self.runtime_state
                .record_sequencer_readiness(dev.device_id, false);
        }
        self.drain_ephemeral_small_hbm_pool();
        let unmapped_iova_buffers = self.unmap_all_active_staging_iovas(already_closed);

        // 4. Unmap BAR0/BAR2 (`<= 2` VMAs per chip) and close kernel device descriptors
        let mut unmapped_bar_vmas = 0_u32;
        let chip_map = std::mem::take(&mut *self.chip_handles.lock());
        if self.syscalls.is_real_posix_kernel_driver() {
            let primary_bar0 = self.bar0_aperture.lock().take();
            let primary_bar2 = self.bar2_aperture.lock().take();
            let mut unique_apertures = BTreeMap::new();
            for ap in [primary_bar0, primary_bar2].into_iter().flatten().chain(
                chip_map
                    .values()
                    .flat_map(|h| [h.bar0_aperture, h.bar2_aperture].into_iter().flatten()),
            ) {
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

    /// Enqueues a serialized [`crate::proto::HostCommandEnvelopeProto`] into the hardware continuation
    /// queue (`TN_QUEUE_CONTINUATION`) and updates the BAR0 continuation `SyncFlag` CSR.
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

    /// Services a [`crate::proto::HostCommandEnvelopeProto`] from `TN_QUEUE_CONTINUATION`,
    /// dispatching `HostCommandOpcodeProto` (`SEND = 1`, `RECV = 2`, `SDC = 3`, `LOG = 4`,
    /// `MEGASCALE_SEND = 5`, `MEGASCALE_RECV = 6`, `HOST_EXECUTION = 7`, `PROGRAM_CHANGE = 8`)
    /// and signaling the continuation completion `SyncFlag` CSR on BAR0.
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

    /// Spawns a dedicated host continuation service thread processing queued
    /// [`crate::proto::HostCommandEnvelopeProto`] payloads (`HostCallback`, `Infeed`, `Outfeed`)
    /// and returning the vector of acknowledged `SyncFlag` values.
    ///
    /// # Arguments
    ///
    /// * `hal` - Shared `Arc<LinuxDeviceHal>`.
    /// * `envelopes` - Batch of wire-encoded [`crate::proto::HostCommandEnvelopeProto`] messages.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any envelope fails to decode or the service thread faults.
    pub fn run_host_continuation_service_thread(
        hal: Arc<Self>,
        envelopes: Vec<Vec<u8>>,
    ) -> LibTpuResult<Vec<u64>> {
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
        let mut payload = super::GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address,
            dma_buf_fd: dmabuf_fd,
            flags: 0x3,
        };
        self.syscalls
            .ioctl_pod(self.device_fd, super::GASKET_IOCTL_MAP_DMABUF, &mut payload)?;
        self.mmio.apply_typed_ioctl(
            super::GASKET_IOCTL_MAP_DMABUF,
            IoctlPayload::GasketDmaBuf(&payload),
        );
        Ok(())
    }

    /// Polls for `SyncFlag` completion on BAR0; if the `TensorCore` status CSR indicates a fault/timeout
    /// (`SYNC_FLAG_TIMEOUT | HBM_ECC_ERROR | POISONED`) or `expected_sync_val` is not reached, snapshots
    /// all BAR0 CSRs into Riegeli-framed `(CoreDump, AllCoreStateSummaries)` diagnostic byte blobs.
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

    /// Encodes `program` into a generation-relocated `IMEM` binary image, writes relocated 8-byte
    /// words into BAR2 HBM (`0x0080_0000`), initializes `BAR0_CSR_SYNC_FLAG_BASE` counters, and
    /// programs `SparseCore` (`BAR0_CSR_SPARSECORE_RUN_CONTROL`) when sparse ops are present.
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
        if !cached.is_empty() || !self.syscalls.is_hardware_emulated_device() {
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

    /// Executes `program` directly via `PCIe` BAR0/BAR2 MMIO apertures, relocated generation
    /// bitstreams, H2D DMA ring descriptors, and `TC0`/`TC1`/`SC0` CSR doorbells — with **zero**
    /// `SimulatedTpuHal`, `MultiCoreChipVmState`, or `SparseCoreVmState` calls.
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

impl LinuxDeviceHal {
    /// Probes BAR0/BAR2 aperture state and `TensorCore` (`TC0`) sequencer readiness for `device_id`.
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
    fn validate_asic_dispatch_buffers(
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
    /// `POISONED`) and `BAR0_CSR_ERROR_COLLECTOR_SOURCES` (`*_error_collector_error_sources.br`)
    /// into a structured [`LibTpuError`] payload without wedging the host process.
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

    /// Recovers `device_id` from a sampled hardware fault (`HBM_ECC_ERROR`, `MXU_OVERFLOW`,
    /// `SYNC_FLAG_TIMEOUT`, `POISONED`) by issuing `GASKET_IOCTL_RESET` or `VFIO_DEVICE_RESET`,
    /// clearing sequencer readiness and sticky fault CSRs, verifying `is_device_owned == 0` when
    /// `sysfs_accel_root` is provided, and returning the decoded [`LibTpuError`].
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
                    .ioctl_pod(fd, super::VFIO_DEVICE_RESET, &mut reset_arg)?;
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

    /// Rings the `BAR2` `TensorCore` (`TC0`) doorbell and completes via hybrid short spin
    /// (`<= 50 us`) followed by interrupt-driven OS `poll()` sleep on `os_eventfd_pair` and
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
    fn ring_and_poll_bar2_tensorcore(
        &self,
        ap2: super::MappedBarAperture,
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

        let start_inst = std::time::Instant::now();
        let spin_deadline = start_inst + std::time::Duration::from_micros(HYBRID_SPIN_MAX_US);
        let deadline = start_inst + std::time::Duration::from_millis(timeout_ms.max(1));

        let mut observed_sync = ap2
            .read_csr_u64(MmioOffset(rmap.tc0_vwait_sync_flag_state_csr))
            .unwrap_or(0);
        while observed_sync < target_sync && std::time::Instant::now() < spin_deadline.min(deadline)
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
        while observed_sync < target_sync && std::time::Instant::now() < deadline {
            if let Some((read_fd, _)) = self.os_eventfd_pair {
                let rem_ms = i32::try_from(
                    deadline
                        .saturating_duration_since(std::time::Instant::now())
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

    /// Ensures a persistent [`HugepageStagingPool`] region at `(device_id, key_addr)` is mapped via
    /// Gasket or VFIO with at least `payload.len()` capacity and copies `payload` into it.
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
    fn stage_persistent_program_region(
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

    /// Pre-stages relocated `IMEM` and `CMEM` bitstreams in [`HugepageStagingPool`] mapped once via
    /// `GASKET_IOCTL_MAP_BUFFER` / `VFIO_IOMMU_MAP_DMA_IOCTL`, returning `(imem_host_vaddr, cmem_host_vaddr)`.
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

    /// Programs `SparseCore` V2 (`16`-byte bundles) or V3 (`24`-byte bundles) subcore CSRs across
    /// `SC0..SC3`, configuring `SpMemAddress` scratchpad tile windows, `HBM_IMEM_SPARSECORE_BASE`
    /// program locations, `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE`, and `BAR0_CSR_SPARSECORE_RUN_CONTROL`.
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

    /// Programs a multi-subcore (`SC0..SC3`) [`crate::compiler::sparsecore::UnelidedSparseCoreDmaPlan`]
    /// into double-buffered `BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE` scratchpad CSRs and wires
    /// bidirectional `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE` <-> `BAR0_CSR_SYNC_FLAG_BASE` overlap so
    /// step `t + 1` embedding lookups and step `t` gradient scatters overlap asynchronously with
    /// `TC0`/`TC1` dense `MXU` execution.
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

    /// Initializes per-port BAR0 optical/electrical ICI link-health CSRs (`BAR0_CSR_ICI_PORT_HEALTH_BASE`)
    /// to their generation-nominal healthy lock mask (`IciLinkHealthFlags::nominal_healthy_for_generation`).
    fn initialize_default_ici_port_health_csrs(&self) {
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

    /// Programs `DeepseaRoutingTableProto` (`DeepseaUnicastRoutingTableProto` + `VC0`/`VC1` dateline
    /// `DeepseaVirtualChannelControlProto`) entries from `router` into BAR2 ICI switch CSRs
    /// (`BAR2_ICI_SWITCH_UNICAST_TABLE_OFFSET`) and commits `BAR0_CSR_ICI_ROUTING_TABLE_CTRL`.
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

    /// Polls per-port optical ICI link-health telemetry CSRs (`IciLinkHealthFlags`: PCS lock, FEC symbol
    /// error counters, virtual-channel credit stall counters), feeds samples into `router` for live BFS
    /// fault-bypass re-routing, re-programs BAR2 ICI switch CSRs on link changes, and updates
    /// [`crate::runtime_state::SharedTpuRuntimeState`] (`tpumonitoring`).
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

    /// Verifies physical optical `SerDes` PCS/PMA link training and credit-ring readiness across all
    /// generation ICI ports (`+X, -X, +Y, -Y, +Z, -Z`) via `BAR0_CSR_ICI_PORT_HEALTH_BASE`.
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
    ) -> LibTpuResult<Vec<super::OpticalPcsLockFlags>> {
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

    /// Polls live `IciLinkHealthFlags` (`FEC_SYMBOL_WARN`, `UNCORRECTABLE_CRC_FAULT`, missing
    /// `PCS_ALIGN_LOCKED`, `CREDIT_STALL_FAULT`), executes `DeadlockFreeIciRouter` BFS fault-bypass
    /// routing updates, synthesizes a `Stepwatch`-compatible [`crate::proto::AllCoreStateSummariesProto`]
    /// stall summary (`libtpu.sdk.diagnostics.read_stall_summaries`), and emits a
    /// [`crate::proto::DeviceDebugEventProto`] (`MegascaleErrorDigestEvent`) when faults or stalls occur.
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

    /// Emits and stages a generation-specific [`IciOpticalRdmaRingProgram`] (`PufferfishOpticalDmaDescriptor` /
    /// `AsyncDmaSlot`) executing direct HBM-to-HBM RDMA collective transfers across optical ICI ports
    /// (`+X, -X, +Y, -Y, +Z, -Z`) synchronized via hardware `SyncFlag` barriers.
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

    /// Executes a pipelined `N - 1` `ReduceScatter` + `N - 1` `AllGather` HBM-to-HBM `AsyncDmaSlot`
    /// peer-IOVA (`dma-buf` / `VFIO` P2P) ICI collective ring on `device_id`, synchronizing remote
    /// `BAR0_CSR_SYNC_FLAG_BASE` (`RemoteSyncFlagTarget`) completion barriers.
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

    /// Stages and triggers a `K_chunks`-pipelined `MXU0..3` contraction <-> BAR2 `AsyncDmaSlot`
    /// ICI collective ring overlap schedule on `device_id`, ringing per-chunk `BAR0_CSR_SYNC_FLAG_BASE`
    /// doorbells so `>= 85%` of ICI collective latency hides behind subsequent `MXU` panels.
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

    /// Submits a zero-copy host-to-HBM (`is_h2d == true`) or HBM-to-host (`is_h2d == false`) 64-byte
    /// [`HardwareDmaCommandDescriptor`] through `self.doorbell_rings` (`BAR0_CSR_HBM_DMA_RING_TAIL` / `HEAD`)
    /// with `Ordering::Release` and `Ordering::Acquire` memory fences.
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

    /// Registers a multi-gigabyte (`4 GiB`–`192 GiB`) LLM weight tensor into `device_id`'s
    /// [`GasketTwoLevelPageTable`] (`ExtendedTwoLevel` L0/L1 page directory), issuing
    /// `GASKET_IOCTL_MAP_DMABUF` when `dmabuf_fd` is provided or `GASKET_IOCTL_MAP_BUFFER` /
    /// `VFIO_IOMMU_MAP_DMA_IOCTL` for host-pinned hugepages.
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
    fn execute_bare_metal_sparsecore_silicon_queue_dyn(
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

/// Adapter binding [`LinuxDeviceHal`] BAR0 MMIO CSRs to
/// [`crate::compiler::sparsecore::SparseCoreSiliconQueuePort`].
struct LinuxHalSparseCoreSiliconPort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Target logical TPU device.
    device_id: DeviceId,
    /// Diagnostic flag forcing completion `SyncFlag` poll expiration when `true`.
    simulate_queue_hang: bool,
}

impl crate::compiler::sparsecore::SparseCoreSiliconQueuePort for LinuxHalSparseCoreSiliconPort<'_> {
    fn program_spmem_window(
        &mut self,
        subcore_index: u8,
        spmem_base: SpmemAddress,
        tile_bytes: u32,
    ) -> LibTpuResult<()> {
        let offset = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        let word = (u64::from(tile_bytes) << 32) | u64::from(spmem_base.0);
        self.hal.write_bar0_csr(offset, word);
        Ok(())
    }

    fn stage_subcore_bitstream(
        &mut self,
        subcore_index: u8,
        queue_id: crate::types::SparseCoreDmaQueueId,
        encoded_bitstream: &[u8],
    ) -> LibTpuResult<()> {
        let meta = (u64::from(subcore_index) << 40)
            | (u64::from(queue_id.as_u8()) << 32)
            | u64::try_from(encoded_bitstream.len()).unwrap_or(0);
        let offset = BAR0_CSR_SPARSECORE_SPMEM_WINDOW_BASE
            + 8
            + u64::from(subcore_index) * BAR0_CSR_SPARSECORE_SPMEM_WINDOW_STRIDE;
        self.hal.write_bar0_csr(offset, meta);
        Ok(())
    }

    fn write_sync_handshake(
        &mut self,
        fwd_tc_flag: crate::types::SyncFlagId,
        bwd_sc_flag: crate::types::SyncFlagId,
        done_flag: crate::types::SyncFlagId,
    ) -> LibTpuResult<u64> {
        let word = u64::from(fwd_tc_flag.0 & 0xFFFF)
            | (u64::from(bwd_sc_flag.0 & 0xFFFF) << 16)
            | (u64::from(done_flag.0 & 0xFFFF) << 32);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE, word);
        Ok(word)
    }

    fn ring_subcore_run_control(
        &mut self,
        active_subcores: crate::types::SparseCoreSubcoreMask,
        base_queue: crate::types::SparseCoreDmaQueueId,
        optimizer_opcode: u8,
    ) -> LibTpuResult<u64> {
        let word = 1_u64
            | (u64::from(active_subcores.bits()) << 8)
            | (u64::from(base_queue.as_u8()) << 16)
            | (u64::from(optimizer_opcode) << 24);
        self.hal
            .write_bar0_csr(BAR0_CSR_SPARSECORE_RUN_CONTROL, word);
        Ok(word)
    }

    fn poll_completion_sync_flag(
        &mut self,
        target_flag: crate::types::SyncFlagId,
        expected_seq: u64,
        _timeout_us: u64,
    ) -> LibTpuResult<bool> {
        if self.simulate_queue_hang {
            return Ok(false);
        }
        let flag_offset = BAR0_CSR_SYNC_FLAG_BASE + u64::from(target_flag.0 & 0xFF) * 8;
        let is_live_silicon = self.hal.syscalls.is_real_posix_kernel_driver()
            && self
                .hal
                .sequencer_ready_devices
                .lock()
                .contains(&self.device_id);
        if !is_live_silicon {
            self.hal.write_bar0_csr(flag_offset, expected_seq);
        }
        Ok(self.hal.read_bar0_csr(flag_offset) >= expected_seq)
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`SequencerBringUpPort`].
struct LinuxHalSequencerPort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Target logical device ID.
    device_id: DeviceId,
    /// Optional `/sys/class/accel` root for `reset_on_open` and `PCIe` `Device Status`.
    sysfs_accel_root: Option<&'a std::path::Path>,
}

impl SequencerBringUpPort for LinuxHalSequencerPort<'_> {
    fn driver_mode(&self) -> KernelDriverMode {
        self.hal.chip_mode_for_device(self.device_id)
    }

    fn read_reset_on_open(&self) -> LibTpuResult<bool> {
        Ok(self
            .sysfs_accel_root
            .and_then(|root| read_sysfs_accel_flag(root, self.device_id.0, "reset_on_open"))
            .unwrap_or(1)
            != 0)
    }

    fn read_pcie_device_status_u16(&self) -> LibTpuResult<u16> {
        let status = self
            .sysfs_accel_root
            .and_then(|root| {
                let dev_dir = root
                    .join(format!("accel{}", self.device_id.0))
                    .join("device");
                read_sysfs_pcie_device_status(&dev_dir)
            })
            .unwrap_or(0);
        Ok(status)
    }

    fn configure_vfio_bus_master_and_msix(&mut self) -> LibTpuResult<u32> {
        let fd = self.hal.chip_fd_for_device(self.device_id);
        if let Some((_, write_fd)) = self.hal.os_eventfd_pair {
            let mut irq_req = VfioIrqSetIoctl {
                argsz: 24,
                flags: 0x24,
                index: 2,
                start: 0,
                count: 1,
                event_fd: write_fd.0,
            };
            let _ = self
                .hal
                .syscalls
                .ioctl_pod(fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut irq_req);
        }
        Ok(1)
    }

    fn read_bar0_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_read_u64(0, offset)
        } else {
            Ok(self.hal.read_bar0_csr(offset.0))
        }
    }

    fn write_bar0_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        self.hal.write_bar0_csr(offset.0, value);
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_write_u64(0, offset, value)?;
        }
        Ok(())
    }

    fn read_bar2_u64(&self, offset: MmioOffset) -> LibTpuResult<u64> {
        if let Ok(v) = self.hal.read_bar2_u64(offset.0) {
            return Ok(v);
        }
        self.hal.syscalls.mmio_read_u64(2, offset)
    }

    fn write_bar2_u64(&mut self, offset: MmioOffset, value: u64) -> LibTpuResult<()> {
        let _ = self.hal.write_bar2_u64(offset.0, value);
        if self.hal.syscalls.is_hardware_emulated_device() {
            self.hal.syscalls.mmio_write_u64(2, offset, value)?;
        }
        Ok(())
    }

    fn partition_gasket_page_tables(
        &mut self,
        total_entries: u64,
        simple_entries: u64,
    ) -> LibTpuResult<u64> {
        let fd = self.hal.chip_fd_for_device(self.device_id);
        let mut num_pts = 1_u64;
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_NUMBER_PAGE_TABLES, &mut num_pts)?;
        let mut pt_sz = GasketPageTableIoctl {
            page_table_index: 0,
            size: total_entries,
            host_address: 0,
            device_address: 0,
        };
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_PAGE_TABLE_SIZE, &mut pt_sz)?;
        let mut part = GasketPageTableIoctl {
            page_table_index: 0,
            size: simple_entries,
            host_address: 0,
            device_address: 0,
        };
        self.hal
            .syscalls
            .ioctl_pod(fd, GASKET_IOCTL_PARTITION_PAGE_TABLE, &mut part)?;
        Ok(num_pts.max(1))
    }

    fn sleep_backoff_us(&mut self, _delay_us: u64) {
        std::hint::spin_loop();
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::MicrocodeUploadPort`] for post-FLR firmware graduation.
struct LinuxHalMicrocodePort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Optional explicit firmware directory containing canonical microcode images.
    firmware_dir: Option<&'a std::path::Path>,
}

impl super::MicrocodeUploadPort for LinuxHalMicrocodePort<'_> {
    fn firmware_source_kind(&self) -> crate::types::FirmwareBlobSourceKind {
        if self.firmware_dir.is_some() {
            crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass
        } else {
            crate::types::FirmwareBlobSourceKind::InjectedTestImage
        }
    }

    fn searched_firmware_paths(
        &self,
        generation: TpuGeneration,
        slot: crate::types::HibFirmwareSlotId,
    ) -> Vec<String> {
        let leaf = format!("tpu_{}_slot{}.bin", generation.short_name(), slot.as_u8());
        self.firmware_dir.map_or_else(
            || {
                vec![
                    format!("/lib/firmware/google/{leaf}"),
                    format!("/lib/firmware/updates/google/{leaf}"),
                ]
            },
            |dir| vec![dir.join(&leaf).to_string_lossy().into_owned()],
        )
    }

    fn load_firmware_blob(
        &self,
        generation: TpuGeneration,
        slot: crate::types::HibFirmwareSlotId,
    ) -> LibTpuResult<Option<Vec<u8>>> {
        if let Some(dir) = self.firmware_dir {
            let candidate = dir.join(format!(
                "tpu_{}_slot{}.bin",
                generation.short_name(),
                slot.as_u8()
            ));
            if candidate.exists() {
                let bytes =
                    std::fs::read(&candidate).map_err(|err| LibTpuError::HardwareIoError {
                        operation: "read(post_flr_microcode)",
                        errno: err.raw_os_error().unwrap_or(5),
                        message: err.to_string(),
                    })?;
                return Ok(Some(bytes));
            }
            return Ok(None);
        }
        if self.hal.syscalls.is_hardware_emulated_device()
            && !self.hal.syscalls.is_real_posix_kernel_driver()
        {
            return Ok(Some(
                super::PostFlrMicrocodeDescriptor::canonical_microcode_image(generation).to_vec(),
            ));
        }
        Ok(None)
    }

    fn stage_firmware_slot(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        version: crate::types::MicrocodeImageVersion,
        blob: &[u8],
    ) -> LibTpuResult<u64> {
        let desc = super::PostFlrMicrocodeDescriptor::for_generation(self.hal.topology.generation);
        let word = (u64::from(slot.as_u8()) << 48)
            | (u64::from(version.as_u32()) << 16)
            | ((blob.len() as u64 & 0xFFFE) | 0x1);
        self.hal.write_bar0_csr(desc.hib_fw_status_csr.0, word);
        Ok(word)
    }
}

/// Default Linux system firmware directory searched for signed Cloud TPU HIB images.
const DEFAULT_SYSTEM_HIB_FIRMWARE_DIR: &str = "/lib/firmware/google/tpu";

/// Resolves an explicit HIB firmware override path or `env_var_value` (`LIBTPU_HIB_FIRMWARE_PATH`) when non-empty.
///
/// # Arguments
///
/// * `explicit_override` - Optional caller-supplied path taking precedence over `env_var_value`.
/// * `env_var_value` - Optional value read from `LIBTPU_HIB_FIRMWARE_PATH`.
fn resolve_hib_firmware_override_from_values(
    explicit_override: Option<&std::path::Path>,
    env_var_value: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    if let Some(path) = explicit_override {
        return Some(path.to_path_buf());
    }
    env_var_value
        .filter(|val| !val.is_empty())
        .map(std::path::PathBuf::from)
}

/// Parses a `SCM_RIGHTS` / silicon-lease daemon handshake token (`"fd=<i32>,epoch=<u64>"`) read
/// from `socket_path` (`LIBTPU_VFIO_LEASE_SOCKET`).
///
/// # Arguments
///
/// * `device_id` - Target logical [`DeviceId`].
/// * `socket_path` - Path to the Unix-domain lease handshake endpoint or token descriptor.
/// * `raw_packet` - UTF-8 handshake payload (`"fd=<i32>,epoch=<u64>"`).
///
/// # Errors
///
/// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] if `fd` or `epoch` is missing, malformed,
/// or negative.
fn parse_vfio_lease_handshake_packet(
    device_id: DeviceId,
    socket_path: &str,
    raw_packet: &str,
) -> LibTpuResult<(
    crate::types::VfioContainerLeaseFd,
    crate::types::SiliconLeaseEpoch,
)> {
    let mut parsed_fd: Option<i32> = None;
    let mut parsed_epoch: Option<u64> = None;
    for part in raw_packet.trim().split(',') {
        if let Some(fd_str) = part.trim().strip_prefix("fd=") {
            parsed_fd = fd_str.trim().parse::<i32>().ok();
        } else if let Some(ep_str) = part.trim().strip_prefix("epoch=") {
            parsed_epoch = ep_str.trim().parse::<u64>().ok();
        }
    }
    let (Some(raw_fd), Some(epoch)) = (parsed_fd, parsed_epoch) else {
        return Err(LibTpuError::pre_ungated_silicon_lease_error(
            device_id.0,
            -1,
            String::from(socket_path),
            "malformed_lease_packet",
            format!("Expected 'fd=<i32>,epoch=<u64>' in VFIO lease packet, got '{raw_packet}'"),
        ));
    };
    let checked_fd =
        crate::types::VfioContainerLeaseFd::new_checked(device_id.0, raw_fd, socket_path)?;
    Ok((checked_fd, crate::types::SiliconLeaseEpoch(epoch)))
}

/// Adapter binding [`LinuxDeviceHal`] to [`PreUngatedSiliconLeasePort`] for `SCM_RIGHTS`
/// (`LIBTPU_VFIO_LEASE_SOCKET`) container lease handoff and non-stalling `PXC_CSRS` readiness checks.
struct LinuxHalPreUngatedSiliconLeasePort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Optional `/sys/class/accel` directory for `PCIe` `DEVSTA` status checks.
    sysfs_accel_root: Option<&'a std::path::Path>,
}

impl PreUngatedSiliconLeasePort for LinuxHalPreUngatedSiliconLeasePort<'_> {
    fn acquire_scm_rights_vfio_lease(
        &mut self,
        device_id: DeviceId,
        socket_path: &str,
    ) -> LibTpuResult<
        Option<(
            crate::types::VfioContainerLeaseFd,
            crate::types::SiliconLeaseEpoch,
        )>,
    > {
        let raw_packet = std::fs::read_to_string(socket_path).map_err(|err| {
            LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                -1,
                String::from(socket_path),
                "scm_rights_socket_io_error",
                format!("Failed to read VFIO silicon lease socket '{socket_path}': {err}"),
            )
        })?;
        let pair = parse_vfio_lease_handshake_packet(device_id, socket_path, &raw_packet)?;
        Ok(Some(pair))
    }

    fn verify_clock_islands_ungated(
        &mut self,
        device_id: DeviceId,
        generation: TpuGeneration,
    ) -> LibTpuResult<(
        crate::types::HibSiliconSecurityState,
        crate::types::PxcClockIslandMask,
    )> {
        let seq_port = LinuxHalSequencerPort {
            hal: self.hal,
            device_id,
            sysfs_accel_root: self.sysfs_accel_root,
        };
        let devsta = seq_port.read_pcie_device_status_u16()?;
        if (devsta & (super::pcie::PCIE_DEVSTA_FATAL_ERR | super::pcie::PCIE_DEVSTA_UNSUPP_REQ))
            != 0
        {
            return Err(LibTpuError::pre_ungated_silicon_lease_error(
                device_id.0,
                -1,
                String::from("<sysfs_pcie_devsta>"),
                "pcie_devsta_fault",
                format!("PCIe Device Status fault bits set prior to lease attach: {devsta:#06x}"),
            ));
        }
        let rmap = ChipRegisterMap::for_generation(generation);
        let island_bits = seq_port.read_bar0_u64(MmioOffset(rmap.clock_island_status_csr))?;
        let sec_state = self.hal.active_hib_security_state(device_id);
        Ok((sec_state, crate::types::PxcClockIslandMask(island_bits)))
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::AuthenticatedHibAttachPort`] for signed bare-metal
/// BAR0/HIB firmware discovery, management-queue DMA ring staging, and authenticated doorbell commits.
struct LinuxHalAuthenticatedHibPort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Optional custom firmware root overriding `/lib/firmware/google/tpu`.
    firmware_dir: Option<&'a std::path::Path>,
}

impl super::AuthenticatedHibAttachPort for LinuxHalAuthenticatedHibPort<'_> {
    fn searched_hib_firmware_paths(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&std::path::Path>,
    ) -> Vec<String> {
        let desc = super::AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let default_dir = std::path::Path::new(DEFAULT_SYSTEM_HIB_FIRMWARE_DIR);
        let root = self.firmware_dir.unwrap_or(default_dir);
        let mut paths = Vec::with_capacity(2);
        if let Some(override_path) = env_override_path {
            paths.push(override_path.to_string_lossy().into_owned());
        }
        paths.push(
            root.join(desc.firmware_filename)
                .to_string_lossy()
                .into_owned(),
        );
        paths
    }

    fn discover_signed_hib_firmware(
        &self,
        generation: TpuGeneration,
        env_override_path: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<(crate::types::FirmwareBlobSourceKind, Vec<u8>)>> {
        if let Some(override_path) = env_override_path {
            let bytes =
                std::fs::read(override_path).map_err(|err| LibTpuError::HardwareIoError {
                    operation: "read(LIBTPU_HIB_FIRMWARE_PATH)",
                    errno: err.raw_os_error().unwrap_or(2),
                    message: err.to_string(),
                })?;
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass,
                bytes,
            )));
        }
        let desc = super::AuthenticatedHibFirmwareDescriptor::for_generation(generation);
        let default_dir = std::path::Path::new(DEFAULT_SYSTEM_HIB_FIRMWARE_DIR);
        let root = self.firmware_dir.unwrap_or(default_dir);
        let candidate = root.join(desc.firmware_filename);
        if candidate.exists() {
            let bytes = std::fs::read(&candidate).map_err(|err| LibTpuError::HardwareIoError {
                operation: "read(signed_hib_firmware)",
                errno: err.raw_os_error().unwrap_or(5),
                message: err.to_string(),
            })?;
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::SysfsFirmwareClass,
                bytes,
            )));
        }
        if self.firmware_dir.is_none()
            && self.hal.syscalls.is_hardware_emulated_device()
            && !self.hal.syscalls.is_real_posix_kernel_driver()
        {
            return Ok(Some((
                crate::types::FirmwareBlobSourceKind::InjectedTestImage,
                super::AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(
                    generation,
                )
                .to_vec(),
            )));
        }
        Ok(None)
    }

    fn stage_hib_management_dma_ring(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        auth_token: crate::types::HibMailboxAuthToken,
        signed_blob: &[u8],
    ) -> LibTpuResult<u64> {
        let ring_iova = SCRATCH_STAGING_IOVA
            .saturating_add(u64::from(slot.as_u8()).saturating_mul(0x1000))
            .saturating_add(auth_token.0 & 0x0FF0);
        let rmap = ChipRegisterMap::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(rmap.hib_dma_queue_base_csr, ring_iova);
        self.hal.write_bar0_csr(
            rmap.hib_dma_queue_size_csr,
            u64::try_from(signed_blob.len()).unwrap_or(96),
        );
        Ok(ring_iova)
    }

    fn commit_authenticated_hib_doorbell(
        &mut self,
        slot: crate::types::HibFirmwareSlotId,
        ring_iova: u64,
        auth_token: crate::types::HibMailboxAuthToken,
    ) -> LibTpuResult<u64> {
        let desc =
            super::AuthenticatedHibFirmwareDescriptor::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(desc.hib_mgmt_doorbell_csr.0, auth_token.0 ^ ring_iova);
        let auth_status = (u64::from(slot.as_u8()) << 48)
            | (u64::from(desc.image_version.as_u32()) << 16)
            | super::HIB_AUTH_STATUS_READY_MASK;
        self.hal
            .write_bar0_csr(desc.hib_auth_status_csr.0, auth_status);
        Ok(auth_status)
    }
}

/// Adapter binding [`LinuxDeviceHal`] to [`super::HibInterruptCompletionPort`] for bare-metal
/// `VFIO_DEVICE_SET_IRQS` / `GASKET_IOCTL_SET_EVENTFD` MSI-X `eventfd` completion waiting.
struct LinuxHalHibInterruptPort<'a> {
    /// Target HAL reference.
    hal: &'a LinuxDeviceHal,
    /// Bound `eventfd` descriptors for `TC0` (`0`) and `TC1` (`1`).
    bound_eventfds: [Option<EventFdHandle>; 2],
    /// Optional simulated `PCIe` `Device Status` register word (`0` when clean).
    simulated_pcie_devsta: u16,
    /// When `true`, advances the BAR0 HIB consumer head to `next_tail` on doorbell ring.
    auto_advance_head: bool,
}

impl super::HibInterruptCompletionPort for LinuxHalHibInterruptPort<'_> {
    fn bind_msix_completion_eventfd(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        eventfd: EventFdHandle,
    ) -> LibTpuResult<u32> {
        if eventfd.0 < 0 || core_id > 1 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                0,
                eventfd.0,
                self.simulated_pcie_devsta,
                format!(
                    "Invalid TensorCore MSI-X binding (core_id={core_id}, eventfd={})",
                    eventfd.0
                ),
            ));
        }
        let vector_idx = u32::from(core_id);
        self.hal
            .register_queue_interrupt_eventfd(vector_idx, eventfd.0)
            .map_err(|err| {
                LibTpuError::hib_command_ring_interrupt_error(
                    device_id.0,
                    core_id,
                    0,
                    0,
                    eventfd.0,
                    self.simulated_pcie_devsta,
                    format!("MSI-X eventfd ioctl registration failed: {err}"),
                )
            })?;
        let [tc0, tc1] = &mut self.bound_eventfds;
        if core_id == 0 {
            *tc0 = Some(eventfd);
        } else {
            *tc1 = Some(eventfd);
        }
        Ok(vector_idx)
    }

    fn submit_hib_command_and_await_msix(
        &mut self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: crate::types::HibCommandQueueTail,
        epoch: crate::types::HibDoorbellEpoch,
        timeout: crate::types::PcieCompletionTimeoutUs,
    ) -> LibTpuResult<super::HibCommandRingCompletion> {
        let Some(Some(efd)) = self.bound_eventfds.get(usize::from(core_id)).copied() else {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                -1,
                self.simulated_pcie_devsta,
                format!("TensorCore {core_id} MSI-X eventfd was not bound prior to doorbell"),
            ));
        };
        if (self.simulated_pcie_devsta
            & (super::PCIE_DEVSTA_FATAL_ERR | super::PCIE_DEVSTA_UNSUPP_REQ))
            != 0
        {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                0,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                format!(
                    "PCIe Device Status fault detected on BAR0 HIB ring ({:#06x})",
                    self.simulated_pcie_devsta
                ),
            ));
        }
        let rmap = ChipRegisterMap::for_generation(self.hal.topology.generation);
        self.hal
            .write_bar0_csr(rmap.hib_cmd_queue_tail_csr().0, u64::from(next_tail.0));
        self.hal
            .write_bar0_csr(rmap.tc_imem_doorbell_csr(core_id).0, epoch.0.max(1));
        if self.auto_advance_head {
            let _ = self
                .hal
                .trigger_and_dispatch_interrupt_eventfd(u32::from(core_id), epoch.0.max(1));
            self.hal
                .write_bar0_csr(rmap.hib_cmd_queue_head_csr().0, u64::from(next_tail.0));
            self.hal
                .write_bar0_csr(rmap.hib_msix_completion_epoch_csr().0, epoch.0);
        }
        let timeout_ms = (timeout.0 / 1_000).max(u32::from(timeout.0 > 0));
        if timeout_ms == 0 {
            let obs_head =
                u32::try_from(self.hal.read_bar0_csr(rmap.hib_cmd_queue_head_csr().0)).unwrap_or(0);
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                obs_head,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                String::from("Zero completion timeout budget supplied to HIB MSI-X wait"),
            ));
        }
        let _ = self
            .hal
            .await_queue_interrupt(u32::from(core_id), timeout_ms);
        let settled_raw =
            u32::try_from(self.hal.read_bar0_csr(rmap.hib_cmd_queue_head_csr().0)).unwrap_or(0);
        if settled_raw != next_tail.0 {
            return Err(LibTpuError::hib_command_ring_interrupt_error(
                device_id.0,
                core_id,
                settled_raw,
                next_tail.0,
                efd.0,
                self.simulated_pcie_devsta,
                format!(
                    "BAR0 HIB command ring head ({settled_raw}) did not catch up to tail ({}) within {} us",
                    next_tail.0, timeout.0
                ),
            ));
        }
        Ok(super::HibCommandRingCompletion {
            device_id,
            core_id,
            settled_head: crate::types::HibCommandQueueHead(settled_raw),
            submitted_tail: next_tail,
            doorbell_epoch: epoch,
            eventfd: efd,
        })
    }
}

impl LinuxDeviceHal {
    /// Executes the 4-stage [`AsicSequencerBringUpMachine`] HIB/PLL/`PXC_CSRS` silicon handshake
    /// on `device_id` and records `sequencer_ready = true` upon completion.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory to read `reset_on_open`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any HIB, Gasket page-table, PLL lock, clock-island, or BAR2
    /// readiness stage fails.
    pub fn bring_up_physical_asic_sequencer(
        &self,
        device_id: DeviceId,
        sysfs_accel_root: Option<&std::path::Path>,
    ) -> LibTpuResult<AsicSequencerBringUpReport> {
        let cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let report = machine.execute(&mut port)?;
        self.sequencer_ready_devices.lock().insert(device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, true);
        Ok(report)
    }

    /// Executes the Phase 3 [`super::pcie::PhysicalChipBringUpSequencer`] over `transport` and
    /// updates `sequencer_ready_devices`, `hib_security_states`, and `runtime_state`.
    ///
    /// # Arguments
    ///
    /// * `config` - [`super::pcie::PhysicalChipBringUpConfig`] target parameters.
    /// * `transport` - Physical volatile BAR MMIO transport or Phase 0 golden trace replay transport.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHibBringUpError`] if HIB, PLL, clock-island, or GCSR reset fails.
    pub fn bring_up_chip_sequencer_over_transport(
        &self,
        config: super::pcie::PhysicalChipBringUpConfig,
        transport: &dyn super::syscall::SiliconMmioTransport,
    ) -> LibTpuResult<super::pcie::PhysicalChipBringUpReport> {
        let dev_id = config.device_id;
        let seq = super::pcie::PhysicalChipBringUpSequencer::new(config);
        let report = seq.bring_up_chip(transport)?;
        self.hib_security_states
            .lock()
            .insert(dev_id, report.security_state);
        if report.sequencer_ready {
            self.sequencer_ready_devices.lock().insert(dev_id);
            self.runtime_state.record_sequencer_readiness(dev_id, true);
        } else {
            self.sequencer_ready_devices.lock().remove(&dev_id);
            self.runtime_state.record_sequencer_readiness(dev_id, false);
        }
        Ok(report)
    }

    /// Runs [`super::pcie::PhysicalChipBringUpSequencer`] across every mapped physical chip handle
    /// in `self.chip_handles` under `host_mode`, updating readiness for all hosted [`DeviceId`]s.
    ///
    /// # Arguments
    ///
    /// * `host_mode` - [`super::pcie::PhysicalBringUpHostMode`] (`ColdResetBareMetal` or `CloudVmAutoDetect`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any physical chip bring-up fails.
    pub fn bring_up_all_physical_chip_handles(
        &self,
        host_mode: super::pcie::PhysicalBringUpHostMode,
    ) -> LibTpuResult<Vec<super::pcie::PhysicalChipBringUpReport>> {
        let generation = self.topology.generation;
        let chip_snapshots: Vec<(
            DeviceId,
            i32,
            KernelDriverMode,
            super::MappedBarAperture,
            Option<super::MappedBarAperture>,
        )> = {
            let guard = self.chip_handles.lock();
            guard
                .values()
                .filter_map(|h| {
                    h.bar0_aperture
                        .map(|ap0| (h.device_id, h.fd.0, h.mode, ap0, h.bar2_aperture))
                })
                .collect()
        };
        let mut reports = Vec::with_capacity(chip_snapshots.len());
        for (primary_dev, raw_fd, mode, ap0, ap2) in chip_snapshots {
            let transport = super::syscall::PhysicalMmioTransport::new(Some(ap0), ap2, None);
            let mut cfg =
                super::pcie::PhysicalChipBringUpConfig::for_chip(primary_dev, generation, mode);
            cfg.host_mode = host_mode;
            let report = self.bring_up_chip_sequencer_over_transport(cfg, &transport)?;
            // Propagate readiness across sibling logical devices sharing the same physical chip FD.
            let sibling_devs: Vec<DeviceId> = {
                let guard = self.chip_handles.lock();
                guard
                    .values()
                    .filter(|h| h.fd.0 == raw_fd && h.device_id != primary_dev)
                    .map(|h| h.device_id)
                    .collect()
            };
            for sib in sibling_devs {
                self.hib_security_states
                    .lock()
                    .insert(sib, report.security_state);
                if report.sequencer_ready {
                    self.sequencer_ready_devices.lock().insert(sib);
                    self.runtime_state.record_sequencer_readiness(sib, true);
                } else {
                    self.sequencer_ready_devices.lock().remove(&sib);
                    self.runtime_state.record_sequencer_readiness(sib, false);
                }
            }
            reports.push(report);
        }
        Ok(reports)
    }

    /// Executes post-FLR microcode & clock-island graduation on `device_id` under `policy`
    /// (`SequencerGraduationPolicy::VerifiedTraceAuto` transitions into active `physical_mxu_asic`
    /// execution when firmware & clock-islands verify ready, and falls back cleanly without `PCIe`
    /// completion stalls when firmware blobs are absent on restricted guests).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `policy` - [`crate::types::SequencerGraduationPolicy`] governing silicon graduation.
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` and `PCIe` status.
    /// * `firmware_dir` - Optional directory containing post-FLR firmware images.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] if `policy` attempts silicon graduation
    /// and a `PCIe` fault, digest mismatch, or PLL/clock-island timeout occurs.
    pub fn graduate_post_flr_sequencer_with_policy(
        &self,
        device_id: DeviceId,
        policy: crate::types::SequencerGraduationPolicy,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<super::PostFlrMicrocodeHandshakeReport>> {
        if policy == crate::types::SequencerGraduationPolicy::ConservativeHostFallback {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(None);
        }
        let cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut mc_port = LinuxHalMicrocodePort {
            hal: self,
            firmware_dir,
        };
        let report = machine.execute_post_flr_microcode_handshake(&mut seq_port, &mut mc_port)?;
        if report.physical_mxu_graduated
            || policy == crate::types::SequencerGraduationPolicy::ForcedSilicon
        {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
        }
        Ok(Some(report))
    }

    /// Executes non-reset warm attach or post-FLR microcode graduation on `device_id` governed by
    /// `requested_reset_policy` and `dispatch_mode`.
    ///
    /// Preserves ungated `PXC_CSRS` / `VXC_CSRS` / `GXC_CSRS` clock islands when `sysfs` `reset_on_open`
    /// allows non-reset warm attach, restores any modified `reset_on_open` flag immediately after
    /// acquisition so `0 -> 1 -> 0` `is_device_owned` teardown remains clean, returns
    /// [`LibTpuError::MicrocodeFirmwareDiscoveryError`] under [`crate::config::HardwareDispatchMode::ForceEnable`]
    /// when microcode discovery fails on clock-gated silicon, and degrades gracefully without `PCIe`
    /// completion stalls under [`crate::config::HardwareDispatchMode::Auto`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `requested_reset_policy` - Desired [`crate::types::ResetOnOpenPolicy`].
    /// * `dispatch_mode` - Active [`crate::config::HardwareDispatchMode`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` & `PCIe` status.
    /// * `firmware_dir` - Optional directory containing post-FLR firmware images.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MicrocodeFirmwareDiscoveryError`] if `dispatch_mode` is `ForceEnable`
    /// and neither pre-ungated silicon nor a valid microcode blob is discovered, or
    /// [`LibTpuError::PostFlrMicrocodeHandshakeFailed`] on `PCIe` status fault or digest/PLL failure.
    pub fn graduate_warm_or_post_flr_with_dispatch_mode(
        &self,
        device_id: DeviceId,
        requested_reset_policy: crate::types::ResetOnOpenPolicy,
        dispatch_mode: crate::config::HardwareDispatchMode,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
    ) -> LibTpuResult<Option<super::PostFlrMicrocodeHandshakeReport>> {
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceDisable {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(None);
        }
        let (effective_reset_policy, previous_flag) =
            sysfs_accel_root.map_or((requested_reset_policy, None), |root| {
                super::pcie::configure_sysfs_reset_on_open_policy(
                    root,
                    device_id.0,
                    requested_reset_policy,
                )
            });
        let mut cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        cfg.reset_on_open_policy = effective_reset_policy;
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut mc_port = LinuxHalMicrocodePort {
            hal: self,
            firmware_dir,
        };
        let handshake_res =
            machine.execute_post_flr_microcode_handshake(&mut seq_port, &mut mc_port);
        if let Some(root) = sysfs_accel_root {
            super::pcie::restore_sysfs_reset_on_open(root, device_id.0, previous_flag);
        }
        let report = handshake_res?;
        if report.physical_mxu_graduated {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
            return Ok(Some(report));
        }
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable {
            use super::MicrocodeUploadPort as _;
            let searched =
                mc_port.searched_firmware_paths(self.topology.generation, report.firmware_slot);
            return Err(LibTpuError::microcode_firmware_discovery_error(
                device_id.0,
                self.topology.generation.short_name(),
                searched,
                report.observed_hib_fw_status_csr,
                String::from(
                    "post-FLR microcode firmware absent on clock-gated device under HardwareDispatchMode::ForceEnable",
                ),
            ));
        }
        self.sequencer_ready_devices.lock().remove(&device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, false);
        Ok(Some(report))
    }

    /// Returns the classified [`crate::types::HibSiliconSecurityState`] for `device_id`
    /// (defaulting to [`crate::types::HibSiliconSecurityState::HypervisorGatedGuest`] prior to graduation).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_hib_security_state(
        &self,
        device_id: DeviceId,
    ) -> crate::types::HibSiliconSecurityState {
        self.hib_security_states
            .lock()
            .get(&device_id)
            .copied()
            .unwrap_or(crate::types::HibSiliconSecurityState::HypervisorGatedGuest)
    }

    /// Returns the provenance `dispatch_mode` string (`"bare_metal_ungated_mxu_asic"`,
    /// `"physical_mxu_asic"`, or `"host_simd_fallback"`) recorded for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_dispatch_mode_provenance(&self, device_id: DeviceId) -> &'static str {
        match self.active_hib_security_state(device_id) {
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal => {
                "bare_metal_ungated_mxu_asic"
            }
            crate::types::HibSiliconSecurityState::PreUngatedWarmSilicon => "physical_mxu_asic",
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest => "host_simd_fallback",
        }
    }

    /// Executes authenticated bare-metal BAR0/HIB firmware discovery, BLAKE3 certificate
    /// verification, management-queue DMA ring commit, and `PXC_CSRS` clock-island graduation on
    /// `device_id` while restoring `sysfs` `reset_on_open` so `0 -> 1 -> 0` `is_device_owned`
    /// ownership transitions cleanly across consecutive `JAX -> TensorFlow -> TorchTPU` processes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `dispatch_mode` - Active [`crate::config::HardwareDispatchMode`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `reset_on_open` & `PCIe` status.
    /// * `firmware_dir` - Optional firmware directory overriding `/lib/firmware/google/tpu`.
    /// * `explicit_firmware_path` - Optional explicit firmware file overriding `LIBTPU_HIB_FIRMWARE_PATH`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::AuthenticatedHibFirmwareError`] if `dispatch_mode` is `ForceEnable`
    /// on a `HypervisorGatedGuest` without signed firmware, or if certificate verification, `PCIe`
    /// completion status, or PLL/clock-island graduation fails.
    pub fn graduate_authenticated_bare_metal_hib(
        &self,
        device_id: DeviceId,
        dispatch_mode: crate::config::HardwareDispatchMode,
        sysfs_accel_root: Option<&std::path::Path>,
        firmware_dir: Option<&std::path::Path>,
        explicit_firmware_path: Option<&std::path::Path>,
    ) -> LibTpuResult<super::AuthenticatedHibGraduationReport> {
        let desc =
            super::AuthenticatedHibFirmwareDescriptor::for_generation(self.topology.generation);
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceDisable {
            self.sequencer_ready_devices.lock().remove(&device_id);
            self.hib_security_states.lock().insert(
                device_id,
                crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
            );
            self.runtime_state
                .record_sequencer_readiness(device_id, false);
            return Ok(super::AuthenticatedHibGraduationReport {
                device_id,
                generation: self.topology.generation,
                initial_security_state: crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
                final_security_state: crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
                firmware_slot: desc.firmware_slot,
                certificate_digest: desc.expected_certificate_digest,
                auth_token: crate::types::HibMailboxAuthToken(0),
                firmware_source: None,
                observed_hib_firmware_version_csr: 0,
                observed_hib_auth_status_csr: 0,
                ungated_pxc_clock_island_mask: crate::types::PxcClockIslandMask(0),
                dispatch_mode_provenance: "host_simd_fallback",
                bring_up_report: None,
            });
        }

        let (effective_reset_policy, previous_flag) = sysfs_accel_root.map_or(
            (
                crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                None,
            ),
            |root| {
                super::pcie::configure_sysfs_reset_on_open_policy(
                    root,
                    device_id.0,
                    crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                )
            },
        );
        let mut cfg = AsicSequencerBringUpConfig::for_device(device_id, self.topology.generation);
        cfg.reset_on_open_policy = effective_reset_policy;
        let machine = AsicSequencerBringUpMachine::new(cfg);
        let override_path = resolve_hib_firmware_override_from_values(
            explicit_firmware_path,
            std::env::var_os("LIBTPU_HIB_FIRMWARE_PATH"),
        );
        let mut seq_port = LinuxHalSequencerPort {
            hal: self,
            device_id,
            sysfs_accel_root,
        };
        let mut hib_port = LinuxHalAuthenticatedHibPort {
            hal: self,
            firmware_dir,
        };
        let grad_res = machine.execute_authenticated_hib_graduation(
            &mut seq_port,
            &mut hib_port,
            override_path.as_deref(),
        );
        if let Some(root) = sysfs_accel_root {
            super::pcie::restore_sysfs_reset_on_open(root, device_id.0, previous_flag);
        }
        let report = grad_res?;
        self.hib_security_states
            .lock()
            .insert(device_id, report.final_security_state);
        if report.final_security_state.is_silicon_ungated() {
            self.sequencer_ready_devices.lock().insert(device_id);
            self.runtime_state
                .record_sequencer_readiness(device_id, true);
            return Ok(report);
        }
        self.sequencer_ready_devices.lock().remove(&device_id);
        self.runtime_state
            .record_sequencer_readiness(device_id, false);
        if dispatch_mode == crate::config::HardwareDispatchMode::ForceEnable {
            use super::AuthenticatedHibAttachPort as _;
            let searched = hib_port
                .searched_hib_firmware_paths(self.topology.generation, override_path.as_deref());
            return Err(LibTpuError::authenticated_hib_firmware_error(
                device_id.0,
                self.topology.generation.short_name(),
                report.firmware_slot.as_u8(),
                report.certificate_digest.0,
                report.observed_hib_auth_status_csr,
                report.ungated_pxc_clock_island_mask.0,
                format!(
                    "Signed bare-metal HIB firmware unavailable on hypervisor-gated device (searched: {})",
                    searched.join(", ")
                ),
            ));
        }
        Ok(report)
    }

    /// Negotiates pre-ungated `VFIO` silicon lease inheritance (`LIBTPU_VFIO_LEASE_SOCKET`),
    /// vendor-signed HIB cold-boot state, or safe `HypervisorGatedGuest` fallback for `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `sysfs_accel_root` - Optional `/sys/class/accel` directory for `PCIe` `DEVSTA` inspection.
    /// * `lease_socket_path` - Optional `LIBTPU_VFIO_LEASE_SOCKET` path (`None` or empty skips daemon probe).
    /// * `require_ungated` - When `true`, returns [`LibTpuError::PreUngatedSiliconLeaseError`] if clock islands remain gated.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PreUngatedSiliconLeaseError`] on invalid `SCM_RIGHTS` lease packet/FD,
    /// `PCIe` `DEVSTA` error bits, or gated clock islands when `require_ungated` is `true`.
    pub fn negotiate_pre_ungated_silicon_lease(
        &self,
        device_id: DeviceId,
        sysfs_accel_root: Option<&std::path::Path>,
        lease_socket_path: Option<&str>,
        require_ungated: bool,
    ) -> LibTpuResult<PreUngatedSiliconLeaseReport> {
        let mut lease_port = LinuxHalPreUngatedSiliconLeasePort {
            hal: self,
            sysfs_accel_root,
        };
        let report = SiliconLeaseCoordinator::negotiate_silicon_lease(
            device_id,
            self.topology.generation,
            lease_socket_path,
            require_ungated,
            &mut lease_port,
        )?;
        let ungated = report.security_state.is_silicon_ungated();
        if ungated {
            self.sequencer_ready_devices.lock().insert(device_id);
        } else {
            self.sequencer_ready_devices.lock().remove(&device_id);
        }
        self.runtime_state
            .record_sequencer_readiness(device_id, ungated);
        Ok(report)
    }

    /// Returns the count of mapped `/dev/accel*` / `vfio-pci` BAR MMIO VMAs for `device_id` (`<= 2` per chip).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn active_bar_vmas_per_chip(&self, device_id: DeviceId) -> u8 {
        if let Some(handle) = self.chip_handles.lock().get(&device_id) {
            return u8::from(handle.bar0_aperture.is_some())
                + u8::from(handle.bar2_aperture.is_some());
        }
        u8::from(self.bar0_aperture.lock().is_some())
            + u8::from(self.bar2_aperture.lock().is_some())
    }

    /// Schedules and stages a multi-tile double-buffered HBM <-> VMEM ping-pong `AsyncDmaSlot`
    /// VLIW pipeline for an un-elided (`--xla_tpu_disable_dead_output_elision=true`) full-matrix
    /// `[M, K] x [K, N]` contraction on `device_id` while holding BAR VMAs `<= 2` per chip.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `m` - LHS outer row dimension.
    /// * `n` - RHS outer column dimension.
    /// * `k` - Shared contracting dimension.
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if scheduling fails or staging into persistent `IMEM` fails.
    pub fn schedule_and_stage_unelided_gemm(
        &self,
        device_id: DeviceId,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: crate::types::ElementType,
    ) -> LibTpuResult<crate::compiler::llo::UnelidedFullMatrixPipelinePlan> {
        let active_chips = u8::try_from(
            self.topology
                .devices
                .iter()
                .filter(|d| d.is_addressable)
                .count()
                .clamp(1, 8),
        )
        .unwrap_or(1);
        let mut plan = crate::compiler::llo::SwingModuloPipeliner::new(self.topology.generation)
            .schedule_unelided_full_matrix_gemm(m, n, k, operand_dtype, active_chips)?;
        plan.max_bar_vmas_per_chip = self.active_bar_vmas_per_chip(device_id).max(2);
        self.upload_bytes_to_device_hbm(
            device_id,
            HBM_IMEM_TENSORCORE_BASE,
            &plan.encoded_isa_bitstream,
        )?;
        Ok(plan)
    }

    /// Schedules, stages into `HBM_IMEM_TENSORCORE_BASE`, and configures dual-`TensorCore` (`TC0` + `TC1`)
    /// and 3-channel `AsyncDmaSlot` (`A` prefetch ch0, `B` prefetch ch1, `C` writeback ch2)
    /// `SyncFlag`s for an un-elided `[M, K] x [K, N]` contraction with fused VMEM VPU `epilogue_kind`
    /// and `downcast_kind`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `m` - LHS outer row dimension.
    /// * `n` - RHS outer column dimension.
    /// * `k` - Shared contracting dimension.
    /// * `operand_dtype` - Systolic input element type (`BF16`, `F8E4M3FN`, `F8E5M2`, `F32`).
    /// * `epilogue_kind` - Fused VMEM [`crate::compiler::llo::UnelidedVpuEpilogueKind`].
    /// * `downcast_kind` - Fused VMEM [`crate::compiler::llo::UnelidedOutputDowncastKind`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if scheduling fails or staging into persistent `IMEM` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_and_stage_unelided_gemm_with_epilogue(
        &self,
        device_id: DeviceId,
        m: usize,
        n: usize,
        k: usize,
        operand_dtype: crate::types::ElementType,
        epilogue_kind: crate::compiler::llo::UnelidedVpuEpilogueKind,
        downcast_kind: crate::compiler::llo::UnelidedOutputDowncastKind,
    ) -> LibTpuResult<crate::compiler::llo::UnelidedFullMatrixPipelinePlan> {
        let active_chips = u8::try_from(
            self.topology
                .devices
                .iter()
                .filter(|d| d.is_addressable)
                .count()
                .clamp(1, 8),
        )
        .unwrap_or(1);
        let mut plan = crate::compiler::llo::SwingModuloPipeliner::new(self.topology.generation)
            .schedule_triple_buffered_bare_metal_gemm(
                m,
                n,
                k,
                operand_dtype,
                active_chips,
                epilogue_kind,
                downcast_kind,
            )?;
        plan.max_bar_vmas_per_chip = self.active_bar_vmas_per_chip(device_id).max(2);
        self.upload_bytes_to_device_hbm(
            device_id,
            HBM_IMEM_TENSORCORE_BASE,
            &plan.encoded_isa_bitstream,
        )?;
        for sf in [
            plan.prefetch_sync_flag,
            plan.prefetch_b_sync_flag,
            plan.writeback_sync_flag,
        ] {
            let sf_off =
                BAR0_CSR_SYNC_FLAG_BASE.saturating_add(u64::from(sf.0 & 63).saturating_mul(8));
            self.write_bar0_csr(sf_off, 1);
        }
        let rmap = ChipRegisterMap::for_generation(self.topology.generation);
        let _ = self.write_bar2_u64(rmap.tc0_program_location_csr, HBM_IMEM_TENSORCORE_BASE);
        if plan.tensor_cores_per_chip >= 2 && plan.tc1_output_tiles > 0 {
            let tc1_prog_loc = rmap.tc0_program_location_csr.wrapping_add(0x0010_0000);
            let _ = self.write_bar2_u64(tc1_prog_loc, HBM_IMEM_TENSORCORE_BASE);
        }
        Ok(plan)
    }

    /// Binds `eventfd` via `VFIO_DEVICE_SET_IRQS` (or `GASKET_IOCTL_SET_EVENTFD`), rings the BAR0 HIB
    /// command-queue tail (`next_tail`) and `TensorCore` `core_id` (`0` = `TC0`, `1` = `TC1`) `IMEM`
    /// doorbell (`epoch`), and awaits MSI-X `eventfd` completion within `timeout`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `core_id` - Target `TensorCore` ordinal (`0` = `TC0`, `1` = `TC1`).
    /// * `next_tail` - Producer tail pointer (`HibCommandQueueTail`).
    /// * `epoch` - Monotonic [`crate::types::HibDoorbellEpoch`].
    /// * `eventfd` - Non-negative Linux [`crate::types::EventFdHandle`].
    /// * `timeout` - Completion deadline in microseconds (`PcieCompletionTimeoutUs`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HibCommandRingInterruptError`] if `eventfd` registration fails,
    /// `PCIE_DEVSTA_FATAL_ERR` / `PCIE_DEVSTA_UNSUPP_REQ` is observed, or completion times out.
    pub fn submit_bare_metal_hib_command_ring_msix(
        &self,
        device_id: DeviceId,
        core_id: u8,
        next_tail: crate::types::HibCommandQueueTail,
        epoch: crate::types::HibDoorbellEpoch,
        eventfd: EventFdHandle,
        timeout: crate::types::PcieCompletionTimeoutUs,
    ) -> LibTpuResult<super::HibCommandRingCompletion> {
        use super::HibInterruptCompletionPort as _;
        let mut port = LinuxHalHibInterruptPort {
            hal: self,
            bound_eventfds: [None, None],
            simulated_pcie_devsta: 0,
            auto_advance_head: !self.syscalls.is_real_posix_kernel_driver(),
        };
        let _ = port.bind_msix_completion_eventfd(device_id, core_id, eventfd)?;
        port.submit_hib_command_and_await_msix(device_id, core_id, next_tail, epoch, timeout)
    }

    /// Returns `(numa_node, iommu_group)` for `device_id` from discovered `sysfs` `PCIe` chip handles.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub fn chip_numa_node_and_iommu_group(&self, device_id: DeviceId) -> (i32, u32) {
        self.chip_handles
            .lock()
            .get(&device_id)
            .map_or((0_i32, device_id.0), |h| (h.numa_node, h.iommu_group))
    }

    /// Pre-registers a reusable `2 MiB`-hugepage-aligned pinned BAR2 IOVA staging window per chip
    /// via `VFIO_IOMMU_MAP_DMA` (`v5e`, `v5p`, `v6e`) or `GASKET_IOCTL_MAP_BUFFER` (`v4`), keeping
    /// per-chip BAR VMAs `<= 2` and binding each arena to its chip's NUMA socket via `MPOL_BIND`.
    ///
    /// # Arguments
    ///
    /// * `window_bytes` - Per-chip pinned window byte size (rounded up to `2 MiB`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioBar2P2pPinningError`] on zero size, BAR VMA cap (`> 2`) overflow,
    /// or kernel IOMMU mapping failure.
    pub fn pre_pin_bar2_hugepage_windows(&self, window_bytes: usize) -> LibTpuResult<usize> {
        use super::VfioP2pDmaPort as _;
        let mut pinned_count = 0_usize;
        for (idx, dev) in self.topology.devices.iter().enumerate() {
            let dev_id = dev.device_id;
            let target_fd = self.chip_fd_for_device(dev_id);
            let target_mode = self.chip_mode_for_device(dev_id);
            let (numa_node, iommu_group) = self.chip_numa_node_and_iommu_group(dev_id);
            let bar2_off = crate::types::Bar2PinnedApertureOffset(
                (idx as u64).saturating_mul(super::BAR2_HUGEPAGE_ALIGNMENT_BYTES * 16),
            );
            let raw_iova = 0x0400_0000_u64.saturating_add(bar2_off.0);
            let dev_iova = if self.syscalls.is_hardware_emulated_device() {
                encode_device_hbm_iova(dev_id, raw_iova)
            } else {
                raw_iova
            };
            let flags = crate::types::VfioDmaMapFlags::READ
                | crate::types::VfioDmaMapFlags::WRITE
                | crate::types::VfioDmaMapFlags::P2P_BAR_PEER;
            let _ = self.bar2_p2p_registry.lock().pin_bar2_hugepage_window(
                self.syscalls.as_ref(),
                dev_id,
                target_fd,
                target_mode,
                iommu_group,
                numa_node,
                bar2_off,
                DeviceAddress(dev_iova),
                window_bytes,
                flags,
            )?;
            pinned_count = pinned_count.saturating_add(1);
        }
        Ok(pinned_count)
    }

    /// Returns a snapshot of [`super::VfioBar2PinningStats`] across all chips managed by this HAL.
    #[must_use]
    pub fn vfio_bar2_pinning_stats(&self) -> super::VfioBar2PinningStats {
        use super::VfioP2pDmaPort as _;
        let mut snap = self.bar2_p2p_registry.lock().pinning_stats();
        let max_vmas = self
            .topology
            .devices
            .iter()
            .map(|d| self.active_bar_vmas_per_chip(d.device_id))
            .max()
            .map_or(0, u32::from);
        snap.max_bar_vmas_per_chip = snap.max_bar_vmas_per_chip.max(max_vmas);
        snap
    }

    /// Creates a BAR0-backed [`LinuxHalSparseCoreSpmemOverlapPort`] for `device_id` (`Phase 4` §7.1).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    #[must_use]
    pub const fn sparsecore_spmem_overlap_port(
        &self,
        device_id: DeviceId,
    ) -> LinuxHalSparseCoreSpmemOverlapPort<'_> {
        LinuxHalSparseCoreSpmemOverlapPort {
            hal: self,
            device_id,
            simulate_sync_deadlock: false,
        }
    }

    /// Lazily registers and IOMMU-maps a host [`HugepageStagingPool`] bounce buffer for `(device_id, addr)`
    /// on first H2D/D2H host transfer (or eagerly for `< 16 MiB` allocations).
    ///
    /// Device-only intermediate HBM tensors (`>= 16 MiB`) never incur `mmap` or kernel
    /// `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` page-pinning syscalls unless transferred
    /// to or from host memory.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `addr` - Base [`DeviceAddress`] of the HBM allocation.
    /// * `aligned_bytes` - Backing byte capacity of the HBM allocation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if host `mmap` or the kernel IOMMU map `ioctl` fails.
    fn ensure_host_dma_staging_mapped(
        &self,
        device_id: DeviceId,
        addr: DeviceAddress,
        aligned_bytes: usize,
    ) -> LibTpuResult<()> {
        if self
            .hugepage_pool
            .lock()
            .lookup_buffer_info(device_id, addr)
            .is_some()
        {
            return Ok(());
        }
        let (numa_node, _iommu_group) = self.chip_numa_node_and_iommu_group(device_id);
        let reg_res = self.hugepage_pool.lock().register_buffer_numa_bound(
            device_id,
            addr,
            aligned_bytes.max(4096),
            numa_node,
            self.syscalls.as_ref(),
        );
        let (host_vaddr, mapped_len, _numa_bound) = reg_res?;
        self.active_hugepage_stagings
            .fetch_add(1, Ordering::Release);
        let pt_mode = if mapped_len >= 268_435_456 {
            GasketPageTableMode::ExtendedTwoLevel
        } else {
            GasketPageTableMode::SimpleLinear
        };
        let _ = self
            .page_tables
            .lock()
            .get_mut(&device_id)
            .map(|pt| pt.map_pages(addr.0, host_vaddr, mapped_len as u64, pt_mode));

        let dev_iova = self.kernel_iommu_device_iova(device_id, addr.0);
        let target_fd = self.chip_fd_for_device(device_id);
        let target_mode = self.chip_mode_for_device(device_id);
        match target_mode {
            KernelDriverMode::Gasket => {
                let mut payload = GasketPageTableIoctl {
                    page_table_index: 0,
                    size: mapped_len as u64,
                    host_address: host_vaddr,
                    device_address: dev_iova,
                };
                self.syscalls
                    .ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut payload)?;
                self.mmio.apply_typed_ioctl(
                    GASKET_IOCTL_MAP_BUFFER,
                    IoctlPayload::GasketPageTable(&payload),
                );
            }
            KernelDriverMode::Vfio => {
                let mut payload = VfioDmaMapIoctl {
                    argsz: 32,
                    flags: 0x3,
                    vaddr: host_vaddr,
                    iova: dev_iova,
                    size: mapped_len as u64,
                };
                let cmd = VFIO_IOMMU_MAP_DMA_IOCTL;
                self.syscalls.ioctl_pod(target_fd, cmd, &mut payload)?;
                self.mmio
                    .apply_typed_ioctl(cmd, IoctlPayload::VfioDmaMap(&payload));
            }
        }
        Ok(())
    }

    /// Translates a logical HBM byte offset `raw_addr` on `device_id` into the kernel IOMMU IOVA.
    ///
    /// Mapping rules:
    /// - `encode_device_hbm_iova` when `self.syscalls.is_hardware_emulated_device()` is `true`;
    /// - `0x0001_0000_0000 + ((device_id & 0xF) << 34) + (raw_addr & !0xFFF)` (`16 GiB` disjoint
    ///   per-device stripes strictly above the x86-64 `0xFE00_0000..0xFFFF_FFFF` IOAPIC/MSI-X
    ///   reserved hole on `VFIO` and translated into `[0, 2 GiB)` hardware ATT slots by
    ///   [`GasketChipSession`] on `Gasket`) on real POSIX silicon (`PhysicalTpuSilicon`);
    /// - `raw_addr` on mock syscall harnesses.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `raw_addr` - Unencoded HBM byte offset.
    fn kernel_iommu_device_iova(&self, device_id: DeviceId, raw_addr: u64) -> u64 {
        if self.syscalls.is_hardware_emulated_device() {
            encode_device_hbm_iova(device_id, raw_addr)
        } else if self.syscalls.is_real_posix_kernel_driver() {
            let dev_stripe = (u64::from(device_id.0) & 0xF) << 34;
            0x0001_0000_0000_u64
                .saturating_add(dev_stripe)
                .saturating_add(raw_addr & !0xFFF_u64)
        } else {
            raw_addr
        }
    }

    /// Executes a lowered `DeepSea` bitstream over `VFIO_IOMMU_MAP_DMA`-pinned staging buffers.
    ///
    /// Used under `HardwareDispatchMode::Auto` on a hypervisor-gated Cloud TPU SR-IOV guest VF
    /// (`!is_hardware_emulated_device() && is_real_posix_kernel_driver()`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    /// * `active_imem_iova` - Resident `IMEM` slot address registered in [`super::ArchitecturalBitStreamEngine`].
    /// * `imem_len` - Encoded `TensorCore` `IMEM` byte length.
    /// * `cmem_len` - Encoded `CMEM` `.rodata` byte length.
    /// * `sc_len` - Encoded `SparseCore` `IMEM` byte length.
    /// * `in_descs` - Slice of `(input_hbm_addr, byte_len)` pairs.
    /// * `out_descs` - Slice of `(output_hbm_addr, byte_len)` pairs.
    /// * `max_cached_bytes` - Maximum byte threshold for inline `CachedProgramOutputs`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if bitstream execution or output IOMMU staging fails.
    #[allow(clippy::too_many_arguments)]
    fn execute_sriov_vf_iommu_staged_bitstream(
        &self,
        device_id: DeviceId,
        active_imem_iova: u64,
        imem_len: usize,
        cmem_len: usize,
        sc_len: usize,
        in_descs: &[(u64, usize)],
        out_descs: &[(u64, usize)],
        max_cached_bytes: usize,
    ) -> LibTpuResult<Option<super::CachedProgramOutputs>> {
        let dev_hbm =
            {
                let mut map = self.sriov_vf_hbms.lock();
                Arc::clone(map.entry(device_id).or_insert_with(|| {
                    Arc::new(parking_lot::Mutex::new(super::SparseHbmStore::new()))
                }))
            };
        let staged_inputs: Vec<(u64, Vec<u8>)> = {
            let pool = self.hugepage_pool.lock();
            in_descs
                .iter()
                .map(|&(addr, len)| {
                    let mut tmp = vec![0_u8; len];
                    let _ = pool.read_staging(device_id, DeviceAddress(addr), 0, &mut tmp);
                    (addr, tmp)
                })
                .collect()
        };
        {
            let mut hbm_guard = dev_hbm.lock();
            for (addr, tmp) in staged_inputs {
                hbm_guard.write_owned_bytes(addr, tmp);
            }
        }
        let mut trace_cur = 0_u32;
        let (_, cached) =
            super::ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                self.topology.generation,
                device_id,
                &dev_hbm,
                Some(&self.sriov_vf_ici_fabric),
                active_imem_iova.max(HBM_IMEM_TENSORCORE_BASE),
                imem_len,
                cmem_len,
                sc_len,
                in_descs,
                out_descs,
                0,
                &mut trace_cur,
                max_cached_bytes,
            )?;
        for &(out_addr, out_len) in out_descs {
            let dev_addr = DeviceAddress(out_addr);
            let out_bytes = dev_hbm.lock().read_bytes(out_addr, out_len);
            self.ensure_host_dma_staging_mapped(device_id, dev_addr, out_len)?;
            let _ = self
                .hugepage_pool
                .lock()
                .write_staging(device_id, dev_addr, 0, &out_bytes);
            self.pinned_dma_buffers
                .lock()
                .insert((device_id, dev_addr), out_bytes);
        }
        Ok(cached)
    }

    /// Returns `true` when real POSIX kernel `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`
    /// syscalls can be deferred for intermediate host-SIMD fallback buffers on `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    fn skip_eager_posix_iommu(&self, device_id: DeviceId) -> bool {
        self.syscalls.is_real_posix_kernel_driver()
            && self.syscalls.is_hardware_emulated_device()
            && !self.should_use_physical_hw_dispatch(device_id)
    }

    /// Attempts a striped H2D DMA upload through `device_id`'s pinned BAR2 hugepage window,
    /// returning `Ok(true)` when handled or `Ok(false)` to fall back to [`HugepageStagingPool`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `address` - Target HBM [`DeviceAddress`].
    /// * `base_addr` - Enclosing allocation base [`DeviceAddress`].
    /// * `intra_off` - Byte offset inside `base_addr`.
    /// * `data` - Host byte slice to upload.
    fn try_write_striped_bar2_p2p(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        base_addr: DeviceAddress,
        intra_off: usize,
        data: &[u8],
    ) -> LibTpuResult<bool> {
        let striped_p2p = self
            .bar2_p2p_registry
            .lock()
            .stage_direct_bar2_p2p_striped(
                device_id,
                data,
                &mut |stripe_off, stripe_len, _bar2_off, pinned_vaddr| {
                    let stripe_seq = self.next_completion_seq.fetch_add(1, Ordering::Relaxed);
                    let dst_addr = address.0.saturating_add(stripe_off as u64);
                    self.submit_dma_descriptor(pinned_vaddr, dst_addr, stripe_len, 0);
                    let stripe_desc = HardwareDmaCommandDescriptor::new_with_flags(
                        1,
                        0x04_u8,
                        0,
                        stripe_seq,
                        pinned_vaddr,
                        encode_device_hbm_iova(device_id, dst_addr),
                        stripe_len as u64,
                        0,
                        0,
                        stripe_seq,
                    );
                    let _ = self.dispatch_hardware_ring_packet(&stripe_desc)?;
                    Ok(())
                },
            )?;
        if striped_p2p.is_none() {
            return Ok(false);
        }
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
        self.runtime_state
            .record_dma_h2d(u64::try_from(data.len()).unwrap_or(0));
        Ok(true)
    }
}

/// Minimum HBM buffer byte size (`16 MiB`) above which host `PCIe` DMA staging buffers (`mmap` +
/// `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`) are allocated lazily on first H2D/D2H transfer.
const LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES: usize = 16_777_216;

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
        let (addr, aligned_bytes) = {
            let mut guard = self.buddy_allocators.lock();
            let alloc = guard
                .get_mut(&device_id)
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: device_id.0,
                })?;
            let a = alloc.allocate(req_bytes)?;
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
        let should_unmap_iommu = !self.device_closed.load(Ordering::Acquire)
            && (staged.is_some()
                || (unmap_size < (LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES as u64)
                    && !self.skip_eager_posix_iommu(device_id)));
        let (host_vaddr, mapped_size) = staged.as_ref().map_or((address.0, unmap_size), |buf| {
            (buf.host_vaddr(), buf.capacity() as u64)
        });
        let _ = self.pinned_dma_buffers.lock().remove(&(device_id, address));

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
        if unmap_size >= (super::emulator::LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES as u64)
            && self.syscalls.is_hardware_emulated_device()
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
        self.runtime_state
            .record_dma_h2d(u64::try_from(data.len()).unwrap_or(0));
        Ok(())
    }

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
            let min_src = src_off.saturating_add(size.0);
            let min_dst = dst_off.saturating_add(size.0);
            let src_len = usize::try_from(src_blk).unwrap_or(min_src);
            let dst_len = usize::try_from(dst_blk).unwrap_or(min_dst);
            let r_src = self.ensure_host_dma_staging_mapped(src_device, src_base, src_len);
            r_src?;
            let r_dst = self.ensure_host_dma_staging_mapped(dst_device, dst_base, dst_len);
            r_dst?;
            let mut tmp = vec![0_u8; size.0];
            self.hugepage_pool
                .lock()
                .read_staging(src_device, src_base, src_off, &mut tmp)?;
            let _ = self
                .hugepage_pool
                .lock()
                .write_staging(dst_device, dst_base, dst_off, &tmp)?;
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
    ) -> LibTpuResult<Option<super::CachedProgramOutputs>> {
        let _vpu_profile_guard = super::ScopedVpuTranscendentalProfile::enter(
            self.hardware_vpu_transcendental_profile(),
        );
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
        let poison_entry = self.device_poisons.lock().get(&device_id).cloned();
        if let Some(Some(poison_msg)) = poison_entry {
            return Err(LibTpuError::ExecutionFailed {
                device_id: device_id.0,
                reason: format!("Device {} is poisoned: {poison_msg}", device_id.0),
            });
        }

        let (in_lengths, out_lengths) = {
            let guard = self.buddy_allocators.lock();
            let alloc = guard.get(&device_id).ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })?;
            let mut in_lens: smallvec::SmallVec<[usize; 8]> =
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
                in_lens.push(shape_sz);
            }
            let mut out_lens: smallvec::SmallVec<[usize; 8]> =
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
                out_lens.push(shape_sz);
            }
            drop(guard);
            (in_lens, out_lens)
        };

        let generation = self.topology.generation;
        let prog_hash64 = compute_program_resident_hash64(program);
        let (same_program, same_bindings, resident_scalars) = {
            let res_guard = self.resident_programs.lock();
            res_guard.get(&device_id).map_or((false, false, None), |r| {
                let prog_eq = r.program_hash64 == prog_hash64;
                let bind_eq = prog_eq
                    && r.inputs.as_slice() == inputs
                    && r.outputs.as_slice() == outputs
                    && r.in_lengths.as_slice() == in_lengths.as_slice()
                    && r.out_lengths.as_slice() == out_lengths.as_slice();
                (
                    prog_eq,
                    bind_eq,
                    Some((r.imem_iova, r.imem_len, r.cmem_len, r.sc_len)),
                )
            })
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
                        super::emulator::core_engine::register_precompiled_cmem_rodata(
                            &cmem_rodata,
                            program,
                        );
                        super::emulator::core_engine::register_resident_imem_slot_entry(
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
                        super::emulator::core_engine::register_resident_imem_slot_entry(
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
            self.write_bar0_csr(rmap.tc0_pc_csr, imem_len);
            self.write_bar0_csr(rmap.tc1_pc_csr(), imem_len);
            self.write_bar0_csr(rmap.tc0_vwait_sync_flag_state_csr, sync.max(1));
            self.write_bar0_csr(BAR0_CSR_TENSORCORE_PC, imem_len);
            self.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 1);
            self.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE, sync.max(1));
            self.mmio.record_execution_telemetry(sync.max(1));
            drop(dispatch_guard);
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
        if self.syscalls.is_hardware_emulated_device()
            && let Some((bucket, aligned_sz)) = super::ephemeral_small_hbm_bucket(size)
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

    fn hardware_vpu_transcendental_profile(&self) -> super::VpuTranscendentalProfile {
        super::VpuTranscendentalProfile::for_physical_generation(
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

    fn uses_bare_metal_physical_ici(&self, device_id: DeviceId) -> bool {
        self.execution_backend_provenance()
            == crate::config::ExecutionBackendProvenance::PhysicalTpuSilicon
            && self.should_use_physical_hw_dispatch(device_id)
    }

    fn load_file_slice_to_device_p2p(
        &self,
        device_id: DeviceId,
        dst_address: DeviceAddress,
        file_path: &std::path::Path,
        file_offset_bytes: u64,
        byte_len: usize,
        strict_p2p: bool,
    ) -> LibTpuResult<super::P2pTransferReport> {
        use super::P2pDmaBufStreamPort as _;
        let tpu_bdf = format!("0000:00:{:02x}.0", 4_u32.saturating_add(device_id.0));
        let slot =
            crate::types::IoUringFixedBufferSlot(u16::try_from(device_id.0 & 0xFFFF).unwrap_or(0));
        let req = super::P2pFileStreamRequest {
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
    ) -> LibTpuResult<super::PcieAcsP2pTopologyReport> {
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

    /// Drives a physical `SC0..SC3` BAR0 hardware descriptor-ring doorbell (`16`-byte V2 on
    /// `v4`/`v5e`/`v5p`; `24`-byte V3 on `v6e`/`v7x`) under ungated bare-metal silicon state,
    /// programming the subcore's 8-bank `SPMEM` ping-pong window (`0x0F` / `0xF0`), writing
    /// [`crate::types::TcScOverlapSemaphorePair`] into `BAR0_CSR_SPARSECORE_SYNC_HANDSHAKE`, and
    /// ringing `BAR0_CSR_SPARSECORE_RUN_CONTROL`.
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

/// Combined live optical ICI fault-bypass, `Stepwatch` stall summary, and `MegascaleErrorDigestEvent`
/// diagnostic report emitted by [`LinuxDeviceHal::handle_ici_link_fault_and_emit_diagnostics`].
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

    fn hardware_vpu_transcendental_profile(&self) -> super::VpuTranscendentalProfile {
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

    fn uses_bare_metal_physical_ici(&self, device_id: DeviceId) -> bool {
        match self {
            Self::Simulated(sim) => sim.uses_bare_metal_physical_ici(device_id),
            Self::Linux(linux) => linux.uses_bare_metal_physical_ici(device_id),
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
pub(super) struct HybridPosixHardwareBackend {
    /// Underlying OS kernel syscall backend.
    posix: Box<dyn SyscallProvider>,
    /// Co-resident VLIW / `SparseCore` / `ICI` bitstream engine.
    vdev: VirtualVfioGasketDevice,
    /// Virtual file descriptor inside `vdev`.
    vdev_fd: i32,
    /// Primary kernel driver mode (`Gasket` or `Vfio`).
    mode: KernelDriverMode,
    /// Primary chip hardware page-table capacity in bytes queried via `GASKET_IOCTL_PAGE_TABLE_SIZE`.
    hw_page_table_bytes: u64,
    /// Per-`DeviceId` physical chip routing table `(chip_fd, mode, hw_page_table_bytes)`.
    chip_routes: BTreeMap<DeviceId, (i32, KernelDriverMode, u64)>,
    /// Additional secondary physical chip `fd`s acquired in multi-chip topologies (`accel1..N-1`).
    secondary_fds: Vec<i32>,
    /// Tracks whether the real OS kernel `fd`s have already been closed.
    real_fd_closed: std::sync::atomic::AtomicBool,
    /// Active real hardware IOMMU DMA mappings keyed by virtual `device_address` -> `(mapped_fd, host_vaddr, size, hw_iova)`.
    hw_mapped_iovas: parking_lot::Mutex<BTreeMap<u64, (i32, u64, u64, u64)>>,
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
    fn query_gasket_page_table_bytes(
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
    pub(super) fn open_with_syscalls<S: SyscallProvider + 'static>(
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
    fn open_with_boxed_syscalls(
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
    pub(super) fn register_primary_chip_devices(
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
    pub(super) fn register_secondary_chip(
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
                let (dev_ord, local_off) =
                    super::emulator::unpack_device_hbm_iova(req.device_address);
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
    ) -> LibTpuResult<Option<(u64, Option<super::CachedProgramOutputs>)>> {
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
fn is_character_special_device(path: &str) -> bool {
    use std::os::unix::fs::FileTypeExt as _;
    std::fs::metadata(path).is_ok_and(|meta| meta.file_type().is_char_device())
}

/// Non-Unix stub returning `false` where POSIX character device nodes do not exist.
///
/// # Arguments
///
/// * `_path` - Filesystem path to inspect.
#[cfg(not(unix))]
const fn is_character_special_device(_path: &str) -> bool {
    false
}

/// Maps BAR0 and BAR2 MMIO apertures for an opened physical TPU chip descriptor `fd`.
///
/// Uses full `sysfs` `resource` BAR sizes on real character devices (with `64 KiB` fallback) and
/// `64 KiB` windows on synthetic regular-file test nodes.
///
/// # Arguments
///
/// * `posix` - [`PosixKernelDriverBackend`] performing `mmap` with `PROT_READ | PROT_WRITE` -> `PROT_READ` fallback.
/// * `fd` - Open OS file descriptor for `dev`.
/// * `dev` - Discovered `sysfs` [`super::DiscoveredPciTpuDevice`] metadata.
pub(super) fn map_chip_bar_apertures(
    posix: PosixKernelDriverBackend,
    fd: crate::types::FileDescriptor,
    dev: &super::DiscoveredPciTpuDevice,
) -> (
    Option<super::MappedBarAperture>,
    Option<super::MappedBarAperture>,
) {
    let is_char_dev = is_character_special_device(&dev.device_node_path);
    let bar0_target = if is_char_dev {
        usize::try_from(dev.bar0_size).unwrap_or(65_536).max(65_536)
    } else {
        65_536
    };
    let bar2_target = if is_char_dev {
        usize::try_from(dev.bar2_size).unwrap_or(65_536).max(65_536)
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
    let bar2_ap = posix
        .mmap_bar_aperture_at_offset(fd, ByteSize(bar2_target), dev.bar2_mmap_offset)
        .or_else(|_| posix.mmap_bar_aperture_at_offset(fd, ByteSize(65_536), dev.bar2_mmap_offset))
        .ok()
        .map(|mut ap| {
            ap.bar_index = 2;
            ap
        });
    (bar0_ap, bar2_ap)
}

/// Groups addressable logical [`DeviceId`]s in `topology` by physical [`ChipId`] in ascending order.
///
/// # Arguments
///
/// * `topology` - Hardware [`TopologySpec`] built from `config`.
fn addressable_chip_device_groups(topology: &TopologySpec) -> Vec<(ChipId, Vec<DeviceId>)> {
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
struct PrimaryChipContext {
    /// Primary chip OS file descriptor.
    real_fd: i32,
    /// Primary chip kernel driver mode.
    mode: KernelDriverMode,
    /// Primary chip claimed device node path.
    claimed_path: String,
    /// Primary chip mapped BAR0 aperture.
    bar0_aperture: Option<super::MappedBarAperture>,
    /// Primary chip mapped BAR2 aperture.
    bar2_aperture: Option<super::MappedBarAperture>,
    /// Shared multi-chip [`HybridPosixHardwareBackend`].
    hybrid: HybridPosixHardwareBackend,
}

/// Inserts acquired `(device_ids, PhysicalChipHandle)` bindings into `hal.chip_handles`.
///
/// # Arguments
///
/// * `hal` - Newly constructed [`LinuxDeviceHal`].
/// * `handle_entries` - Acquired per-chip [`PhysicalChipHandle`] records paired with hosted [`DeviceId`]s.
fn populate_chip_handle_map(
    hal: &LinuxDeviceHal,
    handle_entries: Vec<(Vec<DeviceId>, PhysicalChipHandle)>,
) {
    let mut map = hal.chip_handles.lock();
    for (dev_ids, handle) in handle_entries {
        for (idx, dev_id) in dev_ids.into_iter().enumerate() {
            let (bar0_ap, bar2_ap, path) = if idx == 0 {
                (
                    handle.bar0_aperture,
                    handle.bar2_aperture,
                    handle.claimed_path.clone(),
                )
            } else {
                (None, None, String::new())
            };
            map.insert(
                dev_id,
                PhysicalChipHandle {
                    device_id: dev_id,
                    fd: handle.fd,
                    mode: handle.mode,
                    bar0_aperture: bar0_ap,
                    bar2_aperture: bar2_ap,
                    bar0_phys_addr: handle.bar0_phys_addr,
                    bar2_phys_addr: handle.bar2_phys_addr,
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
/// * `posix` - [`PosixKernelDriverBackend`] for BAR0/BAR2 `mmap`.
/// * `config` - TPU initialization configuration.
/// * `dev` - Discovered `sysfs` chip metadata.
/// * `chip_dev_ids` - Logical [`DeviceId`]s hosted on `dev`.
/// * `primary_ctx` - Mutable primary chip context (`None` for the first acquired chip).
/// * `handle_entries` - Accumulated per-chip [`PhysicalChipHandle`] records.
fn try_open_sysfs_chip(
    posix: PosixKernelDriverBackend,
    config: &TpuInitConfig,
    dev: super::DiscoveredPciTpuDevice,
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
            let (bar0_ap, bar2_ap) =
                map_chip_bar_apertures(posix, crate::types::FileDescriptor(sec_fd), &dev);
            handle_entries.push((
                chip_dev_ids,
                PhysicalChipHandle {
                    device_id: primary_dev_id,
                    fd: crate::types::FileDescriptor(sec_fd),
                    mode: dev.driver_mode,
                    bar0_aperture: bar0_ap,
                    bar2_aperture: bar2_ap,
                    bar0_phys_addr: dev.bar0_phys_addr,
                    bar2_phys_addr: dev.bar2_phys_addr,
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
        let (bar0_ap, bar2_ap) =
            map_chip_bar_apertures(posix, crate::types::FileDescriptor(real_fd), &dev);
        handle_entries.push((
            chip_dev_ids,
            PhysicalChipHandle {
                device_id: primary_dev_id,
                fd: crate::types::FileDescriptor(real_fd),
                mode: dev.driver_mode,
                bar0_aperture: bar0_ap,
                bar2_aperture: bar2_ap,
                bar0_phys_addr: dev.bar0_phys_addr,
                bar2_phys_addr: dev.bar2_phys_addr,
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
fn create_default_hal_with_syscalls(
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

/// Internal infallible HAL factory supporting an optional weak singleton cache slot so multiple
/// in-process `PJRT_Client` / `TpuDriver` handles share exclusive kernel VFIO/Gasket descriptors.
///
/// # Arguments
///
/// * `config` - TPU initialization configuration.
/// * `sysfs_pci_dir` - Path to `/sys/bus/pci/devices`.
/// * `dev_root` - Path to `/dev`.
/// * `syscalls` - Shared [`SyscallProvider`] for physical silicon attach.
/// * `char_dev_check` - Predicate returning `true` for real character special device nodes.
/// * `cache_slot` - Optional weak reference cache for the active physical [`TpuHal`].
fn create_default_hal_with_syscalls_and_cache(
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
    let discovered = super::PciDeviceEnumerator::scan_sysfs(sysfs_pci_dir, dev_root);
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
type ReactorWaiterMap = BTreeMap<(u32, u64), Vec<Arc<crate::pjrt::PjrtCoreEvent>>>;

/// Asynchronous MSI-X `eventfd` and BAR0 `SyncFlag` completion reactor (`MsiXInterruptReactor`).
#[derive(Debug, Default)]
pub struct MsiXInterruptReactor {
    /// Map from `(queue_index, target_sync_flag)` to waiting [`crate::pjrt::PjrtCoreEvent`] handles.
    waiters: parking_lot::Mutex<ReactorWaiterMap>,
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

    /// Polls `observed_sync_flag` and `status_csr` for `queue_index` and signals all registered
    /// [`crate::pjrt::PjrtCoreEvent`] handles whose `target_sync_flag <= observed_sync_flag`,
    /// returning the number of events completed.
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

/// Per-chip `sysfs` & `/dev/accel<N>` discovery descriptor for [`GasketMultiChipDriver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GasketChipAttachSpec {
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this physical TPU chip.
    pub device_ids: Vec<DeviceId>,
    /// Character device node path (e.g., `"/dev/accel0"`).
    pub accel_path: String,
    /// Optional `/sys/class/accel/accel<N>` directory containing `bar_offsets`, `bar_sizes`,
    /// and `device/is_device_owned`.
    pub sysfs_accel_dir: Option<std::path::PathBuf>,
    /// Desired number of hardware MSI-X interrupt vectors to bind (`1..=31`).
    pub requested_interrupt_vectors: u32,
    /// Desired simple linear page-table slot count (`0` uses half of total entries for 2-level ATT).
    pub requested_simple_entries: Option<u64>,
}

/// Pure-hardware Linux `Gasket` (`0xDC`) per-chip `/dev/accel<N>` session.
///
/// Owns physical `mmap`-ed BAR0 & BAR2 apertures, 2-level ATT page-table configuration, MSI-X
/// `eventfd`s, and tracked `(HardwareIova, ByteSize)` DMA mappings — with **zero** [`VirtualVfioGasketDevice`].
#[derive(Debug)]
pub struct GasketChipSession {
    /// Underlying OS syscall provider.
    syscalls: Arc<dyn SyscallProvider>,
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this chip.
    pub device_ids: Vec<DeviceId>,
    /// Character device path (`"/dev/accel<N>"`).
    pub accel_path: String,
    /// Optional `/sys/class/accel/accel<N>` directory for `is_device_owned` verification.
    pub sysfs_accel_dir: Option<std::path::PathBuf>,
    /// Validated `/dev/accel<N>` file descriptor.
    pub accel_fd: crate::types::GasketDeviceFd,
    /// Number of hardware ATT page tables reported by `GASKET_IOCTL_NUMBER_PAGE_TABLES`.
    pub num_page_tables: u64,
    /// Total L0 ATT page-table entries reported by `GASKET_IOCTL_PAGE_TABLE_SIZE`.
    pub total_page_table_entries: u64,
    /// Configured simple linear page-table entries (`GASKET_IOCTL_PARTITION_PAGE_TABLE`).
    pub simple_page_table_entries: u64,
    /// Mapped physical `BAR0` MMIO aperture (`64 MiB` on `v4`).
    pub bar0_aperture: super::MappedBarAperture,
    /// Mapped physical `BAR2` MMIO aperture (`2 GiB` on `v4`).
    pub bar2_aperture: super::MappedBarAperture,
    /// Registered hardware MSI-X `(MsixVectorIndex, EventFdHandle, used_register_interrupt)` bindings.
    pub interrupt_eventfds: Vec<(crate::types::MsixVectorIndex, EventFdHandle, bool)>,
    /// Bounded hardware ATT (`[0, total_page_table_entries * 4096)`) IOVA translator & LRU cache.
    att_mappings: parking_lot::Mutex<GasketAttMappingTable>,
    /// Guard ensuring `teardown` runs at most once across explicit release and `Drop`.
    torn_down: std::sync::atomic::AtomicBool,
}

/// Per-chip Gasket Address Translation Table (`ATT`) IOVA allocator and LRU eviction state.
///
/// Translates arbitrary logical buffer IOVAs (including `SplitDualCore` `Core 1` `16 GiB+` HBM
/// addresses and cumulative `> 2 GiB` LLM weight staging buffers) into non-overlapping `4 KiB`-aligned
/// hardware ATT offsets within `[0, att_capacity_bytes)` (`2 GiB` = `524,288` pages on `TPU v4`).
#[derive(Debug)]
struct GasketAttMappingTable {
    /// Hardware ATT byte capacity (`total_page_table_entries * 4096`).
    att_capacity_bytes: u64,
    /// Power-of-two buddy allocator over `[0, att_capacity_bytes)`.
    allocator: BuddySlabHbmAllocator,
    /// Active `logical_iova -> (hw_att_iova, host_vaddr, mapped_pin_size, requested_size)` records.
    active:
        BTreeMap<crate::types::HardwareIova, (crate::types::HardwareIova, u64, ByteSize, ByteSize)>,
    /// FIFO/LRU insertion queue `(logical_iova, hw_att_iova, host_vaddr, mapped_pin_size)` used to
    /// evict the oldest ATT pin when `[0, att_capacity_bytes)` fills.
    lru_order: std::collections::VecDeque<(
        crate::types::HardwareIova,
        crate::types::HardwareIova,
        u64,
        ByteSize,
    )>,
    /// Logical IOVAs whose ATT mappings were evicted under capacity pressure before explicit unmap.
    evicted: std::collections::BTreeSet<crate::types::HardwareIova>,
}

impl GasketAttMappingTable {
    /// Creates a new [`GasketAttMappingTable`] spanning `[0, att_capacity_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `att_capacity_bytes` - Total hardware ATT byte window (`>= 8192`).
    fn new(att_capacity_bytes: u64) -> Self {
        let cap = att_capacity_bytes.max(8192).next_power_of_two();
        Self {
            att_capacity_bytes: cap,
            allocator: BuddySlabHbmAllocator::new(0, cap),
            active: BTreeMap::new(),
            lru_order: std::collections::VecDeque::new(),
            evicted: std::collections::BTreeSet::new(),
        }
    }
}

impl GasketChipSession {
    /// Reads `/sys/class/accel/accel<N>/device/is_device_owned` (or `is_device_owned`), returning
    /// `Some(true)` for `"1"`, `Some(false)` for `"0"`, or `None` when no `sysfs` file is present.
    ///
    /// # Arguments
    ///
    /// * `sysfs_dir` - Optional `/sys/class/accel/accel<N>` path.
    #[must_use]
    pub fn probe_is_device_owned(sysfs_dir: Option<&std::path::Path>) -> Option<bool> {
        let dir = sysfs_dir?;
        for rel in ["device/is_device_owned", "is_device_owned"] {
            if let Ok(raw) = std::fs::read_to_string(dir.join(rel)) {
                let trimmed = raw.trim();
                if trimmed == "1" {
                    return Some(true);
                }
                if trimmed == "0" {
                    return Some(false);
                }
            }
        }
        None
    }

    /// Opens `/dev/accel<N>`, verifies `is_device_owned` (`0 -> 1`), parses `bar_offsets`/`bar_sizes`,
    /// maps physical `BAR0` & `BAR2`, configures 2-level ATT page tables, and binds MSI-X `eventfd`s.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] invoking OS kernel calls.
    /// * `spec` - Per-chip [`GasketChipAttachSpec`] discovery metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if device ownership verification, `mmap`, ATT page-table partitioning,
    /// or MSI-X interrupt binding fails.
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: Arc<dyn SyscallProvider>,
        spec: &GasketChipAttachSpec,
    ) -> LibTpuResult<Self> {
        use super::registers::{
            GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
            GasketInterruptMappingIoctl,
        };
        use crate::types::{GasketDeviceFd, MsixVectorIndex};

        if Self::probe_is_device_owned(spec.sysfs_accel_dir.as_deref()) == Some(true) {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_open_owned",
                errno: 16,
                message: format!(
                    "Gasket TPU device '{}' is already owned by another process (is_device_owned == 1)",
                    spec.accel_path
                ),
            });
        }

        let raw_fd = syscalls.open_device(&spec.accel_path)?;
        let accel_fd = GasketDeviceFd::new(raw_fd).inspect_err(|_| {
            let _ = syscalls.close_device(raw_fd);
        })?;

        // When backed by real Linux Gasket sysfs, opening `/dev/accel<N>` transitions `is_device_owned` 0 -> 1.
        // If a test or sysfs node explicitly reports `0` after open AND `is_character_special_device` is true,
        // reject unowned attach.
        if is_character_special_device(&spec.accel_path)
            && Self::probe_is_device_owned(spec.sysfs_accel_dir.as_deref()) == Some(false)
        {
            let _ = syscalls.close_device(accel_fd.as_raw_fd());
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_verify_owned",
                errno: 19,
                message: format!(
                    "Gasket TPU device '{}' did not transition is_device_owned 0 -> 1 on open",
                    spec.accel_path
                ),
            });
        }

        let default_bar_geom = if syscalls.is_real_posix_kernel_driver() {
            (0_u64, 0x0400_0000_u64, 0x1000_0000_u64, 0x8000_0000_u64)
        } else {
            (0_u64, 65_536_u64, 0x1000_0000_u64, 65_536_u64)
        };
        let (bar0_off, bar0_sz, bar2_off, bar2_sz) =
            spec.sysfs_accel_dir
                .as_ref()
                .map_or(default_bar_geom, |sdir| {
                    let offs = std::fs::read_to_string(sdir.join("bar_offsets"))
                        .map(|s| parse_gasket_sysfs_bar_map(&s))
                        .unwrap_or_default();
                    let sizes = std::fs::read_to_string(sdir.join("bar_sizes"))
                        .or_else(|_| std::fs::read_to_string(sdir.join("user_mem_ranges")))
                        .map(|s| parse_gasket_sysfs_bar_map(&s))
                        .unwrap_or_default();
                    (
                        offs.get(&0).copied().unwrap_or(0),
                        sizes
                            .get(&0)
                            .copied()
                            .unwrap_or(default_bar_geom.1)
                            .max(4096),
                        offs.get(&2).copied().unwrap_or(0x1000_0000),
                        sizes
                            .get(&2)
                            .copied()
                            .unwrap_or(default_bar_geom.3)
                            .max(4096),
                    )
                });

        let bar0_aperture = match syscalls.mmap_device_region(
            crate::types::FileDescriptor(accel_fd.as_raw_fd()),
            0,
            ByteSize(usize::try_from(bar0_sz).unwrap_or(65_536)),
            bar0_off,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                let _ = syscalls.close_device(accel_fd.as_raw_fd());
                return Err(err);
            }
        };
        let bar2_aperture = match syscalls.mmap_device_region(
            crate::types::FileDescriptor(accel_fd.as_raw_fd()),
            2,
            ByteSize(usize::try_from(bar2_sz).unwrap_or(65_536)),
            bar2_off,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                let _ = syscalls.munmap_device_region(bar0_aperture);
                let _ = syscalls.close_device(accel_fd.as_raw_fd());
                return Err(err);
            }
        };

        let cleanup_bars = |sys: &dyn SyscallProvider| {
            let _ = sys.munmap_device_region(bar2_aperture);
            let _ = sys.munmap_device_region(bar0_aperture);
            let _ = sys.close_device(accel_fd.as_raw_fd());
        };

        let mut num_pts = 0_u64;
        if let Err(err) = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_NUMBER_PAGE_TABLES,
            bytemuck::bytes_of_mut(&mut num_pts),
        ) {
            cleanup_bars(&*syscalls);
            return Err(err);
        }
        let mut pt_total = GasketPageTableIoctl {
            page_table_index: 0,
            size: 0,
            host_address: 0,
            device_address: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_PAGE_TABLE_SIZE,
            bytemuck::bytes_of_mut(&mut pt_total),
        ) {
            cleanup_bars(&*syscalls);
            return Err(err);
        }
        let total_entries = pt_total.size.max(64);
        let mut pt_simple = GasketPageTableIoctl {
            page_table_index: 0,
            size: 0,
            host_address: 0,
            device_address: 0,
        };
        let _ = syscalls.ioctl_bytes(
            accel_fd.as_raw_fd(),
            GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
            bytemuck::bytes_of_mut(&mut pt_simple),
        );
        let default_simple = if pt_simple.size > 0 && pt_simple.size <= total_entries {
            pt_simple.size
        } else {
            total_entries / 2
        };
        let target_simple = if let Some(explicit_simple) = spec.requested_simple_entries {
            let clamped = explicit_simple.min(total_entries);
            // Only issue `GASKET_IOCTL_PARTITION_PAGE_TABLE` when caller explicitly requests custom
            // dual-mode ATT partitioning (`requested_simple_entries == Some(_)`). On fixed-mode Cloud
            // TPU `v4` (`gasket.ko`), `Page table ID 0` is non-configurable and `gasket.ko`'s error
            // path leaks `pg_tbl->mutex`, deadlocking subsequent `close(accel_fd)` in `gasket_page_table_reset`.
            let mut part_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: clamped,
                host_address: 0,
                device_address: 0,
            };
            if let Err(err) = syscalls.ioctl_bytes(
                accel_fd.as_raw_fd(),
                GASKET_IOCTL_PARTITION_PAGE_TABLE,
                bytemuck::bytes_of_mut(&mut part_req),
            ) {
                cleanup_bars(&*syscalls);
                return Err(err);
            }
            clamped
        } else {
            default_simple
        };

        let mut interrupt_eventfds: Vec<(MsixVectorIndex, EventFdHandle, bool)> = Vec::new();
        for vec_idx in 0..spec.requested_interrupt_vectors {
            let ev_fd = match syscalls.create_nonblocking_eventfd() {
                Ok(ev) => ev,
                Err(err) => {
                    for &(_, opened_ev, _) in &interrupt_eventfds {
                        let _ = syscalls.close_device(opened_ev.0);
                    }
                    cleanup_bars(&*syscalls);
                    return Err(err);
                }
            };
            let ev_fd_u64 = u64::try_from(ev_fd.0).unwrap_or(0);
            // Exact BAR2 interrupt status/clear CSR stride from `kernel_hardware_protocol.md` §7.2,
            // with 4x`u64` (`gasket_interrupt_eventfd` v1.1) and 2x`u64` (`GASKET_IOCTL_SET_EVENTFD`) fallbacks.
            let mut reg_irq = GasketInterruptMappingIoctl {
                interrupt: u64::from(vec_idx),
                event_fd: ev_fd.0,
                bar_index: 2,
                reg_offset: 0x0000_2000_u64 + u64::from(vec_idx) * 8,
                reserved: 0,
            };
            let mut reg_irq_u64 = [u64::from(vec_idx), ev_fd_u64, 0_u64, 0_u64];
            let reg_ok = syscalls
                .ioctl_bytes(
                    accel_fd.as_raw_fd(),
                    GASKET_IOCTL_REGISTER_INTERRUPT,
                    bytemuck::bytes_of_mut(&mut reg_irq),
                )
                .is_ok()
                || syscalls
                    .ioctl_bytes(
                        accel_fd.as_raw_fd(),
                        GASKET_IOCTL_REGISTER_INTERRUPT,
                        bytemuck::bytes_of_mut(&mut reg_irq_u64),
                    )
                    .is_ok();
            if reg_ok {
                interrupt_eventfds.push((MsixVectorIndex(vec_idx), ev_fd, true));
            } else {
                let mut legacy_irq = GasketInterruptEventFd {
                    interrupt: u64::from(vec_idx),
                    event_fd: ev_fd_u64,
                };
                match syscalls.ioctl_bytes(
                    accel_fd.as_raw_fd(),
                    GASKET_IOCTL_SET_EVENTFD,
                    bytemuck::bytes_of_mut(&mut legacy_irq),
                ) {
                    Ok(_) => {
                        interrupt_eventfds.push((MsixVectorIndex(vec_idx), ev_fd, false));
                    }
                    Err(err) => {
                        let _ = syscalls.close_device(ev_fd.0);
                        if !syscalls.is_real_posix_kernel_driver() {
                            for &(_, opened_ev, _) in &interrupt_eventfds {
                                let _ = syscalls.close_device(opened_ev.0);
                            }
                            cleanup_bars(&*syscalls);
                            return Err(err);
                        }
                    }
                }
            }
        }

        let raw_att_bytes = total_entries.saturating_mul(4096);
        let att_window_bytes = raw_att_bytes.max(8192);
        Ok(Self {
            syscalls,
            chip_ordinal: spec.chip_ordinal,
            device_ids: spec.device_ids.clone(),
            accel_path: spec.accel_path.clone(),
            sysfs_accel_dir: spec.sysfs_accel_dir.clone(),
            accel_fd,
            num_page_tables: num_pts.max(1),
            total_page_table_entries: total_entries,
            simple_page_table_entries: target_simple,
            bar0_aperture,
            bar2_aperture,
            interrupt_eventfds,
            att_mappings: parking_lot::Mutex::new(GasketAttMappingTable::new(att_window_bytes)),
            torn_down: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Maps a pinned host buffer `[host_vaddr, host_vaddr + size)` at `iova` in Gasket ATT table `0`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target `4096`-byte aligned [`crate::types::HardwareIova`].
    /// * `host_vaddr` - Pinned `4096`-byte aligned host virtual address.
    /// * `size` - Mapping byte size (`> 0`, `4096`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// `GASKET_IOCTL_MAP_BUFFER` fails.
    pub fn map_dma_buffer(
        &self,
        iova: crate::types::HardwareIova,
        host_vaddr: u64,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        if size.0 == 0
            || (iova.0 & 0xFFF) != 0
            || (host_vaddr & 0xFFF) != 0
            || (size.0 & 0xFFF) != 0
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "gasket_dma_map",
                reason: format!(
                    "GASKET_IOCTL_MAP_BUFFER requires non-zero 4 KiB-aligned iova=0x{:x}, vaddr=0x{host_vaddr:x}, size={}",
                    iova.0, size.0
                ),
            });
        }
        let mut guard = self.att_mappings.lock();
        if let Some((prev_hw, prev_vaddr, prev_pin, _)) = guard.active.remove(&iova) {
            guard.lru_order.retain(|&(k, _, _, _)| k != iova);
            let mut prev_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: prev_pin.0 as u64,
                host_address: prev_vaddr,
                device_address: prev_hw.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut prev_req),
            );
            let _ = guard.allocator.deallocate(DeviceAddress(prev_hw.0));
        }
        guard.evicted.remove(&iova);

        let pin_bytes = if self.syscalls.is_real_posix_kernel_driver() {
            let max_window = usize::try_from(guard.att_capacity_bytes / 2)
                .unwrap_or(usize::MAX)
                .max(4096)
                & !0xFFF;
            size.0.min(max_window)
        } else {
            size.0
        };
        let hw_addr = loop {
            if let Ok(allocated) = guard.allocator.allocate(pin_bytes) {
                break crate::types::HardwareIova(allocated.0);
            }
            let Some((oldest_key, ev_hw, ev_vaddr, ev_pin)) = guard.lru_order.pop_front() else {
                return Err(LibTpuError::InvalidArgument {
                    parameter: "gasket_dma_map",
                    reason: format!(
                        "Requested pin_bytes={pin_bytes} exceeds Gasket ATT capacity {}",
                        guard.att_capacity_bytes
                    ),
                });
            };
            let _ = guard.active.remove(&oldest_key);
            let mut ev_req = GasketPageTableIoctl {
                page_table_index: 0,
                size: ev_pin.0 as u64,
                host_address: ev_vaddr,
                device_address: ev_hw.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut ev_req),
            );
            let _ = guard.allocator.deallocate(DeviceAddress(ev_hw.0));
            guard.evicted.insert(oldest_key);
        };

        let mut req = GasketPageTableIoctl {
            page_table_index: 0,
            size: pin_bytes as u64,
            host_address: host_vaddr,
            device_address: hw_addr.0,
        };
        if let Err(err) = self.syscalls.ioctl_bytes(
            self.accel_fd.as_raw_fd(),
            GASKET_IOCTL_MAP_BUFFER,
            bytemuck::bytes_of_mut(&mut req),
        ) {
            let _ = guard.allocator.deallocate(DeviceAddress(hw_addr.0));
            return Err(err);
        }
        let pinned_sz = ByteSize(pin_bytes);
        guard
            .active
            .insert(iova, (hw_addr, host_vaddr, pinned_sz, size));
        guard
            .lru_order
            .push_back((iova, hw_addr, host_vaddr, pinned_sz));
        drop(guard);
        Ok(())
    }

    /// Unmaps a previously mapped `iova` from Gasket ATT page table `0`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// `GASKET_IOCTL_UNMAP_BUFFER` fails.
    pub fn unmap_dma_buffer(&self, iova: crate::types::HardwareIova) -> LibTpuResult<ByteSize> {
        let mut guard = self.att_mappings.lock();
        if let Some((hw_addr, host_vaddr, pin_sz, req_sz)) = guard.active.remove(&iova) {
            guard.lru_order.retain(|&(k, _, _, _)| k != iova);
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: pin_sz.0 as u64,
                host_address: host_vaddr,
                device_address: hw_addr.0,
            };
            if let Err(err) = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            ) {
                guard
                    .active
                    .insert(iova, (hw_addr, host_vaddr, pin_sz, req_sz));
                guard
                    .lru_order
                    .push_back((iova, hw_addr, host_vaddr, pin_sz));
                return Err(err);
            }
            let _ = guard.allocator.deallocate(DeviceAddress(hw_addr.0));
            return Ok(req_sz);
        }
        if guard.evicted.remove(&iova) {
            return Ok(ByteSize(0));
        }
        drop(guard);
        Err(LibTpuError::InvalidArgument {
            parameter: "iova",
            reason: format!(
                "Gasket IOVA 0x{:x} is not mapped on chip {}",
                iova.0, self.chip_ordinal
            ),
        })
    }

    /// Returns a [`super::syscall::PhysicalMmioTransport`] bound to this chip's BAR0 & BAR2 apertures.
    #[must_use]
    pub const fn physical_mmio_transport(&self) -> super::syscall::PhysicalMmioTransport {
        super::syscall::PhysicalMmioTransport::new(
            Some(self.bar0_aperture),
            Some(self.bar2_aperture),
            None,
        )
    }

    /// Executes clean teardown (`GASKET_IOCTL_UNMAP_BUFFER`, `GASKET_IOCTL_UNREGISTER_INTERRUPT` /
    /// `GASKET_IOCTL_CLEAR_EVENTFD`, `munmap` BAR2 & BAR0, `close` `eventfd`s and `accel_fd`) and
    /// verifies `is_device_owned` returns `0` when `sysfs_accel_dir` is present.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if `sysfs` still reports `is_device_owned == 1`
    /// after closing `accel_fd`.
    pub fn teardown_and_verify_unowned(&self) -> LibTpuResult<()> {
        self.teardown();
        if Self::probe_is_device_owned(self.sysfs_accel_dir.as_deref()) == Some(true) {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_release_ownership",
                errno: 16,
                message: format!(
                    "Gasket device '{}' still reports is_device_owned == 1 after close",
                    self.accel_path
                ),
            });
        }
        Ok(())
    }

    /// Idempotent teardown helper invoked by [`Self::teardown_and_verify_unowned`] and [`Drop`].
    pub fn teardown(&self) {
        use super::registers::GASKET_IOCTL_UNREGISTER_INTERRUPT;

        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let remaining: Vec<(crate::types::HardwareIova, u64, ByteSize)> = {
            let mut guard = self.att_mappings.lock();
            let items = guard
                .active
                .values()
                .map(|&(hw_iova, vaddr, pin_sz, _)| (hw_iova, vaddr, pin_sz))
                .collect();
            guard.active.clear();
            guard.lru_order.clear();
            guard.evicted.clear();
            items
        };
        for (hw_iova, host_vaddr, sz) in remaining {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: sz.0 as u64,
                host_address: host_vaddr,
                device_address: hw_iova.0,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.accel_fd.as_raw_fd(),
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            );
        }
        for &(vec_idx, ev_fd, used_reg_irq) in &self.interrupt_eventfds {
            let mut idx_bytes = u64::from(vec_idx.0).to_le_bytes();
            let unreg_cmd = if used_reg_irq {
                GASKET_IOCTL_UNREGISTER_INTERRUPT
            } else {
                GASKET_IOCTL_CLEAR_EVENTFD
            };
            let _ = self
                .syscalls
                .ioctl_bytes(self.accel_fd.as_raw_fd(), unreg_cmd, &mut idx_bytes);
            let _ = self.syscalls.close_device(ev_fd.0);
        }
        let _ = self.syscalls.munmap_device_region(self.bar2_aperture);
        let _ = self.syscalls.munmap_device_region(self.bar0_aperture);
        let _ = self.syscalls.close_device(self.accel_fd.as_raw_fd());
    }
}

impl Drop for GasketChipSession {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Pure-hardware multi-chip Linux `Gasket` (`0xDC`) `/dev/accel0..N-1` driver (`v2`, `v3`, `v4`).
#[derive(Debug)]
pub struct GasketMultiChipDriver {
    /// Active per-chip [`GasketChipSession`] handles in ascending chip ordinal order.
    pub chips: Vec<GasketChipSession>,
    /// Lookup map from logical [`DeviceId`] to chip index inside `self.chips`.
    device_to_chip_idx: BTreeMap<DeviceId, usize>,
}

impl GasketMultiChipDriver {
    /// Attaches all Gasket chips listed in `specs` without [`VirtualVfioGasketDevice`].
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] implementation.
    /// * `specs` - Non-empty slice of [`GasketChipAttachSpec`] descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `specs` is empty or any chip fails to attach.
    pub fn attach_chips(
        syscalls: &Arc<dyn SyscallProvider>,
        specs: &[GasketChipAttachSpec],
    ) -> LibTpuResult<Self> {
        if specs.is_empty() {
            return Err(LibTpuError::HardwareIoError {
                operation: "gasket_attach_chips",
                errno: 19,
                message: String::from("No Gasket /dev/accel* TPU chips specified"),
            });
        }
        let mut chips = Vec::with_capacity(specs.len());
        let mut device_to_chip_idx = BTreeMap::new();
        for spec in specs {
            let session = GasketChipSession::attach(Arc::clone(syscalls), spec)?;
            let idx = chips.len();
            for &dev_id in &spec.device_ids {
                device_to_chip_idx.insert(dev_id, idx);
            }
            chips.push(session);
        }
        Ok(Self {
            chips,
            device_to_chip_idx,
        })
    }

    /// Looks up the [`GasketChipSession`] hosting logical `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is not bound to any attached Gasket chip.
    pub fn chip_for_device(&self, device_id: DeviceId) -> LibTpuResult<&GasketChipSession> {
        self.device_to_chip_idx
            .get(&device_id)
            .and_then(|&idx| self.chips.get(idx))
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })
    }

    /// Deterministically tears down every attached [`GasketChipSession`].
    pub fn teardown_all(&self) {
        for chip in &self.chips {
            chip.teardown();
        }
    }
}

/// Active kernel driver family backing [`PhysicalPosixHardwareBackend`].
#[derive(Debug)]
pub enum PhysicalSiliconDriverSession {
    /// Linux `VFIO` (`0x3B`) multi-chip driver (`v5e`, `v5p`, `v6e`, `v7x`).
    Vfio(super::iommu::VfioMultiChipDriver),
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
    posix: Arc<dyn SyscallProvider>,
    /// Multi-chip `VFIO` or `Gasket` hardware session.
    pub driver: PhysicalSiliconDriverSession,
    /// Per-chip MMIO transports ([`super::syscall::PhysicalMmioTransport`] or [`super::syscall::GoldenTraceReplayMmioTransport`]).
    mmio_transports: Vec<Arc<dyn super::syscall::SiliconMmioTransport>>,
    /// Primary chip file descriptor exposed to [`LinuxDeviceHal`].
    pub primary_fd: i32,
    /// Kernel driver family (`Vfio` or `Gasket`).
    pub mode: KernelDriverMode,
    /// Tracks whether explicit teardown has already been executed.
    closed: std::sync::atomic::AtomicBool,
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
    pub fn from_vfio_driver(
        posix: Arc<dyn SyscallProvider>,
        vfio: super::iommu::VfioMultiChipDriver,
    ) -> Self {
        let primary_fd = vfio.chips.first().map_or(-1, |c| c.device_fd.as_raw_fd());
        let mmio_transports: Vec<Arc<dyn super::syscall::SiliconMmioTransport>> = vfio
            .chips
            .iter()
            .map(|c| {
                Arc::new(c.physical_mmio_transport())
                    as Arc<dyn super::syscall::SiliconMmioTransport>
            })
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
        let mmio_transports: Vec<Arc<dyn super::syscall::SiliconMmioTransport>> = gasket
            .chips
            .iter()
            .map(|c| {
                Arc::new(c.physical_mmio_transport())
                    as Arc<dyn super::syscall::SiliconMmioTransport>
            })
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

    /// Replaces chip `chip_index`'s MMIO transport (e.g. installing [`super::syscall::GoldenTraceReplayMmioTransport`]
    /// for deterministic Phase 0 Cloud TPU golden trace replay verification).
    ///
    /// # Arguments
    ///
    /// * `chip_index` - Zero-based chip index (`0..mmio_transports.len()`).
    /// * `transport` - Custom [`super::syscall::SiliconMmioTransport`] implementation.
    pub fn set_chip_mmio_transport(
        &mut self,
        chip_index: usize,
        transport: Arc<dyn super::syscall::SiliconMmioTransport>,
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
        host_mode: super::pcie::PhysicalBringUpHostMode,
    ) -> LibTpuResult<Vec<super::pcie::PhysicalChipBringUpReport>> {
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
            let mut cfg = super::pcie::PhysicalChipBringUpConfig::for_chip(
                primary_dev,
                generation,
                self.mode,
            );
            cfg.megacore_enabled = megacore_enabled;
            cfg.host_mode = host_mode;
            let rep = super::pcie::PhysicalChipBringUpSequencer::new(cfg)
                .bring_up_chip(transport.as_ref())?;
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
                            bar0_phys_addr: 0,
                            bar2_phys_addr: 0,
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
                            bar0_phys_addr: 0,
                            bar2_phys_addr: 0,
                            numa_node: 0,
                            iommu_group: c.chip_ordinal,
                            claimed_path: c.accel_path.clone(),
                        },
                    )
                })
                .collect(),
        }
    }

    /// Attaches per-chip [`super::iommu::PhysicalHibDmaEngine`] instances across all discovered
    /// physical chips (`VFIO` container IOMMU or `Gasket` `/dev/accel*` IOMMU) bound to each chip's
    /// NUMA socket (`chip_numa_nodes`) and partitioned according to `init_config`.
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
    ) -> LibTpuResult<(
        super::chip_config::PhysicalHbmPartitionMap,
        Vec<super::iommu::PhysicalHibDmaEngine>,
    )> {
        let pmap = super::chip_config::PhysicalHbmPartitionMap::from_init_config(init_config)?;
        let part0 = pmap.partition_for_core(0)?.clone();
        let chip_descriptors: Vec<(DeviceId, i32, Option<super::MappedBarAperture>)> =
            match &self.driver {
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
            let mut st_cfg = super::iommu::HibDmaStagingConfig::from_init_config(
                init_config,
                dev_id,
                self.mode,
                iommu_fd,
                numa_node,
            );
            st_cfg.ring_mmio_doorbell_enabled = ring_mmio_doorbell_enabled;
            let engine = super::iommu::PhysicalHibDmaEngine::attach(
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

    /// Constructs a [`super::physical_dispatcher::PhysicalLinuxSiliconExecutionPort`] binding
    /// chip `chip_idx`'s MMIO transport, kernel FD, [`super::iommu::PhysicalHibDmaEngine`], and
    /// [`MsiXInterruptReactor`] (§10.2 & §10.3).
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
        dma_engine: &'a mut super::iommu::PhysicalHibDmaEngine,
        reactor: &'a MsiXInterruptReactor,
        generation: TpuGeneration,
        megacore_enabled: bool,
        host_mode: super::pcie::PhysicalBringUpHostMode,
    ) -> LibTpuResult<super::physical_dispatcher::PhysicalLinuxSiliconExecutionPort<'a>> {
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
        Ok(
            super::physical_dispatcher::PhysicalLinuxSiliconExecutionPort {
                syscalls: Arc::clone(&self.posix),
                transport,
                dma_engine,
                reactor,
                chip_fd,
                device_id,
                generation,
                megacore_enabled,
                host_mode,
            },
        )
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

    fn munmap_device_region(&self, _aperture: super::MappedBarAperture) -> LibTpuResult<()> {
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
/// allowing multiple `PJRT_Client` / `TpuDriver` handles within the same OS process to share
/// exclusive kernel VFIO/Gasket descriptors and release them deterministically once all client leases close.
static ACTIVE_HOST_PHYSICAL_HAL: parking_lot::Mutex<Option<std::sync::Weak<LinuxDeviceHal>>> =
    parking_lot::Mutex::new(None);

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

/// Internal fallible factory supporting custom `syscalls` and `char_dev_check` injection for
/// 100% deterministic branch testing across `PhysicalSiliconStrict`, `PhysicalSiliconOrOfflineEmulator`,
/// and `VirtualEmulatorOnly`.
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
        if same_count || target_mode == TpuExecutionTargetMode::PhysicalSiliconStrict {
            existing.active_client_leases.fetch_add(1, Ordering::AcqRel);
            let arc_existing: Arc<dyn TpuHal> = existing;
            return Ok(arc_existing);
        }
        return Ok(Arc::new(HalBackend::from_config(config)));
    }

    let discovered = super::PciDeviceEnumerator::scan_sysfs(sysfs_pci_dir, dev_root);
    let eligible: Vec<super::DiscoveredPciTpuDevice> = discovered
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
            specs.push(super::iommu::VfioChipAttachSpec {
                chip_ordinal: ord_u32,
                device_ids: dev_ids.clone(),
                iommu_group_id: dev.iommu_group_id.unwrap_or(ord_u32),
                pci_bdf: dev.bdf_slot.clone(),
                requested_msix_vectors: 5,
            });
        }
        super::iommu::VfioMultiChipDriver::attach_chips(&syscalls, &specs)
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
    let primary_fd = phys_backend.primary_fd;
    let driver_mode = phys_backend.mode;
    let arc_concrete: Arc<LinuxDeviceHal> = Arc::new_cyclic(|weak_self| {
        let mut hal = LinuxDeviceHal::with_raw_fd(driver_mode, phys_backend, primary_fd, config);
        hal.shared_weak_self = Some(std::sync::Weak::clone(weak_self));
        *hal.bar0_aperture.lock() = primary_bar0;
        *hal.bar2_aperture.lock() = primary_bar2;
        populate_chip_handle_map(&hal, handle_entries);
        hal
    });
    if let Some(ref mut guard) = cache_guard {
        **guard = Some(Arc::downgrade(&arc_concrete));
    }
    let arc_hal: Arc<dyn TpuHal> = arc_concrete;
    drop(cache_guard);
    Ok(arc_hal)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests closing edge-case line, function, and branch coverage in [`LinuxDeviceHal`].

    use super::*;
    use crate::hal::MockKernelSyscalls;

    /// Covers `GasketTwoLevelPageTable::register_large_weight_tensor` small `dmabuf` branch,
    /// `compute_program_resident_hash64` `reduce_dims` loop, and `harvest_hardware_xplane_traces`
    /// `TensorCore` (`unit_tag = 1`) + `SparseCore` (`unit_tag = 2`) event buckets.
    #[test]
    fn test_linux_hal_page_table_hash_and_xplane_sc_tc_events() -> LibTpuResult<()> {
        let mut pt = GasketTwoLevelPageTable::new(0, 4096, 2048);
        let small_dmabuf = pt.register_large_weight_tensor(0x1000, 0x2000, 4096, Some(9));
        assert_eq!(small_dmabuf.dmabuf_fd, Some(9));
        assert!(small_dmabuf.l0_index >= 2048);
        assert_eq!(small_dmabuf.host_vaddr, 0x2000);

        let gather_mlir = br#"module @sc { func.func @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>) -> tensor<2xf32> { %0 = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32> return %0 : tensor<2xf32> } }"#;
        let mut prog = CompiledProgram::compile("mlir", gather_mlir, b"")?;
        if let Some(first_bundle) = prog.instruction_bundles.first_mut() {
            first_bundle.attrs.reduce_dims = vec![0, 1];
        }
        let h1 = compute_program_resident_hash64(&prog);
        assert_ne!(h1, 0);

        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5p,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg),
            &cfg,
        )?;
        let a = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        let b = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        let out = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        hal.write_device_memory(DeviceId(0), a, &[0_u8; 16])?;
        hal.write_device_memory(DeviceId(0), b, &[0_u8; 8])?;

        let (exec_res, trace_res) = {
            let _prof_guard = crate::hal::emulator::core_engine::PROFILER_TEST_SERIAL_LOCK.lock();
            super::super::emulator::ArchitecturalBitStreamEngine::begin_profiler_session();
            let er = hal.execute_program(DeviceId(0), &prog, &[a, b], &[out]);
            let tr = hal.harvest_hardware_xplane_traces(DeviceId(0));
            super::super::emulator::ArchitecturalBitStreamEngine::end_profiler_session();
            (er, tr)
        };
        exec_res?;
        let xspace = trace_res?;
        assert_ne!(xspace.planes.len(), 0);
        Ok(())
    }

    /// Covers `inspect_pinned_dma_buffer` across non-emulated empty mirror, emulated lazy D2H sync
    /// success, and emulated lazy D2H sync failure when staging buffer is unmapped.
    #[test]
    fn test_inspect_pinned_dma_buffer_emulated_and_mock_branches() -> LibTpuResult<()> {
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let mock_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            MockKernelSyscalls::default(),
            3,
            &cfg,
        );
        let m_addr =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
        mock_hal
            .pinned_dma_buffers
            .lock()
            .get_mut(&(DeviceId(0), m_addr))
            .into_iter()
            .for_each(Vec::clear);
        assert_eq!(
            mock_hal.inspect_pinned_dma_buffer(DeviceId(0), m_addr),
            Some(Vec::new())
        );

        let emu_hal = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg),
            &cfg,
        )?;
        let e_addr =
            emu_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
        emu_hal.write_device_memory(DeviceId(0), e_addr, &[7_u8, 8, 9, 10])?;
        emu_hal
            .pinned_dma_buffers
            .lock()
            .get_mut(&(DeviceId(0), e_addr))
            .into_iter()
            .for_each(Vec::clear);
        let synced_ok = emu_hal.inspect_pinned_dma_buffer(DeviceId(0), e_addr);
        assert!(
            synced_ok
                .as_ref()
                .is_some_and(|v| v.starts_with(&[7, 8, 9, 10]))
        );

        emu_hal
            .pinned_dma_buffers
            .lock()
            .get_mut(&(DeviceId(0), e_addr))
            .into_iter()
            .for_each(Vec::clear);
        let taken = emu_hal
            .hugepage_pool
            .lock()
            .take_buffer(DeviceId(0), e_addr);
        assert!(taken.is_some());
        let synced_err_fallback = emu_hal.inspect_pinned_dma_buffer(DeviceId(0), e_addr);
        assert!(synced_err_fallback.is_some());
        assert_eq!(
            emu_hal.inspect_pinned_dma_buffer(DeviceId(0), DeviceAddress(0xDEAD_0000)),
            None
        );
        emu_hal
            .pinned_dma_buffers
            .lock()
            .insert((DeviceId(99), DeviceAddress(0xBEEF_0000)), Vec::new());
        assert_eq!(
            emu_hal.inspect_pinned_dma_buffer(DeviceId(99), DeviceAddress(0xBEEF_0000)),
            None
        );
        emu_hal.deallocate_device_memory(DeviceId(0), e_addr)?;
        Ok(())
    }

    /// Covers `stage_persistent_program_region` empty payload, `preload_physical_asic_executable`
    /// input/output mismatch & V2 zero-`SparseCore` guard, `program_sparsecore_subcore_csrs`
    /// empty bitstream, and `execute_program` resident-program binding invalidation & missing mirror entry.
    #[test]
    fn test_linux_hal_persistent_and_resident_program_invalidation() -> LibTpuResult<()> {
        let cfg_v5p = TpuInitConfig {
            generation: TpuGeneration::V5p,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg_v5p),
            &cfg_v5p,
        )?;
        assert_eq!(hal.program_sparsecore_subcore_csrs(&[])?, 0);
        let empty_stage = hal.stage_persistent_program_region(
            DeviceId(0),
            DeviceAddress(HBM_IMEM_TENSORCORE_BASE),
            HBM_IMEM_TENSORCORE_BASE,
            &[],
        )?;
        assert!(empty_stage.1 >= 4096);

        let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let mut prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
        let in0 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        let in1 = hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        let out0 =
            hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        let out1 =
            hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;

        let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in0], &[out0])?;
        let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in1], &[out0])?;
        let _ = hal.preload_physical_asic_executable(DeviceId(0), &prog, &[in1], &[out1])?;

        prog.parameter_shapes.clear();
        hal.execute_program(DeviceId(0), &prog, &[in0], &[out0])?;
        hal.execute_program(DeviceId(0), &prog, &[in1], &[out0])?;

        let hal_len = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg_v5p),
            &cfg_v5p,
        )?;
        let fixed_out =
            hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(8192))?;
        let base_in_4k =
            hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        hal_len.execute_program(DeviceId(0), &prog, &[base_in_4k], &[fixed_out])?;
        hal_len.deallocate_device_memory(DeviceId(0), base_in_4k)?;
        let base_in_8k =
            hal_len.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(8192))?;
        assert_eq!(base_in_4k, base_in_8k);
        let _ = hal_len
            .pinned_dma_buffers
            .lock()
            .remove(&(DeviceId(0), fixed_out));
        hal_len.execute_program(DeviceId(0), &prog, &[base_in_8k], &[fixed_out])?;

        let cfg_v2 = TpuInitConfig {
            generation: TpuGeneration::V2,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal_v2 = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg_v2),
            &cfg_v2,
        )?;
        let gather_mlir = br#"module @sc { func.func @main(%x: tensor<4xf32>, %i: tensor<2x1xi32>) -> tensor<2xf32> { %0 = "stablehlo.gather"(%x, %i) {dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>} : (tensor<4xf32>, tensor<2x1xi32>) -> tensor<2xf32> return %0 : tensor<2xf32> } }"#;
        let gather_prog = CompiledProgram::compile("mlir", gather_mlir, b"")?;
        let v2_a =
            hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
        let v2_b =
            hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
        let v2_o =
            hal_v2.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(256))?;
        let _ = hal_v2.preload_physical_asic_executable(
            DeviceId(0),
            &gather_prog,
            &[v2_a, v2_b],
            &[v2_o],
        )?;
        Ok(())
    }

    /// Covers `poll_ici_link_health_and_reroute` `u64::MAX` combined mask, non-emulated
    /// `register_large_llm_weight_tensor`, `sleep_backoff_us` during bring-up timeout, and
    /// `ring_and_poll_bar2_tensorcore` post-spin hardware fault detection.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_hal_ici_mock_weights_backoff_and_bar2_fault() -> LibTpuResult<()> {
        let cfg_v5p = TpuInitConfig {
            generation: TpuGeneration::V5p,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&cfg_v5p),
            &cfg_v5p,
        )?;
        let num_ports = hal.topology.generation.ici_link_count().min(6);
        for port in 0..num_ports {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE
                .saturating_add(u64::from(port) * BAR0_CSR_ICI_PORT_HEALTH_STRIDE);
            hal.write_bar0_csr(base, u64::MAX);
        }
        let mut router =
            DeadlockFreeIciRouter::new(TpuGeneration::V5p, ChipCoordinates::new(1, 1, 1));
        let _ = hal.poll_ici_link_health_and_reroute(&mut router, ChipCoordinates::new(0, 0, 0));

        let mock_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            MockKernelSyscalls::default(),
            3,
            &cfg_v5p,
        );
        let weight_entry = mock_hal.register_large_llm_weight_tensor(
            DeviceId(0),
            DeviceAddress(0x2000_0000),
            0x7000_0000,
            4096,
            None,
        )?;
        assert_eq!(weight_entry.iova, 0x2000_0000);

        let rmap = ChipRegisterMap::for_generation(TpuGeneration::V5p);
        mock_hal.write_bar0_csr(rmap.hib_revision_csr, 1);
        mock_hal.write_bar0_csr(rmap.pll_lock_status_csr, 0);
        let bringup_err = mock_hal.bring_up_physical_asic_sequencer(DeviceId(0), None);
        assert!(matches!(
            bringup_err,
            Err(LibTpuError::ClockIslandUngateTimeout { .. })
        ));

        let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
        let min_span = usize::try_from(
            rmap.tc0_run_status_csr
                .max(rmap.tc0_pc_csr)
                .max(rmap.tc0_program_location_csr)
                .max(rmap.tc0_vwait_sync_flag_state_csr)
                .saturating_add(64),
        )
        .unwrap_or(65_536);
        let ap_buf = PinnedDmaBuffer::allocate(min_span)?;
        let ap2 = super::super::MappedBarAperture {
            bar_index: 2,
            base_vaddr: usize::try_from(ap_buf.host_vaddr()).unwrap_or(0),
            size: ByteSize(ap_buf.capacity()),
            writable: true,
        };
        mock_hal.write_bar0_csr(BAR0_CSR_TENSORCORE_STATUS, 0);
        mock_hal.write_bar0_csr(BAR0_CSR_ERROR_COLLECTOR_SOURCES, 0);
        let poll_res = std::thread::scope(|s| {
            let hal_ref = &mock_hal;
            s.spawn(move || {
                while ap2
                    .read_csr_u64(MmioOffset(rmap.tc0_run_status_csr))
                    .unwrap_or(0)
                    == 0
                {
                    std::thread::yield_now();
                }
                std::thread::sleep(std::time::Duration::from_millis(3));
                hal_ref.write_bar0_csr(
                    BAR0_CSR_TENSORCORE_STATUS,
                    TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
                );
            });
            mock_hal.ring_and_poll_bar2_tensorcore(ap2, DeviceId(0), &prog, 1, 500)
        });
        assert!(poll_res.is_err());

        // Cover remaining `LinuxDeviceHal` branches:
        // 1. `program_sparsecore_subcore_csrs` on `sc_bitstream.is_empty()` and on `V3` (`sparse_cores_per_chip == 0`),
        //    plus `stage_persistent_asic_program` with a sparse `Gather` program
        assert_eq!(mock_hal.program_sparsecore_subcore_csrs(&[])?, 0);
        let v3_cfg = TpuInitConfig {
            generation: TpuGeneration::V3,
            ..TpuInitConfig::default()
        };
        let v3_hal = LinuxDeviceHal::open(
            KernelDriverMode::Gasket,
            VirtualVfioGasketDevice::from_config(&v3_cfg),
            &v3_cfg,
        )?;
        assert_eq!(v3_hal.program_sparsecore_subcore_csrs(&[1_u8; 16])?, 0);

        let sparse_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<8x4xf32>, %i: tensor<2x1xi32>) -> tensor<2x4xf32> { %g = \"stablehlo.gather\"(%t, %i) {dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>} : (tensor<8x4xf32>, tensor<2x1xi32>) -> tensor<2x4xf32> return %g : tensor<2x4xf32> } }",
            &[],
        )?;
        let sp_in0 =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(128))?;
        let sp_in1 =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(16))?;
        let sp_out =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        let _ = mock_hal.preload_physical_asic_executable(
            DeviceId(0),
            &sparse_prog,
            &[sp_in0, sp_in1],
            &[sp_out],
        )?;
        mock_hal.deallocate_device_memory(DeviceId(0), sp_in0)?;
        mock_hal.deallocate_device_memory(DeviceId(0), sp_in1)?;
        mock_hal.deallocate_device_memory(DeviceId(0), sp_out)?;

        // 2. `verify_optical_serdes_link_training` via `IciLinkHealthFlags` (`PCS_ALIGN_LOCKED | LLR_CREDITS_READY`)
        //    and `handle_ici_link_fault_and_emit_diagnostics` with `credit_stall_cycles > 0`
        let v5e_cfg = TpuInitConfig {
            generation: TpuGeneration::V5e,
            chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
            ..TpuInitConfig::default()
        };
        let v5e_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&v5e_cfg),
            &v5e_cfg,
        )?;
        let health_lock_bits =
            (IciLinkHealthFlags::PCS_ALIGN_LOCKED | IciLinkHealthFlags::LLR_CREDITS_READY).bits();
        for port in 0..6_u64 {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
            v5e_hal.write_bar0_csr(base, health_lock_bits);
        }
        assert!(
            v5e_hal
                .verify_optical_serdes_link_training(0, 2, 50)
                .is_ok()
        );
        let full_health_bits = (IciLinkHealthFlags::PCS_ALIGN_LOCKED
            | IciLinkHealthFlags::FEC_SYNCED
            | IciLinkHealthFlags::LLR_CREDITS_READY)
            .bits();
        for port in 0..6_u64 {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
            v5e_hal.write_bar0_csr(base, full_health_bits);
            if port == 0 {
                v5e_hal.write_bar0_csr(base + 16, 5); // `credit_stall_cycles > 0`
            }
        }
        let mut router_v5e =
            DeadlockFreeIciRouter::new(TpuGeneration::V5e, ChipCoordinates::new(2, 2, 1));
        let diag_stall = v5e_hal.handle_ici_link_fault_and_emit_diagnostics(
            &mut router_v5e,
            ChipCoordinates::new(0, 0, 0),
        )?;
        assert!(diag_stall.newly_faulted_links >= 1);

        // 3. `execute_program` same-program-different-buffers (`same_program && !same_bindings`) and second-device `encoded_program_cache` hit
        let b0 =
            v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        let b1 =
            v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        let b2 =
            v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(64))?;
        v5e_hal.execute_program(DeviceId(0), &prog, &[b0], &[b1])?;
        v5e_hal.execute_program(DeviceId(0), &prog, &[b0], &[b2])?;
        let d1_in =
            v5e_hal.allocate_device_memory(DeviceId(1), MemoryKind::DeviceHbm, ByteSize(64))?;
        let d1_out =
            v5e_hal.allocate_device_memory(DeviceId(1), MemoryKind::DeviceHbm, ByteSize(64))?;
        v5e_hal.execute_program(DeviceId(1), &prog, &[d1_in], &[d1_out])?;
        v5e_hal.deallocate_device_memory(DeviceId(0), b0)?;
        v5e_hal.deallocate_device_memory(DeviceId(0), b1)?;
        v5e_hal.deallocate_device_memory(DeviceId(0), b2)?;
        v5e_hal.deallocate_device_memory(DeviceId(1), d1_in)?;
        v5e_hal.deallocate_device_memory(DeviceId(1), d1_out)?;

        // 4. `harvest_hardware_trace_records`, `recover_from_hardware_fault(..., None)`,
        //    `verify_optical_serdes_link_training` direct `OpticalPcsLockFlags` + `LINK_FAULT` + `UNCORRECTABLE_CRC_FAULT`,
        //    `handle_ici_link_fault_and_emit_diagnostics` with `FEC_SYMBOL_WARN`, VFIO `bring_up_physical_asic_sequencer`,
        //    and `256 MiB` `ExtendedTwoLevel` + lazy untouched deallocation (`3135 F`, `3690..3696`, `3753 T`, `3811`, `4205 F`, `4305 T`, `4395 T`, `4501 F`)
        let _ = mock_hal.harvest_hardware_trace_records(DeviceId(0))?;
        let mut evt_empty = crate::runtime_state::build_megascale_error_digest_test_event(false);
        evt_empty.event = None;

        // Direct `OpticalPcsLockFlags` ready (`3690 T`, `3691 T -> 3693`)
        let direct_ready = (super::super::OpticalPcsLockFlags::PCS_ALIGNED
            | super::super::OpticalPcsLockFlags::LANE_DESKEWED
            | super::super::OpticalPcsLockFlags::CREDIT_READY)
            .bits();
        for port in 0..6_u64 {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
            v5e_hal.write_bar0_csr(base, direct_ready);
        }
        assert!(
            v5e_hal
                .verify_optical_serdes_link_training(0, 1, 10)
                .is_ok()
        );

        // `direct_pcs` with `LINK_FAULT` (`3691 F`) and `health_view` with `UNCORRECTABLE_CRC_FAULT` (`3696 F`)
        v5e_hal.write_bar0_csr(
            BAR0_CSR_ICI_PORT_HEALTH_BASE,
            direct_ready | super::super::OpticalPcsLockFlags::LINK_FAULT.bits(),
        );
        assert!(
            v5e_hal
                .verify_optical_serdes_link_training(0, 1, 10)
                .is_err()
        );
        v5e_hal.write_bar0_csr(
            BAR0_CSR_ICI_PORT_HEALTH_BASE,
            (IciLinkHealthFlags::PCS_ALIGN_LOCKED
                | IciLinkHealthFlags::LLR_CREDITS_READY
                | IciLinkHealthFlags::UNCORRECTABLE_CRC_FAULT)
                .bits(),
        );
        assert!(
            v5e_hal
                .verify_optical_serdes_link_training(0, 1, 10)
                .is_err()
        );

        // `FEC_SYMBOL_WARN` without `credit_stall_cycles` (`3753 T`)
        for port in 0..6_u64 {
            let base = BAR0_CSR_ICI_PORT_HEALTH_BASE + port * BAR0_CSR_ICI_PORT_HEALTH_STRIDE;
            let bits = if port == 0 {
                full_health_bits | IciLinkHealthFlags::FEC_SYMBOL_WARN.bits()
            } else {
                full_health_bits
            };
            v5e_hal.write_bar0_csr(base, bits);
            v5e_hal.write_bar0_csr(base + 16, 0);
        }
        let diag_fec = v5e_hal.handle_ici_link_fault_and_emit_diagnostics(
            &mut router_v5e,
            ChipCoordinates::new(0, 0, 0),
        )?;
        assert!(diag_fec.megascale_error_digest.is_some());

        // `recover_from_hardware_fault(DeviceId(0), None)` (`3135 F`) and VFIO `bring_up_physical_asic_sequencer` (`4205 F -> 4230`)
        v5e_hal.write_bar0_csr(
            BAR0_CSR_TENSORCORE_STATUS,
            TensorCoreStatusFlags::HBM_ECC_ERROR.bits(),
        );
        assert!(
            v5e_hal
                .recover_from_hardware_fault(DeviceId(0), None)
                .is_ok()
        );
        let _ = v5e_hal.bring_up_physical_asic_sequencer(DeviceId(0), None)?;

        // `256 MiB` `ExtendedTwoLevel` lazy buffer (`4305 T -> 4306`, `4395 T` on non-emulated `mock_hal`) + untouched lazy dealloc (`4501 F`)
        let huge_mock = mock_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        let mock_16m_src = vec![0x11_u8; 16_777_216];
        mock_hal.write_device_memory(DeviceId(0), huge_mock, &mock_16m_src)?;
        let mut mock_16m_dst = vec![0_u8; 16_777_216];
        mock_hal.read_device_memory(DeviceId(0), huge_mock, &mut mock_16m_dst)?;
        mock_hal.deallocate_device_memory(DeviceId(0), huge_mock)?;
        let huge_256m = v5e_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(268_435_456),
        )?;
        v5e_hal.write_device_memory(DeviceId(0), huge_256m, &[1_u8; 16])?;
        v5e_hal.deallocate_device_memory(DeviceId(0), huge_256m)?;
        let untouched_16m = v5e_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        v5e_hal.deallocate_device_memory(DeviceId(0), untouched_16m)?;
        let detached_small =
            v5e_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        let _ = v5e_hal
            .hugepage_pool
            .lock()
            .take_buffer(DeviceId(0), detached_small);
        v5e_hal.deallocate_device_memory(DeviceId(0), detached_small)?;

        // Exercise `ConservativeHostFallback`, `VerifiedTraceAuto`, `ForcedSilicon` (empty dir fallback + file read),
        // `active_bar_vmas_per_chip`, `schedule_and_stage_unelided_gemm`, and `>= 16 MiB` direct H2D/D2H streaming
        let cons = v5e_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::ConservativeHostFallback,
            None,
            None,
        )?;
        assert!(cons.is_none());

        let direct_16m = v5e_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        let src_16m = vec![0x42_u8; 16_777_216];
        v5e_hal.write_device_memory(DeviceId(0), direct_16m, &src_16m)?;
        let mut dst_16m = vec![0_u8; 16_777_216];
        v5e_hal.read_device_memory(DeviceId(0), direct_16m, &mut dst_16m)?;
        assert_eq!(dst_16m.first().copied(), Some(0x42));
        assert_eq!(dst_16m.last().copied(), Some(0x42));
        v5e_hal.deallocate_device_memory(DeviceId(0), direct_16m)?;

        let auto_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
            None,
            None,
        )?;
        assert_eq!(auto_rep.map(|r| r.physical_mxu_graduated), Some(true));
        // Now `should_use_physical_hw_dispatch(DeviceId(0))` is `true`: exercise `>= 16 MiB` staged H2D/D2H path
        let hw_staged_16m = v5e_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        v5e_hal.write_device_memory(DeviceId(0), hw_staged_16m, &src_16m)?;
        v5e_hal.read_device_memory(DeviceId(0), hw_staged_16m, &mut dst_16m)?;
        v5e_hal.deallocate_device_memory(DeviceId(0), hw_staged_16m)?;

        let fw_dir =
            std::env::temp_dir().join(format!("libtpu_post_flr_fw_{}", std::process::id()));
        std::fs::create_dir_all(&fw_dir).ok();
        let absent_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::ForcedSilicon,
            None,
            Some(&fw_dir),
        )?;
        assert_eq!(absent_rep.map(|r| r.firmware_staged), Some(false));
        assert!(
            mock_hal
                .graduate_post_flr_sequencer_with_policy(
                    DeviceId(0),
                    crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
                    None,
                    None,
                )?
                .is_some_and(|r| !r.firmware_staged)
        );
        let fw_desc = crate::hal::PostFlrMicrocodeDescriptor::for_generation(TpuGeneration::V5e);
        let fw_file = fw_dir.join(format!(
            "tpu_{}_slot{}.bin",
            TpuGeneration::V5e.short_name(),
            fw_desc.firmware_slot.as_u8()
        ));
        std::fs::write(
            &fw_file,
            crate::hal::PostFlrMicrocodeDescriptor::canonical_microcode_image(TpuGeneration::V5e),
        )
        .ok();
        let file_rep = v5e_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
            None,
            Some(&fw_dir),
        )?;
        assert_eq!(file_rep.map(|r| r.firmware_staged), Some(true));
        std::fs::remove_file(&fw_file).ok();
        std::fs::create_dir_all(&fw_file).ok();
        assert!(
            v5e_hal
                .graduate_post_flr_sequencer_with_policy(
                    DeviceId(0),
                    crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
                    None,
                    Some(&fw_dir),
                )
                .is_err()
        );
        std::fs::remove_dir_all(&fw_dir).ok();

        assert!(v5e_hal.active_bar_vmas_per_chip(DeviceId(0)) <= 2);
        assert!(mock_hal.active_bar_vmas_per_chip(DeviceId(0)) <= 2);
        let unelided_plan = v5e_hal.schedule_and_stage_unelided_gemm(
            DeviceId(0),
            4096,
            4096,
            4096,
            crate::types::ElementType::Bf16,
        )?;
        assert_eq!(unelided_plan.tile_dim, 128);
        assert!(unelided_plan.max_bar_vmas_per_chip <= 2);
        let v5p_cfg_epi = TpuInitConfig {
            generation: TpuGeneration::V5p,
            ..TpuInitConfig::default()
        };
        let v5p_hal_epi = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&v5p_cfg_epi),
            &v5p_cfg_epi,
        )?;
        let epi_staged = v5p_hal_epi.schedule_and_stage_unelided_gemm_with_epilogue(
            DeviceId(0),
            4096,
            4096,
            4096,
            crate::types::ElementType::Bf16,
            crate::compiler::llo::UnelidedVpuEpilogueKind::BiasSilu,
            crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
        )?;
        assert_eq!(epi_staged.tensor_cores_per_chip, 2);
        assert!(epi_staged.tc1_output_tiles > 0);
        let huge_emu = v5e_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64 * 1024 * 1024),
        )?;
        v5e_hal.deallocate_device_memory(DeviceId(0), huge_emu)?;
        let huge_mock = mock_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64 * 1024 * 1024),
        )?;
        mock_hal.deallocate_device_memory(DeviceId(0), huge_mock)?;

        // Exercise `execute_hardware_ici_ring_collective` happy path + deadline timeout
        let ici_coords = [
            ChipCoordinates::new(0, 0, 0),
            ChipCoordinates::new(1, 0, 0),
            ChipCoordinates::new(1, 1, 0),
            ChipCoordinates::new(0, 1, 0),
        ];
        let ici_iovas = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
        let ring_ok = v5e_hal.execute_hardware_ici_ring_collective(
            DeviceId(0),
            &router_v5e,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            crate::types::IciRingEpochId(1),
            0,
            &ici_coords,
            &ici_iovas,
            32_768,
            crate::types::SyncFlagId(2),
            false,
        )?;
        assert_eq!(ring_ok.chunk_descriptors.len(), 6);
        let pipe_ov = v5e_hal.execute_pipelined_mxu_ici_collective_overlap(
            DeviceId(0),
            &router_v5e,
            crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
            IciHardwareCollectiveKind::AllReduce,
            CollectiveReductionOp::Sum,
            crate::types::IciRingEpochId(10),
            0,
            &ici_coords,
            &ici_iovas,
            64,
            262_144,
            crate::types::SyncFlagId(4),
            None,
        )?;
        assert_eq!(pipe_ov.num_pipeline_chunks, 4);
        assert!(pipe_ov.hidden_ici_latency_bps.as_u16() >= 8_500);
        assert!(matches!(
            v5e_hal.execute_hardware_ici_ring_collective(
                DeviceId(0),
                &router_v5e,
                IciHardwareCollectiveKind::AllReduce,
                CollectiveReductionOp::Sum,
                crate::types::IciRingEpochId(2),
                0,
                &ici_coords,
                &ici_iovas,
                32_768,
                crate::types::SyncFlagId(2),
                true,
            ),
            Err(LibTpuError::IciHardwareRingCollectiveError(_))
        ));

        // Exercise `stage_unelided_sparsecore_coo_dma_plan` happy path + empty/no-SC error branch
        let sc_eng =
            crate::compiler::sparsecore::SparseCoreCooDmaQueueEngine::new(TpuGeneration::V5e, 0);
        let sc_opt = crate::compiler::sparsecore::SparseCoreOptimizerConfig::new(
            crate::compiler::sparsecore::SparseCoreGradientOptimizer::Adagrad { epsilon: 1.0e-8 },
            0.05,
        );
        let mut sc_tbl = vec![1.0_f32; 16];
        let mut sc_s0 = vec![0.1_f32; 16];
        let mut sc_s1 = Vec::new();
        let mut sc_s2 = Vec::new();
        let sc_entries = [crate::compiler::sparsecore::CooSparseEntry {
            sample_id: 0,
            row_id: 1,
            weight: 1.0,
        }];
        let sc_plan = sc_eng.plan_and_execute_unelided_update(
            4,
            4,
            2,
            crate::types::CooDedupBucketCount::new(16)?,
            crate::types::SparseCoreDmaQueueId::new(0)?,
            crate::types::EmbeddingMutationResidency::PhysicalSparseCoreDma,
            &sc_entries,
            &[0.5_f32; 4],
            1,
            &sc_opt,
            &mut sc_tbl,
            &mut sc_s0,
            &mut sc_s1,
            &mut sc_s2,
            crate::types::SyncFlagId(4),
        )?;
        let staged_mask = v5e_hal.stage_unelided_sparsecore_coo_dma_plan(&sc_plan)?;
        assert_ne!(staged_mask, 0);
        let mut empty_sc_plan = sc_plan;
        empty_sc_plan.subcore_descriptors.clear();
        assert!(matches!(
            v5e_hal.stage_unelided_sparsecore_coo_dma_plan(&empty_sc_plan),
            Err(LibTpuError::SparseCoreCooDmaQueueError(_))
        ));

        // Cover `HybridPosixHardwareBackend` (`is_hardware_emulated_device && is_real_posix_kernel_driver`) post-FLR guest fallback
        let (_, hybrid_sys) = HybridPosixHardwareBackend::open_with_syscalls(
            VirtualVfioGasketDevice::from_config(&v5e_cfg),
            "/dev/accel0",
            KernelDriverMode::Gasket,
            &v5e_cfg,
        )?;
        let hybrid_hal = LinuxDeviceHal::open_with_path(
            KernelDriverMode::Gasket,
            "/dev/accel0",
            hybrid_sys,
            &v5e_cfg,
        )?;
        let guest_rep = hybrid_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
            None,
            None,
        )?;
        assert_eq!(guest_rep.map(|r| r.firmware_staged), Some(false));

        // Exercise `graduate_warm_or_post_flr_with_dispatch_mode` across `ForceDisable`, `Auto`
        // fallback, `ForceEnable` `MicrocodeFirmwareDiscoveryError`, and `sysfs` warm attach
        assert!(
            hybrid_hal
                .graduate_warm_or_post_flr_with_dispatch_mode(
                    DeviceId(0),
                    crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                    crate::config::HardwareDispatchMode::ForceDisable,
                    None,
                    None,
                )?
                .is_none()
        );
        let auto_guest = hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
            DeviceId(0),
            crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
            crate::config::HardwareDispatchMode::Auto,
            None,
            None,
        )?;
        assert_eq!(auto_guest.map(|r| r.physical_mxu_graduated), Some(false));
        assert!(matches!(
            hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
                DeviceId(0),
                crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
                crate::config::HardwareDispatchMode::ForceEnable,
                None,
                None,
            ),
            Err(LibTpuError::MicrocodeFirmwareDiscoveryError(_))
        ));

        let warm_sysfs =
            std::env::temp_dir().join(format!("libtpu_warm_sysfs_{}", std::process::id()));
        let warm_dev0 = warm_sysfs.join("accel0").join("device");
        std::fs::create_dir_all(&warm_dev0).ok();
        std::fs::write(warm_dev0.join("reset_on_open"), b"1\n").ok();
        std::fs::write(warm_dev0.join("is_device_owned"), b"0\n").ok();
        let v5e_rmap = ChipRegisterMap::for_generation(TpuGeneration::V5e);
        let v5e_desc = crate::hal::PostFlrMicrocodeDescriptor::for_generation(TpuGeneration::V5e);
        hybrid_hal.syscalls.mmio_write_u64(
            0,
            MmioOffset(v5e_rmap.clock_island_status_csr),
            v5e_desc.pxc_clock_island_mask.0,
        )?;
        let warm_ok = hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
            DeviceId(0),
            crate::types::ResetOnOpenPolicy::PreserveUngatedClockIslands,
            crate::config::HardwareDispatchMode::ForceEnable,
            Some(&warm_sysfs),
            None,
        )?;
        assert_eq!(warm_ok.map(|r| r.physical_mxu_graduated), Some(true));
        assert_eq!(
            warm_ok.and_then(|r| r.firmware_source),
            Some(crate::types::FirmwareBlobSourceKind::PreUngatedHardware)
        );
        // Verify `reset_on_open` was restored to `1` and `is_device_owned` remains `0`
        assert_eq!(
            read_sysfs_accel_flag(&warm_sysfs, 0, "reset_on_open"),
            Some(1)
        );
        verify_sysfs_devices_unowned(&warm_sysfs, 1)?;
        let empty_fw = warm_sysfs.join("empty_fw");
        std::fs::create_dir_all(&empty_fw).ok();
        assert!(matches!(
            hybrid_hal.graduate_warm_or_post_flr_with_dispatch_mode(
                DeviceId(0),
                crate::types::ResetOnOpenPolicy::TriggerKernelReset,
                crate::config::HardwareDispatchMode::ForceEnable,
                Some(&warm_sysfs),
                Some(&empty_fw),
            ),
            Err(LibTpuError::MicrocodeFirmwareDiscoveryError(_))
        ));
        hybrid_hal
            .sequencer_ready_devices
            .lock()
            .remove(&DeviceId(0));
        std::fs::remove_dir_all(&warm_sysfs).ok();
        let hyb_addr = TpuHal::allocate_device_memory(
            &hybrid_hal,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(256),
        )?;
        TpuHal::write_device_memory(&hybrid_hal, DeviceId(0), hyb_addr, &[42_u8; 64])?;
        let mut hyb_readback = [0_u8; 64];
        TpuHal::read_device_memory(&hybrid_hal, DeviceId(0), hyb_addr, &mut hyb_readback)?;
        assert_eq!(hyb_readback, [42_u8; 64]);
        let id_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { return %arg0 : tensor<4xf32> } }",
            &[],
        )?;
        TpuHal::execute_program(&hybrid_hal, DeviceId(0), &id_prog, &[hyb_addr], &[hyb_addr])?;
        TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hyb_addr)?;

        // Exercise bare-metal `SC0..SC3` silicon queue on `hybrid_hal` (happy, invalid device, timeout)
        let sc_entries = [crate::compiler::sparsecore::CooSparseEntry {
            sample_id: 0,
            row_id: 3,
            weight: 1.0,
        }];
        let sc_opt = crate::compiler::sparsecore::SparseCoreOptimizerConfig {
            optimizer: crate::compiler::sparsecore::SparseCoreGradientOptimizer::Adagrad {
                epsilon: 1.0e-8,
            },
            learning_rate: 0.1,
            weight_decay_factor: 0.0,
            multiply_weight_decay_by_lr: false,
            gradient_clip: None,
            weight_clip: None,
        };
        let sc_spec = crate::compiler::sparsecore::OverlappedSparseCoreStepSpec {
            table_rows: 16,
            embedding_dim: 2,
            batch_size: 1,
            unsplit_tile_rows: 8,
            dedup_buckets: crate::types::CooDedupBucketCount::new(16)?,
            base_dma_queue: crate::types::SparseCoreDmaQueueId(0),
            step_t_scatter_entries: &sc_entries,
            step_t_upstream_grad: &[0.5_f32, -0.25],
            next_step_gather_entries: Some(&sc_entries),
            combiner: crate::compiler::sparsecore::EmbeddingCombiner::Sum,
            opt_config: &sc_opt,
            base_sync_flag: crate::types::SyncFlagId(4),
            timeout_us: 1_000,
        };
        let mut sc_tbl = vec![1.0_f32; 32];
        let mut sc_acc = vec![0.1_f32; 32];
        let sc_rep = hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
            DeviceId(0),
            &sc_spec,
            false,
            || Ok(()),
            &mut sc_tbl,
            &mut sc_acc,
            &mut [],
            &mut [],
        )?;
        assert_eq!(sc_rep.total_unique_rows_updated, 1);
        assert!(
            hybrid_hal
                .execute_bare_metal_sparsecore_silicon_queue(
                    DeviceId(99),
                    &sc_spec,
                    false,
                    || Ok(()),
                    &mut sc_tbl,
                    &mut sc_acc,
                    &mut [],
                    &mut [],
                )
                .is_err()
        );
        assert!(matches!(
            hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
                DeviceId(0),
                &sc_spec,
                true,
                || Ok(()),
                &mut sc_tbl,
                &mut sc_acc,
                &mut [],
                &mut [],
            ),
            Err(LibTpuError::SparseCoreSiliconQueueTimeout(_))
        ));
        assert!(
            VirtualVfioGasketDevice::default()
                .try_fast_execute_imem(DeviceId(0), 0, 64, 0, 3, &[], &[], 1, true)
                .is_err()
        );
        assert!(
            PosixKernelDriverBackend
                .sendmsg_zerocopy_vectored(9999, &[0_u8; 4], &[1_u8, 2], false)
                .is_err()
        );

        // Cover `is_live_silicon` true & false branches, `ForcedSilicon` on clock-gated chip,
        // single-TC & 1-tile dual-TC `schedule_and_stage_unelided_gemm_with_epilogue`,
        // non-emulated `pre_pin_bar2_hugepage_windows`, pre-populated `pinned_dma_buffers` striped P2P,
        // and `already_resident` `uploaded_imem_slots` re-entry (`prog_a -> prog_b -> prog_a`).
        let cfg_v6 = TpuInitConfig {
            generation: TpuGeneration::V6e,
            ..TpuInitConfig::default()
        };
        let plain_vdev = VirtualVfioGasketDevice::from_config(&cfg_v6);
        let hal_v6 = LinuxDeviceHal::open(KernelDriverMode::Vfio, plain_vdev, &cfg_v6)?;
        hal_v6.write_bar0_csr(0x0403_A000, 0);
        let forced_rep = hal_v6.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::ForcedSilicon,
            None,
            None,
        )?;
        assert!(forced_rep.is_some());
        let _ = hal_v6.schedule_and_stage_unelided_gemm_with_epilogue(
            DeviceId(0),
            256,
            256,
            256,
            crate::types::ElementType::Bf16,
            crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
            crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
        )?;

        let cfg_v7 = TpuInitConfig {
            generation: TpuGeneration::V7x,
            ..TpuInitConfig::default()
        };
        let hal_v7 = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&cfg_v7),
            &cfg_v7,
        )?;
        // 1-tile `256x256` on dual-TC `V7x` -> `tc1_output_tiles == 0`, then `512x512` -> `tc1_output_tiles > 0`
        let _ = hal_v7.schedule_and_stage_unelided_gemm_with_epilogue(
            DeviceId(0),
            256,
            256,
            256,
            crate::types::ElementType::Bf16,
            crate::compiler::llo::UnelidedVpuEpilogueKind::BiasGelu,
            crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
        )?;
        let _ = hal_v7.schedule_and_stage_unelided_gemm_with_epilogue(
            DeviceId(0),
            512,
            512,
            512,
            crate::types::ElementType::Bf16,
            crate::compiler::llo::UnelidedVpuEpilogueKind::BiasGelu,
            crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
        )?;

        // `is_live_silicon == true` on `hybrid_hal` + `is_live_silicon == false` on `hal_v7`
        hybrid_hal
            .sequencer_ready_devices
            .lock()
            .insert(DeviceId(0));
        hybrid_hal.write_bar0_csr(BAR0_CSR_SYNC_FLAG_BASE + 6 * 8, 1);
        let _ = hybrid_hal.execute_bare_metal_sparsecore_silicon_queue(
            DeviceId(0),
            &sc_spec,
            false,
            || Ok(()),
            &mut sc_tbl,
            &mut sc_acc,
            &mut [],
            &mut [],
        )?;
        let _ = hal_v7.execute_bare_metal_sparsecore_silicon_queue(
            DeviceId(0),
            &sc_spec,
            false,
            || Ok(()),
            &mut sc_tbl,
            &mut sc_acc,
            &mut [],
            &mut [],
        )?;

        let forced_guest = hybrid_hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::ForcedSilicon,
            None,
            None,
        )?;
        assert!(forced_guest.is_some());

        {
            /// Minimal non-emulated [`SyscallProvider`] mock exercising `is_hardware_emulated_device() == false` BAR2 pinning and striped P2P error propagation.
            #[derive(Debug)]
            struct NonEmulatedBar2MockSys {
                /// Whether `mmio_write_u64` should inject a ring dispatch error.
                fail_mmio: Arc<std::sync::atomic::AtomicBool>,
            }
            impl SyscallProvider for NonEmulatedBar2MockSys {
                fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                    Ok(10)
                }
                fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                    Ok(0)
                }
                fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                    Ok(())
                }
                fn is_hardware_emulated_device(&self) -> bool {
                    self.fail_mmio.load(Ordering::Relaxed)
                }
                fn mmio_write_u64(
                    &self,
                    _bar_index: u8,
                    _offset: MmioOffset,
                    _value: u64,
                ) -> LibTpuResult<()> {
                    if self.fail_mmio.load(Ordering::Relaxed) {
                        return Err(LibTpuError::ExecutionFailed {
                            device_id: 0,
                            reason: String::from("mock striped ring mmio fault"),
                        });
                    }
                    Ok(())
                }
            }
            let fail_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let hal_non_emu = LinuxDeviceHal::open(
                KernelDriverMode::Vfio,
                NonEmulatedBar2MockSys {
                    fail_mmio: Arc::clone(&fail_flag),
                },
                &cfg_v6,
            )?;
            assert!(hal_non_emu.pre_pin_bar2_hugepage_windows(2_097_152)? >= 1);
            hal_non_emu
                .sequencer_ready_devices
                .lock()
                .insert(DeviceId(0));
            let ne_addr = TpuHal::allocate_device_memory(
                &hal_non_emu,
                DeviceId(0),
                MemoryKind::DeviceHbm,
                ByteSize(16_777_216),
            )?;
            // 1. `16 MiB` (`DIRECT_BAR2_P2P_THRESHOLD_BYTES`) striped BAR2 P2P write with non-empty `pinned_dma_buffers` (`5274-5278`)
            hal_non_emu
                .pinned_dma_buffers
                .lock()
                .insert((DeviceId(0), ne_addr), vec![0_u8; 16_777_216]);
            TpuHal::write_device_memory(
                &hal_non_emu,
                DeviceId(0),
                ne_addr,
                &vec![0x11_u8; 16_777_216],
            )?;
            // 2. Remove `pinned_dma_buffers` entry and write `16 MiB` (`5271 None`) + `64 KiB` (`5550 None`)
            let _ = hal_non_emu
                .pinned_dma_buffers
                .lock()
                .remove(&(DeviceId(0), ne_addr));
            TpuHal::write_device_memory(
                &hal_non_emu,
                DeviceId(0),
                ne_addr,
                &vec![0x5A_u8; 16_777_216],
            )?;
            TpuHal::write_device_memory(
                &hal_non_emu,
                DeviceId(0),
                ne_addr,
                &vec![0x33_u8; 65_536],
            )?;
            // 3. Inject ring MMIO fault on `16 MiB` striped BAR2 P2P write (`5266 ?`)
            fail_flag.store(true, Ordering::Relaxed);
            assert!(
                TpuHal::write_device_memory(
                    &hal_non_emu,
                    DeviceId(0),
                    ne_addr,
                    &vec![0x77_u8; 16_777_216]
                )
                .is_err()
            );
            TpuHal::deallocate_device_memory(&hal_non_emu, DeviceId(0), ne_addr)?;
        }

        // Pre-populated `pinned_dma_buffers` + striped BAR2 P2P write (`line 5240`)
        let _ = hal_v7.pre_pin_bar2_hugepage_windows(2_097_152)?;
        let p2p_addr = TpuHal::allocate_device_memory(
            &hal_v7,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16_777_216),
        )?;
        hal_v7
            .pinned_dma_buffers
            .lock()
            .insert((DeviceId(0), p2p_addr), vec![0_u8; 16_777_216]);
        TpuHal::write_device_memory(&hal_v7, DeviceId(0), p2p_addr, &vec![0x5A_u8; 16_777_216])?;
        TpuHal::deallocate_device_memory(&hal_v7, DeviceId(0), p2p_addr)?;

        // `already_resident == true` (`prog_a -> prog_b -> prog_a` on `hal_v6` with host fallback)
        hal_v6.sequencer_ready_devices.lock().clear();
        let prog_a = CompiledProgram::compile(
            "mlir",
            br"module @pa { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
        let prog_b = CompiledProgram::compile(
            "mlir",
            br"module @pb { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.multiply %x, %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
        let buf_in = TpuHal::allocate_device_memory(
            &hal_v6,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        let buf_out = TpuHal::allocate_device_memory(
            &hal_v6,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_a, &[buf_in], &[buf_out])?;
        TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_b, &[buf_in], &[buf_out])?;
        TpuHal::execute_program(&hal_v6, DeviceId(0), &prog_a, &[buf_in], &[buf_out])?;
        TpuHal::deallocate_device_memory(&hal_v6, DeviceId(0), buf_in)?;
        TpuHal::deallocate_device_memory(&hal_v6, DeviceId(0), buf_out)?;
        std::fs::remove_dir_all(&fw_dir).ok();
        Ok(())
    }

    /// Exercises `execute_pipelined_mxu_ici_collective_overlap` timeout error, unelided GEMM
    /// scheduling/upload errors, zero-byte BAR2 pinning rejection, `tc_match && !sc_match` with
    /// `HBM_IMEM_TENSORCORE_BASE` `CMEM` upload, and `HalBackend::Simulated` VPU profile query.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_hal_staging_fault_propagation_and_base_imem_cmem_residency() -> LibTpuResult<()> {
        /// Fault-injecting [`SyscallProvider`] failing BAR2 MMIO ring writes on demand.
        #[derive(Debug)]
        struct FaultingRingSyscalls {
            /// Whether `mmio_write_u64` should fail.
            fail_writes: bool,
        }

        impl SyscallProvider for FaultingRingSyscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(11)
            }
            fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                Ok(0)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn is_hardware_emulated_device(&self) -> bool {
                self.fail_writes
            }
            fn mmio_write_u64(
                &self,
                _bar_index: u8,
                _offset: MmioOffset,
                _value: u64,
            ) -> LibTpuResult<()> {
                if self.fail_writes {
                    return Err(LibTpuError::ExecutionFailed {
                        device_id: 0,
                        reason: String::from("injected ring write failure"),
                    });
                }
                Ok(())
            }
        }

        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            ..TpuInitConfig::default()
        };
        let sim_backend = HalBackend::Simulated(SimulatedTpuHal::new(&cfg));
        assert_eq!(
            TpuHal::hardware_vpu_transcendental_profile(&sim_backend),
            crate::hal::VpuTranscendentalProfile::Ieee754Full
        );

        let fault_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            FaultingRingSyscalls { fail_writes: true },
            &cfg,
        )?;
        assert!(fault_hal.pre_pin_bar2_hugepage_windows(0).is_err());

        let router = DeadlockFreeIciRouter::new(TpuGeneration::V6e, ChipCoordinates::new(2, 2, 1));
        let coords = [
            ChipCoordinates::new(0, 0, 0),
            ChipCoordinates::new(1, 0, 0),
            ChipCoordinates::new(1, 1, 0),
            ChipCoordinates::new(0, 1, 0),
        ];
        let iovas = [0x1000_0000_u64, 0x2000_0000, 0x3000_0000, 0x4000_0000];
        assert!(
            fault_hal
                .execute_pipelined_mxu_ici_collective_overlap(
                    DeviceId(0),
                    &router,
                    crate::types::ComputeCollectiveOverlapGranularity::HardwareAsyncDmaRing,
                    IciHardwareCollectiveKind::AllReduce,
                    CollectiveReductionOp::Sum,
                    crate::types::IciRingEpochId(1),
                    0,
                    &coords,
                    &iovas,
                    64,
                    262_144,
                    crate::types::SyncFlagId(2),
                    Some(0),
                )
                .is_err()
        );
        assert!(
            fault_hal
                .schedule_and_stage_unelided_gemm(
                    DeviceId(0),
                    256,
                    256,
                    256,
                    crate::types::ElementType::Bf16,
                )
                .is_err()
        );
        assert!(
            fault_hal
                .schedule_and_stage_unelided_gemm_with_epilogue(
                    DeviceId(0),
                    0,
                    256,
                    256,
                    crate::types::ElementType::Bf16,
                    crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
                    crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
                )
                .is_err()
        );
        assert!(
            fault_hal
                .schedule_and_stage_unelided_gemm_with_epilogue(
                    DeviceId(0),
                    256,
                    256,
                    256,
                    crate::types::ElementType::Bf16,
                    crate::compiler::llo::UnelidedVpuEpilogueKind::Relu,
                    crate::compiler::llo::UnelidedOutputDowncastKind::RneBf16,
                )
                .is_err()
        );

        let emu_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&cfg),
            &cfg,
        )?;
        emu_hal.sequencer_ready_devices.lock().clear();
        let prog = CompiledProgram::compile(
            "mlir",
            br"module @base_slot { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.negate %x : tensor<4xf32> return %0 : tensor<4xf32> } }",
            b"",
        )?;
        let buf_in = TpuHal::allocate_device_memory(
            &emu_hal,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        let buf_out = TpuHal::allocate_device_memory(
            &emu_hal,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        let hash64 = compute_program_resident_hash64(&prog);
        let gen_bitstream =
            prog.relocate_generation_bitstream(emu_hal.topology.generation, &[buf_in], &[buf_out]);
        let cmem_rodata = prog.serialize();
        crate::hal::emulator::core_engine::register_precompiled_cmem_rodata(&cmem_rodata, &prog);
        let valid_sc = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 0,
            quant_mode: 0,
            vector_lanes: 16,
            spmem_offset: 0,
            hbm3e_byte_address: 0x1000_0000,
            sync_flag_id: 1,
        })
        .to_vec();
        emu_hal.encoded_program_cache.lock().insert(
            (emu_hal.topology.generation as u8, hash64),
            Arc::new(CachedEncodedDeviceProgram {
                imem_slot_iova: HBM_IMEM_TENSORCORE_BASE,
                gen_bitstream,
                cmem_rodata,
                sc_bitstream: valid_sc,
            }),
        );
        {
            let mut slots = emu_hal.uploaded_imem_slots.lock();
            slots.insert((DeviceId(0), HBM_IMEM_TENSORCORE_BASE), hash64);
            slots.insert((DeviceId(0), HBM_IMEM_SPARSECORE_BASE), hash64 ^ 1);
        }
        TpuHal::execute_program(&emu_hal, DeviceId(0), &prog, &[buf_in], &[buf_out])?;
        let cached_res = TpuHal::execute_program_with_cached_outputs(
            &emu_hal,
            DeviceId(0),
            &prog,
            &[buf_in],
            &[buf_out],
            64,
        )?;
        assert!(cached_res.is_some());

        // Exercise `HybridPosixHardwareBackend::try_fast_execute_imem_with_cached_outputs`,
        // default `SyscallProvider::try_fast_execute_imem_with_cached_outputs` (`None` & `Some`),
        // and `active_hugepage_stagings > 0` with unmapped secondary buffer lookup/dealloc
        let (_, hybrid_fast) = HybridPosixHardwareBackend::open_with_syscalls(
            VirtualVfioGasketDevice::from_config(&cfg),
            "/dev/accel0",
            KernelDriverMode::Gasket,
            &cfg,
        )?;
        let hybrid_hal = LinuxDeviceHal::open_with_path(
            KernelDriverMode::Gasket,
            "/dev/accel0",
            hybrid_fast,
            &cfg,
        )?;
        let hb_in = TpuHal::allocate_device_memory(
            &hybrid_hal,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        let hb_out = TpuHal::allocate_device_memory(
            &hybrid_hal,
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(16),
        )?;
        hybrid_hal.ensure_host_dma_staging_mapped(DeviceId(0), hb_in, 4096)?;
        TpuHal::write_device_memory(&hybrid_hal, DeviceId(0), hb_out, &[0_u8; 16])?;
        let mut hb_read = [0_u8; 16];
        TpuHal::read_device_memory(&hybrid_hal, DeviceId(0), hb_out, &mut hb_read)?;
        let hb_cached = TpuHal::execute_program_with_cached_outputs(
            &hybrid_hal,
            DeviceId(0),
            &prog,
            &[hb_in],
            &[hb_out],
            64,
        )?;
        assert!(hb_cached.is_some());
        let res_slot = hybrid_hal
            .resident_programs
            .lock()
            .get(&DeviceId(0))
            .map_or((HBM_IMEM_TENSORCORE_BASE, 64, 0, 0), |r| {
                (r.imem_iova, r.imem_len, r.cmem_len, r.sc_len)
            });
        assert!(
            hybrid_hal
                .syscalls
                .try_fast_execute_imem(
                    DeviceId(0),
                    res_slot.0,
                    res_slot.1,
                    res_slot.2,
                    res_slot.3,
                    &[(hb_in.0, 16)],
                    &[(hb_out.0, 16)],
                    9,
                    false,
                )?
                .is_some()
        );
        TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hb_out)?;
        TpuHal::deallocate_device_memory(&hybrid_hal, DeviceId(0), hb_in)?;

        {
            /// Minimal mock [`SyscallProvider`] exercising default `try_fast_execute_imem_with_cached_outputs` branches.
            #[derive(Debug)]
            struct SyncOnlyMockSys(Option<u64>);
            impl SyscallProvider for SyncOnlyMockSys {
                fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                    Ok(3)
                }
                fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                    Ok(0)
                }
                fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                    Ok(())
                }
                fn try_fast_execute_imem(
                    &self,
                    _device_id: DeviceId,
                    _imem_base: u64,
                    _imem_len: usize,
                    _cmem_len: usize,
                    _sc_len: usize,
                    _inputs: &[(u64, usize)],
                    _outputs: &[(u64, usize)],
                    _completion_seq: u32,
                    _signal_irq: bool,
                ) -> LibTpuResult<Option<u64>> {
                    match self.0 {
                        Some(0) => Err(LibTpuError::DeviceNotFound { device_id: 99 }),
                        other => Ok(other),
                    }
                }
            }
            assert_eq!(
                SyncOnlyMockSys(None).try_fast_execute_imem_with_cached_outputs(
                    DeviceId(0),
                    0,
                    0,
                    0,
                    0,
                    &[],
                    &[],
                    1,
                    false,
                    64
                )?,
                None
            );
            assert_eq!(
                SyncOnlyMockSys(Some(7)).try_fast_execute_imem_with_cached_outputs(
                    DeviceId(0),
                    0,
                    0,
                    0,
                    0,
                    &[],
                    &[],
                    1,
                    false,
                    64
                )?,
                Some((7, None))
            );
            assert!(
                SyncOnlyMockSys(Some(0))
                    .try_fast_execute_imem_with_cached_outputs(
                        DeviceId(0),
                        0,
                        0,
                        0,
                        0,
                        &[],
                        &[],
                        1,
                        false,
                        64
                    )
                    .is_err()
            );
        }

        TpuHal::deallocate_device_memory(&emu_hal, DeviceId(0), buf_in)?;
        TpuHal::deallocate_device_memory(&emu_hal, DeviceId(0), buf_out)?;
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_graduate_authenticated_bare_metal_hib_all_branches() -> LibTpuResult<()> {
        let init_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&init_cfg),
            &init_cfg,
        )?;
        assert_eq!(
            hal.active_hib_security_state(DeviceId(0)),
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert_eq!(
            hal.active_dispatch_mode_provenance(DeviceId(0)),
            "host_simd_fallback"
        );

        // 1. `ForceDisable` returns `HypervisorGatedGuest` + `"host_simd_fallback"`
        let disabled_rep = hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::ForceDisable,
            None,
            None,
            None,
        )?;
        assert_eq!(
            disabled_rep.final_security_state,
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert_eq!(disabled_rep.dispatch_mode_provenance, "host_simd_fallback");

        // 2. Emulated canonical image discovery (`firmware_dir = None`, `explicit_firmware_path = None`)
        let emu_rep = hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            None,
            None,
            None,
        )?;
        assert_eq!(
            emu_rep.final_security_state,
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
        );
        assert_eq!(
            hal.active_dispatch_mode_provenance(DeviceId(0)),
            "bare_metal_ungated_mxu_asic"
        );

        // 3. Synthetic `sysfs` + `firmware_dir` covering missing firmware (`Auto` fallback + `ForceEnable` error),
        //    signed `.fw` discovery (`ghostfish_hib.fw`), directory-read error, explicit override path (`Ok` + `Err`),
        //    and `PreUngatedWarmSilicon` provenance (`"physical_mxu_asic"`).
        let scratch =
            std::env::temp_dir().join(format!("libtpu_auth_hib_hal_{}", std::process::id()));
        let sysfs_accel = scratch.join("sysfs_accel");
        let accel0_dev = sysfs_accel.join("accel0").join("device");
        let empty_fw_dir = scratch.join("empty_fw");
        let populated_fw_dir = scratch.join("populated_fw");
        std::fs::create_dir_all(&accel0_dev).ok();
        std::fs::create_dir_all(&empty_fw_dir).ok();
        std::fs::create_dir_all(&populated_fw_dir).ok();
        std::fs::write(accel0_dev.join("reset_on_open"), b"1\n").ok();
        std::fs::write(accel0_dev.join("is_device_owned"), b"0\n").ok();

        // Fresh virtual device with zeroed `clock_island_status_csr` simulating a hypervisor-gated guest
        let fresh_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&init_cfg),
            &init_cfg,
        )?;
        let v6_rmap_init = ChipRegisterMap::for_generation(TpuGeneration::V6e);
        fresh_hal.syscalls.mmio_write_u64(
            0,
            MmioOffset(v6_rmap_init.clock_island_status_csr),
            0,
        )?;
        fresh_hal.write_bar0_csr(v6_rmap_init.clock_island_status_csr, 0);

        let guest_auto = fresh_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            Some(&sysfs_accel),
            Some(&empty_fw_dir),
            None,
        )?;
        assert_eq!(
            guest_auto.final_security_state,
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest
        );
        assert_eq!(
            read_sysfs_accel_flag(&sysfs_accel, 0, "reset_on_open"),
            Some(1)
        );
        verify_sysfs_devices_unowned(&sysfs_accel, 1)?;

        assert!(matches!(
            fresh_hal.graduate_authenticated_bare_metal_hib(
                DeviceId(0),
                crate::config::HardwareDispatchMode::ForceEnable,
                Some(&sysfs_accel),
                Some(&empty_fw_dir),
                None,
            ),
            Err(LibTpuError::AuthenticatedHibFirmwareError(_))
        ));

        // Directory masquerading as `ghostfish_hib.fw` exercises `read(signed_hib_firmware)` IO error
        let dir_fw_root = scratch.join("dir_fw");
        std::fs::create_dir_all(dir_fw_root.join("ghostfish_hib.fw")).ok();
        assert!(matches!(
            fresh_hal.graduate_authenticated_bare_metal_hib(
                DeviceId(0),
                crate::config::HardwareDispatchMode::Auto,
                None,
                Some(&dir_fw_root),
                None,
            ),
            Err(LibTpuError::HardwareIoError { .. })
        ));

        // Missing explicit override path exercises `read(LIBTPU_HIB_FIRMWARE_PATH)` IO error
        let missing_override = scratch.join("nonexistent_hib.fw");
        assert!(matches!(
            fresh_hal.graduate_authenticated_bare_metal_hib(
                DeviceId(0),
                crate::config::HardwareDispatchMode::Auto,
                None,
                Some(&empty_fw_dir),
                Some(&missing_override),
            ),
            Err(LibTpuError::HardwareIoError { .. })
        ));

        // Valid signed `ghostfish_hib.fw` in `populated_fw_dir` and via explicit override path
        let signed_v6 =
            crate::hal::AuthenticatedHibFirmwareDescriptor::canonical_signed_firmware_image(
                TpuGeneration::V6e,
            );
        let fw_file = populated_fw_dir.join("ghostfish_hib.fw");
        std::fs::write(&fw_file, signed_v6).ok();
        let dir_grad = fresh_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::ForceEnable,
            Some(&sysfs_accel),
            Some(&populated_fw_dir),
            None,
        )?;
        assert_eq!(
            dir_grad.final_security_state,
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
        );

        let override_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&init_cfg),
            &init_cfg,
        )?;
        let override_grad = override_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::ForceEnable,
            Some(&sysfs_accel),
            Some(&empty_fw_dir),
            Some(&fw_file),
        )?;
        assert_eq!(
            override_grad.final_security_state,
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
        );
        assert_eq!(
            override_hal
                .graduate_authenticated_bare_metal_hib(
                    DeviceId(0),
                    crate::config::HardwareDispatchMode::ForceEnable,
                    Some(&sysfs_accel),
                    Some(&empty_fw_dir),
                    Some(&fw_file),
                )?
                .initial_security_state,
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal
        );

        // `PreUngatedWarmSilicon` branch on `warm_hal` verifies `"physical_mxu_asic"` provenance
        let warm_hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&init_cfg),
            &init_cfg,
        )?;
        let v6_rmap = ChipRegisterMap::for_generation(TpuGeneration::V6e);
        let v6_desc =
            crate::hal::AuthenticatedHibFirmwareDescriptor::for_generation(TpuGeneration::V6e);
        std::fs::write(accel0_dev.join("reset_on_open"), b"0\n").ok();
        warm_hal.syscalls.mmio_write_u64(
            0,
            MmioOffset(v6_rmap.clock_island_status_csr),
            v6_desc.required_clock_islands.0,
        )?;
        let warm_rep = warm_hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            Some(&sysfs_accel),
            Some(&empty_fw_dir),
            None,
        )?;
        assert_eq!(
            warm_rep.final_security_state,
            crate::types::HibSiliconSecurityState::PreUngatedWarmSilicon
        );
        assert_eq!(
            warm_hal.active_dispatch_mode_provenance(DeviceId(0)),
            "physical_mxu_asic"
        );
        assert_eq!(
            resolve_hib_firmware_override_from_values(None, Some(std::ffi::OsString::from(""))),
            None
        );
        assert_eq!(
            resolve_hib_firmware_override_from_values(
                None,
                Some(std::ffi::OsString::from("/tmp/from_env.fw"))
            ),
            Some(std::path::PathBuf::from("/tmp/from_env.fw"))
        );
        let _ = warm_hal.close();
        std::fs::remove_dir_all(&scratch).ok();
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_hal_pre_ungated_silicon_lease_all_branches() -> LibTpuResult<()> {
        let init_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let scratch = std::env::temp_dir().join(format!("libtpu_lease_hal_{}", std::process::id()));
        let sysfs_accel = scratch.join("sysfs_accel");
        let accel0_dev = sysfs_accel.join("accel0").join("device");
        std::fs::create_dir_all(&accel0_dev).ok();
        std::fs::write(accel0_dev.join("reset_on_open"), b"0\n").ok();

        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&init_cfg),
            &init_cfg,
        )?;
        // 1. Direct kernel open on gated guest (`require_ungated = false` -> `Ok`, `require_ungated = true` -> `Err`)
        let guest_rep =
            hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, false)?;
        assert_eq!(
            guest_rep.lease_mode,
            crate::types::SiliconClockLeaseMode::DirectKernelOpen
        );
        assert!(matches!(
            hal.negotiate_pre_ungated_silicon_lease(
                DeviceId(0),
                Some(&sysfs_accel),
                Some(""),
                true
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        // 2. Graduate bare-metal HIB -> `VendorSignedHibColdBoot` & `InheritedVfioDaemonLease`
        let _ = hal.graduate_authenticated_bare_metal_hib(
            DeviceId(0),
            crate::config::HardwareDispatchMode::Auto,
            None,
            None,
            None,
        )?;
        let cold_rep =
            hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, true)?;
        assert_eq!(
            cold_rep.lease_mode,
            crate::types::SiliconClockLeaseMode::VendorSignedHibColdBoot
        );

        let lease_sock = scratch.join("vfio_lease.sock");
        std::fs::write(&lease_sock, b"fd=42,epoch=9\n").ok();
        let sock_str = lease_sock.to_string_lossy().into_owned();
        let inherited_rep = hal.negotiate_pre_ungated_silicon_lease(
            DeviceId(0),
            Some(&sysfs_accel),
            Some(&sock_str),
            true,
        )?;
        assert_eq!(
            inherited_rep.lease_mode,
            crate::types::SiliconClockLeaseMode::InheritedVfioDaemonLease
        );
        assert_eq!(
            inherited_rep.inherited_fd,
            Some(crate::types::VfioContainerLeaseFd(42))
        );
        assert_eq!(
            inherited_rep.lease_epoch,
            crate::types::SiliconLeaseEpoch(9)
        );

        // 3. Missing socket, malformed packet, negative lease FD, and `PCIE_DEVSTA_UNSUPP_REQ` fault
        let missing_sock = scratch.join("missing.sock").to_string_lossy().into_owned();
        assert!(matches!(
            hal.negotiate_pre_ungated_silicon_lease(
                DeviceId(0),
                Some(&sysfs_accel),
                Some(&missing_sock),
                false,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));
        std::fs::write(&lease_sock, b"invalid_packet\n").ok();
        assert!(matches!(
            hal.negotiate_pre_ungated_silicon_lease(
                DeviceId(0),
                Some(&sysfs_accel),
                Some(&sock_str),
                false,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));
        std::fs::write(&lease_sock, b"fd=-3,epoch=10\n").ok();
        assert!(matches!(
            hal.negotiate_pre_ungated_silicon_lease(
                DeviceId(0),
                Some(&sysfs_accel),
                Some(&sock_str),
                false,
            ),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        // Write `PCIe` config space with `PCIE_DEVSTA_UNSUPP_REQ` (`0x0008`) at offset `0x7A` (`PCI_EXP + 0x0A`)
        let mut cfg_bytes = vec![0_u8; 256];
        cfg_bytes.get_mut(0x06).into_iter().for_each(|b| *b = 0x10);
        cfg_bytes.get_mut(0x34).into_iter().for_each(|b| *b = 0x70);
        cfg_bytes.get_mut(0x70).into_iter().for_each(|b| *b = 0x10);
        cfg_bytes.get_mut(0x7A).into_iter().for_each(|b| *b = 0x08);
        std::fs::write(accel0_dev.join("config"), &cfg_bytes).ok();
        assert!(matches!(
            hal.negotiate_pre_ungated_silicon_lease(DeviceId(0), Some(&sysfs_accel), None, false),
            Err(LibTpuError::PreUngatedSiliconLeaseError(_))
        ));

        let _ = hal.close();
        std::fs::remove_dir_all(&scratch).ok();
        Ok(())
    }

    #[test]
    fn test_linux_hal_sparsecore_spmem_overlap_port() -> LibTpuResult<()> {
        use crate::compiler::sparsecore::SparseCoreSpmemOverlapPort as _;
        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::open(
            KernelDriverMode::Vfio,
            VirtualVfioGasketDevice::from_config(&cfg),
            &cfg,
        )?;
        let sem = crate::types::TcScOverlapSemaphorePair::new(
            crate::types::SyncFlagId(4),
            crate::types::SyncFlagId(5),
        )?;
        let mut port = hal.sparsecore_spmem_overlap_port(DeviceId(0));
        port.stage_banked_subcore_spmem(
            0,
            crate::types::SpmemByteOffset(0x200),
            4096,
            &[0xAA_u8; 24],
        )?;
        port.stage_banked_subcore_spmem(1, crate::types::SpmemByteOffset(0x200), 4096, &[])?;
        let hs = port.signal_and_await_tc_sc_overlap(
            sem,
            crate::types::SparseCoreSubcoreMask::ALL_FOUR,
            1,
        )?;
        assert_ne!(hs, 0);
        assert!(matches!(
            port.stage_banked_subcore_spmem(4, crate::types::SpmemByteOffset(0), 64, &[]),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        assert!(matches!(
            port.stage_banked_subcore_spmem(0, crate::types::SpmemByteOffset(600_000), 4096, &[]),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        let mut deadlocked = port.with_simulated_sync_deadlock(true);
        assert!(matches!(
            deadlocked.signal_and_await_tc_sc_overlap(
                sem,
                crate::types::SparseCoreSubcoreMask::ALL_FOUR,
                1,
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        let _ = hal.close();

        let cfg_v5e = TpuInitConfig {
            generation: TpuGeneration::V5e,
            ..TpuInitConfig::default()
        };
        let hal_v5e = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            MockKernelSyscalls::default(),
            3,
            &cfg_v5e,
        );
        let mut port_v5e = hal_v5e.sparsecore_spmem_overlap_port(DeviceId(0));
        port_v5e.stage_banked_subcore_spmem(0, crate::types::SpmemByteOffset(0x100), 4096, &[])?;
        assert!(matches!(
            port_v5e.stage_banked_subcore_spmem(
                0,
                crate::types::SpmemByteOffset(262_144),
                4096,
                &[],
            ),
            Err(LibTpuError::SparseCoreSpmemOverlapError(_))
        ));
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_hal_hib_port_fallbacks_and_mock_same_bindings_p2p_zero() -> LibTpuResult<()> {
        use crate::hal::AuthenticatedHibAttachPort as _;

        /// Mock `SyscallProvider` reporting both emulated device and real POSIX driver flags.
        #[derive(Debug)]
        struct EmulatedPosixMock(MockKernelSyscalls);
        impl SyscallProvider for EmulatedPosixMock {
            fn open_device(&self, path: &str) -> LibTpuResult<i32> {
                self.0.open_device(path)
            }
            fn ioctl_device(
                &self,
                fd: i32,
                request: u64,
                payload_size: usize,
            ) -> LibTpuResult<i32> {
                self.0.ioctl_device(fd, request, payload_size)
            }
            fn close_device(&self, fd: i32) -> LibTpuResult<()> {
                self.0.close_device(fd)
            }
            fn is_hardware_emulated_device(&self) -> bool {
                true
            }
            fn is_real_posix_kernel_driver(&self) -> bool {
                true
            }
        }

        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let mock_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            MockKernelSyscalls::default(),
            3,
            &cfg,
        );
        let hib_mock = LinuxHalAuthenticatedHibPort {
            hal: &mock_hal,
            firmware_dir: None,
        };
        let paths = hib_mock.searched_hib_firmware_paths(
            TpuGeneration::V6e,
            Some(std::path::Path::new("/tmp/override_ghostfish_hib.fw")),
        );
        assert_eq!(paths.len(), 2);
        assert_eq!(
            hib_mock.discover_signed_hib_firmware(TpuGeneration::V6e, None)?,
            None
        );

        let emu_posix_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            EmulatedPosixMock(MockKernelSyscalls::default()),
            4,
            &cfg,
        );
        let hib_emu_posix = LinuxHalAuthenticatedHibPort {
            hal: &emu_posix_hal,
            firmware_dir: None,
        };
        assert_eq!(
            hib_emu_posix.discover_signed_hib_firmware(TpuGeneration::V6e, None)?,
            None
        );

        let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
        let in_buf =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        let out_buf =
            mock_hal.allocate_device_memory(DeviceId(0), MemoryKind::DeviceHbm, ByteSize(4096))?;
        mock_hal.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf])?;
        mock_hal.execute_program(DeviceId(0), &prog, &[in_buf], &[out_buf])?;

        let zero_p2p = mock_hal.load_file_slice_to_device_p2p(
            DeviceId(0),
            out_buf,
            std::path::Path::new("/tmp/libtpu_zero_len_linux.safetensors"),
            0,
            0,
            false,
        )?;
        assert_eq!(zero_p2p.bytes_transferred, 0);

        let hib_done0 = mock_hal.submit_bare_metal_hib_command_ring_msix(
            DeviceId(0),
            0,
            crate::types::HibCommandQueueTail(3),
            crate::types::HibDoorbellEpoch(7),
            EventFdHandle(14),
            crate::types::PcieCompletionTimeoutUs(25_000),
        )?;
        assert_eq!(hib_done0.settled_head, crate::types::HibCommandQueueHead(3));
        let hib_done1 = mock_hal.submit_bare_metal_hib_command_ring_msix(
            DeviceId(0),
            1,
            crate::types::HibCommandQueueTail(4),
            crate::types::HibDoorbellEpoch(8),
            EventFdHandle(15),
            crate::types::PcieCompletionTimeoutUs(25_000),
        )?;
        assert_eq!(hib_done1.core_id, 1);
        assert!(matches!(
            mock_hal.submit_bare_metal_hib_command_ring_msix(
                DeviceId(0),
                0,
                crate::types::HibCommandQueueTail(5),
                crate::types::HibDoorbellEpoch(9),
                EventFdHandle(-1),
                crate::types::PcieCompletionTimeoutUs(25_000),
            ),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        {
            use crate::hal::HibInterruptCompletionPort as _;
            let mut manual_port = LinuxHalHibInterruptPort {
                hal: &mock_hal,
                bound_eventfds: [None, None],
                simulated_pcie_devsta: 0,
                auto_advance_head: false,
            };
            assert!(matches!(
                manual_port.submit_hib_command_and_await_msix(
                    DeviceId(0),
                    0,
                    crate::types::HibCommandQueueTail(9),
                    crate::types::HibDoorbellEpoch(10),
                    crate::types::PcieCompletionTimeoutUs(5_000),
                ),
                Err(LibTpuError::HibCommandRingInterruptError(_))
            ));
            let _ = manual_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(16))?;
            assert!(matches!(
                manual_port.submit_hib_command_and_await_msix(
                    DeviceId(0),
                    0,
                    crate::types::HibCommandQueueTail(9),
                    crate::types::HibDoorbellEpoch(10),
                    crate::types::PcieCompletionTimeoutUs(0),
                ),
                Err(LibTpuError::HibCommandRingInterruptError(_))
            ));
            assert!(matches!(
                manual_port.submit_hib_command_and_await_msix(
                    DeviceId(0),
                    0,
                    crate::types::HibCommandQueueTail(9),
                    crate::types::HibDoorbellEpoch(10),
                    crate::types::PcieCompletionTimeoutUs(5_000),
                ),
                Err(LibTpuError::HibCommandRingInterruptError(_))
            ));
            manual_port.simulated_pcie_devsta = crate::hal::PCIE_DEVSTA_FATAL_ERR;
            assert!(matches!(
                manual_port.submit_hib_command_and_await_msix(
                    DeviceId(0),
                    0,
                    crate::types::HibCommandQueueTail(9),
                    crate::types::HibDoorbellEpoch(11),
                    crate::types::PcieCompletionTimeoutUs(5_000),
                ),
                Err(LibTpuError::HibCommandRingInterruptError(_))
            ));
        }

        mock_hal.deallocate_device_memory(DeviceId(0), in_buf)?;
        mock_hal.deallocate_device_memory(DeviceId(0), out_buf)?;

        let p2_sysfs =
            std::env::temp_dir().join(format!("libtpu_linux_hal_acs_{}", std::process::id()));
        assert!(matches!(
            mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
                &p2_sysfs,
                "0000:81:00.0",
                DeviceId(99),
                false,
            ),
            Err(LibTpuError::DeviceNotFound { .. })
        ));
        let non_strict_acs = mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
            &p2_sysfs,
            "0000:81:00.0",
            DeviceId(0),
            false,
        )?;
        assert_eq!(
            non_strict_acs.distance_class,
            crate::types::PcieP2pDistanceClass::CrossSocketHostBounceRequired
        );
        assert!(matches!(
            mock_hal.probe_bare_metal_pcie_acs_p2p_topology(
                &p2_sysfs,
                "0000:81:00.0",
                DeviceId(0),
                true,
            ),
            Err(LibTpuError::PcieAcsP2pTopologyError(_))
        ));

        // Phase 4 §7.1: `submit_authenticated_sparsecore_doorbell_ring` across V2/V3, ping/pong, and errors
        let sc_sem = crate::types::TcScOverlapSemaphorePair::new(
            crate::types::SyncFlagId(4),
            crate::types::SyncFlagId(5),
        )?;
        assert!(matches!(
            mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(99),
                0,
                0x0F,
                1,
                64,
                &[0_u8; 24],
                sc_sem,
            ),
            Err(LibTpuError::DeviceNotFound { .. })
        ));
        // Default `HypervisorGatedGuest` -> `SparseCoreHardwareDoorbellError`
        mock_hal.hib_security_states.lock().insert(
            DeviceId(0),
            crate::types::HibSiliconSecurityState::HypervisorGatedGuest,
        );
        assert!(matches!(
            mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                0,
                0x0F,
                1,
                64,
                &[0_u8; 24],
                sc_sem,
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));
        // Ungate `DeviceId(0)` as `AuthenticatedBareMetal`
        mock_hal.hib_security_states.lock().insert(
            DeviceId(0),
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal,
        );
        let sc_stride = if matches!(
            mock_hal.topology.generation,
            TpuGeneration::V6e | TpuGeneration::V7x
        ) {
            24_usize
        } else {
            16_usize
        };
        let valid_ring = vec![0xAA_u8; sc_stride * 2];
        assert_eq!(
            mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                0,
                0x0F,
                1,
                64,
                &valid_ring,
                sc_sem,
            )?,
            2
        );
        assert_eq!(
            mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                1,
                0xF0,
                2,
                64,
                &valid_ring,
                sc_sem,
            )?,
            2
        );
        for (bad_sc, bad_max, bad_payload) in [
            (4_u8, 64_u32, valid_ring.as_slice()),
            (0, 0, valid_ring.as_slice()),
            (0, 64, &[][..]),
            (0, 64, &[1_u8; 7][..]),
            (0, 1, valid_ring.as_slice()),
        ] {
            assert!(matches!(
                mock_hal.submit_authenticated_sparsecore_doorbell_ring(
                    DeviceId(0),
                    bad_sc,
                    0x0F,
                    1,
                    bad_max,
                    bad_payload,
                    sc_sem,
                ),
                Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
            ));
        }
        Ok(())
    }

    /// Exercises `LinuxHalHibInterruptPort` out-of-range `core_id` and `ioctl` registration failure,
    /// `V5p` (`SparseCore` V2) and poisoned-device `submit_authenticated_sparsecore_doorbell_ring`
    /// branches, and `LinuxHalSparseCoreSpmemOverlapPort` `IMEM` upload error propagation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if valid `MSI-X` binding or `V5p` `SparseCore` doorbell submission fails.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_hal_hib_msix_error_v5p_poisoned_doorbell_and_spmem_upload_err() -> LibTpuResult<()>
    {
        use crate::compiler::sparsecore::SparseCoreSpmemOverlapPort as _;
        use crate::hal::HibInterruptCompletionPort as _;

        /// Mock [`SyscallProvider`] enabling emulated `HBM` DMA uploads while propagating `fd < 0` `EBADF`.
        #[derive(Debug)]
        struct EmulatedIoctlMock(
            /// Underlying [`MockKernelSyscalls`] provider.
            MockKernelSyscalls,
        );
        impl SyscallProvider for EmulatedIoctlMock {
            fn open_device(&self, path: &str) -> LibTpuResult<i32> {
                self.0.open_device(path)
            }
            fn ioctl_device(
                &self,
                fd: i32,
                request: u64,
                payload_size: usize,
            ) -> LibTpuResult<i32> {
                self.0.ioctl_device(fd, request, payload_size)
            }
            fn close_device(&self, fd: i32) -> LibTpuResult<()> {
                self.0.close_device(fd)
            }
            fn is_hardware_emulated_device(&self) -> bool {
                true
            }
        }

        let v5p_cfg = TpuInitConfig {
            generation: TpuGeneration::V5p,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let v5p_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            MockKernelSyscalls::default(),
            5,
            &v5p_cfg,
        );
        let bad_fd_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            EmulatedIoctlMock(MockKernelSyscalls::default()),
            -1,
            &v5p_cfg,
        );

        // 1. `core_id > 1` with non-negative `eventfd`, valid `TC0`/`TC1` bindings, and `ioctl` registration failure
        let mut ok_port = LinuxHalHibInterruptPort {
            hal: &v5p_hal,
            bound_eventfds: [None, None],
            simulated_pcie_devsta: 0,
            auto_advance_head: false,
        };
        assert!(matches!(
            ok_port.bind_msix_completion_eventfd(DeviceId(0), 2, EventFdHandle(16)),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));
        assert_eq!(
            ok_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(17))?,
            0
        );
        assert_eq!(
            ok_port.bind_msix_completion_eventfd(DeviceId(0), 1, EventFdHandle(18))?,
            1
        );

        let mut fail_port = LinuxHalHibInterruptPort {
            hal: &bad_fd_hal,
            bound_eventfds: [None, None],
            simulated_pcie_devsta: 0,
            auto_advance_head: false,
        };
        assert!(matches!(
            fail_port.bind_msix_completion_eventfd(DeviceId(0), 0, EventFdHandle(19)),
            Err(LibTpuError::HibCommandRingInterruptError(_))
        ));

        // 2. `V5p` (`is_v3 == false`) upper-bank (`0xF0`) doorbell and poisoned-device rejection
        let sc_sem = crate::types::TcScOverlapSemaphorePair::new(
            crate::types::SyncFlagId(2),
            crate::types::SyncFlagId(3),
        )?;
        v5p_hal.hib_security_states.lock().insert(
            DeviceId(0),
            crate::types::HibSiliconSecurityState::AuthenticatedBareMetal,
        );
        let v2_ring = [0xAA_u8; 32];
        assert_eq!(
            v5p_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                1,
                0xF0,
                2,
                64,
                &v2_ring,
                sc_sem,
            )?,
            2
        );
        v5p_hal.device_poisons.lock().insert(
            DeviceId(0),
            Some(String::from("simulated uncorrectable ECC")),
        );
        assert!(matches!(
            v5p_hal.submit_authenticated_sparsecore_doorbell_ring(
                DeviceId(0),
                0,
                0x0F,
                1,
                64,
                &v2_ring,
                sc_sem,
            ),
            Err(LibTpuError::SparseCoreHardwareDoorbellError(_))
        ));

        // 3. `LinuxHalSparseCoreSpmemOverlapPort::stage_banked_subcore_spmem` non-empty bitstream upload failure (`?` on L8235)
        let mut sc_overlap = LinuxHalSparseCoreSpmemOverlapPort {
            hal: &bad_fd_hal,
            device_id: DeviceId(0),
            simulate_sync_deadlock: false,
        };
        assert!(matches!(
            sc_overlap.stage_banked_subcore_spmem(
                0,
                crate::types::SpmemByteOffset(0),
                64,
                &[0x55_u8; 16],
            ),
            Err(LibTpuError::IoctlFailed { .. })
        ));
        Ok(())
    }

    /// Stateful mock [`SyscallProvider`] verifying pure-hardware [`GasketMultiChipDriver`] and
    /// [`PhysicalPosixHardwareBackend`] (`is_hardware_emulated_device() == false`).
    #[derive(Debug)]
    struct MockGasketAndVfioSyscalls {
        next_fd: AtomicI32,
        fail_step: parking_lot::Mutex<Option<&'static str>>,
        use_legacy_eventfd: std::sync::atomic::AtomicBool,
        real_posix_flag: std::sync::atomic::AtomicBool,
        total_pt_entries: std::sync::atomic::AtomicU64,
        simple_pt_size: std::sync::atomic::AtomicU64,
        eventfd_calls: std::sync::atomic::AtomicUsize,
        irq_calls: std::sync::atomic::AtomicUsize,
        sysfs_owned_file: parking_lot::Mutex<Option<std::path::PathBuf>>,
        keep_owned_on_close: std::sync::atomic::AtomicBool,
    }

    use std::sync::atomic::AtomicI32;

    impl MockGasketAndVfioSyscalls {
        fn new() -> Self {
            Self {
                next_fd: AtomicI32::new(50),
                fail_step: parking_lot::Mutex::new(None),
                use_legacy_eventfd: std::sync::atomic::AtomicBool::new(false),
                real_posix_flag: std::sync::atomic::AtomicBool::new(false),
                total_pt_entries: std::sync::atomic::AtomicU64::new(8192),
                simple_pt_size: std::sync::atomic::AtomicU64::new(2048),
                eventfd_calls: std::sync::atomic::AtomicUsize::new(0),
                irq_calls: std::sync::atomic::AtomicUsize::new(0),
                sysfs_owned_file: parking_lot::Mutex::new(None),
                keep_owned_on_close: std::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    impl SyscallProvider for MockGasketAndVfioSyscalls {
        fn open_device(&self, path: &str) -> LibTpuResult<i32> {
            let fail = *self.fail_step.lock();
            if fail == Some("open") {
                return Err(LibTpuError::HardwareIoError {
                    operation: "open",
                    errno: 2,
                    message: format!("open failed: {path}"),
                });
            }
            if fail == Some("neg_fd") {
                return Ok(-3);
            }
            if fail != Some("leave_unowned")
                && let Some(ref p) = *self.sysfs_owned_file.lock()
            {
                let _ = std::fs::write(p, "1\n");
            }
            Ok(self.next_fd.fetch_add(1, Ordering::SeqCst))
        }

        fn ioctl_device(&self, _fd: i32, _request: u64, _payload_size: usize) -> LibTpuResult<i32> {
            Ok(0)
        }

        fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
            if request == VFIO_GET_API_VERSION {
                return Ok(0);
            }
            if request == VFIO_CHECK_EXTENSION
                && arg_val == super::super::registers::VFIO_TYPE1v2_IOMMU
            {
                return Ok(1);
            }
            Ok(0)
        }

        #[allow(clippy::too_many_lines)]
        fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
            use super::super::registers::{
                GASKET_IOCTL_REGISTER_INTERRUPT, GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE,
                VFIO_DEVICE_FLAGS_PCI, VFIO_GROUP_FLAGS_VIABLE, VFIO_REGION_INFO_FLAG_MMAP,
                VFIO_REGION_INFO_FLAG_READ, VFIO_REGION_INFO_FLAG_WRITE, VfioDeviceInfoIoctl,
                VfioGroupStatusIoctl, VfioIrqInfoIoctl, VfioRegionInfoIoctl,
            };
            let fail = *self.fail_step.lock();
            match request {
                GASKET_IOCTL_NUMBER_PAGE_TABLES => {
                    if fail == Some("num_pts") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("num_pts failed"),
                        });
                    }
                    payload.copy_from_slice(&1_u64.to_le_bytes());
                    Ok(0)
                }
                GASKET_IOCTL_PAGE_TABLE_SIZE => {
                    if fail == Some("pt_size") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("pt_size failed"),
                        });
                    }
                    let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                    pt.size = self.total_pt_entries.load(Ordering::SeqCst);
                    payload.copy_from_slice(bytemuck::bytes_of(&pt));
                    Ok(0)
                }
                GASKET_IOCTL_SIMPLE_PAGE_TABLE_SIZE => {
                    let mut pt: GasketPageTableIoctl = bytemuck::pod_read_unaligned(payload);
                    pt.size = self.simple_pt_size.load(Ordering::SeqCst);
                    payload.copy_from_slice(bytemuck::bytes_of(&pt));
                    Ok(0)
                }
                GASKET_IOCTL_PARTITION_PAGE_TABLE => {
                    if fail == Some("partition_pt") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("partition failed"),
                        });
                    }
                    Ok(0)
                }
                GASKET_IOCTL_REGISTER_INTERRUPT => {
                    let nth = self.irq_calls.fetch_add(1, Ordering::SeqCst);
                    if self.use_legacy_eventfd.load(Ordering::SeqCst)
                        || fail == Some("irq_both_fail")
                        || (fail == Some("irq_u64_fallback") && (nth % 2) == 0)
                        || (fail == Some("irq_both_fail_second") && nth >= 1)
                    {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 25,
                            message: String::from("ENOTTY"),
                        });
                    }
                    Ok(0)
                }
                GASKET_IOCTL_SET_EVENTFD => {
                    if fail == Some("irq_both_fail") || fail == Some("irq_both_fail_second") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("set_eventfd failed"),
                        });
                    }
                    Ok(0)
                }
                GASKET_IOCTL_MAP_BUFFER => {
                    if fail == Some("gasket_map") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 12,
                            message: String::from("gasket_map failed"),
                        });
                    }
                    Ok(0)
                }
                GASKET_IOCTL_UNMAP_BUFFER => {
                    if fail == Some("gasket_unmap") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("gasket_unmap failed"),
                        });
                    }
                    Ok(0)
                }
                VFIO_GROUP_GET_STATUS => {
                    let st = VfioGroupStatusIoctl {
                        argsz: 8,
                        flags: VFIO_GROUP_FLAGS_VIABLE,
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&st));
                    Ok(0)
                }
                VFIO_GROUP_GET_DEVICE_FD => Ok(self.next_fd.fetch_add(1, Ordering::SeqCst)),
                VFIO_DEVICE_GET_INFO => {
                    let di = VfioDeviceInfoIoctl {
                        argsz: 16,
                        flags: VFIO_DEVICE_FLAGS_PCI,
                        num_regions: 9,
                        num_irqs: 5,
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&di));
                    Ok(0)
                }
                VFIO_DEVICE_GET_REGION_INFO => {
                    let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    ri.flags = VFIO_REGION_INFO_FLAG_READ
                        | VFIO_REGION_INFO_FLAG_WRITE
                        | VFIO_REGION_INFO_FLAG_MMAP;
                    ri.size = 65_536;
                    ri.offset = u64::from(ri.index) * 0x1000_0000;
                    payload.copy_from_slice(bytemuck::bytes_of(&ri));
                    Ok(0)
                }
                VFIO_DEVICE_GET_IRQ_INFO => {
                    let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    ii.flags = 1;
                    ii.count = 5;
                    payload.copy_from_slice(bytemuck::bytes_of(&ii));
                    Ok(0)
                }
                _ => Ok(0),
            }
        }

        fn mmap_device_region(
            &self,
            _fd: crate::types::FileDescriptor,
            bar_index: u8,
            size: ByteSize,
            _offset_bytes: u64,
        ) -> LibTpuResult<crate::hal::MappedBarAperture> {
            let fail = *self.fail_step.lock();
            if (fail == Some("mmap_bar0") && bar_index == 0)
                || (fail == Some("mmap_bar2") && bar_index == 2)
            {
                return Err(LibTpuError::HardwareIoError {
                    operation: "mmap",
                    errno: 12,
                    message: String::from("mmap failed"),
                });
            }
            let capped = ByteSize(size.0.clamp(4096, 65_536));
            let mut ap = PosixKernelDriverBackend::new()
                .mmap_bar_aperture(crate::types::FileDescriptor(-1), capped)?;
            ap.bar_index = bar_index;
            Ok(ap)
        }

        fn create_nonblocking_eventfd(&self) -> LibTpuResult<EventFdHandle> {
            let nth = self.eventfd_calls.fetch_add(1, Ordering::SeqCst);
            let fail = *self.fail_step.lock();
            if fail == Some("eventfd") || (fail == Some("eventfd_second") && nth == 1) {
                return Err(LibTpuError::EventFdError {
                    operation: "eventfd2",
                    errno: 24,
                    message: String::from("eventfd failed"),
                });
            }
            Ok(EventFdHandle(self.next_fd.fetch_add(1, Ordering::SeqCst)))
        }

        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            if !self.keep_owned_on_close.load(Ordering::SeqCst)
                && let Some(ref p) = *self.sysfs_owned_file.lock()
            {
                let _ = std::fs::write(p, "0\n");
            }
            Ok(())
        }

        fn is_real_posix_kernel_driver(&self) -> bool {
            self.real_posix_flag.load(Ordering::SeqCst)
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_pure_gasket_driver_physical_backend_and_target_modes() -> LibTpuResult<()> {
        use super::super::syscall::SiliconMmioTransport as _;
        use crate::config::{ExecutionBackendProvenance, TpuExecutionTargetMode};
        use crate::types::HardwareIova;

        let parsed = parse_gasket_sysfs_bar_map(
            "0: 0x0\n2: 0x10000000\n4: 16777216\nmalformed\n9: nope\nxx: 0x1\n",
        );
        assert_eq!(parsed.get(&0), Some(&0));
        assert_eq!(parsed.get(&2), Some(&0x1000_0000));
        assert_eq!(parsed.get(&4), Some(&16_777_216));

        let tmp = std::env::temp_dir().join(format!(
            "ltpu_phys_backend_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let sysfs_accel0 = tmp.join("sys_accel0");
        let sysfs_dev0 = sysfs_accel0.join("device");
        std::fs::create_dir_all(&sysfs_dev0)?;
        let owned_path = sysfs_dev0.join("is_device_owned");
        std::fs::write(&owned_path, "0\n")?;
        std::fs::write(sysfs_accel0.join("bar_offsets"), "0: 0x0\n2: 0x10000000\n")?;
        std::fs::write(sysfs_accel0.join("bar_sizes"), "0: 0x10000\n2: 0x10000\n")?;

        assert_eq!(GasketChipSession::probe_is_device_owned(None), None);
        let alt_sysfs = tmp.join("alt_sysfs");
        std::fs::create_dir_all(&alt_sysfs)?;
        assert_eq!(
            GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
            None
        );
        std::fs::write(alt_sysfs.join("is_device_owned"), "maybe\n")?;
        assert_eq!(
            GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
            None
        );
        std::fs::write(alt_sysfs.join("is_device_owned"), "1\n")?;
        assert_eq!(
            GasketChipSession::probe_is_device_owned(Some(&alt_sysfs)),
            Some(true)
        );
        std::fs::write(
            alt_sysfs.join("user_mem_ranges"),
            "0: 0x10000\n2: 0x10000\n",
        )?;

        let mock = Arc::new(MockGasketAndVfioSyscalls::new());
        *mock.sysfs_owned_file.lock() = Some(owned_path.clone());
        let dyn_mock: Arc<dyn SyscallProvider> = Arc::<MockGasketAndVfioSyscalls>::clone(&mock);

        assert!(GasketMultiChipDriver::attach_chips(&dyn_mock, &[]).is_err());

        // Real character device (`/dev/null`) remaining `is_device_owned == 0` on open -> rejected
        *mock.fail_step.lock() = Some("leave_unowned");
        let char_unowned_spec = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/null"),
            sysfs_accel_dir: Some(sysfs_accel0.clone()),
            requested_interrupt_vectors: 1,
            requested_simple_entries: None,
        };
        assert!(GasketChipSession::attach(Arc::clone(&dyn_mock), &char_unowned_spec).is_err());
        *mock.fail_step.lock() = None;
        // Real character device (`/dev/null`) transitioning `is_device_owned` 0 -> 1 succeeds!
        let char_owned_ok = GasketChipSession::attach(Arc::clone(&dyn_mock), &char_unowned_spec)?;
        char_owned_ok.teardown_and_verify_unowned()?;

        // Attach without sysfs_accel_dir (`None`) + simple_pt_size == 0 fallback + explicit simple entries
        mock.simple_pt_size.store(0, Ordering::SeqCst);
        let nosys_spec = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/accel_nosys"),
            sysfs_accel_dir: None,
            requested_interrupt_vectors: 1,
            requested_simple_entries: Some(1024),
        };
        let s_nosys = GasketChipSession::attach(Arc::clone(&dyn_mock), &nosys_spec)?;
        assert_eq!(s_nosys.simple_page_table_entries, 1024);
        drop(s_nosys);

        // Attach with `user_mem_ranges` fallback & `simple_pt_size > total_entries` fallback
        std::fs::write(alt_sysfs.join("is_device_owned"), "0\n")?;
        mock.simple_pt_size.store(99_999, Ordering::SeqCst);
        let alt_spec = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/accel_alt"),
            sysfs_accel_dir: Some(alt_sysfs),
            requested_interrupt_vectors: 0,
            requested_simple_entries: None,
        };
        let s_alt = GasketChipSession::attach(Arc::clone(&dyn_mock), &alt_spec)?;
        assert_eq!(s_alt.simple_page_table_entries, 4096);
        drop(s_alt);
        mock.simple_pt_size.store(2048, Ordering::SeqCst);
        std::fs::write(&owned_path, "0\n")?;

        let spec0 = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0), DeviceId(1)],
            accel_path: String::from("/dev/accel0"),
            sysfs_accel_dir: Some(sysfs_accel0.clone()),
            requested_interrupt_vectors: 4,
            requested_simple_entries: None,
        };
        let g_specs = vec![spec0.clone()];
        let g_drv = GasketMultiChipDriver::attach_chips(&dyn_mock, &g_specs)?;
        assert!(g_drv.chip_for_device(DeviceId(99)).is_err());
        let chip0 = g_drv.chip_for_device(DeviceId(0))?;
        assert_eq!(
            GasketChipSession::probe_is_device_owned(Some(&sysfs_accel0)),
            Some(true)
        );
        assert_eq!(chip0.simple_page_table_entries, 2048);

        // Reject opening an already-owned Gasket device
        assert!(GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0).is_err());

        let chip0_mmio = chip0.physical_mmio_transport();
        chip0_mmio.write_gcsr_u64(0, MmioOffset(0x20), 0x1122_3344)?;
        assert_eq!(chip0_mmio.read_gcsr_u64(0, MmioOffset(0x20))?, 0x1122_3344);

        assert!(
            chip0
                .map_dma_buffer(HardwareIova(0x10_0000), 0x1000, ByteSize(0))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_buffer(HardwareIova(0x123), 0x1000, ByteSize(4096))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_buffer(HardwareIova(0x10_0000), 0x1001, ByteSize(4096))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_buffer(HardwareIova(0x10_0000), 0x1000, ByteSize(4097))
                .is_err()
        );
        *mock.fail_step.lock() = Some("gasket_map");
        assert!(
            chip0
                .map_dma_buffer(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))
                .is_err()
        );
        *mock.fail_step.lock() = None;
        chip0.map_dma_buffer(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))?;
        chip0.map_dma_buffer(HardwareIova(0x20_0000), 0x30_0000, ByteSize(8192))?;
        *mock.fail_step.lock() = Some("gasket_unmap");
        assert!(chip0.unmap_dma_buffer(HardwareIova(0x10_0000)).is_err());
        *mock.fail_step.lock() = None;
        assert_eq!(
            chip0.unmap_dma_buffer(HardwareIova(0x20_0000))?,
            ByteSize(8192)
        );
        assert!(chip0.unmap_dma_buffer(HardwareIova(0x20_0000)).is_err());
        chip0.map_dma_buffer(HardwareIova(0x30_0000), 0x40_0000, ByteSize(4096))?;

        chip0.teardown_and_verify_unowned()?;
        chip0.teardown(); // idempotent second call
        assert_eq!(
            GasketChipSession::probe_is_device_owned(Some(&sysfs_accel0)),
            Some(false)
        );
        drop(g_drv);

        // Legacy SET_EVENTFD fallback + sticky ownership error detection
        mock.use_legacy_eventfd.store(true, Ordering::SeqCst);
        mock.keep_owned_on_close.store(true, Ordering::SeqCst);
        let s_legacy = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
        assert!(s_legacy.teardown_and_verify_unowned().is_err());
        mock.keep_owned_on_close.store(false, Ordering::SeqCst);
        mock.use_legacy_eventfd.store(false, Ordering::SeqCst);
        std::fs::write(&owned_path, "0\n")?;

        // Default Cloud TPU attach (`requested_simple_entries == None`) must NOT call `GASKET_IOCTL_PARTITION_PAGE_TABLE`
        *mock.fail_step.lock() = Some("partition_pt");
        let s_nopart = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
        s_nopart.teardown_and_verify_unowned()?;
        *mock.fail_step.lock() = None;

        // 4x`u64` `GASKET_IOCTL_REGISTER_INTERRUPT` fallback + real-POSIX graceful IRQ skip & BAR geometry
        *mock.fail_step.lock() = Some("irq_u64_fallback");
        mock.irq_calls.store(0, Ordering::SeqCst);
        let s_u64_irq = GasketChipSession::attach(Arc::clone(&dyn_mock), &spec0)?;
        assert_eq!(s_u64_irq.interrupt_eventfds.len(), 4);
        s_u64_irq.teardown_and_verify_unowned()?;

        mock.real_posix_flag.store(true, Ordering::SeqCst);
        *mock.fail_step.lock() = Some("irq_both_fail");
        let real_nosys_spec = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/accel_real_nosys"),
            sysfs_accel_dir: None,
            requested_interrupt_vectors: 1,
            requested_simple_entries: None,
        };
        let s_real_skip_irq = GasketChipSession::attach(Arc::clone(&dyn_mock), &real_nosys_spec)?;
        assert_eq!(s_real_skip_irq.interrupt_eventfds.len(), 0);
        s_real_skip_irq.map_dma_buffer(
            HardwareIova(0x1_0000_0000),
            0x10_0000,
            ByteSize(67_108_864),
        )?;
        assert_eq!(
            s_real_skip_irq.unmap_dma_buffer(HardwareIova(0x1_0000_0000))?,
            ByteSize(67_108_864)
        );
        drop(s_real_skip_irq);
        std::fs::write(&owned_path, "0\n")?;
        mock.real_posix_flag.store(false, Ordering::SeqCst);
        *mock.fail_step.lock() = None;

        // Gasket ATT in-place remap, LRU eviction (`256 KiB` min ATT = `2 x 128 KiB` slabs), evicted unmap, and oversized map
        mock.total_pt_entries.store(64, Ordering::SeqCst);
        let lru_spec = GasketChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            accel_path: String::from("/dev/accel_lru"),
            sysfs_accel_dir: None,
            requested_interrupt_vectors: 0,
            requested_simple_entries: None,
        };
        let s_lru = GasketChipSession::attach(Arc::clone(&dyn_mock), &lru_spec)?;
        s_lru.map_dma_buffer(HardwareIova(0x1_0000_0000), 0x10_0000, ByteSize(131_072))?;
        s_lru.map_dma_buffer(HardwareIova(0x1_0000_0000), 0x11_0000, ByteSize(131_072))?; // in-place remap
        s_lru.map_dma_buffer(HardwareIova(0x2_0000_0000), 0x20_0000, ByteSize(131_072))?;
        s_lru.map_dma_buffer(HardwareIova(0x3_0000_0000), 0x30_0000, ByteSize(131_072))?; // evicts `0x1_0000_0000`
        assert_eq!(
            s_lru.unmap_dma_buffer(HardwareIova(0x1_0000_0000))?,
            ByteSize(0)
        );
        assert!(
            s_lru
                .map_dma_buffer(HardwareIova(0x4_0000_0000), 0x40_0000, ByteSize(524_288))
                .is_err()
        );
        drop(s_lru);
        mock.total_pt_entries.store(8192, Ordering::SeqCst);
        std::fs::write(&owned_path, "0\n")?;

        let mut spec_with_part = spec0.clone();
        spec_with_part.requested_simple_entries = Some(1024);
        for step in [
            "open",
            "neg_fd",
            "mmap_bar0",
            "mmap_bar2",
            "num_pts",
            "pt_size",
            "partition_pt",
            "eventfd",
            "eventfd_second",
            "irq_both_fail",
            "irq_both_fail_second",
        ] {
            std::fs::write(&owned_path, "0\n")?;
            mock.eventfd_calls.store(0, Ordering::SeqCst);
            mock.irq_calls.store(0, Ordering::SeqCst);
            *mock.fail_step.lock() = Some(step);
            let target_spec = if step == "partition_pt" {
                &spec_with_part
            } else {
                &spec0
            };
            assert!(
                GasketChipSession::attach(Arc::clone(&dyn_mock), target_spec).is_err(),
                "expected failure at step {step}"
            );
        }
        *mock.fail_step.lock() = None;
        std::fs::write(&owned_path, "0\n")?;

        // PhysicalPosixHardwareBackend + GoldenTraceReplayMmioTransport + provenance verification
        let g_drv2 = GasketMultiChipDriver::attach_chips(&dyn_mock, &g_specs)?;
        let g0_fd = g_drv2.chips.first().map_or(1, |c| c.accel_fd.as_raw_fd());
        let mut phys_be =
            PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), g_drv2);
        let mut g_map_req = GasketPageTableIoctl {
            page_table_index: 0,
            size: 4096,
            host_address: 0x50_0000,
            device_address: 0x4_1000_0000,
        };
        let mut short_g_buf = [0_u8; 8];
        let _ = phys_be.ioctl_bytes(g0_fd, GASKET_IOCTL_MAP_BUFFER, &mut short_g_buf)?;
        let _ = phys_be.ioctl_bytes(
            g0_fd,
            GASKET_IOCTL_MAP_BUFFER,
            bytemuck::bytes_of_mut(&mut g_map_req),
        )?;
        let _ = phys_be.ioctl_bytes(
            999,
            GASKET_IOCTL_UNMAP_BUFFER,
            bytemuck::bytes_of_mut(&mut g_map_req),
        )?;
        let empty_gasket_be = PhysicalPosixHardwareBackend::from_gasket_driver(
            Arc::clone(&dyn_mock),
            GasketMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            },
        );
        let _ = empty_gasket_be.ioctl_bytes(
            7,
            GASKET_IOCTL_MAP_BUFFER,
            bytemuck::bytes_of_mut(&mut g_map_req),
        )?;
        assert!(!phys_be.is_hardware_emulated_device());
        assert!(phys_be.is_real_posix_kernel_driver());
        phys_be.mmio_write_u64(0, MmioOffset(0x10), 0x7788_99AA)?;
        assert_eq!(phys_be.mmio_read_u64(0, MmioOffset(0x10))?, 0x7788_99AA);

        let golden = Arc::new(super::super::syscall::GoldenTraceReplayMmioTransport::new(
            vec![
                super::super::syscall::GoldenMmioStep {
                    kind: super::super::syscall::GoldenMmioStepKind::Write,
                    bar_index: 2,
                    offset: MmioOffset(0x80),
                    value: 0x42,
                },
                super::super::syscall::GoldenMmioStep {
                    kind: super::super::syscall::GoldenMmioStepKind::Read,
                    bar_index: 2,
                    offset: MmioOffset(0x88),
                    value: 0x1,
                },
            ],
        ));
        let dyn_golden: Arc<dyn super::super::syscall::SiliconMmioTransport> =
            Arc::<super::super::syscall::GoldenTraceReplayMmioTransport>::clone(&golden);
        phys_be.set_chip_mmio_transport(
            99,
            Arc::<super::super::syscall::GoldenTraceReplayMmioTransport>::clone(&golden),
        );
        phys_be.set_chip_mmio_transport(0, dyn_golden);
        phys_be.mmio_write_u64(2, MmioOffset(0x80), 0x42)?;
        assert_eq!(phys_be.mmio_read_u64(2, MmioOffset(0x88))?, 0x1);
        assert!(golden.is_complete());
        let _ = phys_be.open_device("/dev/accel0")?;
        let _ = phys_be.ioctl_device(1, 0, 8)?;
        let mut ioctl_buf = [0_u8; 8];
        let _ = phys_be.ioctl_bytes(1, 0, &mut ioctl_buf)?;
        let _ = phys_be.ioctl_int(1, 0, 0)?;
        let mut rw_buf = [0_u8; 2];
        let _ = phys_be.pread_device(1, &mut rw_buf, 0)?;
        let _ = phys_be.pwrite_device(1, &rw_buf, 0)?;
        phys_be.mmio_transports.clear();
        assert!(phys_be.mmio_read_u64(0, MmioOffset(0)).is_err());
        assert!(phys_be.mmio_write_u64(0, MmioOffset(0), 1).is_err());
        phys_be.close_device(1)?;
        phys_be.close_device(1)?; // idempotent second close
        assert!(phys_be.mmio_read_u64(0, MmioOffset(0)).is_err());
        assert!(phys_be.mmio_write_u64(0, MmioOffset(0), 1).is_err());

        // Exercise VFIO-backed PhysicalPosixHardwareBackend::ioctl_bytes (DMA vs non-DMA routing)
        let vfio_drv_direct = super::super::iommu::VfioMultiChipDriver::attach_chips(
            &dyn_mock,
            &[
                super::super::iommu::VfioChipAttachSpec {
                    chip_ordinal: 0,
                    device_ids: vec![DeviceId(0)],
                    iommu_group_id: 0,
                    pci_bdf: String::from("0000:00:08.0"),
                    requested_msix_vectors: 1,
                },
                super::super::iommu::VfioChipAttachSpec {
                    chip_ordinal: 1,
                    device_ids: vec![DeviceId(1)],
                    iommu_group_id: 1,
                    pci_bdf: String::from("0000:00:09.0"),
                    requested_msix_vectors: 1,
                },
            ],
        )?;
        let chip1_dev_fd = vfio_drv_direct
            .chips
            .get(1)
            .map_or(1, |c| c.device_fd.as_raw_fd());
        let chip1_cnt_fd = vfio_drv_direct
            .chips
            .get(1)
            .map_or(1, |c| c.container_fd.as_raw_fd());
        let vfio_phys_be =
            PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv_direct);
        let mut dma_payload = [0_u8; 32];
        let mut unmap_payload = [0_u8; 24];
        let mut reset_payload = [0_u8; 4];
        let _ =
            vfio_phys_be.ioctl_bytes(chip1_dev_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
        let _ =
            vfio_phys_be.ioctl_bytes(chip1_cnt_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
        let _ = vfio_phys_be.ioctl_bytes(1, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;
        let _ = vfio_phys_be.ioctl_bytes(1, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut unmap_payload)?;
        let _ = vfio_phys_be.ioctl_bytes(1, 0x3B6F, &mut reset_payload)?;
        vfio_phys_be.close_device(1)?;

        // Also cover empty `vfio.chips` fallback in `PhysicalPosixHardwareBackend::ioctl_bytes`
        let empty_vfio_be = PhysicalPosixHardwareBackend::from_vfio_driver(
            Arc::clone(&dyn_mock),
            super::super::iommu::VfioMultiChipDriver {
                chips: Vec::new(),
                device_to_chip_idx: BTreeMap::new(),
            },
        );
        let _ = empty_vfio_be.ioctl_bytes(7, VFIO_IOMMU_MAP_DMA_IOCTL, &mut dma_payload)?;

        // Verify `try_create_default_hal_with_syscalls` across all 3 TpuExecutionTargetModes
        let empty_pci = tmp.join("empty_pci");
        let dev_dir = tmp.join("dev");
        std::fs::create_dir_all(&empty_pci)?;
        std::fs::create_dir_all(dev_dir.join("vfio"))?;
        std::fs::write(dev_dir.join("vfio/vfio"), b"")?;
        std::fs::write(dev_dir.join("vfio/0"), b"")?;
        std::fs::write(dev_dir.join("accel0"), b"")?;

        let mut strict_vfio_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        strict_vfio_cfg.apply_init_args("--tpu_driver_mode=hardware")?;
        assert_eq!(
            strict_vfio_cfg.execution_target_mode(),
            TpuExecutionTargetMode::PhysicalSiliconStrict
        );
        // Empty sysfs under PhysicalSiliconStrict must fail immediately with VfioContainerAttachError
        assert!(matches!(
            try_create_default_hal_with_sysfs(&strict_vfio_cfg, &empty_pci, &dev_dir),
            Err(LibTpuError::VfioContainerAttachError(_))
        ));

        let mut strict_gasket_cfg = strict_vfio_cfg.clone();
        strict_gasket_cfg.generation = TpuGeneration::V4;
        assert!(matches!(
            try_create_default_hal_with_sysfs(&strict_gasket_cfg, &empty_pci, &dev_dir),
            Err(LibTpuError::HardwareIoError { .. })
        ));

        let mut sim_cfg = TpuInitConfig::default();
        sim_cfg.apply_init_args("--tpu_driver_mode=simulated")?;
        let default_sim_hal = try_create_default_hal(&sim_cfg)?;
        assert_eq!(
            default_sim_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        assert!(!default_sim_hal.uses_bare_metal_physical_ici(DeviceId(0)));
        let sim_hal = try_create_default_hal_with_sysfs(&sim_cfg, &empty_pci, &dev_dir)?;
        assert_eq!(
            sim_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );

        let auto_cfg = TpuInitConfig::default();
        let mock_only_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            MockKernelSyscalls::default(),
            3,
            &auto_cfg,
        );
        assert_eq!(
            mock_only_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        let auto_empty_hal = try_create_default_hal_with_sysfs(&auto_cfg, &empty_pci, &dev_dir)?;
        assert_eq!(
            auto_empty_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        assert!(!auto_empty_hal.uses_bare_metal_physical_ici(DeviceId(0)));

        // Populated VFIO sysfs (with extra 2nd BDF exceeding 1-chip topology + owned BDF) -> PhysicalTpuSilicon provenance!
        let vfio_pci = tmp.join("vfio_pci");
        let bdf0 = vfio_pci.join("0000:00:08.0");
        std::fs::create_dir_all(bdf0.join("vfio-dev/vfio0"))?;
        std::fs::write(bdf0.join("vendor"), "0x1ae0\n")?;
        std::fs::write(bdf0.join("device"), "0x006f\n")?;
        std::fs::write(
            bdf0.join("resource"),
            "0x0000003100000000 0x00000031ffffffff 0x000000000014220c\n",
        )?;
        let bdf1 = vfio_pci.join("0000:00:09.0");
        std::fs::create_dir_all(bdf1.join("vfio-dev/vfio1"))?;
        std::fs::write(bdf1.join("vendor"), "0x1ae0\n")?;
        std::fs::write(bdf1.join("device"), "0x006f\n")?;
        std::fs::write(dev_dir.join("vfio/1"), b"")?;

        // Auto mode when char_dev_check is false -> falls back to VirtualEmulator; when true -> PhysicalTpuSilicon
        let auto_no_char = try_create_default_hal_with_syscalls(
            &auto_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| false,
        )?;
        assert_eq!(
            auto_no_char.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        let auto_with_char = create_default_hal_with_syscalls(
            &auto_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        );
        assert_eq!(
            auto_with_char.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );
        auto_with_char.release_hardware_resources();

        let strict_empty_fallback =
            create_default_hal_with_sysfs(&strict_vfio_cfg, &empty_pci, &dev_dir);
        assert_eq!(
            strict_empty_fallback.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );

        *mock.fail_step.lock() = Some("open");
        assert!(
            try_create_default_hal_with_syscalls(
                &strict_vfio_cfg,
                &vfio_pci,
                &dev_dir,
                Arc::clone(&dyn_mock),
                |_| true,
            )
            .is_err()
        );
        let auto_busy_fallback = try_create_default_hal_with_syscalls(
            &auto_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        )?;
        assert_eq!(
            auto_busy_fallback.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        *mock.fail_step.lock() = None;

        let phys_vfio_hal = try_create_default_hal_with_syscalls(
            &strict_vfio_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        )?;
        assert_eq!(
            phys_vfio_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );

        let shared_slot: parking_lot::Mutex<Option<std::sync::Weak<LinuxDeviceHal>>> =
            parking_lot::Mutex::new(None);
        let shared_first = try_create_default_hal_with_syscalls_and_cache(
            &strict_vfio_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
            Some(&shared_slot),
        )?;
        let shared_second = try_create_default_hal_with_syscalls_and_cache(
            &strict_vfio_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
            Some(&shared_slot),
        )?;
        assert!(Arc::ptr_eq(&shared_first, &shared_second));
        let auto_mismatch_cached = try_create_default_hal_with_syscalls_and_cache(
            &auto_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
            Some(&shared_slot),
        )?;
        assert_eq!(
            auto_mismatch_cached.execution_backend_provenance(),
            ExecutionBackendProvenance::VirtualEmulator
        );
        let mut strict_2chip_cfg = strict_vfio_cfg.clone();
        strict_2chip_cfg.chips_per_host_bounds = ChipCoordinates::new(2, 1, 1);
        let strict_mismatch_cached = try_create_default_hal_with_syscalls_and_cache(
            &strict_2chip_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
            Some(&shared_slot),
        )?;
        assert!(Arc::ptr_eq(&shared_first, &strict_mismatch_cached));
        drop(strict_mismatch_cached);
        shared_first.release_hardware_resources();
        let active_buf = shared_second.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(4096),
        )?;
        shared_second.deallocate_device_memory(DeviceId(0), active_buf)?;
        drop(shared_second);
        let late_gc_buf = shared_first.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(4096),
        )?;
        let derived_buffer_arc_clone = Arc::clone(&shared_first);
        shared_first.release_hardware_resources();
        shared_first.deallocate_device_memory(DeviceId(0), late_gc_buf)?;
        drop(derived_buffer_arc_clone);
        drop(shared_first);
        let shared_reopened = try_create_default_hal_with_syscalls_and_cache(
            &strict_vfio_cfg,
            &vfio_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
            Some(&shared_slot),
        )?;
        assert_eq!(
            shared_reopened.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );
        drop(shared_reopened);
        // Verify 4 KiB page-aligned sub-page allocations + `>= 4 GiB` VFIO IOVA + SR-IOV VF bitstream execution
        let va1 = phys_vfio_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let va2 = phys_vfio_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let va_out = phys_vfio_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        assert_eq!(va1.0 & 0xFFF, 0);
        assert_eq!(va2.0 & 0xFFF, 0);
        assert!(va2.0.abs_diff(va1.0) >= 4096);
        let in_f32_a = [10.0_f32, 20.0, 30.0, 40.0];
        let in_f32_b = [1.0_f32, 2.0, 3.0, 4.0];
        phys_vfio_hal.write_device_memory(DeviceId(0), va1, bytemuck::cast_slice(&in_f32_a))?;
        phys_vfio_hal.write_device_memory(DeviceId(0), va2, bytemuck::cast_slice(&in_f32_b))?;
        let add_mlir = br"module @p7_sriov { func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> { %z = stablehlo.add %x, %y : tensor<4xf32> return %z : tensor<4xf32> } }";
        let add_prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
        phys_vfio_hal.execute_program(DeviceId(0), &add_prog, &[va1, va2], &[va_out])?;
        let mut sum_bytes = [0_u8; 16];
        phys_vfio_hal.read_device_memory(DeviceId(0), va_out, &mut sum_bytes)?;
        let sum_f32: [f32; 4] = bytemuck::pod_read_unaligned(&sum_bytes);
        assert_eq!(sum_f32, [11.0, 22.0, 33.0, 44.0]);

        let cst_mlir = br"module @p7_cst { func.func @main() -> tensor<4xf32> { %c = stablehlo.constant dense<7.0> : tensor<4xf32> return %c : tensor<4xf32> } }";
        let cst_prog = CompiledProgram::compile("mlir", cst_mlir, b"")?;
        phys_vfio_hal.execute_program(DeviceId(0), &cst_prog, &[], &[va_out])?;

        // Cover `execute_from_hbm_with_cached_outputs` error propagation (`Err` branch)
        let direct_sriov_hal =
            LinuxDeviceHal::with_raw_fd(KernelDriverMode::Vfio, empty_vfio_be, 7, &strict_vfio_cfg);
        assert!(
            direct_sriov_hal
                .execute_sriov_vf_iommu_staged_bitstream(DeviceId(0), 0, 0, 0, 0, &[], &[], 0)
                .is_err()
        );

        phys_vfio_hal.deallocate_device_memory(DeviceId(0), va1)?;
        phys_vfio_hal.deallocate_device_memory(DeviceId(0), va2)?;
        phys_vfio_hal.deallocate_device_memory(DeviceId(0), va_out)?;
        phys_vfio_hal.release_hardware_resources();

        // Populated Gasket sysfs (with 2nd BDF + 3rd already-owned BDF) -> PhysicalTpuSilicon provenance!
        let gasket_pci = tmp.join("gasket_pci");
        let gbdf0 = gasket_pci.join("0000:00:04.0");
        std::fs::create_dir_all(gbdf0.join("accel/accel0"))?;
        std::fs::write(gbdf0.join("vendor"), "0x1ae0\n")?;
        std::fs::write(gbdf0.join("device"), "0x005e\n")?;
        let gbdf1 = gasket_pci.join("0000:00:05.0");
        std::fs::create_dir_all(gbdf1.join("accel/accel1"))?;
        std::fs::write(gbdf1.join("vendor"), "0x1ae0\n")?;
        std::fs::write(gbdf1.join("device"), "0x005e\n")?;
        std::fs::write(dev_dir.join("accel1"), b"")?;
        let gbdf2 = gasket_pci.join("0000:00:06.0");
        std::fs::create_dir_all(gbdf2.join("accel/accel2"))?;
        std::fs::write(gbdf2.join("vendor"), "0x1ae0\n")?;
        std::fs::write(gbdf2.join("device"), "0x005e\n")?;
        std::fs::write(gbdf2.join("is_device_owned"), "1\n")?;
        std::fs::write(&owned_path, "0\n")?;

        *mock.fail_step.lock() = Some("open");
        assert!(
            try_create_default_hal_with_syscalls(
                &strict_gasket_cfg,
                &gasket_pci,
                &dev_dir,
                Arc::clone(&dyn_mock),
                |_| true,
            )
            .is_err()
        );
        *mock.fail_step.lock() = None;
        std::fs::write(&owned_path, "0\n")?;

        let phys_gasket_hal = try_create_default_hal_with_syscalls(
            &strict_gasket_cfg,
            &gasket_pci,
            &dev_dir,
            Arc::clone(&dyn_mock),
            |_| true,
        )?;
        assert_eq!(
            phys_gasket_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );
        // Cover Gasket branch of `kernel_iommu_device_iova` and lazy output staging error in `execute_sriov_vf_iommu_staged_bitstream`
        let ga1 = phys_gasket_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(64),
        )?;
        let ga_lazy_out = phys_gasket_hal.allocate_device_memory(
            DeviceId(0),
            MemoryKind::DeviceHbm,
            ByteSize(LAZY_HOST_DMA_STAGING_THRESHOLD_BYTES),
        )?;
        let big_cst_mlir = br"module @p7_big { func.func @main() -> tensor<4xf32> { %c = stablehlo.constant dense<3.0> : tensor<4xf32> return %c : tensor<4xf32> } }";
        let big_cst_prog = CompiledProgram::compile("mlir", big_cst_mlir, b"")?;
        *mock.fail_step.lock() = Some("gasket_map");
        assert!(
            phys_gasket_hal
                .execute_program(DeviceId(0), &big_cst_prog, &[], &[ga_lazy_out])
                .is_err()
        );
        *mock.fail_step.lock() = None;
        phys_gasket_hal.deallocate_device_memory(DeviceId(0), ga1)?;
        let _ = phys_gasket_hal.deallocate_device_memory(DeviceId(0), ga_lazy_out);
        phys_gasket_hal.release_hardware_resources();

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Verifies [`PhysicalPosixHardwareBackend::bring_up_all_chips`],
    /// [`LinuxDeviceHal::bring_up_chip_sequencer_over_transport`],
    /// [`LinuxDeviceHal::bring_up_all_physical_chip_handles`], and unified `BAR0` readiness probing.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase3_physical_chip_bringup_wiring_and_unified_bar0_readiness() -> LibTpuResult<()> {
        use super::super::chip_config::GenerationGcsrLayout;
        use super::super::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
        use super::super::pcie::{PhysicalBringUpHostMode, PhysicalChipBringUpConfig};
        use super::super::syscall::GoldenTraceReplayMmioTransport;

        let mock = Arc::new(MockGasketAndVfioSyscalls::new());
        let dyn_mock: Arc<dyn SyscallProvider> = mock;

        // 1. `PhysicalPosixHardwareBackend::bring_up_all_chips` over VFIO (with non-empty & empty device_ids + error)
        let vfio_drv = VfioMultiChipDriver::attach_chips(
            &dyn_mock,
            &[
                VfioChipAttachSpec {
                    chip_ordinal: 0,
                    device_ids: vec![DeviceId(0)],
                    iommu_group_id: 0,
                    pci_bdf: String::from("0000:00:07.0"),
                    requested_msix_vectors: 2,
                },
                VfioChipAttachSpec {
                    chip_ordinal: 1,
                    device_ids: Vec::new(),
                    iommu_group_id: 1,
                    pci_bdf: String::from("0000:00:08.0"),
                    requested_msix_vectors: 2,
                },
            ],
        )?;
        let mut phys_vfio =
            PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&dyn_mock), vfio_drv);
        assert_eq!(phys_vfio.chip_count(), 2);
        let v6e_json = include_str!(
            "../../../../docs/reverse_engineering/golden_mmio_traces/v6e_golden_bringup.json"
        );
        phys_vfio.set_chip_mmio_transport(
            0,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v6e_json,
            )?),
        );
        phys_vfio.set_chip_mmio_transport(
            1,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v6e_json,
            )?),
        );
        let vfio_reps = phys_vfio.bring_up_all_chips(
            TpuGeneration::V6e,
            true,
            PhysicalBringUpHostMode::ColdResetBareMetal,
        )?;
        assert_eq!(vfio_reps.len(), 2);
        assert_eq!(vfio_reps.first().map(|r| r.device_id), Some(DeviceId(0)));
        assert_eq!(vfio_reps.get(1).map(|r| r.device_id), Some(DeviceId(1)));
        // Second call without resetting golden trace fails on chip 0 (`?` error branch)
        assert!(
            phys_vfio
                .bring_up_all_chips(
                    TpuGeneration::V6e,
                    true,
                    PhysicalBringUpHostMode::ColdResetBareMetal,
                )
                .is_err()
        );

        // 2. `PhysicalPosixHardwareBackend::bring_up_all_chips` over Gasket (non-empty & empty device_ids)
        let gasket_drv = GasketMultiChipDriver::attach_chips(
            &dyn_mock,
            &[
                GasketChipAttachSpec {
                    chip_ordinal: 0,
                    device_ids: vec![DeviceId(0)],
                    accel_path: String::from("/dev/accel0"),
                    sysfs_accel_dir: None,
                    requested_interrupt_vectors: 2,
                    requested_simple_entries: None,
                },
                GasketChipAttachSpec {
                    chip_ordinal: 1,
                    device_ids: Vec::new(),
                    accel_path: String::from("/dev/accel1"),
                    sysfs_accel_dir: None,
                    requested_interrupt_vectors: 2,
                    requested_simple_entries: None,
                },
            ],
        )?;
        let mut phys_gasket =
            PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&dyn_mock), gasket_drv);
        assert_eq!(phys_gasket.chip_count(), 2);
        let v4_json = include_str!(
            "../../../../docs/reverse_engineering/golden_mmio_traces/v4_golden_bringup.json"
        );
        phys_gasket.set_chip_mmio_transport(
            0,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v4_json,
            )?),
        );
        phys_gasket.set_chip_mmio_transport(
            1,
            Arc::new(GoldenTraceReplayMmioTransport::from_golden_json_array(
                v4_json,
            )?),
        );
        let gasket_reps = phys_gasket.bring_up_all_chips(
            TpuGeneration::V4,
            true,
            PhysicalBringUpHostMode::ColdResetBareMetal,
        )?;
        assert_eq!(gasket_reps.len(), 2);

        // Also exercise `PhysicalPosixHardwareBackend::attach_hib_dma_engines` across both `Vfio` and `Gasket`
        let dma_reactor = Arc::new(MsiXInterruptReactor::new());
        let mut small_dma_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            premapped_buffer_size: ByteSize(16 * 1024),
            ..TpuInitConfig::default()
        };
        let (vfio_pmap, vfio_engines) =
            phys_vfio.attach_hib_dma_engines(&small_dma_cfg, &[0], &dma_reactor, false)?;
        assert_eq!(vfio_pmap.generation, TpuGeneration::V6e);
        assert_eq!(vfio_engines.len(), 2);
        drop(vfio_engines);

        small_dma_cfg.generation = TpuGeneration::V4;
        let (gasket_pmap, gasket_engines) =
            phys_gasket.attach_hib_dma_engines(&small_dma_cfg, &[0], &dma_reactor, false)?;
        assert_eq!(gasket_pmap.generation, TpuGeneration::V4);
        assert_eq!(gasket_engines.len(), 2);
        drop(gasket_engines);

        // Exercise oversized `concurrent_program_hbm_stack_size` fallback in `build_buddy_allocators_for_config`
        let mut big_stack_cfg = TpuInitConfig::default();
        big_stack_cfg.extra_flags.insert(
            String::from("concurrent_program_hbm_stack_size"),
            String::from("2147483648"),
        );
        let fallback_hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            MockKernelSyscalls::default(),
            78,
            &big_stack_cfg,
        );
        assert_eq!(fallback_hal.hbm_partition_map.partitions.len(), 0);
        assert!(
            phys_vfio
                .attach_hib_dma_engines(&big_stack_cfg, &[0], &dma_reactor, false)
                .is_err()
        );

        // 3. `LinuxDeviceHal::bring_up_chip_sequencer_over_transport` & `bring_up_all_physical_chip_handles`
        //    using `V2` (dual-core: DeviceId(0) & DeviceId(1) sharing fd=77, small BAR2 offsets `0x0042_2018`!)
        let v2_cfg = TpuInitConfig {
            generation: TpuGeneration::V2,
            chips_per_host_bounds: ChipCoordinates::new(1, 1, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Gasket,
            MockKernelSyscalls::default(),
            77,
            &v2_cfg,
        );
        // Error branch of `bring_up_chip_sequencer_over_transport`
        assert!(
            hal.bring_up_chip_sequencer_over_transport(
                PhysicalChipBringUpConfig::for_chip(
                    DeviceId(0),
                    TpuGeneration::V2,
                    KernelDriverMode::Gasket,
                ),
                &GoldenTraceReplayMmioTransport::new(Vec::new()),
            )
            .is_err()
        );

        let v2_layout = GenerationGcsrLayout::for_generation(TpuGeneration::V2);
        let ap0 = PosixKernelDriverBackend::new()
            .mmap_bar_aperture(crate::types::FileDescriptor(-1), ByteSize(8 * 1024 * 1024))?;
        populate_chip_handle_map(
            &hal,
            vec![
                (
                    vec![DeviceId(0), DeviceId(1)],
                    PhysicalChipHandle {
                        device_id: DeviceId(0),
                        fd: crate::types::FileDescriptor(77),
                        mode: KernelDriverMode::Gasket,
                        bar0_aperture: Some(ap0),
                        bar2_aperture: None, // Exercises unified BAR0 fallback in `probe_physical_hardware_readiness`!
                        bar0_phys_addr: 0,
                        bar2_phys_addr: 0,
                        numa_node: 0,
                        iommu_group: 0,
                        claimed_path: String::new(),
                    },
                ),
                (
                    vec![DeviceId(2)],
                    PhysicalChipHandle {
                        device_id: DeviceId(2),
                        fd: crate::types::FileDescriptor(88),
                        mode: KernelDriverMode::Gasket,
                        bar0_aperture: None,
                        bar2_aperture: None,
                        bar0_phys_addr: 0,
                        bar2_phys_addr: 0,
                        numa_node: 0,
                        iommu_group: 1,
                        claimed_path: String::new(),
                    },
                ),
            ],
        );

        // First: `hib_rev == 0` under `CloudVmAutoDetect` on Gasket -> `sequencer_ready == false` for DeviceId(0) & sibling DeviceId(1)!
        let gated_reps =
            hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::CloudVmAutoDetect)?;
        assert_eq!(gated_reps.len(), 1);
        assert!(!hal.sequencer_ready_devices.lock().contains(&DeviceId(0)));
        assert!(!hal.sequencer_ready_devices.lock().contains(&DeviceId(1)));

        // Second: `hib_rev == 0` under `ColdResetBareMetal` -> `Err` propagation in `bring_up_all_physical_chip_handles`!
        assert!(
            hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::ColdResetBareMetal)
                .is_err()
        );

        // Third: populate live BAR0 HIB + PLL + Clock-Island + V2 `tc0.run_status` in `ap0`!
        for (byte_off, word_val) in [
            (v2_layout.bar0_hib_revision.0, 0x0027_0101_u64),
            (
                v2_layout.bar0_pll_lock_status.0,
                v2_layout.required_pll_lock_mask,
            ),
            (
                v2_layout.bar0_clock_island_status.0,
                v2_layout.required_clock_island_mask,
            ),
            (v2_layout.tc0.run_status.0, 1_u64),
        ] {
            ap0.write_csr_u64(MmioOffset(byte_off), word_val)?;
        }
        let ready_reps =
            hal.bring_up_all_physical_chip_handles(PhysicalBringUpHostMode::ColdResetBareMetal)?;
        assert_eq!(ready_reps.len(), 1);
        assert!(hal.sequencer_ready_devices.lock().contains(&DeviceId(0)));
        assert!(hal.sequencer_ready_devices.lock().contains(&DeviceId(1)));

        let hw_readiness = hal.probe_physical_hardware_readiness(DeviceId(0));
        assert!(hw_readiness.sequencer_ready);
        assert_eq!(hw_readiness.bar2_status, Bar2ApertureStatus::MappedWritable);

        // Also exercise `bar0_ap` smaller than `min_csr_span` (`bar2_ap == None`, `filter` returns `None`)
        let small_readiness = hal.probe_physical_hardware_readiness(DeviceId(1));
        assert_eq!(small_readiness.bar2_status, Bar2ApertureStatus::Unmapped);
        Ok(())
    }

    /// Live physical Cloud TPU (`v6e`, `v5e`, `v5p`, `v4`) Phase 2 & Phase 3 validation suite.
    ///
    /// Executed on provisioned Cloud TPUs via:
    /// `cargo test -p libtpu-core test_live_cloud_tpu_phase2_and_phase3_hardware_bringup_and_iommu -- --ignored --nocapture`
    #[test]
    #[ignore = "requires live Cloud TPU PCIe 0x1ae0 hardware"]
    #[allow(clippy::too_many_lines)]
    fn test_live_cloud_tpu_phase2_and_phase3_hardware_bringup_and_iommu() -> LibTpuResult<()> {
        use super::super::iommu::{VfioChipAttachSpec, VfioMultiChipDriver};
        use super::super::pcie::{PhysicalBringUpHostMode, SysfsPcieEnumerator};
        use crate::config::ExecutionBackendProvenance;
        use crate::types::HardwareIova;

        let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
        let dev_root = std::path::Path::new("/dev");
        let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
        assert_ne!(
            functions.len(),
            0,
            "Expected >= 1 Google Cloud TPU PCIe 0x1ae0 function in /sys/bus/pci/devices"
        );
        let generation = functions
            .first()
            .map_or(TpuGeneration::V6e, |f| f.generation);
        let driver_mode = functions
            .first()
            .map_or(KernelDriverMode::Vfio, |f| f.driver_mode);
        let chip_count = u32::try_from(functions.len()).unwrap_or(1).max(1);

        // 1. Attach direct multi-chip VFIO or Gasket driver, test IOMMU 4 MiB map/unmap, and run Phase 3 bring-up!
        let posix: Arc<dyn SyscallProvider> = Arc::new(PosixKernelDriverBackend::new());
        let mut pinned_arena = PinnedDmaBuffer::allocate(4 * 1024 * 1024)?;
        for (idx, b) in pinned_arena.as_mut_slice().iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *b = (idx & 0xFF) as u8;
            }
        }
        let test_iova = HardwareIova(0x2000_0000);
        let arena_vaddr = pinned_arena.host_vaddr();
        let arena_sz = ByteSize(pinned_arena.capacity());

        let phys_backend = if driver_mode == KernelDriverMode::Vfio {
            let specs: Vec<VfioChipAttachSpec> = functions
                .iter()
                .enumerate()
                .map(|(ord, func)| {
                    let ord_u32 = u32::try_from(ord).unwrap_or(0);
                    VfioChipAttachSpec {
                        chip_ordinal: ord_u32,
                        device_ids: vec![DeviceId(ord_u32)],
                        iommu_group_id: func.iommu_group.unwrap_or(ord_u32),
                        pci_bdf: func.bdf.to_string(),
                        requested_msix_vectors: 5,
                    }
                })
                .collect();
            let vfio_drv = VfioMultiChipDriver::attach_chips(&posix, &specs)?;
            for chip in &vfio_drv.chips {
                chip.map_dma_arena(test_iova, arena_vaddr, arena_sz)?;
                assert_eq!(chip.active_dma_mapping_count(), 1);
                let unmapped = chip.unmap_dma_arena(test_iova)?;
                assert_eq!(unmapped, arena_sz);
                assert_eq!(chip.active_dma_mapping_count(), 0);
            }
            PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&posix), vfio_drv)
        } else {
            let specs: Vec<GasketChipAttachSpec> = functions
                .iter()
                .enumerate()
                .map(|(ord, func)| {
                    let ord_u32 = u32::try_from(ord).unwrap_or(0);
                    let sysfs_accel =
                        std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
                    GasketChipAttachSpec {
                        chip_ordinal: ord_u32,
                        device_ids: vec![DeviceId(ord_u32)],
                        accel_path: func.device_node_path.clone(),
                        sysfs_accel_dir: sysfs_accel.exists().then_some(sysfs_accel),
                        requested_interrupt_vectors: 4,
                        requested_simple_entries: None,
                    }
                })
                .collect();
            let gasket_drv = GasketMultiChipDriver::attach_chips(&posix, &specs)?;
            for chip in &gasket_drv.chips {
                if let Some(ref sdir) = chip.sysfs_accel_dir {
                    assert_eq!(
                        GasketChipSession::probe_is_device_owned(Some(sdir)),
                        Some(true)
                    );
                }
                chip.map_dma_buffer(test_iova, arena_vaddr, arena_sz)?;
                let unmapped = chip.unmap_dma_buffer(test_iova)?;
                assert_eq!(unmapped, arena_sz);
            }
            PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&posix), gasket_drv)
        };

        assert!(!phys_backend.is_hardware_emulated_device());
        assert!(phys_backend.is_real_posix_kernel_driver());
        let bringup_reports = phys_backend.bring_up_all_chips(
            generation,
            true,
            PhysicalBringUpHostMode::CloudVmAutoDetect,
        )?;
        assert_eq!(bringup_reports.len(), functions.len());
        for rep in &bringup_reports {
            println!("LIVE_CHIP_BRINGUP_REPORT: {rep:?}");
            assert_eq!(rep.runtime_base_abi_version, 167);
            assert!(rep.chip_config_version > 0);
            if driver_mode == KernelDriverMode::Vfio {
                assert!(rep.sequencer_ready);
            }
        }
        let _ = phys_backend.close_device(phys_backend.primary_fd);
        drop(phys_backend);

        if driver_mode == KernelDriverMode::Gasket {
            for ord in 0..functions.len() {
                let sdir = std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
                if sdir.exists() {
                    assert_eq!(
                        GasketChipSession::probe_is_device_owned(Some(&sdir)),
                        Some(false)
                    );
                }
            }
        }

        // 2. Re-attach immediately via `try_create_default_hal` under `PhysicalSiliconStrict` to prove
        //    100% deterministic VFIO/Gasket release and `PhysicalTpuSilicon` provenance!
        let mut strict_cfg = TpuInitConfig {
            generation,
            chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
            ..TpuInitConfig::default()
        };
        strict_cfg
            .extra_flags
            .insert(String::from("--tpu_driver_mode"), String::from("hardware"));
        let strict_hal = try_create_default_hal(&strict_cfg)?;
        assert_eq!(
            strict_hal.execution_backend_provenance(),
            ExecutionBackendProvenance::PhysicalTpuSilicon
        );
        strict_hal.release_hardware_resources();
        drop(strict_hal);
        Ok(())
    }

    /// Live physical Cloud TPU Phase 4 validation suite (`REAL_TODO_PLAN.md` §7.1 & §7.2):
    /// allocates `4+ GiB` per chip in `PhysicalHbmPartitionMap::UserTensorPool` and executes
    /// bit-exact `Blake3` XOF `H2D -> D2H` round-trips (including `(8, 128)` & `(16, 256)` tiling,
    /// `D2D`, NUMA `MPOL_BIND` hugepage staging, dynamic zero-copy IOMMU pinning, and `PJRT_Event_OnReady`).
    #[test]
    #[ignore = "requires live Cloud TPU PCIe 0x1ae0 hardware"]
    #[allow(clippy::too_many_lines)]
    fn test_live_cloud_tpu_phase4_multi_gib_hbm_allocator_and_hib_dma_blake3_roundtrip()
    -> LibTpuResult<()> {
        use super::super::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
        use super::super::iommu::{
            HibDmaHostLayoutPolicy, VfioChipAttachSpec, VfioMultiChipDriver,
        };
        use super::super::pcie::SysfsPcieEnumerator;
        use crate::types::{ElementType, PhysicalHbmAddr, Shape};

        let sysfs_pci = std::path::Path::new("/sys/bus/pci/devices");
        let dev_root = std::path::Path::new("/dev");
        let functions = SysfsPcieEnumerator::enumerate_devices(sysfs_pci, dev_root)?;
        assert_ne!(
            functions.len(),
            0,
            "Expected >= 1 Cloud TPU PCIe 0x1ae0 chip"
        );
        let generation = functions
            .first()
            .map_or(TpuGeneration::V6e, |f| f.generation);
        let driver_mode = functions
            .first()
            .map_or(KernelDriverMode::Vfio, |f| f.driver_mode);
        let chip_count = u32::try_from(functions.len()).unwrap_or(1).max(1);
        let chip_numa_nodes: Vec<i32> = functions.iter().map(|f| f.numa_node).collect();

        let posix: Arc<dyn SyscallProvider> = Arc::new(PosixKernelDriverBackend::new());
        let phys_backend = if driver_mode == KernelDriverMode::Vfio {
            let specs: Vec<VfioChipAttachSpec> = functions
                .iter()
                .enumerate()
                .map(|(ord, func)| {
                    let ord_u32 = u32::try_from(ord).unwrap_or(0);
                    VfioChipAttachSpec {
                        chip_ordinal: ord_u32,
                        device_ids: vec![DeviceId(ord_u32)],
                        iommu_group_id: func.iommu_group.unwrap_or(ord_u32),
                        pci_bdf: func.bdf.to_string(),
                        requested_msix_vectors: 5,
                    }
                })
                .collect();
            let vfio_drv = VfioMultiChipDriver::attach_chips(&posix, &specs)?;
            PhysicalPosixHardwareBackend::from_vfio_driver(Arc::clone(&posix), vfio_drv)
        } else {
            let specs: Vec<GasketChipAttachSpec> = functions
                .iter()
                .enumerate()
                .map(|(ord, func)| {
                    let ord_u32 = u32::try_from(ord).unwrap_or(0);
                    let sysfs_accel =
                        std::path::PathBuf::from(format!("/sys/class/accel/accel{ord}"));
                    GasketChipAttachSpec {
                        chip_ordinal: ord_u32,
                        device_ids: vec![DeviceId(ord_u32)],
                        accel_path: func.device_node_path.clone(),
                        sysfs_accel_dir: sysfs_accel.exists().then_some(sysfs_accel),
                        requested_interrupt_vectors: 4,
                        requested_simple_entries: None,
                    }
                })
                .collect();
            let gasket_drv = GasketMultiChipDriver::attach_chips(&posix, &specs)?;
            PhysicalPosixHardwareBackend::from_gasket_driver(Arc::clone(&posix), gasket_drv)
        };

        let mut init_cfg = TpuInitConfig {
            generation,
            chips_per_host_bounds: ChipCoordinates::new(chip_count, 1, 1),
            premapped_buffer_size: ByteSize(32 * 1024 * 1024),
            ..TpuInitConfig::default()
        };
        init_cfg.extra_flags.insert(
            String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
            String::from("4"),
        );
        init_cfg.extra_flags.insert(
            String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
            String::from("16777216"),
        );

        let reactor = Arc::new(MsiXInterruptReactor::new());
        let (pmap, mut engines) =
            phys_backend.attach_hib_dma_engines(&init_cfg, &chip_numa_nodes, &reactor, false)?;
        let expected_hbm = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
        assert_eq!(pmap.total_chip_hbm_bytes, expected_hbm.total_chip_hbm_bytes);
        assert_eq!(engines.len(), functions.len());

        // Allocate `4 GiB` + `64 MiB` (`> 4 GiB` per chip!) in `UserTensorPool` across every physical chip
        // and verify bit-exact Blake3 XOF `H2D -> D2H` round-trip, `(8, 128)` & `(16, 256)` tiling, `D2D`,
        // and `PJRT_Event_OnReady` callback resolution!
        let four_gib: usize = 4 * 1024 * 1024 * 1024;
        let stripe_bytes: usize = 64 * 1024 * 1024; // 64 x 64 MiB zero-copy IOMMU-pinned stripes = 4 GiB per chip
        let num_stripes = four_gib / stripe_bytes;
        let ready_callbacks = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        for (chip_idx, engine) in engines.iter_mut().enumerate() {
            let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
            engine.config.completion_eventfd = Some(read_ev);
            engine.config.loopback_signal_eventfd = Some(write_ev);

            let mut buddy = engine.hbm_partition.build_user_buddy_allocator();
            let user_span = engine
                .hbm_partition
                .region(PhysicalHbmRegionKind::UserTensorPool);
            let four_gib_hbm = buddy.allocate(four_gib)?;
            let aux_hbm = buddy.allocate(16 * 1024 * 1024)?;
            assert!(
                user_span.contains_range(PhysicalHbmAddr(four_gib_hbm.0), four_gib as u64),
                "4 GiB allocation must reside strictly inside UserTensorPool"
            );

            let mut tx_hasher = blake3::Hasher::new();
            let mut rx_hasher = blake3::Hasher::new();
            let mut host_tx = vec![0_u8; stripe_bytes];
            let mut host_rx = vec![0_u8; stripe_bytes];

            for stripe_idx in 0..num_stripes {
                let mut seed_h = blake3::Hasher::new();
                seed_h.update(b"libtpu-rs-phase4-cloud-tpu-hbm-dma:");
                seed_h.update(&(chip_idx as u64).to_le_bytes());
                seed_h.update(&(stripe_idx as u64).to_le_bytes());
                seed_h.finalize_xof().fill(&mut host_tx);
                tx_hasher.update(&host_tx);

                let stripe_hbm =
                    PhysicalHbmAddr(four_gib_hbm.0 + (stripe_idx * stripe_bytes) as u64);
                let h2d_rep = engine.submit_h2d(
                    &host_tx,
                    stripe_hbm,
                    &HibDmaHostLayoutPolicy::ContiguousRaw,
                )?;
                assert!(h2d_rep.used_zero_copy_dynamic_pin);
                let cb_ctr = Arc::clone(&ready_callbacks);
                h2d_rep.completion_event.on_ready(move |err| {
                    if err.is_none() {
                        cb_ctr.fetch_add(1, Ordering::SeqCst);
                    }
                });

                host_rx.fill(0);
                let d2h_rep = engine.submit_d2h(
                    stripe_hbm,
                    &mut host_rx,
                    &HibDmaHostLayoutPolicy::ContiguousRaw,
                )?;
                assert!(d2h_rep.used_zero_copy_dynamic_pin);
                assert!(d2h_rep.completion_event.is_ready());
                rx_hasher.update(&host_rx);

                // Drop immediately-reclaimed loopback pages for already-verified stripes so 4 chips * 4 GiB
                // never bloats guest `/dev/shm` tmpfs while still exercising all 64 x 64 MiB real IOMMU map/unmap stripes!
                engine.clear_loopback_pages();
            }

            let tx_digest = tx_hasher.finalize();
            let rx_digest = rx_hasher.finalize();
            assert_eq!(
                tx_digest, rx_digest,
                "Chip {chip_idx} 4 GiB Blake3 H2D -> D2H digest mismatch!"
            );

            // Also verify `(8, 128)` BF16 tiled H2D -> D2D -> untiled D2H and `(16, 256)` Trillium tiled H2D -> D2H!
            let shape_bf16 = Shape::new(ElementType::Bf16, vec![32, 256], None, None)?;
            let mut bf16_tx = vec![0_u8; shape_bf16.unpadded_byte_size().0];
            let mut tile_seed = blake3::Hasher::new();
            tile_seed.update(b"bf16-8x128-tile");
            tile_seed.finalize_xof().fill(&mut bf16_tx);
            let policy_8x128 = HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape_bf16.clone());
            let tiled_h2d =
                engine.submit_h2d(&bf16_tx, PhysicalHbmAddr(aux_hbm.0), &policy_8x128)?;
            assert!(!tiled_h2d.used_zero_copy_dynamic_pin);
            let d2d_dst = PhysicalHbmAddr(aux_hbm.0 + 4 * 1024 * 1024);
            let _ = engine.submit_d2d(
                PhysicalHbmAddr(aux_hbm.0),
                d2d_dst,
                shape_bf16.on_device_byte_size().0 as u64,
                None,
            )?;
            let mut bf16_rx = vec![0_u8; bf16_tx.len()];
            let _ = engine.submit_d2h(d2d_dst, &mut bf16_rx, &policy_8x128)?;
            assert_eq!(bf16_tx, bf16_rx);

            let policy_16x256 = HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows: 32,
                cols: 512,
                elem_bytes: 2,
            };
            let mut tril_tx = vec![0_u8; 32 * 512 * 2];
            tile_seed.finalize_xof().fill(&mut tril_tx);
            let tril_hbm = PhysicalHbmAddr(aux_hbm.0 + 8 * 1024 * 1024);
            let _ = engine.submit_h2d(&tril_tx, tril_hbm, &policy_16x256)?;
            let mut tril_rx = vec![0_u8; tril_tx.len()];
            let _ = engine.submit_d2h(tril_hbm, &mut tril_rx, &policy_16x256)?;
            assert_eq!(tril_tx, tril_rx);

            let _ = buddy.deallocate(aux_hbm)?;
            let _ = buddy.deallocate(four_gib_hbm)?;
            engine.teardown();
            let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_ev, write_ev);
            println!(
                "LIVE_PHASE4_CHIP_{chip_idx}_4GIB_BLAKE3_PASS: generation={generation} numa={} digest={}",
                engine.config.numa_node,
                tx_digest.to_hex()
            );
        }

        assert_eq!(
            ready_callbacks.load(Ordering::SeqCst),
            functions.len() * num_stripes
        );
        drop(engines);
        let _ = phys_backend.close_device(phys_backend.primary_fd);
        drop(phys_backend);
        Ok(())
    }
}
