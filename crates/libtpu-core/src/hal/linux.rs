//! Real Linux `VFIO` (`0x3B`) and `Gasket` (`0xDC`) Hardware Driver HAL ([`LinuxDeviceHal`])
//! and Backend Selector ([`HalBackend`]).
//!
//! Executes programs exclusively via `PCIe` BAR0/BAR2 MMIO registers, IOMMU-mapped host-pinned
//! hugepage staging buffers, 64-byte [`HardwareDmaCommandDescriptor`] BAR2 ring submissions,
//! release/acquire memory barriers, `TensorCore` (`TC0`, `TC1`) & `SparseCore` (`SC0..SC3`) CSR
//! doorbells (`csr_register_map.json`), and OS `poll` + `eventfd` MSI-X completion reactors — with
//! **zero** `SimulatedTpuHal` or `MultiCoreChipVmState` host CPU-interpreter delegation.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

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

/// Pure `Gasket` (`/dev/accel*`) [`GasketChipSession`] and [`GasketMultiChipDriver`].
///
mod gasket_chip_driver;
/// `HardwareDoorbellRing`, `GasketTwoLevelPageTable`, `PhysicalChipHandle`, and [`LinuxDeviceHal`] state.
///
pub(crate) mod gasket_page_table;
/// [`HardwareDmaCommandDescriptor`], [`HalBackend`], and [`HybridPosixHardwareBackend`].
///
pub(crate) mod hybrid_backend;
/// Physical-HBM [`IndexedSparseCoreSgDmaPort`] dirty-row scatter-gather DMA & `SC0..SC3` doorbells.
///
pub mod indexed_sparsecore_sg_dma;
/// [`LinuxDeviceHal`] physical ASIC `IMEM`/`CMEM` dispatch, doorbell execution, and interrupt polling.
///
mod linux_hal_asic_dispatch;
/// [`LinuxDeviceHal`] post-FLR sequencer graduation, silicon lease negotiation, and authenticated HIB.
///
mod linux_hal_hib_graduation;
/// [`LinuxDeviceHal`] device open, BAR0/BAR2 initialization, and H2D/D2H hardware ring DMA.
///
mod linux_hal_open_dma;
/// [`LinuxDeviceHal`] optical SerDes link training, ICI collective rings, and fault diagnosis.
///
mod linux_hal_optical_ici;
/// Hardware port adapters (`SparseCore` queue, sequencer bring-up, microcode, lease, and authenticated HIB).
///
mod linux_hal_sequencer_ports;
/// [`LinuxDeviceHal`] IOVA unmapping, ASIC teardown, and BAR2 pinned `dma-buf` transfers.
///
mod linux_hal_staging_teardown;
/// [`LinuxDeviceHal`] hardware `XPlane` trace harvesting, `SparseCore` bitstreams, and coredump synthesis.
///
mod linux_hal_trace_sparse;
/// Authenticated BAR0 `SparseCore` (`SC0..SC3`) doorbell submission and HAL coverage tests.
///
mod linux_hal_sparsecore_doorbell;
/// [`TpuHal`] trait implementation and multi-chip BAR0 readiness inspection for [`LinuxDeviceHal`].
///
mod linux_hal_trait_impl;
/// `sysfs` HAL constructors, [`MsiXInterruptReactor`], and [`LinuxHalSparseCoreSpmemOverlapPort`].
///
mod msix_reactor_overlap;
/// [`PhysicalSiliconDriverSession`], [`PhysicalPosixHardwareBackend`], and fallible HAL constructors.
///
mod physical_posix_backend;

pub use self::gasket_chip_driver::*;
pub use self::gasket_page_table::*;
pub use self::hybrid_backend::*;
pub use self::indexed_sparsecore_sg_dma::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_asic_dispatch::*;
pub use self::linux_hal_hib_graduation::AuthenticatedBareMetalLeaseGraduationReport;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_hib_graduation::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_open_dma::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_optical_ici::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_sequencer_ports::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_staging_teardown::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_trace_sparse::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::linux_hal_trait_impl::*;
pub use self::msix_reactor_overlap::*;
pub use self::physical_posix_backend::*;

/// Unit tests for `LinuxDeviceHal`, Gasket/VFIO multi-chip sessions, and physical readiness.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
