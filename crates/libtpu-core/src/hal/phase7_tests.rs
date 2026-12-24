//! Exhaustive Phase 7 & Phase 8 hardware driver, IOMMU, sequencer, and silicon graduation tests.
#![allow(clippy::too_many_lines)]
#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::emulator::{
    ArchitecturalBitStreamEngine, BAR2_DMA_RING_OFFSET, BAR2_INPUT_ADDR_TABLE_OFFSET,
    BAR2_INPUT_COUNT_CSR_OFFSET, BAR2_INPUT_LEN_TABLE_OFFSET, BAR2_OUTPUT_ADDR_TABLE_OFFSET,
    BAR2_OUTPUT_COUNT_CSR_OFFSET, BAR2_OUTPUT_LEN_TABLE_OFFSET, BAR2_SC_IMEM_LEN_CSR_OFFSET,
    HBM_IMEM_SPARSECORE_BASE, HBM_IMEM_TENSORCORE_BASE, HBM_XPLANE_TRACE_RING_BASE,
    HardwareTraceRingRecord, SparseHbmStore, VirtualIciTorusFabric, VirtualVfioGasketDevice,
    encode_device_hbm_iova, unpack_device_hbm_iova,
};
use super::iommu::{
    BuddySlabHbmAllocator, DmaBufPeerRecord, DmaBufPeerRegistry, GasketIommuSession,
    HugepageStagingPool, PinnedDmaBuffer, VfioIommuSession,
};
use super::pcie::{Bar0CsrReader, HardwareCsrProber, PcieBarResource, SysfsPcieEnumerator};
use super::{
    BAR0_CSR_HBM_DMA_RING_TAIL, BAR0_CSR_TENSORCORE_STATUS, ChipRegisterMap,
    GASKET_IOCTL_CLEAR_EVENTFD, GASKET_IOCTL_CLEAR_INTERRUPT_COUNTS, GASKET_IOCTL_PAGE_TABLE_SIZE,
    HalBackend, HardwareDmaCommandDescriptor, KernelDriverMode, LinuxDeviceHal,
    PosixKernelDriverBackend, SyscallProvider, TensorCoreStatusFlags, TpuHal,
    VFIO_DEVICE_SET_IRQS_IOCTL, VfioIrqSetIoctl,
};
use crate::compiler::isa::encode_bundle_for_generation;
use crate::compiler::sparsecore::{
    SparseCoreOp, SparseCoreSubcoreKind, SparseCoreV2Codec, SparseCoreV2Instruction,
    SparseCoreV3Codec, SparseCoreV3Instruction,
};
use crate::compiler::{CompiledProgram, LloBundle};
use crate::config::TpuInitConfig;
use crate::error::{LibTpuError, LibTpuResult};
use crate::proto::HostCommandEnvelopeProto;
use crate::types::{
    ByteSize, ChipCoordinates, DeviceAddress, DeviceId, ElementType, FileDescriptor, MemoryKind,
    MmioOffset, TpuGeneration,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Phase 7 100% branch closure and multi-chip gated ASIC dispatch tests.
///
mod iommu_gasket_vfio_tests;
/// Shared mock CSR readers, syscall providers, and sequencer bring-up ports.
///
mod mock_drivers;
/// Phase 8 exhaustive Linux HAL, `PCIe`, BAR memory, syscall, and VM tests.
///
mod sequencer_trap_tests;
/// Phase 1 ASIC sequencer bring-up, teardown, and silicon graduation tests.
///
mod silicon_graduation_tests;
/// Phase 7 `sysfs` `PCIe` enumerator, BAR0 CSR prober, and bitstream emulator tests.
///
mod sysfs_csr_probe_tests;

#[allow(clippy::wildcard_imports, unused_imports)]
use self::mock_drivers::*;
