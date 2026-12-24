//! Linux `sysfs` `PCIe` (`0x1ae0`) device enumerator and BAR0/BAR2 hardware CSR prober.
//!
//! Implements Phase 7.1: scans `/sys/bus/pci/devices/*` for Google Cloud TPU `PCIe` vendor
//! `0x1ae0` across all 8 generations (`v2`, `v3`, `v4`, `v4lite`, `v5e`, `v5p`, `v6e`, `v7x`),
//! resolves IOMMU groups (`/dev/vfio/<group>`), `/dev/accel*` character nodes, NUMA CPU affinity,
//! and BAR0/BAR2/BAR4 physical resource apertures, and reads chip SKU, `GLOBAL_CHIP_ID`, 3D
//! board/tray coordinates, and 6-port ICI link status CSRs from BAR0 MMIO.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::{
    AuthenticatedHibFirmwareDescriptor, BAR0_CSR_SYNC_FLAG_BASE, ChipRegisterMap,
    ClockIslandPowerFlags, HIB_AUTH_STATUS_READY_MASK, HibInitControlFlags, KernelDriverMode,
    PllLockStatusFlags, PostFlrMicrocodeDescriptor,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::runtime_state::{SharedTpuRuntimeState, TpuPmuTelemetrySnapshot};
use crate::types::{
    BasisPointsUtilization, ChipCoordinates, ClockIslandMask, DeviceId, EventFdHandle,
    FirmwareBlobSourceKind, HibCommandQueueHead, HibCommandQueueTail, HibDoorbellEpoch,
    HibFirmwareSlotId, HibMailboxAuthToken, HibRevisionId, HibSiliconSecurityState,
    IciCreditBackpressureCycles, MicrocodeImageVersion, MmioOffset, PciBdfAddress, PciDeviceId,
    PcieCompletionTimeoutUs, PmuCounterDomain, PmuCycleCount, PxcClockIslandMask,
    ResetOnOpenPolicy, SignedHibCertificateDigest, SiliconClockLeaseMode, SiliconLeaseEpoch,
    TpuGeneration, VfioContainerLeaseFd, VfioFlrResetState, VmemBankConflictStalls,
};
use std::path::Path;

/// `sysfs` `PCIe` BAR resource parser, `SysfsPcieEnumerator`, and `HardwareCsrProber`.
///
mod bar_resource_sysfs;
/// Sequencer bring-up, microcode upload, authenticated HIB attach, and silicon lease ports.
///
mod csr_identity_prober;
/// BAR0 PMU counter sampler and [`PhysicalChipBringUpSequencer`].
///
mod pmu_chip_sequencer;
/// [`AsicSequencerBringUpMachine`] hardware bring-up and teardown state machine.
///
mod sequencer_bringup;

pub use self::bar_resource_sysfs::*;
pub use self::csr_identity_prober::*;
pub use self::pmu_chip_sequencer::*;
pub use self::sequencer_bringup::*;

/// Unit tests for `sysfs` `PCIe` enumeration, BAR0 PMU counters, and sequencer bring-up.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
