//! Gasket/VFIO `ioctl` constants, `DeepSea` BAR0 register maps, and CSR bitflags.
//!
//! Defines Gasket (`0xdc`) and VFIO (`0x3b`) `ioctl` command numbers, per-generation `DeepSea` BAR0
//! register maps ([`ChipRegisterMap`]), `#[repr(C)]` kernel `ioctl` payload structures, and
//! architectural CSR bitflags.

#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    DeviceId, HibFirmwareSlotId, MicrocodeDigestBlake3, MicrocodeImageVersion, MmioOffset,
    PcieCompletionTimeoutUs, PllFrequencyKhz, PmuClockScaleDenominator, PmuClockScaleNumerator,
    PmuCycleCount, PmuRingWatermarkSlots, PxcClockIslandMask, SignedHibCertificateDigest,
    TpuGeneration,
};
use bytemuck::{Pod, Zeroable};

/// Per-generation `DeepSea` BAR0 [`ChipRegisterMap`] and register translator export.
///
mod chip_register_map;
/// Gasket/VFIO `ioctl` numbers, CSR bitfield specs, and static 8-generation CSR catalog.
///
mod csr_bitfield_catalog;
/// `#[repr(C)]` Gasket/VFIO `ioctl` structs, HIB/PLL/ICI bitflags, and PMU calibration.
///
mod gasket_vfio_ioctl_defs;
/// Lifted SR-IOV VF `FirmwareQueueOffsets` and MSI-X interrupt control node tables (`v5e`–`v7x`).
///
mod vf_firmware_queue_offsets;

pub use self::chip_register_map::*;
pub use self::csr_bitfield_catalog::*;
pub use self::gasket_vfio_ioctl_defs::*;
pub use self::vf_firmware_queue_offsets::*;

/// Unit tests for register bitflags, descriptors, and PMU calibration.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
