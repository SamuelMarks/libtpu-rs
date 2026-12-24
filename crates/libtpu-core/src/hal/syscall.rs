//! Kernel driver `ioctl` and BAR0 MMIO traits and backend implementations.
//!
//! Defines [`SyscallProvider`], [`KernelDriverOps`], [`EmulatedKernelDriverBackend`], and
//! [`PosixKernelDriverBackend`].

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::{
    BAR0_CSR_DUTY_CYCLE_PERCENT, BAR0_CSR_HBM_DMA_RING_HEAD, BAR0_CSR_HBM_DMA_RING_TAIL,
    BAR0_CSR_POWER_MILLIWATTS, BAR0_CSR_SYNC_FLAG_BASE, BAR0_CSR_TENSORCORE_RUN_CONTROL,
    BAR0_CSR_TENSORCORE_STATUS, BAR0_CSR_TENSORCORE_SYNC_FLAG, BAR0_CSR_THERMAL_MILLICELSIUS,
    GASKET_IOCTL_MAP_DMABUF, GASKET_IOCTL_UNMAP_BUFFER, GasketInterruptEventFd,
    GasketPageTableDmaBuf, GasketPageTableIoctl, HbmDmaRingDescriptor, MappedBarAperture,
    VFIO_DEVICE_FEATURE_DMA_BUF, VFIO_DEVICE_FEATURE_GET, VFIO_DEVICE_FEATURE_IOCTL,
    VfioDeviceFeatureDmaBufIoctl, VfioDmaMapIoctl, VfioDmaUnmapIoctl, VfioIrqSetIoctl,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    Bar2PinnedApertureOffset, ByteSize, DeviceAddress, DmaBufFd, EventFdHandle, FileDescriptor,
    IoUringFixedBufferSlot, IoctlCommand, MmioOffset, NvmeDirectBlockOffset, PcieP2pDistanceClass,
    XfeatureTilePermissionFlags,
};
use bytemuck::Pod;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};

/// In-memory [`EmulatedKernelDriverBackend`] and [`IoctlPayload`] definitions.
///
mod emulated_kernel_driver;
/// Intel `AMX` lifecycle, `PCIe` ACS P2P distance classifier, and [`SiliconMmioTransport`].
///
mod mmio_transport;
/// Cross-platform in-process anonymous BAR mapping and event-pipe table for non-Unix targets.
///
#[cfg(not(unix))]
mod non_unix_host;
/// `sysfs` `PCIe` scanner and [`PosixKernelDriverBackend`] kernel driver implementation.
///
mod posix_libc;
/// [`SyscallProvider`] kernel `ioctl`, BAR MMIO, `dma-buf`, `io_uring`, and NUMA trait.
///
mod provider_trait;

pub use self::emulated_kernel_driver::*;
pub use self::mmio_transport::*;
pub use self::posix_libc::*;
pub use self::provider_trait::*;

/// Unit tests for syscall providers, `AMX` tile lifecycle, and MMIO replay transports.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
