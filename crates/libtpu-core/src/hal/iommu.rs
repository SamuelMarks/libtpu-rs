//! Linux `VFIO`, `Gasket`, Buddy/Slab HBM Allocator, and `dma-buf` IOMMU Layer.
//!
//! Implements Phase 7.2:
//! - [`VfioIommuSession`]: VFIO container/group/device initialization, `VFIO_TYPE1v2_IOMMU` DMA
//!   mapping (`VFIO_IOMMU_MAP_DMA` / `VFIO_IOMMU_UNMAP_DMA`), BAR0/BAR2/BAR4 region info & `mmap`,
//!   MSI-X IRQ vector `eventfd` binding (`VFIO_DEVICE_SET_IRQS`), and `PCIe` hot-reset (`VFIO_DEVICE_RESET`).
//! - [`GasketIommuSession`]: Gasket/Apex ioctl lifecycle (`GASKET_IOCTL_RESET`, `NUMBER_PAGE_TABLES`,
//!   `PARTITION_PAGE_TABLE`, `MAP_BUFFER`, `UNMAP_BUFFER`, `MAP_DMABUF`, `SET_EVENTFD`, `CLEAR_EVENTFD`).
//! - [`BuddySlabHbmAllocator`]: Power-of-two buddy allocator (`4 KiB` min page up to `192 GiB`)
//!   with sub-page (`256 B..2 KiB`) slab caches for HBM and VMEM.
//! - [`HugepageStagingPool`] & [`DmaBufPeerRegistry`]: Host `2 MiB` hugepage / page-aligned pinned
//!   DMA staging buffers and zero-copy `dma-buf` peer-to-peer FD import/export.

#![allow(unused_imports)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

use super::{
    DeviceMemoryStats, GASKET_IOCTL_CLEAR_EVENTFD, GASKET_IOCTL_MAP_BUFFER,
    GASKET_IOCTL_MAP_DMABUF, GASKET_IOCTL_NUMBER_PAGE_TABLES, GASKET_IOCTL_PARTITION_PAGE_TABLE,
    GASKET_IOCTL_RESET, GASKET_IOCTL_SET_EVENTFD, GASKET_IOCTL_UNMAP_BUFFER,
    GasketInterruptEventFd, GasketPageTableDmaBuf, GasketPageTableIoctl, MappedBarAperture,
    PciDeviceEnumerator, PcieAcsP2pTopologyReport, PosixKernelDriverBackend, SyscallProvider,
    VFIO_CHECK_EXTENSION, VFIO_DEVICE_GET_INFO, VFIO_DEVICE_GET_IRQ_INFO,
    VFIO_DEVICE_GET_REGION_INFO, VFIO_DEVICE_RESET, VFIO_DEVICE_SET_IRQS_IOCTL,
    VFIO_GET_API_VERSION, VFIO_GROUP_GET_DEVICE_FD, VFIO_GROUP_GET_STATUS,
    VFIO_GROUP_SET_CONTAINER, VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA_IOCTL, VFIO_SET_IOMMU,
    VfioDmaMapIoctl, VfioDmaUnmapIoctl, VfioIrqSetIoctl, VfioRegionInfoIoctl,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    Bar2PinnedApertureOffset, Bar2WriteCombineMode, ByteSize, CheckpointShardPlacementSpec,
    CheckpointTensorByteSpan, DeviceAddress, DeviceId, DmaBufFd, DmaBufPeerAttachmentFlags,
    ElementType, FileDescriptor, IbverbsLkey, IbverbsRkey, IoUringFixedBufferSlot, IoUringPollMode,
    IoUringQueueDepth, NumaMemoryPolicyKind, NumaNodeMask, NvmeDirectBlockOffset,
    OcdbtBtreeRootOffset, OcdbtChunkByteSpan, PcieP2pDistanceClass, RdmaDmaBufAccessFlags,
    SafetensorsHeaderByteLen, Shape, VfioDmaMapFlags, ZarrV3ChunkGridShape,
};
use std::collections::{BTreeMap, BTreeSet};

/// [`BuddySlabHbmAllocator`], [`PinnedDmaBuffer`], and [`HugepageStagingPool`].
///
mod buddy_slab_hbm;
/// `16x256` HIB tiling, [`EncodedHibDmaHardwareDescriptor`], and [`HibDmaStagingConfig`].
///
mod hib_dma_descriptors;
/// [`VfioIommuSession`], [`GasketIommuSession`], [`VfioChipSession`], and [`VfioMultiChipDriver`].
///
mod iova_page_tables;
/// [`OrbaxOcdbtHeaderParser`] and [`OrbaxOcdbtP2pLoaderPort`] P2P checkpoint loader.
///
mod orbax_ocdbt_p2p;
/// [`P2pDmaBufStreamPort`] and multi-queue NUMA `io_uring` `O_DIRECT` streaming.
///
mod p2p_dma_registry;
/// [`PhysicalHibDmaEngine`] multi-channel HIB hardware DMA ring engine.
///
mod physical_hib_dma_engine;
/// [`SafetensorsHeaderParser`] and [`LibibverbsDmaBufProvider`] RDMA NIC `dma-buf`.
///
mod safetensors_rdma_p2p;
/// [`VfioBar2ApertureRegistry`], [`VfioP2pDmaPort`], and [`DmaBufPeerRegistry`].
///
mod vfio_bar2_pinning;

pub use self::buddy_slab_hbm::*;
pub use self::hib_dma_descriptors::*;
pub use self::iova_page_tables::*;
pub use self::orbax_ocdbt_p2p::*;
pub use self::p2p_dma_registry::*;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::physical_hib_dma_engine::*;
pub use self::safetensors_rdma_p2p::*;
pub use self::vfio_bar2_pinning::*;

/// Unit tests for IOMMU, buddy/slab HBM, BAR2 P2P, checkpoints, and HIB DMA.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
