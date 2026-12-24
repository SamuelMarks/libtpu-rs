//! Unit tests for buddy/slab HBM, BAR2 P2P `dma-buf`, Safetensors/Orbax `io_uring`, VFIO, and HIB DMA.
#![allow(clippy::too_many_lines)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Hugepage staging pool, `VfioBar2ApertureRegistry`, NUMA `mbind`, and `dma-buf` stream tests.
///
mod buddy_slab_tests;
/// Bare-metal `PCIe` ACS, multi-queue `io_uring`, Safetensors, RDMA, and Orbax `OCDBT` tests.
///
mod hugepage_dma_tests;
/// `VfioMultiChipDriver` lifecycle and `PhysicalHibDmaEngine` descriptor/error tests.
///
mod vfio_bar2_p2p_tests;
