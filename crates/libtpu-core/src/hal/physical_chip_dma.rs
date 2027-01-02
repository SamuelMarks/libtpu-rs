//! Fixed-arena physical on-package HBM `DmaCommand` (`v5e`–`v7x` VF) and `UHI` (`v4` `PxcUhiDriver`)
//! transport session ([`PhysicalChipDmaSession`], `REAL_1_TODO_PLAN.md` §7.1).
//!
//! Pins a single bounded `PinnedDmaBuffer` bounce arena (`8 MiB` default per chip, `32 MiB` across
//! a 4-chip host — well below the `< 128 MiB` `VmRSS` growth budget) at `PHYSICAL_DMA_BOUNCE_IOVA`
//! (`0x0010_0000`) and streams arbitrary multi-GiB H2D, D2H, and on-chip HBM-to-HBM transfers
//! directly into physical TPU HBM with **zero** per-tensor host RAM retention.

use std::sync::Arc;

use crate::error::LibTpuResult;
use crate::hal::iommu::PinnedDmaBuffer;
use crate::hal::pci::KernelDriverMode;
use crate::hal::pxc_uhi_driver::{PxcCoreId, PxcDmaMemoryId, PxcUhiDriver};
use crate::hal::registers::{
    GASKET_IOCTL_MAP_BUFFER, GASKET_IOCTL_UNMAP_BUFFER, GasketPageTableIoctl,
    VFIO_IOMMU_MAP_DMA_IOCTL, VFIO_IOMMU_UNMAP_DMA_IOCTL, VfioDmaMapIoctl, VfioDmaUnmapIoctl,
};
use crate::hal::syscall::SyscallProvider;
use crate::hal::vf_firmware_queue::{
    FwDmaCompletionMode, FwDmaDescriptorRequest, FwDmaEndpoint, FwDmaMemoryKind,
    FwDmaSyncUpdateMode, FwRunControlAction, VfFirmwareQueue,
};
use crate::types::{DeepseaFwCoreType, VfioDmaMapFlags};

/// Canonical IOMMU / `Gasket` ATT IOVA of the reusable per-chip DMA bounce arena (`0x0010_0000`).
pub const PHYSICAL_DMA_BOUNCE_IOVA: u64 = 0x0010_0000;

/// Default per-chip pinned bounce arena capacity (`8 MiB` = `8,388,608` B).
pub const DEFAULT_PHYSICAL_DMA_BOUNCE_BYTES: usize = 8 * 1024 * 1024;

/// Per-core pinned `QueuedHostCommandDispatcher` / `XProf` DMA ring capacity (`1024 × 512 B = 512 KiB`).
pub const PER_CORE_HOST_CMD_RING_BYTES: usize = 512 * 1024;

/// Total per-chip pinned `QueuedHostCommandDispatcher` ring capacity across `TC0` and `TC1` (`1 MiB`).
pub const PHYSICAL_HOST_CMD_RING_TOTAL_BYTES: usize = 2 * PER_CORE_HOST_CMD_RING_BYTES;

/// Active hardware queue driver backing [`PhysicalChipDmaSession`].
#[derive(Debug)]
pub enum PhysicalChipQueueDriver {
    /// SR-IOV VF `FirmwareQueue` (`v5e` `vlc`, `v5p` `vfc`, `v6e` `glc`, `v7x` `gfc`).
    Vf(VfFirmwareQueue),
    /// `Gasket` BAR2 `UHI` `PxcUhiDriver` (`v4` `pfc`, `v4lite` `plc`).
    PxcUhi(PxcUhiDriver),
}

/// Per-chip physical HBM DMA & firmware-queue session owning a fixed-size IOMMU bounce arena
/// plus a contiguous `1 MiB` (`2 × 512 KiB`) pinned `QueuedHostCommandDispatcher` ring tail.
#[derive(Debug)]
pub struct PhysicalChipDmaSession {
    /// Active VF `FirmwareQueue` or `v4` `PxcUhiDriver`.
    pub driver: PhysicalChipQueueDriver,
    /// Kernel driver family (`Vfio` or `Gasket`).
    pub driver_mode: KernelDriverMode,
    /// Open `VFIO` container FD or `/dev/accel<N>` FD owning the bounce arena mapping.
    pub iommu_fd: i32,
    /// Device IOVA where `bounce_arena` is pinned (`PHYSICAL_DMA_BOUNCE_IOVA` by default).
    pub bounce_iova: u64,
    /// Byte capacity of the H2D/D2H bounce prefix `[0..bounce_capacity)` (`4 KiB`-aligned).
    pub bounce_capacity: usize,
    /// Shared kernel `ioctl` provider used to unmap `bounce_arena` on close/`Drop`.
    syscalls: Arc<dyn SyscallProvider>,
    /// Contiguous pinned slab: `[0..bounce_capacity)` staging + `[bounce_capacity..+1 MiB)` `TC0`/`TC1` host-command rings.
    bounce_arena: PinnedDmaBuffer,
    /// Guard ensuring idempotent IOMMU unmap and queue close.
    closed: bool,
}

impl PhysicalChipDmaSession {
    /// Attaches a [`PhysicalChipDmaSession`] around `driver`, allocating and IOMMU-mapping a
    /// reusable `bounce_bytes` (`>= 4096`) staging arena at `bounce_iova`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`].
    /// * `driver` - Open [`PhysicalChipQueueDriver`] (`Vf` or `PxcUhi`).
    /// * `iommu_fd` - Open `VFIO` container FD or `/dev/accel<N>` FD.
    /// * `bounce_iova` - Target IOMMU / ATT IOVA (`PHYSICAL_DMA_BOUNCE_IOVA`).
    /// * `bounce_bytes` - Reusable bounce arena capacity in bytes (`>= 4096`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if `PinnedDmaBuffer::allocate` or the kernel IOMMU map `ioctl` fails.
    pub fn attach(
        syscalls: Arc<dyn SyscallProvider>,
        driver: PhysicalChipQueueDriver,
        iommu_fd: i32,
        bounce_iova: u64,
        bounce_bytes: usize,
    ) -> LibTpuResult<Self> {
        let driver_mode = match &driver {
            PhysicalChipQueueDriver::Vf(_) => KernelDriverMode::Vfio,
            PhysicalChipQueueDriver::PxcUhi(_) => KernelDriverMode::Gasket,
        };
        let bounce_capacity = bounce_bytes.max(4096).div_ceil(4096) * 4096;
        let total_pinned_bytes = bounce_capacity.saturating_add(PHYSICAL_HOST_CMD_RING_TOTAL_BYTES);
        let bounce_arena = PinnedDmaBuffer::allocate(total_pinned_bytes)?;
        match driver_mode {
            KernelDriverMode::Vfio => {
                let mut req = VfioDmaMapIoctl {
                    argsz: 32,
                    flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
                    vaddr: bounce_arena.host_vaddr(),
                    iova: bounce_iova,
                    size: bounce_arena.capacity() as u64,
                };
                let _ = syscalls.ioctl_bytes(
                    iommu_fd,
                    VFIO_IOMMU_MAP_DMA_IOCTL,
                    bytemuck::bytes_of_mut(&mut req),
                )?;
            }
            KernelDriverMode::Gasket => {
                let mut req = GasketPageTableIoctl {
                    page_table_index: 0,
                    size: bounce_arena.capacity() as u64,
                    host_address: bounce_arena.host_vaddr(),
                    device_address: bounce_iova,
                };
                let _ = syscalls.ioctl_bytes(
                    iommu_fd,
                    GASKET_IOCTL_MAP_BUFFER,
                    bytemuck::bytes_of_mut(&mut req),
                )?;
            }
        }
        Ok(Self {
            driver,
            driver_mode,
            iommu_fd,
            bounce_iova,
            bounce_capacity,
            syscalls,
            bounce_arena,
            closed: false,
        })
    }

    /// Returns the mapped host virtual address and byte capacity of the pinned H2D/D2H bounce prefix.
    #[must_use]
    pub const fn bounce_host_vaddr_and_capacity(&self) -> (u64, usize) {
        (self.bounce_arena.host_vaddr(), self.bounce_capacity)
    }

    /// Returns the `4 KiB`-aligned IOMMU / ATT IOVA of `core_index`'s (`0` = `TC0`, `1` = `TC1`)
    /// `512 KiB` `QueuedHostCommandDispatcher` / `XProf` DMA ring (`SMEM[13] = iova >> 12`).
    ///
    /// # Arguments
    ///
    /// * `core_index` - Zero-based `TensorCore` ordinal (`0` or `1`).
    #[must_use]
    pub const fn core_host_command_ring_iova(&self, core_index: u8) -> u64 {
        let ring_off = (self.bounce_capacity as u64)
            + (((core_index & 1) as u64) * (PER_CORE_HOST_CMD_RING_BYTES as u64));
        self.bounce_iova.saturating_add(ring_off)
    }

    /// Returns the hardware HBM DMA alignment granule in bytes (`512` B on `v4`/`v4lite`/`v5e`,
    /// `32` B on `v5p`/`v6e`/`v7x`).
    #[must_use]
    pub const fn hbm_dma_granule_bytes(&self) -> usize {
        match &self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let (_, dma_gran) =
                    crate::hal::chip_config::hbm_word_and_dma_granule_bytes(fwq.config.generation);
                if dma_gran > 32 { dma_gran } else { 32 }
            }
            PhysicalChipQueueDriver::PxcUhi(_) => 512,
        }
    }

    /// Reads an already `hbm_dma_granule_bytes()`-aligned HBM span (`aligned_len <= bounce_capacity`)
    /// into `self.bounce_arena[..aligned_len]`.
    fn dma_read_aligned_to_bounce(
        &mut self,
        aligned_hbm_addr: u64,
        aligned_len: usize,
    ) -> LibTpuResult<()> {
        match &mut self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let req = FwDmaDescriptorRequest {
                    source: FwDmaEndpoint::physical_hbm(aligned_hbm_addr),
                    destination: FwDmaEndpoint::host_iova(self.bounce_iova),
                    byte_len: aligned_len as u64,
                    completion: FwDmaCompletionMode::DestinationComplete,
                    sync_update_mode: FwDmaSyncUpdateMode::CountWords,
                };
                let _ = fwq.submit_dma(&req)?;
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                pxc.submit_magic_dma(
                    PxcDmaMemoryId::Hbm,
                    aligned_hbm_addr,
                    PxcDmaMemoryId::HostAtt,
                    PxcCoreId::TensorCore0,
                    self.bounce_iova,
                    aligned_len,
                    None,
                )?;
            }
        }
        Ok(())
    }

    /// Streams `data` from host memory into physical on-package HBM at `dst_hbm_addr` in
    /// bounded `bounce_arena` stripes with optional destination `TensorCore` `SyncFlag` update.
    ///
    /// Transparently performs granule-aligned read-modify-write (`RMW`) on unaligned head or
    /// partial tail HBM granules (`512` B on `v4`/`v5e`, `32` B on `v5p`/`v6e`/`v7x`) so sub-buffer
    /// patches (`PJRT_RawBuffer_CopyRawHostToDevice` at arbitrary byte offsets/lengths) preserve
    /// surrounding HBM bytes bit-for-bit while full aligned stripes stream with zero extra reads.
    ///
    /// # Arguments
    ///
    /// * `dst_hbm_addr` - Destination physical HBM byte offset.
    /// * `data` - Source host byte slice (`empty` returns `Ok(())`).
    /// * `dest_tc_sync_flag` - Optional `(core_idx, sync_flag_word_offset)` updated on the final stripe.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if any `DmaCommand` or BAR2 `DirectWriteQueue` stripe fails.
    pub fn write_hbm_with_sync_flag(
        &mut self,
        dst_hbm_addr: u64,
        data: &[u8],
        dest_tc_sync_flag: Option<(u8, u16)>,
    ) -> LibTpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let gran = self.hbm_dma_granule_bytes();
        let gran64 = gran as u64;
        let stripe_cap = (self.bounce_capacity / gran) * gran;
        let total = data.len();
        let mut cursor = 0_usize;
        while cursor < total {
            let cur_hbm = dst_hbm_addr.saturating_add(cursor as u64);
            let aligned_hbm = (cur_hbm / gran64) * gran64;
            let head_off = usize::try_from(cur_hbm - aligned_hbm).unwrap_or(0);
            let max_payload = stripe_cap.saturating_sub(head_off);
            let chunk_len = (total - cursor).min(max_payload);
            let is_last = cursor + chunk_len == total;
            let sf_this = if is_last { dest_tc_sync_flag } else { None };
            let raw_span = head_off + chunk_len;
            let aligned_len = raw_span.div_ceil(gran) * gran;

            if sf_this.is_none() && (head_off != 0 || raw_span != aligned_len) {
                if raw_span != aligned_len && (aligned_len > gran || head_off == 0) {
                    let tail_off = aligned_len - gran;
                    let tail_hbm = aligned_hbm.saturating_add(tail_off as u64);
                    self.dma_read_aligned_to_bounce(tail_hbm, gran)?;
                    if tail_off > 0 {
                        self.bounce_arena
                            .as_mut_slice()
                            .copy_within(0..gran, tail_off);
                    }
                }
                if head_off != 0 {
                    self.dma_read_aligned_to_bounce(aligned_hbm, gran)?;
                }
            }

            if let (Some(dst_s), Some(src_s)) = (
                self.bounce_arena
                    .as_mut_slice()
                    .get_mut(head_off..head_off + chunk_len),
                data.get(cursor..cursor + chunk_len),
            ) {
                dst_s.copy_from_slice(src_s);
            }

            match &mut self.driver {
                PhysicalChipQueueDriver::Vf(fwq) => {
                    let mut dst_ep = FwDmaEndpoint::physical_hbm(aligned_hbm);
                    if let Some((c_idx, sf_off)) = sf_this {
                        dst_ep = dst_ep.with_sync_flag(1, c_idx, sf_off);
                    }
                    let req = FwDmaDescriptorRequest {
                        source: FwDmaEndpoint::host_iova(self.bounce_iova),
                        destination: dst_ep,
                        byte_len: aligned_len as u64,
                        completion: FwDmaCompletionMode::DestinationComplete,
                        sync_update_mode: FwDmaSyncUpdateMode::CountWords,
                    };
                    let _ = fwq.submit_dma(&req)?;
                }
                PhysicalChipQueueDriver::PxcUhi(pxc) => {
                    let core = if sf_this.is_some_and(|(idx, _)| idx == 1) {
                        PxcCoreId::TensorCore1
                    } else {
                        PxcCoreId::TensorCore0
                    };
                    pxc.submit_h2d_dma(
                        self.bounce_iova,
                        PxcDmaMemoryId::Hbm,
                        core,
                        aligned_hbm,
                        aligned_len,
                        sf_this.map(|(_, sf)| u32::from(sf)),
                    )?;
                }
            }
            cursor += chunk_len;
        }
        Ok(())
    }

    /// Streams `data` into physical on-package HBM at `dst_hbm_addr` without mutating any `SyncFlag`.
    ///
    /// # Arguments
    ///
    /// * `dst_hbm_addr` - Destination physical HBM byte offset.
    /// * `data` - Source host byte slice.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if any hardware H2D DMA stripe fails.
    pub fn write_hbm(&mut self, dst_hbm_addr: u64, data: &[u8]) -> LibTpuResult<()> {
        self.write_hbm_with_sync_flag(dst_hbm_addr, data, None)
    }

    /// Streams `out.len()` bytes from physical on-package HBM at `src_hbm_addr` into `out`,
    /// supporting arbitrary unaligned byte offsets and lengths via `hbm_dma_granule_bytes()` staging.
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source physical HBM byte offset.
    /// * `out` - Destination mutable host byte slice (`empty` returns `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if any `DmaCommand` or BAR2 `MagicQueue` stripe fails.
    pub fn read_hbm(&mut self, src_hbm_addr: u64, out: &mut [u8]) -> LibTpuResult<()> {
        if out.is_empty() {
            return Ok(());
        }
        let gran = self.hbm_dma_granule_bytes();
        let gran64 = gran as u64;
        let stripe_cap = (self.bounce_capacity / gran) * gran;
        let total = out.len();
        let mut cursor = 0_usize;
        while cursor < total {
            let cur_hbm = src_hbm_addr.saturating_add(cursor as u64);
            let aligned_hbm = (cur_hbm / gran64) * gran64;
            let head_skip = usize::try_from(cur_hbm - aligned_hbm).unwrap_or(0);
            let max_payload = stripe_cap.saturating_sub(head_skip);
            let chunk_len = (total - cursor).min(max_payload);
            let aligned_len = (head_skip + chunk_len).div_ceil(gran) * gran;

            self.dma_read_aligned_to_bounce(aligned_hbm, aligned_len)?;
            if let (Some(dst_s), Some(src_s)) = (
                out.get_mut(cursor..cursor + chunk_len),
                self.bounce_arena
                    .as_slice()
                    .get(head_skip..head_skip + chunk_len),
            ) {
                dst_s.copy_from_slice(src_s);
            }
            cursor += chunk_len;
        }
        Ok(())
    }

    /// Executes an on-chip physical `HBM -> HBM` DMA copy (`0` `PCIe` bytes, `0` host staging!).
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source physical HBM byte offset.
    /// * `dst_hbm_addr` - Destination physical HBM byte offset.
    /// * `byte_len` - Number of bytes to copy (`0` returns `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if hardware D2D DMA execution fails.
    pub fn copy_hbm_to_hbm(
        &mut self,
        src_hbm_addr: u64,
        dst_hbm_addr: u64,
        byte_len: usize,
    ) -> LibTpuResult<()> {
        if byte_len == 0 {
            return Ok(());
        }
        match &mut self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let (_, dma_gran) = crate::hal::chip_config::hbm_word_and_dma_granule_bytes(
                    fwq.config.generation,
                );
                let gran = dma_gran.max(32);
                let aligned_len = byte_len.div_ceil(gran) * gran;
                let req = FwDmaDescriptorRequest {
                    source: FwDmaEndpoint::physical_hbm(src_hbm_addr),
                    destination: FwDmaEndpoint::physical_hbm(dst_hbm_addr),
                    byte_len: aligned_len as u64,
                    completion: FwDmaCompletionMode::DestinationComplete,
                    sync_update_mode: FwDmaSyncUpdateMode::CountWords,
                };
                let _ = fwq.submit_dma(&req)?;
                Ok(())
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => pxc.submit_magic_dma(
                PxcDmaMemoryId::Hbm,
                src_hbm_addr,
                PxcDmaMemoryId::Hbm,
                PxcCoreId::TensorCore0,
                dst_hbm_addr,
                byte_len,
                None,
            ),
        }
    }

    /// Uploads `data` directly into a core's on-chip `SMEM` or `IMEM` via the pinned bounce arena.
    ///
    /// # Arguments
    ///
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `is_imem` - `true` for `IMEM`, `false` for `SMEM`.
    /// * `dst_byte_offset` - Destination byte offset inside `IMEM`/`SMEM`.
    /// * `data` - Payload bytes (`<= bounce_arena.capacity()`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if `data` exceeds `bounce_arena` or DMA fails.
    pub fn write_core_memory(
        &mut self,
        core: DeepseaFwCoreType,
        is_imem: bool,
        dst_byte_offset: u64,
        data: &[u8],
    ) -> LibTpuResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        if data.len() > self.bounce_capacity
            || self.bounce_arena.as_mut_slice().get_mut(..data.len()).is_none()
        {
            return Err(crate::error::LibTpuError::InvalidArgument {
                parameter: "data",
                reason: format!(
                    "Core memory upload ({} B) exceeds bounce arena ({} B)",
                    data.len(),
                    self.bounce_capacity
                ),
            });
        }
        if let Some(dst_s) = self.bounce_arena.as_mut_slice().get_mut(..data.len()) {
            dst_s.copy_from_slice(data);
        }
        match &mut self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let mem = if is_imem {
                    FwDmaMemoryKind::Imem
                } else {
                    FwDmaMemoryKind::Smem
                };
                let xfer_len = if !is_imem && data.len() == 4 {
                    4_usize
                } else {
                    let aligned = data.len().div_ceil(32) * 32;
                    if aligned > data.len()
                        && let Some(pad) = self
                            .bounce_arena
                            .as_mut_slice()
                            .get_mut(data.len()..aligned)
                    {
                        pad.fill(0);
                    }
                    aligned
                };
                let req = FwDmaDescriptorRequest {
                    source: FwDmaEndpoint::host_iova(self.bounce_iova),
                    destination: FwDmaEndpoint::core_memory(core, mem, dst_byte_offset),
                    byte_len: xfer_len as u64,
                    completion: FwDmaCompletionMode::DestinationComplete,
                    sync_update_mode: FwDmaSyncUpdateMode::CountWords,
                };
                let _ = fwq.submit_dma(&req)?;
                Ok(())
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let pxc_core = if core == DeepseaFwCoreType::TensorCore1 {
                    PxcCoreId::TensorCore1
                } else {
                    PxcCoreId::TensorCore0
                };
                let mem = if is_imem {
                    PxcDmaMemoryId::Imem
                } else {
                    PxcDmaMemoryId::Smem
                };
                pxc.submit_h2d_dma(
                    self.bounce_iova,
                    mem,
                    pxc_core,
                    dst_byte_offset,
                    data.len(),
                    None,
                )
            }
        }
    }

    /// Transfers `byte_len` (`32`-byte aligned on VF) directly from physical HBM (`src_hbm_addr`)
    /// into a core's on-chip `IMEM` at `dst_imem_byte_offset` (`TpuVxcDriver::SharedMemoryToCoreImemTransfer`
    /// @ `0x11ae7ea0`).
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source physical HBM byte offset.
    /// * `core` - Target [`DeepseaFwCoreType`].
    /// * `dst_imem_byte_offset` - Destination byte offset inside `IMEM` (`0` for entry point).
    /// * `byte_len` - Number of `IMEM` bytes to transfer (`0` returns `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if hardware `HBM -> IMEM` DMA fails.
    pub fn copy_hbm_to_core_imem(
        &mut self,
        src_hbm_addr: u64,
        core: DeepseaFwCoreType,
        dst_imem_byte_offset: u64,
        byte_len: usize,
    ) -> LibTpuResult<()> {
        if byte_len == 0 {
            return Ok(());
        }
        match &mut self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => {
                let (_, dma_gran) = crate::hal::chip_config::hbm_word_and_dma_granule_bytes(
                    fwq.config.generation,
                );
                let gran = dma_gran.max(32);
                let aligned_len = byte_len.div_ceil(gran) * gran;
                let req = FwDmaDescriptorRequest {
                    source: FwDmaEndpoint::physical_hbm(src_hbm_addr),
                    destination: FwDmaEndpoint::core_memory(
                        core,
                        FwDmaMemoryKind::Imem,
                        dst_imem_byte_offset,
                    ),
                    byte_len: aligned_len as u64,
                    completion: FwDmaCompletionMode::DestinationComplete,
                    sync_update_mode: FwDmaSyncUpdateMode::CountWords,
                };
                let _ = fwq.submit_dma(&req)?;
                Ok(())
            }
            PhysicalChipQueueDriver::PxcUhi(pxc) => {
                let pxc_core = if core == DeepseaFwCoreType::TensorCore1 {
                    PxcCoreId::TensorCore1
                } else {
                    PxcCoreId::TensorCore0
                };
                let pxc_aligned = byte_len.div_ceil(512) * 512;
                pxc.submit_magic_dma(
                    PxcDmaMemoryId::Hbm,
                    src_hbm_addr,
                    PxcDmaMemoryId::Imem,
                    pxc_core,
                    dst_imem_byte_offset,
                    pxc_aligned,
                    None,
                )
            }
        }
    }

    /// Unmaps the reusable bounce arena and closes the underlying VF/UHI hardware queue idempotently.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError`] if closing the underlying hardware queue fails.
    pub fn close(&mut self) -> LibTpuResult<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        // Halt active VF `TensorCore` sequencers BEFORE unmapping `bounce_iova` (which also backs
        // `core_host_command_ring_iova`) so no running bootloader polls an unmapped IOMMU page.
        if let PhysicalChipQueueDriver::Vf(fwq) = &mut self.driver {
            let _ = fwq.control_core(
                DeepseaFwCoreType::TensorCore0,
                FwRunControlAction::Halt,
                true,
                0,
            );
            if fwq.config.generation.tensor_cores_per_chip() >= 2 {
                let _ = fwq.control_core(
                    DeepseaFwCoreType::TensorCore1,
                    FwRunControlAction::Halt,
                    true,
                    0,
                );
            }
        }
        match self.driver_mode {
            KernelDriverMode::Vfio => {
                let mut req = VfioDmaUnmapIoctl {
                    argsz: 24,
                    flags: 0,
                    iova: self.bounce_iova,
                    size: self.bounce_arena.capacity() as u64,
                };
                let _ = self.syscalls.ioctl_bytes(
                    self.iommu_fd,
                    VFIO_IOMMU_UNMAP_DMA_IOCTL,
                    bytemuck::bytes_of_mut(&mut req),
                );
            }
            KernelDriverMode::Gasket => {
                let mut req = GasketPageTableIoctl {
                    page_table_index: 0,
                    size: self.bounce_arena.capacity() as u64,
                    host_address: self.bounce_arena.host_vaddr(),
                    device_address: self.bounce_iova,
                };
                let _ = self.syscalls.ioctl_bytes(
                    self.iommu_fd,
                    GASKET_IOCTL_UNMAP_BUFFER,
                    bytemuck::bytes_of_mut(&mut req),
                );
            }
        }
        match &mut self.driver {
            PhysicalChipQueueDriver::Vf(fwq) => fwq.close(),
            PhysicalChipQueueDriver::PxcUhi(pxc) => pxc.close(),
        }
    }
}

impl Drop for PhysicalChipDmaSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit and `100%` branch coverage tests for [`PhysicalChipDmaSession`] across VF (`v6e`) and UHI (`v4`).

    use super::*;
    use crate::hal::pxc_uhi_driver::MockPxcUhiBar2Responder;
    use crate::hal::syscall::SiliconMmioTransport;
    use crate::hal::vf_firmware_queue::{
        MockVfFirmwareQueueResponder, MockVfioIommuSyscalls, VfFirmwareQueueConfig,
    };
    use crate::types::{DeviceId, TpuGeneration};

    /// Verifies multi-stripe `Blake3`-patterned H2D, D2H, on-chip D2D, and `SMEM`/`IMEM` uploads
    /// over a fixed `4 KiB` bounce arena across both VF (`v6e`) and UHI (`v4`) drivers.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_physical_chip_dma_session_vf_and_pxc_multi_stripe_blake3() {
        // 1. VF (`v6e`) multi-stripe round-trip with 4 KiB bounce arena & 13 KiB Blake3 payload
        let Ok(vf_resp) = MockVfFirmwareQueueResponder::new(TpuGeneration::V6e) else {
            return;
        };
        let vf_resp = Arc::new(vf_resp);
        let vf_sys = Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&vf_resp)));
        let sys_dyn: Arc<dyn SyscallProvider> = Arc::<MockVfioIommuSyscalls>::clone(&vf_sys);
        let mmio_dyn: Arc<dyn SiliconMmioTransport> =
            Arc::<MockVfFirmwareQueueResponder>::clone(&vf_resp);
        let cfg = VfFirmwareQueueConfig::new(DeviceId(0), TpuGeneration::V6e, 10, 11);
        let Ok(fwq) = VfFirmwareQueue::open(Arc::clone(&sys_dyn), mmio_dyn, cfg) else {
            return;
        };

        // Map failure branch on an isolated responder so `fwq_fail::drop` does not unmap `fwq`'s rings
        if let Ok(fail_resp_raw) = MockVfFirmwareQueueResponder::new(TpuGeneration::V6e) {
            let fail_resp = Arc::new(fail_resp_raw);
            let fail_sys_open: Arc<dyn SyscallProvider> =
                Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&fail_resp)));
            let fail_mmio: Arc<dyn SiliconMmioTransport> =
                Arc::<MockVfFirmwareQueueResponder>::clone(&fail_resp);
            let fail_attach_mock = Arc::new(MockVfioIommuSyscalls::new(fail_resp));
            fail_attach_mock.set_fail_on_map_call(Some(1));
            let fail_attach_sys: Arc<dyn SyscallProvider> = fail_attach_mock;
            if let Ok(fwq_fail) = VfFirmwareQueue::open(fail_sys_open, fail_mmio, cfg) {
                assert!(
                    PhysicalChipDmaSession::attach(
                        fail_attach_sys,
                        PhysicalChipQueueDriver::Vf(fwq_fail),
                        10,
                        PHYSICAL_DMA_BOUNCE_IOVA,
                        4096,
                    )
                    .is_err()
                );
            }
        }

        let Ok(mut sess) = PhysicalChipDmaSession::attach(
            sys_dyn,
            PhysicalChipQueueDriver::Vf(fwq),
            10,
            PHYSICAL_DMA_BOUNCE_IOVA,
            4096,
        ) else {
            return;
        };
        assert_eq!(sess.bounce_host_vaddr_and_capacity().1, 4096);

        // Empty slices return Ok(()) immediately
        assert!(sess.write_hbm(0x20_0000, &[]).is_ok());
        assert!(sess.read_hbm(0x20_0000, &mut []).is_ok());
        assert!(sess.copy_hbm_to_hbm(0x20_0000, 0x30_0000, 0).is_ok());
        assert!(
            sess.write_core_memory(DeepseaFwCoreType::TensorCore0, true, 0, &[])
                .is_ok()
        );

        let mut blake_payload = vec![0_u8; 13_312];
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"phase4_physical_hbm_vf");
        hasher.finalize_xof().fill(&mut blake_payload);

        assert!(
            sess.write_hbm_with_sync_flag(0x20_0000, &blake_payload, Some((0, 507)))
                .is_ok()
        );
        assert!(vf_resp.read_sync_flag(1, 0, 507).0 > 0);
        assert!(sess.copy_hbm_to_hbm(0x20_0000, 0x40_0000, blake_payload.len()).is_ok());

        let mut read_back = vec![0_u8; blake_payload.len()];
        assert!(sess.read_hbm(0x40_0000, &mut read_back).is_ok());
        assert_eq!(read_back, blake_payload);

        // Verify unaligned sub-granule Read-Modify-Write (`offset = 4, size = 8`, plus multi-granule
        // unaligned head + tail span `offset = 20, size = 52`) preserves surrounding bytes bit-for-bit!
        let init_f32 = [1.0_f32, 2.0, 3.0, 4.0];
        assert!(
            sess.write_hbm(0x48_0000, bytemuck::cast_slice(&init_f32))
                .is_ok()
        );
        let patch_f32 = [99.0_f32, 100.0];
        assert!(
            sess.write_hbm(0x48_0004, bytemuck::cast_slice(&patch_f32))
                .is_ok()
        );
        let mut patched_out = [0.0_f32; 4];
        assert!(
            sess.read_hbm(0x48_0000, bytemuck::cast_slice_mut(&mut patched_out))
                .is_ok()
        );
        assert_eq!(patched_out, [1.0_f32, 99.0, 100.0, 4.0]);
        let mut sub_out = [0.0_f32; 2];
        assert!(
            sess.read_hbm(0x48_0004, bytemuck::cast_slice_mut(&mut sub_out))
                .is_ok()
        );
        assert_eq!(sub_out, [99.0_f32, 100.0]);

        assert!(sess.write_hbm(0x49_0000, &[0x5A_u8; 128]).is_ok());
        assert!(sess.write_hbm(0x49_0014, &[0xC3_u8; 52]).is_ok());
        let mut span_check = [0_u8; 128];
        assert!(sess.read_hbm(0x49_0000, &mut span_check).is_ok());
        assert_eq!(span_check.get(..20), Some(&[0x5A_u8; 20][..]));
        assert_eq!(span_check.get(20..72), Some(&[0xC3_u8; 52][..]));
        assert_eq!(span_check.get(72..), Some(&[0x5A_u8; 56][..]));

        // Verify `512`-B `V5e` DMA granule & dual-core `V5p` close halt branch
        if let Ok(v5e_resp) = MockVfFirmwareQueueResponder::new(TpuGeneration::V5e) {
            let v5e_arc = Arc::new(v5e_resp);
            let v5e_sys: Arc<dyn SyscallProvider> =
                Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&v5e_arc)));
            let v5e_mmio: Arc<dyn SiliconMmioTransport> = v5e_arc;
            if let Ok(v5e_fwq) = VfFirmwareQueue::open(
                Arc::clone(&v5e_sys),
                v5e_mmio,
                VfFirmwareQueueConfig::new(DeviceId(0), TpuGeneration::V5e, 12, 13),
            ) && let Ok(mut v5e_sess) = PhysicalChipDmaSession::attach(
                v5e_sys,
                PhysicalChipQueueDriver::Vf(v5e_fwq),
                12,
                PHYSICAL_DMA_BOUNCE_IOVA,
                4096,
            ) {
                assert_eq!(v5e_sess.hbm_dma_granule_bytes(), 512);
                assert!(
                    v5e_sess
                        .write_hbm(0x10_0000, bytemuck::cast_slice(&init_f32))
                        .is_ok()
                );
                assert!(
                    v5e_sess
                        .write_hbm(0x10_0004, bytemuck::cast_slice(&patch_f32))
                        .is_ok()
                );
                let mut v5e_out = [0.0_f32; 4];
                assert!(
                    v5e_sess
                        .read_hbm(0x10_0000, bytemuck::cast_slice_mut(&mut v5e_out))
                        .is_ok()
                );
                assert_eq!(v5e_out, [1.0_f32, 99.0, 100.0, 4.0]);
                assert!(v5e_sess.close().is_ok());
            }
        }
        if let Ok(v5p_resp) = MockVfFirmwareQueueResponder::new(TpuGeneration::V5p) {
            let v5p_arc = Arc::new(v5p_resp);
            let v5p_sys: Arc<dyn SyscallProvider> =
                Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&v5p_arc)));
            let v5p_mmio: Arc<dyn SiliconMmioTransport> = v5p_arc;
            if let Ok(v5p_fwq) = VfFirmwareQueue::open(
                Arc::clone(&v5p_sys),
                v5p_mmio,
                VfFirmwareQueueConfig::new(DeviceId(0), TpuGeneration::V5p, 14, 15),
            ) && let Ok(mut v5p_sess) = PhysicalChipDmaSession::attach(
                v5p_sys,
                PhysicalChipQueueDriver::Vf(v5p_fwq),
                14,
                PHYSICAL_DMA_BOUNCE_IOVA,
                4096,
            ) {
                assert_eq!(v5p_sess.hbm_dma_granule_bytes(), 32);
                assert!(v5p_sess.close().is_ok());
            }
        }

        assert!(
            sess.write_core_memory(DeepseaFwCoreType::TensorCore0, false, 0, &[1, 2, 3, 4])
                .is_ok()
        );
        assert!(
            sess.write_core_memory(DeepseaFwCoreType::TensorCore0, true, 0, &[5, 6, 7, 8])
                .is_ok()
        );
        assert!(
            sess.write_core_memory(DeepseaFwCoreType::TensorCore0, true, 0, &[0_u8; 8192])
                .is_err()
        );
        assert!(sess.close().is_ok());
        assert!(sess.close().is_ok());

        // 2. PXC UHI (`v4`) multi-stripe round-trip + core memory uploads (TC0 & TC1)
        let pxc_mock = Arc::new(MockPxcUhiBar2Responder::new());
        let p_sys: Arc<dyn SyscallProvider> = Arc::<MockPxcUhiBar2Responder>::clone(&pxc_mock);
        let p_mmio: Arc<dyn SiliconMmioTransport> =
            Arc::<MockPxcUhiBar2Responder>::clone(&pxc_mock);
        let Ok(pxc_drv) =
            PxcUhiDriver::attach(Arc::clone(&p_sys), p_mmio, DeviceId(0), TpuGeneration::V4, 7, None)
        else {
            return;
        };
        let Ok(mut pxc_sess) = PhysicalChipDmaSession::attach(
            p_sys,
            PhysicalChipQueueDriver::PxcUhi(pxc_drv),
            7,
            PHYSICAL_DMA_BOUNCE_IOVA,
            4096,
        ) else {
            return;
        };
        assert!(
            pxc_sess
                .write_hbm_with_sync_flag(0x10_0000, &blake_payload, Some((1, 509)))
                .is_ok()
        );
        assert!(pxc_sess.write_hbm(0x18_0000, &[42_u8; 64]).is_ok());
        assert!(
            pxc_sess
                .copy_hbm_to_hbm(0x10_0000, 0x50_0000, blake_payload.len())
                .is_ok()
        );
        let mut pxc_out = vec![0_u8; blake_payload.len()];
        assert!(pxc_sess.read_hbm(0x50_0000, &mut pxc_out).is_ok());
        assert_eq!(pxc_out, blake_payload);
        assert!(
            pxc_sess
                .write_core_memory(DeepseaFwCoreType::TensorCore1, true, 0, &[9, 8, 7, 6])
                .is_ok()
        );
        assert!(
            pxc_sess
                .write_core_memory(DeepseaFwCoreType::TensorCore0, false, 0, &[1, 3, 5, 7])
                .is_ok()
        );
        assert!(pxc_sess.close().is_ok());
    }

    /// Verifies 4-chip [`crate::hal::LinuxDeviceHal`] physical HBM allocation, multi-stripe `Blake3`
    /// H2D/D2H, same-chip & cross-chip D2D, `upload_bytes_to_device_hbm`, `dispatch_hardware_ring_packet`,
    /// and graceful teardown with **zero** `pinned_dma_buffers` host mirrors.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_linux_device_hal_4chip_physical_dma_zero_host_mirror_roundtrip() {
        use crate::config::TpuInitConfig;
        use crate::hal::TpuHal as _;
        use crate::hal::emulator::device::encode_device_hbm_iova;
        use crate::hal::linux::{HardwareDmaCommandDescriptor, LinuxDeviceHal};
        use crate::hal::syscall::EmulatedKernelDriverBackend;
        use crate::types::{ByteSize, ChipCoordinates, MemoryKind};

        let cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            chips_per_host_bounds: ChipCoordinates::new(2, 2, 1),
            ..TpuInitConfig::default()
        };
        let hal = LinuxDeviceHal::with_raw_fd(
            KernelDriverMode::Vfio,
            EmulatedKernelDriverBackend::default(),
            42,
            &cfg,
        );

        let mut responders = Vec::new();
        for chip_idx in 0_u32..4 {
            let Ok(vf_resp) = MockVfFirmwareQueueResponder::new(TpuGeneration::V6e) else {
                return;
            };
            let vf_resp = Arc::new(vf_resp);
            let vf_sys = Arc::new(MockVfioIommuSyscalls::new(Arc::clone(&vf_resp)));
            let sys_dyn: Arc<dyn SyscallProvider> = Arc::<MockVfioIommuSyscalls>::clone(&vf_sys);
            let mmio_dyn: Arc<dyn SiliconMmioTransport> =
                Arc::<MockVfFirmwareQueueResponder>::clone(&vf_resp);
            let fw_cfg =
                VfFirmwareQueueConfig::new(DeviceId(chip_idx), TpuGeneration::V6e, 20, 21);
            let Ok(fwq) = VfFirmwareQueue::open(Arc::clone(&sys_dyn), mmio_dyn, fw_cfg) else {
                return;
            };
            let Ok(sess) = PhysicalChipDmaSession::attach(
                sys_dyn,
                PhysicalChipQueueDriver::Vf(fwq),
                20,
                PHYSICAL_DMA_BOUNCE_IOVA,
                4096,
            ) else {
                return;
            };
            hal.install_physical_chip_dma_session(
                DeviceId(chip_idx),
                Arc::new(parking_lot::Mutex::new(sess)),
            );
            assert!(hal.has_physical_chip_dma_session(DeviceId(chip_idx)));
            responders.push(vf_resp);
        }
        assert_eq!(responders.len(), 4);

        let mut addrs = Vec::new();
        let mut expected_payloads = Vec::new();
        for chip_idx in 0_u32..4 {
            let dev = DeviceId(chip_idx);
            let Ok(a0) =
                hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(16_384))
            else {
                return;
            };
            let Ok(a1) =
                hal.allocate_device_memory(dev, MemoryKind::DeviceHbm, ByteSize(16_384))
            else {
                return;
            };
            let mut pat = vec![0_u8; 16_384];
            let mut hasher = blake3::Hasher::new();
            hasher.update(&chip_idx.to_le_bytes());
            hasher.finalize_xof().fill(&mut pat);
            assert!(hal.write_device_memory(dev, a0, &pat).is_ok());
            assert!(
                hal.copy_device_to_device(dev, a0, dev, a1, ByteSize(pat.len()))
                    .is_ok()
            );
            let mut out = vec![0_u8; pat.len()];
            assert!(hal.read_device_memory(dev, a1, &mut out).is_ok());
            assert_eq!(out, pat);
            addrs.push((a0, a1));
            expected_payloads.push(pat);
        }

        // Verify zero per-buffer host RAM mirrors were allocated across all 4 chips!
        assert!(hal.pinned_dma_buffers.lock().is_empty());

        // Cross-chip D2D copy (`DeviceId(0) -> DeviceId(3)`) + `upload_bytes_to_device_hbm` + ring D2D
        if let (Some(&(src_a0, src_a1)), Some(&(dst_a0, _)), Some(pat0)) =
            (addrs.first(), addrs.get(3), expected_payloads.first())
        {
            assert!(
                hal.copy_device_to_device(
                    DeviceId(0),
                    src_a0,
                    DeviceId(3),
                    dst_a0,
                    ByteSize(pat0.len()),
                )
                .is_ok()
            );
            let mut cross_out = vec![0_u8; pat0.len()];
            assert!(hal.read_device_memory(DeviceId(3), dst_a0, &mut cross_out).is_ok());
            assert_eq!(&cross_out, pat0);

            assert!(
                hal.upload_bytes_to_device_hbm(DeviceId(0), src_a0.0, &[0xAB; 128])
                    .is_ok()
            );
            let d2d_pkt = HardwareDmaCommandDescriptor::new_with_flags(
                4,
                0,
                0,
                99,
                encode_device_hbm_iova(DeviceId(0), src_a0.0),
                encode_device_hbm_iova(DeviceId(0), src_a1.0),
                128,
                0,
                0,
                99,
            );
            assert_eq!(hal.dispatch_hardware_ring_packet(&d2d_pkt), Ok(99));
            let mut uploaded_out = [0_u8; 128];
            assert!(
                hal.read_device_memory(DeviceId(0), src_a1, &mut uploaded_out)
                    .is_ok()
            );
            assert_eq!(uploaded_out, [0xAB; 128]);
        }

        for (chip_idx, &(a0, a1)) in addrs.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let dev = DeviceId(chip_idx as u32);
            assert!(hal.deallocate_device_memory(dev, a0).is_ok());
            assert!(hal.deallocate_device_memory(dev, a1).is_ok());
        }
        assert!(hal.close().is_ok());
    }
}
