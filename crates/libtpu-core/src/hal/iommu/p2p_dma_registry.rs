//! [`P2pDmaBufStreamPort`] and multi-queue NUMA `io_uring` `O_DIRECT` BAR2 P2P streaming.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Parameters describing an `NVMe` Safetensors / Orbax checkpoint file-slice P2P ingest request
/// (`P2pFileStreamRequest`).
#[derive(Debug, Clone)]
pub struct P2pFileStreamRequest<'a> {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Source Safetensors / Orbax checkpoint filesystem path.
    pub file_path: &'a std::path::Path,
    /// Byte offset inside `file_path` (`4 KiB`-aligned for `O_DIRECT` P2P; arbitrary for NUMA fallback).
    pub file_offset_bytes: u64,
    /// Number of payload bytes to stream into BAR2 HBM.
    pub transfer_bytes: usize,
    /// Root `sysfs` path inspected for `PCIe` `ACS` / root-port distance (`"/sys"`).
    pub sysfs_root: &'a std::path::Path,
    /// Source `NVMe` or `NIC` `PCIe` BDF (`"0000:81:00.0"`).
    pub peer_bdf: &'a str,
    /// Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
    pub tpu_bdf: &'a str,
    /// Host NUMA socket index bound to `device_id` (`>= 0` for `StrictBindChipNode`).
    pub numa_node: i32,
    /// Target `io_uring` fixed-buffer ring slot (`IoUringFixedBufferSlot`).
    pub fixed_buffer_slot: IoUringFixedBufferSlot,
    /// When `true`, returns [`LibTpuError::P2pDmaBufTransferError`] instead of falling back to `HugepageStagingPool`.
    pub strict_p2p: bool,
}

/// Telemetry summary produced by [`P2pDmaBufStreamPort::stream_nvme_file_slice_to_bar2`]
/// (`P2pTransferReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pTransferReport {
    /// Total payload bytes delivered to BAR2 / HBM.
    pub bytes_transferred: usize,
    /// Number of `<= 4 MiB` `io_uring` or double-buffered hugepage stripes issued.
    pub stripes_issued: u32,
    /// Classified `PCIe` root-port / `ACS` peer-to-peer topology distance.
    pub distance_class: PcieP2pDistanceClass,
    /// `true` when zero-CPU-copy `dma-buf` + `io_uring` `IORING_OP_READ_FIXED` executed directly.
    pub used_zero_copy_p2p: bool,
    /// `true` when transparent chip-local NUMA `HugepageStagingPool` bounce fallback was used.
    pub used_numa_hugepage_fallback: bool,
    /// Exported BAR2 [`DmaBufFd`] when zero-copy P2P was active.
    pub exported_dmabuf_fd: Option<DmaBufFd>,
    /// Active `/dev/accel*` / VFIO BAR VMA count on the target chip (`strictly <= 2`).
    pub bar_vmas_on_chip: u32,
}

/// Dependency-injected port for zero-CPU-copy Linux `dma-buf` (`VFIO_DEVICE_FEATURE_DMA_BUF` & `GASKET_IOCTL_MAP_DMABUF`) BAR2 export and async `io_uring` `O_DIRECT`
///
/// `NVMe`-to-BAR2 streaming (`P2pDmaBufStreamPort`).
pub trait P2pDmaBufStreamPort {
    /// Exports `(subrange_offset, subrange_size)` of `device_id`'s persistent pinned BAR2 aperture via `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`/`v5p`/`v6e`) or attaches an
    ///
    /// external `DmaBufFd` via `GASKET_IOCTL_MAP_DMABUF` (`v4`), creating **zero** additional BAR VMAs (`<= 2` per chip).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] issuing `VFIO_DEVICE_FEATURE` or `GASKET_IOCTL_MAP_DMABUF`.
    /// * `peer_registry` - [`DmaBufPeerRegistry`] recording the exported/attached `DmaBufFd`.
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `subrange_offset` - Sub-range byte offset within the pinned BAR2 window.
    /// * `subrange_size` - Sub-range byte size (`> 0`).
    /// * `external_gasket_dmabuf` - Optional external [`DmaBufFd`] to attach in `v4` `Gasket` mode.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `device_id` has no pinned BAR2 window,
    /// `(subrange_offset, subrange_size)` exceeds the pinned window capacity, or the kernel `ioctl` fails.
    fn export_bar2_subrange_dmabuf(
        &mut self,
        syscalls: &dyn SyscallProvider,
        peer_registry: &mut DmaBufPeerRegistry,
        device_id: DeviceId,
        subrange_offset: Bar2PinnedApertureOffset,
        subrange_size: ByteSize,
        external_gasket_dmabuf: Option<DmaBufFd>,
    ) -> LibTpuResult<DmaBufFd>;

    /// Classifies `(peer_bdf, tpu_bdf)` under `sysfs_root` into [`PcieP2pDistanceClass`].
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] querying `sysfs` `PCIe` topology and `ACS` capability bits.
    /// * `sysfs_root` - Root `sysfs` directory (`"/sys"`).
    /// * `peer_bdf` - Source `NVMe` or `NIC` `PCIe` BDF.
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF.
    fn classify_pcie_p2p_distance(
        &self,
        syscalls: &dyn SyscallProvider,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
    ) -> PcieP2pDistanceClass;

    /// Streams `[req.file_offset_bytes .. +req.transfer_bytes)` from `req.file_path` into BAR2 HBM using `4 MiB`-striped `io_uring` `O_DIRECT` `IORING_OP_READ_FIXED` over the
    ///
    /// pinned BAR2 `dma-buf` window, falling back transparently to chip-local NUMA-bound double-buffered [`HugepageStagingPool`] stripes unless `req.strict_p2p` is `true`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] issuing `VFIO_DEVICE_FEATURE_DMA_BUF` and `io_uring` fixed reads.
    /// * `staging_pool` - Chip-local [`HugepageStagingPool`] used for transparent NUMA bounce fallback.
    /// * `peer_registry` - [`DmaBufPeerRegistry`] tracking active BAR2 `dma-buf` descriptors.
    /// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `file_path` is unreadable/truncated or if
    /// `req.strict_p2p` is `true` and direct P2P cannot be satisfied.
    fn stream_nvme_file_slice_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        peer_registry: &mut DmaBufPeerRegistry,
        req: &P2pFileStreamRequest<'_>,
    ) -> LibTpuResult<(Vec<u8>, P2pTransferReport)>;

    /// Validates Linux `>= 6.2` `ACS`-cleared `PCIe` switch P2PDMA, `NVMe` CMB BAR reachability,
    /// and `RDMA` `ibv_reg_dmabuf_mr` peer capability between `(peer_bdf, tpu_bdf)`.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (`"/sys"`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF (`"0000:81:00.0"`).
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF (`"0000:82:00.0"`).
    /// * `strict_bare_metal_p2p` - When `true`, returns [`LibTpuError::PcieAcsP2pTopologyError`]
    ///   if an upstream bridge enforces blocking `ACS` redirect/translation bits.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PcieAcsP2pTopologyError`] when `strict_bare_metal_p2p` is `true` and
    /// direct `PCIe` peer-to-BAR2 switch routing is blocked.
    fn validate_bare_metal_acs_p2p_topology(
        &self,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
        strict_bare_metal_p2p: bool,
    ) -> LibTpuResult<PcieAcsP2pTopologyReport> {
        PciDeviceEnumerator::validate_acs_p2p_switch_topology(
            sysfs_root,
            peer_bdf,
            tpu_bdf,
            strict_bare_metal_p2p,
        )
    }

    /// Validates Linux `>= 6.2` `ACS`-cleared `PCIe` Gen4 (`31.5 GB/s` x16) / Gen5 (`63.0 GB/s` x16)
    /// bare-metal switch link speed, negotiated lane width, and direct BAR2 P2PDMA reachability.
    ///
    /// # Arguments
    ///
    /// * `sysfs_root` - Root `sysfs` path (`"/sys"`).
    /// * `peer_bdf` - Source `NVMe` or `RDMA` NIC `PCIe` BDF.
    /// * `tpu_bdf` - Target Cloud TPU `PCIe` BDF.
    /// * `min_gen` - Minimum required [`crate::types::PcieLinkSpeedGen`] (`Gen4_16GT` or `Gen5_32GT`).
    /// * `min_width` - Minimum required negotiated lane width (`16` for x16 line rate).
    /// * `require_p2p_dmabuf` - When `true`, returns [`LibTpuError::BareMetalPcieSwitchP2pError`]
    ///   on `ACS`-isolated bridges or under-trained `PCIe` links.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::BareMetalPcieSwitchP2pError`] when `require_p2p_dmabuf` is `true`
    /// and direct `PCIe` switch P2PDMA or `(min_gen, min_width)` cannot be satisfied.
    fn validate_bare_metal_gen4_gen5_p2p_link(
        &self,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
        min_gen: crate::types::PcieLinkSpeedGen,
        min_width: u8,
        require_p2p_dmabuf: bool,
    ) -> LibTpuResult<libtpu_hal::pci::BareMetalPcieSwitchLinkReport> {
        PciDeviceEnumerator::validate_bare_metal_gen4_gen5_switch_p2p(
            sysfs_root,
            peer_bdf,
            tpu_bdf,
            min_gen,
            min_width,
            require_p2p_dmabuf,
        )
    }

    /// Drives zero-CPU-copy `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`–`v7x`) and `GASKET_IOCTL_MAP_DMABUF` (`v4`) peer-to-BAR2 DMA across `4 MiB`–`32 MiB` pipelined BAR2 windows
    ///
    /// without creating additional `/proc/self/maps` BAR VMAs (`<= 2` per chip).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] issuing `VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF`.
    /// * `staging_pool` - Chip-local [`HugepageStagingPool`] used when `req.strict_p2p == false`.
    /// * `peer_registry` - [`DmaBufPeerRegistry`] recording BAR2 `dma-buf` peer bindings.
    /// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
    /// * `pipelined_window_bytes` - Requested BAR2 `dma-buf` window size (`4 MiB`..=`32 MiB`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PcieAcsP2pTopologyError`] when `req.strict_p2p == true` on an
    /// `ACS`-isolated root complex, or [`LibTpuError::P2pDmaBufTransferError`] on I/O failure.
    fn stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        peer_registry: &mut DmaBufPeerRegistry,
        req: &P2pFileStreamRequest<'_>,
        pipelined_window_bytes: usize,
    ) -> LibTpuResult<(Vec<u8>, P2pTransferReport, PcieAcsP2pTopologyReport)>;

    /// Streams `[req.file_offset_bytes .. +req.transfer_bytes)` across `2`–`4` chip-local NUMA-bound (`StrictBindChipNode`) `io_uring` instances (`IoUringQueueDepth(64)`) with
    ///
    /// negotiated `NvmeIoPoll` / `KernelSqPoll` / `InterruptDriven` completion polling and double-buffered `2 MiB` BAR2 hugepage `IORING_REGISTER_BUFFERS` overlap.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] negotiating `io_uring` poll mode and fixed-buffer reads.
    /// * `staging_pool` - Chip-local [`HugepageStagingPool`] backing pinned `2 MiB` hugepage slots.
    /// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
    /// * `cfg` - [`MultiQueueIoUringConfig`] ring count, queue depth, and poll mode parameters.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if queue depth validation, fixed-buffer registration, or file I/O fails.
    fn stream_multi_queue_numa_io_uring_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        req: &P2pFileStreamRequest<'_>,
        cfg: &MultiQueueIoUringConfig,
    ) -> LibTpuResult<(Vec<u8>, MultiQueueIoUringReport)>;
}

/// Reads `[file_offset_bytes .. +transfer_bytes)` from `file_path` via double-buffered chip-local NUMA-bound (`NumaMemoryPolicyKind::StrictBindChipNode`) `4 MiB`
///
/// [`HugepageStagingPool`] stripes.
///
/// # Arguments
///
/// * `syscalls` - [`SyscallProvider`] issuing `SYS_mbind` (`StrictBindChipNode`).
/// * `staging_pool` - Chip-local [`HugepageStagingPool`].
/// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
/// * `distance_label` - Static distance diagnostic label for error reporting.
#[allow(clippy::too_many_lines)]
pub(super) fn stream_file_via_numa_hugepage_staging_fallback(
    syscalls: &dyn SyscallProvider,
    staging_pool: &mut HugepageStagingPool,
    req: &P2pFileStreamRequest<'_>,
    distance_label: &'static str,
) -> LibTpuResult<(Vec<u8>, u32)> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    if req.transfer_bytes == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut file = std::fs::File::open(req.file_path).map_err(|err| {
        LibTpuError::p2p_dmabuf_transfer_error(
            req.device_id.0,
            -1,
            req.file_offset_bytes,
            req.transfer_bytes,
            distance_label,
            err.raw_os_error(),
            format!(
                "Failed to open checkpoint '{}' for NUMA hugepage staging: {err}",
                req.file_path.display()
            ),
        )
    })?;
    file.seek(SeekFrom::Start(req.file_offset_bytes))
        .map_err(|err| {
            LibTpuError::p2p_dmabuf_transfer_error(
                req.device_id.0,
                -1,
                req.file_offset_bytes,
                req.transfer_bytes,
                distance_label,
                err.raw_os_error(),
                format!(
                    "Failed to seek checkpoint '{}' to {:#x}: {err}",
                    req.file_path.display(),
                    req.file_offset_bytes
                ),
            )
        })?;

    let stripe_cap = req.transfer_bytes.clamp(4096, IO_URING_P2P_STRIPE_BYTES);
    let slot_even_iova = DeviceAddress(0xF000_0000);
    let slot_odd_iova = DeviceAddress(0xF040_0000);
    let reg_even = staging_pool.register_buffer_numa_bound(
        req.device_id,
        slot_even_iova,
        stripe_cap,
        req.numa_node,
        syscalls,
    );
    let _ = reg_even?;
    let reg_odd = staging_pool.register_buffer_numa_bound(
        req.device_id,
        slot_odd_iova,
        stripe_cap,
        req.numa_node,
        syscalls,
    );
    let _ = reg_odd?;

    let mut out = vec![0_u8; req.transfer_bytes];
    let mut temp_stripe = vec![0_u8; stripe_cap];
    let mut cursor = 0_usize;
    let mut stripes = 0_u32;
    let mut read_err: Option<LibTpuError> = None;

    while cursor < req.transfer_bytes {
        let chunk_len = (req.transfer_bytes - cursor).min(stripe_cap);
        let slot_iova = if (stripes & 1) == 0 {
            slot_even_iova
        } else {
            slot_odd_iova
        };
        let buf_slice = temp_stripe.get_mut(..chunk_len).unwrap_or(&mut []);
        if let Err(err) = file.read_exact(buf_slice) {
            read_err = Some(LibTpuError::p2p_dmabuf_transfer_error(
                req.device_id.0,
                -1,
                req.file_offset_bytes.saturating_add(cursor as u64),
                req.transfer_bytes,
                distance_label,
                err.raw_os_error(),
                format!(
                    "Short or failed checkpoint read from '{}': {err}",
                    req.file_path.display()
                ),
            ));
            break;
        }
        let _ = staging_pool.write_staging(req.device_id, slot_iova, 0, buf_slice)?;
        let dst_sub = out.get_mut(cursor..cursor + chunk_len).unwrap_or(&mut []);
        staging_pool.read_staging(req.device_id, slot_iova, 0, dst_sub)?;
        cursor += chunk_len;
        stripes = stripes.saturating_add(1);
    }

    let _ = staging_pool.unregister_buffer(req.device_id, slot_even_iova);
    let _ = staging_pool.unregister_buffer(req.device_id, slot_odd_iova);

    if let Some(err) = read_err {
        return Err(err);
    }
    Ok((out, stripes))
}

/// Maps [`PcieP2pDistanceClass`] to a static diagnostic string for [`LibTpuError::P2pDmaBufTransferError`].
///
/// # Arguments
///
/// * `cls` - Classified [`PcieP2pDistanceClass`].
#[must_use]
pub const fn p2p_distance_class_label(cls: PcieP2pDistanceClass) -> &'static str {
    match cls {
        PcieP2pDistanceClass::SamePciSwitchAcsCleared => "SamePciSwitchAcsCleared",
        PcieP2pDistanceClass::SameRootComplexPeer => "SameRootComplexPeer",
        PcieP2pDistanceClass::CrossSocketHostBounceRequired => "CrossSocketHostBounceRequired",
    }
}

impl P2pDmaBufStreamPort for VfioBar2ApertureRegistry {
    #[allow(clippy::too_many_lines)]
    fn export_bar2_subrange_dmabuf(
        &mut self,
        syscalls: &dyn SyscallProvider,
        peer_registry: &mut DmaBufPeerRegistry,
        device_id: DeviceId,
        subrange_offset: Bar2PinnedApertureOffset,
        subrange_size: ByteSize,
        external_gasket_dmabuf: Option<DmaBufFd>,
    ) -> LibTpuResult<DmaBufFd> {
        if subrange_size.0 == 0 {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                device_id.0,
                -1,
                subrange_offset.0,
                0,
                "ZeroLengthSubrange",
                Some(22),
                String::from("BAR2 dma-buf export subrange_size must be greater than zero"),
            ));
        }
        let Some(win) = self.windows.get(&device_id) else {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                device_id.0,
                -1,
                subrange_offset.0,
                subrange_size.0,
                "UnpinnedBar2Aperture",
                Some(19),
                format!("Device {device_id} has no persistent pinned BAR2 hugepage window"),
            ));
        };
        let win_start = win.bar2_offset.0;
        let win_end = win_start.saturating_add(win.staging_buffer.capacity() as u64);
        let req_end = subrange_offset.0.saturating_add(subrange_size.0 as u64);
        if subrange_offset.0 < win_start || req_end > win_end {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                device_id.0,
                -1,
                subrange_offset.0,
                subrange_size.0,
                "SubrangeOutOfBounds",
                Some(22),
                format!(
                    "Requested BAR2 subrange [{:#x}..{req_end:#x}) falls outside pinned window [{win_start:#x}..{win_end:#x})",
                    subrange_offset.0
                ),
            ));
        }
        let rel_off = subrange_offset.0 - win_start;
        let sub_iova = DeviceAddress(win.base_iova.0.saturating_add(rel_off));
        let dmabuf_fd = match win.driver_mode {
            KernelDriverMode::Vfio => syscalls
                .export_vfio_bar2_dmabuf(win.target_fd, subrange_offset, subrange_size)
                .map_err(|err| {
                    LibTpuError::p2p_dmabuf_transfer_error(
                        device_id.0,
                        -1,
                        subrange_offset.0,
                        subrange_size.0,
                        "VfioDeviceFeatureDmaBuf",
                        extract_bar2_pin_errno(&err),
                        format!("VFIO_DEVICE_FEATURE_DMA_BUF export failed: {err}"),
                    )
                })?,
            KernelDriverMode::Gasket => {
                let fd = external_gasket_dmabuf
                    .unwrap_or_else(|| DmaBufFd(72 + i32::try_from(device_id.0).unwrap_or(0)));
                syscalls
                    .attach_gasket_bar2_dmabuf(win.target_fd, fd, sub_iova)
                    .map_err(|err| {
                        LibTpuError::p2p_dmabuf_transfer_error(
                            device_id.0,
                            fd.as_raw_fd(),
                            subrange_offset.0,
                            subrange_size.0,
                            "GasketMapDmaBuf",
                            extract_bar2_pin_errno(&err),
                            format!("GASKET_IOCTL_MAP_DMABUF peer attach failed: {err}"),
                        )
                    })?;
                fd
            }
        };
        peer_registry.insert_with_flags(
            DmaBufPeerRecord {
                dmabuf_fd: dmabuf_fd.as_raw_fd(),
                device_id,
                device_iova: sub_iova,
                size_bytes: subrange_size.0 as u64,
                is_exported: win.driver_mode == KernelDriverMode::Vfio,
            },
            DmaBufPeerAttachmentFlags::BAR2_EXPORT
                | DmaBufPeerAttachmentFlags::NVME_P2P_READ
                | DmaBufPeerAttachmentFlags::IOMMU_COHERENT,
        );
        Ok(dmabuf_fd)
    }

    fn classify_pcie_p2p_distance(
        &self,
        syscalls: &dyn SyscallProvider,
        sysfs_root: &std::path::Path,
        peer_bdf: &str,
        tpu_bdf: &str,
    ) -> PcieP2pDistanceClass {
        syscalls.probe_sysfs_pci_p2p_topology(sysfs_root, peer_bdf, tpu_bdf)
    }

    #[allow(clippy::too_many_lines)]
    fn stream_nvme_file_slice_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        peer_registry: &mut DmaBufPeerRegistry,
        req: &P2pFileStreamRequest<'_>,
    ) -> LibTpuResult<(Vec<u8>, P2pTransferReport)> {
        let distance =
            self.classify_pcie_p2p_distance(syscalls, req.sysfs_root, req.peer_bdf, req.tpu_bdf);
        let dist_label = p2p_distance_class_label(distance);
        let chip_vmas = self
            .bar_vmas_per_chip
            .get(&req.device_id)
            .copied()
            .unwrap_or(0);

        if req.transfer_bytes == 0 {
            return Ok((
                Vec::new(),
                P2pTransferReport {
                    bytes_transferred: 0,
                    stripes_issued: 0,
                    distance_class: distance,
                    used_zero_copy_p2p: distance
                        != PcieP2pDistanceClass::CrossSocketHostBounceRequired,
                    used_numa_hugepage_fallback: false,
                    exported_dmabuf_fd: None,
                    bar_vmas_on_chip: chip_vmas,
                },
            ));
        }

        let aligned_block = NvmeDirectBlockOffset::new_block_aligned(req.file_offset_bytes).ok();
        let win_meta = self.windows.get(&req.device_id).and_then(|w| {
            w.flags.contains(VfioDmaMapFlags::WRITE).then_some((
                w.bar2_offset,
                w.staging_buffer.host_vaddr(),
                w.staging_buffer.capacity(),
            ))
        });

        let p2p_failure_reason = if distance == PcieP2pDistanceClass::CrossSocketHostBounceRequired
        {
            String::from(
                "PCIe ACS redirect or cross-socket topology requires host NUMA staging bounce",
            )
        } else if let Some(base_blk) = aligned_block {
            if let Some((win_off, win_vaddr, win_cap)) = win_meta {
                let export_len = ByteSize(req.transfer_bytes.min(win_cap).max(4096).min(win_cap));
                match self.export_bar2_subrange_dmabuf(
                    syscalls,
                    peer_registry,
                    req.device_id,
                    win_off,
                    export_len,
                    None,
                ) {
                    Ok(dmabuf_fd) => {
                        let stripe_cap = win_cap.clamp(4096, IO_URING_P2P_STRIPE_BYTES);
                        match syscalls.register_io_uring_fixed_buffer(
                            req.fixed_buffer_slot,
                            win_vaddr,
                            stripe_cap,
                        ) {
                            Ok(()) => {
                                let mut payload = vec![0_u8; req.transfer_bytes];
                                let mut cursor = 0_usize;
                                let mut stripes = 0_u32;
                                let mut stripe_err: Option<String> = None;
                                while cursor < req.transfer_bytes {
                                    let chunk = (req.transfer_bytes - cursor).min(stripe_cap);
                                    let blk_off = NvmeDirectBlockOffset(
                                        base_blk.0.saturating_add(cursor as u64),
                                    );
                                    let dst_window = self
                                        .windows
                                        .get_mut(&req.device_id)
                                        .and_then(|w| {
                                            w.staging_buffer.as_mut_slice().get_mut(..chunk)
                                        })
                                        .unwrap_or(&mut []);
                                    match syscalls.io_uring_read_fixed_direct(
                                        req.file_path,
                                        req.fixed_buffer_slot,
                                        blk_off,
                                        dst_window,
                                    ) {
                                        Ok(read_n) if read_n == chunk => {
                                            let out_sub = payload
                                                .get_mut(cursor..cursor + chunk)
                                                .unwrap_or(&mut []);
                                            vm::copy_bytes_parallel_fast(dst_window, out_sub);
                                            cursor += chunk;
                                            stripes = stripes.saturating_add(1);
                                        }
                                        Ok(short_n) => {
                                            stripe_err = Some(format!(
                                                "Short io_uring O_DIRECT read ({short_n} < {chunk} bytes)"
                                            ));
                                            break;
                                        }
                                        Err(err) => {
                                            stripe_err =
                                                Some(format!("io_uring O_DIRECT failed: {err}"));
                                            break;
                                        }
                                    }
                                }
                                if let Some(reason) = stripe_err {
                                    reason
                                } else {
                                    self.stats.direct_p2p_transfers =
                                        self.stats.direct_p2p_transfers.saturating_add(1);
                                    self.stats.direct_p2p_bytes = self
                                        .stats
                                        .direct_p2p_bytes
                                        .saturating_add(req.transfer_bytes as u64);
                                    global_shared_runtime_state()
                                        .record_vfio_bar2_pinning_stats(self.stats);
                                    let post_vmas = self
                                        .bar_vmas_per_chip
                                        .get(&req.device_id)
                                        .copied()
                                        .unwrap_or(0);
                                    return Ok((
                                        payload,
                                        P2pTransferReport {
                                            bytes_transferred: req.transfer_bytes,
                                            stripes_issued: stripes,
                                            distance_class: distance,
                                            used_zero_copy_p2p: true,
                                            used_numa_hugepage_fallback: false,
                                            exported_dmabuf_fd: Some(dmabuf_fd),
                                            bar_vmas_on_chip: post_vmas,
                                        },
                                    ));
                                }
                            }
                            Err(err) => format!("IORING_REGISTER_BUFFERS failed: {err}"),
                        }
                    }
                    Err(err) => format!("BAR2 dma-buf export failed: {err}"),
                }
            } else {
                format!(
                    "Device {} lacks a writable pinned BAR2 hugepage window",
                    req.device_id
                )
            }
        } else {
            format!(
                "File offset {:#x} is not 4 KiB O_DIRECT block-aligned",
                req.file_offset_bytes
            )
        };

        if req.strict_p2p {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                req.device_id.0,
                -1,
                req.file_offset_bytes,
                req.transfer_bytes,
                dist_label,
                Some(95),
                p2p_failure_reason,
            ));
        }

        let (fallback_bytes, stripes) = stream_file_via_numa_hugepage_staging_fallback(
            syscalls,
            staging_pool,
            req,
            dist_label,
        )?;
        self.stats.hugepage_fallback_transfers =
            self.stats.hugepage_fallback_transfers.saturating_add(1);
        global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
        Ok((
            fallback_bytes,
            P2pTransferReport {
                bytes_transferred: req.transfer_bytes,
                stripes_issued: stripes,
                distance_class: distance,
                used_zero_copy_p2p: false,
                used_numa_hugepage_fallback: true,
                exported_dmabuf_fd: None,
                bar_vmas_on_chip: chip_vmas,
            },
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn stream_bare_metal_acs_switch_dmabuf_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        peer_registry: &mut DmaBufPeerRegistry,
        req: &P2pFileStreamRequest<'_>,
        pipelined_window_bytes: usize,
    ) -> LibTpuResult<(Vec<u8>, P2pTransferReport, PcieAcsP2pTopologyReport)> {
        let topo = self.validate_bare_metal_acs_p2p_topology(
            req.sysfs_root,
            req.peer_bdf,
            req.tpu_bdf,
            req.strict_p2p,
        )?;
        let chip_vmas = self
            .bar_vmas_per_chip
            .get(&req.device_id)
            .copied()
            .unwrap_or(0);
        if req.transfer_bytes == 0 {
            return Ok((
                Vec::new(),
                P2pTransferReport {
                    bytes_transferred: 0,
                    stripes_issued: 0,
                    distance_class: topo.distance_class,
                    used_zero_copy_p2p: topo.distance_class.supports_direct_bar2_p2p(),
                    used_numa_hugepage_fallback: false,
                    exported_dmabuf_fd: None,
                    bar_vmas_on_chip: chip_vmas,
                },
                topo,
            ));
        }
        let target_window = pipelined_window_bytes.clamp(
            BAR2_PIPELINED_WINDOW_MIN_BYTES,
            BAR2_PIPELINED_WINDOW_MAX_BYTES,
        );
        if topo.distance_class.supports_direct_bar2_p2p()
            && let Ok(base_blk) = NvmeDirectBlockOffset::new_block_aligned(req.file_offset_bytes)
            && let Some((win_off, win_vaddr, win_cap)) =
                self.windows.get(&req.device_id).and_then(|w| {
                    w.flags.contains(VfioDmaMapFlags::WRITE).then_some((
                        w.bar2_offset,
                        w.staging_buffer.host_vaddr(),
                        w.staging_buffer.capacity(),
                    ))
                })
        {
            let stripe_cap = target_window.min(win_cap).max(4096).min(win_cap);
            let export_len = ByteSize(req.transfer_bytes.min(stripe_cap).max(4096).min(win_cap));
            let dmabuf_fd = self.export_bar2_subrange_dmabuf(
                syscalls,
                peer_registry,
                req.device_id,
                win_off,
                export_len,
                None,
            )?;
            if topo.rdma_dmabuf_capable {
                let win_iova = self
                    .windows
                    .get(&req.device_id)
                    .map_or(DeviceAddress(0), |w| w.base_iova);
                let mr_res = peer_registry.register_rdma_nic_dmabuf_mr(
                    req.device_id,
                    dmabuf_fd,
                    win_off,
                    win_iova,
                    export_len.0 as u64,
                    DmaBufPeerAttachmentFlags::RDMA_NIC_MR
                        | DmaBufPeerAttachmentFlags::NVME_P2P_READ,
                );
                let _ = mr_res?;
            }
            syscalls.register_io_uring_fixed_buffer(
                req.fixed_buffer_slot,
                win_vaddr,
                stripe_cap,
            )?;
            let mut payload = vec![0_u8; req.transfer_bytes];
            let mut cursor = 0_usize;
            let mut stripes = 0_u32;
            while cursor < req.transfer_bytes {
                let chunk = (req.transfer_bytes - cursor).min(stripe_cap);
                let blk_off = NvmeDirectBlockOffset(base_blk.0.saturating_add(cursor as u64));
                let dst_window = self
                    .windows
                    .get_mut(&req.device_id)
                    .and_then(|w| w.staging_buffer.as_mut_slice().get_mut(..chunk))
                    .unwrap_or(&mut []);
                let read_n = syscalls.io_uring_read_fixed_direct(
                    req.file_path,
                    req.fixed_buffer_slot,
                    blk_off,
                    dst_window,
                )?;
                if read_n != chunk {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        req.device_id.0,
                        dmabuf_fd.as_raw_fd(),
                        blk_off.0,
                        chunk,
                        p2p_distance_class_label(topo.distance_class),
                        Some(5),
                        format!("Short bare-metal P2P read ({read_n} < {chunk} bytes)"),
                    ));
                }
                let out_sub = payload.get_mut(cursor..cursor + chunk).unwrap_or(&mut []);
                vm::copy_bytes_parallel_fast(dst_window, out_sub);
                cursor += chunk;
                stripes = stripes.saturating_add(1);
            }
            self.stats.direct_p2p_transfers = self.stats.direct_p2p_transfers.saturating_add(1);
            self.stats.direct_p2p_bytes = self
                .stats
                .direct_p2p_bytes
                .saturating_add(req.transfer_bytes as u64);
            global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
            let post_vmas = self
                .bar_vmas_per_chip
                .get(&req.device_id)
                .copied()
                .unwrap_or(0);
            return Ok((
                payload,
                P2pTransferReport {
                    bytes_transferred: req.transfer_bytes,
                    stripes_issued: stripes,
                    distance_class: topo.distance_class,
                    used_zero_copy_p2p: true,
                    used_numa_hugepage_fallback: false,
                    exported_dmabuf_fd: Some(dmabuf_fd),
                    bar_vmas_on_chip: post_vmas,
                },
                topo,
            ));
        }

        if req.strict_p2p {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                req.device_id.0,
                -1,
                req.file_offset_bytes,
                req.transfer_bytes,
                p2p_distance_class_label(topo.distance_class),
                Some(95),
                String::from(
                    "Bare-metal BAR2 dma-buf streaming requires a 4 KiB-aligned offset and pinned writable BAR2 window",
                ),
            ));
        }
        let mq_cfg = MultiQueueIoUringConfig::default();
        let (mq_bytes, mq_rep) =
            self.stream_multi_queue_numa_io_uring_to_bar2(syscalls, staging_pool, req, &mq_cfg)?;
        self.stats.hugepage_fallback_transfers =
            self.stats.hugepage_fallback_transfers.saturating_add(1);
        global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
        Ok((
            mq_bytes,
            P2pTransferReport {
                bytes_transferred: mq_rep.bytes_transferred,
                stripes_issued: mq_rep.stripes_issued,
                distance_class: topo.distance_class,
                used_zero_copy_p2p: false,
                used_numa_hugepage_fallback: true,
                exported_dmabuf_fd: None,
                bar_vmas_on_chip: chip_vmas,
            },
            topo,
        ))
    }

    fn stream_multi_queue_numa_io_uring_to_bar2(
        &mut self,
        syscalls: &dyn SyscallProvider,
        staging_pool: &mut HugepageStagingPool,
        req: &P2pFileStreamRequest<'_>,
        cfg: &MultiQueueIoUringConfig,
    ) -> LibTpuResult<(Vec<u8>, MultiQueueIoUringReport)> {
        stream_file_multi_queue_numa_io_uring(syscalls, staging_pool, req, cfg)
    }
}

/// Minimum pipelined BAR2 `dma-buf` peer-to-peer streaming window (`4 MiB`).
pub const BAR2_PIPELINED_WINDOW_MIN_BYTES: usize = 4 * 1024 * 1024;

/// Maximum pipelined BAR2 `dma-buf` peer-to-peer streaming window (`32 MiB`).
pub const BAR2_PIPELINED_WINDOW_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Default per-ring `io_uring` submission queue depth (`IoUringQueueDepth(64)`).
pub const DEFAULT_MULTI_QUEUE_URING_DEPTH: u16 = 64;

/// Configuration for multi-queue (`2`–`4` NUMA-bound rings) `io_uring` (`IOPOLL` / `SQPOLL`)
/// un-compressible guest-VM checkpoint streaming (`MultiQueueIoUringConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiQueueIoUringConfig {
    /// Number of parallel chip-local NUMA-bound `io_uring` instances (`clamped to 2..=4`).
    pub num_rings: usize,
    /// Per-ring submission queue depth (`IoUringQueueDepth(64)` default).
    pub queue_depth: IoUringQueueDepth,
    /// Preferred completion/submission polling mode (`NvmeIoPoll` default, with fallback).
    pub preferred_poll_mode: IoUringPollMode,
    /// Per-ring `2 MiB` hugepage fixed-buffer aperture size in bytes.
    pub stripe_window_bytes: usize,
}

impl Default for MultiQueueIoUringConfig {
    fn default() -> Self {
        Self {
            num_rings: 4,
            queue_depth: IoUringQueueDepth(DEFAULT_MULTI_QUEUE_URING_DEPTH),
            preferred_poll_mode: IoUringPollMode::NvmeIoPoll,
            stripe_window_bytes: usize::try_from(BAR2_HUGEPAGE_ALIGNMENT_BYTES)
                .unwrap_or(2 * 1024 * 1024),
        }
    }
}

/// Execution summary emitted by [`stream_file_multi_queue_numa_io_uring`] (`MultiQueueIoUringReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiQueueIoUringReport {
    /// Total bytes streamed into BAR2/host staging memory.
    pub bytes_transferred: usize,
    /// Active NUMA-bound `io_uring` ring count (`2..=4`).
    pub rings_active: usize,
    /// Validated per-ring submission queue depth (`IoUringQueueDepth`).
    pub queue_depth: IoUringQueueDepth,
    /// Negotiated `io_uring` completion/submission polling mode.
    pub negotiated_poll_mode: IoUringPollMode,
    /// Total `2 MiB`-hugepage stripes issued across all rings.
    pub stripes_issued: u32,
    /// Number of overlapped ring `k` read / ring `k - 1` BAR2 commit pipeline steps.
    pub overlapped_commits: u32,
}

/// Stripes a checkpoint read across `2`–`4` chip-local NUMA-bound `io_uring` instances.
///
/// Registers pinned `2 MiB` BAR2 hugepage apertures via `IORING_REGISTER_BUFFERS` and overlaps
/// ring `k` reads with ring `k - 1` BAR2 HBM commits.
///
/// # Arguments
///
/// * `syscalls` - [`SyscallProvider`] negotiating `io_uring` poll mode and fixed-buffer reads.
/// * `staging_pool` - Chip-local [`HugepageStagingPool`] owning pinned `2 MiB` hugepage buffers.
/// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
/// * `cfg` - [`MultiQueueIoUringConfig`] ring count, queue depth, and poll mode parameters.
///
/// # Errors
///
/// Returns [`LibTpuError`] if queue depth validation, fixed-buffer registration, or file I/O fails.
#[allow(clippy::too_many_lines)]
pub fn stream_file_multi_queue_numa_io_uring(
    syscalls: &dyn SyscallProvider,
    staging_pool: &mut HugepageStagingPool,
    req: &P2pFileStreamRequest<'_>,
    cfg: &MultiQueueIoUringConfig,
) -> LibTpuResult<(Vec<u8>, MultiQueueIoUringReport)> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    let rings_active = cfg.num_rings.clamp(2, 4);
    let negotiated_poll_mode =
        syscalls.negotiate_io_uring_poll_mode(cfg.preferred_poll_mode, cfg.queue_depth)?;
    if req.transfer_bytes == 0 {
        return Ok((
            Vec::new(),
            MultiQueueIoUringReport {
                bytes_transferred: 0,
                rings_active,
                queue_depth: cfg.queue_depth,
                negotiated_poll_mode,
                stripes_issued: 0,
                overlapped_commits: 0,
            },
        ));
    }

    let huge_align = usize::try_from(BAR2_HUGEPAGE_ALIGNMENT_BYTES).unwrap_or(2 * 1024 * 1024);
    let stripe_cap = cfg
        .stripe_window_bytes
        .max(huge_align)
        .min(BAR2_PIPELINED_WINDOW_MAX_BYTES);
    let mut ring_iovas = Vec::with_capacity(rings_active);
    for ring_idx in 0..rings_active {
        let iova = DeviceAddress(0xF200_0000_u64.saturating_add((ring_idx * stripe_cap) as u64));
        let reg_ring = staging_pool.register_buffer_numa_bound(
            req.device_id,
            iova,
            stripe_cap,
            req.numa_node,
            syscalls,
        );
        let (host_vaddr, mapped_cap, _numa_bound) = reg_ring?;
        let slot = IoUringFixedBufferSlot(
            req.fixed_buffer_slot
                .0
                .saturating_add(u16::try_from(ring_idx).unwrap_or(0)),
        );
        if let Err(err) = syscalls.register_io_uring_fixed_buffer(slot, host_vaddr, mapped_cap) {
            for &prev_iova in &ring_iovas {
                let _ = staging_pool.recycle_registered_buffer(req.device_id, prev_iova);
            }
            let _ = staging_pool.recycle_registered_buffer(req.device_id, iova);
            return Err(err);
        }
        ring_iovas.push(iova);
    }

    let mut read_source: Result<NvmeDirectBlockOffset, std::fs::File> =
        if let Ok(base_blk) = NvmeDirectBlockOffset::new_block_aligned(req.file_offset_bytes) {
            Ok(base_blk)
        } else {
            let mut f = std::fs::File::open(req.file_path).map_err(|err| {
                for &iova in &ring_iovas {
                    let _ = staging_pool.recycle_registered_buffer(req.device_id, iova);
                }
                LibTpuError::p2p_dmabuf_transfer_error(
                    req.device_id.0,
                    -1,
                    req.file_offset_bytes,
                    req.transfer_bytes,
                    "MultiQueueIoUringOpen",
                    err.raw_os_error(),
                    format!("Failed to open '{}': {err}", req.file_path.display()),
                )
            })?;
            if let Err(err) = f.seek(SeekFrom::Start(req.file_offset_bytes)) {
                for &iova in &ring_iovas {
                    let _ = staging_pool.recycle_registered_buffer(req.device_id, iova);
                }
                return Err(LibTpuError::p2p_dmabuf_transfer_error(
                    req.device_id.0,
                    -1,
                    req.file_offset_bytes,
                    req.transfer_bytes,
                    "MultiQueueIoUringSeek",
                    err.raw_os_error(),
                    format!("Failed to seek '{}': {err}", req.file_path.display()),
                ));
            }
            Err(f)
        };

    let mut out = vec![0_u8; req.transfer_bytes];
    let mut scratch = vec![0_u8; stripe_cap];
    let mut cursor = 0_usize;
    let mut stripes = 0_u32;
    let mut overlapped_commits = 0_u32;
    let mut pending_commit: Option<(DeviceAddress, usize, usize)> = None;
    let mut io_err: Option<LibTpuError> = None;

    while cursor < req.transfer_bytes {
        let ring_idx = (stripes as usize) % rings_active;
        let ring_iova = ring_iovas
            .get(ring_idx)
            .copied()
            .unwrap_or(DeviceAddress(0xF200_0000));
        let chunk_len = (req.transfer_bytes - cursor).min(stripe_cap);
        let slot = IoUringFixedBufferSlot(
            req.fixed_buffer_slot
                .0
                .saturating_add(u16::try_from(ring_idx).unwrap_or(0)),
        );
        let read_slice = scratch.get_mut(..chunk_len).unwrap_or(&mut []);
        let stage_res: LibTpuResult<()> = match read_source {
            Ok(base_blk) => {
                let blk_off = NvmeDirectBlockOffset(base_blk.0.saturating_add(cursor as u64));
                match syscalls.io_uring_read_fixed_direct(req.file_path, slot, blk_off, read_slice)
                {
                    Ok(n) if n == chunk_len => Ok(()),
                    Ok(short_n) => Err(LibTpuError::p2p_dmabuf_transfer_error(
                        req.device_id.0,
                        -1,
                        blk_off.0,
                        chunk_len,
                        "MultiQueueIoUringShortRead",
                        Some(5),
                        format!("Short multi-queue io_uring read ({short_n} < {chunk_len} bytes)"),
                    )),
                    Err(e) => Err(e),
                }
            }
            Err(ref mut f) => f.read_exact(read_slice).map_err(|err| {
                LibTpuError::p2p_dmabuf_transfer_error(
                    req.device_id.0,
                    -1,
                    req.file_offset_bytes.saturating_add(cursor as u64),
                    chunk_len,
                    "MultiQueueIoUringBufferedRead",
                    err.raw_os_error(),
                    format!("Short buffered checkpoint read: {err}"),
                )
            }),
        };

        if let Err(err) = stage_res {
            io_err = Some(err);
            break;
        }
        let _ = staging_pool.write_staging_with_wc_mode(
            req.device_id,
            ring_iova,
            0,
            read_slice,
            Bar2WriteCombineMode::NonTemporalSimdStream64B,
        )?;

        // Overlap ring `k` read above with committing ring `k - 1` from pinned hugepage memory
        if let Some((prev_iova, prev_off, prev_len)) = pending_commit.take() {
            let dst_sub = out
                .get_mut(prev_off..prev_off + prev_len)
                .unwrap_or(&mut []);
            staging_pool.read_staging(req.device_id, prev_iova, 0, dst_sub)?;
            overlapped_commits = overlapped_commits.saturating_add(1);
        }
        pending_commit = Some((ring_iova, cursor, chunk_len));
        cursor += chunk_len;
        stripes = stripes.saturating_add(1);
    }

    if io_err.is_none() {
        let (last_iova, last_off, last_len) = pending_commit.unwrap_or((DeviceAddress(0), 0, 0));
        let dst_sub = out
            .get_mut(last_off..last_off + last_len)
            .unwrap_or(&mut []);
        staging_pool.read_staging(req.device_id, last_iova, 0, dst_sub)?;
    }

    for &iova in &ring_iovas {
        let _ = staging_pool.recycle_registered_buffer(req.device_id, iova);
    }

    if let Some(err) = io_err {
        return Err(err);
    }
    Ok((
        out,
        MultiQueueIoUringReport {
            bytes_transferred: req.transfer_bytes,
            rings_active,
            queue_depth: cfg.queue_depth,
            negotiated_poll_mode,
            stripes_issued: stripes,
            overlapped_commits,
        },
    ))
}
