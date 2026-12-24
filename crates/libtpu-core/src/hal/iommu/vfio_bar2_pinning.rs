//! [`VfioBar2ApertureRegistry`], [`VfioP2pDmaPort`], and [`DmaBufPeerRegistry`].

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Persistent `2 MiB`-hugepage-aligned IOMMU-pinned BAR2 DMA window (`VfioBar2PinnedWindow`).
#[derive(Debug)]
pub struct VfioBar2PinnedWindow {
    /// Owning logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Open kernel character device or VFIO container descriptor.
    pub target_fd: i32,
    /// Active kernel driver protocol (`Vfio` for `v5e`/`v5p`/`v6e`, `Gasket` for `v4`).
    pub driver_mode: KernelDriverMode,
    /// Numeric Linux IOMMU group ID.
    pub iommu_group: u32,
    /// Bound host NUMA node (`-1` when unspecified).
    pub numa_node: i32,
    /// `2 MiB`-aligned BAR2 peer aperture offset.
    pub bar2_offset: Bar2PinnedApertureOffset,
    /// Pinned device IOVA base address.
    pub base_iova: DeviceAddress,
    /// Active [`VfioDmaMapFlags`] permissions.
    pub flags: VfioDmaMapFlags,
    /// Active [`NumaMemoryPolicyKind`] applied to `staging_buffer`.
    pub numa_policy: NumaMemoryPolicyKind,
    /// Underlying `2 MiB`-hugepage-aligned host [`PinnedDmaBuffer`].
    pub staging_buffer: PinnedDmaBuffer,
}

/// Telemetry counters for persistent `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` BAR2 hugepage pinning
/// (`VfioBar2PinningStats`, `#[repr(C)]` `48`-byte layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct VfioBar2PinningStats {
    /// Number of active pinned BAR2 hugepage windows across all chips.
    pub pinned_windows_active: u32,
    /// Number of per-chip arenas bound strictly to chip-local NUMA sockets via `MPOL_BIND`.
    pub numa_bound_arenas: u32,
    /// Peak BAR VMA count observed on any single chip (`<= 2`).
    pub max_bar_vmas_per_chip: u32,
    /// Explicit 4-byte alignment padding (`0`) preserving zero implicit C11 padding.
    pub reserved_pad: u32,
    /// Total bytes currently pinned across active BAR2 windows.
    pub pinned_bytes_total: u64,
    /// Count of `>= 16 MiB` H2D transfers routed through direct BAR2 P2P windows.
    pub direct_p2p_transfers: u64,
    /// Cumulative payload bytes transferred via direct BAR2 P2P windows.
    pub direct_p2p_bytes: u64,
    /// Count of H2D transfers that fell back cleanly to [`HugepageStagingPool`].
    pub hugepage_fallback_transfers: u64,
}

const _: () = assert!(size_of::<VfioBar2PinningStats>() == 48);

/// Dependency-injected port for persistent `VFIO_IOMMU_MAP_DMA` & `GASKET_IOCTL_MAP_BUFFER` BAR2 hugepage pinning
/// (`VfioP2pDmaPort`).
pub trait VfioP2pDmaPort: Send + Sync + std::fmt::Debug {
    /// Pre-registers a `2 MiB`-hugepage-aligned pinned IOVA window for `device_id`, returning the pinned host `vaddr`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] issuing `VFIO_IOMMU_MAP_DMA`, `GASKET_IOCTL_MAP_BUFFER`, and `SYS_mbind`.
    /// * `device_id` - Target [`DeviceId`].
    /// * `target_fd` - Open VFIO container or `/dev/accel*` descriptor.
    /// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
    /// * `iommu_group` - Numeric IOMMU group ID.
    /// * `numa_node` - Host NUMA socket index (`-1` when unspecified).
    /// * `bar2_offset` - `2 MiB`-aligned [`Bar2PinnedApertureOffset`].
    /// * `base_iova` - Target [`DeviceAddress`] IOVA window base.
    /// * `length_bytes` - Window capacity in bytes (rounded up to `2 MiB`).
    /// * `flags` - [`VfioDmaMapFlags`] access & P2P permissions.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioBar2P2pPinningError`] on zero size, non-`2 MiB` BAR2 alignment,
    /// per-chip BAR VMA cap (`> 2`) violation, or kernel IOMMU mapping failure.
    #[allow(clippy::too_many_arguments)]
    fn pin_bar2_hugepage_window(
        &mut self,
        syscalls: &dyn SyscallProvider,
        device_id: DeviceId,
        target_fd: i32,
        driver_mode: KernelDriverMode,
        iommu_group: u32,
        numa_node: i32,
        bar2_offset: Bar2PinnedApertureOffset,
        base_iova: DeviceAddress,
        length_bytes: usize,
        flags: VfioDmaMapFlags,
    ) -> LibTpuResult<u64>;

    /// Streams a `>= 16 MiB` contiguous tensor payload through `device_id`'s pinned BAR2 hugepage window,
    ///
    /// overlapping stripe `k + 1` host read pre-faulting with stripe `k` pinned staging writes.
    ///
    /// Returns `Ok(Some((bar2_offset, pinned_host_vaddr)))` when handled by a pinned window, or `Ok(None)`
    /// to fall back seamlessly to [`HugepageStagingPool`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `src_bytes` - Contiguous source host tensor bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioBar2P2pPinningError`] if the pinned window lacks `WRITE` permission.
    fn stage_direct_bar2_p2p(
        &mut self,
        device_id: DeviceId,
        src_bytes: &[u8],
    ) -> LibTpuResult<Option<(Bar2PinnedApertureOffset, u64)>>;

    /// Unmaps and releases all pinned BAR2 hugepage windows via `VFIO_IOMMU_UNMAP_DMA` / `GASKET_IOCTL_UNMAP_BUFFER`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] issuing the IOMMU unmap `ioctl`s before `munmap`.
    ///
    /// # Errors
    ///
    /// Returns the first [`LibTpuError::VfioBar2P2pPinningError`] encountered if any kernel unmap `ioctl` fails.
    fn unpin_all_bar2_windows(&mut self, syscalls: &dyn SyscallProvider) -> LibTpuResult<usize>;

    /// Returns a snapshot of [`VfioBar2PinningStats`].
    fn pinning_stats(&self) -> VfioBar2PinningStats;
}

/// Concrete per-HAL registry managing persistent `2 MiB`-hugepage-aligned BAR2 DMA windows across chips
/// (`VfioBar2ApertureRegistry`).
#[derive(Debug, Default)]
pub struct VfioBar2ApertureRegistry {
    /// Active pinned windows keyed by [`DeviceId`].
    pub(super) windows: BTreeMap<DeviceId, VfioBar2PinnedWindow>,
    /// Per-chip active BAR VMA count (`<= 2` per chip).
    pub(super) bar_vmas_per_chip: BTreeMap<DeviceId, u32>,
    /// Cumulative telemetry snapshot.
    pub(super) stats: VfioBar2PinningStats,
}

impl VfioBar2ApertureRegistry {
    /// Creates an empty [`VfioBar2ApertureRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            windows: BTreeMap::new(),
            bar_vmas_per_chip: BTreeMap::new(),
            stats: VfioBar2PinningStats {
                pinned_windows_active: 0,
                numa_bound_arenas: 0,
                max_bar_vmas_per_chip: 0,
                reserved_pad: 0,
                pinned_bytes_total: 0,
                direct_p2p_transfers: 0,
                direct_p2p_bytes: 0,
                hugepage_fallback_transfers: 0,
            },
        }
    }

    /// Pre-touches the first byte of every `2 MiB` hugepage stride in `next_stripe` into L2/TLB
    /// ahead of the subsequent DMA copy stripe.
    ///
    /// # Arguments
    ///
    /// * `next_stripe` - Upcoming source host byte slice.
    #[inline]
    #[must_use]
    pub fn prefault_next_host_stripe(next_stripe: &[u8]) -> u8 {
        let mut acc = 0_u8;
        let mut cursor = 0_usize;
        while let Some(&b) = next_stripe.get(cursor) {
            acc ^= b;
            cursor = cursor.saturating_add(2_097_152);
        }
        if let Some(&last) = next_stripe.last() {
            acc ^= last;
        }
        std::hint::black_box(acc)
    }

    /// Streams a `>= 16 MiB` payload through `device_id`'s pinned BAR2 hugepage window one `<= win_cap` stripe at a time,
    ///
    /// overlapping stripe `k + 1` host pre-faulting with stripe `k` staging + `submit_stripe` hardware DMA submission.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `src_bytes` - Full source host tensor slice.
    /// * `submit_stripe` - Callback `(stripe_byte_offset, stripe_byte_len, bar2_offset, pinned_host_vaddr)`
    ///   invoked immediately after each stripe is staged into the pinned window.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioBar2P2pPinningError`] if the window lacks `WRITE` permission, or
    /// propagates any [`LibTpuError`] returned by `submit_stripe`.
    pub fn stage_direct_bar2_p2p_striped(
        &mut self,
        device_id: DeviceId,
        src_bytes: &[u8],
        submit_stripe: &mut dyn FnMut(
            usize,
            usize,
            Bar2PinnedApertureOffset,
            u64,
        ) -> LibTpuResult<()>,
    ) -> LibTpuResult<Option<(Bar2PinnedApertureOffset, u64)>> {
        if src_bytes.len() < DIRECT_BAR2_P2P_THRESHOLD_BYTES {
            self.stats.hugepage_fallback_transfers =
                self.stats.hugepage_fallback_transfers.saturating_add(1);
            global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
            return Ok(None);
        }
        let Some(win) = self.windows.get_mut(&device_id) else {
            self.stats.hugepage_fallback_transfers =
                self.stats.hugepage_fallback_transfers.saturating_add(1);
            global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
            return Ok(None);
        };
        if !win.flags.contains(VfioDmaMapFlags::WRITE) {
            return Err(LibTpuError::vfio_bar2_p2p_pinning_error(
                device_id.0,
                win.iommu_group,
                win.numa_node,
                win.bar2_offset.0,
                src_bytes.len(),
                Some(13),
                String::from("Pinned BAR2 DMA window lacks VfioDmaMapFlags::WRITE permission"),
            ));
        }
        let win_cap = win.staging_buffer.capacity().max(2_097_152);
        let pinned_vaddr = win.staging_buffer.host_vaddr();
        let bar2_off = win.bar2_offset;
        let mut cursor = 0_usize;
        while cursor < src_bytes.len() {
            let stripe_end = (cursor + win_cap).min(src_bytes.len());
            let stripe_len = stripe_end - cursor;
            let next_end = (stripe_end + win_cap).min(src_bytes.len());
            if stripe_end < next_end {
                let next_slice = src_bytes.get(stripe_end..next_end).unwrap_or(&[]);
                let _ = Self::prefault_next_host_stripe(next_slice);
            }
            let cur_slice = src_bytes.get(cursor..stripe_end).unwrap_or(&[]);
            win.staging_buffer
                .as_mut_slice()
                .get_mut(..cur_slice.len())
                .into_iter()
                .for_each(|dst_slice| {
                    vm::copy_bytes_parallel_fast(cur_slice, dst_slice);
                });
            submit_stripe(cursor, stripe_len, bar2_off, pinned_vaddr)?;
            cursor = stripe_end;
        }
        self.stats.direct_p2p_transfers = self.stats.direct_p2p_transfers.saturating_add(1);
        self.stats.direct_p2p_bytes = self
            .stats
            .direct_p2p_bytes
            .saturating_add(src_bytes.len() as u64);
        global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
        Ok(Some((bar2_off, pinned_vaddr)))
    }
}

/// Issues the kernel `VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER` syscall for a BAR2 window.
///
/// # Arguments
///
/// * `syscalls` - [`SyscallProvider`] implementation.
/// * `target_fd` - Open VFIO container or `/dev/accel*` descriptor.
/// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
/// * `host_vaddr` - Mapped host staging virtual address.
/// * `base_iova` - Target device IOVA base address.
/// * `mapped_cap` - Mapped byte length.
/// * `flags` - [`VfioDmaMapFlags`] access permissions.
pub(super) fn issue_bar2_window_map_ioctl(
    syscalls: &dyn SyscallProvider,
    target_fd: i32,
    driver_mode: KernelDriverMode,
    host_vaddr: u64,
    base_iova: DeviceAddress,
    mapped_cap: usize,
    flags: VfioDmaMapFlags,
) -> LibTpuResult<i32> {
    match driver_mode {
        KernelDriverMode::Vfio => {
            let mut req = VfioDmaMapIoctl {
                argsz: 32,
                flags: flags.bits() & 0x3,
                vaddr: host_vaddr,
                iova: base_iova.0,
                size: mapped_cap as u64,
            };
            syscalls.ioctl_pod(target_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)
        }
        KernelDriverMode::Gasket => {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: mapped_cap as u64,
                host_address: host_vaddr,
                device_address: base_iova.0,
            };
            syscalls.ioctl_pod(target_fd, GASKET_IOCTL_MAP_BUFFER, &mut req)
        }
    }
}

/// Validates non-zero length, `2 MiB` hugepage BAR2 alignment, and per-chip BAR VMA cap (`<= 2`).
///
/// # Arguments
///
/// * `device_id` - Target [`DeviceId`].
/// * `iommu_group` - Numeric IOMMU group ID.
/// * `numa_node` - Host NUMA node index.
/// * `bar2_offset` - Requested [`Bar2PinnedApertureOffset`].
/// * `length_bytes` - Requested window byte length.
/// * `has_existing_window` - Whether `device_id` already has a registered window.
/// * `current_vmas` - Current BAR VMA count on `device_id`.
pub(super) fn validate_bar2_window_pin_args(
    device_id: DeviceId,
    iommu_group: u32,
    numa_node: i32,
    bar2_offset: Bar2PinnedApertureOffset,
    length_bytes: usize,
    has_existing_window: bool,
    current_vmas: u32,
) -> LibTpuResult<()> {
    if length_bytes == 0 {
        return Err(LibTpuError::vfio_bar2_p2p_pinning_error(
            device_id.0,
            iommu_group,
            numa_node,
            bar2_offset.0,
            length_bytes,
            Some(22),
            String::from("BAR2 pinned hugepage window length_bytes must be greater than zero"),
        ));
    }
    if !bar2_offset.is_hugepage_aligned() {
        return Err(LibTpuError::vfio_bar2_p2p_pinning_error(
            device_id.0,
            iommu_group,
            numa_node,
            bar2_offset.0,
            length_bytes,
            Some(22),
            format!(
                "BAR2 aperture offset {bar2_offset} must be 2 MiB ({BAR2_HUGEPAGE_ALIGNMENT_BYTES:#x}) aligned"
            ),
        ));
    }
    if !has_existing_window && current_vmas >= MAX_PINNED_BAR_VMAS_PER_CHIP {
        return Err(LibTpuError::vfio_bar2_p2p_pinning_error(
            device_id.0,
            iommu_group,
            numa_node,
            bar2_offset.0,
            length_bytes,
            Some(12),
            format!(
                "Refusing BAR2 VMA registration exceeding {MAX_PINNED_BAR_VMAS_PER_CHIP} BAR VMAs per chip"
            ),
        ));
    }
    Ok(())
}

/// Extracts an OS `errno` code from a low-level [`LibTpuError`] ioctl or I/O failure.
///
/// # Arguments
///
/// * `err` - Low-level [`LibTpuError`] returned by an IOMMU or Gasket mapping syscall.
pub(super) const fn extract_bar2_pin_errno(err: &LibTpuError) -> Option<i32> {
    match err {
        LibTpuError::IoctlFailed { errno, .. } | LibTpuError::HardwareIoError { errno, .. } => {
            Some(*errno)
        }
        _ => None,
    }
}

impl VfioBar2ApertureRegistry {
    /// Commits a newly mapped [`VfioBar2PinnedWindow`] into the registry and updates VMA counters.
    ///
    /// # Arguments
    ///
    /// * `window` - Newly pinned [`VfioBar2PinnedWindow`] to insert.
    /// * `current_vmas` - Previously recorded BAR VMA count for `window.device_id`.
    pub(super) fn commit_pinned_bar2_window(
        &mut self,
        window: VfioBar2PinnedWindow,
        current_vmas: u32,
    ) {
        let device_id = window.device_id;
        let mapped_cap = window.staging_buffer.capacity() as u64;
        if let Some(prev) = self.windows.remove(&device_id) {
            self.stats.pinned_bytes_total = self
                .stats
                .pinned_bytes_total
                .saturating_sub(prev.staging_buffer.capacity() as u64);
        } else {
            let updated_vmas = current_vmas.saturating_add(1);
            self.bar_vmas_per_chip.insert(device_id, updated_vmas);
            self.stats.pinned_windows_active = self.stats.pinned_windows_active.saturating_add(1);
            self.stats.max_bar_vmas_per_chip = self.stats.max_bar_vmas_per_chip.max(updated_vmas);
        }
        self.stats.pinned_bytes_total = self.stats.pinned_bytes_total.saturating_add(mapped_cap);
        self.windows.insert(device_id, window);
        global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
    }
}

impl VfioP2pDmaPort for VfioBar2ApertureRegistry {
    #[allow(clippy::too_many_lines)]
    fn pin_bar2_hugepage_window(
        &mut self,
        syscalls: &dyn SyscallProvider,
        device_id: DeviceId,
        target_fd: i32,
        driver_mode: KernelDriverMode,
        iommu_group: u32,
        numa_node: i32,
        bar2_offset: Bar2PinnedApertureOffset,
        base_iova: DeviceAddress,
        length_bytes: usize,
        flags: VfioDmaMapFlags,
    ) -> LibTpuResult<u64> {
        let current_vmas = self.bar_vmas_per_chip.get(&device_id).copied().unwrap_or(0);
        validate_bar2_window_pin_args(
            device_id,
            iommu_group,
            numa_node,
            bar2_offset,
            length_bytes,
            self.windows.contains_key(&device_id),
            current_vmas,
        )?;
        if let Some(existing) = self.windows.get(&device_id)
            && existing.staging_buffer.capacity() >= length_bytes
        {
            return Ok(existing.staging_buffer.host_vaddr());
        }

        let huge_bytes = length_bytes.div_ceil(2_097_152).saturating_mul(2_097_152);
        let staging_buffer = PinnedDmaBuffer::allocate(huge_bytes).map_err(|err| {
            LibTpuError::vfio_bar2_p2p_pinning_error(
                device_id.0,
                iommu_group,
                numa_node,
                bar2_offset.0,
                huge_bytes,
                Some(12),
                format!("Failed to allocate 2 MiB-aligned host staging buffer: {err}"),
            )
        })?;
        let (host_vaddr, mapped_cap) = (staging_buffer.host_vaddr(), staging_buffer.capacity());
        let mask = NumaNodeMask::from_node_id(numa_node);
        let numa_ok = mask.as_u64() != 0
            && syscalls
                .bind_numa_memory_node(
                    host_vaddr,
                    mapped_cap,
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                )
                .is_ok();
        let numa_policy = if numa_ok {
            self.stats.numa_bound_arenas = self.stats.numa_bound_arenas.saturating_add(1);
            NumaMemoryPolicyKind::StrictBindChipNode
        } else {
            NumaMemoryPolicyKind::DefaultLocal
        };
        issue_bar2_window_map_ioctl(
            syscalls,
            target_fd,
            driver_mode,
            host_vaddr,
            base_iova,
            mapped_cap,
            flags,
        )
        .map_err(|err| {
            LibTpuError::vfio_bar2_p2p_pinning_error(
                device_id.0,
                iommu_group,
                numa_node,
                bar2_offset.0,
                mapped_cap,
                extract_bar2_pin_errno(&err),
                format!("IOMMU BAR2 hugepage pin ioctl failed: {err}"),
            )
        })?;

        self.commit_pinned_bar2_window(
            VfioBar2PinnedWindow {
                device_id,
                target_fd,
                driver_mode,
                iommu_group,
                numa_node,
                bar2_offset,
                base_iova,
                flags,
                numa_policy,
                staging_buffer,
            },
            current_vmas,
        );
        Ok(host_vaddr)
    }

    fn stage_direct_bar2_p2p(
        &mut self,
        device_id: DeviceId,
        src_bytes: &[u8],
    ) -> LibTpuResult<Option<(Bar2PinnedApertureOffset, u64)>> {
        self.stage_direct_bar2_p2p_striped(device_id, src_bytes, &mut |_, _, _, _| Ok(()))
    }

    fn unpin_all_bar2_windows(&mut self, syscalls: &dyn SyscallProvider) -> LibTpuResult<usize> {
        let taken = std::mem::take(&mut self.windows);
        let count = taken.len();
        self.bar_vmas_per_chip.clear();
        self.stats.pinned_windows_active = 0;
        self.stats.pinned_bytes_total = 0;
        global_shared_runtime_state().record_vfio_bar2_pinning_stats(self.stats);
        let mut first_err: Option<LibTpuError> = None;
        for (_dev, win) in taken {
            let cap_u64 = win.staging_buffer.capacity() as u64;
            let unmap_res = match win.driver_mode {
                KernelDriverMode::Vfio => {
                    let mut req = VfioDmaUnmapIoctl {
                        argsz: 24,
                        flags: 0,
                        iova: win.base_iova.0,
                        size: cap_u64,
                    };
                    syscalls.ioctl_pod(win.target_fd, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut req)
                }
                KernelDriverMode::Gasket => {
                    let mut req = GasketPageTableIoctl {
                        page_table_index: 0,
                        size: cap_u64,
                        host_address: win.staging_buffer.host_vaddr(),
                        device_address: win.base_iova.0,
                    };
                    syscalls.ioctl_pod(win.target_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut req)
                }
            };
            if let Err(err) = unmap_res
                && first_err.is_none()
            {
                first_err = Some(LibTpuError::vfio_bar2_p2p_pinning_error(
                    win.device_id.0,
                    win.iommu_group,
                    win.numa_node,
                    win.bar2_offset.0,
                    win.staging_buffer.capacity(),
                    None,
                    format!("IOMMU BAR2 hugepage unpin ioctl failed: {err}"),
                ));
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(count)
    }

    fn pinning_stats(&self) -> VfioBar2PinningStats {
        self.stats
    }
}

/// Zero-copy peer-to-peer Linux `dma-buf` file descriptor descriptor (`DmaBufPeerRecord`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPeerRecord {
    /// Linux `dma-buf` file descriptor.
    pub dmabuf_fd: i32,
    /// Owning or importing [`DeviceId`].
    pub device_id: DeviceId,
    /// Bound device IOVA [`DeviceAddress`].
    pub device_iova: DeviceAddress,
    /// Buffer byte size.
    pub size_bytes: u64,
    /// Whether this record was exported (`true`) or imported (`false`).
    pub is_exported: bool,
}

/// Registered `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC peer memory region over a BAR2 `dma-buf`
/// (`RdmaDmaBufMemoryRegion`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdmaDmaBufMemoryRegion {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Backing exported BAR2 [`DmaBufFd`].
    pub dmabuf_fd: DmaBufFd,
    /// Sub-range byte offset within the pinned BAR2 aperture.
    pub bar2_offset: Bar2PinnedApertureOffset,
    /// Target device HBM [`DeviceAddress`] IOVA.
    pub device_iova: DeviceAddress,
    /// Registered memory region byte length.
    pub size_bytes: u64,
    /// Deterministic `ibv_mr` local steering tag (`lkey`).
    pub lkey: u32,
    /// Deterministic `ibv_mr` remote RDMA WRITE/READ steering tag (`rkey`).
    pub rkey: u32,
    /// Capability flags (`DmaBufPeerAttachmentFlags::RDMA_NIC_MR`).
    pub attachment_flags: DmaBufPeerAttachmentFlags,
}

/// Peer-to-peer NIC/GPU `dma-buf` zero-copy FD registry (`DmaBufPeerRegistry`).
#[derive(Debug, Clone, Default)]
pub struct DmaBufPeerRegistry {
    /// Active `dma-buf` peer records keyed by `dmabuf_fd`.
    pub(super) records: BTreeMap<i32, DmaBufPeerRecord>,
    /// Per-`dmabuf_fd` attachment capability flags (`BAR2_EXPORT`, `NVME_P2P_READ`, `RDMA_NIC_MR`, `IOMMU_COHERENT`).
    pub(super) peer_flags: BTreeMap<i32, DmaBufPeerAttachmentFlags>,
    /// Active `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC peer memory regions keyed by `dmabuf_fd`.
    pub(super) rdma_mrs: BTreeMap<i32, RdmaDmaBufMemoryRegion>,
}

impl DmaBufPeerRegistry {
    /// Creates an empty [`DmaBufPeerRegistry`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            peer_flags: BTreeMap::new(),
            rdma_mrs: BTreeMap::new(),
        }
    }

    /// Records a newly exported or imported `dma-buf` peer mapping.
    ///
    /// # Arguments
    ///
    /// * `record` - [`DmaBufPeerRecord`] to insert.
    pub fn insert(&mut self, record: DmaBufPeerRecord) {
        let default_flags = if record.is_exported {
            DmaBufPeerAttachmentFlags::BAR2_EXPORT | DmaBufPeerAttachmentFlags::IOMMU_COHERENT
        } else {
            DmaBufPeerAttachmentFlags::IOMMU_COHERENT
        };
        self.insert_with_flags(record, default_flags);
    }

    /// Records a `dma-buf` peer mapping annotated with explicit [`DmaBufPeerAttachmentFlags`].
    ///
    /// # Arguments
    ///
    /// * `record` - [`DmaBufPeerRecord`] to insert.
    /// * `flags` - [`DmaBufPeerAttachmentFlags`] capabilities attached to `record.dmabuf_fd`.
    pub fn insert_with_flags(
        &mut self,
        record: DmaBufPeerRecord,
        flags: DmaBufPeerAttachmentFlags,
    ) {
        self.records.insert(record.dmabuf_fd, record);
        self.peer_flags.insert(record.dmabuf_fd, flags);
    }

    /// Looks up a [`DmaBufPeerRecord`] by `dmabuf_fd`.
    ///
    /// # Arguments
    ///
    /// * `dmabuf_fd` - Linux `dma-buf` file descriptor.
    #[must_use]
    pub fn get(&self, dmabuf_fd: i32) -> Option<DmaBufPeerRecord> {
        self.records.get(&dmabuf_fd).copied()
    }

    /// Returns the [`DmaBufPeerAttachmentFlags`] registered for `dmabuf_fd`, if present.
    ///
    /// # Arguments
    ///
    /// * `dmabuf_fd` - Linux `dma-buf` file descriptor.
    #[must_use]
    pub fn attachment_flags(&self, dmabuf_fd: i32) -> Option<DmaBufPeerAttachmentFlags> {
        self.peer_flags.get(&dmabuf_fd).copied()
    }

    /// Registers an `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC memory region over `dmabuf_fd` (`DmaBufPeerAttachmentFlags::RDMA_NIC_MR`) so multi-host parameter broadcasts and
    ///
    /// checkpoint shard receives land directly in BAR2 HBM slices without host DRAM staging.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    /// * `bar2_offset` - Sub-range byte offset within the pinned BAR2 aperture.
    /// * `device_iova` - Target BAR2/HBM [`DeviceAddress`] IOVA.
    /// * `size_bytes` - Positive memory region byte size.
    /// * `flags` - [`DmaBufPeerAttachmentFlags`] (must include [`DmaBufPeerAttachmentFlags::RDMA_NIC_MR`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::P2pDmaBufTransferError`] if `size_bytes == 0` or `flags` lacks `RDMA_NIC_MR`.
    pub fn register_rdma_nic_dmabuf_mr(
        &mut self,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        size_bytes: u64,
        flags: DmaBufPeerAttachmentFlags,
    ) -> LibTpuResult<RdmaDmaBufMemoryRegion> {
        let raw_fd = dmabuf_fd.as_raw_fd();
        if size_bytes == 0 || !flags.contains(DmaBufPeerAttachmentFlags::RDMA_NIC_MR) {
            return Err(LibTpuError::p2p_dmabuf_transfer_error(
                device_id.0,
                raw_fd,
                bar2_offset.0,
                usize::try_from(size_bytes).unwrap_or(usize::MAX),
                "RdmaNicMrRegistrationInvalid",
                Some(22),
                String::from(
                    "ibv_reg_dmabuf_mr registration requires size_bytes > 0 and DmaBufPeerAttachmentFlags::RDMA_NIC_MR",
                ),
            ));
        }
        let combined_flags = flags
            | DmaBufPeerAttachmentFlags::BAR2_EXPORT
            | DmaBufPeerAttachmentFlags::IOMMU_COHERENT;
        self.insert_with_flags(
            DmaBufPeerRecord {
                dmabuf_fd: raw_fd,
                device_id,
                device_iova,
                size_bytes,
                is_exported: true,
            },
            combined_flags,
        );
        let fd_u32 = u32::try_from(raw_fd).unwrap_or(0);
        let lkey = 0x5244_0000_u32 ^ (device_id.0 << 8) ^ fd_u32;
        let rkey = lkey ^ 0x00AA_55FF_u32;
        let mr = RdmaDmaBufMemoryRegion {
            device_id,
            dmabuf_fd,
            bar2_offset,
            device_iova,
            size_bytes,
            lkey,
            rkey,
            attachment_flags: combined_flags,
        };
        self.rdma_mrs.insert(raw_fd, mr);
        Ok(mr)
    }

    /// Looks up a registered [`RdmaDmaBufMemoryRegion`] by `dmabuf_fd`.
    ///
    /// # Arguments
    ///
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    #[must_use]
    pub fn lookup_rdma_mr(&self, dmabuf_fd: DmaBufFd) -> Option<RdmaDmaBufMemoryRegion> {
        self.rdma_mrs.get(&dmabuf_fd.as_raw_fd()).copied()
    }

    /// Returns the total number of active peer `dma-buf` bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if no peer `dma-buf` bindings are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

/// Canonical `4 MiB` (`4,194,304` B) `io_uring` `O_DIRECT` `IORING_OP_READ_FIXED` P2P stripe width.
pub const IO_URING_P2P_STRIPE_BYTES: usize = 4 * 1024 * 1024;
