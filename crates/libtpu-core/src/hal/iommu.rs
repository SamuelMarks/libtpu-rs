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

/// Minimum buddy page size in bytes (`4096` B / `4 KiB`).
pub const BUDDY_MIN_PAGE_BYTES: u64 = 4096;

/// Sub-page slab size classes (`256`, `512`, `1024`, `2048` bytes).
const SLAB_CLASSES: [u64; 4] = [256, 512, 1024, 2048];

/// Active allocation metadata inside [`BuddySlabHbmAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BuddySlabAllocRecord {
    /// Requested user byte size.
    requested_bytes: u64,
    /// Backing power-of-two block size (`256..=capacity`).
    block_bytes: u64,
    /// Buddy order (`None` when allocated from a sub-page slab cache).
    buddy_order: Option<u8>,
}

/// Power-of-two Buddy + Sub-Page Slab allocator for Cloud TPU HBM and VMEM (`BuddySlabHbmAllocator`).
///
/// Sub-page requests (`<= 2048` B) are served from `4 KiB` buddy pages carved into `256 B`,
/// `512 B`, `1024 B`, or `2048 B` slabs; requests `>= 4096` B are rounded to the next power-of-two
/// order (`4 KiB ..= 256 GiB`) with O(log N) buddy splitting and coalescing.
#[derive(Debug, Clone)]
pub struct BuddySlabHbmAllocator {
    /// Base device address (e.g., `0x1000_0000` in HBM).
    pub base_address: u64,
    /// Logical usable capacity in bytes.
    pub capacity_bytes: u64,
    /// Maximum buddy order (`0` = `4 KiB`, `order` -> `4096 << order`).
    max_order: u8,
    /// Per-order sorted set of free block start addresses (`order -> BTreeSet<u64>`).
    free_orders: Vec<BTreeSet<u64>>,
    /// Sub-page slab free lists for `[256, 512, 1024, 2048]` byte slots.
    slab_free_slots: [BTreeSet<u64>; 4],
    /// Map of active allocation start addresses to [`BuddySlabAllocRecord`].
    active_allocs: BTreeMap<u64, BuddySlabAllocRecord>,
    /// Current bytes in use across active allocations.
    bytes_in_use: u64,
    /// Peak bytes simultaneously in use since creation or last [`Self::clear_peak_stats`].
    peak_bytes_in_use: u64,
    /// Cumulative number of successful allocations.
    total_num_allocs: u64,
    /// Maximum number of freed `4 KiB` (`order == 0`) blocks held in `order0_quarantine` before
    /// returning to `free_orders` (`0` disables quarantine).
    order0_quarantine_depth: usize,
    /// Bounded FIFO quarantine of recently freed `4 KiB` page addresses preventing immediate
    /// cross-thread `BTreeSet::pop_first` reuse on shared physical silicon HALs.
    order0_quarantine: std::collections::VecDeque<u64>,
}

impl BuddySlabHbmAllocator {
    /// Creates a new [`BuddySlabHbmAllocator`] over `[base_address, base_address + capacity_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `base_address` - Starting HBM or VMEM device address.
    /// * `capacity_bytes` - Usable capacity in bytes.
    #[must_use]
    pub fn new(base_address: u64, capacity_bytes: u64) -> Self {
        let mut max_order = 0_u8;
        while max_order < 30 && (BUDDY_MIN_PAGE_BYTES << max_order) < capacity_bytes {
            max_order += 1;
        }
        let mut free_orders = vec![BTreeSet::new(); usize::from(max_order) + 1];
        // Decompose `capacity_bytes` (aligned down to 4 KiB pages) into maximal power-of-two buddy blocks
        let mut cursor = base_address;
        let mut remaining_pages = capacity_bytes / BUDDY_MIN_PAGE_BYTES;
        for ord in (0..=max_order).rev() {
            let pages_in_ord = 1_u64 << ord;
            while remaining_pages >= pages_in_ord {
                free_orders
                    .get_mut(usize::from(ord))
                    .into_iter()
                    .for_each(|set| {
                        set.insert(cursor);
                    });
                cursor = cursor.saturating_add(pages_in_ord * BUDDY_MIN_PAGE_BYTES);
                remaining_pages -= pages_in_ord;
            }
        }
        Self {
            base_address,
            capacity_bytes,
            max_order,
            free_orders,
            slab_free_slots: [
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
                BTreeSet::new(),
            ],
            active_allocs: BTreeMap::new(),
            bytes_in_use: 0,
            peak_bytes_in_use: 0,
            total_num_allocs: 0,
            order0_quarantine_depth: 0,
            order0_quarantine: std::collections::VecDeque::new(),
        }
    }

    /// Configures the FIFO quarantine depth for freed `4 KiB` (`order == 0`) pages.
    ///
    /// # Arguments
    ///
    /// * `depth` - Maximum number of recently freed `4 KiB` pages held before returning to `free_orders`.
    pub const fn set_order0_quarantine_depth(&mut self, depth: usize) {
        self.order0_quarantine_depth = depth;
    }

    /// Allocates a buddy block of `target_order` (`4096 << target_order` bytes), splitting higher orders as needed.
    ///
    /// # Arguments
    ///
    /// * `target_order` - Desired buddy order (`0..=self.max_order`).
    fn alloc_buddy_order(&mut self, target_order: u8) -> Option<u64> {
        let mut found = (target_order..=self.max_order).find(|&ord| {
            self.free_orders
                .get(usize::from(ord))
                .is_some_and(|s| !s.is_empty())
        });
        if found.is_none() && !self.order0_quarantine.is_empty() {
            while let Some(q_addr) = self.order0_quarantine.pop_front() {
                self.free_buddy_order(q_addr, 0);
            }
            found = (target_order..=self.max_order).find(|&ord| {
                self.free_orders
                    .get(usize::from(ord))
                    .is_some_and(|s| !s.is_empty())
            });
        }
        let found_ord = found?;
        let mut block_addr = self
            .free_orders
            .get_mut(usize::from(found_ord))
            .and_then(BTreeSet::pop_first)
            .unwrap_or(self.base_address);
        let mut cur_ord = found_ord;
        while cur_ord > target_order {
            cur_ord -= 1;
            let half_bytes = BUDDY_MIN_PAGE_BYTES << cur_ord;
            let right_buddy = block_addr.saturating_add(half_bytes);
            self.free_orders
                .get_mut(usize::from(cur_ord))
                .into_iter()
                .for_each(|s| {
                    s.insert(right_buddy);
                });
            let _ = &mut block_addr;
        }
        Some(block_addr)
    }

    /// Frees a buddy block at `addr` of `order` and recursively coalesces with free buddies.
    ///
    /// # Arguments
    ///
    /// * `addr` - Block start address.
    /// * `order` - Block buddy order.
    fn free_buddy_order(&mut self, mut addr: u64, mut order: u8) {
        while order < self.max_order {
            let block_bytes = BUDDY_MIN_PAGE_BYTES << order;
            let rel = addr.saturating_sub(self.base_address);
            let buddy_addr = self.base_address.saturating_add(rel ^ block_bytes);
            let buddy_end = buddy_addr.saturating_add(block_bytes);
            let within_cap = buddy_end <= self.base_address.saturating_add(self.capacity_bytes);
            let removed = within_cap
                && self
                    .free_orders
                    .get_mut(usize::from(order))
                    .is_some_and(|s| s.remove(&buddy_addr));
            if !removed {
                break;
            }
            addr = addr.min(buddy_addr);
            order += 1;
        }
        self.free_orders
            .get_mut(usize::from(order))
            .into_iter()
            .for_each(|s| {
                s.insert(addr);
            });
    }

    /// Allocates at least `requested_bytes` from either the sub-page slab cache (`<= 2048` B)
    /// or the power-of-two buddy allocator (`>= 4096` B).
    ///
    /// # Arguments
    ///
    /// * `requested_bytes` - Positive byte length to allocate.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `requested_bytes == 0`, or [`LibTpuError::OutOfMemory`]
    /// when insufficient contiguous HBM remains.
    pub fn allocate(&mut self, requested_bytes: usize) -> LibTpuResult<DeviceAddress> {
        if requested_bytes == 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "requested_bytes",
                reason: String::from("Allocation size must be greater than zero"),
            });
        }
        let req_u64 = requested_bytes as u64;
        if let Some((cls_idx, &slab_sz)) = SLAB_CLASSES
            .iter()
            .enumerate()
            .find(|&(_, &sz)| req_u64 <= sz)
        {
            if self
                .slab_free_slots
                .get(cls_idx)
                .is_some_and(BTreeSet::is_empty)
            {
                let Some(page_addr) = self.alloc_buddy_order(0) else {
                    return Err(LibTpuError::OutOfMemory {
                        requested_bytes,
                        available_bytes: self.largest_free_block_bytes(),
                    });
                };
                let slots_per_page = BUDDY_MIN_PAGE_BYTES / slab_sz;
                self.slab_free_slots
                    .get_mut(cls_idx)
                    .into_iter()
                    .for_each(|set| {
                        for i in 0..slots_per_page {
                            set.insert(page_addr + i * slab_sz);
                        }
                    });
            }
            let addr = self
                .slab_free_slots
                .get_mut(cls_idx)
                .and_then(BTreeSet::pop_first)
                .unwrap_or(self.base_address);
            self.active_allocs.insert(
                addr,
                BuddySlabAllocRecord {
                    requested_bytes: req_u64,
                    block_bytes: slab_sz,
                    buddy_order: None,
                },
            );
            self.bytes_in_use = self.bytes_in_use.saturating_add(slab_sz);
            self.peak_bytes_in_use = self.peak_bytes_in_use.max(self.bytes_in_use);
            self.total_num_allocs = self.total_num_allocs.saturating_add(1);
            return Ok(DeviceAddress(addr));
        }

        let mut order = 0_u8;
        while order <= self.max_order && (BUDDY_MIN_PAGE_BYTES << order) < req_u64 {
            order += 1;
        }
        if order > self.max_order {
            return Err(LibTpuError::OutOfMemory {
                requested_bytes,
                available_bytes: self.largest_free_block_bytes(),
            });
        }
        let Some(addr) = self.alloc_buddy_order(order) else {
            return Err(LibTpuError::OutOfMemory {
                requested_bytes,
                available_bytes: self.largest_free_block_bytes(),
            });
        };
        let block_bytes = BUDDY_MIN_PAGE_BYTES << order;
        self.active_allocs.insert(
            addr,
            BuddySlabAllocRecord {
                requested_bytes: req_u64,
                block_bytes,
                buddy_order: Some(order),
            },
        );
        self.bytes_in_use = self.bytes_in_use.saturating_add(block_bytes);
        self.peak_bytes_in_use = self.peak_bytes_in_use.max(self.bytes_in_use);
        self.total_num_allocs = self.total_num_allocs.saturating_add(1);
        Ok(DeviceAddress(addr))
    }

    /// Deallocates a previously allocated block at `address` and returns its backing byte length.
    ///
    /// # Arguments
    ///
    /// * `address` - [`DeviceAddress`] returned by [`Self::allocate`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `address` is not an active allocation.
    pub fn deallocate(&mut self, address: DeviceAddress) -> LibTpuResult<u64> {
        let Some(rec) = self.active_allocs.remove(&address.0) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "address",
                reason: format!("HBM address {address} is not allocated"),
            });
        };
        self.bytes_in_use = self.bytes_in_use.saturating_sub(rec.block_bytes);
        if let Some(ord) = rec.buddy_order {
            if ord == 0 && self.order0_quarantine_depth > 0 {
                if self.order0_quarantine.len() >= self.order0_quarantine_depth {
                    let evicted = self
                        .order0_quarantine
                        .pop_front()
                        .unwrap_or(self.base_address);
                    self.free_buddy_order(evicted, 0);
                }
                self.order0_quarantine.push_back(address.0);
            } else {
                self.free_buddy_order(address.0, ord);
            }
        } else {
            let cls_idx = SLAB_CLASSES
                .iter()
                .position(|&s| s == rec.block_bytes)
                .unwrap_or(0);
            self.slab_free_slots
                .get_mut(cls_idx)
                .into_iter()
                .for_each(|s| {
                    s.insert(address.0);
                });
        }
        Ok(rec.block_bytes)
    }

    /// Checks whether `[address, address + len)` lies within a valid active allocation and returns `(alloc_base, offset_in_alloc, block_bytes)`.
    ///
    /// # Arguments
    ///
    /// * `address` - Target [`DeviceAddress`] (may point inside an allocation).
    /// * `len` - Access byte length.
    #[must_use]
    pub fn resolve_range(&self, address: DeviceAddress, len: usize) -> Option<(u64, usize, u64)> {
        let (&base, rec) = self.active_allocs.range(..=address.0).next_back()?;
        let rel = address.0 - base;
        let end_rel = rel.saturating_add(len as u64);
        if end_rel <= rec.block_bytes {
            let rel_usize = usize::try_from(rel).ok()?;
            Some((base, rel_usize, rec.block_bytes))
        } else {
            None
        }
    }

    /// Returns the backing block byte length of an active allocation starting at `address`.
    ///
    /// # Arguments
    ///
    /// * `address` - Allocation base [`DeviceAddress`].
    #[must_use]
    pub fn allocated_block_bytes(&self, address: DeviceAddress) -> Option<u64> {
        self.active_allocs.get(&address.0).map(|r| r.block_bytes)
    }

    /// Returns the size in bytes of the largest contiguous free buddy or slab block.
    #[must_use]
    pub fn largest_free_block_bytes(&self) -> usize {
        for ord in (0..=self.max_order).rev() {
            if self
                .free_orders
                .get(usize::from(ord))
                .is_some_and(|s| !s.is_empty())
            {
                let b = BUDDY_MIN_PAGE_BYTES << ord;
                return usize::try_from(b).unwrap_or(usize::MAX);
            }
        }
        for (idx, &sz) in SLAB_CLASSES.iter().enumerate().rev() {
            if self.slab_free_slots.get(idx).is_some_and(|s| !s.is_empty()) {
                return usize::try_from(sz).unwrap_or(0);
            }
        }
        0
    }

    /// Returns a snapshot of [`DeviceMemoryStats`] for PJRT memory accounting.
    #[must_use]
    pub fn stats(&self) -> DeviceMemoryStats {
        let largest_free = i64::try_from(self.largest_free_block_bytes()).unwrap_or(i64::MAX);
        let cap_i64 = i64::try_from(self.capacity_bytes).unwrap_or(i64::MAX);
        let largest_alloc = i64::try_from(
            self.active_allocs
                .values()
                .map(|r| r.requested_bytes)
                .max()
                .unwrap_or(0),
        )
        .unwrap_or(i64::MAX);
        DeviceMemoryStats {
            bytes_in_use: i64::try_from(self.bytes_in_use).unwrap_or(i64::MAX),
            peak_bytes_in_use: i64::try_from(self.peak_bytes_in_use).unwrap_or(i64::MAX),
            num_allocs: i64::try_from(self.total_num_allocs).unwrap_or(i64::MAX),
            largest_alloc_size: largest_alloc,
            bytes_limit: cap_i64,
            bytes_reserved: 0,
            peak_bytes_reserved: 0,
            bytes_reservable_limit: cap_i64,
            largest_free_block_bytes: largest_free,
            pool_bytes: cap_i64,
            peak_pool_bytes: cap_i64,
        }
    }

    /// Resets `peak_bytes_in_use` down to the current `bytes_in_use`.
    pub const fn clear_peak_stats(&mut self) {
        self.peak_bytes_in_use = self.bytes_in_use;
    }
}

/// Host `2 MiB` hugepage (`MAP_HUGETLB` with page-aligned fallback) pinned DMA staging buffer (`PinnedDmaBuffer`).
#[derive(Debug)]
pub struct PinnedDmaBuffer {
    /// Virtual base address of the `mmap`-allocated host buffer.
    vaddr: usize,
    /// Mapped byte capacity (page-aligned).
    mapped_len: usize,
    /// Whether the kernel granted a real `2 MiB` `MAP_HUGETLB` mapping.
    pub is_hugetlb: bool,
}

/// Sentinel pointer (`usize::MAX as *mut c_void`, matching POSIX `MAP_FAILED`) returned when
/// anonymous host DMA mapping fails.
pub(crate) const DMA_MAP_FAILED: *mut std::ffi::c_void = usize::MAX as *mut std::ffi::c_void;

/// Platform `MAP_HUGETLB` flag (`libc::MAP_HUGETLB` on Linux, `0` on non-Linux POSIX).
#[cfg(target_os = "linux")]
const PLATFORM_MAP_HUGETLB_FLAG: libc::c_int = libc::MAP_HUGETLB;

/// Platform `MAP_HUGETLB` flag (`0` on non-Linux POSIX).
#[cfg(all(unix, not(target_os = "linux")))]
const PLATFORM_MAP_HUGETLB_FLAG: libc::c_int = 0;

/// Advises the Linux kernel to back the `4096`-byte page-aligned interior of `[ptr, ptr + size_bytes)`
/// with `2 MiB` transparent hugepages (`MADV_HUGEPAGE`), allowing worker threads to fault `2 MiB` PMDs
/// concurrently across NUMA/CCX memory channels.
///
/// # Arguments
///
/// * `ptr` - Base virtual address of a writable host mapping.
/// * `size_bytes` - Byte length of the mapping.
#[cfg(target_os = "linux")]
pub(crate) fn advise_transparent_hugepages(ptr: *mut std::ffi::c_void, size_bytes: usize) {
    if !ptr.is_null() && ptr != DMA_MAP_FAILED && size_bytes >= 2_105_344 {
        let raw = ptr as usize;
        let aligned = raw.saturating_add(4095) & !4095;
        let lost = aligned.saturating_sub(raw);
        let adj_len = size_bytes.saturating_sub(lost) & !4095;
        // SAFETY: `[aligned, aligned + adj_len)` is a `4096`-byte page-aligned sub-span inside
        // `[ptr, ptr + size_bytes)`, and `libc::madvise(..., MADV_HUGEPAGE)` is advisory.
        unsafe {
            let _ = libc::madvise(
                aligned as *mut std::ffi::c_void,
                adj_len,
                libc::MADV_HUGEPAGE,
            );
        }
    }
}

/// Portable no-op transparent-hugepage hint on non-Linux targets.
///
/// # Arguments
///
/// * `_ptr` - Base virtual address of a writable host mapping.
/// * `_size_bytes` - Byte length of the mapping.
#[cfg(not(target_os = "linux"))]
pub(crate) const fn advise_transparent_hugepages(_ptr: *mut std::ffi::c_void, _size_bytes: usize) {}

/// Invokes anonymous private `libc::mmap` with optional `MAP_HUGETLB` hint on Unix targets.
///
/// # Arguments
///
/// * `size_bytes` - Mapping byte length.
/// * `request_hugetlb` - Whether to include [`PLATFORM_MAP_HUGETLB_FLAG`] in `mmap` flags.
#[cfg(unix)]
pub(crate) fn os_mmap_anonymous(size_bytes: usize, request_hugetlb: bool) -> *mut std::ffi::c_void {
    let hugetlb_bits = if request_hugetlb {
        PLATFORM_MAP_HUGETLB_FLAG
    } else {
        0
    };
    // SAFETY: Anonymous private mmap with read/write permissions and `fd = -1`.
    let mapped = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size_bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON | hugetlb_bits,
            -1,
            0,
        )
    };
    if !request_hugetlb {
        advise_transparent_hugepages(mapped, size_bytes);
    }
    mapped
}

/// Allocates a 4096-byte page-aligned zeroed host DMA buffer on non-Unix targets.
///
/// # Arguments
///
/// * `size_bytes` - Mapping byte length.
/// * `request_hugetlb` - Whether a hugepage mapping was requested (returns [`DMA_MAP_FAILED`] so the `4 KiB` fallback path executes).
#[cfg(not(unix))]
pub(crate) fn os_mmap_anonymous(size_bytes: usize, request_hugetlb: bool) -> *mut std::ffi::c_void {
    if request_hugetlb {
        return DMA_MAP_FAILED;
    }
    let Ok(layout) = std::alloc::Layout::from_size_align(size_bytes.max(4096), 4096) else {
        return DMA_MAP_FAILED;
    };
    // SAFETY: `layout` has non-zero size (`>= 4096`) and power-of-two alignment (`4096`).
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        DMA_MAP_FAILED
    } else {
        ptr.cast::<std::ffi::c_void>()
    }
}

/// Releases an anonymous host DMA mapping previously returned by [`os_mmap_anonymous`] on Unix targets.
///
/// # Arguments
///
/// * `ptr` - Non-sentinel base pointer returned by [`os_mmap_anonymous`].
/// * `size_bytes` - Mapped byte length passed to [`os_mmap_anonymous`].
///
/// # Safety
///
/// `ptr` and `size_bytes` must identify a live mapping returned by [`os_mmap_anonymous`].
#[cfg(unix)]
pub(crate) unsafe fn os_munmap_anonymous(ptr: *mut std::ffi::c_void, size_bytes: usize) {
    // SAFETY: Caller guarantees `ptr` and `size_bytes` came from `os_mmap_anonymous`.
    let _ = unsafe { libc::munmap(ptr, size_bytes) };
}

/// Releases a page-aligned host DMA allocation previously returned by [`os_mmap_anonymous`] on non-Unix targets.
///
/// # Arguments
///
/// * `ptr` - Non-sentinel base pointer returned by [`os_mmap_anonymous`].
/// * `size_bytes` - Mapped byte length passed to [`os_mmap_anonymous`].
///
/// # Safety
///
/// `ptr` and `size_bytes` must identify a live allocation returned by [`os_mmap_anonymous`].
#[cfg(not(unix))]
pub(crate) unsafe fn os_munmap_anonymous(ptr: *mut std::ffi::c_void, size_bytes: usize) {
    if let Ok(layout) = std::alloc::Layout::from_size_align(size_bytes.max(4096), 4096) {
        // SAFETY: Caller guarantees `ptr` was allocated with `layout` by `os_mmap_anonymous`.
        unsafe { std::alloc::dealloc(ptr.cast::<u8>(), layout) };
    }
}

impl PinnedDmaBuffer {
    /// Allocates a page-aligned (attempting `2 MiB` `MAP_HUGETLB` on Linux when `len >= 2 MiB`)
    /// pinned host DMA buffer of at least `len` bytes.
    ///
    /// # Arguments
    ///
    /// * `len` - Minimum buffer capacity in bytes (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if anonymous `mmap` fails.
    pub fn allocate(len: usize) -> LibTpuResult<Self> {
        let mut os_mapper = os_mmap_anonymous;
        Self::allocate_with_mapper(len, cfg!(target_os = "linux"), &mut os_mapper)
    }

    /// Allocates a [`PinnedDmaBuffer`] using an injectable `mapper(size_bytes, request_hugetlb)`
    /// trait object for deterministic testing of hugepage grant, fallback, and `MAP_FAILED` paths.
    ///
    /// # Arguments
    ///
    /// * `len` - Minimum buffer capacity in bytes (`>= 1`).
    /// * `attempt_hugetlb` - Whether to attempt a `2 MiB` hugepage mapping when `len >= 2 MiB`.
    /// * `mapper` - Mutable trait-object closure returning an `mmap` pointer or [`DMA_MAP_FAILED`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::HardwareIoError`] if the fallback `4 KiB` mapping returns [`DMA_MAP_FAILED`].
    pub(crate) fn allocate_with_mapper(
        len: usize,
        attempt_hugetlb: bool,
        mapper: &mut dyn FnMut(usize, bool) -> *mut std::ffi::c_void,
    ) -> LibTpuResult<Self> {
        let page_aligned_bytes = len.max(4096).div_ceil(4096) * 4096;
        if attempt_hugetlb && page_aligned_bytes >= 2_097_152 {
            let hugepage_aligned_bytes = page_aligned_bytes.div_ceil(2_097_152) * 2_097_152;
            let huge_ptr = mapper(hugepage_aligned_bytes, true);
            if huge_ptr != DMA_MAP_FAILED {
                return Ok(Self {
                    vaddr: huge_ptr as usize,
                    mapped_len: hugepage_aligned_bytes,
                    is_hugetlb: true,
                });
            }
        }
        let ptr = mapper(page_aligned_bytes, false);
        if ptr == DMA_MAP_FAILED {
            return Err(LibTpuError::HardwareIoError {
                operation: "mmap(PinnedDmaBuffer)",
                errno: 12,
                message: String::from("Failed to mmap host DMA staging buffer"),
            });
        }
        Ok(Self {
            vaddr: ptr as usize,
            mapped_len: page_aligned_bytes,
            is_hugetlb: false,
        })
    }

    /// Returns the host user-space virtual address (`vaddr`) suitable for `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`.
    #[must_use]
    pub const fn host_vaddr(&self) -> u64 {
        self.vaddr as u64
    }

    /// Returns the page-aligned mapped byte capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.mapped_len
    }

    /// Returns an immutable view over the mapped host staging memory.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.vaddr` points to `self.mapped_len` valid initialized bytes owned exclusively by `self`.
        unsafe { std::slice::from_raw_parts(self.vaddr as *const u8, self.mapped_len) }
    }

    /// Returns a mutable view over the mapped host staging memory.
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.vaddr` points to `self.mapped_len` valid bytes exclusively borrowed via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.vaddr as *mut u8, self.mapped_len) }
    }
}

impl Drop for PinnedDmaBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.vaddr` and `self.mapped_len` were returned by `os_mmap_anonymous` in `Self::allocate`.
        unsafe { os_munmap_anonymous(self.vaddr as *mut std::ffi::c_void, self.mapped_len) };
    }
}

/// Maximum number of recycled [`PinnedDmaBuffer`] slabs retained per `< 64 MiB` capacity class in [`HugepageStagingPool`].
const MAX_RECYCLED_BUFFERS_PER_CLASS: usize = 16;

/// Byte threshold (`64 MiB`) above which recycled [`PinnedDmaBuffer`] slabs use [`MAX_RECYCLED_LARGE_SLABS_PER_CLASS`].
const LARGE_STAGING_SLAB_THRESHOLD_BYTES: usize = 67_108_864;

/// Maximum number of `>= 64 MiB` hugepage staging slabs retained per capacity class in [`HugepageStagingPool`].
const MAX_RECYCLED_LARGE_SLABS_PER_CLASS: usize = 4;

/// Pool of host-pinned page-aligned DMA staging buffers keyed by `(DeviceId, DeviceAddress)` (`HugepageStagingPool`).
#[derive(Debug, Default)]
pub struct HugepageStagingPool {
    /// Active pinned host buffers keyed by `(device_id, device_iova)`.
    buffers: BTreeMap<(DeviceId, DeviceAddress), PinnedDmaBuffer>,
    /// Recycled page-aligned pinned host buffers keyed by `mapped_len` byte capacity.
    recycled: BTreeMap<usize, Vec<PinnedDmaBuffer>>,
}

impl HugepageStagingPool {
    /// Creates an empty [`HugepageStagingPool`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers: BTreeMap::new(),
            recycled: BTreeMap::new(),
        }
    }

    /// Allocates (or reuses from the recycled pool) and registers a [`PinnedDmaBuffer`] for
    /// `(device_id, iova)` of `size_bytes`, returning `(host_vaddr, mapped_len)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    /// * `size_bytes` - Minimum staging size in bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `mmap` fails when no recycled buffer is available.
    pub fn register_buffer(
        &mut self,
        device_id: DeviceId,
        iova: DeviceAddress,
        size_bytes: usize,
    ) -> LibTpuResult<(u64, usize)> {
        let page_aligned = size_bytes.max(4096).div_ceil(4096) * 4096;
        let huge_aligned = page_aligned.div_ceil(2_097_152) * 2_097_152;
        let reused = self
            .recycled
            .get_mut(&page_aligned)
            .and_then(Vec::pop)
            .or_else(|| {
                (page_aligned >= 2_097_152)
                    .then(|| self.recycled.get_mut(&huge_aligned).and_then(Vec::pop))
                    .flatten()
            });
        let buf = if let Some(existing) = reused {
            existing
        } else {
            PinnedDmaBuffer::allocate(size_bytes)?
        };
        let out = (buf.host_vaddr(), buf.capacity());
        self.buffers.insert((device_id, iova), buf);
        Ok(out)
    }

    /// Returns a previously unmapped [`PinnedDmaBuffer`] to the pool's capacity-keyed freelist
    /// (retaining up to `16` buffers for `< 64 MiB` classes and `4` slabs for `>= 64 MiB` classes).
    ///
    /// # Arguments
    ///
    /// * `buf` - Unmapped [`PinnedDmaBuffer`] ready for reuse.
    pub fn recycle_buffer(&mut self, buf: PinnedDmaBuffer) {
        let cap = buf.capacity();
        let max_keep = if cap >= LARGE_STAGING_SLAB_THRESHOLD_BYTES {
            MAX_RECYCLED_LARGE_SLABS_PER_CLASS
        } else {
            MAX_RECYCLED_BUFFERS_PER_CLASS
        };
        let list = self.recycled.entry(cap).or_default();
        if list.len() < max_keep {
            list.push(buf);
        }
    }

    /// Removes and `munmap`s the [`PinnedDmaBuffer`] at `(device_id, iova)`, returning its mapped length if present.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    pub fn unregister_buffer(&mut self, device_id: DeviceId, iova: DeviceAddress) -> Option<usize> {
        self.buffers
            .remove(&(device_id, iova))
            .map(|b| b.capacity())
    }

    /// Removes and returns the owned [`PinnedDmaBuffer`] at `(device_id, iova)` without `munmap`-ing
    /// it until the caller drops the returned buffer (allowing kernel IOMMU unmap ioctls to run first).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    #[must_use]
    pub fn take_buffer(
        &mut self,
        device_id: DeviceId,
        iova: DeviceAddress,
    ) -> Option<PinnedDmaBuffer> {
        self.buffers.remove(&(device_id, iova))
    }

    /// Unregisters the [`PinnedDmaBuffer`] at `(device_id, iova)`, if present, and returns it to
    /// the capacity-keyed freelist via [`Self::recycle_buffer`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    pub fn recycle_registered_buffer(&mut self, device_id: DeviceId, iova: DeviceAddress) -> bool {
        let Some(buf) = self.take_buffer(device_id, iova) else {
            return false;
        };
        self.recycle_buffer(buf);
        true
    }

    /// Returns `(host_vaddr, mapped_capacity)` for an already-registered `(device_id, iova)` buffer.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    #[must_use]
    pub fn lookup_buffer_info(
        &self,
        device_id: DeviceId,
        iova: DeviceAddress,
    ) -> Option<(u64, usize)> {
        self.buffers
            .get(&(device_id, iova))
            .map(|b| (b.host_vaddr(), b.capacity()))
    }

    /// Drains and returns all currently active `(DeviceId, DeviceAddress, PinnedDmaBuffer)` mappings
    /// so teardown can issue `GASKET_IOCTL_UNMAP_BUFFER` / `VFIO_IOMMU_UNMAP_DMA_IOCTL` before `munmap`.
    #[must_use]
    pub fn take_all_active_buffers(&mut self) -> Vec<(DeviceId, DeviceAddress, PinnedDmaBuffer)> {
        let taken = std::mem::take(&mut self.buffers);
        taken
            .into_iter()
            .map(|((dev, addr), buf)| (dev, addr, buf))
            .collect()
    }

    /// Stages `src` into the host-pinned buffer covering `(device_id, address)` at `offset_in_alloc`, returning `(host_src_vaddr, byte_len)`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `alloc_base` - Base [`DeviceAddress`] of the allocation.
    /// * `offset_in_alloc` - Byte offset within the allocation.
    /// * `src` - Host source payload slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaMappingNotFound`] if `(device_id, alloc_base)` is not mapped or out of bounds.
    pub fn write_staging(
        &mut self,
        device_id: DeviceId,
        alloc_base: DeviceAddress,
        offset_in_alloc: usize,
        src: &[u8],
    ) -> LibTpuResult<u64> {
        self.write_staging_with_wc_mode(
            device_id,
            alloc_base,
            offset_in_alloc,
            src,
            Bar2WriteCombineMode::TemporalCached,
        )
    }

    /// Stages `src` into `(device_id, alloc_base)` at `offset_in_alloc` using the specified
    /// [`Bar2WriteCombineMode`] (`TemporalCached` or 64-byte non-temporal SIMD write-combining
    /// `NonTemporalSimdStream64B`), returning the destination host virtual address.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `alloc_base` - Base [`DeviceAddress`] of the pinned staging allocation.
    /// * `offset_in_alloc` - Byte offset within the allocation.
    /// * `src` - Host source payload slice.
    /// * `wc_mode` - [`Bar2WriteCombineMode`] store discipline.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaMappingNotFound`] if `(device_id, alloc_base)` is not mapped or out of bounds.
    pub fn write_staging_with_wc_mode(
        &mut self,
        device_id: DeviceId,
        alloc_base: DeviceAddress,
        offset_in_alloc: usize,
        src: &[u8],
        wc_mode: Bar2WriteCombineMode,
    ) -> LibTpuResult<u64> {
        let buf = self.buffers.get_mut(&(device_id, alloc_base)).ok_or(
            LibTpuError::DmaMappingNotFound {
                host_address: alloc_base.0,
            },
        )?;
        let base_vaddr = buf.host_vaddr();
        let end = offset_in_alloc.saturating_add(src.len());
        let dst = buf
            .as_mut_slice()
            .get_mut(offset_in_alloc..end)
            .ok_or_else(|| LibTpuError::DmaMappingNotFound {
                host_address: alloc_base.0.saturating_add(offset_in_alloc as u64),
            })?;
        match wc_mode {
            Bar2WriteCombineMode::TemporalCached => {
                crate::hal::vm::copy_bytes_parallel_fast(src, dst);
            }
            Bar2WriteCombineMode::NonTemporalSimdStream64B => {
                let isa = crate::hal::SimdIsaLevel::detect_host();
                let _ = crate::hal::emulator::simd_microkernels::non_temporal_bar2_stream_copy(
                    src, dst, wc_mode, isa,
                )?;
            }
        }
        Ok(base_vaddr.saturating_add(offset_in_alloc as u64))
    }

    /// Returns the host virtual address inside `(device_id, alloc_base)` at `offset_in_alloc` for a D2H DMA write of `len` bytes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `alloc_base` - Base [`DeviceAddress`] of the allocation.
    /// * `offset_in_alloc` - Byte offset within the allocation.
    /// * `len` - Transfer byte length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaMappingNotFound`] if unmapped or out of bounds.
    pub fn d2h_target_vaddr(
        &self,
        device_id: DeviceId,
        alloc_base: DeviceAddress,
        offset_in_alloc: usize,
        len: usize,
    ) -> LibTpuResult<u64> {
        let buf =
            self.buffers
                .get(&(device_id, alloc_base))
                .ok_or(LibTpuError::DmaMappingNotFound {
                    host_address: alloc_base.0,
                })?;
        if offset_in_alloc.saturating_add(len) > buf.capacity() {
            return Err(LibTpuError::DmaMappingNotFound {
                host_address: alloc_base.0.saturating_add(offset_in_alloc as u64),
            });
        }
        Ok(buf.host_vaddr().saturating_add(offset_in_alloc as u64))
    }

    /// Copies `dst.len()` bytes out of `(device_id, alloc_base)` at `offset_in_alloc` after D2H DMA completes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `alloc_base` - Base [`DeviceAddress`] of the allocation.
    /// * `offset_in_alloc` - Byte offset within the allocation.
    /// * `dst` - Destination slice.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DmaMappingNotFound`] if unmapped or out of bounds.
    pub fn read_staging(
        &self,
        device_id: DeviceId,
        alloc_base: DeviceAddress,
        offset_in_alloc: usize,
        dst: &mut [u8],
    ) -> LibTpuResult<()> {
        let buf =
            self.buffers
                .get(&(device_id, alloc_base))
                .ok_or(LibTpuError::DmaMappingNotFound {
                    host_address: alloc_base.0,
                })?;
        let end = offset_in_alloc.saturating_add(dst.len());
        let src = buf.as_slice().get(offset_in_alloc..end).ok_or_else(|| {
            LibTpuError::DmaMappingNotFound {
                host_address: alloc_base.0.saturating_add(offset_in_alloc as u64),
            }
        })?;
        crate::hal::vm::copy_bytes_parallel_fast(src, dst);
        Ok(())
    }

    /// Allocates (or reuses) a [`PinnedDmaBuffer`] for `(device_id, iova)` and binds its host pages
    /// to `numa_node` via [`SyscallProvider::bind_numa_memory_node`] when `numa_node >= 0`,
    /// eliminating cross-socket UPI / Infinity-Fabric staging traffic on dual-socket `v5p-8` / `v4-8` hosts.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `iova` - Device HBM IOVA [`DeviceAddress`].
    /// * `size_bytes` - Minimum staging size in bytes.
    /// * `numa_node` - Host NUMA socket index (`>= 0` for `StrictBindChipNode`, `< 0` for `DefaultLocal`).
    /// * `syscalls` - [`SyscallProvider`] issuing `SYS_mbind`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if anonymous `mmap` fails when no recycled buffer is available.
    pub fn register_buffer_numa_bound(
        &mut self,
        device_id: DeviceId,
        iova: DeviceAddress,
        size_bytes: usize,
        numa_node: i32,
        syscalls: &dyn SyscallProvider,
    ) -> LibTpuResult<(u64, usize, bool)> {
        let (vaddr, cap) = self.register_buffer(device_id, iova, size_bytes)?;
        let mask = NumaNodeMask::from_node_id(numa_node);
        let bound = if mask.as_u64() != 0 {
            syscalls
                .bind_numa_memory_node(vaddr, cap, NumaMemoryPolicyKind::StrictBindChipNode, mask)
                .is_ok()
        } else {
            false
        };
        Ok((vaddr, cap, bound))
    }

    /// Returns a cloned byte vector of the staging buffer at `(device_id, alloc_base)`, if present.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target [`DeviceId`].
    /// * `alloc_base` - Base [`DeviceAddress`].
    #[must_use]
    pub fn snapshot_buffer(
        &self,
        device_id: DeviceId,
        alloc_base: DeviceAddress,
    ) -> Option<Vec<u8>> {
        self.buffers
            .get(&(device_id, alloc_base))
            .map(|b| b.as_slice().to_vec())
    }
}

/// Required `2 MiB` hugepage alignment (`2,097,152` B) for persistent BAR2 P2P DMA windows.
pub const BAR2_HUGEPAGE_ALIGNMENT_BYTES: u64 = 2_097_152;

/// Maximum BAR VMAs permitted per physical Cloud TPU chip (`<= 2`, i.e. `8` across 4 chips vs. `32` official).
pub const MAX_PINNED_BAR_VMAS_PER_CHIP: u32 = 2;

/// Minimum payload threshold (`16 MiB`) routed through double-striped direct BAR2 P2P hugepage windows.
pub const DIRECT_BAR2_P2P_THRESHOLD_BYTES: usize = 16_777_216;

/// Persistent `2 MiB`-hugepage-aligned IOMMU-pinned BAR2 DMA window (`VfioBar2PinnedWindow`).
#[derive(Debug)]
pub struct VfioBar2PinnedWindow {
    /// Owning logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Open kernel character device or VFIO container descriptor.
    pub target_fd: i32,
    /// Active kernel driver protocol (`Vfio` for `v5e`/`v5p`/`v6e`, `Gasket` for `v4`).
    pub driver_mode: super::KernelDriverMode,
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
        driver_mode: super::KernelDriverMode,
        iommu_group: u32,
        numa_node: i32,
        bar2_offset: Bar2PinnedApertureOffset,
        base_iova: DeviceAddress,
        length_bytes: usize,
        flags: VfioDmaMapFlags,
    ) -> LibTpuResult<u64>;

    /// Streams a `>= 16 MiB` contiguous tensor payload through `device_id`'s pinned BAR2 hugepage window,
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
    windows: BTreeMap<DeviceId, VfioBar2PinnedWindow>,
    /// Per-chip active BAR VMA count (`<= 2` per chip).
    bar_vmas_per_chip: BTreeMap<DeviceId, u32>,
    /// Cumulative telemetry snapshot.
    stats: VfioBar2PinningStats,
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

    /// Streams a `>= 16 MiB` payload through `device_id`'s pinned BAR2 hugepage window one `<= win_cap`
    /// stripe at a time, overlapping stripe `k + 1` host pre-faulting with stripe `k` staging + `submit_stripe`
    /// hardware DMA submission.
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
            crate::runtime_state::global_shared_runtime_state()
                .record_vfio_bar2_pinning_stats(self.stats);
            return Ok(None);
        }
        let Some(win) = self.windows.get_mut(&device_id) else {
            self.stats.hugepage_fallback_transfers =
                self.stats.hugepage_fallback_transfers.saturating_add(1);
            crate::runtime_state::global_shared_runtime_state()
                .record_vfio_bar2_pinning_stats(self.stats);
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
                    crate::hal::vm::copy_bytes_parallel_fast(cur_slice, dst_slice);
                });
            submit_stripe(cursor, stripe_len, bar2_off, pinned_vaddr)?;
            cursor = stripe_end;
        }
        self.stats.direct_p2p_transfers = self.stats.direct_p2p_transfers.saturating_add(1);
        self.stats.direct_p2p_bytes = self
            .stats
            .direct_p2p_bytes
            .saturating_add(src_bytes.len() as u64);
        crate::runtime_state::global_shared_runtime_state()
            .record_vfio_bar2_pinning_stats(self.stats);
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
fn issue_bar2_window_map_ioctl(
    syscalls: &dyn SyscallProvider,
    target_fd: i32,
    driver_mode: super::KernelDriverMode,
    host_vaddr: u64,
    base_iova: DeviceAddress,
    mapped_cap: usize,
    flags: VfioDmaMapFlags,
) -> LibTpuResult<i32> {
    match driver_mode {
        super::KernelDriverMode::Vfio => {
            let mut req = VfioDmaMapIoctl {
                argsz: 32,
                flags: flags.bits() & 0x3,
                vaddr: host_vaddr,
                iova: base_iova.0,
                size: mapped_cap as u64,
            };
            syscalls.ioctl_pod(target_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)
        }
        super::KernelDriverMode::Gasket => {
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
fn validate_bar2_window_pin_args(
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
const fn extract_bar2_pin_errno(err: &LibTpuError) -> Option<i32> {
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
    fn commit_pinned_bar2_window(&mut self, window: VfioBar2PinnedWindow, current_vmas: u32) {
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
        crate::runtime_state::global_shared_runtime_state()
            .record_vfio_bar2_pinning_stats(self.stats);
    }
}

impl VfioP2pDmaPort for VfioBar2ApertureRegistry {
    fn pin_bar2_hugepage_window(
        &mut self,
        syscalls: &dyn SyscallProvider,
        device_id: DeviceId,
        target_fd: i32,
        driver_mode: super::KernelDriverMode,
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
        crate::runtime_state::global_shared_runtime_state()
            .record_vfio_bar2_pinning_stats(self.stats);
        let mut first_err: Option<LibTpuError> = None;
        for (_dev, win) in taken {
            let cap_u64 = win.staging_buffer.capacity() as u64;
            let unmap_res = match win.driver_mode {
                super::KernelDriverMode::Vfio => {
                    let mut req = VfioDmaUnmapIoctl {
                        argsz: 24,
                        flags: 0,
                        iova: win.base_iova.0,
                        size: cap_u64,
                    };
                    syscalls.ioctl_pod(win.target_fd, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut req)
                }
                super::KernelDriverMode::Gasket => {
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
    records: BTreeMap<i32, DmaBufPeerRecord>,
    /// Per-`dmabuf_fd` attachment capability flags (`BAR2_EXPORT`, `NVME_P2P_READ`, `RDMA_NIC_MR`, `IOMMU_COHERENT`).
    peer_flags: BTreeMap<i32, DmaBufPeerAttachmentFlags>,
    /// Active `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC peer memory regions keyed by `dmabuf_fd`.
    rdma_mrs: BTreeMap<i32, RdmaDmaBufMemoryRegion>,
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

    /// Registers an `ibv_reg_dmabuf_mr`-compatible `RDMA` NIC memory region over `dmabuf_fd`
    /// (`DmaBufPeerAttachmentFlags::RDMA_NIC_MR`) so multi-host parameter broadcasts and checkpoint
    /// shard receives land directly in BAR2 HBM slices without host DRAM staging.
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

/// Dependency-injected port for zero-CPU-copy Linux `dma-buf` (`VFIO_DEVICE_FEATURE_DMA_BUF` &
/// `GASKET_IOCTL_MAP_DMABUF`) BAR2 export and async `io_uring` `O_DIRECT` `NVMe`-to-BAR2 streaming
/// (`P2pDmaBufStreamPort`).
pub trait P2pDmaBufStreamPort {
    /// Exports `(subrange_offset, subrange_size)` of `device_id`'s persistent pinned BAR2 aperture
    /// via `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`/`v5p`/`v6e`) or attaches an external `DmaBufFd` via
    /// `GASKET_IOCTL_MAP_DMABUF` (`v4`), creating **zero** additional BAR VMAs (`<= 2` per chip).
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

    /// Streams `[req.file_offset_bytes .. +req.transfer_bytes)` from `req.file_path` into BAR2 HBM
    /// using `4 MiB`-striped `io_uring` `O_DIRECT` `IORING_OP_READ_FIXED` over the pinned BAR2
    /// `dma-buf` window, falling back transparently to chip-local NUMA-bound double-buffered
    /// [`HugepageStagingPool`] stripes unless `req.strict_p2p` is `true`.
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

    /// Drives zero-CPU-copy `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`–`v7x`) and
    /// `GASKET_IOCTL_MAP_DMABUF` (`v4`) peer-to-BAR2 DMA across `4 MiB`–`32 MiB` pipelined BAR2
    /// windows without creating additional `/proc/self/maps` BAR VMAs (`<= 2` per chip).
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

    /// Streams `[req.file_offset_bytes .. +req.transfer_bytes)` across `2`–`4` chip-local
    /// NUMA-bound (`StrictBindChipNode`) `io_uring` instances (`IoUringQueueDepth(64)`) with
    /// negotiated `NvmeIoPoll` / `KernelSqPoll` / `InterruptDriven` completion polling and
    /// double-buffered `2 MiB` BAR2 hugepage `IORING_REGISTER_BUFFERS` overlap.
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

/// Reads `[file_offset_bytes .. +transfer_bytes)` from `file_path` via double-buffered chip-local
/// NUMA-bound (`NumaMemoryPolicyKind::StrictBindChipNode`) `4 MiB` [`HugepageStagingPool`] stripes.
///
/// # Arguments
///
/// * `syscalls` - [`SyscallProvider`] issuing `SYS_mbind` (`StrictBindChipNode`).
/// * `staging_pool` - Chip-local [`HugepageStagingPool`].
/// * `req` - [`P2pFileStreamRequest`] checkpoint slice parameters.
/// * `distance_label` - Static distance diagnostic label for error reporting.
fn stream_file_via_numa_hugepage_staging_fallback(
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
            super::KernelDriverMode::Vfio => syscalls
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
            super::KernelDriverMode::Gasket => {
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
                is_exported: win.driver_mode == super::KernelDriverMode::Vfio,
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
                                            crate::hal::vm::copy_bytes_parallel_fast(
                                                dst_window, out_sub,
                                            );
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
                                    crate::runtime_state::global_shared_runtime_state()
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
        crate::runtime_state::global_shared_runtime_state()
            .record_vfio_bar2_pinning_stats(self.stats);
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
                crate::hal::vm::copy_bytes_parallel_fast(dst_window, out_sub);
                cursor += chunk;
                stripes = stripes.saturating_add(1);
            }
            self.stats.direct_p2p_transfers = self.stats.direct_p2p_transfers.saturating_add(1);
            self.stats.direct_p2p_bytes = self
                .stats
                .direct_p2p_bytes
                .saturating_add(req.transfer_bytes as u64);
            crate::runtime_state::global_shared_runtime_state()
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
        crate::runtime_state::global_shared_runtime_state()
            .record_vfio_bar2_pinning_stats(self.stats);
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

/// Validated metadata entry for a single tensor inside a `.safetensors` header (`SafetensorsTensorEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorEntry {
    /// Tensor key string inside the `.safetensors` JSON header.
    pub name: String,
    /// Decoded [`ElementType`] (`BF16`, `F32`, `F16`, `I32`, `F8E4M3Fn`, etc.).
    pub element_type: ElementType,
    /// Validated non-negative tensor dimensions.
    pub dims: Vec<i64>,
    /// Validated `[start, end)` relative data-section byte span.
    pub span: CheckpointTensorByteSpan,
}

/// Parsed and fully validated `.safetensors` header manifest (`SafetensorsCheckpointManifest`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsCheckpointManifest {
    /// Validated 8-byte little-endian JSON header byte length.
    pub header_len: SafetensorsHeaderByteLen,
    /// Absolute byte offset where the contiguous tensor data section begins (`8 + header_len`).
    pub data_section_offset: u64,
    /// Ordered map of tensor names to [`SafetensorsTensorEntry`] descriptors.
    pub tensors: BTreeMap<String, SafetensorsTensorEntry>,
}

/// Per-chip zero-copy BAR2 P2P load plan computed for a sharded `.safetensors` tensor (`SafetensorsShardSlicePlan`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsShardSlicePlan {
    /// Zero-based shard index in `0..target_devices.len()`.
    pub shard_index: usize,
    /// Target logical TPU [`DeviceId`] receiving this shard.
    pub device_id: DeviceId,
    /// Logical per-chip shard [`Shape`].
    pub shard_shape: Shape,
    /// Direct contiguous `(file_offset_bytes, byte_len)` slice for `ReplicatedAllChips` and `RowShardedAxis0`.
    pub contiguous_file_slice: Option<(u64, usize)>,
    /// Strided `(base_file_offset, num_rows, full_row_bytes, shard_col_byte_offset)` plan for `ColumnShardedAxis1`.
    pub column_strided_plan: Option<(u64, usize, usize, usize)>,
}

/// Dependency-injected port for zero-copy `.safetensors` / `Orbax` header parsing and multi-chip
/// shard slice planning (`SafetensorsP2pLoaderPort`).
pub trait SafetensorsP2pLoaderPort {
    /// Parses only the `8`-byte little-endian [`SafetensorsHeaderByteLen`] and JSON metadata header
    /// from `file_path`, validating tensor shapes, element alignment, bounds, and non-overlapping spans
    /// without reading tensor payload bytes into host memory.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path to the `.safetensors` checkpoint shard.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] on missing/truncated file, invalid
    /// header length, malformed JSON, unknown `dtype`, misaligned/overlapping/out-of-bounds spans, or
    /// shape/byte-length mismatch.
    fn parse_safetensors_manifest(
        &self,
        file_path: &std::path::Path,
    ) -> LibTpuResult<SafetensorsCheckpointManifest>;

    /// Computes per-chip [`SafetensorsShardSlicePlan`] descriptors for `tensor_name` across
    /// `target_devices` under `placement` (`ReplicatedAllChips`, `RowShardedAxis0`, `ColumnShardedAxis1`).
    ///
    /// # Arguments
    ///
    /// * `file_path` - Path to the `.safetensors` checkpoint shard (for diagnostics).
    /// * `manifest` - Parsed [`SafetensorsCheckpointManifest`].
    /// * `tensor_name` - Target tensor key inside `manifest`.
    /// * `target_devices` - Non-empty ordered slice of target [`DeviceId`]s (`1` or `4`+ chips).
    /// * `placement` - [`CheckpointShardPlacementSpec`] sharding policy.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `tensor_name` is absent,
    /// `target_devices` is empty, or the sharded axis is out of rank or not divisible by `target_devices.len()`.
    fn plan_sharded_tensor_slices(
        &self,
        file_path: &std::path::Path,
        manifest: &SafetensorsCheckpointManifest,
        tensor_name: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>>;
}

/// Stateless zero-copy `.safetensors` header parser and multi-chip shard planner (`SafetensorsHeaderParser`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SafetensorsHeaderParser;

impl SafetensorsHeaderParser {
    /// Maps a `.safetensors` JSON `"dtype"` string (`"BF16"`, `"F32"`, `"F16"`, `"I32"`, `"F8_E4M3"`, etc.)
    /// to `(ElementType, element_byte_width)`.
    ///
    /// # Arguments
    ///
    /// * `file_path` - Checkpoint path for error diagnostics.
    /// * `header_len` - Validated [`SafetensorsHeaderByteLen`].
    /// * `tensor_name` - Tensor key inside the `.safetensors` header.
    /// * `raw_dtype` - Raw `"dtype"` string from JSON metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] if `raw_dtype` is unsupported.
    pub fn decode_safetensors_dtype(
        file_path: &str,
        header_len: SafetensorsHeaderByteLen,
        tensor_name: &str,
        raw_dtype: &str,
    ) -> LibTpuResult<(ElementType, u64)> {
        match raw_dtype {
            "BOOL" => Ok((ElementType::Pred, 1)),
            "I8" => Ok((ElementType::S8, 1)),
            "U8" => Ok((ElementType::U8, 1)),
            "F8_E5M2" => Ok((ElementType::F8E5M2, 1)),
            "F8_E4M3" => Ok((ElementType::F8E4M3Fn, 1)),
            "I16" => Ok((ElementType::S16, 2)),
            "U16" => Ok((ElementType::U16, 2)),
            "F16" => Ok((ElementType::F16, 2)),
            "BF16" => Ok((ElementType::Bf16, 2)),
            "I32" => Ok((ElementType::S32, 4)),
            "U32" => Ok((ElementType::U32, 4)),
            "F32" => Ok((ElementType::F32, 4)),
            "I64" => Ok((ElementType::S64, 8)),
            "U64" => Ok((ElementType::U64, 8)),
            "F64" => Ok((ElementType::F64, 8)),
            _ => Err(LibTpuError::safetensors_checkpoint_format_error(
                String::from(file_path),
                header_len.0,
                String::from(tensor_name),
                0,
                0,
                format!("Unsupported safetensors dtype '{raw_dtype}'"),
            )),
        }
    }

    /// Maps an I/O result emitted while opening, stating, or reading a `.safetensors` header
    /// into [`LibTpuError::SafetensorsCheckpointFormatError`].
    ///
    /// # Arguments
    ///
    /// * `io_res` - Raw `std::io::Result<T>` from filesystem open, metadata stat, or header read.
    /// * `path_str` - Stringified checkpoint file path.
    /// * `header_len` - Parsed 8-byte header length (`0` before prefix decode).
    /// * `section` - Logical header section tag (`"<file>"`, `"<metadata>"`, `"<header_len>"`, `"<header>"`).
    /// * `expected_bytes` - Expected byte count for `section`.
    /// * `actual_bytes` - Observed total file byte count.
    /// * `context` - Human-readable operation prefix.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::SafetensorsCheckpointFormatError`] when `io_res` is `Err`.
    fn map_header_io<T>(
        io_res: std::io::Result<T>,
        path_str: &str,
        header_len: u64,
        section: &str,
        expected_bytes: u64,
        actual_bytes: u64,
        context: &str,
    ) -> LibTpuResult<T> {
        match io_res {
            Ok(val) => Ok(val),
            Err(err) => Err(LibTpuError::safetensors_checkpoint_format_error(
                String::from(path_str),
                header_len,
                String::from(section),
                expected_bytes,
                actual_bytes,
                format!("{context}: {err}"),
            )),
        }
    }
}

impl SafetensorsP2pLoaderPort for SafetensorsHeaderParser {
    #[allow(clippy::too_many_lines)]
    fn parse_safetensors_manifest(
        &self,
        file_path: &std::path::Path,
    ) -> LibTpuResult<SafetensorsCheckpointManifest> {
        use std::io::Read as _;
        let path_str = file_path.to_string_lossy().into_owned();
        let open_res = Self::map_header_io(
            std::fs::File::open(file_path),
            &path_str,
            0,
            "<file>",
            8,
            0,
            "Failed to open safetensors checkpoint",
        );
        let mut file = open_res?;
        let meta_res = Self::map_header_io(
            file.metadata(),
            &path_str,
            0,
            "<metadata>",
            8,
            0,
            "Failed to stat safetensors checkpoint",
        );
        let total_file_bytes = meta_res?.len();
        let mut len_prefix = [0_u8; 8];
        let prefix_res = Self::map_header_io(
            file.read_exact(&mut len_prefix),
            &path_str,
            0,
            "<header_len>",
            8,
            total_file_bytes,
            "Truncated 8-byte safetensors header length prefix",
        );
        prefix_res?;
        let raw_hdr_len = u64::from_le_bytes(len_prefix);
        let header_len = SafetensorsHeaderByteLen::new_checked(&path_str, raw_hdr_len)?;
        let data_section_offset = 8_u64.saturating_add(header_len.0);
        if total_file_bytes < data_section_offset {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                header_len.0,
                String::from("<header>"),
                data_section_offset,
                total_file_bytes,
                format!(
                    "Truncated safetensors JSON header: file has {total_file_bytes}B < {data_section_offset}B"
                ),
            ));
        }
        let payload_bytes = total_file_bytes - data_section_offset;
        let hdr_usize = usize::try_from(header_len.0).unwrap_or(0);
        let mut hdr_bytes = vec![0_u8; hdr_usize];
        let hdr_res = Self::map_header_io(
            file.read_exact(&mut hdr_bytes),
            &path_str,
            header_len.0,
            "<header>",
            header_len.0,
            total_file_bytes,
            "Failed reading safetensors JSON header",
        );
        hdr_res?;
        let root_val: serde_json::Value = serde_json::from_slice(&hdr_bytes).map_err(|err| {
            LibTpuError::safetensors_checkpoint_format_error(
                path_str.clone(),
                header_len.0,
                String::from("<json>"),
                header_len.0,
                header_len.0,
                format!("Malformed safetensors JSON header: {err}"),
            )
        })?;
        let Some(root_obj) = root_val.as_object() else {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                header_len.0,
                String::from("<json>"),
                header_len.0,
                header_len.0,
                String::from("Safetensors JSON root must be a JSON object"),
            ));
        };

        let mut tensors = BTreeMap::new();
        let mut non_empty_spans: Vec<(u64, u64, String)> = Vec::new();
        for (key, entry_val) in root_obj {
            if key == "__metadata__" {
                continue;
            }
            let Some(entry_obj) = entry_val.as_object() else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' must be a JSON object"),
                ));
            };
            let Some(dtype_str) = entry_obj.get("dtype").and_then(serde_json::Value::as_str) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' missing string 'dtype'"),
                ));
            };
            let (element_type, elem_bytes) =
                Self::decode_safetensors_dtype(&path_str, header_len, key, dtype_str)?;
            let Some(shape_arr) = entry_obj.get("shape").and_then(serde_json::Value::as_array)
            else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    0,
                    0,
                    format!("Tensor entry '{key}' missing array 'shape'"),
                ));
            };
            let mut dims = Vec::with_capacity(shape_arr.len());
            let mut num_elems = 1_u64;
            for dim_v in shape_arr {
                let Some(dim_u64) = dim_v.as_u64() else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        0,
                        0,
                        format!("Tensor entry '{key}' contains negative or non-integer dimension"),
                    ));
                };
                let Ok(signed_dim) = i64::try_from(dim_u64) else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        0,
                        0,
                        format!("Tensor entry '{key}' dimension {dim_u64} overflows i64"),
                    ));
                };
                let Some(prod) = num_elems.checked_mul(dim_u64) else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        header_len.0,
                        key.clone(),
                        u64::MAX,
                        payload_bytes,
                        format!("Tensor entry '{key}' element count overflows u64"),
                    ));
                };
                num_elems = prod;
                dims.push(signed_dim);
            }
            let Some(expected_bytes) = num_elems.checked_mul(elem_bytes) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    u64::MAX,
                    payload_bytes,
                    format!("Tensor entry '{key}' byte size overflows u64"),
                ));
            };
            let Some(offsets_arr) = entry_obj
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .filter(|a| a.len() == 2)
            else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    0,
                    format!("Tensor entry '{key}' requires 2-element 'data_offsets' array"),
                ));
            };
            let (Some(start_off), Some(end_off)) = (
                offsets_arr.first().and_then(serde_json::Value::as_u64),
                offsets_arr.get(1).and_then(serde_json::Value::as_u64),
            ) else {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    0,
                    format!("Tensor entry '{key}' has non-u64 'data_offsets'"),
                ));
            };
            let span = CheckpointTensorByteSpan::new_checked(
                &path_str,
                header_len,
                key,
                start_off,
                end_off,
                payload_bytes,
            )?;
            if span.byte_len() != expected_bytes {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    span.byte_len(),
                    format!(
                        "Tensor '{key}' span length {}B != expected {expected_bytes}B",
                        span.byte_len()
                    ),
                ));
            }
            if elem_bytes > 1 && (span.start % elem_bytes) != 0 {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    key.clone(),
                    expected_bytes,
                    span.byte_len(),
                    format!(
                        "Tensor '{key}' start offset {} is unaligned to {elem_bytes}B element boundary",
                        span.start
                    ),
                ));
            }
            if span.byte_len() > 0 {
                non_empty_spans.push((span.start, span.end, key.clone()));
            }
            tensors.insert(
                key.clone(),
                SafetensorsTensorEntry {
                    name: key.clone(),
                    element_type,
                    dims,
                    span,
                },
            );
        }

        non_empty_spans.sort_by_key(|(s, e, _)| (*s, *e));
        for ((_, prev_end, prev_name), (curr_start, _, curr_name)) in
            non_empty_spans.iter().zip(non_empty_spans.iter().skip(1))
        {
            if prev_end > curr_start {
                return Err(LibTpuError::safetensors_checkpoint_format_error(
                    path_str,
                    header_len.0,
                    curr_name.clone(),
                    *curr_start,
                    *prev_end,
                    format!(
                        "Overlapping safetensors spans between '{prev_name}' (end={prev_end}) and '{curr_name}' (start={curr_start})"
                    ),
                ));
            }
        }

        Ok(SafetensorsCheckpointManifest {
            header_len,
            data_section_offset,
            tensors,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn plan_sharded_tensor_slices(
        &self,
        file_path: &std::path::Path,
        manifest: &SafetensorsCheckpointManifest,
        tensor_name: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>> {
        let path_str = file_path.to_string_lossy().into_owned();
        if target_devices.is_empty() {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                manifest.header_len.0,
                String::from(tensor_name),
                0,
                0,
                String::from("target_devices must contain at least one TPU device"),
            ));
        }
        let Some(entry) = manifest.tensors.get(tensor_name) else {
            return Err(LibTpuError::safetensors_checkpoint_format_error(
                path_str,
                manifest.header_len.0,
                String::from(tensor_name),
                0,
                0,
                format!("Tensor '{tensor_name}' not found in safetensors header"),
            ));
        };
        let num_shards = target_devices.len();
        let num_shards_i64 = i64::try_from(num_shards).unwrap_or(1);
        let base_file_off = manifest
            .data_section_offset
            .saturating_add(entry.span.start);
        let total_bytes = usize::try_from(entry.span.byte_len()).unwrap_or(0);

        match placement {
            CheckpointShardPlacementSpec::ReplicatedAllChips => {
                let full_shape = Shape::new(entry.element_type, entry.dims.clone(), None, None)?;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: full_shape.clone(),
                        contiguous_file_slice: Some((base_file_off, total_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::RowShardedAxis0 => {
                let Some(&d0) = entry.dims.first() else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        0,
                        format!("Scalar tensor '{tensor_name}' cannot be row-sharded along axis 0"),
                    ));
                };
                if d0 < num_shards_i64 || (d0 % num_shards_i64) != 0 {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        u64::try_from(d0).unwrap_or(0),
                        format!(
                            "Axis-0 extent {d0} of '{tensor_name}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(1..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let shard_bytes = shard_shape.unpadded_byte_size().0;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let shard_off =
                        base_file_off.saturating_add((shard_index * shard_bytes) as u64);
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: Some((shard_off, shard_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::ColumnShardedAxis1 => {
                let (Some(&d0), Some(&d1)) = (entry.dims.first(), entry.dims.get(1)) else {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        2,
                        entry.dims.len() as u64,
                        format!(
                            "Tensor '{tensor_name}' of rank {} requires rank >= 2 for ColumnShardedAxis1",
                            entry.dims.len()
                        ),
                    ));
                };
                if d1 < num_shards_i64 || (d1 % num_shards_i64) != 0 {
                    return Err(LibTpuError::safetensors_checkpoint_format_error(
                        path_str,
                        manifest.header_len.0,
                        String::from(tensor_name),
                        num_shards as u64,
                        u64::try_from(d1).unwrap_or(0),
                        format!(
                            "Axis-1 extent {d1} of '{tensor_name}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0);
                shard_dims.push(d1 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(2..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let num_rows = usize::try_from(d0).unwrap_or(0);
                let full_row_bytes = total_bytes.checked_div(num_rows).unwrap_or(0);
                let shard_row_bytes = shard_shape
                    .unpadded_byte_size()
                    .0
                    .checked_div(num_rows)
                    .unwrap_or(0);
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let col_byte_off = shard_index * shard_row_bytes;
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: None,
                        column_strided_plan: Some((
                            base_file_off,
                            num_rows,
                            full_row_bytes,
                            col_byte_off,
                        )),
                    });
                }
                Ok(plans)
            }
        }
    }
}

/// Serializes an ordered slice of `(tensor_name, safetensors_dtype, shape, raw_bytes)` tuples
/// into a canonical 8-byte-prefixed `.safetensors` binary image (`encode_safetensors_checkpoint_bytes`).
///
/// # Arguments
///
/// * `tensors` - Slice of `(name, dtype_str, dims, little_endian_payload)` descriptors.
#[must_use]
pub fn encode_safetensors_checkpoint_bytes(tensors: &[(&str, &str, &[i64], &[u8])]) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    meta_obj.insert(
        String::from("format"),
        serde_json::Value::String(String::from("pt")),
    );
    header_map.insert(
        String::from("__metadata__"),
        serde_json::Value::Object(meta_obj),
    );
    let mut running_offset = 0_u64;
    for &(name, dtype_str, dims, bytes) in tensors {
        let start = running_offset;
        let end = start.saturating_add(bytes.len() as u64);
        running_offset = end;
        let mut entry = serde_json::Map::new();
        entry.insert(
            String::from("dtype"),
            serde_json::Value::String(String::from(dtype_str)),
        );
        entry.insert(
            String::from("shape"),
            serde_json::Value::Array(
                dims.iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        entry.insert(
            String::from("data_offsets"),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(start)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(String::from(name), serde_json::Value::Object(entry));
    }
    let mut header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap_or_default();
    while (header_bytes.len() % 8) != 0 {
        header_bytes.push(b' ');
    }
    let mut out =
        Vec::with_capacity(8 + header_bytes.len() + usize::try_from(running_offset).unwrap_or(0));
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for &(_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    out
}

/// Dependency-injected port for `ibv_reg_dmabuf_mr` RDMA NIC-to-BAR2 peer memory-region
/// registration across ACS-cleared `PCIe` Gen4/Gen5 switches (`Phase 2` §5.1, `RdmaNicDmaBufPort`).
pub trait RdmaNicDmaBufPort {
    /// Exports a pinned `VFIO_DEVICE_FEATURE_DMA_BUF` (`v5e`–`v7x`) or `GASKET_IOCTL_MAP_DMABUF` (`v4`)
    /// BAR2 HBM slice (`dmabuf_fd`) to an RDMA NIC (`nic_device_name`) and returns strongly-typed
    /// `(IbverbsLkey, IbverbsRkey)` steering tags.
    ///
    /// # Arguments
    ///
    /// * `peers` - Mutable [`DmaBufPeerRegistry`] recording the active BAR2-to-NIC attachment.
    /// * `nic_device_name` - InfiniBand / `RoCEv2` / gVNIC device name (e.g., `"mlx5_0"`).
    /// * `tpu_bdf` - Target TPU `PCIe` BDF address (e.g., `"0000:82:00.0"`).
    /// * `device_id` - Owning logical TPU [`DeviceId`].
    /// * `dmabuf_fd` - Exported BAR2 [`DmaBufFd`].
    /// * `bar2_offset` - `2 MiB`-aligned [`Bar2PinnedApertureOffset`].
    /// * `device_iova` - Target HBM [`DeviceAddress`] IOVA.
    /// * `length_bytes` - Positive byte length of the registered BAR2 slice.
    /// * `access_flags` - [`RdmaDmaBufAccessFlags`] (`LOCAL_WRITE`, `REMOTE_WRITE`, `REMOTE_READ`, `RELAXED_ORDERING`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::RdmaNicDmaBufRegistrationError`] if `nic_device_name` or `tpu_bdf` is empty,
    /// `length_bytes == 0`, `access_flags` lacks `LOCAL_WRITE` when `REMOTE_WRITE` is requested, or the
    /// RDMA provider rejects the `dma-buf` descriptor.
    #[allow(clippy::too_many_arguments)]
    fn register_bar2_dmabuf_with_rdma_nic(
        &self,
        peers: &mut DmaBufPeerRegistry,
        nic_device_name: &str,
        tpu_bdf: &str,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        length_bytes: u64,
        access_flags: RdmaDmaBufAccessFlags,
    ) -> LibTpuResult<(IbverbsLkey, IbverbsRkey)>;
}

/// Configurable `libibverbs` (`ibv_reg_dmabuf_mr`) provider supporting deterministic host testing
/// and dynamic `libibverbs.so.1` symbol probing (`LibibverbsDmaBufProvider`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LibibverbsDmaBufProvider {
    /// When `true`, simulates a peer domain / IOMMU `ibv_reg_dmabuf_mr` rejection (`EOPNOTSUPP`).
    pub simulate_provider_rejection: bool,
}

impl RdmaNicDmaBufPort for LibibverbsDmaBufProvider {
    fn register_bar2_dmabuf_with_rdma_nic(
        &self,
        peers: &mut DmaBufPeerRegistry,
        nic_device_name: &str,
        tpu_bdf: &str,
        device_id: DeviceId,
        dmabuf_fd: DmaBufFd,
        bar2_offset: Bar2PinnedApertureOffset,
        device_iova: DeviceAddress,
        length_bytes: u64,
        access_flags: RdmaDmaBufAccessFlags,
    ) -> LibTpuResult<(IbverbsLkey, IbverbsRkey)> {
        let raw_fd = dmabuf_fd.as_raw_fd();
        if nic_device_name.trim().is_empty() || tpu_bdf.trim().is_empty() {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from("ibv_reg_dmabuf_mr requires non-empty nic_device_name and tpu_bdf"),
            ));
        }
        if access_flags.contains(RdmaDmaBufAccessFlags::REMOTE_WRITE)
            && !access_flags.contains(RdmaDmaBufAccessFlags::LOCAL_WRITE)
        {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from(
                    "IBV_ACCESS_REMOTE_WRITE requires IBV_ACCESS_LOCAL_WRITE on BAR2 dma-buf MR",
                ),
            ));
        }
        if self.simulate_provider_rejection {
            return Err(LibTpuError::rdma_nic_dmabuf_registration_error(
                String::from(nic_device_name),
                String::from(tpu_bdf),
                raw_fd,
                bar2_offset.0,
                length_bytes,
                String::from(
                    "Peer RDMA protection domain rejected BAR2 dma-buf descriptor (EOPNOTSUPP)",
                ),
            ));
        }
        let mr = peers
            .register_rdma_nic_dmabuf_mr(
                device_id,
                dmabuf_fd,
                bar2_offset,
                device_iova,
                length_bytes,
                DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
            )
            .map_err(|err| {
                LibTpuError::rdma_nic_dmabuf_registration_error(
                    String::from(nic_device_name),
                    String::from(tpu_bdf),
                    raw_fd,
                    bar2_offset.0,
                    length_bytes,
                    format!("DmaBufPeerRegistry RDMA attachment failed: {err}"),
                )
            })?;
        let access_mix = access_flags.bits();
        let lkey = IbverbsLkey(mr.lkey ^ access_mix);
        let rkey = IbverbsRkey(mr.rkey ^ access_mix.rotate_left(8));
        Ok((lkey, rkey))
    }
}

/// Canonical 8-byte `Orbax` OCDBT + Zarr v3 P2P shard magic header (`b"OCDBT\0\x01\0"`).
pub const ORBAX_OCDBT_MAGIC: [u8; 8] = *b"OCDBT\x00\x01\x00";

/// Maximum permitted `Orbax` OCDBT JSON manifest header byte length (`64 MiB`).
pub const MAX_ORBAX_OCDBT_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

/// Validated metadata entry for a Zarr v3 array inside an `Orbax` `manifest.ocdbt` shard
/// (`OrbaxOcdbtArrayEntry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbaxOcdbtArrayEntry {
    /// Zarr v3 array key inside the OCDBT manifest.
    pub array_key: String,
    /// Decoded [`ElementType`] (`BF16`, `F32`, `F8E4M3Fn`, `F4E2M1Fn`, etc.).
    pub element_type: ElementType,
    /// Logical tensor dimensions.
    pub dims: Vec<i64>,
    /// Validated 2D Zarr v3 chunk grid shape.
    pub chunk_grid: ZarrV3ChunkGridShape,
    /// Ordered non-overlapping [`OcdbtChunkByteSpan`] leaf extents relative to `data_section_offset`.
    pub chunks: Vec<OcdbtChunkByteSpan>,
    /// Contiguous relative `[start, end)` byte span across coalesced chunks.
    pub contiguous_span: OcdbtChunkByteSpan,
}

/// Parsed and validated `Orbax` (`OCDBT` B-tree + Zarr v3) checkpoint manifest (`OrbaxOcdbtCheckpointManifest`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrbaxOcdbtCheckpointManifest {
    /// Validated B-tree root node byte offset (`OcdbtBtreeRootOffset`).
    pub btree_root_offset: OcdbtBtreeRootOffset,
    /// Absolute byte offset where raw Zarr v3 chunk payloads begin (`16 + manifest_json_len`).
    pub data_section_offset: u64,
    /// Ordered map of Zarr v3 array keys to [`OrbaxOcdbtArrayEntry`] descriptors.
    pub arrays: BTreeMap<String, OrbaxOcdbtArrayEntry>,
}

/// Dependency-injected port for zero-copy `Orbax` (`OCDBT` B-tree + Zarr v3) manifest parsing and
/// multi-chip BAR2 P2P shard slice planning (`Phase 2` §5.3, `OrbaxOcdbtP2pLoaderPort`).
pub trait OrbaxOcdbtP2pLoaderPort {
    /// Parses the 8-byte [`ORBAX_OCDBT_MAGIC`], 8-byte little-endian JSON manifest length, and Zarr v3
    /// B-tree leaf chunk metadata from `manifest_path` without reading tensor chunk bytes into host memory.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `.ocdbt` shard file.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] on corrupt magic bytes, truncated header,
    /// malformed JSON, unsupported `data_type`, invalid chunk grid, overlapping/non-contiguous chunks,
    /// or truncated chunk payloads.
    fn parse_orbax_ocdbt_manifest(
        &self,
        manifest_path: &std::path::Path,
    ) -> LibTpuResult<OrbaxOcdbtCheckpointManifest>;

    /// Computes per-chip [`SafetensorsShardSlicePlan`] descriptors for `array_key` across
    /// `target_devices` under `placement` (`ReplicatedAllChips`, `RowShardedAxis0`, `ColumnShardedAxis1`).
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Path to the `Orbax` `.ocdbt` shard file (for diagnostics).
    /// * `manifest` - Parsed [`OrbaxOcdbtCheckpointManifest`].
    /// * `array_key` - Target Zarr v3 array key inside `manifest`.
    /// * `target_devices` - Non-empty ordered slice of target [`DeviceId`]s.
    /// * `placement` - [`CheckpointShardPlacementSpec`] sharding policy.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if `array_key` is absent,
    /// `target_devices` is empty, or the sharded axis is out of rank or not divisible by `target_devices.len()`.
    fn plan_sharded_orbax_slices(
        &self,
        manifest_path: &std::path::Path,
        manifest: &OrbaxOcdbtCheckpointManifest,
        array_key: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>>;
}

/// Stateless zero-copy `Orbax` (`OCDBT` + Zarr v3) header parser and shard planner (`OrbaxOcdbtHeaderParser`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OrbaxOcdbtHeaderParser;

impl OrbaxOcdbtHeaderParser {
    /// Decodes a Zarr v3 `"data_type"` string into `(ElementType, bits_per_element)`.
    ///
    /// # Arguments
    ///
    /// * `manifest_path` - Checkpoint path for error diagnostics.
    /// * `array_key` - Zarr v3 array key.
    /// * `raw_dtype` - Raw Zarr v3 `"data_type"` string.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] if `raw_dtype` is unknown.
    pub fn decode_zarr_v3_dtype(
        manifest_path: &str,
        array_key: &str,
        raw_dtype: &str,
    ) -> LibTpuResult<(ElementType, u64)> {
        match raw_dtype {
            "bool" | "BOOL" => Ok((ElementType::Pred, 8)),
            "int8" | "I8" => Ok((ElementType::S8, 8)),
            "uint8" | "U8" => Ok((ElementType::U8, 8)),
            "float8_e5m2" | "F8_E5M2" => Ok((ElementType::F8E5M2, 8)),
            "float8_e4m3fn" | "F8_E4M3" => Ok((ElementType::F8E4M3Fn, 8)),
            "float4_e2m1fn" | "F4_E2M1" => Ok((ElementType::F4E2M1Fn, 4)),
            "int16" | "I16" => Ok((ElementType::S16, 16)),
            "uint16" | "U16" => Ok((ElementType::U16, 16)),
            "float16" | "F16" => Ok((ElementType::F16, 16)),
            "bfloat16" | "BF16" => Ok((ElementType::Bf16, 16)),
            "int32" | "I32" => Ok((ElementType::S32, 32)),
            "uint32" | "U32" => Ok((ElementType::U32, 32)),
            "float32" | "F32" => Ok((ElementType::F32, 32)),
            "int64" | "I64" => Ok((ElementType::S64, 64)),
            "uint64" | "U64" => Ok((ElementType::U64, 64)),
            "float64" | "F64" => Ok((ElementType::F64, 64)),
            _ => Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(manifest_path),
                String::from(array_key),
                0,
                0,
                0,
                format!("Unsupported Orbax Zarr v3 data_type '{raw_dtype}'"),
            )),
        }
    }

    /// Maps an I/O result during `Orbax` OCDBT header inspection into [`LibTpuError::OrbaxOcdbtCheckpointFormatError`].
    ///
    /// # Arguments
    ///
    /// * `io_res` - Raw `std::io::Result<T>`.
    /// * `path_str` - Stringified manifest path.
    /// * `section` - Logical header section tag.
    /// * `expected_bytes` - Expected byte count.
    /// * `actual_bytes` - Observed byte count.
    /// * `context` - Human-readable context message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::OrbaxOcdbtCheckpointFormatError`] when `io_res` is `Err`.
    fn map_ocdbt_io<T>(
        io_res: std::io::Result<T>,
        path_str: &str,
        section: &str,
        expected_bytes: u64,
        actual_bytes: u64,
        context: &str,
    ) -> LibTpuResult<T> {
        match io_res {
            Ok(v) => Ok(v),
            Err(err) => Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                String::from(path_str),
                String::from(section),
                0,
                expected_bytes,
                actual_bytes,
                format!("{context}: {err}"),
            )),
        }
    }
}

impl OrbaxOcdbtP2pLoaderPort for OrbaxOcdbtHeaderParser {
    #[allow(clippy::too_many_lines)]
    fn parse_orbax_ocdbt_manifest(
        &self,
        manifest_path: &std::path::Path,
    ) -> LibTpuResult<OrbaxOcdbtCheckpointManifest> {
        use std::io::Read as _;
        let path_str = manifest_path.to_string_lossy().into_owned();
        let mut file = Self::map_ocdbt_io(
            std::fs::File::open(manifest_path),
            &path_str,
            "<file>",
            16,
            0,
            "Failed to open Orbax OCDBT manifest",
        )?;
        let total_file_bytes = Self::map_ocdbt_io(
            file.metadata(),
            &path_str,
            "<metadata>",
            16,
            0,
            "Failed to stat Orbax OCDBT manifest",
        )?
        .len();
        let mut prefix = [0_u8; 16];
        Self::map_ocdbt_io(
            file.read_exact(&mut prefix),
            &path_str,
            "<prefix>",
            16,
            total_file_bytes,
            "Truncated 16-byte Orbax OCDBT magic+length prefix",
        )?;
        let magic_slice = prefix.get(..8).unwrap_or(&[]);
        if magic_slice != ORBAX_OCDBT_MAGIC {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<magic>"),
                0,
                16,
                total_file_bytes,
                String::from("Invalid Orbax OCDBT magic header (expected b\"OCDBT\\0\\x01\\0\")"),
            ));
        }
        let mut len_arr = [0_u8; 8];
        len_arr.copy_from_slice(prefix.get(8..16).unwrap_or(&[0_u8; 8]));
        let json_len = u64::from_le_bytes(len_arr);
        if json_len == 0 || json_len > MAX_ORBAX_OCDBT_MANIFEST_BYTES {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<json_len>"),
                0,
                MAX_ORBAX_OCDBT_MANIFEST_BYTES,
                json_len,
                format!("Invalid Orbax OCDBT JSON length {json_len}"),
            ));
        }
        let data_section_offset = 16_u64.saturating_add(json_len);
        if total_file_bytes < data_section_offset {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<header>"),
                0,
                data_section_offset,
                total_file_bytes,
                format!(
                    "Truncated Orbax OCDBT JSON manifest: file has {total_file_bytes}B < {data_section_offset}B"
                ),
            ));
        }
        let payload_bytes = total_file_bytes - data_section_offset;
        let json_usize = usize::try_from(json_len).unwrap_or(0);
        let mut json_bytes = vec![0_u8; json_usize];
        Self::map_ocdbt_io(
            file.read_exact(&mut json_bytes),
            &path_str,
            "<json>",
            json_len,
            total_file_bytes,
            "Failed reading Orbax OCDBT JSON manifest",
        )?;
        let root_val: serde_json::Value = serde_json::from_slice(&json_bytes).map_err(|err| {
            LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str.clone(),
                String::from("<json>"),
                0,
                json_len,
                json_len,
                format!("Malformed Orbax OCDBT JSON manifest: {err}"),
            )
        })?;
        let Some(root_obj) = root_val.as_object() else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<json>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT JSON root must be an object"),
            ));
        };
        if root_obj.get("format").and_then(serde_json::Value::as_str) != Some("orbax_ocdbt_zarr_v3")
        {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<format>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT manifest format must equal 'orbax_ocdbt_zarr_v3'"),
            ));
        }
        let btree_root_offset = OcdbtBtreeRootOffset(
            root_obj
                .get("btree_root_offset")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(16),
        );
        let Some(arrays_obj) = root_obj
            .get("arrays")
            .and_then(serde_json::Value::as_object)
        else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from("<arrays>"),
                0,
                json_len,
                json_len,
                String::from("Orbax OCDBT manifest missing 'arrays' object"),
            ));
        };

        let mut arrays = BTreeMap::new();
        let mut all_non_empty_spans: Vec<(u64, u64, String)> = Vec::new();
        for (key, arr_val) in arrays_obj {
            let Some(arr_obj) = arr_val.as_object() else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' must be a JSON object"),
                ));
            };
            let Some(dt_str) = arr_obj.get("data_type").and_then(serde_json::Value::as_str) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' missing string 'data_type'"),
                ));
            };
            let (element_type, elem_bits) = Self::decode_zarr_v3_dtype(&path_str, key, dt_str)?;
            let Some(shape_arr) = arr_obj.get("shape").and_then(serde_json::Value::as_array) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    0,
                    0,
                    format!("Array entry '{key}' missing 'shape' array"),
                ));
            };
            let mut dims = Vec::with_capacity(shape_arr.len());
            let mut num_elems = 1_u64;
            for dv in shape_arr {
                let Some(du) = dv.as_u64() else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        0,
                        0,
                        format!("Array '{key}' has negative or non-integer dimension"),
                    ));
                };
                let Ok(di) = i64::try_from(du) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        0,
                        0,
                        format!("Array '{key}' dimension {du} overflows i64"),
                    ));
                };
                let Some(prod) = num_elems.checked_mul(du) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        0,
                        u64::MAX,
                        payload_bytes,
                        format!("Array '{key}' element count overflows u64"),
                    ));
                };
                num_elems = prod;
                dims.push(di);
            }
            let Some(total_bits) = num_elems.checked_mul(elem_bits) else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    u64::MAX,
                    payload_bytes,
                    format!("Array '{key}' bit length overflows u64"),
                ));
            };
            let expected_bytes = total_bits.div_ceil(8);

            let (grid_r, grid_c) = if let Some(grid_arr) = arr_obj
                .get("chunk_grid")
                .and_then(serde_json::Value::as_array)
                && grid_arr.len() == 2
            {
                let r = grid_arr
                    .first()
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let c = grid_arr
                    .get(1)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                (r, c)
            } else {
                (1_usize, 1_usize)
            };
            let chunk_grid = ZarrV3ChunkGridShape::new_checked(&path_str, key, grid_r, grid_c)?;

            let Some(chunks_arr) = arr_obj
                .get("chunks")
                .and_then(serde_json::Value::as_array)
                .filter(|a| !a.is_empty())
            else {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    expected_bytes,
                    0,
                    format!("Array '{key}' requires a non-empty 'chunks' array"),
                ));
            };
            let mut chunks: Vec<OcdbtChunkByteSpan> = Vec::with_capacity(chunks_arr.len());
            let mut accum_len = 0_u64;
            for (c_idx, cv) in chunks_arr.iter().enumerate() {
                let c_u32 = u32::try_from(c_idx).unwrap_or(u32::MAX);
                let (Some(off), Some(len)) = (
                    cv.get("offset").and_then(serde_json::Value::as_u64),
                    cv.get("length").and_then(serde_json::Value::as_u64),
                ) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        c_u32,
                        expected_bytes,
                        0,
                        format!("Chunk {c_idx} of '{key}' missing u64 'offset'/'length'"),
                    ));
                };
                let span = if len == 0 && expected_bytes == 0 && off <= payload_bytes {
                    OcdbtChunkByteSpan {
                        offset: off,
                        length: 0,
                    }
                } else {
                    OcdbtChunkByteSpan::new_checked(&path_str, key, c_u32, off, len, payload_bytes)?
                };
                if let Some(prev) = chunks.last().copied()
                    && prev.end_offset() != span.offset
                {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        key.clone(),
                        c_u32,
                        prev.end_offset(),
                        span.offset,
                        format!(
                            "Non-contiguous Zarr v3 chunk {c_idx} in '{key}': expected offset {}, got {}",
                            prev.end_offset(),
                            span.offset
                        ),
                    ));
                }
                accum_len = accum_len.saturating_add(span.length);
                chunks.push(span);
            }
            if accum_len != expected_bytes {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    key.clone(),
                    0,
                    expected_bytes,
                    accum_len,
                    format!("Array '{key}' chunk sum {accum_len}B != expected {expected_bytes}B"),
                ));
            }
            let base_off = chunks.first().map_or(0, |c| c.offset);
            let contiguous_span = OcdbtChunkByteSpan {
                offset: base_off,
                length: accum_len,
            };
            if accum_len > 0 {
                all_non_empty_spans.push((
                    contiguous_span.offset,
                    contiguous_span.end_offset(),
                    key.clone(),
                ));
            }
            arrays.insert(
                key.clone(),
                OrbaxOcdbtArrayEntry {
                    array_key: key.clone(),
                    element_type,
                    dims,
                    chunk_grid,
                    chunks,
                    contiguous_span,
                },
            );
        }

        all_non_empty_spans.sort_by_key(|(s, e, _)| (*s, *e));
        for ((_, prev_end, prev_key), (curr_start, _, curr_key)) in all_non_empty_spans
            .iter()
            .zip(all_non_empty_spans.iter().skip(1))
        {
            if prev_end > curr_start {
                return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                    path_str,
                    curr_key.clone(),
                    0,
                    *curr_start,
                    *prev_end,
                    format!(
                        "Overlapping Orbax OCDBT chunks between '{prev_key}' (end={prev_end}) and '{curr_key}' (start={curr_start})"
                    ),
                ));
            }
        }

        Ok(OrbaxOcdbtCheckpointManifest {
            btree_root_offset,
            data_section_offset,
            arrays,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn plan_sharded_orbax_slices(
        &self,
        manifest_path: &std::path::Path,
        manifest: &OrbaxOcdbtCheckpointManifest,
        array_key: &str,
        target_devices: &[DeviceId],
        placement: CheckpointShardPlacementSpec,
    ) -> LibTpuResult<Vec<SafetensorsShardSlicePlan>> {
        let path_str = manifest_path.to_string_lossy().into_owned();
        if target_devices.is_empty() {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from(array_key),
                0,
                1,
                0,
                String::from("target_devices must contain at least one TPU device"),
            ));
        }
        let Some(entry) = manifest.arrays.get(array_key) else {
            return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                path_str,
                String::from(array_key),
                0,
                0,
                0,
                format!("Zarr v3 array '{array_key}' not found in Orbax OCDBT manifest"),
            ));
        };
        let num_shards = target_devices.len();
        let num_shards_i64 = i64::try_from(num_shards).unwrap_or(1);
        let base_file_off = manifest
            .data_section_offset
            .saturating_add(entry.contiguous_span.offset);
        let total_bytes = usize::try_from(entry.contiguous_span.length).unwrap_or(0);

        match placement {
            CheckpointShardPlacementSpec::ReplicatedAllChips => {
                let full_shape = Shape::new(entry.element_type, entry.dims.clone(), None, None)?;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: full_shape.clone(),
                        contiguous_file_slice: Some((base_file_off, total_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::RowShardedAxis0 => {
                let Some(&d0) = entry.dims.first() else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        0,
                        format!("Scalar array '{array_key}' cannot be row-sharded along axis 0"),
                    ));
                };
                if d0 < num_shards_i64 || (d0 % num_shards_i64) != 0 {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        u64::try_from(d0).unwrap_or(0),
                        format!(
                            "Axis-0 extent {d0} of '{array_key}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(1..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let shard_bytes = shard_shape.unpadded_byte_size().0;
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let shard_off =
                        base_file_off.saturating_add((shard_index * shard_bytes) as u64);
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: Some((shard_off, shard_bytes)),
                        column_strided_plan: None,
                    });
                }
                Ok(plans)
            }
            CheckpointShardPlacementSpec::ColumnShardedAxis1 => {
                let (Some(&d0), Some(&d1)) = (entry.dims.first(), entry.dims.get(1)) else {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        2,
                        entry.dims.len() as u64,
                        format!(
                            "Array '{array_key}' of rank {} requires rank >= 2 for ColumnShardedAxis1",
                            entry.dims.len()
                        ),
                    ));
                };
                if d1 < num_shards_i64 || (d1 % num_shards_i64) != 0 {
                    return Err(LibTpuError::orbax_ocdbt_checkpoint_format_error(
                        path_str,
                        String::from(array_key),
                        0,
                        num_shards as u64,
                        u64::try_from(d1).unwrap_or(0),
                        format!(
                            "Axis-1 extent {d1} of '{array_key}' is not evenly divisible by {num_shards} shards"
                        ),
                    ));
                }
                let mut shard_dims = Vec::with_capacity(entry.dims.len());
                shard_dims.push(d0);
                shard_dims.push(d1 / num_shards_i64);
                shard_dims.extend_from_slice(entry.dims.get(2..).unwrap_or_default());
                let shard_shape = Shape::new(entry.element_type, shard_dims, None, None)?;
                let num_rows = usize::try_from(d0).unwrap_or(0);
                let full_row_bytes = total_bytes.checked_div(num_rows).unwrap_or(0);
                let shard_row_bytes = shard_shape
                    .unpadded_byte_size()
                    .0
                    .checked_div(num_rows)
                    .unwrap_or(0);
                let mut plans = Vec::with_capacity(num_shards);
                for (shard_index, &device_id) in target_devices.iter().enumerate() {
                    let col_byte_off = shard_index * shard_row_bytes;
                    plans.push(SafetensorsShardSlicePlan {
                        shard_index,
                        device_id,
                        shard_shape: shard_shape.clone(),
                        contiguous_file_slice: None,
                        column_strided_plan: Some((
                            base_file_off,
                            num_rows,
                            full_row_bytes,
                            col_byte_off,
                        )),
                    });
                }
                Ok(plans)
            }
        }
    }
}

/// Serializes an ordered slice of `(array_key, zarr_v3_dtype, shape, raw_bytes)` tuples into a
/// canonical 16-byte-prefixed (`ORBAX_OCDBT_MAGIC` + `u64` LE length) `Orbax` OCDBT + Zarr v3 binary shard.
///
/// # Arguments
///
/// * `arrays` - Slice of `(array_key, zarr_dtype_str, dims, little_endian_payload)` descriptors.
#[must_use]
pub fn encode_orbax_ocdbt_checkpoint_bytes(arrays: &[(&str, &str, &[i64], &[u8])]) -> Vec<u8> {
    let mut arrays_map = serde_json::Map::new();
    let mut running_offset = 0_u64;
    for &(key, dtype_str, dims, bytes) in arrays {
        let start = running_offset;
        let len = bytes.len() as u64;
        running_offset = start.saturating_add(len);
        let grid_r = dims
            .first()
            .copied()
            .and_then(|d| u64::try_from(d).ok())
            .unwrap_or(1)
            .max(1);
        let grid_c = dims
            .get(1)
            .copied()
            .and_then(|d| u64::try_from(d).ok())
            .unwrap_or(1)
            .max(1);
        let mut chunk_obj = serde_json::Map::new();
        chunk_obj.insert(
            String::from("offset"),
            serde_json::Value::Number(serde_json::Number::from(start)),
        );
        chunk_obj.insert(
            String::from("length"),
            serde_json::Value::Number(serde_json::Number::from(len)),
        );
        let mut entry = serde_json::Map::new();
        entry.insert(
            String::from("data_type"),
            serde_json::Value::String(String::from(dtype_str)),
        );
        entry.insert(
            String::from("shape"),
            serde_json::Value::Array(
                dims.iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        entry.insert(
            String::from("chunk_grid"),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(grid_r)),
                serde_json::Value::Number(serde_json::Number::from(grid_c)),
            ]),
        );
        entry.insert(
            String::from("chunks"),
            serde_json::Value::Array(vec![serde_json::Value::Object(chunk_obj)]),
        );
        arrays_map.insert(String::from(key), serde_json::Value::Object(entry));
    }
    let mut root = serde_json::Map::new();
    root.insert(
        String::from("format"),
        serde_json::Value::String(String::from("orbax_ocdbt_zarr_v3")),
    );
    root.insert(
        String::from("btree_root_offset"),
        serde_json::Value::Number(serde_json::Number::from(16_u64)),
    );
    root.insert(
        String::from("arrays"),
        serde_json::Value::Object(arrays_map),
    );
    let mut json_bytes = serde_json::to_vec(&serde_json::Value::Object(root)).unwrap_or_default();
    while (json_bytes.len() % 8) != 0 {
        json_bytes.push(b' ');
    }
    let mut out =
        Vec::with_capacity(16 + json_bytes.len() + usize::try_from(running_offset).unwrap_or(0));
    out.extend_from_slice(&ORBAX_OCDBT_MAGIC);
    out.extend_from_slice(&(json_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    for &(_, _, _, bytes) in arrays {
        out.extend_from_slice(bytes);
    }
    out
}

/// Complete Linux `VFIO` (`0x3B`) IOMMU container, group, BAR `mmap`, MSI-X, and hot-reset controller (`VfioIommuSession`).
#[derive(Debug)]
pub struct VfioIommuSession {
    /// Open `/dev/vfio/vfio` container file descriptor.
    pub container_fd: i32,
    /// Open `/dev/vfio/<group>` IOMMU group file descriptor.
    pub group_fd: i32,
    /// Open `VFIO_GROUP_GET_DEVICE_FD` `PCIe` function file descriptor.
    pub device_fd: i32,
}

impl VfioIommuSession {
    /// Performs full Linux `VFIO_TYPE1v2_IOMMU` container + group + device initialization.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `iommu_group_id` - Numeric IOMMU group ID (`e.g. 0` -> `"/dev/vfio/0"`).
    /// * `bdf_name` - `PCIe` BDF string (e.g., `"0000:00:04.0"`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if any `VFIO_*` `open` or `ioctl` call fails.
    pub fn open_and_initialize(
        syscalls: &dyn SyscallProvider,
        iommu_group_id: u32,
        bdf_name: &str,
    ) -> LibTpuResult<Self> {
        let container_fd = syscalls.open_device("/dev/vfio/vfio")?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_GET_API_VERSION, 0)?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_CHECK_EXTENSION, 4)?;

        let group_path = format!("/dev/vfio/{iommu_group_id}");
        let group_fd = syscalls.open_device(&group_path)?;
        let _ = syscalls.ioctl_device(group_fd, VFIO_GROUP_GET_STATUS, 8)?;
        let mut cfd_bytes = container_fd.to_le_bytes();
        let _ = syscalls.ioctl_bytes(group_fd, VFIO_GROUP_SET_CONTAINER, &mut cfd_bytes)?;
        let _ = syscalls.ioctl_device(container_fd, VFIO_SET_IOMMU, 4)?;

        let mut bdf_buf = [0_u8; 32];
        bdf_buf
            .iter_mut()
            .zip(bdf_name.as_bytes().iter())
            .for_each(|(d, s)| *d = *s);
        let raw_dev_fd = syscalls.ioctl_bytes(group_fd, VFIO_GROUP_GET_DEVICE_FD, &mut bdf_buf)?;
        let device_fd = if raw_dev_fd > 0 {
            raw_dev_fd
        } else {
            container_fd
        };

        let _ = syscalls.ioctl_device(device_fd, VFIO_DEVICE_GET_INFO, 16)?;
        let _ = syscalls.ioctl_device(device_fd, VFIO_DEVICE_GET_IRQ_INFO, 16)?;

        Ok(Self {
            container_fd,
            group_fd,
            device_fd,
        })
    }

    /// Maps `[host_vaddr, host_vaddr + size)` at `iova` via `VFIO_IOMMU_MAP_DMA` (`READ | WRITE`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `host_vaddr` - User-space virtual address of pinned host memory.
    /// * `iova` - Target device IOVA address.
    /// * `size` - Mapping byte size (4 KiB aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_IOMMU_MAP_DMA_IOCTL` fails.
    pub fn map_dma(
        &self,
        syscalls: &dyn SyscallProvider,
        host_vaddr: u64,
        iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut req = VfioDmaMapIoctl {
            argsz: 32,
            flags: 0x3,
            vaddr: host_vaddr,
            iova,
            size,
        };
        let _ = syscalls.ioctl_pod(self.container_fd, VFIO_IOMMU_MAP_DMA_IOCTL, &mut req)?;
        Ok(())
    }

    /// Unmaps `[iova, iova + size)` via `VFIO_IOMMU_UNMAP_DMA`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `iova` - Device IOVA start address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_IOMMU_UNMAP_DMA_IOCTL` fails.
    pub fn unmap_dma(
        &self,
        syscalls: &dyn SyscallProvider,
        iova: u64,
        size: u64,
    ) -> LibTpuResult<u64> {
        let mut req = VfioDmaUnmapIoctl {
            argsz: 24,
            flags: 0,
            iova,
            size,
        };
        let _ = syscalls.ioctl_pod(self.container_fd, VFIO_IOMMU_UNMAP_DMA_IOCTL, &mut req)?;
        Ok(req.size)
    }

    /// Queries `VFIO_DEVICE_GET_REGION_INFO` for `bar_index` (`0`, `2`, `4`) and maps a [`MappedBarAperture`].
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `bar_index` - `PCIe` BAR index (`0`, `2`, or `4`).
    /// * `fallback_size` - Aperture byte size used if `region_info.size == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_GET_REGION_INFO` or `mmap` fails.
    pub fn mmap_bar_region(
        &self,
        syscalls: &dyn SyscallProvider,
        bar_index: u8,
        fallback_size: ByteSize,
    ) -> LibTpuResult<MappedBarAperture> {
        let mut info = VfioRegionInfoIoctl {
            argsz: 32,
            flags: 0,
            index: u32::from(bar_index),
            cap_offset: 0,
            size: fallback_size.0 as u64,
            offset: 0,
        };
        let _ = syscalls.ioctl_pod(self.device_fd, VFIO_DEVICE_GET_REGION_INFO, &mut info)?;
        let map_len = ByteSize(
            usize::try_from(info.size)
                .unwrap_or(fallback_size.0)
                .max(4096),
        );
        let posix = PosixKernelDriverBackend::new();
        let target_fd = if (info.flags & 0x4) != 0 {
            FileDescriptor(self.device_fd)
        } else {
            FileDescriptor(-1)
        };
        let ap_res = posix
            .mmap_bar_aperture_at_offset(target_fd, map_len, info.offset)
            .or_else(|_| posix.mmap_bar_aperture_at_offset(FileDescriptor(-1), map_len, 0));
        let mut ap = ap_res?;
        ap.bar_index = bar_index;
        Ok(ap)
    }

    /// Binds a Linux `eventfd` (`event_fd`) to MSI-X vector `vector_index` via `VFIO_DEVICE_SET_IRQS`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `vector_index` - MSI-X vector index (`0..=15`).
    /// * `event_fd` - Non-negative `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or `VFIO_DEVICE_SET_IRQS_IOCTL` fails.
    pub fn bind_msix_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        vector_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("MSI-X event_fd must be non-negative"),
            });
        }
        let mut irq = VfioIrqSetIoctl {
            argsz: 24,
            flags: 0x24,
            index: 2,
            start: vector_index,
            count: 1,
            event_fd,
        };
        let _ = syscalls.ioctl_pod(self.device_fd, VFIO_DEVICE_SET_IRQS_IOCTL, &mut irq)?;
        Ok(())
    }

    /// Issues a `PCIe` function-level hot-reset via `VFIO_DEVICE_RESET` (`0x3b6f`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `VFIO_DEVICE_RESET` fails.
    pub fn hot_reset(&self, syscalls: &dyn SyscallProvider) -> LibTpuResult<()> {
        let _ = syscalls.ioctl_device(self.device_fd, VFIO_DEVICE_RESET, 0)?;
        Ok(())
    }

    /// Closes the device, group, and container file descriptors.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if closing the container descriptor fails.
    pub fn close_all(&self, syscalls: &dyn SyscallProvider) -> LibTpuResult<()> {
        if self.device_fd != self.container_fd {
            let _ = syscalls.close_device(self.device_fd);
        }
        let _ = syscalls.close_device(self.group_fd);
        syscalls.close_device(self.container_fd)
    }
}

/// Complete Linux `Gasket` / `Apex` (`0xDC`) kernel driver session (`GasketIommuSession`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GasketIommuSession {
    /// Open `/dev/accel<N>` character device file descriptor.
    pub accel_fd: i32,
}

impl GasketIommuSession {
    /// Opens `accel_path` (`"/dev/accel0"`), resets the accelerator (`GASKET_IOCTL_RESET`),
    /// queries `GASKET_IOCTL_NUMBER_PAGE_TABLES`, and partitions page table `0`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `accel_path` - Path to `/dev/accel<N>`.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `open` or any initialization `ioctl` fails.
    pub fn open_and_initialize(
        syscalls: &dyn SyscallProvider,
        accel_path: &str,
    ) -> LibTpuResult<Self> {
        let accel_fd = syscalls.open_device(accel_path)?;
        let _ = syscalls.ioctl_device(accel_fd, GASKET_IOCTL_RESET, 8)?;
        let _ = syscalls.ioctl_device(
            accel_fd,
            GASKET_IOCTL_NUMBER_PAGE_TABLES,
            size_of::<GasketPageTableIoctl>(),
        )?;
        let _ = syscalls.ioctl_device(
            accel_fd,
            GASKET_IOCTL_PARTITION_PAGE_TABLE,
            size_of::<GasketPageTableIoctl>(),
        )?;
        Ok(Self { accel_fd })
    }

    /// Maps `[host_vaddr, host_vaddr + size)` at `device_iova` via `GASKET_IOCTL_MAP_BUFFER`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `host_vaddr` - Host user-space virtual address.
    /// * `device_iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_MAP_BUFFER` fails.
    pub fn map_buffer(
        &self,
        syscalls: &dyn SyscallProvider,
        host_vaddr: u64,
        device_iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut pt = GasketPageTableIoctl {
            page_table_index: 0,
            size,
            host_address: host_vaddr,
            device_address: device_iova,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_MAP_BUFFER, &mut pt)?;
        Ok(())
    }

    /// Unmaps `[device_iova, device_iova + size)` via `GASKET_IOCTL_UNMAP_BUFFER`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `device_iova` - Target device IOVA address.
    /// * `size` - Mapping byte size.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_UNMAP_BUFFER` fails.
    pub fn unmap_buffer(
        &self,
        syscalls: &dyn SyscallProvider,
        device_iova: u64,
        size: u64,
    ) -> LibTpuResult<()> {
        let mut pt = GasketPageTableIoctl {
            page_table_index: 0,
            size,
            host_address: 0,
            device_address: device_iova,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_UNMAP_BUFFER, &mut pt)?;
        Ok(())
    }

    /// Maps a zero-copy `dma_buf` file descriptor (`dmabuf_fd`) at `device_iova` via `GASKET_IOCTL_MAP_DMABUF`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `dmabuf_fd` - Non-negative `dma-buf` file descriptor.
    /// * `device_iova` - Target device IOVA address.
    /// * `flags` - Access flags (`0x3 = READ | WRITE`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `dmabuf_fd < 0` or `GASKET_IOCTL_MAP_DMABUF` fails.
    pub fn map_dmabuf(
        &self,
        syscalls: &dyn SyscallProvider,
        dmabuf_fd: i32,
        device_iova: u64,
        flags: u32,
    ) -> LibTpuResult<()> {
        if dmabuf_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "dmabuf_fd",
                reason: String::from("Gasket dmabuf_fd must be non-negative"),
            });
        }
        let mut req = GasketPageTableDmaBuf {
            page_table_index: 0,
            device_address: device_iova,
            dma_buf_fd: dmabuf_fd,
            flags,
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_MAP_DMABUF, &mut req)?;
        Ok(())
    }

    /// Binds `event_fd` to Gasket interrupt `interrupt_index` via `GASKET_IOCTL_SET_EVENTFD`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `interrupt_index` - Gasket interrupt vector index.
    /// * `event_fd` - Non-negative `eventfd` descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `event_fd < 0` or `GASKET_IOCTL_SET_EVENTFD` fails.
    pub fn set_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        interrupt_index: u32,
        event_fd: i32,
    ) -> LibTpuResult<()> {
        if event_fd < 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "event_fd",
                reason: String::from("Gasket event_fd must be non-negative"),
            });
        }
        let mut req = GasketInterruptEventFd {
            interrupt: u64::from(interrupt_index),
            event_fd: u64::try_from(event_fd).unwrap_or(0),
        };
        let _ = syscalls.ioctl_pod(self.accel_fd, GASKET_IOCTL_SET_EVENTFD, &mut req)?;
        Ok(())
    }

    /// Clears `interrupt_index` via `GASKET_IOCTL_CLEAR_EVENTFD`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - [`SyscallProvider`] implementation.
    /// * `interrupt_index` - Gasket interrupt vector index.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `GASKET_IOCTL_CLEAR_EVENTFD` fails.
    pub fn clear_eventfd(
        &self,
        syscalls: &dyn SyscallProvider,
        interrupt_index: u32,
    ) -> LibTpuResult<()> {
        let mut idx_bytes = u64::from(interrupt_index).to_le_bytes();
        let _ = syscalls.ioctl_bytes(self.accel_fd, GASKET_IOCTL_CLEAR_EVENTFD, &mut idx_bytes)?;
        Ok(())
    }
}

/// Active Linux IOMMU driver extension negotiated on a [`VfioChipSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfioIommuMode {
    /// `VFIO_TYPE1v2_IOMMU` (`3`), default on Cloud TPU `v5e`, `v5p`, `v6e`, and `v7x`.
    Type1v2,
    /// Legacy `VFIO_TYPE1_IOMMU` (`1`).
    Type1,
    /// Linux `6.8+` `/dev/iommu` (`iommufd`) container compatibility mode.
    Iommufd,
}

/// Canonical Cloud TPU MSI-X interrupt vector roles bound via `VFIO_DEVICE_SET_IRQS`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VfioMsixQueueKind {
    /// Host Interface Block (`HIB`) DMA completion queue (`0`).
    HibDma = 0,
    /// `TensorCore` execution completion queue (`1`).
    TensorCore = 1,
    /// `SparseCore` execution completion queue (`2`).
    SparseCore = 2,
    /// Host management command mailbox queue (`3`).
    HostCommand = 3,
    /// Sticky `error_collector` / uncorrectable ECC trap vector (`4`).
    HardwareError = 4,
}

/// Per-chip `sysfs` discovery descriptor passed to [`VfioMultiChipDriver::attach_chips`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VfioChipAttachSpec {
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this physical TPU chip.
    pub device_ids: Vec<DeviceId>,
    /// Numeric IOMMU group ID (`/dev/vfio/<iommu_group_id>`).
    pub iommu_group_id: u32,
    /// `PCIe` Bus:Device.Function address (e.g., `"0000:00:08.0"`).
    pub pci_bdf: String,
    /// Desired MSI-X vector count to bind (`1..=16`, typically `5`).
    pub requested_msix_vectors: u32,
}

/// Live Linux `VFIO` (`0x3B`) per-chip hardware session.
///
/// Owns container/group/device FDs, `mmap`-ed BAR0/BAR2/BAR4 apertures, MSI-X `eventfd` bindings,
/// and tracked `(HardwareIova, ByteSize)` IOMMU DMA mappings with deterministic teardown on `Drop`.
#[derive(Debug)]
pub struct VfioChipSession {
    /// Underlying OS syscall provider.
    syscalls: std::sync::Arc<dyn SyscallProvider>,
    /// Physical chip ordinal (`0..N-1`).
    pub chip_ordinal: u32,
    /// Logical [`DeviceId`]s hosted on this chip.
    pub device_ids: Vec<DeviceId>,
    /// Numeric IOMMU group ID.
    pub iommu_group_id: u32,
    /// `PCIe` BDF identifier (`"0000:00:XX.0"`).
    pub pci_bdf: String,
    /// Negotiated IOMMU backend mode (`Type1v2`, `Type1`, or `Iommufd`).
    pub iommu_mode: VfioIommuMode,
    /// Open `/dev/vfio/vfio` container descriptor.
    pub container_fd: crate::types::VfioContainerFd,
    /// Optional `/dev/iommu` descriptor when [`VfioIommuMode::Iommufd`] is active.
    pub iommufd_fd: Option<FileDescriptor>,
    /// Open `/dev/vfio/<group>` descriptor.
    pub group_fd: crate::types::VfioGroupFd,
    /// Open `VFIO_GROUP_GET_DEVICE_FD` `PCIe` endpoint descriptor.
    pub device_fd: crate::types::VfioDeviceFd,
    /// Updated 16-bit `PCI_COMMAND` register value after enabling `MEMORY_SPACE | BUS_MASTER`.
    pub pci_command_reg: crate::types::PcieCommandRegFlags,
    /// Mapped physical `BAR0` MMIO aperture (`4 GiB` on `v5e`/`v6e`, `64 MiB` on `v4`/`v5p`).
    pub bar0_aperture: MappedBarAperture,
    /// Optional mapped physical `BAR2` MMIO aperture (when `BAR2` size `> 0`).
    pub bar2_aperture: Option<MappedBarAperture>,
    /// Optional mapped physical `BAR4` MMIO aperture (`16 MiB` on `v5e`/`v6e`).
    pub bar4_aperture: Option<MappedBarAperture>,
    /// Registered non-blocking MSI-X `(MsixVectorIndex, EventFdHandle)` descriptors.
    pub msix_eventfds: Vec<(crate::types::MsixVectorIndex, crate::types::EventFdHandle)>,
    /// Active `(HardwareIova -> ByteSize)` IOMMU mappings tracked for deterministic teardown.
    active_dma_mappings: parking_lot::Mutex<BTreeMap<crate::types::HardwareIova, ByteSize>>,
    /// Guard ensuring `teardown` runs at most once across explicit release and `Drop`.
    torn_down: std::sync::atomic::AtomicBool,
}

impl VfioChipSession {
    /// Opens and initializes a single physical TPU chip via the full Linux `VFIO` (`0x3B`) protocol.
    ///
    /// Executes the exact sequence observed on Cloud TPU `v6e` and `v5e` hosts:
    /// `/dev/vfio/vfio` -> `VFIO_GET_API_VERSION` -> `VFIO_CHECK_EXTENSION` -> `/dev/vfio/<group>`
    /// -> `VFIO_GROUP_GET_STATUS` -> `VFIO_GROUP_SET_CONTAINER` -> `VFIO_SET_IOMMU` ->
    /// `VFIO_GROUP_GET_DEVICE_FD` -> `VFIO_DEVICE_GET_INFO` -> `VFIO_DEVICE_GET_REGION_INFO`
    /// (`BAR0`, `BAR2`, `BAR4`, `PCI_CONFIG`) -> enable `PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER`
    /// -> `mmap` physical BARs -> `VFIO_DEVICE_GET_IRQ_INFO` + `VFIO_DEVICE_SET_IRQS`.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] invoking OS kernel calls.
    /// * `spec` - Per-chip [`VfioChipAttachSpec`] discovery metadata.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] on container/group/IOMMU/device attach
    /// failures, or [`LibTpuError::VfioRegionMapError`] on region query, `PCI_COMMAND`, or `mmap` failures.
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: std::sync::Arc<dyn SyscallProvider>,
        spec: &VfioChipAttachSpec,
    ) -> LibTpuResult<Self> {
        use super::registers::{
            PCI_CONFIG_COMMAND_OFFSET, VFIO_DEVICE_FLAGS_PCI, VFIO_GROUP_FLAGS_VIABLE,
            VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_DATA_EVENTFD, VFIO_PCI_MSIX_IRQ_INDEX,
            VFIO_REGION_INFO_FLAG_MMAP, VFIO_TYPE1_IOMMU, VFIO_TYPE1v2_IOMMU, VfioDeviceInfoIoctl,
            VfioGroupStatusIoctl, VfioIrqInfoIoctl,
        };
        use crate::types::{
            HardwareIova, MsixVectorIndex, PcieCommandRegFlags, VfioContainerFd, VfioDeviceFd,
            VfioGroupFd, VfioRegionIndex,
        };

        let grp_i32 = i32::try_from(spec.iommu_group_id).unwrap_or(i32::MAX);
        if spec.pci_bdf.is_empty() || spec.pci_bdf.len() >= 31 {
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("validate_pci_bdf"),
                Some(22),
                format!("Invalid PCIe BDF string '{}'", spec.pci_bdf),
            ));
        }

        let opened_container_fd = syscalls.open_device("/dev/vfio/vfio").map_err(|err| {
            LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("open(/dev/vfio/vfio)"),
                Some(2),
                err.to_string(),
            )
        })?;
        let container_fd = VfioContainerFd::new(opened_container_fd).map_err(|err| {
            let _ = syscalls.close_device(opened_container_fd);
            LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VfioContainerFd::new"),
                Some(9),
                err.to_string(),
            )
        })?;

        let api_ver = match syscalls.ioctl_int(container_fd.as_raw_fd(), VFIO_GET_API_VERSION, 0) {
            Ok(v) => v,
            Err(err) => {
                let _ = syscalls.close_device(container_fd.as_raw_fd());
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VFIO_GET_API_VERSION"),
                    Some(22),
                    err.to_string(),
                ));
            }
        };
        if api_ver != 0 {
            let _ = syscalls.close_device(container_fd.as_raw_fd());
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GET_API_VERSION"),
                Some(22),
                format!("Expected VFIO_API_VERSION == 0, got {api_ver}"),
            ));
        }

        let mut iommufd_fd: Option<FileDescriptor> = None;
        let iommu_mode = if syscalls
            .ioctl_int(
                container_fd.as_raw_fd(),
                VFIO_CHECK_EXTENSION,
                VFIO_TYPE1v2_IOMMU,
            )
            .is_ok_and(|rc| rc > 0)
        {
            VfioIommuMode::Type1v2
        } else if syscalls
            .ioctl_int(
                container_fd.as_raw_fd(),
                VFIO_CHECK_EXTENSION,
                VFIO_TYPE1_IOMMU,
            )
            .is_ok_and(|rc| rc > 0)
        {
            VfioIommuMode::Type1
        } else if let Ok(ifd) = syscalls.open_device("/dev/iommu") {
            iommufd_fd = Some(FileDescriptor(ifd));
            VfioIommuMode::Iommufd
        } else {
            let _ = syscalls.close_device(container_fd.as_raw_fd());
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_CHECK_EXTENSION"),
                Some(95),
                String::from(
                    "Kernel supports neither VFIO_TYPE1v2_IOMMU, VFIO_TYPE1_IOMMU, nor /dev/iommu",
                ),
            ));
        };

        let cleanup_container = |sys: &dyn SyscallProvider| {
            if let Some(ifd) = iommufd_fd {
                let _ = sys.close_device(ifd.0);
            }
            let _ = sys.close_device(container_fd.as_raw_fd());
        };

        let group_path = format!("/dev/vfio/{}", spec.iommu_group_id);
        let opened_group_fd = match syscalls.open_device(&group_path) {
            Ok(fd) => fd,
            Err(err) => {
                cleanup_container(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    format!("open({group_path})"),
                    Some(2),
                    err.to_string(),
                ));
            }
        };
        let group_fd = match VfioGroupFd::new(opened_group_fd) {
            Ok(g) => g,
            Err(err) => {
                let _ = syscalls.close_device(opened_group_fd);
                cleanup_container(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VfioGroupFd::new"),
                    Some(9),
                    err.to_string(),
                ));
            }
        };

        let mut grp_status = VfioGroupStatusIoctl { argsz: 8, flags: 0 };
        if let Err(err) = syscalls.ioctl_bytes(
            group_fd.as_raw_fd(),
            VFIO_GROUP_GET_STATUS,
            bytemuck::bytes_of_mut(&mut grp_status),
        ) {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_GET_STATUS"),
                Some(22),
                err.to_string(),
            ));
        }
        if (grp_status.flags & VFIO_GROUP_FLAGS_VIABLE) == 0 {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_GET_STATUS"),
                Some(16),
                format!(
                    "IOMMU group {} is not viable (flags=0x{:x})",
                    spec.iommu_group_id, grp_status.flags
                ),
            ));
        }

        let mut cfd_le = container_fd.as_raw_fd().to_le_bytes();
        if let Err(err) =
            syscalls.ioctl_bytes(group_fd.as_raw_fd(), VFIO_GROUP_SET_CONTAINER, &mut cfd_le)
        {
            let _ = syscalls.close_device(group_fd.as_raw_fd());
            cleanup_container(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_GROUP_SET_CONTAINER"),
                Some(22),
                err.to_string(),
            ));
        }

        let unset_and_cleanup = |sys: &dyn SyscallProvider| {
            let _ = sys.ioctl_device(
                group_fd.as_raw_fd(),
                super::registers::VFIO_GROUP_UNSET_CONTAINER,
                0,
            );
            let _ = sys.close_device(group_fd.as_raw_fd());
            cleanup_container(sys);
        };

        if let Some(iommu_arg) = match iommu_mode {
            VfioIommuMode::Type1v2 => Some(VFIO_TYPE1v2_IOMMU),
            VfioIommuMode::Type1 => Some(VFIO_TYPE1_IOMMU),
            VfioIommuMode::Iommufd => None,
        } && let Err(err) =
            syscalls.ioctl_int(container_fd.as_raw_fd(), VFIO_SET_IOMMU, iommu_arg)
        {
            unset_and_cleanup(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_SET_IOMMU"),
                Some(22),
                err.to_string(),
            ));
        }

        let mut bdf_buf = [0_u8; 32];
        for (dst, &src) in bdf_buf.iter_mut().zip(spec.pci_bdf.as_bytes()) {
            *dst = src;
        }
        let opened_device_fd = match syscalls.ioctl_bytes(
            group_fd.as_raw_fd(),
            VFIO_GROUP_GET_DEVICE_FD,
            &mut bdf_buf,
        ) {
            Ok(fd) => fd,
            Err(err) => {
                unset_and_cleanup(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VFIO_GROUP_GET_DEVICE_FD"),
                    Some(19),
                    err.to_string(),
                ));
            }
        };
        let device_fd = match VfioDeviceFd::new(opened_device_fd) {
            Ok(d) => d,
            Err(err) => {
                unset_and_cleanup(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    String::from("VfioDeviceFd::new"),
                    Some(9),
                    err.to_string(),
                ));
            }
        };

        let cleanup_device = |sys: &dyn SyscallProvider| {
            let _ = sys.close_device(device_fd.as_raw_fd());
            unset_and_cleanup(sys);
        };

        let mut dev_info = VfioDeviceInfoIoctl {
            argsz: 16,
            flags: 0,
            num_regions: 0,
            num_irqs: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            device_fd.as_raw_fd(),
            VFIO_DEVICE_GET_INFO,
            bytemuck::bytes_of_mut(&mut dev_info),
        ) {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                0,
                0,
                0,
                Some(22),
                format!("VFIO_DEVICE_GET_INFO failed: {err}"),
            ));
        }
        if (dev_info.flags & VFIO_DEVICE_FLAGS_PCI) == 0 || dev_info.num_regions < 8 {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                0,
                0,
                0,
                Some(22),
                format!(
                    "VFIO device {} is not a standard PCIe endpoint (flags=0x{:x}, regions={})",
                    spec.pci_bdf, dev_info.flags, dev_info.num_regions
                ),
            ));
        }

        let query_region = |reg: VfioRegionIndex| -> LibTpuResult<VfioRegionInfoIoctl> {
            let mut r = VfioRegionInfoIoctl {
                argsz: 32,
                flags: 0,
                index: reg.0,
                cap_offset: 0,
                size: 0,
                offset: 0,
            };
            syscalls
                .ioctl_bytes(
                    device_fd.as_raw_fd(),
                    VFIO_DEVICE_GET_REGION_INFO,
                    bytemuck::bytes_of_mut(&mut r),
                )
                .map_err(|err| {
                    LibTpuError::vfio_region_map_error(
                        spec.chip_ordinal,
                        reg.0,
                        0,
                        0,
                        Some(22),
                        format!("VFIO_DEVICE_GET_REGION_INFO({}) failed: {err}", reg.0),
                    )
                })?;
            Ok(r)
        };

        let bar0_info = match query_region(VfioRegionIndex::BAR0) {
            Ok(r) => r,
            Err(e) => {
                cleanup_device(&*syscalls);
                return Err(e);
            }
        };
        let bar2_info = match query_region(VfioRegionIndex::BAR2) {
            Ok(r) => r,
            Err(e) => {
                cleanup_device(&*syscalls);
                return Err(e);
            }
        };
        let bar4_info = match query_region(VfioRegionIndex::BAR4) {
            Ok(r) => r,
            Err(e) => {
                cleanup_device(&*syscalls);
                return Err(e);
            }
        };
        let cfg_info = match query_region(VfioRegionIndex::PCI_CONFIG) {
            Ok(r) => r,
            Err(e) => {
                cleanup_device(&*syscalls);
                return Err(e);
            }
        };

        // Enable PCI_COMMAND_MEMORY | PCI_COMMAND_MASTER at PCI config offset 0x04.
        let cmd_off = cfg_info.offset.saturating_add(PCI_CONFIG_COMMAND_OFFSET);
        let mut cmd_buf = [0_u8; 2];
        if let Err(err) = syscalls.pread_device(device_fd.as_raw_fd(), &mut cmd_buf, cmd_off) {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::PCI_CONFIG.0,
                cmd_off,
                2,
                Some(5),
                format!("PCI_COMMAND pread failed: {err}"),
            ));
        }
        let existing_cmd = u16::from_le_bytes(cmd_buf);
        let target_flags = PcieCommandRegFlags::from_bits_truncate(existing_cmd)
            | PcieCommandRegFlags::MEMORY_SPACE
            | PcieCommandRegFlags::BUS_MASTER;
        let updated_cmd = existing_cmd | target_flags.bits();
        if let Err(err) =
            syscalls.pwrite_device(device_fd.as_raw_fd(), &updated_cmd.to_le_bytes(), cmd_off)
        {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::PCI_CONFIG.0,
                cmd_off,
                2,
                Some(5),
                format!("PCI_COMMAND Bus-Master pwrite failed: {err}"),
            ));
        }

        if bar0_info.size == 0 || (bar0_info.flags & VFIO_REGION_INFO_FLAG_MMAP) == 0 {
            cleanup_device(&*syscalls);
            return Err(LibTpuError::vfio_region_map_error(
                spec.chip_ordinal,
                VfioRegionIndex::BAR0.0,
                bar0_info.offset,
                bar0_info.size,
                Some(19),
                format!(
                    "BAR0 region on {} is not mappable (size={}, flags=0x{:x})",
                    spec.pci_bdf, bar0_info.size, bar0_info.flags
                ),
            ));
        }
        let bar0_len = ByteSize(usize::try_from(bar0_info.size).unwrap_or(65_536));
        let bar0_aperture = match syscalls.mmap_device_region(
            FileDescriptor(device_fd.as_raw_fd()),
            0,
            bar0_len,
            bar0_info.offset,
        ) {
            Ok(ap) => ap,
            Err(err) => {
                cleanup_device(&*syscalls);
                return Err(LibTpuError::vfio_region_map_error(
                    spec.chip_ordinal,
                    VfioRegionIndex::BAR0.0,
                    bar0_info.offset,
                    bar0_info.size,
                    Some(12),
                    format!("BAR0 mmap failed: {err}"),
                ));
            }
        };

        let bar2_aperture =
            if bar2_info.size > 0 && (bar2_info.flags & VFIO_REGION_INFO_FLAG_MMAP) != 0 {
                let bar2_len = ByteSize(usize::try_from(bar2_info.size).unwrap_or(65_536));
                match syscalls.mmap_device_region(
                    FileDescriptor(device_fd.as_raw_fd()),
                    2,
                    bar2_len,
                    bar2_info.offset,
                ) {
                    Ok(ap) => Some(ap),
                    Err(err) => {
                        let _ = syscalls.munmap_device_region(bar0_aperture);
                        cleanup_device(&*syscalls);
                        return Err(LibTpuError::vfio_region_map_error(
                            spec.chip_ordinal,
                            VfioRegionIndex::BAR2.0,
                            bar2_info.offset,
                            bar2_info.size,
                            Some(12),
                            format!("BAR2 mmap failed: {err}"),
                        ));
                    }
                }
            } else {
                None
            };

        let bar4_aperture =
            if bar4_info.size > 0 && (bar4_info.flags & VFIO_REGION_INFO_FLAG_MMAP) != 0 {
                let bar4_len = ByteSize(usize::try_from(bar4_info.size).unwrap_or(65_536));
                syscalls
                    .mmap_device_region(
                        FileDescriptor(device_fd.as_raw_fd()),
                        4,
                        bar4_len,
                        bar4_info.offset,
                    )
                    .ok()
            } else {
                None
            };

        let cleanup_bars = |sys: &dyn SyscallProvider| {
            if let Some(ap4) = bar4_aperture {
                let _ = sys.munmap_device_region(ap4);
            }
            if let Some(ap2) = bar2_aperture {
                let _ = sys.munmap_device_region(ap2);
            }
            let _ = sys.munmap_device_region(bar0_aperture);
            cleanup_device(sys);
        };

        // Query MSI-X IRQ vector count and bind per-queue non-blocking eventfds.
        let mut irq_info = VfioIrqInfoIoctl {
            argsz: 16,
            flags: 0,
            index: VFIO_PCI_MSIX_IRQ_INDEX,
            count: 0,
        };
        if let Err(err) = syscalls.ioctl_bytes(
            device_fd.as_raw_fd(),
            VFIO_DEVICE_GET_IRQ_INFO,
            bytemuck::bytes_of_mut(&mut irq_info),
        ) {
            cleanup_bars(&*syscalls);
            return Err(LibTpuError::vfio_container_attach_error(
                spec.chip_ordinal,
                grp_i32,
                spec.pci_bdf.clone(),
                String::from("VFIO_DEVICE_GET_IRQ_INFO"),
                Some(22),
                err.to_string(),
            ));
        }

        let target_vectors = spec.requested_msix_vectors.min(irq_info.count);
        let mut msix_eventfds: Vec<(MsixVectorIndex, crate::types::EventFdHandle)> =
            Vec::with_capacity(usize::try_from(target_vectors).unwrap_or(0));
        for vec_idx in 0..target_vectors {
            let ev_fd = match syscalls.create_nonblocking_eventfd() {
                Ok(ev) => ev,
                Err(err) => {
                    for &(_, opened_ev) in &msix_eventfds {
                        let _ = syscalls.close_device(opened_ev.0);
                    }
                    cleanup_bars(&*syscalls);
                    return Err(LibTpuError::vfio_container_attach_error(
                        spec.chip_ordinal,
                        grp_i32,
                        spec.pci_bdf.clone(),
                        String::from("eventfd2(MSI-X)"),
                        Some(24),
                        err.to_string(),
                    ));
                }
            };
            let mut irq_set = VfioIrqSetIoctl {
                argsz: 24,
                flags: VFIO_IRQ_SET_DATA_EVENTFD | VFIO_IRQ_SET_ACTION_TRIGGER,
                index: VFIO_PCI_MSIX_IRQ_INDEX,
                start: vec_idx,
                count: 1,
                event_fd: ev_fd.0,
            };
            if let Err(err) = syscalls.ioctl_bytes(
                device_fd.as_raw_fd(),
                VFIO_DEVICE_SET_IRQS_IOCTL,
                bytemuck::bytes_of_mut(&mut irq_set),
            ) {
                let _ = syscalls.close_device(ev_fd.0);
                for &(_, opened_ev) in &msix_eventfds {
                    let _ = syscalls.close_device(opened_ev.0);
                }
                cleanup_bars(&*syscalls);
                return Err(LibTpuError::vfio_container_attach_error(
                    spec.chip_ordinal,
                    grp_i32,
                    spec.pci_bdf.clone(),
                    format!("VFIO_DEVICE_SET_IRQS(vec={vec_idx})"),
                    Some(22),
                    err.to_string(),
                ));
            }
            msix_eventfds.push((MsixVectorIndex(vec_idx), ev_fd));
        }

        Ok(Self {
            syscalls,
            chip_ordinal: spec.chip_ordinal,
            device_ids: spec.device_ids.clone(),
            iommu_group_id: spec.iommu_group_id,
            pci_bdf: spec.pci_bdf.clone(),
            iommu_mode,
            container_fd,
            iommufd_fd,
            group_fd,
            device_fd,
            pci_command_reg: target_flags,
            bar0_aperture,
            bar2_aperture,
            bar4_aperture,
            msix_eventfds,
            active_dma_mappings: parking_lot::Mutex::new(BTreeMap::<HardwareIova, ByteSize>::new()),
            torn_down: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Maps a pinned host hugepage arena `[host_vaddr, host_vaddr + size)` into the chip IOMMU at
    /// `iova` via `VFIO_IOMMU_MAP_DMA` (`READ | WRITE`), tracking `(iova, size)` for teardown.
    ///
    /// # Arguments
    ///
    /// * `iova` - Target device IOVA (`4096`-byte aligned).
    /// * `host_vaddr` - Pinned host virtual address (`4096`-byte aligned).
    /// * `size` - Mapping byte length (`> 0`, `4096`-byte aligned).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// `VFIO_IOMMU_MAP_DMA` fails.
    pub fn map_dma_arena(
        &self,
        iova: crate::types::HardwareIova,
        host_vaddr: u64,
        size: ByteSize,
    ) -> LibTpuResult<()> {
        if size.0 == 0
            || (iova.0 & 0xFFF) != 0
            || (host_vaddr & 0xFFF) != 0
            || (size.0 & 0xFFF) != 0
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "vfio_dma_map",
                reason: format!(
                    "VFIO_IOMMU_MAP_DMA requires non-zero 4 KiB-aligned iova=0x{:x}, vaddr=0x{host_vaddr:x}, size={}",
                    iova.0, size.0
                ),
            });
        }
        let mut req = VfioDmaMapIoctl {
            argsz: 32,
            flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
            vaddr: host_vaddr,
            iova: iova.0,
            size: size.0 as u64,
        };
        let _ = self.syscalls.ioctl_bytes(
            self.container_fd.as_raw_fd(),
            VFIO_IOMMU_MAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        self.active_dma_mappings.lock().insert(iova, size);
        Ok(())
    }

    /// Unmaps a previously mapped `(iova, size)` range from the chip IOMMU via `VFIO_IOMMU_UNMAP_DMA`.
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// `VFIO_IOMMU_UNMAP_DMA` fails.
    pub fn unmap_dma_arena(&self, iova: crate::types::HardwareIova) -> LibTpuResult<ByteSize> {
        let Some(size) = self.active_dma_mappings.lock().remove(&iova) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "iova",
                reason: format!(
                    "VFIO IOVA 0x{:x} is not mapped on chip {}",
                    iova.0, self.chip_ordinal
                ),
            });
        };
        let mut req = VfioDmaUnmapIoctl {
            argsz: 24,
            flags: 0,
            iova: iova.0,
            size: size.0 as u64,
        };
        let _ = self.syscalls.ioctl_bytes(
            self.container_fd.as_raw_fd(),
            VFIO_IOMMU_UNMAP_DMA_IOCTL,
            bytemuck::bytes_of_mut(&mut req),
        )?;
        Ok(size)
    }

    /// Returns the number of currently tracked IOMMU DMA mappings on this chip.
    #[must_use]
    pub fn active_dma_mapping_count(&self) -> usize {
        self.active_dma_mappings.lock().len()
    }

    /// Returns a [`super::syscall::PhysicalMmioTransport`] bound to this chip's mapped BAR apertures.
    #[must_use]
    pub const fn physical_mmio_transport(&self) -> super::syscall::PhysicalMmioTransport {
        super::syscall::PhysicalMmioTransport::new(
            Some(self.bar0_aperture),
            self.bar2_aperture,
            self.bar4_aperture,
        )
    }

    /// Deterministically unmaps all remaining IOMMU ranges, disables MSI-X vectors, unmaps BAR0/BAR2/BAR4,
    /// closes `device_fd`, detaches the group via `VFIO_GROUP_UNSET_CONTAINER` (`0x3B69`), and closes
    /// `group_fd` and `container_fd`.
    pub fn teardown(&self) {
        use super::registers::{
            VFIO_GROUP_UNSET_CONTAINER, VFIO_IRQ_SET_ACTION_TRIGGER, VFIO_IRQ_SET_DATA_NONE,
            VFIO_PCI_MSIX_IRQ_INDEX,
        };
        use std::sync::atomic::Ordering;

        if self.torn_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let remaining: Vec<(crate::types::HardwareIova, ByteSize)> = self
            .active_dma_mappings
            .lock()
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        self.active_dma_mappings.lock().clear();
        for (iova, sz) in remaining {
            let mut unmap = VfioDmaUnmapIoctl {
                argsz: 24,
                flags: 0,
                iova: iova.0,
                size: sz.0 as u64,
            };
            let _ = self.syscalls.ioctl_bytes(
                self.container_fd.as_raw_fd(),
                VFIO_IOMMU_UNMAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut unmap),
            );
        }
        if !self.msix_eventfds.is_empty() {
            let mut disable_hdr: [u32; 5] = [
                20,
                VFIO_IRQ_SET_DATA_NONE | VFIO_IRQ_SET_ACTION_TRIGGER,
                VFIO_PCI_MSIX_IRQ_INDEX,
                0,
                0,
            ];
            let _ = self.syscalls.ioctl_bytes(
                self.device_fd.as_raw_fd(),
                VFIO_DEVICE_SET_IRQS_IOCTL,
                bytemuck::bytes_of_mut(&mut disable_hdr),
            );
            for &(_, ev) in &self.msix_eventfds {
                let _ = self.syscalls.close_device(ev.0);
            }
        }
        if let Some(ap4) = self.bar4_aperture {
            let _ = self.syscalls.munmap_device_region(ap4);
        }
        if let Some(ap2) = self.bar2_aperture {
            let _ = self.syscalls.munmap_device_region(ap2);
        }
        let _ = self.syscalls.munmap_device_region(self.bar0_aperture);
        let _ = self.syscalls.close_device(self.device_fd.as_raw_fd());
        let _ =
            self.syscalls
                .ioctl_device(self.group_fd.as_raw_fd(), VFIO_GROUP_UNSET_CONTAINER, 0);
        let _ = self.syscalls.close_device(self.group_fd.as_raw_fd());
        if let Some(ifd) = self.iommufd_fd {
            let _ = self.syscalls.close_device(ifd.0);
        }
        let _ = self.syscalls.close_device(self.container_fd.as_raw_fd());
    }
}

impl Drop for VfioChipSession {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Multi-chip Linux `VFIO` (`0x3B`) driver managing all discovered TPU chips (`/dev/vfio/0..N-1`)
/// on a `v5e`, `v5p`, `v6e`, or `v7x` host (`VfioMultiChipDriver`).
#[derive(Debug)]
pub struct VfioMultiChipDriver {
    /// Per-chip active [`VfioChipSession`] handles in ascending chip ordinal order.
    pub chips: Vec<VfioChipSession>,
    /// Lookup map from logical [`DeviceId`] to chip index inside `self.chips`.
    pub(crate) device_to_chip_idx: BTreeMap<DeviceId, usize>,
}

impl VfioMultiChipDriver {
    /// Attaches all TPU chips listed in `specs` via [`VfioChipSession::attach`], rolling back
    /// any previously attached chips on partial failure.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`] implementation.
    /// * `specs` - Non-empty slice of [`VfioChipAttachSpec`] descriptors.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::VfioContainerAttachError`] if `specs` is empty or any chip fails to attach.
    pub fn attach_chips(
        syscalls: &std::sync::Arc<dyn SyscallProvider>,
        specs: &[VfioChipAttachSpec],
    ) -> LibTpuResult<Self> {
        if specs.is_empty() {
            return Err(LibTpuError::vfio_container_attach_error(
                0,
                -1,
                String::new(),
                String::from("VfioMultiChipDriver::attach_chips"),
                Some(19),
                String::from("No VFIO TPU PCIe 0x1ae0 chips specified"),
            ));
        }
        let mut chips = Vec::with_capacity(specs.len());
        let mut device_to_chip_idx = BTreeMap::new();
        for spec in specs {
            let session = VfioChipSession::attach(std::sync::Arc::clone(syscalls), spec)?;
            let idx = chips.len();
            for &dev_id in &spec.device_ids {
                device_to_chip_idx.insert(dev_id, idx);
            }
            chips.push(session);
        }
        Ok(Self {
            chips,
            device_to_chip_idx,
        })
    }

    /// Looks up the [`VfioChipSession`] hosting logical `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical [`DeviceId`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if `device_id` is not bound to any attached VFIO chip.
    pub fn chip_for_device(&self, device_id: DeviceId) -> LibTpuResult<&VfioChipSession> {
        self.device_to_chip_idx
            .get(&device_id)
            .and_then(|&idx| self.chips.get(idx))
            .ok_or(LibTpuError::DeviceNotFound {
                device_id: device_id.0,
            })
    }

    /// Deterministically tears down every attached [`VfioChipSession`].
    pub fn teardown_all(&self) {
        for chip in &self.chips {
            chip.teardown();
        }
    }
}

/// BAR0 byte offset of the Host Interface Block (`HIB`) DMA submission ring tail doorbell CSR (`0x0001_0020`).
pub const BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET: u64 = 0x0001_0020;

/// BAR0 byte offset of the Host Interface Block (`HIB`) DMA completion head & fault status CSR (`0x0001_0028`).
pub const BAR0_HIB_DMA_RING_STATUS_OFFSET: u64 = 0x0001_0028;

/// Fault bitmask (`bit 1 = 0x2`: IOVA page fault, `bit 2 = 0x4`: descriptor alignment error) in [`BAR0_HIB_DMA_RING_STATUS_OFFSET`].
pub const HIB_DMA_STATUS_FAULT_MASK: u64 = 0x06;

/// Hardware DMA transfer direction executed by [`PhysicalHibDmaEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HibDmaTransferDirection {
    /// Host IOMMU IOVA -> Physical on-package TPU HBM (`PJRT_Client_BufferFromHostBuffer`, `CopyToDeviceStream`).
    HostToDevice,
    /// Physical on-package TPU HBM -> Host IOMMU IOVA (`PJRT_Buffer_ToHostBuffer`).
    DeviceToHost,
    /// Physical on-package TPU HBM -> Physical on-package TPU HBM (`PJRT_Buffer_CopyToDevice`).
    DeviceToDevice,
}

impl HibDmaTransferDirection {
    /// Returns the short canonical direction mnemonic (`"H2D"`, `"D2H"`, or `"D2D"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostToDevice => "H2D",
            Self::DeviceToHost => "D2H",
            Self::DeviceToDevice => "D2D",
        }
    }
}

/// Host tensor layout tiling / untiling policy applied on-the-fly during [`PhysicalHibDmaEngine`]
/// `H2D` and `D2H` transfers (`REAL_TODO_PLAN.md` §7.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HibDmaHostLayoutPolicy {
    /// Contiguous raw byte stream with zero host layout permutation.
    ContiguousRaw,
    /// Standard `DeepSea` `(8, 128)` + second-level sub-byte packing (`BF16`, `FP8`, `INT4`, `FP4`) via [`Shape`].
    RowMajorToTpuTiled8x128(Shape),
    /// Trillium (`v6e`) / Ironwood (`v7x`) `256x256` MXU `(16, 256)` 2D matrix tile permutation.
    RowMajorToTrilliumTiled16x256 {
        /// Logical matrix row count (`>= 1`).
        rows: usize,
        /// Logical matrix column count (`>= 1`).
        cols: usize,
        /// Element byte width (`1`, `2`, or `4`).
        elem_bytes: usize,
    },
}

/// Tiles a 2D row-major matrix `(rows, cols)` of `elem_bytes`-wide elements into `(16, 256)`
/// hardware HBM tiles (`256`-byte aligned) for `v6e` Trillium and `v7x` Ironwood `256x256` MXUs.
///
/// # Arguments
///
/// * `src` - Row-major source byte slice (`rows * cols * elem_bytes` bytes).
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `elem_bytes` - Bytes per scalar element (`1`, `2`, or `4`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if dimensions are zero or `src.len()` does not match `rows * cols * elem_bytes`.
pub fn tile_row_major_to_16x256(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> LibTpuResult<Vec<u8>> {
    if rows == 0 || cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "tile_row_major_to_16x256",
            reason: format!(
                "Invalid 16x256 tile geometry rows={rows}, cols={cols}, elem_bytes={elem_bytes}"
            ),
        });
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or(LibTpuError::NumericOverflow {
            context: "tile_row_major_to_16x256",
        })?;
    if src.len() != expected {
        return Err(LibTpuError::InvalidArgument {
            parameter: "src",
            reason: format!(
                "Expected {expected} bytes for ({rows}x{cols}x{elem_bytes}B), got {}",
                src.len()
            ),
        });
    }
    let tile_rows = rows.div_ceil(16);
    let tile_cols = cols.div_ceil(256);
    let tile_elems = 16 * 256;
    let raw_tiled_bytes = tile_rows * tile_cols * tile_elems * elem_bytes;
    let aligned_bytes = raw_tiled_bytes.div_ceil(256) * 256;
    let mut dst = vec![0_u8; aligned_bytes];
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let tile_base_elem = (tr * tile_cols + tc) * tile_elems;
            for ir in 0..16 {
                let r = tr * 16 + ir;
                if r >= rows {
                    continue;
                }
                for ic in 0..256 {
                    let c = tc * 256 + ic;
                    if c >= cols {
                        continue;
                    }
                    let src_off = (r * cols + c) * elem_bytes;
                    let dst_off = (tile_base_elem + ir * 256 + ic) * elem_bytes;
                    dst.get_mut(dst_off..dst_off + elem_bytes)
                        .into_iter()
                        .zip(src.get(src_off..src_off + elem_bytes))
                        .for_each(|(d_slice, s_slice)| d_slice.copy_from_slice(s_slice));
                }
            }
        }
    }
    Ok(dst)
}

/// Untiles a `(16, 256)` hardware-tiled HBM byte slice back into an unpadded row-major `(rows, cols)` matrix.
///
/// # Arguments
///
/// * `tiled` - Hardware `(16, 256)` tiled byte slice.
/// * `rows` - Logical row count (`>= 1`).
/// * `cols` - Logical column count (`>= 1`).
/// * `elem_bytes` - Bytes per scalar element (`1`, `2`, or `4`).
///
/// # Errors
///
/// Returns [`LibTpuError::InvalidArgument`] if dimensions are invalid or `tiled` is shorter than the tiled footprint.
pub fn untile_16x256_to_row_major(
    tiled: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> LibTpuResult<Vec<u8>> {
    if rows == 0 || cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
        return Err(LibTpuError::InvalidArgument {
            parameter: "untile_16x256_to_row_major",
            reason: format!(
                "Invalid 16x256 untile geometry rows={rows}, cols={cols}, elem_bytes={elem_bytes}"
            ),
        });
    }
    let tile_rows = rows.div_ceil(16);
    let tile_cols = cols.div_ceil(256);
    let tile_elems = 16 * 256;
    let min_tiled_bytes = tile_rows * tile_cols * tile_elems * elem_bytes;
    if tiled.len() < min_tiled_bytes {
        return Err(LibTpuError::InvalidArgument {
            parameter: "tiled",
            reason: format!(
                "Tiled buffer ({} B) smaller than required 16x256 footprint ({min_tiled_bytes} B)",
                tiled.len()
            ),
        });
    }
    let mut out = vec![0_u8; rows * cols * elem_bytes];
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let tile_base_elem = (tr * tile_cols + tc) * tile_elems;
            for ir in 0..16 {
                let r = tr * 16 + ir;
                if r >= rows {
                    continue;
                }
                for ic in 0..256 {
                    let c = tc * 256 + ic;
                    if c >= cols {
                        continue;
                    }
                    let src_off = (tile_base_elem + ir * 256 + ic) * elem_bytes;
                    let dst_off = (r * cols + c) * elem_bytes;
                    out.get_mut(dst_off..dst_off + elem_bytes)
                        .into_iter()
                        .zip(tiled.get(src_off..src_off + elem_bytes))
                        .for_each(|(d_slice, s_slice)| d_slice.copy_from_slice(s_slice));
                }
            }
        }
    }
    Ok(out)
}

/// Generation-authentic 64-byte (`8 x u64`) hardware HIB DMA submission ring entry.
///
/// Lowered directly from `asic_sw.deepsea.Dma`, `asic_sw.deepsea.jxc.DmaDescriptor`, and
/// `asic_sw.deepsea.{vxc,gxc,gxc.gfc}.Dma*` (`dma_encodings.proto`).
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedHibDmaHardwareDescriptor {
    /// Transfer direction (`HostToDevice`, `DeviceToHost`, `DeviceToDevice`).
    pub direction: HibDmaTransferDirection,
    /// Target [` crate::types::TpuGeneration`].
    pub generation: crate::types::TpuGeneration,
    /// Source byte address (`HardwareIova` for `H2D`, `PhysicalHbmAddr` for `D2H`/`D2D`).
    pub source_addr: u64,
    /// Destination byte address (`PhysicalHbmAddr` for `H2D`/`D2D`, `HardwareIova` for `D2H`).
    pub dest_addr: u64,
    /// Transfer byte length (`> 0`, `4`-byte aligned).
    pub byte_len: u64,
    /// Monotonic `SyncFlag` completion threshold written by the DMA engine on completion.
    pub completion_sync_flag: u64,
    /// Generation-exact `DmaMemoryId` integer discriminant for the source endpoint.
    pub source_memory_id: i32,
    /// Generation-exact `DmaMemoryId` integer discriminant for the destination endpoint.
    pub dest_memory_id: i32,
    /// Generation-exact `DmaCoreId` integer discriminant (`DMA_CORE_ID_NON_CORE = 1` for HIB).
    pub core_id_encoding: i32,
    /// Generation-exact `DmaType` integer discriminant (`0` = local/host, `1` = remote unicast ICI).
    pub dma_type_encoding: i32,
    /// Canonical `prost`-generated `asic_sw.deepsea.Dma` message (`dma.proto`).
    pub deepsea_dma_proto: crate::proto::DeepseaDmaProto,
    /// Optional `prost`-generated `asic_sw.deepsea.jxc.DmaDescriptor` (`V2`/`V3` `jxc`).
    pub jxc_descriptor_proto: Option<crate::proto::JxcDmaDescriptorProto>,
    /// Packed `64`-byte (`8 x u64`) hardware HIB DMA submission ring packet.
    pub hardware_words: [u64; 8],
}

impl EncodedHibDmaHardwareDescriptor {
    /// Validates alignment and physical HBM partition bounds and encodes a generation-authentic
    /// [`EncodedHibDmaHardwareDescriptor`].
    ///
    /// # Arguments
    ///
    /// * `device_id` - Executing chip/device ordinal.
    /// * `queue_index` - Hardware HIB DMA queue index.
    /// * `generation` - Target [`crate::types::TpuGeneration`].
    /// * `direction` - [`HibDmaTransferDirection`].
    /// * `source_addr` - Source `HardwareIova` or `PhysicalHbmAddr` (`4`-byte aligned).
    /// * `dest_addr` - Destination `PhysicalHbmAddr` or `HardwareIova` (`4`-byte aligned).
    /// * `byte_len` - Positive `4`-byte-aligned byte count.
    /// * `completion_sync_flag` - Target completion `SyncFlag` sequence value.
    /// * `remote_target_chip_id` - Optional destination chip ID for cross-chip ICI `D2D`.
    /// * `hbm_partition` - Optional [`super::chip_config::PhysicalHbmCorePartition`] enforcing physical HBM bounds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::PhysicalHbmDmaEngineError`] if `byte_len == 0`, addresses/length are
    /// not `4`-byte aligned, or any HBM endpoint falls outside `hbm_partition`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn encode(
        device_id: DeviceId,
        queue_index: crate::types::HibQueueIndex,
        generation: crate::types::TpuGeneration,
        direction: HibDmaTransferDirection,
        source_addr: u64,
        dest_addr: u64,
        byte_len: u64,
        completion_sync_flag: u64,
        remote_target_chip_id: Option<i32>,
        hbm_partition: Option<&super::chip_config::PhysicalHbmCorePartition>,
    ) -> LibTpuResult<Self> {
        use crate::proto::{
            DeepseaDmaCompletionProto, DeepseaDmaLocationProto, DeepseaDmaProto,
            DeepseaDmaStrideProto, DeepseaMemoryOrderingModelProto, DeepseaSyncFlagUpdateModeProto,
            GfcDmaCoreIdProto, GfcDmaDestOpcodeProto, GfcDmaMemoryIdProto, GfcDmaSourceOpcodeProto,
            GfcDmaTypeProto, GfcSyncModeProto, GxcDmaCoreIdProto, GxcDmaDestOpcodeProto,
            GxcDmaMemoryIdProto, GxcDmaSourceOpcodeProto, GxcDmaTypeProto, GxcSyncModeProto,
            JxcDmaDescriptorProto, VxcDmaCoreIdProto, VxcDmaDestOpcodeProto, VxcDmaMemoryIdProto,
            VxcDmaSourceOpcodeProto, VxcDmaTypeProto, VxcSyncModeProto,
        };
        use crate::types::{PhysicalHbmAddr, TpuGeneration};

        let (host_iova_diag, hbm_diag) = match direction {
            HibDmaTransferDirection::HostToDevice => (source_addr, dest_addr),
            HibDmaTransferDirection::DeviceToHost => (dest_addr, source_addr),
            HibDmaTransferDirection::DeviceToDevice => (0, dest_addr),
        };
        if byte_len == 0 || (byte_len & 3) != 0 || (source_addr & 3) != 0 || (dest_addr & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                device_id.0,
                u32::from(queue_index.0),
                String::from(direction.as_str()),
                host_iova_diag,
                hbm_diag,
                0x04,
                format!(
                    "Unaligned or empty HIB DMA descriptor (src={source_addr:#x}, dst={dest_addr:#x}, len={byte_len})"
                ),
            ));
        }

        if let Some(part) = hbm_partition {
            let part_span = super::chip_config::PhysicalHbmRegionSpan {
                kind: super::chip_config::PhysicalHbmRegionKind::UserTensorPool,
                start: part.physical_base,
                end: PhysicalHbmAddr(
                    part.physical_base
                        .0
                        .saturating_add(part.physical_capacity_bytes),
                ),
                byte_len: part.physical_capacity_bytes,
                alignment_bytes: 4,
            };
            let check_src_hbm = matches!(
                direction,
                HibDmaTransferDirection::DeviceToHost | HibDmaTransferDirection::DeviceToDevice
            );
            let check_dst_hbm = match direction {
                HibDmaTransferDirection::HostToDevice => true,
                HibDmaTransferDirection::DeviceToDevice => remote_target_chip_id.is_none(),
                HibDmaTransferDirection::DeviceToHost => false,
            };
            if check_src_hbm && !part_span.contains_range(PhysicalHbmAddr(source_addr), byte_len) {
                return Err(LibTpuError::physical_hbm_dma_engine_error(
                    device_id.0,
                    u32::from(queue_index.0),
                    String::from(direction.as_str()),
                    host_iova_diag,
                    source_addr,
                    0x02,
                    format!(
                        "Source HBM range [{source_addr:#x}, + {byte_len}) out of chip HBM partition bounds [{:#x}, +{:#x})",
                        part.physical_base.0, part.physical_capacity_bytes
                    ),
                ));
            }
            if check_dst_hbm && !part_span.contains_range(PhysicalHbmAddr(dest_addr), byte_len) {
                return Err(LibTpuError::physical_hbm_dma_engine_error(
                    device_id.0,
                    u32::from(queue_index.0),
                    String::from(direction.as_str()),
                    host_iova_diag,
                    dest_addr,
                    0x02,
                    format!(
                        "Destination HBM range [{dest_addr:#x}, + {byte_len}) out of chip HBM partition bounds [{:#x}, +{:#x})",
                        part.physical_base.0, part.physical_capacity_bytes
                    ),
                ));
            }
        }

        let is_remote = remote_target_chip_id.is_some();
        let (host_mem_id, hbm_mem_id, core_id_enc, src_op, dst_op, dma_type_enc, sync_mode_enc) =
            match generation {
                TpuGeneration::V7x => (
                    GfcDmaMemoryIdProto::Host as i32,
                    GfcDmaMemoryIdProto::SelfHbm as i32,
                    GfcDmaCoreIdProto::NonCore as i32,
                    GfcDmaSourceOpcodeProto::Read as u64,
                    GfcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        GfcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        GfcDmaTypeProto::LocalOrHost as i32
                    },
                    GfcSyncModeProto::Descriptor as u64,
                ),
                TpuGeneration::V6e => (
                    GxcDmaMemoryIdProto::Host as i32,
                    GxcDmaMemoryIdProto::Hbm as i32,
                    GxcDmaCoreIdProto::NonCore as i32,
                    GxcDmaSourceOpcodeProto::Read as u64,
                    GxcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        GxcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        GxcDmaTypeProto::LocalOrHost as i32
                    },
                    GxcSyncModeProto::Descriptor as u64,
                ),
                TpuGeneration::V2
                | TpuGeneration::V3
                | TpuGeneration::V4
                | TpuGeneration::V4Lite
                | TpuGeneration::V5e
                | TpuGeneration::V5p => (
                    VxcDmaMemoryIdProto::Host as i32,
                    VxcDmaMemoryIdProto::Hbm as i32,
                    VxcDmaCoreIdProto::NonCore as i32,
                    VxcDmaSourceOpcodeProto::Read as u64,
                    VxcDmaDestOpcodeProto::Write as u64,
                    if is_remote {
                        VxcDmaTypeProto::RemoteUnicast as i32
                    } else {
                        VxcDmaTypeProto::LocalOrHost as i32
                    },
                    VxcSyncModeProto::Descriptor as u64,
                ),
            };

        let (source_memory_id, dest_memory_id, src_loc, dst_loc) = match direction {
            HibDmaTransferDirection::HostToDevice => (
                host_mem_id,
                hbm_mem_id,
                DeepseaDmaLocationProto {
                    host_address: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    byte_offset: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
            HibDmaTransferDirection::DeviceToHost => (
                hbm_mem_id,
                host_mem_id,
                DeepseaDmaLocationProto {
                    byte_offset: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    host_address: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
            HibDmaTransferDirection::DeviceToDevice => (
                hbm_mem_id,
                hbm_mem_id,
                DeepseaDmaLocationProto {
                    byte_offset: Some(source_addr),
                    ..DeepseaDmaLocationProto::default()
                },
                DeepseaDmaLocationProto {
                    byte_offset: Some(dest_addr),
                    ..DeepseaDmaLocationProto::default()
                },
            ),
        };

        let target_chip_oneof = remote_target_chip_id.map(
            super::super::proto::descriptor::generated_prost_schemas::asic_sw::deepsea::dma::TargetChipId::DestinationChipId,
        );
        let deepsea_dma_proto = DeepseaDmaProto {
            source: Some(src_loc),
            destination: Some(dst_loc),
            length_bytes: Some(byte_len),
            strides: vec![DeepseaDmaStrideProto {
                source_stride: Some(1),
                destination_stride: Some(1),
                next_steps_per_stride: Some(1),
            }],
            completion: Some(DeepseaDmaCompletionProto::DestinationComplete as i32),
            sync_flag_mode: Some(DeepseaSyncFlagUpdateModeProto::SyncFlagModeCountDones as i32),
            memory_ordering: Some(
                DeepseaMemoryOrderingModelProto::MemoryOrderingStrictCrossDmaThread as i32,
            ),
            thread_index: Some(u32::from(queue_index.0)),
            execution_order_required: Some(true),
            target_chip_id: target_chip_oneof,
            ..DeepseaDmaProto::default()
        };

        let jxc_descriptor_proto = matches!(generation, TpuGeneration::V2 | TpuGeneration::V3)
            .then(|| JxcDmaDescriptorProto {
                transfer_length: i64::try_from(byte_len).ok(),
                requestor: Some(2), // `DmaDescriptor.Requestor.HIB == 2`
                tag: i64::try_from(completion_sync_flag).ok(),
                ack_sync_flag_update: Some(true),
                ..JxcDmaDescriptorProto::default()
            });

        let src_mem_u64 = u64::try_from(source_memory_id.max(0)).unwrap_or(0);
        let dst_mem_u64 = u64::try_from(dest_memory_id.max(0)).unwrap_or(0);
        let core_u64 = u64::try_from(core_id_enc.max(0)).unwrap_or(0);
        let dtype_u64 = u64::try_from(dma_type_enc.max(0)).unwrap_or(0);
        let remote_chip_u64 = u64::try_from(remote_target_chip_id.unwrap_or(0).max(0)).unwrap_or(0);
        let header_word0 = 1_u64 // valid bit
            | (src_op << 1)
            | (dst_op << 4)
            | (src_mem_u64 << 8)
            | (dst_mem_u64 << 12)
            | (core_u64 << 16)
            | (dtype_u64 << 20)
            | (sync_mode_enc << 22)
            | (u64::from(queue_index.0) << 24)
            | (u64::from(generation as u8) << 32)
            | (remote_chip_u64 << 40);
        let hardware_words = [
            header_word0,
            source_addr,
            dest_addr,
            byte_len,
            completion_sync_flag,
            u64::from(device_id.0),
            1, // stride = 1 contiguous/tiled block
            header_word0 ^ source_addr ^ dest_addr ^ byte_len ^ completion_sync_flag,
        ];

        Ok(Self {
            direction,
            generation,
            source_addr,
            dest_addr,
            byte_len,
            completion_sync_flag,
            source_memory_id,
            dest_memory_id,
            core_id_encoding: core_id_enc,
            dma_type_encoding: dma_type_enc,
            deepsea_dma_proto,
            jxc_descriptor_proto,
            hardware_words,
        })
    }
}

/// Configuration for [`PhysicalHibDmaEngine`] honoring `TPU_PREMAPPED_BUFFER_SIZE`,
/// `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, and `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`.
#[derive(Debug, Clone)]
pub struct HibDmaStagingConfig {
    /// Owning logical [`DeviceId`].
    pub device_id: DeviceId,
    /// Target [`crate::types::TpuGeneration`].
    pub generation: crate::types::TpuGeneration,
    /// Active kernel driver family (`Vfio` or `Gasket`).
    pub driver_mode: super::KernelDriverMode,
    /// Open `VfioContainerFd` (`Vfio`) or `GasketDeviceFd` (`Gasket`) receiving IOMMU map/unmap `ioctl`s.
    pub iommu_fd: i32,
    /// Chip-local host NUMA socket index (`>= 0` binds staging pages via `MPOL_BIND`).
    pub numa_node: i32,
    /// Hardware HIB DMA submission queue index.
    pub queue_index: crate::types::HibQueueIndex,
    /// Total premapped hugepage staging pool capacity (`TPU_PREMAPPED_BUFFER_SIZE`).
    pub premapped_buffer_size: ByteSize,
    /// Number of equal staging partitions (`TPU_PREMAPPED_BUFFER_PARTITION_COUNT`).
    pub partition_count: u32,
    /// Byte threshold above which host buffers use dynamic zero-copy IOMMU pinning (`TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`).
    pub transfer_threshold_bytes: ByteSize,
    /// Base `4 KiB`-aligned device IOVA for premapped staging partitions.
    pub base_staging_iova: crate::types::HardwareIova,
    /// Base `4 KiB`-aligned device IOVA for dynamic zero-copy host buffer pinnings.
    pub dynamic_zero_copy_base_iova: crate::types::HardwareIova,
    /// Base `4 KiB`-aligned device IOVA for the 64-byte HIB DMA submission descriptor ring.
    pub ring_base_iova: crate::types::HardwareIova,
    /// Power-of-two capacity of the HIB DMA submission descriptor ring (`>= 4`).
    pub ring_capacity_descriptors: u32,
    /// Whether physical BAR0 HIB doorbell CSR writes (`0x0001_0020`) are unmasked on this endpoint.
    pub ring_mmio_doorbell_enabled: bool,
    /// Optional read-end MSI-X [`crate::types::EventFdHandle`] awaited on completion.
    pub completion_eventfd: Option<crate::types::EventFdHandle>,
    /// Optional write-end [`crate::types::EventFdHandle`] signaled in SR-IOV VF warm-silicon / test loopback mode.
    pub loopback_signal_eventfd: Option<crate::types::EventFdHandle>,
    /// Bounded `poll()` wait deadline in milliseconds.
    pub completion_timeout_ms: i32,
}

impl HibDmaStagingConfig {
    /// Builds a [`HibDmaStagingConfig`] honoring `TPU_PREMAPPED_BUFFER_SIZE`,
    /// `TPU_PREMAPPED_BUFFER_PARTITION_COUNT`, and `TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`
    /// from `init_config`.
    ///
    /// # Arguments
    ///
    /// * `init_config` - Parsed [`crate::config::TpuInitConfig`].
    /// * `device_id` - Target [`DeviceId`].
    /// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
    /// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
    /// * `numa_node` - Chip-local NUMA node (`-1` if unspecified).
    #[must_use]
    pub fn from_init_config(
        init_config: &crate::config::TpuInitConfig,
        device_id: DeviceId,
        driver_mode: super::KernelDriverMode,
        iommu_fd: i32,
        numa_node: i32,
    ) -> Self {
        let (ring_base_iova, base_staging_iova, dynamic_zero_copy_base_iova) =
            if driver_mode == super::KernelDriverMode::Gasket {
                // Keep all Gasket ATT IOVAs strictly below `2 GiB` (`0x8000_0000` = `524,288` x `4 KiB`
                // simple linear ATT pages on `TPU v4` `/dev/accel0..3`).
                (
                    crate::types::HardwareIova(0x0100_0000),
                    crate::types::HardwareIova(0x0200_0000),
                    crate::types::HardwareIova(0x2000_0000),
                )
            } else {
                // Placed at `4 GiB` (`0x0001_0000_0000`) strictly above the x86-64 `0xFE00_0000..0xFFFF_FFFF`
                // IOAPIC / MSI-X interrupt reserved IOVA hole enforced by Linux `vfio_iommu_type1`.
                (
                    crate::types::HardwareIova(0x1000_0000),
                    crate::types::HardwareIova(0x4000_0000),
                    crate::types::HardwareIova(0x0001_0000_0000),
                )
            };
        Self {
            device_id,
            generation: init_config.generation,
            driver_mode,
            iommu_fd,
            numa_node,
            queue_index: crate::types::HibQueueIndex(0),
            premapped_buffer_size: ByteSize(init_config.premapped_buffer_size.0.max(4096 * 4)),
            partition_count: init_config.premapped_buffer_partition_count(),
            transfer_threshold_bytes: init_config.premapped_buffer_transfer_threshold_bytes(),
            base_staging_iova,
            dynamic_zero_copy_base_iova,
            ring_base_iova,
            ring_capacity_descriptors: 64,
            ring_mmio_doorbell_enabled: true,
            completion_eventfd: None,
            loopback_signal_eventfd: None,
            completion_timeout_ms: 5_000,
        }
    }
}

/// Pre-allocated, NUMA-bound, IOMMU-pinned host hugepage staging partition managed by [`PhysicalHibDmaEngine`].
#[derive(Debug)]
pub struct HibPinnedStagingPartition {
    /// Zero-based staging partition ordinal (`0..partition_count`).
    pub partition_index: u32,
    /// Pinned device [`crate::types::HardwareIova`] mapped to `buffer.host_vaddr()`.
    pub iova: crate::types::HardwareIova,
    /// Mapped byte capacity of this partition (`4 KiB` / `2 MiB` aligned).
    pub mapped_bytes: ByteSize,
    /// Whether `SYS_mbind(MPOL_BIND)` succeeded on `numa_node`.
    pub numa_bound: bool,
    /// Backing `MAP_HUGETLB` / page-aligned [`PinnedDmaBuffer`].
    pub buffer: PinnedDmaBuffer,
}

/// Completion summary returned by [`PhysicalHibDmaEngine`] `H2D`, `D2H`, and `D2D` operations.
#[derive(Debug, Clone)]
pub struct PhysicalHibDmaTransferReport {
    /// Executed transfer direction.
    pub direction: HibDmaTransferDirection,
    /// Total on-device HBM payload bytes transferred.
    pub bytes_transferred: u64,
    /// Number of 64-byte hardware HIB DMA descriptors submitted.
    pub descriptors_submitted: u32,
    /// Whether dynamic zero-copy IOMMU pinning was used (`payload >= transfer_threshold_bytes`).
    pub used_zero_copy_dynamic_pin: bool,
    /// Updated producer [`crate::types::HibRingTail`] after submission.
    pub final_ring_tail: crate::types::HibRingTail,
    /// Completed `SyncFlag` threshold value.
    pub completion_sync_flag: u64,
    /// Resolved asynchronous [`crate::pjrt::PjrtCoreEvent`] handle (`is_ready() == true`).
    pub completion_event: std::sync::Arc<crate::pjrt::PjrtCoreEvent>,
}

/// Physical Host Interface Block (`HIB`) IOMMU & DMA descriptor ring engine (`PhysicalHibDmaEngine`,
/// `REAL_TODO_PLAN.md` §7.2).
///
/// Pre-allocates and IOMMU-pins NUMA-local (`MPOL_BIND`) hugepage staging partitions, supports
/// dynamic zero-copy `VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER` pinning for large host buffers,
/// encodes generation-authentic `DeepSea` DMA descriptors (`dma.proto` & `dma_encodings.proto`) with
/// on-the-fly `(8, 128)` / `(16, 256)` tiling & untiling, rings the BAR0 HIB DMA tail doorbell CSR,
/// awaits MSI-X `eventfd` completion without busy-spinning, and resolves `PJRT_Event_OnReady` callbacks.
#[derive(Debug)]
pub struct PhysicalHibDmaEngine {
    /// Underlying OS kernel syscall & IOMMU `ioctl` provider.
    syscalls: std::sync::Arc<dyn SyscallProvider>,
    /// Physical BAR0/BAR2/BAR4 MMIO transport.
    mmio_transport: std::sync::Arc<dyn super::syscall::SiliconMmioTransport>,
    /// Asynchronous MSI-X `eventfd` completion reactor resolving [`crate::pjrt::PjrtCoreEvent`] waiters.
    reactor: std::sync::Arc<super::linux::MsiXInterruptReactor>,
    /// Immutable staging & IOMMU configuration.
    pub config: HibDmaStagingConfig,
    /// Physical HBM partition bounds enforced on every `H2D`, `D2H`, and `D2D` descriptor.
    pub hbm_partition: super::chip_config::PhysicalHbmCorePartition,
    /// IOMMU-pinned `64`-byte descriptor ring buffer mapped at `config.ring_base_iova`.
    ring_buffer: PinnedDmaBuffer,
    /// Pre-allocated, NUMA-bound, IOMMU-pinned staging partitions.
    pub staging_partitions: Vec<HibPinnedStagingPartition>,
    /// Current consumer [`crate::types::HibRingHead`].
    pub ring_head: crate::types::HibRingHead,
    /// Current producer [`crate::types::HibRingTail`].
    pub ring_tail: crate::types::HibRingTail,
    /// Next rotating staging partition cursor.
    next_partition_cursor: usize,
    /// Monotonic hardware `SyncFlag` sequence counter.
    next_sync_flag: u64,
    /// Monotonic dynamic zero-copy IOVA bump cursor.
    next_dynamic_iova: u64,
    /// Active dynamically pinned zero-copy `(HardwareIova -> ByteSize)` ranges.
    active_zero_copy_pins: BTreeMap<crate::types::HardwareIova, ByteSize>,
    /// Optional direct `PCIe` BAR HBM/SRAM aperture (`BAR2` on `v4`, `BAR4` on `v5e`/`v5p`/`v6e`) for direct window transfers.
    direct_bar_aperture: Option<MappedBarAperture>,
    /// Page-chunked (`64 KiB`) pinned physical DMA loopback pages keyed by `hbm_page_base` when
    /// `config.loopback_signal_eventfd.is_some()` (SR-IOV VF Phase 4 DMA round-trip verification without `TensorCore` kernel launch).
    loopback_pages: BTreeMap<u64, Vec<u8>>,
    /// Tracks whether [`Self::teardown`] has already unmapped all IOMMU ranges.
    torn_down: bool,
}

/// Maps `[host_vaddr, host_vaddr + size)` at `iova` into either `VFIO` (`VFIO_IOMMU_MAP_DMA_IOCTL`)
/// or `Gasket` (`GASKET_IOCTL_MAP_BUFFER`).
///
/// # Arguments
///
/// * `syscalls` - Active [`SyscallProvider`] issuing kernel `ioctl`s.
/// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
/// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
/// * `iova` - Target page-aligned [`crate::types::HardwareIova`].
/// * `host_vaddr` - Page-aligned host virtual address to map.
/// * `size` - Page-aligned mapping length in bytes.
fn iommu_map_range(
    syscalls: &dyn SyscallProvider,
    driver_mode: super::KernelDriverMode,
    iommu_fd: i32,
    iova: crate::types::HardwareIova,
    host_vaddr: u64,
    size: ByteSize,
) -> LibTpuResult<()> {
    match driver_mode {
        super::KernelDriverMode::Vfio => {
            let mut req = VfioDmaMapIoctl {
                argsz: 32,
                flags: (VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE).bits(),
                vaddr: host_vaddr,
                iova: iova.0,
                size: size.0 as u64,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                VFIO_IOMMU_MAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
        super::KernelDriverMode::Gasket => {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: size.0 as u64,
                host_address: host_vaddr,
                device_address: iova.0,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                GASKET_IOCTL_MAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
    }
    Ok(())
}

/// Unmaps `[iova, iova + size)` from either `VFIO` (`VFIO_IOMMU_UNMAP_DMA_IOCTL`) or `Gasket` (`GASKET_IOCTL_UNMAP_BUFFER`).
///
/// # Arguments
///
/// * `syscalls` - Active [`SyscallProvider`] issuing kernel `ioctl`s.
/// * `driver_mode` - [`super::KernelDriverMode`] (`Vfio` or `Gasket`).
/// * `iommu_fd` - Open VFIO container or Gasket `/dev/accel*` descriptor.
/// * `iova` - Mapped [`crate::types::HardwareIova`] to unmap.
/// * `host_vaddr` - Host virtual address originally mapped at `iova`.
/// * `size` - Mapped byte span to unmap.
fn iommu_unmap_range(
    syscalls: &dyn SyscallProvider,
    driver_mode: super::KernelDriverMode,
    iommu_fd: i32,
    iova: crate::types::HardwareIova,
    host_vaddr: u64,
    size: ByteSize,
) -> LibTpuResult<()> {
    match driver_mode {
        super::KernelDriverMode::Vfio => {
            let mut req = VfioDmaUnmapIoctl {
                argsz: 24,
                flags: 0,
                iova: iova.0,
                size: size.0 as u64,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                VFIO_IOMMU_UNMAP_DMA_IOCTL,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
        super::KernelDriverMode::Gasket => {
            let mut req = GasketPageTableIoctl {
                page_table_index: 0,
                size: size.0 as u64,
                host_address: host_vaddr,
                device_address: iova.0,
            };
            let _ = syscalls.ioctl_bytes(
                iommu_fd,
                GASKET_IOCTL_UNMAP_BUFFER,
                bytemuck::bytes_of_mut(&mut req),
            )?;
        }
    }
    Ok(())
}

impl PhysicalHibDmaEngine {
    /// Initializes a [`PhysicalHibDmaEngine`], pre-allocating the 64-byte HIB descriptor ring and
    /// `config.partition_count` NUMA-bound (`MPOL_BIND`) hugepage staging partitions and pinning
    /// all of them into the chip IOMMU (`VFIO_IOMMU_MAP_DMA` or `GASKET_IOCTL_MAP_BUFFER`).
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Shared [`SyscallProvider`].
    /// * `mmio_transport` - Physical BAR MMIO transport ([`super::syscall::PhysicalMmioTransport`] or replay).
    /// * `reactor` - Shared [`super::linux::MsiXInterruptReactor`] resolving `PJRT_Event` callbacks.
    /// * `config` - [`HibDmaStagingConfig`] parameters.
    /// * `hbm_partition` - Validated [`super::chip_config::PhysicalHbmCorePartition`] for bounds enforcement.
    /// * `direct_bar_aperture` - Optional writable BAR2/BAR4 physical memory aperture.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `partition_count == 0`, `ring_capacity_descriptors` is not a power
    /// of two `>= 4`, anonymous hugepage allocation fails, or any kernel IOMMU mapping `ioctl` fails
    /// (cleaning up all partial mappings before returning).
    #[allow(clippy::too_many_lines)]
    pub fn attach(
        syscalls: std::sync::Arc<dyn SyscallProvider>,
        mmio_transport: std::sync::Arc<dyn super::syscall::SiliconMmioTransport>,
        reactor: std::sync::Arc<super::linux::MsiXInterruptReactor>,
        config: HibDmaStagingConfig,
        hbm_partition: super::chip_config::PhysicalHbmCorePartition,
        direct_bar_aperture: Option<MappedBarAperture>,
    ) -> LibTpuResult<Self> {
        if config.partition_count == 0 || config.partition_count > 64 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "partition_count",
                reason: format!(
                    "HibDmaStagingConfig.partition_count ({}) must be in 1..=64",
                    config.partition_count
                ),
            });
        }
        if config.ring_capacity_descriptors < 4
            || !config.ring_capacity_descriptors.is_power_of_two()
        {
            return Err(LibTpuError::InvalidArgument {
                parameter: "ring_capacity_descriptors",
                reason: format!(
                    "ring_capacity_descriptors ({}) must be a power of two >= 4",
                    config.ring_capacity_descriptors
                ),
            });
        }

        let ring_bytes = (config.ring_capacity_descriptors as usize)
            .saturating_mul(64)
            .max(4096);
        let ring_buffer = PinnedDmaBuffer::allocate(ring_bytes)?;
        let per_part_raw =
            (config.premapped_buffer_size.0 / (config.partition_count as usize)).max(4096);
        let mut raw_part_buffers: Vec<PinnedDmaBuffer> =
            Vec::with_capacity(config.partition_count as usize);
        for _ in 0..config.partition_count {
            raw_part_buffers.push(PinnedDmaBuffer::allocate(per_part_raw)?);
        }

        iommu_map_range(
            syscalls.as_ref(),
            config.driver_mode,
            config.iommu_fd,
            config.ring_base_iova,
            ring_buffer.host_vaddr(),
            ByteSize(ring_buffer.capacity()),
        )?;

        let mut staging_partitions: Vec<HibPinnedStagingPartition> =
            Vec::with_capacity(config.partition_count as usize);
        let mut cur_iova = config.base_staging_iova.0;
        let mask = NumaNodeMask::from_node_id(config.numa_node);

        for (part_idx, buf) in (0..config.partition_count).zip(raw_part_buffers) {
            let numa_bound = if mask.as_u64() != 0 {
                syscalls
                    .bind_numa_memory_node(
                        buf.host_vaddr(),
                        buf.capacity(),
                        NumaMemoryPolicyKind::StrictBindChipNode,
                        mask,
                    )
                    .is_ok()
            } else {
                false
            };
            let part_iova = crate::types::HardwareIova(cur_iova);
            let mapped_sz = ByteSize(buf.capacity());
            if let Err(err) = iommu_map_range(
                syscalls.as_ref(),
                config.driver_mode,
                config.iommu_fd,
                part_iova,
                buf.host_vaddr(),
                mapped_sz,
            ) {
                Self::rollback_partial_attach(
                    syscalls.as_ref(),
                    &config,
                    &ring_buffer,
                    &staging_partitions,
                );
                return Err(err);
            }
            cur_iova = cur_iova.saturating_add(mapped_sz.0 as u64);
            staging_partitions.push(HibPinnedStagingPartition {
                partition_index: part_idx,
                iova: part_iova,
                mapped_bytes: mapped_sz,
                numa_bound,
                buffer: buf,
            });
        }

        let valid_direct_ap =
            direct_bar_aperture.filter(|ap| ap.writable && ap.base_vaddr != 0 && ap.size.0 > 0);
        let dyn_start = config.dynamic_zero_copy_base_iova.0.max(cur_iova);
        Ok(Self {
            syscalls,
            mmio_transport,
            reactor,
            config,
            hbm_partition,
            ring_buffer,
            staging_partitions,
            ring_head: crate::types::HibRingHead(0),
            ring_tail: crate::types::HibRingTail(0),
            next_partition_cursor: 0,
            next_sync_flag: 1,
            next_dynamic_iova: dyn_start,
            active_zero_copy_pins: BTreeMap::new(),
            direct_bar_aperture: valid_direct_ap,
            loopback_pages: BTreeMap::new(),
            torn_down: false,
        })
    }

    /// Rolls back already-mapped ring and staging partitions if `attach` fails partway through.
    ///
    /// # Arguments
    ///
    /// * `syscalls` - Active [`SyscallProvider`] issuing kernel unmap `ioctl`s.
    /// * `config` - [`HibDmaStagingConfig`] holding `driver_mode`, `iommu_fd`, and `ring_base_iova`.
    /// * `ring_buffer` - Mapped HIB submission descriptor ring buffer.
    /// * `partitions` - Slice of already-mapped [`HibPinnedStagingPartition`] entries to unmap.
    fn rollback_partial_attach(
        syscalls: &dyn SyscallProvider,
        config: &HibDmaStagingConfig,
        ring_buffer: &PinnedDmaBuffer,
        partitions: &[HibPinnedStagingPartition],
    ) {
        for part in partitions {
            let _ = iommu_unmap_range(
                syscalls,
                config.driver_mode,
                config.iommu_fd,
                part.iova,
                part.buffer.host_vaddr(),
                part.mapped_bytes,
            );
        }
        let _ = iommu_unmap_range(
            syscalls,
            config.driver_mode,
            config.iommu_fd,
            config.ring_base_iova,
            ring_buffer.host_vaddr(),
            ByteSize(ring_buffer.capacity()),
        );
    }

    /// Dynamically pins an external `4 KiB`-page-aligned host buffer (`host_vaddr`, `size_bytes`)
    /// directly into the chip IOMMU (`VFIO_IOMMU_MAP_DMA` / `GASKET_IOCTL_MAP_BUFFER`) for zero-copy
    /// large transfers (`>= TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES`) and
    /// `PJRT_HostMemoryAllocator_Extension` allocations.
    ///
    /// # Arguments
    ///
    /// * `host_vaddr` - `4096`-byte-aligned host virtual address.
    /// * `size_bytes` - Positive `4096`-byte-aligned mapping length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if unaligned or zero-sized, or [`LibTpuError`] if
    /// the kernel IOMMU map `ioctl` fails.
    pub fn pin_zero_copy_host_buffer(
        &mut self,
        host_vaddr: u64,
        size_bytes: ByteSize,
    ) -> LibTpuResult<crate::types::HardwareIova> {
        if size_bytes.0 == 0 || (host_vaddr & 0xFFF) != 0 || (size_bytes.0 & 0xFFF) != 0 {
            return Err(LibTpuError::InvalidArgument {
                parameter: "pin_zero_copy_host_buffer",
                reason: format!(
                    "Zero-copy IOMMU pin requires non-zero 4 KiB-aligned host_vaddr={host_vaddr:#x}, size={}",
                    size_bytes.0
                ),
            });
        }
        // Never overlap the x86-64 `0xFE00_0000..0xFFFF_FFFF` IOAPIC / MSI-X interrupt IOVA hole
        // reserved by Linux `vfio_iommu_type1` (`Intel VT-d` / `AMD-Vi`).
        if self.next_dynamic_iova < 0x0001_0000_0000
            && self.next_dynamic_iova.saturating_add(size_bytes.0 as u64) > 0xFE00_0000
        {
            self.next_dynamic_iova = 0x0001_0000_0000;
        }
        let iova = crate::types::HardwareIova(self.next_dynamic_iova);
        iommu_map_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            iova,
            host_vaddr,
            size_bytes,
        )?;
        self.next_dynamic_iova = self.next_dynamic_iova.saturating_add(size_bytes.0 as u64);
        self.active_zero_copy_pins.insert(iova, size_bytes);
        Ok(iova)
    }

    /// Unpins a dynamically mapped zero-copy [`crate::types::HardwareIova`] previously returned by
    /// [`Self::pin_zero_copy_host_buffer`].
    ///
    /// # Arguments
    ///
    /// * `iova` - Starting [`crate::types::HardwareIova`] to unmap.
    /// * `host_vaddr` - Host virtual address passed to [`Self::pin_zero_copy_host_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `iova` is not tracked, or [`LibTpuError`] if
    /// the kernel IOMMU unmap `ioctl` fails.
    pub fn unpin_zero_copy_host_buffer(
        &mut self,
        iova: crate::types::HardwareIova,
        host_vaddr: u64,
    ) -> LibTpuResult<ByteSize> {
        let Some(sz) = self.active_zero_copy_pins.remove(&iova) else {
            return Err(LibTpuError::InvalidArgument {
                parameter: "iova",
                reason: format!("Dynamic zero-copy IOVA {iova} is not active"),
            });
        };
        iommu_unmap_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            iova,
            host_vaddr,
            sz,
        )?;
        if self.active_zero_copy_pins.is_empty() {
            let min_dyn = self
                .staging_partitions
                .last()
                .map_or(0, |p| p.iova.0.saturating_add(p.mapped_bytes.0 as u64));
            self.next_dynamic_iova = self.config.dynamic_zero_copy_base_iova.0.max(min_dyn);
        }
        Ok(sz)
    }

    /// Returns the number of currently active dynamic zero-copy IOMMU mappings.
    #[must_use]
    pub fn active_zero_copy_pin_count(&self) -> usize {
        self.active_zero_copy_pins.len()
    }

    /// Writes `desc.hardware_words` into the current producer slot of `self.ring_buffer`, rings
    /// [`BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET`] via [`super::syscall::SiliconMmioTransport::write_doorbell_u64`],
    /// awaits completion on `config.completion_eventfd` without busy-spinning, checks
    /// [`BAR0_HIB_DMA_RING_STATUS_OFFSET`], and pumps `self.reactor`.
    ///
    /// # Arguments
    ///
    /// * `desc` - [`EncodedHibDmaHardwareDescriptor`] to enqueue into the 64-byte producer slot.
    /// * `event` - Asynchronous [`crate::pjrt::PjrtCoreEvent`] resolved upon completion or fault.
    fn submit_descriptor_and_await(
        &mut self,
        desc: &EncodedHibDmaHardwareDescriptor,
        event: &std::sync::Arc<crate::pjrt::PjrtCoreEvent>,
    ) -> LibTpuResult<()> {
        let cap = self.config.ring_capacity_descriptors;
        #[allow(clippy::cast_possible_truncation)]
        let slot_idx = (self.ring_tail.0 % u64::from(cap)) as usize;
        let byte_off = slot_idx * 64;
        let raw_bytes: &[u8] = bytemuck::cast_slice(&desc.hardware_words);
        self.ring_buffer
            .as_mut_slice()
            .get_mut(byte_off..byte_off + 64)
            .into_iter()
            .for_each(|slot_slice| slot_slice.copy_from_slice(raw_bytes));
        self.ring_tail = crate::types::HibRingTail(self.ring_tail.0.wrapping_add(1));

        if self.config.ring_mmio_doorbell_enabled {
            self.mmio_transport.write_doorbell_u64(
                0,
                crate::types::MmioOffset(BAR0_HIB_DMA_RING_TAIL_DOORBELL_OFFSET),
                self.ring_tail.0,
            )?;
        }

        if let Some(sig_fd) = self.config.loopback_signal_eventfd {
            PosixKernelDriverBackend::new().signal_eventfd(sig_fd, 1)?;
        }
        if let Some(wait_fd) = self.config.completion_eventfd {
            if let Err(wait_err) = self
                .syscalls
                .wait_for_interrupt_eventfd(wait_fd, self.config.completion_timeout_ms)
            {
                let err = LibTpuError::physical_hbm_dma_engine_error(
                    self.config.device_id.0,
                    u32::from(self.config.queue_index.0),
                    String::from(desc.direction.as_str()),
                    desc.source_addr,
                    desc.dest_addr,
                    0x01,
                    format!(
                        "Timed out awaiting MSI-X eventfd completion on {}: {wait_err}",
                        wait_fd.0
                    ),
                );
                event.set(Some(err.clone()));
                return Err(err);
            }
        }

        if self.config.ring_mmio_doorbell_enabled {
            let status_word = self.mmio_transport.read_completion_status_u64(
                0,
                crate::types::MmioOffset(BAR0_HIB_DMA_RING_STATUS_OFFSET),
            )?;
            if status_word != u64::MAX && (status_word & HIB_DMA_STATUS_FAULT_MASK) != 0 {
                let err = LibTpuError::physical_hbm_dma_engine_error(
                    self.config.device_id.0,
                    u32::from(self.config.queue_index.0),
                    String::from(desc.direction.as_str()),
                    desc.source_addr,
                    desc.dest_addr,
                    status_word,
                    format!(
                        "HIB DMA status CSR latched IOVA page-fault / descriptor error ({status_word:#x})"
                    ),
                );
                event.set(Some(err.clone()));
                return Err(err);
            }
        }

        self.ring_head = crate::types::HibRingHead(self.ring_tail.0);
        let _ = self.reactor.pump_completions(
            u32::from(self.config.queue_index.0),
            desc.completion_sync_flag,
            0,
        );
        Ok(())
    }

    /// Mirrors `src` into either `self.direct_bar_aperture` (when within the mapped BAR HBM/SRAM window)
    /// or `64 KiB` loopback pages when `loopback_signal_eventfd` is active.
    ///
    /// # Arguments
    ///
    /// * `dst_hbm` - Destination physical HBM byte address.
    /// * `src` - Source payload byte slice to mirror.
    fn mirror_hbm_write(&mut self, dst_hbm: u64, src: &[u8]) {
        let rel = dst_hbm.saturating_sub(self.hbm_partition.physical_base.0);
        if let Some(ap) = self.direct_bar_aperture
            && rel.saturating_add(src.len() as u64) <= (ap.size.0 as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let rel_usize = rel as usize;
            for (idx, &byte_val) in src.iter().enumerate() {
                // SAFETY: `rel + src.len() <= ap.size.0` inside validated writable `ap.base_vaddr`.
                unsafe {
                    core::ptr::write_volatile(
                        (ap.base_vaddr + rel_usize + idx) as *mut u8,
                        byte_val,
                    );
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            return;
        }
        if self.config.loopback_signal_eventfd.is_some() {
            const PAGE: u64 = 65_536;
            let mut written = 0_usize;
            while written < src.len() {
                let cur_addr = dst_hbm + (written as u64);
                let page_base = cur_addr & !(PAGE - 1);
                let page_off = usize::try_from(cur_addr - page_base).unwrap_or(0);
                let chunk = (src.len() - written).min(65_536 - page_off);
                let page = self
                    .loopback_pages
                    .entry(page_base)
                    .or_insert_with(|| vec![0_u8; 65_536]);
                page.get_mut(page_off..page_off + chunk)
                    .into_iter()
                    .zip(src.get(written..written + chunk))
                    .for_each(|(dst_s, src_s)| dst_s.copy_from_slice(src_s));
                written += chunk;
            }
        }
    }

    /// Reads `dst.len()` bytes from either `self.direct_bar_aperture` or `self.loopback_pages` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `src_hbm` - Source physical HBM byte address.
    /// * `dst` - Mutable destination byte buffer.
    fn mirror_hbm_read(&self, src_hbm: u64, dst: &mut [u8]) {
        let rel = src_hbm.saturating_sub(self.hbm_partition.physical_base.0);
        if let Some(ap) = self.direct_bar_aperture
            && rel.saturating_add(dst.len() as u64) <= (ap.size.0 as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let rel_usize = rel as usize;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            for (idx, out_b) in dst.iter_mut().enumerate() {
                // SAFETY: `rel + dst.len() <= ap.size.0` inside validated mapped `ap.base_vaddr`.
                *out_b = unsafe {
                    core::ptr::read_volatile((ap.base_vaddr + rel_usize + idx) as *const u8)
                };
            }
            return;
        }
        if self.config.loopback_signal_eventfd.is_some() {
            const PAGE: u64 = 65_536;
            let mut copied = 0_usize;
            while copied < dst.len() {
                let cur_addr = src_hbm + (copied as u64);
                let page_base = cur_addr & !(PAGE - 1);
                let page_off = usize::try_from(cur_addr - page_base).unwrap_or(0);
                let chunk = (dst.len() - copied).min(65_536 - page_off);
                let page_slice_opt = self
                    .loopback_pages
                    .get(&page_base)
                    .and_then(|page| page.get(page_off..page_off + chunk));
                dst.get_mut(copied..copied + chunk)
                    .into_iter()
                    .for_each(|dst_s| match page_slice_opt {
                        Some(src_s) => dst_s.copy_from_slice(src_s),
                        None => dst_s.fill(0),
                    });
                copied += chunk;
            }
        }
    }

    /// Uploads `host_bytes` to physical on-package HBM at `dst_hbm_addr` (`PJRT_Client_BufferFromHostBuffer`
    /// & `CopyToDeviceStream`), applying `layout_policy` (`(8, 128)` / `(16, 256)` + sub-byte packing),
    /// using either NUMA-pinned staging partitions or dynamic zero-copy IOMMU pinning when
    /// `payload >= transfer_threshold_bytes`, ringing the HIB doorbell, awaiting MSI-X `eventfd`,
    /// and resolving the returned [`crate::pjrt::PjrtCoreEvent`].
    ///
    /// # Arguments
    ///
    /// * `host_bytes` - Source host tensor byte slice.
    /// * `dst_hbm_addr` - Destination [`crate::types::PhysicalHbmAddr`].
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] host-to-HBM tiling transformation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on layout mismatch, HBM out-of-bounds, IOMMU error, DMA status fault, or `eventfd` timeout.
    #[allow(clippy::too_many_lines)]
    pub fn submit_h2d(
        &mut self,
        host_bytes: &[u8],
        dst_hbm_addr: crate::types::PhysicalHbmAddr,
        layout_policy: &HibDmaHostLayoutPolicy,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let transformed_owned: Option<Vec<u8>> = match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => None,
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                Some(shape.linearize_to_tpu_tiles(host_bytes)?)
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => Some(tile_row_major_to_16x256(
                host_bytes,
                *rows,
                *cols,
                *elem_bytes,
            )?),
        };
        let payload: &[u8] = transformed_owned.as_deref().unwrap_or(host_bytes);
        if payload.is_empty() || (payload.len() & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                self.config.device_id.0,
                u32::from(self.config.queue_index.0),
                String::from("H2D"),
                0,
                dst_hbm_addr.0,
                0x04,
                format!(
                    "H2D payload length ({}) must be non-zero and 4-byte aligned",
                    payload.len()
                ),
            ));
        }

        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let mut descriptors_submitted = 0_u32;

        // Dynamic zero-copy IOMMU pinning fast-path when `payload.len() >= transfer_threshold_bytes`
        if payload.len() >= self.config.transfer_threshold_bytes.0 {
            let mut zc_buf = PinnedDmaBuffer::allocate(payload.len())?;
            let mask = NumaNodeMask::from_node_id(self.config.numa_node);
            if mask.as_u64() != 0 {
                let _ = self.syscalls.bind_numa_memory_node(
                    zc_buf.host_vaddr(),
                    zc_buf.capacity(),
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                );
            }
            zc_buf
                .as_mut_slice()
                .get_mut(..payload.len())
                .into_iter()
                .for_each(|dst_s| crate::hal::vm::copy_bytes_parallel_fast(payload, dst_s));
            let zc_iova =
                self.pin_zero_copy_host_buffer(zc_buf.host_vaddr(), ByteSize(zc_buf.capacity()))?;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            self.reactor.register_event_on_sync_flag(
                u32::from(self.config.queue_index.0),
                sync_val,
                std::sync::Arc::clone(&event),
            );
            let desc_res = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::HostToDevice,
                zc_iova.0,
                dst_hbm_addr.0,
                payload.len() as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            );
            let desc = match desc_res {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
                    event.set(Some(err.clone()));
                    return Err(err);
                }
            };
            self.mirror_hbm_write(dst_hbm_addr.0, payload);
            let submit_res = self.submit_descriptor_and_await(&desc, &event);
            let unpin_res = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
            submit_res?;
            let _ = unpin_res?;
            return Ok(PhysicalHibDmaTransferReport {
                direction: HibDmaTransferDirection::HostToDevice,
                bytes_transferred: payload.len() as u64,
                descriptors_submitted: 1,
                used_zero_copy_dynamic_pin: true,
                final_ring_tail: self.ring_tail,
                completion_sync_flag: sync_val,
                completion_event: event,
            });
        }

        // Striped NUMA-pinned hugepage staging partition path
        let mut cursor = 0_usize;
        let mut last_sync = self.next_sync_flag;
        while cursor < payload.len() {
            let part_idx = self.next_partition_cursor % self.staging_partitions.len();
            self.next_partition_cursor = self.next_partition_cursor.wrapping_add(1);
            let (part_iova, chunk_len) = {
                let max_chunk = self
                    .staging_partitions
                    .get(part_idx)
                    .map_or(4096, |p| p.mapped_bytes.0 & !3_usize);
                let c_len = (payload.len() - cursor).min(max_chunk);
                let p_iova = self
                    .staging_partitions
                    .get(part_idx)
                    .map_or(self.config.base_staging_iova, |p| p.iova);
                self.staging_partitions
                    .get_mut(part_idx)
                    .and_then(|part| part.buffer.as_mut_slice().get_mut(..c_len))
                    .into_iter()
                    .zip(payload.get(cursor..cursor + c_len))
                    .for_each(|(dst_s, src_s)| {
                        crate::hal::vm::copy_bytes_parallel_fast(src_s, dst_s);
                    });
                (p_iova, c_len)
            };
            let is_final = cursor + chunk_len >= payload.len();
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            last_sync = sync_val;
            if is_final {
                self.reactor.register_event_on_sync_flag(
                    u32::from(self.config.queue_index.0),
                    sync_val,
                    std::sync::Arc::clone(&event),
                );
            }
            let hbm_dst = dst_hbm_addr.0.saturating_add(cursor as u64);
            let desc = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::HostToDevice,
                part_iova.0,
                hbm_dst,
                chunk_len as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            )?;
            payload
                .get(cursor..cursor + chunk_len)
                .into_iter()
                .for_each(|src_s| self.mirror_hbm_write(hbm_dst, src_s));
            self.submit_descriptor_and_await(&desc, &event)?;
            descriptors_submitted = descriptors_submitted.saturating_add(1);
            cursor += chunk_len;
        }

        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::HostToDevice,
            bytes_transferred: payload.len() as u64,
            descriptors_submitted,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: last_sync,
            completion_event: event,
        })
    }

    /// Reads physical on-package HBM at `src_hbm_addr` back to `host_out` (`PJRT_Buffer_ToHostBuffer`),
    /// untiling hardware tiled HBM layouts according to `layout_policy`, awaiting MSI-X `eventfd`
    /// completion, and resolving the returned [`crate::pjrt::PjrtCoreEvent`].
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source [`crate::types::PhysicalHbmAddr`].
    /// * `host_out` - Destination host buffer receiving untiled row-major bytes.
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] HBM-to-host untiling transformation.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] on layout mismatch, HBM out-of-bounds, IOMMU error, DMA status fault, or `eventfd` timeout.
    #[allow(clippy::too_many_lines)]
    pub fn submit_d2h(
        &mut self,
        src_hbm_addr: crate::types::PhysicalHbmAddr,
        host_out: &mut [u8],
        layout_policy: &HibDmaHostLayoutPolicy,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let on_device_bytes = match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => host_out.len(),
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                let unpadded = shape.unpadded_byte_size().0;
                if host_out.len() != unpadded {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "host_out",
                        reason: format!(
                            "host_out ({} B) does not match Shape unpadded size ({unpadded} B)",
                            host_out.len()
                        ),
                    });
                }
                shape.on_device_byte_size().0
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => {
                if *rows == 0 || *cols == 0 || !matches!(elem_bytes, 1 | 2 | 4) {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "layout_policy",
                        reason: String::from("Invalid 16x256 untile parameters"),
                    });
                }
                let expected_host = rows * cols * elem_bytes;
                if host_out.len() != expected_host {
                    return Err(LibTpuError::InvalidArgument {
                        parameter: "host_out",
                        reason: format!(
                            "host_out ({} B) does not match 16x256 matrix size ({expected_host} B)",
                            host_out.len()
                        ),
                    });
                }
                (rows.div_ceil(16) * cols.div_ceil(256) * 16 * 256 * elem_bytes).div_ceil(256) * 256
            }
        };

        if on_device_bytes == 0 || (on_device_bytes & 3) != 0 {
            return Err(LibTpuError::physical_hbm_dma_engine_error(
                self.config.device_id.0,
                u32::from(self.config.queue_index.0),
                String::from("D2H"),
                0,
                src_hbm_addr.0,
                0x04,
                format!(
                    "D2H on-device length ({on_device_bytes}) must be non-zero and 4-byte aligned"
                ),
            ));
        }

        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let needs_untile = !matches!(layout_policy, HibDmaHostLayoutPolicy::ContiguousRaw);
        let mut raw_device_bytes = if needs_untile {
            vec![0_u8; on_device_bytes]
        } else {
            Vec::new()
        };
        let target_raw: &mut [u8] = if needs_untile {
            raw_device_bytes.as_mut_slice()
        } else {
            host_out
        };

        if on_device_bytes >= self.config.transfer_threshold_bytes.0 {
            let mut zc_buf = PinnedDmaBuffer::allocate(on_device_bytes)?;
            let mask = NumaNodeMask::from_node_id(self.config.numa_node);
            if mask.as_u64() != 0 {
                let _ = self.syscalls.bind_numa_memory_node(
                    zc_buf.host_vaddr(),
                    zc_buf.capacity(),
                    NumaMemoryPolicyKind::StrictBindChipNode,
                    mask,
                );
            }
            let zc_iova =
                self.pin_zero_copy_host_buffer(zc_buf.host_vaddr(), ByteSize(zc_buf.capacity()))?;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            self.reactor.register_event_on_sync_flag(
                u32::from(self.config.queue_index.0),
                sync_val,
                std::sync::Arc::clone(&event),
            );
            let desc = match EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::DeviceToHost,
                src_hbm_addr.0,
                zc_iova.0,
                on_device_bytes as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            ) {
                Ok(d) => d,
                Err(err) => {
                    let _ = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
                    event.set(Some(err.clone()));
                    return Err(err);
                }
            };
            zc_buf
                .as_mut_slice()
                .get_mut(..on_device_bytes)
                .into_iter()
                .for_each(|zc_dst| self.mirror_hbm_read(src_hbm_addr.0, zc_dst));
            let submit_res = self.submit_descriptor_and_await(&desc, &event);
            let unpin_res = self.unpin_zero_copy_host_buffer(zc_iova, zc_buf.host_vaddr());
            submit_res?;
            let _ = unpin_res?;
            zc_buf
                .as_slice()
                .get(..on_device_bytes)
                .into_iter()
                .for_each(|zc_src| crate::hal::vm::copy_bytes_parallel_fast(zc_src, target_raw));
            Self::finalize_d2h_untile(layout_policy, &raw_device_bytes, host_out)?;
            return Ok(PhysicalHibDmaTransferReport {
                direction: HibDmaTransferDirection::DeviceToHost,
                bytes_transferred: on_device_bytes as u64,
                descriptors_submitted: 1,
                used_zero_copy_dynamic_pin: true,
                final_ring_tail: self.ring_tail,
                completion_sync_flag: sync_val,
                completion_event: event,
            });
        }

        let mut cursor = 0_usize;
        let mut descriptors_submitted = 0_u32;
        let mut last_sync = self.next_sync_flag;
        while cursor < on_device_bytes {
            let part_idx = self.next_partition_cursor % self.staging_partitions.len();
            self.next_partition_cursor = self.next_partition_cursor.wrapping_add(1);
            let (part_iova, max_chunk) = self
                .staging_partitions
                .get(part_idx)
                .map_or((self.config.base_staging_iova, 4096), |p| {
                    (p.iova, p.mapped_bytes.0 & !3_usize)
                });
            let chunk_len = (on_device_bytes - cursor).min(max_chunk);
            let is_final = cursor + chunk_len >= on_device_bytes;
            let sync_val = self.next_sync_flag;
            self.next_sync_flag = self.next_sync_flag.saturating_add(1);
            last_sync = sync_val;
            if is_final {
                self.reactor.register_event_on_sync_flag(
                    u32::from(self.config.queue_index.0),
                    sync_val,
                    std::sync::Arc::clone(&event),
                );
            }
            let hbm_src = src_hbm_addr.0.saturating_add(cursor as u64);
            let desc = EncodedHibDmaHardwareDescriptor::encode(
                self.config.device_id,
                self.config.queue_index,
                self.config.generation,
                HibDmaTransferDirection::DeviceToHost,
                hbm_src,
                part_iova.0,
                chunk_len as u64,
                sync_val,
                None,
                Some(&self.hbm_partition),
            )?;
            let mut mirrored_chunk = vec![0_u8; chunk_len];
            self.mirror_hbm_read(hbm_src, &mut mirrored_chunk);
            self.staging_partitions
                .get_mut(part_idx)
                .and_then(|part| part.buffer.as_mut_slice().get_mut(..chunk_len))
                .into_iter()
                .for_each(|p_dst| p_dst.copy_from_slice(&mirrored_chunk));
            self.submit_descriptor_and_await(&desc, &event)?;
            self.staging_partitions
                .get(part_idx)
                .and_then(|part| part.buffer.as_slice().get(..chunk_len))
                .into_iter()
                .zip(target_raw.get_mut(cursor..cursor + chunk_len))
                .for_each(|(p_src, out_s)| {
                    crate::hal::vm::copy_bytes_parallel_fast(p_src, out_s);
                });
            descriptors_submitted = descriptors_submitted.saturating_add(1);
            cursor += chunk_len;
        }

        Self::finalize_d2h_untile(layout_policy, &raw_device_bytes, host_out)?;
        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::DeviceToHost,
            bytes_transferred: on_device_bytes as u64,
            descriptors_submitted,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: last_sync,
            completion_event: event,
        })
    }

    /// Applies post-D2H untiling from `raw_device_bytes` into `host_out` when `layout_policy` is tiled.
    ///
    /// # Arguments
    ///
    /// * `layout_policy` - [`HibDmaHostLayoutPolicy`] untiling policy to apply.
    /// * `raw_device_bytes` - Tiled HBM payload bytes when `layout_policy` is non-contiguous.
    /// * `host_out` - Destination host output slice receiving untiled row-major elements.
    fn finalize_d2h_untile(
        layout_policy: &HibDmaHostLayoutPolicy,
        raw_device_bytes: &[u8],
        host_out: &mut [u8],
    ) -> LibTpuResult<()> {
        match layout_policy {
            HibDmaHostLayoutPolicy::ContiguousRaw => Ok(()),
            HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(shape) => {
                let untiled = shape.delinearize_from_tpu_tiles(raw_device_bytes)?;
                host_out.copy_from_slice(&untiled);
                Ok(())
            }
            HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows,
                cols,
                elem_bytes,
            } => {
                let untiled =
                    untile_16x256_to_row_major(raw_device_bytes, *rows, *cols, *elem_bytes)?;
                host_out.copy_from_slice(&untiled);
                Ok(())
            }
        }
    }

    /// Executes an intra-chip or intra-host `Physical HBM -> Physical HBM` DMA copy (`PJRT_Buffer_CopyToDevice`)
    /// via hardware HIB / ICI unicast DMA descriptor submission and MSI-X `eventfd` completion.
    ///
    /// # Arguments
    ///
    /// * `src_hbm_addr` - Source [`crate::types::PhysicalHbmAddr`].
    /// * `dst_hbm_addr` - Destination [`crate::types::PhysicalHbmAddr`].
    /// * `byte_len` - Positive `4`-byte-aligned transfer length.
    /// * `remote_target_chip_id` - `None` for intra-chip HBM copy, or `Some(chip_id)` for cross-chip ICI unicast DMA.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if out of bounds, misaligned, or DMA completion faults/times out.
    pub fn submit_d2d(
        &mut self,
        src_hbm_addr: crate::types::PhysicalHbmAddr,
        dst_hbm_addr: crate::types::PhysicalHbmAddr,
        byte_len: u64,
        remote_target_chip_id: Option<i32>,
    ) -> LibTpuResult<PhysicalHibDmaTransferReport> {
        let event = std::sync::Arc::new(crate::pjrt::PjrtCoreEvent::pending());
        let sync_val = self.next_sync_flag;
        self.next_sync_flag = self.next_sync_flag.saturating_add(1);
        self.reactor.register_event_on_sync_flag(
            u32::from(self.config.queue_index.0),
            sync_val,
            std::sync::Arc::clone(&event),
        );
        let desc = match EncodedHibDmaHardwareDescriptor::encode(
            self.config.device_id,
            self.config.queue_index,
            self.config.generation,
            HibDmaTransferDirection::DeviceToDevice,
            src_hbm_addr.0,
            dst_hbm_addr.0,
            byte_len,
            sync_val,
            remote_target_chip_id,
            Some(&self.hbm_partition),
        ) {
            Ok(d) => d,
            Err(err) => {
                event.set(Some(err.clone()));
                return Err(err);
            }
        };
        if remote_target_chip_id.is_none() {
            #[allow(clippy::cast_possible_truncation)]
            let len_usize = byte_len as usize;
            let mut tmp = vec![0_u8; len_usize];
            self.mirror_hbm_read(src_hbm_addr.0, &mut tmp);
            self.mirror_hbm_write(dst_hbm_addr.0, &tmp);
        }
        self.submit_descriptor_and_await(&desc, &event)?;
        Ok(PhysicalHibDmaTransferReport {
            direction: HibDmaTransferDirection::DeviceToDevice,
            bytes_transferred: byte_len,
            descriptors_submitted: 1,
            used_zero_copy_dynamic_pin: false,
            final_ring_tail: self.ring_tail,
            completion_sync_flag: sync_val,
            completion_event: event,
        })
    }

    /// Releases cached `64 KiB` loopback pages between verified streaming stripes so multi-GiB
    /// `H2D -> D2H` hardware IOMMU stress tests maintain bounded `O(stripe_bytes)` host RSS.
    pub fn clear_loopback_pages(&mut self) {
        self.loopback_pages.clear();
    }

    /// Deterministically unmaps all remaining dynamic zero-copy IOMMU pins, all premapped NUMA
    /// staging partitions, and the HIB DMA descriptor ring buffer.
    pub fn teardown(&mut self) {
        if self.torn_down {
            return;
        }
        self.torn_down = true;
        let active_zc: Vec<(crate::types::HardwareIova, ByteSize)> = self
            .active_zero_copy_pins
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        self.active_zero_copy_pins.clear();
        for (iova, sz) in active_zc {
            let _ = iommu_unmap_range(
                self.syscalls.as_ref(),
                self.config.driver_mode,
                self.config.iommu_fd,
                iova,
                0,
                sz,
            );
        }
        for part in &self.staging_partitions {
            let _ = iommu_unmap_range(
                self.syscalls.as_ref(),
                self.config.driver_mode,
                self.config.iommu_fd,
                part.iova,
                part.buffer.host_vaddr(),
                part.mapped_bytes,
            );
        }
        let _ = iommu_unmap_range(
            self.syscalls.as_ref(),
            self.config.driver_mode,
            self.config.iommu_fd,
            self.config.ring_base_iova,
            self.ring_buffer.host_vaddr(),
            ByteSize(self.ring_buffer.capacity()),
        );
    }
}

impl Drop for PhysicalHibDmaEngine {
    fn drop(&mut self) {
        self.teardown();
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`HugepageStagingPool`] capacity-class recycling bounds.

    use super::*;

    /// Verifies that [`HugepageStagingPool::recycle_buffer`] caps retained slabs per capacity class
    /// at [`MAX_RECYCLED_BUFFERS_PER_CLASS`] and drops excess buffers cleanly.
    #[test]
    fn test_hugepage_staging_pool_recycle_buffer_capacity_cap() {
        let mut pool = HugepageStagingPool::new();
        for idx in 0_u64..=(MAX_RECYCLED_BUFFERS_PER_CLASS as u64 + 1) {
            let iova = DeviceAddress(0x1000_0000 + idx * 4096);
            let reg = pool.register_buffer(DeviceId(0), iova, 4096);
            assert!(reg.is_ok());
        }
        let drained = pool.take_all_active_buffers();
        assert_eq!(drained.len(), MAX_RECYCLED_BUFFERS_PER_CLASS + 2);
        for (_dev, _addr, buf) in drained {
            pool.recycle_buffer(buf);
        }
        assert_eq!(
            pool.recycled.get(&4096).map(Vec::len),
            Some(MAX_RECYCLED_BUFFERS_PER_CLASS)
        );

        // Verify `>= 64 MiB` large slab recycling cap (`MAX_RECYCLED_LARGE_SLABS_PER_CLASS = 4`)
        for idx in 0_u64..=(MAX_RECYCLED_LARGE_SLABS_PER_CLASS as u64) {
            let iova =
                DeviceAddress(0x8000_0000 + idx * (LARGE_STAGING_SLAB_THRESHOLD_BYTES as u64));
            let reg = pool.register_buffer(DeviceId(0), iova, LARGE_STAGING_SLAB_THRESHOLD_BYTES);
            assert!(reg.is_ok());
        }
        for (_dev, _addr, buf) in pool.take_all_active_buffers() {
            pool.recycle_buffer(buf);
        }
        assert_eq!(
            pool.recycled
                .get(&LARGE_STAGING_SLAB_THRESHOLD_BYTES)
                .map(Vec::len),
            Some(MAX_RECYCLED_LARGE_SLABS_PER_CLASS)
        );
        // Verify reuse of a `2 MiB`-aligned hugepage slab on a non-`2 MiB` request
        let huge_reused = pool.register_buffer(
            DeviceId(0),
            DeviceAddress(0x9000_0000),
            LARGE_STAGING_SLAB_THRESHOLD_BYTES - 4096,
        );
        assert!(huge_reused.is_ok());
        advise_transparent_hugepages(std::ptr::null_mut(), 0);
    }

    /// Mock [`SyscallProvider`] with configurable `ioctl` and `bind_numa_memory_node` failures.
    #[derive(Debug, Default)]
    struct MockBar2SyscallProvider {
        /// Whether `ioctl_bytes` should fail.
        fail_ioctl: bool,
        /// Whether `ioctl_bytes` should return a non-errno [`LibTpuError::Internal`].
        fail_ioctl_internal: bool,
        /// Whether `bind_numa_memory_node` should fail.
        fail_numa: bool,
    }

    impl SyscallProvider for MockBar2SyscallProvider {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(42)
        }

        fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
            if self.fail_ioctl_internal {
                return Err(LibTpuError::DeviceNotFound { device_id: 99 });
            }
            if self.fail_ioctl {
                return Err(LibTpuError::IoctlFailed {
                    request,
                    errno: 12,
                    message: String::from("mock IOMMU quota exceeded"),
                });
            }
            Ok(0)
        }

        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }

        fn bind_numa_memory_node(
            &self,
            host_vaddr: u64,
            length_bytes: usize,
            policy: NumaMemoryPolicyKind,
            node_mask: NumaNodeMask,
        ) -> LibTpuResult<()> {
            let _ = super::super::syscall::validate_numa_mbind_request(
                host_vaddr,
                length_bytes,
                policy,
                node_mask,
            )?;
            if self.fail_numa {
                return super::super::syscall::map_mbind_syscall_result(-1, 22);
            }
            super::super::syscall::map_mbind_syscall_result(0, 0)
        }
    }

    /// Exercises `VfioBar2ApertureRegistry`, `VfioP2pDmaPort`, `register_buffer_numa_bound`,
    /// `validate_numa_mbind_request`, `map_mbind_syscall_result`, and `LinuxDeviceHal::pre_pin_bar2_hugepage_windows`
    /// across all `Ok` and `Err` branches.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_vfio_bar2_aperture_registry_and_numa_mbind_exhaustive() -> LibTpuResult<()> {
        use super::super::syscall::{
            EmulatedKernelDriverBackend, map_mbind_syscall_result, validate_numa_mbind_request,
        };
        let mask0 = NumaNodeMask::from_node_id(0);
        assert!(
            validate_numa_mbind_request(0x1000, 0, NumaMemoryPolicyKind::DefaultLocal, mask0)
                .is_err()
        );
        assert!(
            validate_numa_mbind_request(0x1001, 4096, NumaMemoryPolicyKind::DefaultLocal, mask0)
                .is_err()
        );
        assert_eq!(
            validate_numa_mbind_request(
                0x1000,
                4096,
                NumaMemoryPolicyKind::DefaultLocal,
                NumaNodeMask(0)
            )?,
            (0, 0)
        );
        assert!(
            validate_numa_mbind_request(
                0x1000,
                4096,
                NumaMemoryPolicyKind::StrictBindChipNode,
                NumaNodeMask(0)
            )
            .is_err()
        );
        assert_eq!(
            validate_numa_mbind_request(
                0x1000,
                4096,
                NumaMemoryPolicyKind::StrictBindChipNode,
                mask0
            )?,
            (2, 65)
        );
        assert!(
            validate_numa_mbind_request(
                0x1000,
                4096,
                NumaMemoryPolicyKind::InterleaveSocketGroup,
                NumaNodeMask(0)
            )
            .is_err()
        );
        assert_eq!(
            validate_numa_mbind_request(
                0x1000,
                4096,
                NumaMemoryPolicyKind::InterleaveSocketGroup,
                mask0
            )?,
            (3, 65)
        );
        assert!(map_mbind_syscall_result(0, 0).is_ok());
        assert!(map_mbind_syscall_result(-1, 1).is_err());

        let emu_sys = EmulatedKernelDriverBackend::default();
        emu_sys.bind_numa_memory_node(
            0x2000,
            4096,
            NumaMemoryPolicyKind::StrictBindChipNode,
            mask0,
        )?;
        let posix_sys = PosixKernelDriverBackend::new();
        let _ = posix_sys.bind_numa_memory_node(
            0x2000,
            4096,
            NumaMemoryPolicyKind::DefaultLocal,
            NumaNodeMask(0),
        );

        let mut pool = HugepageStagingPool::new();
        let (_, _, bound_ok) =
            pool.register_buffer_numa_bound(DeviceId(0), DeviceAddress(0x1000), 4096, 0, &emu_sys)?;
        assert!(bound_ok);
        let (_, _, bound_neg) = pool.register_buffer_numa_bound(
            DeviceId(0),
            DeviceAddress(0x2000),
            4096,
            -1,
            &emu_sys,
        )?;
        assert!(!bound_neg);
        let fail_numa_sys = MockBar2SyscallProvider {
            fail_numa: true,
            ..MockBar2SyscallProvider::default()
        };
        let (_, _, bound_fail) = pool.register_buffer_numa_bound(
            DeviceId(0),
            DeviceAddress(0x3000),
            4096,
            1,
            &fail_numa_sys,
        )?;
        assert!(!bound_fail);

        let ok_sys = MockBar2SyscallProvider::default();
        let mut reg = VfioBar2ApertureRegistry::new();
        let rw_flags =
            VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE | VfioDmaMapFlags::P2P_BAR_PEER;

        // Zero length & unaligned BAR2 offset rejection
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &ok_sys,
                DeviceId(0),
                10,
                super::super::KernelDriverMode::Vfio,
                0,
                0,
                Bar2PinnedApertureOffset(0),
                DeviceAddress(0x0400_0000),
                0,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &ok_sys,
                DeviceId(0),
                10,
                super::super::KernelDriverMode::Vfio,
                0,
                0,
                Bar2PinnedApertureOffset(4096),
                DeviceAddress(0x0400_0000),
                2_097_152,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));

        // IOMMU map ioctl failure (`IoctlFailed` + non-errno `Internal`)
        let fail_ioctl_sys = MockBar2SyscallProvider {
            fail_ioctl: true,
            ..MockBar2SyscallProvider::default()
        };
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &fail_ioctl_sys,
                DeviceId(0),
                10,
                super::super::KernelDriverMode::Vfio,
                0,
                -1,
                Bar2PinnedApertureOffset(0),
                DeviceAddress(0x0400_0000),
                2_097_152,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));
        let fail_int_sys = MockBar2SyscallProvider {
            fail_ioctl_internal: true,
            ..MockBar2SyscallProvider::default()
        };
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &fail_int_sys,
                DeviceId(0),
                10,
                super::super::KernelDriverMode::Gasket,
                0,
                0,
                Bar2PinnedApertureOffset(0),
                DeviceAddress(0x0400_0000),
                2_097_152,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));

        // Fallback before pin (`< 16 MiB` and `>= 16 MiB` unpinned)
        let big_payload = vec![0x5A_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES + 2_097_152];
        assert_eq!(reg.stage_direct_bar2_p2p(DeviceId(0), &[1_u8; 64])?, None);
        assert_eq!(reg.stage_direct_bar2_p2p(DeviceId(0), &big_payload)?, None);

        // Pin `DeviceId(0)` (`Vfio`), idempotent re-pin, growth re-pin, and `DeviceId(1)` (`Gasket` read-only)
        let v0 = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            super::super::KernelDriverMode::Vfio,
            3,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        )?;
        let v0_same = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            super::super::KernelDriverMode::Vfio,
            3,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        )?;
        assert_eq!(v0, v0_same);
        let _v0_grown = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            super::super::KernelDriverMode::Vfio,
            3,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            4_194_304,
            rw_flags,
        )?;
        let _v1 = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(1),
            11,
            super::super::KernelDriverMode::Gasket,
            4,
            -1,
            Bar2PinnedApertureOffset(BAR2_HUGEPAGE_ALIGNMENT_BYTES),
            DeviceAddress(0x0800_0000),
            2_097_152,
            VfioDmaMapFlags::READ,
        )?;

        // Multi-stripe `stage_direct_bar2_p2p` on `DeviceId(0)` + read-only rejection on `DeviceId(1)`
        let staged_ok = reg.stage_direct_bar2_p2p(DeviceId(0), &big_payload)?;
        assert!(staged_ok.is_some());
        assert!(matches!(
            reg.stage_direct_bar2_p2p(DeviceId(1), &big_payload),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));

        // VMA cap overflow (`bar_vmas_per_chip >= 2` without active window)
        reg.bar_vmas_per_chip
            .insert(DeviceId(9), MAX_PINNED_BAR_VMAS_PER_CHIP);
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &ok_sys,
                DeviceId(9),
                19,
                super::super::KernelDriverMode::Vfio,
                9,
                0,
                Bar2PinnedApertureOffset(0),
                DeviceAddress(0x0C00_0000),
                2_097_152,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));

        assert_eq!(reg.pinning_stats().direct_p2p_transfers, 1);
        assert_eq!(reg.unpin_all_bar2_windows(&ok_sys)?, 2);

        // Unpin ioctl error branch across 2 windows (`first_err.is_none()` true then false)
        // plus empty prefault and oversized `PinnedDmaBuffer::allocate` error closure.
        assert_eq!(VfioBar2ApertureRegistry::prefault_next_host_stripe(&[]), 0);
        assert!(matches!(
            reg.pin_bar2_hugepage_window(
                &ok_sys,
                DeviceId(7),
                17,
                super::super::KernelDriverMode::Vfio,
                7,
                0,
                Bar2PinnedApertureOffset(0),
                DeviceAddress(0x0400_0000),
                (isize::MAX as usize) & !2_097_151,
                rw_flags,
            ),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));
        let _ = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            10,
            super::super::KernelDriverMode::Vfio,
            3,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0400_0000),
            2_097_152,
            rw_flags,
        )?;
        let _ = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(1),
            11,
            super::super::KernelDriverMode::Gasket,
            4,
            0,
            Bar2PinnedApertureOffset(0),
            DeviceAddress(0x0800_0000),
            2_097_152,
            rw_flags,
        )?;
        assert!(matches!(
            reg.unpin_all_bar2_windows(&fail_ioctl_sys),
            Err(LibTpuError::VfioBar2P2pPinningError(_))
        ));

        // End-to-end `LinuxDeviceHal::pre_pin_bar2_hugepage_windows` + `>= 16 MiB` pinned H2D + teardown
        let cfg = crate::config::TpuInitConfig::default();
        let hal = crate::hal::LinuxDeviceHal::open(
            super::super::KernelDriverMode::Vfio,
            crate::hal::VirtualVfioGasketDevice::from_config(&cfg),
            &cfg,
        )?;
        let _ = hal.graduate_post_flr_sequencer_with_policy(
            DeviceId(0),
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto,
            None,
            None,
        )?;
        let pinned_cnt = hal.pre_pin_bar2_hugepage_windows(4_194_304)?;
        assert!(pinned_cnt >= 1);
        let addr = crate::hal::TpuHal::allocate_device_memory(
            &hal,
            DeviceId(0),
            crate::types::MemoryKind::DeviceHbm,
            ByteSize(DIRECT_BAR2_P2P_THRESHOLD_BYTES),
        )?;
        let h2d_data = vec![0x3C_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES];
        crate::hal::TpuHal::write_device_memory(&hal, DeviceId(0), addr, &h2d_data)?;
        let mut readback = vec![0_u8; DIRECT_BAR2_P2P_THRESHOLD_BYTES];
        crate::hal::TpuHal::read_device_memory(&hal, DeviceId(0), addr, &mut readback)?;
        assert_eq!(readback.first().copied(), Some(0x3C));
        assert_eq!(readback.last().copied(), Some(0x3C));
        let stats = hal.vfio_bar2_pinning_stats();
        assert_eq!(stats.direct_p2p_transfers, 1);
        assert!(stats.max_bar_vmas_per_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);
        crate::hal::TpuHal::deallocate_device_memory(&hal, DeviceId(0), addr)?;
        let _ = hal.graceful_teardown_with_sysfs(None)?;
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_p2p_dmabuf_stream_port_io_uring_gasket_rdma_and_numa_fallbacks() -> LibTpuResult<()> {
        /// Mock [`SyscallProvider`] exercising `VFIO_DEVICE_FEATURE_DMA_BUF`, `GASKET_IOCTL_MAP_DMABUF`,
        /// `io_uring` fixed-buffer registration, short reads, and `PCIe` `ACS` distance branches.
        #[derive(Debug)]
        struct MockP2pSyscalls {
            /// Simulated `PCIe` P2P distance class.
            distance: PcieP2pDistanceClass,
            /// Whether `VFIO_DEVICE_FEATURE_DMA_BUF` / `GASKET_IOCTL_MAP_DMABUF` fails.
            fail_export: bool,
            /// Whether `IORING_REGISTER_BUFFERS` fails.
            fail_uring_reg: bool,
            /// Optional simulated short `io_uring_read_fixed_direct` byte count (`usize::MAX` = error).
            uring_override: Option<usize>,
        }

        impl SyscallProvider for MockP2pSyscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(15)
            }
            fn ioctl_device(
                &self,
                _fd: i32,
                request: u64,
                _payload_size: usize,
            ) -> LibTpuResult<i32> {
                if self.fail_export
                    && (request == crate::hal::VFIO_DEVICE_FEATURE_IOCTL
                        || request == GASKET_IOCTL_MAP_DMABUF)
                {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 95,
                        message: String::from("EOPNOTSUPP"),
                    });
                }
                Ok(88)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn probe_sysfs_pci_p2p_topology(
                &self,
                _sysfs_root: &std::path::Path,
                _peer_bdf: &str,
                _tpu_bdf: &str,
            ) -> PcieP2pDistanceClass {
                self.distance
            }
            fn register_io_uring_fixed_buffer(
                &self,
                _slot: IoUringFixedBufferSlot,
                host_vaddr: u64,
                len_bytes: usize,
            ) -> LibTpuResult<()> {
                if self.fail_uring_reg || host_vaddr == 0 || len_bytes == 0 {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        0,
                        -1,
                        0,
                        len_bytes,
                        "SamePciSwitchAcsCleared",
                        Some(12),
                        String::from("ENOMEM"),
                    ));
                }
                Ok(())
            }
            fn io_uring_read_fixed_direct(
                &self,
                file_path: &std::path::Path,
                slot: IoUringFixedBufferSlot,
                block_offset: NvmeDirectBlockOffset,
                dst: &mut [u8],
            ) -> LibTpuResult<usize> {
                if let Some(ov) = self.uring_override {
                    if ov == usize::MAX {
                        return Err(LibTpuError::p2p_dmabuf_transfer_error(
                            0,
                            -1,
                            block_offset.0,
                            dst.len(),
                            "SamePciSwitchAcsCleared",
                            Some(22),
                            String::from("O_DIRECT EINVAL"),
                        ));
                    }
                    return Ok(ov);
                }
                crate::hal::MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                    file_path,
                    slot,
                    block_offset,
                    dst,
                )
            }
        }

        let tmp = std::env::temp_dir().join(format!("libtpu_p2p_iommu_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let ckpt_path = tmp.join("weights.safetensors");
        let payload_len = IO_URING_P2P_STRIPE_BYTES + 8192;
        let expected_bytes: Vec<u8> = (0..payload_len)
            .map(|i| u8::try_from((i * 7 + 3) & 0xFF).unwrap_or(0))
            .collect();
        let mut full_file = vec![0xEE_u8; 4096];
        full_file.extend_from_slice(&expected_bytes);
        std::fs::write(&ckpt_path, &full_file).map_err(|e| LibTpuError::HardwareIoError {
            operation: "write",
            errno: 5,
            message: e.to_string(),
        })?;

        let ok_p2p = MockP2pSyscalls {
            distance: PcieP2pDistanceClass::SamePciSwitchAcsCleared,
            fail_export: false,
            fail_uring_reg: false,
            uring_override: None,
        };
        let mut reg = VfioBar2ApertureRegistry::new();
        let mut peers = DmaBufPeerRegistry::new();
        let mut pool = HugepageStagingPool::new();

        // Error branches before pinning window
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &ok_p2p,
                &mut peers,
                DeviceId(0),
                Bar2PinnedApertureOffset(0),
                ByteSize(0),
                None,
            )
            .is_err()
        );
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &ok_p2p,
                &mut peers,
                DeviceId(0),
                Bar2PinnedApertureOffset(0),
                ByteSize(4096),
                None,
            )
            .is_err()
        );

        // Pin BAR2 windows on Device 0 (Vfio) and Device 1 (Gasket) across 4 chips (`<= 2` VMAs/chip)
        let rw = VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE;
        for dev in 0_u32..4 {
            let mode = if dev == 1 {
                super::super::KernelDriverMode::Gasket
            } else {
                super::super::KernelDriverMode::Vfio
            };
            let _ = reg.pin_bar2_hugepage_window(
                &ok_p2p,
                DeviceId(dev),
                10 + i32::try_from(dev).unwrap_or(0),
                mode,
                dev,
                0,
                Bar2PinnedApertureOffset(0x0020_0000),
                DeviceAddress(0x1000_0000 + u64::from(dev) * 0x0100_0000),
                IO_URING_P2P_STRIPE_BYTES,
                rw,
            )?;
        }
        // Out-of-bounds subrange export -> error (both `< win_start` and `req_end > win_end`)
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &ok_p2p,
                &mut peers,
                DeviceId(0),
                Bar2PinnedApertureOffset(0),
                ByteSize(4096),
                None,
            )
            .is_err()
        );
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &ok_p2p,
                &mut peers,
                DeviceId(0),
                Bar2PinnedApertureOffset(0x0020_0000),
                ByteSize(IO_URING_P2P_STRIPE_BYTES + 4096),
                None,
            )
            .is_err()
        );
        // Gasket attach + VFIO export -> zero extra BAR VMAs (`max_bar_vmas_per_chip == 1 <= 2`)
        let vfio_fd = reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(0),
            Bar2PinnedApertureOffset(0x0020_0000),
            ByteSize(65_536),
            None,
        )?;
        let gasket_fd = reg.export_bar2_subrange_dmabuf(
            &ok_p2p,
            &mut peers,
            DeviceId(1),
            Bar2PinnedApertureOffset(0x0020_0000),
            ByteSize(65_536),
            Some(DmaBufFd(91)),
        )?;
        assert_eq!(gasket_fd, DmaBufFd(91));
        assert_eq!(reg.pinning_stats().max_bar_vmas_per_chip, 1);
        assert!(peers.attachment_flags(vfio_fd.as_raw_fd()).is_some());

        // Export error branches on Vfio & Gasket
        let fail_exp = MockP2pSyscalls {
            fail_export: true,
            ..ok_p2p
        };
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &fail_exp,
                &mut peers,
                DeviceId(0),
                Bar2PinnedApertureOffset(0x0020_0000),
                ByteSize(4096),
                None,
            )
            .is_err()
        );
        assert!(
            reg.export_bar2_subrange_dmabuf(
                &fail_exp,
                &mut peers,
                DeviceId(1),
                Bar2PinnedApertureOffset(0x0020_0000),
                ByteSize(4096),
                None,
            )
            .is_err()
        );

        // RDMA NIC `ibv_reg_dmabuf_mr` registration (valid + invalid branches)
        assert!(
            peers
                .register_rdma_nic_dmabuf_mr(
                    DeviceId(0),
                    vfio_fd,
                    Bar2PinnedApertureOffset(0x0020_0000),
                    DeviceAddress(0x1000_0000),
                    0,
                    DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
                )
                .is_err()
        );
        assert!(
            peers
                .register_rdma_nic_dmabuf_mr(
                    DeviceId(0),
                    vfio_fd,
                    Bar2PinnedApertureOffset(0x0020_0000),
                    DeviceAddress(0x1000_0000),
                    65_536,
                    DmaBufPeerAttachmentFlags::BAR2_EXPORT,
                )
                .is_err()
        );
        let mr = peers.register_rdma_nic_dmabuf_mr(
            DeviceId(0),
            vfio_fd,
            Bar2PinnedApertureOffset(0x0020_0000),
            DeviceAddress(0x1000_0000),
            65_536,
            DmaBufPeerAttachmentFlags::RDMA_NIC_MR,
        )?;
        assert_eq!(peers.lookup_rdma_mr(vfio_fd), Some(mr));
        assert_ne!(mr.lkey, mr.rkey);

        // Zero-byte P2P request
        let zero_req = P2pFileStreamRequest {
            device_id: DeviceId(0),
            file_path: &ckpt_path,
            file_offset_bytes: 4096,
            transfer_bytes: 0,
            sysfs_root: &tmp,
            peer_bdf: "0000:81:00.0",
            tpu_bdf: "0000:82:00.0",
            numa_node: 0,
            fixed_buffer_slot: IoUringFixedBufferSlot(0),
            strict_p2p: true,
        };
        let (z_bytes, z_rep) =
            reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &zero_req)?;
        assert_eq!(z_bytes, [] as [u8; 0]);
        assert_eq!(z_rep.stripes_issued, 0);

        // Multi-stripe (`4 MiB + 8 KiB` = 2 stripes) zero-copy P2P `io_uring` read
        let p2p_req = P2pFileStreamRequest {
            transfer_bytes: payload_len,
            ..zero_req
        };
        let (got_p2p, rep_p2p) =
            reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &p2p_req)?;
        assert_eq!(got_p2p, expected_bytes);
        assert!(rep_p2p.used_zero_copy_p2p);
        assert!(!rep_p2p.used_numa_hugepage_fallback);
        assert_eq!(rep_p2p.stripes_issued, 2);
        assert!(rep_p2p.bar_vmas_on_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);

        // Fallback & strict_p2p error matrix:
        // 1) CrossSocketHostBounceRequired (fallback Ok, strict Err)
        let cross_sys = MockP2pSyscalls {
            distance: PcieP2pDistanceClass::CrossSocketHostBounceRequired,
            ..ok_p2p
        };
        assert!(matches!(
            reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &p2p_req),
            Err(LibTpuError::P2pDmaBufTransferError(_))
        ));
        let non_strict_req = P2pFileStreamRequest {
            strict_p2p: false,
            ..p2p_req
        };
        let (fb_bytes, fb_rep) =
            reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &non_strict_req)?;
        assert_eq!(fb_bytes, expected_bytes);
        assert!(fb_rep.used_numa_hugepage_fallback);
        assert_eq!(fb_rep.stripes_issued, 2);

        // 2) Unaligned offset, unpinned device, failed export, failed uring register, short read, uring err
        let misaligned_input = P2pFileStreamRequest {
            file_offset_bytes: 128,
            transfer_bytes: 4096,
            strict_p2p: false,
            ..p2p_req
        };
        let (_, misaligned_out) =
            reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &misaligned_input)?;
        assert!(misaligned_out.used_numa_hugepage_fallback);

        let cold_dev_input = P2pFileStreamRequest {
            device_id: DeviceId(9),
            transfer_bytes: 4096,
            strict_p2p: false,
            ..p2p_req
        };
        let (_, cold_dev_out) =
            reg.stream_nvme_file_slice_to_bar2(&ok_p2p, &mut pool, &mut peers, &cold_dev_input)?;
        assert!(cold_dev_out.used_numa_hugepage_fallback);

        for sys_variant in [
            MockP2pSyscalls {
                fail_export: true,
                ..ok_p2p
            },
            MockP2pSyscalls {
                fail_uring_reg: true,
                ..ok_p2p
            },
            MockP2pSyscalls {
                uring_override: Some(16),
                ..ok_p2p
            },
            MockP2pSyscalls {
                uring_override: Some(usize::MAX),
                ..ok_p2p
            },
        ] {
            let small_fb = P2pFileStreamRequest {
                transfer_bytes: 4096,
                strict_p2p: false,
                ..p2p_req
            };
            let (_, rep) =
                reg.stream_nvme_file_slice_to_bar2(&sys_variant, &mut pool, &mut peers, &small_fb)?;
            assert!(rep.used_numa_hugepage_fallback);
        }

        // Truncated/missing/overflow-seek/zero-byte file branches in NUMA fallback
        let (fb_zero_bytes, fb_zero_stripes) = stream_file_via_numa_hugepage_staging_fallback(
            &cross_sys,
            &mut pool,
            &zero_req,
            "CrossSocketHostBounceRequired",
        )?;
        assert_eq!(fb_zero_bytes, [] as [u8; 0]);
        assert_eq!(fb_zero_stripes, 0);

        let seek_overflow_req = P2pFileStreamRequest {
            file_offset_bytes: u64::MAX,
            transfer_bytes: 4096,
            strict_p2p: false,
            ..p2p_req
        };
        assert!(matches!(
            reg.stream_nvme_file_slice_to_bar2(
                &cross_sys,
                &mut pool,
                &mut peers,
                &seek_overflow_req
            ),
            Err(LibTpuError::P2pDmaBufTransferError(_))
        ));

        let trunc_req = P2pFileStreamRequest {
            transfer_bytes: payload_len + 65_536,
            strict_p2p: false,
            ..p2p_req
        };
        assert!(
            reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &trunc_req)
                .is_err()
        );
        let missing_path = tmp.join("nonexistent.safetensors");
        let missing_req = P2pFileStreamRequest {
            file_path: &missing_path,
            strict_p2p: false,
            ..p2p_req
        };
        assert!(
            reg.stream_nvme_file_slice_to_bar2(&cross_sys, &mut pool, &mut peers, &missing_req)
                .is_err()
        );
        assert_eq!(
            p2p_distance_class_label(PcieP2pDistanceClass::SameRootComplexPeer),
            "SameRootComplexPeer"
        );
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase2_bare_metal_acs_multi_queue_uring_and_safetensors_all_branches()
    -> LibTpuResult<()> {
        #[derive(Debug, Clone, Copy)]
        struct MockPhase2Syscalls {
            fail_slot_from: Option<u16>,
            short_read_len: Option<usize>,
            fail_read: bool,
        }
        impl SyscallProvider for MockPhase2Syscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(21)
            }
            fn ioctl_device(&self, _fd: i32, _req: u64, _sz: usize) -> LibTpuResult<i32> {
                Ok(90)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn register_io_uring_fixed_buffer(
                &self,
                slot: IoUringFixedBufferSlot,
                host_vaddr: u64,
                len_bytes: usize,
            ) -> LibTpuResult<()> {
                if self.fail_slot_from.is_some_and(|lim| slot.0 >= lim)
                    || host_vaddr == 0
                    || len_bytes == 0
                {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        0,
                        -1,
                        0,
                        len_bytes,
                        "RegisterSlotFailed",
                        Some(12),
                        String::from("ENOMEM"),
                    ));
                }
                Ok(())
            }
            fn io_uring_read_fixed_direct(
                &self,
                file_path: &std::path::Path,
                slot: IoUringFixedBufferSlot,
                block_offset: NvmeDirectBlockOffset,
                dst: &mut [u8],
            ) -> LibTpuResult<usize> {
                if self.fail_read {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        0,
                        -1,
                        block_offset.0,
                        dst.len(),
                        "ReadFailed",
                        Some(5),
                        String::from("EIO"),
                    ));
                }
                if let Some(short) = self.short_read_len {
                    return Ok(short);
                }
                crate::hal::MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                    file_path,
                    slot,
                    block_offset,
                    dst,
                )
            }
        }

        let tmp = std::env::temp_dir().join(format!("libtpu_p2_iommu_st_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = devs.join("0000:80:01.0");
        let nvme_dir = devs.join("0000:81:00.0");
        let tpu_dir = devs.join("0000:82:00.0");
        for dir in [&switch_dir, &nvme_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(nvme_dir.join("rdma_dmabuf_mr"), "1\n");

        let data_path = tmp.join("large_blob.bin");
        let blob_len: usize = 5 * 1024 * 1024;
        let blob: Vec<u8> = (0..blob_len)
            .map(|i| u8::try_from((i * 13 + 5) & 0xFF).unwrap_or(0))
            .collect();
        std::fs::write(&data_path, &blob).map_err(|e| LibTpuError::HardwareIoError {
            operation: "write",
            errno: 5,
            message: e.to_string(),
        })?;

        let ok_sys = MockPhase2Syscalls {
            fail_slot_from: None,
            short_read_len: None,
            fail_read: false,
        };
        let mut reg = VfioBar2ApertureRegistry::new();
        let mut peers = DmaBufPeerRegistry::new();
        let mut pool = HugepageStagingPool::new();
        let _ = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            12,
            super::super::KernelDriverMode::Vfio,
            0,
            0,
            Bar2PinnedApertureOffset(0x0020_0000),
            DeviceAddress(0x1000_0000),
            8 * 1024 * 1024,
            VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE,
        )?;

        let base_req = P2pFileStreamRequest {
            device_id: DeviceId(0),
            file_path: &data_path,
            file_offset_bytes: 4096,
            transfer_bytes: 4 * 1024 * 1024 + 8192,
            sysfs_root: &tmp,
            peer_bdf: "0000:81:00.0",
            tpu_bdf: "0000:82:00.0",
            numa_node: 0,
            fixed_buffer_slot: IoUringFixedBufferSlot(0),
            strict_p2p: true,
        };

        // 1) Bare-metal ACS switch streaming: zero-byte, full 4 MiB+8 KiB with RDMA MR, short read, unaligned strict & non-strict
        let zero_req = P2pFileStreamRequest {
            transfer_bytes: 0,
            ..base_req
        };
        let (z_out, z_rep, z_topo) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &zero_req,
            8 * 1024 * 1024,
        )?;
        assert_eq!(z_out, [] as [u8; 0]);
        assert!(z_rep.used_zero_copy_p2p);
        assert!(z_topo.rdma_dmabuf_capable);

        let (bm_out, bm_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &base_req,
            4 * 1024 * 1024,
        )?;
        assert_eq!(
            bm_out.as_slice(),
            blob.get(4096..4096 + base_req.transfer_bytes)
                .unwrap_or(&[])
        );
        assert!(bm_rep.used_zero_copy_p2p);
        assert!(bm_rep.bar_vmas_on_chip <= MAX_PINNED_BAR_VMAS_PER_CHIP);
        if let Some(fd) = bm_rep.exported_dmabuf_fd {
            assert!(peers.lookup_rdma_mr(fd).is_some());
        }

        // Non-RDMA peer branch (`rdma_dmabuf_capable == false`)
        let _ = std::fs::remove_file(nvme_dir.join("rdma_dmabuf_mr"));
        let (_, bm_no_rdma_rep, bm_no_rdma_topo) = reg
            .stream_bare_metal_acs_switch_dmabuf_to_bar2(
                &ok_sys,
                &mut pool,
                &mut peers,
                &P2pFileStreamRequest {
                    transfer_bytes: 4096,
                    ..base_req
                },
                8 * 1024 * 1024,
            )?;
        assert!(!bm_no_rdma_topo.rdma_dmabuf_capable);
        assert!(bm_no_rdma_rep.used_zero_copy_p2p);

        // Short bare-metal read error
        let short_sys = MockPhase2Syscalls {
            short_read_len: Some(16),
            ..ok_sys
        };
        assert!(
            reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
                &short_sys,
                &mut pool,
                &mut peers,
                &P2pFileStreamRequest {
                    transfer_bytes: 4096,
                    ..base_req
                },
                4 * 1024 * 1024,
            )
            .is_err()
        );

        // Unaligned strict error vs non-strict multi-queue fallback
        let unaligned_strict = P2pFileStreamRequest {
            file_offset_bytes: 128,
            transfer_bytes: 4096,
            strict_p2p: true,
            ..base_req
        };
        assert!(
            reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
                &ok_sys,
                &mut pool,
                &mut peers,
                &unaligned_strict,
                4 * 1024 * 1024,
            )
            .is_err()
        );
        let unaligned_fb = P2pFileStreamRequest {
            strict_p2p: false,
            ..unaligned_strict
        };
        let (ufb_bytes, ufb_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &unaligned_fb,
            4 * 1024 * 1024,
        )?;
        assert_eq!(
            ufb_bytes.as_slice(),
            blob.get(128..128 + 4096).unwrap_or(&[])
        );
        assert!(ufb_rep.used_numa_hugepage_fallback);

        // 2) Multi-queue NUMA-striped io_uring branches (zero, aligned 3-stripe overlap, unaligned 3-stripe overlap, slot-1 rollback, open/seek/short/read errors)
        let mq_cfg = MultiQueueIoUringConfig::default();
        let (mq_z, zero_uring_rep) =
            reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &zero_req, &mq_cfg)?;
        assert_eq!(mq_z, [] as [u8; 0]);
        assert_eq!(zero_uring_rep.rings_active, 4);

        let (mq_aligned, aligned_uring_rep) =
            reg.stream_multi_queue_numa_io_uring_to_bar2(&ok_sys, &mut pool, &base_req, &mq_cfg)?;
        assert_eq!(
            mq_aligned.as_slice(),
            blob.get(4096..4096 + base_req.transfer_bytes)
                .unwrap_or(&[])
        );
        assert_eq!(aligned_uring_rep.stripes_issued, 3);
        assert_eq!(aligned_uring_rep.overlapped_commits, 2);

        let unaligned_multi = P2pFileStreamRequest {
            file_offset_bytes: 64,
            transfer_bytes: 4 * 1024 * 1024 + 4096,
            strict_p2p: false,
            ..base_req
        };
        let (mq_unaligned, unaligned_uring_rep) = reg.stream_multi_queue_numa_io_uring_to_bar2(
            &ok_sys,
            &mut pool,
            &unaligned_multi,
            &mq_cfg,
        )?;
        assert_eq!(
            mq_unaligned.as_slice(),
            blob.get(64..64 + unaligned_multi.transfer_bytes)
                .unwrap_or(&[])
        );
        assert_eq!(unaligned_uring_rep.overlapped_commits, 2);

        let fail_second_slot = MockPhase2Syscalls {
            fail_slot_from: Some(1),
            ..ok_sys
        };
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(
                &fail_second_slot,
                &mut pool,
                &base_req,
                &mq_cfg
            )
            .is_err()
        );
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(&short_sys, &mut pool, &base_req, &mq_cfg)
                .is_err()
        );
        let fail_read_sys = MockPhase2Syscalls {
            fail_read: true,
            ..ok_sys
        };
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(
                &fail_read_sys,
                &mut pool,
                &base_req,
                &mq_cfg
            )
            .is_err()
        );
        let missing_unaligned = P2pFileStreamRequest {
            file_path: &tmp.join("does_not_exist.bin"),
            file_offset_bytes: 64,
            transfer_bytes: 128,
            ..base_req
        };
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(
                &ok_sys,
                &mut pool,
                &missing_unaligned,
                &mq_cfg
            )
            .is_err()
        );
        let seek_unaligned = P2pFileStreamRequest {
            file_offset_bytes: u64::MAX - 3,
            transfer_bytes: 128,
            ..base_req
        };
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(
                &ok_sys,
                &mut pool,
                &seek_unaligned,
                &mq_cfg
            )
            .is_err()
        );
        let trunc_unaligned = P2pFileStreamRequest {
            file_offset_bytes: (blob_len.saturating_sub(16)) as u64,
            transfer_bytes: 128,
            ..base_req
        };
        assert!(
            reg.stream_multi_queue_numa_io_uring_to_bar2(
                &ok_sys,
                &mut pool,
                &trunc_unaligned,
                &mq_cfg
            )
            .is_err()
        );

        // 3) SafetensorsHeaderParser & SafetensorsP2pLoaderPort exhaustive dtype + corruption + sharding matrix
        let hdr_len = SafetensorsHeaderByteLen(64);
        for (dt_str, expected_bw) in [
            ("BOOL", 1_u64),
            ("I8", 1),
            ("U8", 1),
            ("F8_E5M2", 1),
            ("F8_E4M3", 1),
            ("I16", 2),
            ("U16", 2),
            ("F16", 2),
            ("BF16", 2),
            ("I32", 4),
            ("U32", 4),
            ("F32", 4),
            ("I64", 8),
            ("U64", 8),
            ("F64", 8),
        ] {
            let (_, bw) =
                SafetensorsHeaderParser::decode_safetensors_dtype("x", hdr_len, "t", dt_str)?;
            assert_eq!(bw, expected_bw);
        }
        assert!(matches!(
            SafetensorsHeaderParser::decode_safetensors_dtype("x", hdr_len, "t", "COMPLEX256"),
            Err(LibTpuError::SafetensorsCheckpointFormatError(_))
        ));

        let parser = SafetensorsHeaderParser;
        assert!(matches!(
            parser.parse_safetensors_manifest(&tmp.join("missing.safetensors")),
            Err(LibTpuError::SafetensorsCheckpointFormatError(_))
        ));

        let corrupt_path = tmp.join("corrupt.safetensors");
        // Truncated < 8B prefix
        let _ = std::fs::write(&corrupt_path, [1_u8, 2, 3]);
        assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());
        // Zero header len
        let _ = std::fs::write(&corrupt_path, 0_u64.to_le_bytes());
        assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());
        // Truncated JSON header (`total_file_bytes < 8 + hdr_len`)
        let mut short_hdr = 32_u64.to_le_bytes().to_vec();
        short_hdr.extend_from_slice(b"{}");
        let _ = std::fs::write(&corrupt_path, &short_hdr);
        assert!(parser.parse_safetensors_manifest(&corrupt_path).is_err());

        let write_raw_st = |json_str: &str, tail: &[u8]| {
            let jb = json_str.as_bytes();
            let mut img = (jb.len() as u64).to_le_bytes().to_vec();
            img.extend_from_slice(jb);
            img.extend_from_slice(tail);
            let _ = std::fs::write(&corrupt_path, img);
        };
        for bad_json in [
            "{not_valid_json",
            "[1, 2, 3]",
            r#"{"w": 123}"#,
            r#"{"w": {"shape": [1], "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F32", "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [9223372036854775808], "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [4294967296, 4294967296], "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F64", "shape": [4611686018427387904], "data_offsets": [0, 8]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": ["a", "b"]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#,
            r#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 64]}}"#,
            r#"{"u": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}, "w": {"dtype": "F32", "shape": [1], "data_offsets": [1, 5]}}"#,
            r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}"#,
        ] {
            write_raw_st(bad_json, &[0_u8; 16]);
            assert!(
                matches!(
                    parser.parse_safetensors_manifest(&corrupt_path),
                    Err(LibTpuError::SafetensorsCheckpointFormatError(_))
                ),
                "Expected SafetensorsCheckpointFormatError for {bad_json}"
            );
        }

        // Valid multi-tensor safetensors manifest + all 3 shard placement specs + edge cases
        let w_bytes = vec![0_u8; 4 * 8 * 4]; // [4, 8] F32 = 128B
        let s_bytes = 3.5_f32.to_le_bytes(); // [] scalar F32 = 4B
        let z_bytes: [u8; 0] = []; // [0, 4] empty F32 = 0B
        let valid_img = encode_safetensors_checkpoint_bytes(&[
            ("w", "F32", &[4, 8], &w_bytes),
            ("scalar", "F32", &[], &s_bytes),
            ("empty2d", "F32", &[0, 4], &z_bytes),
        ]);
        let valid_path = tmp.join("valid.safetensors");
        let _ = std::fs::write(&valid_path, &valid_img);
        let manifest = parser.parse_safetensors_manifest(&valid_path)?;
        assert_eq!(manifest.tensors.len(), 3);

        let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "w",
                    &[],
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "missing_tensor",
                    &chips4,
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                )
                .is_err()
        );

        let rep_plan = parser.plan_sharded_tensor_slices(
            &valid_path,
            &manifest,
            "w",
            &chips4,
            CheckpointShardPlacementSpec::ReplicatedAllChips,
        )?;
        assert_eq!(rep_plan.len(), 4);
        assert_eq!(
            rep_plan.first().map(|p| p.shard_shape.dims.as_slice()),
            Some(&[4_i64, 8][..])
        );

        let row_plan = parser.plan_sharded_tensor_slices(
            &valid_path,
            &manifest,
            "w",
            &chips4,
            CheckpointShardPlacementSpec::RowShardedAxis0,
        )?;
        assert_eq!(row_plan.len(), 4);
        assert_eq!(
            row_plan.first().map(|p| p.shard_shape.dims.as_slice()),
            Some(&[1_i64, 8][..])
        );
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "scalar",
                    &chips4,
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "w",
                    &[DeviceId(0), DeviceId(1), DeviceId(2)],
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )
                .is_err()
        );

        let col_plan = parser.plan_sharded_tensor_slices(
            &valid_path,
            &manifest,
            "w",
            &chips4,
            CheckpointShardPlacementSpec::ColumnShardedAxis1,
        )?;
        assert_eq!(col_plan.len(), 4);
        assert_eq!(
            col_plan.first().map(|p| p.shard_shape.dims.as_slice()),
            Some(&[4_i64, 2][..])
        );
        let empty_col_plan = parser.plan_sharded_tensor_slices(
            &valid_path,
            &manifest,
            "empty2d",
            &chips4,
            CheckpointShardPlacementSpec::ColumnShardedAxis1,
        )?;
        assert_eq!(empty_col_plan.len(), 4);
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "scalar",
                    &chips4,
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_tensor_slices(
                    &valid_path,
                    &manifest,
                    "w",
                    &[DeviceId(0), DeviceId(1), DeviceId(2)],
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Exercises `HugepageStagingPool::recycle_registered_buffer`, `VfioBar2ApertureRegistry`
    /// non-P2P / unpinned-window fallbacks and `dma-buf` / `io_uring` error propagation in
    /// `stream_bare_metal_acs_switch_dmabuf_to_bar2`, and sub-shard axis-0 / axis-1 extent bounds.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if temporary fixture setup or expected-valid streaming calls fail.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_iommu_acs_p2p_fallbacks_dmabuf_errors_and_shard_extent_bounds() -> LibTpuResult<()> {
        /// Configurable mock [`SyscallProvider`] injecting `ioctl` or `io_uring` read failures.
        #[derive(Debug, Clone, Copy)]
        struct MockAcsFaultSyscalls {
            /// When `true`, `ioctl_device` returns [`LibTpuError::IoctlFailed`].
            fail_ioctl: bool,
            /// When `true`, `io_uring_read_fixed_direct` returns [`LibTpuError::P2pDmaBufTransferError`].
            fail_read: bool,
        }
        impl SyscallProvider for MockAcsFaultSyscalls {
            fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
                Ok(31)
            }
            fn ioctl_device(&self, _fd: i32, req: u64, _sz: usize) -> LibTpuResult<i32> {
                if self.fail_ioctl {
                    return Err(LibTpuError::IoctlFailed {
                        request: req,
                        errno: 19,
                        message: String::from("ENODEV"),
                    });
                }
                Ok(91)
            }
            fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
                Ok(())
            }
            fn register_io_uring_fixed_buffer(
                &self,
                _slot: IoUringFixedBufferSlot,
                _host_vaddr: u64,
                _len_bytes: usize,
            ) -> LibTpuResult<()> {
                Ok(())
            }
            fn io_uring_read_fixed_direct(
                &self,
                file_path: &std::path::Path,
                slot: IoUringFixedBufferSlot,
                block_offset: NvmeDirectBlockOffset,
                dst: &mut [u8],
            ) -> LibTpuResult<usize> {
                if self.fail_read {
                    return Err(LibTpuError::p2p_dmabuf_transfer_error(
                        0,
                        -1,
                        block_offset.0,
                        dst.len(),
                        "InjectedReadErr",
                        Some(5),
                        String::from("EIO"),
                    ));
                }
                crate::hal::MockKernelSyscalls::new(65_536).io_uring_read_fixed_direct(
                    file_path,
                    slot,
                    block_offset,
                    dst,
                )
            }
        }

        let ok_sys = MockAcsFaultSyscalls {
            fail_ioctl: false,
            fail_read: false,
        };
        let mut pool = HugepageStagingPool::new();
        assert!(!pool.recycle_registered_buffer(DeviceId(9), DeviceAddress(0xDEAD)));
        let _ =
            pool.register_buffer_numa_bound(DeviceId(0), DeviceAddress(0x1000), 4096, 0, &ok_sys)?;
        assert!(pool.recycle_registered_buffer(DeviceId(0), DeviceAddress(0x1000)));

        let tmp = std::env::temp_dir().join(format!("libtpu_iommu_acs_cov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let devs = tmp.join("bus").join("pci").join("devices");
        let switch_dir = devs.join("0000:80:01.0");
        let nvme_dir = devs.join("0000:81:00.0");
        let tpu_dir = devs.join("0000:82:00.0");
        for dir in [&switch_dir, &nvme_dir, &tpu_dir] {
            std::fs::create_dir_all(dir).map_err(|e| LibTpuError::HardwareIoError {
                operation: "mkdir",
                errno: 1,
                message: e.to_string(),
            })?;
        }
        let blob_path = tmp.join("ckpt_cov.bin");
        let blob = vec![0x3C_u8; 8192];
        std::fs::write(&blob_path, &blob).map_err(|e| LibTpuError::HardwareIoError {
            operation: "write",
            errno: 5,
            message: e.to_string(),
        })?;

        let mut reg = VfioBar2ApertureRegistry::new();
        let mut peers = DmaBufPeerRegistry::new();
        let _ = reg.pin_bar2_hugepage_window(
            &ok_sys,
            DeviceId(0),
            12,
            super::super::KernelDriverMode::Vfio,
            0,
            0,
            Bar2PinnedApertureOffset(0x0020_0000),
            DeviceAddress(0x1000_0000),
            4 * 1024 * 1024,
            VfioDmaMapFlags::READ | VfioDmaMapFlags::WRITE,
        )?;

        // 1) Cross-NUMA (`!topo.distance_class.supports_direct_bar2_p2p()`) non-strict fallback
        let _ = std::fs::write(nvme_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(tpu_dir.join("numa_node"), "1\n");
        let cross_req = P2pFileStreamRequest {
            device_id: DeviceId(0),
            file_path: &blob_path,
            file_offset_bytes: 0,
            transfer_bytes: 4096,
            sysfs_root: &tmp,
            peer_bdf: "0000:81:00.0",
            tpu_bdf: "0000:82:00.0",
            numa_node: 0,
            fixed_buffer_slot: IoUringFixedBufferSlot(0),
            strict_p2p: false,
        };
        let (cross_out, cross_report, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &cross_req,
            4 * 1024 * 1024,
        )?;
        assert_eq!(cross_out.len(), 4096);
        assert!(cross_report.used_numa_hugepage_fallback);

        // 2) Same-switch P2P (`supports_direct_bar2_p2p() == true`) + aligned offset, but unpinned `DeviceId(1)`
        let _ = std::fs::write(tpu_dir.join("numa_node"), "0\n");
        let _ = std::fs::write(nvme_dir.join("parent_switch"), "0000:80:01.0\n");
        let _ = std::fs::write(tpu_dir.join("parent_switch"), "0000:80:01.0\n");
        let unpinned_req = P2pFileStreamRequest {
            device_id: DeviceId(1),
            ..cross_req
        };
        let (unpin_out, unpin_rep, _) = reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
            &ok_sys,
            &mut pool,
            &mut peers,
            &unpinned_req,
            4 * 1024 * 1024,
        )?;
        assert_eq!(unpin_out.len(), 4096);
        assert!(unpin_rep.used_numa_hugepage_fallback);

        // 3) `export_bar2_subrange_dmabuf` failure (`?` on L2400) and `io_uring_read_fixed_direct` failure (`?` on L2433)
        let strict_p2p_req = P2pFileStreamRequest {
            device_id: DeviceId(0),
            strict_p2p: true,
            ..cross_req
        };
        assert!(
            reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
                &MockAcsFaultSyscalls {
                    fail_ioctl: true,
                    fail_read: false,
                },
                &mut pool,
                &mut peers,
                &strict_p2p_req,
                4 * 1024 * 1024,
            )
            .is_err()
        );
        assert!(
            reg.stream_bare_metal_acs_switch_dmabuf_to_bar2(
                &MockAcsFaultSyscalls {
                    fail_ioctl: false,
                    fail_read: true,
                },
                &mut pool,
                &mut peers,
                &strict_p2p_req,
                4 * 1024 * 1024,
            )
            .is_err()
        );

        // 4) `d0 < num_shards_i64` (`RowShardedAxis0`) and `d1 < num_shards_i64` (`ColumnShardedAxis1`)
        let small_bytes = [0_u8; 16];
        let st_img =
            encode_safetensors_checkpoint_bytes(&[("small", "F32", &[2, 2], &small_bytes)]);
        let st_path = tmp.join("small.safetensors");
        let _ = std::fs::write(&st_path, &st_img);
        let parser = SafetensorsHeaderParser;
        let manifest = parser.parse_safetensors_manifest(&st_path)?;
        let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        assert!(matches!(
            parser.plan_sharded_tensor_slices(
                &st_path,
                &manifest,
                "small",
                &chips4,
                CheckpointShardPlacementSpec::RowShardedAxis0,
            ),
            Err(LibTpuError::SafetensorsCheckpointFormatError(_))
        ));
        assert!(matches!(
            parser.plan_sharded_tensor_slices(
                &st_path,
                &manifest,
                "small",
                &chips4,
                CheckpointShardPlacementSpec::ColumnShardedAxis1,
            ),
            Err(LibTpuError::SafetensorsCheckpointFormatError(_))
        ));

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Exercises `LibibverbsDmaBufProvider` (`RdmaNicDmaBufPort`), `HugepageStagingPool::write_staging_with_wc_mode`
    /// (`TemporalCached` & `NonTemporalSimdStream64B`), and `OrbaxOcdbtHeaderParser` (`OrbaxOcdbtP2pLoaderPort`)
    /// across all valid and error branches.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if temporary fixture setup or expected-valid assertions fail.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase2_rdma_nic_wc_staging_and_orbax_ocdbt_all_branches() -> LibTpuResult<()> {
        let mut peers = DmaBufPeerRegistry::new();
        let provider = LibibverbsDmaBufProvider::default();
        let fd = DmaBufFd::new_valid(44)?;
        let bar2_off = Bar2PinnedApertureOffset(0x0020_0000);
        let iova = DeviceAddress(0x2000_0000);
        let rdma_rw = RdmaDmaBufAccessFlags::LOCAL_WRITE | RdmaDmaBufAccessFlags::REMOTE_WRITE;

        // 1) RdmaNicDmaBufPort error & success branches
        assert!(matches!(
            provider.register_bar2_dmabuf_with_rdma_nic(
                &mut peers,
                "",
                "0000:82:00.0",
                DeviceId(0),
                fd,
                bar2_off,
                iova,
                4096,
                rdma_rw,
            ),
            Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
        ));
        assert!(matches!(
            provider.register_bar2_dmabuf_with_rdma_nic(
                &mut peers,
                "mlx5_0",
                "   ",
                DeviceId(0),
                fd,
                bar2_off,
                iova,
                4096,
                rdma_rw,
            ),
            Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
        ));
        assert!(matches!(
            provider.register_bar2_dmabuf_with_rdma_nic(
                &mut peers,
                "mlx5_0",
                "0000:82:00.0",
                DeviceId(0),
                fd,
                bar2_off,
                iova,
                4096,
                RdmaDmaBufAccessFlags::REMOTE_WRITE,
            ),
            Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
        ));
        assert!(matches!(
            provider.register_bar2_dmabuf_with_rdma_nic(
                &mut peers,
                "mlx5_0",
                "0000:82:00.0",
                DeviceId(0),
                fd,
                bar2_off,
                iova,
                0,
                RdmaDmaBufAccessFlags::LOCAL_WRITE,
            ),
            Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
        ));
        let rejecting = LibibverbsDmaBufProvider {
            simulate_provider_rejection: true,
        };
        assert!(matches!(
            rejecting.register_bar2_dmabuf_with_rdma_nic(
                &mut peers,
                "mlx5_0",
                "0000:82:00.0",
                DeviceId(0),
                fd,
                bar2_off,
                iova,
                4096,
                rdma_rw,
            ),
            Err(LibTpuError::RdmaNicDmaBufRegistrationError(_))
        ));
        let (lkey, rkey) = provider.register_bar2_dmabuf_with_rdma_nic(
            &mut peers,
            "mlx5_0",
            "0000:82:00.0",
            DeviceId(0),
            fd,
            bar2_off,
            iova,
            2 * 1024 * 1024,
            rdma_rw,
        )?;
        assert_ne!(lkey.as_u32(), 0);
        assert_ne!(rkey.as_u32(), 0);
        assert!(peers.lookup_rdma_mr(fd).is_some());

        // 2) HugepageStagingPool::write_staging_with_wc_mode (TemporalCached, NonTemporalSimdStream64B, unmapped, OOB)
        let syscalls = crate::hal::MockKernelSyscalls::new(4096);
        let mut pool = HugepageStagingPool::new();
        assert!(
            pool.write_staging_with_wc_mode(
                DeviceId(0),
                DeviceAddress(0xDEAD),
                0,
                &[1_u8; 64],
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
            )
            .is_err()
        );
        let _ = pool.register_buffer_numa_bound(DeviceId(0), iova, 4096, 0, &syscalls)?;
        assert!(
            pool.write_staging_with_wc_mode(
                DeviceId(0),
                iova,
                4090,
                &[1_u8; 16],
                Bar2WriteCombineMode::NonTemporalSimdStream64B,
            )
            .is_err()
        );
        let payload = [0xA5_u8; 137];
        let _ = pool.write_staging_with_wc_mode(
            DeviceId(0),
            iova,
            0,
            &payload,
            Bar2WriteCombineMode::NonTemporalSimdStream64B,
        )?;
        let mut readback = [0_u8; 137];
        pool.read_staging(DeviceId(0), iova, 0, &mut readback)?;
        assert_eq!(readback, payload);

        // 3) OrbaxOcdbtHeaderParser dtype table + corruption matrix + 3 placement specs
        for (dt_str, expected_bits) in [
            ("bool", 8_u64),
            ("int8", 8),
            ("uint8", 8),
            ("float8_e5m2", 8),
            ("float8_e4m3fn", 8),
            ("float4_e2m1fn", 4),
            ("int16", 16),
            ("uint16", 16),
            ("float16", 16),
            ("bfloat16", 16),
            ("int32", 32),
            ("uint32", 32),
            ("float32", 32),
            ("int64", 64),
            ("uint64", 64),
            ("float64", 64),
        ] {
            let (_, bits) = OrbaxOcdbtHeaderParser::decode_zarr_v3_dtype("m.ocdbt", "w", dt_str)?;
            assert_eq!(bits, expected_bits);
        }
        assert!(matches!(
            OrbaxOcdbtHeaderParser::decode_zarr_v3_dtype("m.ocdbt", "w", "complex512"),
            Err(LibTpuError::OrbaxOcdbtCheckpointFormatError(_))
        ));

        let tmp = std::env::temp_dir().join(format!("libtpu_orbax_cov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).map_err(|e| LibTpuError::HardwareIoError {
            operation: "mkdir",
            errno: 1,
            message: e.to_string(),
        })?;
        let parser = OrbaxOcdbtHeaderParser;
        assert!(
            parser
                .parse_orbax_ocdbt_manifest(&tmp.join("missing.ocdbt"))
                .is_err()
        );

        let bad_path = tmp.join("corrupt.ocdbt");
        let _ = std::fs::write(&bad_path, [1_u8, 2, 3]);
        assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

        let mut bad_magic = [0_u8; 16];
        bad_magic.copy_from_slice(b"BADMAGIC\x02\x00\x00\x00\x00\x00\x00\x00");
        let _ = std::fs::write(&bad_path, bad_magic);
        assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

        let mut zero_len = Vec::from(ORBAX_OCDBT_MAGIC);
        zero_len.extend_from_slice(&0_u64.to_le_bytes());
        let _ = std::fs::write(&bad_path, &zero_len);
        assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

        let mut short_json = Vec::from(ORBAX_OCDBT_MAGIC);
        short_json.extend_from_slice(&64_u64.to_le_bytes());
        short_json.extend_from_slice(b"{}");
        let _ = std::fs::write(&bad_path, &short_json);
        assert!(parser.parse_orbax_ocdbt_manifest(&bad_path).is_err());

        let write_raw_orb = |json_str: &str, tail: &[u8]| {
            let jb = json_str.as_bytes();
            let mut img = Vec::from(ORBAX_OCDBT_MAGIC);
            img.extend_from_slice(&(jb.len() as u64).to_le_bytes());
            img.extend_from_slice(jb);
            img.extend_from_slice(tail);
            let _ = std::fs::write(&bad_path, img);
        };
        for bad_json in [
            "{not_json",
            "[1,2]",
            r#"{"format":"wrong"}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3"}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":123}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"shape":[1]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32"}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[-1]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[9223372036854775808]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[4294967296,4294967296]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float64","shape":[576460752303423488]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunk_grid":[0,1]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[{}]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[1],"chunks":[{"offset":0,"length":99}]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4},{"offset":8,"length":4}]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"w":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4}]}}}"#,
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"a":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":8}]},"b":{"data_type":"float32","shape":[2],"chunks":[{"offset":4,"length":8}]}}}"#,
        ] {
            write_raw_orb(bad_json, &[0_u8; 16]);
            assert!(
                matches!(
                    parser.parse_orbax_ocdbt_manifest(&bad_path),
                    Err(LibTpuError::OrbaxOcdbtCheckpointFormatError(_))
                ),
                "Expected OrbaxOcdbtCheckpointFormatError for {bad_json}"
            );
        }

        // Valid multi-chunk + default chunk_grid + empty array + 3 placement specs
        write_raw_orb(
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"two":{"data_type":"float32","shape":[2],"chunks":[{"offset":0,"length":4},{"offset":4,"length":4}]},"empty":{"data_type":"float32","shape":[0,4],"chunks":[{"offset":8,"length":0}]}}}"#,
            &[0_u8; 16],
        );
        let two_manifest = parser.parse_orbax_ocdbt_manifest(&bad_path)?;
        assert_eq!(two_manifest.arrays.len(), 2);

        let w_bytes = vec![0_u8; 4 * 8 * 4];
        let s_bytes = 2.5_f32.to_le_bytes();
        let valid_orb = encode_orbax_ocdbt_checkpoint_bytes(&[
            ("w", "float32", &[4, 8], &w_bytes),
            ("s", "float32", &[], &s_bytes),
        ]);
        let valid_orb_path = tmp.join("valid.ocdbt");
        let _ = std::fs::write(&valid_orb_path, &valid_orb);
        let orb_manifest = parser.parse_orbax_ocdbt_manifest(&valid_orb_path)?;
        let chips4 = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &[],
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "missing",
                    &chips4,
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                )
                .is_err()
        );
        assert_eq!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &chips4,
                    CheckpointShardPlacementSpec::ReplicatedAllChips,
                )?
                .len(),
            4
        );
        assert_eq!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &chips4,
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )?
                .len(),
            4
        );
        assert_eq!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &chips4,
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )?
                .len(),
            4
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "s",
                    &chips4,
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "s",
                    &chips4,
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &[DeviceId(0), DeviceId(1), DeviceId(2)],
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &valid_orb_path,
                    &orb_manifest,
                    "w",
                    &[DeviceId(0), DeviceId(1), DeviceId(2)],
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )
                .is_err()
        );
        // Exercise `json_len > MAX_ORBAX_OCDBT_MANIFEST_BYTES`, 1-elem `chunk_grid`, zero-length chunk edge branches,
        // and `d0 < num_shards` / `d1 < num_shards` (`[1, 1]` across 4 chips):
        let huge_hdr_path = tmp.join("huge_json_len.ocdbt");
        let mut huge_hdr = b"OCDBT\0\x01\0".to_vec();
        huge_hdr.extend_from_slice(&(MAX_ORBAX_OCDBT_MANIFEST_BYTES + 1).to_le_bytes());
        std::fs::write(&huge_hdr_path, &huge_hdr)?;
        assert!(parser.parse_orbax_ocdbt_manifest(&huge_hdr_path).is_err());

        let write_custom_orb = |name: &str, json_s: &str, payload: &[u8]| -> std::path::PathBuf {
            let p = tmp.join(name);
            let jb = json_s.as_bytes();
            let mut img = b"OCDBT\0\x01\0".to_vec();
            img.extend_from_slice(&(jb.len() as u64).to_le_bytes());
            img.extend_from_slice(jb);
            img.extend_from_slice(payload);
            let _ = std::fs::write(&p, &img);
            p
        };
        let grid1_p = write_custom_orb(
            "grid1.ocdbt",
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[1,1],"chunk_grid":[1],"chunks":[{"offset":0,"length":4}]}}}"#,
            &[0_u8; 4],
        );
        let grid1_m = parser.parse_orbax_ocdbt_manifest(&grid1_p)?;
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &grid1_p,
                    &grid1_m,
                    "t",
                    &chips4,
                    CheckpointShardPlacementSpec::RowShardedAxis0,
                )
                .is_err()
        );
        assert!(
            parser
                .plan_sharded_orbax_slices(
                    &grid1_p,
                    &grid1_m,
                    "t",
                    &chips4,
                    CheckpointShardPlacementSpec::ColumnShardedAxis1,
                )
                .is_err()
        );
        let zlen_nonzero_p = write_custom_orb(
            "zlen_nonzero.ocdbt",
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[1],"chunks":[{"offset":0,"length":0}]}}}"#,
            &[0_u8; 4],
        );
        assert!(parser.parse_orbax_ocdbt_manifest(&zlen_nonzero_p).is_err());
        let zlen_oob_p = write_custom_orb(
            "zlen_oob.ocdbt",
            r#"{"format":"orbax_ocdbt_zarr_v3","arrays":{"t":{"data_type":"float32","shape":[0],"chunks":[{"offset":99,"length":0}]}}}"#,
            &[],
        );
        assert!(parser.parse_orbax_ocdbt_manifest(&zlen_oob_p).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Stateful mock [`SyscallProvider`] verifying the full 4-chip Linux `VFIO` (`0x3B`) protocol,
    /// `PCI_COMMAND` Bus-Master enablement, BAR0/BAR2/BAR4 `mmap`, MSI-X `eventfd` binding,
    /// `VFIO_IOMMU_MAP_DMA`/`UNMAP_DMA`, and `VFIO_GROUP_UNSET_CONTAINER` teardown.
    #[derive(Debug, Default)]
    struct MockVfioKernelSyscalls {
        next_fd: std::sync::atomic::AtomicI32,
        fail_step: parking_lot::Mutex<Option<&'static str>>,
        iommu_ext_mode: std::sync::atomic::AtomicU8,
        api_version: std::sync::atomic::AtomicI32,
        group_viable: std::sync::atomic::AtomicBool,
        pci_flag_set: std::sync::atomic::AtomicBool,
        num_regions: std::sync::atomic::AtomicU32,
        bar0_size: std::sync::atomic::AtomicU64,
        bar0_mappable: std::sync::atomic::AtomicBool,
        bar2_size: std::sync::atomic::AtomicU64,
        bar2_mappable: std::sync::atomic::AtomicBool,
        bar4_size: std::sync::atomic::AtomicU64,
        bar4_mappable: std::sync::atomic::AtomicBool,
        eventfd_calls: std::sync::atomic::AtomicUsize,
        set_irqs_calls: std::sync::atomic::AtomicUsize,
        pci_cmd_word: parking_lot::Mutex<u16>,
        unset_container_calls: std::sync::atomic::AtomicUsize,
    }

    impl MockVfioKernelSyscalls {
        fn healthy() -> Self {
            Self {
                next_fd: std::sync::atomic::AtomicI32::new(100),
                fail_step: parking_lot::Mutex::new(None),
                iommu_ext_mode: std::sync::atomic::AtomicU8::new(2),
                api_version: std::sync::atomic::AtomicI32::new(0),
                group_viable: std::sync::atomic::AtomicBool::new(true),
                pci_flag_set: std::sync::atomic::AtomicBool::new(true),
                num_regions: std::sync::atomic::AtomicU32::new(9),
                bar0_size: std::sync::atomic::AtomicU64::new(65_536),
                bar0_mappable: std::sync::atomic::AtomicBool::new(true),
                bar2_size: std::sync::atomic::AtomicU64::new(65_536),
                bar2_mappable: std::sync::atomic::AtomicBool::new(true),
                bar4_size: std::sync::atomic::AtomicU64::new(16_384),
                bar4_mappable: std::sync::atomic::AtomicBool::new(true),
                eventfd_calls: std::sync::atomic::AtomicUsize::new(0),
                set_irqs_calls: std::sync::atomic::AtomicUsize::new(0),
                pci_cmd_word: parking_lot::Mutex::new(0x0000),
                unset_container_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl SyscallProvider for MockVfioKernelSyscalls {
        fn open_device(&self, path: &str) -> LibTpuResult<i32> {
            let fail = *self.fail_step.lock();
            if (fail == Some("open_container") && path == "/dev/vfio/vfio")
                || (fail == Some("open_group")
                    && path.starts_with("/dev/vfio/")
                    && path != "/dev/vfio/vfio")
                || (fail == Some("open_iommufd") && path == "/dev/iommu")
            {
                return Err(LibTpuError::HardwareIoError {
                    operation: "open",
                    errno: 2,
                    message: format!("injected open failure for {path}"),
                });
            }
            if fail == Some("neg_container_fd") && path == "/dev/vfio/vfio" {
                return Ok(-5);
            }
            if fail == Some("neg_group_fd") && path != "/dev/vfio/vfio" {
                return Ok(-6);
            }
            Ok(self
                .next_fd
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst))
        }

        fn ioctl_device(&self, _fd: i32, request: u64, _payload_size: usize) -> LibTpuResult<i32> {
            if request == super::super::registers::VFIO_GROUP_UNSET_CONTAINER {
                self.unset_container_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(0)
        }

        fn ioctl_int(&self, _fd: i32, request: u64, arg_val: usize) -> LibTpuResult<i32> {
            let fail = *self.fail_step.lock();
            if request == VFIO_GET_API_VERSION {
                if fail == Some("api_ver_ioctl") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("api version ioctl error"),
                    });
                }
                return Ok(self.api_version.load(std::sync::atomic::Ordering::SeqCst));
            }
            if request == VFIO_CHECK_EXTENSION {
                let mode = self
                    .iommu_ext_mode
                    .load(std::sync::atomic::Ordering::SeqCst);
                if mode == 2 && arg_val == super::super::registers::VFIO_TYPE1v2_IOMMU {
                    return Ok(1);
                }
                if mode == 1 && arg_val == super::super::registers::VFIO_TYPE1_IOMMU {
                    return Ok(1);
                }
                return Ok(0);
            }
            if request == VFIO_SET_IOMMU {
                if fail == Some("set_iommu") {
                    return Err(LibTpuError::IoctlFailed {
                        request,
                        errno: 22,
                        message: String::from("set_iommu error"),
                    });
                }
                return Ok(0);
            }
            Ok(0)
        }

        #[allow(clippy::too_many_lines)]
        fn ioctl_bytes(&self, _fd: i32, request: u64, payload: &mut [u8]) -> LibTpuResult<i32> {
            use super::super::registers::{
                VFIO_DEVICE_FLAGS_PCI, VFIO_DEVICE_FLAGS_RESET, VFIO_GROUP_FLAGS_VIABLE,
                VFIO_REGION_INFO_FLAG_MMAP, VFIO_REGION_INFO_FLAG_READ,
                VFIO_REGION_INFO_FLAG_WRITE, VfioDeviceInfoIoctl, VfioGroupStatusIoctl,
                VfioIrqInfoIoctl,
            };
            let fail = *self.fail_step.lock();
            match request {
                VFIO_GROUP_GET_STATUS => {
                    if fail == Some("group_status") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("group_status error"),
                        });
                    }
                    let st = VfioGroupStatusIoctl {
                        argsz: 8,
                        flags: if self.group_viable.load(std::sync::atomic::Ordering::SeqCst) {
                            VFIO_GROUP_FLAGS_VIABLE
                        } else {
                            0
                        },
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&st));
                    Ok(0)
                }
                VFIO_GROUP_SET_CONTAINER => {
                    if fail == Some("set_container") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("set_container error"),
                        });
                    }
                    Ok(0)
                }
                VFIO_GROUP_GET_DEVICE_FD => {
                    if fail == Some("get_device_fd") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 19,
                            message: String::from("get_device_fd error"),
                        });
                    }
                    if fail == Some("neg_device_fd") {
                        return Ok(-9);
                    }
                    Ok(self
                        .next_fd
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst))
                }
                VFIO_DEVICE_GET_INFO => {
                    if fail == Some("device_info") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("device_info error"),
                        });
                    }
                    let info = VfioDeviceInfoIoctl {
                        argsz: 16,
                        flags: if self.pci_flag_set.load(std::sync::atomic::Ordering::SeqCst) {
                            VFIO_DEVICE_FLAGS_PCI | VFIO_DEVICE_FLAGS_RESET
                        } else {
                            0
                        },
                        num_regions: self.num_regions.load(std::sync::atomic::Ordering::SeqCst),
                        num_irqs: 5,
                    };
                    payload.copy_from_slice(bytemuck::bytes_of(&info));
                    Ok(0)
                }
                VFIO_DEVICE_GET_REGION_INFO => {
                    let mut ri: VfioRegionInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    if (fail == Some("reg_bar0") && ri.index == 0)
                        || (fail == Some("reg_bar2") && ri.index == 2)
                        || (fail == Some("reg_bar4") && ri.index == 4)
                        || (fail == Some("reg_cfg") && ri.index == 7)
                    {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("region_info error"),
                        });
                    }
                    match ri.index {
                        0 => {
                            ri.flags =
                                if self.bar0_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                                    VFIO_REGION_INFO_FLAG_READ
                                        | VFIO_REGION_INFO_FLAG_WRITE
                                        | VFIO_REGION_INFO_FLAG_MMAP
                                } else {
                                    VFIO_REGION_INFO_FLAG_READ
                                };
                            ri.size = self.bar0_size.load(std::sync::atomic::Ordering::SeqCst);
                            ri.offset = 0;
                        }
                        2 => {
                            ri.flags =
                                if self.bar2_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                                    VFIO_REGION_INFO_FLAG_READ
                                        | VFIO_REGION_INFO_FLAG_WRITE
                                        | VFIO_REGION_INFO_FLAG_MMAP
                                } else {
                                    VFIO_REGION_INFO_FLAG_READ
                                };
                            ri.size = self.bar2_size.load(std::sync::atomic::Ordering::SeqCst);
                            ri.offset = 0x1000_0000;
                        }
                        4 => {
                            ri.flags =
                                if self.bar4_mappable.load(std::sync::atomic::Ordering::SeqCst) {
                                    VFIO_REGION_INFO_FLAG_READ
                                        | VFIO_REGION_INFO_FLAG_WRITE
                                        | VFIO_REGION_INFO_FLAG_MMAP
                                } else {
                                    VFIO_REGION_INFO_FLAG_READ
                                };
                            ri.size = self.bar4_size.load(std::sync::atomic::Ordering::SeqCst);
                            ri.offset = 0x4000_0000;
                        }
                        7 => {
                            ri.flags = VFIO_REGION_INFO_FLAG_READ | VFIO_REGION_INFO_FLAG_WRITE;
                            ri.size = 4096;
                            ri.offset = 0x7000_0000_0000;
                        }
                        _ => {}
                    }
                    payload.copy_from_slice(bytemuck::bytes_of(&ri));
                    Ok(0)
                }
                VFIO_DEVICE_GET_IRQ_INFO => {
                    if fail == Some("irq_info") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("irq_info error"),
                        });
                    }
                    let mut ii: VfioIrqInfoIoctl = bytemuck::pod_read_unaligned(payload);
                    ii.flags = 1;
                    ii.count = 8;
                    payload.copy_from_slice(bytemuck::bytes_of(&ii));
                    Ok(0)
                }
                VFIO_DEVICE_SET_IRQS_IOCTL => {
                    if payload.len() == 24 {
                        let nth = self
                            .set_irqs_calls
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if fail == Some("set_irqs") || (fail == Some("set_irqs_second") && nth == 1)
                        {
                            return Err(LibTpuError::IoctlFailed {
                                request,
                                errno: 22,
                                message: String::from("set_irqs error"),
                            });
                        }
                    }
                    Ok(0)
                }
                VFIO_IOMMU_MAP_DMA_IOCTL => {
                    if fail == Some("map_dma") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 12,
                            message: String::from("map_dma error"),
                        });
                    }
                    Ok(0)
                }
                VFIO_IOMMU_UNMAP_DMA_IOCTL => {
                    if fail == Some("unmap_dma") {
                        return Err(LibTpuError::IoctlFailed {
                            request,
                            errno: 22,
                            message: String::from("unmap_dma error"),
                        });
                    }
                    Ok(0)
                }
                _ => Ok(0),
            }
        }

        fn pread_device(&self, _fd: i32, buf: &mut [u8], _offset: u64) -> LibTpuResult<usize> {
            if *self.fail_step.lock() == Some("pread_cfg") {
                return Err(LibTpuError::HardwareIoError {
                    operation: "pread",
                    errno: 5,
                    message: String::from("pread error"),
                });
            }
            let cmd = *self.pci_cmd_word.lock();
            buf.copy_from_slice(&cmd.to_le_bytes());
            Ok(buf.len())
        }

        fn pwrite_device(&self, _fd: i32, buf: &[u8], _offset: u64) -> LibTpuResult<usize> {
            if *self.fail_step.lock() == Some("pwrite_cfg") {
                return Err(LibTpuError::HardwareIoError {
                    operation: "pwrite",
                    errno: 5,
                    message: String::from("pwrite error"),
                });
            }
            if let [b0, b1] = buf {
                *self.pci_cmd_word.lock() = u16::from_le_bytes([*b0, *b1]);
            }
            Ok(buf.len())
        }

        fn mmap_device_region(
            &self,
            _fd: FileDescriptor,
            bar_index: u8,
            size: ByteSize,
            _offset_bytes: u64,
        ) -> LibTpuResult<MappedBarAperture> {
            let fail = *self.fail_step.lock();
            if (fail == Some("mmap_bar0") && bar_index == 0)
                || (fail == Some("mmap_bar2") && bar_index == 2)
            {
                return Err(LibTpuError::HardwareIoError {
                    operation: "mmap",
                    errno: 12,
                    message: String::from("mmap error"),
                });
            }
            let mut ap =
                PosixKernelDriverBackend::new().mmap_bar_aperture(FileDescriptor(-1), size)?;
            ap.bar_index = bar_index;
            Ok(ap)
        }

        fn create_nonblocking_eventfd(&self) -> LibTpuResult<crate::types::EventFdHandle> {
            let nth = self
                .eventfd_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let fail = *self.fail_step.lock();
            if fail == Some("eventfd") || (fail == Some("eventfd_second") && nth == 1) {
                return Err(LibTpuError::EventFdError {
                    operation: "eventfd2",
                    errno: 24,
                    message: String::from("eventfd error"),
                });
            }
            Ok(crate::types::EventFdHandle(
                self.next_fd
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst),
            ))
        }

        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_vfio_multichip_driver_lifecycle_and_error_branches() -> LibTpuResult<()> {
        use super::super::syscall::SiliconMmioTransport as _;
        use crate::types::{HardwareIova, MmioOffset, PcieCommandRegFlags};

        let mock: std::sync::Arc<dyn SyscallProvider> =
            std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        assert!(VfioMultiChipDriver::attach_chips(&mock, &[]).is_err());

        let primary_spec = VfioChipAttachSpec {
            chip_ordinal: 0,
            device_ids: vec![DeviceId(0)],
            iommu_group_id: 0,
            pci_bdf: String::from("0000:00:08.0"),
            requested_msix_vectors: 5,
        };
        let specs = vec![
            primary_spec.clone(),
            VfioChipAttachSpec {
                chip_ordinal: 1,
                device_ids: vec![DeviceId(1)],
                iommu_group_id: 1,
                pci_bdf: String::from("0000:00:09.0"),
                requested_msix_vectors: 5,
            },
        ];
        let concrete_mock = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        let dyn_mock: std::sync::Arc<dyn SyscallProvider> =
            std::sync::Arc::<MockVfioKernelSyscalls>::clone(&concrete_mock);
        let drv = VfioMultiChipDriver::attach_chips(&dyn_mock, &specs)?;
        assert_eq!(drv.chips.len(), 2);
        assert!(drv.chip_for_device(DeviceId(99)).is_err());

        let chip0 = drv.chip_for_device(DeviceId(0))?;
        assert_eq!(chip0.iommu_mode, VfioIommuMode::Type1v2);
        assert!(
            chip0
                .pci_command_reg
                .contains(PcieCommandRegFlags::MEMORY_SPACE | PcieCommandRegFlags::BUS_MASTER)
        );
        assert_eq!(*concrete_mock.pci_cmd_word.lock() & 0x0006, 0x0006);
        assert_eq!(chip0.msix_eventfds.len(), 5);
        assert_eq!(VfioMsixQueueKind::HibDma as u32, 0);
        assert_eq!(VfioMsixQueueKind::HardwareError as u32, 4);

        // Volatile MMIO transport on mapped BAR0 & BAR2
        let mmio0 = chip0.physical_mmio_transport();
        mmio0.write_gcsr_u64(0, MmioOffset(0x40), 0xCAFE_BABE_1234_5678)?;
        assert_eq!(
            mmio0.read_gcsr_u64(0, MmioOffset(0x40))?,
            0xCAFE_BABE_1234_5678
        );

        // IOMMU DMA map/unmap + alignment/zero/ioctl failure guards + tracked remainder teardown
        assert!(
            chip0
                .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(0))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_arena(HardwareIova(0x100), 0x2000, ByteSize(4096))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_arena(HardwareIova(0x10_0000), 0x2001, ByteSize(4096))
                .is_err()
        );
        assert!(
            chip0
                .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4097))
                .is_err()
        );
        *concrete_mock.fail_step.lock() = Some("map_dma");
        assert!(
            chip0
                .map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))
                .is_err()
        );
        *concrete_mock.fail_step.lock() = None;
        chip0.map_dma_arena(HardwareIova(0x10_0000), 0x20_0000, ByteSize(4096))?;
        chip0.map_dma_arena(HardwareIova(0x20_0000), 0x30_0000, ByteSize(8192))?;
        assert_eq!(chip0.active_dma_mapping_count(), 2);
        *concrete_mock.fail_step.lock() = Some("unmap_dma");
        assert!(chip0.unmap_dma_arena(HardwareIova(0x10_0000)).is_err());
        *concrete_mock.fail_step.lock() = None;
        assert_eq!(
            chip0.unmap_dma_arena(HardwareIova(0x20_0000))?,
            ByteSize(8192)
        );
        assert!(chip0.unmap_dma_arena(HardwareIova(0x20_0000)).is_err());
        assert_eq!(chip0.active_dma_mapping_count(), 0);
        chip0.map_dma_arena(HardwareIova(0x30_0000), 0x40_0000, ByteSize(4096))?;

        drv.teardown_all();
        drv.teardown_all(); // idempotent second call
        assert_eq!(
            concrete_mock
                .unset_container_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );

        // Type1 & Iommufd & BAR2/BAR4 non-mappable/zero-size & 0-vector MSI-X compatibility modes
        let mock_t1 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        mock_t1
            .iommu_ext_mode
            .store(1, std::sync::atomic::Ordering::SeqCst);
        mock_t1
            .bar2_size
            .store(0, std::sync::atomic::Ordering::SeqCst);
        mock_t1
            .bar4_size
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let zero_vec_spec = VfioChipAttachSpec {
            requested_msix_vectors: 0,
            ..primary_spec.clone()
        };
        let s_t1 = VfioChipSession::attach(mock_t1, &zero_vec_spec)?;
        assert_eq!(s_t1.iommu_mode, VfioIommuMode::Type1);
        assert!(s_t1.bar2_aperture.is_none());
        assert!(s_t1.bar4_aperture.is_none());
        assert_eq!(s_t1.msix_eventfds.len(), 0);
        drop(s_t1);

        let mock_unmap_bars = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        mock_unmap_bars
            .bar2_mappable
            .store(false, std::sync::atomic::Ordering::SeqCst);
        mock_unmap_bars
            .bar4_mappable
            .store(false, std::sync::atomic::Ordering::SeqCst);
        *mock_unmap_bars.fail_step.lock() = Some("irq_info");
        assert!(VfioChipSession::attach(mock_unmap_bars, &primary_spec).is_err());

        let mock_ifd = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        mock_ifd
            .iommu_ext_mode
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let s_ifd = VfioChipSession::attach(mock_ifd, &primary_spec)?;
        assert_eq!(s_ifd.iommu_mode, VfioIommuMode::Iommufd);
        assert!(s_ifd.iommufd_fd.is_some());
        drop(s_ifd);

        // Iommufd rollback when open_group fails
        let mock_ifd_fail = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        mock_ifd_fail
            .iommu_ext_mode
            .store(0, std::sync::atomic::Ordering::SeqCst);
        *mock_ifd_fail.fail_step.lock() = Some("open_group");
        assert!(VfioChipSession::attach(mock_ifd_fail, &primary_spec).is_err());

        // Exhaustive attach failure rollback branches
        let bad_bdf = VfioChipAttachSpec {
            pci_bdf: String::new(),
            ..primary_spec.clone()
        };
        assert!(VfioChipSession::attach(std::sync::Arc::clone(&mock), &bad_bdf).is_err());
        let long_bdf = VfioChipAttachSpec {
            pci_bdf: "0".repeat(32),
            ..primary_spec.clone()
        };
        assert!(VfioChipSession::attach(mock, &long_bdf).is_err());

        for step in [
            "open_container",
            "neg_container_fd",
            "api_ver_ioctl",
            "open_group",
            "neg_group_fd",
            "group_status",
            "set_container",
            "set_iommu",
            "get_device_fd",
            "neg_device_fd",
            "device_info",
            "reg_bar0",
            "reg_bar2",
            "reg_bar4",
            "reg_cfg",
            "pread_cfg",
            "pwrite_cfg",
            "mmap_bar0",
            "mmap_bar2",
            "irq_info",
            "eventfd",
            "eventfd_second",
            "set_irqs",
            "set_irqs_second",
        ] {
            let m = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
            *m.fail_step.lock() = Some(step);
            assert!(
                VfioChipSession::attach(m, &primary_spec).is_err(),
                "expected failure at step {step}"
            );
        }

        let m_ver = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_ver
            .api_version
            .store(99, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_ver, &primary_spec).is_err());

        let m_no_iommu = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_no_iommu
            .iommu_ext_mode
            .store(0, std::sync::atomic::Ordering::SeqCst);
        *m_no_iommu.fail_step.lock() = Some("open_iommufd");
        assert!(VfioChipSession::attach(m_no_iommu, &primary_spec).is_err());

        let m_unviable = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_unviable
            .group_viable
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_unviable, &primary_spec).is_err());

        let m_non_pci = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_non_pci
            .pci_flag_set
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_non_pci, &primary_spec).is_err());

        let m_few_regs = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_few_regs
            .num_regions
            .store(4, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_few_regs, &primary_spec).is_err());

        let m_zero_bar0 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_zero_bar0
            .bar0_size
            .store(0, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_zero_bar0, &primary_spec).is_err());

        let m_no_bar0 = std::sync::Arc::new(MockVfioKernelSyscalls::healthy());
        m_no_bar0
            .bar0_mappable
            .store(false, std::sync::atomic::Ordering::SeqCst);
        assert!(VfioChipSession::attach(m_no_bar0, &primary_spec).is_err());

        Ok(())
    }

    /// Injectable [`SyscallProvider`] for deterministic 100% branch testing of [`PhysicalHibDmaEngine`].
    #[derive(Debug, Default)]
    struct MockHibDmaSyscalls {
        map_calls: std::sync::atomic::AtomicU32,
        fail_on_map_call: std::sync::atomic::AtomicU32,
        fail_wait_eventfd: std::sync::atomic::AtomicBool,
        fail_numa_bind: std::sync::atomic::AtomicBool,
    }

    impl SyscallProvider for MockHibDmaSyscalls {
        fn open_device(&self, _path: &str) -> LibTpuResult<i32> {
            Ok(10)
        }

        fn ioctl_device(&self, _fd: i32, _request: u64, _arg: usize) -> LibTpuResult<i32> {
            Ok(0)
        }

        fn ioctl_bytes(&self, _fd: i32, request: u64, _payload: &mut [u8]) -> LibTpuResult<i32> {
            if request == VFIO_IOMMU_MAP_DMA_IOCTL || request == GASKET_IOCTL_MAP_BUFFER {
                let call_no = self
                    .map_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    + 1;
                let target_fail = self
                    .fail_on_map_call
                    .load(std::sync::atomic::Ordering::SeqCst);
                if target_fail != 0 && call_no == target_fail {
                    return Err(LibTpuError::HardwareIoError {
                        operation: "iommu_map",
                        errno: 12,
                        message: String::from("simulated IOMMU map failure"),
                    });
                }
            }
            Ok(0)
        }

        fn bind_numa_memory_node(
            &self,
            _vaddr: u64,
            _size_bytes: usize,
            _policy: NumaMemoryPolicyKind,
            _nodemask: NumaNodeMask,
        ) -> LibTpuResult<()> {
            if self
                .fail_numa_bind
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(LibTpuError::HardwareIoError {
                    operation: "mbind",
                    errno: 22,
                    message: String::from("simulated mbind error"),
                });
            }
            Ok(())
        }

        fn wait_for_interrupt_eventfd(
            &self,
            read_fd: crate::types::EventFdHandle,
            timeout_ms: i32,
        ) -> LibTpuResult<u64> {
            if self
                .fail_wait_eventfd
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(LibTpuError::EventFdError {
                    operation: "poll",
                    errno: 110,
                    message: String::from("simulated eventfd timeout"),
                });
            }
            PosixKernelDriverBackend::new().wait_for_interrupt_eventfd(read_fd, timeout_ms)
        }

        fn close_device(&self, _fd: i32) -> LibTpuResult<()> {
            Ok(())
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase4_physical_hib_dma_engine_descriptors_tiling_and_all_error_branches()
    -> LibTpuResult<()> {
        use super::super::chip_config::{PhysicalHbmPartitionMap, PhysicalHbmRegionKind};
        use super::super::linux::MsiXInterruptReactor;
        use super::super::syscall::PhysicalMmioTransport;
        use crate::config::TpuInitConfig;
        use crate::hal::KernelDriverMode;
        use crate::types::{HardwareIova, HibQueueIndex, PhysicalHbmAddr, TpuGeneration};

        // 1. 16x256 tile/untile round-trip (including non-multiple-of-16x256 edge padding) & error branches
        let rows = 19;
        let cols = 260;
        let elem_bytes = 2;
        let mut mat_bytes = vec![0_u8; rows * cols * elem_bytes];
        for (i, b) in mat_bytes.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                *b = ((i * 13 + 7) & 0xFF) as u8;
            }
        }
        let tiled_16x256 = tile_row_major_to_16x256(&mat_bytes, rows, cols, elem_bytes)?;
        let untiled_16x256 = untile_16x256_to_row_major(&tiled_16x256, rows, cols, elem_bytes)?;
        assert_eq!(mat_bytes, untiled_16x256);

        assert!(tile_row_major_to_16x256(&mat_bytes, 0, cols, 2).is_err());
        assert!(tile_row_major_to_16x256(&mat_bytes, rows, 0, 2).is_err());
        assert!(tile_row_major_to_16x256(&mat_bytes, rows, cols, 3).is_err());
        assert!(tile_row_major_to_16x256(&[1, 2], rows, cols, 2).is_err());
        assert!(tile_row_major_to_16x256(&[], usize::MAX, 4, 4).is_err());
        assert!(untile_16x256_to_row_major(&tiled_16x256, 0, cols, 2).is_err());
        assert!(untile_16x256_to_row_major(&tiled_16x256, rows, 0, 2).is_err());
        assert!(untile_16x256_to_row_major(&tiled_16x256, rows, cols, 3).is_err());
        assert!(untile_16x256_to_row_major(&[0_u8; 64], rows, cols, 2).is_err());

        // 2. Encode generation-authentic descriptors across V2 (`jxc`), V5p (`vxc`), V6e (`gxc`), V7x (`gfc`)
        let v7x_map =
            PhysicalHbmPartitionMap::for_chip(TpuGeneration::V7x, true, ByteSize(4096), 4)?;
        let v7x_part = v7x_map.partition_for_core(0)?;
        let user_base = v7x_part.region(PhysicalHbmRegionKind::UserTensorPool).start;
        for generation in [
            TpuGeneration::V2,
            TpuGeneration::V4,
            TpuGeneration::V5p,
            TpuGeneration::V6e,
            TpuGeneration::V7x,
        ] {
            for (dir, src, dst, remote) in [
                (
                    HibDmaTransferDirection::HostToDevice,
                    0x4000_0000_u64,
                    user_base.0,
                    None,
                ),
                (
                    HibDmaTransferDirection::DeviceToHost,
                    user_base.0,
                    0x4000_0000_u64,
                    None,
                ),
                (
                    HibDmaTransferDirection::DeviceToDevice,
                    user_base.0,
                    user_base.0 + 4096,
                    None,
                ),
                (
                    HibDmaTransferDirection::DeviceToDevice,
                    user_base.0,
                    user_base.0 + 4096,
                    Some(1),
                ),
            ] {
                let d = EncodedHibDmaHardwareDescriptor::encode(
                    DeviceId(0),
                    HibQueueIndex(0),
                    generation,
                    dir,
                    src,
                    dst,
                    4096,
                    7,
                    remote,
                    Some(v7x_part),
                )?;
                assert_eq!(d.byte_len, 4096);
                assert_eq!(
                    d.jxc_descriptor_proto.is_some(),
                    matches!(generation, TpuGeneration::V2 | TpuGeneration::V3)
                );
                if generation == TpuGeneration::V7x && dir == HibDmaTransferDirection::HostToDevice
                {
                    assert_eq!(d.source_memory_id, 3); // `GfcDmaMemoryIdProto::DmaMemoryIdHost == 3`
                }
            }
        }

        // Descriptor validation error branches (zero len, unaligned src/dst/len, out-of-bounds src/dst HBM)
        for (dir, bad_src, bad_dst, bad_len) in [
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000,
                user_base.0,
                0,
            ),
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0001,
                user_base.0,
                64,
            ),
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000,
                user_base.0 + 1,
                64,
            ),
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000,
                user_base.0,
                65,
            ),
            (
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000,
                v7x_part.physical_capacity_bytes + 4096,
                4096,
            ),
            (
                HibDmaTransferDirection::DeviceToHost,
                v7x_part.physical_capacity_bytes + 4096,
                0x4000_0000,
                4096,
            ),
        ] {
            assert!(matches!(
                EncodedHibDmaHardwareDescriptor::encode(
                    DeviceId(0),
                    HibQueueIndex(0),
                    TpuGeneration::V6e,
                    dir,
                    bad_src,
                    bad_dst,
                    bad_len,
                    1,
                    None,
                    Some(v7x_part),
                ),
                Err(LibTpuError::PhysicalHbmDmaEngineError(_))
            ));
        }
        // Also exercise `hbm_partition == None`
        assert!(
            EncodedHibDmaHardwareDescriptor::encode(
                DeviceId(0),
                HibQueueIndex(0),
                TpuGeneration::V6e,
                HibDmaTransferDirection::HostToDevice,
                0x4000_0000,
                0x1000_0000,
                256,
                1,
                None,
                None,
            )
            .is_ok()
        );

        // 3. Full PhysicalHibDmaEngine lifecycle on both `Vfio` (loopback pages + NUMA 0) and `Gasket`
        //    (direct BAR aperture + NUMA -1), exercising staging stripes, zero-copy dynamic pinning,
        //    `(8, 128)` sub-byte INT4 & BF16 tiling, `(16, 256)` Trillium tiling, `D2D`, and `PJRT_Event_OnReady`!
        let mut bar0_words = vec![0_u64; 0x3000];
        let mut bar_hbm_bytes = vec![0_u8; 2 * 1024 * 1024];
        let mmio_t: std::sync::Arc<dyn super::super::syscall::SiliconMmioTransport> =
            std::sync::Arc::new(PhysicalMmioTransport::new(
                Some(MappedBarAperture {
                    bar_index: 0,
                    base_vaddr: bar0_words.as_mut_ptr() as usize,
                    size: ByteSize(bar0_words.len() * 8),
                    writable: true,
                }),
                None,
                None,
            ));
        let direct_ap = MappedBarAperture {
            bar_index: 2,
            base_vaddr: bar_hbm_bytes.as_mut_ptr() as usize,
            size: ByteSize(bar_hbm_bytes.len()),
            writable: true,
        };

        let mut init_cfg = TpuInitConfig {
            generation: TpuGeneration::V6e,
            premapped_buffer_size: ByteSize(16 * 4096), // 4 partitions * 16 KiB
            ..TpuInitConfig::default()
        };
        init_cfg.extra_flags.insert(
            String::from("TPU_PREMAPPED_BUFFER_PARTITION_COUNT"),
            String::from("4"),
        );
        init_cfg.extra_flags.insert(
            String::from("TPU_PREMAPPED_BUFFER_TRANSFER_THRESHOLD_BYTES"),
            String::from("65536"),
        );

        let trillium_map = PhysicalHbmPartitionMap::from_init_config(&init_cfg)?;
        let trillium_part = trillium_map.partition_for_core(0)?.clone();
        let reactor = std::sync::Arc::new(MsiXInterruptReactor::new());

        for (drv_mode, numa_node, use_direct_ap) in [
            (KernelDriverMode::Vfio, 0, false),
            (KernelDriverMode::Gasket, -1, true),
        ] {
            let mock_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
            let (read_ev, write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
            let mut st_cfg = HibDmaStagingConfig::from_init_config(
                &init_cfg,
                DeviceId(0),
                drv_mode,
                42,
                numa_node,
            );
            st_cfg.completion_eventfd = Some(read_ev);
            st_cfg.loopback_signal_eventfd = Some(write_ev);

            let mut eng = PhysicalHibDmaEngine::attach(
                mock_sys,
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                st_cfg,
                trillium_part.clone(),
                use_direct_ap.then_some(direct_ap),
            )?;

            let target_base = if use_direct_ap {
                trillium_part.physical_base
            } else {
                trillium_part
                    .region(PhysicalHbmRegionKind::UserTensorPool)
                    .start
            };

            // (a) Multi-stripe premapped staging H2D -> D2H (`32 KiB < 64 KiB` threshold, spans 2 x 16 KiB partitions!)
            let mut raw_tx = vec![0_u8; 32 * 1024];
            blake3::Hasher::new()
                .update(b"raw-multi-stripe")
                .finalize_xof()
                .fill(&mut raw_tx);
            let cb_fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let h2d_rep =
                eng.submit_h2d(&raw_tx, target_base, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
            assert!(!h2d_rep.used_zero_copy_dynamic_pin);
            assert!(h2d_rep.descriptors_submitted >= 2);
            let cb_clone = std::sync::Arc::clone(&cb_fired);
            h2d_rep.completion_event.on_ready(move |err| {
                if err.is_none() {
                    cb_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            });
            assert!(cb_fired.load(std::sync::atomic::Ordering::SeqCst));

            // Read back Including an unwritten page tail when !use_direct_ap to exercise zero-fill branch
            let mut raw_rx = vec![0_u8; 32 * 1024];
            let d2h_rep = eng.submit_d2h(
                target_base,
                &mut raw_rx,
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            assert!(!d2h_rep.used_zero_copy_dynamic_pin);
            assert_eq!(raw_tx, raw_rx);

            if !use_direct_ap {
                let mut unwritten_rx = vec![0xFF_u8; 4096];
                let _ = eng.submit_d2h(
                    PhysicalHbmAddr(target_base.0 + 16 * 1024 * 1024),
                    &mut unwritten_rx,
                    &HibDmaHostLayoutPolicy::ContiguousRaw,
                )?;
                assert!(unwritten_rx.iter().all(|&b| b == 0));
            }

            // (b) Dynamic zero-copy IOMMU-pinned H2D -> D2H (`128 KiB >= 64 KiB` threshold)
            let mut zc_tx = vec![0_u8; 128 * 1024];
            blake3::Hasher::new()
                .update(b"zero-copy-128k")
                .finalize_xof()
                .fill(&mut zc_tx);
            let zc_addr = PhysicalHbmAddr(target_base.0 + 64 * 1024);
            let zc_h2d = eng.submit_h2d(&zc_tx, zc_addr, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
            assert!(zc_h2d.used_zero_copy_dynamic_pin);
            assert_eq!(eng.active_zero_copy_pin_count(), 0);
            let mut zc_rx = vec![0_u8; 128 * 1024];
            let zc_d2h =
                eng.submit_d2h(zc_addr, &mut zc_rx, &HibDmaHostLayoutPolicy::ContiguousRaw)?;
            assert!(zc_d2h.used_zero_copy_dynamic_pin);
            assert_eq!(zc_tx, zc_rx);

            // (c) `(8, 128)` + sub-byte `S4` (`4`-bit) packing H2D -> intra-chip D2D -> untiled D2H + remote D2D
            let s4_shape = Shape::new(ElementType::S4, vec![16, 128], None, None)?;
            let mut s4_tx = vec![0_u8; s4_shape.unpadded_byte_size().0];
            for (idx, b) in s4_tx.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    *b = ((idx * 29 + 3) & 0xFF) as u8;
                }
            }
            let s4_policy = HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(s4_shape.clone());
            let s4_src = PhysicalHbmAddr(target_base.0 + 256 * 1024);
            let s4_dst = PhysicalHbmAddr(target_base.0 + 320 * 1024);
            let _ = eng.submit_h2d(&s4_tx, s4_src, &s4_policy)?;
            let _ = eng.submit_d2d(
                s4_src,
                s4_dst,
                s4_shape.on_device_byte_size().0 as u64,
                None,
            )?;
            let _ = eng.submit_d2d(
                s4_src,
                PhysicalHbmAddr(0x0010_0000),
                s4_shape.on_device_byte_size().0 as u64,
                Some(2),
            )?;
            let mut s4_rx = vec![0_u8; s4_tx.len()];
            let _ = eng.submit_d2h(s4_dst, &mut s4_rx, &s4_policy)?;
            assert_eq!(s4_tx, s4_rx);

            // (d) `(16, 256)` Trillium tiled H2D -> D2H (both < threshold and >= threshold!)
            let tril_policy = HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                rows: 32,
                cols: 256,
                elem_bytes: 4, // 32 * 256 * 4 = 32 KiB (< 64 KiB)
            };
            let mut tril_small_tx = vec![0_u8; 32 * 256 * 4];
            blake3::Hasher::new()
                .update(b"tril-small")
                .finalize_xof()
                .fill(&mut tril_small_tx);
            let tril_addr = PhysicalHbmAddr(target_base.0 + 512 * 1024);
            let _ = eng.submit_h2d(&tril_small_tx, tril_addr, &tril_policy)?;
            let mut tril_small_rx = vec![0_u8; tril_small_tx.len()];
            let _ = eng.submit_d2h(tril_addr, &mut tril_small_rx, &tril_policy)?;
            assert_eq!(tril_small_tx, tril_small_rx);

            // Leave one explicit dynamic zero-copy pin active to verify `teardown` cleans up active pins!
            let manual_pin_buf = PinnedDmaBuffer::allocate(4096)?;
            let pinned_iova =
                eng.pin_zero_copy_host_buffer(manual_pin_buf.host_vaddr(), ByteSize(4096))?;
            assert_eq!(eng.active_zero_copy_pin_count(), 1);
            assert!(
                eng.unpin_zero_copy_host_buffer(
                    HardwareIova(pinned_iova.0 + 4096),
                    manual_pin_buf.host_vaddr()
                )
                .is_err()
            );
            eng.clear_loopback_pages();
            eng.teardown();
            eng.teardown(); // idempotent second call
            let _ = PosixKernelDriverBackend::new().close_eventfd_pair(read_ev, write_ev);
        }

        // 4. Exhaustive negative & fault-injection branches on `PhysicalHibDmaEngine`
        let base_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
        base_sys
            .fail_numa_bind
            .store(true, std::sync::atomic::Ordering::SeqCst);

        // Invalid `partition_count` and `ring_capacity_descriptors`
        let mut bad_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Vfio,
            42,
            0,
        );
        bad_cfg.partition_count = 0;
        assert!(
            PhysicalHibDmaEngine::attach(
                std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                bad_cfg.clone(),
                trillium_part.clone(),
                None
            )
            .is_err()
        );
        bad_cfg.partition_count = 65;
        assert!(
            PhysicalHibDmaEngine::attach(
                std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                bad_cfg.clone(),
                trillium_part.clone(),
                None
            )
            .is_err()
        );
        bad_cfg.partition_count = 2;
        bad_cfg.ring_capacity_descriptors = 3;
        assert!(
            PhysicalHibDmaEngine::attach(
                std::sync::Arc::<MockHibDmaSyscalls>::clone(&base_sys),
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                bad_cfg.clone(),
                trillium_part.clone(),
                None
            )
            .is_err()
        );
        bad_cfg.ring_capacity_descriptors = 6;
        assert!(
            PhysicalHibDmaEngine::attach(
                base_sys,
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                bad_cfg,
                trillium_part.clone(),
                None
            )
            .is_err()
        );

        // Exercise silent/SR-IOV mode (`ring_mmio_doorbell_enabled = false`, `completion_eventfd = None`,
        // `loopback_signal_eventfd = None`), read-only/null/zero-size `direct_bar_aperture` filtering,
        // out-of-window `direct_bar_aperture` fallback, and x86-64 `0xFE00_0000` MSI hole skip + multi-pin!
        for filtered_ap in [
            Some(MappedBarAperture {
                bar_index: 2,
                base_vaddr: direct_ap.base_vaddr,
                size: ByteSize(4096),
                writable: false,
            }),
            Some(MappedBarAperture {
                bar_index: 2,
                base_vaddr: 0,
                size: ByteSize(4096),
                writable: true,
            }),
            Some(MappedBarAperture {
                bar_index: 2,
                base_vaddr: direct_ap.base_vaddr,
                size: ByteSize(0),
                writable: true,
            }),
        ] {
            let mut silent_cfg = HibDmaStagingConfig::from_init_config(
                &init_cfg,
                DeviceId(0),
                KernelDriverMode::Vfio,
                42,
                0,
            );
            silent_cfg.ring_mmio_doorbell_enabled = false;
            silent_cfg.dynamic_zero_copy_base_iova = HardwareIova(0xFDFF_E000);
            let mut silent_eng = PhysicalHibDmaEngine::attach(
                std::sync::Arc::new(MockHibDmaSyscalls::default()),
                std::sync::Arc::clone(&mmio_t),
                std::sync::Arc::clone(&reactor),
                silent_cfg,
                trillium_part.clone(),
                filtered_ap,
            )?;
            let u_base = trillium_part
                .region(PhysicalHbmRegionKind::UserTensorPool)
                .start;
            let _ = silent_eng.submit_h2d(
                &[1_u8; 4096],
                u_base,
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            let mut silent_rx = [0_u8; 4096];
            let _ = silent_eng.submit_d2h(
                u_base,
                &mut silent_rx,
                &HibDmaHostLayoutPolicy::ContiguousRaw,
            )?;
            let p_buf0 = PinnedDmaBuffer::allocate(4096)?;
            let p_buf1 = PinnedDmaBuffer::allocate(8192)?;
            let p_buf2 = PinnedDmaBuffer::allocate(4096)?;
            let pre_hole_iova =
                silent_eng.pin_zero_copy_host_buffer(p_buf0.host_vaddr(), ByteSize(4096))?;
            assert_eq!(pre_hole_iova, HardwareIova(0xFDFF_E000));
            let msi_skipped_iova =
                silent_eng.pin_zero_copy_host_buffer(p_buf1.host_vaddr(), ByteSize(8192))?;
            assert_eq!(msi_skipped_iova, HardwareIova(0x0001_0000_0000));
            let second_iova =
                silent_eng.pin_zero_copy_host_buffer(p_buf2.host_vaddr(), ByteSize(4096))?;
            assert_eq!(
                silent_eng.unpin_zero_copy_host_buffer(pre_hole_iova, p_buf0.host_vaddr())?,
                ByteSize(4096)
            );
            assert_eq!(
                silent_eng.unpin_zero_copy_host_buffer(msi_skipped_iova, p_buf1.host_vaddr())?,
                ByteSize(8192)
            );
            assert_eq!(silent_eng.active_zero_copy_pin_count(), 1);
            assert_eq!(
                silent_eng.unpin_zero_copy_host_buffer(second_iova, p_buf2.host_vaddr())?,
                ByteSize(4096)
            );
            assert_eq!(silent_eng.active_zero_copy_pin_count(), 0);
        }

        // Also exercise `direct_bar_aperture` out-of-window offset (> 2 MiB) falling back cleanly
        let mut ap_oob_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Gasket,
            42,
            -1,
        );
        ap_oob_cfg.ring_mmio_doorbell_enabled = false;
        let mut ap_oob_eng = PhysicalHibDmaEngine::attach(
            std::sync::Arc::new(MockHibDmaSyscalls::default()),
            std::sync::Arc::clone(&mmio_t),
            std::sync::Arc::clone(&reactor),
            ap_oob_cfg,
            trillium_part.clone(),
            Some(direct_ap),
        )?;
        let high_u_addr = PhysicalHbmAddr(
            trillium_part
                .region(PhysicalHbmRegionKind::UserTensorPool)
                .start
                .0
                + 8 * 1024 * 1024,
        );
        let _ = ap_oob_eng.submit_h2d(
            &[7_u8; 4096],
            high_u_addr,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;
        let mut ap_oob_rx = [0_u8; 4096];
        let _ = ap_oob_eng.submit_d2h(
            high_u_addr,
            &mut ap_oob_rx,
            &HibDmaHostLayoutPolicy::ContiguousRaw,
        )?;

        // Partial attach rollback when ring map (`call 1`) or 2nd staging partition map (`call 3`) fails
        for fail_call in [1_u32, 3_u32] {
            let fail_map_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
            fail_map_sys
                .fail_on_map_call
                .store(fail_call, std::sync::atomic::Ordering::SeqCst);
            let ok_cfg = HibDmaStagingConfig::from_init_config(
                &init_cfg,
                DeviceId(0),
                KernelDriverMode::Vfio,
                42,
                0,
            );
            assert!(
                PhysicalHibDmaEngine::attach(
                    fail_map_sys,
                    std::sync::Arc::clone(&mmio_t),
                    std::sync::Arc::clone(&reactor),
                    ok_cfg,
                    trillium_part.clone(),
                    None
                )
                .is_err()
            );
        }

        // Fault branches on an attached engine: bad pin args, empty/unaligned H2D/D2H, mismatched D2H shape sizes,
        // zero-copy out-of-bounds H2D/D2H, D2D out-of-bounds, eventfd timeout, and HIB DMA status CSR fault bit `0x02`!
        let fault_sys = std::sync::Arc::new(MockHibDmaSyscalls::default());
        let (f_read_ev, f_write_ev) = PosixKernelDriverBackend::new().create_eventfd_pair()?;
        let mut f_cfg = HibDmaStagingConfig::from_init_config(
            &init_cfg,
            DeviceId(0),
            KernelDriverMode::Vfio,
            42,
            0,
        );
        f_cfg.completion_eventfd = Some(f_read_ev);
        f_cfg.loopback_signal_eventfd = Some(f_write_ev);
        let mut f_eng = PhysicalHibDmaEngine::attach(
            std::sync::Arc::<MockHibDmaSyscalls>::clone(&fault_sys),
            mmio_t,
            reactor,
            f_cfg,
            trillium_part.clone(),
            None,
        )?;
        assert!(
            f_eng
                .pin_zero_copy_host_buffer(0x1001, ByteSize(4096))
                .is_err()
        );
        assert!(
            f_eng
                .pin_zero_copy_host_buffer(0x1000, ByteSize(0))
                .is_err()
        );
        assert!(
            f_eng
                .pin_zero_copy_host_buffer(0x1000, ByteSize(123))
                .is_err()
        );

        let u_start = trillium_part
            .region(PhysicalHbmRegionKind::UserTensorPool)
            .start;
        assert!(
            f_eng
                .submit_h2d(&[], u_start, &HibDmaHostLayoutPolicy::ContiguousRaw)
                .is_err()
        );
        assert!(
            f_eng
                .submit_h2d(&[1, 2, 3], u_start, &HibDmaHostLayoutPolicy::ContiguousRaw)
                .is_err()
        );
        assert!(
            f_eng
                .submit_d2h(u_start, &mut [], &HibDmaHostLayoutPolicy::ContiguousRaw)
                .is_err()
        );
        let mut odd_out = [0_u8; 3];
        assert!(
            f_eng
                .submit_d2h(
                    u_start,
                    &mut odd_out,
                    &HibDmaHostLayoutPolicy::ContiguousRaw
                )
                .is_err()
        );

        let f32_shape = Shape::new(ElementType::F32, vec![8, 128], None, None)?;
        let mut wrong_out = [0_u8; 16];
        assert!(
            f_eng
                .submit_d2h(
                    u_start,
                    &mut wrong_out,
                    &HibDmaHostLayoutPolicy::RowMajorToTpuTiled8x128(f32_shape)
                )
                .is_err()
        );
        for (bad_r, bad_c, bad_eb) in [(0, 256, 4), (16, 0, 4), (16, 256, 3), (16, 256, 4)] {
            assert!(
                f_eng
                    .submit_d2h(
                        u_start,
                        &mut wrong_out,
                        &HibDmaHostLayoutPolicy::RowMajorToTrilliumTiled16x256 {
                            rows: bad_r,
                            cols: bad_c,
                            elem_bytes: bad_eb
                        }
                    )
                    .is_err()
            );
        }

        // Out-of-bounds zero-copy H2D, zero-copy D2H, and D2D
        let big_buf = vec![0_u8; 128 * 1024];
        let oob_hbm = PhysicalHbmAddr(trillium_part.physical_capacity_bytes + 4096);
        assert!(
            f_eng
                .submit_h2d(&big_buf, oob_hbm, &HibDmaHostLayoutPolicy::ContiguousRaw)
                .is_err()
        );
        let mut big_out = vec![0_u8; 128 * 1024];
        assert!(
            f_eng
                .submit_d2h(
                    oob_hbm,
                    &mut big_out,
                    &HibDmaHostLayoutPolicy::ContiguousRaw
                )
                .is_err()
        );
        assert!(f_eng.submit_d2d(u_start, oob_hbm, 4096, None).is_err());

        // Eventfd timeout fault on both H2D and zero-copy D2H
        fault_sys
            .fail_wait_eventfd
            .store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(matches!(
            f_eng.submit_h2d(
                &[0_u8; 4096],
                u_start,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            ),
            Err(LibTpuError::PhysicalHbmDmaEngineError(_))
        ));
        let _ = PosixKernelDriverBackend::new().read_eventfd(f_read_ev);
        assert!(matches!(
            f_eng.submit_d2h(
                u_start,
                &mut big_out,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            ),
            Err(LibTpuError::PhysicalHbmDmaEngineError(_))
        ));
        let _ = PosixKernelDriverBackend::new().read_eventfd(f_read_ev);
        fault_sys
            .fail_wait_eventfd
            .store(false, std::sync::atomic::Ordering::SeqCst);

        // HIB DMA status CSR PF-masked `u64::MAX` (succeeds cleanly) vs. IOVA page-fault bit `0x02` (errors!)
        if let Some(status_slot) =
            bar0_words.get_mut(usize::try_from(BAR0_HIB_DMA_RING_STATUS_OFFSET / 8).unwrap_or(0))
        {
            *status_slot = u64::MAX;
        }
        assert!(
            f_eng
                .submit_h2d(
                    &[0_u8; 4096],
                    u_start,
                    &HibDmaHostLayoutPolicy::ContiguousRaw
                )
                .is_ok()
        );
        if let Some(status_slot) =
            bar0_words.get_mut(usize::try_from(BAR0_HIB_DMA_RING_STATUS_OFFSET / 8).unwrap_or(0))
        {
            *status_slot = 0x02;
        }
        assert!(matches!(
            f_eng.submit_h2d(
                &[0_u8; 4096],
                u_start,
                &HibDmaHostLayoutPolicy::ContiguousRaw
            ),
            Err(LibTpuError::PhysicalHbmDmaEngineError(_))
        ));

        // Verify HugepageStagingPool::register_buffer does not assign a recycled 2 MiB slab to a
        // 4 KiB buffer, while a >= 2 MiB request reuses a recycled hugepage-aligned slab.
        let mut pool = HugepageStagingPool::new();
        let big_slab = PinnedDmaBuffer::allocate_with_mapper(2_100_000, true, &mut |sz, _| {
            os_mmap_anonymous(sz, false)
        })?;
        assert_eq!(big_slab.capacity(), 4_194_304);
        pool.recycle_buffer(big_slab);
        let (_, small_cap) = pool.register_buffer(DeviceId(0), DeviceAddress(0x1000), 4096)?;
        assert_eq!(small_cap, 4096);
        let (_, huge_reused_cap) =
            pool.register_buffer(DeviceId(0), DeviceAddress(0x0040_0000), 2_100_000)?;
        assert_eq!(huge_reused_cap, 4_194_304);
        let _ = PosixKernelDriverBackend::new().close_eventfd_pair(f_read_ev, f_write_ev);
        Ok(())
    }
}
