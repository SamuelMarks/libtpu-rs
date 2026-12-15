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
    Bar2PinnedApertureOffset, ByteSize, CheckpointShardPlacementSpec, CheckpointTensorByteSpan,
    DeviceAddress, DeviceId, DmaBufFd, DmaBufPeerAttachmentFlags, ElementType, FileDescriptor,
    IoUringFixedBufferSlot, IoUringPollMode, IoUringQueueDepth, NumaMemoryPolicyKind, NumaNodeMask,
    NvmeDirectBlockOffset, PcieP2pDistanceClass, SafetensorsHeaderByteLen, Shape, VfioDmaMapFlags,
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
        }
    }

    /// Allocates a buddy block of `target_order` (`4096 << target_order` bytes), splitting higher orders as needed.
    ///
    /// # Arguments
    ///
    /// * `target_order` - Desired buddy order (`0..=self.max_order`).
    fn alloc_buddy_order(&mut self, target_order: u8) -> Option<u64> {
        let found_ord = (target_order..=self.max_order).find(|&ord| {
            self.free_orders
                .get(usize::from(ord))
                .is_some_and(|s| !s.is_empty())
        })?;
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
            self.free_buddy_order(address.0, ord);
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
            .or_else(|| self.recycled.get_mut(&huge_aligned).and_then(Vec::pop));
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
        crate::hal::vm::copy_bytes_parallel_fast(src, dst);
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
        let _ = staging_pool.write_staging(req.device_id, ring_iova, 0, read_slice)?;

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
}
