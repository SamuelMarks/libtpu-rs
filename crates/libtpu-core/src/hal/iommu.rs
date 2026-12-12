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
    PosixKernelDriverBackend, SyscallProvider, VFIO_CHECK_EXTENSION, VFIO_DEVICE_GET_INFO,
    VFIO_DEVICE_GET_IRQ_INFO, VFIO_DEVICE_GET_REGION_INFO, VFIO_DEVICE_RESET,
    VFIO_DEVICE_SET_IRQS_IOCTL, VFIO_GET_API_VERSION, VFIO_GROUP_GET_DEVICE_FD,
    VFIO_GROUP_GET_STATUS, VFIO_GROUP_SET_CONTAINER, VFIO_IOMMU_MAP_DMA_IOCTL,
    VFIO_IOMMU_UNMAP_DMA_IOCTL, VFIO_SET_IOMMU, VfioDmaMapIoctl, VfioDmaUnmapIoctl,
    VfioIrqSetIoctl, VfioRegionInfoIoctl,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{
    Bar2PinnedApertureOffset, ByteSize, DeviceAddress, DeviceId, DmaBufFd,
    DmaBufPeerAttachmentFlags, FileDescriptor, IoUringFixedBufferSlot, NumaMemoryPolicyKind,
    NumaNodeMask, NvmeDirectBlockOffset, PcieP2pDistanceClass, VfioDmaMapFlags,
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
    let _ = staging_pool.register_buffer_numa_bound(
        req.device_id,
        slot_even_iova,
        stripe_cap,
        req.numa_node,
        syscalls,
    )?;
    let _ = staging_pool.register_buffer_numa_bound(
        req.device_id,
        slot_odd_iova,
        stripe_cap,
        req.numa_node,
        syscalls,
    )?;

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
}
