//! [`BuddySlabHbmAllocator`], [`PinnedDmaBuffer`], and [`HugepageStagingPool`].
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Minimum buddy page size in bytes (`4096` B / `4 KiB`).
pub const BUDDY_MIN_PAGE_BYTES: u64 = 4096;

/// Sub-page slab size classes (`256`, `512`, `1024`, `2048` bytes).
pub(super) const SLAB_CLASSES: [u64; 4] = [256, 512, 1024, 2048];

/// Active allocation metadata inside [`BuddySlabHbmAllocator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BuddySlabAllocRecord {
    /// Requested user byte size.
    pub(super) requested_bytes: u64,
    /// Backing power-of-two block size (`256..=capacity`).
    pub(super) block_bytes: u64,
    /// Buddy order (`None` when allocated from a sub-page slab cache).
    pub(super) buddy_order: Option<u8>,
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
    pub(super) max_order: u8,
    /// Per-order sorted set of free block start addresses (`order -> BTreeSet<u64>`).
    pub(super) free_orders: Vec<BTreeSet<u64>>,
    /// Sub-page slab free lists for `[256, 512, 1024, 2048]` byte slots.
    pub(super) slab_free_slots: [BTreeSet<u64>; 4],
    /// Map of active allocation start addresses to [`BuddySlabAllocRecord`].
    pub(super) active_allocs: BTreeMap<u64, BuddySlabAllocRecord>,
    /// Current bytes in use across active allocations.
    pub(super) bytes_in_use: u64,
    /// Peak bytes simultaneously in use since creation or last [`Self::clear_peak_stats`].
    pub(super) peak_bytes_in_use: u64,
    /// Cumulative number of successful allocations.
    pub(super) total_num_allocs: u64,
    /// Maximum number of freed `4 KiB` (`order == 0`) blocks held in `order0_quarantine` before
    /// returning to `free_orders` (`0` disables quarantine).
    pub(super) order0_quarantine_depth: usize,
    /// Bounded FIFO quarantine of recently freed `4 KiB` page addresses preventing immediate
    /// cross-thread `BTreeSet::pop_first` reuse on shared physical silicon HALs.
    pub(super) order0_quarantine: std::collections::VecDeque<u64>,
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
    pub(super) fn alloc_buddy_order(&mut self, target_order: u8) -> Option<u64> {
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
    pub(super) fn free_buddy_order(&mut self, mut addr: u64, mut order: u8) {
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
    pub(super) vaddr: usize,
    /// Mapped byte capacity (page-aligned).
    pub(super) mapped_len: usize,
    /// Whether the kernel granted a real `2 MiB` `MAP_HUGETLB` mapping.
    pub is_hugetlb: bool,
}

/// Sentinel pointer (`usize::MAX as *mut c_void`, matching POSIX `MAP_FAILED`) returned when
/// anonymous host DMA mapping fails.
pub(crate) const DMA_MAP_FAILED: *mut std::ffi::c_void = usize::MAX as *mut std::ffi::c_void;

/// Platform `MAP_HUGETLB` flag (`libc::MAP_HUGETLB` on Linux, `0` on non-Linux POSIX).
#[cfg(target_os = "linux")]
pub(super) const PLATFORM_MAP_HUGETLB_FLAG: libc::c_int = libc::MAP_HUGETLB;

/// Platform `MAP_HUGETLB` flag (`0` on non-Linux POSIX).
#[cfg(all(unix, not(target_os = "linux")))]
pub(super) const PLATFORM_MAP_HUGETLB_FLAG: libc::c_int = 0;

/// Advises the Linux kernel to back the `4096`-byte page-aligned interior of `[ptr, ptr + size_bytes)` with `2 MiB` transparent hugepages (`MADV_HUGEPAGE`),
///
/// allowing worker threads to fault `2 MiB` PMDs concurrently across NUMA/CCX memory channels.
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

    /// Allocates a [`PinnedDmaBuffer`] using an injectable `mapper(size_bytes, request_hugetlb)` trait object for deterministic testing of hugepage grant, fallback,
    ///
    /// and `MAP_FAILED` paths.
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
pub(super) const MAX_RECYCLED_BUFFERS_PER_CLASS: usize = 16;

/// Byte threshold (`64 MiB`) above which recycled [`PinnedDmaBuffer`] slabs use [`MAX_RECYCLED_LARGE_SLABS_PER_CLASS`].
pub(super) const LARGE_STAGING_SLAB_THRESHOLD_BYTES: usize = 67_108_864;

/// Maximum number of `>= 64 MiB` hugepage staging slabs retained per capacity class in [`HugepageStagingPool`].
pub(super) const MAX_RECYCLED_LARGE_SLABS_PER_CLASS: usize = 4;

/// Pool of host-pinned page-aligned DMA staging buffers keyed by `(DeviceId, DeviceAddress)` (`HugepageStagingPool`).
#[derive(Debug, Default)]
pub struct HugepageStagingPool {
    /// Active pinned host buffers keyed by `(device_id, device_iova)`.
    pub(super) buffers: BTreeMap<(DeviceId, DeviceAddress), PinnedDmaBuffer>,
    /// Recycled page-aligned pinned host buffers keyed by `mapped_len` byte capacity.
    pub(super) recycled: BTreeMap<usize, Vec<PinnedDmaBuffer>>,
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

    /// Returns a previously unmapped [`PinnedDmaBuffer`] to the pool's capacity-keyed freelist (retaining up to `16` buffers for `< 64 MiB` classes and `4` slabs for
    ///
    /// `>= 64 MiB` classes).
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

    /// Removes and returns the owned [`PinnedDmaBuffer`] at `(device_id, iova)` without `munmap`-ing it until the caller drops the returned buffer (allowing kernel IOMMU unmap
    ///
    /// ioctls to run first).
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

    /// Drains and returns all currently active `(DeviceId, DeviceAddress, PinnedDmaBuffer)` mappings so teardown can issue `GASKET_IOCTL_UNMAP_BUFFER` /
    ///
    /// `VFIO_IOMMU_UNMAP_DMA_IOCTL` before `munmap`.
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

    /// Stages `src` into `(device_id, alloc_base)` at `offset_in_alloc` using the specified [`Bar2WriteCombineMode`] (`TemporalCached` or 64-byte non-temporal SIMD
    ///
    /// write-combining `NonTemporalSimdStream64B`), returning the destination host virtual address.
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
                vm::copy_bytes_parallel_fast(src, dst);
            }
            Bar2WriteCombineMode::NonTemporalSimdStream64B => {
                let isa = SimdIsaLevel::detect_host();
                let _ = emulator::simd_microkernels::non_temporal_bar2_stream_copy(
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
        vm::copy_bytes_parallel_fast(src, dst);
        Ok(())
    }

    /// Allocates (or reuses) a [`PinnedDmaBuffer`] for `(device_id, iova)` and binds its host pages to `numa_node` via [`SyscallProvider::bind_numa_memory_node`] when
    ///
    /// `numa_node >= 0`, eliminating cross-socket UPI / Infinity-Fabric staging traffic on dual-socket `v5p-8` / `v4-8` hosts.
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
