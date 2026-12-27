//! Recycled hugepage HBM slab pool, [`PeriodicHbmSlab`], and [`SparseHbmStore`].
#![allow(clippy::redundant_pub_crate)]

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Reserved HBM physical base address for relocated `TensorCore` binary `IMEM` bitstreams (`8 MiB`).
pub const HBM_IMEM_TENSORCORE_BASE: u64 = 0x0080_0000;

/// Reserved HBM physical base address for constant/attribute `CMEM` `.rodata` descriptors (`10 MiB`).
pub const HBM_CMEM_RODATA_BASE: u64 = 0x00A0_0000;

/// Reserved HBM physical base address for relocated `SparseCore` V2/V3 binary bitstreams (`12 MiB`).
pub const HBM_IMEM_SPARSECORE_BASE: u64 = 0x00C0_0000;

/// Reserved HBM physical base address for hardware performance counter & `XPlane` trace ring (`14 MiB`).
pub const HBM_XPLANE_TRACE_RING_BASE: u64 = 0x00E0_0000;

/// Hardware `4 KiB` page shift for [`SparseHbmStore`].
pub const HBM_PAGE_SHIFT: u32 = 12;

/// Hardware `4 KiB` page byte size (`4096` B).
pub const HBM_PAGE_BYTES: usize = 4096;

/// Minimum contiguous byte threshold (`64 KiB` / `16` pages) stored as a multi-page slab arena in [`SparseHbmStore`].
pub const HBM_SLAB_MIN_BYTES: usize = 65_536;

/// Minimum slab capacity (`2 MiB`) recycled in the bounded hugepage HBM slab pool.
pub const LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES: usize = 2_097_152;

/// Maximum number of `>= 2 MiB` pre-faulted hugepage HBM slabs retained across temporary tensor lifetimes.
pub(super) const MAX_RECYCLED_LARGE_HBM_SLABS: usize = 32;

/// Bounded LRU pool of recycled `>= 64 MiB` `Vec<u8>` HBM slabs.
pub(super) static RECYCLED_LARGE_HBM_SLABS: OnceLock<Mutex<Vec<Vec<u8>>>> = OnceLock::new();

std::thread_local! {
    /// Zero-lock thread-local 4-slot recycler for `64 KiB..2 MiB` output `Vec<u8>` slabs.
    pub(super) static TLS_MEDIUM_HBM_SLABS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Returns a reference to the process-wide recycled `>= 64 MiB` HBM slab pool.
pub(super) fn recycled_large_slab_pool() -> &'static Mutex<Vec<Vec<u8>>> {
    RECYCLED_LARGE_HBM_SLABS
        .get_or_init(|| Mutex::new(Vec::with_capacity(MAX_RECYCLED_LARGE_HBM_SLABS)))
}

pub use libtpu_hal::slab_tokens::{
    HBM_TOKEN_MIN_BYTES, current_immutable_slab_epoch, lookup_immutable_hbm_slab_token,
    refresh_slab_token, remove_slab_token, remove_slab_token_addr_len,
};

/// Zero-fills `dst` in parallel `2 MiB` stripes across [`super::tiled_gemm::global_gemm_worker_pool`] whenever `dst.len() >= 16_777_216`,
///
/// or inline via `slice::fill(0)` for smaller slices.
///
/// # Arguments
///
/// * `dst` - Mutable byte slice to zero-initialize.
pub(super) fn zero_fill_bytes_parallel_fast(dst: &mut [u8]) {
    let n = dst.len();
    if n >= 16_777_216 {
        let base_addr = dst.as_mut_ptr() as usize;
        active_gemm_worker_pool().execute_parallel_items(n, 2_097_152, |start, cnt| {
            let len = cnt.min(n.saturating_sub(start));
            // SAFETY: Each `(start, len)` stripe is strictly disjoint inside `[0..n)` of `dst`.
            unsafe {
                std::ptr::write_bytes((base_addr as *mut u8).add(start), 0, len);
            }
        });
    } else {
        dst.fill(0);
    }
}

/// Acquires a `Vec<u8>` of exact length `byte_len` whose contents will be completely overwritten
/// by the caller, reusing a pre-faulted hugepage slab when `byte_len >= 64 MiB`.
///
/// # Arguments
///
/// * `byte_len` - Exact output buffer byte length required.
#[must_use]
pub fn take_large_hbm_slab_for_overwrite(byte_len: usize) -> Vec<u8> {
    if (HBM_SLAB_MIN_BYTES..LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES).contains(&byte_len)
        && let Some(mut v) = TLS_MEDIUM_HBM_SLABS.with(|cell| {
            let mut list = cell.borrow_mut();
            list.iter()
                .position(|s| {
                    s.capacity() >= byte_len && s.capacity() <= byte_len.saturating_mul(2)
                })
                .map(|idx| list.swap_remove(idx))
        })
    {
        let prev_len = v.len();
        if prev_len >= byte_len {
            v.truncate(byte_len);
        } else {
            v.resize(byte_len, 0_u8);
        }
        return v;
    }
    if byte_len >= LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES {
        let (reused, remaining_slabs) = {
            let mut guard = recycled_large_slab_pool().lock();
            let item = guard
                .iter()
                .position(|v| {
                    v.capacity() >= byte_len && v.capacity() <= byte_len.saturating_mul(2)
                })
                .map(|idx| guard.swap_remove(idx));
            let rem = u16::try_from(guard.len()).unwrap_or(0);
            drop(guard);
            (item, rem)
        };
        if let Some(mut v) = reused {
            let prev_len = v.len();
            if prev_len >= byte_len {
                v.truncate(byte_len);
            } else {
                let grow = byte_len - prev_len;
                // SAFETY: `v.capacity() >= byte_len`, so `[prev_len .. byte_len)` is valid allocated
                // memory inside `v`'s slab capacity, initialized to `0_u8` before `set_len(byte_len)`.
                unsafe {
                    let tail = std::slice::from_raw_parts_mut(v.as_mut_ptr().add(prev_len), grow);
                    zero_fill_bytes_parallel_fast(tail);
                    v.set_len(byte_len);
                }
            }
            global_shared_runtime_state().record_hugepage_h2d_staging(
                remaining_slabs.saturating_add(1),
                u64::try_from(byte_len).unwrap_or(0),
            );
            return v;
        }
    }
    if byte_len >= 16_777_216 {
        let mut fresh: Vec<u8> = Vec::with_capacity(byte_len);
        iommu::advise_transparent_hugepages(
            fresh.as_mut_ptr().cast::<std::ffi::c_void>(),
            fresh.capacity(),
        );
        let base_addr = fresh.as_mut_ptr() as usize;
        active_gemm_worker_pool().execute_parallel_items(byte_len, 2_097_152, |start, cnt| {
            let len = cnt.min(byte_len.saturating_sub(start));
            // SAFETY: Each `(start, len)` stripe initializes disjoint `[start .. start + len)` bytes
            // inside `fresh`'s allocated capacity (`>= byte_len`).
            unsafe {
                std::ptr::write_bytes((base_addr as *mut u8).add(start), 0, len);
            }
        });
        // SAFETY: Every byte in `[0 .. byte_len)` was initialized to `0_u8` across the worker stripes above.
        unsafe {
            fresh.set_len(byte_len);
        }
        global_shared_runtime_state()
            .record_hugepage_h2d_staging(1, u64::try_from(byte_len).unwrap_or(0));
        return fresh;
    }
    let mut fresh = vec![0_u8; byte_len];
    if byte_len >= 2_105_344 {
        iommu::advise_transparent_hugepages(
            fresh.as_mut_ptr().cast::<std::ffi::c_void>(),
            fresh.capacity(),
        );
    }
    fresh
}

/// Allocates or recycles an uninitialized `Vec<u8>` slab (`len() == 0`, `capacity() >= byte_len`).
///
/// Reuses `MADV_HUGEPAGE`-advised slabs from the bounded `>= 64 MiB` pool without redundant
/// pre-zeroing for kernels (such as `Iota`) that overwrite `[0 .. byte_len)` prior to `set_len`.
///
/// # Arguments
///
/// * `byte_len` - Required capacity in bytes.
#[must_use]
pub fn take_uninit_large_hbm_slab_capacity(byte_len: usize) -> Vec<u8> {
    if (HBM_SLAB_MIN_BYTES..LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES).contains(&byte_len)
        && let Some(mut v) = TLS_MEDIUM_HBM_SLABS.with(|cell| {
            let mut list = cell.borrow_mut();
            list.iter()
                .position(|s| {
                    s.capacity() >= byte_len && s.capacity() <= byte_len.saturating_mul(2)
                })
                .map(|idx| list.swap_remove(idx))
        })
    {
        v.clear();
        return v;
    }
    if byte_len >= LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES {
        let (reused, remaining_slabs) = {
            let mut guard = recycled_large_slab_pool().lock();
            let item = guard
                .iter()
                .position(|v| {
                    v.capacity() >= byte_len && v.capacity() <= byte_len.saturating_mul(2)
                })
                .map(|idx| guard.swap_remove(idx));
            let rem = u16::try_from(guard.len()).unwrap_or(0);
            drop(guard);
            (item, rem)
        };
        if let Some(mut v) = reused {
            v.clear();
            global_shared_runtime_state().record_hugepage_h2d_staging(
                remaining_slabs.saturating_add(1),
                u64::try_from(byte_len).unwrap_or(0),
            );
            return v;
        }
    }
    let mut fresh: Vec<u8> = Vec::with_capacity(byte_len);
    if byte_len >= 2_105_344 {
        iommu::advise_transparent_hugepages(
            fresh.as_mut_ptr().cast::<std::ffi::c_void>(),
            fresh.capacity(),
        );
    }
    if byte_len >= 16_777_216 {
        global_shared_runtime_state()
            .record_hugepage_h2d_staging(1, u64::try_from(byte_len).unwrap_or(0));
    }
    fresh
}

/// Copies `src` directly into an uninitialized [`take_uninit_large_hbm_slab_capacity`] slab.
///
/// Avoids pre-zeroing `src.len()` bytes first and overlaps stripe `k + 1` host read pre-faulting
/// with stripe `k` parallel hugepage writes for `>= 16 MiB` payloads.
///
/// # Arguments
///
/// * `src` - Contiguous source byte slice.
#[must_use]
pub fn copy_slice_to_uninit_large_hbm_slab(src: &[u8]) -> Vec<u8> {
    let byte_len = src.len();
    if byte_len == 0 {
        return Vec::new();
    }
    let mut out = take_uninit_large_hbm_slab_capacity(byte_len);
    let out_addr = out.as_mut_ptr() as usize;
    if byte_len >= 16_777_216 {
        active_gemm_worker_pool().execute_parallel_items(byte_len, 2_097_152, |start, cnt| {
            let len = cnt.min(byte_len.saturating_sub(start));
            let next_start = start.saturating_add(len);
            let next_end = next_start.saturating_add(2_097_152).min(byte_len);
            if next_start < next_end {
                let next_slice = src.get(next_start..next_end).unwrap_or(&[]);
                let _ = VfioBar2ApertureRegistry::prefault_next_host_stripe(next_slice);
            }
            let src_sub = src.get(start..start + len).unwrap_or(&[]);
            // SAFETY: Each `(start, len)` worker stripe writes a strictly disjoint
            // `[start .. start + len)` range inside `out`'s allocated capacity (`>= byte_len`).
            let dst_sub =
                unsafe { std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len) };
            simd_microkernels::stream_copy_bytes_chunk_with_isa(
                src_sub,
                dst_sub,
                SimdIsaLevel::detect_host(),
            );
        });
    } else {
        // SAFETY: `out.capacity() >= byte_len` and `src` has `byte_len` readable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), out_addr as *mut u8, byte_len);
        }
    }
    // SAFETY: Every byte in `[0 .. byte_len)` was initialized from `src` above.
    unsafe {
        out.set_len(byte_len);
    }
    out
}

/// Returns a freed `>= 64 MiB` `Vec<u8>` HBM slab to the bounded hugepage slab recycler.
///
/// # Arguments
///
/// * `slab` - Owned byte vector being released from [`SparseHbmStore`].
pub fn recycle_large_hbm_slab(slab: Vec<u8>) {
    remove_slab_token(&slab);
    let cap = slab.capacity();
    if (HBM_SLAB_MIN_BYTES..LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES).contains(&cap) {
        TLS_MEDIUM_HBM_SLABS.with(|cell| {
            let mut list = cell.borrow_mut();
            if list.len() < 4 {
                list.push(slab);
            }
        });
    } else if cap >= LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES {
        let mut guard = recycled_large_slab_pool().lock();
        if guard.len() < MAX_RECYCLED_LARGE_HBM_SLABS {
            guard.push(slab);
        }
    }
}

/// Default maximum entry capacity for [`DecodedImemProgramCache`].
pub const DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY: usize = 64;

/// Active hardware profiler session reference counter gating per-bundle `HBM[0x00E0_0000]` trace ring writes.
pub(super) static ACTIVE_PROFILER_SESSIONS: AtomicU32 = AtomicU32::new(0);

/// Mutex serializing cold [`ArchitecturalBitStreamEngine::begin_profiler_session`] /
/// [`ArchitecturalBitStreamEngine::end_profiler_session`] counter transitions.
pub(super) static PROFILER_SESSION_LOCK: Mutex<()> = Mutex::new(());

/// Reentrant mutex serializing unit tests that toggle or assert [`ACTIVE_PROFILER_SESSIONS`].
#[cfg(test)]
pub(crate) static PROFILER_TEST_SERIAL_LOCK: parking_lot::ReentrantMutex<()> =
    parking_lot::ReentrantMutex::new(());

/// Minimum byte threshold (`16 MiB`) eligible for deferred [`PeriodicHbmSlab`] synthesis.
pub(super) const MIN_PERIODIC_SLAB_BYTES: usize = 16_777_216;

/// Compressed periodic representation of a `4 KiB`-aligned multi-megabyte (`>= 16 MiB`) HBM slab.
///
/// Captures `Iota`-rooted or scalar-splat elementwise initialization pipelines (`arange -> % d -> cast -> scale`)
/// as a compact `period_elems`-element tile (`1 <= period_elems <= 4096`) materialized in a single parallel L1 pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeriodicHbmSlab {
    /// Total logical element count of the slab.
    pub elem_count: usize,
    /// Byte width of each element (`1`, `2`, or `4`).
    pub elem_bytes: usize,
    /// Fundamental period in elements (`0` denotes an unreduced 32-bit `0..elem_count` `Iota`).
    pub period_elems: usize,
    /// Whether an unreduced `period_elems == 0` `Iota` encodes `ElementType::F32` (`false` for `S32`/`U32`).
    pub root_is_f32: bool,
    /// Fundamental period bytes (`period_elems * elem_bytes` bytes when `period_elems > 0`).
    pub period_bytes: Vec<u8>,
}

impl PeriodicHbmSlab {
    /// Returns the total logical byte span (`elem_count * elem_bytes`) of this slab.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.elem_count.saturating_mul(self.elem_bytes)
    }

    /// Fills `dst` with the exact slab bytes starting at `rel_byte_offset` inside `[0 .. byte_len())`.
    ///
    /// # Arguments
    ///
    /// * `rel_byte_offset` - Starting byte offset relative to the slab base address.
    /// * `dst` - Destination buffer to populate.
    pub fn fill_byte_window(&self, rel_byte_offset: usize, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        if self.period_elems > 0 && !self.period_bytes.is_empty() {
            let tile = self.period_bytes.as_slice();
            let tile_len = tile.len();
            let mut written = 0_usize;
            let mut phase = rel_byte_offset % tile_len;
            while written < dst.len() {
                let take = (tile_len - phase).min(dst.len() - written);
                let src_sub = tile.get(phase..phase + take).unwrap_or(&[]);
                dst.get_mut(written..written + take)
                    .into_iter()
                    .for_each(|dst_sub| dst_sub.copy_from_slice(src_sub));
                written += take;
                phase = 0;
            }
            return;
        }
        for (j, slot) in dst.iter_mut().enumerate() {
            let g = rel_byte_offset.saturating_add(j);
            let elem_idx = g >> 2;
            let word = if self.root_is_f32 {
                #[allow(clippy::cast_precision_loss)]
                let fv = elem_idx as f32;
                fv.to_le_bytes()
            } else {
                i32::try_from(elem_idx).unwrap_or(i32::MAX).to_le_bytes()
            };
            *slot = word.get(g & 3).copied().unwrap_or(0);
        }
    }

    /// Materializes the full `byte_len()` slab into an owned hugepage-advised `Vec<u8>` in one parallel pass.
    #[must_use]
    pub fn materialize_vec(&self) -> Vec<u8> {
        let total_bytes = self.byte_len();
        if total_bytes == 0 {
            return Vec::new();
        }
        let mut out = take_uninit_large_hbm_slab_capacity(total_bytes);
        let out_addr = out.as_mut_ptr() as usize;
        if self.period_elems > 0 && !self.period_bytes.is_empty() {
            let tile = self.period_bytes.as_slice();
            let tile_len = tile.len();
            let reps = (65_536 / tile_len).max(1);
            let pat_len = reps.saturating_mul(tile_len);
            let mut pattern = Vec::with_capacity(pat_len);
            for _ in 0..reps {
                pattern.extend_from_slice(tile);
            }
            let pat_slice = pattern.as_slice();
            global_gemm_worker_pool().execute_parallel_items(
                total_bytes,
                2_097_152,
                |start, cnt| {
                    let len = cnt.min(total_bytes.saturating_sub(start));
                    // SAFETY: Disjoint `[start .. start + len)` sub-ranges within `out`'s capacity.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                    };
                    let mut pos = 0_usize;
                    let phase = start % tile_len;
                    if phase > 0 {
                        let head = (tile_len - phase).min(len);
                        let ts = tile.get(phase..phase + head).unwrap_or(&[]);
                        dst.get_mut(..head)
                            .into_iter()
                            .for_each(|ds| ds.copy_from_slice(ts));
                        pos += head;
                    }
                    while pos < len {
                        let chunk = (len - pos).min(pat_slice.len());
                        let ps = pat_slice.get(..chunk).unwrap_or(&[]);
                        dst.get_mut(pos..pos + chunk)
                            .into_iter()
                            .for_each(|ds| ds.copy_from_slice(ps));
                        pos += chunk;
                    }
                },
            );
        } else {
            let is_f32 = self.root_is_f32;
            let count = self.elem_count;
            global_gemm_worker_pool().execute_parallel_items(count, 65_536, |start, cnt| {
                let len = cnt.min(count.saturating_sub(start));
                // SAFETY: Disjoint `[start * 4 .. (start + len) * 4)` sub-ranges within `out`'s capacity.
                let dst_ptr = unsafe { (out_addr as *mut u8).add(start * 4) };
                for rel in 0..len {
                    let idx = start + rel;
                    let w = if is_f32 {
                        #[allow(clippy::cast_precision_loss)]
                        let fv = idx as f32;
                        fv.to_le_bytes()
                    } else {
                        i32::try_from(idx).unwrap_or(i32::MAX).to_le_bytes()
                    };
                    // SAFETY: `rel * 4 + 4 <= len * 4` inside `out`'s disjoint worker stripe.
                    unsafe {
                        std::ptr::copy_nonoverlapping(w.as_ptr(), dst_ptr.add(rel * 4), 4);
                    }
                }
            });
        }
        // SAFETY: Every byte in `0 .. total_bytes` was written across the parallel stripes above.
        unsafe {
            out.set_len(total_bytes);
        }
        out
    }
}

/// Sparse 64-bit `4 KiB`-paged + contiguous multi-page slab physical HBM backing store (`SparseHbmStore`)
/// supporting up to `192 GiB` (`HBM3e` on Cloud TPU `v7x` Ironwood).
///
/// Writes spanning at least [`HBM_SLAB_MIN_BYTES`] (`64 KiB`) of `4 KiB`-aligned interior pages are
/// stored in contiguous multi-page `slabs` extents (`BTreeMap<u64, Vec<u8>>`), eliminating `4 KiB`
/// page-by-page `BTreeMap` lookups and redundant zero-fills during multi-megabyte tensor transfers.
#[derive(Debug, Clone, Default)]
pub struct SparseHbmStore {
    /// Demand-allocated `4 KiB` physical HBM pages keyed by `page_number = phys_addr >> 12`.
    pub(super) pages: BTreeMap<u64, Vec<u8>>,
    /// Contiguous `4 KiB`-page-aligned multi-page slab extents (`>= 64 KiB`) keyed by `slab_base_addr`.
    pub(super) slabs: BTreeMap<u64, Vec<u8>>,
    /// Deferred `4 KiB`-aligned periodic slab descriptors (`>= 16 MiB`) keyed by `slab_base_addr`.
    pub(super) periodic_slabs: BTreeMap<u64, PeriodicHbmSlab>,
    /// Cached `(imem_iova, imem_len, cmem_len, content_hash64)` invalidated on any overlapping write.
    pub(super) cached_imem_hash: Option<(u64, usize, usize, u64)>,
    /// Optional per-chip [`crate::types::EmulatedHbmQuotaBytes`] cap (`UNLIMITED` by default).
    pub(super) emulated_quota: crate::types::EmulatedHbmQuotaBytes,
}

impl SparseHbmStore {
    /// Resolves the default [`crate::types::EmulatedHbmQuotaBytes`] for `pointer_width_bits`
    /// (`512 MiB` on 32-bit `wasm32` linear-memory hosts; [`crate::types::EmulatedHbmQuotaBytes::UNLIMITED`] on 64-bit hosts).
    ///
    /// # Arguments
    ///
    /// * `pointer_width_bits` - Target pointer bit-width (`32` or `64`).
    #[must_use]
    pub const fn default_quota_for_pointer_width(
        pointer_width_bits: u32,
    ) -> crate::types::EmulatedHbmQuotaBytes {
        if pointer_width_bits <= 32 {
            crate::types::EmulatedHbmQuotaBytes(
                crate::types::WasmLinearMemoryHbmCapBytes::DEFAULT_32BIT_512_MIB.0,
            )
        } else {
            crate::types::EmulatedHbmQuotaBytes::UNLIMITED
        }
    }

    /// Creates an empty [`SparseHbmStore`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pages: BTreeMap::new(),
            slabs: BTreeMap::new(),
            periodic_slabs: BTreeMap::new(),
            cached_imem_hash: None,
            emulated_quota: Self::default_quota_for_pointer_width(usize::BITS),
        }
    }

    /// Configures an explicit [`crate::types::EmulatedHbmQuotaBytes`] cap on this [`SparseHbmStore`].
    ///
    /// # Arguments
    ///
    /// * `quota` - Per-chip emulated HBM quota (`UNLIMITED` disables quota checks).
    pub const fn set_emulated_hbm_quota(&mut self, quota: crate::types::EmulatedHbmQuotaBytes) {
        self.emulated_quota = quota;
    }

    /// Returns the currently configured [`crate::types::EmulatedHbmQuotaBytes`].
    #[must_use]
    pub const fn emulated_hbm_quota(&self) -> crate::types::EmulatedHbmQuotaBytes {
        self.emulated_quota
    }

    /// Computes total resident + deferred periodic HBM bytes currently tracked in this store.
    #[must_use]
    pub fn resident_allocated_bytes(&self) -> u64 {
        let page_b = (self.pages.len() as u64).saturating_mul(HBM_PAGE_BYTES as u64);
        let slab_b: u64 = self.slabs.values().map(|v| v.len() as u64).sum();
        let per_b: u64 = self
            .periodic_slabs
            .values()
            .map(|p| p.byte_len() as u64)
            .sum();
        page_b.saturating_add(slab_b).saturating_add(per_b)
    }

    /// Reserves a contiguous huge slab after checking [`Self::emulated_hbm_quota`], returning
    /// [`LibTpuError::EmulatedHbmQuotaExceededError`] when the reservation would exceed the cap.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`] owning this HBM store.
    /// * `generation_name` - Static TPU generation label (`"v5e"`, `"v6e"`, etc.).
    /// * `phys_addr` - Physical 64-bit HBM base byte address.
    /// * `byte_len` - Total byte extent to pre-reserve.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::EmulatedHbmQuotaExceededError`] if `self.emulated_quota` is enforced
    /// and `resident_allocated_bytes() + byte_len > self.emulated_quota.0`.
    pub fn try_reserve_huge_slab_with_quota(
        &mut self,
        device_id: DeviceId,
        generation_name: &'static str,
        phys_addr: u64,
        byte_len: usize,
    ) -> LibTpuResult<()> {
        let _ = self.emulated_quota.checked_reserve(
            device_id.0,
            generation_name,
            self.resident_allocated_bytes(),
            u64::try_from(byte_len).unwrap_or(u64::MAX),
        )?;
        self.reserve_huge_slab(phys_addr, byte_len);
        Ok(())
    }

    /// Materializes any [`PeriodicHbmSlab`] entries overlapping `[range_start, range_end)` into `self.slabs`.
    ///
    /// # Arguments
    ///
    /// * `range_start` - Inclusive physical byte start offset.
    /// * `range_end` - Exclusive physical byte end offset.
    pub fn materialize_overlapping_periodic_slabs(&mut self, range_start: u64, range_end: u64) {
        if self.periodic_slabs.is_empty() || range_start >= range_end {
            return;
        }
        let mut hit_keys = Vec::new();
        if let Some((&pred_base, pred_p)) = self.periodic_slabs.range(..range_start).next_back()
            && pred_base.saturating_add(pred_p.byte_len() as u64) > range_start
        {
            hit_keys.push(pred_base);
        }
        for (&base, _) in self.periodic_slabs.range(range_start..range_end) {
            hit_keys.push(base);
        }
        for (base, p_slab) in hit_keys
            .into_iter()
            .filter_map(|b| self.periodic_slabs.remove_entry(&b))
        {
            let vec = p_slab.materialize_vec();
            refresh_slab_token(&vec);
            self.slabs.insert(base, vec);
        }
    }

    /// Materializes any [`PeriodicHbmSlab`] referenced by `inputs` so zero-copy borrowed-slice
    /// kernels can read `self.slabs` directly.
    ///
    /// # Arguments
    ///
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter extents.
    pub fn materialize_periodic_inputs(&mut self, inputs: &[(u64, usize)]) {
        if self.periodic_slabs.is_empty() {
            return;
        }
        for &(addr, len) in inputs {
            if addr != 0 && len > 0 {
                self.materialize_overlapping_periodic_slabs(addr, addr.saturating_add(len as u64));
            }
        }
    }

    /// Inserts a deferred [`PeriodicHbmSlab`] at `4 KiB`-aligned `phys_addr`, evicting any covered
    /// slabs or pages inside `[phys_addr, phys_addr + slab.byte_len())`.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - `4 KiB`-aligned physical HBM base address.
    /// * `slab` - [`PeriodicHbmSlab`] descriptor to record.
    pub fn insert_periodic_slab(&mut self, phys_addr: u64, slab: PeriodicHbmSlab) {
        let len = slab.byte_len();
        if len == 0 {
            return;
        }
        let end = phys_addr.saturating_add(len as u64);
        self.invalidate_imem_cache_if_overlapping(phys_addr, end);
        self.evict_covered_periodic_slabs(phys_addr, end);
        self.demote_overlapping_slabs(phys_addr, end);
        let first_p = phys_addr >> HBM_PAGE_SHIFT;
        let last_p = (end - 1) >> HBM_PAGE_SHIFT;
        let covered_pages: Vec<u64> = self
            .pages
            .range(first_p..=last_p)
            .map(|(&p, _)| p)
            .collect();
        for p in covered_pages {
            self.pages.remove(&p);
        }
        self.periodic_slabs.insert(phys_addr, slab);
    }

    /// Drops completely covered [`PeriodicHbmSlab`] entries in `[range_start, range_end)` and
    /// materializes any partially overlapping boundary entry.
    ///
    /// # Arguments
    ///
    /// * `range_start` - Inclusive physical byte start offset.
    /// * `range_end` - Exclusive physical byte end offset.
    pub(super) fn evict_covered_periodic_slabs(&mut self, range_start: u64, range_end: u64) {
        if self.periodic_slabs.is_empty() || range_start >= range_end {
            return;
        }
        let exact_keys: Vec<u64> = self
            .periodic_slabs
            .range(range_start..range_end)
            .filter_map(|(&base, ps)| {
                (base.saturating_add(ps.byte_len() as u64) <= range_end).then_some(base)
            })
            .collect();
        for k in exact_keys {
            self.periodic_slabs.remove(&k);
        }
        self.materialize_overlapping_periodic_slabs(range_start, range_end);
    }

    /// Returns the number of active contiguous multi-page slab extents (`>= 64 KiB`).
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.slabs.len()
    }

    /// Pre-reserves a contiguous `4 KiB`-aligned multi-page slab extent for `[phys_addr, phys_addr + byte_len)`.
    ///
    /// Reserves when the aligned span is at least [`HBM_SLAB_MIN_BYTES`]. Subsequent [`Self::write_bytes`]
    /// calls inside the reserved slab copy in-place without intermediate `4 KiB` page allocations.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM base byte address.
    /// * `byte_len` - Total byte extent to pre-reserve.
    pub fn reserve_huge_slab(&mut self, phys_addr: u64, byte_len: usize) {
        if byte_len < HBM_SLAB_MIN_BYTES {
            return;
        }
        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        let aligned_start = phys_addr & !page_mask;
        let aligned_end = (phys_addr
            .saturating_add(byte_len as u64)
            .saturating_add(page_mask))
            & !page_mask;
        let span_u64 = aligned_end.saturating_sub(aligned_start);
        #[allow(clippy::cast_possible_truncation)]
        let span_len = span_u64 as usize;
        if let Some((&existing_base, existing_vec)) = self.slabs.range(..=aligned_start).next_back()
            && aligned_end <= existing_base.saturating_add(existing_vec.len() as u64)
        {
            return;
        }
        self.demote_overlapping_slabs(aligned_start, aligned_end);
        let first_p = aligned_start >> HBM_PAGE_SHIFT;
        let last_p = aligned_end.saturating_sub(1) >> HBM_PAGE_SHIFT;
        let existing_pages: Vec<(u64, Vec<u8>)> = self
            .pages
            .range(first_p..=last_p)
            .map(|(&p, v)| (p, v.clone()))
            .collect();
        let mut slab = take_large_hbm_slab_for_overwrite(span_len);
        zero_fill_bytes_parallel_fast(&mut slab);
        for (p_no, p_bytes) in existing_pages {
            self.pages.remove(&p_no);
            #[allow(clippy::cast_possible_truncation)]
            let off = ((p_no << HBM_PAGE_SHIFT).saturating_sub(aligned_start)) as usize;
            let (_, tail) = slab.split_at_mut(off);
            let (dst, _) = tail.split_at_mut(p_bytes.len());
            dst.copy_from_slice(&p_bytes);
        }
        refresh_slab_token(&slab);
        self.slabs.insert(aligned_start, slab);
    }

    /// Demotes any contiguous slab overlapping `[range_start, range_end)` into `4 KiB` `pages`.
    ///
    /// # Arguments
    ///
    /// * `range_start` - Inclusive physical byte start offset.
    /// * `range_end` - Exclusive physical byte end offset.
    pub(super) fn demote_overlapping_slabs(&mut self, range_start: u64, range_end: u64) {
        self.materialize_overlapping_periodic_slabs(range_start, range_end);
        let mut overlapping_keys = Vec::new();
        if let Some((&pred_base, pred_vec)) = self.slabs.range(..range_start).next_back()
            && pred_base.saturating_add(pred_vec.len() as u64) > range_start
        {
            overlapping_keys.push(pred_base);
        }
        for (&base, _) in self.slabs.range(range_start..range_end) {
            overlapping_keys.push(base);
        }
        for base in overlapping_keys {
            self.slabs.remove(&base).into_iter().for_each(|slab_bytes| {
                remove_slab_token(&slab_bytes);
                for (idx, page_chunk) in slab_bytes.chunks_exact(HBM_PAGE_BYTES).enumerate() {
                    let page_no = (base >> HBM_PAGE_SHIFT).saturating_add(idx as u64);
                    self.pages.insert(page_no, page_chunk.to_vec());
                }
                recycle_large_hbm_slab(slab_bytes);
            });
        }
    }

    /// Releases all slabs and `4 KiB` pages inside `[phys_addr, phys_addr + byte_len)` upon
    /// `deallocate_device_memory`, recycling `>= 64 MiB` slabs into `recycled_large_slab_pool`.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM base byte address being freed.
    /// * `byte_len` - Byte span of the freed HBM allocation.
    pub fn deallocate_range(&mut self, phys_addr: u64, byte_len: usize) {
        if byte_len == 0 {
            return;
        }
        let end_addr = phys_addr.saturating_add(byte_len as u64);
        self.invalidate_imem_cache_if_overlapping(phys_addr, end_addr);
        self.evict_covered_periodic_slabs(phys_addr, end_addr);
        let exact_keys: Vec<u64> = self
            .slabs
            .range(phys_addr..end_addr)
            .filter_map(|(&base, vec)| {
                if base.saturating_add(vec.len() as u64) <= end_addr {
                    Some(base)
                } else {
                    None
                }
            })
            .collect();
        for key in exact_keys {
            self.slabs
                .remove(&key)
                .into_iter()
                .for_each(recycle_large_hbm_slab);
        }
        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        let aligned_first_p = phys_addr.saturating_add(page_mask) >> HBM_PAGE_SHIFT;
        let aligned_end_p = end_addr >> HBM_PAGE_SHIFT;
        if aligned_first_p < aligned_end_p {
            let page_keys: Vec<u64> = self
                .pages
                .range(aligned_first_p..aligned_end_p)
                .map(|(&p, _)| p)
                .collect();
            for p in page_keys {
                self.pages.remove(&p);
            }
        }
    }

    /// Writes non-empty `data` (< `64 KiB` or unaligned head/tail) into `4 KiB` demand pages.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Destination physical HBM byte address.
    /// * `data` - Non-empty payload bytes to write.
    pub(super) fn write_pages_raw(&mut self, phys_addr: u64, data: &[u8]) {
        let write_end = phys_addr.saturating_add(data.len() as u64);
        self.demote_overlapping_slabs(phys_addr, write_end);
        let mut cursor = phys_addr;
        let mut remaining = data;
        while !remaining.is_empty() {
            let page_no = cursor >> HBM_PAGE_SHIFT;
            #[allow(clippy::cast_possible_truncation)]
            let page_off = (cursor & ((HBM_PAGE_BYTES as u64) - 1)) as usize;
            let chunk_len = remaining.len().min(HBM_PAGE_BYTES - page_off);
            let page = self
                .pages
                .entry(page_no)
                .or_insert_with(|| vec![0_u8; HBM_PAGE_BYTES]);
            page.get_mut(page_off..page_off + chunk_len)
                .unwrap_or(&mut [])
                .copy_from_slice(remaining.get(..chunk_len).unwrap_or(&[]));
            cursor = cursor.saturating_add(chunk_len as u64);
            remaining = remaining.get(chunk_len..).unwrap_or(&[]);
        }
    }

    /// Invalidates `cached_imem_hash` when a write spanning `[phys_addr, write_end)` overlaps
    /// either the cached `IMEM` range or the active `CMEM` `.rodata` segment.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Inclusive physical byte start offset.
    /// * `write_end` - Exclusive physical byte end offset.
    pub(super) fn invalidate_imem_cache_if_overlapping(&mut self, phys_addr: u64, write_end: u64) {
        if self.cached_imem_hash.is_some_and(|(iova, ilen, clen, _)| {
            let iend = iova.saturating_add(ilen as u64);
            let hits_instruction = phys_addr < iend && write_end > iova;
            let hits_rodata = clen > 0
                && phys_addr < HBM_CMEM_RODATA_BASE.saturating_add(clen as u64)
                && write_end > HBM_CMEM_RODATA_BASE;
            hits_instruction || hits_rodata
        }) {
            self.cached_imem_hash = None;
        }
    }

    /// Writes `data` at physical HBM address `phys_addr`,
    ///
    /// using contiguous multi-page slab arenas for `>= 64 KiB` aligned extents and demand-allocated `4 KiB` pages for smaller regions.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `data` - Source byte slice.
    pub fn write_bytes(&mut self, phys_addr: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let write_end = phys_addr.saturating_add(data.len() as u64);
        self.invalidate_imem_cache_if_overlapping(phys_addr, write_end);
        self.evict_covered_periodic_slabs(phys_addr, write_end);
        if let Some((&slab_base, slab_vec)) = self.slabs.range_mut(..=phys_addr).next_back()
            && write_end <= slab_base.saturating_add(slab_vec.len() as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let off = (phys_addr - slab_base) as usize;
            vm::copy_bytes_parallel_fast(
                data,
                slab_vec.get_mut(off..off + data.len()).unwrap_or(&mut []),
            );
            refresh_slab_token(slab_vec);
            return;
        }

        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        let aligned_start = (phys_addr.saturating_add(page_mask)) & !page_mask;
        let aligned_end = write_end & !page_mask;
        if aligned_end > aligned_start
            && (aligned_end - aligned_start) >= (HBM_SLAB_MIN_BYTES as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let head_len = (aligned_start - phys_addr) as usize;
            #[allow(clippy::cast_possible_truncation)]
            let slab_len = (aligned_end - aligned_start) as usize;
            if head_len > 0 {
                self.write_pages_raw(phys_addr, data.get(..head_len).unwrap_or(&[]));
            }
            self.demote_overlapping_slabs(aligned_start, aligned_end);
            let first_p = aligned_start >> HBM_PAGE_SHIFT;
            let last_p = (aligned_end - 1) >> HBM_PAGE_SHIFT;
            let covered_pages: Vec<u64> = self
                .pages
                .range(first_p..=last_p)
                .map(|(&p, _)| p)
                .collect();
            for p in covered_pages {
                self.pages.remove(&p);
            }
            let new_slab = copy_slice_to_uninit_large_hbm_slab(
                data.get(head_len..head_len + slab_len).unwrap_or(&[]),
            );
            refresh_slab_token(&new_slab);
            self.slabs.insert(aligned_start, new_slab);
            let tail_off = head_len + slab_len;
            if tail_off < data.len() {
                self.write_pages_raw(aligned_end, data.get(tail_off..).unwrap_or(&[]));
            }
            return;
        }

        self.write_pages_raw(phys_addr, data);
    }

    /// Writes an owned `data` buffer at physical HBM address `phys_addr`,
    ///
    /// transferring `Vec<u8>` ownership in `O(1)` (`0` bytes copied) whenever `phys_addr` and `data.len()` align to a full `4 KiB`-aligned multi-page slab extent (including replacing an exact-sized pre-reserved slab).
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `data` - Owned source byte vector.
    pub fn write_owned_bytes(&mut self, phys_addr: u64, data: Vec<u8>) {
        if data.is_empty() {
            return;
        }
        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        let write_end = phys_addr.saturating_add(data.len() as u64);
        if (phys_addr & page_mask) == 0
            && (data.len() & (HBM_PAGE_BYTES - 1)) == 0
            && data.len() >= HBM_SLAB_MIN_BYTES
        {
            self.invalidate_imem_cache_if_overlapping(phys_addr, write_end);
            self.evict_covered_periodic_slabs(phys_addr, write_end);
            if let Some((&slab_base, slab_vec)) = self.slabs.range_mut(..=phys_addr).next_back()
                && write_end <= slab_base.saturating_add(slab_vec.len() as u64)
            {
                if slab_base == phys_addr && slab_vec.len() == data.len() {
                    let old_slab = std::mem::replace(slab_vec, data);
                    recycle_large_hbm_slab(old_slab);
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let off = (phys_addr - slab_base) as usize;
                    let (_, tail) = slab_vec.split_at_mut(off);
                    let (dst_sub, _) = tail.split_at_mut(data.len());
                    vm::copy_bytes_parallel_fast(&data, dst_sub);
                }
                refresh_slab_token(slab_vec);
                return;
            }
            self.demote_overlapping_slabs(phys_addr, write_end);
            let first_p = phys_addr >> HBM_PAGE_SHIFT;
            let last_p = (write_end - 1) >> HBM_PAGE_SHIFT;
            let covered_pages: Vec<u64> = self
                .pages
                .range(first_p..=last_p)
                .map(|(&p, _)| p)
                .collect();
            for p in covered_pages {
                self.pages.remove(&p);
            }
            refresh_slab_token(&data);
            self.slabs.insert(phys_addr, data);
            return;
        }
        self.write_bytes(phys_addr, &data);
    }

    /// Returns a zero-copy borrowed `&[u8]` slice when `[phys_addr, phys_addr + len)` resides
    /// inside a contiguous multi-page slab extent (`>= 64 KiB`), or `None` if paged.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `len` - Requested slice length in bytes.
    #[must_use]
    pub fn contiguous_slice(&self, phys_addr: u64, len: usize) -> Option<&[u8]> {
        if len == 0 {
            return Some(&[]);
        }
        let req_end = phys_addr.saturating_add(len as u64);
        let (&slab_base, slab_vec) = self.slabs.range(..=phys_addr).next_back()?;
        if req_end <= slab_base.saturating_add(slab_vec.len() as u64) {
            let off = usize::try_from(phys_addr - slab_base).ok()?;
            slab_vec.get(off..off + len)
        } else {
            None
        }
    }

    /// Returns a zero-copy mutable `&mut [u8]` slice when `[phys_addr, phys_addr + len)` resides
    /// inside a contiguous multi-page HBM slab extent (`>= 64 KiB`), or `None` if paged.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `len` - Requested mutable slice length in bytes.
    #[must_use]
    pub fn contiguous_slice_mut(&mut self, phys_addr: u64, len: usize) -> Option<&mut [u8]> {
        if len == 0 {
            return Some(&mut []);
        }
        let req_end = phys_addr.saturating_add(len as u64);
        self.materialize_overlapping_periodic_slabs(phys_addr, req_end);
        let (&slab_base, slab_vec) = self.slabs.range_mut(..=phys_addr).next_back()?;
        if req_end <= slab_base.saturating_add(slab_vec.len() as u64) {
            let off = usize::try_from(phys_addr - slab_base).ok()?;
            slab_vec.get_mut(off..off + len)
        } else {
            None
        }
    }

    /// Borrows two non-overlapping mutable HBM table slabs `(t_addr, t_len)` and `(a_addr, a_len)`
    /// alongside two disjoint read-only HBM slices `(ix_addr, ix_len)` and `(gr_addr, gr_len)` in `O(log N)`
    /// without intermediate copies.
    ///
    /// # Arguments
    ///
    /// * `t_range` - First mutable `(phys_addr, byte_len)` HBM range.
    /// * `a_range` - Second mutable `(phys_addr, byte_len)` HBM range (must be disjoint from `t_range`).
    /// * `ix_range` - First read-only `(phys_addr, byte_len)` HBM range.
    /// * `gr_range` - Second read-only `(phys_addr, byte_len)` HBM range.
    #[allow(clippy::type_complexity)]
    pub fn borrow_two_disjoint_mut_and_two_ro(
        &mut self,
        t_range: (u64, usize),
        a_range: (u64, usize),
        ix_range: (u64, usize),
        gr_range: (u64, usize),
    ) -> Option<(&mut [u8], &mut [u8], Vec<u8>, &[u8])> {
        let (t_addr, t_len) = t_range;
        let (a_addr, a_len) = a_range;
        let (ix_addr, ix_len) = ix_range;
        let (gr_addr, gr_len) = gr_range;
        if t_len == 0 || a_len == 0 || ix_len == 0 || gr_len == 0 {
            return None;
        }
        let ranges_disjoint = |a0: u64, l0: usize, a1: u64, l1: usize| -> bool {
            a0.saturating_add(l0 as u64) <= a1 || a1.saturating_add(l1 as u64) <= a0
        };
        if !ranges_disjoint(t_addr, t_len, a_addr, a_len)
            || !ranges_disjoint(t_addr, t_len, gr_addr, gr_len)
            || !ranges_disjoint(a_addr, a_len, gr_addr, gr_len)
        {
            return None;
        }
        let ix_bytes = self.read_bytes(ix_addr, ix_len);
        self.materialize_overlapping_periodic_slabs(t_addr, t_addr.saturating_add(t_len as u64));
        self.materialize_overlapping_periodic_slabs(a_addr, a_addr.saturating_add(a_len as u64));
        let locate =
            |slabs: &BTreeMap<u64, Vec<u8>>, addr: u64, len: usize| -> Option<(u64, usize)> {
                let (&base, vec) = slabs.range(..=addr).next_back()?;
                if addr.saturating_add(len as u64) <= base.saturating_add(vec.len() as u64) {
                    Some((base, usize::try_from(addr - base).ok()?))
                } else {
                    None
                }
            };
        let (t_base, t_off) = locate(&self.slabs, t_addr, t_len)?;
        let (a_base, a_off) = locate(&self.slabs, a_addr, a_len)?;
        let (gr_base, gr_off) = locate(&self.slabs, gr_addr, gr_len)?;
        if t_base == a_base || t_base == gr_base || a_base == gr_base {
            return None;
        }
        let gr_ptr = self.slabs.get(&gr_base)?.as_ptr();
        let t_ptr = self.slabs.get_mut(&t_base)?.as_mut_ptr();
        let a_ptr = self.slabs.get_mut(&a_base)?.as_mut_ptr();
        // SAFETY: `t_base`, `a_base`, and `gr_base` are three distinct `BTreeMap` keys owning three
        // separate heap `Vec<u8>` allocations with verified bounds `off + len <= vec.len()`, tied to `&mut self`.
        unsafe {
            Some((
                std::slice::from_raw_parts_mut(t_ptr.add(t_off), t_len),
                std::slice::from_raw_parts_mut(a_ptr.add(a_off), a_len),
                ix_bytes,
                std::slice::from_raw_parts(gr_ptr.add(gr_off), gr_len),
            ))
        }
    }

    /// Returns a cloned [`PeriodicHbmSlab`] when `(phys_addr, byte_len)` matches an active entry.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM base address.
    /// * `byte_len` - Exact logical byte length of the slab.
    #[must_use]
    pub fn exact_periodic_slab(&self, phys_addr: u64, byte_len: usize) -> Option<PeriodicHbmSlab> {
        self.periodic_slabs
            .get(&phys_addr)
            .filter(|ps| ps.byte_len() == byte_len)
            .cloned()
    }

    /// Reads `len` bytes starting at physical HBM address `phys_addr` (unwritten pages read as `0`).
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `len` - Number of bytes to read.
    #[must_use]
    pub fn read_bytes(&self, phys_addr: u64, len: usize) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        if let Some(p_slab) = self.exact_periodic_slab(phys_addr, len) {
            return p_slab.materialize_vec();
        }
        let req_end = phys_addr.saturating_add(len as u64);
        if let Some((&slab_base, slab_vec)) = self.slabs.range(..=phys_addr).next_back()
            && req_end <= slab_base.saturating_add(slab_vec.len() as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let off = (phys_addr - slab_base) as usize;
            return copy_slice_to_uninit_large_hbm_slab(
                slab_vec.get(off..off + len).unwrap_or(&[]),
            );
        }
        let mut out = take_large_hbm_slab_for_overwrite(len);
        out.fill(0);
        self.read_into(phys_addr, &mut out);
        out
    }

    /// Reads `dst.len()` bytes starting at physical HBM address `phys_addr` into `dst`.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `dst` - Destination byte slice.
    #[allow(clippy::too_many_lines)]
    pub fn read_into(&self, phys_addr: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        let req_end = phys_addr.saturating_add(dst.len() as u64);
        if let Some((&p_base, p_slab)) = self.periodic_slabs.range(..=phys_addr).next_back()
            && req_end <= p_base.saturating_add(p_slab.byte_len() as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let off = (phys_addr - p_base) as usize;
            p_slab.fill_byte_window(off, dst);
            return;
        }
        if let Some((&slab_base, slab_vec)) = self.slabs.range(..=phys_addr).next_back()
            && req_end <= slab_base.saturating_add(slab_vec.len() as u64)
        {
            #[allow(clippy::cast_possible_truncation)]
            let off = (phys_addr - slab_base) as usize;
            vm::copy_bytes_parallel_fast(slab_vec.get(off..off + dst.len()).unwrap_or(&[]), dst);
            return;
        }

        dst.fill(0);
        if !self.periodic_slabs.is_empty() {
            if let Some((&pred_base, pred_p)) = self.periodic_slabs.range(..phys_addr).next_back() {
                let pred_end = pred_base.saturating_add(pred_p.byte_len() as u64);
                let copy_end = req_end.min(pred_end);
                if copy_end > phys_addr {
                    #[allow(clippy::cast_possible_truncation)]
                    let p_off = (phys_addr - pred_base) as usize;
                    #[allow(clippy::cast_possible_truncation)]
                    let copy_len = (copy_end - phys_addr) as usize;
                    pred_p.fill_byte_window(p_off, dst.get_mut(..copy_len).unwrap_or(&mut []));
                }
            }
            for (&p_base, p_slab) in self.periodic_slabs.range(phys_addr..req_end) {
                let p_end = p_base.saturating_add(p_slab.byte_len() as u64);
                let copy_end = req_end.min(p_end);
                #[allow(clippy::cast_possible_truncation)]
                let dst_off = (p_base - phys_addr) as usize;
                #[allow(clippy::cast_possible_truncation)]
                let copy_len = (copy_end - p_base) as usize;
                p_slab.fill_byte_window(
                    0,
                    dst.get_mut(dst_off..dst_off + copy_len).unwrap_or(&mut []),
                );
            }
        }
        if let Some((&pred_base, pred_vec)) = self.slabs.range(..phys_addr).next_back() {
            let pred_end = pred_base.saturating_add(pred_vec.len() as u64);
            let copy_end = req_end.min(pred_end);
            if copy_end > phys_addr {
                #[allow(clippy::cast_possible_truncation)]
                let slab_off = (phys_addr - pred_base) as usize;
                #[allow(clippy::cast_possible_truncation)]
                let copy_len = (copy_end - phys_addr) as usize;
                dst.get_mut(..copy_len)
                    .unwrap_or(&mut [])
                    .copy_from_slice(pred_vec.get(slab_off..slab_off + copy_len).unwrap_or(&[]));
            }
        }
        for (&slab_base, slab_vec) in self.slabs.range(phys_addr..req_end) {
            let slab_end = slab_base.saturating_add(slab_vec.len() as u64);
            let copy_end = req_end.min(slab_end);
            #[allow(clippy::cast_possible_truncation)]
            let dst_off = (slab_base - phys_addr) as usize;
            #[allow(clippy::cast_possible_truncation)]
            let copy_len = (copy_end - slab_base) as usize;
            dst.get_mut(dst_off..dst_off + copy_len)
                .unwrap_or(&mut [])
                .copy_from_slice(slab_vec.get(..copy_len).unwrap_or(&[]));
        }

        let end_addr = req_end.saturating_sub(1);
        let first_page = phys_addr >> HBM_PAGE_SHIFT;
        let last_page = end_addr >> HBM_PAGE_SHIFT;
        for (&page_no, page) in self.pages.range(first_page..=last_page) {
            let page_base = page_no << HBM_PAGE_SHIFT;
            let copy_start = phys_addr.max(page_base);
            let page_end = page_base.saturating_add(HBM_PAGE_BYTES as u64);
            let copy_end = req_end.min(page_end);
            #[allow(clippy::cast_possible_truncation)]
            let dst_off = (copy_start - phys_addr) as usize;
            #[allow(clippy::cast_possible_truncation)]
            let page_off = (copy_start - page_base) as usize;
            #[allow(clippy::cast_possible_truncation)]
            let copy_len = (copy_end - copy_start) as usize;
            dst.get_mut(dst_off..dst_off + copy_len)
                .unwrap_or(&mut [])
                .copy_from_slice(page.get(page_off..page_off + copy_len).unwrap_or(&[]));
        }
    }

    /// Computes a deterministic 64-bit FNV-1a content fingerprint over `[phys_addr, phys_addr + len)`
    /// without allocating heap buffers.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `len` - Byte length to hash.
    /// * `seed` - Initial 64-bit hash accumulator seed.
    #[must_use]
    pub fn hash_range_fnv1a64(&self, phys_addr: u64, len: usize, seed: u64) -> u64 {
        let mut h = seed;
        let mut buf = [0_u8; HBM_PAGE_BYTES];
        let mut cursor = phys_addr;
        let mut rem = len;
        while rem > 0 {
            let chunk = rem.min(HBM_PAGE_BYTES);
            self.read_into(cursor, buf.get_mut(..chunk).unwrap_or(&mut []));
            let slice = buf.get(..chunk).unwrap_or(&[]);
            for word in slice.chunks_exact(8) {
                let mut w8 = [0_u8; 8];
                w8.copy_from_slice(word);
                h ^= u64::from_le_bytes(w8);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            let tail_start = (chunk / 8) * 8;
            for &b in slice.get(tail_start..).unwrap_or(&[]) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            cursor = cursor.saturating_add(chunk as u64);
            rem -= chunk;
        }
        h
    }

    /// Returns a cached 64-bit FNV-1a content fingerprint over `HBM[imem_iova..]` and
    /// `HBM[HBM_CMEM_RODATA_BASE..]`, recomputing only after an overlapping [`Self::write_bytes`].
    ///
    /// # Arguments
    ///
    /// * `imem_iova` - Physical HBM base address of the `IMEM` bitstream.
    /// * `imem_byte_len` - Byte length of the `IMEM` bitstream.
    /// * `cmem_byte_len` - Byte length of the `CMEM` `.rodata` descriptor payload.
    #[must_use]
    pub fn imem_cmem_content_hash64(
        &mut self,
        imem_iova: u64,
        imem_byte_len: usize,
        cmem_byte_len: usize,
    ) -> u64 {
        if let Some((ciova, cilen, cclen, chash)) = self.cached_imem_hash
            && (ciova, cilen, cclen) == (imem_iova, imem_byte_len, cmem_byte_len)
        {
            return chash;
        }
        let h1 = self.hash_range_fnv1a64(imem_iova, imem_byte_len, 0xCBF2_9CE4_8422_2325);
        let h2 = if cmem_byte_len > 0 {
            self.hash_range_fnv1a64(HBM_CMEM_RODATA_BASE, cmem_byte_len, h1)
        } else {
            h1
        };
        self.cached_imem_hash = Some((imem_iova, imem_byte_len, cmem_byte_len, h2));
        h2
    }
}

impl Drop for SparseHbmStore {
    fn drop(&mut self) {
        let drained = std::mem::take(&mut self.slabs);
        for (_base, slab_vec) in drained {
            recycle_large_hbm_slab(slab_vec);
        }
    }
}

/// Coverage tests for [`SparseHbmStore::borrow_two_disjoint_mut_and_two_ro`] validation guards.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod sparse_hbm_store_cov_tests {
    #[allow(clippy::wildcard_imports)]
    use super::*;

    /// Exercises zero-length, overlap, reverse-ordered, bounds-overflow, and shared-slab branches.
    #[test]
    fn test_borrow_two_disjoint_mut_and_two_ro_guard_branches() {
        let mut store = SparseHbmStore::new();
        let sz = HBM_SLAB_MIN_BYTES;
        store.write_owned_bytes(0x1000_0000, vec![1_u8; sz * 3]);
        store.write_owned_bytes(0x2000_0000, vec![2_u8; sz]);
        store.write_owned_bytes(0x3000_0000, vec![3_u8; sz]);
        store.write_bytes(0x4000_0000, &[4_u8; 16]);

        // 1. Zero-length guards across all 4 range parameters.
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, 0),
                    (0x2000_0000, sz),
                    (0x4000_0000, 16),
                    (0x3000_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, 0),
                    (0x4000_0000, 16),
                    (0x3000_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, sz),
                    (0x4000_0000, 0),
                    (0x3000_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, sz),
                    (0x4000_0000, 16),
                    (0x3000_0000, 0),
                )
                .is_none()
        );

        // 2. Pairwise overlap rejections: (t, a), (t, gr), and (a, gr).
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x1000_8000, sz),
                    (0x4000_0000, 16),
                    (0x3000_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, sz),
                    (0x4000_0000, 16),
                    (0x1000_8000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, sz),
                    (0x4000_0000, 16),
                    (0x2000_4000, sz),
                )
                .is_none()
        );

        // 3. `locate` overflow past the end of an existing slab.
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x2000_0000, sz * 2),
                    (0x1000_0000, sz),
                    (0x4000_0000, 16),
                    (0x3000_0000, sz),
                )
                .is_none()
        );

        // 4. Disjoint sub-ranges sharing the same backing `BTreeMap` slab (`t==a`, `t==gr`, `a==gr`).
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x1001_0000, sz),
                    (0x4000_0000, 16),
                    (0x2000_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x1000_0000, sz),
                    (0x2000_0000, sz),
                    (0x4000_0000, 16),
                    (0x1001_0000, sz),
                )
                .is_none()
        );
        assert!(
            store
                .borrow_two_disjoint_mut_and_two_ro(
                    (0x2000_0000, sz),
                    (0x1000_0000, sz),
                    (0x4000_0000, 16),
                    (0x1001_0000, sz),
                )
                .is_none()
        );

        // 5. Reverse-ordered valid disjoint slabs (`t_addr > gr_addr > a_addr`).
        let ok = store.borrow_two_disjoint_mut_and_two_ro(
            (0x3000_0000, sz),
            (0x1000_0000, sz),
            (0x4000_0000, 16),
            (0x2000_0000, sz),
        );
        assert!(ok.is_some());
    }
}
