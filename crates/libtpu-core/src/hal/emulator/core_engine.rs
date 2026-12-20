//! Binary VLIW & `SparseCore` bitstream execution engine and `ICI` RDMA fabric.

use super::super::{ExecutionScratchPool, TpuCoreVmState, TypedRegisterSlot};
use crate::compiler::isa::{decode_bundle_for_generation, generation_bundle_byte_width};
use crate::compiler::sparsecore::{
    EmbeddingGatherDedupEngine, SparseCoreOp, SparseCoreV2Codec, SparseCoreV3Codec,
};
use crate::compiler::{CompiledProgram, LloBundle};
use crate::distributed::{
    IciCollectiveAlgorithm, IciCollectiveEngine, IciHardwareCollectiveKind,
    IciOpticalRdmaRingProgram,
};
use crate::error::{LibTpuError, LibTpuResult};
use crate::types::{ChipCoordinates, CollectiveReductionOp, DeviceId, ElementType, TpuGeneration};
use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Reserved HBM physical base address for relocated `TensorCore` binary `IMEM` bitstreams (`8 MiB`).
pub const HBM_IMEM_TENSORCORE_BASE: u64 = 0x0080_0000;

/// Reserved HBM physical base address for constant/attribute `CMEM` `.rodata` descriptors (`10 MiB`).
pub const HBM_CMEM_RODATA_BASE: u64 = 0x00A0_0000;

/// Reserved HBM physical base address for relocated `SparseCore` V2/V3 binary bitstreams (`12 MiB`).
pub const HBM_IMEM_SPARSECORE_BASE: u64 = 0x00C0_0000;

/// Reserved HBM physical base address for hardware performance counter & `XPlane` trace ring (`14 MiB`).
pub const HBM_XPLANE_TRACE_RING_BASE: u64 = 0x00E0_0000;

/// Hardware `4 KiB` page shift for [`SparseHbmStore`].
const HBM_PAGE_SHIFT: u32 = 12;

/// Hardware `4 KiB` page byte size (`4096` B).
pub(super) const HBM_PAGE_BYTES: usize = 4096;

/// Minimum contiguous byte threshold (`64 KiB` / `16` pages) stored as a multi-page slab arena in [`SparseHbmStore`].
pub const HBM_SLAB_MIN_BYTES: usize = 65_536;

/// Minimum contiguous byte threshold (`2 KiB`) tracked in the immutable slab token registry for [`super::PackedPanelCache`].
const HBM_TOKEN_MIN_BYTES: usize = 2048;

/// Minimum slab capacity (`2 MiB`) recycled in the bounded hugepage HBM slab pool.
pub const LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES: usize = 2_097_152;

/// Maximum number of `>= 2 MiB` pre-faulted hugepage HBM slabs retained across temporary tensor lifetimes.
const MAX_RECYCLED_LARGE_HBM_SLABS: usize = 32;

/// Bounded LRU pool of recycled `>= 64 MiB` `Vec<u8>` HBM slabs eliminating repeated `mmap` minor-fault
/// and `munmap` TLB-shootdown storms across large eager tensor operations (`#103`, `#104`).
static RECYCLED_LARGE_HBM_SLABS: OnceLock<Mutex<Vec<Vec<u8>>>> = OnceLock::new();

/// Monotonic generation token generator for live immutable [`SparseHbmStore`] slabs.
static NEXT_IMMUTABLE_SLAB_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic mutation epoch incremented whenever [`IMMUTABLE_SLAB_TOKENS`] adds or removes a slab,
/// allowing thread-local packed-panel L1 caches to validate pointers with a single atomic load.
static IMMUTABLE_SLAB_EPOCH: AtomicU64 = AtomicU64::new(1);

/// High-bit marker (`1 << 63`) set on an [`IMMUTABLE_SLAB_TOKENS`] entry once at least one
/// thread-local L1 panel cache has observed its token via [`lookup_immutable_hbm_slab_token`].
const QUERIED_SLAB_TOKEN_FLAG: u64 = 1_u64 << 63;

/// Registry mapping live `(slab_ptr, slab_len)` extents in [`SparseHbmStore`] to unique mutation tokens
/// for `O(1)` stationary weight identification in [`super::PackedPanelCache`].
static IMMUTABLE_SLAB_TOKENS: OnceLock<RwLock<BTreeMap<(usize, usize), AtomicU64>>> =
    OnceLock::new();

std::thread_local! {
    /// Zero-lock thread-local 4-slot recycler for `64 KiB..2 MiB` output `Vec<u8>` slabs,
    /// eliminating per-launch `malloc`/`memset`/`free` churn on `256x256` `BF16` and `#107` tensors.
    static TLS_MEDIUM_HBM_SLABS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Returns a reference to the process-wide recycled `>= 64 MiB` HBM slab pool.
fn recycled_large_slab_pool() -> &'static Mutex<Vec<Vec<u8>>> {
    RECYCLED_LARGE_HBM_SLABS
        .get_or_init(|| Mutex::new(Vec::with_capacity(MAX_RECYCLED_LARGE_HBM_SLABS)))
}

/// Returns a reference to the process-wide immutable HBM slab token map.
fn immutable_slab_token_map() -> &'static RwLock<BTreeMap<(usize, usize), AtomicU64>> {
    IMMUTABLE_SLAB_TOKENS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Returns the current [`IMMUTABLE_SLAB_EPOCH`] generation counter.
#[inline]
#[must_use]
pub(crate) fn current_immutable_slab_epoch() -> u64 {
    IMMUTABLE_SLAB_EPOCH.load(Ordering::Acquire)
}

/// Registers or refreshes the unique immutable generation token for an HBM `slab`.
///
/// # Arguments
///
/// * `slab` - Contiguous slab slice stored in [`SparseHbmStore`] or [`crate::hal::SimulatedTpuHal`].
pub(crate) fn refresh_slab_token(slab: &[u8]) {
    if slab.len() >= HBM_TOKEN_MIN_BYTES {
        let tok =
            NEXT_IMMUTABLE_SLAB_TOKEN.fetch_add(1, Ordering::Relaxed) & !QUERIED_SLAB_TOKEN_FLAG;
        let prev = immutable_slab_token_map()
            .write()
            .insert((slab.as_ptr() as usize, slab.len()), AtomicU64::new(tok));
        if prev.is_some_and(|old| (old.into_inner() & QUERIED_SLAB_TOKEN_FLAG) != 0) {
            IMMUTABLE_SLAB_EPOCH.fetch_add(1, Ordering::Release);
        }
    }
}

/// Removes the immutable generation token for an HBM `slab` prior to mutation or deallocation.
///
/// # Arguments
///
/// * `slab` - Contiguous slab slice being removed or resized.
pub(crate) fn remove_slab_token(slab: &[u8]) {
    remove_slab_token_addr_len(slab.as_ptr() as usize, slab.len());
}

/// Removes the immutable generation token recorded at `(addr, len)`.
///
/// # Arguments
///
/// * `addr` - Base pointer address of the registered slab.
/// * `len` - Byte length of the registered slab.
pub(crate) fn remove_slab_token_addr_len(addr: usize, len: usize) {
    if len >= HBM_TOKEN_MIN_BYTES {
        let prev = immutable_slab_token_map().write().remove(&(addr, len));
        if prev.is_some_and(|old| (old.into_inner() & QUERIED_SLAB_TOKEN_FLAG) != 0) {
            IMMUTABLE_SLAB_EPOCH.fetch_add(1, Ordering::Release);
        }
    }
}

/// Looks up the unique immutable generation token of `slice` if it borrows (or sub-slices) a live [`SparseHbmStore`] slab.
///
/// # Arguments
///
/// * `slice` - Candidate raw HBM operand byte slice.
#[must_use]
pub fn lookup_immutable_hbm_slab_token(slice: &[u8]) -> Option<u64> {
    if slice.len() < HBM_TOKEN_MIN_BYTES {
        return None;
    }
    let ptr = slice.as_ptr() as usize;
    let end = ptr.saturating_add(slice.len());
    let guard = immutable_slab_token_map().read();
    guard
        .range(..=(ptr, usize::MAX))
        .next_back()
        .filter(|&(&(slab_ptr, slab_len), _)| end <= slab_ptr.saturating_add(slab_len))
        .map(|(_, atom)| {
            atom.fetch_or(QUERIED_SLAB_TOKEN_FLAG, Ordering::Relaxed) & !QUERIED_SLAB_TOKEN_FLAG
        })
}

/// Zero-fills `dst` in parallel `2 MiB` stripes across [`super::tiled_gemm::global_gemm_worker_pool`]
/// whenever `dst.len() >= 16_777_216`, or inline via `slice::fill(0)` for smaller slices.
///
/// # Arguments
///
/// * `dst` - Mutable byte slice to zero-initialize.
fn zero_fill_bytes_parallel_fast(dst: &mut [u8]) {
    let n = dst.len();
    if n >= 16_777_216 {
        let base_addr = dst.as_mut_ptr() as usize;
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
            n,
            2_097_152,
            |start, cnt| {
                let len = cnt.min(n.saturating_sub(start));
                // SAFETY: Each `(start, len)` stripe is strictly disjoint inside `[0..n)` of `dst`.
                unsafe {
                    std::ptr::write_bytes((base_addr as *mut u8).add(start), 0, len);
                }
            },
        );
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
            crate::runtime_state::global_shared_runtime_state().record_hugepage_h2d_staging(
                remaining_slabs.saturating_add(1),
                u64::try_from(byte_len).unwrap_or(0),
            );
            return v;
        }
    }
    if byte_len >= 16_777_216 {
        let mut fresh: Vec<u8> = Vec::with_capacity(byte_len);
        crate::hal::iommu::advise_transparent_hugepages(
            fresh.as_mut_ptr().cast::<std::ffi::c_void>(),
            fresh.capacity(),
        );
        let base_addr = fresh.as_mut_ptr() as usize;
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
            byte_len,
            2_097_152,
            |start, cnt| {
                let len = cnt.min(byte_len.saturating_sub(start));
                // SAFETY: Each `(start, len)` stripe initializes disjoint `[start .. start + len)` bytes
                // inside `fresh`'s allocated capacity (`>= byte_len`).
                unsafe {
                    std::ptr::write_bytes((base_addr as *mut u8).add(start), 0, len);
                }
            },
        );
        // SAFETY: Every byte in `[0 .. byte_len)` was initialized to `0_u8` across the worker stripes above.
        unsafe {
            fresh.set_len(byte_len);
        }
        crate::runtime_state::global_shared_runtime_state()
            .record_hugepage_h2d_staging(1, u64::try_from(byte_len).unwrap_or(0));
        return fresh;
    }
    let mut fresh = vec![0_u8; byte_len];
    if byte_len >= 2_105_344 {
        crate::hal::iommu::advise_transparent_hugepages(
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
            crate::runtime_state::global_shared_runtime_state().record_hugepage_h2d_staging(
                remaining_slabs.saturating_add(1),
                u64::try_from(byte_len).unwrap_or(0),
            );
            return v;
        }
    }
    let mut fresh: Vec<u8> = Vec::with_capacity(byte_len);
    if byte_len >= 2_105_344 {
        crate::hal::iommu::advise_transparent_hugepages(
            fresh.as_mut_ptr().cast::<std::ffi::c_void>(),
            fresh.capacity(),
        );
    }
    if byte_len >= 16_777_216 {
        crate::runtime_state::global_shared_runtime_state()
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
        super::tiled_gemm::active_gemm_worker_pool().execute_parallel_items(
            byte_len,
            2_097_152,
            |start, cnt| {
                let len = cnt.min(byte_len.saturating_sub(start));
                let next_start = start.saturating_add(len);
                let next_end = next_start.saturating_add(2_097_152).min(byte_len);
                if next_start < next_end {
                    let next_slice = src.get(next_start..next_end).unwrap_or(&[]);
                    let _ =
                        crate::hal::VfioBar2ApertureRegistry::prefault_next_host_stripe(next_slice);
                }
                let src_sub = src.get(start..start + len).unwrap_or(&[]);
                // SAFETY: Each `(start, len)` worker stripe writes a strictly disjoint
                // `[start .. start + len)` range inside `out`'s allocated capacity (`>= byte_len`).
                let dst_sub = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut u8).add(start), len)
                };
                super::simd_microkernels::stream_copy_bytes_chunk_with_isa(
                    src_sub,
                    dst_sub,
                    super::tiled_gemm::SimdIsaLevel::detect_host(),
                );
            },
        );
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
static ACTIVE_PROFILER_SESSIONS: AtomicU32 = AtomicU32::new(0);

/// Mutex serializing cold [`ArchitecturalBitStreamEngine::begin_profiler_session`] /
/// [`ArchitecturalBitStreamEngine::end_profiler_session`] counter transitions.
static PROFILER_SESSION_LOCK: Mutex<()> = Mutex::new(());

/// Reentrant mutex serializing unit tests that toggle or assert [`ACTIVE_PROFILER_SESSIONS`].
#[cfg(test)]
pub(crate) static PROFILER_TEST_SERIAL_LOCK: parking_lot::ReentrantMutex<()> =
    parking_lot::ReentrantMutex::new(());

/// Minimum byte threshold (`16 MiB`) eligible for deferred [`PeriodicHbmSlab`] synthesis.
const MIN_PERIODIC_SLAB_BYTES: usize = 16_777_216;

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
            super::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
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
            super::tiled_gemm::global_gemm_worker_pool().execute_parallel_items(
                count,
                65_536,
                |start, cnt| {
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
                },
            );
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
    pages: BTreeMap<u64, Vec<u8>>,
    /// Contiguous `4 KiB`-page-aligned multi-page slab extents (`>= 64 KiB`) keyed by `slab_base_addr`.
    slabs: BTreeMap<u64, Vec<u8>>,
    /// Deferred `4 KiB`-aligned periodic slab descriptors (`>= 16 MiB`) keyed by `slab_base_addr`.
    periodic_slabs: BTreeMap<u64, PeriodicHbmSlab>,
    /// Cached `(imem_iova, imem_len, cmem_len, content_hash64)` invalidated on any overlapping write.
    cached_imem_hash: Option<(u64, usize, usize, u64)>,
}

impl SparseHbmStore {
    /// Creates an empty [`SparseHbmStore`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pages: BTreeMap::new(),
            slabs: BTreeMap::new(),
            periodic_slabs: BTreeMap::new(),
            cached_imem_hash: None,
        }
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
    fn evict_covered_periodic_slabs(&mut self, range_start: u64, range_end: u64) {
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
    #[allow(clippy::indexing_slicing)]
    fn demote_overlapping_slabs(&mut self, range_start: u64, range_end: u64) {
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
    #[allow(clippy::indexing_slicing)]
    fn write_pages_raw(&mut self, phys_addr: u64, data: &[u8]) {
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
            page[page_off..page_off + chunk_len].copy_from_slice(&remaining[..chunk_len]);
            cursor = cursor.saturating_add(chunk_len as u64);
            remaining = &remaining[chunk_len..];
        }
    }

    /// Invalidates `cached_imem_hash` when a write spanning `[phys_addr, write_end)` overlaps
    /// either the cached `IMEM` range or the active `CMEM` `.rodata` segment.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Inclusive physical byte start offset.
    /// * `write_end` - Exclusive physical byte end offset.
    fn invalidate_imem_cache_if_overlapping(&mut self, phys_addr: u64, write_end: u64) {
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

    /// Writes `data` at physical HBM address `phys_addr`, using contiguous multi-page slab arenas
    /// for `>= 64 KiB` aligned extents and demand-allocated `4 KiB` pages for smaller regions.
    ///
    /// # Arguments
    ///
    /// * `phys_addr` - Physical 64-bit HBM byte address.
    /// * `data` - Source byte slice.
    #[allow(clippy::indexing_slicing)]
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
            crate::hal::vm::copy_bytes_parallel_fast(data, &mut slab_vec[off..off + data.len()]);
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
                self.write_pages_raw(phys_addr, &data[..head_len]);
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
            let new_slab =
                copy_slice_to_uninit_large_hbm_slab(&data[head_len..head_len + slab_len]);
            refresh_slab_token(&new_slab);
            self.slabs.insert(aligned_start, new_slab);
            let tail_off = head_len + slab_len;
            if tail_off < data.len() {
                self.write_pages_raw(aligned_end, &data[tail_off..]);
            }
            return;
        }

        self.write_pages_raw(phys_addr, data);
    }

    /// Writes an owned `data` buffer at physical HBM address `phys_addr`, transferring `Vec<u8>`
    /// ownership in `O(1)` (`0` bytes copied) whenever `phys_addr` and `data.len()` align to a full
    /// `4 KiB`-aligned multi-page slab extent (including replacing an exact-sized pre-reserved slab).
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
                    crate::hal::vm::copy_bytes_parallel_fast(&data, dst_sub);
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
    #[allow(clippy::indexing_slicing)]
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
            return copy_slice_to_uninit_large_hbm_slab(&slab_vec[off..off + len]);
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
    #[allow(clippy::indexing_slicing)]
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
            crate::hal::vm::copy_bytes_parallel_fast(&slab_vec[off..off + dst.len()], dst);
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
                    pred_p.fill_byte_window(p_off, &mut dst[..copy_len]);
                }
            }
            for (&p_base, p_slab) in self.periodic_slabs.range(phys_addr..req_end) {
                let p_end = p_base.saturating_add(p_slab.byte_len() as u64);
                let copy_end = req_end.min(p_end);
                #[allow(clippy::cast_possible_truncation)]
                let dst_off = (p_base - phys_addr) as usize;
                #[allow(clippy::cast_possible_truncation)]
                let copy_len = (copy_end - p_base) as usize;
                p_slab.fill_byte_window(0, &mut dst[dst_off..dst_off + copy_len]);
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
                dst[..copy_len].copy_from_slice(&pred_vec[slab_off..slab_off + copy_len]);
            }
        }
        for (&slab_base, slab_vec) in self.slabs.range(phys_addr..req_end) {
            let slab_end = slab_base.saturating_add(slab_vec.len() as u64);
            let copy_end = req_end.min(slab_end);
            #[allow(clippy::cast_possible_truncation)]
            let dst_off = (slab_base - phys_addr) as usize;
            #[allow(clippy::cast_possible_truncation)]
            let copy_len = (copy_end - slab_base) as usize;
            dst[dst_off..dst_off + copy_len].copy_from_slice(&slab_vec[..copy_len]);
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
            dst[dst_off..dst_off + copy_len].copy_from_slice(&page[page_off..page_off + copy_len]);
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
    #[allow(clippy::indexing_slicing)]
    pub fn hash_range_fnv1a64(&self, phys_addr: u64, len: usize, seed: u64) -> u64 {
        let mut h = seed;
        let mut buf = [0_u8; HBM_PAGE_BYTES];
        let mut cursor = phys_addr;
        let mut rem = len;
        while rem > 0 {
            let chunk = rem.min(HBM_PAGE_BYTES);
            self.read_into(cursor, &mut buf[..chunk]);
            let slice = &buf[..chunk];
            for word in slice.chunks_exact(8) {
                let mut w8 = [0_u8; 8];
                w8.copy_from_slice(word);
                h ^= u64::from_le_bytes(w8);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            let tail_start = (chunk / 8) * 8;
            for &b in &slice[tail_start..] {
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

/// Fingerprint lookup key for [`DecodedImemProgramCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DecodedImemCacheKey {
    /// Physical HBM base address of the binary `IMEM` bitstream.
    pub imem_iova: u64,
    /// Byte length of the binary `IMEM` bitstream.
    pub imem_byte_len: usize,
    /// Byte length of the optional `CMEM` `.rodata` descriptor payload.
    pub cmem_byte_len: usize,
    /// Generation discriminant (`TpuGeneration as u8`).
    pub generation_code: u8,
    /// 64-bit content hash across `HBM[imem_iova..]` and `HBM[HBM_CMEM_RODATA_BASE..]` for automatic write invalidation.
    pub content_hash64: u64,
}

/// Decoded VLIW + `CMEM` program artifact cached inside [`DecodedImemProgramCache`].
#[derive(Debug, Clone)]
pub struct DecodedImemCacheEntry {
    /// Decoded generation-specific VLIW instruction bundles.
    pub bundles: Vec<LloBundle>,
    /// Deserialized structured `CMEM` [`CompiledProgram`] when valid `.rodata` is present.
    pub rodata_prog: Option<Arc<CompiledProgram>>,
    /// Output `VREG` slot indices extracted from `rodata_prog`.
    pub cmem_output_slots: Vec<u8>,
    /// Precomputed total bundle cycle cost for fast `.rodata` dispatch when profiler tracing is inactive.
    pub precomputed_bundle_cycles: u64,
    /// Precomputed maximum bundle `sync_flag_id` (`>= 1`) across `bundles`.
    pub precomputed_max_sync_flag: u64,
    /// Pre-indexed nested `Cond`/`Case`/`Switch` and `While` sub-computation count inside `rodata_prog`.
    pub preindexed_control_subprograms: usize,
}

/// Counts nested `Cond`/`Case`/`Switch` and `While` sub-programs recursively inside `bundles`
/// when populating [`DecodedImemProgramCache`].
///
/// # Arguments
///
/// * `bundles` - Slice of [`crate::compiler::TpuInstructionBundle`]s to index.
#[must_use]
pub fn count_preindexed_control_branches(
    bundles: &[crate::compiler::TpuInstructionBundle],
) -> usize {
    let mut total = 0_usize;
    for b in bundles {
        for sub in &b.attrs.sub_computations {
            total = total
                .saturating_add(1)
                .saturating_add(count_preindexed_control_branches(sub));
        }
    }
    total
}

/// LRU/fingerprint-keyed cache of decoded `IMEM` VLIW bundles and deserialized `CMEM` programs
/// (`DecodedImemProgramCache`) eliminating per-dispatch `CompiledProgram::deserialize` and VLIW decoding.
#[derive(Debug)]
pub struct DecodedImemProgramCache {
    /// Maximum number of retained [`DecodedImemCacheEntry`] entries before LRU eviction.
    max_entries: usize,
    /// Monotonically advancing access tick counter for deterministic LRU ordering.
    access_tick: u64,
    /// Cached entries mapped to `(last_access_tick, Arc<DecodedImemCacheEntry>)`.
    entries: BTreeMap<DecodedImemCacheKey, (u64, Arc<DecodedImemCacheEntry>)>,
    /// Cumulative cache hit counter.
    hits: u64,
    /// Cumulative cache miss counter.
    misses: u64,
}

impl Default for DecodedImemProgramCache {
    fn default() -> Self {
        Self::new(DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY)
    }
}

impl DecodedImemProgramCache {
    /// Creates an empty [`DecodedImemProgramCache`] bounded to `max_entries.max(1)` entries.
    ///
    /// # Arguments
    ///
    /// * `max_entries` - Maximum number of cached program entries before LRU eviction.
    #[must_use]
    pub const fn new(max_entries: usize) -> Self {
        let cap = if max_entries == 0 { 1 } else { max_entries };
        Self {
            max_entries: cap,
            access_tick: 0,
            entries: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Looks up `key` in the cache, updating its LRU timestamp and incrementing `hits` or `misses`.
    ///
    /// # Arguments
    ///
    /// * `key` - [`DecodedImemCacheKey`] identifying the `IMEM` + `CMEM` snapshot.
    #[must_use]
    pub fn get(&mut self, key: &DecodedImemCacheKey) -> Option<Arc<DecodedImemCacheEntry>> {
        self.access_tick = self.access_tick.wrapping_add(1);
        let tick = self.access_tick;
        if let Some((last_tick, entry)) = self.entries.get_mut(key) {
            *last_tick = tick;
            self.hits = self.hits.saturating_add(1);
            Some(Arc::clone(entry))
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    /// Inserts `entry` under `key`, evicting the least-recently-used entry if at capacity.
    ///
    /// # Arguments
    ///
    /// * `key` - [`DecodedImemCacheKey`] identifying the `IMEM` + `CMEM` snapshot.
    /// * `entry` - Decoded [`DecodedImemCacheEntry`] to cache.
    pub fn insert(&mut self, key: DecodedImemCacheKey, entry: Arc<DecodedImemCacheEntry>) {
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            self.entries
                .iter()
                .min_by_key(|(_, (tick, _))| *tick)
                .map(|(&k, _)| k)
                .into_iter()
                .for_each(|victim| {
                    self.entries.remove(&victim);
                });
        }
        self.access_tick = self.access_tick.wrapping_add(1);
        self.entries.insert(key, (self.access_tick, entry));
    }

    /// Clears all cached entries and resets hit/miss counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.hits = 0;
        self.misses = 0;
    }

    /// Returns `(entry_count, hits, misses)` telemetry for cache verification.
    #[must_use]
    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.hits, self.misses)
    }
}

/// Computes a 64-bit `(byte_len, fnv1a64)` content key for a serialized CMEM `.rodata` blob.
///
/// # Arguments
///
/// * `cmem_bytes` - Serialized [`CompiledProgram`] byte payload.
fn compute_cmem_rodata_key(cmem_bytes: &[u8]) -> (usize, u64) {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &b in cmem_bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    (cmem_bytes.len(), h)
}

/// Process-wide map from `(byte_len, fnv1a64)` CMEM digest to pre-compiled [`CompiledProgram`].
type PrecompiledCmemMap = BTreeMap<(usize, u64), Arc<CompiledProgram>>;

/// Returns the bounded process-wide pre-compiled CMEM `.rodata` [`CompiledProgram`] cache,
/// avoiding redundant `CompiledProgram::deserialize` re-compilation on first execution.
fn global_precompiled_cmem_cache() -> &'static Mutex<PrecompiledCmemMap> {
    static PRE_CACHE: OnceLock<Mutex<PrecompiledCmemMap>> = OnceLock::new();
    PRE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Pre-registers an already-compiled [`CompiledProgram`] under its serialized `cmem_bytes` digest
/// so the first `IMEM`+`CMEM` dispatch reuses `Arc<CompiledProgram>` without re-running compilation.
///
/// # Arguments
///
/// * `cmem_bytes` - Serialized bytes produced by [`CompiledProgram::serialize`].
/// * `program` - Already-compiled [`CompiledProgram`] corresponding to `cmem_bytes`.
pub fn register_precompiled_cmem_rodata(cmem_bytes: &[u8], program: &CompiledProgram) {
    let key = compute_cmem_rodata_key(cmem_bytes);
    let mut guard = global_precompiled_cmem_cache().lock();
    if !guard.contains_key(&key) {
        if guard.len() >= DEFAULT_IMEM_PROGRAM_CACHE_CAPACITY {
            guard
                .keys()
                .next()
                .copied()
                .into_iter()
                .for_each(|first_key| {
                    guard.remove(&first_key);
                });
        }
        guard.insert(key, Arc::new(program.clone()));
    }
}

/// Returns the process-wide [`DecodedImemProgramCache`].
fn global_imem_program_cache() -> &'static Mutex<DecodedImemProgramCache> {
    static CACHE: OnceLock<Mutex<DecodedImemProgramCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(DecodedImemProgramCache::default()))
}

/// Type alias for pre-decoded resident `(generation_code, imem_slot_iova)` entries.
type ResidentSlotMap = BTreeMap<(u8, u64), Arc<DecodedImemCacheEntry>>;

/// Returns the process-wide `(generation_code, imem_slot_iova)` pre-decoded slot cache for
/// multi-kernel `LinuxDeviceHal` sessions (`imem_iova > HBM_IMEM_TENSORCORE_BASE`).
fn global_resident_imem_slot_cache() -> &'static Mutex<ResidentSlotMap> {
    static SLOT_CACHE: OnceLock<Mutex<ResidentSlotMap>> = OnceLock::new();
    SLOT_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Pre-decodes and registers a dedicated `imem_slot_iova` (`> HBM_IMEM_TENSORCORE_BASE`) entry so
/// multi-kernel training loops (`TorchTPU`) skip per-step H2D `IMEM`/`CMEM` uploads and HBM hashing.
///
/// # Arguments
///
/// * `slot_iova` - Dedicated 4 KiB-aligned `IMEM` slot address (`> 0x0080_0000`).
/// * `generation` - Target [`TpuGeneration`].
/// * `gen_bitstream` - Encoded generation-specific VLIW instruction bytes.
/// * `program` - Compiled [`CompiledProgram`] bound to `slot_iova`.
pub fn register_resident_imem_slot_entry(
    slot_iova: u64,
    generation: TpuGeneration,
    gen_bitstream: &[u8],
    program: &CompiledProgram,
) {
    let bundle_width = generation_bundle_byte_width(generation);
    let bundles: Vec<LloBundle> = gen_bitstream
        .chunks_exact(bundle_width)
        .filter_map(|chunk| decode_bundle_for_generation(generation, chunk).ok())
        .collect();
    let mut precomputed_bundle_cycles = 0_u64;
    let mut precomputed_max_sync_flag = 1_u64;
    for b in &bundles {
        let unit_c: u64 = if b.matrix_slots.iter().any(|m| m.opcode != 0) {
            8
        } else if b.vector_slots.iter().any(|v| v.opcode != 0) {
            2
        } else {
            1
        };
        precomputed_bundle_cycles =
            precomputed_bundle_cycles.saturating_add(unit_c + u64::from(b.stall_cycles));
        if b.dma_slot.sync_flag_id != 0 {
            precomputed_max_sync_flag =
                precomputed_max_sync_flag.max(u64::from(b.dma_slot.sync_flag_id));
        }
    }
    let cmem_output_slots: Vec<u8> = program
        .output_slots
        .iter()
        .map(|&s| u8::try_from(s & 255).unwrap_or(0))
        .collect();
    let preindexed_control_subprograms =
        count_preindexed_control_branches(&program.instruction_bundles);
    let entry = Arc::new(DecodedImemCacheEntry {
        bundles,
        rodata_prog: Some(Arc::new(program.clone())),
        cmem_output_slots,
        precomputed_bundle_cycles,
        precomputed_max_sync_flag,
        preindexed_control_subprograms,
    });
    global_resident_imem_slot_cache()
        .lock()
        .insert((generation as u8, slot_iova), entry);
}

thread_local! {
    /// Per-thread reusable [`TpuCoreVmState`] avoiding 2.5 KiB zero-initialization on `.rodata` dispatches.
    static THREAD_RODATA_CORE_VM: std::cell::RefCell<TpuCoreVmState> =
        const { std::cell::RefCell::new(TpuCoreVmState::new()) };
}

/// 32-byte binary trace record emitted by hardware into `HBM[0x00E0_0000]` (`HardwareTraceRingRecord`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HardwareTraceRingRecord {
    /// Hardware cycle timestamp when the bundle / DMA began execution.
    pub start_cycle: u64,
    /// Retired duration in cycles (`>= 1`).
    pub duration_cycles: u32,
    /// Retired bundle PC offset (`0, 32, 40, 52, 64, ...`).
    pub pc_offset: u32,
    /// Retired matrix + vector FLOPs in this interval.
    pub flops_retired: u64,
    /// HBM / VMEM / ICI bytes transferred in this interval.
    pub hbm_bytes_transferred: u32,
    /// Encoded hardware unit tag (`1 = TC0_VLIW`, `2 = SC_V2_V3`, `3 = HBM_DMA`, `4 = ICI_RDMA`).
    pub unit_tag: u32,
}

impl HardwareTraceRingRecord {
    /// Serializes this 32-byte record to little-endian wire bytes.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 32] {
        let start_b = self.start_cycle.to_le_bytes();
        let dur_b = self.duration_cycles.to_le_bytes();
        let pc_b = self.pc_offset.to_le_bytes();
        let flops_b = self.flops_retired.to_le_bytes();
        let bytes_b = self.hbm_bytes_transferred.to_le_bytes();
        let unit_b = self.unit_tag.to_le_bytes();
        [
            start_b[0], start_b[1], start_b[2], start_b[3], start_b[4], start_b[5], start_b[6],
            start_b[7], dur_b[0], dur_b[1], dur_b[2], dur_b[3], pc_b[0], pc_b[1], pc_b[2], pc_b[3],
            flops_b[0], flops_b[1], flops_b[2], flops_b[3], flops_b[4], flops_b[5], flops_b[6],
            flops_b[7], bytes_b[0], bytes_b[1], bytes_b[2], bytes_b[3], unit_b[0], unit_b[1],
            unit_b[2], unit_b[3],
        ]
    }

    /// Decodes a 32-byte little-endian slice into a [`HardwareTraceRingRecord`].
    ///
    /// # Arguments
    ///
    /// * `raw` - 32-byte trace ring entry.
    #[must_use]
    pub const fn from_le_bytes(raw: &[u8]) -> Option<Self> {
        let Some(
            &[
                b0,
                b1,
                b2,
                b3,
                b4,
                b5,
                b6,
                b7,
                b8,
                b9,
                b10,
                b11,
                b12,
                b13,
                b14,
                b15,
                b16,
                b17,
                b18,
                b19,
                b20,
                b21,
                b22,
                b23,
                b24,
                b25,
                b26,
                b27,
                b28,
                b29,
                b30,
                b31,
            ],
        ) = raw.first_chunk::<32>()
        else {
            return None;
        };
        Some(Self {
            start_cycle: u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
            duration_cycles: u32::from_le_bytes([b8, b9, b10, b11]),
            pc_offset: u32::from_le_bytes([b12, b13, b14, b15]),
            flops_retired: u64::from_le_bytes([b16, b17, b18, b19, b20, b21, b22, b23]),
            hbm_bytes_transferred: u32::from_le_bytes([b24, b25, b26, b27]),
            unit_tag: u32::from_le_bytes([b28, b29, b30, b31]),
        })
    }
}

/// Shared multi-chip 3D twisted-torus `ICI` RDMA switch fabric (`VirtualIciTorusFabric`).
#[derive(Debug, Default)]
pub struct VirtualIciTorusFabric {
    /// Registered per-device [`SparseHbmStore`] handles keyed by [`DeviceId`].
    chip_hbms: Mutex<BTreeMap<DeviceId, Arc<Mutex<SparseHbmStore>>>>,
    /// Collective mailbox buffers keyed by `(sync_flag_id, device_id)` for multi-chip `AllReduce` / `AllGather`.
    mailboxes: Mutex<BTreeMap<(u32, DeviceId), Vec<u8>>>,
}

impl VirtualIciTorusFabric {
    /// Creates a new [`VirtualIciTorusFabric`].
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            chip_hbms: Mutex::new(BTreeMap::new()),
            mailboxes: Mutex::new(BTreeMap::new()),
        })
    }

    /// Attaches a chip's [`SparseHbmStore`] to the `ICI` fabric under `device_id`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Logical [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    pub fn register_chip(&self, device_id: DeviceId, hbm: Arc<Mutex<SparseHbmStore>>) {
        self.chip_hbms.lock().insert(device_id, hbm);
    }

    /// Performs a zero-copy peer-to-peer `ICI` RDMA DMA transfer from `(src_dev, src_addr)` to `(dst_dev, dst_addr)`.
    ///
    /// # Arguments
    ///
    /// * `src_dev` - Source [`DeviceId`].
    /// * `src_addr` - Source physical HBM byte address.
    /// * `dst_dev` - Destination [`DeviceId`].
    /// * `dst_addr` - Destination physical HBM byte address.
    /// * `len` - Transfer byte length.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if either `src_dev` or `dst_dev` is not attached to the fabric.
    pub fn rdma_copy(
        &self,
        src_dev: DeviceId,
        src_addr: u64,
        dst_dev: DeviceId,
        dst_addr: u64,
        len: usize,
    ) -> LibTpuResult<()> {
        let (src_hbm, dst_hbm) = {
            let guard = self.chip_hbms.lock();
            let s = guard
                .get(&src_dev)
                .cloned()
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: src_dev.0,
                })?;
            let d = guard
                .get(&dst_dev)
                .cloned()
                .ok_or(LibTpuError::DeviceNotFound {
                    device_id: dst_dev.0,
                })?;
            drop(guard);
            (s, d)
        };
        let payload = src_hbm.lock().read_bytes(src_addr, len);
        dst_hbm.lock().write_owned_bytes(dst_addr, payload);
        Ok(())
    }

    /// Posts `local_bytes` to collective `sync_flag_id` for `device_id` and reduces across all currently posted peers
    /// directly over native `F32`/`BF16`/`S32` slices without intermediate `Vec<f64>` round-trips.
    ///
    /// # Arguments
    ///
    /// * `sync_flag_id` - Collective barrier `SyncFlag` ID.
    /// * `device_id` - Participating [`DeviceId`].
    /// * `collective_op` - Collective opcode (`14 = AllReduceSum`, `15 = AllReduceProd`, `16 = AllReduceMax`, `17 = AllReduceMin`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `local_bytes` - Local operand tensor bytes.
    #[must_use]
    pub fn post_and_reduce_collective(
        &self,
        sync_flag_id: u32,
        device_id: DeviceId,
        collective_op: u8,
        elem_type: ElementType,
        local_bytes: &[u8],
    ) -> Vec<u8> {
        let peers: Vec<Vec<u8>> = {
            let mut guard = self.mailboxes.lock();
            guard.insert((sync_flag_id, device_id), local_bytes.to_vec());
            guard
                .iter()
                .filter_map(|(&(sf, _), bytes)| {
                    if sf == sync_flag_id {
                        Some(bytes.clone())
                    } else {
                        None
                    }
                })
                .collect()
        };
        if peers.len() <= 1 {
            return local_bytes.to_vec();
        }
        let red_op = match collective_op {
            15 => CollectiveReductionOp::Product,
            16 => CollectiveReductionOp::Max,
            17 => CollectiveReductionOp::Min,
            _ => CollectiveReductionOp::Sum,
        };
        let mut iter = peers.into_iter();
        let mut acc = iter.next().unwrap_or_default();
        for peer in iter {
            acc = IciCollectiveEngine::reduce_pair_typed(&acc, &peer, elem_type, red_op);
        }
        acc
    }

    /// Executes a hardware [`IciOpticalRdmaRingProgram`] directly between chip [`SparseHbmStore`] instances
    /// attached to this optical ICI torus fabric without host-CPU bounce-buffer staging copies, returning the
    /// final synchronized `SyncFlag` value.
    ///
    /// # Arguments
    ///
    /// * `program` - Synthesized [`IciOpticalRdmaRingProgram`].
    /// * `participants` - Ordered `(DeviceId, src_hbm_addr, dst_hbm_addr)` entries for each participating rank.
    /// * `payload_bytes` - Per-rank input tensor byte length (`src_hbm_addr`).
    /// * `elem_type` - Tensor [`ElementType`].
    /// * `reduction_op` - [`CollectiveReductionOp`] combiner.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::DeviceNotFound`] if any participant [`DeviceId`] is not attached to this fabric.
    pub fn execute_optical_rdma_ring_program(
        &self,
        program: &IciOpticalRdmaRingProgram,
        participants: &[(DeviceId, u64, u64)],
        payload_bytes: usize,
        elem_type: ElementType,
        reduction_op: CollectiveReductionOp,
    ) -> LibTpuResult<u64> {
        let mut hbm_handles = Vec::with_capacity(participants.len());
        {
            let guard = self.chip_hbms.lock();
            for &(dev_id, _, _) in participants {
                let Some(h) = guard.get(&dev_id).cloned() else {
                    drop(guard);
                    return Err(LibTpuError::DeviceNotFound {
                        device_id: dev_id.0,
                    });
                };
                hbm_handles.push(h);
            }
            drop(guard);
        }
        let rank_inputs: Vec<Vec<u8>> = hbm_handles
            .iter()
            .zip(participants.iter())
            .map(|(hbm, &(_, src_addr, _))| hbm.lock().read_bytes(src_addr, payload_bytes))
            .collect();
        let mesh =
            ChipCoordinates::new(u32::try_from(participants.len().max(1)).unwrap_or(1), 1, 1);
        let rank_outputs: Vec<Vec<u8>> = match program.collective_kind {
            IciHardwareCollectiveKind::AllReduce => {
                IciCollectiveEngine::execute_all_reduce_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            IciHardwareCollectiveKind::ReduceScatter => {
                IciCollectiveEngine::execute_reduce_scatter_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                    reduction_op,
                )
                .0
            }
            IciHardwareCollectiveKind::AllGather => {
                IciCollectiveEngine::execute_all_gather_scheduled(
                    IciCollectiveAlgorithm::MultiRing,
                    mesh,
                    &rank_inputs,
                    elem_type,
                )
                .0
            }
            IciHardwareCollectiveKind::AllToAll | IciHardwareCollectiveKind::RaggedAllToAll => {
                IciCollectiveEngine::execute_all_to_all_typed(&rank_inputs, elem_type)
            }
            IciHardwareCollectiveKind::CollectivePermute => {
                let n = rank_inputs.len();
                (0..n)
                    .map(|dst| {
                        let src = (dst + n.saturating_sub(1)) % n.max(1);
                        rank_inputs.get(src).cloned().unwrap_or_default()
                    })
                    .collect()
            }
        };
        for ((hbm, &(_, _, dst_addr)), out_bytes) in hbm_handles
            .iter()
            .zip(participants.iter())
            .zip(rank_outputs.iter())
        {
            hbm.lock().write_bytes(dst_addr, out_bytes);
        }
        Ok(u64::from(program.completion_sync_flag.0))
    }
}

/// Summary metrics produced by [`ArchitecturalBitStreamEngine::execute_from_hbm`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitstreamExecutionSummary {
    /// Total simulated hardware cycles elapsed.
    pub cycles_elapsed: u64,
    /// Number of generation-encoded `TensorCore` VLIW bundles decoded and retired.
    pub tc_bundles_retired: u32,
    /// Number of `SparseCore` V2/V3 instructions decoded and retired.
    pub sc_instructions_retired: u32,
    /// Final `TensorCore` 0 program counter byte offset.
    pub final_pc_bytes: u64,
    /// Highest hardware `SyncFlag` signaled during execution.
    pub final_sync_flag: u64,
    /// Total hardware trace records appended to `HBM[0x00E0_0000]`.
    pub trace_records_emitted: u32,
}

/// Execution dispatch target selected by presence of deserialized `CMEM` `.rodata`.
enum ExecBackend<'a> {
    /// Structured `.rodata` [`CompiledProgram`] evaluated via [`THREAD_RODATA_CORE_VM`].
    Rodata(&'a CompiledProgram),
    /// Raw binary VLIW / `SparseCore` architectural register state machine.
    ArchitecturalVm(Box<TpuCoreVmState>),
}

/// Cycle-accurate binary bitstream engine decoding real `jfc..iwc` and `SparseCore` V2/V3
/// instructions directly from virtual HBM (`ArchitecturalBitStreamEngine`).
#[derive(Debug, Default)]
pub struct ArchitecturalBitStreamEngine;

impl ArchitecturalBitStreamEngine {
    /// Increments the active hardware profiler session counter so per-bundle `HardwareTraceRingRecord`
    /// entries are serialized into `HBM[0x00E0_0000]`.
    pub fn begin_profiler_session() {
        let _guard = PROFILER_SESSION_LOCK.lock();
        let cur = ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed);
        ACTIVE_PROFILER_SESSIONS.store(cur.saturating_add(1), Ordering::Relaxed);
    }

    /// Decrements the active hardware profiler session counter (saturating at `0`).
    pub fn end_profiler_session() {
        let _guard = PROFILER_SESSION_LOCK.lock();
        let cur = ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed);
        ACTIVE_PROFILER_SESSIONS.store(cur.saturating_sub(1), Ordering::Relaxed);
    }

    /// Returns the number of currently active hardware profiler sessions.
    #[must_use]
    pub fn active_profiler_sessions() -> u32 {
        ACTIVE_PROFILER_SESSIONS.load(Ordering::Relaxed)
    }

    /// Returns `(entry_count, hits, misses)` telemetry from the global [`DecodedImemProgramCache`].
    #[must_use]
    pub fn program_cache_stats() -> (usize, u64, u64) {
        global_imem_program_cache().lock().stats()
    }

    /// Clears all entries and resets counters in the global [`DecodedImemProgramCache`].
    pub fn clear_program_cache() {
        global_imem_program_cache().lock().clear();
    }

    /// Returns `true` when every instruction in `prog` is strictly elementwise (or a 1-element scalar
    /// constant/broadcast) over `elem_count` elements with no cross-element dependencies.
    ///
    /// # Arguments
    ///
    /// * `prog` - Candidate [`CompiledProgram`].
    /// * `elem_count` - Full output element count (`>= 1`).
    #[allow(clippy::too_many_lines)]
    fn is_pure_periodic_elementwise_program(prog: &CompiledProgram, elem_count: usize) -> bool {
        use crate::compiler::TpuOpCode;
        if prog.instruction_bundles.is_empty() || prog.output_shapes.len() != 1 {
            return false;
        }
        prog.instruction_bundles.iter().all(|b| {
            if matches!(
                b.opcode,
                TpuOpCode::OutboundDma
                    | TpuOpCode::WaitDma
                    | TpuOpCode::OptimizationBarrier
                    | TpuOpCode::AfterAll
            ) {
                return true;
            }
            if !b.attrs.extra_output_shapes.is_empty()
                || !b.attrs.sub_computations.is_empty()
                || !b.attrs.reduce_dims.is_empty()
            {
                return false;
            }
            let shapes_ok = b
                .attrs
                .input_shapes
                .iter()
                .chain(b.attrs.output_shape.iter())
                .all(|s| {
                    let c = s.element_count();
                    c == 1 || c == elem_count
                });
            if !shapes_ok {
                return false;
            }
            match b.opcode {
                TpuOpCode::Constant
                | TpuOpCode::Convert
                | TpuOpCode::BitcastConvert
                | TpuOpCode::Reshape
                | TpuOpCode::Identity
                | TpuOpCode::AddF32
                | TpuOpCode::AddS32
                | TpuOpCode::SubF32
                | TpuOpCode::MulF32
                | TpuOpCode::DivF32
                | TpuOpCode::Rem
                | TpuOpCode::MaxF32
                | TpuOpCode::MinF32
                | TpuOpCode::NegF32
                | TpuOpCode::Abs
                | TpuOpCode::ExpF32
                | TpuOpCode::Expm1
                | TpuOpCode::Log
                | TpuOpCode::Log1p
                | TpuOpCode::TanhF32
                | TpuOpCode::Logistic
                | TpuOpCode::Sqrt
                | TpuOpCode::Rsqrt
                | TpuOpCode::Cbrt
                | TpuOpCode::Sine
                | TpuOpCode::Cosine
                | TpuOpCode::Tan
                | TpuOpCode::Floor
                | TpuOpCode::Ceil
                | TpuOpCode::RoundNearestEven
                | TpuOpCode::RoundNearestAfz
                | TpuOpCode::Sign
                | TpuOpCode::IsFinite
                | TpuOpCode::Atan2
                | TpuOpCode::Pow
                | TpuOpCode::Erf
                | TpuOpCode::Erfc
                | TpuOpCode::ErfInv
                | TpuOpCode::Sinh
                | TpuOpCode::Cosh
                | TpuOpCode::Asinh
                | TpuOpCode::Acosh
                | TpuOpCode::Atanh
                | TpuOpCode::Asin
                | TpuOpCode::Acos
                | TpuOpCode::Atan
                | TpuOpCode::NextAfter
                | TpuOpCode::ShiftLeft
                | TpuOpCode::ShiftRightArithmetic
                | TpuOpCode::ShiftRightLogical
                | TpuOpCode::PopulationCount
                | TpuOpCode::CountLeadingZeros
                | TpuOpCode::CompareEq
                | TpuOpCode::CompareLt
                | TpuOpCode::CompareGt
                | TpuOpCode::And
                | TpuOpCode::Or
                | TpuOpCode::XorBytes
                | TpuOpCode::Not
                | TpuOpCode::Select
                | TpuOpCode::Clamp => true,
                TpuOpCode::BroadcastInDim => {
                    b.attrs.broadcast_dims.is_empty()
                        && b.attrs
                            .input_shapes
                            .first()
                            .is_some_and(|s| s.element_count() == 1)
                }
                TpuOpCode::FusedElementwise => b.attrs.fused_dag.as_ref().is_some_and(|dag| {
                    dag.output_elems == elem_count
                        && dag.external_strides.iter().all(|st| {
                            st.mod_len == 1 || (st.repeat_inner == 1 && st.mod_len == elem_count)
                        })
                }),
                _ => false,
            }
        })
    }

    /// Clones `prog` with every `elem_count`-sized tensor shape and fused stride rewritten to 1D `[period]`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Source pure-elementwise [`CompiledProgram`].
    /// * `elem_count` - Full tensor element count being compressed.
    /// * `period` - Fundamental period element count (`1..=4096`).
    fn resize_periodic_program(
        prog: &CompiledProgram,
        elem_count: usize,
        period: usize,
    ) -> CompiledProgram {
        let p_i64 = i64::try_from(period).unwrap_or(1);
        let rewrite_shape = |sh: &mut crate::types::Shape| {
            if sh.element_count() == elem_count {
                sh.dims = vec![p_i64];
                sh.dynamic_dims = vec![false];
                sh.layout =
                    crate::types::MemoryLayout::default_tpu_tiled_for_type(1, sh.element_type);
            }
        };
        let mut mini = prog.clone();
        mini.instruction_bundles.retain(|b| {
            !matches!(
                b.opcode,
                crate::compiler::TpuOpCode::OutboundDma
                    | crate::compiler::TpuOpCode::WaitDma
                    | crate::compiler::TpuOpCode::OptimizationBarrier
                    | crate::compiler::TpuOpCode::AfterAll
            )
        });
        for sh in &mut mini.parameter_shapes {
            rewrite_shape(sh);
        }
        for sh in &mut mini.output_shapes {
            rewrite_shape(sh);
        }
        for b in &mut mini.instruction_bundles {
            for sh in &mut b.attrs.input_shapes {
                rewrite_shape(sh);
            }
            if let Some(ref mut out_sh) = b.attrs.output_shape {
                rewrite_shape(out_sh);
            }
            if let Some(ref mut dag) = b.attrs.fused_dag {
                dag.output_elems = period;
                for st in &mut dag.external_strides {
                    if st.repeat_inner == 1 && st.mod_len == elem_count {
                        st.mod_len = period;
                    } else if st.mod_len == 1 && st.repeat_inner == elem_count {
                        st.repeat_inner = period;
                    }
                }
            }
        }
        mini
    }

    /// Decodes a positive integer divisor in `1..=4096` from raw 32-bit scalar bytes.
    ///
    /// # Arguments
    ///
    /// * `et` - Scalar [`ElementType`] (`S32`, `U32`, or `F32`).
    /// * `raw` - Raw little-endian scalar bytes (`>= 4` bytes).
    fn decode_positive_divisor_scalar(et: ElementType, raw: &[u8]) -> Option<usize> {
        let &b4 = raw.first_chunk::<4>()?;
        if matches!(et, ElementType::S32 | ElementType::U32) {
            return usize::try_from(i32::from_le_bytes(b4))
                .ok()
                .filter(|&d| (1..=4096).contains(&d));
        }
        if et == ElementType::F32 {
            let fv = f32::from_le_bytes(b4);
            if fv.is_finite() && (1.0..=4096.0).contains(&fv) && fv.fract() == 0.0 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let d = fv as usize;
                return Some(d);
            }
        }
        None
    }

    /// Traces `slot` backwards through scalar broadcast/convert/select-guard bundles (or a 1-element
    /// scalar parameter slot) to a positive integer divisor in `1..=4096`.
    ///
    /// # Arguments
    ///
    /// * `prog` - Enclosing [`CompiledProgram`].
    /// * `slot` - Starting RHS divisor register slot.
    /// * `scalar_params` - Raw bytes for each parameter slot (`empty` for the periodic tensor slot).
    fn trace_positive_constant_divisor(
        prog: &CompiledProgram,
        mut slot: usize,
        scalar_params: &[Vec<u8>],
    ) -> Option<usize> {
        use crate::compiler::TpuOpCode;
        for _ in 0..8_usize {
            if slot < prog.parameter_shapes.len()
                && let (Some(sh), Some(raw)) =
                    (prog.parameter_shapes.get(slot), scalar_params.get(slot))
                && sh.element_count() == 1
                && !raw.is_empty()
            {
                return Self::decode_positive_divisor_scalar(sh.element_type, raw);
            }
            let b = prog.instruction_bundles.iter().find(|cand| {
                !matches!(
                    cand.opcode,
                    TpuOpCode::OutboundDma
                        | TpuOpCode::WaitDma
                        | TpuOpCode::OptimizationBarrier
                        | TpuOpCode::AfterAll
                ) && cand.output_slot == slot
            })?;
            match b.opcode {
                TpuOpCode::BroadcastInDim | TpuOpCode::Convert | TpuOpCode::Identity => {
                    slot = *b.operand_slots.first()?;
                }
                TpuOpCode::Select if b.operand_slots.len() == 3 => {
                    slot = *b.operand_slots.get(2)?;
                }
                TpuOpCode::Constant => {
                    let et = b
                        .attrs
                        .output_shape
                        .as_ref()
                        .map_or(ElementType::S32, |s| s.element_type);
                    return Self::decode_positive_divisor_scalar(et, &b.attrs.constant_bytes);
                }
                _ => return None,
            }
        }
        None
    }

    /// Extracts a positive integer modulus `1..=4096` when `prog` computes `param[periodic_slot] % d`
    /// followed only by elementwise post-processing.
    ///
    /// # Arguments
    ///
    /// * `prog` - Candidate [`CompiledProgram`].
    /// * `periodic_slot` - Parameter index holding the unreduced `Iota` [`PeriodicHbmSlab`].
    /// * `scalar_params` - Raw bytes for 1-element scalar parameter slots.
    fn extract_positive_rem_divisor(
        prog: &CompiledProgram,
        periodic_slot: usize,
        scalar_params: &[Vec<u8>],
    ) -> Option<usize> {
        use crate::compiler::{FusedOperandSource, TpuOpCode};
        for b in &prog.instruction_bundles {
            if b.opcode == TpuOpCode::Rem && b.operand_slots.first() == Some(&periodic_slot) {
                let rhs_slot = *b.operand_slots.get(1)?;
                return Self::trace_positive_constant_divisor(prog, rhs_slot, scalar_params);
            }
            if b.opcode == TpuOpCode::FusedElementwise
                && let Some(ref dag) = b.attrs.fused_dag
            {
                for micro in &dag.ops {
                    if micro.opcode == TpuOpCode::Rem
                        && let FusedOperandSource::ExternalInput(ext0) = micro.src0
                        && b.operand_slots.get(usize::from(ext0)) == Some(&periodic_slot)
                    {
                        match micro.src1 {
                            FusedOperandSource::InlineConstF32(bits) => {
                                let fv = f32::from_bits(bits);
                                if fv.is_finite()
                                    && (1.0..=4096.0).contains(&fv)
                                    && fv.fract() == 0.0
                                {
                                    #[allow(
                                        clippy::cast_possible_truncation,
                                        clippy::cast_sign_loss
                                    )]
                                    let d = fv as usize;
                                    return Some(d);
                                }
                            }
                            FusedOperandSource::ExternalInput(ext1) => {
                                let rhs_slot = *b.operand_slots.get(usize::from(ext1))?;
                                return Self::trace_positive_constant_divisor(
                                    prog,
                                    rhs_slot,
                                    scalar_params,
                                );
                            }
                            FusedOperandSource::LocalReg(_) => {}
                        }
                    }
                }
            }
        }
        None
    }

    /// Evaluates or advances a deferred [`PeriodicHbmSlab`] initialization pipeline (`>= 16 MiB`)
    /// without allocating intermediate full-size DRAM slabs.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Active `.rodata` [`CompiledProgram`].
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter extents.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output extents.
    #[allow(clippy::too_many_lines)]
    fn try_step_periodic_hbm_slab(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
    ) -> bool {
        use crate::compiler::TpuOpCode;
        let &[(out_addr, out_len)] = outputs else {
            return false;
        };
        let [out_sh] = rodata_prog.output_shapes.as_slice() else {
            return false;
        };
        let page_mask = (HBM_PAGE_BYTES as u64) - 1;
        if out_addr == 0
            || out_len < MIN_PERIODIC_SLAB_BYTES
            || (out_addr & page_mask) != 0
            || (out_len & (HBM_PAGE_BYTES - 1)) != 0
        {
            return false;
        }
        let out_elem_bytes = out_sh.element_type.byte_size();
        let elem_count = out_sh.element_count();
        if !matches!(out_elem_bytes, 1 | 2 | 4)
            || elem_count == 0
            || elem_count.saturating_mul(out_elem_bytes) != out_len
        {
            return false;
        }

        if inputs.is_empty() {
            let mut compute_iter = rodata_prog.instruction_bundles.iter().filter(|b| {
                !matches!(
                    b.opcode,
                    TpuOpCode::OutboundDma
                        | TpuOpCode::WaitDma
                        | TpuOpCode::OptimizationBarrier
                        | TpuOpCode::AfterAll
                )
            });
            if let (Some(b), None) = (compute_iter.next(), compute_iter.next())
                && b.opcode == TpuOpCode::Iota
                && matches!(
                    out_sh.element_type,
                    ElementType::S32 | ElementType::U32 | ElementType::F32
                )
                && i32::try_from(elem_count).is_ok()
            {
                let axis = b.attrs.iota_dim.min(out_sh.rank().saturating_sub(1));
                let axis_len = out_sh
                    .dims
                    .get(axis)
                    .and_then(|&d| usize::try_from(d).ok())
                    .unwrap_or(elem_count)
                    .max(1);
                let inner_stride = out_sh
                    .dims
                    .get(axis.saturating_add(1)..)
                    .unwrap_or(&[])
                    .iter()
                    .fold(1_usize, |acc, &d| {
                        acc.saturating_mul(usize::try_from(d).unwrap_or(1).max(1))
                    });
                if inner_stride == 1 && axis_len >= elem_count {
                    hbm.lock().insert_periodic_slab(
                        out_addr,
                        PeriodicHbmSlab {
                            elem_count,
                            elem_bytes: 4,
                            period_elems: 0,
                            root_is_f32: out_sh.element_type == ElementType::F32,
                            period_bytes: Vec::new(),
                        },
                    );
                    return true;
                }
            }
            if Self::is_pure_periodic_elementwise_program(rodata_prog, elem_count) {
                let mini = Self::resize_periodic_program(rodata_prog, elem_count, 1);
                let tile = THREAD_RODATA_CORE_VM.with(|cell| {
                    cell.borrow_mut()
                        .execute_compiled_program_borrowed_slices(&mini, &[], 1)
                        .ok()
                        .and_then(|mut outs| outs.pop())
                        .unwrap_or_default()
                });
                if tile.len() == out_elem_bytes {
                    let next_slab = PeriodicHbmSlab {
                        elem_count,
                        elem_bytes: out_elem_bytes,
                        period_elems: 1,
                        root_is_f32: false,
                        period_bytes: tile,
                    };
                    if out_elem_bytes <= 2 {
                        let mat = next_slab.materialize_vec();
                        hbm.lock().write_owned_bytes(out_addr, mat);
                    } else {
                        hbm.lock().insert_periodic_slab(out_addr, next_slab);
                    }
                    return true;
                }
            }
            return false;
        }

        if inputs.len() > 8 || inputs.len() != rodata_prog.parameter_shapes.len() {
            return false;
        }
        if !Self::is_pure_periodic_elementwise_program(rodata_prog, elem_count) {
            return false;
        }
        let mut periodic_slot_opt: Option<(usize, PeriodicHbmSlab)> = None;
        let mut scalar_params: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());
        {
            let guard = hbm.lock();
            for (p_idx, (&(in_addr, in_len), p_sh)) in
                inputs.iter().zip(&rodata_prog.parameter_shapes).enumerate()
            {
                let p_elems = p_sh.element_count();
                if p_elems == elem_count {
                    if periodic_slot_opt.is_some() {
                        return false;
                    }
                    let Some(ps) = guard
                        .periodic_slabs
                        .get(&in_addr)
                        .filter(|ps| ps.byte_len() == in_len && ps.elem_count == elem_count)
                        .cloned()
                    else {
                        return false;
                    };
                    periodic_slot_opt = Some((p_idx, ps));
                    scalar_params.push(Vec::new());
                } else if p_elems == 1 && in_addr != 0 && (1..=16).contains(&in_len) {
                    let mut s_buf = vec![0_u8; in_len];
                    guard.read_into(in_addr, &mut s_buf);
                    scalar_params.push(s_buf);
                } else {
                    return false;
                }
            }
            drop(guard);
        }
        let Some((periodic_slot, in_slab)) = periodic_slot_opt else {
            return false;
        };

        let (period, seed_bytes) = if in_slab.period_elems == 0 {
            if in_slab.root_is_f32 && elem_count > 16_777_216 {
                return false;
            }
            let Some(d) =
                Self::extract_positive_rem_divisor(rodata_prog, periodic_slot, &scalar_params)
            else {
                return false;
            };
            let mut seed = Vec::with_capacity(d * 4);
            for i in 0..d {
                if in_slab.root_is_f32 {
                    #[allow(clippy::cast_precision_loss)]
                    let fv = i as f32;
                    seed.extend_from_slice(&fv.to_le_bytes());
                } else {
                    let iv = i32::try_from(i).unwrap_or(0);
                    seed.extend_from_slice(&iv.to_le_bytes());
                }
            }
            (d, seed)
        } else {
            (in_slab.period_elems, in_slab.period_bytes)
        };

        let mini = Self::resize_periodic_program(rodata_prog, elem_count, period);
        let mut mini_slices: smallvec::SmallVec<[&[u8]; 8]> =
            smallvec::SmallVec::with_capacity(inputs.len());
        for (p_idx, s_raw) in scalar_params.iter().enumerate() {
            if p_idx == periodic_slot {
                mini_slices.push(seed_bytes.as_slice());
            } else {
                mini_slices.push(s_raw.as_slice());
            }
        }
        let new_tile = THREAD_RODATA_CORE_VM.with(|cell| {
            cell.borrow_mut()
                .execute_compiled_program_borrowed_slices(&mini, &mini_slices, 1)
                .ok()
                .and_then(|mut outs| outs.pop())
                .unwrap_or_default()
        });
        if new_tile.len() == period.saturating_mul(out_elem_bytes) {
            let next_slab = PeriodicHbmSlab {
                elem_count,
                elem_bytes: out_elem_bytes,
                period_elems: period,
                root_is_f32: false,
                period_bytes: new_tile,
            };
            if out_elem_bytes <= 2 {
                let mat = next_slab.materialize_vec();
                hbm.lock().write_owned_bytes(out_addr, mat);
            } else {
                hbm.lock().insert_periodic_slab(out_addr, next_slab);
            }
            return true;
        }
        false
    }

    /// Attempts zero-copy execution of `rodata_prog` by borrowing contiguous huge-slab inputs
    /// directly from `hbm` (`SparseHbmStore::contiguous_slice`), avoiding `64 MiB`–`1.07 GiB`
    /// per-step input copies for `SparseCoreEmbeddingUpdateFused` and `SlicedDiagonalDot`.
    ///
    /// # Arguments
    ///
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `rodata_prog` - Compiled program containing fused `SparseCore` or sliced-dot ops.
    /// * `inputs` - `(input_hbm_addr, input_byte_len)` parameter extents.
    /// * `outputs` - `(output_hbm_addr, output_byte_len)` output extents (detecting in-place donated HBM slabs).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if the fused kernel reports a bounds or runtime error (e.g.,
    /// [`LibTpuError::EmbeddingScatterBoundsError`]).
    #[allow(clippy::type_complexity)]
    fn try_execute_rodata_borrowed_slices(
        hbm: &Arc<Mutex<SparseHbmStore>>,
        rodata_prog: &CompiledProgram,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
    ) -> LibTpuResult<Option<(Vec<Vec<u8>>, Vec<bool>)>> {
        let num_outputs = outputs.len();
        let mut owned_fallbacks: Vec<Vec<u8>> = (0..inputs.len()).map(|_| Vec::new()).collect();
        let mut donated_param_to_out: Vec<Option<usize>> = vec![None; inputs.len()];
        let hbm_guard = hbm.lock();
        for (idx, &(addr, len)) in inputs.iter().enumerate() {
            if addr == 0 || len == 0 {
                continue;
            }
            if hbm_guard.contiguous_slice(addr, len).is_some() {
                let matched_out = outputs
                    .iter()
                    .position(|&(out_addr, out_len)| out_addr == addr && out_len == len);
                if let Some(out_idx) = matched_out
                    && inputs
                        .iter()
                        .enumerate()
                        .all(|(other, &(oa, _))| other == idx || oa != addr)
                    && outputs
                        .iter()
                        .enumerate()
                        .all(|(other, &(oa, _))| other == out_idx || oa != addr)
                {
                    donated_param_to_out
                        .get_mut(idx)
                        .into_iter()
                        .for_each(|slot| *slot = Some(out_idx));
                }
            } else {
                if len > 4 * 1024 * 1024 {
                    drop(hbm_guard);
                    return Ok(None);
                }
                owned_fallbacks.get_mut(idx).into_iter().for_each(|buf| {
                    buf.resize(len, 0_u8);
                    hbm_guard.read_into(addr, buf);
                });
            }
        }
        let mut slice_refs: Vec<&[u8]> = Vec::with_capacity(inputs.len());
        for (idx, &(addr, len)) in inputs.iter().enumerate() {
            if addr == 0 || len == 0 {
                slice_refs.push(&[]);
            } else if let Some(sl) = hbm_guard.contiguous_slice(addr, len) {
                slice_refs.push(sl);
            } else {
                slice_refs.push(owned_fallbacks.get(idx).map_or(&[], Vec::as_slice));
            }
        }
        let (outs, pending_in_place) = THREAD_RODATA_CORE_VM.with(|cell| {
            cell.borrow_mut()
                .execute_compiled_program_borrowed_slices_with_donations(
                    rodata_prog,
                    &slice_refs,
                    num_outputs,
                    &donated_param_to_out,
                )
        })?;
        drop(slice_refs);
        drop(hbm_guard);

        let mut mutated_in_place_mask = vec![false; num_outputs];
        if !pending_in_place.is_empty() {
            let mut hbm_write = hbm.lock();
            for mut_op in &pending_in_place {
                inputs
                    .get(mut_op.donated_input_param_index)
                    .and_then(|&(addr, len)| hbm_write.contiguous_slice_mut(addr, len))
                    .into_iter()
                    .for_each(|dst_sl| {
                        crate::hal::SimulatedTpuHal::apply_validated_sparsecore_update_in_place(
                            &mut_op.attr,
                            mut_op.elem_type,
                            dst_sl,
                            &mut_op.validated_ids,
                            &mut_op.step_bytes,
                            mut_op.reduce_op,
                        );
                        mutated_in_place_mask
                            .get_mut(mut_op.donated_output_index)
                            .into_iter()
                            .for_each(|m| *m = true);
                    });
            }
        }
        Ok(Some((outs, mutated_in_place_mask)))
    }

    /// Fetches, decodes, and executes the relocated binary VLIW bitstream at `HBM[imem_iova]`
    /// (plus optional `.rodata` CMEM descriptors at `HBM[0x00A0_0000]` and `SparseCore` V2/V3
    /// stream at `HBM[0x00C0_0000]`) directly over `hbm`.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Executing [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `fabric` - Optional [`VirtualIciTorusFabric`] for cross-chip collectives.
    /// * `imem_iova` - Physical HBM base address of the binary VLIW bitstream (`0x0080_0000`).
    /// * `imem_byte_len` - Byte length of the binary VLIW bitstream.
    /// * `cmem_byte_len` - Optional byte length of the CMEM `.rodata` descriptor segment at `0x00A0_0000`.
    /// * `sc_imem_byte_len` - Optional byte length of the `SparseCore` V2/V3 bitstream at `0x00C0_0000`.
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` pairs read from BAR2.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` pairs read from BAR2.
    /// * `base_cycle` - Starting hardware cycle counter.
    /// * `trace_cursor` - Current write index in the HBM trace ring (`0..1024`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binary VLIW or `SparseCore` `HighwayHash64` / header decoding fails.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_from_hbm(
        generation: TpuGeneration,
        device_id: DeviceId,
        hbm: &Arc<Mutex<SparseHbmStore>>,
        fabric: Option<&VirtualIciTorusFabric>,
        imem_iova: u64,
        imem_byte_len: usize,
        cmem_byte_len: usize,
        sc_imem_byte_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        base_cycle: u64,
        trace_cursor: &mut u32,
    ) -> LibTpuResult<BitstreamExecutionSummary> {
        Self::execute_from_hbm_with_cached_outputs(
            generation,
            device_id,
            hbm,
            fabric,
            imem_iova,
            imem_byte_len,
            cmem_byte_len,
            sc_imem_byte_len,
            inputs,
            outputs,
            base_cycle,
            trace_cursor,
            0,
        )
        .map(|(summary, _)| summary)
    }

    /// Executes an HBM-resident VLIW + `SparseCore` bitstream and optionally captures output byte
    /// vectors (`<= max_cached_bytes`) inline before recycling scratch buffers so immediate host
    /// readouts (`PJRT_Buffer_ToHostBuffer`) bypass follow-up `D2H` page-table round-trips.
    ///
    /// # Arguments
    ///
    /// * `generation` - Target [`TpuGeneration`].
    /// * `device_id` - Executing [`DeviceId`].
    /// * `hbm` - Shared [`SparseHbmStore`].
    /// * `fabric` - Optional [`VirtualIciTorusFabric`] for cross-chip collectives.
    /// * `imem_iova` - Physical HBM base address of the binary VLIW bitstream (`0x0080_0000`).
    /// * `imem_byte_len` - Byte length of the binary VLIW bitstream.
    /// * `cmem_byte_len` - Optional byte length of the CMEM `.rodata` descriptor segment at `0x00A0_0000`.
    /// * `sc_imem_byte_len` - Optional byte length of the `SparseCore` V2/V3 bitstream at `0x00C0_0000`.
    /// * `inputs` - Slice of `(input_hbm_addr, input_byte_len)` pairs read from BAR2.
    /// * `outputs` - Slice of `(output_hbm_addr, output_byte_len)` pairs read from BAR2.
    /// * `base_cycle` - Starting hardware cycle counter.
    /// * `trace_cursor` - Current write index in the HBM trace ring (`0..1024`).
    /// * `max_cached_bytes` - Maximum byte size per output eligible for inline host caching (`0` disables caching).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if binary VLIW or `SparseCore` `HighwayHash64` / header decoding fails.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::cast_possible_truncation
    )]
    pub fn execute_from_hbm_with_cached_outputs(
        generation: TpuGeneration,
        device_id: DeviceId,
        hbm: &Arc<Mutex<SparseHbmStore>>,
        fabric: Option<&VirtualIciTorusFabric>,
        imem_iova: u64,
        imem_byte_len: usize,
        cmem_byte_len: usize,
        sc_imem_byte_len: usize,
        inputs: &[(u64, usize)],
        outputs: &[(u64, usize)],
        base_cycle: u64,
        trace_cursor: &mut u32,
        max_cached_bytes: usize,
    ) -> LibTpuResult<(
        BitstreamExecutionSummary,
        Option<crate::hal::CachedProgramOutputs>,
    )> {
        let bundle_width = generation_bundle_byte_width(generation);
        let hw_chunk_width = crate::compiler::isa::DeepseaIsaFamily::from_generation(generation)
            .hbm_chunk_byte_width();
        if imem_byte_len == 0
            || ((imem_byte_len % bundle_width) != 0 && (imem_byte_len % hw_chunk_width) != 0)
        {
            return Err(LibTpuError::VliwIsaCodecError {
                generation_code: "imem_fetch",
                bundle_offset: 0,
                reason: format!(
                    "HBM IMEM byte length {imem_byte_len} is not a positive multiple of {bundle_width} or {hw_chunk_width}"
                ),
            });
        }

        // 1. Fast O(1) resident-slot lookup (`imem_iova > HBM_IMEM_TENSORCORE_BASE`) or HBM content fingerprint
        let slot_fast_hit = (imem_iova > HBM_IMEM_TENSORCORE_BASE)
            .then(|| {
                global_resident_imem_slot_cache()
                    .lock()
                    .get(&(generation as u8, imem_iova))
                    .cloned()
            })
            .flatten();
        let used_resident_slot_fast_hit = slot_fast_hit.is_some();
        let decoded_entry = if let Some(slot_hit) = slot_fast_hit {
            slot_hit
        } else {
            let content_hash64 =
                hbm.lock()
                    .imem_cmem_content_hash64(imem_iova, imem_byte_len, cmem_byte_len);
            let cache_key = DecodedImemCacheKey {
                imem_iova,
                imem_byte_len,
                cmem_byte_len,
                generation_code: generation as u8,
                content_hash64,
            };
            let cached_opt = global_imem_program_cache().lock().get(&cache_key);
            if let Some(hit) = cached_opt {
                hit
            } else {
                let (raw_imem, cmem_blob) = {
                    let hbm_guard = hbm.lock();
                    let im = hbm_guard.read_bytes(imem_iova, imem_byte_len);
                    let cm = if cmem_byte_len > 0 {
                        hbm_guard.read_bytes(HBM_CMEM_RODATA_BASE, cmem_byte_len)
                    } else {
                        Vec::new()
                    };
                    (im, cm)
                };
                let bundles: Vec<LloBundle> =
                    crate::compiler::isa::decode_hardware_or_legacy_imem_for_generation(
                        generation, &raw_imem,
                    )
                    .map_err(|e| LibTpuError::VliwIsaCodecError {
                        generation_code: "imem_decode",
                        bundle_offset: 0,
                        reason: e.to_string(),
                    })?;
                let mut cmem_output_slots: Vec<u8> = Vec::new();
                let rodata_prog = if cmem_byte_len > 0 {
                    let pre_hit = global_precompiled_cmem_cache()
                        .lock()
                        .get(&compute_cmem_rodata_key(&cmem_blob))
                        .cloned();
                    if let Some(arc_prog) = pre_hit {
                        for &slot in &arc_prog.output_slots {
                            cmem_output_slots.push((slot & 255) as u8);
                        }
                        Some(arc_prog)
                    } else if let Ok(prog) = CompiledProgram::deserialize(&cmem_blob) {
                        for &slot in &prog.output_slots {
                            cmem_output_slots.push((slot & 255) as u8);
                        }
                        Some(Arc::new(prog))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut precomputed_bundle_cycles = 0_u64;
                let mut precomputed_max_sync_flag = 1_u64;
                for b in &bundles {
                    let unit_c: u64 = if b.matrix_slots.iter().any(|m| m.opcode != 0) {
                        8
                    } else if b.vector_slots.iter().any(|v| v.opcode != 0) {
                        2
                    } else {
                        1
                    };
                    precomputed_bundle_cycles = precomputed_bundle_cycles
                        .saturating_add(unit_c + u64::from(b.stall_cycles));
                    if b.dma_slot.sync_flag_id != 0 {
                        precomputed_max_sync_flag =
                            precomputed_max_sync_flag.max(u64::from(b.dma_slot.sync_flag_id));
                    }
                }
                let preindexed_control_subprograms = rodata_prog.as_ref().map_or(0, |p| {
                    count_preindexed_control_branches(&p.instruction_bundles)
                });
                let entry = Arc::new(DecodedImemCacheEntry {
                    bundles,
                    rodata_prog,
                    cmem_output_slots,
                    precomputed_bundle_cycles,
                    precomputed_max_sync_flag,
                    preindexed_control_subprograms,
                });
                global_imem_program_cache()
                    .lock()
                    .insert(cache_key, Arc::clone(&entry));
                entry
            }
        };

        let bundles = &decoded_entry.bundles;
        let record_trace_ring = Self::active_profiler_sessions() > 0;

        // 2. Stage input HBM slices into pooled `TypedRegisterSlot`s (when `.rodata` is active) or architectural VREG tiles
        let mut exec_backend = decoded_entry.rodata_prog.as_deref().map_or_else(
            || ExecBackend::ArchitecturalVm(Box::default()),
            ExecBackend::Rodata,
        );
        let mut precomputed_zero_copy_outs: Option<(Vec<Vec<u8>>, Vec<bool>)> = None;
        let mut typed_rodata_inputs: Vec<TypedRegisterSlot> = match exec_backend {
            ExecBackend::Rodata(_) => Vec::with_capacity(inputs.len()),
            ExecBackend::ArchitecturalVm(_) => Vec::new(),
        };
        match exec_backend {
            ExecBackend::Rodata(rodata_prog) => {
                if !record_trace_ring
                    && sc_imem_byte_len == 0
                    && Self::try_step_periodic_hbm_slab(hbm, rodata_prog, inputs, outputs)
                {
                    let cycles = decoded_entry.precomputed_bundle_cycles;
                    return Ok((
                        BitstreamExecutionSummary {
                            cycles_elapsed: cycles,
                            tc_bundles_retired: u32::try_from(bundles.len()).unwrap_or(0),
                            sc_instructions_retired: 0,
                            final_pc_bytes: imem_byte_len as u64,
                            final_sync_flag: decoded_entry.precomputed_max_sync_flag,
                            trace_records_emitted: 0,
                        },
                        None,
                    ));
                }
                hbm.lock().materialize_periodic_inputs(inputs);
                let max_in_bytes = inputs.iter().map(|&(_, len)| len).max().unwrap_or(0);
                let can_borrow_zero_copy =
                    TpuCoreVmState::prefers_borrowed_slice_execution(rodata_prog, max_in_bytes);
                if can_borrow_zero_copy {
                    precomputed_zero_copy_outs = Self::try_execute_rodata_borrowed_slices(
                        hbm,
                        rodata_prog,
                        inputs,
                        outputs,
                    )?;
                }
                if precomputed_zero_copy_outs.is_none() {
                    ExecutionScratchPool::with_thread_local(|pool| {
                        let hbm_guard = hbm.lock();
                        for (slot_idx, &(addr, len)) in inputs.iter().enumerate() {
                            if addr != 0 && len > 0 {
                                let is_f32_param = (len % 4) == 0
                                    && rodata_prog
                                        .parameter_shapes
                                        .get(slot_idx)
                                        .is_some_and(|s| s.element_type == ElementType::F32);
                                if is_f32_param {
                                    let n = len / 4;
                                    let mut f32_buf = pool.take_zeroed_f32(n);
                                    hbm_guard.read_into(
                                        addr,
                                        bytemuck::cast_slice_mut::<f32, u8>(&mut f32_buf),
                                    );
                                    typed_rodata_inputs.push(TypedRegisterSlot::F32(f32_buf));
                                } else {
                                    let mut byte_buf = pool.take_zeroed_bytes(len);
                                    hbm_guard.read_into(addr, &mut byte_buf);
                                    typed_rodata_inputs.push(TypedRegisterSlot::Bytes(byte_buf));
                                }
                            } else {
                                typed_rodata_inputs.push(TypedRegisterSlot::Bytes(Vec::new()));
                            }
                        }
                        drop(hbm_guard);
                    });
                }
            }
            ExecBackend::ArchitecturalVm(ref mut vm) => {
                let hbm_guard = hbm.lock();
                for (slot_idx, &(addr, len)) in inputs.iter().enumerate() {
                    if addr != 0 && len > 0 {
                        let bytes = hbm_guard.read_bytes(addr, len);
                        let v_idx = (slot_idx & 255) as u8;
                        vm.vreg_tiles.insert(v_idx, bytes.clone());
                        vm.vmem_allocations.insert((slot_idx as u64) * 256, bytes);
                    }
                }
                drop(hbm_guard);
            }
        }

        // 3. Step every decoded LloBundle on the architectural functional units (S0/S1, V0/V1, MXU0..3, XLU0..1, DMA)
        let mut cur_cycle = base_cycle;
        let mut max_sync_flag = 1_u64;
        let mut trace_emitted = 0_u32;
        let mut last_written_dst_vreg = 0_u8;
        let mut pending_trace_writes: smallvec::SmallVec<[(u64, [u8; 32]); 16]> =
            smallvec::SmallVec::new();

        match exec_backend {
            ExecBackend::Rodata(_) => {
                cur_cycle = cur_cycle.saturating_add(decoded_entry.precomputed_bundle_cycles);
                max_sync_flag = decoded_entry.precomputed_max_sync_flag;
                if record_trace_ring {
                    let rec = HardwareTraceRingRecord {
                        start_cycle: base_cycle,
                        duration_cycles: u32::try_from(
                            decoded_entry.precomputed_bundle_cycles.max(1),
                        )
                        .unwrap_or(1),
                        pc_offset: 0,
                        flops_retired: 1024,
                        hbm_bytes_transferred: 4096,
                        unit_tag: 1,
                    };
                    let ring_off =
                        HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                    pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                    *trace_cursor = trace_cursor.wrapping_add(1);
                    trace_emitted += 1;
                }
            }
            ExecBackend::ArchitecturalVm(ref mut vm) => {
                for (b_idx, bundle) in bundles.iter().enumerate() {
                    let step_start = cur_cycle;
                    let stall = u64::from(bundle.stall_cycles);
                    let [m0, m1, ..] = &bundle.matrix_slots;
                    let [v0, v1] = &bundle.vector_slots;
                    let [x0, _x1] = &bundle.xlu_slots;
                    let mxu_active = (m0.opcode != 0) || (m1.opcode != 0);
                    let vec_active = (v0.opcode != 0) || (v1.opcode != 0);
                    let unit_cycles: u64 = if mxu_active {
                        8
                    } else if vec_active {
                        2
                    } else {
                        1
                    };
                    cur_cycle = cur_cycle.saturating_add(unit_cycles + stall);

                    let pc_key = u32::try_from(b_idx * 64).unwrap_or(0);
                    vm.pc = pc_key;
                    vm.step_vliw_bundle(bundle);
                    if m0.opcode != 0 {
                        last_written_dst_vreg = (m0.acc_vreg & 255) as u8;
                    } else if v0.opcode != 0 {
                        last_written_dst_vreg = (v0.dst_vreg & 255) as u8;
                    } else if x0.opcode != 0 {
                        last_written_dst_vreg = (x0.dst_vreg & 255) as u8;
                    }

                    if bundle.dma_slot.sync_flag_id != 0 {
                        max_sync_flag = max_sync_flag.max(u64::from(bundle.dma_slot.sync_flag_id));
                    }

                    // Collective RDMA over 3D torus ICI fabric when `collective_op >= 14`
                    if let Some(ici) = fabric
                        && bundle.dma_slot.collective_op >= 14
                    {
                        let empty_tile: &[u8] = &[];
                        let cur_tile = vm
                            .vreg_tiles
                            .get(&last_written_dst_vreg)
                            .map_or(empty_tile, Vec::as_slice);
                        let et = ElementType::from_raw(i32::from(v0.element_type))
                            .unwrap_or(ElementType::F32);
                        let reduced = ici.post_and_reduce_collective(
                            bundle.dma_slot.sync_flag_id.max(1),
                            device_id,
                            bundle.dma_slot.collective_op,
                            et,
                            cur_tile,
                        );
                        vm.vreg_tiles.insert(last_written_dst_vreg, reduced);
                    }

                    if record_trace_ring {
                        let mxu_dim: u64 =
                            if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x) {
                                256
                            } else {
                                128
                            };
                        let flops = if mxu_active {
                            2 * mxu_dim * mxu_dim * 8
                        } else if vec_active {
                            8 * 128
                        } else {
                            0
                        };
                        let rec = HardwareTraceRingRecord {
                            start_cycle: step_start,
                            duration_cycles: u32::try_from(cur_cycle - step_start).unwrap_or(1),
                            pc_offset: u32::try_from(b_idx * bundle_width).unwrap_or(0),
                            flops_retired: flops,
                            hbm_bytes_transferred: if bundle.dma_slot.dma_opcode != 0 {
                                4096
                            } else {
                                0
                            },
                            unit_tag: 1,
                        };
                        let ring_off =
                            HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                        pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                        *trace_cursor = trace_cursor.wrapping_add(1);
                        trace_emitted += 1;
                    }
                }
            }
        }

        // 4. Fetch & decode optional SparseCore V2 (16 B) or V3 (24 B) binary stream from `HBM[0x00C0_0000]`
        let mut sc_retired = 0_u32;
        if sc_imem_byte_len > 0 {
            if used_resident_slot_fast_hit
                && matches!(exec_backend, ExecBackend::Rodata(_))
                && !record_trace_ring
            {
                let sc_bw = if matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x)
                    && (sc_imem_byte_len % SparseCoreV3Codec::BUNDLE_BYTES) == 0
                {
                    SparseCoreV3Codec::BUNDLE_BYTES
                } else {
                    SparseCoreV2Codec::BUNDLE_BYTES
                };
                sc_retired = u32::try_from(sc_imem_byte_len / sc_bw).unwrap_or(0);
                cur_cycle = cur_cycle.saturating_add(u64::from(sc_retired) * 4);
            } else {
                let raw_sc = hbm
                    .lock()
                    .read_bytes(HBM_IMEM_SPARSECORE_BASE, sc_imem_byte_len);
                let is_v3 = matches!(generation, TpuGeneration::V6e | TpuGeneration::V7x)
                    && (sc_imem_byte_len % SparseCoreV3Codec::BUNDLE_BYTES) == 0
                    && raw_sc.first().copied() == Some(SparseCoreV3Codec::MAGIC);
                if is_v3 {
                    for (idx, chunk) in raw_sc
                        .chunks_exact(SparseCoreV3Codec::BUNDLE_BYTES)
                        .enumerate()
                    {
                        let inst =
                            SparseCoreV3Codec::decode(chunk, u32::try_from(idx * 24).unwrap_or(0))?;
                        let step_start = cur_cycle;
                        cur_cycle = cur_cycle.saturating_add(4);
                        max_sync_flag = max_sync_flag.max(u64::from(inst.sync_flag_id));
                        if let ExecBackend::ArchitecturalVm(ref mut vm) = exec_backend
                            && inst.op == SparseCoreOp::SpmemGatherDma
                            && let (Some(&(tbl_addr, tbl_len)), Some(&(idx_addr, idx_len))) =
                                (inputs.first(), inputs.get(1))
                        {
                            let (tbl_bytes, idx_bytes) = {
                                let g = hbm.lock();
                                (
                                    g.read_bytes(tbl_addr, tbl_len),
                                    g.read_bytes(idx_addr, idx_len),
                                )
                            };
                            let row_et = if inst.quant_mode == 1 {
                                ElementType::Bf16
                            } else {
                                ElementType::F32
                            };
                            let gathered = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
                                &tbl_bytes, &idx_bytes, row_et, 0,
                            );
                            if !gathered.is_empty() {
                                vm.vreg_tiles.insert(last_written_dst_vreg, gathered);
                            }
                        }
                        if record_trace_ring {
                            let rec = HardwareTraceRingRecord {
                                start_cycle: step_start,
                                duration_cycles: 4,
                                pc_offset: u32::try_from(idx * 24).unwrap_or(0),
                                flops_retired: u64::from(inst.vector_lanes) * 4,
                                hbm_bytes_transferred: 256,
                                unit_tag: 2,
                            };
                            let ring_off =
                                HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                            pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                            *trace_cursor = trace_cursor.wrapping_add(1);
                            trace_emitted += 1;
                        }
                        sc_retired += 1;
                    }
                } else if (sc_imem_byte_len % SparseCoreV2Codec::BUNDLE_BYTES) == 0 {
                    for (idx, chunk) in raw_sc
                        .chunks_exact(SparseCoreV2Codec::BUNDLE_BYTES)
                        .enumerate()
                    {
                        let inst =
                            SparseCoreV2Codec::decode(chunk, u32::try_from(idx * 16).unwrap_or(0))?;
                        let step_start = cur_cycle;
                        cur_cycle = cur_cycle.saturating_add(4);
                        max_sync_flag = max_sync_flag.max(u64::from(inst.sync_flag_id));
                        if let ExecBackend::ArchitecturalVm(ref mut vm) = exec_backend
                            && inst.op == SparseCoreOp::SpmemGatherDma
                            && let (Some(&(tbl_addr, tbl_len)), Some(&(idx_addr, idx_len))) =
                                (inputs.first(), inputs.get(1))
                        {
                            let (tbl_bytes, idx_bytes) = {
                                let g = hbm.lock();
                                (
                                    g.read_bytes(tbl_addr, tbl_len),
                                    g.read_bytes(idx_addr, idx_len),
                                )
                            };
                            let gathered = EmbeddingGatherDedupEngine::forward_gather_raw_rows(
                                &tbl_bytes,
                                &idx_bytes,
                                ElementType::F32,
                                0,
                            );
                            if !gathered.is_empty() {
                                vm.vreg_tiles.insert(last_written_dst_vreg, gathered);
                            }
                        }
                        if record_trace_ring {
                            let rec = HardwareTraceRingRecord {
                                start_cycle: step_start,
                                duration_cycles: 4,
                                pc_offset: u32::try_from(idx * 16).unwrap_or(0),
                                flops_retired: 256,
                                hbm_bytes_transferred: 128,
                                unit_tag: 2,
                            };
                            let ring_off =
                                HBM_XPLANE_TRACE_RING_BASE + u64::from(*trace_cursor & 1023) * 32;
                            pending_trace_writes.push((ring_off, rec.to_le_bytes()));
                            *trace_cursor = trace_cursor.wrapping_add(1);
                            trace_emitted += 1;
                        }
                        sc_retired += 1;
                    }
                } else {
                    return Err(LibTpuError::SparseCoreCodecError {
                        core_id: 0,
                        pc_offset: 0,
                        reason: format!("SparseCore IMEM length {sc_imem_byte_len} misaligned"),
                    });
                }
            }
        }
        if !pending_trace_writes.is_empty() {
            let mut hbm_guard = hbm.lock();
            for (ring_off, rec_bytes) in pending_trace_writes {
                hbm_guard.write_bytes(ring_off, &rec_bytes);
            }
        }

        // 5. Commit output VREG tiles or structured `CompiledProgram` results back to output HBM buffers
        let mut inline_cached_outs: Option<crate::hal::CachedProgramOutputs> = None;
        match exec_backend {
            ExecBackend::Rodata(rodata_prog) => {
                let (structured_outs, in_place_mask) =
                    precomputed_zero_copy_outs.unwrap_or_else(|| {
                        let outs = THREAD_RODATA_CORE_VM.with(|cell| {
                            cell.borrow_mut().execute_compiled_program_typed_slots(
                                rodata_prog,
                                typed_rodata_inputs,
                                outputs.len(),
                            )
                        });
                        (outs, Vec::new())
                    });
                let mut captured: crate::hal::CachedProgramOutputs =
                    smallvec::SmallVec::with_capacity(if max_cached_bytes > 0 {
                        outputs.len()
                    } else {
                        0
                    });
                let mut any_captured = false;
                ExecutionScratchPool::with_thread_local(|pool| {
                    let mut hbm_guard = hbm.lock();
                    for (out_idx, (&(out_addr, out_len), mut out_bytes)) in
                        outputs.iter().zip(structured_outs).enumerate()
                    {
                        if in_place_mask.get(out_idx).copied().unwrap_or(false) {
                            if max_cached_bytes > 0 {
                                captured.push(None);
                            }
                            continue;
                        }
                        if out_addr != 0 && out_len > 0 {
                            if out_bytes.len() != out_len {
                                out_bytes.resize(out_len, 0);
                            }
                            let cache_this = max_cached_bytes > 0 && out_len <= max_cached_bytes;
                            if out_len >= HBM_SLAB_MIN_BYTES {
                                if cache_this {
                                    captured.push(Some(out_bytes.clone()));
                                    any_captured = true;
                                } else if max_cached_bytes > 0 {
                                    captured.push(None);
                                }
                                hbm_guard.write_owned_bytes(out_addr, out_bytes);
                            } else {
                                hbm_guard.write_bytes(out_addr, &out_bytes);
                                if cache_this {
                                    captured.push(Some(out_bytes));
                                    any_captured = true;
                                } else {
                                    if max_cached_bytes > 0 {
                                        captured.push(None);
                                    }
                                    pool.recycle_bytes(out_bytes);
                                }
                            }
                        } else {
                            if max_cached_bytes > 0 {
                                captured.push(None);
                            }
                            pool.recycle_bytes(out_bytes);
                        }
                    }
                    drop(hbm_guard);
                });
                if any_captured {
                    inline_cached_outs = Some(captured);
                }
            }
            ExecBackend::ArchitecturalVm(ref vm) => {
                let mut hbm_guard = hbm.lock();
                for (out_idx, &(out_addr, out_len)) in outputs.iter().enumerate() {
                    if out_addr == 0 || out_len == 0 {
                        continue;
                    }
                    let candidate_slot = decoded_entry
                        .cmem_output_slots
                        .get(out_idx)
                        .copied()
                        .unwrap_or(((inputs.len() + out_idx) & 255) as u8);
                    let empty_out: &[u8] = &[];
                    let tile_bytes = vm
                        .vreg_tiles
                        .get(&candidate_slot)
                        .or_else(|| vm.vreg_tiles.get(&last_written_dst_vreg))
                        .map_or(empty_out, Vec::as_slice);
                    if tile_bytes.len() == out_len {
                        hbm_guard.write_bytes(out_addr, tile_bytes);
                    } else {
                        let mut padded = vec![0_u8; out_len];
                        for (d, &s) in padded.iter_mut().zip(tile_bytes.iter()) {
                            *d = s;
                        }
                        hbm_guard.write_bytes(out_addr, &padded);
                    }
                }
            }
        }

        Ok((
            BitstreamExecutionSummary {
                cycles_elapsed: cur_cycle - base_cycle,
                tc_bundles_retired: u32::try_from(bundles.len()).unwrap_or(0),
                sc_instructions_retired: sc_retired,
                final_pc_bytes: imem_byte_len as u64,
                final_sync_flag: max_sync_flag,
                trace_records_emitted: trace_emitted,
            },
            inline_cached_outs,
        ))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for [`SparseHbmStore`], [`DecodedImemProgramCache`], [`ArchitecturalBitStreamEngine`],
    //! and worker-thread `THREAD_RODATA_CORE_VM` TLS teardown.

    use super::*;
    use crate::compiler::isa::encode_bundle_for_generation;
    use crate::compiler::sparsecore::{
        SparseCoreSubcoreKind, SparseCoreV2Instruction, SparseCoreV3Instruction,
    };

    /// Exercises [`SparseHbmStore`] multi-page slab allocation, unaligned head/tail writes,
    /// covered `4 KiB` page eviction, slab demotion on overlapping boundaries, `read_into`
    /// slab boundary crossings, and `cached_imem_hash` range invalidation.
    #[test]
    fn test_sparse_hbm_store_slab_demotion_and_hash_invalidation() {
        let mut store = SparseHbmStore::new();
        assert_eq!(store.slab_count(), 0);
        store.write_bytes(0x1000, &[]);
        let mut empty_dst: [u8; 0] = [];
        store.read_into(0x1000, &mut empty_dst);

        // Pre-populate a 4 KiB page inside [0x3000_1000, 0x3001_1000) so slab creation removes it
        store.write_bytes(0x3000_2000, &[0xAA_u8; 64]);
        // Unaligned write spanning head (2048 B) + 64 KiB slab + tail (512 B)
        let unaligned_payload = vec![0x5A_u8; 2048 + HBM_SLAB_MIN_BYTES + 512];
        store.write_bytes(0x3000_0800, &unaligned_payload);
        assert_eq!(store.slab_count(), 1);

        // In-place write completely inside the 64 KiB slab [0x3000_1000, 0x3001_1000)
        store.write_bytes(0x3000_2000, &[0x11_u8, 0x22, 0x33, 0x44]);
        let mut inside_buf = [0_u8; 4];
        store.read_into(0x3000_2000, &mut inside_buf);
        assert_eq!(inside_buf, [0x11, 0x22, 0x33, 0x44]);

        // Read starting at slab_base but extending past slab_end (covers read_bytes & read_into L225/L249 F + L270..276)
        let over_vec = store.read_bytes(0x3000_1000, HBM_SLAB_MIN_BYTES + 128);
        assert_eq!(over_vec.len(), HBM_SLAB_MIN_BYTES + 128);
        let mut over_buf = vec![0_u8; HBM_SLAB_MIN_BYTES + 128];
        store.read_into(0x3000_1000, &mut over_buf);
        assert_eq!(over_buf.first().copied(), Some(0x5A));

        // Read starting inside predecessor slab and crossing past slab_end (L258 T, L261 T)
        let mut cross_tail = vec![0_u8; 8192];
        store.read_into(0x3001_0000, &mut cross_tail);
        assert_eq!(cross_tail.first().copied(), Some(0x5A));

        // Read completely after predecessor slab (L258 T, L261 F)
        let mut after_slab = [0_u8; 16];
        store.read_into(0x3005_0000, &mut after_slab);
        assert_eq!(after_slab, [0_u8; 16]);

        // Non-overlapping small write after slab (demote_overlapping_slabs pred_end > range_start FALSE)
        store.write_bytes(0x3005_0000, &[7_u8; 16]);
        assert_eq!(store.slab_count(), 1);

        // Overlapping write across end of slab -> demotes predecessor slab (pred_end > range_start TRUE)
        store.write_bytes(0x3001_0800, &[0xCC_u8; 4096]);
        assert_eq!(store.slab_count(), 0);

        // Create another 64 KiB slab and overlap its start -> demotes via range(range_start..range_end)
        store.write_bytes(0x4000_1000, &vec![0x77_u8; HBM_SLAB_MIN_BYTES]);
        assert_eq!(store.slab_count(), 1);
        store.write_bytes(0x4000_0800, &[0x88_u8; 4096]);
        assert_eq!(store.slab_count(), 0);

        // Exercise cached_imem_hash at iova >= HBM_XPLANE_TRACE_RING_BASE (both non-overlapping & overlapping writes)
        let h_a = store.imem_cmem_content_hash64(0x0200_0000, 64, 0);
        let h_b = store.imem_cmem_content_hash64(0x0200_0000, 128, 0);
        assert_ne!(h_a, h_b);
        store.write_bytes(0x01FF_0000, &[1, 2, 3, 4]);
        assert!(store.cached_imem_hash.is_some());
        store.write_bytes(0x0200_0010, &[9, 9, 9, 9]);
        assert!(store.cached_imem_hash.is_none());
    }

    /// Exercises [`DecodedImemProgramCache`] LRU eviction, duplicate-key update, `new(0)`,
    /// `stats()`, `clear()`, global program cache helpers, and `register_precompiled_cmem_rodata` eviction.
    #[test]
    fn test_decoded_imem_cache_lru_and_precompiled_rodata_cap() -> LibTpuResult<()> {
        let mut cache = DecodedImemProgramCache::new(0);
        let entry = Arc::new(DecodedImemCacheEntry {
            bundles: Vec::new(),
            rodata_prog: None,
            cmem_output_slots: Vec::new(),
            precomputed_bundle_cycles: 1,
            precomputed_max_sync_flag: 1,
            preindexed_control_subprograms: 0,
        });
        let k1 = DecodedImemCacheKey {
            imem_iova: 0x80_0000,
            imem_byte_len: 64,
            cmem_byte_len: 0,
            generation_code: 1,
            content_hash64: 11,
        };
        let k2 = DecodedImemCacheKey {
            content_hash64: 22,
            ..k1
        };
        cache.insert(k1, Arc::clone(&entry));
        cache.insert(k1, Arc::clone(&entry));
        assert!(cache.get(&k1).is_some());
        cache.insert(k2, Arc::clone(&entry));
        assert!(cache.get(&k1).is_none());
        let (cnt, hits, misses) = cache.stats();
        assert_eq!((cnt, hits, misses), (1, 1, 1));
        cache.clear();
        assert_eq!(cache.stats(), (0, 0, 0));

        ArchitecturalBitStreamEngine::clear_program_cache();
        assert_eq!(ArchitecturalBitStreamEngine::program_cache_stats().0, 0);

        let leaf_b = crate::compiler::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::TpuOpCode::AddF32,
            operand_slots: vec![0, 0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: crate::compiler::InstructionAttrs::default(),
        };
        let mut cond_b = leaf_b.clone();
        cond_b.opcode = crate::compiler::TpuOpCode::Conditional;
        cond_b.attrs.sub_computations = vec![vec![leaf_b.clone()], vec![leaf_b]];
        assert_eq!(count_preindexed_control_branches(&[cond_b]), 2);

        let add_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let prog = CompiledProgram::compile("mlir", add_mlir, b"")?;
        for idx in 0_u8..70_u8 {
            let synthetic_cmem = [idx, 1, 2, 3, 4, 5, 6, 7];
            register_precompiled_cmem_rodata(&synthetic_cmem, &prog);
        }
        Ok(())
    }

    /// Exercises `execute_from_hbm` trace-ring emission (`MXU`, `Vector`, `Scalar/DMA`, `SparseCore V2/V3`)
    /// and `end_profiler_session` saturation at zero.
    #[test]
    fn test_bitstream_engine_trace_ring_v5p_and_v6e() -> LibTpuResult<()> {
        let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
        while ArchitecturalBitStreamEngine::active_profiler_sessions() > 0 {
            ArchitecturalBitStreamEngine::end_profiler_session();
        }
        ArchitecturalBitStreamEngine::end_profiler_session();
        assert_eq!(ArchitecturalBitStreamEngine::active_profiler_sessions(), 0);

        let hbm_v5p = Arc::new(Mutex::new(SparseHbmStore::new()));
        let mut b_mxu = LloBundle::default();
        if let Some(m0) = b_mxu.matrix_slots.first_mut() {
            m0.opcode = 1;
        }
        b_mxu.dma_slot.dma_opcode = 1;
        let mut b_vec = LloBundle::default();
        if let Some(v0) = b_vec.vector_slots.first_mut() {
            v0.opcode = 1;
        }
        let b_nop = LloBundle::default();
        let mut v5p_imem = Vec::new();
        for b in [&b_mxu, &b_vec, &b_nop] {
            v5p_imem.extend_from_slice(&encode_bundle_for_generation(TpuGeneration::V5p, b));
        }
        let sc2_scatter = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemScatterWriteDma,
            optimizer_id: 0,
            spmem_offset: 0,
            hbm_page_offset: 0,
            transfer_bytes: 64,
            sync_flag_id: 2,
        });
        let sc2_empty_gather = SparseCoreV2Codec::encode(&SparseCoreV2Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 0,
            spmem_offset: 0,
            hbm_page_offset: 0,
            transfer_bytes: 64,
            sync_flag_id: 3,
        });
        let mut sc2_stream = Vec::from(sc2_scatter);
        sc2_stream.extend_from_slice(&sc2_empty_gather);
        {
            let mut g = hbm_v5p.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &v5p_imem);
            g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc2_stream);
        }

        ArchitecturalBitStreamEngine::begin_profiler_session();
        let mut cursor_v5p = 0_u32;
        let sum_v5p = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5p,
            DeviceId(0),
            &hbm_v5p,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            v5p_imem.len(),
            0,
            sc2_stream.len(),
            &[(0x1000_0000, 0), (0x1000_1000, 0)],
            &[(0x1000_2000, 16)],
            0,
            &mut cursor_v5p,
        );

        let trillium_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let trillium_imem = encode_bundle_for_generation(TpuGeneration::V6e, &b_mxu);
        let sc3_gather = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 0,
            quant_mode: 0,
            vector_lanes: 16,
            spmem_offset: 0,
            hbm3e_byte_address: 0x1000_0000,
            sync_flag_id: 4,
        });
        {
            let mut g = trillium_hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &trillium_imem);
            g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc3_gather);
        }
        let mut trillium_cursor = 0_u32;
        let trillium_summary = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V6e,
            DeviceId(0),
            &trillium_hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            trillium_imem.len(),
            0,
            sc3_gather.len(),
            &[],
            &[],
            10,
            &mut trillium_cursor,
        );
        ArchitecturalBitStreamEngine::end_profiler_session();
        assert_eq!(sum_v5p?.trace_records_emitted, 5);
        assert_eq!(trillium_summary?.trace_records_emitted, 2);
        Ok(())
    }

    /// Spawns a worker thread that exercises `THREAD_RODATA_CORE_VM` (plus non-F32/empty rodata input slots)
    /// and joins it so the thread-local destructor executes on thread exit.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_bitstream_engine_worker_thread_tls_teardown() -> LibTpuResult<()> {
        let b_nop = LloBundle::default();
        let worker_mlir = b"module @m { func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> { %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32> return %0 : tensor<4xf32> } }";
        let prog = CompiledProgram::compile("mlir", worker_mlir, b"")?;
        let cmem_bytes = prog.serialize();
        register_precompiled_cmem_rodata(&cmem_bytes, &prog);
        let rodata_imem = encode_bundle_for_generation(TpuGeneration::V5e, &b_nop);

        let worker = std::thread::spawn(move || -> LibTpuResult<u32> {
            let hbm_worker = Arc::new(Mutex::new(SparseHbmStore::new()));
            {
                let mut g = hbm_worker.lock();
                g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &rodata_imem);
                g.write_bytes(HBM_CMEM_RODATA_BASE, &cmem_bytes);
                g.write_bytes(
                    0x1000_0000,
                    &[1_u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                );
            }
            let mut tc = 0_u32;
            let s_traced = {
                let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
                ArchitecturalBitStreamEngine::begin_profiler_session();
                let res = ArchitecturalBitStreamEngine::execute_from_hbm(
                    TpuGeneration::V5e,
                    DeviceId(0),
                    &hbm_worker,
                    None,
                    HBM_IMEM_TENSORCORE_BASE,
                    rodata_imem.len(),
                    cmem_bytes.len(),
                    0,
                    &[(0x1000_0000, 16)],
                    &[(0x1000_1000, 16)],
                    0,
                    &mut tc,
                );
                ArchitecturalBitStreamEngine::end_profiler_session();
                res
            };
            let _ = s_traced?;
            let s = ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm_worker,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                rodata_imem.len(),
                cmem_bytes.len(),
                0,
                &[
                    (0x1000_0000, 16),
                    (0, 16),
                    (0x1000_0000, 0),
                    (0x1000_0000, 3),
                ],
                &[(0x1000_1000, 16)],
                0,
                &mut tc,
            )?;
            Ok(s.tc_bundles_retired)
        });
        let joined = worker.join().unwrap_or(Ok(0))?;
        assert_eq!(joined, 1);

        let mut reserve_big = SparseHbmStore::new();
        reserve_big.reserve_huge_slab(0x9000_0000, 16_777_216);
        assert_eq!(reserve_big.slab_count(), 1);
        drop(reserve_big);
        let mut slab_hbm = SparseHbmStore::new();
        slab_hbm.reserve_huge_slab(0x2000_0000, 1024);
        assert_eq!(slab_hbm.slab_count(), 0);
        slab_hbm.write_bytes(0x2000_1000, &[0xAB_u8; 16]);
        slab_hbm.reserve_huge_slab(0x2000_0000, 128 * 1024);
        assert_eq!(slab_hbm.slab_count(), 1);
        // Second reservation inside covered range is a no-op
        slab_hbm.reserve_huge_slab(0x2000_4000, 64 * 1024);
        assert_eq!(slab_hbm.slab_count(), 1);
        assert_eq!(slab_hbm.read_bytes(0x2000_1000, 4), vec![0xAB; 4]);

        // Exercise `write_owned_bytes`: empty, exact slab swap, sub-slab write, fresh slab with page cleanup, unaligned fallback, and IMEM hash invalidation
        slab_hbm.write_owned_bytes(0x3000_0000, Vec::new());
        slab_hbm.reserve_huge_slab(0x3000_0000, 64 * 1024);
        slab_hbm.write_owned_bytes(0x3000_0000, vec![0x33_u8; 64 * 1024]);
        assert_eq!(slab_hbm.read_bytes(0x3000_0000, 4), vec![0x33; 4]);
        slab_hbm.reserve_huge_slab(0x4000_0000, 128 * 1024);
        slab_hbm.write_owned_bytes(0x4000_0000, vec![0x44_u8; 64 * 1024]);
        assert_eq!(slab_hbm.read_bytes(0x4000_0000, 4), vec![0x44; 4]);
        slab_hbm.write_bytes(0x5000_0000, &[0x11_u8; 16]);
        let _ = slab_hbm.imem_cmem_content_hash64(0x5000_0000, 64 * 1024, 64);
        slab_hbm.write_owned_bytes(0x5000_0000, vec![0x55_u8; 64 * 1024]);
        assert_eq!(slab_hbm.read_bytes(0x5000_0000, 4), vec![0x55; 4]);
        slab_hbm.write_owned_bytes(0x5000_0100, vec![0x66_u8; 128]);
        assert_eq!(slab_hbm.read_bytes(0x5000_0100, 4), vec![0x66; 4]);
        // Aligned small `write_owned_bytes` (`< HBM_SLAB_MIN_BYTES`, `282:16 F`) and partially overlapping slab (`286:20 F`), plus `contiguous_slice(_, 0)` (`324:12 T`)
        slab_hbm.write_owned_bytes(0x6000_0000, vec![0x77_u8; 4096]);
        assert_eq!(slab_hbm.read_bytes(0x6000_0000, 4), vec![0x77; 4]);
        slab_hbm.write_owned_bytes(0x5000_8000, vec![0x88_u8; 64 * 1024]);
        assert_eq!(slab_hbm.read_bytes(0x5000_8000, 4), vec![0x88; 4]);
        assert_eq!(slab_hbm.contiguous_slice(0x5000_8000, 0), Some(&[][..]));

        // Cover `try_execute_rodata_borrowed_slices` (>64KiB contiguous slab input, zero-addr/len input, and >4MiB paged fallback),
        // `slot_fast_hit` (`imem_iova > HBM_IMEM_TENSORCORE_BASE`), `global_precompiled_cmem_cache`, and `>= 256 KiB` output commit:
        let big_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<65536xf32>, %y: tensor<4xf32>) -> tensor<65536xf32> { return %x : tensor<65536xf32> } }",
            &[],
        )?;
        let big_cmem = big_prog.serialize();
        let big_cmem_key = compute_cmem_rodata_key(&big_cmem);
        global_precompiled_cmem_cache()
            .lock()
            .insert(big_cmem_key, Arc::new(big_prog.clone()));
        let nop_bundle = LloBundle {
            generation: TpuGeneration::V6e,
            bundle_flags: 0x0001,
            pred_mask: 0x0001,
            ..LloBundle::default()
        };
        let big_imem = encode_bundle_for_generation(TpuGeneration::V6e, &nop_bundle);
        let big_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        {
            let mut g = big_hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &big_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &big_cmem);
            g.write_owned_bytes(0x2000_0000, vec![0_u8; 262_144]);
        }
        let mut tc_big = 0_u32;
        // 1. Precompiled CMEM cache hit + >64KiB contiguous slab input + `(0, 0)` input + >=256KiB output commit
        let s_big = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V6e,
            DeviceId(0),
            &big_hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            big_imem.len(),
            big_cmem.len(),
            0,
            &[(0x2000_0000, 262_144), (0, 0)],
            &[(0x2100_0000, 262_144)],
            0,
            &mut tc_big,
        )?;
        assert_eq!(s_big.tc_bundles_retired, 1);

        // 2. `try_execute_rodata_borrowed_slices` with `> 4 MiB` unallocated/paged input -> returns `Ok(None)`
        assert_eq!(
            ArchitecturalBitStreamEngine::try_execute_rodata_borrowed_slices(
                &big_hbm,
                &big_prog,
                &[(0x7000_0000, 5 * 1024 * 1024), (0, 16)],
                &[(0x2100_0000, 262_144)],
            )?,
            None
        );

        // 3. `slot_fast_hit` (`imem_iova > HBM_IMEM_TENSORCORE_BASE`)
        let fast_slot_iova = HBM_IMEM_TENSORCORE_BASE + 0x4000;
        register_resident_imem_slot_entry(fast_slot_iova, TpuGeneration::V6e, &big_imem, &big_prog);
        let s_slot = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V6e,
            DeviceId(0),
            &big_hbm,
            None,
            fast_slot_iova,
            big_imem.len(),
            0,
            0,
            &[(0x2000_0000, 262_144), (0x7000_0000, 16), (0x1000, 0)],
            &[(0x2100_0000, 262_144)],
            0,
            &mut tc_big,
        )?;
        assert_eq!(s_slot.tc_bundles_retired, 1);

        // 4. `write_owned_bytes` unaligned length (`279 F`), sub-slab offset (`286 F`),
        //    `register_precompiled_cmem_program` with MXU bundle (`706`),
        //    and `execute_from_hbm` `.rodata` non-borrowed path with `(0, 4)`, `(addr, 0)`, `(addr, 3)`, and `>= 4 MiB` output (`1370..1390`, `1651`)
        {
            let mut hbm_mut = big_hbm.lock();
            hbm_mut.write_owned_bytes(0x4000_0000, vec![7_u8; 5000]);
            hbm_mut.reserve_huge_slab(0x5000_0000, 2 * HBM_SLAB_MIN_BYTES);
            hbm_mut.write_owned_bytes(
                0x5000_0000 + (HBM_PAGE_BYTES as u64),
                vec![9_u8; HBM_SLAB_MIN_BYTES],
            );
        }
        let mxu_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> { %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32> return %c : tensor<4x4xf32> } }",
            &[],
        )?;
        let mxu_imem = mxu_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        register_resident_imem_slot_entry(0x7000_0000, TpuGeneration::V5e, &mxu_imem, &mxu_prog);

        let mut huge_id_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<2097152xf32>, %y: tensor<3xi8>) -> tensor<2097152xf32> { return %x : tensor<2097152xf32> } }",
            &[],
        )?;
        huge_id_prog
            .instruction_bundles
            .push(crate::compiler::opcode::TpuInstructionBundle {
                pc_offset: 0,
                opcode: crate::compiler::opcode::TpuOpCode::Sort,
                operand_slots: vec![0],
                output_slot: 0,
                sync_flag_id: 0,
                attrs: crate::compiler::opcode::InstructionAttrs {
                    custom_call_target: String::from("NoOp"),
                    output_shape: Some(crate::types::Shape::new(
                        ElementType::F32,
                        vec![2_097_152],
                        None,
                        None,
                    )?),
                    ..crate::compiler::opcode::InstructionAttrs::default()
                },
            });
        assert!(!TpuCoreVmState::can_execute_program_with_borrowed_slices(
            &huge_id_prog
        ));
        let huge_imem = huge_id_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        let huge_cmem = huge_id_prog.serialize();
        {
            let mut hbm_mut = big_hbm.lock();
            hbm_mut.write_bytes(HBM_IMEM_TENSORCORE_BASE + 0x20000, &huge_imem);
            hbm_mut.write_bytes(HBM_CMEM_RODATA_BASE, &huge_cmem);
            hbm_mut.reserve_huge_slab(0x6000_0000, 8_388_608);
            hbm_mut.reserve_huge_slab(0x6200_0000, 8_388_608);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        register_resident_imem_slot_entry(
            HBM_IMEM_TENSORCORE_BASE + 0x20000,
            TpuGeneration::V5e,
            &huge_imem,
            &huge_id_prog,
        );
        for out_desc in [(0x6200_0000_u64, 8_388_608_usize), (0_u64, 0_usize)] {
            let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &big_hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE + 0x20000,
                huge_imem.len(),
                huge_cmem.len(),
                0,
                &[
                    (0x6000_0000, 8_388_608),
                    (0x6000_0000, 3),
                    (0, 4),
                    (0x6000_0000, 0),
                ],
                &[out_desc],
                0,
                &mut tc_big,
            )?;
        }

        // Exercise `deallocate_range`, `take_large_hbm_slab_for_overwrite`, `recycle_large_hbm_slab`,
        // and `lookup_immutable_hbm_slab_token` across all branches
        assert_eq!(lookup_immutable_hbm_slab_token(&[0_u8; 64]), None);
        {
            let mut hbm_pool_test = SparseHbmStore::new();
            hbm_pool_test.deallocate_range(0x1000, 0);
            hbm_pool_test.write_bytes(0x7000_0000, &[0xAB_u8; 128]);
            hbm_pool_test.deallocate_range(0x7000_0100, 256);
            assert_eq!(hbm_pool_test.read_bytes(0x7000_0000, 4), vec![0xAB; 4]);
            let slab_data = vec![0x5C_u8; HBM_SLAB_MIN_BYTES];
            hbm_pool_test.write_owned_bytes(0x7100_0000, slab_data);
            hbm_pool_test.write_owned_bytes(0x7200_0000, vec![0x9D_u8; HBM_SLAB_MIN_BYTES * 2]);
            let tok_opt = hbm_pool_test
                .contiguous_slice(0x7100_0000, HBM_SLAB_MIN_BYTES)
                .and_then(lookup_immutable_hbm_slab_token);
            assert!(tok_opt.is_some());
            // Deallocate exact `0x7100_0000` slab while `0x7200_0000` extends past `end_addr`
            hbm_pool_test.deallocate_range(0x7000_0000, 0x0200_0000 + HBM_SLAB_MIN_BYTES);
            assert_eq!(hbm_pool_test.slab_count(), 1);
        }
        for _ in 0..=(MAX_RECYCLED_LARGE_HBM_SLABS + 1) {
            let big = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
            assert_eq!(big.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
            recycle_large_hbm_slab(big);
        }
        // Exercise `v.len() >= byte_len` (`truncate`) and `v.len() < byte_len` (`resize`) on recycled slab
        let mut shrunk = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        shrunk.truncate(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES - 4096);
        recycle_large_hbm_slab(shrunk);
        let regrown = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        assert_eq!(regrown.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        let truncated = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        assert_eq!(truncated.len(), LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);

        // Exercise `SparseHbmStore::contiguous_slice_mut` across zero, paged, out-of-range, and slab hit
        let mut hbm_mut_store = SparseHbmStore::new();
        assert_eq!(
            hbm_mut_store
                .contiguous_slice_mut(0x1000, 0)
                .as_deref()
                .map(<[u8]>::len),
            Some(0)
        );
        assert!(hbm_mut_store.contiguous_slice_mut(0x1000, 64).is_none());
        hbm_mut_store.write_owned_bytes(0x8000_0000, vec![0x11_u8; HBM_SLAB_MIN_BYTES]);
        assert!(
            hbm_mut_store
                .contiguous_slice_mut(0x8000_0000, HBM_SLAB_MIN_BYTES * 2)
                .is_none()
        );
        if let Some(mut_sl) = hbm_mut_store.contiguous_slice_mut(0x8000_0000, 16) {
            mut_sl.fill(0x22);
        }
        assert_eq!(hbm_mut_store.read_bytes(0x8000_0000, 4), vec![0x22; 4]);

        // Exercise `recycle_large_hbm_slab` (< threshold, overflow > MAX_RECYCLED_LARGE_HBM_SLABS, and > 2x capacity skip)
        recycled_large_slab_pool().lock().clear();
        recycle_large_hbm_slab(vec![0_u8; 64]);
        recycle_large_hbm_slab(Vec::with_capacity(
            LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES * 2 + 4096,
        ));
        let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);
        recycled_large_slab_pool().lock().clear();
        for _ in 0..=(MAX_RECYCLED_LARGE_HBM_SLABS + 2) {
            recycle_large_hbm_slab(Vec::with_capacity(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES));
        }
        let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES + 4096);
        let _ = take_large_hbm_slab_for_overwrite(LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES);

        // Exercise zero-copy donated in-place `SparseCoreEmbeddingUpdateFused` in `ArchitecturalBitStreamEngine`
        // (both unique donation `pending_in_place` + `in_place_mask` and duplicate input/output alias rejection)
        let sc_tbl_rows = 1024_usize;
        let sc_width = 512_usize; // `1024 * 512 * 4 = 2 MiB == HBM_SLAB_MIN_BYTES`
        let sc_tbl_bytes = sc_tbl_rows * sc_width * 4;
        let sc_tbl_sh = crate::types::Shape::new(ElementType::F32, vec![1024, 512], None, None)?;
        let sc_id_sh = crate::types::Shape::new(ElementType::S32, vec![1], None, None)?;
        let sc_upd_sh = crate::types::Shape::new(ElementType::F32, vec![1, 512], None, None)?;
        let mut sc_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<1024x512xf32>, %i: tensor<1xi32>, %u: tensor<1x512xf32>) -> (tensor<1024x512xf32>, tensor<1x512xf32>) { return %t, %u : tensor<1024x512xf32>, tensor<1x512xf32> } }",
            &[],
        )?;
        sc_prog.instruction_bundles = vec![crate::compiler::opcode::TpuInstructionBundle {
            pc_offset: 0,
            opcode: crate::compiler::opcode::TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 0,
            attrs: crate::compiler::opcode::InstructionAttrs {
                input_shapes: vec![sc_tbl_sh.clone(), sc_id_sh, sc_upd_sh.clone()],
                output_shape: Some(sc_tbl_sh.clone()),
                sparsecore_embedding_update: Some(Box::new(
                    crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
                        table_rows: sc_tbl_rows,
                        feature_width: sc_width,
                        scatter_overwrite: true,
                        has_probe_gather: false,
                        probe_col_start: 0,
                        probe_col_limit: sc_width,
                        probe_col_stride: 1,
                    },
                )),
                ..crate::compiler::opcode::InstructionAttrs::default()
            },
        }];
        sc_prog.output_slots = vec![3, 2];
        sc_prog.output_shapes = vec![sc_tbl_sh, sc_upd_sh];
        let mut sc_imem = sc_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        let mut sc_cmem = sc_prog.serialize();
        let sc_imem_addr = HBM_IMEM_TENSORCORE_BASE + 0x30000;
        let sc_hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let tbl_addr = 0x5000_0000_u64;
        let id_addr = 0x5100_0000_u64;
        let upd_addr = 0x5100_1000_u64;
        let out1_addr = 0x5100_4000_u64;
        {
            let mut g = sc_hbm.lock();
            g.write_bytes(sc_imem_addr, &sc_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &sc_cmem);
            g.write_owned_bytes(tbl_addr, vec![0_u8; sc_tbl_bytes]);
            g.write_bytes(id_addr, &2_i32.to_le_bytes());
            g.write_bytes(
                upd_addr,
                &vec![3.5_f32; sc_width]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<u8>>(),
            );
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        register_resident_imem_slot_entry(sc_imem_addr, TpuGeneration::V5e, &sc_imem, &sc_prog);
        // Unique donated table (`outputs[0] == inputs[0]`) -> mutated directly in-place
        let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &sc_hbm,
            None,
            sc_imem_addr,
            sc_imem.len(),
            sc_cmem.len(),
            0,
            &[
                (tbl_addr, sc_tbl_bytes),
                (id_addr, 4),
                (upd_addr, sc_width * 4),
            ],
            &[(tbl_addr, sc_tbl_bytes), (out1_addr, sc_width * 4)],
            0,
            &mut tc_big,
        )?;
        let row2_off = u64::try_from(2 * sc_width * 4).unwrap_or(0);
        let row2_first = sc_hbm.lock().read_bytes(tbl_addr + row2_off, 4);
        assert_eq!(row2_first, 3.5_f32.to_le_bytes());

        // Duplicate output address (`outputs[0] == outputs[1] == tbl_addr`) and duplicate input address rejection
        sc_prog.output_slots = vec![3, 3];
        sc_imem = sc_prog.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        sc_cmem = sc_prog.serialize();
        {
            let mut g = sc_hbm.lock();
            g.write_bytes(sc_imem_addr, &sc_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &sc_cmem);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        register_resident_imem_slot_entry(sc_imem_addr, TpuGeneration::V5e, &sc_imem, &sc_prog);
        let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &sc_hbm,
            None,
            sc_imem_addr,
            sc_imem.len(),
            sc_cmem.len(),
            0,
            &[
                (tbl_addr, sc_tbl_bytes),
                (id_addr, 4),
                (upd_addr, sc_width * 4),
            ],
            &[(tbl_addr, sc_tbl_bytes), (tbl_addr, sc_tbl_bytes)],
            0,
            &mut tc_big,
        )?;
        let _ = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V5e,
            DeviceId(0),
            &sc_hbm,
            None,
            sc_imem_addr,
            sc_imem.len(),
            sc_cmem.len(),
            0,
            &[
                (tbl_addr, sc_tbl_bytes),
                (tbl_addr, sc_tbl_bytes),
                (upd_addr, sc_width * 4),
            ],
            &[(tbl_addr, sc_tbl_bytes), (out1_addr, sc_tbl_bytes)],
            0,
            &mut tc_big,
        )?;

        // Cover `take_large_hbm_slab_for_overwrite` growth (`prev_len < byte_len`) tail-zeroing branch
        let mut cap96 = Vec::with_capacity(96 * 1024 * 1024);
        cap96.resize(64 * 1024 * 1024, 0xAA_u8);
        recycle_large_hbm_slab(cap96);
        let grown = take_large_hbm_slab_for_overwrite(96 * 1024 * 1024);
        assert_eq!(grown.len(), 96 * 1024 * 1024);
        assert_eq!(grown.get(64 * 1024 * 1024).copied(), Some(0_u8));
        assert_eq!(grown.last().copied(), Some(0_u8));
        recycle_large_hbm_slab(grown);
        let shrunk = take_large_hbm_slab_for_overwrite(64 * 1024 * 1024);
        assert_eq!(shrunk.len(), 64 * 1024 * 1024);
        recycle_large_hbm_slab(shrunk);
        let uninit_oversized = take_uninit_large_hbm_slab_capacity(256 * 1024 * 1024);
        assert_eq!(uninit_oversized.len(), 0);
        assert!(uninit_oversized.capacity() >= 256 * 1024 * 1024);
        recycle_large_hbm_slab(uninit_oversized);
        recycle_large_hbm_slab(Vec::with_capacity(112 * 1024 * 1024));
        let uninit_reused = take_uninit_large_hbm_slab_capacity(80 * 1024 * 1024);
        assert_eq!(uninit_reused.len(), 0);
        assert!(uninit_reused.capacity() >= 80 * 1024 * 1024);
        recycled_large_slab_pool().lock().clear();
        let fresh_16m = take_large_hbm_slab_for_overwrite(16 * 1024 * 1024);
        assert_eq!(fresh_16m.len(), 16 * 1024 * 1024);
        let fresh_2m_plus = take_large_hbm_slab_for_overwrite(2_105_344);
        assert_eq!(fresh_2m_plus.len(), 2_105_344);
        let fresh_small = take_large_hbm_slab_for_overwrite(1024);
        assert_eq!(fresh_small.len(), 1024);
        let uninit_16m = take_uninit_large_hbm_slab_capacity(16 * 1024 * 1024);
        assert_eq!(uninit_16m.len(), 0);
        let uninit_2m_plus = take_uninit_large_hbm_slab_capacity(2_105_344);
        assert_eq!(uninit_2m_plus.len(), 0);
        let uninit_small = take_uninit_large_hbm_slab_capacity(1024);
        assert_eq!(uninit_small.len(), 0);
        Ok(())
    }

    /// Exercises [`PeriodicHbmSlab`] (`byte_len`, `fill_byte_window`, `materialize_vec`) and
    /// [`SparseHbmStore`] periodic slab eviction, materialization, `exact_periodic_slab`,
    /// `read_bytes`, and `read_into` boundary-crossing paths.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_periodic_hbm_slab_and_store_windows() {
        let empty_slab = PeriodicHbmSlab {
            elem_count: 0,
            elem_bytes: 4,
            period_elems: 0,
            root_is_f32: false,
            period_bytes: Vec::new(),
        };
        assert_eq!(empty_slab.byte_len(), 0);
        assert_eq!(empty_slab.materialize_vec(), Vec::<u8>::new());

        let mut empty_dst: [u8; 0] = [];
        empty_slab.fill_byte_window(0, &mut empty_dst);

        // Tiled `period_elems = 3, elem_bytes = 4` (`tile_len = 12`) across `4 MiB` (`2` worker stripes, `2_097_152 % 12 == 8 > 0`)
        let tiled_slab = PeriodicHbmSlab {
            elem_count: 1_048_576,
            elem_bytes: 4,
            period_elems: 3,
            root_is_f32: false,
            period_bytes: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        };
        let mut win = [0_u8; 16];
        tiled_slab.fill_byte_window(5, &mut win);
        assert_eq!(win.first().copied(), Some(6));
        let mat_tiled = tiled_slab.materialize_vec();
        assert_eq!(mat_tiled.len(), 4_194_304);
        assert_eq!(mat_tiled.get(2_097_152).copied(), Some(9));

        // `period_elems > 0` with empty `period_bytes` (`root_is_f32 = false`) + `period_elems == 0` (`root_is_f32 = true`)
        let s32_iota_deg = PeriodicHbmSlab {
            elem_count: 8,
            elem_bytes: 4,
            period_elems: 1,
            root_is_f32: false,
            period_bytes: Vec::new(),
        };
        let mut deg_win = [0_u8; 8];
        s32_iota_deg.fill_byte_window(0, &mut deg_win);
        assert_eq!(deg_win, [0, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(s32_iota_deg.materialize_vec().len(), 32);

        let f32_iota_slab = PeriodicHbmSlab {
            elem_count: 8,
            elem_bytes: 4,
            period_elems: 0,
            root_is_f32: true,
            period_bytes: Vec::new(),
        };
        let mut f32_win = [0_u8; 8];
        f32_iota_slab.fill_byte_window(0, &mut f32_win);
        assert_eq!(f32_win.get(4..8), Some(&1.0_f32.to_le_bytes()[..]));
        assert_eq!(f32_iota_slab.materialize_vec().len(), 32);

        // `SparseHbmStore` periodic slab insertion, page cleanup, exact/partial eviction, and boundary reads
        let mut store = SparseHbmStore::new();
        store.insert_periodic_slab(0x1000_0000, empty_slab);
        store.write_bytes(0x1000_1000, &[0xEE_u8; 16]);
        let p64k = PeriodicHbmSlab {
            elem_count: 16_384,
            elem_bytes: 4,
            period_elems: 1,
            root_is_f32: false,
            period_bytes: vec![0xAA, 0xBB, 0xCC, 0xDD],
        };
        store.insert_periodic_slab(0x1000_0000, p64k.clone());
        store.insert_periodic_slab(0x2000_0000, p64k.clone());

        // `exact_periodic_slab` miss vs hit + `read_bytes` exact hit
        assert!(store.exact_periodic_slab(0x1000_0000, 16).is_none());
        assert_eq!(store.read_bytes(0x1000_0000, 65_536).len(), 65_536);

        // `read_into`: inside periodic slab, crossing end of predecessor, after predecessor, and before first crossing into it
        let mut inside = [0_u8; 4];
        store.read_into(0x1000_0004, &mut inside);
        assert_eq!(inside, [0xAA, 0xBB, 0xCC, 0xDD]);

        let mut cross_end = vec![0_u8; 65_536];
        store.read_into(0x1000_8000, &mut cross_end);
        assert_eq!(cross_end.first().copied(), Some(0xAA));
        assert_eq!(cross_end.last().copied(), Some(0));

        let mut gap_buf = [0_u8; 16];
        store.read_into(0x1500_0000, &mut gap_buf);
        assert_eq!(gap_buf, [0_u8; 16]);

        let mut cross_start = vec![0_u8; 8192];
        store.read_into(0x0FFF_F000, &mut cross_start);
        assert_eq!(cross_start.first().copied(), Some(0));
        assert_eq!(cross_start.get(4096).copied(), Some(0xAA));

        // `evict_covered_periodic_slabs` (`range_start >= range_end` + exact covered eviction) & `materialize_*`
        store.evict_covered_periodic_slabs(0x1000_0000, 0x1000_0000);
        let p128k = PeriodicHbmSlab {
            elem_count: 32_768,
            ..p64k
        };
        store.insert_periodic_slab(0x1000_0000, p128k);

        store.materialize_overlapping_periodic_slabs(0x1000_0000, 0x1000_0000);
        store.materialize_overlapping_periodic_slabs(0x0800_0000, 0x0900_0000);
        store.materialize_overlapping_periodic_slabs(0x1500_0000, 0x1501_0000);
        store.materialize_overlapping_periodic_slabs(0x1001_0000, 0x1003_0000);
        store.materialize_periodic_inputs(&[(0, 16), (0x2000_0000, 0), (0x2000_0000, 4096)]);
        assert!(store.periodic_slabs.is_empty());
    }

    /// Exercises `is_pure_periodic_elementwise_program`, `resize_periodic_program`,
    /// `decode_positive_divisor_scalar`, `trace_positive_constant_divisor`, and
    /// `extract_positive_rem_divisor` across all branch arms.
    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_periodic_elementwise_classifiers_and_divisor_tracers() -> LibTpuResult<()> {
        use crate::compiler::{
            FusedElementwiseDag, FusedExternalInputStride, FusedMicroInstruction,
            FusedOperandSource, InstructionAttrs, TpuInstructionBundle, TpuOpCode,
        };
        use crate::types::{FusionKind, FusionRegionId, Shape};

        let base = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<16xf32>) -> tensor<16xf32> { return %x : tensor<16xf32> } }",
            &[],
        )?;
        let sh_1 = Shape::new(ElementType::F32, vec![1], None, None)?;
        let sh_2 = Shape::new(ElementType::F32, vec![2], None, None)?;
        let sh_16 = Shape::new(ElementType::F32, vec![16], None, None)?;
        let sh_1_s32 = Shape::new(ElementType::S32, vec![1], None, None)?;

        let mk_b = |opcode: TpuOpCode, attrs: InstructionAttrs| TpuInstructionBundle {
            pc_offset: 0,
            opcode,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs,
        };

        // 1. `is_pure_periodic_elementwise_program`
        let mut p_empty = base.clone();
        p_empty.instruction_bundles.clear();
        assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_empty, 16));

        let mut p_two_outs = base.clone();
        p_two_outs.output_shapes = vec![sh_16.clone(), sh_16.clone()];
        assert!(
            !ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_two_outs, 16)
        );

        for bad_attrs in [
            InstructionAttrs {
                extra_output_shapes: vec![sh_1.clone()],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                sub_computations: vec![Vec::new()],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                reduce_dims: vec![0],
                ..InstructionAttrs::default()
            },
            InstructionAttrs {
                input_shapes: vec![sh_2],
                ..InstructionAttrs::default()
            },
        ] {
            let mut p = base.clone();
            p.instruction_bundles = vec![mk_b(TpuOpCode::AddF32, bad_attrs)];
            assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p, 16));
        }

        let mut p_bcast_bad_dims = base.clone();
        p_bcast_bad_dims.instruction_bundles = vec![mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                broadcast_dims: vec![0],
                input_shapes: vec![sh_1.clone()],
                output_shape: Some(sh_16.clone()),
                ..InstructionAttrs::default()
            },
        )];
        assert!(
            !ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(
                &p_bcast_bad_dims,
                16
            )
        );

        let mut p_bcast_bad_in = base.clone();
        p_bcast_bad_in.instruction_bundles = vec![mk_b(
            TpuOpCode::BroadcastInDim,
            InstructionAttrs {
                input_shapes: vec![sh_16.clone()],
                output_shape: Some(sh_16.clone()),
                ..InstructionAttrs::default()
            },
        )];
        assert!(
            !ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(
                &p_bcast_bad_in,
                16
            )
        );

        let mk_dag = |out_elems: usize, strides: Vec<FusedExternalInputStride>| {
            Some(FusedElementwiseDag {
                kind: FusionKind::LoopElementwise,
                region_id: FusionRegionId(0),
                output_elems: out_elems,
                num_local_regs: 1,
                output_reg: 0,
                external_strides: strides,
                ops: Vec::new(),
            })
        };
        for bad_dag in [
            mk_dag(8, vec![FusedExternalInputStride::contiguous(16)]),
            mk_dag(
                16,
                vec![FusedExternalInputStride {
                    repeat_inner: 2,
                    mod_len: 2,
                }],
            ),
            mk_dag(
                16,
                vec![FusedExternalInputStride {
                    repeat_inner: 1,
                    mod_len: 2,
                }],
            ),
        ] {
            let mut p = base.clone();
            p.instruction_bundles = vec![mk_b(
                TpuOpCode::FusedElementwise,
                InstructionAttrs {
                    fused_dag: bad_dag,
                    ..InstructionAttrs::default()
                },
            )];
            assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p, 16));
        }

        let mut p_dot = base.clone();
        p_dot.instruction_bundles =
            vec![mk_b(TpuOpCode::DotGeneralF32, InstructionAttrs::default())];
        assert!(!ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_dot, 16));

        let mut p_good = base.clone();
        p_good.parameter_shapes = vec![sh_16.clone(), sh_1.clone()];
        p_good.instruction_bundles = vec![
            mk_b(TpuOpCode::OutboundDma, InstructionAttrs::default()),
            mk_b(
                TpuOpCode::Clamp,
                InstructionAttrs {
                    input_shapes: vec![sh_1.clone(), sh_16.clone()],
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::BroadcastInDim,
                InstructionAttrs {
                    input_shapes: vec![sh_1],
                    output_shape: Some(sh_16.clone()),
                    ..InstructionAttrs::default()
                },
            ),
            mk_b(
                TpuOpCode::FusedElementwise,
                InstructionAttrs {
                    output_shape: Some(sh_16.clone()),
                    fused_dag: mk_dag(
                        16,
                        vec![
                            FusedExternalInputStride {
                                repeat_inner: 16,
                                mod_len: 1,
                            },
                            FusedExternalInputStride {
                                repeat_inner: 1,
                                mod_len: 16,
                            },
                        ],
                    ),
                    ..InstructionAttrs::default()
                },
            ),
        ];
        assert!(ArchitecturalBitStreamEngine::is_pure_periodic_elementwise_program(&p_good, 16));

        // 2. `resize_periodic_program` across all 4 `external_strides` branches
        let mut p_resize = p_good;
        p_resize.instruction_bundles.push(mk_b(
            TpuOpCode::FusedElementwise,
            InstructionAttrs {
                fused_dag: mk_dag(
                    16,
                    vec![
                        FusedExternalInputStride {
                            repeat_inner: 1,
                            mod_len: 16,
                        },
                        FusedExternalInputStride {
                            repeat_inner: 1,
                            mod_len: 1,
                        },
                        FusedExternalInputStride {
                            repeat_inner: 16,
                            mod_len: 1,
                        },
                        FusedExternalInputStride {
                            repeat_inner: 2,
                            mod_len: 2,
                        },
                    ],
                ),
                ..InstructionAttrs::default()
            },
        ));
        let mini = ArchitecturalBitStreamEngine::resize_periodic_program(&p_resize, 16, 4);
        assert_eq!(
            mini.output_shapes.first().map(Shape::element_count),
            Some(4)
        );

        // 3. `decode_positive_divisor_scalar`
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(ElementType::S32, &[1, 2]),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                ElementType::S32,
                &0_i32.to_le_bytes()
            ),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                ElementType::S32,
                &16_i32.to_le_bytes()
            ),
            Some(16)
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                ElementType::Bf16,
                &[0, 0, 0, 0]
            ),
            None
        );
        for bad_f in [f32::NAN, 0.0_f32, 2.5_f32] {
            assert_eq!(
                ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                    ElementType::F32,
                    &bad_f.to_le_bytes()
                ),
                None
            );
        }
        assert_eq!(
            ArchitecturalBitStreamEngine::decode_positive_divisor_scalar(
                ElementType::F32,
                &64.0_f32.to_le_bytes()
            ),
            Some(64)
        );

        // 4. `trace_positive_constant_divisor`
        let mut p_trace = base;
        p_trace.parameter_shapes = vec![sh_1_s32.clone(), sh_16];
        p_trace.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::OutboundDma,
                operand_slots: vec![0],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Constant,
                operand_slots: Vec::new(),
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    constant_bytes: 32_i32.to_le_bytes().to_vec(),
                    output_shape: Some(sh_1_s32),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Select,
                operand_slots: vec![0, 1, 2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![3],
                output_slot: 4,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Select,
                operand_slots: vec![0, 1],
                output_slot: 5,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Identity,
                operand_slots: vec![6],
                output_slot: 6,
                sync_flag_id: 0,
                attrs: InstructionAttrs::default(),
            },
        ];
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 0, &[]),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
                &p_trace,
                0,
                &[Vec::new(), Vec::new()]
            ),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
                &p_trace,
                1,
                &[Vec::new(), vec![1, 0, 0, 0]]
            ),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(
                &p_trace,
                0,
                &[12_i32.to_le_bytes().to_vec(), Vec::new()]
            ),
            Some(12)
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 4, &[]),
            Some(32)
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 5, &[]),
            None
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::trace_positive_constant_divisor(&p_trace, 6, &[]),
            None
        );

        // 5. `extract_positive_rem_divisor`
        let mk_micro = |opcode: TpuOpCode, src0: FusedOperandSource, src1: FusedOperandSource| {
            FusedMicroInstruction {
                opcode,
                dst_reg: 0,
                src0,
                src1,
                src2: FusedOperandSource::LocalReg(0),
                cmp_dir: 0,
            }
        };
        let mut p_rem = p_trace.clone();
        p_rem.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Rem,
            operand_slots: vec![99, 2],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        p_rem.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![0, 2],
            output_slot: 8,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        p_rem.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![0, 2],
            output_slot: 9,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                fused_dag: Some(FusedElementwiseDag {
                    kind: FusionKind::LoopElementwise,
                    region_id: FusionRegionId(1),
                    output_elems: 16,
                    num_local_regs: 1,
                    output_reg: 0,
                    external_strides: Vec::new(),
                    ops: vec![
                        mk_micro(
                            TpuOpCode::AddF32,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::LocalReg(0),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::LocalReg(0),
                            FusedOperandSource::LocalReg(0),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(1),
                            FusedOperandSource::LocalReg(0),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::LocalReg(0),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::from_const_f32(f32::NAN),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::from_const_f32(0.0),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::from_const_f32(3.5),
                        ),
                        mk_micro(
                            TpuOpCode::Rem,
                            FusedOperandSource::ExternalInput(0),
                            FusedOperandSource::from_const_f32(16.0),
                        ),
                    ],
                }),
                ..InstructionAttrs::default()
            },
        });
        assert_eq!(
            ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem, 0, &[]),
            Some(16)
        );

        let mut p_rem_ext = p_trace.clone();
        p_rem_ext.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::FusedElementwise,
            operand_slots: vec![0, 2],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                fused_dag: Some(FusedElementwiseDag {
                    kind: FusionKind::LoopElementwise,
                    region_id: FusionRegionId(2),
                    output_elems: 16,
                    num_local_regs: 1,
                    output_reg: 0,
                    external_strides: Vec::new(),
                    ops: vec![mk_micro(
                        TpuOpCode::Rem,
                        FusedOperandSource::ExternalInput(0),
                        FusedOperandSource::ExternalInput(1),
                    )],
                }),
                ..InstructionAttrs::default()
            },
        });
        assert_eq!(
            ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem_ext, 0, &[]),
            Some(32)
        );
        assert_eq!(
            ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_trace, 0, &[]),
            None
        );

        let mut p_rem_direct = p_trace;
        p_rem_direct.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Rem,
            operand_slots: vec![0, 2],
            output_slot: 7,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        assert_eq!(
            ArchitecturalBitStreamEngine::extract_positive_rem_divisor(&p_rem_direct, 0, &[]),
            Some(32)
        );
        Ok(())
    }

    /// Exercises `try_step_periodic_hbm_slab` across all 0-input (`Iota` + scalar splat) and
    /// periodic-input (`Rem` + elementwise follow-ups) branches, plus `execute_from_hbm` periodic
    /// fast-return and `TpuGeneration::V6e` `SparseCore` `.rodata` branches.
    #[test]
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    fn test_try_step_periodic_hbm_slab_and_v6e_sparsecore_branches() -> LibTpuResult<()> {
        use crate::compiler::{InstructionAttrs, TpuInstructionBundle, TpuOpCode};
        use crate::types::Shape;

        let base = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main() -> tensor<4194304xi32> { %0 = stablehlo.iota dim = 0 : tensor<4194304xi32> return %0 : tensor<4194304xi32> } }",
            &[],
        )?;
        let hbm = Arc::new(Mutex::new(SparseHbmStore::new()));
        let sh_4m_s32 = Shape::new(ElementType::S32, vec![4_194_304], None, None)?;
        let sh_4m_f32 = Shape::new(ElementType::F32, vec![4_194_304], None, None)?;
        let sh_8m_bf16 = Shape::new(ElementType::Bf16, vec![8_388_608], None, None)?;
        let sh_1_f32 = Shape::new(ElementType::F32, vec![1], None, None)?;
        let sh_1_bf16 = Shape::new(ElementType::Bf16, vec![1], None, None)?;
        let sh_2_f32 = Shape::new(ElementType::F32, vec![2], None, None)?;

        // 1. Output descriptor & shape guards
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &base,
            &[],
            &[]
        ));
        let mut p_no_out_sh = base.clone();
        p_no_out_sh.output_shapes.clear();
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_no_out_sh,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
        for bad_out in [
            (0_u64, MIN_PERIODIC_SLAB_BYTES),
            (0x1000_0000, 4096),
            (0x1000_0001, MIN_PERIODIC_SLAB_BYTES),
            (0x1000_0000, MIN_PERIODIC_SLAB_BYTES + 16),
        ] {
            assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
                &hbm,
                &base,
                &[],
                &[bad_out]
            ));
        }
        for bad_sh in [
            Shape::new(ElementType::F64, vec![2_097_152], None, None)?,
            Shape::new(ElementType::F32, vec![0], None, None)?,
            Shape::new(ElementType::F32, vec![4], None, None)?,
        ] {
            let mut p = base.clone();
            p.output_shapes = vec![bad_sh];
            assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
                &hbm,
                &p,
                &[],
                &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
            ));
        }

        // 2. 0-input `Iota` guards (`>1` compute bundles, `Bf16` iota, `> i32::MAX` elems, 2D `iota_dim = 0` & `1`)
        let mut p_two_b = base.clone();
        p_two_b.instruction_bundles.push(TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        });
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_two_b,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_bf16_iota = base.clone();
        p_bf16_iota.output_shapes = vec![sh_8m_bf16.clone()];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_bf16_iota,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let huge_elems = 2_147_483_648_usize;
        let mut p_i32_overflow = base.clone();
        p_i32_overflow.output_shapes = vec![Shape::new(
            ElementType::S32,
            vec![2_147_483_648],
            None,
            None,
        )?];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_i32_overflow,
            &[],
            &[(0x1000_0000, huge_elems * 4)]
        ));

        for dim in [0_usize, 1_usize] {
            let mut p_2d_iota = base.clone();
            p_2d_iota.output_shapes = vec![Shape::new(
                ElementType::S32,
                vec![2, 2_097_152],
                None,
                None,
            )?];
            p_2d_iota.instruction_bundles = vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::OutboundDma,
                    operand_slots: Vec::new(),
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs::default(),
                },
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Iota,
                    operand_slots: Vec::new(),
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        iota_dim: dim,
                        ..InstructionAttrs::default()
                    },
                },
            ];
            assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
                &hbm,
                &p_2d_iota,
                &[],
                &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
            ));
        }

        // Valid 0-input `F32` `Iota` + 0-input `[OutboundDma]` (`tile.len() != out_elem_bytes`) + `F32` & `Bf16` scalar splats
        let mut p_f32_iota = base.clone();
        p_f32_iota.output_shapes = vec![sh_4m_f32.clone()];
        assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_f32_iota,
            &[],
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_dma_only = base.clone();
        p_dma_only.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::OutboundDma,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_dma_only,
            &[],
            &[(0x1100_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_single_non_iota = base.clone();
        p_single_non_iota.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: Vec::new(),
            output_slot: 0,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_single_non_iota,
            &[],
            &[(0x1100_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        for (out_addr, c_bytes, sh_1, sh_full) in [
            (
                0x1100_0000_u64,
                3.25_f32.to_le_bytes().to_vec(),
                sh_1_f32.clone(),
                sh_4m_f32.clone(),
            ),
            (
                0x1300_0000_u64,
                vec![0x00, 0x40],
                sh_1_bf16,
                sh_8m_bf16.clone(),
            ),
        ] {
            let mut p_splat = base.clone();
            p_splat.parameter_shapes.clear();
            p_splat.output_shapes = vec![sh_full.clone()];
            p_splat.output_slots = vec![1];
            p_splat.instruction_bundles = vec![
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::Constant,
                    operand_slots: Vec::new(),
                    output_slot: 0,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        constant_bytes: c_bytes,
                        output_shape: Some(sh_1.clone()),
                        ..InstructionAttrs::default()
                    },
                },
                TpuInstructionBundle {
                    pc_offset: 0,
                    opcode: TpuOpCode::BroadcastInDim,
                    operand_slots: vec![0],
                    output_slot: 1,
                    sync_flag_id: 0,
                    attrs: InstructionAttrs {
                        input_shapes: vec![sh_1],
                        output_shape: Some(sh_full),
                        ..InstructionAttrs::default()
                    },
                },
            ];
            assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
                &hbm,
                &p_splat,
                &[],
                &[(out_addr, MIN_PERIODIC_SLAB_BYTES)]
            ));
        }

        // 3. Periodic-input guards and end-to-end `Rem` + `Convert(F32 -> Bf16)` steps
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &base,
            &[(0x1000_0000, 4); 9],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &base,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_non_ew = base.clone();
        p_non_ew.parameter_shapes = vec![sh_4m_s32.clone()];
        p_non_ew.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::DotGeneralF32,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_non_ew,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_id = base.clone();
        p_id.parameter_shapes = vec![sh_4m_f32.clone()];
        p_id.output_shapes = vec![sh_4m_f32.clone()];
        p_id.output_slots = vec![1];
        p_id.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Identity,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs::default(),
        }];
        // Missing periodic slab, wrong `in_len`, wrong `ps.elem_count`, and unreduced `period_elems == 0` without `Rem`
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_id,
            &[(0x7777_0000, MIN_PERIODIC_SLAB_BYTES)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_id,
            &[(0x1000_0000, 4096)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
        hbm.lock().insert_periodic_slab(
            0x1500_0000,
            PeriodicHbmSlab {
                elem_count: 8_388_608,
                elem_bytes: 2,
                period_elems: 1,
                root_is_f32: false,
                period_bytes: vec![0, 0],
            },
        );
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_id,
            &[(0x1500_0000, MIN_PERIODIC_SLAB_BYTES)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_id,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        // Duplicate periodic inputs, `p_elems == 2`, scalar `in_addr == 0` / `in_len == 0`, and scalar-only parameter
        let mut p_two_per = p_id.clone();
        p_two_per.parameter_shapes = vec![sh_4m_f32.clone(), sh_4m_f32.clone()];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_two_per,
            &[
                (0x1000_0000, MIN_PERIODIC_SLAB_BYTES),
                (0x1000_0000, MIN_PERIODIC_SLAB_BYTES)
            ],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_bad_p2 = p_id.clone();
        p_bad_p2.parameter_shapes = vec![sh_4m_f32.clone(), sh_2_f32];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_bad_p2,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0000, 8)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_with_scalar = p_id.clone();
        p_with_scalar.parameter_shapes = vec![sh_4m_f32.clone(), sh_1_f32.clone()];
        for bad_sc in [(0_u64, 4_usize), (0x1200_0000, 0)] {
            assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
                &hbm,
                &p_with_scalar,
                &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), bad_sc],
                &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
            ));
        }

        let mut p_scalar_only = p_id.clone();
        p_scalar_only.parameter_shapes = vec![sh_1_f32.clone()];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_scalar_only,
            &[(0x1200_0000, 4)],
            &[(0x2000_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        // `in_slab.root_is_f32 && elem_count > 16_777_216` precision guard (zero heap allocation)
        let over_f32_elems = 16_778_240_usize;
        let sh_over_f32 = Shape::new(ElementType::F32, vec![16_778_240], None, None)?;
        hbm.lock().insert_periodic_slab(
            0x1600_0000,
            PeriodicHbmSlab {
                elem_count: over_f32_elems,
                elem_bytes: 4,
                period_elems: 0,
                root_is_f32: true,
                period_bytes: Vec::new(),
            },
        );
        let mut p_over_f32 = p_id.clone();
        p_over_f32.parameter_shapes = vec![sh_over_f32.clone()];
        p_over_f32.output_shapes = vec![sh_over_f32];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_over_f32,
            &[(0x1600_0000, over_f32_elems * 4)],
            &[(0x2000_0000, over_f32_elems * 4)]
        ));

        // Valid `F32` `Iota + Rem % 8.0` with 1-element scalar param (`root_is_f32 == true`)
        hbm.lock().write_bytes(0x1200_0000, &8.0_f32.to_le_bytes());
        let mut p_f32_rem = base.clone();
        p_f32_rem.parameter_shapes = vec![sh_4m_f32.clone(), sh_1_f32.clone()];
        p_f32_rem.output_shapes = vec![sh_4m_f32.clone()];
        p_f32_rem.output_slots = vec![3];
        p_f32_rem.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_1_f32],
                    output_shape: Some(sh_4m_f32.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Rem,
                operand_slots: vec![0, 2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_4m_f32.clone(), sh_4m_f32.clone()],
                    output_shape: Some(sh_4m_f32),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_f32_rem,
            &[(0x1000_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0000, 4)],
            &[(0x1700_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        // Valid `execute_from_hbm` `.rodata` `S32` `Iota` (`2669:24(T=0)`) + `S32` `Rem % 8` (`root_is_f32 == false`)
        let iota_cmem = base.serialize();
        let iota_imem = base.relocate_generation_bitstream(TpuGeneration::V5e, &[], &[]);
        {
            let mut g = hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &iota_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &iota_cmem);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        let mut tc = 0_u32;
        let iota_sum = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V5e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                iota_imem.len(),
                iota_cmem.len(),
                0,
                &[],
                &[(0x1800_0000, MIN_PERIODIC_SLAB_BYTES)],
                0,
                &mut tc,
            )?
        };
        assert_eq!(iota_sum.trace_records_emitted, 0);

        let sh_1_s32 = Shape::new(ElementType::S32, vec![1], None, None)?;
        hbm.lock().write_bytes(0x1200_0100, &8_i32.to_le_bytes());
        let mut p_s32_rem = base;
        p_s32_rem.parameter_shapes = vec![sh_4m_s32.clone(), sh_1_s32.clone()];
        p_s32_rem.output_shapes = vec![sh_4m_s32.clone()];
        p_s32_rem.output_slots = vec![3];
        p_s32_rem.instruction_bundles = vec![
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::BroadcastInDim,
                operand_slots: vec![1],
                output_slot: 2,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_1_s32],
                    output_shape: Some(sh_4m_s32.clone()),
                    ..InstructionAttrs::default()
                },
            },
            TpuInstructionBundle {
                pc_offset: 0,
                opcode: TpuOpCode::Rem,
                operand_slots: vec![0, 2],
                output_slot: 3,
                sync_flag_id: 0,
                attrs: InstructionAttrs {
                    input_shapes: vec![sh_4m_s32.clone(), sh_4m_s32.clone()],
                    output_shape: Some(sh_4m_s32),
                    ..InstructionAttrs::default()
                },
            },
        ];
        assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_s32_rem,
            &[(0x1800_0000, MIN_PERIODIC_SLAB_BYTES), (0x1200_0100, 4)],
            &[(0x1900_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        // `period_elems > 0` (`8`): mismatched output byte width (`new_tile.len() != period * 2`) vs `Convert(F32 -> Bf16)` (`out_elem_bytes <= 2`)
        let sh_8m_f32 = Shape::new(ElementType::F32, vec![8_388_608], None, None)?;
        hbm.lock().insert_periodic_slab(
            0x1A00_0000,
            PeriodicHbmSlab {
                elem_count: 8_388_608,
                elem_bytes: 4,
                period_elems: 8,
                root_is_f32: false,
                period_bytes: vec![0_u8; 32],
            },
        );
        let mut p_mismatch_len = p_id;
        p_mismatch_len.parameter_shapes = vec![sh_8m_f32.clone()];
        p_mismatch_len.output_shapes = vec![sh_8m_bf16.clone()];
        assert!(!ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_mismatch_len,
            &[(0x1A00_0000, 33_554_432)],
            &[(0x1C00_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        let mut p_conv_bf16 = p_mismatch_len;
        p_conv_bf16.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::Convert,
            operand_slots: vec![0],
            output_slot: 1,
            sync_flag_id: 0,
            attrs: InstructionAttrs {
                input_shapes: vec![sh_8m_f32],
                output_shape: Some(sh_8m_bf16),
                ..InstructionAttrs::default()
            },
        }];
        assert!(ArchitecturalBitStreamEngine::try_step_periodic_hbm_slab(
            &hbm,
            &p_conv_bf16,
            &[(0x1A00_0000, 33_554_432)],
            &[(0x1C00_0000, MIN_PERIODIC_SLAB_BYTES)]
        ));

        // 4. `TpuGeneration::V6e` `.rodata` + `SparseCore` (`2866:24(F=0)` fast-slot 16B V2 & `2891:28(F=0)` non-fast-slot 24B V3)
        let small_rodata = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> { return %x : tensor<4xf32> } }",
            &[],
        )?;
        let small_cmem = small_rodata.serialize();
        let v6e_imem = encode_bundle_for_generation(TpuGeneration::V6e, &LloBundle::default());
        let sc3_inst = SparseCoreV3Codec::encode(&SparseCoreV3Instruction {
            subcore: SparseCoreSubcoreKind::Tec,
            op: SparseCoreOp::SpmemGatherDma,
            optimizer_id: 0,
            quant_mode: 0,
            vector_lanes: 16,
            spmem_offset: 0,
            hbm3e_byte_address: 0x1000_0000,
            sync_flag_id: 5,
        });
        let fast_v6e_slot = HBM_IMEM_TENSORCORE_BASE + 0x50000;
        register_resident_imem_slot_entry(
            fast_v6e_slot,
            TpuGeneration::V6e,
            &v6e_imem,
            &small_rodata,
        );
        {
            let mut g = hbm.lock();
            g.write_bytes(HBM_IMEM_TENSORCORE_BASE, &v6e_imem);
            g.write_bytes(HBM_CMEM_RODATA_BASE, &small_cmem);
            g.write_bytes(HBM_IMEM_SPARSECORE_BASE, &sc3_inst);
            g.write_bytes(0x2200_0000, &[0_u8; 16]);
        }
        ArchitecturalBitStreamEngine::clear_program_cache();
        let fast_sc16 = {
            let _prof_guard = PROFILER_TEST_SERIAL_LOCK.lock();
            ArchitecturalBitStreamEngine::execute_from_hbm(
                TpuGeneration::V6e,
                DeviceId(0),
                &hbm,
                None,
                fast_v6e_slot,
                v6e_imem.len(),
                0,
                SparseCoreV2Codec::BUNDLE_BYTES,
                &[(0x2200_0000, 16)],
                &[(0x2200_1000, 16)],
                0,
                &mut tc,
            )?
        };
        assert_eq!(fast_sc16.sc_instructions_retired, 1);

        let rodata_sc24 = ArchitecturalBitStreamEngine::execute_from_hbm(
            TpuGeneration::V6e,
            DeviceId(0),
            &hbm,
            None,
            HBM_IMEM_TENSORCORE_BASE,
            v6e_imem.len(),
            small_cmem.len(),
            SparseCoreV3Codec::BUNDLE_BYTES,
            &[(0x2200_0000, 16)],
            &[(0x2200_1000, 16)],
            0,
            &mut tc,
        )?;
        assert_eq!(rodata_sc24.sc_instructions_retired, 1);

        // Cover all `execute_from_hbm_with_cached_outputs` branches (`< HBM_SLAB_MIN_BYTES`, `>= HBM_SLAB_MIN_BYTES`,
        // `out_len > max_cached_bytes`, `out_addr == 0`, and `in_place_mask == true`)
        let (_, cached_small_hit) =
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V6e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                v6e_imem.len(),
                small_cmem.len(),
                0,
                &[(0x2200_0000, 16)],
                &[(0x2200_1000, 16), (0, 16)],
                0,
                &mut tc,
                64,
            )?;
        assert!(cached_small_hit.is_some_and(|v| {
            v.len() == 2
                && v.first().is_some_and(Option::is_some)
                && v.get(1).is_some_and(Option::is_none)
        }));

        let (_, cached_small_too_big) =
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V6e,
                DeviceId(0),
                &hbm,
                None,
                HBM_IMEM_TENSORCORE_BASE,
                v6e_imem.len(),
                small_cmem.len(),
                0,
                &[(0x2200_0000, 16)],
                &[(0x2200_1000, 16)],
                0,
                &mut tc,
                8,
            )?;
        assert!(cached_small_too_big.is_none());

        let slab_rodata = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%x: tensor<16384xf32>) -> tensor<16384xf32> { return %x : tensor<16384xf32> } }",
            &[],
        )?;
        let slab_imem = slab_rodata.relocate_generation_bitstream(
            TpuGeneration::V6e,
            &[crate::types::DeviceAddress(0x2300_0000)],
            &[crate::types::DeviceAddress(0x2310_0000)],
        );
        let slab_slot = HBM_IMEM_TENSORCORE_BASE + 0x9000;
        register_resident_imem_slot_entry(slab_slot, TpuGeneration::V6e, &slab_imem, &slab_rodata);
        hbm.lock()
            .write_owned_bytes(0x2300_0000, vec![0_u8; HBM_SLAB_MIN_BYTES]);
        let (_, cached_slab_hit) =
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V6e,
                DeviceId(0),
                &hbm,
                None,
                slab_slot,
                slab_imem.len(),
                0,
                0,
                &[(0x2300_0000, HBM_SLAB_MIN_BYTES)],
                &[(0x2310_0000, HBM_SLAB_MIN_BYTES)],
                0,
                &mut tc,
                HBM_SLAB_MIN_BYTES,
            )?;
        assert!(
            cached_slab_hit.is_some_and(|v| v.len() == 1 && v.first().is_some_and(Option::is_some))
        );

        let (_, cached_slab_skip) =
            ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
                TpuGeneration::V6e,
                DeviceId(0),
                &hbm,
                None,
                slab_slot,
                slab_imem.len(),
                0,
                0,
                &[(0x2300_0000, HBM_SLAB_MIN_BYTES)],
                &[(0x2310_0000, HBM_SLAB_MIN_BYTES)],
                0,
                &mut tc,
                16,
            )?;
        assert!(cached_slab_skip.is_none());

        // `in_place_mask == true` with `max_cached_bytes > 0`
        let mut sc_don_prog = CompiledProgram::compile(
            "mlir",
            b"module { func.func @main(%t: tensor<1024x16xf32>, %i: tensor<1xi32>, %u: tensor<1x16xf32>) -> (tensor<1024x16xf32>, tensor<1x16xf32>) { return %t, %u : tensor<1024x16xf32>, tensor<1x16xf32> } }",
            &[],
        )?;
        let tbl_sh = Shape::new(ElementType::F32, vec![1024, 16], None, None)?;
        let idx_sh = Shape::new(ElementType::S32, vec![1], None, None)?;
        let upd_sh = Shape::new(ElementType::F32, vec![1, 16], None, None)?;
        sc_don_prog.instruction_bundles = vec![TpuInstructionBundle {
            pc_offset: 0,
            opcode: TpuOpCode::SparseCoreEmbeddingUpdateFused,
            operand_slots: vec![0, 1, 2],
            output_slot: 3,
            sync_flag_id: 1,
            attrs: InstructionAttrs {
                input_shapes: vec![tbl_sh.clone(), idx_sh, upd_sh.clone()],
                output_shape: Some(tbl_sh.clone()),
                sparsecore_embedding_update: Some(Box::new(
                    crate::compiler::opcode::SparseCoreEmbeddingUpdateAttr {
                        table_rows: 1024,
                        feature_width: 16,
                        scatter_overwrite: true,
                        has_probe_gather: false,
                        probe_col_start: 0,
                        probe_col_limit: 16,
                        probe_col_stride: 1,
                    },
                )),
                ..InstructionAttrs::default()
            },
        }];
        sc_don_prog.output_slots = vec![3, 2];
        sc_don_prog.output_shapes = vec![tbl_sh, upd_sh];
        let sc_don_imem = sc_don_prog.relocate_generation_bitstream(TpuGeneration::V6e, &[], &[]);
        let sc_don_slot = HBM_IMEM_TENSORCORE_BASE + 0xA000;
        register_resident_imem_slot_entry(
            sc_don_slot,
            TpuGeneration::V6e,
            &sc_don_imem,
            &sc_don_prog,
        );
        {
            let mut g = hbm.lock();
            g.write_owned_bytes(0x2400_0000, vec![0_u8; HBM_SLAB_MIN_BYTES]);
            g.write_bytes(0x2410_0000, &[0_u8; 4]);
            g.write_bytes(0x2420_0000, &[0_u8; 64]);
        }
        let (_, cached_don) = ArchitecturalBitStreamEngine::execute_from_hbm_with_cached_outputs(
            TpuGeneration::V6e,
            DeviceId(0),
            &hbm,
            None,
            sc_don_slot,
            sc_don_imem.len(),
            0,
            0,
            &[
                (0x2400_0000, HBM_SLAB_MIN_BYTES),
                (0x2410_0000, 4),
                (0x2420_0000, 64),
            ],
            &[(0x2400_0000, HBM_SLAB_MIN_BYTES), (0x2430_0000, 64)],
            0,
            &mut tc,
            256,
        )?;
        assert!(cached_don.is_some_and(|v| {
            v.len() == 2
                && v.first().is_some_and(Option::is_none)
                && v.get(1).is_some_and(Option::is_some)
        }));
        let probe_cap = LARGE_HBM_SLAB_RECYCLE_THRESHOLD_BYTES + 4096;
        for _ in 0..8 {
            recycled_large_slab_pool().lock().clear();
            let mut seeded = Vec::with_capacity(probe_cap);
            seeded.push(0x7F_u8);
            recycle_large_hbm_slab(seeded);
            let popped = take_uninit_large_hbm_slab_capacity(probe_cap);
            assert!(popped.capacity() >= probe_cap);
            assert_eq!(popped.len(), 0);
        }
        // Exercise queried-slab epoch invalidation (`refresh` overwrite + `remove`) and medium TLS recycler:
        let med_buf = vec![0x11_u8; HBM_SLAB_MIN_BYTES * 2];
        refresh_slab_token(&med_buf);
        let ep_before = current_immutable_slab_epoch();
        refresh_slab_token(&med_buf);
        assert_eq!(current_immutable_slab_epoch(), ep_before);
        assert!(lookup_immutable_hbm_slab_token(&med_buf).is_some());
        refresh_slab_token(&med_buf);
        assert!(current_immutable_slab_epoch() > ep_before);
        let _ = lookup_immutable_hbm_slab_token(&med_buf);
        let ep_mid = current_immutable_slab_epoch();
        remove_slab_token(&med_buf);
        assert!(current_immutable_slab_epoch() > ep_mid);
        TLS_MEDIUM_HBM_SLABS.with(|c| c.borrow_mut().clear());
        let mut med_shrunk = Vec::with_capacity(HBM_SLAB_MIN_BYTES * 2);
        med_shrunk.resize(HBM_SLAB_MIN_BYTES, 0x22_u8);
        recycle_large_hbm_slab(med_shrunk);
        let grown = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES * 2);
        assert_eq!(grown.len(), HBM_SLAB_MIN_BYTES * 2);
        recycle_large_hbm_slab(grown);
        let shrunk = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES + 4096);
        assert_eq!(shrunk.len(), HBM_SLAB_MIN_BYTES + 4096);
        recycle_large_hbm_slab(shrunk);
        let uninit_med = take_uninit_large_hbm_slab_capacity(HBM_SLAB_MIN_BYTES + 4096);
        assert_eq!(uninit_med.len(), 0);
        for _ in 0..5 {
            recycle_large_hbm_slab(Vec::with_capacity(HBM_SLAB_MIN_BYTES * 2));
        }
        let _ = take_large_hbm_slab_for_overwrite(HBM_SLAB_MIN_BYTES * 8);
        let _ = take_uninit_large_hbm_slab_capacity(HBM_SLAB_MIN_BYTES * 8);
        Ok(())
    }
}
