//! Process-wide immutable HBM slab generation token registry (`IMMUTABLE_SLAB_TOKENS`).
//!
//! Shared across `libtpu-compiler` (`AlignedTensorSlab`) and `libtpu-core` (`SparseHbmStore`
//! and `PackedPanelCache`) so compile-time panel pre-warming and step-1 execution observe the
//! exact same token singletons.

use parking_lot::RwLock;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Minimum contiguous byte threshold (`2 KiB`) tracked in the immutable slab token registry.
pub const HBM_TOKEN_MIN_BYTES: usize = 2048;

/// Monotonic generation token generator for live immutable HBM slabs.
static NEXT_IMMUTABLE_SLAB_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Monotonic mutation epoch incremented whenever [`IMMUTABLE_SLAB_TOKENS`] adds or removes a queried slab.
static IMMUTABLE_SLAB_EPOCH: AtomicU64 = AtomicU64::new(1);

/// High-bit marker (`1 << 63`) set once a thread-local L1 panel cache has observed an entry's token.
const QUERIED_SLAB_TOKEN_FLAG: u64 = 1_u64 << 63;

/// Registry mapping live `(slab_ptr, slab_len)` extents to unique mutation tokens.
static IMMUTABLE_SLAB_TOKENS: OnceLock<RwLock<BTreeMap<(usize, usize), AtomicU64>>> =
    OnceLock::new();

/// Returns a reference to the process-wide immutable HBM slab token map.
fn immutable_slab_token_map() -> &'static RwLock<BTreeMap<(usize, usize), AtomicU64>> {
    IMMUTABLE_SLAB_TOKENS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Returns the current `IMMUTABLE_SLAB_EPOCH` generation counter.
#[inline]
#[must_use]
pub fn current_immutable_slab_epoch() -> u64 {
    IMMUTABLE_SLAB_EPOCH.load(Ordering::Acquire)
}

/// Registers or refreshes the unique immutable generation token for an HBM `slab`.
///
/// # Arguments
///
/// * `slab` - Contiguous slab slice stored in `SparseHbmStore` or `AlignedTensorSlab`.
pub fn refresh_slab_token(slab: &[u8]) {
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
pub fn remove_slab_token(slab: &[u8]) {
    remove_slab_token_addr_len(slab.as_ptr() as usize, slab.len());
}

/// Removes the immutable generation token recorded at `(addr, len)`.
///
/// # Arguments
///
/// * `addr` - Base pointer address of the registered slab.
/// * `len` - Byte length of the registered slab.
pub fn remove_slab_token_addr_len(addr: usize, len: usize) {
    if len >= HBM_TOKEN_MIN_BYTES {
        let prev = immutable_slab_token_map().write().remove(&(addr, len));
        if prev.is_some_and(|old| (old.into_inner() & QUERIED_SLAB_TOKEN_FLAG) != 0) {
            IMMUTABLE_SLAB_EPOCH.fetch_add(1, Ordering::Release);
        }
    }
}

/// Looks up the unique immutable generation token of `slice` if it borrows (or sub-slices) a live slab.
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
