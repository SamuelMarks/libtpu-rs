//! Cross-thread lock-free `PJRT_Event` completion handle pool (`LockFreePjrtEventSlab`).
//!
//! Eliminates `~1.0 us` cross-thread heap allocation/free and `AtomicU64` object-ID contention
//! when `TorchTPU` (`c10d` / `PrivateUse1` C++ autograd threads) and `JAX` 4-chip SPMD executors
//! allocate `PJRT_Event` handles on dispatch threads and destroy them on background consumer threads.

use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use crate::pjrt_types::PJRT_Event;

/// Number of cache-line-spaced atomic event slots in [`LockFreePjrtEventSlab`] (`64`).
const LOCK_FREE_EVENT_SLAB_CAPACITY: usize = 64;

/// Cache-line-padded atomic slot holding at most one pre-initialized ready [`PJRT_Event`] box.
#[repr(align(64))]
#[derive(Debug)]
struct AlignedAtomicEventSlot {
    /// Raw owned `*mut PJRT_Event` pointer (`null` when empty).
    ptr: AtomicPtr<PJRT_Event>,
}

/// Process-wide lock-free `PJRT_Event` completion handle pool (`LockFreePjrtEventSlab`).
#[derive(Debug)]
pub struct LockFreePjrtEventSlab {
    /// Fixed array of cache-line-padded atomic `PJRT_Event*` slots.
    slots: [AlignedAtomicEventSlot; LOCK_FREE_EVENT_SLAB_CAPACITY],
    /// Monotonic consumer cursor tracking the next slot to probe on checkout.
    read_cursor: AtomicU64,
    /// Monotonic producer cursor tracking the next slot to populate on recycle.
    write_cursor: AtomicU64,
    /// Cumulative lock-free reuse hits.
    hits: AtomicU64,
}

impl Default for LockFreePjrtEventSlab {
    fn default() -> Self {
        Self::new()
    }
}

impl LockFreePjrtEventSlab {
    /// Constructs an empty [`LockFreePjrtEventSlab`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| AlignedAtomicEventSlot {
                ptr: AtomicPtr::new(ptr::null_mut()),
            }),
            read_cursor: AtomicU64::new(0),
            write_cursor: AtomicU64::new(0),
            hits: AtomicU64::new(0),
        }
    }

    /// Attempts to pop a pre-initialized ready [`PJRT_Event`] pointer without locking.
    #[must_use]
    pub fn try_checkout_ready(&self) -> Option<*mut PJRT_Event> {
        let start =
            usize::try_from(self.read_cursor.fetch_add(1, Ordering::Relaxed) & 63).unwrap_or(0);
        let (before, from_start) = self.slots.split_at(start);
        for slot in from_start.iter().chain(before.iter()) {
            let taken = slot.ptr.swap(ptr::null_mut(), Ordering::Acquire);
            if !taken.is_null() {
                // SAFETY: `taken` was uniquely owned by `slot.ptr` and reset prior to insertion.
                unsafe {
                    (*taken).inner.reset_ready_ok_in_place();
                }
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(taken);
            }
        }
        None
    }

    /// Attempts to reset `event_ptr` in place and park it in an empty lock-free slot, returning
    /// `Ok(())` when retained or `Err(event_ptr)` when all probed slots are occupied.
    ///
    /// # Arguments
    ///
    /// * `event_ptr` - Non-null, uniquely owned `*mut PJRT_Event` being destroyed.
    ///
    /// # Errors
    ///
    /// Returns `Err(event_ptr)` if all probed lock-free slots are currently full so the caller can
    /// fall back to thread-local pooling or deallocation.
    ///
    /// # Safety
    ///
    /// `event_ptr` must be a valid, non-null, uniquely owned heap `PJRT_Event*` allocated via `Box`.
    pub unsafe fn try_recycle_ready(
        &self,
        event_ptr: *mut PJRT_Event,
    ) -> Result<(), *mut PJRT_Event> {
        // SAFETY: Caller guarantees `event_ptr` is valid and uniquely owned.
        unsafe {
            (*event_ptr).inner.reset_ready_ok_in_place();
        }
        let start =
            usize::try_from(self.write_cursor.fetch_add(1, Ordering::Relaxed) & 63).unwrap_or(0);
        let (before, from_start) = self.slots.split_at(start);
        for slot in from_start.iter().chain(before.iter()).take(8) {
            if slot
                .ptr
                .compare_exchange(
                    ptr::null_mut(),
                    event_ptr,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        Err(event_ptr)
    }

    /// Returns the cumulative number of lock-free `PJRT_Event` checkout hits.
    #[must_use]
    pub fn hit_count(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }
}

impl Drop for LockFreePjrtEventSlab {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            let p = *slot.ptr.get_mut();
            if !p.is_null() {
                // SAFETY: `p` is uniquely owned by `self.slots` during `Drop`.
                unsafe {
                    drop(Box::from_raw(p));
                }
            }
        }
    }
}

/// Returns the process-wide [`LockFreePjrtEventSlab`] singleton.
#[must_use]
pub fn global_lock_free_pjrt_event_slab() -> &'static LockFreePjrtEventSlab {
    static SLAB: OnceLock<LockFreePjrtEventSlab> = OnceLock::new();
    SLAB.get_or_init(LockFreePjrtEventSlab::new)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    //! Unit tests for `LockFreePjrtEventSlab` checkout, recycling, overflow, and `Default`.

    use super::*;
    use libtpu_core::pjrt::PjrtCoreEvent;

    /// Verifies `LockFreePjrtEventSlab::default`, checkout, 8-probe overflow, and drop cleanup.
    #[test]
    fn test_lock_free_pjrt_event_slab_checkout_recycle_and_overflow() {
        let slab = LockFreePjrtEventSlab::default();
        let _ = global_lock_free_pjrt_event_slab().hit_count();
        assert_eq!(slab.try_checkout_ready(), None);
        let mut overflow = Vec::new();
        for _ in 0..80_usize {
            let raw = Box::into_raw(Box::new(PJRT_Event {
                inner: PjrtCoreEvent::ready_ok(),
            }));
            // SAFETY: `raw` was just allocated via `Box::into_raw`.
            if let Err(unparked) = unsafe { slab.try_recycle_ready(raw) } {
                overflow.push(unparked);
            }
        }
        assert!(overflow.len() >= 16);
        for p in overflow {
            // SAFETY: Reclaiming unparked overflow boxes.
            unsafe {
                drop(Box::from_raw(p));
            }
        }
        let popped = slab.try_checkout_ready();
        assert!(popped.is_some());
        assert_eq!(slab.hit_count(), 1);
        if let Some(p) = popped {
            // SAFETY: Returning `p` back into `slab` so `Drop` exercises non-null cleanup.
            if let Err(unparked) = unsafe { slab.try_recycle_ready(p) } {
                // SAFETY: Reclaiming if slot happened to collide.
                unsafe {
                    drop(Box::from_raw(unparked));
                }
            }
        }
    }
}
