//! Opt-In `SharedArrayBuffer` Web Worker Pool & Lock-Free Atomic Epoch Ring (`worker_pool_sab.rs`).
//!
//! Coordinates multi-core virtual TPU mesh (`2x2x1`, `2x2x2`) SPMD collectives and tiled
//! `WasmSimd128` contractions when `crossOriginIsolated === true` and `SharedArrayBuffer` is present:
//! - When `worker_threads > 1` is requested in a non-isolated zero-header origin:
//!   - Degrades cleanly to single-thread `WasmSimd128` (`WasmWorkerThreadCount(0)`)
//!     by default (`strict_worker_threads == false`).
//!   - Returns [`LibTpuError::WasmRuntimeUnsupported`] when `strict_worker_threads == true`.
//! - Coordinates worker shards via a lock-free atomic epoch ring (`SabWorkerEpochRing`) with
//!   non-blocking work-stealing spin-assist safe on browser main UI threads (where blocking
//!   `Atomics.wait` / `memory.atomic.wait32` is forbidden by the WebAssembly & HTML specs).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use libtpu_types::{LibTpuError, LibTpuResult, WasmWorkerThreadCount};

/// Runtime browser isolation capability snapshot (`SabIsolationCapabilities`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SabIsolationCapabilities {
    /// Whether `globalThis.crossOriginIsolated === true` (`COOP: same-origin` + `COEP: require-corp`).
    pub cross_origin_isolated: bool,
    /// Whether `typeof globalThis.SharedArrayBuffer === "function"` is available.
    pub shared_array_buffer_available: bool,
    /// Whether `--features wasm-threads` was enabled at compile time.
    pub wasm_threads_feature_compiled: bool,
}

impl SabIsolationCapabilities {
    /// Returns `true` when multi-worker `SharedArrayBuffer` execution is fully supported.
    #[must_use]
    pub const fn can_spawn_sab_workers(self) -> bool {
        self.cross_origin_isolated
            && self.shared_array_buffer_available
            && self.wasm_threads_feature_compiled
    }
}

/// Probes `globalThis.crossOriginIsolated` and `SharedArrayBuffer` availability in the active JS/host environment.
#[must_use]
#[allow(clippy::missing_const_for_fn)]
pub fn probe_runtime_sab_isolation() -> SabIsolationCapabilities {
    let compiled = cfg!(feature = "wasm-threads");
    #[cfg(target_family = "wasm")]
    {
        let global = js_sys::global();
        let coi = js_sys::Reflect::get(
            &global,
            &wasm_bindgen::JsValue::from_str("crossOriginIsolated"),
        )
        .ok()
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
        let sab = js_sys::Reflect::get(
            &global,
            &wasm_bindgen::JsValue::from_str("SharedArrayBuffer"),
        )
        .is_ok_and(|v| !v.is_undefined() && !v.is_null());
        SabIsolationCapabilities {
            cross_origin_isolated: coi,
            shared_array_buffer_available: sab,
            wasm_threads_feature_compiled: compiled,
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        SabIsolationCapabilities {
            cross_origin_isolated: compiled,
            shared_array_buffer_available: compiled,
            wasm_threads_feature_compiled: compiled,
        }
    }
}

/// Lock-free atomic epoch & shard-claiming ring shared across `SharedArrayBuffer` workers and
/// main-thread non-blocking spin-assist (`SabWorkerEpochRing`).
#[derive(Debug)]
pub struct SabWorkerEpochRing {
    /// Negotiated active worker thread count (`0` for zero-header single-thread inline execution).
    active_workers: WasmWorkerThreadCount,
    /// Monotonically increasing dispatch epoch counter.
    current_epoch: AtomicU64,
    /// Next unclaimed shard index `[0 .. total_shards)` within the active epoch.
    next_shard_cursor: AtomicU32,
    /// Completed shard count within the active epoch.
    completed_shards: AtomicU32,
    /// Cumulative shards executed across the lifetime of this ring.
    lifetime_shards_executed: AtomicU64,
}

impl SabWorkerEpochRing {
    /// Negotiates and constructs a [`SabWorkerEpochRing`] from requested thread count, strictness policy,
    /// and probed [`SabIsolationCapabilities`].
    ///
    /// # Arguments
    ///
    /// * `requested_threads` - Requested Web Worker count (`0` or `1` = zero-header single-thread).
    /// * `strict_worker_threads` - When `true`, refuses silent degradation to single-thread mode.
    /// * `caps` - Probed [`SabIsolationCapabilities`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::WasmRuntimeUnsupported`] if `requested_threads > 1`, `!caps.can_spawn_sab_workers()`,
    /// and `strict_worker_threads == true`, or if `requested_threads` exceeds [`libtpu_types::MAX_WASM_WORKER_THREADS`].
    pub fn negotiate(
        requested_threads: u16,
        strict_worker_threads: bool,
        caps: SabIsolationCapabilities,
    ) -> LibTpuResult<Arc<Self>> {
        let validated = WasmWorkerThreadCount::new(requested_threads)?;
        if validated.0 <= 1 {
            return Ok(Arc::new(Self {
                active_workers: WasmWorkerThreadCount(0),
                current_epoch: AtomicU64::new(0),
                next_shard_cursor: AtomicU32::new(0),
                completed_shards: AtomicU32::new(0),
                lifetime_shards_executed: AtomicU64::new(0),
            }));
        }

        if !caps.can_spawn_sab_workers() {
            if strict_worker_threads {
                return Err(LibTpuError::wasm_runtime_unsupported(
                    "wasm32-unknown-unknown",
                    "SharedArrayBuffer_wasm_threads",
                    format!(
                        "Requested {} Web Worker threads with strictWorkerThreads=true, but crossOriginIsolated={}, SharedArrayBuffer={}, wasm_threads_compiled={}",
                        validated.0,
                        caps.cross_origin_isolated,
                        caps.shared_array_buffer_available,
                        caps.wasm_threads_feature_compiled
                    ),
                ));
            }
            return Ok(Arc::new(Self {
                active_workers: WasmWorkerThreadCount(0),
                current_epoch: AtomicU64::new(0),
                next_shard_cursor: AtomicU32::new(0),
                completed_shards: AtomicU32::new(0),
                lifetime_shards_executed: AtomicU64::new(0),
            }));
        }

        Ok(Arc::new(Self {
            active_workers: validated,
            current_epoch: AtomicU64::new(0),
            next_shard_cursor: AtomicU32::new(0),
            completed_shards: AtomicU32::new(0),
            lifetime_shards_executed: AtomicU64::new(0),
        }))
    }

    /// Returns the negotiated [`WasmWorkerThreadCount`].
    #[must_use]
    pub const fn active_workers(&self) -> WasmWorkerThreadCount {
        self.active_workers
    }

    /// Returns the current dispatch epoch ordinal.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.current_epoch.load(Ordering::Acquire)
    }

    /// Returns cumulative shards retired across all epochs.
    #[must_use]
    pub fn lifetime_shards_executed(&self) -> u64 {
        self.lifetime_shards_executed.load(Ordering::Relaxed)
    }

    /// Dispatches `num_shards` work items across the lock-free atomic epoch ring with main-thread
    /// non-blocking work-stealing spin-assist (never invoking `memory.atomic.wait32` on the main thread).
    ///
    /// # Arguments
    ///
    /// * `num_shards` - Number of parallel shards (`0..num_shards`) in this epoch.
    /// * `shard_fn` - Closure invoked once for each shard index `0..num_shards`.
    pub fn execute_epoch_shards<F>(&self, num_shards: usize, mut shard_fn: F)
    where
        F: FnMut(usize),
    {
        self.execute_epoch_shards_dyn(num_shards, &mut shard_fn);
    }

    /// Non-generic dynamic dispatch core of [`Self::execute_epoch_shards`].
    ///
    /// # Arguments
    ///
    /// * `num_shards` - Number of parallel shards (`0..num_shards`) in this epoch.
    /// * `shard_fn` - Dynamic closure invoked once for each shard index `0..num_shards`.
    fn execute_epoch_shards_dyn(&self, num_shards: usize, shard_fn: &mut dyn FnMut(usize)) {
        if num_shards == 0 {
            return;
        }
        let total_u32 = u32::try_from(num_shards).unwrap_or(u32::MAX);
        self.next_shard_cursor.store(0, Ordering::Release);
        self.completed_shards.store(0, Ordering::Release);
        self.current_epoch.fetch_add(1, Ordering::AcqRel);

        loop {
            let claimed = self.next_shard_cursor.fetch_add(1, Ordering::AcqRel);
            if claimed >= total_u32 {
                break;
            }
            #[allow(clippy::cast_possible_truncation)]
            let idx = claimed as usize;
            shard_fn(idx);
            self.completed_shards.fetch_add(1, Ordering::Release);
            self.lifetime_shards_executed
                .fetch_add(1, Ordering::Relaxed);
        }

        self.wait_for_completed_shards(total_u32);
    }

    /// Spins non-blockingly until `completed_shards` reaches `target_shards`.
    ///
    /// # Arguments
    ///
    /// * `target_shards` - Expected completed shard count for the current epoch.
    pub(crate) fn wait_for_completed_shards(&self, target_shards: u32) {
        while self.completed_shards.load(Ordering::Acquire) < target_shards {
            core::hint::spin_loop();
            std::thread::yield_now();
        }
    }

    /// Completes an in-flight worker shard from a background thread in unit tests.
    #[cfg(test)]
    pub(crate) fn record_external_worker_completion_for_test(&self) {
        self.completed_shards.fetch_add(1, Ordering::Release);
    }
}
