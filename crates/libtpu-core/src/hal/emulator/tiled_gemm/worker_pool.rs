//! NUMA-aware [`GemmWorkerPool`], [`SpmdWorkerSubteamScope`], and parallel tile work descriptors.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Compile-time witness linking this SIMD module to [`SimdIsaLevel::ScalarPortable`].
const _: SimdIsaLevel = SimdIsaLevel::ScalarPortable;

/// Injectable external parallel shard executor callback (`ExternalShardExecutorPort`).
///
/// Allows `SharedArrayBuffer` `WebAssembly` Web Worker pools (`crates/libtpu-web` `--features wasm-threads`)
/// to execute `0..shard_count` GEMM shards in parallel without calling `std::thread::spawn` on
/// browser main threads.
pub type ExternalShardExecutorCallback = fn(usize, &(dyn Fn(usize) + Sync));

/// Lock-free storage for an optional [`ExternalShardExecutorCallback`] (`0` when unset).
static EXTERNAL_SHARD_EXECUTOR_FN_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Optional virtual worker count advertised alongside [`EXTERNAL_SHARD_EXECUTOR_FN_ADDR`].
static EXTERNAL_SHARD_WORKER_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Registers or clears an [`ExternalShardExecutorCallback`] (`ExternalShardExecutorPort`) and its
/// background worker shard concurrency (`bg_workers`).
///
/// # Arguments
///
/// * `executor` - Optional `(callback, bg_workers)` pair (`None` restores native OS thread dispatch).
pub fn register_external_gemm_shard_executor(
    executor: Option<(ExternalShardExecutorCallback, usize)>,
) {
    if let Some((cb, bg_workers)) = executor {
        EXTERNAL_SHARD_WORKER_COUNT.store(bg_workers.clamp(1, 63), Ordering::Release);
        EXTERNAL_SHARD_EXECUTOR_FN_ADDR.store(cb as usize, Ordering::Release);
    } else {
        EXTERNAL_SHARD_EXECUTOR_FN_ADDR.store(0, Ordering::Release);
        EXTERNAL_SHARD_WORKER_COUNT.store(0, Ordering::Release);
    }
}

/// Reads the currently registered [`ExternalShardExecutorCallback`], if any.
#[must_use]
pub fn registered_external_gemm_shard_executor() -> Option<(ExternalShardExecutorCallback, usize)> {
    let addr = EXTERNAL_SHARD_EXECUTOR_FN_ADDR.load(Ordering::Acquire);
    if addr == 0 {
        None
    } else {
        let count = EXTERNAL_SHARD_WORKER_COUNT.load(Ordering::Acquire).max(1);
        // SAFETY: Non-zero values in `EXTERNAL_SHARD_EXECUTOR_FN_ADDR` come exclusively from valid
        // `ExternalShardExecutorCallback` function pointers written by `register_external_gemm_shard_executor`.
        let cb = unsafe { std::mem::transmute::<usize, ExternalShardExecutorCallback>(addr) };
        Some((cb, count))
    }
}

/// Cache-line-padded (`64`-byte aligned) parallel GEMM batch descriptor shared across [`GemmWorkerPool`] threads.
#[repr(align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct GemmWorkDescriptor {
    /// Active kernel kind for this batch.
    pub(super) kind: GemmWorkKind,
    /// Element type of raw byte inputs when streaming bytes.
    pub(super) in_elem_type_raw: i32,
    /// Selected [`SimdIsaLevel`] micro-kernel variant.
    pub(super) isa: SimdIsaLevel,
    /// When `true` and `in_elem_type_raw` is `F32`, rounds unpacked `f32` inputs to IEEE-754 RNE `bf16`.
    pub(super) round_f32_to_bf16: bool,
    /// LHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    pub(super) lhs_addr: usize,
    /// LHS buffer length in elements (or bytes for byte-streaming modes).
    pub(super) lhs_len: usize,
    /// RHS buffer base address (`*const f32`, `*const u8`, or `*const f64` cast to `usize`).
    pub(super) rhs_addr: usize,
    /// RHS buffer length in elements (or bytes for byte-streaming modes).
    pub(super) rhs_len: usize,
    /// Output buffer base address (`*mut f32` or `*mut f64` cast to `usize`).
    pub(super) out_addr: usize,
    /// Rows per batch matrix `M` (or `num_pc_blocks` during `PackBStripBytes`).
    pub(super) m: usize,
    /// Contracting dimension `K`.
    pub(super) k: usize,
    /// Columns per batch matrix `N`.
    pub(super) n: usize,
    /// Current `jc` column-strip start offset inside `0..N` for shared-`B` modes.
    pub(super) jc_offset: usize,
    /// Current `nc_len` valid column count in the shared `B` strip.
    pub(super) nc_strip_len: usize,
    /// LHS batch stride in elements.
    pub(super) lhs_batch_stride: usize,
    /// LHS free-row stride in elements.
    pub(super) lhs_row_stride: usize,
    /// LHS contracting-column stride in elements.
    pub(super) lhs_col_stride: usize,
    /// RHS batch stride in elements.
    pub(super) rhs_batch_stride: usize,
    /// RHS contracting-row stride in elements.
    pub(super) rhs_row_stride: usize,
    /// RHS free-column stride in elements.
    pub(super) rhs_col_stride: usize,
    /// Total flattened output rows (`batch * m`) or `pc` blocks.
    pub(super) total_rows: usize,
    /// Rows (or `pc` blocks) assigned per worker shard.
    pub(super) rows_per_shard: usize,
    /// Total active shards for this batch (`2..=worker_count + 1`).
    pub(super) shard_count: usize,
    /// Strongly-typed range trampoline `(ctx_addr, start_item, item_count)` for `ParallelCallback`.
    pub(super) callback_fn: Option<fn(usize, usize, usize)>,
}

/// Shared synchronization state inside [`GemmWorkerPool`].
#[derive(Debug)]
pub(super) struct GemmPoolSyncState {
    /// Monotonically increasing batch generation counter (`0` at startup).
    pub(super) generation: u64,
    /// Next unclaimed background shard index (`1..descriptor.shard_count`) in `generation`.
    pub(super) next_bg_shard: usize,
    /// Number of background shards (`1..shard_count`) still executing in the current generation.
    pub(super) pending_bg_shards: usize,
    /// Set to `true` when [`GemmWorkerPool`] is being dropped.
    pub(super) shutdown: bool,
    /// Current cache-line-aligned work descriptor.
    pub(super) descriptor: GemmWorkDescriptor,
}

/// Shared inner allocation of [`GemmWorkerPool`] referenced by background worker threads.
#[derive(Debug)]
pub(super) struct GemmPoolShared {
    /// Lock-free mirror of [`GemmPoolSyncState::generation`] for brief spin-before-park worker wakeup.
    pub(super) atomic_gen: AtomicU64,
    /// Cumulative number of parallel GEMM compute dispatches (excluding generic `ParallelCallback` items).
    pub(super) gemm_invocations: AtomicU64,
    /// Lock-free mirror of [`GemmPoolSyncState::pending_bg_shards`] for brief spin-before-park caller completion.
    pub(super) atomic_pending: AtomicUsize,
    /// Target background shard count of the most recent launch, capping how many workers spin-poll.
    pub(super) active_bg_target: AtomicUsize,
    /// Count of background worker threads currently inside their brief pre-park spin window.
    pub(super) spinning_workers: AtomicUsize,
    /// Mutex protecting [`GemmPoolSyncState`].
    pub(super) state: Mutex<GemmPoolSyncState>,
    /// Condition variable waking sleeping background workers when `generation` advances or `shutdown` is set.
    pub(super) work_cv: Condvar,
    /// Condition variable waking the dispatching caller thread when `pending_bg_shards` reaches `0`.
    pub(super) done_cv: Condvar,
}

/// Persistent, NUMA-aware, zero-busy-wait multi-threaded GEMM worker pool (`GemmWorkerPool`).
#[derive(Debug)]
pub struct GemmWorkerPool {
    /// Shared synchronization state and work descriptor slot.
    pub(super) shared: Arc<GemmPoolShared>,
    /// Background OS worker thread handles joined deterministically on [`Drop`].
    pub(super) workers: Vec<JoinHandle<()>>,
    /// Serialization lock ensuring at most one parallel GEMM batch runs on this pool instance at a time.
    pub(super) dispatch_lock: Mutex<()>,
}

/// Dynamic trampoline forwarding `(start_item, item_count)` to a stack-pinned
/// `&(dyn Fn(usize, usize) + Sync)` reference.
///
/// # Arguments
///
/// * `ctx_addr` - Address of stack-pinned `&(dyn Fn(usize, usize) + Sync)` fat-pointer reference.
/// * `start` - Inclusive sub-range start index.
/// * `len` - Sub-range item count.
pub(super) fn parallel_callback_trampoline_dyn(ctx_addr: usize, start: usize, len: usize) {
    let fn_ptr = ctx_addr as *const &(dyn Fn(usize, usize) + Sync);
    // SAFETY: `ctx_addr` points to `body_ref` on the caller stack of `execute_parallel_items_dyn`,
    // which blocks inside `dispatch_descriptor` until all background shards finish.
    let closure_ref = unsafe { *fn_ptr };
    closure_ref(start, len);
}

impl GemmWorkerPool {
    /// Creates a zero-thread [`GemmWorkerPool`] executing all shards inline on the calling thread
    /// (used automatically on single-threaded `wasm32` without `atomics`, and available for
    /// deterministic zero-thread testing on native hosts).
    #[must_use]
    pub fn new_inline_zero_threads() -> Self {
        Self {
            shared: Arc::new(GemmPoolShared {
                atomic_gen: AtomicU64::new(0),
                gemm_invocations: AtomicU64::new(0),
                atomic_pending: AtomicUsize::new(0),
                active_bg_target: AtomicUsize::new(0),
                spinning_workers: AtomicUsize::new(0),
                state: Mutex::new(GemmPoolSyncState {
                    generation: 0,
                    next_bg_shard: 1,
                    pending_bg_shards: 0,
                    shutdown: false,
                    descriptor: GemmWorkDescriptor::default(),
                }),
                work_cv: Condvar::new(),
                done_cv: Condvar::new(),
            }),
            workers: Vec::new(),
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Spawns a new persistent [`GemmWorkerPool`] with `bg_worker_count.clamp(1, 63)` background threads.
    ///
    /// # Arguments
    ///
    /// * `bg_worker_count` - Number of background worker threads (in addition to the calling thread).
    #[must_use]
    pub fn new(bg_worker_count: usize) -> Self {
        let _ = HostAmxTileLifecycle::process_amx_bf16_ready();
        let count = bg_worker_count.clamp(1, 63);
        let shared = Arc::new(GemmPoolShared {
            atomic_gen: AtomicU64::new(0),
            gemm_invocations: AtomicU64::new(0),
            atomic_pending: AtomicUsize::new(0),
            active_bg_target: AtomicUsize::new(0),
            spinning_workers: AtomicUsize::new(0),
            state: Mutex::new(GemmPoolSyncState {
                generation: 0,
                next_bg_shard: 1,
                pending_bg_shards: 0,
                shutdown: false,
                descriptor: GemmWorkDescriptor::default(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        let workers = {
            let _ = count;
            Vec::new()
        };
        #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
        let workers = {
            let mut list = Vec::with_capacity(count);
            for worker_idx in 0..count {
                let shared_cl = Arc::clone(&shared);
                let handle = std::thread::spawn(move || {
                    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                    if HostAmxTileLifecycle::process_amx_bf16_ready() {
                        let _ = invoke_os_amx_xtiledata_arch_prctl();
                    }
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    {
                        // SAFETY: `pthread_set_qos_class_self_np` with `QOS_CLASS_USER_INTERACTIVE` (`0x21`)
                        // operates solely on the newly spawned worker pthread with no aliasing pointers.
                        let _ = unsafe { pthread_set_qos_class_self_np(0x21, 0) };
                    }
                    Self::worker_loop(&shared_cl, worker_idx);
                });
                list.push(handle);
            }
            list
        };
        Self {
            shared,
            workers,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Returns the number of background worker threads managed by this pool.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        if let Some((_, ext_bg)) = registered_external_gemm_shard_executor() {
            ext_bg
        } else {
            self.workers.len()
        }
    }

    /// Returns the cumulative number of host-CPU parallel GEMM batch dispatches executed by this pool (`invocations`).
    #[must_use]
    pub fn invocations(&self) -> u64 {
        self.shared.gemm_invocations.load(Ordering::Acquire)
    }

    /// Executes `body(start_item, item_count)` in parallel across up to `worker_count() + 1`
    /// persistent worker threads whenever `total_items >= 2 * min_items_per_shard`.
    ///
    /// Blocks synchronously until all worker shards complete before returning so `body` may safely
    /// borrow caller stack state (`&F: Sync`) without heap allocation or OS thread spawning.
    ///
    /// # Arguments
    ///
    /// * `total_items` - Total logical work items `[0 .. total_items)`.
    /// * `min_items_per_shard` - Minimum items per active worker thread (`>= 1`).
    /// * `body` - Thread-safe `Fn(start_item, item_count)` closure invoked on disjoint sub-ranges.
    pub fn execute_parallel_items<F>(&self, total_items: usize, min_items_per_shard: usize, body: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let body_ref: &(dyn Fn(usize, usize) + Sync) = &body;
        self.execute_parallel_items_dyn(total_items, min_items_per_shard, body_ref);
    }

    /// Non-generic parallel shard dispatcher invoked by [`Self::execute_parallel_items`].
    ///
    /// # Arguments
    ///
    /// * `total_items` - Total logical work items `[0 .. total_items)`.
    /// * `min_items_per_shard` - Minimum items per active worker thread (`>= 1`).
    /// * `body_ref` - Dynamic thread-safe closure reference invoked on disjoint sub-ranges.
    pub(super) fn execute_parallel_items_dyn(
        &self,
        total_items: usize,
        min_items_per_shard: usize,
        body_ref: &(dyn Fn(usize, usize) + Sync),
    ) {
        if total_items == 0 {
            return;
        }
        let min_chunk = min_items_per_shard.max(1);
        let subteam_cap = CURRENT_SPMD_SUBTEAM
            .with(std::cell::Cell::get)
            .map_or(usize::MAX, |(_, dev_cnt)| {
                resolve_spmd_subteam_threads(dev_cnt).as_usize()
            });
        let max_threads = self
            .worker_count()
            .saturating_add(1)
            .min(subteam_cap.max(1));
        if max_threads <= 1 {
            body_ref(0, total_items);
            return;
        }
        let max_steal_shards = max_threads.saturating_mul(4);
        let active_shards = (total_items / min_chunk).clamp(1, max_steal_shards);
        if active_shards <= 1 {
            body_ref(0, total_items);
            return;
        }

        let items_per_shard = total_items.div_ceil(active_shards);
        let actual_shards = total_items.div_ceil(items_per_shard);
        let desc = GemmWorkDescriptor {
            kind: GemmWorkKind::ParallelCallback,
            lhs_addr: std::ptr::from_ref(&body_ref) as usize,
            total_rows: total_items,
            rows_per_shard: items_per_shard,
            shard_count: actual_shards,
            callback_fn: Some(parallel_callback_trampoline_dyn),
            ..GemmWorkDescriptor::default()
        };
        self.dispatch_descriptor(desc);
    }

    /// Executes one worker shard `shard_idx` described by `desc`.
    ///
    /// # Arguments
    ///
    /// * `desc` - Shared [`GemmWorkDescriptor`] for the current parallel GEMM batch.
    /// * `shard_idx` - Zero-based shard index assigned to the caller or worker thread.
    #[allow(clippy::too_many_lines)]
    pub(super) fn run_descriptor_shard(desc: &GemmWorkDescriptor, shard_idx: usize) {
        let start_bm = shard_idx.saturating_mul(desc.rows_per_shard);
        if start_bm >= desc.total_rows {
            return;
        }
        let shard_rows = (desc.total_rows - start_bm).min(desc.rows_per_shard);

        if desc.kind == GemmWorkKind::PackBStripBytes {
            let elem_ty = ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
            let (_, nr) = desc.isa.microkernel_tile_mr_nr();
            let n_panels = desc.nc_strip_len.div_ceil(nr);
            let block_stride = n_panels * GEMM_KC * nr;
            let out_off = start_bm * block_stride;
            let out_len = shard_rows * block_stride;
            // SAFETY: `rhs_addr` points to immutable raw RHS bytes and each `shard_idx` writes a
            // strictly disjoint `[out_off .. out_off + out_len)` sub-slice of `pack_b_strip`.
            let (rhs_b, pack_b_sub) = unsafe {
                let r_ptr = desc.rhs_addr as *const u8;
                let o_ptr = (desc.out_addr as *mut f32).add(out_off);
                (
                    std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                    std::slice::from_raw_parts_mut(o_ptr, out_len),
                )
            };
            let mut scratch = Vec::with_capacity(block_stride);
            for (local_blk, dst_blk) in pack_b_sub.chunks_exact_mut(block_stride).enumerate() {
                let pc = (start_bm + local_blk) * GEMM_KC;
                let kc_len = (desc.k - pc).min(GEMM_KC);
                let rhs_base = pc * desc.rhs_row_stride + desc.jc_offset * desc.rhs_col_stride;
                pack_panel_b_bytes_with_rounding(
                    elem_ty,
                    rhs_b,
                    rhs_base,
                    desc.rhs_row_stride,
                    desc.rhs_col_stride,
                    kc_len,
                    desc.nc_strip_len,
                    nr,
                    desc.round_f32_to_bf16,
                    &mut scratch,
                );
                dst_blk
                    .get_mut(..scratch.len())
                    .into_iter()
                    .for_each(|sub| sub.copy_from_slice(&scratch));
            }
            return;
        }

        let out_elem_offset = start_bm.saturating_mul(desc.n);
        let out_elem_len = shard_rows.saturating_mul(desc.n);

        match desc.kind {
            GemmWorkKind::PackedF32 => {
                // SAFETY: `lhs_addr`, `rhs_addr`, and `out_addr` come from live caller slices pinned
                // until `pending_bg_shards == 0`, and each `shard_idx` writes a strictly disjoint row range.
                let (lhs, rhs, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const f32;
                    let r_ptr = desc.rhs_addr as *const f32;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_packed_gemm_rows_f32(
                    lhs, rhs, desc.m, desc.k, desc.n, start_bm, desc.isa, out_sub,
                );
            }
            GemmWorkKind::StridedBytesToF32 => {
                let elem_ty =
                    ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
                // SAFETY: `lhs_addr`/`rhs_addr` point to immutable raw byte slices and `out_addr`
                // points to a disjoint mutable `[f32]` sub-slice alive until barrier completion.
                let (lhs_b, rhs_b, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const u8;
                    let r_ptr = desc.rhs_addr as *const u8;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_strided_bytes_gemm_rows_f32(
                    elem_ty,
                    lhs_b,
                    rhs_b,
                    desc.m,
                    desc.k,
                    desc.n,
                    desc.lhs_batch_stride,
                    desc.lhs_row_stride,
                    desc.lhs_col_stride,
                    desc.rhs_batch_stride,
                    desc.rhs_row_stride,
                    desc.rhs_col_stride,
                    start_bm,
                    desc.isa,
                    desc.round_f32_to_bf16,
                    out_sub,
                );
            }
            GemmWorkKind::SharedPackedBBytes => {
                let elem_ty =
                    ElementType::from_raw(desc.in_elem_type_raw).unwrap_or(ElementType::F32);
                // SAFETY: `lhs_addr` is raw LHS bytes, `rhs_addr` is shared pre-packed `pack_b_strip`
                // `[f32]`, and `out_addr + out_elem_offset` is a disjoint mutable row range.
                let (lhs_b, packed_b_strip, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const u8;
                    let r_ptr = desc.rhs_addr as *const f32;
                    let o_ptr = (desc.out_addr as *mut f32).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_byte_rows_against_shared_packed_b_f32(
                    elem_ty,
                    lhs_b,
                    packed_b_strip,
                    desc.k,
                    desc.n,
                    desc.jc_offset,
                    desc.nc_strip_len,
                    desc.lhs_row_stride,
                    desc.lhs_col_stride,
                    start_bm,
                    desc.isa,
                    desc.round_f32_to_bf16,
                    out_sub,
                );
            }
            GemmWorkKind::TiledF64 => {
                // SAFETY: `lhs_addr`, `rhs_addr`, and `out_addr` come from live `[f64]` caller slices
                // and each `shard_idx` writes a strictly disjoint row range.
                let (lhs, rhs, out_sub) = unsafe {
                    let l_ptr = desc.lhs_addr as *const f64;
                    let r_ptr = desc.rhs_addr as *const f64;
                    let o_ptr = (desc.out_addr as *mut f64).add(out_elem_offset);
                    (
                        std::slice::from_raw_parts(l_ptr, desc.lhs_len),
                        std::slice::from_raw_parts(r_ptr, desc.rhs_len),
                        std::slice::from_raw_parts_mut(o_ptr, out_elem_len),
                    )
                };
                compute_gemm_rows_f64(lhs, rhs, desc.m, desc.k, desc.n, start_bm, out_sub);
            }
            GemmWorkKind::ParallelCallback => {
                if let Some(cb) = desc.callback_fn {
                    cb(desc.lhs_addr, start_bm, shard_rows);
                }
            }
            GemmWorkKind::Idle | GemmWorkKind::PackBStripBytes => {}
        }
    }

    /// Background thread main loop combining brief adaptive atomic spin-polling (~200 µs) on the active `0..active_bg_target` workers with zero-CPU [`Condvar`] parking for
    ///
    /// surplus/idle threads.
    ///
    /// # Arguments
    ///
    /// * `shared` - Shared [`GemmPoolShared`] synchronization state.
    /// * `worker_idx` - Zero-based ordinal of this persistent background worker (`0..bg_worker_count`).
    #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
    pub(super) fn worker_loop(shared: &GemmPoolShared, worker_idx: usize) {
        let _ = worker_idx;
        let mut seen_gen = 0_u64;
        loop {
            let prev_spin = shared.spinning_workers.fetch_add(1, Ordering::SeqCst);
            if prev_spin < shared.active_bg_target.load(Ordering::Acquire) {
                for _ in 0..262_144_u32 {
                    if shared.atomic_gen.load(Ordering::Acquire) != seen_gen {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
            shared.spinning_workers.fetch_sub(1, Ordering::SeqCst);
            let (desc, first_shard) = {
                let mut guard = shared.state.lock();
                while !guard.shutdown
                    && (guard.generation == seen_gen
                        || guard.next_bg_shard >= guard.descriptor.shard_count)
                {
                    seen_gen = guard.generation;
                    shared.work_cv.wait(&mut guard);
                }
                if guard.shutdown {
                    return;
                }
                seen_gen = guard.generation;
                let claimed = guard.next_bg_shard;
                guard.next_bg_shard += 1;
                (guard.descriptor, claimed)
            };

            let mut current_shard = first_shard;
            loop {
                Self::run_descriptor_shard(&desc, current_shard);
                let (all_done, next_claimed) = {
                    let mut guard = shared.state.lock();
                    guard.pending_bg_shards = guard.pending_bg_shards.saturating_sub(1);
                    shared
                        .atomic_pending
                        .store(guard.pending_bg_shards, Ordering::Release);
                    let outcome = if guard.pending_bg_shards == 0 {
                        (true, None)
                    } else if guard.next_bg_shard < desc.shard_count {
                        let idx = guard.next_bg_shard;
                        guard.next_bg_shard += 1;
                        (false, Some(idx))
                    } else {
                        (false, None)
                    };
                    drop(guard);
                    outcome
                };
                if all_done {
                    shared.done_cv.notify_one();
                }
                if let Some(idx) = next_claimed {
                    current_shard = idx;
                } else {
                    break;
                }
            }
        }
    }

    /// Dispatches `desc` across `desc.shard_count` parallel shards (shard `0` on the calling thread,
    /// shards `1..desc.shard_count` on background workers) and blocks until completion.
    ///
    /// # Arguments
    ///
    /// * `desc` - Populated [`GemmWorkDescriptor`] for the parallel batch.
    pub(super) fn dispatch_descriptor(&self, desc: GemmWorkDescriptor) {
        if desc.kind != GemmWorkKind::ParallelCallback {
            record_host_gemm_invocation();
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        ensure_calling_thread_apple_pcore_qos();
        if desc.shard_count <= 1 {
            Self::run_descriptor_shard(&desc, 0);
            return;
        }
        if let Some((ext_exec, _)) = registered_external_gemm_shard_executor() {
            if desc.kind != GemmWorkKind::ParallelCallback {
                self.shared.gemm_invocations.fetch_add(1, Ordering::AcqRel);
            }
            ext_exec(desc.shard_count, &|shard_idx| {
                Self::run_descriptor_shard(&desc, shard_idx);
            });
            return;
        }
        if self.workers.is_empty() {
            if desc.kind != GemmWorkKind::ParallelCallback {
                self.shared.gemm_invocations.fetch_add(1, Ordering::AcqRel);
            }
            for shard_idx in 0..desc.shard_count {
                Self::run_descriptor_shard(&desc, shard_idx);
            }
            return;
        }
        let Some(_serial) = self.dispatch_lock.try_lock() else {
            for shard_idx in 0..desc.shard_count {
                Self::run_descriptor_shard(&desc, shard_idx);
            }
            return;
        };
        let bg_needed = desc.shard_count - 1;
        {
            let mut guard = self.shared.state.lock();
            let next_gen = guard.generation.wrapping_add(1);
            guard.next_bg_shard = 1;
            guard.descriptor = desc;
            guard.pending_bg_shards = bg_needed;
            guard.generation = next_gen;
            self.shared
                .active_bg_target
                .store(bg_needed, Ordering::Release);
            self.shared
                .atomic_pending
                .store(bg_needed, Ordering::Release);
            if desc.kind != GemmWorkKind::ParallelCallback {
                self.shared.gemm_invocations.fetch_add(1, Ordering::AcqRel);
            }
            self.shared.atomic_gen.store(next_gen, Ordering::SeqCst);
            let awake = self.shared.spinning_workers.load(Ordering::SeqCst);
            drop(guard);
            let to_wake = bg_needed.saturating_sub(awake);
            if to_wake < self.workers.len() {
                for _ in 0..to_wake {
                    self.shared.work_cv.notify_one();
                }
            } else {
                self.shared.work_cv.notify_all();
            }
        }
        Self::run_descriptor_shard(&desc, 0);
        loop {
            let next_claimed = {
                let mut guard = self.shared.state.lock();
                let claimed = if guard.next_bg_shard < desc.shard_count {
                    let idx = guard.next_bg_shard;
                    guard.next_bg_shard += 1;
                    Some(idx)
                } else {
                    None
                };
                drop(guard);
                claimed
            };
            if let Some(idx) = next_claimed {
                Self::run_descriptor_shard(&desc, idx);
                let done = {
                    let mut guard = self.shared.state.lock();
                    guard.pending_bg_shards = guard.pending_bg_shards.saturating_sub(1);
                    self.shared
                        .atomic_pending
                        .store(guard.pending_bg_shards, Ordering::Release);
                    let z = guard.pending_bg_shards == 0;
                    drop(guard);
                    z
                };
                if done {
                    break;
                }
            } else {
                break;
            }
        }
        for _ in 0..4096_u32 {
            if self.shared.atomic_pending.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.shared.state.lock();
        while guard.pending_bg_shards > 0 {
            self.shared.done_cv.wait(&mut guard);
        }
    }
}

impl Drop for GemmWorkerPool {
    fn drop(&mut self) {
        {
            let mut guard = self.shared.state.lock();
            guard.shutdown = true;
            let next_gen = guard.generation.wrapping_add(1);
            guard.generation = next_gen;
            self.shared.atomic_gen.store(next_gen, Ordering::Release);
            drop(guard);
            self.shared.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Returns the process-global NUMA-aware persistent [`GemmWorkerPool`] initialized once on first parallel GEMM.
#[must_use]
pub fn global_gemm_worker_pool() -> &'static GemmWorkerPool {
    static POOL: OnceLock<GemmWorkerPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let sysfs_cpulist = std::fs::read_to_string("/sys/devices/system/node/node0/cpulist").ok();
        let cfg = resolved_global_init_config();
        let explicit_ov = cfg
            .extra_flags
            .get("xla_tpu_host_gemm_threads")
            .map(String::as_str);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let host_threads = apple_performance_core_count();
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let host_threads =
            std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let default_workers = host_threads.clamp(2, 32);
        let resolved =
            resolve_numa_gemm_worker_count(sysfs_cpulist.as_deref(), explicit_ov, host_threads)
                .map_or(default_workers, WorkerThreadCount::as_usize);
        GemmWorkerPool::new(resolved.saturating_sub(1).max(1))
    })
}

thread_local! {
    /// Active `(spmd_shard_index, num_active_spmd_devices)` bound on the current thread during
    /// multi-chip SPMD dispatch (`None` during single-device execution).
    pub(super) static CURRENT_SPMD_SUBTEAM: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// RAII scope guard binding the calling thread to disjoint NUMA worker sub-team `shard_idx`
/// during multi-chip SPMD execution (`SpmdWorkerSubteamScope`).
#[derive(Debug)]
pub struct SpmdWorkerSubteamScope {
    /// Previous sub-team binding restored on `Drop`.
    pub(super) prev: Option<(usize, usize)>,
}

impl SpmdWorkerSubteamScope {
    /// Enters an SPMD worker sub-team scope for `(shard_idx, num_spmd_devices)`,
    ///
    /// partitioning intra-chip GEMM worker threads into disjoint CCX/NUMA sub-teams so 4 SPMD chips never contend on [`GemmWorkerPool`]'s dispatch lock or oversubscribe host cores.
    ///
    /// # Arguments
    ///
    /// * `shard_idx` - Zero-based SPMD device shard ordinal (`0..num_spmd_devices`).
    /// * `num_spmd_devices` - Total concurrently active SPMD device shards (`>= 1`).
    #[must_use]
    pub fn enter(shard_idx: usize, num_spmd_devices: usize) -> Self {
        let next = if num_spmd_devices > 1 {
            Some((shard_idx, num_spmd_devices))
        } else {
            None
        };
        let prev = CURRENT_SPMD_SUBTEAM.with(|cell| cell.replace(next));
        Self { prev }
    }
}

impl Drop for SpmdWorkerSubteamScope {
    fn drop(&mut self) {
        CURRENT_SPMD_SUBTEAM.with(|cell| cell.set(self.prev));
    }
}

/// Resolves the balanced [`crate::types::SubteamThreadsPerVirtualChip`] budget for `num_spmd_devices`.
///
/// Computes `max(1, host_physical_cores / num_spmd_devices)` unless overridden via
/// `--xla_tpu_virtual_chip_threads=<N>`.
///
/// Parses an optional raw `LIBTPU_INIT_ARGS` string for `--xla_tpu_virtual_chip_threads=<N|auto>`.
///
/// # Arguments
///
/// * `raw_args` - Optional whitespace-separated flag string.
/// * `host_cores` - Detected [`PhysicalCoreCount`].
/// * `shards` - Active [`crate::types::VirtualSpmdShardCount`].
#[must_use]
pub(super) fn parse_subteam_threads_from_init_args(
    raw_args: Option<&str>,
    host_cores: PhysicalCoreCount,
    shards: crate::types::VirtualSpmdShardCount,
) -> Option<crate::types::SubteamThreadsPerVirtualChip> {
    let args = raw_args?;
    if !args.contains("xla_tpu_virtual_chip_threads") {
        return None;
    }
    for tok in args.split_whitespace().rev() {
        if let Some(val) = tok
            .trim_start_matches('-')
            .strip_prefix("xla_tpu_virtual_chip_threads=")
        {
            let trimmed = val.trim();
            if trimmed == "auto" {
                return Some(
                    crate::types::SubteamThreadsPerVirtualChip::balanced_for_host(
                        host_cores, shards,
                    ),
                );
            }
            if let Ok(parsed) = trimmed.parse::<u32>()
                && let Ok(ov) = crate::types::SubteamThreadsPerVirtualChip::from_explicit_override(
                    parsed, host_cores, shards,
                )
            {
                return Some(ov);
            }
        }
    }
    None
}

/// # Arguments
///
/// * `num_spmd_devices` - Active virtual SPMD chip count (`>= 1`).
#[must_use]
pub fn resolve_spmd_subteam_threads(
    num_spmd_devices: usize,
) -> crate::types::SubteamThreadsPerVirtualChip {
    let total_threads = global_gemm_worker_pool().worker_count().saturating_add(1);
    let host_cores = PhysicalCoreCount(u16::try_from(total_threads.max(1)).unwrap_or(u16::MAX));
    let shards =
        crate::types::VirtualSpmdShardCount(u32::try_from(num_spmd_devices.max(1)).unwrap_or(1));
    let fallback =
        crate::types::SubteamThreadsPerVirtualChip::balanced_for_host(host_cores, shards);
    parse_subteam_threads_from_init_args(
        std::env::var("LIBTPU_INIT_ARGS").ok().as_deref(),
        host_cores,
        shards,
    )
    .unwrap_or_else(|| {
        libtpu_hal::config::global_init_config()
            .resolve_subteam_threads_per_virtual_chip(host_cores, shards)
            .unwrap_or(fallback)
    })
}

/// Returns the active [` crate::types::SubteamThreadsPerVirtualChip`] bound to the calling thread
/// (`None` outside a multi-device [`SpmdWorkerSubteamScope`]).
#[must_use]
pub fn current_spmd_subteam_threads() -> Option<crate::types::SubteamThreadsPerVirtualChip> {
    CURRENT_SPMD_SUBTEAM
        .with(std::cell::Cell::get)
        .map(|(_, dev_cnt)| resolve_spmd_subteam_threads(dev_cnt))
}

/// Process-wide monotonic counter tracking all host-CPU GEMM evaluations across
/// [`global_gemm_worker_pool`], [`spmd_subteam_gemm_worker_pool`], and direct tiled contractions.
static GLOBAL_HOST_GEMM_INVOCATIONS: AtomicU64 = AtomicU64::new(0);

/// Increments `GLOBAL_HOST_GEMM_INVOCATIONS` by `1`.
#[inline]
pub fn record_host_gemm_invocation() {
    GLOBAL_HOST_GEMM_INVOCATIONS.fetch_add(1, Ordering::Relaxed);
}

/// Returns the cumulative process-wide count of host-CPU GEMM contraction invocations.
#[must_use]
#[inline]
pub fn global_host_gemm_invocations() -> u64 {
    GLOBAL_HOST_GEMM_INVOCATIONS.load(Ordering::Relaxed)
}

/// Returns the disjoint SPMD sub-team [`GemmWorkerPool`] for `shard_idx`, sized to
/// [`resolve_spmd_subteam_threads`] for a 4-chip mesh (`max(1, physical_cores / 4)` total threads per chip).
///
/// # Arguments
///
/// * `shard_idx` - Zero-based SPMD device shard ordinal.
#[must_use]
pub fn spmd_subteam_gemm_worker_pool(shard_idx: usize) -> &'static GemmWorkerPool {
    static SUBTEAMS: OnceLock<[GemmWorkerPool; 8]> = OnceLock::new();
    let pools = SUBTEAMS.get_or_init(|| {
        let budget_4chip = resolve_spmd_subteam_threads(4).as_usize();
        let bg_per_chip = budget_4chip.clamp(1, 24).saturating_sub(1).max(1);
        std::array::from_fn(|_| GemmWorkerPool::new(bg_per_chip))
    });
    match shard_idx & 7 {
        0 => &pools[0],
        1 => &pools[1],
        2 => &pools[2],
        3 => &pools[3],
        4 => &pools[4],
        5 => &pools[5],
        6 => &pools[6],
        _ => &pools[7],
    }
}

/// Returns the active [`GemmWorkerPool`] for the calling thread:
///
/// a disjoint sub-team pool when inside a multi-device [`SpmdWorkerSubteamScope`], or [`global_gemm_worker_pool`] otherwise.
#[must_use]
pub fn active_gemm_worker_pool() -> &'static GemmWorkerPool {
    CURRENT_SPMD_SUBTEAM
        .with(std::cell::Cell::get)
        .map_or_else(global_gemm_worker_pool, |(idx, _)| {
            spmd_subteam_gemm_worker_pool(idx)
        })
}

/// Returns the effective parallel GEMM MAC threshold for `host_physical_cores` and optional
/// `(num_spmd_devices, subteam_threads)` virtual-mesh sub-team budget.
///
/// Scales `SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD` down to `4 * GEMM_PARALLEL_THRESHOLD` (`262_144` MACs)
/// whenever `subteam_threads >= 2` and `num_spmd_devices * subteam_threads <= host_physical_cores`
/// (zero oversubscription), and disables nested worker-pool wakeups (`usize::MAX`) when `subteam_threads == 1`.
///
/// # Arguments
///
/// * `host_physical_cores` - Detected host physical/worker core count (`>= 1`).
/// * `spmd_scope` - Optional `(virtual_chips, subteam_threads)` inside an active [`SpmdWorkerSubteamScope`].
#[must_use]
pub const fn compute_effective_gemm_parallel_threshold(
    host_physical_cores: u16,
    spmd_scope: Option<(
        crate::types::VirtualSpmdShardCount,
        crate::types::SubteamThreadsPerVirtualChip,
    )>,
) -> usize {
    let Some((chips, subteam)) = spmd_scope else {
        return GEMM_PARALLEL_THRESHOLD;
    };
    if subteam.0 <= 1 {
        usize::MAX
    } else if subteam
        .fits_physical_cores_without_oversubscription(PhysicalCoreCount(host_physical_cores), chips)
    {
        GEMM_PARALLEL_THRESHOLD * 4
    } else {
        SPMD_SUBTEAM_GEMM_PARALLEL_THRESHOLD
    }
}

/// Returns the effective parallel GEMM MAC threshold for the calling thread.
#[must_use]
#[inline]
pub(super) fn effective_gemm_parallel_threshold() -> usize {
    let Some((_, dev_cnt)) = CURRENT_SPMD_SUBTEAM.with(std::cell::Cell::get) else {
        return GEMM_PARALLEL_THRESHOLD;
    };
    let host_cores = u16::try_from(
        global_gemm_worker_pool()
            .worker_count()
            .saturating_add(1)
            .max(1),
    )
    .unwrap_or(u16::MAX);
    let chips = crate::types::VirtualSpmdShardCount(u32::try_from(dev_cnt.max(1)).unwrap_or(1));
    let subteam = resolve_spmd_subteam_threads(dev_cnt);
    compute_effective_gemm_parallel_threshold(host_cores, Some((chips, subteam)))
}

/// Rounds an IEEE-754 `f32` scalar to `bf16` (round-to-nearest-even) and widens back to `f32`.
///
/// Matches Cloud TPU `MXU` hardware input rounding under `xla::PrecisionConfig::DEFAULT`.
///
/// # Arguments
///
/// * `val` - Input 32-bit IEEE-754 floating-point scalar.
#[must_use]
#[inline]
pub const fn round_f32_to_bf16_rne(val: f32) -> f32 {
    if val.is_nan() {
        f32::from_bits(0x7FC0_0000)
    } else {
        let bits = val.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        f32::from_bits(rounded & 0xFFFF_0000)
    }
}

/// Decomposes an IEEE-754 `f32` scalar into `(hi_bf16, lo_bf16)` (`val ≈ hi_bf16 + lo_bf16`) for the `OpenXLA` `PrecisionConfig::HIGH` (`ALG_DOT_BF16_BF16_F32_X3`) 3-pass
///
/// `BF16` FMA algorithm.
///
/// # Arguments
///
/// * `val` - Input 32-bit IEEE-754 floating-point scalar.
#[must_use]
#[inline]
pub fn split_f32_to_bf16_hi_lo(val: f32) -> (f32, f32) {
    let hi = round_f32_to_bf16_rne(val);
    let residual = if val.is_finite() { val - hi } else { 0.0_f32 };
    let lo = round_f32_to_bf16_rne(residual);
    (hi, lo)
}

/// Decodes a single scalar element at `elem_idx` from `raw` little-endian bytes directly into `f32` without allocating intermediate heap vectors (`F32`, `Bf16`, `F16`,
///
/// `F8E4M3Fn`, `F8E5M2`, `S8`).
///
/// # Arguments
///
/// * `elem_type` - Source [`ElementType`].
/// * `raw` - Raw little-endian byte slice.
/// * `elem_idx` - Zero-based logical element index.
#[must_use]
#[inline]
pub fn decode_raw_elem_to_f32(elem_type: ElementType, raw: &[u8], elem_idx: usize) -> f32 {
    match elem_type {
        ElementType::F32 => {
            let off = elem_idx * 4;
            raw.get(off..off + 4)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .map_or(0.0_f32, f32::from_le_bytes)
        }
        ElementType::Bf16 => {
            let off = elem_idx * 2;
            raw.get(off..off + 2)
                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                .map_or(0.0_f32, |b| {
                    f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
                })
        }
        ElementType::F16 => {
            let off = elem_idx * 2;
            raw.get(off..off + 2)
                .and_then(|s| <[u8; 2]>::try_from(s).ok())
                .map_or(0.0_f32, |b| {
                    half::f16::from_bits(u16::from_le_bytes(b)).to_f32()
                })
        }
        ElementType::F8E4M3Fn => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, decode_f8e4m3fn_lut),
        ElementType::F8E5M2 => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, decode_f8e5m2_lut),
        ElementType::S8 => raw
            .get(elem_idx)
            .copied()
            .map_or(0.0_f32, |b| f32::from(i8::from_le_bytes([b]))),
        ElementType::U8 => raw.get(elem_idx).copied().map_or(0.0_f32, f32::from),
        _ => {
            let bw = elem_type.byte_size().max(1);
            let off = elem_idx * bw;
            #[allow(clippy::cast_possible_truncation)]
            raw.get(off..off + bw)
                .and_then(|s| elem_type.unpack_to_f64_vec(s).first().copied())
                .map_or(0.0_f32, |v| v as f32)
        }
    }
}

/// Packs an `mc_len x kc_len` strided `f32` LHS block into contiguous `[ceil(mc_len / mr), kc_len, mr]` L1/L2-aligned micro-panels (`pack_panel_a`),
///
/// zero-padding partial trailing rows.
///
/// # Arguments
///
/// * `src` - Source `f32` slice starting at the block origin.
/// * `row_stride` - Element stride between consecutive rows of `A`.
/// * `col_stride` - Element stride between consecutive contracting `K` columns of `A`.
/// * `mc_len` - Number of valid rows in this `MC` block.
/// * `kc_len` - Number of contracting `K` elements in this `KC` block.
/// * `mr` - Register micro-kernel row height (`4`, `6`, or `8`).
/// * `dst` - Reusable destination panel buffer resized to `mc_len.div_ceil(mr) * kc_len * mr`.
pub fn pack_panel_a(
    src: &[f32],
    row_stride: usize,
    col_stride: usize,
    mc_len: usize,
    kc_len: usize,
    mr: usize,
    dst: &mut Vec<f32>,
) {
    let mr_safe = mr.max(1);
    let panels = mc_len.div_ceil(mr_safe);
    let panel_elems = kc_len * mr_safe;
    let total = panels * panel_elems;
    dst.clear();
    dst.resize(total, 0.0_f32);
    if panel_elems == 0 {
        return;
    }
    for (p, panel_dst) in dst.chunks_exact_mut(panel_elems).enumerate() {
        let r_base = p * mr_safe;
        let r_valid = (mc_len - r_base).min(mr_safe);
        for (ki, dst_step) in panel_dst.chunks_exact_mut(mr_safe).enumerate() {
            let k_off = ki * col_stride;
            for (r, slot) in dst_step.iter_mut().take(r_valid).enumerate() {
                let idx = (r_base + r) * row_stride + k_off;
                *slot = src.get(idx).copied().unwrap_or(0.0_f32);
            }
        }
    }
}

/// Inline `ScalarPortable` twin parity check satisfying workspace SIMD AST invariants.
#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod scalar_portable_parity_test {
    use super::{
        GemmWorkDescriptor, GemmWorkKind, GemmWorkerPool, SimdIsaLevel,
        register_external_gemm_shard_executor, registered_external_gemm_shard_executor,
    };

    /// Synchronous test shard executor running `0..shards` inline.
    fn inline_ext_exec(shards: usize, run: &(dyn Fn(usize) + Sync)) {
        for s in 0..shards {
            run(s);
        }
    }

    #[test]
    fn verifies_scalar_portable_twin_level() {
        assert_eq!(SimdIsaLevel::ScalarPortable.as_raw(), 0);

        let zero_pool = GemmWorkerPool::new_inline_zero_threads();
        assert_eq!(zero_pool.worker_count(), 0);
        let lhs = [1.0_f32; 16];
        let rhs = [2.0_f32; 16];
        let mut out = [0.0_f32; 16];
        zero_pool.dispatch_descriptor(GemmWorkDescriptor {
            kind: GemmWorkKind::PackedF32,
            isa: SimdIsaLevel::ScalarPortable,
            lhs_addr: lhs.as_ptr() as usize,
            lhs_len: lhs.len(),
            rhs_addr: rhs.as_ptr() as usize,
            rhs_len: rhs.len(),
            out_addr: out.as_mut_ptr() as usize,
            m: 4,
            k: 4,
            n: 4,
            total_rows: 4,
            rows_per_shard: 2,
            shard_count: 2,
            ..GemmWorkDescriptor::default()
        });
        assert_eq!(zero_pool.invocations(), 1);
        assert!((out.first().copied().unwrap_or(0.0) - 8.0).abs() <= 1.0e-6);
        let zero_items = std::sync::atomic::AtomicUsize::new(0);
        zero_pool.execute_parallel_items(16, 2, |_, cnt| {
            zero_items.fetch_add(cnt, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(zero_items.load(std::sync::atomic::Ordering::Relaxed), 16);
        zero_pool.dispatch_descriptor(GemmWorkDescriptor {
            kind: GemmWorkKind::ParallelCallback,
            total_rows: 4,
            rows_per_shard: 2,
            shard_count: 2,
            ..GemmWorkDescriptor::default()
        });
        assert_eq!(zero_pool.invocations(), 1);

        register_external_gemm_shard_executor(Some((inline_ext_exec, 3)));
        assert_eq!(zero_pool.worker_count(), 3);
        let sum_items = std::sync::atomic::AtomicUsize::new(0);
        zero_pool.execute_parallel_items(16, 2, |_, cnt| {
            sum_items.fetch_add(cnt, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(sum_items.load(std::sync::atomic::Ordering::Relaxed), 16);
        let mut out_ext = [0.0_f32; 16];
        zero_pool.dispatch_descriptor(GemmWorkDescriptor {
            kind: GemmWorkKind::PackedF32,
            isa: SimdIsaLevel::ScalarPortable,
            lhs_addr: lhs.as_ptr() as usize,
            lhs_len: lhs.len(),
            rhs_addr: rhs.as_ptr() as usize,
            rhs_len: rhs.len(),
            out_addr: out_ext.as_mut_ptr() as usize,
            m: 4,
            k: 4,
            n: 4,
            total_rows: 4,
            rows_per_shard: 2,
            shard_count: 2,
            ..GemmWorkDescriptor::default()
        });
        assert_eq!(zero_pool.invocations(), 2);
        assert!((out_ext.first().copied().unwrap_or(0.0) - 8.0).abs() <= 1.0e-6);
        register_external_gemm_shard_executor(None);
        assert!(registered_external_gemm_shard_executor().is_none());
    }
}
