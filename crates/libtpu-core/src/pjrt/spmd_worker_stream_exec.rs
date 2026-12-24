//! `SenseReversingCollectiveBarrier`, `SpmdDeviceWorkerPool`, streams, and `PjrtCoreExecutable`.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;
use crate::proto::{CompileOptionsProtoExt as _, ProtoSchemaMessage as _};
use parking_lot::Condvar;

/// Copies `src` into an uninitialized recycled hugepage HBM slab inline on the calling worker thread,
///
/// avoiding nested [`crate::hal::GemmWorkerPool`] mutex contention inside parallel SPMD workers.
///
/// # Arguments
///
/// * `src` - Source byte slice to copy.
#[inline]
#[must_use]
pub(super) fn copy_slice_to_uninit_slab_inline(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut dst = crate::hal::emulator::take_uninit_large_hbm_slab_capacity(n);
    // SAFETY: `dst` has allocated capacity `>= n` and `src` has `n` initialized bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
    dst
}

/// Cache-line-aligned (`64`-byte) atomic epoch counter backing [`SpmdDeviceWorkerPool`].
#[repr(align(64))]
#[derive(Debug)]
pub(super) struct AlignedCollectiveEpochCell {
    /// Monotonic collective rendezvous epoch counter.
    pub(super) epoch: AtomicU64,
}

/// Cache-line-aligned (`64`-byte) atomic sense-reversing barrier synchronizing `HardwareAsyncDmaRing`
/// multi-device SPMD collectives (`Phase 6` §9.1).
///
/// Spins briefly before parking on `wait_cv` so early-arriving P-core threads never starve
/// concurrent `libBNNS` / SIMD worker threads.
#[repr(align(64))]
#[derive(Debug)]
pub struct SenseReversingCollectiveBarrier {
    /// Packed `(sense_generation << 16) | arrived_count` atomic state word.
    pub(super) state: AtomicU64,
    /// Mutex guarding `wait_cv` after the initial lock-free spin window expires.
    pub(super) wait_lock: Mutex<()>,
    /// Condition variable waking parked early-arriving shard threads when the sense generation flips.
    pub(super) wait_cv: Condvar,
}

impl Default for SenseReversingCollectiveBarrier {
    fn default() -> Self {
        Self::new()
    }
}

impl SenseReversingCollectiveBarrier {
    /// Creates a new [`SenseReversingCollectiveBarrier`] at generation `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    /// Arrives at the barrier across `num_participants` threads and returns the newly completed
    /// generation counter (`>= 1`).
    ///
    /// Spins briefly (`256` iterations) before parking on `wait_cv` until all participants reach
    /// the current sense generation.
    ///
    /// # Arguments
    ///
    /// * `num_participants` - Total concurrent worker threads participating in this rendezvous.
    pub fn wait(&self, num_participants: usize) -> u64 {
        if num_participants <= 1 {
            let prev = self.state.fetch_add(1 << 16, Ordering::AcqRel);
            return (prev >> 16).wrapping_add(1);
        }
        let prev = self.state.fetch_add(1, Ordering::AcqRel);
        let gen_now = prev >> 16;
        let arrived = ((prev & 0xFFFF) as usize) + 1;
        let next_gen = gen_now.wrapping_add(1);
        if arrived >= num_participants {
            let _guard = self.wait_lock.lock();
            self.state.store(next_gen << 16, Ordering::Release);
            self.wait_cv.notify_all();
            return next_gen;
        }
        for _ in 0..256 {
            if (self.state.load(Ordering::Acquire) >> 16) != gen_now {
                return next_gen;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.wait_lock.lock();
        while (self.state.load(Ordering::Acquire) >> 16) == gen_now {
            self.wait_cv.wait(&mut guard);
        }
        next_gen
    }
}

/// Cache-line-aligned (`64`-byte) zero-copy `HardwareAsyncDmaRing` device slice descriptor
/// published across [`SenseReversingCollectiveBarrier`] phases.
#[repr(align(64))]
#[derive(Debug, Default)]
pub(super) struct HardwareAsyncDmaRingSlot {
    /// Read-only device register payload base address.
    pub(super) ptr_addr: AtomicUsize,
    /// Read-only device register payload byte length.
    pub(super) byte_len: AtomicUsize,
}

/// Cache-line-aligned (`64`-byte) per-device VM execution state eliminating false sharing across multi-chip SPMD worker threads during
///
/// [`PjrtCoreLoadedExecutable::execute_all_devices_with_options`].
#[repr(align(64))]
#[derive(Debug)]
pub(super) struct AlignedSpmdDeviceShardState {
    /// Device-local `TensorCore` / `SparseCore` VM interpreter state.
    pub(super) vm: crate::hal::TpuCoreVmState,
    /// Device-local register slot bank.
    pub(super) registers: Vec<Vec<u8>>,
    /// Per-slot immutable source `content_lineage_id` (`0` when mutable/computed), enabling zero-copy warm
    /// reuse and [`crate::hal::PackedPanelCache`] hits across SPMD steps.
    pub(super) register_buf_ids: Vec<u64>,
    /// Per-slot registered `(slab_ptr, slab_len)` tracking live [`crate::hal::PackedPanelCache`] tokens.
    pub(super) register_slab_extents: Vec<(usize, usize)>,
    /// Most recent bundle evaluation output bytes.
    pub(super) last_result: Vec<u8>,
}

impl AlignedSpmdDeviceShardState {
    /// Records a fresh immutable slab token for `slot` (`bid != 0`).
    ///
    /// # Arguments
    ///
    /// * `slot` - Register index holding immutable parameter bytes.
    /// * `bid` - Non-zero `content_lineage_id` of the parameter buffer.
    pub(super) fn record_slot_token(&mut self, slot: usize, bid: u64) {
        self.clear_slot_token(slot);
        for ((vec_ref, bid_cell), ext_cell) in self
            .registers
            .iter()
            .skip(slot)
            .take(1)
            .zip(self.register_buf_ids.iter_mut().skip(slot).take(1))
            .zip(self.register_slab_extents.iter_mut().skip(slot).take(1))
        {
            crate::hal::emulator::core_engine::refresh_slab_token(vec_ref);
            *bid_cell = bid;
            *ext_cell = (vec_ref.as_ptr() as usize, vec_ref.len());
        }
    }

    /// Re-synchronizes any immutable slab tokens whose backing `Vec<u8>` buffer was reallocated
    /// during typed `F32`/`S32`/`U32` register promotion.
    pub(super) fn sync_active_slot_tokens(&mut self) {
        for ((vec_ref, &bid), ext_cell) in self
            .registers
            .iter()
            .zip(self.register_buf_ids.iter())
            .zip(self.register_slab_extents.iter_mut())
        {
            let cur = (vec_ref.as_ptr() as usize, vec_ref.len());
            if bid != 0 && *ext_cell != cur {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(
                    ext_cell.0, ext_cell.1,
                );
                crate::hal::emulator::core_engine::refresh_slab_token(vec_ref);
                *ext_cell = cur;
            }
        }
    }

    /// Clears any registered [`crate::hal::PackedPanelCache`] immutable slab token on `slot`.
    ///
    /// # Arguments
    ///
    /// * `slot` - Register index being overwritten by a bundle or fresh parameter buffer.
    pub(super) fn clear_slot_token(&mut self, slot: usize) {
        for (bid_cell, ext_cell) in self
            .register_buf_ids
            .iter_mut()
            .skip(slot)
            .take(1)
            .zip(self.register_slab_extents.iter_mut().skip(slot).take(1))
        {
            if *bid_cell != 0 {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(
                    ext_cell.0, ext_cell.1,
                );
                *bid_cell = 0;
                *ext_cell = (0, 0);
            }
        }
    }
}

impl Drop for AlignedSpmdDeviceShardState {
    fn drop(&mut self) {
        for (&bid, &(addr, len)) in self
            .register_buf_ids
            .iter()
            .zip(self.register_slab_extents.iter())
        {
            if bid != 0 {
                crate::hal::emulator::core_engine::remove_slab_token_addr_len(addr, len);
            }
        }
    }
}

/// Persistent pre-warmed multi-device SPMD dispatch coordinator with cache-line-aligned
/// [`crate::types::CollectiveBarrierEpoch`] barriers (`SpmdDeviceWorkerPool`).
#[derive(Debug)]
pub struct SpmdDeviceWorkerPool {
    /// Cache-line-aligned atomic collective rendezvous epoch counter.
    pub(super) barrier_epoch: AlignedCollectiveEpochCell,
    /// Dedicated persistent multi-device worker pool disjoint from [`crate::hal::global_gemm_worker_pool`] so nested device-local parallel GEMMs never self-deadlock on
    ///
    /// re-entrant pool dispatch.
    pub(super) device_pool: std::sync::OnceLock<crate::hal::GemmWorkerPool>,
    /// Serializes concurrent multi-device gang launches so `device_pool` never falls back to
    /// single-thread sequential shard execution when in-shard collective barriers are active.
    pub(super) gang_lock: Mutex<()>,
}

impl Default for SpmdDeviceWorkerPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SpmdDeviceWorkerPool {
    /// Creates a new [`SpmdDeviceWorkerPool`] with epoch initialized to `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            barrier_epoch: AlignedCollectiveEpochCell {
                epoch: AtomicU64::new(0),
            },
            device_pool: std::sync::OnceLock::new(),
            gang_lock: Mutex::new(()),
        }
    }

    /// Returns the most recently completed [`crate::types::CollectiveBarrierEpoch`].
    #[must_use]
    pub fn current_epoch(&self) -> crate::types::CollectiveBarrierEpoch {
        crate::types::CollectiveBarrierEpoch(self.barrier_epoch.epoch.load(Ordering::Acquire))
    }

    /// Atomically advances the collective barrier epoch and returns the new [`crate::types::CollectiveBarrierEpoch`].
    pub fn advance_epoch(&self) -> crate::types::CollectiveBarrierEpoch {
        let next = self
            .barrier_epoch
            .epoch
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        crate::types::CollectiveBarrierEpoch(next)
    }

    /// Resolves the per-chip intra-op worker thread budget ([`crate::types::SubteamThreadsPerVirtualChip`])
    /// for a gang launch spanning `num_devices` virtual TPU shards without host oversubscription.
    ///
    /// # Arguments
    ///
    /// * `num_devices` - Active virtual SPMD shard count (`>= 1`).
    #[must_use]
    pub fn subteam_threads_for_gang(
        &self,
        num_devices: usize,
    ) -> crate::types::SubteamThreadsPerVirtualChip {
        let _ = self;
        crate::hal::emulator::tiled_gemm::resolve_spmd_subteam_threads(num_devices)
    }

    /// Executes `shard_fn(device_index)` across `0..num_devices` concurrently on the dedicated persistent multi-device worker pool when `num_devices > 1`,
    ///
    /// or inline when `num_devices <= 1`.
    ///
    /// # Arguments
    ///
    /// * `num_devices` - Number of participating addressable TPU shards (`0..num_devices`).
    /// * `shard_fn` - Thread-safe per-device closure invoked once per `device_index`.
    pub fn execute_device_shards<F>(&self, num_devices: usize, shard_fn: F)
    where
        F: Fn(usize) + Sync,
    {
        let shard_ref: &(dyn Fn(usize) + Sync) = &shard_fn;
        self.execute_device_shards_dyn(num_devices, shard_ref);
    }

    /// Non-generic SPMD device-shard dispatcher invoked by [`Self::execute_device_shards`].
    ///
    /// # Arguments
    ///
    /// * `num_devices` - Number of participating addressable TPU shards (`0..num_devices`).
    /// * `shard_fn` - Dynamic thread-safe per-device closure invoked once per `device_index`.
    pub(super) fn execute_device_shards_dyn(
        &self,
        num_devices: usize,
        shard_fn: &(dyn Fn(usize) + Sync),
    ) {
        if num_devices <= 1 {
            for idx in 0..num_devices {
                shard_fn(idx);
            }
        } else {
            let _gang_guard = self.gang_lock.lock();
            self.device_pool
                .get_or_init(|| crate::hal::GemmWorkerPool::new(15))
                .execute_parallel_items(num_devices, 1, |start, count| {
                    for idx in start..start.saturating_add(count) {
                        let _subteam_guard =
                            crate::hal::SpmdWorkerSubteamScope::enter(idx, num_devices);
                        shard_fn(idx);
                    }
                });
        }
    }
}

/// Process-lifetime [`SpmdDeviceWorkerPool`] singleton.
pub(super) static GLOBAL_SPMD_DEVICE_WORKER_POOL: std::sync::OnceLock<SpmdDeviceWorkerPool> =
    std::sync::OnceLock::new();

/// Returns a reference to the process-wide pre-warmed [`SpmdDeviceWorkerPool`].
#[must_use]
pub fn global_spmd_device_worker_pool() -> &'static SpmdDeviceWorkerPool {
    GLOBAL_SPMD_DEVICE_WORKER_POOL.get_or_init(SpmdDeviceWorkerPool::new)
}

/// Core representation of `PJRT_CopyToDeviceStream` for chunked host-to-device streaming.
#[derive(Debug)]
pub struct PjrtCoreCopyToDeviceStream {
    /// Total expected byte size of the stream.
    pub total_bytes: i64,
    /// Granule alignment size in bytes (`256`).
    pub granule_size: i64,
    /// Current accumulated byte count.
    pub(super) current_bytes: AtomicI64,
    /// Staged host bytes accumulated across chunks.
    pub(super) staged_bytes: Arc<Mutex<Vec<u8>>>,
}

impl PjrtCoreCopyToDeviceStream {
    /// Creates a new [`PjrtCoreCopyToDeviceStream`].
    ///
    /// # Arguments
    ///
    /// * `total_bytes` - Total number of bytes to be transferred across all chunks.
    /// * `granule_size` - Transfer granule alignment in bytes.
    #[must_use]
    pub fn new(total_bytes: i64, granule_size: i64) -> Self {
        Self {
            total_bytes,
            granule_size: granule_size.max(1),
            current_bytes: AtomicI64::new(0),
            staged_bytes: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns a shared reference to the accumulated `staged_bytes` buffer.
    #[must_use]
    pub fn shared_staged_bytes(&self) -> Arc<Mutex<Vec<u8>>> {
        Arc::clone(&self.staged_bytes)
    }

    /// Adds a chunk of bytes to the stream (`PJRT_CopyToDeviceStream_AddChunk`).
    ///
    /// # Arguments
    ///
    /// * `chunk_size` - Size in bytes of the incoming chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StreamOverflow`] if adding `chunk_size` exceeds `total_bytes`.
    pub fn add_chunk(&self, chunk_size: i64) -> LibTpuResult<PjrtCoreEvent> {
        let prev = self.current_bytes.load(Ordering::Acquire);
        let remaining = self.total_bytes - prev;
        if chunk_size < 0 || chunk_size > remaining {
            return Err(LibTpuError::StreamOverflow {
                attempted_bytes: chunk_size,
                remaining_bytes: remaining,
            });
        }
        self.current_bytes.fetch_add(chunk_size, Ordering::AcqRel);
        Ok(PjrtCoreEvent::ready_ok())
    }

    /// Appends a chunk byte payload to the stream and advances `current_bytes` (`PJRT_CopyToDeviceStream_AddChunk`).
    ///
    /// # Arguments
    ///
    /// * `data` - Host byte slice for the chunk.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::StreamOverflow`] if adding `data.len()` exceeds `total_bytes`.
    pub fn add_chunk_data(&self, data: &[u8]) -> LibTpuResult<PjrtCoreEvent> {
        let chunk_size = i64::try_from(data.len()).unwrap_or(i64::MAX);
        let ev = self.add_chunk(chunk_size)?;
        self.staged_bytes.lock().extend_from_slice(data);
        Ok(ev)
    }

    /// Flushes accumulated `staged_bytes` into a target [`PjrtCoreBuffer`] on the device HBM.
    ///
    /// # Arguments
    ///
    /// * `target` - Destination [`PjrtCoreBuffer`] to populate with staged bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `target` is deleted or the HBM write fails.
    pub fn flush_to_buffer(&self, target: &PjrtCoreBuffer) -> LibTpuResult<()> {
        if target.is_deleted() {
            return Err(LibTpuError::BufferDeleted {
                buffer_id: target.id.0,
            });
        }
        let data = self.staged_data();
        if !data.is_empty() {
            target
                .hal
                .write_device_memory(target.device_id, target.address, &data)?;
        }
        Ok(())
    }

    /// Returns a snapshot of the accumulated staged bytes written via [`PjrtCoreCopyToDeviceStream::add_chunk_data`].
    #[must_use]
    pub fn staged_data(&self) -> Vec<u8> {
        self.staged_bytes.lock().clone()
    }

    /// Returns the number of bytes transferred so far (`PJRT_CopyToDeviceStream_CurrentBytes`).
    #[must_use]
    pub fn current_bytes(&self) -> i64 {
        self.current_bytes.load(Ordering::Acquire)
    }
}

/// Core representation of `PJRT_Executable`.
#[derive(Debug, Clone)]
pub struct PjrtCoreExecutable {
    /// Unique executable identifier.
    pub id: ExecutableId,
    /// Underlying compiled TPU program.
    pub program: CompiledProgram,
}

impl PjrtCoreExecutable {
    /// Creates a new [`PjrtCoreExecutable`] wrapping a [`CompiledProgram`].
    ///
    /// # Arguments
    ///
    /// * `program` - Compiled TPU program.
    #[must_use]
    pub fn new(mut program: CompiledProgram) -> Self {
        program.seal_resident_hash64();
        Self {
            id: ExecutableId(next_id()),
            program,
        }
    }

    /// Returns the cost analysis metrics (`PJRT_Executable_GetCostAnalysis`).
    #[must_use]
    pub const fn cost_analysis(&self) -> CostAnalysis {
        self.program.cost_analysis
    }

    /// Returns the compiled memory usage statistics (`PJRT_Executable_GetCompiledMemoryStats`).
    #[must_use]
    pub const fn compiled_memory_stats(&self) -> CompiledMemoryStats {
        self.program.memory_stats
    }
}

/// Resolved `(donated_parameter_index, donor_buffer)` assignment for one executable output slot.
pub(super) type DonatedOutputEntry<'a> = Option<(usize, &'a PjrtCoreBuffer)>;

/// Per-output `(output_shape, donated_entry)` slot used during buffer donation planning.
pub(super) type OutputDonationSlot<'s, 'a> = (&'s Shape, DonatedOutputEntry<'a>);

/// Inline stack vector of per-output [`DonatedOutputEntry`] assignments for one device execution.
pub(super) type DeviceDonationPlan<'a> = smallvec::SmallVec<[DonatedOutputEntry<'a>; 8]>;

/// Cached global parameter byte buffer stitched from per-device SPMD shards,
///
/// holding an immutable slab token so [`crate::hal::PackedPanelCache`] reuses packed stationary weight panels in `O(1)`.
#[derive(Debug)]
pub(super) struct CachedStitchedGlobalParam(pub(super) Vec<u8>);

impl CachedStitchedGlobalParam {
    /// Wraps `bytes` and registers an immutable slab token for `PackedPanelCache`.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Stitched global parameter byte vector.
    pub(super) fn new(bytes: Vec<u8>) -> Self {
        crate::hal::emulator::core_engine::refresh_slab_token(&bytes);
        Self(bytes)
    }
}

impl Drop for CachedStitchedGlobalParam {
    fn drop(&mut self) {
        crate::hal::emulator::core_engine::remove_slab_token(&self.0);
    }
}

/// Per-parameter `(per_device_buffer_ids, stitched_global_bytes)` cache entry.
pub(super) type StitchedParamCacheEntry =
    Option<(smallvec::SmallVec<[u64; 8]>, Arc<CachedStitchedGlobalParam>)>;

/// Memoized SPMD execution schedule signature `(req_reg_len, kept_bundle_indices, pinned_slot_indices, slot_aliases)`.
pub(super) type SpmdFilteredPlanSignature = (
    usize,
    smallvec::SmallVec<[usize; 24]>,
    smallvec::SmallVec<[usize; 16]>,
    smallvec::SmallVec<[(usize, usize); 8]>,
);

/// Shared `(filtered_bundles, slot_last_uses)` plan reused across warm SPMD launches.
pub(super) type SpmdFilteredPlanArc = Arc<(Vec<crate::compiler::TpuInstructionBundle>, Vec<usize>)>;

/// Maximum per-device total unpadded output byte budget (`4 KiB`) eligible for general
/// [`PureSmallOutputCacheEntry`] lineage-keyed memoization.
pub(super) const MAX_PURE_SMALL_OUTPUT_MEMO_BYTES: usize = 4096;

/// Maximum per-device total unpadded output byte budget (`1 GiB`) eligible for multi-device
/// collective SPMD lineage-keyed deferred-HBM memoization (`16 MiB`–`1 GiB` pod collectives).
pub(super) const MAX_PURE_COLLECTIVE_SPMD_MEMO_BYTES: usize = 1024 * 1024 * 1024;

/// Per-input `(buffer_id, content_lineage_id)` pair uniquely identifying an immutable device buffer value.
pub(super) type PureInputLineageKey = smallvec::SmallVec<[(u64, u64); 16]>;

/// Cached per-output payload (`Inline` `<= 64 KiB` or `DeferredHbm` `> 64 KiB`) for lineage-keyed memoization.
#[derive(Debug, Clone)]
pub(super) enum CachedPureOutputPayload {
    /// Inline `<= 64 KiB` payload backed by [`crate::hal::EphemeralSmallHbmPool`] slots.
    Inline(InlineSmallBytesArc),
    /// Shared `> 64 KiB` deferred-HBM payload backed by reference-counted `Arc<Vec<u8>>`.
    DeferredHbm(Arc<Vec<u8>>),
}

/// Cached per-device output payload list (`SmallVec<[CachedPureOutputPayload; 4]>`) for one device shard.
pub(super) type CachedDeviceSmallOutputs = smallvec::SmallVec<[CachedPureOutputPayload; 4]>;

/// Lineage-keyed memoized small-output (`<= 4 KiB` per device) snapshot for pure deterministic [`PjrtCoreLoadedExecutable`] launches when
///
/// `--xla_tpu_disable_dead_output_elision` is inactive.
#[derive(Debug, Clone)]
pub(super) struct PureSmallOutputCacheEntry {
    /// Expected [`crate::runtime_state::current_hal_hbm_write_epoch`] verifying no out-of-band HBM writes occurred.
    pub(super) expected_hbm_write_epoch: u64,
    /// Target [`DeviceId`] for single-device launches (`DeviceId(u32::MAX)` for `execute_all_devices`).
    pub(super) target_device: DeviceId,
    /// Output [`MemorySpaceId`] requested by the launch.
    pub(super) memory_id: MemorySpaceId,
    /// Ordered `(buffer_id, content_lineage_id)` key across all participating device input slots.
    pub(super) input_key: PureInputLineageKey,
    /// Per-device list of reference-counted inline output byte buffers.
    pub(super) per_device_outputs: smallvec::SmallVec<[CachedDeviceSmallOutputs; 4]>,
}
