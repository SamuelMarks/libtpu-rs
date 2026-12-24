//! Process-wide synchronized telemetry, HBM, callback, and `XSpace` trace state ([`SharedTpuRuntimeState`]).
//!
//! Unifies live per-device HBM memory accounting, DMA byte/event counters, compilation and
//! execution telemetry, per-core (`TensorCore` and `SparseCore`) program histories, registered
//! SDK debug callbacks, and active `XSpace` profiler trace spans across [`crate::pjrt::PjrtCoreClient`],
//! [`crate::hal::SimulatedTpuHal`], [`crate::driver::TpuCoreDriver`],
//! [`crate::driver::LibtpuSdkCoreClient`], [`crate::driver::TpuCoreProfiler`], and Python/C bindings.
#![allow(unused_imports)]

use crate::error::{LibTpuError, LibTpuResult};
pub use crate::hal::iommu::VfioBar2PinningStats;
use crate::types::{
    BasisPointsUtilization, CoreIndex, DeviceAddress, DeviceId, OcsGlobalSyncEpoch, PmuCycleCount,
    PtpClockOffsetNs, PtpMaxSkewBudgetNs, TpuCoreTypeEnum, VmemBankConflictStalls,
};
use core::ffi::c_void;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// Maximum number of recent [`CoreProgramSummary`] records retained per `(DeviceId, CoreIndex)`.
pub(super) const MAX_CORE_PROGRAM_SUMMARIES: usize = 16;

/// Maximum number of live [`RecordedTraceSpan`] records retained in the `XSpace` trace ring buffer.
pub(super) const MAX_TRACE_RING_EVENTS: usize = 512;

/// Maximum number of `Blake3`-keyed compiled executables retained in [`TfnpdExecutableCache`].
pub(super) const MAX_TFNPD_EXECUTABLE_CACHE_ENTRIES: usize = 256;

/// Bounded `Blake3`-fingerprinted executable compilation cache (`TfnpdExecutableCache`).
///
/// Eliminates redundant `@tf.function(jit_compile=True)`, `jax.jit`, and `torch.compile`
/// HLO / `StableHLO` compilations inside [`SharedTpuRuntimeState`].
#[derive(Debug, Default)]
pub struct TfnpdExecutableCache {
    /// Cached compiled programs keyed by 32-byte `Blake3` digest.
    pub(super) entries: BTreeMap<[u8; 32], Arc<crate::compiler::CompiledProgram>>,
    /// Insertion-ordered ring of cached `Blake3` digests for FIFO eviction at 256 entries.
    pub(super) insertion_order: Vec<[u8; 32]>,
}

impl TfnpdExecutableCache {
    /// Creates an empty [`TfnpdExecutableCache`] usable in `const` initialization.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            insertion_order: Vec::new(),
        }
    }

    /// Returns the number of cached executables currently resident in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero executables are currently cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Live HBM allocation and capacity snapshot for a single TPU device inside [`SharedTpuRuntimeState`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SharedDeviceHbmSnapshot {
    /// Bytes currently allocated in device HBM.
    pub bytes_in_use: u64,
    /// High-water mark of bytes simultaneously allocated in device HBM.
    pub peak_bytes_in_use: u64,
    /// Configured total HBM capacity in bytes for this device.
    pub capacity_bytes: u64,
    /// Cumulative number of HBM buffer allocations performed on this device.
    pub num_allocs: u64,
    /// Active live HBM buffer byte sizes indexed by [`DeviceAddress`].
    pub active_buffers: BTreeMap<DeviceAddress, u64>,
}

/// Summary of a queued or completed hardware program on a `TensorCore` or `SparseCore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreProgramSummary {
    /// Target logical TPU [`DeviceId`].
    pub device_id: DeviceId,
    /// Core index within the TPU chip (`0`, `1`, ...).
    pub core_index: CoreIndex,
    /// Hardware core category (`TensorCore` or `SparseCore`).
    pub core_type: TpuCoreTypeEnum,
    /// Compiled module or kernel name.
    pub program_name: String,
    /// Monotonic execution launch identifier.
    pub launch_id: u64,
    /// Number of VLIW or `SparseCore` instruction bundles retired.
    pub bundles_retired: u64,
    /// Estimated floating-point operations retired by the launch.
    pub flops: u64,
    /// Simulated or hardware cycle count elapsed during the launch.
    pub cycles: u64,
    /// Whether execution has completed (`true`) or remains queued (`false`).
    pub completed: bool,
}

/// Registered `LibtpuSdk` debug callback descriptor stored in [`SharedTpuRuntimeState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DebugCallbackEntry {
    /// Unique positive callback registration handle (`>= 1`).
    pub callback_id: i64,
    /// Raw C/Python function pointer or callable token address.
    pub callback_addr: usize,
    /// Opaque caller-supplied `user_data` pointer address.
    pub user_data_addr: usize,
}

/// Target timeline `XPlane` category for a [`RecordedTraceSpan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracePlaneKind {
    /// Host CPU runtime thread plane (`/host:CPU` / `Host Threads`).
    HostCpu,
    /// TPU device hardware plane (`/device:TPU:0`).
    TpuDevice,
}

/// Live profiler trace span recorded into [`SharedTpuRuntimeState`] while a profiler session is active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedTraceSpan {
    /// Target `XPlane` (`HostCpu` or `TpuDevice`).
    pub plane: TracePlaneKind,
    /// Timeline lane name (e.g., `"Host Threads"`, `"TensorCore 0"`, `"DMA Engine"`, `"ICI Router"`).
    pub lane_name: String,
    /// Operation or transfer display name.
    pub event_name: String,
    /// Canonical `XEventMetadata` identifier (`1` = HLO op, `2` = `SparseCore`, `3` = DMA, `4` = ICI).
    pub metadata_id: i64,
    /// Relative event offset in picoseconds within the session.
    pub offset_ps: i64,
    /// Event duration in picoseconds.
    pub duration_ps: i64,
    /// Bytes transferred or accessed during the event.
    pub bytes: u64,
    /// Floating-point operations retired during the event.
    pub flops: u64,
}

/// Callback invoker signature used by [`SharedTpuRuntimeState::trigger_debug_callbacks`].
pub type DebugCallbackInvoker = fn(DebugCallbackEntry, i32, &str);

/// Process-wide synchronized runtime telemetry, buffer registry, debug callback table, and `XSpace` ring.
#[derive(Debug)]
pub struct SharedTpuRuntimeState {
    /// Per-device HBM usage, peak usage, capacity, allocation count, and live buffer registry.
    pub(super) devices_hbm: Mutex<BTreeMap<DeviceId, SharedDeviceHbmSnapshot>>,
    /// Cumulative host-to-device (`H2D`) DMA bytes transferred.
    pub(super) dma_h2d_bytes: AtomicU64,
    /// Cumulative device-to-host (`D2H`) DMA bytes transferred.
    pub(super) dma_d2h_bytes: AtomicU64,
    /// Cumulative device-to-device (`D2D`) DMA bytes transferred.
    pub(super) dma_d2d_bytes: AtomicU64,
    /// Cumulative count of H2D, D2H, and D2D DMA transfer events.
    pub(super) dma_transfer_events: AtomicU64,
    /// Cumulative count of HLO / `StableHLO` compilations completed.
    pub(super) compile_count: AtomicU64,
    /// Cumulative wall-clock compilation latency in nanoseconds.
    pub(super) compile_time_ns: AtomicU64,
    /// Cumulative count of TPU program executions completed.
    pub(super) execute_count: AtomicU64,
    /// Cumulative simulated or hardware execution cycles across launches.
    pub(super) execute_cycles: AtomicU64,
    /// Cumulative floating-point operations executed across launches.
    pub(super) execute_flops: AtomicU64,
    /// Recent queued/completed program summaries keyed by `(DeviceId, CoreIndex)`.
    pub(super) core_programs: Mutex<BTreeMap<(DeviceId, CoreIndex), Vec<CoreProgramSummary>>>,
    /// Registered SDK debug callbacks keyed by `callback_id` (`i64`).
    pub(super) debug_callbacks: Mutex<BTreeMap<i64, DebugCallbackEntry>>,
    /// Monotonic sequence generator for `callback_id` (`>= 1`).
    pub(super) next_callback_id: AtomicI64,
    /// Cumulative count of dispatched debug callback notifications.
    pub(super) debug_events_triggered: AtomicU64,
    /// Reference count of currently active `TpuCoreProfiler` / `PLUGIN_Profiler` sessions.
    pub(super) active_profiler_sessions: Mutex<u32>,
    /// Monotonic picosecond cursor assigning deterministic non-overlapping trace offsets.
    pub(super) next_trace_offset_ps: AtomicI64,
    /// Ring buffer of live [`RecordedTraceSpan`] events captured during active profiler sessions.
    pub(super) trace_events: Mutex<Vec<RecordedTraceSpan>>,
    /// Optional C-ABI [`ExternalRuntimeSyncVtable`] pointer bridging `libtpu.so` and `libtpu._C`/`sdk.so`.
    pub(super) peer_sync_vtable: AtomicUsize,
    /// Bitmask of logical TPU devices (`0..64`) whose HIB/PLL `AsicSequencerBringUpMachine` reported `sequencer_ready == true`.
    pub(super) sequencer_ready_mask: AtomicU64,
    /// Aggregated optical/electrical `IciLinkHealthFlags` bitmask sampled from `BAR0_CSR_ICI_PORT_HEALTH_BASE`.
    pub(super) ici_link_health_bits: AtomicU64,
    /// Cumulative correctable/uncorrectable FEC symbol error count across optical ICI ports.
    pub(super) ici_fec_symbol_errors: AtomicU64,
    /// Cumulative virtual-channel credit stall cycle count across optical ICI ports.
    pub(super) ici_credit_stall_cycles: AtomicU64,
    /// Cumulative live BFS fault-bypass re-routing events triggered by optical ICI link degradation.
    pub(super) ici_bypass_reroutes: AtomicU64,
    /// Active `SparseCore` subcore bitmask (`SC0..SC3` in bits `0..4`) from the latest `SparseCore` dispatch.
    pub(super) sparsecore_subcore_active_mask: AtomicU64,
    /// Cumulative physical or emulated `SparseCore` V2/V3 dispatch count.
    pub(super) sparsecore_dispatches: AtomicU64,
    /// Cumulative `SparseCore` V2/V3 execution cycles retired across `SC0..SC3`.
    pub(super) sparsecore_cycles: AtomicU64,
    /// Cumulative `TpuScheduleAutotuner` `AutotuneCache` hit count.
    pub(super) autotuner_cache_hits: AtomicU64,
    /// Cumulative `TpuScheduleAutotuner` `AutotuneCache` miss count.
    pub(super) autotuner_cache_misses: AtomicU64,
    /// Cumulative candidate tile/pipeline schedules evaluated by `TpuScheduleAutotuner`.
    pub(super) autotuner_candidates_evaluated: AtomicU64,
    /// Bounded `Blake3`-keyed `TfnpdExecutableCache` for fast repeated HLO / MLIR compilations.
    pub(super) tfnpd_executable_cache: Mutex<TfnpdExecutableCache>,
    /// Cumulative `TfnpdExecutableCache` hit count.
    pub(super) tfnpd_cache_hits: AtomicU64,
    /// Cumulative `TfnpdExecutableCache` miss count.
    pub(super) tfnpd_cache_misses: AtomicU64,
    /// Cumulative zero-copy in-place `PJRT_Buffer` donation hit count.
    pub(super) buffer_donation_hits: AtomicU64,
    /// Cumulative `PJRT_Buffer` donation alias conflict count.
    pub(super) buffer_donation_conflicts: AtomicU64,
    /// Cumulative `FlashAttentionPatternFusionPass` subgraph fusion count.
    pub(super) flash_attention_fusions: AtomicU64,
    /// Cumulative `SparseCoreEmbeddingUpdateFusionPass` subgraph fusion count.
    pub(super) sparsecore_embedding_fusions: AtomicU64,
    /// Post-FLR microcode handshake state (`0` = Cold, `1` = `PreInitializedSkip`, `2` = `UploadedPostFlr`).
    pub(super) microcode_handshake_state: AtomicU64,
    /// Active HIB firmware slot ordinal (`0` or `1`).
    pub(super) active_hib_firmware_slot: AtomicU64,
    /// Resident hugepage staging slab count (`0..=64`).
    pub(super) hugepage_active_slabs: AtomicU64,
    /// Active hardware ICI ring channels (`0..=16`).
    pub(super) ici_active_ring_channels: AtomicU64,
    /// Cumulative hugepage H2D staging slab hit count.
    pub(super) hugepage_h2d_staging_hits: AtomicU64,
    /// Cumulative hugepage H2D staged byte count.
    pub(super) hugepage_h2d_staged_bytes: AtomicU64,
    /// Cumulative hardware HBM-to-HBM ICI ring collective dispatches.
    pub(super) hardware_ici_ring_collectives: AtomicU64,
    /// Cumulative `SC0..SC3` un-elided COO/CSR DMA batches executed.
    pub(super) sparsecore_coo_dma_batches: AtomicU64,
    /// Cumulative `MegatronTpBlockFusionPass` fused subgraphs.
    pub(super) megatron_tp_fusions: AtomicU64,
    /// Cumulative un-elided physical/emulated silicon FLOPs retired.
    pub(super) unelided_silicon_flops_retired: AtomicU64,
    /// Cumulative algebraically-optimized FLOPs retired.
    pub(super) elided_algebraic_flops_retired: AtomicU64,
    /// Cumulative VMEM scratchpad SRAM bank-conflict stall cycles across steps.
    pub(super) vmem_bank_conflict_stalls: AtomicU64,
    /// High-water mark of scoped VMEM scratchpad bytes observed across steps.
    pub(super) vmem_peak_bytes: AtomicU64,
    /// Cumulative deduplicated unique embedding row IDs processed by `SC0..SC3`.
    pub(super) sc_unique_ids: AtomicU64,
    /// Cumulative coalesced embedding row updates processed by `SC0..SC3`.
    pub(super) sc_coalesced_updates: AtomicU64,
    /// Per-device sampled BAR0 hardware `PMU` snapshots keyed by [`DeviceId`].
    pub(super) pmu_snapshots: Mutex<BTreeMap<DeviceId, TpuPmuTelemetrySnapshot>>,
    /// Latest process-wide `VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning statistics.
    pub(super) vfio_bar2_stats: Mutex<VfioBar2PinningStats>,
    /// Latest sampled IEEE-1588 PTP host-to-OCS clock offset in signed nanoseconds (`PtpClockOffsetNs`).
    pub(super) ptp_clock_offset_ns: AtomicI64,
    /// Latest Optical Circuit Switch (`OCS`) global sync beacon epoch (`OcsGlobalSyncEpoch`).
    pub(super) ocs_sync_epoch: AtomicU64,
}

impl Default for SharedTpuRuntimeState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedTpuRuntimeState {
    /// Creates a new isolated [`SharedTpuRuntimeState`] with zeroed counters and empty registries.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            devices_hbm: Mutex::new(BTreeMap::new()),
            dma_h2d_bytes: AtomicU64::new(0),
            dma_d2h_bytes: AtomicU64::new(0),
            dma_d2d_bytes: AtomicU64::new(0),
            dma_transfer_events: AtomicU64::new(0),
            compile_count: AtomicU64::new(0),
            compile_time_ns: AtomicU64::new(0),
            execute_count: AtomicU64::new(0),
            execute_cycles: AtomicU64::new(0),
            execute_flops: AtomicU64::new(0),
            core_programs: Mutex::new(BTreeMap::new()),
            debug_callbacks: Mutex::new(BTreeMap::new()),
            next_callback_id: AtomicI64::new(1),
            debug_events_triggered: AtomicU64::new(0),
            active_profiler_sessions: Mutex::new(0),
            next_trace_offset_ps: AtomicI64::new(0),
            trace_events: Mutex::new(Vec::new()),
            peer_sync_vtable: AtomicUsize::new(0),
            sequencer_ready_mask: AtomicU64::new(0),
            ici_link_health_bits: AtomicU64::new(0x0F),
            ici_fec_symbol_errors: AtomicU64::new(0),
            ici_credit_stall_cycles: AtomicU64::new(0),
            ici_bypass_reroutes: AtomicU64::new(0),
            sparsecore_subcore_active_mask: AtomicU64::new(0),
            sparsecore_dispatches: AtomicU64::new(0),
            sparsecore_cycles: AtomicU64::new(0),
            autotuner_cache_hits: AtomicU64::new(0),
            autotuner_cache_misses: AtomicU64::new(0),
            autotuner_candidates_evaluated: AtomicU64::new(0),
            tfnpd_executable_cache: Mutex::new(TfnpdExecutableCache::new()),
            tfnpd_cache_hits: AtomicU64::new(0),
            tfnpd_cache_misses: AtomicU64::new(0),
            buffer_donation_hits: AtomicU64::new(0),
            buffer_donation_conflicts: AtomicU64::new(0),
            flash_attention_fusions: AtomicU64::new(0),
            sparsecore_embedding_fusions: AtomicU64::new(0),
            microcode_handshake_state: AtomicU64::new(0),
            active_hib_firmware_slot: AtomicU64::new(0),
            hugepage_active_slabs: AtomicU64::new(0),
            ici_active_ring_channels: AtomicU64::new(0),
            hugepage_h2d_staging_hits: AtomicU64::new(0),
            hugepage_h2d_staged_bytes: AtomicU64::new(0),
            hardware_ici_ring_collectives: AtomicU64::new(0),
            sparsecore_coo_dma_batches: AtomicU64::new(0),
            megatron_tp_fusions: AtomicU64::new(0),
            unelided_silicon_flops_retired: AtomicU64::new(0),
            elided_algebraic_flops_retired: AtomicU64::new(0),
            vmem_bank_conflict_stalls: AtomicU64::new(0),
            vmem_peak_bytes: AtomicU64::new(0),
            sc_unique_ids: AtomicU64::new(0),
            sc_coalesced_updates: AtomicU64::new(0),
            pmu_snapshots: Mutex::new(BTreeMap::new()),
            vfio_bar2_stats: Mutex::new(VfioBar2PinningStats {
                pinned_windows_active: 0,
                numa_bound_arenas: 0,
                max_bar_vmas_per_chip: 0,
                reserved_pad: 0,
                pinned_bytes_total: 0,
                direct_p2p_transfers: 0,
                direct_p2p_bytes: 0,
                hugepage_fallback_transfers: 0,
            }),
            ptp_clock_offset_ns: AtomicI64::new(0),
            ocs_sync_epoch: AtomicU64::new(1),
        }
    }

    /// Binds an [`ExternalRuntimeSyncVtable`] exported by another in-process `cdylib` (`libtpu.so`),
    /// ignoring null or self-referential `ctx` pointers.
    ///
    /// # Arguments
    ///
    /// * `vtable` - Pointer to a `'static`-lived [`ExternalRuntimeSyncVtable`].
    ///
    /// # Safety
    ///
    /// When non-null, `vtable` must point to a valid `'static` [`ExternalRuntimeSyncVtable`].
    pub unsafe fn bind_peer_sync_vtable(&self, vtable: *const ExternalRuntimeSyncVtable) {
        if vtable.is_null() {
            self.peer_sync_vtable.store(0, Ordering::Release);
            return;
        }
        // SAFETY: Caller guarantees `vtable` is valid for `'static`.
        let vt = unsafe { &*vtable };
        let self_addr = core::ptr::from_ref(self) as usize;
        if (vt.ctx as usize) != self_addr {
            self.peer_sync_vtable
                .store(vtable as usize, Ordering::Release);
        }
    }

    /// Returns the bound peer [`ExternalRuntimeSyncVtable`], if configured.
    #[must_use]
    pub(super) fn peer_vtable(&self) -> Option<&'static ExternalRuntimeSyncVtable> {
        let addr = self.peer_sync_vtable.load(Ordering::Acquire);
        if addr == 0 {
            None
        } else {
            // SAFETY: Non-zero addresses stored via `bind_peer_sync_vtable` point to `'static` vtables.
            Some(unsafe { &*(addr as *const ExternalRuntimeSyncVtable) })
        }
    }

    /// Registers or updates the HBM capacity of `device_id` without discarding active allocations.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `capacity_bytes` - Device HBM capacity in bytes.
    pub fn register_device_capacity(&self, device_id: DeviceId, capacity_bytes: u64) {
        self.devices_hbm
            .lock()
            .entry(device_id)
            .or_default()
            .capacity_bytes = capacity_bytes;
    }

    /// Records a live HBM buffer allocation on `device_id` at `address` of `size_bytes` bytes.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `address` - Allocated HBM [`DeviceAddress`].
    /// * `size_bytes` - Size of the allocated region in bytes.
    /// * `capacity_bytes` - Total HBM capacity of `device_id` in bytes.
    pub fn record_hbm_alloc(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        size_bytes: u64,
        capacity_bytes: u64,
    ) {
        let mut guard = self.devices_hbm.lock();
        let entry = guard.entry(device_id).or_default();
        if capacity_bytes > 0 {
            entry.capacity_bytes = capacity_bytes;
        }
        if let Some(prev) = entry.active_buffers.insert(address, size_bytes) {
            entry.bytes_in_use = entry.bytes_in_use.saturating_sub(prev);
        }
        entry.bytes_in_use = entry.bytes_in_use.saturating_add(size_bytes);
        entry.peak_bytes_in_use = entry.peak_bytes_in_use.max(entry.bytes_in_use);
        entry.num_allocs = entry.num_allocs.saturating_add(1);
        drop(guard);
        if let Some(vt) = self.peer_vtable() {
            (vt.on_hbm_alloc)(vt.ctx, device_id.0, address.0, size_bytes, capacity_bytes);
        }
    }

    /// Records an HBM buffer deallocation on `device_id` at `address`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `address` - Freed HBM [`DeviceAddress`].
    /// * `fallback_bytes` - Fallback byte count subtracted when `address` was allocated prior to attach.
    pub fn record_hbm_dealloc(
        &self,
        device_id: DeviceId,
        address: DeviceAddress,
        fallback_bytes: u64,
    ) {
        let mut guard = self.devices_hbm.lock();
        if let Some(entry) = guard.get_mut(&device_id) {
            let freed = entry
                .active_buffers
                .remove(&address)
                .unwrap_or(fallback_bytes);
            entry.bytes_in_use = entry.bytes_in_use.saturating_sub(freed);
        }
        drop(guard);
        if let Some(vt) = self.peer_vtable() {
            (vt.on_hbm_dealloc)(vt.ctx, device_id.0, address.0, fallback_bytes);
        }
    }

    /// Resets `peak_bytes_in_use` on `device_id` down to its current `bytes_in_use`.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    pub fn reset_device_peak_hbm(&self, device_id: DeviceId) {
        let mut guard = self.devices_hbm.lock();
        if let Some(entry) = guard.get_mut(&device_id) {
            entry.peak_bytes_in_use = entry.bytes_in_use;
        }
    }

    /// Returns a cloned [`SharedDeviceHbmSnapshot`] for `device_id`, if registered.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    #[must_use]
    pub fn device_hbm_snapshot(&self, device_id: DeviceId) -> Option<SharedDeviceHbmSnapshot> {
        self.all_device_hbm_snapshots().remove(&device_id)
    }

    /// Returns per-device `(bytes_in_use, peak_bytes_in_use, capacity_bytes, num_allocs)` snapshots
    /// in deterministic `DeviceId` order.
    #[must_use]
    pub fn all_device_hbm_snapshots(&self) -> BTreeMap<DeviceId, SharedDeviceHbmSnapshot> {
        if let Some(vt) = self.peer_vtable() {
            let mut rows = [[0_u64; 5]; 64];
            // SAFETY: `rows` points to 64 initialized `[u64; 5]` elements.
            let count =
                unsafe { (vt.read_device_hbm_table)(vt.ctx, rows.as_mut_ptr(), rows.len()) };
            let mut merged = BTreeMap::new();
            for row in rows.iter().take(count) {
                merged.insert(
                    DeviceId(u32::try_from(row[0]).unwrap_or(0)),
                    SharedDeviceHbmSnapshot {
                        bytes_in_use: row[1],
                        peak_bytes_in_use: row[2],
                        capacity_bytes: row[3],
                        num_allocs: row[4],
                        active_buffers: BTreeMap::new(),
                    },
                );
            }
            return merged;
        }
        self.devices_hbm.lock().clone()
    }

    /// Aggregates `(bytes_in_use, peak_bytes_in_use, capacity_bytes, num_allocs, active_buffers)`
    /// across all tracked TPU devices.
    #[must_use]
    pub fn aggregate_hbm_totals(&self) -> (u64, u64, u64, u64, usize) {
        if self.peer_vtable().is_some() {
            let snaps = self.all_device_hbm_snapshots();
            let mut in_use = 0_u64;
            let mut peak = 0_u64;
            let mut cap = 0_u64;
            let mut allocs = 0_u64;
            for snap in snaps.values() {
                in_use = in_use.saturating_add(snap.bytes_in_use);
                peak = peak.saturating_add(snap.peak_bytes_in_use);
                cap = cap.saturating_add(snap.capacity_bytes);
                allocs = allocs.saturating_add(snap.num_allocs);
            }
            return (in_use, peak, cap, allocs, snaps.len());
        }
        let guard = self.devices_hbm.lock();
        let mut in_use = 0_u64;
        let mut peak = 0_u64;
        let mut cap = 0_u64;
        let mut allocs = 0_u64;
        let mut active = 0_usize;
        for snap in guard.values() {
            in_use = in_use.saturating_add(snap.bytes_in_use);
            peak = peak.saturating_add(snap.peak_bytes_in_use);
            cap = cap.saturating_add(snap.capacity_bytes);
            allocs = allocs.saturating_add(snap.num_allocs);
            active = active.saturating_add(snap.active_buffers.len());
        }
        drop(guard);
        (in_use, peak, cap, allocs, active)
    }

    /// Records a host-to-device (`H2D`) DMA transfer and emits a profiler span when active.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Number of payload bytes transferred from host to HBM.
    pub fn record_dma_h2d(&self, bytes: u64) {
        let _ = bump_hal_hbm_write_epoch();
        self.dma_h2d_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.dma_transfer_events.fetch_add(1, Ordering::Relaxed);
        if self.is_profiling_active() {
            self.push_trace_span(
                TracePlaneKind::TpuDevice,
                "DMA Engine",
                "dma_h2d",
                3,
                250_000,
                bytes,
                0,
            );
        }
        if let Some(vt) = self.peer_vtable() {
            (vt.on_dma)(vt.ctx, 0, bytes);
        }
    }

    /// Records a device-to-host (`D2H`) DMA transfer and emits a profiler span when active.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Number of payload bytes transferred from HBM to host.
    pub fn record_dma_d2h(&self, bytes: u64) {
        self.dma_d2h_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.dma_transfer_events.fetch_add(1, Ordering::Relaxed);
        if self.is_profiling_active() {
            self.push_trace_span(
                TracePlaneKind::TpuDevice,
                "DMA Engine",
                "dma_d2h",
                3,
                250_000,
                bytes,
                0,
            );
        }
        if let Some(vt) = self.peer_vtable() {
            (vt.on_dma)(vt.ctx, 1, bytes);
        }
    }

    /// Records a device-to-device (`D2D`) or cross-host DMA transfer and emits a profiler span when active.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Number of payload bytes copied between device buffers.
    pub fn record_dma_d2d(&self, bytes: u64) {
        let _ = bump_hal_hbm_write_epoch();
        self.dma_d2d_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.dma_transfer_events.fetch_add(1, Ordering::Relaxed);
        if self.is_profiling_active() {
            self.push_trace_span(
                TracePlaneKind::TpuDevice,
                "DMA Engine",
                "dma_d2d",
                3,
                200_000,
                bytes,
                0,
            );
        }
        if let Some(vt) = self.peer_vtable() {
            (vt.on_dma)(vt.ctx, 2, bytes);
        }
    }

    /// Returns `(h2d_bytes, d2h_bytes, d2d_bytes, transfer_events)` DMA telemetry counters.
    #[must_use]
    pub fn dma_counters(&self) -> (u64, u64, u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 9];
            (vt.read_counters)(vt.ctx, &raw mut raw);
            return (raw[0], raw[1], raw[2], raw[3]);
        }
        (
            self.dma_h2d_bytes.load(Ordering::Relaxed),
            self.dma_d2h_bytes.load(Ordering::Relaxed),
            self.dma_d2d_bytes.load(Ordering::Relaxed),
            self.dma_transfer_events.load(Ordering::Relaxed),
        )
    }

    /// Records a completed HLO / `StableHLO` compilation and emits a host profiler span when active.
    ///
    /// # Arguments
    ///
    /// * `module_name` - Name of the compiled module.
    /// * `elapsed_ns` - Compilation latency in nanoseconds.
    pub fn record_compilation(&self, module_name: &str, elapsed_ns: u64) {
        self.compile_count.fetch_add(1, Ordering::Relaxed);
        self.compile_time_ns
            .fetch_add(elapsed_ns.max(1), Ordering::Relaxed);
        if self.is_profiling_active() {
            let dur_ps =
                i64::try_from(elapsed_ns.max(1).saturating_mul(1_000)).unwrap_or(1_000_000);
            self.push_trace_span(
                TracePlaneKind::HostCpu,
                "Host Threads",
                &format!("PJRT_Compile({module_name})"),
                1,
                dur_ps,
                0,
                0,
            );
        }
        if let Some(vt) = self.peer_vtable() {
            // SAFETY: `module_name` UTF-8 bytes are valid for the duration of the synchronous call.
            unsafe {
                (vt.on_compile)(vt.ctx, module_name.as_ptr(), module_name.len(), elapsed_ns);
            }
        }
    }

    /// Returns `(compile_count, cumulative_compile_time_ns)`.
    #[must_use]
    pub fn compilation_counters(&self) -> (u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 9];
            (vt.read_counters)(vt.ctx, &raw mut raw);
            return (raw[4], raw[5]);
        }
        (
            self.compile_count.load(Ordering::Relaxed),
            self.compile_time_ns.load(Ordering::Relaxed),
        )
    }

    /// Records a completed TPU kernel execution, updates per-core program history, and emits
    /// `Host Threads` + `/device:TPU:0` trace spans when a profiler session is active.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `core_index` - Core index on the chip.
    /// * `has_sparse_core` - Whether the launch also retired `SparseCore` bundles.
    /// * `program_name` - Name of the executed [`crate::compiler::CompiledProgram`].
    /// * `bundles_retired` - Number of VLIW bundles retired.
    /// * `cycles` - Simulated or hardware cycles elapsed.
    /// * `flops` - Estimated floating-point operations retired.
    /// * `bytes_accessed` - Total HBM/VMEM bytes read and written.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub fn record_execution(
        &self,
        device_id: DeviceId,
        core_index: CoreIndex,
        has_sparse_core: bool,
        program_name: &str,
        bundles_retired: u64,
        cycles: u64,
        flops: u64,
        bytes_accessed: u64,
    ) {
        let _ = bump_hal_hbm_write_epoch();
        let launch_id = self.execute_count.fetch_add(1, Ordering::Relaxed) + 1;
        self.execute_cycles
            .fetch_add(cycles.max(1), Ordering::Relaxed);
        self.execute_flops.fetch_add(flops, Ordering::Relaxed);

        {
            let mut guard = self.core_programs.lock();
            let tc_list = guard.entry((device_id, core_index)).or_default();
            if tc_list.len() >= MAX_CORE_PROGRAM_SUMMARIES {
                tc_list.remove(0);
            }
            tc_list.push(CoreProgramSummary {
                device_id,
                core_index,
                core_type: TpuCoreTypeEnum::TensorCore,
                program_name: String::from(program_name),
                launch_id,
                bundles_retired,
                flops,
                cycles: cycles.max(1),
                completed: true,
            });
            if has_sparse_core {
                let sc_idx = CoreIndex(core_index.0.saturating_add(2));
                let sc_list = guard.entry((device_id, sc_idx)).or_default();
                if sc_list.len() >= MAX_CORE_PROGRAM_SUMMARIES {
                    sc_list.remove(0);
                }
                sc_list.push(CoreProgramSummary {
                    device_id,
                    core_index: sc_idx,
                    core_type: TpuCoreTypeEnum::SparseCore,
                    program_name: String::from(program_name),
                    launch_id,
                    bundles_retired: 1,
                    flops: 0,
                    cycles: cycles.max(1),
                    completed: true,
                });
            }
            drop(guard);
        }

        if self.is_profiling_active() {
            let dur_ps = i64::try_from(cycles.max(1).saturating_mul(1_000)).unwrap_or(1_000_000);
            self.push_trace_span(
                TracePlaneKind::HostCpu,
                "Host Threads",
                &format!("PJRT_Execute({program_name})"),
                1,
                dur_ps / 2 + 1,
                bytes_accessed,
                0,
            );
            self.push_trace_span(
                TracePlaneKind::TpuDevice,
                &format!("TensorCore {}", core_index.0),
                program_name,
                1,
                dur_ps,
                bytes_accessed,
                flops,
            );
            if has_sparse_core {
                self.push_trace_span(
                    TracePlaneKind::TpuDevice,
                    "SparseCore 0",
                    program_name,
                    2,
                    dur_ps / 2 + 1,
                    bytes_accessed / 2,
                    0,
                );
            }
        }
        if let Some(vt) = self.peer_vtable() {
            // SAFETY: `program_name` UTF-8 bytes are valid for the duration of the synchronous call.
            unsafe {
                (vt.on_execute)(
                    vt.ctx,
                    device_id.0,
                    core_index.0,
                    has_sparse_core,
                    program_name.as_ptr(),
                    program_name.len(),
                    bundles_retired,
                    cycles,
                    flops,
                    bytes_accessed,
                );
            }
        }
    }

    /// Records an ICI / Megascale collective operation and emits an `ICI Router` trace span when active.
    ///
    /// # Arguments
    ///
    /// * `op_name` - Collective operation name (`"all_reduce"`, `"reduce_scatter"`, etc.).
    /// * `bytes` - Payload byte count routed across ranks.
    pub fn record_collective(&self, op_name: &str, bytes: u64) {
        self.dma_d2d_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.dma_transfer_events.fetch_add(1, Ordering::Relaxed);
        if self.is_profiling_active() {
            self.push_trace_span(
                TracePlaneKind::TpuDevice,
                "ICI Router",
                op_name,
                4,
                200_000,
                bytes,
                0,
            );
        }
    }

    /// Returns `(execute_count, execute_cycles, execute_flops)`.
    #[must_use]
    pub fn execution_counters(&self) -> (u64, u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 9];
            (vt.read_counters)(vt.ctx, &raw mut raw);
            return (raw[6], raw[7], raw[8]);
        }
        (
            self.execute_count.load(Ordering::Relaxed),
            self.execute_cycles.load(Ordering::Relaxed),
            self.execute_flops.load(Ordering::Relaxed),
        )
    }

    /// Returns all recorded [`CoreProgramSummary`] entries across cores in deterministic order.
    #[must_use]
    pub fn recent_core_programs(&self) -> Vec<CoreProgramSummary> {
        self.core_programs
            .lock()
            .values()
            .flat_map(|v| v.iter().cloned())
            .collect()
    }

    /// Registers a `LibtpuSdk` debug callback and returns its unique positive `i64` handle.
    ///
    /// # Arguments
    ///
    /// * `callback_addr` - Raw function pointer or callable token address.
    /// * `user_data_addr` - Opaque caller-supplied `user_data` pointer address.
    #[must_use]
    pub fn register_debug_callback(&self, callback_addr: usize, user_data_addr: usize) -> i64 {
        let callback_id = self.next_callback_id.fetch_add(1, Ordering::Relaxed);
        self.debug_callbacks.lock().insert(
            callback_id,
            DebugCallbackEntry {
                callback_id,
                callback_addr,
                user_data_addr,
            },
        );
        callback_id
    }

    /// Unregisters a previously registered `LibtpuSdk` debug callback by `callback_id`.
    ///
    /// # Arguments
    ///
    /// * `callback_id` - Callback registration handle returned by [`Self::register_debug_callback`].
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if `callback_id` is not currently registered.
    pub fn unregister_debug_callback(&self, callback_id: i64) -> LibTpuResult<()> {
        self.debug_callbacks
            .lock()
            .remove(&callback_id)
            .map(|_| ())
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "callback_handle",
                reason: format!("Debug callback handle {callback_id} is not registered"),
            })
    }

    /// Returns all currently registered [`DebugCallbackEntry`] records sorted by `callback_id`.
    #[must_use]
    pub fn registered_debug_callbacks(&self) -> Vec<DebugCallbackEntry> {
        self.debug_callbacks.lock().values().copied().collect()
    }

    /// Invokes all registered debug callbacks with `(event_code, message)` using `invoker` (when provided)
    /// and returns the number of callbacks notified.
    ///
    /// # Arguments
    ///
    /// * `event_code` - Numeric diagnostic/alert event code.
    /// * `message` - Human-readable diagnostic message.
    /// * `invoker` - Optional callback trampoline invoked outside the internal mutex lock.
    #[must_use]
    pub fn trigger_debug_callbacks(
        &self,
        event_code: i32,
        message: &str,
        invoker: Option<DebugCallbackInvoker>,
    ) -> usize {
        let snapshot: Vec<DebugCallbackEntry> =
            self.debug_callbacks.lock().values().copied().collect();
        self.debug_events_triggered.fetch_add(
            u64::try_from(snapshot.len()).unwrap_or(0),
            Ordering::Relaxed,
        );
        if let Some(invoke_fn) = invoker {
            for entry in &snapshot {
                invoke_fn(*entry, event_code, message);
            }
        }
        snapshot.len()
    }

    /// Returns the cumulative count of dispatched debug callback notifications.
    #[must_use]
    pub fn debug_events_triggered(&self) -> u64 {
        self.debug_events_triggered.load(Ordering::Relaxed)
    }
}

/// Profiler spans, `TFNPD` executable cache, and silicon/PMU telemetry methods.
///
mod cache_telemetry_methods;
#[allow(clippy::wildcard_imports, unused_imports)]
use self::cache_telemetry_methods::*;
/// PTP clock correlation, telemetry snapshots, `Stepwatch`, `ExternalRuntimeSyncVtable`, and BLAKE3.
///
mod snapshots_stepwatch_vtable;
pub use self::snapshots_stepwatch_vtable::*;

/// Unit tests for `SharedTpuRuntimeState`, sync vtable, `Stepwatch`, and PMU snapshots.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
