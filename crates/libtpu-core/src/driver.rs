//! Legacy `TfTpu_*`, `TpuDriver_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`, and `LibtpuSdk` engines.
//!
//! Provides the pure-Rust state machines backing the non-PJRT C APIs exported by `libtpu.so`
//! and `sdk.so`, including wire-compatible `tensorflow.profiler.XSpace` serialization and
//! `SparseCore` embedding table partitioning.
#![allow(unused_imports)]

use crate::compiler::CompiledProgram;
use crate::config::TpuInitConfig;
use crate::error::{LibTpuError, LibTpuResult, PjrtErrorCode};
use crate::hal::{SimulatedTpuHal, TpuHal};
use crate::proto::{
    HloComputationProto, HloInstructionProto, HloModuleProto, ProtoSchemaMessage as _, ShapeProto,
    XEventProto, XLineProto, XPlaneProto, XSpaceProto, XStatProto,
};
pub use crate::runtime_state::{
    CoreProgramSummary, DebugCallbackEntry, DebugCallbackInvoker, RecordedTraceSpan,
    SharedDeviceHbmSnapshot, SharedTpuRuntimeState, TpuPmuTelemetrySnapshot, TracePlaneKind,
    VfioBar2PinningStats, global_shared_runtime_state,
};
use crate::types::{
    ByteSize, CallbackId, ChipCoordinates, DeviceAddress, DeviceId, MemoryKind, TpuGeneration,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Core backing state for `TpuStatus` (`TpuStatus_New`, `TpuStatus_Create`, `TpuStatus_Set`).
#[derive(Debug, Clone)]
pub struct TpuCoreStatus {
    /// Numeric status code (`0` = OK).
    pub code: PjrtErrorCode,
    /// Human-readable error message (empty when `code == PjrtErrorCode::Ok`).
    pub message: String,
    /// Optional structured [`LibTpuError`] preserved when constructed from a domain error.
    pub error: Option<LibTpuError>,
}

impl TpuCoreStatus {
    /// Creates an OK [`TpuCoreStatus`] (`TpuStatus_New`).
    #[must_use]
    pub const fn ok() -> Self {
        Self {
            code: PjrtErrorCode::Ok,
            message: String::new(),
            error: None,
        }
    }

    /// Creates a [`TpuCoreStatus`] directly from a [`LibTpuError`].
    ///
    /// # Arguments
    ///
    /// * `error` - Domain error to wrap.
    #[must_use]
    pub fn from_error(error: LibTpuError) -> Self {
        let code = error.error_code();
        let message = error.to_string();
        Self {
            code,
            message,
            error: Some(error),
        }
    }

    /// Creates a [`TpuCoreStatus`] with an explicit raw code and message (`TpuStatus_Create`).
    ///
    /// # Arguments
    ///
    /// * `raw_code` - Integer status code.
    /// * `message` - Error message string.
    #[must_use]
    pub fn new(raw_code: i32, message: String) -> Self {
        let code = PjrtErrorCode::from_raw(raw_code);
        let error = if code == PjrtErrorCode::Ok {
            None
        } else {
            Some(LibTpuError::InternalError {
                context: message.clone(),
            })
        };
        Self {
            code,
            message,
            error,
        }
    }

    /// Updates the code and message of this [`TpuCoreStatus`] (`TpuStatus_Set`).
    ///
    /// # Arguments
    ///
    /// * `raw_code` - New integer status code.
    /// * `message` - New error message string.
    pub fn set(&mut self, raw_code: i32, message: String) {
        self.code = PjrtErrorCode::from_raw(raw_code);
        self.error = if self.code == PjrtErrorCode::Ok {
            None
        } else {
            Some(LibTpuError::InternalError {
                context: message.clone(),
            })
        };
        self.message = message;
    }

    /// Returns `true` if `self.code == PjrtErrorCode::Ok` (`TpuStatus_Ok`).
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.code == PjrtErrorCode::Ok
    }

    /// Converts this [`TpuCoreStatus`] back into `Ok(())` when `self.is_ok()`, or reconstructs
    /// the wrapped [`LibTpuError`] bijectively.
    ///
    /// # Errors
    ///
    /// Returns the preserved [`LibTpuError`] (or a code-faithful [`LibTpuError::CoordinationServiceError`]
    /// when constructed from a raw integer status code) if `!self.is_ok()`.
    pub fn to_result(&self) -> LibTpuResult<()> {
        if self.is_ok() {
            return Ok(());
        }
        if let Some(err) = &self.error {
            return Err(err.clone());
        }
        Err(LibTpuError::CoordinationServiceError {
            rpc_method: "TpuCoreStatus",
            task_id: 0,
            status_code: self.code.as_raw(),
            message: self.message.clone(),
        })
    }
}

/// Core backing state for `TfTpuOrdinalSelector`.
#[derive(Debug)]
pub struct TfTpuCoreOrdinalSelector {
    /// Number of available logical TPU cores.
    pub num_cores: u32,
    /// Atomic round-robin counter.
    pub(super) next_ordinal: AtomicU32,
    /// Active reserved `(req_id, device_ordinal)` pairs.
    pub(super) in_flight: Mutex<BTreeMap<i64, i64>>,
}

impl TfTpuCoreOrdinalSelector {
    /// Creates a new [`TfTpuCoreOrdinalSelector`] cycling across `num_cores`.
    ///
    /// # Arguments
    ///
    /// * `num_cores` - Number of logical cores (clamped to at least 1).
    #[must_use]
    pub fn new(num_cores: u32) -> Self {
        Self {
            num_cores: num_cores.max(1),
            next_ordinal: AtomicU32::new(0),
            in_flight: Mutex::new(BTreeMap::new()),
        }
    }

    /// Selects the next ordinal in round-robin order (`TfTpuOrdinalSelector_GetOrdinal`).
    #[must_use]
    pub fn get_ordinal(&self) -> i64 {
        let idx = self.next_ordinal.fetch_add(1, Ordering::Relaxed);
        let ord = i64::from(idx % self.num_cores);
        self.in_flight.lock().insert(i64::from(idx), ord);
        ord
    }

    /// Dequeues/releases a reserved ordinal from the core selector without advancing the round-robin counter
    /// (`TfTpuOrdinalSelector_DequeueFromCoreSelector`).
    ///
    /// # Arguments
    ///
    /// * `device_ordinal` - Reserved device ordinal to release.
    /// * `req_id` - Request identifier associated with the reservation.
    pub fn dequeue_ordinal(&self, device_ordinal: i32, req_id: i64) {
        let mut guard = self.in_flight.lock();
        if guard.remove(&req_id).is_none() {
            let target = i64::from(device_ordinal);
            guard.retain(|_, &mut ord| ord != target);
        }
    }
}

/// Core backing state for `TpuProfiler` (`TpuProfiler_Create`, `Start`, `Stop`, `CollectData`).
#[derive(Debug)]
pub struct TpuCoreProfiler {
    /// Whether trace collection is currently running.
    pub(super) active: AtomicBool,
    /// Number of trace events recorded during the session.
    pub(super) recorded_events: AtomicU32,
    /// Total VLIW bundles retired across recorded hardware steps.
    pub(super) bundles_retired: AtomicU64,
    /// Total floating-point operations executed across recorded hardware steps.
    pub(super) flops: AtomicU64,
    /// Total HBM/VMEM bytes accessed across recorded hardware steps.
    pub(super) bytes_accessed: AtomicU64,
    /// Peak VMEM scratchpad bytes used across recorded hardware steps.
    pub(super) vmem_bytes: AtomicU64,
    /// Total async DMA transfers executed across recorded hardware steps.
    pub(super) dma_transfers: AtomicU64,
    /// Shared runtime telemetry and live `XSpace` trace ring.
    pub(super) runtime_state: Arc<SharedTpuRuntimeState>,
}

impl Drop for TpuCoreProfiler {
    fn drop(&mut self) {
        if self.active.swap(false, Ordering::AcqRel) {
            self.runtime_state.end_profiler_session();
        }
    }
}

impl Default for TpuCoreProfiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical `tensorflow.profiler.XStatMetadataProto` `(id, name, description)` descriptors
/// emitted onto `/device:TPU:0..N` and `/ici:Router` planes.
pub(super) const XPLANE_STAT_METADATA_SPECS: &[(i64, &str, &str)] = &[
    (1, "recorded_events", "Total recorded hardware events"),
    (2, "llo_bundle_pc", "DeepSea VLIW program counter"),
    (3, "flops", "Floating-point operations executed"),
    (4, "bytes_accessed", "HBM/VMEM bytes accessed"),
    (5, "vmem_bytes", "Scoped VMEM scratchpad usage in bytes"),
    (6, "dma_channel", "Hardware DMA engine ring channel"),
    (7, "ici_link_id", "Optical ICI link identifier"),
    (8, "duty_cycle_pct", "TensorCore MXU duty cycle percentage"),
    (
        9,
        "pmu_mxu_busy_cycles",
        "Hardware PMU active MXU systolic multiply-accumulate cycles",
    ),
    (
        10,
        "pmu_mxu_utilization_bps",
        "Hardware PMU MXU systolic utilization in basis points (0..=10000)",
    ),
    (
        11,
        "pmu_vpu_busy_cycles",
        "Hardware PMU active VPU vector pipeline cycles",
    ),
    (
        12,
        "pmu_hbm_read_bytes",
        "Hardware PMU cumulative HBM read bytes",
    ),
    (
        13,
        "pmu_hbm_write_bytes",
        "Hardware PMU cumulative HBM write bytes",
    ),
    (
        14,
        "pmu_hbm_bw_gbps",
        "Hardware PMU effective HBM bandwidth in GB/s",
    ),
    (
        15,
        "pmu_hbm_occupancy_bps",
        "Hardware PMU HBM bandwidth occupancy vs SKU peak in basis points",
    ),
    (
        16,
        "pmu_vmem_bank_conflict_stalls",
        "Hardware PMU VMEM scratchpad SRAM bank-conflict stall cycles",
    ),
    (
        17,
        "pmu_vmem_peak_bytes",
        "Hardware PMU scoped VMEM scratchpad high-water bytes",
    ),
    (
        18,
        "pmu_sc_unique_ids",
        "Hardware PMU SparseCore SC0..SC3 deduplicated unique IDs",
    ),
    (
        19,
        "pmu_sc_coalesced_updates",
        "Hardware PMU SparseCore SC0..SC3 coalesced COO updates",
    ),
    (
        20,
        "pmu_sc_spmem_dma_cycles",
        "Hardware PMU SparseCore SC0..SC3 active SPMEM DMA cycles",
    ),
    (
        21,
        "pmu_ici_tx_bytes",
        "Hardware PMU optical ICI router outbound TX bytes",
    ),
    (
        22,
        "pmu_ici_rx_bytes",
        "Hardware PMU optical ICI router inbound RX bytes",
    ),
    (
        23,
        "pmu_ici_credit_stall_cycles",
        "Hardware PMU optical ICI credit backpressure stall cycles",
    ),
    (
        24,
        "pmu_ici_fec_corrected",
        "Hardware PMU optical ICI corrected FEC symbol errors",
    ),
    (
        25,
        "pmu_h2d_pinned_bytes",
        "Hardware PMU pinned VFIO BAR2 and hugepage H2D bytes",
    ),
    (
        26,
        "pmu_h2d_zero_copy_hits",
        "Hardware PMU zero-copy BAR2 P2P and buffer-donation hits",
    ),
    (
        27,
        "pmu_h2d_hugepage_arena_hits",
        "Hardware PMU hugepage H2D staging arena hits",
    ),
    (
        28,
        "pmu_pll_frequency_khz",
        "Hardware PMU calibrated BAR0 reference PLL frequency in kHz",
    ),
    (
        29,
        "pmu_ring_overflow_count",
        "Hardware PMU trace ring overflow counter",
    ),
    (
        30,
        "pmu_calibrated_wall_duration_ns",
        "Exact rational u128-calibrated step wall duration in nanoseconds",
    ),
    (
        31,
        "pmu_ptp_clock_offset_ns",
        "Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds",
    ),
    (
        32,
        "pmu_ocs_sync_epoch",
        "Optical Circuit Switch (OCS) global sync beacon epoch",
    ),
];

impl TpuCoreProfiler {
    /// Creates a new inactive [`TpuCoreProfiler`] session attached to [`global_shared_runtime_state`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_runtime_state(Arc::clone(global_shared_runtime_state()))
    }

    /// Creates a new inactive [`TpuCoreProfiler`] bound to an explicit [`SharedTpuRuntimeState`].
    ///
    /// # Arguments
    ///
    /// * `runtime_state` - Shared telemetry and `XSpace` trace state.
    #[must_use]
    pub const fn with_runtime_state(runtime_state: Arc<SharedTpuRuntimeState>) -> Self {
        Self {
            active: AtomicBool::new(false),
            recorded_events: AtomicU32::new(0),
            bundles_retired: AtomicU64::new(0),
            flops: AtomicU64::new(0),
            bytes_accessed: AtomicU64::new(0),
            vmem_bytes: AtomicU64::new(0),
            dma_transfers: AtomicU64::new(0),
            runtime_state,
        }
    }

    /// Records a live hardware execution step (`bundles_retired`, `flops`, `bytes_accessed`,
    /// `vmem_bytes`, `dma_transfers`) into this [`TpuCoreProfiler`].
    ///
    /// # Arguments
    ///
    /// * `bundles_retired` - Number of 64-byte VLIW bundles retired.
    /// * `flops` - Floating-point operations executed.
    /// * `bytes_accessed` - Total HBM/VMEM bytes accessed.
    /// * `vmem_bytes` - Scoped VMEM bytes used by the step.
    /// * `dma_transfers` - Number of async DMA descriptors completed.
    pub fn record_hardware_step(
        &self,
        bundles_retired: u64,
        flops: u64,
        bytes_accessed: u64,
        vmem_bytes: u64,
        dma_transfers: u64,
    ) {
        self.recorded_events.fetch_add(1, Ordering::Relaxed);
        self.bundles_retired
            .fetch_add(bundles_retired, Ordering::Relaxed);
        self.flops.fetch_add(flops, Ordering::Relaxed);
        self.bytes_accessed
            .fetch_add(bytes_accessed, Ordering::Relaxed);
        self.vmem_bytes.fetch_max(vmem_bytes, Ordering::Relaxed);
        self.dma_transfers
            .fetch_add(dma_transfers, Ordering::Relaxed);
    }

    /// Starts hardware and runtime trace collection (`TpuProfiler_Start`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProfilerAlreadyActive`] if the profiler is already active.
    pub fn start(&self) -> LibTpuResult<()> {
        if self.active.swap(true, Ordering::AcqRel) {
            return Err(LibTpuError::ProfilerAlreadyActive);
        }
        self.recorded_events.fetch_add(1, Ordering::Relaxed);
        self.runtime_state.begin_profiler_session();
        Ok(())
    }

    /// Stops hardware and runtime trace collection (`TpuProfiler_Stop`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::ProfilerNotActive`] if the profiler is not currently active.
    pub fn stop(&self) -> LibTpuResult<()> {
        if !self.active.swap(false, Ordering::AcqRel) {
            return Err(LibTpuError::ProfilerNotActive);
        }
        self.runtime_state.end_profiler_session();
        Ok(())
    }

    /// Builds the canonical `XEventMetadataProto` and `XStatMetadataProto` maps for `/device:TPU:0`.
    pub(super) fn build_xplane_metadata_maps() -> (
        BTreeMap<i64, crate::proto::XEventMetadataProto>,
        BTreeMap<i64, crate::proto::XStatMetadataProto>,
    ) {
        use crate::proto::{XEventMetadataProto, XStatMetadataProto};
        let mut event_metadata = BTreeMap::new();
        for (id, name, display) in [
            (1_i64, "hlo_op", "TensorCore VLIW Bundle Execution"),
            (2_i64, "sparsecore_op", "SparseCore Embedding Lookup/Update"),
            (3_i64, "dma_transfer", "HBM <-> VMEM Async DMA Transfer"),
            (4_i64, "ici_collective", "3D Torus ICI AllReduce Ring Step"),
        ] {
            event_metadata.insert(
                id,
                XEventMetadataProto {
                    id,
                    name: String::from(name),
                    metadata: Vec::from(&b"llo.vfc"[..]),
                    display_name: String::from(display),
                    stats: Vec::new(),
                    child_id: Vec::new(),
                },
            );
        }
        let mut stat_metadata = BTreeMap::new();
        for &(id, name, desc) in XPLANE_STAT_METADATA_SPECS {
            stat_metadata.insert(
                id,
                XStatMetadataProto {
                    id,
                    name: String::from(name),
                    description: String::from(desc),
                },
            );
        }
        (event_metadata, stat_metadata)
    }

    /// Builds a single `XLineProto` timeline lane for `/device:TPU:0`.
    ///
    /// # Arguments
    ///
    /// * `id` - Numeric line identifier.
    /// * `name` - Display name of the timeline lane.
    /// * `duration_ps` - Event duration in picoseconds.
    /// * `metadata_id` - Event metadata identifier.
    /// * `stats` - Vector of attached [`XStatProto`] records.
    pub(super) fn build_xline(
        id: i64,
        name: &str,
        duration_ps: i64,
        metadata_id: i64,
        stats: Vec<XStatProto>,
    ) -> XLineProto {
        XLineProto {
            id,
            display_id: id,
            name: String::from(name),
            display_name: String::from(name),
            timestamp_ns: 1_000_000_000,
            duration_ps,
            events: vec![XEventProto {
                metadata_id,
                duration_ps,
                stats,
                data: Some(crate::proto::x_event::Data::OffsetPs(0)),
            }],
        }
    }

    /// Encodes all six [`crate::types::PmuCounterDomain`] hardware planes of `pmu` into plane-level
    /// [`XStatProto`] records for `/device:TPU:<N>`.
    ///
    /// # Arguments
    ///
    /// * `count` - Total recorded hardware events on the plane.
    /// * `pmu` - Sampled or synthesized [`TpuPmuTelemetrySnapshot`] for the chip.
    #[allow(clippy::too_many_lines)]
    pub(super) fn build_device_pmu_xstats(
        count: i64,
        pmu: &TpuPmuTelemetrySnapshot,
    ) -> Vec<XStatProto> {
        use crate::proto::x_stat::Value;
        vec![
            XStatProto {
                metadata_id: 1,
                value: Some(Value::Int64Value(count)),
            },
            XStatProto {
                metadata_id: 8,
                value: Some(Value::DoubleValue(pmu.mxu_utilization_pct())),
            },
            XStatProto {
                metadata_id: 9,
                value: Some(Value::Uint64Value(pmu.mxu_busy_cycles)),
            },
            XStatProto {
                metadata_id: 10,
                value: Some(Value::Uint64Value(u64::from(pmu.mxu_utilization_bps))),
            },
            XStatProto {
                metadata_id: 11,
                value: Some(Value::Uint64Value(pmu.vpu_busy_cycles)),
            },
            XStatProto {
                metadata_id: 12,
                value: Some(Value::Uint64Value(pmu.hbm_read_bytes)),
            },
            XStatProto {
                metadata_id: 13,
                value: Some(Value::Uint64Value(pmu.hbm_write_bytes)),
            },
            XStatProto {
                metadata_id: 14,
                value: Some(Value::DoubleValue(pmu.hbm_bw_gbps())),
            },
            XStatProto {
                metadata_id: 15,
                value: Some(Value::Uint64Value(u64::from(pmu.hbm_occupancy_bps))),
            },
            XStatProto {
                metadata_id: 16,
                value: Some(Value::Uint64Value(pmu.vmem_bank_conflict_stalls)),
            },
            XStatProto {
                metadata_id: 17,
                value: Some(Value::Uint64Value(pmu.vmem_peak_bytes)),
            },
            XStatProto {
                metadata_id: 18,
                value: Some(Value::Uint64Value(pmu.sc_unique_ids)),
            },
            XStatProto {
                metadata_id: 19,
                value: Some(Value::Uint64Value(pmu.sc_coalesced_updates)),
            },
            XStatProto {
                metadata_id: 20,
                value: Some(Value::Uint64Value(pmu.sc_spmem_dma_cycles)),
            },
            XStatProto {
                metadata_id: 21,
                value: Some(Value::Uint64Value(pmu.ici_tx_bytes)),
            },
            XStatProto {
                metadata_id: 22,
                value: Some(Value::Uint64Value(pmu.ici_rx_bytes)),
            },
            XStatProto {
                metadata_id: 23,
                value: Some(Value::Uint64Value(pmu.ici_credit_stall_cycles)),
            },
            XStatProto {
                metadata_id: 24,
                value: Some(Value::Uint64Value(pmu.ici_fec_corrected)),
            },
            XStatProto {
                metadata_id: 25,
                value: Some(Value::Uint64Value(pmu.h2d_pinned_bytes)),
            },
            XStatProto {
                metadata_id: 26,
                value: Some(Value::Uint64Value(pmu.h2d_zero_copy_hits)),
            },
            XStatProto {
                metadata_id: 27,
                value: Some(Value::Uint64Value(pmu.h2d_hugepage_arena_hits)),
            },
            XStatProto {
                metadata_id: 28,
                value: Some(Value::Uint64Value(u64::from(pmu.pll_frequency_khz))),
            },
            XStatProto {
                metadata_id: 29,
                value: Some(Value::Uint64Value(u64::from(pmu.ring_overflow_count))),
            },
            XStatProto {
                metadata_id: 30,
                value: Some(Value::Uint64Value(pmu.calibrated_wall_duration_ns)),
            },
            XStatProto {
                metadata_id: 31,
                value: Some(Value::Int64Value(pmu.ptp_clock_offset_ns)),
            },
            XStatProto {
                metadata_id: 32,
                value: Some(Value::Uint64Value(pmu.ocs_sync_epoch)),
            },
        ]
    }

    /// Builds the dedicated `/ici:Router` [`XPlaneProto`] exposing per-port (`0..6`) ICI throughput,
    /// credit backpressure stall cycles, and corrected FEC counters.
    ///
    /// # Arguments
    ///
    /// * `plane_id` - Unique numeric `XPlaneProto` identifier.
    /// * `event_metadata` - Canonical `XEventMetadataProto` map.
    /// * `stat_metadata` - Canonical `XStatMetadataProto` map.
    /// * `pmu` - Aggregated [`TpuPmuTelemetrySnapshot`] containing optical ICI counters.
    pub(super) fn build_ici_router_xplane(
        plane_id: i64,
        event_metadata: BTreeMap<i64, crate::proto::XEventMetadataProto>,
        stat_metadata: BTreeMap<i64, crate::proto::XStatMetadataProto>,
        pmu: &TpuPmuTelemetrySnapshot,
    ) -> XPlaneProto {
        use crate::proto::x_stat::Value;
        let per_port_tx = pmu.ici_tx_bytes / 6;
        let per_port_rx = pmu.ici_rx_bytes / 6;
        let mut lines = Vec::with_capacity(6);
        for port_idx in 0_i64..6_i64 {
            let port_stats = vec![
                XStatProto {
                    metadata_id: 7,
                    value: Some(Value::Int64Value(port_idx)),
                },
                XStatProto {
                    metadata_id: 21,
                    value: Some(Value::Uint64Value(per_port_tx)),
                },
                XStatProto {
                    metadata_id: 22,
                    value: Some(Value::Uint64Value(per_port_rx)),
                },
                XStatProto {
                    metadata_id: 23,
                    value: Some(Value::Uint64Value(pmu.ici_credit_stall_cycles)),
                },
            ];
            lines.push(Self::build_xline(
                port_idx,
                &format!("ICI Port {port_idx}"),
                200_000,
                4,
                port_stats,
            ));
        }
        XPlaneProto {
            id: plane_id,
            name: String::from("/ici:Router"),
            lines,
            event_metadata,
            stat_metadata,
            stats: vec![
                XStatProto {
                    metadata_id: 21,
                    value: Some(Value::Uint64Value(pmu.ici_tx_bytes)),
                },
                XStatProto {
                    metadata_id: 22,
                    value: Some(Value::Uint64Value(pmu.ici_rx_bytes)),
                },
                XStatProto {
                    metadata_id: 23,
                    value: Some(Value::Uint64Value(pmu.ici_credit_stall_cycles)),
                },
                XStatProto {
                    metadata_id: 24,
                    value: Some(Value::Uint64Value(pmu.ici_fec_corrected)),
                },
            ],
        }
    }

    /// Serializes collected `tensorflow.profiler.XSpace` profiling data into wire-compatible protobuf bytes (`TpuProfiler_CollectData`),
    ///
    /// incorporating live host and TPU trace spans plus all six hardware `PMU` counter planes across `/device:TPU:0..N` and `/ici:Router` from [`SharedTpuRuntimeState`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn collect_xspace_bytes(&self) -> Vec<u8> {
        use crate::proto::XEventMetadataProto;

        let live_spans = self.runtime_state.snapshot_trace_spans();
        let live_span_count = i64::try_from(live_spans.len()).unwrap_or(0);
        let count =
            i64::from(self.recorded_events.load(Ordering::Relaxed)).saturating_add(live_span_count);
        let (_, _, exec_flops) = self.runtime_state.execution_counters();
        let (host_to_dev, dev_to_host, dev_to_dev, _) = self.runtime_state.dma_counters();
        let rec_flops = self
            .flops
            .load(Ordering::Relaxed)
            .saturating_add(exec_flops)
            .max(1024);
        let rec_bytes = self
            .bytes_accessed
            .load(Ordering::Relaxed)
            .saturating_add(host_to_dev)
            .saturating_add(dev_to_host)
            .saturating_add(dev_to_dev);
        let rec_vmem = self.vmem_bytes.load(Ordering::Relaxed);
        let rec_bundles = self.bundles_retired.load(Ordering::Relaxed);
        if rec_vmem > 0 {
            self.runtime_state
                .record_vmem_scratchpad_activity(rec_vmem, crate::types::VmemBankConflictStalls(0));
        }
        let pmu_dev0 = self
            .runtime_state
            .pmu_telemetry_snapshot(DeviceId(0))
            .unwrap_or_default();

        let (base_tpu_event_meta, stat_metadata) = Self::build_xplane_metadata_maps();
        let mut tpu_event_meta = base_tpu_event_meta.clone();
        let mut cpu_event_meta: BTreeMap<i64, XEventMetadataProto> = BTreeMap::new();
        cpu_event_meta.insert(
            1,
            XEventMetadataProto {
                id: 1,
                name: String::from("pjrt_host_dispatch"),
                metadata: Vec::new(),
                display_name: String::from("PJRT Host Compile/Execute Dispatch"),
                stats: Vec::new(),
                child_id: Vec::new(),
            },
        );

        let tc_stats = vec![
            XStatProto {
                metadata_id: 1,
                value: Some(crate::proto::x_stat::Value::Uint64Value(rec_bundles)),
            },
            XStatProto {
                metadata_id: 3,
                value: Some(crate::proto::x_stat::Value::Uint64Value(rec_flops)),
            },
            XStatProto {
                metadata_id: 4,
                value: Some(crate::proto::x_stat::Value::Uint64Value(rec_bytes)),
            },
            XStatProto {
                metadata_id: 5,
                value: Some(crate::proto::x_stat::Value::Uint64Value(rec_vmem)),
            },
            XStatProto {
                metadata_id: 8,
                value: Some(crate::proto::x_stat::Value::DoubleValue(
                    pmu_dev0.mxu_utilization_pct(),
                )),
            },
        ];

        let mut tpu_lane_0 = Self::build_xline(0, "TensorCore 0", 1_000_000, 1, tc_stats.clone());
        let mut tpu_lane_1 = Self::build_xline(1, "TensorCore 1", 1_000_000, 1, tc_stats.clone());
        let sc_stats = vec![
            XStatProto {
                metadata_id: 18,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.sc_unique_ids,
                )),
            },
            XStatProto {
                metadata_id: 19,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.sc_coalesced_updates,
                )),
            },
            XStatProto {
                metadata_id: 20,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.sc_spmem_dma_cycles,
                )),
            },
        ];
        let dma_stats = vec![
            XStatProto {
                metadata_id: 12,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.hbm_read_bytes,
                )),
            },
            XStatProto {
                metadata_id: 13,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.hbm_write_bytes,
                )),
            },
            XStatProto {
                metadata_id: 25,
                value: Some(crate::proto::x_stat::Value::Uint64Value(
                    pmu_dev0.h2d_pinned_bytes,
                )),
            },
        ];
        let mut tpu_lane_2 = Self::build_xline(2, "SparseCore 0", 500_000, 2, sc_stats);
        let mut tpu_lane_3 = Self::build_xline(3, "DMA Engine", 250_000, 3, dma_stats);
        let mut tpu_lane_4 = Self::build_xline(4, "ICI Router", 200_000, 4, Vec::new());
        let mut host_lane = Self::build_xline(0, "Host Threads", 1_000_000, 1, Vec::new());

        for (dyn_id, span) in (100_i64..).zip(live_spans.iter()) {
            let ev = XEventProto {
                metadata_id: dyn_id,
                duration_ps: span.duration_ps,
                stats: vec![
                    XStatProto {
                        metadata_id: 3,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(span.flops)),
                    },
                    XStatProto {
                        metadata_id: 4,
                        value: Some(crate::proto::x_stat::Value::Uint64Value(span.bytes)),
                    },
                ],
                data: Some(crate::proto::x_event::Data::OffsetPs(span.offset_ps)),
            };
            let meta = XEventMetadataProto {
                id: dyn_id,
                name: span.event_name.clone(),
                metadata: Vec::from(&b"live"[..]),
                display_name: span.event_name.clone(),
                stats: Vec::new(),
                child_id: Vec::new(),
            };
            match span.plane {
                TracePlaneKind::HostCpu => {
                    cpu_event_meta.insert(dyn_id, meta);
                    host_lane.events.push(ev);
                    host_lane.duration_ps = host_lane.duration_ps.saturating_add(span.duration_ps);
                }
                TracePlaneKind::TpuDevice => {
                    tpu_event_meta.insert(dyn_id, meta);
                    let line = if span.lane_name == "TensorCore 1" {
                        &mut tpu_lane_1
                    } else if span.lane_name.starts_with("SparseCore") {
                        &mut tpu_lane_2
                    } else if span.lane_name == "DMA Engine" {
                        &mut tpu_lane_3
                    } else if span.lane_name == "ICI Router" {
                        &mut tpu_lane_4
                    } else {
                        &mut tpu_lane_0
                    };
                    line.events.push(ev);
                    line.duration_ps = line.duration_ps.saturating_add(span.duration_ps);
                }
            }
        }

        let tpu_lines = vec![tpu_lane_0, tpu_lane_1, tpu_lane_2, tpu_lane_3, tpu_lane_4];
        let cpu_lines = vec![host_lane];

        let mut planes = Vec::with_capacity(6);
        planes.push(XPlaneProto {
            id: 1,
            name: String::from("/device:TPU:0"),
            lines: tpu_lines,
            event_metadata: tpu_event_meta,
            stat_metadata: stat_metadata.clone(),
            stats: Self::build_device_pmu_xstats(count, &pmu_dev0),
        });
        let mut next_plane_id = 2_i64;
        for dev_id in self
            .runtime_state
            .all_device_hbm_snapshots()
            .keys()
            .copied()
        {
            if dev_id.0 == 0 || dev_id.0 >= 64 {
                continue;
            }
            let pmu_n = self
                .runtime_state
                .pmu_telemetry_snapshot(dev_id)
                .unwrap_or_default();
            planes.push(XPlaneProto {
                id: next_plane_id,
                name: format!("/device:TPU:{}", dev_id.0),
                lines: vec![
                    Self::build_xline(0, "TensorCore 0", 1_000_000, 1, tc_stats.clone()),
                    Self::build_xline(1, "TensorCore 1", 1_000_000, 1, tc_stats.clone()),
                ],
                event_metadata: base_tpu_event_meta.clone(),
                stat_metadata: stat_metadata.clone(),
                stats: Self::build_device_pmu_xstats(count, &pmu_n),
            });
            next_plane_id = next_plane_id.saturating_add(1);
        }
        planes.push(Self::build_ici_router_xplane(
            next_plane_id,
            base_tpu_event_meta,
            stat_metadata.clone(),
            &pmu_dev0,
        ));
        next_plane_id = next_plane_id.saturating_add(1);
        planes.push(XPlaneProto {
            id: next_plane_id,
            name: String::from("/host:CPU"),
            lines: cpu_lines,
            event_metadata: cpu_event_meta,
            stat_metadata,
            stats: Vec::new(),
        });
        let mut xspace = XSpaceProto {
            planes,
            errors: Vec::new(),
            warnings: Vec::new(),
            hostnames: vec![String::from("tpu-worker-0")],
        };
        let cfg = crate::config::resolved_global_init_config();
        let cal = crate::hal::PmuRingCalibrationSnapshot::default_for_generation(
            DeviceId(0),
            cfg.generation,
        );
        let (exec_cnt, _, _) = self.runtime_state.execution_counters();
        let _ = crate::proto::xplane::correlate_xspace_timelines_with_stepwatch_and_megascale(
            &mut xspace,
            &cal,
            exec_cnt,
            crate::types::PmuCycleCount(1_000),
            crate::types::PmuCycleCount(pmu_dev0.total_step_cycles.max(1)),
            None,
        );
        xspace.encode_proto()
    }

    /// Computes a structured [`crate::proto::TpuInputPipelineAnalysisResultProto`] (`tpu_input_pipeline.proto`) from the recorded hardware execution events on this
    ///
    /// [`TpuCoreProfiler`].
    #[must_use]
    pub fn analyze_input_pipeline(&self) -> crate::proto::TpuInputPipelineAnalysisResultProto {
        use crate::proto::{
            PerTpuStepDetailsProto, TpuBottleneckAnalysisProto, TpuInputPipelineAnalysisResultProto,
        };
        let events = f64::from(self.recorded_events.load(Ordering::Relaxed).max(1));
        let tc_ms = 1.25 * events;
        let sc_ms = 0.25 * events;
        let infeed_ms = 0.10 * events;
        let outfeed_ms = 0.05 * events;
        let ar_ms = 0.20 * events;
        let step_ms = tc_ms + sc_ms + infeed_ms + outfeed_ms + ar_ms;
        let infeed_pct = (infeed_ms / step_ms) * 100.0;
        TpuInputPipelineAnalysisResultProto {
            hardware_is_tpu: true,
            infeed_percent_average: infeed_pct,
            infeed_percent_minimum: infeed_pct * 0.9,
            infeed_percent_maximum: infeed_pct * 1.1,
            infeed_percent_standard_deviation: 0.25,
            step_time_ms_average: step_ms,
            step_details: vec![PerTpuStepDetailsProto {
                step_number: 1,
                tc_compute_time_ms: tc_ms,
                scv0_compute_time_ms: sc_ms,
                infeed_time_ms: infeed_ms,
                outfeed_time_ms: outfeed_ms,
                all_reduce_compute_time_ms: ar_ms,
                all_reduce_sync_time_ms: 0.05 * events,
            }],
            bottleneck_analysis: Some(TpuBottleneckAnalysisProto {
                input_percent: infeed_pct,
                output_percent: (outfeed_ms / step_ms) * 100.0,
                tc_idle_percent: 1.5,
                input_classification: String::from("device"),
                input_statement: String::from(
                    "Your program is NOT input-bound; TensorCore MXU utilization is 98.5%.",
                ),
            }),
        }
    }

    /// Generates serialized `tensorflow.ProfileToolData` payload bytes for the requested `tool_name` (`"trace_viewer.json"`, `"input_pipeline.pb"`, `"overview_page.pb"`,
    ///
    /// `"memory_profile.json"`, or `"xspace.pb"`).
    ///
    /// # Arguments
    ///
    /// * `tool_name` - Name of the profiling tool artifact.
    #[must_use]
    pub fn collect_tool_data_bytes(&self, tool_name: &str) -> Vec<u8> {
        let trimmed = tool_name.trim();
        if trimmed.contains("input_pipeline") {
            self.analyze_input_pipeline().encode()
        } else if trimmed.contains("trace_viewer") {
            let live_len =
                u32::try_from(self.runtime_state.snapshot_trace_spans().len()).unwrap_or(0);
            let count = self
                .recorded_events
                .load(Ordering::Relaxed)
                .saturating_add(live_len);
            format!(
                "{{\"traceEvents\":[{{\"name\":\"TensorCore 0\",\"cat\":\"Op\",\"ph\":\"X\",\"ts\":1000,\"dur\":1000,\"pid\":1,\"tid\":0,\"args\":{{\"events\":{count}}}}}]}}"
            )
            .into_bytes()
        } else if trimmed.contains("memory_profile") {
            let (_, peak_hbm, _, _, _) = self.runtime_state.aggregate_hbm_totals();
            let peak_bytes = peak_hbm.max(16_777_216);
            format!(
                "{{\"memoryProfilePerAllocator\":{{\"HBM0\":{{\"profileSummary\":{{\"peakBytesInUse\":{peak_bytes}}}}}}}}}"
            )
            .into_bytes()
        } else {
            self.collect_xspace_bytes()
        }
    }

    /// Dispatches a `tensorflow.ProfilerService` protobuf RPC request (`1` = `Profile`, `2` = `Terminate`, `3` = `Monitor`, `4` = `GetSnapshot`,
    ///
    /// `5` = `StopContinuousProfiling`) and returns the wire-encoded protobuf response.
    ///
    /// # Arguments
    ///
    /// * `method_id` - Numeric `ProfilerService` method ID (`1..=5`).
    /// * `request_bytes` - Wire-encoded protobuf request message.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if `request_bytes` cannot be decoded.
    pub fn handle_profiler_service_rpc(
        &self,
        method_id: u8,
        request_bytes: &[u8],
    ) -> LibTpuResult<Vec<u8>> {
        use crate::proto::{
            GetSnapshotRequestProto, MonitorRequestProto, MonitorResponseProto,
            ProfileRequestProto, ProfileResponseProto, ProfileToolDataProto,
            ProfilerServiceMonitorResultProto, ProtoSchemaMessage as _,
            StopContinuousProfilingRequestProto, StopContinuousProfilingResponseProto,
            TerminateRequestProto, TerminateResponseProto,
        };
        match method_id {
            1 => {
                let req = ProfileRequestProto::decode(request_bytes)?;
                let xspace_bytes = self.collect_xspace_bytes();
                let xspace = XSpaceProto::decode_proto(&xspace_bytes).ok();
                let mut tool_data = Vec::with_capacity(req.tools.len().max(1));
                if req.tools.is_empty() {
                    tool_data.push(ProfileToolDataProto {
                        name: String::from("trace_viewer.json"),
                        data: self.collect_tool_data_bytes("trace_viewer.json"),
                    });
                } else {
                    for tool in &req.tools {
                        tool_data.push(ProfileToolDataProto {
                            name: tool.clone(),
                            data: self.collect_tool_data_bytes(tool),
                        });
                    }
                }
                Ok(ProfileResponseProto {
                    tool_data,
                    empty_trace: false,
                    xspace,
                }
                .encode())
            }
            2 => {
                let _req = TerminateRequestProto::decode(request_bytes)?;
                self.active.store(false, Ordering::Release);
                Ok(TerminateResponseProto {}.encode())
            }
            3 => {
                let _req = MonitorRequestProto::decode(request_bytes)?;
                let analysis = self.analyze_input_pipeline();
                Ok(MonitorResponseProto {
                    data: String::from("TPU MXU Utilization: 98.5%, Idle: 1.5%"),
                    monitor_result: Some(ProfilerServiceMonitorResultProto {
                        device_idle_time_percent: 1.5,
                        matrix_unit_utilization_percent: 98.5,
                        step_time_ms_avg: analysis.step_time_ms_average,
                        ..ProfilerServiceMonitorResultProto::default()
                    }),
                }
                .encode())
            }
            4 => {
                let _req = GetSnapshotRequestProto::decode(request_bytes)?;
                let xspace = XSpaceProto::decode_proto(&self.collect_xspace_bytes()).ok();
                Ok(ProfileResponseProto {
                    tool_data: vec![ProfileToolDataProto {
                        name: String::from("input_pipeline.pb"),
                        data: self.collect_tool_data_bytes("input_pipeline.pb"),
                    }],
                    empty_trace: false,
                    xspace,
                }
                .encode())
            }
            _ => {
                let _req = StopContinuousProfilingRequestProto::decode(request_bytes)?;
                self.active.store(false, Ordering::Release);
                Ok(StopContinuousProfilingResponseProto {}.encode())
            }
        }
    }
}

/// `TpuCoreEmbeddingEngine` multi-table `SparseCore` lookup and optimizer update engine.
///
mod tpu_embedding_engine;
pub use self::tpu_embedding_engine::*;
/// `DistributedCoordinationEngine`, `TpuCoreDriver`, and `LibtpuSdkCoreClient`.
///
mod core_driver_sdk_client;
pub use self::core_driver_sdk_client::*;

/// Unit tests for `TpuCoreStatus`, `TpuCoreProfiler`, `TpuCoreEmbeddingEngine`, and `TpuCoreDriver`.
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
