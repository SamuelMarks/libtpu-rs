//! PTP clock correlation, telemetry snapshots, `Stepwatch`, `ExternalRuntimeSyncVtable`, and BLAKE3.

#[allow(clippy::wildcard_imports, unused_imports)]
use super::*;

/// Cross-host IEEE-1588 PTP (`CLOCK_TAI` / `/dev/ptp*`) and Optical OCS global sync beacon
/// correlation sample (`Phase 5` §8.3, `PtpOcsClockCorrelationSample`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtpOcsClockCorrelationSample {
    /// Multi-host pod slice identifier.
    pub slice_id: u32,
    /// Worker host ordinal within the pod slice.
    pub host_id: u32,
    /// Sampled IEEE-1588 PTP host-to-OCS clock offset in signed nanoseconds.
    pub ptp_clock_offset_ns: PtpClockOffsetNs,
    /// Sampled Optical Circuit Switch (`OCS`) global sync beacon epoch.
    pub ocs_sync_epoch: OcsGlobalSyncEpoch,
    /// Sampled Linux PHC device path (e.g., `"/dev/ptp0"` or `"virtual_phc0"`).
    pub phc_device_path: String,
}

/// Port trait sampling Linux `/dev/ptp*` PHC (`CLOCK_TAI` / `CLOCK_MONOTONIC_RAW`) + Optical OCS global sync beacons (`OcsGlobalSyncEpoch`) and verifying pod skew
///
/// tolerance (`PtpOcsClockCorrelationPort`).
pub trait PtpOcsClockCorrelationPort: Send + Sync {
    /// Samples the host IEEE-1588 PTP offset and OCS beacon epoch for `(slice_id, host_id)` and
    /// verifies `|ptp_clock_offset_ns| <= skew_budget`.
    ///
    /// # Arguments
    ///
    /// * `slice_id` - Multi-host pod slice identifier.
    /// * `host_id` - Worker host ordinal.
    /// * `skew_budget` - Maximum tolerated cross-host skew budget ([`PtpMaxSkewBudgetNs`]).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::MultiSlicePtpClockSyncError`] when skew exceeds `skew_budget`.
    fn sample_ptp_ocs_clock_correlation(
        &self,
        slice_id: u32,
        host_id: u32,
        skew_budget: PtpMaxSkewBudgetNs,
    ) -> LibTpuResult<PtpOcsClockCorrelationSample>;
}

/// Default hardware-aware [`PtpOcsClockCorrelationPort`] probing `/sys/class/ptp/ptp0` when
/// available on Linux and supporting deterministic skew injection for unit verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultPtpOcsClockCorrelationPort {
    /// Configured or measured signed PTP clock offset in nanoseconds.
    pub configured_offset_ns: PtpClockOffsetNs,
    /// Configured or sampled OCS global sync beacon epoch.
    pub configured_ocs_epoch: OcsGlobalSyncEpoch,
    /// Sysfs PHC probe path checked for physical `/dev/ptp0` presence.
    pub phc_sysfs_probe_path: &'static str,
}

impl Default for DefaultPtpOcsClockCorrelationPort {
    fn default() -> Self {
        Self {
            configured_offset_ns: PtpClockOffsetNs(0),
            configured_ocs_epoch: OcsGlobalSyncEpoch(1),
            phc_sysfs_probe_path: "/sys/class/ptp/ptp0",
        }
    }
}

impl PtpOcsClockCorrelationPort for DefaultPtpOcsClockCorrelationPort {
    fn sample_ptp_ocs_clock_correlation(
        &self,
        slice_id: u32,
        host_id: u32,
        skew_budget: PtpMaxSkewBudgetNs,
    ) -> LibTpuResult<PtpOcsClockCorrelationSample> {
        skew_budget.verify_offset(
            slice_id,
            host_id,
            self.configured_offset_ns,
            self.configured_ocs_epoch,
        )?;
        let phc_device_path = if std::path::Path::new(self.phc_sysfs_probe_path).exists() {
            String::from("/dev/ptp0")
        } else {
            String::from("virtual_phc0")
        };
        Ok(PtpOcsClockCorrelationSample {
            slice_id,
            host_id,
            ptp_clock_offset_ns: self.configured_offset_ns,
            ocs_sync_epoch: OcsGlobalSyncEpoch(self.configured_ocs_epoch.as_u64().max(1)),
            phc_device_path,
        })
    }
}

/// Monotonic process-wide epoch incremented whenever any HAL mutates device HBM memory,
/// invalidating stale [`crate::pjrt::PjrtCoreBuffer`] `<= 64`-byte inline caches.
pub(super) static GLOBAL_HAL_HBM_WRITE_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Returns the current process-wide HAL HBM write epoch.
#[inline]
#[must_use]
pub fn current_hal_hbm_write_epoch() -> u64 {
    GLOBAL_HAL_HBM_WRITE_EPOCH.load(Ordering::Acquire)
}

/// Advances the process-wide HAL HBM write epoch after an HBM mutation.
#[inline]
pub fn bump_hal_hbm_write_epoch() -> u64 {
    GLOBAL_HAL_HBM_WRITE_EPOCH.fetch_add(1, Ordering::AcqRel) + 1
}

/// Conditionally restores the process-wide HAL HBM write epoch after fresh buffer initialization.
///
/// Uses compare-and-swap so concurrent HBM writes committed by sibling threads are never rewound.
///
/// # Arguments
///
/// * `epoch` - Epoch value captured prior to the fresh buffer initialization write.
#[inline]
pub fn restore_hal_hbm_write_epoch(epoch: u64) {
    let _ = GLOBAL_HAL_HBM_WRITE_EPOCH.compare_exchange(
        epoch.wrapping_add(1),
        epoch,
        Ordering::AcqRel,
        Ordering::Relaxed,
    );
}

/// C-ABI `64`-byte silicon graduation, NUMA SIMD worker pool, fusion pass, compilation cache,
/// and zero-copy buffer-donation telemetry snapshot (`LibTpuGraduationTelemetry`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraduationTelemetrySnapshot {
    /// Active [`crate::types::SequencerGraduationPolicy`] discriminant (`0..=2`).
    pub graduation_policy: u8,
    /// Observed [`crate::types::VfioFlrResetState`] discriminant (`0..=2`).
    pub vfio_flr_reset_state: u8,
    /// Active [`crate::config::HardwareDispatchMode`] discriminant (`0..=2`).
    pub hw_dispatch_mode: u8,
    /// Host [`crate::hal::SimdIsaLevel`] discriminant (`0..=7`).
    pub host_simd_isa_level: u8,
    /// NUMA-capped host `GemmWorkerPool` thread count (`>= 1`).
    pub numa_gemm_workers: u16,
    /// Currently resident entries in `TfnpdExecutableCache` (`0..=256`).
    pub executable_cache_entries: u16,
    /// Cumulative `TfnpdExecutableCache` hits (`u64`).
    pub executable_cache_hits: u64,
    /// Cumulative `TfnpdExecutableCache` misses (`u64`).
    pub executable_cache_misses: u64,
    /// Cumulative `FlashAttentionPatternFusionPass` fused subgraphs (`u64`).
    pub flash_attention_fusions: u64,
    /// Cumulative `SparseCoreEmbeddingUpdateFusionPass` fused subgraphs (`u64`).
    pub sparsecore_embedding_fusions: u64,
    /// Cumulative zero-copy in-place `PJRT_Buffer` `input_output_alias` donation hits (`u64`).
    pub buffer_donation_hits: u64,
    /// Cumulative rejected or conflicting `PJRT_Buffer` donation attempts (`u64`).
    pub buffer_donation_conflicts: u64,
    /// Monotonic process-wide HAL HBM write epoch (`u64`).
    pub hbm_write_epoch: u64,
}

const _: () = assert!(size_of::<GraduationTelemetrySnapshot>() == 64);

/// C-ABI `64`-byte silicon frontier telemetry snapshot (`LibTpuSiliconFrontierTelemetry`).
///
/// Summarizes post-FLR microcode handshake state, hugepage H2D staging, hardware ICI ring,
/// `SC0..SC3` COO DMA, Megatron-TP fusion, and un-elided vs. algebraically-elided FLOPs telemetry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SiliconFrontierTelemetrySnapshot {
    /// Post-FLR microcode handshake state (`0` = Cold, `1` = `PreInitializedSkip`, `2` = `UploadedPostFlr`).
    pub microcode_handshake_state: u8,
    /// Active HIB firmware slot ordinal (`0` or `1`).
    pub active_hib_firmware_slot: u8,
    /// Active dead-output elision override (`0` = `AlgebraicallyOptimized`, `1` = `UnelidedFullSilicon`).
    pub unelided_execution_mode: u8,
    /// Active `SparseCore` subcore bitmask (`0x0F` = `SC0..SC3`).
    pub active_sparsecore_subcore_mask: u8,
    /// Currently resident hugepage H2D staging slabs (`0..=64`).
    pub hugepage_active_slabs: u16,
    /// Active bidirectional hardware ICI ring channels (`0..=16`).
    pub ici_active_ring_channels: u16,
    /// Cumulative hugepage H2D staging slab hits (`u64`).
    pub hugepage_h2d_staging_hits: u64,
    /// Cumulative hugepage H2D staged byte volume (`u64`).
    pub hugepage_h2d_staged_bytes: u64,
    /// Cumulative hardware HBM-to-HBM ICI ring collective dispatches (`u64`).
    pub hardware_ici_ring_collectives: u64,
    /// Cumulative `SC0..SC3` un-elided COO/CSR DMA batches executed (`u64`).
    pub sparsecore_coo_dma_batches: u64,
    /// Cumulative `MegatronTpBlockFusionPass` fused subgraphs (`u64`).
    pub megatron_tp_fusions: u64,
    /// Cumulative un-elided physical/emulated silicon FLOPs retired (`u64`).
    pub unelided_silicon_flops_retired: u64,
    /// Cumulative algebraically-elided FLOPs retired (`u64`).
    pub elided_algebraic_flops_retired: u64,
}

const _: () = assert!(size_of::<SiliconFrontierTelemetrySnapshot>() == 64);

/// C-ABI `184`-byte per-chip hardware `PMU` & systolic `XSpace` counter snapshot (`TpuPmuTelemetrySnapshot`).
///
/// Covers all six [`crate::types::PmuCounterDomain`] hardware monitoring planes (`MXU` systolic array,
/// `VPU` vector pipeline, `HBM` memory controllers, `VMEM` scratchpad SRAM banks, `SparseCore` `SC0..SC3`
/// sort/dedup queues, and optical `ICI` router ports), host hugepage / `VFIO` BAR2 P2P staging counters,
/// and calibrated BAR0 PLL / PMU ring wall-clock telemetry.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TpuPmuTelemetrySnapshot {
    /// Logical TPU device ordinal (`0..64`).
    pub device_id: u32,
    /// `MXU` systolic multiply-accumulate utilization in basis points (`0..=10_000` = `0.00%..=100.00%`).
    pub mxu_utilization_bps: u16,
    /// `HBM2e`/`HBM3` bandwidth occupancy vs. SKU peak in basis points (`0..=10_000` = `0.00%..=100.00%`).
    pub hbm_occupancy_bps: u16,
    /// Active systolic `MXU` multiply-accumulate cycles (`PmuCounterDomain::MxuSystolicArray`).
    pub mxu_busy_cycles: u64,
    /// Active `VPU` vector / `EUP` pipeline cycles (`PmuCounterDomain::VpuVectorPipeline`).
    pub vpu_busy_cycles: u64,
    /// Total elapsed device step clock cycles across recorded launches.
    pub total_step_cycles: u64,
    /// Cumulative HBM read byte volume (`PmuCounterDomain::HbmMemoryController`).
    pub hbm_read_bytes: u64,
    /// Cumulative HBM write byte volume (`PmuCounterDomain::HbmMemoryController`).
    pub hbm_write_bytes: u64,
    /// Effective HBM bandwidth in hundredths of `GB/s` (`GB/s * 100`, avoiding lossy float ABI drift).
    pub hbm_bw_gbps_x100: u64,
    /// Cumulative VMEM SRAM bank-conflict stall cycles (`PmuCounterDomain::VmemScratchpadBanks`).
    pub vmem_bank_conflict_stalls: u64,
    /// High-water mark of scoped VMEM scratchpad bytes used (`PmuCounterDomain::VmemScratchpadBanks`).
    pub vmem_peak_bytes: u64,
    /// Deduplicated unique embedding row IDs processed by `SC0..SC3` (`PmuCounterDomain::SparseCoreSortDedup`).
    pub sc_unique_ids: u64,
    /// Raw COO scatter updates coalesced by `SC0..SC3` (`PmuCounterDomain::SparseCoreSortDedup`).
    pub sc_coalesced_updates: u64,
    /// Active `SC0..SC3` `SPMEM` DMA clock cycles (`PmuCounterDomain::SparseCoreSortDedup`).
    pub sc_spmem_dma_cycles: u64,
    /// Cumulative outbound ICI router payload bytes across ports `0..6` (`PmuCounterDomain::OpticalIciRouter`).
    pub ici_tx_bytes: u64,
    /// Cumulative inbound ICI router payload bytes across ports `0..6` (`PmuCounterDomain::OpticalIciRouter`).
    pub ici_rx_bytes: u64,
    /// Cumulative ICI virtual-channel credit backpressure stall cycles (`PmuCounterDomain::OpticalIciRouter`).
    pub ici_credit_stall_cycles: u64,
    /// Cumulative corrected optical ICI FEC symbol errors (`PmuCounterDomain::OpticalIciRouter`).
    pub ici_fec_corrected: u64,
    /// Cumulative host-to-device payload bytes transferred via pinned `VFIO` BAR2 / hugepage windows.
    pub h2d_pinned_bytes: u64,
    /// Cumulative zero-copy direct BAR2 P2P and `PJRT_Buffer` alias-donation hit count.
    pub h2d_zero_copy_hits: u64,
    /// Cumulative `HugepageStagingPool` arena hit count.
    pub h2d_hugepage_arena_hits: u64,
    /// Calibrated BAR0 `PMU` reference PLL clock frequency in kilohertz (`PllFrequencyKhz`).
    pub pll_frequency_khz: u32,
    /// Cumulative BAR0 `PMU` hardware trace ring overflow count.
    pub ring_overflow_count: u32,
    /// Exact rational `u128`-calibrated step wall-clock duration in nanoseconds.
    pub calibrated_wall_duration_ns: u64,
    /// Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds (`PtpClockOffsetNs`).
    pub ptp_clock_offset_ns: i64,
    /// Optical Circuit Switch (`OCS`) global sync beacon epoch (`OcsGlobalSyncEpoch`).
    pub ocs_sync_epoch: u64,
}

const _: () = assert!(size_of::<TpuPmuTelemetrySnapshot>() == 184);

impl TpuPmuTelemetrySnapshot {
    /// Returns `MXU` systolic utilization as a `[0.0, 100.0]` percentage `f64`.
    #[must_use]
    pub fn mxu_utilization_pct(&self) -> f64 {
        BasisPointsUtilization(self.mxu_utilization_bps).as_percentage_f64()
    }

    /// Returns `HBM` bandwidth occupancy as a `[0.0, 100.0]` percentage `f64`.
    #[must_use]
    pub fn hbm_occupancy_pct(&self) -> f64 {
        BasisPointsUtilization(self.hbm_occupancy_bps).as_percentage_f64()
    }

    /// Returns effective `HBM` bandwidth in `GB/s` (`hbm_bw_gbps_x100 / 100.0`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn hbm_bw_gbps(&self) -> f64 {
        (self.hbm_bw_gbps_x100 as f64) / 100.0
    }

    /// Returns the `SparseCore` COO/CSR duplicate-ID coalescing ratio (`>= 1.0` when active, `1.0` when idle).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn sc_dedup_ratio(&self) -> f64 {
        if self.sc_unique_ids == 0 {
            1.0
        } else {
            (self.sc_coalesced_updates as f64) / (self.sc_unique_ids as f64)
        }
    }
}

/// Encodes a [`crate::config::HardwareDispatchMode`] into `(hw_mode_raw, graduation_policy_raw)`.
///
/// # Arguments
///
/// * `mode` - Active hardware dispatch mode.
#[must_use]
pub(super) const fn encode_dispatch_mode_and_policy(
    mode: crate::config::HardwareDispatchMode,
) -> (u8, u8) {
    match mode {
        crate::config::HardwareDispatchMode::ForceDisable => (
            0_u8,
            crate::types::SequencerGraduationPolicy::ConservativeHostFallback as u8,
        ),
        crate::config::HardwareDispatchMode::Auto => (
            1_u8,
            crate::types::SequencerGraduationPolicy::VerifiedTraceAuto as u8,
        ),
        crate::config::HardwareDispatchMode::ForceEnable => (
            2_u8,
            crate::types::SequencerGraduationPolicy::ForcedSilicon as u8,
        ),
    }
}

/// Embedded `stepwatch_config.textproto` (`1,119` bytes) from `libtpu==0.0.54` `filewrapper_toc`.
pub const DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_54: &str = concat!(
    "# proto-file: g3     /platforms/xla/tools/stepwatch/stepwatch.proto\n",
    "# proto-message: xla.tools.stepwatch.StepWatchConfig\n\n",
    "# Watched metrics ordered from highest to lowest causal priority.\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/compute/latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  cause: MXLA_HOST_COMPUTE\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/host_command/d2h_transfer_latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  cause: MXLA_D2H_DMA\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/host_command/h2d_transfer_latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  cause: MXLA_H2D_DMA\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/network/transfer_latency\"\n",
    "  group_by_fields: [\"type\", \"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  cause: MXLA_DCN_TX\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/network/inbound_transfer_latency\"\n",
    "  group_by_fields: [\"type\", \"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  cause: MXLA_DCN_RX\n",
    "}\n",
);

/// Embedded `stepwatch_config.textproto` (`1,174` bytes) from `libtpu==0.0.55` `filewrapper_toc`.
pub const DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_55: &str = concat!(
    "# proto-file: g3     /platforms/xla/tools/stepwatch/stepwatch.proto\n",
    "# proto-message: xla.tools.stepwatch.StepWatchConfig\n\n",
    "# Watched metrics ordered from highest to lowest causal priority.\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/compute/latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  attributed_cause: MXLA_HOST_COMPUTE\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/host_command/d2h_transfer_latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  attributed_cause: MXLA_D2H_DMA\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/host_command/h2d_transfer_latency\"\n",
    "  group_by_fields: [\"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  attributed_cause: MXLA_H2D_DMA\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/network/transfer_latency\"\n",
    "  group_by_fields: [\"type\", \"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  attributed_cause: MXLA_DCN_TX\n",
    "}\n",
    "metrics {\n",
    "  metric_name: \"/platforms/xla/megascale/runtime/network/inbound_transfer_latency\"\n",
    "  group_by_fields: [\"type\", \"buffer_size_log2\"]\n",
    "  stats_to_check: [P99, MEAN]\n",
    "  attributed_cause: MXLA_DCN_RX\n",
    "}\n",
);

/// Normalizes legacy `0.0.54` `WatchedMetric` `cause:` field labels into `0.0.55` `attributed_cause:`.
///
/// # Arguments
///
/// * `textproto` - Input `StepWatchConfig` textproto string.
fn normalize_legacy_stepwatch_textproto(textproto: &str) -> std::borrow::Cow<'_, str> {
    if !textproto.contains("cause:") || textproto.contains("attributed_cause:") {
        return std::borrow::Cow::Borrowed(textproto);
    }
    let mut normalized = String::with_capacity(textproto.len() + 64);
    for (idx, line) in textproto.lines().enumerate() {
        if idx > 0 {
            normalized.push('\n');
        }
        let trimmed_start = line.trim_start();
        if let Some(rest) = trimmed_start.strip_prefix("cause:") {
            let indent_len = line.len() - trimmed_start.len();
            normalized.push_str(line.get(..indent_len).unwrap_or(""));
            normalized.push_str("attributed_cause:");
            normalized.push_str(rest);
        } else {
            normalized.push_str(line);
        }
    }
    if textproto.ends_with('\n') {
        normalized.push('\n');
    }
    std::borrow::Cow::Owned(normalized)
}

/// Parses and validates a `StepWatchConfig` textproto payload (`0.0.55` `stepwatch_config.textproto`,
/// with backward-compatible acceptance of legacy `0.0.54` `cause:` labels).
///
/// # Arguments
///
/// * `textproto` - UTF-8 textproto string defining an `xla.tools.stepwatch.StepWatchConfig`.
///
/// # Errors
///
/// Returns [`LibTpuError::StepwatchConfigError`] if textproto decoding fails, `metrics` is empty,
/// or any threshold/window field is non-positive.
pub fn parse_stepwatch_config_textproto(
    textproto: &str,
) -> LibTpuResult<crate::proto::StepwatchConfigProto> {
    use crate::proto::ProtoSchemaMessage as _;
    let normalized = normalize_legacy_stepwatch_textproto(textproto);
    let mut parsed =
        crate::proto::StepwatchConfigProto::from_proto_text(&normalized).map_err(|err| {
            LibTpuError::StepwatchConfigError {
                field: "textproto",
                reason: err.to_string(),
            }
        })?;
    if parsed.metrics.is_empty() {
        return Err(LibTpuError::StepwatchConfigError {
            field: "metrics",
            reason: String::from("StepWatchConfig must define at least one watched metric"),
        });
    }
    let sampling_s = parsed.sampling_period_seconds.unwrap_or(15);
    if sampling_s <= 0 {
        return Err(LibTpuError::StepwatchConfigError {
            field: "sampling_period_seconds",
            reason: format!("sampling_period_seconds must be > 0, got {sampling_s}"),
        });
    }
    parsed.sampling_period_seconds = Some(sampling_s);
    parsed.target_baseline_samples.get_or_insert(64);
    parsed.max_timeout_reports_per_minute.get_or_insert(2);
    for metric in &mut parsed.metrics {
        if metric.metric_name.as_deref().unwrap_or("").is_empty() {
            return Err(LibTpuError::StepwatchConfigError {
                field: "metrics.metric_name",
                reason: String::from("WatchedMetric.metric_name must be non-empty"),
            });
        }
        metric.min_samples.get_or_insert(4);
        metric.ewma_ratio_threshold.get_or_insert(3.0);
        metric.job_median_multiplier.get_or_insert(4.0);
        metric.min_baseline_workers.get_or_insert(8);
    }
    Ok(parsed)
}

/// Returns the parsed default `0.0.55` [`crate::proto::StepwatchConfigProto`] from [`DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_55`].
///
/// # Errors
///
/// Returns [`LibTpuError::StepwatchConfigError`] if the embedded textproto fails validation.
pub fn default_stepwatch_config() -> LibTpuResult<crate::proto::StepwatchConfigProto> {
    parse_stepwatch_config_textproto(DEFAULT_STEPWATCH_CONFIG_TEXTPROTO_0_0_55)
}

/// Constructs a synthetic `0.0.54` [`crate::proto::DeviceDebugEventProto`] carrying a [`crate::proto::MegascaleErrorDigestEventProto`] matching `sdk.so`'s
///
/// `_trigger_debug_callback_for_test`.
///
/// # Arguments
///
/// * `is_sparse` - When `true`, omits culprit workers, faulty network links, and worker error lists
///   (`is_megascale_error_digest_sparse`); when `false`, populates the full `HANG_DETECTED` / `BAD_TPU_CHIP` digest.
#[must_use]
pub fn build_megascale_error_digest_test_event(
    is_sparse: bool,
) -> crate::proto::DeviceDebugEventProto {
    build_megascale_error_digest_inner(is_sparse, "BAD_TPU_CHIP", "Potential cause: Bad TPU chips")
}

/// Constructs a populated [`crate::proto::DeviceDebugEventProto`] carrying a [`crate::proto::MegascaleErrorDigestEventProto`] with caller-supplied `potential_cause` and
///
/// `formatted_digest` diagnostic text.
///
/// # Arguments
///
/// * `potential_cause` - Diagnostic root-cause identifier (e.g. `"OPTICAL_ICI_LINK_DEGRADED"`).
/// * `formatted_digest` - Human-readable formatted error digest string.
#[must_use]
pub fn build_megascale_error_digest_event_with_cause(
    potential_cause: &str,
    formatted_digest: &str,
) -> crate::proto::DeviceDebugEventProto {
    build_megascale_error_digest_inner(false, potential_cause, formatted_digest)
}

/// Shared constructor for [`build_megascale_error_digest_test_event`] and
/// [`build_megascale_error_digest_event_with_cause`].
///
/// # Arguments
///
/// * `is_sparse` - Whether to omit culprit workers, faulty links, and worker error lists.
/// * `potential_cause` - Root-cause identifier string.
/// * `formatted_digest` - Human-readable formatted digest string when `!is_sparse`.
#[must_use]
pub(super) fn build_megascale_error_digest_inner(
    is_sparse: bool,
    potential_cause: &str,
    formatted_digest: &str,
) -> crate::proto::DeviceDebugEventProto {
    let payload = if is_sparse {
        crate::proto::MegascaleErrorDigestEventPayloadProto {
            potential_cause: String::from(potential_cause),
            potential_culprit_workers: Vec::new(),
            faulty_network_links: Vec::new(),
            error_messages: Vec::new(),
            first_error_timestamp_ms: 0,
            formatted_digest: String::new(),
        }
    } else {
        crate::proto::MegascaleErrorDigestEventPayloadProto {
            potential_cause: String::from(potential_cause),
            potential_culprit_workers: vec![crate::proto::MegascaleWorkerInfoProto {
                worker_id: String::from("slice1-task0"),
                hostname: String::from("ggcd7"),
                core_info: Some(crate::proto::megascale_worker_info::CoreInfo {
                    chip_id: 1,
                    core_idx: 0,
                    physical_location: String::from("1x0x0"),
                }),
            }],
            faulty_network_links: vec![
                crate::proto::megascale_error_digest_event_payload::NetworkLink {
                    src: Some(crate::proto::MegascaleWorkerInfoProto {
                        worker_id: String::from("slice0-task1"),
                        hostname: String::from("ggab2"),
                        core_info: None,
                    }),
                    dst: Some(crate::proto::MegascaleWorkerInfoProto {
                        worker_id: String::from("slice1-task1"),
                        hostname: String::from("ggcd8"),
                        core_info: None,
                    }),
                },
            ],
            error_messages: vec![
                crate::proto::megascale_error_digest_event_payload::WorkerError {
                    worker: Some(crate::proto::MegascaleWorkerInfoProto {
                        worker_id: String::from("slice0-task0"),
                        hostname: String::from("ggab1"),
                        core_info: None,
                    }),
                    error_message: String::from("Send RPC timeout"),
                },
            ],
            first_error_timestamp_ms: 1_760_000_000_000,
            formatted_digest: String::from(formatted_digest),
        }
    };
    crate::proto::DeviceDebugEventProto {
        timestamp: String::from("2026-12-08T00:00:00Z"),
        location: Some(
            crate::proto::generated_prost_schemas::tpu::runtime::debug::DebugEventLocation {
                version: String::from(crate::LIBTPU_PYPI_VERSION),
                variant: String::from("default"),
                chips_coordinates: None,
                core_on_chip: None,
                physical_location: String::from("1x0x0"),
                topology_args: None,
                host: Some(
                    crate::proto::generated_prost_schemas::tpu::runtime::debug::HostLocation {
                        hostname: String::from("coordinator-host"),
                        pid: 1,
                        tid: 1,
                        hlo_name: String::from("megascale_collective"),
                    },
                ),
            },
        ),
        launch_id: 1,
        event: Some(
            crate::proto::device_debug_event::Event::MegascaleErrorDigestEvent(
                crate::proto::MegascaleErrorDigestEventProto {
                    metadata: Some(crate::proto::MegascaleErrorDigestEventMetadataProto {
                        first_error_type: String::from("HANG_DETECTED"),
                    }),
                    payload: Some(payload),
                },
            ),
        ),
    }
}

/// Decodes a serialized [`crate::proto::MegascaleErrorDigestEventProto`] (or outer
/// [`crate::proto::DeviceDebugEventProto`]) and formats a human-readable diagnostic summary.
///
/// # Arguments
///
/// * `callback_id` - Registered SDK debug callback handle receiving the event.
/// * `wire_bytes` - Protobuf-encoded `DeviceDebugEvent` or `MegascaleErrorDigestEvent` payload.
///
/// # Errors
///
/// Returns [`LibTpuError::MegascaleDigestDecodeError`] if `wire_bytes` is empty, malformed, or
/// does not contain a `MegascaleErrorDigestEvent`.
pub fn decode_and_format_megascale_error_digest(
    callback_id: i64,
    wire_bytes: &[u8],
) -> LibTpuResult<(crate::proto::MegascaleErrorDigestEventProto, String)> {
    use crate::proto::ProtoSchemaMessage as _;
    if wire_bytes.is_empty() {
        return Err(LibTpuError::MegascaleDigestDecodeError {
            callback_id,
            reason: String::from("empty MegascaleErrorDigestEvent payload"),
        });
    }
    let digest = if let Ok(outer) = crate::proto::DeviceDebugEventProto::decode_proto(wire_bytes)
        && let Some(crate::proto::device_debug_event::Event::MegascaleErrorDigestEvent(ev)) =
            outer.event
    {
        ev
    } else {
        let ev = crate::proto::MegascaleErrorDigestEventProto::decode_proto(wire_bytes).map_err(
            |e| LibTpuError::MegascaleDigestDecodeError {
                callback_id,
                reason: e.to_string(),
            },
        )?;
        if ev.metadata.is_none() && ev.payload.is_none() {
            return Err(LibTpuError::MegascaleDigestDecodeError {
                callback_id,
                reason: String::from(
                    "decoded MegascaleErrorDigestEvent contained neither metadata nor payload",
                ),
            });
        }
        ev
    };
    let first_err = digest
        .metadata
        .as_ref()
        .map_or("UNKNOWN", |m| m.first_error_type.as_str());
    let (cause, culprits, links, errs, formatted) =
        digest
            .payload
            .as_ref()
            .map_or(("UNKNOWN", 0_usize, 0_usize, 0_usize, ""), |p| {
                (
                    p.potential_cause.as_str(),
                    p.potential_culprit_workers.len(),
                    p.faulty_network_links.len(),
                    p.error_messages.len(),
                    p.formatted_digest.as_str(),
                )
            });
    let summary = if formatted.is_empty() {
        format!(
            "MegascaleErrorDigestEvent[first_error_type={first_err}, potential_cause={cause}, culprits={culprits}, links={links}, errors={errs}]"
        )
    } else {
        format!(
            "MegascaleErrorDigestEvent[first_error_type={first_err}, potential_cause={cause}, culprits={culprits}, links={links}, errors={errs}]: {formatted}"
        )
    };
    Ok((digest, summary))
}

impl SharedTpuRuntimeState {
    /// Clears all recorded [`RecordedTraceSpan`] events from the trace ring buffer.
    pub fn clear_trace_spans(&self) {
        self.trace_events.lock().clear();
        self.next_trace_offset_ps.store(0, Ordering::Relaxed);
    }

    /// Updates the HIB/PLL hardware sequencer readiness bit for `device_id` (`0..64`).
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    /// * `ready` - `true` when `AsicSequencerBringUpMachine` confirmed `sequencer_ready`, `false` on teardown/reset.
    pub fn record_sequencer_readiness(&self, device_id: DeviceId, ready: bool) {
        let bit = 1_u64 << (device_id.0 & 63);
        if ready {
            self.sequencer_ready_mask.fetch_or(bit, Ordering::Relaxed);
        } else {
            self.sequencer_ready_mask.fetch_and(!bit, Ordering::Relaxed);
        }
        if let Some(vt) = self.peer_vtable() {
            (vt.on_phase5_event)(vt.ctx, 0, u64::from(device_id.0), u64::from(ready), 0, 0);
        }
    }

    /// Returns `true` if `device_id`'s physical HIB/PLL sequencer readiness bit is currently set.
    ///
    /// # Arguments
    ///
    /// * `device_id` - Target logical TPU [`DeviceId`].
    #[must_use]
    pub fn is_device_sequencer_ready(&self, device_id: DeviceId) -> bool {
        let bit = 1_u64 << (device_id.0 & 63);
        (self.sequencer_ready_mask() & bit) != 0
    }

    /// Returns the 64-bit bitmask of logical devices whose HIB/PLL sequencer is ready.
    #[must_use]
    pub fn sequencer_ready_mask(&self) -> u64 {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 11];
            (vt.read_phase5_counters)(vt.ctx, &raw mut raw);
            return raw[0];
        }
        self.sequencer_ready_mask.load(Ordering::Relaxed)
    }

    /// Records polled optical ICI link-health telemetry (`IciLinkHealthFlags` bitmask, FEC symbol error delta, virtual-channel credit stall cycle delta,
    ///
    /// and live BFS bypass reroute count).
    ///
    /// # Arguments
    ///
    /// * `health_bits` - Latest combined `IciLinkHealthFlags` bitmask across active ICI ports.
    /// * `fec_errors_delta` - Newly observed FEC symbol error count to accumulate.
    /// * `credit_stalls_delta` - Newly observed virtual-channel credit stall cycles to accumulate.
    /// * `reroutes_delta` - Number of newly triggered BFS fault-bypass reroutes.
    pub fn record_ici_link_telemetry(
        &self,
        health_bits: u64,
        fec_errors_delta: u64,
        credit_stalls_delta: u64,
        reroutes_delta: u64,
    ) {
        self.ici_link_health_bits
            .store(health_bits, Ordering::Relaxed);
        self.ici_fec_symbol_errors
            .fetch_add(fec_errors_delta, Ordering::Relaxed);
        self.ici_credit_stall_cycles
            .fetch_add(credit_stalls_delta, Ordering::Relaxed);
        self.ici_bypass_reroutes
            .fetch_add(reroutes_delta, Ordering::Relaxed);
        if let Some(vt) = self.peer_vtable() {
            (vt.on_phase5_event)(
                vt.ctx,
                1,
                health_bits,
                fec_errors_delta,
                credit_stalls_delta,
                reroutes_delta,
            );
        }
    }

    /// Returns `(health_bits, fec_symbol_errors, credit_stall_cycles, bypass_reroutes)` optical ICI telemetry.
    #[must_use]
    pub fn ici_link_telemetry(&self) -> (u64, u64, u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 11];
            (vt.read_phase5_counters)(vt.ctx, &raw mut raw);
            return (raw[1], raw[2], raw[3], raw[4]);
        }
        (
            self.ici_link_health_bits.load(Ordering::Relaxed),
            self.ici_fec_symbol_errors.load(Ordering::Relaxed),
            self.ici_credit_stall_cycles.load(Ordering::Relaxed),
            self.ici_bypass_reroutes.load(Ordering::Relaxed),
        )
    }

    /// Records a physical or emulated `SparseCore` V2/V3 dispatch across `subcore_mask` (`SC0..SC3`).
    ///
    /// # Arguments
    ///
    /// * `subcore_mask` - Bitmask of active `SparseCore` subcores (`0x01..=0x0F` for `SC0..SC3`).
    /// * `cycles` - Retired `SparseCore` execution cycles.
    pub fn record_sparsecore_dispatch(&self, subcore_mask: u8, cycles: u64) {
        self.sparsecore_subcore_active_mask
            .store(u64::from(subcore_mask), Ordering::Relaxed);
        self.sparsecore_dispatches.fetch_add(1, Ordering::Relaxed);
        self.sparsecore_cycles
            .fetch_add(cycles.max(1), Ordering::Relaxed);
        if let Some(vt) = self.peer_vtable() {
            (vt.on_phase5_event)(vt.ctx, 2, u64::from(subcore_mask), cycles, 0, 0);
        }
    }

    /// Returns `(subcore_active_mask, sparsecore_dispatches, sparsecore_cycles)` telemetry.
    #[must_use]
    pub fn sparsecore_telemetry(&self) -> (u64, u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 11];
            (vt.read_phase5_counters)(vt.ctx, &raw mut raw);
            return (raw[5], raw[6], raw[7]);
        }
        (
            self.sparsecore_subcore_active_mask.load(Ordering::Relaxed),
            self.sparsecore_dispatches.load(Ordering::Relaxed),
            self.sparsecore_cycles.load(Ordering::Relaxed),
        )
    }

    /// Records a `TpuScheduleAutotuner` lookup or candidate evaluation sweep.
    ///
    /// # Arguments
    ///
    /// * `cache_hit` - `true` if `AutotuneCache` returned a `Blake3`-keyed cached schedule, `false` on miss.
    /// * `candidates_evaluated` - Number of candidate tile/pipeline schedules scored on this invocation.
    pub fn record_autotuner_event(&self, cache_hit: bool, candidates_evaluated: u64) {
        if cache_hit {
            self.autotuner_cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.autotuner_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        self.autotuner_candidates_evaluated
            .fetch_add(candidates_evaluated, Ordering::Relaxed);
        if let Some(vt) = self.peer_vtable() {
            (vt.on_phase5_event)(vt.ctx, 3, u64::from(cache_hit), candidates_evaluated, 0, 0);
        }
    }

    /// Returns `(cache_hits, cache_misses, candidates_evaluated)` autotuner telemetry.
    #[must_use]
    pub fn autotuner_telemetry(&self) -> (u64, u64, u64) {
        if let Some(vt) = self.peer_vtable() {
            let mut raw = [0_u64; 11];
            (vt.read_phase5_counters)(vt.ctx, &raw mut raw);
            return (raw[8], raw[9], raw[10]);
        }
        (
            self.autotuner_cache_hits.load(Ordering::Relaxed),
            self.autotuner_cache_misses.load(Ordering::Relaxed),
            self.autotuner_candidates_evaluated.load(Ordering::Relaxed),
        )
    }

    /// Captures an atomic [`Phase5TelemetrySnapshot`] (`88` bytes) across sequencer readiness, optical ICI link health, `SparseCore` subcore utilization,
    ///
    /// and `Blake3` autotuner counters.
    #[must_use]
    pub fn phase5_telemetry_snapshot(&self) -> Phase5TelemetrySnapshot {
        let seq_mask = self.sequencer_ready_mask();
        let (ici_flags, ici_fec, ici_stalls, ici_reroutes) = self.ici_link_telemetry();
        let (sc_mask, sc_dispatches, sc_cycles) = self.sparsecore_telemetry();
        let (auto_hits, auto_misses, auto_candidates) = self.autotuner_telemetry();
        Phase5TelemetrySnapshot {
            sequencer_ready_mask: seq_mask,
            ici_link_health_bits: ici_flags,
            ici_fec_symbol_errors: ici_fec,
            ici_credit_stall_cycles: ici_stalls,
            ici_bypass_reroutes: ici_reroutes,
            sparsecore_subcore_active_mask: sc_mask,
            sparsecore_dispatches: sc_dispatches,
            sparsecore_cycles: sc_cycles,
            autotuner_cache_hits: auto_hits,
            autotuner_cache_misses: auto_misses,
            autotuner_candidates_evaluated: auto_candidates,
        }
    }
}

/// `#[repr(C)]` `88`-byte Phase 5 runtime telemetry snapshot (`Phase5TelemetrySnapshot`).
///
/// Exposes hardware sequencer readiness, optical ICI link-health counters, `SparseCore` subcore
/// activity, and `TpuScheduleAutotuner` statistics across C11, C++20, and Python.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Phase5TelemetrySnapshot {
    /// 64-bit bitmask of logical TPU devices with completed HIB/PLL sequencer bring-up.
    pub sequencer_ready_mask: u64,
    /// Latest combined `IciLinkHealthFlags` bitmask across active optical ICI ports.
    pub ici_link_health_bits: u64,
    /// Cumulative optical ICI FEC corrected symbol error count.
    pub ici_fec_symbol_errors: u64,
    /// Cumulative optical ICI virtual-channel credit stall cycles.
    pub ici_credit_stall_cycles: u64,
    /// Cumulative live BFS fault-bypass optical ICI reroute count.
    pub ici_bypass_reroutes: u64,
    /// Bitmask of active `SparseCore` subcores (`0x01..=0x0F` for `SC0..SC3`).
    pub sparsecore_subcore_active_mask: u64,
    /// Cumulative `SparseCore` V2/V3 hardware stream dispatch count.
    pub sparsecore_dispatches: u64,
    /// Cumulative retired `SparseCore` execution cycles.
    pub sparsecore_cycles: u64,
    /// Cumulative `Blake3` schedule autotuner cache hit count.
    pub autotuner_cache_hits: u64,
    /// Cumulative `Blake3` schedule autotuner cache miss count.
    pub autotuner_cache_misses: u64,
    /// Cumulative candidate tile/pipeline schedules evaluated by `TpuScheduleAutotuner`.
    pub autotuner_candidates_evaluated: u64,
}

/// `#[repr(C)]` synchronization vtable unifying telemetry across `libtpu.so` and `libtpu._C`/`sdk.so`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExternalRuntimeSyncVtable {
    /// Opaque pointer to the target [`SharedTpuRuntimeState`].
    pub ctx: *const c_void,
    /// Records an HBM allocation on `(device_id, address, size_bytes, capacity_bytes)`.
    pub on_hbm_alloc: extern "C" fn(*const c_void, u32, u64, u64, u64),
    /// Records an HBM deallocation on `(device_id, address, fallback_bytes)`.
    pub on_hbm_dealloc: extern "C" fn(*const c_void, u32, u64, u64),
    /// Records a DMA transfer (`direction`: `0`=H2D, `1`=D2H, `2`=D2D).
    pub on_dma: extern "C" fn(*const c_void, u8, u64),
    /// Records a completed compilation (`module_ptr`, `module_len`, `elapsed_ns`).
    pub on_compile: unsafe extern "C" fn(*const c_void, *const u8, usize, u64),
    /// Records a completed kernel execution.
    pub on_execute:
        unsafe extern "C" fn(*const c_void, u32, u8, bool, *const u8, usize, u64, u64, u64, u64),
    /// Reads `[h2d, d2h, d2d, dma_ev, comp_cnt, comp_ns, exec_cnt, exec_cyc, exec_flops]`.
    pub read_counters: extern "C" fn(*const c_void, *mut [u64; 9]),
    /// Reads up to `max_rows` rows of `[dev_id, bytes_in_use, peak_bytes, cap_bytes, num_allocs]`.
    pub read_device_hbm_table: unsafe extern "C" fn(*const c_void, *mut [u64; 5], usize) -> usize,
    /// Forwards Phase 5 events (`kind`: `0`=sequencer, `1`=ici, `2`=sparsecore, `3`=autotuner).
    pub on_phase5_event: extern "C" fn(*const c_void, u8, u64, u64, u64, u64),
    /// Reads all 11 Phase 5 scalar counters into `*mut [u64; 11]`.
    pub read_phase5_counters: extern "C" fn(*const c_void, *mut [u64; 11]),
}

// SAFETY: `ExternalRuntimeSyncVtable` wraps a `'static` `SharedTpuRuntimeState` which is `Send + Sync`.
unsafe impl Send for ExternalRuntimeSyncVtable {}
// SAFETY: `ExternalRuntimeSyncVtable` wraps a `'static` `SharedTpuRuntimeState` which is `Send + Sync`.
unsafe impl Sync for ExternalRuntimeSyncVtable {}

/// C-ABI callback forwarding HBM allocations into `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `dev` - Logical device ID.
/// * `addr` - Device HBM address.
/// * `size` - Allocated byte size.
/// * `cap` - Total device HBM capacity in bytes.
pub(super) extern "C" fn sync_on_hbm_alloc(
    ctx: *const c_void,
    dev: u32,
    addr: u64,
    size: u64,
    cap: u64,
) {
    // SAFETY: `ctx` is initialized from a `'static` `&SharedTpuRuntimeState`.
    let st = unsafe { &*(ctx.cast::<SharedTpuRuntimeState>()) };
    st.record_hbm_alloc(DeviceId(dev), DeviceAddress(addr), size, cap);
}

/// C-ABI callback forwarding HBM deallocations into `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `dev` - Logical device ID.
/// * `addr` - Device HBM address.
/// * `fallback` - Fallback byte count.
pub(super) extern "C" fn sync_on_hbm_dealloc(
    ctx: *const c_void,
    dev: u32,
    addr: u64,
    fallback: u64,
) {
    // SAFETY: `ctx` is initialized from a `'static` `&SharedTpuRuntimeState`.
    let st = unsafe { &*(ctx.cast::<SharedTpuRuntimeState>()) };
    st.record_hbm_dealloc(DeviceId(dev), DeviceAddress(addr), fallback);
}

/// C-ABI callback forwarding DMA byte counters into `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `direction` - `0` for H2D, `1` for D2H, otherwise D2D.
/// * `bytes` - Transferred byte count.
pub(super) extern "C" fn sync_on_dma(ctx: *const c_void, direction: u8, bytes: u64) {
    // SAFETY: `ctx` is initialized from a `'static` `&SharedTpuRuntimeState`.
    let st = unsafe { &*(ctx.cast::<SharedTpuRuntimeState>()) };
    match direction {
        0 => st.record_dma_h2d(bytes),
        1 => st.record_dma_d2h(bytes),
        _ => st.record_dma_d2d(bytes),
    }
}

/// C-ABI callback forwarding compilation telemetry into `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `name_ptr` - UTF-8 module name pointer.
/// * `name_len` - Byte length of `name_ptr`.
/// * `elapsed_ns` - Compilation latency in nanoseconds.
///
/// # Safety
///
/// `name_ptr` must be valid for `name_len` bytes.
pub(super) unsafe extern "C" fn sync_on_compile(
    ctx: *const c_void,
    name_ptr: *const u8,
    name_len: usize,
    elapsed_ns: u64,
) {
    // SAFETY: Caller guarantees `ctx` and `(name_ptr, name_len)` are valid.
    let (st, bytes) = unsafe {
        (
            &*(ctx.cast::<SharedTpuRuntimeState>()),
            core::slice::from_raw_parts(name_ptr, name_len),
        )
    };
    let name = core::str::from_utf8(bytes).unwrap_or("module");
    st.record_compilation(name, elapsed_ns);
}

/// C-ABI callback forwarding kernel execution telemetry into `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `dev` - Logical device ID.
/// * `core` - Core index on chip.
/// * `has_sc` - Whether `SparseCore` bundles retired.
/// * `name_ptr` - UTF-8 program name pointer.
/// * `name_len` - Byte length of `name_ptr`.
/// * `bundles` - Retired VLIW bundles.
/// * `cycles` - Simulated/hardware cycles.
/// * `flops` - Retired FLOPs.
/// * `bytes` - HBM/VMEM bytes accessed.
///
/// # Safety
///
/// `name_ptr` must be valid for `name_len` bytes.
pub(super) unsafe extern "C" fn sync_on_execute(
    ctx: *const c_void,
    dev: u32,
    core: u8,
    has_sc: bool,
    name_ptr: *const u8,
    name_len: usize,
    bundles: u64,
    cycles: u64,
    flops: u64,
    bytes: u64,
) {
    // SAFETY: Caller guarantees `ctx` and `(name_ptr, name_len)` are valid.
    let (st, raw_name) = unsafe {
        (
            &*(ctx.cast::<SharedTpuRuntimeState>()),
            core::slice::from_raw_parts(name_ptr, name_len),
        )
    };
    let name = core::str::from_utf8(raw_name).unwrap_or("program");
    st.record_execution(
        DeviceId(dev),
        CoreIndex(core),
        has_sc,
        name,
        bundles,
        cycles,
        flops,
        bytes,
    );
}

/// C-ABI callback reading the 9 scalar telemetry counters from `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `out` - Output `[u64; 9]` array pointer.
pub(super) extern "C" fn sync_read_counters(ctx: *const c_void, out: *mut [u64; 9]) {
    // SAFETY: `ctx` and `out` are valid non-null pointers.
    let (st, dst) = unsafe { (&*(ctx.cast::<SharedTpuRuntimeState>()), &mut *out) };
    let (h2d, d2h, d2d, ev) = st.dma_counters();
    let (cc, cn) = st.compilation_counters();
    let (ec, ecyc, eflops) = st.execution_counters();
    *dst = [h2d, d2h, d2d, ev, cc, cn, ec, ecyc, eflops];
}

/// C-ABI callback reading per-device HBM snapshots from `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `out_rows` - Output buffer of `[u64; 5]` rows.
/// * `max_rows` - Capacity of `out_rows` in rows.
///
/// # Safety
///
/// `out_rows` must point to at least `max_rows` writable `[u64; 5]` elements.
pub(super) unsafe extern "C" fn sync_read_device_hbm_table(
    ctx: *const c_void,
    out_rows: *mut [u64; 5],
    max_rows: usize,
) -> usize {
    // SAFETY: Caller guarantees `ctx` and `(out_rows, max_rows)` are valid.
    let (st, slice) = unsafe {
        (
            &*(ctx.cast::<SharedTpuRuntimeState>()),
            core::slice::from_raw_parts_mut(out_rows, max_rows),
        )
    };
    let guard = st.devices_hbm.lock();
    let mut written = 0_usize;
    for (dst, (&dev_id, snap)) in slice.iter_mut().zip(guard.iter()) {
        *dst = [
            u64::from(dev_id.0),
            snap.bytes_in_use,
            snap.peak_bytes_in_use,
            snap.capacity_bytes,
            snap.num_allocs,
        ];
        written += 1;
    }
    drop(guard);
    written
}

/// C-ABI callback forwarding Phase 5 sequencer, optical ICI, `SparseCore`, and autotuner events.
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `kind` - Event discriminant (`0` = sequencer, `1` = ICI, `2` = `SparseCore`, `3` = autotuner).
/// * `a0` - Event argument 0.
/// * `a1` - Event argument 1.
/// * `a2` - Event argument 2.
/// * `a3` - Event argument 3.
pub(super) extern "C" fn sync_on_phase5_event(
    ctx: *const c_void,
    kind: u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) {
    // SAFETY: `ctx` is initialized from a `'static` `&SharedTpuRuntimeState`.
    let st = unsafe { &*(ctx.cast::<SharedTpuRuntimeState>()) };
    match kind {
        0 => st.record_sequencer_readiness(DeviceId(u32::try_from(a0).unwrap_or(0)), a1 != 0),
        1 => st.record_ici_link_telemetry(a0, a1, a2, a3),
        2 => st.record_sparsecore_dispatch(u8::try_from(a0 & 0xFF).unwrap_or(0), a1),
        _ => st.record_autotuner_event(a0 != 0, a1),
    }
}

/// C-ABI callback reading the 11 Phase 5 telemetry counters from `ctx`'s [`SharedTpuRuntimeState`].
///
/// # Arguments
///
/// * `ctx` - Pointer to target [`SharedTpuRuntimeState`].
/// * `out` - Output `[u64; 11]` array pointer.
pub(super) extern "C" fn sync_read_phase5_counters(ctx: *const c_void, out: *mut [u64; 11]) {
    // SAFETY: `ctx` and `out` are valid non-null pointers.
    let (st, dst) = unsafe { (&*(ctx.cast::<SharedTpuRuntimeState>()), &mut *out) };
    let seq = st.sequencer_ready_mask();
    let (ih, ifec, istall, irer) = st.ici_link_telemetry();
    let (scm, scd, scc) = st.sparsecore_telemetry();
    let (ah, am, ac) = st.autotuner_telemetry();
    *dst = [seq, ih, ifec, istall, irer, scm, scd, scc, ah, am, ac];
}

/// Builds an [`ExternalRuntimeSyncVtable`] targeting `state`.
///
/// # Arguments
///
/// * `state` - `'static` reference to the target [`SharedTpuRuntimeState`].
#[must_use]
pub const fn build_runtime_sync_vtable(
    state: &'static SharedTpuRuntimeState,
) -> ExternalRuntimeSyncVtable {
    ExternalRuntimeSyncVtable {
        ctx: core::ptr::from_ref(state).cast::<c_void>(),
        on_hbm_alloc: sync_on_hbm_alloc,
        on_hbm_dealloc: sync_on_hbm_dealloc,
        on_dma: sync_on_dma,
        on_compile: sync_on_compile,
        on_execute: sync_on_execute,
        read_counters: sync_read_counters,
        read_device_hbm_table: sync_read_device_hbm_table,
        on_phase5_event: sync_on_phase5_event,
        read_phase5_counters: sync_read_phase5_counters,
    }
}

/// Process-wide singleton [`SharedTpuRuntimeState`] shared across PJRT, HAL, Driver, SDK, and `PyO3`.
pub(super) static GLOBAL_SHARED_RUNTIME_STATE: OnceLock<Arc<SharedTpuRuntimeState>> =
    OnceLock::new();

/// Process-wide singleton [`ExternalRuntimeSyncVtable`] for [`global_shared_runtime_state`].
pub(super) static GLOBAL_RUNTIME_SYNC_VTABLE: OnceLock<ExternalRuntimeSyncVtable> = OnceLock::new();

/// Returns a reference to the process-wide [`Arc<SharedTpuRuntimeState>`].
#[must_use]
pub fn global_shared_runtime_state() -> &'static Arc<SharedTpuRuntimeState> {
    GLOBAL_SHARED_RUNTIME_STATE.get_or_init(|| Arc::new(SharedTpuRuntimeState::new()))
}

/// Returns a `'static` pointer to the [`ExternalRuntimeSyncVtable`] for [`global_shared_runtime_state`].
#[must_use]
pub fn global_runtime_sync_vtable() -> &'static ExternalRuntimeSyncVtable {
    GLOBAL_RUNTIME_SYNC_VTABLE
        .get_or_init(|| build_runtime_sync_vtable(global_shared_runtime_state().as_ref()))
}

pub use libtpu_hal::parallel_hash::{
    DEFAULT_PARALLEL_MLIR_HASH_CHUNK_BYTES, PARALLEL_MLIR_HASH_THRESHOLD_BYTES,
    compute_parallel_blake3_subtree_digest,
};

/// Validates textual MLIR `{-# dialect_resources: { ... } #-}` `asm_resource_blob` hex offsets.
///
/// Returns the number of validated hex resource blobs before streaming parameter ingestion.
///
/// # Arguments
///
/// * `code` - Raw textual MLIR byte slice.
///
/// # Errors
///
/// Returns [`LibTpuError::StreamingMlirParameterIngestError`] if a `{-# ... #-}` trailer is unclosed
/// or any `"0x..."` `asm_resource_blob` has an unclosed quote, `< 4`-byte alignment header, odd hex
/// nibble count, or non-hexadecimal byte.
pub fn validate_streaming_mlir_asm_resource_offsets(code: &[u8]) -> LibTpuResult<usize> {
    let Some(open_rel) = code.windows(3).position(|w| w == b"{-#") else {
        return Ok(0);
    };
    let after_open = code.get(open_rel + 3..).unwrap_or(&[]);
    let Some(close_rel) = after_open.windows(3).position(|w| w == b"#-}") else {
        return Err(LibTpuError::streaming_mlir_parameter_ingest_error(
            String::from("dialect_resources"),
            0,
            open_rel,
            code.len(),
            String::from("Unclosed MLIR {-# dialect_resources #-} resource trailer"),
        ));
    };
    let trailer = after_open.get(..close_rel).unwrap_or(&[]);
    let trailer_base = open_rel + 3;
    let mut pos = 0_usize;
    let mut blob_count = 0_usize;
    while pos < trailer.len() {
        let rest = trailer.get(pos..).unwrap_or(&[]);
        let Some(q_rel) = rest.windows(3).position(|w| w == b"\"0x" || w == b"\"0X") else {
            break;
        };
        let quote_pos = pos + q_rel;
        let prefix = trailer.get(..quote_pos).unwrap_or(&[]);
        let res_name = extract_preceding_resource_key(prefix, blob_count);
        let hex_start = quote_pos + 3;
        let hex_tail = trailer.get(hex_start..).unwrap_or(&[]);
        let Some(end_q_rel) = hex_tail.iter().position(|&b| b == b'"') else {
            let chunk_u32 = u32::try_from(blob_count).unwrap_or(u32::MAX);
            return Err(LibTpuError::streaming_mlir_parameter_ingest_error(
                res_name,
                chunk_u32,
                trailer_base + quote_pos,
                code.len(),
                String::from("Unclosed asm_resource_blob hex literal quote in dialect_resources"),
            ));
        };
        let hex_slice = hex_tail.get(..end_q_rel).unwrap_or(&[]);
        let chunk_u32 = u32::try_from(blob_count).unwrap_or(u32::MAX);
        if hex_slice.len() < 8 {
            return Err(LibTpuError::streaming_mlir_parameter_ingest_error(
                res_name,
                chunk_u32,
                trailer_base + hex_start,
                hex_slice.len() / 2,
                String::from(
                    "Truncated asm_resource_blob (< 4-byte alignment prefix) in dialect_resources",
                ),
            ));
        }
        if hex_slice.len() % 2 != 0 {
            return Err(LibTpuError::streaming_mlir_parameter_ingest_error(
                res_name,
                chunk_u32,
                trailer_base + hex_start + hex_slice.len(),
                hex_slice.len() / 2,
                String::from("Odd nibble count in asm_resource_blob hex payload"),
            ));
        }
        if let Some(bad_idx) = hex_slice.iter().position(|b| !b.is_ascii_hexdigit()) {
            return Err(LibTpuError::streaming_mlir_parameter_ingest_error(
                res_name,
                chunk_u32,
                trailer_base + hex_start + bad_idx,
                hex_slice.len() / 2,
                format!(
                    "Invalid hexadecimal byte 0x{:02X} in asm_resource_blob stream",
                    hex_slice.get(bad_idx).copied().unwrap_or(0)
                ),
            ));
        }
        blob_count += 1;
        pos = hex_start + end_q_rel + 1;
    }
    Ok(blob_count)
}

/// Extracts the nearest preceding `key:` resource identifier before a `"0x..."` literal in `prefix`.
///
/// # Arguments
///
/// * `prefix` - Trailer slice preceding the opening quote of `"0x..."`.
/// * `fallback_idx` - Zero-based resource index used when no identifier precedes `:`.
pub(super) fn extract_preceding_resource_key(prefix: &[u8], fallback_idx: usize) -> String {
    let trimmed = prefix
        .iter()
        .rposition(|b| !b.is_ascii_whitespace() && *b != b':')
        .and_then(|end| {
            let head = prefix.get(..=end)?;
            let start = head
                .iter()
                .rposition(|b| !b.is_ascii_alphanumeric() && *b != b'_' && *b != b'.')
                .map_or(0, |p| p + 1);
            std::str::from_utf8(head.get(start..)?).ok()
        })
        .filter(|s| !s.is_empty());
    trimmed.map_or_else(|| format!("resource_{fallback_idx}"), String::from)
}
