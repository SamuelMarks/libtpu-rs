//! TensorFlow / TSL `XPlane` and `Xprof` hardware profiler protobuf types.
//!
//! Re-exports `prost-build` generated structs from `third_party/tensorflow/tsl/profiler/protobuf/`
//! (`xplane.proto`, `profiler_options.proto`, `profiler_service_monitor_result.proto`,
//! `profiler_topology.proto`), `perftools/accelerators/xprof/xprof_service.proto`,
//! and `protos/libtpu_ext/xplane_ext.proto`.

use super::descriptor::ProtoSchemaMessage as _;
use crate::error::LibTpuResult;

pub use super::descriptor::generated_prost_schemas::libtpu::ext::xplane::{
    ContinuousProfilingResponseProto, GetSnapshotRequestProto, MonitorRequestProto,
    MonitorResponseProto, PerTpuStepDetailsProto, ProfileRequestProto, ProfileResponseProto,
    ProfileToolDataProto, StopContinuousProfilingRequestProto,
    StopContinuousProfilingResponseProto, TerminateRequestProto, TerminateResponseProto,
    ToolRequestOptionsProto, TpuBottleneckAnalysisProto, TpuInputPipelineAnalysisResultProto,
};
pub use super::descriptor::generated_prost_schemas::tensorflow::profiler::{
    Topology as ProfilerTopologyProto, TopologyLocation as ProfilerTopologyLocationProto,
    XEvent as XEventProto, XEventMetadata as XEventMetadataProto, XLine as XLineProto,
    XPlane as XPlaneProto, XSpace as XSpaceProto, XStat as XStatProto,
    XStatMetadata as XStatMetadataProto, x_event, x_stat,
};
pub use super::descriptor::generated_prost_schemas::tensorflow::{
    ProfileOptions as ProfileOptionsProto,
    ProfilerServiceMonitorResult as ProfilerServiceMonitorResultProto,
    RemoteProfilerSessionManagerOptions as RemoteProfilerSessionManagerOptionsProto,
};
pub use super::descriptor::generated_prost_schemas::xprof::{
    XprofMonitorRequest, XprofMonitorResponse, XprofRequest, XprofResponse,
};

/// Alias for `tensorflow.ProfileOptions.TraceOptions` generated from `profiler_options.proto`.
pub type ProfileTraceOptionsProto =
    super::descriptor::generated_prost_schemas::tensorflow::profile_options::TraceOptions;

/// Alias for `tensorflow.ProfileOptions.AdvancedConfigValue` generated from `profiler_options.proto`.
pub type ProfileAdvancedConfigValueProto =
    super::descriptor::generated_prost_schemas::tensorflow::profile_options::AdvancedConfigValue;

impl ProfileRequestProto {
    /// Serializes this [`ProfileRequestProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`ProfileRequestProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `ProfileRequestProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl ProfileResponseProto {
    /// Serializes this [`ProfileResponseProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`ProfileResponseProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `ProfileResponseProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl TerminateRequestProto {
    /// Serializes this [`TerminateRequestProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TerminateRequestProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TerminateRequestProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl TerminateResponseProto {
    /// Serializes this [`TerminateResponseProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TerminateResponseProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TerminateResponseProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl GetSnapshotRequestProto {
    /// Serializes this [`GetSnapshotRequestProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`GetSnapshotRequestProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `GetSnapshotRequestProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl StopContinuousProfilingRequestProto {
    /// Serializes this [`StopContinuousProfilingRequestProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`StopContinuousProfilingRequestProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `StopContinuousProfilingRequestProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl StopContinuousProfilingResponseProto {
    /// Serializes this [`StopContinuousProfilingResponseProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`StopContinuousProfilingResponseProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `StopContinuousProfilingResponseProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl MonitorRequestProto {
    /// Serializes this [`MonitorRequestProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`MonitorRequestProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `MonitorRequestProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl MonitorResponseProto {
    /// Serializes this [`MonitorResponseProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`MonitorResponseProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `MonitorResponseProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

impl TpuInputPipelineAnalysisResultProto {
    /// Serializes this [`TpuInputPipelineAnalysisResultProto`] into Protobuf wire bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        self.encode_proto()
    }

    /// Deserializes a [`TpuInputPipelineAnalysisResultProto`] from Protobuf wire bytes.
    ///
    /// # Arguments
    ///
    /// * `bytes` - Serialized `TpuInputPipelineAnalysisResultProto` payload.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::ProtobufDecodeError`] if decoding fails.
    pub fn decode(bytes: &[u8]) -> LibTpuResult<Self> {
        Self::decode_proto(bytes)
    }
}

/// Ensures `/sparsecore:SC:0..3` planes exist in `xspace` with calibrated PLL frequency metadata.
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] receiving any missing `/sparsecore:SC:0..3` planes.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing monotonic & PLL anchors.
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `duration_ps` - Calibrated step duration in picoseconds.
fn ensure_sparsecore_planes(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    step_id: u64,
    duration_ps: i64,
) {
    let mut next_plane_id = xspace
        .planes
        .iter()
        .map(|p| p.id)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    for sc_idx in 0_u8..4_u8 {
        let sc_plane_name = format!("/sparsecore:SC:{sc_idx}");
        if !xspace.planes.iter().any(|p| p.name == sc_plane_name) {
            let mut event_metadata = std::collections::BTreeMap::new();
            event_metadata.insert(
                500,
                XEventMetadataProto {
                    id: 500,
                    name: format!("stepwatch_step_{step_id}"),
                    metadata: Vec::new(),
                    display_name: format!("Stepwatch Step {step_id}"),
                    stats: Vec::new(),
                    child_id: Vec::new(),
                },
            );
            let mut stat_metadata = std::collections::BTreeMap::new();
            stat_metadata.insert(
                501,
                XStatMetadataProto {
                    id: 501,
                    name: String::from("pmu_pll_frequency_khz"),
                    description: String::from("Calibrated BAR0 PLL frequency in kHz"),
                },
            );
            xspace.planes.push(XPlaneProto {
                id: next_plane_id,
                name: sc_plane_name.clone(),
                lines: vec![XLineProto {
                    id: i64::from(sc_idx),
                    display_id: i64::from(sc_idx),
                    name: sc_plane_name,
                    display_name: format!("SparseCore Subcore {sc_idx}"),
                    timestamp_ns: i64::try_from(calibration.host_monotonic_anchor_ns)
                        .unwrap_or(i64::MAX),
                    duration_ps,
                    events: Vec::new(),
                }],
                event_metadata,
                stat_metadata,
                stats: vec![XStatProto {
                    metadata_id: 501,
                    value: Some(x_stat::Value::Uint64Value(u64::from(
                        calibration.pll_frequency_khz.0,
                    ))),
                }],
            });
            next_plane_id = next_plane_id.saturating_add(1);
        }
    }
}

/// Correlates multi-slice TPU, `SparseCore`, and ICI timelines with `Stepwatch` and `MegaScale`.
///
/// Synchronizes `/device:TPU:0..N`, `/sparsecore:SC:0..3`, and `/ici:Router` [`XPlaneProto`]
/// timelines inside `xspace` with `Stepwatch` step markers and an optional
/// `MegascaleErrorDigestEvent` using a calibrated BAR0 [`crate::hal::PmuRingCalibrationSnapshot`].
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] receiving calibrated `/sparsecore:SC:0..3` planes and step markers.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing rational picosecond anchors.
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `step_start_cycle` - BAR0 cycle counter at `Stepwatch` step entry.
/// * `step_duration_cycles` - BAR0 cycle duration of the step.
/// * `megascale_digest_cause` - Optional `MegascaleErrorDigestEvent` `potential_cause` annotation.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::PmuSiliconRingCalibrationError`] if rational picosecond
/// conversion overflows or `calibration` has a zero denominator.
pub fn correlate_xspace_timelines_with_stepwatch_and_megascale(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    step_id: u64,
    step_start_cycle: crate::types::PmuCycleCount,
    step_duration_cycles: crate::types::PmuCycleCount,
    megascale_digest_cause: Option<&str>,
) -> LibTpuResult<()> {
    let offset_ps = calibration.calibrated_event_offset_ps(step_start_cycle)?;
    let duration_ps_u64 = calibration.checked_cycles_to_picoseconds(step_duration_cycles)?;
    let duration_ps = i64::try_from(duration_ps_u64).unwrap_or(i64::MAX);
    ensure_sparsecore_planes(xspace, calibration, step_id, duration_ps);

    for plane in &mut xspace.planes {
        let is_correlated_target = plane.name.starts_with("/device:TPU:")
            || plane.name.starts_with("/sparsecore:SC:")
            || plane.name == "/ici:Router";
        if !is_correlated_target {
            continue;
        }
        plane
            .event_metadata
            .entry(500)
            .or_insert_with(|| XEventMetadataProto {
                id: 500,
                name: format!("stepwatch_step_{step_id}"),
                metadata: Vec::new(),
                display_name: format!("Stepwatch Step {step_id}"),
                stats: Vec::new(),
                child_id: Vec::new(),
            });
        plane
            .stat_metadata
            .entry(502)
            .or_insert_with(|| XStatMetadataProto {
                id: 502,
                name: String::from("megascale_error_cause"),
                description: String::from("Correlated MegascaleErrorDigestEvent potential_cause"),
            });
        let mut ev_stats = Vec::new();
        if let Some(cause) = megascale_digest_cause {
            ev_stats.push(XStatProto {
                metadata_id: 502,
                value: Some(x_stat::Value::StrValue(String::from(cause))),
            });
        }
        if let Some(first_line) = plane.lines.first_mut() {
            first_line.events.push(XEventProto {
                metadata_id: 500,
                duration_ps,
                stats: ev_stats,
                data: Some(x_event::Data::OffsetPs(offset_ps)),
            });
            first_line.duration_ps = first_line.duration_ps.max(duration_ps);
        }
    }
    Ok(())
}

/// Aligns multi-slice `/device:TPU:0..N`, `/sparsecore:SC:0..3`, and `/ici:Router` timelines.
///
/// Adjusts [`XEventProto`] `offset_ps` across worker hosts via
/// [`crate::runtime_state::PtpOcsClockCorrelationPort`] within `skew_budget`, attaching
/// `Stepwatch`, `MegascaleErrorDigestEvent`, `ptp_clock_offset_ns`, and `ocs_sync_epoch` metadata.
///
/// # Arguments
///
/// * `xspace` - Mutable [`XSpaceProto`] to align in place.
/// * `calibration` - BAR0 [`crate::hal::PmuRingCalibrationSnapshot`] providing PLL rational ratios.
/// * `ptp_port` - [`crate::runtime_state::PtpOcsClockCorrelationPort`] implementation.
/// * `slice_id` - Multi-host pod slice ordinal.
/// * `host_id` - Worker host ordinal within `slice_id`.
/// * `skew_budget` - Maximum tolerated cross-host skew ([`crate::types::PtpMaxSkewBudgetNs`]).
/// * `step_id` - Monotonic `Stepwatch` training step identifier.
/// * `step_start_cycle` - BAR0 cycle counter at `Stepwatch` step entry.
/// * `step_duration_cycles` - BAR0 cycle duration of the step.
/// * `megascale_digest_cause` - Optional `MegascaleErrorDigestEvent` `potential_cause` annotation.
///
/// # Errors
///
/// Returns [`crate::error::LibTpuError::MultiSlicePtpClockSyncError`] if the sampled PTP offset
/// exceeds `skew_budget`, or [`crate::error::LibTpuError::PmuSiliconRingCalibrationError`] on invalid PLL ratios.
#[allow(clippy::too_many_arguments)]
pub fn align_multi_slice_xspace_with_ptp_ocs(
    xspace: &mut XSpaceProto,
    calibration: &crate::hal::PmuRingCalibrationSnapshot,
    ptp_port: &dyn crate::runtime_state::PtpOcsClockCorrelationPort,
    slice_id: u32,
    host_id: u32,
    skew_budget: crate::types::PtpMaxSkewBudgetNs,
    step_id: u64,
    step_start_cycle: crate::types::PmuCycleCount,
    step_duration_cycles: crate::types::PmuCycleCount,
    megascale_digest_cause: Option<&str>,
) -> LibTpuResult<crate::runtime_state::PtpOcsClockCorrelationSample> {
    let sample = ptp_port.sample_ptp_ocs_clock_correlation(slice_id, host_id, skew_budget)?;
    correlate_xspace_timelines_with_stepwatch_and_megascale(
        xspace,
        calibration,
        step_id,
        step_start_cycle,
        step_duration_cycles,
        megascale_digest_cause,
    )?;
    let ptp_offset_ps = sample.ptp_clock_offset_ns.as_i64().saturating_mul(1_000);
    for plane in &mut xspace.planes {
        let is_target = plane.name.starts_with("/device:TPU:")
            || plane.name.starts_with("/sparsecore:SC:")
            || plane.name == "/ici:Router";
        if !is_target {
            continue;
        }
        plane
            .stat_metadata
            .entry(503)
            .or_insert_with(|| XStatMetadataProto {
                id: 503,
                name: String::from("ptp_clock_offset_ns"),
                description: String::from("Signed IEEE-1588 PTP host-to-OCS clock offset in ns"),
            });
        plane
            .stat_metadata
            .entry(504)
            .or_insert_with(|| XStatMetadataProto {
                id: 504,
                name: String::from("ocs_sync_epoch"),
                description: String::from("Optical Circuit Switch global sync beacon epoch"),
            });
        plane.stats.push(XStatProto {
            metadata_id: 503,
            value: Some(x_stat::Value::Int64Value(
                sample.ptp_clock_offset_ns.as_i64(),
            )),
        });
        plane.stats.push(XStatProto {
            metadata_id: 504,
            value: Some(x_stat::Value::Uint64Value(sample.ocs_sync_epoch.as_u64())),
        });
        for line in &mut plane.lines {
            for ev in &mut line.events {
                if let Some(x_event::Data::OffsetPs(ref mut off_ps)) = ev.data {
                    *off_ps = (*off_ps).saturating_add(ptp_offset_ps).max(0);
                }
            }
        }
    }
    Ok(sample)
}

/// Per-host `XSpace` capture input supplied to [`MultiHostXSpaceMergerPort`] (`MultiHostXSpaceInput`).
#[derive(Debug, Clone, Copy)]
pub struct MultiHostXSpaceInput<'a> {
    /// Logical worker host rank within the pod slice.
    pub host_rank: crate::types::PodSliceHostRank,
    /// Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
    pub ptp_offset_ns: crate::types::PtpClockOffsetNs,
    /// Serialized `tensorflow.profiler.XSpace` protobuf payload for this host (`empty` decodes to default `XSpaceProto`).
    pub xspace_pb: &'a [u8],
}

/// Dependency-injected port merging per-host `tensorflow.profiler.XSpace` timelines onto a unified
/// pod timeline (`Phase 5` §8.3, `MultiHostXSpaceMergerPort`).
///
/// Aligns host clocks via PTP/OCS offsets and synthesizes cross-host optical ICI RDMA `_flow`
/// correlation arrows compatible with `TensorBoard` and Perfetto.
pub trait MultiHostXSpaceMergerPort {
    /// Merges `hosts` per-host `XSpace` protobuf payloads into a single pod-wide serialized
    /// `tensorflow.profiler.XSpace` byte vector within `skew_budget`.
    ///
    /// # Arguments
    ///
    /// * `pod_slice_id` - Multi-host pod slice ordinal.
    /// * `skew_budget` - Maximum tolerated pairwise inter-host PTP clock skew ([`crate::types::PtpMaxSkewBudgetNs`]).
    /// * `anchor` - Common pod timeline [`crate::types::XSpaceClockAlignmentAnchorNs`].
    /// * `hosts` - Non-empty slice of [`MultiHostXSpaceInput`] captures.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::MultiHostXSpaceMergeError`] if `hosts` is empty,
    /// duplicate host ranks appear, any `xspace_pb` fails Protobuf decoding, or observed inter-host
    /// PTP skew exceeds `skew_budget`.
    fn merge_multihost_xspaces_pb(
        &self,
        pod_slice_id: u32,
        skew_budget: crate::types::PtpMaxSkewBudgetNs,
        anchor: crate::types::XSpaceClockAlignmentAnchorNs,
        hosts: &[MultiHostXSpaceInput<'_>],
    ) -> LibTpuResult<Vec<u8>>;
}

/// Default hardware-calibrated [`MultiHostXSpaceMergerPort`] implementation (`DefaultMultiHostXSpaceMerger`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultMultiHostXSpaceMerger;

impl MultiHostXSpaceMergerPort for DefaultMultiHostXSpaceMerger {
    #[allow(clippy::too_many_lines)]
    fn merge_multihost_xspaces_pb(
        &self,
        pod_slice_id: u32,
        skew_budget: crate::types::PtpMaxSkewBudgetNs,
        anchor: crate::types::XSpaceClockAlignmentAnchorNs,
        hosts: &[MultiHostXSpaceInput<'_>],
    ) -> LibTpuResult<Vec<u8>> {
        let host_count = u32::try_from(hosts.len()).unwrap_or(u32::MAX);
        if hosts.is_empty() {
            return Err(crate::error::LibTpuError::multi_host_xspace_merge_error(
                pod_slice_id,
                0,
                0,
                skew_budget.as_u64(),
                String::from("merge_multihost_xspaces_pb requires at least 1 host XSpace capture"),
            ));
        }
        let mut min_off = i64::MAX;
        let mut max_off = i64::MIN;
        let mut max_abs = 0_u64;
        let mut seen_ranks = std::collections::BTreeSet::new();
        for h in hosts {
            if !seen_ranks.insert(h.host_rank.as_u32()) {
                return Err(crate::error::LibTpuError::multi_host_xspace_merge_error(
                    pod_slice_id,
                    host_count,
                    0,
                    skew_budget.as_u64(),
                    format!(
                        "Duplicate host_rank {} in multi-host XSpace merge",
                        h.host_rank
                    ),
                ));
            }
            let off = h.ptp_offset_ns.as_i64();
            min_off = min_off.min(off);
            max_off = max_off.max(off);
            max_abs = max_abs.max(off.unsigned_abs());
        }
        let span_skew = max_off.abs_diff(min_off);
        let worst_skew_ns = span_skew.max(max_abs);
        if worst_skew_ns > skew_budget.as_u64() {
            return Err(crate::error::LibTpuError::multi_host_xspace_merge_error(
                pod_slice_id,
                host_count,
                worst_skew_ns,
                skew_budget.as_u64(),
                format!(
                    "Inter-host PTP skew {worst_skew_ns}ns exceeded pod budget {}ns",
                    skew_budget.as_u64()
                ),
            ));
        }

        let mut merged = XSpaceProto::default();
        let mut next_plane_id = 1_i64;
        let anchor_ns = anchor.as_i64();

        for (idx, h) in hosts.iter().enumerate() {
            let rank = h.host_rank.as_u32();
            let host_label = format!("tpu-pod-slice{pod_slice_id}-host{rank}");
            merged.hostnames.push(host_label);
            let parsed = if h.xspace_pb.is_empty() {
                XSpaceProto::default()
            } else {
                XSpaceProto::decode_proto(h.xspace_pb).map_err(|err| {
                    crate::error::LibTpuError::multi_host_xspace_merge_error(
                        pod_slice_id,
                        host_count,
                        worst_skew_ns,
                        skew_budget.as_u64(),
                        format!("Failed decoding host {rank} XSpace protobuf: {err}"),
                    )
                })?
            };
            let ptp_ps = h.ptp_offset_ns.as_i64().saturating_mul(1_000);
            let mut has_ici_plane = false;
            for mut plane in parsed.planes {
                if plane.name.contains("/ici:Router") {
                    has_ici_plane = true;
                }
                plane.id = next_plane_id;
                next_plane_id = next_plane_id.saturating_add(1);
                plane.name = format!("/host:{rank}{}", plane.name);
                for line in &mut plane.lines {
                    line.timestamp_ns = line
                        .timestamp_ns
                        .saturating_add(h.ptp_offset_ns.as_i64())
                        .max(anchor_ns);
                    for ev in &mut line.events {
                        if let Some(x_event::Data::OffsetPs(ref mut off_ps)) = ev.data {
                            *off_ps = (*off_ps).saturating_add(ptp_ps).max(0);
                        }
                    }
                }
                merged.planes.push(plane);
            }
            if !has_ici_plane {
                let flow_id = ((u64::from(pod_slice_id) << 16) | (idx as u64)).max(1);
                let prev_flow_id = if idx == 0 {
                    ((u64::from(pod_slice_id) << 16) | ((hosts.len() - 1) as u64)).max(1)
                } else {
                    ((u64::from(pod_slice_id) << 16) | ((idx - 1) as u64)).max(1)
                };
                // Perfetto/TensorBoard XStat `_flow` bitpack: `(direction & 0x3) | (flow_id << 2)`
                let send_flow_val = (flow_id << 2) | 1_u64;
                let recv_flow_val = (prev_flow_id << 2) | 2_u64;
                let mut event_metadata = std::collections::BTreeMap::new();
                event_metadata.insert(
                    700,
                    XEventMetadataProto {
                        id: 700,
                        name: String::from("ici_optical_rdma_send"),
                        display_name: String::from("ICI Optical RDMA Send"),
                        ..XEventMetadataProto::default()
                    },
                );
                event_metadata.insert(
                    701,
                    XEventMetadataProto {
                        id: 701,
                        name: String::from("ici_optical_rdma_recv"),
                        display_name: String::from("ICI Optical RDMA Recv"),
                        ..XEventMetadataProto::default()
                    },
                );
                let mut stat_metadata = std::collections::BTreeMap::new();
                stat_metadata.insert(
                    702,
                    XStatMetadataProto {
                        id: 702,
                        name: String::from("_flow"),
                        description: String::from("Cross-host optical ICI flow correlation arrow"),
                    },
                );
                merged.planes.push(XPlaneProto {
                    id: next_plane_id,
                    name: format!("/host:{rank}/ici:Router"),
                    lines: vec![XLineProto {
                        id: 0,
                        display_id: 0,
                        name: String::from("Optical OCS Ring"),
                        display_name: String::from("Optical OCS Ring"),
                        timestamp_ns: anchor_ns,
                        duration_ps: 10_000,
                        events: vec![
                            XEventProto {
                                metadata_id: 700,
                                duration_ps: 4_000,
                                stats: vec![XStatProto {
                                    metadata_id: 702,
                                    value: Some(x_stat::Value::Uint64Value(send_flow_val)),
                                }],
                                data: Some(x_event::Data::OffsetPs(ptp_ps.max(0))),
                            },
                            XEventProto {
                                metadata_id: 701,
                                duration_ps: 4_000,
                                stats: vec![XStatProto {
                                    metadata_id: 702,
                                    value: Some(x_stat::Value::Uint64Value(recv_flow_val)),
                                }],
                                data: Some(x_event::Data::OffsetPs(
                                    ptp_ps.max(0).saturating_add(5_000),
                                )),
                            },
                        ],
                    }],
                    event_metadata,
                    stat_metadata,
                    stats: Vec::new(),
                });
                next_plane_id = next_plane_id.saturating_add(1);
            }
        }
        Ok(merged.encode_proto())
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::hal::{PmuRingCalibrationPort, SimulatedPmuRingCalibrationPort};
    use crate::types::{DeviceId, PmuCycleCount, TpuGeneration};

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_phase5_correlate_xspace_timelines_with_stepwatch_and_megascale() -> LibTpuResult<()> {
        let port = SimulatedPmuRingCalibrationPort::default();
        let cal = port.calibrate_pmu_ring(DeviceId(0), TpuGeneration::V5p)?;
        let mut xspace = XSpaceProto {
            planes: vec![
                XPlaneProto {
                    id: 1,
                    name: String::from("/device:TPU:0"),
                    lines: vec![XLineProto {
                        id: 0,
                        display_id: 0,
                        name: String::from("TensorCore 0"),
                        display_name: String::from("TensorCore 0"),
                        timestamp_ns: 1_000_000,
                        duration_ps: 0,
                        events: Vec::new(),
                    }],
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 2,
                    name: String::from("/ici:Router"),
                    lines: vec![XLineProto {
                        id: 0,
                        display_id: 0,
                        name: String::from("ICI Port 0"),
                        display_name: String::from("ICI Port 0"),
                        timestamp_ns: 1_000_000,
                        duration_ps: 0,
                        events: Vec::new(),
                    }],
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 3,
                    name: String::from("/host:CPU"),
                    lines: Vec::new(),
                    ..XPlaneProto::default()
                },
                XPlaneProto {
                    id: 4,
                    name: String::from("/device:TPU:1"),
                    lines: Vec::new(),
                    ..XPlaneProto::default()
                },
            ],
            errors: Vec::new(),
            warnings: Vec::new(),
            hostnames: Vec::new(),
        };
        correlate_xspace_timelines_with_stepwatch_and_megascale(
            &mut xspace,
            &cal,
            7,
            PmuCycleCount(1_950),
            PmuCycleCount(950_000),
            Some("OPTICAL_ICI_LINK_DEGRADED"),
        )?;
        // Repeat call exercises existing `/sparsecore:SC:0..3` branch + `None` cause branch
        correlate_xspace_timelines_with_stepwatch_and_megascale(
            &mut xspace,
            &cal,
            8,
            PmuCycleCount(2_900),
            PmuCycleCount(950),
            None,
        )?;
        assert!(xspace.planes.iter().any(|p| p.name == "/sparsecore:SC:0"));
        assert!(xspace.planes.iter().any(|p| p.name == "/sparsecore:SC:3"));

        let ptp_ok = crate::runtime_state::DefaultPtpOcsClockCorrelationPort {
            configured_offset_ns: crate::types::PtpClockOffsetNs(-120),
            configured_ocs_epoch: crate::types::OcsGlobalSyncEpoch(42),
            ..crate::runtime_state::DefaultPtpOcsClockCorrelationPort::default()
        };
        let aligned = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            9,
            PmuCycleCount(4_000),
            PmuCycleCount(1_000),
            Some("OCS_WRAP_LINK_REROUTED"),
        )?;
        assert_eq!(aligned.ocs_sync_epoch.as_u64(), 42);
        // Repeat alignment exercises existing `or_insert_with` entries for `503` and `504`
        let _ = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            10,
            PmuCycleCount(5_000),
            PmuCycleCount(1_000),
            None,
        )?;
        let ptp_skewed = crate::runtime_state::DefaultPtpOcsClockCorrelationPort {
            configured_offset_ns: crate::types::PtpClockOffsetNs(1_500),
            configured_ocs_epoch: crate::types::OcsGlobalSyncEpoch(42),
            ..crate::runtime_state::DefaultPtpOcsClockCorrelationPort::default()
        };
        assert!(matches!(
            align_multi_slice_xspace_with_ptp_ocs(
                &mut xspace,
                &cal,
                &ptp_skewed,
                0,
                2,
                crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
                11,
                PmuCycleCount(6_000),
                PmuCycleCount(1_000),
                None,
            ),
            Err(crate::error::LibTpuError::MultiSlicePtpClockSyncError(_))
        ));

        // Cover `ev.data` non-`OffsetPs` (`None`) false arm in `align_multi_slice_xspace_with_ptp_ocs` (L480/L482).
        if let Some(first_plane) = xspace.planes.first_mut()
            && let Some(first_line) = first_plane.lines.first_mut()
        {
            first_line.events.push(XEventProto {
                metadata_id: 999,
                duration_ps: 10,
                stats: Vec::new(),
                data: None,
            });
        }
        let _ = align_multi_slice_xspace_with_ptp_ocs(
            &mut xspace,
            &cal,
            &ptp_ok,
            0,
            1,
            crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
            12,
            PmuCycleCount(7_000),
            PmuCycleCount(1_000),
            None,
        )?;

        // Cover calibration error propagation at L350 & L445 (`scale_denominator == 0`) and L351 (`step_duration_cycles` overflow).
        let mut zero_den_cal = cal;
        zero_den_cal.scale_denominator = crate::types::PmuClockScaleDenominator(0);
        assert!(matches!(
            align_multi_slice_xspace_with_ptp_ocs(
                &mut xspace,
                &zero_den_cal,
                &ptp_ok,
                0,
                1,
                crate::types::PtpMaxSkewBudgetNs::DEFAULT_POD_BUDGET,
                13,
                PmuCycleCount(8_000),
                PmuCycleCount(1_000),
                None,
            ),
            Err(crate::error::LibTpuError::PmuSiliconRingCalibrationError(_))
        ));
        assert!(matches!(
            correlate_xspace_timelines_with_stepwatch_and_megascale(
                &mut xspace,
                &cal,
                14,
                PmuCycleCount(8_000),
                PmuCycleCount(u64::MAX),
                None,
            ),
            Err(crate::error::LibTpuError::PmuSiliconRingCalibrationError(_))
        ));

        // Phase 5 §8.3: `DefaultMultiHostXSpaceMerger` (`MultiHostXSpaceMergerPort`) all branches
        let merger = DefaultMultiHostXSpaceMerger;
        let anchor = crate::types::XSpaceClockAlignmentAnchorNs(1_000_000);
        let budget50 = crate::types::PtpMaxSkewBudgetNs(50);
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &[]),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let dup_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(5),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &dup_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let skew_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(-30),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(30),
                xspace_pb: &[],
            },
        ];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &skew_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));
        let corrupt_hosts = [MultiHostXSpaceInput {
            host_rank: crate::types::PodSliceHostRank(0),
            ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
            xspace_pb: &[0xFF, 0xFF, 0xFF],
        }];
        assert!(matches!(
            merger.merge_multihost_xspaces_pb(1, budget50, anchor, &corrupt_hosts),
            Err(crate::error::LibTpuError::MultiHostXSpaceMergeError(_))
        ));

        let host0_pb = xspace.encode_proto();
        let valid_hosts = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(-8),
                xspace_pb: &host0_pb,
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(12),
                xspace_pb: &[],
            },
        ];
        let merged_pb = merger.merge_multihost_xspaces_pb(7, budget50, anchor, &valid_hosts)?;
        let decoded_merged = XSpaceProto::decode_proto(&merged_pb)?;
        assert_eq!(decoded_merged.hostnames.len(), 2);
        assert!(
            decoded_merged
                .planes
                .iter()
                .any(|p| p.name == "/host:1/ici:Router")
        );
        let synth_both = [
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(0),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(0),
                xspace_pb: &[],
            },
            MultiHostXSpaceInput {
                host_rank: crate::types::PodSliceHostRank(1),
                ptp_offset_ns: crate::types::PtpClockOffsetNs(4),
                xspace_pb: &[],
            },
        ];
        let synth_pb = merger.merge_multihost_xspaces_pb(8, budget50, anchor, &synth_both)?;
        assert_ne!(synth_pb.len(), 0);
        Ok(())
    }
}
