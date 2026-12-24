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

/// Multi-rack (`2`–`64+`-host) `XSpace` capture input (`MultiRackHostXSpaceInput`, `Phase 5` §8.3).
///
/// Pairs Linux `/dev/ptp*` PHC (`CLOCK_TAI`) offset, `3D` optical [`crate::types::OcsRackCoordinate`],
/// and [`crate::types::OcsGlobalSyncEpoch`] with serialized `XSpace` bytes.
#[derive(Debug, Clone, Copy)]
pub struct MultiRackHostXSpaceInput<'a> {
    /// Physical `3D` optical circuit-switch rack coordinate (`OcsRackCoordinate`).
    pub rack_coord: crate::types::OcsRackCoordinate,
    /// Logical worker host rank across the multi-rack pod (`0..N`).
    pub host_rank: crate::types::PodSliceHostRank,
    /// Signed `/dev/ptp*` PHC (`CLOCK_TAI`) host-to-OCS clock offset in nanoseconds.
    pub ptp_tai_offset_ns: crate::types::PtpClockOffsetNs,
    /// Optical Circuit Switch (`OCS`) global sync beacon epoch (`OcsGlobalSyncEpoch`).
    pub ocs_sync_epoch: crate::types::OcsGlobalSyncEpoch,
    /// Serialized `tensorflow.profiler.XSpace` protobuf payload for this host.
    pub xspace_pb: &'a [u8],
}

/// Synthesizes `/host:{rank}/ocs:CircuitSwitch` plane metadata and `OcsGlobalSyncEpoch` stats when
/// absent from a host's `XSpace` (`synthesize_ocs_circuit_switch_plane`).
///
/// # Arguments
///
/// * `rank` - Worker host rank (`0..N`).
/// * `plane_id` - Monotonic `XPlaneProto` identifier.
/// * `anchor_ns` - Common pod timeline anchor in nanoseconds.
/// * `ptp_ps` - Host PTP picosecond adjustment.
/// * `ocs_epoch` - Optical OCS sync beacon epoch.
/// * `rack_coord` - Physical 3D [`crate::types::OcsRackCoordinate`].
fn synthesize_ocs_circuit_switch_plane(
    rank: u32,
    plane_id: i64,
    anchor_ns: i64,
    ptp_ps: i64,
    ocs_epoch: crate::types::OcsGlobalSyncEpoch,
    rack_coord: crate::types::OcsRackCoordinate,
) -> XPlaneProto {
    let mut event_metadata = std::collections::BTreeMap::new();
    event_metadata.insert(
        710,
        XEventMetadataProto {
            id: 710,
            name: String::from("ocs_sync_beacon_lock"),
            display_name: String::from("OCS Global Sync Beacon Lock"),
            ..XEventMetadataProto::default()
        },
    );
    let mut stat_metadata = std::collections::BTreeMap::new();
    stat_metadata.insert(
        711,
        XStatMetadataProto {
            id: 711,
            name: String::from("ocs_sync_epoch"),
            description: String::from("Optical Circuit Switch global sync beacon epoch"),
        },
    );
    stat_metadata.insert(
        712,
        XStatMetadataProto {
            id: 712,
            name: String::from("ocs_rack_coordinate"),
            description: String::from("3D optical OCS rack coordinate"),
        },
    );
    XPlaneProto {
        id: plane_id,
        name: format!("/host:{rank}/ocs:CircuitSwitch"),
        lines: vec![XLineProto {
            id: 0,
            display_id: 0,
            name: String::from("Optical Circuit Switch"),
            display_name: String::from("Optical Circuit Switch"),
            timestamp_ns: anchor_ns,
            duration_ps: 5_000,
            events: vec![XEventProto {
                metadata_id: 710,
                duration_ps: 2_500,
                stats: vec![
                    XStatProto {
                        metadata_id: 711,
                        value: Some(x_stat::Value::Uint64Value(ocs_epoch.as_u64())),
                    },
                    XStatProto {
                        metadata_id: 712,
                        value: Some(x_stat::Value::StrValue(rack_coord.to_string())),
                    },
                ],
                data: Some(x_event::Data::OffsetPs(ptp_ps.max(0))),
            }],
        }],
        event_metadata,
        stat_metadata,
        stats: Vec::new(),
    }
}

/// Dependency-injected port merging per-host `tensorflow.profiler.XSpace` timelines onto a unified
/// pod timeline (`Phase 5` §8.3, `MultiHostXSpaceMergerPort`).
///
/// Aligns host clocks via PTP/OCS offsets and synthesizes cross-host optical ICI RDMA `_flow`
/// correlation arrows and `/ocs:CircuitSwitch` planes compatible with `TensorBoard` and Perfetto.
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

    /// Correlates multi-rack Linux `/dev/ptp*` PHC (`CLOCK_TAI`) timestamps and Optical OCS sync
    /// beacons across `2`–`64+` hosts within `skew_budget` (`<= 50 ns` default).
    ///
    /// Merges `/device:TPU:0..N`, `/sparsecore:SC:0..3`, `/ici:Router`, and `/ocs:CircuitSwitch`
    /// planes into a wire-valid `tensorflow.profiler.XSpace` (`Phase 5` §8.3).
    ///
    /// # Arguments
    ///
    /// * `pod_slice_id` - Multi-rack pod slice ordinal.
    /// * `skew_budget` - Maximum tolerated inter-rack PTP `CLOCK_TAI` skew (`<= 50 ns` default).
    /// * `anchor` - Common multi-rack timeline [`crate::types::XSpaceClockAlignmentAnchorNs`].
    /// * `hosts` - Non-empty slice of [`MultiRackHostXSpaceInput`] captures (`1..=2_240` hosts).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::LibTpuError::MultiRackPtpXSpaceMergeError`] if `hosts` is empty,
    /// duplicate host ranks or divergent `ocs_sync_epoch` beacons appear, any `xspace_pb` fails
    /// Protobuf decoding, or observed PTP `CLOCK_TAI` skew exceeds `skew_budget`.
    #[allow(clippy::too_many_lines)]
    fn merge_multirack_ptp_ocs_xspaces_pb(
        &self,
        pod_slice_id: u32,
        skew_budget: crate::types::PtpMaxSkewBudgetNs,
        anchor: crate::types::XSpaceClockAlignmentAnchorNs,
        hosts: &[MultiRackHostXSpaceInput<'_>],
    ) -> LibTpuResult<Vec<u8>> {
        let host_count = u32::try_from(hosts.len()).unwrap_or(u32::MAX);
        if hosts.is_empty() {
            return Err(
                crate::error::LibTpuError::multi_rack_ptp_xspace_merge_error(
                    0,
                    0,
                    0,
                    skew_budget.as_u64(),
                    String::from(
                        "merge_multirack_ptp_ocs_xspaces_pb requires at least 1 host capture",
                    ),
                ),
            );
        }
        let mut distinct_racks = std::collections::BTreeSet::new();
        let mut seen_ranks = std::collections::BTreeSet::new();
        let mut min_off = i64::MAX;
        let mut max_off = i64::MIN;
        let mut max_abs = 0_u64;
        let expected_epoch = hosts
            .first()
            .map_or(0, |first| first.ocs_sync_epoch.as_u64());
        for h in hosts {
            distinct_racks.insert((
                h.rack_coord.rack_x,
                h.rack_coord.rack_y,
                h.rack_coord.rack_z,
            ));
            let rack_count_cur = u32::try_from(distinct_racks.len()).unwrap_or(1);
            if !seen_ranks.insert(h.host_rank.as_u32()) {
                return Err(
                    crate::error::LibTpuError::multi_rack_ptp_xspace_merge_error(
                        rack_count_cur,
                        host_count,
                        0,
                        skew_budget.as_u64(),
                        format!(
                            "Duplicate host_rank {} in multi-rack PTP/OCS XSpace merge",
                            h.host_rank
                        ),
                    ),
                );
            }
            if h.ocs_sync_epoch.as_u64() != expected_epoch {
                return Err(
                    crate::error::LibTpuError::multi_rack_ptp_xspace_merge_error(
                        rack_count_cur,
                        host_count,
                        0,
                        skew_budget.as_u64(),
                        format!(
                            "Host {} OCS sync epoch {} diverged from pod epoch {expected_epoch}",
                            h.host_rank,
                            h.ocs_sync_epoch.as_u64()
                        ),
                    ),
                );
            }
            let off = h.ptp_tai_offset_ns.as_i64();
            min_off = min_off.min(off);
            max_off = max_off.max(off);
            max_abs = max_abs.max(off.unsigned_abs());
        }
        let rack_count = u32::try_from(distinct_racks.len()).unwrap_or(1);
        let worst_skew_ns = max_off.abs_diff(min_off).max(max_abs);
        if worst_skew_ns > skew_budget.as_u64() {
            return Err(
                crate::error::LibTpuError::multi_rack_ptp_xspace_merge_error(
                    rack_count,
                    host_count,
                    worst_skew_ns,
                    skew_budget.as_u64(),
                    format!(
                        "Multi-rack /dev/ptp* CLOCK_TAI skew {worst_skew_ns}ns across {rack_count} racks \
                     ({host_count} hosts) exceeded budget {}ns",
                        skew_budget.as_u64()
                    ),
                ),
            );
        }

        let flat_inputs: Vec<MultiHostXSpaceInput<'_>> = hosts
            .iter()
            .map(|h| MultiHostXSpaceInput {
                host_rank: h.host_rank,
                ptp_offset_ns: h.ptp_tai_offset_ns,
                xspace_pb: h.xspace_pb,
            })
            .collect();
        let base_bytes = self
            .merge_multihost_xspaces_pb(pod_slice_id, skew_budget, anchor, &flat_inputs)
            .map_err(|err| {
                crate::error::LibTpuError::multi_rack_ptp_xspace_merge_error(
                    rack_count,
                    host_count,
                    worst_skew_ns,
                    skew_budget.as_u64(),
                    format!("Multi-rack XSpace decode/merge failed: {err}"),
                )
            })?;
        let mut merged = XSpaceProto::decode_proto(&base_bytes)?;
        let mut next_id = merged
            .planes
            .iter()
            .map(|p| p.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let anchor_ns = anchor.as_i64();
        for h in hosts {
            let rank = h.host_rank.as_u32();
            let ocs_name = format!("/host:{rank}/ocs:CircuitSwitch");
            if !merged.planes.iter().any(|p| p.name == ocs_name) {
                let ptp_ps = h.ptp_tai_offset_ns.as_i64().saturating_mul(1_000);
                merged.planes.push(synthesize_ocs_circuit_switch_plane(
                    rank,
                    next_id,
                    anchor_ns,
                    ptp_ps,
                    h.ocs_sync_epoch,
                    h.rack_coord,
                ));
                next_id = next_id.saturating_add(1);
            }
        }
        Ok(merged.encode_proto())
    }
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
