//! `WebGPU` `TIMESTAMP_QUERY` & `HBM[0x00E0_0000]` `HardwareTraceRingRecord` `XSpace` Harvester (`xspace_harvester.rs`).
//!
//! Converts GPU compute-pass nanosecond durations and in-WGSL raw VLIW / `SparseCore` 32-byte
//! [`HardwareTraceRingRecord`] buffers into both [`SharedTpuRuntimeState`] profiler trace spans and
//! serialized `tensorflow.profiler.XSpace` protobuf payloads ready for `ui.perfetto.dev` and `TensorBoard`.

use libtpu_core::hal::{HardwareTraceRingRecord, SharedTpuRuntimeState};
use libtpu_core::runtime_state::TracePlaneKind;
use libtpu_proto::{ProtoSchemaMessage as _, XEventProto, XLineProto, XPlaneProto, XSpaceProto};
use libtpu_types::DeviceId;

use crate::runtime_port::WgpuBatchExecutionMetrics;

/// Decodes up to `count` 32-byte little-endian [`HardwareTraceRingRecord`] entries from a raw GPU `trace_ring` byte buffer.
///
/// # Arguments
///
/// * `raw_ring_bytes` - Raw byte slice read back from `@binding(6) trace_ring`.
/// * `emitted_count` - Total trace records emitted (`trace_records_emitted` from `vm_status_out[11]`).
#[must_use]
pub fn decode_wgsl_trace_ring_records(
    raw_ring_bytes: &[u8],
    emitted_count: u32,
) -> Vec<HardwareTraceRingRecord> {
    let cap_entries = (raw_ring_bytes.len() / 32).min(1024);
    let count = usize::try_from(emitted_count).unwrap_or(0).min(cap_entries);
    let mut records = Vec::with_capacity(count);
    for chunk in raw_ring_bytes.chunks_exact(32).take(count) {
        records.extend(HardwareTraceRingRecord::from_le_bytes(chunk));
    }
    records
}

/// Harvests `TIMESTAMP_QUERY` pass durations and in-WGSL `HardwareTraceRingRecord`s into `runtime_state`
/// and returns a standalone wire-compatible [`XSpaceProto`].
///
/// # Arguments
///
/// * `runtime_state` - Shared [`SharedTpuRuntimeState`] receiving live `XPlane` spans.
/// * `device_id` - Executing logical TPU [`DeviceId`].
/// * `program_name` - Module or bitstream label.
/// * `stage_names` - Entry-point names corresponding to `metrics.pass_durations_ns`.
/// * `metrics` - [`WgpuBatchExecutionMetrics`] returned by [`crate::runtime_port::WgpuRuntimePort`].
/// * `trace_records` - Decoded [`HardwareTraceRingRecord`]s from `HBM[0x00E0_0000]` (empty for structured mode).
#[must_use]
pub fn harvest_wgpu_execution_to_xspace(
    runtime_state: &SharedTpuRuntimeState,
    device_id: DeviceId,
    program_name: &str,
    stage_names: &[String],
    metrics: &WgpuBatchExecutionMetrics,
    trace_records: &[HardwareTraceRingRecord],
) -> XSpaceProto {
    let mut tc_events: Vec<XEventProto> = Vec::new();
    let mut sc_events: Vec<XEventProto> = Vec::new();
    let mut gpu_pass_events: Vec<XEventProto> = Vec::new();

    let mut running_offset_ps = 0_i64;
    for (idx, stage_name) in stage_names.iter().enumerate() {
        let pass_nanos = metrics
            .pass_durations_ns
            .get(idx)
            .copied()
            .unwrap_or_else(|| {
                (metrics.total_duration_ns / u64::from(metrics.passes_dispatched.max(1))).max(100)
            });
        let pass_picos = i64::try_from(pass_nanos.saturating_mul(1_000)).unwrap_or(100_000);
        runtime_state.push_trace_span(
            TracePlaneKind::TpuDevice,
            "WebGPU Compute Queue",
            stage_name,
            1,
            pass_picos,
            0,
            0,
        );
        gpu_pass_events.push(XEventProto {
            metadata_id: i64::try_from(idx + 1).unwrap_or(1),
            duration_ps: pass_picos,
            data: Some(libtpu_proto::generated_prost_schemas::tensorflow::profiler::x_event::Data::OffsetPs(running_offset_ps)),
            ..XEventProto::default()
        });
        running_offset_ps = running_offset_ps.saturating_add(pass_picos);
    }

    for rec in trace_records {
        let dur_ps = i64::from(rec.duration_cycles.max(1)).saturating_mul(1_000);
        let off_ps = i64::try_from(rec.start_cycle.saturating_mul(1_000)).unwrap_or(0);
        let lane_label = if rec.unit_tag == 2 {
            "SparseCore 0 (WGSL VM)"
        } else {
            "TensorCore 0 (WGSL VM)"
        };
        let ev_label = format!("{program_name}@pc={:#06x}", rec.pc_offset);
        runtime_state.push_trace_span(
            TracePlaneKind::TpuDevice,
            lane_label,
            &ev_label,
            if rec.unit_tag == 2 { 2 } else { 1 },
            dur_ps,
            u64::from(rec.hbm_bytes_transferred),
            rec.flops_retired,
        );
        let ev = XEventProto {
            metadata_id: if rec.unit_tag == 2 { 2 } else { 1 },
            duration_ps: dur_ps,
            data: Some(
                libtpu_proto::generated_prost_schemas::tensorflow::profiler::x_event::Data::OffsetPs(
                    off_ps,
                ),
            ),
            ..XEventProto::default()
        };
        if rec.unit_tag == 2 {
            sc_events.push(ev);
        } else {
            tc_events.push(ev);
        }
    }

    let mut lines = vec![XLineProto {
        id: 1,
        name: String::from("WebGPU Compute Queue"),
        events: gpu_pass_events,
        ..XLineProto::default()
    }];
    if !tc_events.is_empty() {
        lines.push(XLineProto {
            id: 2,
            name: String::from("TensorCore 0 (WGSL VLIW VM)"),
            events: tc_events,
            ..XLineProto::default()
        });
    }
    if !sc_events.is_empty() {
        lines.push(XLineProto {
            id: 3,
            name: String::from("SparseCore 0 (WGSL VLIW VM)"),
            events: sc_events,
            ..XLineProto::default()
        });
    }

    let plane = XPlaneProto {
        id: i64::from(device_id.0) + 1,
        name: format!("/device:TPU:{} (WebGPU/WGSL)", device_id.0),
        lines,
        ..XPlaneProto::default()
    };
    XSpaceProto {
        planes: vec![plane],
        hostnames: vec![String::from("libtpu-wgpu")],
        ..XSpaceProto::default()
    }
}

/// Encodes an [`XSpaceProto`] into wire-compatible binary protobuf bytes.
///
/// # Arguments
///
/// * `xspace` - Harvested [`XSpaceProto`].
#[must_use]
pub fn encode_xspace_protobuf_bytes(xspace: &XSpaceProto) -> Vec<u8> {
    xspace.encode_proto()
}
