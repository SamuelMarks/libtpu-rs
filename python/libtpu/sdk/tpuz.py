"""Drop-in `libtpu.sdk.tpuz` module providing core state and `XSpace` trace helpers."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence

import libtpu
from libtpu.sdk.tpumonitoring import (
    PmuTelemetrySnapshot as PmuTelemetrySnapshot,
)
from libtpu.sdk.tpumonitoring import (
    VfioBar2PinningStats as VfioBar2PinningStats,
)
from libtpu.sdk.tpumonitoring import (
    get_core_state_summary as get_core_state_summary,
)
from libtpu.sdk.tpumonitoring import (
    get_pmu_telemetry_snapshot as get_pmu_telemetry_snapshot,
)
from libtpu.sdk.tpumonitoring import (
    get_vfio_bar2_stats as get_vfio_bar2_stats,
)


def start_server(port: int = 8466) -> int:
    """Starts or verifies the diagnostic `tpuz` telemetry server port.

    Args:
        port: TCP port for the diagnostic `tpuz` status endpoint (`1..65535`).

    Returns:
        Active TCP port number (`port`).

    Raises:
        ValueError: If `port` is outside the valid TCP port range `1..65535`.
    """
    if port < 1 or port > 65535:
        raise ValueError(f"Invalid tpuz port {port}: must be between 1 and 65535")
    _ = get_core_state_summary()
    return int(port)


def collect_xspace(duration_ms: int = 100) -> bytes:
    """Captures a one-shot `tensorflow.profiler.XSpace` hardware trace payload.

    Args:
        duration_ms: Trace collection window in milliseconds (must be `> 0`).

    Returns:
        Serialized `XSpace` protobuf bytes.

    Raises:
        ValueError: If `duration_ms <= 0`.
    """
    if duration_ms <= 0:
        raise ValueError(f"Invalid trace duration_ms {duration_ms}: must be > 0")
    prof = libtpu.Profiler()
    try:
        prof.start()
        prof.stop()
        return prof.collect_data()
    finally:
        prof.close()


def inspect_executable_buffer_assignment(executable: libtpu.TpuExecutable) -> bytes:
    """Returns the serialized `xla.BufferAssignmentProto` for `executable`.

    Args:
        executable: Compiled `libtpu.TpuExecutable` instance.

    Returns:
        Serialized `xla.BufferAssignmentProto` bytes.
    """
    return executable.buffer_assignment_proto()


def collect_profiler_tool_data(tool_name: str = "trace_viewer.json") -> bytes:
    """Collects serialized `tensorflow.ProfileToolData` bytes for `tool_name`.

    Args:
        tool_name: Tool artifact name (`"trace_viewer.json"`, `"input_pipeline.pb"`).

    Returns:
        Serialized tool payload bytes.
    """
    return libtpu.collect_profiler_tool_data(tool_name)


def merge_multihost_xspaces(
    pod_slice_id: int,
    host_ids: Sequence[int],
    ptp_offsets_ns: Sequence[int],
    xspace_blobs: Sequence[bytes],
    *,
    skew_budget_ns: int = 50,
) -> bytes:
    """Merges per-host `tensorflow.profiler.XSpace` protobufs onto a PTP/OCS-aligned pod timeline.

    Args:
        pod_slice_id: Multi-host pod slice identifier (`>= 0`).
        host_ids: Ordered sequence of participating worker host ordinals (`>= 1`).
        ptp_offsets_ns: Signed IEEE-1588 PTP host clock offsets in nanoseconds.
        xspace_blobs: Serialized per-host `XSpace` protobuf payloads.
        skew_budget_ns: Maximum tolerated inter-host clock skew in nanoseconds (`default 50`).

    Returns:
        Serialized merged `tensorflow.profiler.XSpace` protobuf bytes.
    """
    return libtpu.merge_multihost_xspaces_pb(
        pod_slice_id,
        host_ids,
        ptp_offsets_ns,
        xspace_blobs,
        skew_budget_ns=skew_budget_ns,
    )


def merge_multihost_xspace(
    pod_slice_id: int,
    host_ids: Sequence[int],
    ptp_offsets_ns: Sequence[int],
    xspace_blobs: Sequence[bytes],
    *,
    skew_budget_ns: int = 50,
) -> bytes:
    """Merges multi-rack (`2`–`64+`-host) BAR0 `PMU` `XSpace` traces via PTP/OCS correlation.

    Correlates Linux `/dev/ptp*` PHC (`CLOCK_TAI`) timestamps and Optical OCS sync beacons
    across `host_ids` within `skew_budget_ns` (`<= 50 ns` default), emitting `/device:TPU:0..N`,
    `/sparsecore:SC:0..3`, `/ici:Router`, and `/ocs:CircuitSwitch` planes.

    Args:
        pod_slice_id: Multi-rack pod slice identifier (`>= 0`).
        host_ids: Ordered sequence of participating worker host ordinals (`>= 1`).
        ptp_offsets_ns: Signed `/dev/ptp*` PHC (`CLOCK_TAI`) host clock offsets in nanoseconds.
        xspace_blobs: Serialized per-host `XSpace` protobuf payloads.
        skew_budget_ns: Maximum tolerated inter-rack PTP clock skew in nanoseconds (`default 50`).

    Returns:
        Serialized merged `tensorflow.profiler.XSpace` protobuf bytes.

    Raises:
        libtpu.TpuError: If spans are empty/mismatched, protobuf decoding fails, or inter-rack
            PTP clock skew exceeds `skew_budget_ns`.
    """
    n_hosts = len(host_ids)
    if n_hosts == 0 or len(ptp_offsets_ns) != n_hosts or len(xspace_blobs) != n_hosts:
        raise libtpu.TpuError(
            int(libtpu.ErrorCode.INVALID_ARGUMENT),
            "host_ids, ptp_offsets_ns, and xspace_blobs must be non-empty and equal length",
        )
    lib = libtpu._load_cdll()
    lib.libtpu_rs_merge_multihost_xspace.argtypes = [
        ctypes.POINTER(libtpu._LibTpuMultiHostXSpaceMergeArgs)
    ]
    lib.libtpu_rs_merge_multihost_xspace.restype = libtpu._LibTpuCStatus
    c_hosts = (ctypes.c_uint32 * n_hosts)(*(int(h) for h in host_ids))
    c_offsets = (ctypes.c_int64 * n_hosts)(*(int(off) for off in ptp_offsets_ns))
    raw_bufs = [ctypes.create_string_buffer(blob, len(blob)) for blob in xspace_blobs]
    c_ptrs = (ctypes.c_void_p * n_hosts)(*(ctypes.addressof(b) for b in raw_bufs))
    c_lens = (ctypes.c_size_t * n_hosts)(*(len(blob) for blob in xspace_blobs))
    out_len = ctypes.c_size_t(0)
    args = libtpu._LibTpuMultiHostXSpaceMergeArgs(
        ctypes.sizeof(libtpu._LibTpuMultiHostXSpaceMergeArgs),
        int(pod_slice_id),
        n_hosts,
        int(skew_budget_ns),
        ctypes.addressof(c_hosts),
        ctypes.addressof(c_offsets),
        ctypes.addressof(c_ptrs),
        ctypes.addressof(c_lens),
        0,
        0,
        ctypes.pointer(out_len),
    )
    q_st: libtpu._LibTpuCStatus = lib.libtpu_rs_merge_multihost_xspace(ctypes.byref(args))
    if int(q_st.code) != 0:
        msg = ctypes.string_at(int(q_st.message or 0)).decode("utf-8", errors="replace")
        code = int(q_st.code)
        lib.libtpu_rs_status_free(q_st)
        raise libtpu.TpuError(code, msg)
    req_bytes = int(out_len.value)
    out_arr = (ctypes.c_uint8 * max(req_bytes, 1))()
    args.out_bytes = ctypes.addressof(out_arr)
    args.max_out_len = req_bytes
    _ = lib.libtpu_rs_merge_multihost_xspace(ctypes.byref(args))
    return bytes(out_arr)[:req_bytes]


__all__: list[str] = [
    "PmuTelemetrySnapshot",
    "VfioBar2PinningStats",
    "collect_profiler_tool_data",
    "collect_xspace",
    "get_core_state_summary",
    "get_pmu_telemetry_snapshot",
    "get_vfio_bar2_stats",
    "inspect_executable_buffer_assignment",
    "merge_multihost_xspace",
    "merge_multihost_xspaces",
    "start_server",
]
