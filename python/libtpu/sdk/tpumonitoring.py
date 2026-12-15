"""Drop-in `libtpu.sdk.tpumonitoring` module binding `GetLibtpuSdkApi()` via `ctypes`.

Provides `ChipCoordinates`, `LibtpuSdkMetric`, `SdkClient`, `list_supported_metrics()`,
`get_metric()`, `get_chip_coordinates()`, and `get_core_state_summary()`.
"""

from __future__ import annotations

import ctypes
import os
import types
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import libtpu


class _ErrorGetMessageArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_Error_GetMessage_Args`."""

    _fields_ = [
        ("error", ctypes.c_void_p),
        ("message", ctypes.c_void_p),
        ("message_size", ctypes.c_size_t),
    ]


class _ErrorDestroyArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_Error_Destroy_Args`."""

    _fields_ = [("error", ctypes.c_void_p)]


class _ErrorGetCodeArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_Error_GetCode_Args`."""

    _fields_ = [
        ("error", ctypes.c_void_p),
        ("code", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


class _ClientArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_Client_Args`."""

    _fields_ = [("client", ctypes.c_void_p)]


class _GetChipCoordinatesArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetChipCoordinates_Args`."""

    _fields_ = [
        ("client", ctypes.c_void_p),
        ("coords", ctypes.c_void_p),
        ("num_coords", ctypes.c_size_t),
    ]


class _ChipLocationEntry(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_ChipLocationToCoordinates` (`48` bytes)."""

    _fields_ = [
        ("host_name_ptr", ctypes.c_void_p),
        ("host_name_len", ctypes.c_size_t),
        ("chip_index", ctypes.c_int32),
        ("pad", ctypes.c_int32),
        ("coordinates", ctypes.c_int64 * 3),
    ]


class _GetHostNameArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetHostName_Args`."""

    _fields_ = [
        ("coord", ctypes.c_void_p),
        ("host_name", ctypes.c_void_p),
        ("host_name_size", ctypes.c_size_t),
    ]


class _GetChipIndexArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetChipIndex_Args`."""

    _fields_ = [
        ("coord", ctypes.c_void_p),
        ("chip_index", ctypes.c_int32),
        ("pad", ctypes.c_int32),
    ]


class _GetCartesianCoordinatesArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetCartesianCoordinates_Args`."""

    _fields_ = [
        ("coord", ctypes.c_void_p),
        ("coordinates", ctypes.POINTER(ctypes.c_int64)),
        ("num_coordinates", ctypes.c_size_t),
    ]


class _GetMetricArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetMetric_Args`."""

    _fields_ = [
        ("client", ctypes.c_void_p),
        ("metric_name", ctypes.c_char_p),
        ("metric", ctypes.c_void_p),
    ]


class _GetMetricDescriptionArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetMetricDescription_Args`."""

    _fields_ = [
        ("metric", ctypes.c_void_p),
        ("description", ctypes.c_void_p),
        ("description_size", ctypes.c_size_t),
    ]


class _GetMetricValuesArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetMetricValues_Args`."""

    _fields_ = [
        ("metric", ctypes.c_void_p),
        ("values", ctypes.POINTER(ctypes.c_char_p)),
        ("num_values", ctypes.c_size_t),
    ]


class _GetRuntimeStatusArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_GetRuntimeStatus_Args`."""

    _fields_ = [
        ("client", ctypes.c_void_p),
        ("include_hlo_info", ctypes.c_bool),
        ("pad", ctypes.c_uint8 * 7),
        ("status", ctypes.c_void_p),
    ]


class _GetCoreStateSummaryArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_RuntimeStatus_GetCoreStateSummary_Args`."""

    _fields_ = [
        ("status", ctypes.c_void_p),
        ("summary", ctypes.c_void_p),
        ("summary_size", ctypes.c_size_t),
    ]


class _RuntimeStatusDestroyArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_RuntimeStatus_Destroy_Args`."""

    _fields_ = [("status", ctypes.c_void_p)]


class ChipCoordinates:
    """Strongly-typed TPU chip coordinates within a TPU host and slice.

    Attributes:
        hostname: Name of the TPU host.
        chip_index: Index of the chip on the tray within a TPU host.
        coordinates: 3D Cartesian coordinates `[x, y, z]` of the chip in the slice.
    """

    def __init__(self, hostname: str, chip_index: int, coordinates: Sequence[int]) -> None:
        """Initializes a `ChipCoordinates` instance.

        Args:
            hostname: Name of the TPU host.
            chip_index: Zero-based chip index on the host tray.
            coordinates: Sequence of `[x, y, z]` Cartesian coordinates.
        """
        self.hostname: str = hostname
        self.chip_index: int = chip_index
        self.coordinates: list[int] = list(coordinates)


class LibtpuSdkMetric:
    """Strongly-typed TPU runtime telemetry metric snapshot (`LibtpuSdkMetric`)."""

    def __init__(self, description: str, values: Sequence[str]) -> None:
        """Initializes a `LibtpuSdkMetric`.

        Args:
            description: Human-readable metric description.
            values: Sequence of per-core metric value strings.
        """
        self._description: str = description
        self._values: list[str] = list(values)

    def help(self) -> str:
        """Returns the human-readable description of this metric.

        Returns:
            Metric description string.
        """
        return self._description

    def description(self) -> str:
        """Returns the human-readable description of this metric (`description()`).

        Returns:
            Metric description string.
        """
        return self._description

    def data(self) -> list[str]:
        """Returns the metric value strings across TPU cores.

        Returns:
            List of string values.
        """
        return list(self._values)


def _check_sdk_error(cdll: ctypes.CDLL, err_ptr: int | None) -> None:
    """Checks a `LibtpuSdk_Error*` pointer and raises `libtpu.TpuError` if non-null.

    Args:
        cdll: Loaded `ctypes.CDLL` handle.
        err_ptr: Returned `LibtpuSdk_Error*` address (`None` or `0` on success).

    Raises:
        libtpu.TpuError: If `err_ptr` is non-zero.
    """
    if err_ptr:
        msg_args = _ErrorGetMessageArgs(err_ptr, 0, 0)
        cdll.LibtpuSdk_Error_GetMessage(ctypes.byref(msg_args))
        raw_bytes = ctypes.string_at(msg_args.message, msg_args.message_size)
        text = raw_bytes.decode("utf-8", errors="replace")

        code_args = _ErrorGetCodeArgs(err_ptr, 0, 0)
        cdll.LibtpuSdk_Error_GetCode(ctypes.byref(code_args))
        code = int(code_args.code)

        del_args = _ErrorDestroyArgs(err_ptr)
        cdll.LibtpuSdk_Error_Destroy(ctypes.byref(del_args))
        raise libtpu.TpuError(code, text)


_SDK_CDLL_CACHE: dict[str, ctypes.CDLL] = {}


def _bind_sdk_cdll() -> ctypes.CDLL:
    """Loads `libtpu` and configures the `LibtpuSdk_*` C function prototypes.

    Returns:
        Configured `ctypes.CDLL` handle.
    """
    env_lib = os.environ.get("TPU_LIBRARY_PATH", "")
    lib_path = env_lib if (env_lib and Path(env_lib).is_file()) else libtpu.get_library_path()
    cached = _SDK_CDLL_CACHE.get(lib_path)
    if cached is not None:
        return cached
    cdll = ctypes.CDLL(lib_path)

    cdll.LibtpuSdk_Error_GetMessage.argtypes = [ctypes.POINTER(_ErrorGetMessageArgs)]
    cdll.LibtpuSdk_Error_GetMessage.restype = None

    cdll.LibtpuSdk_Error_Destroy.argtypes = [ctypes.POINTER(_ErrorDestroyArgs)]
    cdll.LibtpuSdk_Error_Destroy.restype = None

    cdll.LibtpuSdk_Error_GetCode.argtypes = [ctypes.POINTER(_ErrorGetCodeArgs)]
    cdll.LibtpuSdk_Error_GetCode.restype = ctypes.c_void_p

    cdll.LibtpuSdk_Client_Create.argtypes = [ctypes.POINTER(_ClientArgs)]
    cdll.LibtpuSdk_Client_Create.restype = ctypes.c_void_p

    cdll.LibtpuSdk_Client_Destroy.argtypes = [ctypes.POINTER(_ClientArgs)]
    cdll.LibtpuSdk_Client_Destroy.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetChipCoordinates.argtypes = [ctypes.POINTER(_GetChipCoordinatesArgs)]
    cdll.LibtpuSdk_GetChipCoordinates.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetHostName.argtypes = [ctypes.POINTER(_GetHostNameArgs)]
    cdll.LibtpuSdk_GetHostName.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetChipIndex.argtypes = [ctypes.POINTER(_GetChipIndexArgs)]
    cdll.LibtpuSdk_GetChipIndex.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetCartesianCoordinates.argtypes = [ctypes.POINTER(_GetCartesianCoordinatesArgs)]
    cdll.LibtpuSdk_GetCartesianCoordinates.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetMetric.argtypes = [ctypes.POINTER(_GetMetricArgs)]
    cdll.LibtpuSdk_GetMetric.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetMetricDescription.argtypes = [ctypes.POINTER(_GetMetricDescriptionArgs)]
    cdll.LibtpuSdk_GetMetricDescription.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetMetricValues.argtypes = [ctypes.POINTER(_GetMetricValuesArgs)]
    cdll.LibtpuSdk_GetMetricValues.restype = ctypes.c_void_p

    cdll.LibtpuSdk_GetRuntimeStatus.argtypes = [ctypes.POINTER(_GetRuntimeStatusArgs)]
    cdll.LibtpuSdk_GetRuntimeStatus.restype = ctypes.c_void_p

    cdll.LibtpuSdk_RuntimeStatus_GetCoreStateSummary.argtypes = [
        ctypes.POINTER(_GetCoreStateSummaryArgs)
    ]
    cdll.LibtpuSdk_RuntimeStatus_GetCoreStateSummary.restype = ctypes.c_void_p

    cdll.LibtpuSdk_RuntimeStatus_Destroy.argtypes = [ctypes.POINTER(_RuntimeStatusDestroyArgs)]
    cdll.LibtpuSdk_RuntimeStatus_Destroy.restype = ctypes.c_void_p

    _SDK_CDLL_CACHE[lib_path] = cdll
    return cdll


class SdkClient:
    """Strongly-typed RAII wrapper over `LibtpuSdk_Client*`."""

    def __init__(self) -> None:
        """Creates a new `SdkClient` backed by `LibtpuSdk_Client_Create`."""
        self._cdll: ctypes.CDLL = _bind_sdk_cdll()
        cli_args = _ClientArgs(0)
        err = self._cdll.LibtpuSdk_Client_Create(ctypes.byref(cli_args))
        _check_sdk_error(self._cdll, err)
        self._handle: int = int(cli_args.client)

    def get_metric(self, metric_name: str) -> LibtpuSdkMetric:
        """Queries a named telemetry metric from the SDK client.

        Args:
            metric_name: Name of the telemetry metric (e.g., `"tpu.runtime.hbm.usage_bytes"`).

        Returns:
            Populated `LibtpuSdkMetric` instance.
        """
        m_args = _GetMetricArgs(self._handle, metric_name.encode("utf-8"), 0)
        err = self._cdll.LibtpuSdk_GetMetric(ctypes.byref(m_args))
        _check_sdk_error(self._cdll, err)

        d_args = _GetMetricDescriptionArgs(m_args.metric, 0, 0)
        err_d = self._cdll.LibtpuSdk_GetMetricDescription(ctypes.byref(d_args))
        _check_sdk_error(self._cdll, err_d)
        desc = ctypes.string_at(d_args.description, d_args.description_size).decode("utf-8")

        v_args = _GetMetricValuesArgs(m_args.metric, None, 0)
        err_v = self._cdll.LibtpuSdk_GetMetricValues(ctypes.byref(v_args))
        _check_sdk_error(self._cdll, err_v)
        vals = [
            ctypes.string_at(v_args.values[idx]).decode("utf-8") for idx in range(v_args.num_values)
        ]
        return LibtpuSdkMetric(desc, vals)

    def get_core_state_summary(self, include_hlo_info: bool = False) -> str:
        """Queries the runtime core state summary string.

        Args:
            include_hlo_info: Whether to include active HLO execution metadata.

        Returns:
            Human-readable core state summary string.
        """
        r_args = _GetRuntimeStatusArgs(
            self._handle,
            include_hlo_info,
            (ctypes.c_uint8 * 7)(0, 0, 0, 0, 0, 0, 0),
            0,
        )
        err = self._cdll.LibtpuSdk_GetRuntimeStatus(ctypes.byref(r_args))
        _check_sdk_error(self._cdll, err)

        s_args = _GetCoreStateSummaryArgs(r_args.status, 0, 0)
        err_s = self._cdll.LibtpuSdk_RuntimeStatus_GetCoreStateSummary(ctypes.byref(s_args))
        _check_sdk_error(self._cdll, err_s)
        summary = ctypes.string_at(s_args.summary, s_args.summary_size).decode("utf-8")

        del_args = _RuntimeStatusDestroyArgs(r_args.status)
        err_del = self._cdll.LibtpuSdk_RuntimeStatus_Destroy(ctypes.byref(del_args))
        _check_sdk_error(self._cdll, err_del)
        return summary

    def close(self) -> None:
        """Destroys the underlying `LibtpuSdk_Client*` handle."""
        if self._handle != 0:
            cli_args = _ClientArgs(self._handle)
            err = self._cdll.LibtpuSdk_Client_Destroy(ctypes.byref(cli_args))
            self._handle = 0
            _check_sdk_error(self._cdll, err)

    def __enter__(self) -> SdkClient:
        """Enters a context manager block returning `self`.

        Returns:
            This `SdkClient` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Closes this `SdkClient` when exiting a context manager block.

        Args:
            exc_type: Exception class if an exception was raised, else `None`.
            exc_val: Exception instance if an exception was raised, else `None`.
            exc_tb: Traceback if an exception was raised, else `None`.
        """
        _ = (exc_type, exc_val, exc_tb)
        self.close()


def list_supported_metrics() -> list[str]:
    """Queries the live list of supported TPU runtime telemetry metric names from `sdk.so`.

    Returns:
        Sorted list of supported metric identifier strings from the native runtime.
    """
    sdk_mod = libtpu.load_native_sdk_module()
    names: list[str] = list(sdk_mod.list_supported_metrics())
    return sorted(names)


Metric = LibtpuSdkMetric


def list_metric_names() -> list[str]:
    """Returns the list of supported TPU runtime telemetry metric names.

    Returns:
        Sorted list of supported metric identifier strings.
    """
    return list_supported_metrics()


def get_chip_info() -> list[ChipCoordinates]:
    """Returns the 3D torus coordinates and host placement for all TPU chips.

    Returns:
        List of `ChipCoordinates` objects.
    """
    return get_chip_coordinates()


def get_metric(metric_name: str) -> LibtpuSdkMetric:
    """Convenience function querying a single telemetry metric by name.

    Args:
        metric_name: Metric name to query.

    Returns:
        `LibtpuSdkMetric` containing the description and core values.
    """
    client = SdkClient()
    try:
        return client.get_metric(metric_name)
    finally:
        client.close()


def get_chip_coordinates() -> list[ChipCoordinates]:
    """Returns the 3D torus coordinates for all TPU chips on the current host.

    Returns:
        List of `ChipCoordinates` objects.
    """
    client = SdkClient()
    try:
        coords_args = _GetChipCoordinatesArgs(client._handle, 0, 0)
        err = client._cdll.LibtpuSdk_GetChipCoordinates(ctypes.byref(coords_args))
        _check_sdk_error(client._cdll, err)
        entry_size = ctypes.sizeof(_ChipLocationEntry)
        base_addr = int(coords_args.coords or 0)
        result: list[ChipCoordinates] = []
        for idx in range(coords_args.num_coords):
            entry_ptr = base_addr + idx * entry_size
            h_args = _GetHostNameArgs(entry_ptr, 0, 0)
            _check_sdk_error(client._cdll, client._cdll.LibtpuSdk_GetHostName(ctypes.byref(h_args)))
            hostname = ctypes.string_at(h_args.host_name, h_args.host_name_size).decode("utf-8")

            c_args = _GetChipIndexArgs(entry_ptr, 0, 0)
            _check_sdk_error(
                client._cdll, client._cdll.LibtpuSdk_GetChipIndex(ctypes.byref(c_args))
            )

            xyz_args = _GetCartesianCoordinatesArgs(entry_ptr, None, 0)
            _check_sdk_error(
                client._cdll,
                client._cdll.LibtpuSdk_GetCartesianCoordinates(ctypes.byref(xyz_args)),
            )
            coords = [int(xyz_args.coordinates[i]) for i in range(xyz_args.num_coordinates)]
            result.append(ChipCoordinates(hostname, int(c_args.chip_index), coords))
        return result
    finally:
        client.close()


def get_core_state_summary(include_hlo_info: bool = False) -> str:
    """Queries the human-readable core state summary from the TPU runtime.

    Args:
        include_hlo_info: Whether to include active HLO module details.

    Returns:
        Core state summary string.
    """
    client = SdkClient()
    try:
        return client.get_core_state_summary(include_hlo_info=include_hlo_info)
    finally:
        client.close()


class Phase5Telemetry:
    """Phase 5 hardware sequencer, optical ICI, `SparseCore`, and autotuner telemetry snapshot.

    Attributes:
        sequencer_ready_mask: 64-bit bitmask of logical TPU devices with HIB/PLL sequencer ready.
        ici_link_health_bits: Combined `IciLinkHealthFlags` bitmask across active optical ICI ports.
        ici_fec_symbol_errors: Cumulative optical ICI FEC corrected symbol error count.
        ici_credit_stall_cycles: Cumulative optical ICI virtual-channel credit stall cycles.
        ici_bypass_reroutes: Cumulative live BFS fault-bypass optical ICI reroute count.
        sparsecore_subcore_active_mask: Active `SparseCore` subcore bitmask (`SC0..SC3`).
        sparsecore_dispatches: Cumulative `SparseCore` V2/V3 hardware stream dispatch count.
        sparsecore_cycles: Cumulative retired `SparseCore` execution cycles.
        autotuner_cache_hits: Cumulative `Blake3` schedule autotuner cache hit count.
        autotuner_cache_misses: Cumulative `Blake3` schedule autotuner cache miss count.
        autotuner_candidates_evaluated: Cumulative candidate schedules evaluated by autotuner.
    """

    def __init__(
        self,
        sequencer_ready_mask: int,
        ici_link_health_bits: int,
        ici_fec_symbol_errors: int,
        ici_credit_stall_cycles: int,
        ici_bypass_reroutes: int,
        sparsecore_subcore_active_mask: int,
        sparsecore_dispatches: int,
        sparsecore_cycles: int,
        autotuner_cache_hits: int,
        autotuner_cache_misses: int,
        autotuner_candidates_evaluated: int,
    ) -> None:
        """Initializes a `Phase5Telemetry` snapshot.

        Args:
            sequencer_ready_mask: 64-bit bitmask of logical TPU devices with sequencer ready.
            ici_link_health_bits: Combined `IciLinkHealthFlags` bitmask across optical ICI ports.
            ici_fec_symbol_errors: Cumulative optical ICI FEC corrected symbol error count.
            ici_credit_stall_cycles: Cumulative optical ICI virtual-channel credit stall cycles.
            ici_bypass_reroutes: Cumulative live BFS fault-bypass optical ICI reroute count.
            sparsecore_subcore_active_mask: Active `SparseCore` subcore bitmask (`SC0..SC3`).
            sparsecore_dispatches: Cumulative `SparseCore` V2/V3 hardware stream dispatch count.
            sparsecore_cycles: Cumulative retired `SparseCore` execution cycles.
            autotuner_cache_hits: Cumulative `Blake3` schedule autotuner cache hit count.
            autotuner_cache_misses: Cumulative `Blake3` schedule autotuner cache miss count.
            autotuner_candidates_evaluated: Cumulative candidate schedules evaluated.
        """
        self.sequencer_ready_mask: int = sequencer_ready_mask
        self.ici_link_health_bits: int = ici_link_health_bits
        self.ici_fec_symbol_errors: int = ici_fec_symbol_errors
        self.ici_credit_stall_cycles: int = ici_credit_stall_cycles
        self.ici_bypass_reroutes: int = ici_bypass_reroutes
        self.sparsecore_subcore_active_mask: int = sparsecore_subcore_active_mask
        self.sparsecore_dispatches: int = sparsecore_dispatches
        self.sparsecore_cycles: int = sparsecore_cycles
        self.autotuner_cache_hits: int = autotuner_cache_hits
        self.autotuner_cache_misses: int = autotuner_cache_misses
        self.autotuner_candidates_evaluated: int = autotuner_candidates_evaluated

    def sparsecore_utilization_pct(self) -> float:
        """Computes active `SparseCore` subcore utilization percentage across `SC0..SC3`.

        Returns:
            Percentage (`0.0..=100.0`) of active subcores in `SC0..SC3`.
        """
        active = bin(int(self.sparsecore_subcore_active_mask & 0x0F)).count("1")
        return (float(active) / 4.0) * 100.0


def get_phase5_telemetry() -> Phase5Telemetry:
    """Queries an atomic `Phase5Telemetry` snapshot from `SharedTpuRuntimeState`.

    Returns:
        Populated `Phase5Telemetry` snapshot instance.
    """
    sdk_mod = libtpu.load_native_sdk_module()
    raw: tuple[int, int, int, int, int, int, int, int, int, int, int] = (
        sdk_mod.get_phase5_telemetry()
    )
    return Phase5Telemetry(
        sequencer_ready_mask=int(raw[0]),
        ici_link_health_bits=int(raw[1]),
        ici_fec_symbol_errors=int(raw[2]),
        ici_credit_stall_cycles=int(raw[3]),
        ici_bypass_reroutes=int(raw[4]),
        sparsecore_subcore_active_mask=int(raw[5]),
        sparsecore_dispatches=int(raw[6]),
        sparsecore_cycles=int(raw[7]),
        autotuner_cache_hits=int(raw[8]),
        autotuner_cache_misses=int(raw[9]),
        autotuner_candidates_evaluated=int(raw[10]),
    )


class GraduationTelemetry:
    """Atomic silicon graduation, fusion, cache, and buffer-donation telemetry snapshot.

    Attributes:
        graduation_policy: Active `SiliconGraduationPolicy` (`0=StrictHardware`, `1=AutoFallback`).
        vfio_flr_reset_state: Current `VfioFlrResetState` (`0=Clean`, `1=NeedsFlr`, `2=Resetting`).
        hw_dispatch_mode: Active `HardwareDispatchMode` (`0=Disable`, `1=Auto`, `2=Force`).
        host_simd_isa_level: Host `SimdIsaLevel` (`0=Scalar`, `1=Neon`, `2=Avx2`, `3=Avx512`).
        numa_gemm_workers: Active NUMA-aware GEMM worker thread count.
        executable_cache_entries: Resident `TfnpdExecutableCache` entry count.
        executable_cache_hits: Cumulative `TfnpdExecutableCache` hit count.
        executable_cache_misses: Cumulative `TfnpdExecutableCache` miss count.
        flash_attention_fusions: Cumulative `FlashAttentionPatternFusionPass` fused subgraphs.
        sparsecore_embedding_fusions: Cumulative `SparseCoreEmbeddingUpdateFusionPass` fusions.
        buffer_donation_hits: Cumulative zero-copy in-place `PJRT_Buffer` donation hits.
        buffer_donation_conflicts: Cumulative rejected or conflicting donation attempts.
        hbm_write_epoch: Monotonic process-wide HAL HBM write epoch.
    """

    def __init__(
        self,
        graduation_policy: int,
        vfio_flr_reset_state: int,
        hw_dispatch_mode: int,
        host_simd_isa_level: int,
        numa_gemm_workers: int,
        executable_cache_entries: int,
        executable_cache_hits: int,
        executable_cache_misses: int,
        flash_attention_fusions: int,
        sparsecore_embedding_fusions: int,
        buffer_donation_hits: int,
        buffer_donation_conflicts: int,
        hbm_write_epoch: int,
    ) -> None:
        """Initializes a `GraduationTelemetry` snapshot.

        Args:
            graduation_policy: Active `SiliconGraduationPolicy` ordinal.
            vfio_flr_reset_state: Current `VfioFlrResetState` ordinal.
            hw_dispatch_mode: Active `HardwareDispatchMode` ordinal.
            host_simd_isa_level: Active host `SimdIsaLevel` ordinal.
            numa_gemm_workers: Active NUMA-aware GEMM worker thread count.
            executable_cache_entries: Resident `TfnpdExecutableCache` entry count.
            executable_cache_hits: Cumulative `TfnpdExecutableCache` hit count.
            executable_cache_misses: Cumulative `TfnpdExecutableCache` miss count.
            flash_attention_fusions: Cumulative `FlashAttentionPatternFusionPass` fusions.
            sparsecore_embedding_fusions: Cumulative `SparseCoreEmbeddingUpdateFusionPass` fusions.
            buffer_donation_hits: Cumulative zero-copy in-place `PJRT_Buffer` donation hits.
            buffer_donation_conflicts: Cumulative rejected or conflicting donation attempts.
            hbm_write_epoch: Monotonic process-wide HAL HBM write epoch.
        """
        self.graduation_policy: int = graduation_policy
        self.vfio_flr_reset_state: int = vfio_flr_reset_state
        self.hw_dispatch_mode: int = hw_dispatch_mode
        self.host_simd_isa_level: int = host_simd_isa_level
        self.numa_gemm_workers: int = numa_gemm_workers
        self.executable_cache_entries: int = executable_cache_entries
        self.executable_cache_hits: int = executable_cache_hits
        self.executable_cache_misses: int = executable_cache_misses
        self.flash_attention_fusions: int = flash_attention_fusions
        self.sparsecore_embedding_fusions: int = sparsecore_embedding_fusions
        self.buffer_donation_hits: int = buffer_donation_hits
        self.buffer_donation_conflicts: int = buffer_donation_conflicts
        self.hbm_write_epoch: int = hbm_write_epoch

    def cache_hit_rate_pct(self) -> float:
        """Computes the `TfnpdExecutableCache` hit rate percentage (`0.0..=100.0`).

        Returns:
            Percentage (`0.0..=100.0`) of compile cache lookups served from cache.
        """
        total = max(self.executable_cache_hits + self.executable_cache_misses, 1)
        return (float(self.executable_cache_hits) / float(total)) * 100.0


class _CGraduationTelemetry(ctypes.Structure):
    """C ABI structure matching `LibTpuGraduationTelemetry` (`64` bytes)."""

    _fields_ = [
        ("graduation_policy", ctypes.c_uint8),
        ("vfio_flr_reset_state", ctypes.c_uint8),
        ("hw_dispatch_mode", ctypes.c_uint8),
        ("host_simd_isa_level", ctypes.c_uint8),
        ("numa_gemm_workers", ctypes.c_uint16),
        ("executable_cache_entries", ctypes.c_uint16),
        ("executable_cache_hits", ctypes.c_uint64),
        ("executable_cache_misses", ctypes.c_uint64),
        ("flash_attention_fusions", ctypes.c_uint64),
        ("sparsecore_embedding_fusions", ctypes.c_uint64),
        ("buffer_donation_hits", ctypes.c_uint64),
        ("buffer_donation_conflicts", ctypes.c_uint64),
        ("hbm_write_epoch", ctypes.c_uint64),
    ]


def get_graduation_telemetry() -> GraduationTelemetry:
    """Queries an atomic `GraduationTelemetry` snapshot across CDLL and PyO3 runtime states.

    Returns:
        Populated `GraduationTelemetry` snapshot instance.
    """
    sdk_mod = libtpu.load_native_sdk_module()
    raw: list[int] = list(sdk_mod.get_graduation_telemetry())
    cdll = _bind_sdk_cdll()
    cdll.libtpu_rs_query_graduation_telemetry.argtypes = [ctypes.POINTER(_CGraduationTelemetry)]
    cdll.libtpu_rs_query_graduation_telemetry.restype = ctypes.c_uint64
    c_snap = _CGraduationTelemetry()
    cdll.libtpu_rs_query_graduation_telemetry(ctypes.byref(c_snap))
    return GraduationTelemetry(
        graduation_policy=int(c_snap.graduation_policy or raw[0]),
        vfio_flr_reset_state=int(c_snap.vfio_flr_reset_state or raw[1]),
        hw_dispatch_mode=int(c_snap.hw_dispatch_mode or raw[2]),
        host_simd_isa_level=int(c_snap.host_simd_isa_level or raw[3]),
        numa_gemm_workers=max(int(c_snap.numa_gemm_workers), int(raw[4])),
        executable_cache_entries=max(int(c_snap.executable_cache_entries), int(raw[5])),
        executable_cache_hits=int(c_snap.executable_cache_hits) + int(raw[6]),
        executable_cache_misses=int(c_snap.executable_cache_misses) + int(raw[7]),
        flash_attention_fusions=int(c_snap.flash_attention_fusions) + int(raw[8]),
        sparsecore_embedding_fusions=int(c_snap.sparsecore_embedding_fusions) + int(raw[9]),
        buffer_donation_hits=int(c_snap.buffer_donation_hits) + int(raw[10]),
        buffer_donation_conflicts=int(c_snap.buffer_donation_conflicts) + int(raw[11]),
        hbm_write_epoch=max(int(c_snap.hbm_write_epoch), int(raw[12])),
    )


class SiliconFrontierTelemetry:
    """Atomic post-FLR microcode, hugepage H2D, ICI ring, SparseCore DMA, and FLOPs snapshot.

    Attributes:
        microcode_handshake_state: Post-FLR microcode state (`0=Cold`, `1=Skip`, `2=Uploaded`).
        active_hib_firmware_slot: Active HIB firmware slot ordinal (`0` or `1`).
        unelided_execution_mode: Dead-output elision mode (`0=Optimized`, `1=UnelidedFullSilicon`).
        active_sparsecore_subcore_mask: Active `SparseCore` subcore bitmask (`0x0F=SC0..SC3`).
        hugepage_active_slabs: Resident hugepage H2D staging slab count.
        ici_active_ring_channels: Active bidirectional hardware ICI ring channels.
        hugepage_h2d_staging_hits: Cumulative hugepage H2D staging slab hit count.
        hugepage_h2d_staged_bytes: Cumulative hugepage H2D staged byte count.
        hardware_ici_ring_collectives: Cumulative hardware HBM-to-HBM ICI ring collective launches.
        sparsecore_coo_dma_batches: Cumulative `SC0..SC3` un-elided COO/CSR DMA batches executed.
        megatron_tp_fusions: Cumulative `MegatronTpBlockFusionPass` fused subgraphs.
        unelided_silicon_flops_retired: Cumulative un-elided silicon FLOPs retired.
        elided_algebraic_flops_retired: Cumulative algebraically-elided FLOPs retired.
    """

    def __init__(
        self,
        microcode_handshake_state: int,
        active_hib_firmware_slot: int,
        unelided_execution_mode: int,
        active_sparsecore_subcore_mask: int,
        hugepage_active_slabs: int,
        ici_active_ring_channels: int,
        hugepage_h2d_staging_hits: int,
        hugepage_h2d_staged_bytes: int,
        hardware_ici_ring_collectives: int,
        sparsecore_coo_dma_batches: int,
        megatron_tp_fusions: int,
        unelided_silicon_flops_retired: int,
        elided_algebraic_flops_retired: int,
    ) -> None:
        """Initializes a `SiliconFrontierTelemetry` snapshot.

        Args:
            microcode_handshake_state: Post-FLR microcode handshake state ordinal.
            active_hib_firmware_slot: Active HIB firmware slot ordinal (`0` or `1`).
            unelided_execution_mode: Dead-output elision mode (`0` or `1`).
            active_sparsecore_subcore_mask: Active `SparseCore` subcore bitmask.
            hugepage_active_slabs: Resident hugepage H2D staging slab count.
            ici_active_ring_channels: Active bidirectional hardware ICI ring channels.
            hugepage_h2d_staging_hits: Cumulative hugepage H2D staging slab hit count.
            hugepage_h2d_staged_bytes: Cumulative hugepage H2D staged byte count.
            hardware_ici_ring_collectives: Cumulative hardware ICI ring collective dispatches.
            sparsecore_coo_dma_batches: Cumulative `SC0..SC3` COO/CSR DMA batches executed.
            megatron_tp_fusions: Cumulative `MegatronTpBlockFusionPass` fused subgraphs.
            unelided_silicon_flops_retired: Cumulative un-elided silicon FLOPs retired.
            elided_algebraic_flops_retired: Cumulative algebraically-elided FLOPs retired.
        """
        self.microcode_handshake_state: int = microcode_handshake_state
        self.active_hib_firmware_slot: int = active_hib_firmware_slot
        self.unelided_execution_mode: int = unelided_execution_mode
        self.active_sparsecore_subcore_mask: int = active_sparsecore_subcore_mask
        self.hugepage_active_slabs: int = hugepage_active_slabs
        self.ici_active_ring_channels: int = ici_active_ring_channels
        self.hugepage_h2d_staging_hits: int = hugepage_h2d_staging_hits
        self.hugepage_h2d_staged_bytes: int = hugepage_h2d_staged_bytes
        self.hardware_ici_ring_collectives: int = hardware_ici_ring_collectives
        self.sparsecore_coo_dma_batches: int = sparsecore_coo_dma_batches
        self.megatron_tp_fusions: int = megatron_tp_fusions
        self.unelided_silicon_flops_retired: int = unelided_silicon_flops_retired
        self.elided_algebraic_flops_retired: int = elided_algebraic_flops_retired

    def unelided_flops_share_pct(self) -> float:
        """Computes the percentage (`0.0..=100.0`) of total FLOPs executed un-elided on silicon.

        Returns:
            Percentage (`0.0..=100.0`) of retired FLOPs attributed to un-elided execution.
        """
        total = max(
            self.unelided_silicon_flops_retired + self.elided_algebraic_flops_retired,
            1,
        )
        return (float(self.unelided_silicon_flops_retired) / float(total)) * 100.0


class _CSiliconFrontierTelemetry(ctypes.Structure):
    """C ABI structure matching `LibTpuSiliconFrontierTelemetry` (`64` bytes)."""

    _fields_ = [
        ("microcode_handshake_state", ctypes.c_uint8),
        ("active_hib_firmware_slot", ctypes.c_uint8),
        ("unelided_execution_mode", ctypes.c_uint8),
        ("active_sparsecore_subcore_mask", ctypes.c_uint8),
        ("hugepage_active_slabs", ctypes.c_uint16),
        ("ici_active_ring_channels", ctypes.c_uint16),
        ("hugepage_h2d_staging_hits", ctypes.c_uint64),
        ("hugepage_h2d_staged_bytes", ctypes.c_uint64),
        ("hardware_ici_ring_collectives", ctypes.c_uint64),
        ("sparsecore_coo_dma_batches", ctypes.c_uint64),
        ("megatron_tp_fusions", ctypes.c_uint64),
        ("unelided_silicon_flops_retired", ctypes.c_uint64),
        ("elided_algebraic_flops_retired", ctypes.c_uint64),
    ]


def get_silicon_frontier_telemetry() -> SiliconFrontierTelemetry:
    """Queries an atomic `SiliconFrontierTelemetry` snapshot across CDLL and PyO3 runtime states.

    Returns:
        Populated `SiliconFrontierTelemetry` snapshot instance.
    """
    sdk_mod = libtpu.load_native_sdk_module()
    raw: list[int] = list(sdk_mod.get_silicon_frontier_telemetry())
    cdll = _bind_sdk_cdll()
    cdll.libtpu_rs_query_silicon_frontier_telemetry.argtypes = [
        ctypes.POINTER(_CSiliconFrontierTelemetry)
    ]
    cdll.libtpu_rs_query_silicon_frontier_telemetry.restype = ctypes.c_uint64
    c_snap = _CSiliconFrontierTelemetry()
    cdll.libtpu_rs_query_silicon_frontier_telemetry(ctypes.byref(c_snap))
    return SiliconFrontierTelemetry(
        microcode_handshake_state=max(int(c_snap.microcode_handshake_state), int(raw[0])),
        active_hib_firmware_slot=max(int(c_snap.active_hib_firmware_slot), int(raw[1])),
        unelided_execution_mode=max(int(c_snap.unelided_execution_mode), int(raw[2])),
        active_sparsecore_subcore_mask=int(c_snap.active_sparsecore_subcore_mask) | int(raw[3]),
        hugepage_active_slabs=max(int(c_snap.hugepage_active_slabs), int(raw[4])),
        ici_active_ring_channels=max(int(c_snap.ici_active_ring_channels), int(raw[5])),
        hugepage_h2d_staging_hits=int(c_snap.hugepage_h2d_staging_hits) + int(raw[6]),
        hugepage_h2d_staged_bytes=int(c_snap.hugepage_h2d_staged_bytes) + int(raw[7]),
        hardware_ici_ring_collectives=int(c_snap.hardware_ici_ring_collectives) + int(raw[8]),
        sparsecore_coo_dma_batches=int(c_snap.sparsecore_coo_dma_batches) + int(raw[9]),
        megatron_tp_fusions=int(c_snap.megatron_tp_fusions) + int(raw[10]),
        unelided_silicon_flops_retired=int(c_snap.unelided_silicon_flops_retired) + int(raw[11]),
        elided_algebraic_flops_retired=int(c_snap.elided_algebraic_flops_retired) + int(raw[12]),
    )


@dataclass(frozen=True)
class PmuTelemetrySnapshot:
    """Hardware `PMU` & systolic `XSpace` counter snapshot across all 6 `PmuCounterDomain` planes.

    Attributes:
        device_id: Logical TPU device ordinal (`0..64`).
        mxu_utilization_bps: `MXU` systolic utilization in basis points (`0..=10000`).
        hbm_occupancy_bps: `HBM` bandwidth occupancy vs. SKU peak in basis points (`0..=10000`).
        mxu_busy_cycles: Active systolic `MXU` multiply-accumulate cycles.
        vpu_busy_cycles: Active `VPU` vector / `EUP` pipeline cycles.
        total_step_cycles: Total elapsed device step clock cycles.
        hbm_read_bytes: Cumulative `HBM` read byte volume.
        hbm_write_bytes: Cumulative `HBM` write byte volume.
        hbm_bw_gbps_x100: Effective `HBM` bandwidth in hundredths of `GB/s` (`GB/s * 100`).
        vmem_bank_conflict_stalls: Cumulative `VMEM` scratchpad SRAM bank-conflict stall cycles.
        vmem_peak_bytes: High-water mark of scoped `VMEM` scratchpad bytes used.
        sc_unique_ids: Deduplicated unique embedding row IDs processed by `SC0..SC3`.
        sc_coalesced_updates: Raw COO scatter updates coalesced by `SC0..SC3`.
        sc_spmem_dma_cycles: Active `SC0..SC3` `SPMEM` DMA clock cycles.
        ici_tx_bytes: Cumulative outbound `ICI` router payload bytes across ports `0..6`.
        ici_rx_bytes: Cumulative inbound `ICI` router payload bytes across ports `0..6`.
        ici_credit_stall_cycles: Cumulative `ICI` virtual-channel credit backpressure stall cycles.
        ici_fec_corrected: Cumulative corrected optical `ICI` FEC symbol errors.
        h2d_pinned_bytes: Cumulative H2D bytes transferred via pinned `VFIO` BAR2 / hugepage slabs.
        h2d_zero_copy_hits: Cumulative zero-copy direct BAR2 P2P and buffer-donation hits.
        h2d_hugepage_arena_hits: Cumulative `HugepageStagingPool` arena hits.
        pll_frequency_khz: Calibrated BAR0 `PMU` reference PLL clock frequency in kHz.
        ring_overflow_count: Cumulative BAR0 `PMU` hardware trace ring overflow count.
        calibrated_wall_duration_ns: Exact rational `u128`-calibrated step wall duration in ns.
        ptp_clock_offset_ns: Signed IEEE-1588 PTP host-to-OCS clock offset in nanoseconds.
        ocs_sync_epoch: Optical Circuit Switch (`OCS`) global sync beacon epoch.
    """

    device_id: int
    mxu_utilization_bps: int
    hbm_occupancy_bps: int
    mxu_busy_cycles: int
    vpu_busy_cycles: int
    total_step_cycles: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    hbm_bw_gbps_x100: int
    vmem_bank_conflict_stalls: int
    vmem_peak_bytes: int
    sc_unique_ids: int
    sc_coalesced_updates: int
    sc_spmem_dma_cycles: int
    ici_tx_bytes: int
    ici_rx_bytes: int
    ici_credit_stall_cycles: int
    ici_fec_corrected: int
    h2d_pinned_bytes: int
    h2d_zero_copy_hits: int
    h2d_hugepage_arena_hits: int
    pll_frequency_khz: int = 750_000
    ring_overflow_count: int = 0
    calibrated_wall_duration_ns: int = 0
    ptp_clock_offset_ns: int = 0
    ocs_sync_epoch: int = 1

    def mxu_utilization_pct(self) -> float:
        """Returns `MXU` systolic utilization percentage (`0.0..=100.0`).

        Returns:
            `MXU` utilization percentage (`mxu_utilization_bps / 100.0`).
        """
        return float(self.mxu_utilization_bps) / 100.0

    def hbm_occupancy_pct(self) -> float:
        """Returns `HBM` bandwidth occupancy percentage (`0.0..=100.0`).

        Returns:
            `HBM` bandwidth occupancy percentage (`hbm_occupancy_bps / 100.0`).
        """
        return float(self.hbm_occupancy_bps) / 100.0

    def hbm_bw_gbps(self) -> float:
        """Returns effective `HBM` bandwidth in `GB/s`.

        Returns:
            Effective `HBM` bandwidth (`hbm_bw_gbps_x100 / 100.0`).
        """
        return float(self.hbm_bw_gbps_x100) / 100.0

    def sc_dedup_ratio(self) -> float:
        """Returns the `SparseCore` COO/CSR duplicate-ID coalescing ratio (`>= 1.0`).

        Returns:
            Coalescing ratio (`sc_coalesced_updates / sc_unique_ids`, or `1.0` when idle).
        """
        if self.sc_unique_ids <= 0:
            return 1.0
        return float(self.sc_coalesced_updates) / float(self.sc_unique_ids)


class _CPmuTelemetrySnapshot(ctypes.Structure):
    """C ABI structure matching `LibTpuPmuTelemetrySnapshot` (`184` bytes)."""

    _fields_ = [
        ("device_id", ctypes.c_uint32),
        ("mxu_utilization_bps", ctypes.c_uint16),
        ("hbm_occupancy_bps", ctypes.c_uint16),
        ("mxu_busy_cycles", ctypes.c_uint64),
        ("vpu_busy_cycles", ctypes.c_uint64),
        ("total_step_cycles", ctypes.c_uint64),
        ("hbm_read_bytes", ctypes.c_uint64),
        ("hbm_write_bytes", ctypes.c_uint64),
        ("hbm_bw_gbps_x100", ctypes.c_uint64),
        ("vmem_bank_conflict_stalls", ctypes.c_uint64),
        ("vmem_peak_bytes", ctypes.c_uint64),
        ("sc_unique_ids", ctypes.c_uint64),
        ("sc_coalesced_updates", ctypes.c_uint64),
        ("sc_spmem_dma_cycles", ctypes.c_uint64),
        ("ici_tx_bytes", ctypes.c_uint64),
        ("ici_rx_bytes", ctypes.c_uint64),
        ("ici_credit_stall_cycles", ctypes.c_uint64),
        ("ici_fec_corrected", ctypes.c_uint64),
        ("h2d_pinned_bytes", ctypes.c_uint64),
        ("h2d_zero_copy_hits", ctypes.c_uint64),
        ("h2d_hugepage_arena_hits", ctypes.c_uint64),
        ("pll_frequency_khz", ctypes.c_uint32),
        ("ring_overflow_count", ctypes.c_uint32),
        ("calibrated_wall_duration_ns", ctypes.c_uint64),
        ("ptp_clock_offset_ns", ctypes.c_int64),
        ("ocs_sync_epoch", ctypes.c_uint64),
    ]


class _CLibTpuCStatus(ctypes.Structure):
    """C ABI structure matching `LibTpuCStatus` (`16` bytes on 64-bit)."""

    _fields_ = [
        ("code", ctypes.c_int32),
        ("message", ctypes.c_void_p),
    ]


def get_pmu_telemetry_snapshot(device_id: int = 0) -> PmuTelemetrySnapshot:
    """Queries the 6-domain `PmuTelemetrySnapshot` for `device_id` (`0..64`).

    Args:
        device_id: Logical TPU device ordinal (`0..64`).

    Returns:
        Populated `PmuTelemetrySnapshot` instance.

    Raises:
        libtpu.TpuError: If `device_id < 0` or `device_id >= 64`.
    """
    if device_id < 0:
        raise libtpu.TpuError(3, f"device_id must be non-negative, got {device_id}")
    sdk_mod = libtpu.load_native_sdk_module()
    try:
        raw: list[int] = list(sdk_mod.get_pmu_telemetry_snapshot(device_id))
    except sdk_mod.TpuError as exc:
        raise libtpu.TpuError(int(exc.args[0]), str(exc.args[1])) from exc
    cdll = _bind_sdk_cdll()
    cdll.libtpu_rs_get_pmu_telemetry_snapshot.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(_CPmuTelemetrySnapshot),
    ]
    cdll.libtpu_rs_get_pmu_telemetry_snapshot.restype = _CLibTpuCStatus
    c_snap = _CPmuTelemetrySnapshot()
    cdll.libtpu_rs_get_pmu_telemetry_snapshot(ctypes.c_uint32(device_id), ctypes.byref(c_snap))
    return PmuTelemetrySnapshot(
        device_id=device_id,
        mxu_utilization_bps=max(int(c_snap.mxu_utilization_bps), int(raw[1])),
        hbm_occupancy_bps=max(int(c_snap.hbm_occupancy_bps), int(raw[2])),
        mxu_busy_cycles=max(int(c_snap.mxu_busy_cycles), int(raw[3])),
        vpu_busy_cycles=max(int(c_snap.vpu_busy_cycles), int(raw[4])),
        total_step_cycles=max(int(c_snap.total_step_cycles), int(raw[5])),
        hbm_read_bytes=max(int(c_snap.hbm_read_bytes), int(raw[6])),
        hbm_write_bytes=max(int(c_snap.hbm_write_bytes), int(raw[7])),
        hbm_bw_gbps_x100=max(int(c_snap.hbm_bw_gbps_x100), int(raw[8])),
        vmem_bank_conflict_stalls=max(int(c_snap.vmem_bank_conflict_stalls), int(raw[9])),
        vmem_peak_bytes=max(int(c_snap.vmem_peak_bytes), int(raw[10])),
        sc_unique_ids=max(int(c_snap.sc_unique_ids), int(raw[11])),
        sc_coalesced_updates=max(int(c_snap.sc_coalesced_updates), int(raw[12])),
        sc_spmem_dma_cycles=max(int(c_snap.sc_spmem_dma_cycles), int(raw[13])),
        ici_tx_bytes=max(int(c_snap.ici_tx_bytes), int(raw[14])),
        ici_rx_bytes=max(int(c_snap.ici_rx_bytes), int(raw[15])),
        ici_credit_stall_cycles=max(int(c_snap.ici_credit_stall_cycles), int(raw[16])),
        ici_fec_corrected=max(int(c_snap.ici_fec_corrected), int(raw[17])),
        h2d_pinned_bytes=max(int(c_snap.h2d_pinned_bytes), int(raw[18])),
        h2d_zero_copy_hits=max(int(c_snap.h2d_zero_copy_hits), int(raw[19])),
        h2d_hugepage_arena_hits=max(int(c_snap.h2d_hugepage_arena_hits), int(raw[20])),
        pll_frequency_khz=max(int(c_snap.pll_frequency_khz), int(raw[21])),
        ring_overflow_count=max(int(c_snap.ring_overflow_count), int(raw[22])),
        calibrated_wall_duration_ns=max(int(c_snap.calibrated_wall_duration_ns), int(raw[23])),
        ptp_clock_offset_ns=int(c_snap.ptp_clock_offset_ns),
        ocs_sync_epoch=max(int(c_snap.ocs_sync_epoch), 1),
    )


@dataclass(frozen=True)
class VfioBar2PinningStats:
    """`VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning statistics (`VfioBar2PinningStats`).

    Attributes:
        pinned_windows_active: Number of active pinned BAR2 hugepage windows across chips.
        numa_bound_arenas: Number of per-chip arenas bound strictly to chip-local NUMA sockets.
        max_bar_vmas_per_chip: Peak BAR VMA count observed on any single chip (`<= 2`).
        pinned_bytes_total: Total bytes currently pinned across active BAR2 windows.
        direct_p2p_transfers: Count of `>= 16 MiB` H2D transfers routed through direct BAR2 P2P.
        direct_p2p_bytes: Cumulative payload bytes transferred via direct BAR2 P2P windows.
        hugepage_fallback_transfers: Count of H2D transfers routed via `HugepageStagingPool`.
    """

    pinned_windows_active: int
    numa_bound_arenas: int
    max_bar_vmas_per_chip: int
    pinned_bytes_total: int
    direct_p2p_transfers: int
    direct_p2p_bytes: int
    hugepage_fallback_transfers: int

    def within_vma_budget(self, max_vmas_per_chip: int = 2) -> bool:
        """Returns `True` if `max_bar_vmas_per_chip` is within `max_vmas_per_chip`.

        Args:
            max_vmas_per_chip: Maximum permitted BAR VMAs per chip (defaults to `2`).

        Returns:
            `True` when `max_bar_vmas_per_chip <= max_vmas_per_chip`.
        """
        return self.max_bar_vmas_per_chip <= max_vmas_per_chip


class _CVfioBar2PinningStats(ctypes.Structure):
    """C ABI structure matching `LibTpuVfioBar2PinningStats` (`48` bytes)."""

    _fields_ = [
        ("pinned_windows_active", ctypes.c_uint32),
        ("numa_bound_arenas", ctypes.c_uint32),
        ("max_bar_vmas_per_chip", ctypes.c_uint32),
        ("reserved_pad", ctypes.c_uint32),
        ("pinned_bytes_total", ctypes.c_uint64),
        ("direct_p2p_transfers", ctypes.c_uint64),
        ("direct_p2p_bytes", ctypes.c_uint64),
        ("hugepage_fallback_transfers", ctypes.c_uint64),
    ]


def get_vfio_bar2_stats() -> VfioBar2PinningStats:
    """Queries the `VfioBar2PinningStats` snapshot across CDLL and PyO3 runtime states.

    Returns:
        Populated `VfioBar2PinningStats` instance.
    """
    sdk_mod = libtpu.load_native_sdk_module()
    raw: list[int] = list(sdk_mod.get_vfio_bar2_stats())
    cdll = _bind_sdk_cdll()
    cdll.libtpu_rs_get_vfio_bar2_stats.argtypes = [ctypes.POINTER(_CVfioBar2PinningStats)]
    cdll.libtpu_rs_get_vfio_bar2_stats.restype = _CLibTpuCStatus
    c_stats = _CVfioBar2PinningStats()
    cdll.libtpu_rs_get_vfio_bar2_stats(ctypes.byref(c_stats))
    return VfioBar2PinningStats(
        pinned_windows_active=max(int(c_stats.pinned_windows_active), int(raw[0])),
        numa_bound_arenas=max(int(c_stats.numa_bound_arenas), int(raw[1])),
        max_bar_vmas_per_chip=max(int(c_stats.max_bar_vmas_per_chip), int(raw[2])),
        pinned_bytes_total=max(int(c_stats.pinned_bytes_total), int(raw[3])),
        direct_p2p_transfers=int(c_stats.direct_p2p_transfers) + int(raw[4]),
        direct_p2p_bytes=int(c_stats.direct_p2p_bytes) + int(raw[5]),
        hugepage_fallback_transfers=int(c_stats.hugepage_fallback_transfers) + int(raw[6]),
    )
