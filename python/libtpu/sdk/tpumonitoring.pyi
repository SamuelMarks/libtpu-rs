"""Type stubs for `libtpu.sdk.tpumonitoring`."""

import types
from collections.abc import Sequence

class ChipCoordinates:
    """3D torus coordinates and host placement of a physical TPU chip.

    Attributes:
        hostname: Host worker name owning the chip.
        chip_index: Local zero-based chip index on the host.
        coordinates: 3D Cartesian torus coordinates `[x, y, z]`.
    """

    hostname: str
    chip_index: int
    coordinates: list[int]
    def __init__(self, hostname: str, chip_index: int, coordinates: Sequence[int]) -> None:
        """Initializes a `ChipCoordinates` record.

        Args:
            hostname: Host worker name owning the chip.
            chip_index: Local zero-based chip index on the host.
            coordinates: 3D Cartesian torus coordinates `[x, y, z]`.
        """
        ...

class LibtpuSdkMetric:
    """Telemetry metric snapshot returned by `LibtpuSdk_GetMetric`.

    Attributes:
        _description: Human-readable metric description.
        _values: Per-chip string-formatted metric readings.
    """

    def __init__(self, description: str, values: Sequence[str]) -> None:
        """Initializes a `LibtpuSdkMetric` with description and per-device readings.

        Args:
            description: Human-readable description of the telemetry metric.
            values: Sequence of per-chip metric value strings.
        """
        ...

    def help(self) -> str:
        """Returns the human-readable description of this telemetry metric."""
        ...

    def description(self) -> str:
        """Returns the human-readable description of this telemetry metric (`description()`)."""
        ...

    def data(self) -> list[str]:
        """Returns the list of per-chip string values for this telemetry metric."""
        ...

class SdkClient:
    """RAII wrapper around a `LibtpuSdk_Client` handle."""

    def __init__(self) -> None:
        """Creates a new `LibtpuSdk_Client` via `GetLibtpuSdkApi()`."""
        ...

    def get_metric(self, metric_name: str) -> LibtpuSdkMetric:
        """Queries a telemetry metric by name via `LibtpuSdk_GetMetric`.

        Args:
            metric_name: Fully-qualified metric name (e.g., `"tpu.runtime.hbm.usage_bytes"`).
        """
        ...

    def get_core_state_summary(self, include_hlo_info: bool = False) -> str:
        """Returns a human-readable summary of all TensorCore states (`tpuz`).

        Args:
            include_hlo_info: Whether to include active HLO module names in the summary.
        """
        ...

    def close(self) -> None:
        """Destroys the underlying `LibtpuSdk_Client` handle."""
        ...

    def __enter__(self) -> SdkClient:
        """Enters a context manager block returning `self`."""
        ...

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
        ...

def list_supported_metrics() -> list[str]:
    """Returns the sorted list of telemetry metric names supported by `libtpu.sdk`."""
    ...

Metric = LibtpuSdkMetric

def list_metric_names() -> list[str]:
    """Returns the sorted list of telemetry metric names supported by `libtpu.sdk`."""
    ...

def get_chip_info() -> list[ChipCoordinates]:
    """Returns the 3D torus `ChipCoordinates` for all TPU chips on the slice."""
    ...

def get_metric(metric_name: str) -> LibtpuSdkMetric:
    """Queries a telemetry metric by name using a transient `SdkClient`.

    Args:
        metric_name: Fully-qualified telemetry metric identifier.
    """
    ...

def get_chip_coordinates() -> list[ChipCoordinates]:
    """Returns the 3D torus `ChipCoordinates` for all TPU chips on the slice."""
    ...

def get_core_state_summary(include_hlo_info: bool = False) -> str:
    """Returns a formatted TensorCore execution state summary (`tpuz`).

    Args:
        include_hlo_info: Whether to include HLO fusion metadata in the summary.
    """
    ...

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

    sequencer_ready_mask: int
    ici_link_health_bits: int
    ici_fec_symbol_errors: int
    ici_credit_stall_cycles: int
    ici_bypass_reroutes: int
    sparsecore_subcore_active_mask: int
    sparsecore_dispatches: int
    sparsecore_cycles: int
    autotuner_cache_hits: int
    autotuner_cache_misses: int
    autotuner_candidates_evaluated: int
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
        ...

    def sparsecore_utilization_pct(self) -> float:
        """Computes active `SparseCore` subcore utilization percentage across `SC0..SC3`."""
        ...

def get_phase5_telemetry() -> Phase5Telemetry:
    """Queries an atomic `Phase5Telemetry` snapshot from `SharedTpuRuntimeState`."""
    ...
