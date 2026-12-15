"""Type stubs for `libtpu.sdk.tpumonitoring`."""

import types
from collections.abc import Sequence
from dataclasses import dataclass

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

    graduation_policy: int
    vfio_flr_reset_state: int
    hw_dispatch_mode: int
    host_simd_isa_level: int
    numa_gemm_workers: int
    executable_cache_entries: int
    executable_cache_hits: int
    executable_cache_misses: int
    flash_attention_fusions: int
    sparsecore_embedding_fusions: int
    buffer_donation_hits: int
    buffer_donation_conflicts: int
    hbm_write_epoch: int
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
        ...

    def cache_hit_rate_pct(self) -> float:
        """Computes the `TfnpdExecutableCache` hit rate percentage (`0.0..=100.0`)."""
        ...

def get_graduation_telemetry() -> GraduationTelemetry:
    """Queries an atomic `GraduationTelemetry` snapshot from `SharedTpuRuntimeState`."""
    ...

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

    microcode_handshake_state: int
    active_hib_firmware_slot: int
    unelided_execution_mode: int
    active_sparsecore_subcore_mask: int
    hugepage_active_slabs: int
    ici_active_ring_channels: int
    hugepage_h2d_staging_hits: int
    hugepage_h2d_staged_bytes: int
    hardware_ici_ring_collectives: int
    sparsecore_coo_dma_batches: int
    megatron_tp_fusions: int
    unelided_silicon_flops_retired: int
    elided_algebraic_flops_retired: int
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
        ...

    def unelided_flops_share_pct(self) -> float:
        """Computes the percentage (`0.0..=100.0`) of total FLOPs executed un-elided on silicon."""
        ...

def get_silicon_frontier_telemetry() -> SiliconFrontierTelemetry:
    """Queries an atomic `SiliconFrontierTelemetry` snapshot from `SharedTpuRuntimeState`."""
    ...

@dataclass(frozen=True)
class PmuTelemetrySnapshot:
    """Hardware `PMU` & systolic `XSpace` snapshot across all 6 `PmuCounterDomain` planes."""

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
    pll_frequency_khz: int = ...
    ring_overflow_count: int = ...
    calibrated_wall_duration_ns: int = ...
    ptp_clock_offset_ns: int = ...
    ocs_sync_epoch: int = ...
    def mxu_utilization_pct(self) -> float:
        """Returns `MXU` systolic utilization percentage (`0.0..=100.0`)."""
        ...

    def hbm_occupancy_pct(self) -> float:
        """Returns `HBM` bandwidth occupancy percentage (`0.0..=100.0`)."""
        ...

    def hbm_bw_gbps(self) -> float:
        """Returns effective `HBM` bandwidth in `GB/s`."""
        ...

    def sc_dedup_ratio(self) -> float:
        """Returns the `SparseCore` COO/CSR duplicate-ID coalescing ratio (`>= 1.0`)."""
        ...

def get_pmu_telemetry_snapshot(device_id: int = 0) -> PmuTelemetrySnapshot:
    """Queries the 6-domain `PmuTelemetrySnapshot` for `device_id` (`0..64`).

    Args:
        device_id: Logical TPU device ordinal (`0..64`).
    """
    ...

@dataclass(frozen=True)
class VfioBar2PinningStats:
    """`VFIO_IOMMU_MAP_DMA` / `GASKET` BAR2 hugepage pinning statistics (`VfioBar2PinningStats`)."""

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
        """
        ...

def get_vfio_bar2_stats() -> VfioBar2PinningStats:
    """Queries the `VfioBar2PinningStats` snapshot across CDLL and PyO3 runtime states."""
    ...
