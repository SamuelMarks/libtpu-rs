"""Type stubs for `libtpu.sdk.diagnostics`."""

import os
from typing import TypedDict

from libtpu.sdk.tpumonitoring import PmuTelemetrySnapshot

class _CompilerMetadataRequired(TypedDict):
    """Required fields of `CompilerMetadataReport`."""

    program_id: int
    replica_count: int
    num_cores_per_replica: int
    is_haltless: bool
    executable_size: int
    optimized_hlo_instruction_count: int
    module_name: str
    executable_fingerprint: str

class CompilerMetadataReport(_CompilerMetadataRequired, total=False):
    """Sanitized compiler metadata dictionary returned by `read_compiler_metadata` (`0.0.55`)."""

    linker_fixup_kind: str

class CoreIdentifierDict(TypedDict):
    """Parsed `TpuCoreIdentifier` dictionary in `CoreStateSummaryDict`."""

    global_core_id: int
    chip_id: int
    core_on_chip_type: str
    core_on_chip_index: int

class _SequencerInfoRequired(TypedDict):
    """Required fields of `SequencerInfoDict`."""

    sequencer_type: str
    sequencer_index: int

class SequencerInfoDict(_SequencerInfoRequired, total=False):
    """Parsed `SequencerInfo` dictionary in `CoreStateSummaryDict`."""

    pc: int
    tag: int
    tracemark: int
    program_id: int
    run_id: int
    hlo_location: str
    hlo_detailed_info: str

class QueuedProgramInfoDict(TypedDict):
    """Parsed `QueuedProgramInfo` dictionary in `CoreStateSummaryDict`."""

    run_id: int
    launch_id: int
    program_fingerprint: bytes

class CompletedProgramInfoDict(TypedDict):
    """Parsed `CompletedProgramInfo` dictionary in `CoreStateSummaryDict`."""

    run_id: int
    launch_id: int
    name: str
    program_fingerprint: bytes

class _CoreStateSummaryRequired(TypedDict):
    """Required fields of `CoreStateSummaryDict`."""

    core_id: CoreIdentifierDict
    xdb_server_running: bool
    sequencer_info: list[SequencerInfoDict]
    queued_program_info: list[QueuedProgramInfoDict]
    recent_completions: list[CompletedProgramInfoDict]

class CoreStateSummaryDict(_CoreStateSummaryRequired, total=False):
    """Parsed `CurrentCoreStateSummary` dictionary in `StallSummaryReportDict`."""

    program_fingerprint: bytes
    launch_id: int
    error_message: str

class StallTriggerInfoDict(TypedDict):
    """Parsed `StallTriggerInfo` dictionary in `StallArtifactMetadataDict`."""

    source: str
    description: str
    timeout_ms: int
    posted_host_id: int
    trigger_time_unix_micros: int

class _StallArtifactMetadataRequired(TypedDict):
    """Required fields of `StallArtifactMetadataDict`."""

    harvest_start_time_unix_micros: int
    harvest_end_time_unix_micros: int
    hostname: str
    pid: int
    local_host_id: int
    host_count: int
    chips_per_host: int
    libtpu_build: str
    triggers: list[StallTriggerInfoDict]

class StallArtifactMetadataDict(_StallArtifactMetadataRequired, total=False):
    """Parsed `StallArtifactMetadata` dictionary in `StallSummaryReportDict`."""

    launch_id: int

class _StallSummariesOptional(TypedDict, total=False):
    """Optional `artifact_metadata` field for `StallSummaryReportDict`."""

    artifact_metadata: StallArtifactMetadataDict

class StallSummaryReportDict(_StallSummariesOptional):
    """Stall summary dictionary returned by `read_stall_summaries`."""

    core_states: dict[str, CoreStateSummaryDict]

StallSummariesReport = StallSummaryReportDict

class CoreDumpMachineInfo(TypedDict):
    """Machine metadata block in `CoreDumpReport`."""

    machine_name: str
    kernel_version: str
    reason_for_collection: str

class CoreDumpTimestamps(TypedDict):
    """Timestamp block in `CoreDumpReport`."""

    collection_start_sec: int
    collection_end_sec: int
    boot_time_sec: int
    device_start_sec: int

class CoreDumpHardware(TypedDict):
    """Hardware power-state block in `CoreDumpReport`."""

    pstate: list[int]

class CoreDumpCoreStateEntry(TypedDict):
    """Parsed scalar PC core state entry in `CoreDumpReport`."""

    core_type: str
    core_id: int
    pc: int
    hlo_name: str

class CoreDumpAnalyzerReport(TypedDict):
    """Analyzer report entry in `CoreDumpReport`."""

    analyzer_name: str
    category: str
    tag: str
    message: str

class CoreDumpReport(TypedDict):
    """Sanitized core dump dictionary returned by `read_core_dump`."""

    machine_info: CoreDumpMachineInfo
    timestamps: CoreDumpTimestamps
    hardware: CoreDumpHardware
    core_states: list[CoreDumpCoreStateEntry]
    analyzer_reports: list[CoreDumpAnalyzerReport]

def riegeli_highwayhash64(data: bytes) -> int:
    """Computes Google HighwayHash64 over `data` using the canonical Riegeli 256-bit key.

    Args:
        data: Input byte buffer to hash.
    """
    ...

def decode_linker_fixup_options(data: bytes) -> str:
    """Decodes a `0.0.55` `LinkerFixupOptions` (`compiler_metadata_options.proto`) submessage.

    Args:
        data: Wire-encoded `platforms_deepsea.jellyfish.xdb.LinkerFixupOptions` bytes.

    Returns:
        Canonical `LinkerFixupOptions.FixupKind` enum name.
    """
    ...

def read_compiler_metadata(path: str | os.PathLike[str]) -> CompilerMetadataReport:
    """Read a `CompilerMetadata` binary proto and extract sanitized fields.

    Args:
        path: Path to the `tpu_compiler_metadata_*.pb` file.
    """
    ...

def evaluate_stepwatch_pmu_stall_triggers(
    snapshot: PmuTelemetrySnapshot,
    *,
    vmem_conflict_stall_threshold: int = 10_000,
    ici_credit_stall_threshold: int = 10_000,
) -> list[StallTriggerInfoDict]:
    """Evaluates hardware `PMU` stall thresholds into `Stepwatch` `StallTriggerInfoDict` records.

    Args:
        snapshot: Sampled per-chip `PmuTelemetrySnapshot`.
        vmem_conflict_stall_threshold: Minimum `vmem_bank_conflict_stalls` to emit a trigger.
        ici_credit_stall_threshold: Minimum `ici_credit_stall_cycles` to emit a trigger.
    """
    ...

def read_stall_summaries(
    path: str | os.PathLike[str],
    *,
    include_live_pmu_triggers: bool = False,
    vmem_conflict_stall_threshold: int = 10_000,
    ici_credit_stall_threshold: int = 10_000,
) -> StallSummaryReportDict:
    """Read an `AllCoreStateSummaries` proto from disk with optional `Stepwatch` `PMU` checks.

    Args:
        path: Path to the `tpu_stall_summary_*.pb` file.
        include_live_pmu_triggers: Whether to evaluate live hardware `PMU` stall thresholds.
        vmem_conflict_stall_threshold: Minimum `vmem_bank_conflict_stalls` triggering `Stepwatch`.
        ici_credit_stall_threshold: Minimum `ici_credit_stall_cycles` triggering `Stepwatch`.
    """
    ...

def read_core_dump(path: str | os.PathLike[str]) -> CoreDumpReport:
    """Read and sanitize a TPU core dump from a Riegeli or protobuf file.

    Args:
        path: Path to the `tpu_core_dump_*.bin` file.
    """
    ...

def emit_proto_schema(full_message_name: str) -> str:
    """Emits a canonical `proto3` `.proto` schema string from the compiled Rust protobuf descriptor.

    Args:
        full_message_name: Fully-qualified protobuf message name (e.g., `"xla.TileProto"`).
    """
    ...

def protodesc_cold_file_count() -> int:
    """Queries the number of embedded `protodesc_cold` `.proto` descriptors (`293`)."""
    ...

def invoke_coordination_grpc(
    method_path: str,
    payload: bytes,
    compressed: bool = False,
) -> bytes:
    """Invokes a `tensorflow.CoordinationService` RPC method using 5-byte gRPC wire framing.

    Args:
        method_path: HTTP/2 gRPC method path (e.g., `"/tensorflow.CoordinationService/Barrier"`).
        payload: Wire-encoded protobuf request message bytes.
        compressed: Whether the 5-byte gRPC frame compressed flag is set (`1` vs `0`).
    """
    ...

def compute_torus_route_hops(
    src_x: int,
    src_y: int,
    src_z: int,
    dst_x: int,
    dst_y: int,
    dst_z: int,
    wrap_around: bool = True,
) -> int:
    """Computes the shortest 3D Torus optical ICI hop count between two chip coordinates.

    Args:
        src_x: Source X chip coordinate.
        src_y: Source Y chip coordinate.
        src_z: Source Z chip coordinate.
        dst_x: Destination X chip coordinate.
        dst_y: Destination Y chip coordinate.
        dst_z: Destination Z chip coordinate.
        wrap_around: Whether twisted-torus wrap-around links are enabled.
    """
    ...

class ExecutionBackendReport(TypedDict):
    """Execution backend provenance report returned by `query_execution_backend`."""

    backend: str
    pci_attachment: str
    compute_provenance: str
    is_physical_silicon: bool
    is_emulated: bool
    target_mode: str
    pci_devices_detected: int

def query_execution_backend(
    *,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> ExecutionBackendReport:
    """Queries PCIe attachment and truthful tensor compute execution provenance.

    Args:
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.
    """
    ...

def query_pci_attachment(
    *,
    cdll_override: object | None = None,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> str:
    """Queries the physical Linux `PCIe` attachment kind (`PciDeviceAttachmentKind`).

    Args:
        cdll_override: Optional `ctypes.CDLL`-compatible handle for C FFI querying.
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.
    """
    ...

def query_compute_provenance(
    device_id: int = 0,
    *,
    cdll_override: object | None = None,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> str:
    """Queries truthful tensor compute execution provenance (`ComputeExecutionProvenance`).

    Args:
        device_id: Target logical TPU device ordinal (`>= 0`).
        cdll_override: Optional `ctypes.CDLL`-compatible handle for C FFI querying.
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.
    """
    ...

class HostSimdCapabilitiesDict(TypedDict):
    """Host SIMD and emulated-TPU capability snapshot returned by `get_host_simd_capabilities`."""

    simd_isa_level: int
    simd_isa_name: str
    physical_simd_isa_level: int
    physical_simd_isa_name: str
    active_gemm_workers: int
    virtual_chip_count: int
    subteam_threads_per_chip: int
    packed_panel_cache_entries: int
    packed_panel_cache_hits: int
    packed_panel_cache_misses: int
    emulated_hbm_quota_bytes: int
    emulated_hbm_peak_bytes: int
    execution_backend: str
    uses_fused_bf16_pair_gemm: bool

def get_host_simd_capabilities(*, cdll_override: object | None = None) -> HostSimdCapabilitiesDict:
    """Queries the active host SIMD ISA, worker sub-team budget, panel cache, and emulated HBM caps.

    Args:
        cdll_override: Optional `ctypes.CDLL`-compatible object for isolated unit testing.
    """
    ...

__all__ = [
    "CompilerMetadataReport",
    "CompletedProgramInfoDict",
    "CoreDumpAnalyzerReport",
    "CoreDumpCoreStateEntry",
    "CoreDumpHardware",
    "CoreDumpMachineInfo",
    "CoreDumpReport",
    "CoreDumpTimestamps",
    "CoreIdentifierDict",
    "CoreStateSummaryDict",
    "ExecutionBackendReport",
    "HostSimdCapabilitiesDict",
    "QueuedProgramInfoDict",
    "SequencerInfoDict",
    "StallArtifactMetadataDict",
    "StallSummariesReport",
    "StallSummaryReportDict",
    "StallTriggerInfoDict",
    "compute_torus_route_hops",
    "decode_linker_fixup_options",
    "emit_proto_schema",
    "evaluate_stepwatch_pmu_stall_triggers",
    "get_host_simd_capabilities",
    "invoke_coordination_grpc",
    "protodesc_cold_file_count",
    "query_compute_provenance",
    "query_execution_backend",
    "query_pci_attachment",
    "read_compiler_metadata",
    "read_core_dump",
    "read_stall_summaries",
    "riegeli_highwayhash64",
]
