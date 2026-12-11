"""Type stubs for `libtpu.sdk.debug`."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from libtpu.sdk.tpumonitoring import PmuTelemetrySnapshot

@dataclass(frozen=True)
class MegascaleCoreInfo:
    """Physical TPU chip and core location for a MegaScale worker."""

    chip_id: int
    core_idx: int
    physical_location: str

@dataclass(frozen=True)
class MegascaleWorkerInfo:
    """MegaScale worker identity and optional TPU core coordinates."""

    worker_id: str
    hostname: str
    core_info: MegascaleCoreInfo | None

@dataclass(frozen=True)
class MegascaleNetworkLink:
    """Directed DCN/ICI network link between two MegaScale workers."""

    src_worker_id: str
    src_hostname: str
    dst_worker_id: str
    dst_hostname: str

@dataclass(frozen=True)
class MegascaleWorkerError:
    """Per-worker diagnostic error entry inside a MegaScale error digest."""

    worker_id: str
    hostname: str
    error_message: str

@dataclass(frozen=True)
class MegascaleErrorDigestMetadata:
    """Metadata header of a `0.0.54` `MegascaleErrorDigestEvent`."""

    first_error_type: str

@dataclass(frozen=True)
class MegascaleErrorDigestPayload:
    """Payload body of a `0.0.54` `MegascaleErrorDigestEvent`."""

    potential_cause: str
    potential_culprit_workers: tuple[MegascaleWorkerInfo, ...]
    faulty_network_links: tuple[MegascaleNetworkLink, ...]
    error_messages: tuple[MegascaleWorkerError, ...]
    first_error_timestamp_ms: int
    formatted_digest: str

@dataclass(frozen=True)
class MegascaleErrorDigestEvent:
    """Decoded `libtpu==0.0.54` `MegascaleErrorDigestEvent` diagnostic record."""

    metadata: MegascaleErrorDigestMetadata
    payload: MegascaleErrorDigestPayload
    summary: str

def register_debug_callback(cb: Callable[[], None]) -> int:
    """Registers a Python debug callback with `LibtpuSdk_RegisterDebugCallback`.

    Args:
        cb: Zero-argument callable invoked when a debug event triggers.

    Returns:
        Assigned 64-bit integer callback identifier (`callback_id`).
    """
    ...

def register_megascale_digest_callback(
    cb: Callable[[MegascaleErrorDigestEvent], None],
) -> int:
    """Registers a typed `0.0.54` `MegascaleErrorDigestEvent` listener callback.

    Args:
        cb: Callable accepting a decoded `MegascaleErrorDigestEvent`.

    Returns:
        Assigned positive integer callback identifier (`callback_id`).
    """
    ...

def unregister_debug_callback(callback_id: int) -> None:
    """Unregisters a previously registered debug callback via `LibtpuSdk_UnregisterDebugCallback`.

    Args:
        callback_id: Unique callback identifier returned by `register_debug_callback`.
    """
    ...

def build_megascale_error_digest_wire(*, is_sparse: bool = False) -> bytes:
    """Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a `MegascaleErrorDigestEvent`.

    Args:
        is_sparse: When `True`, omits culprit workers, faulty network links, and worker errors.

    Returns:
        Protobuf wire-encoded `DeviceDebugEvent` bytes.
    """
    ...

def decode_megascale_error_digest(
    wire_bytes: bytes,
    *,
    callback_id: int = 0,
) -> MegascaleErrorDigestEvent:
    """Decodes a `0.0.54` `DeviceDebugEvent` or `MegascaleErrorDigestEvent` protobuf payload.

    Args:
        wire_bytes: Protobuf wire bytes containing a `MegascaleErrorDigestEvent`.
        callback_id: Associated debug callback handle for error attribution.

    Returns:
        Strongly-typed `MegascaleErrorDigestEvent` instance.
    """
    ...

def get_last_triggered_megascale_digest() -> MegascaleErrorDigestEvent | None:
    """Returns the most recently triggered `0.0.54` `MegascaleErrorDigestEvent`, if any.

    Returns:
        Most recent `MegascaleErrorDigestEvent` or `None`.
    """
    ...

def synthesize_pmu_stall_megascale_digest(
    snapshot: PmuTelemetrySnapshot | None = None,
    *,
    vmem_conflict_stall_threshold: int = 10_000,
    ici_credit_stall_threshold: int = 10_000,
) -> MegascaleErrorDigestEvent | None:
    """Synthesizes a `0.0.54` `MegascaleErrorDigestEvent` when hardware `PMU` stall thresholds trip.

    Args:
        snapshot: Optional pre-sampled `PmuTelemetrySnapshot` (samples device `0` when `None`).
        vmem_conflict_stall_threshold: Minimum `vmem_bank_conflict_stalls` classifying a VMEM stall.
        ici_credit_stall_threshold: Minimum `ici_credit_stall_cycles` classifying an ICI stall.

    Returns:
        Decoded `MegascaleErrorDigestEvent` if any `PMU` stall threshold was exceeded, else `None`.
    """
    ...

def _trigger_debug_callback_for_test(
    *,
    is_bounds_check_fail: bool = False,
    is_core_dump: bool = False,
    is_fusion: bool = False,
    is_ici_sdc_mismatch: bool = False,
    is_ici_sdc_test_log: bool = False,
    is_ici_sdc_timeout: bool = False,
    is_megascale_error_digest: bool = False,
    is_megascale_error_digest_sparse: bool = False,
    is_sc_mismatch: bool = False,
    is_sdc_mismatch: bool = False,
    is_sdc_nan_inf: bool = False,
    is_sflag_timeout: bool = False,
    is_tpu_stall: bool = False,
    is_tpu_stall_malformed_artifact: bool = False,
    extra_args: Sequence[str] = (),
) -> None:
    """Invokes all currently registered debug callbacks for diagnostic testing.

    Args:
        is_bounds_check_fail: Simulate a `BoundsCheckFailEvent`.
        is_core_dump: Simulate a `CoreDumpEvent`.
        is_fusion: Simulate a `FusionDebugEvent`.
        is_ici_sdc_mismatch: Simulate an `IciSdcMismatchEvent`.
        is_ici_sdc_test_log: Simulate an `IciSdcTestLogEvent`.
        is_ici_sdc_timeout: Simulate an `IciSdcTimeoutEvent`.
        is_megascale_error_digest: Simulate a full `0.0.54` `MegascaleErrorDigestEvent`.
        is_megascale_error_digest_sparse: Simulate a sparse `0.0.54` `MegascaleErrorDigestEvent`.
        is_sc_mismatch: Simulate an `ScMismatchEvent`.
        is_sdc_mismatch: Simulate an `HloOutputMismatchEvent`.
        is_sdc_nan_inf: Simulate a `NanInfEvent`.
        is_sflag_timeout: Simulate an `SflagTimeoutEvent`.
        is_tpu_stall: Simulate a `TpuStallEvent`.
        is_tpu_stall_malformed_artifact: Simulate a malformed-artifact `TpuStallEvent`.
        extra_args: Optional extra diagnostic string tags.
    """
    ...

register_callback = register_debug_callback
unregister_callback = unregister_debug_callback

def trigger_fault_injection() -> None:
    """Triggers registered diagnostic debug callbacks."""
    ...

def assemble_llo_vliw(listing: str) -> bytes:
    """Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte `IMEM` binary words.

    Args:
        listing: Multi-line `DeepSea` LLO VLIW assembly text.
    """
    ...

def disassemble_llo_vliw(imem_bytes: bytes) -> str:
    """Disassembles 64-byte `IMEM` binary words into a canonical `DeepSea` LLO VLIW listing.

    Args:
        imem_bytes: Raw 64-byte-aligned `IMEM` bundle words.
    """
    ...

def verify_protodesc_cold_293() -> int:
    """Verifies all 293 embedded `protodesc_cold` descriptor catalog entries."""
    ...
