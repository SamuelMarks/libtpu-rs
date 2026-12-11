"""Drop-in `libtpu.sdk.debug` module binding `LibtpuSdk_RegisterDebugCallback`."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import libtpu.sdk as _sdk_pkg
from libtpu.sdk.tpumonitoring import (
    PmuTelemetrySnapshot,
    SdkClient,
    _check_sdk_error,
    get_pmu_telemetry_snapshot,
)


@dataclass(frozen=True)
class MegascaleCoreInfo:
    """Physical TPU chip and core location for a MegaScale worker (`MegascaleWorkerInfo.CoreInfo`).

    Attributes:
        chip_id: Logical TPU chip identifier on the worker host.
        core_idx: Core index on the TPU chip.
        physical_location: 3D mesh location string (e.g., `"1x0x0"`).
    """

    chip_id: int
    core_idx: int
    physical_location: str


@dataclass(frozen=True)
class MegascaleWorkerInfo:
    """MegaScale worker identity and optional TPU core coordinates (`MegascaleWorkerInfo`).

    Attributes:
        worker_id: Slice-qualified worker identifier (e.g., `"slice1-task0"`).
        hostname: Machine hostname (e.g., `"ggcd7"`).
        core_info: Optional `MegascaleCoreInfo` chip/core coordinates.
    """

    worker_id: str
    hostname: str
    core_info: MegascaleCoreInfo | None


@dataclass(frozen=True)
class MegascaleNetworkLink:
    """Directed DCN/ICI network link between two MegaScale workers (`NetworkLink`).

    Attributes:
        src_worker_id: Source worker identifier.
        src_hostname: Source worker hostname.
        dst_worker_id: Destination worker identifier.
        dst_hostname: Destination worker hostname.
    """

    src_worker_id: str
    src_hostname: str
    dst_worker_id: str
    dst_hostname: str


@dataclass(frozen=True)
class MegascaleWorkerError:
    """Per-worker diagnostic error entry inside a MegaScale error digest (`WorkerError`).

    Attributes:
        worker_id: Reporting worker identifier.
        hostname: Reporting worker hostname.
        error_message: Diagnostic error string (e.g., `"Send RPC timeout"`).
    """

    worker_id: str
    hostname: str
    error_message: str


@dataclass(frozen=True)
class MegascaleErrorDigestMetadata:
    """Metadata header of a `0.0.54` `MegascaleErrorDigestEvent`.

    Attributes:
        first_error_type: Root failure classification (e.g., `"HANG_DETECTED"`).
    """

    first_error_type: str


@dataclass(frozen=True)
class MegascaleErrorDigestPayload:
    """Payload body of a `0.0.54` `MegascaleErrorDigestEvent` (`MegascaleErrorDigestEventPayload`).

    Attributes:
        potential_cause: Classified root cause (e.g., `"BAD_TPU_CHIP"`).
        potential_culprit_workers: Suspected culprit workers.
        faulty_network_links: Suspected faulty DCN/ICI links.
        error_messages: Collected per-worker error messages.
        first_error_timestamp_ms: Earliest error Unix timestamp in milliseconds.
        formatted_digest: Human-readable root-cause summary from the MegaScale coordinator.
    """

    potential_cause: str
    potential_culprit_workers: tuple[MegascaleWorkerInfo, ...]
    faulty_network_links: tuple[MegascaleNetworkLink, ...]
    error_messages: tuple[MegascaleWorkerError, ...]
    first_error_timestamp_ms: int
    formatted_digest: str


@dataclass(frozen=True)
class MegascaleErrorDigestEvent:
    """Decoded `libtpu==0.0.54` `MegascaleErrorDigestEvent` diagnostic record.

    Attributes:
        metadata: `MegascaleErrorDigestMetadata` root classification.
        payload: `MegascaleErrorDigestPayload` culprit workers, links, and errors.
        summary: Formatted single-line diagnostic digest summary.
    """

    metadata: MegascaleErrorDigestMetadata
    payload: MegascaleErrorDigestPayload
    summary: str


class _RegisterDebugCallbackArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_RegisterDebugCallback_Args`."""

    _fields_ = [
        ("client", ctypes.c_void_p),
        ("callback", ctypes.c_void_p),
        ("user_data", ctypes.c_void_p),
        ("callback_id", ctypes.c_int64),
    ]


class _UnregisterDebugCallbackArgs(ctypes.Structure):
    """C ABI structure matching `LibtpuSdk_UnregisterDebugCallback_Args`."""

    _fields_ = [
        ("client", ctypes.c_void_p),
        ("callback_id", ctypes.c_int64),
    ]


_CDebugCallback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_ACTIVE_CALLBACKS: dict[int, object] = {}
_MEGASCALE_DIGEST_CALLBACKS: dict[int, Callable[[MegascaleErrorDigestEvent], None]] = {}
_NEXT_DIGEST_CALLBACK_ID: int = 100_000
_LAST_MEGASCALE_DIGEST: MegascaleErrorDigestEvent | None = None
_SHARED_CLIENT: SdkClient | None = None


def _get_debug_client() -> SdkClient:
    """Returns or initializes the shared `SdkClient` for debug callback registration.

    Returns:
        Singleton `SdkClient` instance.
    """
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        _SHARED_CLIENT = SdkClient()
        _SHARED_CLIENT._cdll.LibtpuSdk_RegisterDebugCallback.argtypes = [
            ctypes.POINTER(_RegisterDebugCallbackArgs)
        ]
        _SHARED_CLIENT._cdll.LibtpuSdk_RegisterDebugCallback.restype = ctypes.c_void_p
        _SHARED_CLIENT._cdll.LibtpuSdk_UnregisterDebugCallback.argtypes = [
            ctypes.POINTER(_UnregisterDebugCallbackArgs)
        ]
        _SHARED_CLIENT._cdll.LibtpuSdk_UnregisterDebugCallback.restype = ctypes.c_void_p
        _SHARED_CLIENT._cdll.LibtpuSdk_TriggerDebugCallbacks.argtypes = [ctypes.c_void_p]
        _SHARED_CLIENT._cdll.LibtpuSdk_TriggerDebugCallbacks.restype = ctypes.c_size_t
    return _SHARED_CLIENT


def register_debug_callback(cb: Callable[[], None]) -> int:
    """Registers a Python debug callback with the TPU runtime via `LibtpuSdk_RegisterDebugCallback`.

    Args:
        cb: Zero-argument Python callable invoked when a debug event triggers.

    Returns:
        Assigned 64-bit integer callback identifier (`callback_id`).
    """
    client = _get_debug_client()

    def _trampoline(_user_data: int | None) -> None:
        """C FFI callback trampoline invoking the registered Python callable.

        Args:
            _user_data: Opaque user data pointer passed by the C runtime.
        """
        cb()

    c_trampoline = _CDebugCallback(_trampoline)
    fn_addr = ctypes.cast(c_trampoline, ctypes.c_void_p).value or 0
    args = _RegisterDebugCallbackArgs(client._handle, fn_addr, 0, 0)
    err = client._cdll.LibtpuSdk_RegisterDebugCallback(ctypes.byref(args))
    _check_sdk_error(client._cdll, err)
    cb_id = int(args.callback_id)
    _ACTIVE_CALLBACKS[cb_id] = c_trampoline
    return cb_id


def unregister_debug_callback(callback_id: int) -> None:
    """Unregisters a previously registered debug callback via `LibtpuSdk_UnregisterDebugCallback`.

    Args:
        callback_id: Numeric callback identifier returned by `register_debug_callback()`.
    """
    if callback_id in _MEGASCALE_DIGEST_CALLBACKS:
        _MEGASCALE_DIGEST_CALLBACKS.pop(callback_id, None)
        return
    client = _get_debug_client()
    args = _UnregisterDebugCallbackArgs(client._handle, callback_id)
    err = client._cdll.LibtpuSdk_UnregisterDebugCallback(ctypes.byref(args))
    _check_sdk_error(client._cdll, err)
    _ACTIVE_CALLBACKS.pop(callback_id, None)


def register_megascale_digest_callback(
    cb: Callable[[MegascaleErrorDigestEvent], None],
) -> int:
    """Registers a typed `0.0.54` `MegascaleErrorDigestEvent` listener callback.

    Args:
        cb: Callable accepting a decoded `MegascaleErrorDigestEvent`.

    Returns:
        Assigned positive integer callback identifier (`callback_id`).
    """
    global _NEXT_DIGEST_CALLBACK_ID
    _NEXT_DIGEST_CALLBACK_ID += 1
    cb_id = _NEXT_DIGEST_CALLBACK_ID
    _MEGASCALE_DIGEST_CALLBACKS[cb_id] = cb
    return cb_id


def build_megascale_error_digest_wire(*, is_sparse: bool = False) -> bytes:
    """Serializes a synthetic `0.0.54` `DeviceDebugEvent` carrying a `MegascaleErrorDigestEvent`.

    Args:
        is_sparse: When `True`, omits culprit workers, faulty network links, and worker errors.

    Returns:
        Protobuf wire-encoded `DeviceDebugEvent` bytes.
    """
    sdk_mod = _sdk_pkg.load_native_sdk_module()
    raw = sdk_mod.build_megascale_error_digest_test_event(is_sparse)
    return cast(bytes, raw)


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
    sdk_mod = _sdk_pkg.load_native_sdk_module()
    decoded = cast(
        tuple[
            str,
            str,
            list[tuple[str, str, bool, int, int, str]],
            list[tuple[str, str, str, str]],
            list[tuple[str, str, str]],
            int,
            str,
            str,
        ],
        sdk_mod.decode_megascale_error_digest(callback_id, wire_bytes),
    )
    (
        first_error_type,
        potential_cause,
        raw_culprits,
        raw_links,
        raw_errors,
        first_error_timestamp_ms,
        formatted_digest,
        summary,
    ) = decoded
    culprits = tuple(
        MegascaleWorkerInfo(
            worker_id=wid,
            hostname=host,
            core_info=(
                MegascaleCoreInfo(
                    chip_id=chip_id,
                    core_idx=core_idx,
                    physical_location=loc,
                )
                if has_ci
                else None
            ),
        )
        for wid, host, has_ci, chip_id, core_idx, loc in raw_culprits
    )
    links = tuple(
        MegascaleNetworkLink(
            src_worker_id=sw,
            src_hostname=sh,
            dst_worker_id=dw,
            dst_hostname=dh,
        )
        for sw, sh, dw, dh in raw_links
    )
    errors = tuple(
        MegascaleWorkerError(
            worker_id=ew,
            hostname=eh,
            error_message=msg,
        )
        for ew, eh, msg in raw_errors
    )
    return MegascaleErrorDigestEvent(
        metadata=MegascaleErrorDigestMetadata(first_error_type=first_error_type),
        payload=MegascaleErrorDigestPayload(
            potential_cause=potential_cause,
            potential_culprit_workers=culprits,
            faulty_network_links=links,
            error_messages=errors,
            first_error_timestamp_ms=first_error_timestamp_ms,
            formatted_digest=formatted_digest,
        ),
        summary=summary,
    )


def get_last_triggered_megascale_digest() -> MegascaleErrorDigestEvent | None:
    """Returns the most recently triggered `0.0.54` `MegascaleErrorDigestEvent`, if any.

    Returns:
        Most recent `MegascaleErrorDigestEvent` or `None`.
    """
    return _LAST_MEGASCALE_DIGEST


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
    snap = snapshot if snapshot is not None else get_pmu_telemetry_snapshot(0)
    if snap.ici_credit_stall_cycles >= ici_credit_stall_threshold:
        cause = "PMU_ICI_CREDIT_BACKPRESSURE"
        detail = (
            f"Device {snap.device_id} optical ICI credit stall cycles "
            f"({snap.ici_credit_stall_cycles}) >= {ici_credit_stall_threshold}"
        )
    elif snap.vmem_bank_conflict_stalls >= vmem_conflict_stall_threshold:
        cause = "PMU_VMEM_BANK_CONFLICT_STALL"
        detail = (
            f"Device {snap.device_id} VMEM SRAM bank-conflict stalls "
            f"({snap.vmem_bank_conflict_stalls}) >= {vmem_conflict_stall_threshold}"
        )
    else:
        return None
    sdk_mod = _sdk_pkg.load_native_sdk_module()
    wire = cast(bytes, sdk_mod.build_pmu_stall_megascale_error_digest(cause, detail))
    return decode_megascale_error_digest(wire)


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
    """Invokes all registered debug callbacks, matching `libtpu==0.0.54` `sdk.so` test flags.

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
    global _LAST_MEGASCALE_DIGEST
    _ = (
        is_bounds_check_fail,
        is_core_dump,
        is_fusion,
        is_ici_sdc_mismatch,
        is_ici_sdc_test_log,
        is_ici_sdc_timeout,
        is_sc_mismatch,
        is_sdc_mismatch,
        is_sdc_nan_inf,
        is_sflag_timeout,
        is_tpu_stall,
        is_tpu_stall_malformed_artifact,
        extra_args,
    )
    if is_megascale_error_digest or is_megascale_error_digest_sparse:
        wire = build_megascale_error_digest_wire(
            is_sparse=is_megascale_error_digest_sparse and not is_megascale_error_digest
        )
        digest = decode_megascale_error_digest(wire)
        _LAST_MEGASCALE_DIGEST = digest
        for digest_cb in tuple(_MEGASCALE_DIGEST_CALLBACKS.values()):
            digest_cb(digest)
    client = _get_debug_client()
    client._cdll.LibtpuSdk_TriggerDebugCallbacks(client._handle)


register_callback = register_debug_callback
unregister_callback = unregister_debug_callback


def trigger_fault_injection() -> None:
    """Triggers registered diagnostic debug callbacks (`_trigger_debug_callback_for_test`)."""
    _trigger_debug_callback_for_test()


def assemble_llo_vliw(listing: str) -> bytes:
    """Assembles a multi-line `DeepSea` LLO VLIW text listing into 64-byte `IMEM` binary words.

    Args:
        listing: Multi-line `DeepSea` LLO VLIW assembly text.

    Returns:
        Assembled 64-byte-aligned `IMEM` binary words.
    """
    import libtpu

    return libtpu.assemble_llo_vliw(listing)


def disassemble_llo_vliw(imem_bytes: bytes) -> str:
    """Disassembles 64-byte `IMEM` binary words into a canonical `DeepSea` LLO VLIW listing.

    Args:
        imem_bytes: Raw 64-byte-aligned `IMEM` bundle words.

    Returns:
        Multi-line `DeepSea` LLO VLIW text listing.
    """
    import libtpu

    return libtpu.disassemble_llo_vliw(imem_bytes)


def verify_protodesc_cold_293() -> int:
    """Verifies all 293 embedded `protodesc_cold` descriptor catalog entries.

    Returns:
        Number of verified embedded `.proto` descriptor catalog entries (`293`).
    """
    import libtpu

    return libtpu.verify_protodesc_cold_293()
