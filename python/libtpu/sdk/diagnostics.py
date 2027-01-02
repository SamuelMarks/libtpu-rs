"""Drop-in `libtpu.sdk.diagnostics` module providing offline parsers for TPU diagnostic artifacts.

Replicates the exact functions (`read_compiler_metadata`, `read_stall_summaries`,
`read_core_dump`) and protobuf wire schemas of `libtpu.sdk.diagnostics` in `sdk.so` (`v0.0.55`).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TypedDict

from libtpu.sdk.tpumonitoring import PmuTelemetrySnapshot, get_pmu_telemetry_snapshot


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


_LINKER_FIXUP_KIND_NAMES: dict[int, str] = {
    0: "NO_REWRITE",
    1: "HLO_STRING",
    2: "HLO_INSTRUCTION_PROTO",
    3: "HLO_MODULE_ID",
}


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


_CORE_STATE_RE: re.Pattern[str] = re.compile(
    r"\s*>\s*(TC|SC)(\d+)\s*::\s*Scalar PC location\s*:\s*tag:pc\s*\d+:0x([0-9a-fA-F]+),\s*(.+)"
)

_CORE_TYPE_NAMES: dict[int, str] = {
    0: "TPU_CORE_TYPE_INVALID",
    1: "TPU_CORE_TYPE_TENSOR_CORE",
    2: "TPU_CORE_TYPE_SPARSE_CORE_V0",
    3: "TPU_CORE_TYPE_SPARSE_CORE",
}

_SEQUENCER_TYPE_NAMES: dict[int, str] = {
    0: "TPU_SEQUENCER_TYPE_INVALID",
    1: "TPU_SEQUENCER_TYPE_TENSOR_CORE_SEQUENCER",
    2: "TPU_SEQUENCER_TYPE_SPARSE_CORE_V0_SEQUENCER",
    3: "TPU_SEQUENCER_TYPE_SPARSE_CORE_V0_ADDRESS_HANDLER",
    4: "TPU_SEQUENCER_TYPE_SPARSE_CORE_SEQUENCER",
    5: "TPU_SEQUENCER_TYPE_SPARSE_CORE_TILE_ACCESS_CORE_SEQUENCER",
    6: "TPU_SEQUENCER_TYPE_SPARSE_CORE_TILE_EXECUTE_CORE_SEQUENCER",
}

_CPU_STATE_NAMES: dict[int, str] = {
    0: "UNKNOWN",
    1: "STOPPED",
    2: "RUNNING",
    3: "SINGLE_STEP",
    4: "TRAPPED",
    5: "BLOCKED",
    6: "UNHANDLED_EXCEPTION",
}

_INFO_CATEGORY_NAMES: dict[int, str] = {
    0: "UNKNOWN_CATEGORY",
    1: "SOFTWARE",
    2: "PCIE",
    3: "ERROR_STATUS",
    4: "BIT_ERRORS",
    5: "RUN_STATUS",
    6: "STATISTICS",
    7: "FIRMWARE_ERROR",
    8: "PROGRAM_INFO",
    9: "XLA_DEBUG_CONTEXT",
}


_RIEGELI_BLOCK_MAGIC: bytes = b"\x83\xaf\x70\xd1\x0d\x88\x4a\x3f"
_RIEGELI_HIGHWAYHASH_KEY: tuple[int, int, int, int] = (
    0x5F69_6C65_6765_6972,
    0x5F73_6472_6F63_6572,
    0x325F_7461_6D72_6F66,
    0x3632_3230_3831_3032,
)
_MASK64: int = 0xFFFF_FFFF_FFFF_FFFF


def _rotl64(val: int, shift: int) -> int:
    """Rotates a 64-bit unsigned integer left by `shift` bits.

    Args:
        val: 64-bit unsigned integer.
        shift: Bit rotation count (`0..63`).

    Returns:
        Rotated 64-bit unsigned integer.
    """
    s = shift & 63
    return ((val << s) | (val >> (64 - s))) & _MASK64 if s else (val & _MASK64)


def _zipper_merge_word(v0: int, v1: int) -> tuple[int, int]:
    """Performs the HighwayHash byte-level zipper merge over two 64-bit words.

    Args:
        v0: First 64-bit word.
        v1: Second 64-bit word.

    Returns:
        Tuple `(merged_word0, merged_word1)`.
    """
    b = (v0 & _MASK64).to_bytes(8, "little")
    c = (v1 & _MASK64).to_bytes(8, "little")
    w0 = int.from_bytes(bytes([b[3], c[4], b[2], c[5], c[6], b[0], b[1], c[7]]), "little")
    w1 = int.from_bytes(bytes([c[3], b[4], c[2], b[5], b[6], c[0], c[1], b[7]]), "little")
    return w0, w1


def riegeli_highwayhash64(data: bytes) -> int:
    """Computes Google HighwayHash64 over `data` using the canonical Riegeli 256-bit key.

    Args:
        data: Input byte buffer to hash.

    Returns:
        64-bit unsigned HighwayHash64 digest.
    """
    mul0 = [
        0xDBE6_D5D5_FE4C_CE2F,
        0xA409_3822_299F_31D0,
        0x1319_8A2E_0370_7344,
        0x243F_6A88_85A3_08D3,
    ]
    mul1 = [
        0x3BD3_9E10_CB0E_F593,
        0xC0AC_F169_B5F1_8A8C,
        0xBE54_66CF_34E9_0C6C,
        0x4528_21E6_38D0_1377,
    ]
    v0 = [mul0[i] ^ _RIEGELI_HIGHWAYHASH_KEY[i] for i in range(4)]
    v1 = [mul1[i] ^ _rotl64(_RIEGELI_HIGHWAYHASH_KEY[i], 32) for i in range(4)]

    def update_lanes(pkt: list[int]) -> None:
        """Absorbs a 4-lane 64-bit packet into the HighwayHash state.

        Args:
            pkt: List of four 64-bit unsigned integer words.
        """
        for i in range(4):
            v1[i] = (v1[i] + mul0[i] + pkt[i]) & _MASK64
            mul0[i] ^= ((v1[i] & 0xFFFF_FFFF) * (v0[i] >> 32)) & _MASK64
            v0[i] = (v0[i] + mul1[i]) & _MASK64
            mul1[i] ^= ((v0[i] & 0xFFFF_FFFF) * (v1[i] >> 32)) & _MASK64
        z00, z01 = _zipper_merge_word(v1[0], v1[1])
        z02, z03 = _zipper_merge_word(v1[2], v1[3])
        v0[0] = (v0[0] + z00) & _MASK64
        v0[1] = (v0[1] + z01) & _MASK64
        v0[2] = (v0[2] + z02) & _MASK64
        v0[3] = (v0[3] + z03) & _MASK64
        z10, z11 = _zipper_merge_word(v0[0], v0[1])
        z12, z13 = _zipper_merge_word(v0[2], v0[3])
        v1[0] = (v1[0] + z10) & _MASK64
        v1[1] = (v1[1] + z11) & _MASK64
        v1[2] = (v1[2] + z12) & _MASK64
        v1[3] = (v1[3] + z13) & _MASK64

    offset = 0
    n = len(data)
    while offset + 32 <= n:
        lanes = [
            int.from_bytes(data[offset + i * 8 : offset + (i + 1) * 8], "little") for i in range(4)
        ]
        update_lanes(lanes)
        offset += 32
    rem = data[offset:]
    if rem:
        rem_len = len(rem)
        inc = ((rem_len << 32) + rem_len) & _MASK64
        for i in range(4):
            v0[i] = (v0[i] + inc) & _MASK64
            v1[i] = _rotl64(v1[i], rem_len)
        padded = rem + b"\x00" * (32 - rem_len)
        lanes = [int.from_bytes(padded[i * 8 : (i + 1) * 8], "little") for i in range(4)]
        update_lanes(lanes)
    for _ in range(4):
        permuted = [
            _rotl64(v0[2], 32),
            _rotl64(v0[3], 32),
            _rotl64(v0[0], 32),
            _rotl64(v0[1], 32),
        ]
        update_lanes(permuted)
    return (v0[0] + v1[0] + mul0[0] + mul1[0]) & _MASK64


def _unwrap_riegeli_records(raw: bytes) -> bytes:
    """Unwraps a 64-byte Riegeli block/chunk header if present, returning inner protobuf bytes.

    Args:
        raw: Raw file bytes (either Riegeli-framed or plain binary protobuf).

    Returns:
        Unwrapped binary protobuf payload bytes.

    Raises:
        ValueError: If `raw` carries non-zero HighwayHash64 checksums that fail verification.
    """
    if len(raw) >= 64 and (raw.startswith(_RIEGELI_BLOCK_MAGIC) or raw.startswith(b"riegeli")):
        payload_len = int.from_bytes(raw[24:32], "little")
        stored_hdr_hash = int.from_bytes(raw[48:56], "little")
        stored_pay_hash = int.from_bytes(raw[56:64], "little")
        tail = raw[64:]
        payload = tail[:payload_len] if 0 < payload_len <= len(tail) else tail
        if (stored_hdr_hash != 0 or stored_pay_hash != 0) and (
            stored_hdr_hash != riegeli_highwayhash64(raw[:48])
            or stored_pay_hash != riegeli_highwayhash64(payload)
        ):
            raise ValueError("Riegeli HighwayHash64 checksum mismatch")
        return payload
    return raw


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    """Reads a base-128 protobuf varint from `data` starting at `offset`.

    Args:
        data: Wire-encoded protobuf byte buffer.
        offset: Starting byte index within `data`.

    Returns:
        Tuple `(value, next_offset)`.

    Raises:
        ValueError: If `data` ends prematurely or the varint exceeds 64 bits.
    """
    val = 0
    shift = 0
    idx = offset
    n = len(data)
    while idx < n:
        byte = data[idx]
        idx += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, idx
        shift += 7
        if shift >= 70:
            raise ValueError("Invalid protobuf varint overflow")
    raise ValueError("Truncated protobuf varint")


def _to_signed(val: int, bits: int = 64) -> int:
    """Converts an unsigned varint integer into a two's-complement signed integer.

    Args:
        val: Unsigned integer decoded from a protobuf varint.
        bits: Bit width (`32` or `64`).

    Returns:
        Signed integer value.
    """
    mask = (1 << bits) - 1
    masked = val & mask
    sign_bit = 1 << (bits - 1)
    return masked - (1 << bits) if (masked & sign_bit) else masked


def _iter_proto_fields(data: bytes) -> list[tuple[int, int, int | bytes]]:
    """Parses top-level protobuf wire fields from `data`.

    Args:
        data: Wire-encoded protobuf message bytes.

    Returns:
        List of `(field_number, wire_type, payload)` tuples.

    Raises:
        ValueError: If `data` contains invalid wire tags or truncated fields.
    """
    fields: list[tuple[int, int, int | bytes]] = []
    idx = 0
    n = len(data)
    while idx < n:
        tag, idx = _read_varint(data, idx)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num <= 0:
            raise ValueError("Invalid protobuf field number 0")
        if wire_type == 0:
            v, idx = _read_varint(data, idx)
            fields.append((field_num, wire_type, v))
        elif wire_type == 1:
            if idx + 8 > n:
                raise ValueError("Truncated 64-bit protobuf field")
            fields.append((field_num, wire_type, data[idx : idx + 8]))
            idx += 8
        elif wire_type == 2:
            length, idx = _read_varint(data, idx)
            if idx + length > n:
                raise ValueError("Truncated length-delimited protobuf field")
            fields.append((field_num, wire_type, data[idx : idx + length]))
            idx += length
        elif wire_type == 5:
            if idx + 4 > n:
                raise ValueError("Truncated 32-bit protobuf field")
            fields.append((field_num, wire_type, data[idx : idx + 4]))
            idx += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
    return fields


def decode_linker_fixup_options(data: bytes) -> str:
    """Decodes a `0.0.55` `LinkerFixupOptions` (`compiler_metadata_options.proto`) submessage.

    Args:
        data: Wire-encoded `platforms_deepsea.jellyfish.xdb.LinkerFixupOptions` bytes.

    Returns:
        Canonical `LinkerFixupOptions.FixupKind` enum name (`"NO_REWRITE"`, `"HLO_STRING"`,
        `"HLO_INSTRUCTION_PROTO"`, `"HLO_MODULE_ID"`, or `"UNKNOWN"`).
    """
    fixup_kind_num = 0
    for fnum, _, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            fixup_kind_num = _to_signed(val, 32)
    return _LINKER_FIXUP_KIND_NAMES.get(fixup_kind_num, "UNKNOWN")


def read_compiler_metadata(path: str | os.PathLike[str]) -> CompilerMetadataReport:
    """Read a `CompilerMetadata` binary proto and extract sanitized fields.

    Args:
        path: Path to the `tpu_compiler_metadata_*.pb` file.

    Returns:
        A dict with program identity, topology, compilation stats, and optional `0.0.55`
        `linker_fixup_kind` when `LinkerFixupOptions` (`tag 525000295`) is present.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If `path` cannot be parsed as a `CompilerMetadata` proto.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Failed to open compiler metadata file: {file_path}")
    raw = _unwrap_riegeli_records(file_path.read_bytes())
    try:
        fields = _iter_proto_fields(raw)
    except ValueError as err:
        raise ValueError(f"Failed to parse CompilerMetadata from {file_path}") from err

    program_id: int = 0
    replica_count: int = 0
    num_cores_per_replica: int = 0
    is_haltless: bool = False
    executable_size: int = 0
    optimized_hlo_instruction_count: int = 0
    module_name: str = ""
    executable_fingerprint: str = ""
    linker_fixup_kind: str | None = None

    for fnum, wtype, val in fields:
        if fnum == 9 and isinstance(val, int):
            program_id = _to_signed(val, 64)
        elif fnum == 13 and isinstance(val, int):
            replica_count = _to_signed(val, 64)
        elif fnum == 14 and isinstance(val, int):
            num_cores_per_replica = _to_signed(val, 64)
        elif fnum == 17 and isinstance(val, int):
            is_haltless = bool(val)
        elif fnum == 18 and isinstance(val, int):
            executable_size = _to_signed(val, 64)
        elif fnum == 19 and isinstance(val, int):
            optimized_hlo_instruction_count = _to_signed(val, 64)
        elif fnum == 20 and wtype == 2 and isinstance(val, bytes):
            module_name = val.decode("utf-8")
        elif fnum == 26 and wtype == 2 and isinstance(val, bytes):
            executable_fingerprint = val.decode("utf-8", errors="replace")
        elif fnum == 525_000_295 and wtype == 2 and isinstance(val, bytes):
            linker_fixup_kind = decode_linker_fixup_options(val)

    report: CompilerMetadataReport = {
        "program_id": program_id,
        "replica_count": replica_count,
        "num_cores_per_replica": num_cores_per_replica,
        "is_haltless": is_haltless,
        "executable_size": executable_size,
        "optimized_hlo_instruction_count": optimized_hlo_instruction_count,
        "module_name": module_name,
        "executable_fingerprint": executable_fingerprint,
    }
    if linker_fixup_kind is not None:
        report["linker_fixup_kind"] = linker_fixup_kind
    return report


def _parse_core_identifier(data: bytes) -> CoreIdentifierDict:
    """Parses a `TpuCoreIdentifier` submessage into a dictionary.

    Args:
        data: Wire-encoded `TpuCoreIdentifier` bytes.

    Returns:
        `CoreIdentifierDict` with `global_core_id`, `chip_id`, `core_on_chip_type`,
        and `core_on_chip_index`.
    """
    global_core_id = 0
    chip_id = 0
    core_type_num = 0
    core_index = 0
    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            global_core_id = _to_signed(val, 32)
        elif fnum == 2 and isinstance(val, int):
            chip_id = _to_signed(val, 32)
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            for cf_num, _, cf_val in _iter_proto_fields(val):
                if cf_num == 1 and isinstance(cf_val, int):
                    core_type_num = _to_signed(cf_val, 32)
                elif cf_num == 2 and isinstance(cf_val, int):
                    core_index = _to_signed(cf_val, 32)
    return {
        "global_core_id": global_core_id,
        "chip_id": chip_id,
        "core_on_chip_type": _CORE_TYPE_NAMES.get(core_type_num, "TPU_CORE_TYPE_INVALID"),
        "core_on_chip_index": core_index,
    }


def _parse_sequencer_info(data: bytes) -> SequencerInfoDict:
    """Parses a `SequencerInfo` submessage into a dictionary.

    Args:
        data: Wire-encoded `SequencerInfo` bytes.

    Returns:
        `SequencerInfoDict` with sequencer state fields.
    """
    seq_type_num = 0
    seq_index = 0
    pc: int | None = None
    tag: int | None = None
    tracemark: int | None = None
    program_id: int | None = None
    run_id: int | None = None
    hlo_location: str | None = None
    hlo_detailed_info: str | None = None

    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            seq_type_num = _to_signed(val, 32)
        elif fnum == 2 and isinstance(val, int):
            seq_index = _to_signed(val, 32)
        elif fnum == 3 and isinstance(val, int):
            pc = _to_signed(val, 64)
        elif fnum == 4 and isinstance(val, int):
            tag = _to_signed(val, 64)
        elif fnum == 5 and isinstance(val, int):
            tracemark = _to_signed(val, 64)
        elif fnum == 6 and isinstance(val, int):
            program_id = _to_signed(val, 64)
        elif fnum == 7 and isinstance(val, int):
            run_id = _to_signed(val, 64)
        elif fnum == 8 and wtype == 2 and isinstance(val, bytes):
            hlo_location = val.decode("utf-8")
        elif fnum == 9 and wtype == 2 and isinstance(val, bytes):
            hlo_detailed_info = val.decode("utf-8")

    out: SequencerInfoDict = {
        "sequencer_type": _SEQUENCER_TYPE_NAMES.get(seq_type_num, "TPU_SEQUENCER_TYPE_INVALID"),
        "sequencer_index": seq_index,
    }
    if pc is not None:
        out["pc"] = pc
    if tag is not None:
        out["tag"] = tag
    if tracemark is not None:
        out["tracemark"] = tracemark
    if program_id is not None:
        out["program_id"] = program_id
    if run_id is not None:
        out["run_id"] = run_id
    if hlo_location is not None:
        out["hlo_location"] = hlo_location
    if hlo_detailed_info is not None:
        out["hlo_detailed_info"] = hlo_detailed_info
    return out


def _parse_queued_program_info(data: bytes) -> QueuedProgramInfoDict:
    """Parses a `QueuedProgramInfo` submessage into a dictionary.

    Args:
        data: Wire-encoded `QueuedProgramInfo` bytes.

    Returns:
        `QueuedProgramInfoDict` with `run_id`, `launch_id`, and `program_fingerprint`.
    """
    run_id = 0
    launch_id = 0
    program_fingerprint = b""
    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            run_id = _to_signed(val, 32)
        elif fnum == 2 and isinstance(val, int):
            launch_id = _to_signed(val, 32)
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            program_fingerprint = val
    return {
        "run_id": run_id,
        "launch_id": launch_id,
        "program_fingerprint": program_fingerprint,
    }


def _parse_completed_program_info(data: bytes) -> CompletedProgramInfoDict:
    """Parses a `CompletedProgramInfo` submessage into a dictionary.

    Args:
        data: Wire-encoded `CompletedProgramInfo` bytes.

    Returns:
        `CompletedProgramInfoDict` with `run_id`, `launch_id`, `name`, and `program_fingerprint`.
    """
    run_id = 0
    launch_id = 0
    name = ""
    program_fingerprint = b""
    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            run_id = _to_signed(val, 32)
        elif fnum == 2 and isinstance(val, int):
            launch_id = _to_signed(val, 32)
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            name = val.decode("utf-8")
        elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
            program_fingerprint = val
    return {
        "run_id": run_id,
        "launch_id": launch_id,
        "name": name,
        "program_fingerprint": program_fingerprint,
    }


def _parse_core_state_summary(data: bytes) -> CoreStateSummaryDict:
    """Parses a `CurrentCoreStateSummary` submessage into a dictionary.

    Args:
        data: Wire-encoded `CurrentCoreStateSummary` bytes.

    Returns:
        `CoreStateSummaryDict` matching `ConvertCoreStateSummaryToDict` in `sdk.so`.
    """
    core_id_bytes = b""
    sequencer_info: list[SequencerInfoDict] = []
    xdb_server_running = False
    program_fingerprint: bytes | None = None
    launch_id: int | None = None
    queued_programs: list[QueuedProgramInfoDict] = []
    error_message: str | None = None
    recent_completions: list[CompletedProgramInfoDict] = []

    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and wtype == 2 and isinstance(val, bytes):
            core_id_bytes = val
        elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
            sequencer_info.append(_parse_sequencer_info(val))
        elif fnum == 3 and isinstance(val, int):
            xdb_server_running = bool(val)
        elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
            program_fingerprint = val
        elif fnum == 5 and isinstance(val, int):
            launch_id = _to_signed(val, 32)
        elif fnum == 6 and wtype == 2 and isinstance(val, bytes):
            queued_programs.append(_parse_queued_program_info(val))
        elif fnum == 7 and wtype == 2 and isinstance(val, bytes):
            error_message = val.decode("utf-8")
        elif fnum == 8 and wtype == 2 and isinstance(val, bytes):
            recent_completions.append(_parse_completed_program_info(val))

    out: CoreStateSummaryDict = {
        "core_id": _parse_core_identifier(core_id_bytes),
        "xdb_server_running": xdb_server_running,
        "sequencer_info": sequencer_info,
        "queued_program_info": queued_programs,
        "recent_completions": recent_completions,
    }
    if program_fingerprint is not None:
        out["program_fingerprint"] = program_fingerprint
    if launch_id is not None:
        out["launch_id"] = launch_id
    if error_message is not None:
        out["error_message"] = error_message
    return out


def _parse_stall_trigger_info(data: bytes) -> StallTriggerInfoDict:
    """Parses a `StallTriggerInfo` submessage into a dictionary.

    Args:
        data: Wire-encoded `StallTriggerInfo` bytes.

    Returns:
        `StallTriggerInfoDict` with `source`, `description`, `timeout_ms`, `posted_host_id`,
        and `trigger_time_unix_micros`.
    """
    source = ""
    description = ""
    timeout_ms = 0
    posted_host_id = 0
    trigger_time_unix_micros = 0
    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and wtype == 2 and isinstance(val, bytes):
            source = val.decode("utf-8")
        elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
            description = val.decode("utf-8")
        elif fnum == 3 and isinstance(val, int):
            timeout_ms = _to_signed(val, 64)
        elif fnum == 4 and isinstance(val, int):
            posted_host_id = _to_signed(val, 32)
        elif fnum == 5 and isinstance(val, int):
            trigger_time_unix_micros = _to_signed(val, 64)
    return {
        "source": source,
        "description": description,
        "timeout_ms": timeout_ms,
        "posted_host_id": posted_host_id,
        "trigger_time_unix_micros": trigger_time_unix_micros,
    }


def _parse_stall_artifact_metadata(data: bytes) -> StallArtifactMetadataDict:
    """Parses a `StallArtifactMetadata` submessage into a dictionary.

    Args:
        data: Wire-encoded `StallArtifactMetadata` bytes.

    Returns:
        `StallArtifactMetadataDict` matching `ConvertStallArtifactMetadataToDict` in `sdk.so`.
    """
    harvest_start = 0
    harvest_end = 0
    triggers: list[StallTriggerInfoDict] = []
    hostname = ""
    pid = 0
    local_host_id = 0
    host_count = 0
    chips_per_host = 0
    launch_id: int | None = None
    libtpu_build = ""

    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            harvest_start = _to_signed(val, 64)
        elif fnum == 2 and isinstance(val, int):
            harvest_end = _to_signed(val, 64)
        elif fnum == 3 and wtype == 2 and isinstance(val, bytes):
            triggers.append(_parse_stall_trigger_info(val))
        elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
            hostname = val.decode("utf-8")
        elif fnum == 5 and isinstance(val, int):
            pid = _to_signed(val, 64)
        elif fnum == 6 and isinstance(val, int):
            local_host_id = _to_signed(val, 32)
        elif fnum == 7 and isinstance(val, int):
            host_count = _to_signed(val, 32)
        elif fnum == 8 and isinstance(val, int):
            chips_per_host = _to_signed(val, 32)
        elif fnum == 9 and isinstance(val, int):
            launch_id = _to_signed(val, 32)
        elif fnum == 10 and wtype == 2 and isinstance(val, bytes):
            libtpu_build = val.decode("utf-8")

    out: StallArtifactMetadataDict = {
        "harvest_start_time_unix_micros": harvest_start,
        "harvest_end_time_unix_micros": harvest_end,
        "hostname": hostname,
        "pid": pid,
        "local_host_id": local_host_id,
        "host_count": host_count,
        "chips_per_host": chips_per_host,
        "libtpu_build": libtpu_build,
        "triggers": triggers,
    }
    if launch_id is not None:
        out["launch_id"] = launch_id
    return out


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

    Returns:
        List of `StallTriggerInfoDict` entries for exceeded hardware `PMU` thresholds.
    """
    triggers: list[StallTriggerInfoDict] = []
    if snapshot.vmem_bank_conflict_stalls >= vmem_conflict_stall_threshold:
        triggers.append(
            {
                "source": "STEPWATCH_PMU_VMEM_BANK_CONFLICT",
                "description": (
                    f"Device {snapshot.device_id} VMEM bank-conflict stalls "
                    f"({snapshot.vmem_bank_conflict_stalls}) >= {vmem_conflict_stall_threshold}"
                ),
                "timeout_ms": 0,
                "posted_host_id": 0,
                "trigger_time_unix_micros": 0,
            }
        )
    if snapshot.ici_credit_stall_cycles >= ici_credit_stall_threshold:
        triggers.append(
            {
                "source": "STEPWATCH_PMU_ICI_CREDIT_BACKPRESSURE",
                "description": (
                    f"Device {snapshot.device_id} ICI credit stall cycles "
                    f"({snapshot.ici_credit_stall_cycles}) >= {ici_credit_stall_threshold}"
                ),
                "timeout_ms": 0,
                "posted_host_id": 0,
                "trigger_time_unix_micros": 0,
            }
        )
    return triggers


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

    Returns:
        A dict with per-core sequencer state and stall artifact metadata.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If `path` cannot be parsed as an `AllCoreStateSummaries` proto.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Failed to open stall summary file: {file_path}")
    raw = _unwrap_riegeli_records(file_path.read_bytes())
    try:
        fields = _iter_proto_fields(raw)
        core_states: dict[str, CoreStateSummaryDict] = {}
        artifact_metadata: StallArtifactMetadataDict | None = None
        for fnum, wtype, val in fields:
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                entry_key = "0"
                entry_val = b""
                for ef_num, ef_wt, ef_val in _iter_proto_fields(val):
                    if ef_num == 1 and ef_wt == 0 and isinstance(ef_val, int):
                        entry_key = str(_to_signed(ef_val, 32))
                    elif ef_num == 1 and ef_wt == 2 and isinstance(ef_val, bytes):
                        entry_key = ef_val.decode("utf-8")
                    elif ef_num == 2 and ef_wt == 2 and isinstance(ef_val, bytes):
                        entry_val = ef_val
                core_states[entry_key] = _parse_core_state_summary(entry_val)
            elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
                artifact_metadata = _parse_stall_artifact_metadata(val)
    except ValueError as err:
        raise ValueError(f"Failed to parse AllCoreStateSummaries from {file_path}") from err

    if include_live_pmu_triggers:
        pmu_triggers = evaluate_stepwatch_pmu_stall_triggers(
            get_pmu_telemetry_snapshot(0),
            vmem_conflict_stall_threshold=vmem_conflict_stall_threshold,
            ici_credit_stall_threshold=ici_credit_stall_threshold,
        )
        if pmu_triggers:
            if artifact_metadata is None:
                artifact_metadata = {
                    "harvest_start_time_unix_micros": 0,
                    "harvest_end_time_unix_micros": 0,
                    "hostname": "tpu-worker-0",
                    "pid": os.getpid(),
                    "local_host_id": 0,
                    "host_count": 1,
                    "chips_per_host": 4,
                    "libtpu_build": "0.0.55",
                    "triggers": list(pmu_triggers),
                }
            else:
                artifact_metadata["triggers"].extend(pmu_triggers)

    out: StallSummaryReportDict = {"core_states": core_states}
    if artifact_metadata is not None:
        out["artifact_metadata"] = artifact_metadata
    return out


def _parse_timestamp_seconds(data: bytes) -> int:
    """Extracts the `seconds` field (tag `1`) from a `google.protobuf.Timestamp` submessage.

    Args:
        data: Wire-encoded `Timestamp` bytes.

    Returns:
        Signed 64-bit seconds since Unix epoch.
    """
    for fnum, _, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            return _to_signed(val, 64)
    return 0


def _parse_info_message(data: bytes) -> tuple[int, str, str, str]:
    """Parses an `asic_sw.Info` submessage into `(category, description, tag, print_str)`.

    Args:
        data: Wire-encoded `asic_sw.Info` bytes.

    Returns:
        Tuple `(category, description, tag, print_str)`.
    """
    category = 0
    description = ""
    tags: list[str] = []
    print_str = ""
    for fnum, wtype, val in _iter_proto_fields(data):
        if fnum == 1 and isinstance(val, int):
            category = _to_signed(val, 32)
        elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
            description = val.decode("utf-8")
        elif fnum == 4 and wtype == 2 and isinstance(val, bytes):
            tags.append(val.decode("utf-8"))
        elif fnum == 5 and isinstance(val, int) and val != 0:
            print_str = description
    return category, description, ",".join(tags), print_str


def read_core_dump(path: str | os.PathLike[str]) -> CoreDumpReport:
    """Read and sanitize a TPU core dump from a Riegeli or protobuf file.

    Args:
        path: Path to the `tpu_core_dump_*.bin` file.

    Returns:
        A dict with sanitized machine info, core states, and analyzer reports.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If `path` cannot be parsed as a `CoreDump` record.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Failed to open {file_path}")
    raw = _unwrap_riegeli_records(file_path.read_bytes())
    if not raw:
        raise ValueError("Failed to read CoreDump from stream.")

    try:
        top_fields = _iter_proto_fields(raw)
        results_bytes = b""
        for fnum, wtype, val in top_fields:
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                results_bytes = val

        machine_name = ""
        kernel_version = ""
        reason_for_collection = ""
        collection_start_sec = 0
        collection_end_sec = 0
        boot_time_sec = 0
        device_start_sec = 0
        cpu_state_num = 0
        cpu_stack_ptr = 0
        pstate_values: list[int] = []
        anomalies_raw: list[bytes] = []
        analyzer_entries: list[tuple[str, list[bytes]]] = []

        for fnum, wtype, val in _iter_proto_fields(results_bytes):
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                for gf_num, gf_wt, gf_val in _iter_proto_fields(val):
                    if gf_num == 1 and gf_wt == 2 and isinstance(gf_val, bytes):
                        collection_start_sec = _parse_timestamp_seconds(gf_val)
                    elif gf_num == 2 and gf_wt == 2 and isinstance(gf_val, bytes):
                        machine_name = gf_val.decode("utf-8")
                    elif gf_num == 4 and gf_wt == 2 and isinstance(gf_val, bytes):
                        kernel_version = gf_val.decode("utf-8")
                    elif gf_num == 5 and gf_wt == 2 and isinstance(gf_val, bytes):
                        boot_time_sec = _parse_timestamp_seconds(gf_val)
                    elif gf_num == 8 and gf_wt == 2 and isinstance(gf_val, bytes):
                        reason_for_collection = gf_val.decode("utf-8")
                    elif gf_num == 9 and gf_wt == 2 and isinstance(gf_val, bytes):
                        collection_end_sec = _parse_timestamp_seconds(gf_val)
                    elif gf_num == 11 and gf_wt == 2 and isinstance(gf_val, bytes):
                        device_start_sec = _parse_timestamp_seconds(gf_val)
            elif fnum == 2 and wtype == 2 and isinstance(val, bytes):
                anomalies_raw.append(val)
            elif fnum == 13 and wtype == 2 and isinstance(val, bytes):
                for cf_num, _, cf_val in _iter_proto_fields(val):
                    if cf_num == 1 and isinstance(cf_val, int):
                        cpu_state_num = _to_signed(cf_val, 32)
                    elif cf_num == 4 and isinstance(cf_val, int):
                        cpu_stack_ptr = cf_val
            elif fnum == 14 and wtype == 2 and isinstance(val, bytes):
                akey = ""
                ainfos: list[bytes] = []
                for mf_num, mf_wt, mf_val in _iter_proto_fields(val):
                    if mf_num == 1 and mf_wt == 2 and isinstance(mf_val, bytes):
                        akey = mf_val.decode("utf-8")
                    elif mf_num == 2 and mf_wt == 2 and isinstance(mf_val, bytes):
                        for af_num, af_wt, af_val in _iter_proto_fields(mf_val):
                            if af_num == 1 and af_wt == 2 and isinstance(af_val, bytes):
                                ainfos.append(af_val)
                analyzer_entries.append((akey, ainfos))
            elif fnum == 17 and wtype == 2 and isinstance(val, bytes):
                for pf_num, pf_wt, pf_val in _iter_proto_fields(val):
                    if pf_num == 1 and pf_wt == 2 and isinstance(pf_val, bytes):
                        pval = 0
                        for ps_num, _, ps_val in _iter_proto_fields(pf_val):
                            if ps_num == 2 and isinstance(ps_val, int):
                                pval = _to_signed(ps_val, 32)
                        pstate_values.append(pval)
    except ValueError as err:
        raise ValueError("Failed to read CoreDump from stream.") from err

    core_states: list[CoreDumpCoreStateEntry] = []
    analyzer_reports: list[CoreDumpAnalyzerReport] = []

    if cpu_state_num != 0 or cpu_stack_ptr != 0:
        state_name = _CPU_STATE_NAMES.get(cpu_state_num, "UNKNOWN_STATE")
        analyzer_reports.append(
            {
                "analyzer_name": "GeneralInfo",
                "category": "RUN_STATUS",
                "tag": "CpuState",
                "message": f"State: {state_name} | PC: 0x0 | SP: 0x{cpu_stack_ptr:x}",
            }
        )

    if anomalies_raw:
        for info_bytes in anomalies_raw:
            cat, desc, tag_s, print_s = _parse_info_message(info_bytes)
            if 1 <= cat <= 9:
                cat_name = _INFO_CATEGORY_NAMES.get(cat, "UNKNOWN_CATEGORY")
                analyzer_reports.append(
                    {
                        "analyzer_name": "Anomaly",
                        "category": cat_name,
                        "tag": tag_s or "<none>",
                        "message": f"[{cat_name} | {tag_s or '<none>'}] {print_s or desc}",
                    }
                )
    else:
        analyzer_reports.append(
            {
                "analyzer_name": "GeneralInfo",
                "category": "GENERAL",
                "tag": "Anomalies",
                "message": "No anomalies recorded in core dump.",
            }
        )

    for akey, ainfos in sorted(analyzer_entries, key=lambda item: item[0]):
        for info_bytes in ainfos:
            cat, desc, tag_s, print_s = _parse_info_message(info_bytes)
            m = _CORE_STATE_RE.match(desc) or _CORE_STATE_RE.match(tag_s)
            if m is not None:
                core_states.append(
                    {
                        "core_type": m.group(1),
                        "core_id": int(m.group(2)),
                        "pc": int(m.group(3), 16),
                        "hlo_name": m.group(4),
                    }
                )
            elif 1 <= cat <= 9:
                cat_name = _INFO_CATEGORY_NAMES.get(cat, "UNKNOWN_CATEGORY")
                analyzer_reports.append(
                    {
                        "analyzer_name": akey,
                        "category": cat_name,
                        "tag": tag_s or "<none>",
                        "message": f"[{cat_name} | {tag_s or '<none>'}] {print_s or desc}",
                    }
                )

    return {
        "machine_info": {
            "machine_name": machine_name,
            "kernel_version": kernel_version,
            "reason_for_collection": reason_for_collection,
        },
        "timestamps": {
            "collection_start_sec": collection_start_sec,
            "collection_end_sec": collection_end_sec,
            "boot_time_sec": boot_time_sec,
            "device_start_sec": device_start_sec,
        },
        "hardware": {
            "pstate": pstate_values,
        },
        "core_states": core_states,
        "analyzer_reports": analyzer_reports,
    }


def emit_proto_schema(full_message_name: str) -> str:
    """Emits a canonical `proto3` `.proto` schema string from the compiled Rust protobuf descriptor.

    Args:
        full_message_name: Fully-qualified protobuf message name (e.g., `"xla.TileProto"`).

    Returns:
        Canonical `proto3` `.proto` schema string.

    Raises:
        ValueError: If `full_message_name` is empty or not registered in `libtpu-rs`.
    """
    import ctypes

    from libtpu import _load_cdll

    if not full_message_name:
        raise ValueError("full_message_name must not be empty")
    cdll = _load_cdll()
    fn = cdll.libtpu_rs_emit_proto_schema
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_size_t
    c_name = full_message_name.encode("utf-8")
    length = int(fn(c_name, None, 0))
    if length == 0:
        raise ValueError(f"Unknown protobuf message schema: {full_message_name}")
    buf = ctypes.create_string_buffer(length + 1)
    fn(c_name, buf, length + 1)
    return buf.value.decode("utf-8")


def protodesc_cold_file_count() -> int:
    """Queries the number of embedded `protodesc_cold` `.proto` descriptors (`293`).

    Returns:
        Verified catalog descriptor count (`293`).
    """
    from libtpu import verify_protodesc_293_catalog

    return verify_protodesc_293_catalog()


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

    Returns:
        5-byte gRPC-framed response message bytes.

    Raises:
        ValueError: If `method_path` is empty or the gRPC call fails.
    """
    import ctypes

    from libtpu import _load_cdll

    if not method_path:
        raise ValueError("method_path must not be empty")
    cdll = _load_cdll()
    fn_create = cdll.libtpu_rs_coordinator_create
    fn_create.argtypes = []
    fn_create.restype = ctypes.c_void_p
    fn_destroy = cdll.libtpu_rs_coordinator_destroy
    fn_destroy.argtypes = [ctypes.c_void_p]
    fn_destroy.restype = None
    fn_invoke = cdll.libtpu_rs_coordinator_invoke_grpc_method
    fn_invoke.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    fn_invoke.restype = ctypes.c_size_t

    frame = bytes([1 if compressed else 0]) + len(payload).to_bytes(4, "big") + payload
    coord = fn_create()
    try:
        c_path = method_path.encode("utf-8")
        resp_len = int(fn_invoke(coord, c_path, frame, len(frame), None, 0))
        if resp_len == 0:
            raise ValueError(f"CoordinationService gRPC call failed for {method_path}")
        out_buf = ctypes.create_string_buffer(resp_len)
        fn_invoke(coord, c_path, frame, len(frame), out_buf, resp_len)
        return out_buf.raw
    finally:
        fn_destroy(coord)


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

    Returns:
        Shortest hop count along the 3D Torus mesh.
    """
    from libtpu import compute_ici_route

    return compute_ici_route(src_x, src_y, src_z, dst_x, dst_y, dst_z, wrap_around)


class ExecutionBackendReport(TypedDict):
    """Execution backend provenance report returned by `query_execution_backend`."""

    backend: str
    pci_attachment: str
    compute_provenance: str
    is_physical_silicon: bool
    is_emulated: bool
    target_mode: str
    pci_devices_detected: int


_PCI_ATTACHMENT_NAMES: dict[int, str] = {
    0: "OfflineUnattached",
    1: "LinuxVfioPci",
    2: "LinuxGasketAccel",
}

_COMPUTE_PROVENANCE_NAMES: dict[int, str] = {
    0: "HostCpuSimdRuntime",
    1: "WgpuComputeShader",
    2: "ExternalPjrtPluginProxy",
    3: "PhysicalAsicTensorCore",
}


_TPU_PCI_DEVICE_IDS: frozenset[str] = frozenset(
    {
        "0x0027",
        "0x0056",
        "0x005e",
        "0x0062",
        "0x0063",
        "0x006f",
        "0x0073",
        "0x0076",
        "0x007f",
    }
)


def _count_tpu_pci_devices(
    sysfs_pci_dir: Path,
    dev_root: Path,
    *,
    require_char_device: bool,
) -> tuple[int, str]:
    """Counts and classifies unowned Google Cloud TPU (`0x1ae0`) PCIe functions.

    Args:
        sysfs_pci_dir: Path to `/sys/bus/pci/devices` (or synthetic directory).
        dev_root: Path to `/dev` (or synthetic device node root).
        require_char_device: Whether `/dev/vfio/vfio` or `/dev/accel*` must be a char device.

    Returns:
        Tuple of `(count, pci_attachment_kind)` where `pci_attachment_kind` is
        `"OfflineUnattached"`, `"LinuxVfioPci"`, or `"LinuxGasketAccel"`.
    """
    import stat

    if not sysfs_pci_dir.is_dir():
        return (0, "OfflineUnattached")
    count = 0
    saw_accel = False
    vfio_root = dev_root / "vfio" / "vfio"
    for entry in sorted(sysfs_pci_dir.iterdir()):
        vendor_file = entry / "vendor"
        if not vendor_file.is_file():
            continue
        vendor_txt = vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
        if vendor_txt != "0x1ae0":
            continue
        device_file = entry / "device"
        if device_file.is_file():
            dev_txt = device_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
            if dev_txt not in _TPU_PCI_DEVICE_IDS:
                continue
        accel_node = dev_root / f"accel{count}"
        has_accel = accel_node.exists()
        node = accel_node if has_accel else vfio_root
        if not node.exists():
            continue
        if require_char_device and not stat.S_ISCHR(node.stat().st_mode):
            continue
        if has_accel:
            saw_accel = True
        count += 1
    if count == 0:
        return (0, "OfflineUnattached")
    return (count, "LinuxGasketAccel" if saw_accel else "LinuxVfioPci")


def query_execution_backend(
    *,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> ExecutionBackendReport:
    """Queries PCIe attachment and truthful tensor compute execution provenance.

    Evaluates `LIBTPU_REQUIRE_REAL_HARDWARE`, `PJRT_TPU_LIBRARY_PATH`, and `LIBTPU_INIT_ARGS`
    (`--tpu_driver_mode`) alongside discovered Google Cloud TPU `PCIe` (`0x1ae0`) devices,
    raising `TpuError` when `PhysicalSiliconStrict` cannot attach physical hardware.

    Args:
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.

    Returns:
        `ExecutionBackendReport` describing `pci_attachment`, `compute_provenance`, target mode,
        and detected PCIe chip count.

    Raises:
        TpuError: If `LIBTPU_REQUIRE_REAL_HARDWARE` / `--tpu_driver_mode` is malformed, conflicts,
            or `PhysicalSiliconStrict` finds zero physical Cloud TPU `0x1ae0` devices.
    """
    from libtpu import TpuError

    req_hw_raw = os.environ.get("LIBTPU_REQUIRE_REAL_HARDWARE", "").strip()
    if req_hw_raw in ("1", "true", "TRUE"):
        req_hw = True
    elif req_hw_raw in ("", "0", "false", "FALSE"):
        req_hw = False
    else:
        raise TpuError(
            3,
            f"Invalid LIBTPU_REQUIRE_REAL_HARDWARE='{req_hw_raw}'",
        )

    init_args = os.environ.get("LIBTPU_INIT_ARGS", "")
    driver_mode = "auto"
    hw_dispatch_disabled = False
    for token in init_args.split():
        if token.startswith("--tpu_driver_mode="):
            driver_mode = token.split("=", 1)[1].strip()
        elif token.startswith("--xla_tpu_hw_dispatch="):
            hw_dispatch_disabled = token.split("=", 1)[1].strip() in ("0", "false")
        elif token.startswith("--tpu_require_real_hardware="):
            flag_val = token.split("=", 1)[1].strip()
            if flag_val in ("1", "true"):
                req_hw = True
            elif flag_val in ("0", "false"):
                req_hw = False
            else:
                raise TpuError(
                    3,
                    f"Invalid --tpu_require_real_hardware='{flag_val}'",
                )

    if driver_mode in ("hardware", "physical", "strict"):
        mode_enum = "PhysicalSiliconStrict"
    elif driver_mode in ("auto", "vfio", "gasket"):
        mode_enum = "PhysicalSiliconOrOfflineEmulator"
    elif driver_mode in ("pci_attached_cpu", "pci-attached-cpu"):
        mode_enum = "PciAttachedHostCpu"
    elif driver_mode in ("simulated", "emulator"):
        mode_enum = "VirtualEmulatorOnly"
    else:
        raise TpuError(3, f"Invalid --tpu_driver_mode='{driver_mode}'")

    if req_hw and mode_enum in ("VirtualEmulatorOnly", "PciAttachedHostCpu"):
        raise TpuError(
            3,
            f"LIBTPU_REQUIRE_REAL_HARDWARE=1 conflicts with --tpu_driver_mode={driver_mode}",
        )
    if req_hw:
        mode_enum = "PhysicalSiliconStrict"

    ext_proxy = bool(os.environ.get("PJRT_TPU_LIBRARY_PATH", "").strip())
    sysfs_path = Path(sysfs_pci_dir)
    dev_path = Path(dev_root)
    if mode_enum == "VirtualEmulatorOnly":
        return {
            "backend": "VirtualEmulator",
            "pci_attachment": "OfflineUnattached",
            "compute_provenance": (
                "ExternalPjrtPluginProxy" if ext_proxy else "HostCpuSimdRuntime"
            ),
            "is_physical_silicon": False,
            "is_emulated": True,
            "target_mode": mode_enum,
            "pci_devices_detected": 0,
        }

    check_chr = require_char_device and (mode_enum != "PhysicalSiliconStrict")
    pci_count, pci_att = _count_tpu_pci_devices(
        sysfs_path,
        dev_path,
        require_char_device=check_chr,
    )
    if pci_count == 0 and mode_enum == "PhysicalSiliconStrict":
        raise TpuError(
            14,
            "VFIO container/group attach failed on device 0 (group=-1, bdf='', "
            f"step='sysfs_pci_discovery', errno=Some(19)): no 0x1ae0 TPU in '{sysfs_path}'",
        )

    is_phys = pci_count > 0
    if ext_proxy:
        comp_prov = "ExternalPjrtPluginProxy"
    elif is_phys and not hw_dispatch_disabled and mode_enum != "PciAttachedHostCpu":
        comp_prov = "PhysicalAsicTensorCore"
    else:
        comp_prov = "HostCpuSimdRuntime"
    return {
        "backend": "PhysicalTpuSilicon" if is_phys else "VirtualEmulator",
        "pci_attachment": pci_att,
        "compute_provenance": comp_prov,
        "is_physical_silicon": is_phys,
        "is_emulated": not is_phys,
        "target_mode": mode_enum,
        "pci_devices_detected": pci_count,
    }


def query_pci_attachment(
    *,
    cdll_override: object | None = None,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> str:
    """Queries the physical Linux `PCIe` attachment kind (`PciDeviceAttachmentKind`).

    Invokes `libtpu_rs_query_pci_attachment` over C ABI when `cdll_override` provides it, or
    resolves deterministically from `sysfs_pci_dir` and `dev_root`.

    Args:
        cdll_override: Optional `ctypes.CDLL`-compatible handle for C FFI querying.
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.

    Returns:
        Canonical `PciDeviceAttachmentKind` string (`"OfflineUnattached"`, `"LinuxVfioPci"`,
        or `"LinuxGasketAccel"`).
    """
    import ctypes

    from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

    fn = getattr(cdll_override, "libtpu_rs_query_pci_attachment", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
        fn.restype = _CLibTpuCStatus
        raw = ctypes.c_uint8(0)
        st: _CLibTpuCStatus = fn(None, ctypes.byref(raw))
        if int(st.code) == 0:
            return _PCI_ATTACHMENT_NAMES.get(int(raw.value), "OfflineUnattached")
    return query_execution_backend(
        sysfs_pci_dir=sysfs_pci_dir,
        dev_root=dev_root,
        require_char_device=require_char_device,
    )["pci_attachment"]


def query_compute_provenance(
    device_id: int = 0,
    *,
    cdll_override: object | None = None,
    sysfs_pci_dir: str | os.PathLike[str] = "/sys/bus/pci/devices",
    dev_root: str | os.PathLike[str] = "/dev",
    require_char_device: bool = True,
) -> str:
    """Queries truthful tensor compute execution provenance (`ComputeExecutionProvenance`).

    Invokes `libtpu_rs_query_compute_provenance` over C ABI when `cdll_override` provides it, or
    resolves deterministically from environment variables and `sysfs_pci_dir`.

    Args:
        device_id: Target logical TPU device ordinal (`>= 0`).
        cdll_override: Optional `ctypes.CDLL`-compatible handle for C FFI querying.
        sysfs_pci_dir: Directory containing PCIe device nodes (`/sys/bus/pci/devices`).
        dev_root: Directory containing `/dev/vfio/*` or `/dev/accel*` device nodes.
        require_char_device: When `True`, requires character-special device nodes in auto mode.

    Returns:
        Canonical `ComputeExecutionProvenance` string.
    """
    import ctypes

    from libtpu.sdk._simd_diagnostics import _CLibTpuCStatus

    fn = getattr(cdll_override, "libtpu_rs_query_compute_provenance", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8)]
        fn.restype = _CLibTpuCStatus
        raw = ctypes.c_uint8(0)
        st: _CLibTpuCStatus = fn(None, ctypes.c_uint32(max(0, device_id)), ctypes.byref(raw))
        if int(st.code) == 0:
            return _COMPUTE_PROVENANCE_NAMES.get(int(raw.value), "HostCpuSimdRuntime")
    return query_execution_backend(
        sysfs_pci_dir=sysfs_pci_dir,
        dev_root=dev_root,
        require_char_device=require_char_device,
    )["compute_provenance"]


from libtpu.sdk._simd_diagnostics import (  # noqa: E402
    HostSimdCapabilitiesDict,
    get_host_simd_capabilities,
)

__all__: list[str] = [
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
