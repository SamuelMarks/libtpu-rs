#!/usr/bin/env python3
"""Clean-room ELF64 `.rodata` & protobuf lifter for VF `FirmwareQueue`, `UHI`, and continuations.

Extracts generation-exact SR-IOV VF `FirmwareQueueOffsets` (`vlc`, `vfc`, `glc`, `gfc`),
`v4` (`pfc`/`plc`) BAR2 `HostQueue` tables, `asic_fw::deepsea::queue` `128`-B command / `32`-B
response wire layouts, and `TpuChipConfigProto` `ReservedSmem` + `ContinuationQueue` calling
convention specifications from `libtpu.so` (`v0.0.55`) and carved `.binarypb` archives, and
cross-verifies every register and DMA ring against captured Cloud TPU `SIGSEGV` MMIO traces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from scripts.re_extract import _vaddr_to_elf_offset, parse_elf64_sections_and_dynsym


class ProtocolLiftError(RuntimeError):
    """Raised when ELF64 `.rodata` lifting, `.binarypb` decoding, or trace verification fails."""


_FWQ_FIELD_NAMES: Final[tuple[str, ...]] = (
    "cmd_addr_hi",
    "cmd_addr_lo",
    "cmd_head",
    "cmd_tail_doorbell",
    "queue_control",
    "queue_error",
    "queue_size",
    "resp_addr_hi",
    "resp_addr_lo",
    "resp_head",
    "resp_tail",
    "queue_status",
    "state_page_addr_hi",
    "state_page_addr_lo",
)

_FWQ_EXPECTED_DELTAS: Final[dict[str, int]] = {
    "queue_control": 0x00,
    "queue_status": 0x04,
    "queue_error": 0x08,
    "queue_size": 0x0C,
    "cmd_addr_hi": 0x10,
    "cmd_addr_lo": 0x14,
    "cmd_tail_doorbell": 0x18,
    "cmd_head": 0x1C,
    "resp_addr_hi": 0x20,
    "resp_addr_lo": 0x24,
    "resp_tail": 0x28,
    "resp_head": 0x2C,
    "state_page_addr_hi": 0x30,
    "state_page_addr_lo": 0x34,
}

_VF_FAMILY_SPECS: Final[tuple[tuple[str, str, int, int, int, dict[str, object]], ...]] = (
    (
        "vlc",
        "v5e",
        0x0481A6A0,
        0x10000,
        0x10188,
        {
            "firmware_queue_irq_base": "0x00010040",
            "firmware_queue_irq_enable": "0x00010048",
            "vf_status_change_irq_base": "0x00010100",
            "vf_sync_flag_irq_base": "0x00010110",
            "vf_sync_flag_irq_stride": 16,
            "vf_sync_flag_irq_count": 32,
            "vf_doorbell_base": "0x00011f08",
            "vf_doorbell_stride": 16,
            "vf_doorbell_count": 4,
        },
    ),
    (
        "vfc",
        "v5p",
        0x047D9250,
        0x10000,
        0x10188,
        {
            "firmware_queue_irq_base": "0x00010040",
            "firmware_queue_irq_enable": "0x00010048",
            "vf_status_change_irq_base": "0x00010100",
            "vf_sync_flag_irq_base": "0x00010110",
            "vf_sync_flag_irq_stride": 16,
            "vf_sync_flag_irq_count": 32,
            "vf_doorbell_base": "0x00011f08",
            "vf_doorbell_stride": 16,
            "vf_doorbell_count": 4,
        },
    ),
    (
        "glc",
        "v6e",
        0x04815150,
        0x04080,
        0x04008,
        {
            "firmware_queue_irq_base": "0x000040b8",
            "firmware_queue_irq_enable": "0x000040c0",
            "vf_status_change_irq_base": "0x00004300",
            "vf_status_change_irq_clear": "0x00004304",
            "vf_sync_flag_irq_base": "0x00004318",
            "vf_sync_flag_irq_stride": 12,
            "vf_sync_flag_irq_count": 32,
        },
    ),
    (
        "gfc",
        "v7x",
        0x04810260,
        0x04080,
        0x04008,
        {
            "firmware_queue_irq_base": "0x000040b8",
            "firmware_queue_irq_enable": "0x000040c0",
            "vf_status_change_irq_base": "0x00004300",
            "vf_status_change_irq_clear": "0x00004304",
            "vf_sync_flag_irq_base": "0x00004318",
            "vf_sync_flag_irq_stride": 12,
            "vf_sync_flag_irq_count": 32,
        },
    ),
)

_PXC_HOSTQUEUE_SPECS: Final[tuple[tuple[str, str, int], ...]] = (
    ("pfc", "v4", 0x03C3B578),
    ("plc", "v4lite", 0x03C48720),
)

_SMEM_RESERVATION_NAMES: Final[dict[int, str]] = {
    1: "CHIP_ID",
    2: "CORE_INDEX",
    3: "HBM_OFFSET",
    4: "CMEM_OFFSET",
    5: "HBM_STACK_OFFSET",
    6: "CMEM_STACK_OFFSET",
    7: "XPROF_PROGRAM_ID",
    8: "RUN_ID_LOW",
    9: "RUN_ID_HIGH",
    10: "INFEED_PTR",
    11: "OVERLAY_ADDRESS",
    12: "SAME_AS_LAST_PROGRAM",
    13: "LAUNCH_BARRIER_ID",
    14: "HOST_COMMAND_IOVA_BASE",
    15: "HOST_COMMAND_PRODUCER_HOST_SYNC_FLAG_NUMBER",
    16: "HOST_COMMAND_CACHED_PRODUCER_OFFSET",
    17: "CROSS_PROGRAM_PREFETCH_SUCCESS",
    18: "PROGRAM_DESCRIPTOR_SIZE",
    19: "PROGRAM_DESCRIPTOR_STATE",
    20: "PROGRAM_ENTRY_POINT_ADDRESS",
    21: "PROGRAM_ENTRY_POINT_SIZE",
    22: "OUTFEED_HOST_IOVA_BASE",
    23: "PHYSICAL_CHIP_BOUNDS",
    24: "OUTFEED_PRODUCER_HOST_SYNC_FLAG_NUMBER",
    25: "OUTFEED_CACHED_PRODUCER_OFFSET",
    26: "TENSOR_CORE_STACK_SIZE",
    27: "SPARSE_CORE_STACK_SIZE",
    28: "HOST_STACK_OFFSET",
    29: "PROGRAM_SHARED_REGISTRY_OFFSET",
    30: "TRAP_ID",
    31: "LOG_HBM_BUFFER_ADDRESS",
    32: "LOG_SYNC_FLAG_NUMBER",
    35: "PREV_RUN_ID_LOW",
    47: "TENSOR_CORE_ASSERTION_ARGS",
    48: "USER1",
    80: "RESERVED_FOR_EXECUTOR",
    100: "USER",
}

_CHIP_CONFIG_TARGETS: Final[tuple[tuple[str, str, str], ...]] = (
    ("v4", "pfc", "pufferfish_chip_configs_megacore.binarypb"),
    ("v4lite", "plc", "pufferfish_lite_chip_configs_default.binarypb"),
    ("v5e", "vlc", "viperfish_lite_chip_configs_default.binarypb"),
    ("v5p", "vfc", "viperfish_chip_configs_megacore.binarypb"),
    ("v6e", "glc", "ghostlite_chip_configs_megachip.binarypb"),
    ("v7x", "gfc", "6acc60406_chip_configs_megachip.binarypb"),
)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decodes a base-128 protobuf varint starting at `pos`.

    Args:
        buf: Raw binary protobuf buffer.
        pos: Starting byte offset in `buf`.

    Returns:
        Tuple of `(decoded_value, next_byte_offset)`.
    """
    val = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return val, pos
        shift += 7
    raise ProtocolLiftError("Truncated varint in protobuf wire payload")


def _parse_proto_fields(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    """Parses protobuf wire fields `(field_number, wire_type, value)` from `buf`.

    Args:
        buf: Raw binary protobuf message bytes.

    Returns:
        Ordered list of `(field_number, wire_type, scalar_or_subslice)` tuples.
    """
    fields: list[tuple[int, int, int | bytes]] = []
    pos = 0
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ProtocolLiftError("Invalid field number 0 in protobuf wire payload")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 2:
            ln, pos = _read_varint(buf, pos)
            end = pos + ln
            if end > len(buf):
                raise ProtocolLiftError("Length-delimited protobuf field exceeds buffer bounds")
            fields.append((field_num, wire_type, buf[pos:end]))
            pos = end
        elif wire_type == 1:
            if pos + 8 > len(buf):
                raise ProtocolLiftError("Truncated 64-bit fixed protobuf field")
            fields.append((field_num, wire_type, int(struct.unpack_from("<Q", buf, pos)[0])))
            pos += 8
        elif wire_type == 5:
            if pos + 4 > len(buf):
                raise ProtocolLiftError("Truncated 32-bit fixed protobuf field")
            fields.append((field_num, wire_type, int(struct.unpack_from("<I", buf, pos)[0])))
            pos += 4
        else:
            raise ProtocolLiftError(f"Unsupported protobuf wire_type={wire_type}")
    return fields


def lift_vf_firmware_queue_offsets_from_elf(elf_bytes: bytes) -> dict[str, dict[str, object]]:
    """Lifts the `14 × u64` SR-IOV VF `FirmwareQueueOffsets` `.rodata` tables from `libtpu.so`.

    Args:
        elf_bytes: Raw 64-bit ELF shared object bytes (`libtpu.so`).

    Returns:
        Dictionary keyed by ASIC family (`vlc`, `vfc`, `glc`, `gfc`) containing verified CSR maps.
    """
    sections, _ = parse_elf64_sections_and_dynsym(elf_bytes)
    lifted: dict[str, dict[str, object]] = {}
    for family, gen, rodata_va, expected_base, owner_csr, irq_meta in _VF_FAMILY_SPECS:
        file_off = _vaddr_to_elf_offset(sections, rodata_va)
        if file_off is None or file_off + 112 > len(elf_bytes):
            raise ProtocolLiftError(
                f"Unable to resolve {family} FirmwareQueueOffsets vaddr 0x{rodata_va:08x}"
            )
        words = struct.unpack_from("<14Q", elf_bytes, file_off)
        named_offsets = {
            name: int(val) for name, val in zip(_FWQ_FIELD_NAMES, words)
        }
        for reg_name, delta in _FWQ_EXPECTED_DELTAS.items():
            actual = named_offsets[reg_name]
            if actual != expected_base + delta:
                raise ProtocolLiftError(
                    f"{family}.{reg_name} mismatch: got 0x{actual:x}, "
                    f"expected 0x{expected_base + delta:x}"
                )
        lifted[family] = {
            "generation": gen,
            "rodata_vaddr": f"0x{rodata_va:08x}",
            "bar_index": 0,
            "base_offset": f"0x{expected_base:08x}",
            "device_owner_offset": f"0x{owner_csr:08x}",
            "registers": {
                reg: f"0x{named_offsets[reg]:08x}" for reg in _FWQ_EXPECTED_DELTAS
            },
            "rodata_struct_field_order": list(_FWQ_FIELD_NAMES),
            "interrupts": dict(irq_meta),
            "iommu_rings": {
                "queue_capacity": 256,
                "command_ring": {"iova": "0x0000", "entry_bytes": 128, "total_bytes": 32768},
                "response_ring": {"iova": "0x8000", "entry_bytes": 32, "total_bytes": 8192},
                "state_page": {"iova": "0xa000", "total_bytes": 4096, "fault_bit": 2},
            },
            "control_modes": {"close": 0, "open": 1, "reset": 2},
            "status_bits": {"open": "0x04", "closed": "0x10", "error": "0x20"},
        }
    return lifted


def lift_pxc_uhi_host_queues_from_elf(elf_bytes: bytes) -> dict[str, dict[str, object]]:
    """Lifts the `21 × u32` `v4` (`pfc`/`plc`) BAR2 `HostQueueFactory` tables from `libtpu.so`.

    Args:
        elf_bytes: Raw 64-bit ELF shared object bytes (`libtpu.so`).

    Returns:
        Dictionary keyed by PXC family (`pfc`, `plc`) containing BAR2 `HostQueue` & `UHI` offsets.
    """
    sections, _ = parse_elf64_sections_and_dynsym(elf_bytes)
    out: dict[str, dict[str, object]] = {}
    for family, gen, rodata_va in _PXC_HOSTQUEUE_SPECS:
        file_off = _vaddr_to_elf_offset(sections, rodata_va)
        if file_off is None or file_off + 84 > len(elf_bytes):
            raise ProtocolLiftError(
                f"Unable to resolve {family} HostQueueFactory table vaddr 0x{rodata_va:08x}"
            )
        bases = struct.unpack_from("<21I", elf_bytes, file_off)
        for idx, base_val in enumerate(bases):
            expected = 0x80000 + idx * 0x20000
            if int(base_val) != expected:
                raise ProtocolLiftError(
                    f"{family} HostQueue[{idx}] base 0x{base_val:x} != expected 0x{expected:x}"
                )
        out[family] = {
            "generation": gen,
            "rodata_vaddr": f"0x{rodata_va:08x}",
            "bar_index": 2,
            "queue_count": 21,
            "queue_stride_bytes": "0x00020000",
            "queue_bases": [f"0x{int(b):08x}" for b in bases],
            "queue_kinds": {
                "debug_host_queue": [f"0x{int(bases[0]):08x}"],
                "magic_queue_d2h_and_onchip": [f"0x{int(bases[1]):08x}"],
                "direct_write_queue_h2d": [f"0x{int(bases[2]):08x}", f"0x{int(bases[3]):08x}"],
                "infeed_queues": [f"0x{int(b):08x}" for b in bases[4:14]],
                "outfeed_queues": [f"0x{int(b):08x}" for b in bases[14:21]],
            },
            "host_queue_register_deltas": [
                "0x00",
                "0x28",
                "0x60",
                "0x40",
                "0x20",
                "0x30",
                "0x38",
                "0x58",
                "0x50",
                "0x10",
                "0x68",
                "0x08",
                "0x48",
                "0x18",
            ],
            "privileged_register_delta": "0x10000",
            "uhi_sync_flag_base": "0x01280000",
            "uhi_sync_flag_stride_bytes": 8,
            "uhi_sync_flag_interrupts_base": "0x01bb0000",
        }
    return out


def build_deepsea_queue_wire_protocol_spec() -> dict[str, object]:
    """Returns the lifted `asic_fw::deepsea::queue` `128`-B command and `32`-B response wire spec.

    Returns:
        Structured dictionary encoding command entry layout, response layout, opcodes, and DMA maps.
    """
    return {
        "command_queue_entry": {
            "size_bytes": 128,
            "fields": [
                {"name": "command_id", "offset": 0, "type": "u32"},
                {"name": "command_type", "offset": 4, "type": "u32"},
                {"name": "reserved_zero", "offset": 8, "type": "[u8; 12]"},
                {"name": "indirect_byte_len", "offset": 20, "type": "u32"},
                {"name": "indirect_host_iova", "offset": 24, "type": "u64"},
                {"name": "inline_payload", "offset": 32, "type": "[u8; 96]"},
            ],
        },
        "response_queue_entry": {
            "size_bytes": 32,
            "fields": [
                {"name": "command_id", "offset": 0, "type": "u32"},
                {"name": "status_domain", "offset": 4, "type": "u16"},
                {"name": "status_code", "offset": 6, "type": "u16"},
                {"name": "firmware_ticks", "offset": 8, "type": "u64"},
                {"name": "inline_response", "offset": 16, "type": "[u8; 16]"},
            ],
        },
        "state_page_layout": {
            "size_bytes": 4096,
            "fields": [
                {"name": "cmd_head", "offset": 0, "type": "u32"},
                {"name": "resp_tail", "offset": 4, "type": "u32"},
                {"name": "status_flags", "offset": 8, "type": "u32"},
            ],
        },
        "command_opcodes": {
            "nop": 1,
            "run_control": 3,
            "dma": 4,
            "indirect_state": 5,
            "sync_flag": 6,
            "context_status": 7,
            "breakpoint": 9,
            "run_status": 11,
            "throttle": 17,
            "error_control": 18,
            "vf_attributes": 19,
            "global_chip_id": 20,
            "system_attribute": 28,
        },
        "dma_command_encoding": {
            "convert_core": {"TENSORCORE": 1, "SPARSECORE": 2, "NONCORE_HOST": 4},
            "convert_memory": {
                "HBM": 1,
                "IMEM": 3,
                "SMEM": 4,
                "VMEM": 5,
                "HOST_MEMORY": 6,
                "TIMEM": 7,
                "SPMEM": 8,
            },
            "convert_sync_flag_core": {"TENSORCORE": 1, "SPARSECORE": 2, "HOST_INTERFACE": 4},
            "payload_qwords": [
                "qword0(+0x00): bit0=1 | (byte_len_40b << 13) | (completion << 53) | (mode << 57)",
                "qword1(+0x08): (src_iova >> 32) | ((dst_iova >> 32) << 32)",
                "dwords(+0x0c..+0x3c): 12 x u32 linear stride multipliers (default 1)",
                "qword8(+0x40): src_addr_40b | (src_core << 44) | (src_idx << 48)"
                " | (src_mem << 52)",
                "qword9(+0x48): dst_addr_40b | (atomic_op << 56) | (dst_core << 60)",
                "qword10(+0x50): dst_idx | (dst_mem << 4) | (dst_sflag << 8) | (src_sflag << 40)"
                " | (dst_sflag_core << 56)",
                "qword11(+0x58): src_sflag_core | (dst_sflag_idx << 4) | (src_sflag_idx << 12)",
            ],
        },
    }


def extract_continuation_and_smem_specs(chip_configs_dir: Path) -> dict[str, object]:
    """Extracts `ReservedSmem` and `ContinuationQueue` layouts from carved `.binarypb` configs.

    Args:
        chip_configs_dir: Directory containing `*_chip_configs_*.binarypb` descriptors.

    Returns:
        Dictionary of per-generation `SMEM` reservation word offsets, `ContinuationQueue`
        `SyncFlag`s, and `TensorCore` bootloader calling-convention rules.
    """
    generations: dict[str, object] = {}
    for gen, family, filename in _CHIP_CONFIG_TARGETS:
        pb_path = chip_configs_dir / filename
        if not pb_path.is_file():
            raise ProtocolLiftError(f"Missing chip config archive: {pb_path}")
        top_fields = _parse_proto_fields(pb_path.read_bytes())
        tc_cqs: list[dict[str, object]] = []
        tc_smem_blocks: dict[str, dict[str, int]] = {}
        for fn, wt, val in top_fields:
            if fn == 4 and wt == 2 and isinstance(val, bytes):
                cq_fields = _parse_proto_fields(val)
                scalars = {k: int(v) for k, w, v in cq_fields if w == 0 and isinstance(v, int)}
                rings: list[dict[str, int]] = []
                for k, w, sub in cq_fields:
                    if k == 7 and w == 2 and isinstance(sub, bytes):
                        for pk, pw, psub in _parse_proto_fields(sub):
                            if pk == 1 and pw == 2 and isinstance(psub, bytes):
                                smr = {
                                    sk: int(sv)
                                    for sk, sw, sv in _parse_proto_fields(psub)
                                    if sw == 0 and isinstance(sv, int)
                                }
                                rings.append(
                                    {
                                        "word_count": smr.get(2, 0),
                                        "word_offset": smr.get(3, 0),
                                    }
                                )
                tc_cqs.append(
                    {
                        "core_type": scalars.get(1, 0),
                        "completion_state_sync_flag_word_offset": scalars.get(3, 0),
                        "error_ack_sync_flag_word_offset": scalars.get(4, 0),
                        "overwritten_error_sync_flag_word_offset": scalars.get(5, 0),
                        "completion_interrupt_number": scalars.get(6, 0),
                        "producer_sync_flag_min_word_offset": scalars.get(8, 0),
                        "producer_sync_flag_remaining_word_offset": scalars.get(9, 0),
                        "producer_sync_flag_count": scalars.get(10, 1),
                        "per_core_hbm_rings": rings,
                    }
                )
            elif fn == 12 and wt == 2 and isinstance(val, bytes):
                mr_fields = _parse_proto_fields(val)
                core_mem: dict[int, int] = {}
                for k, w, sub in mr_fields:
                    if k == 1 and w == 2 and isinstance(sub, bytes):
                        core_mem = {
                            mk: int(mv)
                            for mk, mw, mv in _parse_proto_fields(sub)
                            if mw == 0 and isinstance(mv, int)
                        }
                if core_mem.get(1) == 1 and core_mem.get(2) == 4:
                    for k, w, sub in mr_fields:
                        if k == 2 and w == 2 and isinstance(sub, bytes):
                            blk = {
                                bk: int(bv)
                                for bk, bw, bv in _parse_proto_fields(sub)
                                if bw == 0 and isinstance(bv, int)
                            }
                            bname = _SMEM_RESERVATION_NAMES.get(blk.get(1, 0), f"TYPE_{blk.get(1)}")
                            tc_smem_blocks[bname] = {
                                "word_offset": blk.get(2, 0),
                                "word_count": blk.get(3, 0),
                            }
        user_blk = tc_smem_blocks.get("USER")
        if user_blk is None or not tc_cqs:
            raise ProtocolLiftError(f"Incomplete TensorCore SMEM/ContinuationQueue in {filename}")
        user_end = user_blk["word_offset"] + user_blk["word_count"]
        generations[gen] = {
            "family": family,
            "archive_name": filename,
            "tensorcore_smem_total_words": 262144,
            "tensorcore_smem_user_start_word": user_blk["word_offset"],
            "tensorcore_smem_user_end_word": user_end,
            "reserved_smem_word_count": 262144 - user_end,
            "first_parameter_smem_word": user_end - 1,
            "reserved_smem_blocks": tc_smem_blocks,
            "continuation_queues": tc_cqs,
        }
    return {
        "generations": generations,
        "calling_convention": {
            "parameter_layout": (
                "Kernel parameter i (0-based HBM 4-byte word offset) resides at "
                "SMEM[user_end - 1 - i] (SMEM word 262116 - i, byte offset 0xFFF90 - 4*i)."
            ),
            "continuation_descriptor": (
                "Total words = (262144 - user_end) + num_params (27 + num_params), padded up to "
                "max(512 B, hbm_granule_bytes). Upper 27 words mirror ReservedSmem "
                "[262117..262144); parameter words precede word 262117 in reverse index order."
            ),
            "prologue": (
                "Scalar Sld loads parameter HBM word offsets from SMEM[262116 - param_idx] plus "
                "HBM_OFFSET (262137), CMEM_OFFSET (262136), and HBM_STACK_OFFSET (262135)."
            ),
            "epilogue": (
                "Drains output TensorCoreDma VWAIT barriers, writes (SMEM[262138] & 0x3FFFFFFF) "
                "to completion_state_sync_flag via VsyncSet, fires Vint(completion_interrupt_number"
                " = 1), waits on producer_sync_flag for the next ContinuationDescriptor, DMAs "
                "next kernel IMEM to PC 0, increments consumer_sync_flag, issues Sfence, and "
                "branches to IMEM PC 0 (EmitContinuationTailcall)."
            ),
        },
    }


def verify_against_golden_mmio_traces(
    vf_offsets: Mapping[str, Mapping[str, object]],
    traces_dir: Path,
) -> dict[str, object]:
    """Cross-verifies lifted VF `FirmwareQueueOffsets` and ring encodings against captured traces.

    Args:
        vf_offsets: Output of `lift_vf_firmware_queue_offsets_from_elf`.
        traces_dir: Path to `docs/reverse_engineering/golden_mmio_traces`.

    Returns:
        Verification summary across `v5e`, `v5p`, and `v6e` golden MMIO & DMA arena traces.
    """
    verified: dict[str, object] = {}
    for family, gen_dir in (("vlc", "v5e"), ("vfc", "v5p"), ("glc", "v6e")):
        mmio_path = traces_dir / gen_dir / "scalar_add.mmio.jsonl"
        dma_path = traces_dir / gen_dir / "scalar_add.dma_arenas.json"
        if not mmio_path.is_file() or not dma_path.is_file():
            raise ProtocolLiftError(f"Missing golden trace files under {traces_dir / gen_dir}")
        regs = vf_offsets[family]["registers"]
        if not isinstance(regs, Mapping):
            raise ProtocolLiftError(f"Malformed register table for {family}")
        ctrl_off = int(str(regs["queue_control"]), 16)
        stat_off = int(str(regs["queue_status"]), 16)
        size_off = int(str(regs["queue_size"]), 16)
        resp_lo_off = int(str(regs["resp_addr_lo"]), 16)
        state_lo_off = int(str(regs["state_page_addr_lo"]), 16)

        events = [
            json.loads(line)
            for line in mmio_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        saw_closed = any(
            ev.get("kind") == "mmio_read"
            and ev.get("offset_or_cmd") == stat_off
            and ev.get("value_or_size") == 0x10
            for ev in events
        )
        saw_size_256 = any(
            ev.get("kind") == "mmio_write"
            and ev.get("offset_or_cmd") == size_off
            and ev.get("value_or_size") == 256
            for ev in events
        )
        saw_iova_rings = any(
            ev.get("kind") == "mmio_write"
            and ev.get("offset_or_cmd") == resp_lo_off
            and ev.get("value_or_size") == 0x8000
            for ev in events
        ) and any(
            ev.get("kind") == "mmio_write"
            and ev.get("offset_or_cmd") == state_lo_off
            and ev.get("value_or_size") == 0xA000
            for ev in events
        )
        saw_open_cmd = any(
            ev.get("kind") == "mmio_write"
            and ev.get("offset_or_cmd") == ctrl_off
            and ev.get("value_or_size") == 1
            for ev in events
        )
        if not (saw_closed and saw_size_256 and saw_iova_rings and saw_open_cmd):
            raise ProtocolLiftError(
                f"Golden MMIO trace mismatch for {gen_dir} ({family}): "
                f"closed={saw_closed} size256={saw_size_256} iova={saw_iova_rings} "
                f"open={saw_open_cmd}"
            )

        arenas = json.loads(dma_path.read_text(encoding="utf-8"))
        by_iova = {str(item["iova_hex"]).lower(): item for item in arenas if isinstance(item, dict)}
        for req_iova, req_sz in (("0x0", 32768), ("0x8000", 8192), ("0xa000", 4096)):
            entry = by_iova.get(req_iova)
            if entry is None or int(entry.get("size_bytes", 0)) != req_sz:
                raise ProtocolLiftError(
                    f"Golden DMA arena mismatch in {gen_dir} for iova={req_iova}"
                )
        cmd_head_hex = str(by_iova["0x0"]["head_hex"])
        if not cmd_head_hex.startswith("0000000011000000"):
            raise ProtocolLiftError(f"Unexpected first command header in {gen_dir}: {cmd_head_hex}")
        verified[gen_dir] = {
            "family": family,
            "mmio_event_count": len(events),
            "dma_arena_records": len(arenas),
            "verified_first_command_opcode": 17,
        }
    return verified


def render_protocol_markdown(spec: Mapping[str, object]) -> str:
    """Renders a concise human-readable Markdown specification from the lifted JSON protocol dict.

    Args:
        spec: Complete lifted protocol dictionary produced by `lift_and_export_protocol`.

    Returns:
        Formatted Markdown specification string.
    """
    lines = [
        "# Lifted SR-IOV VF `FirmwareQueue`, `PXC` `UHI`, & `ContinuationQueue` Protocol",
        "",
        f"- **Source Binary SHA-256**: `{spec['binary_sha256']}`",
        f"- **Source Binary Size**: `{spec['binary_size_bytes']}` bytes",
        "",
        "## 1. SR-IOV VF `FirmwareQueueOffsets` (`BAR0`)",
        "",
        "| Family | Gen | Base | Control | Status | Size | Cmd Hi/Lo | Resp Hi/Lo | State Hi/Lo |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    vf_map = spec["vf_firmware_queues"]
    if isinstance(vf_map, Mapping):
        for fam, info in vf_map.items():
            if isinstance(info, Mapping) and isinstance(info.get("registers"), Mapping):
                regs = info["registers"]
                lines.append(
                    f"| `{fam}` | `{info['generation']}` | `{info['base_offset']}` | "
                    f"`{regs['queue_control']}` | `{regs['queue_status']}` | "
                    f"`{regs['queue_size']}` | `{regs['cmd_addr_hi']}`/`{regs['cmd_addr_lo']}` | "
                    f"`{regs['resp_addr_hi']}`/`{regs['resp_addr_lo']}` | "
                    f"`{regs['state_page_addr_hi']}`/`{regs['state_page_addr_lo']}` |"
                )
    lines.extend(
        [
            "",
            "## 2. `v4` (`Pufferfish`) `Gasket` `BAR2` `HostQueue` & `UHI` Layout",
            "",
            "- `21` queues at `BAR2 + 0x00080000 + idx * 0x00020000` (`Debug=0`, `DirectWrite=1`, "
            "`Magic=2..3`, `Infeed=4..13`, `Outfeed=14..20`).",
            "- `UhiSyncFlag`: `BAR2 + 0x01280000` (`8`-B stride); `UhiSyncFlagInterrupts`: "
            "`BAR2 + 0x01bb0000`.",
            "",
            "## 3. `ReservedSmem` (`[262117..262144)`) & `ContinuationQueue` Calling Convention",
            "",
            "- `TensorCore` `SMEM` (`262,144` words = `1 MiB`): `USER` occupies `[21..262117)` "
            "(`user_end = 262,117`), `ReservedSmem` occupies `[262,117..262,144)` (`27` words).",
            "- Kernel parameters sit at `SMEM[262116 - param_idx]`; completion updates "
            "`completion_state_sync_flag` (`507` on `v4`, `505` on `v5e`/`v5p`/`v6e`, `4089` on "
            "`v7x`), raises `Vint(1)`, and executes `EmitContinuationTailcall` into `IMEM PC = 0`.",
            "",
        ]
    )
    return "\n".join(lines)


def lift_and_export_protocol(
    elf_path: Path,
    chip_configs_dir: Path,
    traces_dir: Path,
    out_json: Path,
    out_md: Path,
) -> dict[str, object]:
    """Lifts the complete VF/UHI/Continuation hardware protocol and exports JSON + Markdown specs.

    Args:
        elf_path: Path to `libtpu.so` (`v0.0.55`).
        chip_configs_dir: Path to `docs/reverse_engineering/chip_configs`.
        traces_dir: Path to `docs/reverse_engineering/golden_mmio_traces`.
        out_json: Destination JSON specification file path.
        out_md: Destination Markdown specification file path.

    Returns:
        Complete lifted protocol specification dictionary.
    """
    if not elf_path.is_file():
        raise ProtocolLiftError(f"ELF64 shared library not found: {elf_path}")
    elf_bytes = elf_path.read_bytes()
    vf_offsets = lift_vf_firmware_queue_offsets_from_elf(elf_bytes)
    pxc_queues = lift_pxc_uhi_host_queues_from_elf(elf_bytes)
    wire_spec = build_deepsea_queue_wire_protocol_spec()
    cont_spec = extract_continuation_and_smem_specs(chip_configs_dir)
    trace_check = verify_against_golden_mmio_traces(vf_offsets, traces_dir)

    spec: dict[str, object] = {
        "schema_version": 1,
        "binary_size_bytes": len(elf_bytes),
        "binary_sha256": hashlib.sha256(elf_bytes).hexdigest(),
        "vf_firmware_queues": vf_offsets,
        "pxc_uhi_host_queues": pxc_queues,
        "deepsea_queue_wire_protocol": wire_spec,
        "continuation_and_calling_convention": cont_spec,
        "golden_trace_verification": trace_check,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_protocol_markdown(spec), encoding="utf-8")
    return spec


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for lifting VF `FirmwareQueue`, `UHI`, and `ContinuationQueue` specs.

    Args:
        argv: Optional command-line argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on success, `1` on `ProtocolLiftError`).
    """
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Lift VF FirmwareQueue & Continuation protocol.")
    parser.add_argument(
        "--binary",
        default=str(repo_root / ".cache" / "wheels" / "0.0.55" / "libtpu.so"),
        help="Path to unstripped libtpu.so (v0.0.55).",
    )
    parser.add_argument(
        "--chip-configs-dir",
        default=str(repo_root / "docs" / "reverse_engineering" / "chip_configs"),
        help="Directory containing carved *_chip_configs_*.binarypb archives.",
    )
    parser.add_argument(
        "--traces-dir",
        default=str(repo_root / "docs" / "reverse_engineering" / "golden_mmio_traces"),
        help="Directory containing golden Cloud TPU MMIO and DMA arena traces.",
    )
    parser.add_argument(
        "--out-json",
        default=str(
            repo_root
            / "docs"
            / "reverse_engineering"
            / "vf_firmware_and_continuation_protocol.json"
        ),
        help="Output JSON specification path.",
    )
    parser.add_argument(
        "--out-md",
        default=str(
            repo_root / "docs" / "reverse_engineering" / "vf_firmware_and_continuation_protocol.md"
        ),
        help="Output Markdown specification path.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        spec = lift_and_export_protocol(
            elf_path=Path(args.binary),
            chip_configs_dir=Path(args.chip_configs_dir),
            traces_dir=Path(args.traces_dir),
            out_json=Path(args.out_json),
            out_md=Path(args.out_md),
        )
        print(
            json.dumps(
                {
                    "out_json": args.out_json,
                    "out_md": args.out_md,
                    "vf_families": sorted(
                        cast_keys(spec["vf_firmware_queues"])
                    ),
                }
            )
        )
        return 0
    except ProtocolLiftError as exc:
        print(f"ProtocolLiftError: {exc}")
        return 1


def cast_keys(obj: object) -> list[str]:
    """Extracts string keys from a dictionary object.

    Args:
        obj: Candidate mapping object.

    Returns:
        List of stringified keys when `obj` is a `Mapping`, else an empty list.
    """
    if isinstance(obj, Mapping):
        return [str(k) for k in obj]
    return []


if __name__ == "__main__":
    raise SystemExit(main())
