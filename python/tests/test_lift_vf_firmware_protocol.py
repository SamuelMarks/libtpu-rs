"""Unit and 100% branch coverage tests for `scripts/lift_vf_firmware_protocol.py`."""

from __future__ import annotations

import json
import runpy
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.lift_vf_firmware_protocol as lvp


def _build_synthetic_rodata_elf64(
    *,
    mutate_vlc_ctrl: int | None = None,
    mutate_pfc_base0: int | None = None,
    truncate_gfc: bool = False,
    truncate_plc: bool = False,
) -> bytes:
    """Constructs a minimal compact 64-bit ELF containing the `.rodata` hardware offset tables.

    Uses separate `.rodata` sections placed directly at each table's exact virtual address so the
    synthetic fixture is `< 4 KiB` instead of `76 MiB`.

    Args:
        mutate_vlc_ctrl: Optional override for `vlc.queue_control` to exercise mismatch detection.
        mutate_pfc_base0: Optional override for `pfc` `HostQueue[0]` to exercise mismatch detection.
        truncate_gfc: If True, omits the `gfc` `.rodata` section to exercise missing-section error.
        truncate_plc: If True, omits the `plc` `.rodata` section to exercise missing-section error.

    Returns:
        Serialized compact 64-bit little-endian ELF bytes.
    """
    def pack_fwq(base: int, ctrl_override: int | None = None) -> bytes:
        """Packs a 14-qword `FirmwareQueueOffsets` table for `base`.

        Args:
            base: Base BAR0 byte offset (`0x10000` or `0x04080`).
            ctrl_override: Optional `queue_control` override value.

        Returns:
            112-byte little-endian `14 × u64` table.
        """
        ctrl = base if ctrl_override is None else ctrl_override
        vals = (
            base + 0x10,
            base + 0x14,
            base + 0x1C,
            base + 0x18,
            ctrl,
            base + 0x08,
            base + 0x0C,
            base + 0x20,
            base + 0x24,
            base + 0x2C,
            base + 0x28,
            base + 0x04,
            base + 0x30,
            base + 0x34,
        )
        return struct.pack("<14Q", *vals)

    def pack_hq(first_override: int | None = None) -> bytes:
        """Packs a 21-dword `HostQueueFactory` BAR2 base table.

        Args:
            first_override: Optional override for `bases[0]`.

        Returns:
            84-byte little-endian `21 × u32` table.
        """
        bases = [0x80000 + i * 0x20000 for i in range(21)]
        if first_override is not None:
            bases[0] = first_override
        return struct.pack("<21I", *bases)

    blobs: list[tuple[bytes, int, bytes]] = [
        (b".rodata.vlc", 0x0481A6A0, pack_fwq(0x10000, mutate_vlc_ctrl)),
        (b".rodata.vfc", 0x047D9250, pack_fwq(0x10000)),
        (b".rodata.glc", 0x04815150, pack_fwq(0x04080)),
    ]
    if not truncate_gfc:
        blobs.append((b".rodata.gfc", 0x04810260, pack_fwq(0x04080)))
    blobs.append((b".rodata.pfc", 0x03C3B578, pack_hq(mutate_pfc_base0)))
    if not truncate_plc:
        blobs.append((b".rodata.plc", 0x03C48720, pack_hq()))

    shstr = bytearray(b"\x00.shstrtab\x00")
    name_offs: list[int] = []
    for sname, _, _ in blobs:
        name_offs.append(len(shstr))
        shstr.extend(sname + b"\x00")

    cursor = 64
    shstr_off = cursor
    cursor += len(shstr)

    placed: list[tuple[int, int, int, int]] = []
    for idx, (_, vaddr, data) in enumerate(blobs):
        placed.append((name_offs[idx], vaddr, cursor, len(data)))
        cursor += len(data)

    sh_off = cursor
    sh_entries = [b"\x00" * 64]
    sh_entries.append(
        struct.pack(
            "<IIQQQQIIQQ",
            1,
            3,
            0,
            0,
            shstr_off,
            len(shstr),
            0,
            0,
            1,
            0,
        )
    )
    for noff, vaddr, foff, dlen in placed:
        sh_entries.append(
            struct.pack(
                "<IIQQQQIIQQ",
                noff,
                1,
                2,
                vaddr,
                foff,
                dlen,
                0,
                0,
                8,
                0,
            )
        )

    e_ident = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,
        62,
        1,
        0,
        0,
        sh_off,
        0,
        64,
        0,
        0,
        64,
        len(sh_entries),
        1,
    )
    body = bytearray(ehdr)
    body.extend(shstr)
    for _, _, data in blobs:
        body.extend(data)
    for entry in sh_entries:
        body.extend(entry)
    return bytes(body)


def test_protobuf_wire_helpers_and_error_branches() -> None:
    """Verifies varint, fixed32/fixed64, length-delimited, and malformed protobuf error branches."""
    # Valid fixed64 (wire_type 1), fixed32 (wire_type 5), multi-byte varint (wire_type 0), and bytes
    payload = (
        bytes([(1 << 3) | 0, 0xAC, 0x02])
        + bytes([(2 << 3) | 1])
        + struct.pack("<Q", 0x1122334455667788)
        + bytes([(3 << 3) | 5])
        + struct.pack("<I", 0xAABBCCDD)
        + bytes([(4 << 3) | 2, 2, 0xDE, 0xAD])
    )
    parsed = lvp._parse_proto_fields(payload)
    assert parsed == [
        (1, 0, 300),
        (2, 1, 0x1122334455667788),
        (3, 5, 0xAABBCCDD),
        (4, 2, b"\xde\xad"),
    ]

    for bad in (
        b"\x80",
        b"\x00\x01",
        bytes([(1 << 3) | 2, 5, 1, 2]),
        bytes([(1 << 3) | 1, 1, 2, 3]),
        bytes([(1 << 3) | 5, 1, 2]),
        bytes([(1 << 3) | 3]),
    ):
        with pytest.raises(lvp.ProtocolLiftError):
            lvp._parse_proto_fields(bad)

    assert lvp.cast_keys({"b": 1, "a": 2}) == ["b", "a"]
    assert lvp.cast_keys(["not_a_mapping"]) == []


def test_lift_vf_and_pxc_tables_and_real_repo_export(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies synthetic ELF64 lifting, error branches, and full export against repo traces.

    Args:
        tmp_path: Temporary pytest directory fixture.
        capsys: Standard output capture fixture.
    """
    elf_ok = _build_synthetic_rodata_elf64()
    vf = lvp.lift_vf_firmware_queue_offsets_from_elf(elf_ok)
    assert set(vf) == {"vlc", "vfc", "glc", "gfc"}
    pxc = lvp.lift_pxc_uhi_host_queues_from_elf(elf_ok)
    assert set(pxc) == {"pfc", "plc"}

    # Error branches in ELF64 table lifters
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.lift_vf_firmware_queue_offsets_from_elf(
            _build_synthetic_rodata_elf64(truncate_gfc=True)
        )
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.lift_vf_firmware_queue_offsets_from_elf(
            _build_synthetic_rodata_elf64(mutate_vlc_ctrl=0x10004)
        )
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.lift_pxc_uhi_host_queues_from_elf(_build_synthetic_rodata_elf64(truncate_plc=True))
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.lift_pxc_uhi_host_queues_from_elf(
            _build_synthetic_rodata_elf64(mutate_pfc_base0=0x90000)
        )

    repo_root = Path(__file__).resolve().parents[2]
    chip_dir = repo_root / "docs" / "reverse_engineering" / "chip_configs"
    traces_dir = repo_root / "docs" / "reverse_engineering" / "golden_mmio_traces"

    bin_path = tmp_path / "synthetic_libtpu.so"
    bin_path.write_bytes(elf_ok)
    out_json = tmp_path / "out" / "spec.json"
    out_md = tmp_path / "out" / "spec.md"

    rc = lvp.main(
        [
            "--binary",
            str(bin_path),
            "--chip-configs-dir",
            str(chip_dir),
            "--traces-dir",
            str(traces_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1
    cont = loaded["continuation_and_calling_convention"]["generations"]
    assert cont["v5e"]["tensorcore_smem_user_end_word"] == 262117
    assert cont["v6e"]["reserved_smem_word_count"] == 27
    assert "# Lifted SR-IOV VF `FirmwareQueue`" in out_md.read_text(encoding="utf-8")

    # Non-mapping branch in render_protocol_markdown
    md_minimal = lvp.render_protocol_markdown(
        {
            "binary_sha256": "00",
            "binary_size_bytes": 1,
            "vf_firmware_queues": {"bad": "not_a_dict"},
        }
    )
    assert "Source Binary SHA-256" in md_minimal
    md_non_map = lvp.render_protocol_markdown(
        {
            "binary_sha256": "00",
            "binary_size_bytes": 1,
            "vf_firmware_queues": "not_a_mapping",
        }
    )
    assert "Source Binary Size" in md_non_map

    # Missing binary CLI error return code 1
    rc_err = lvp.main(["--binary", str(tmp_path / "missing_libtpu.so")])
    assert rc_err == 1
    _ = capsys.readouterr()

    # Missing chip config & incomplete chip config branches
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.extract_continuation_and_smem_specs(tmp_path / "empty_chip_dir")

    incomplete_dir = tmp_path / "incomplete_chips"
    incomplete_dir.mkdir(parents=True, exist_ok=True)
    for _, _, fname in lvp._CHIP_CONFIG_TARGETS:
        # Valid top-level non-CQ/non-MemRes varint field (field 1 = 3) + non-TC MemRes (field 12)
        non_tc_mr = bytes([(1 << 3) | 2, 4, (1 << 3) | 0, 3, (2 << 3) | 0, 5])
        (incomplete_dir / fname).write_bytes(
            bytes([(1 << 3) | 0, 3, (12 << 3) | 2, len(non_tc_mr)]) + non_tc_mr
        )
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.extract_continuation_and_smem_specs(incomplete_dir)


def test_golden_trace_verification_error_branches_and_main_guard(tmp_path: Path) -> None:
    """Verifies all golden MMIO/DMA trace validation failure paths and `__main__` execution.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    vf = lvp.lift_vf_firmware_queue_offsets_from_elf(_build_synthetic_rodata_elf64())

    # 1. Missing trace files
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.verify_against_golden_mmio_traces(vf, tmp_path / "no_traces")

    # 2. Malformed registers entry
    repo_root = Path(__file__).resolve().parents[2]
    real_traces = repo_root / "docs" / "reverse_engineering" / "golden_mmio_traces"
    bad_vf: dict[str, dict[str, object]] = dict(vf)
    bad_vf["vlc"] = {"registers": "invalid"}
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.verify_against_golden_mmio_traces(bad_vf, real_traces)

    # 3. MMIO event mismatch
    tdir = tmp_path / "traces_bad_mmio"
    (tdir / "v5e").mkdir(parents=True, exist_ok=True)
    (tdir / "v5e" / "scalar_add.mmio.jsonl").write_text(
        "\n" + json.dumps({"seq": 1, "kind": "open", "fd_or_bar": 3}) + "\n",
        encoding="utf-8",
    )
    (tdir / "v5e" / "scalar_add.dma_arenas.json").write_text("[]", encoding="utf-8")
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.verify_against_golden_mmio_traces(vf, tdir)

    # 4. Valid MMIO events but missing DMA arena / wrong command header
    valid_v5e_mmio = "\n".join(
        json.dumps(ev)
        for ev in (
            {"kind": "mmio_read", "offset_or_cmd": 0x10004, "value_or_size": 0x10},
            {"kind": "mmio_write", "offset_or_cmd": 0x1000C, "value_or_size": 256},
            {"kind": "mmio_write", "offset_or_cmd": 0x10024, "value_or_size": 0x8000},
            {"kind": "mmio_write", "offset_or_cmd": 0x10034, "value_or_size": 0xA000},
            {"kind": "mmio_write", "offset_or_cmd": 0x10000, "value_or_size": 1},
        )
    )
    (tdir / "v5e" / "scalar_add.mmio.jsonl").write_text(valid_v5e_mmio, encoding="utf-8")
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.verify_against_golden_mmio_traces(vf, tdir)

    (tdir / "v5e" / "scalar_add.dma_arenas.json").write_text(
        json.dumps(
            [
                "ignore_non_dict",
                {"iova_hex": "0x0", "size_bytes": 32768, "head_hex": "ffffffffffffffff"},
                {"iova_hex": "0x8000", "size_bytes": 8192, "head_hex": "00"},
                {"iova_hex": "0xa000", "size_bytes": 4096, "head_hex": "00"},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(lvp.ProtocolLiftError):
        lvp.verify_against_golden_mmio_traces(vf, tdir)

    # 5. Execute `__main__` guard via runpy
    bin_path = tmp_path / "runpy_libtpu.so"
    bin_path.write_bytes(_build_synthetic_rodata_elf64())
    script_path = repo_root / "scripts" / "lift_vf_firmware_protocol.py"
    argv_runpy = [
        str(script_path),
        "--binary",
        str(bin_path),
        "--chip-configs-dir",
        str(repo_root / "docs" / "reverse_engineering" / "chip_configs"),
        "--traces-dir",
        str(real_traces),
        "--out-json",
        str(tmp_path / "rp.json"),
        "--out-md",
        str(tmp_path / "rp.md"),
    ]
    with patch.object(sys, "argv", argv_runpy), pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(script_path), run_name="__main__")
    assert exc_info.value.code == 0
