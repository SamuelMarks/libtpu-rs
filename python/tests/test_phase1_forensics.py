"""Unit and 100% branch tests for Phase 1 forensics, lifter, and differential oracle scripts."""

from __future__ import annotations

import ctypes
import hashlib
import json
import runpy
import struct
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import libtpu
import scripts.differential_oracle as do
import scripts.ghidra_lift_isa_and_abi as gl
import scripts.pre_commit as pc
import scripts.re_extract as rx

NL: str = chr(10)


def _build_forensics_elf64(
    include_pdesc: bool = True,
    include_ftoc: bool = True,
    include_eh_frame: bool = True,
    include_text: bool = True,
) -> bytes:
    """Builds a rich synthetic 64-bit ELF shared object exercising all forensics branches.

    Args:
        include_pdesc: Whether to emit `protodesc_cold`.
        include_ftoc: Whether to emit `filewrapper_toc`.
        include_eh_frame: Whether to emit `.eh_frame`.
        include_text: Whether to emit `.text` and `.data.rel.ro`.

    Returns:
        Serialized ELF64 byte buffer.
    """
    sh_names = [b"", b".shstrtab", b".rodata", b".rela.dyn", b".bss"]
    if include_pdesc:
        sh_names.append(b"protodesc_cold")
    if include_ftoc:
        sh_names.append(b"filewrapper_toc")
    if include_eh_frame:
        sh_names.append(b".eh_frame")
    if include_text:
        sh_names.append(b".text")
        sh_names.append(b".data.rel.ro")

    sh_offsets: dict[bytes, int] = {}
    shstr_parts: list[bytes] = []
    cur = 0
    for nm in sh_names:
        sh_offsets[nm] = cur
        chunk = nm + b"\x00"
        shstr_parts.append(chunk)
        cur += len(chunk)
    shstrtab = b"".join(shstr_parts)

    base_va = 0x100000
    ehdr_sz = 64
    buf = bytearray(b"\x00" * ehdr_sz)

    def pad8() -> None:
        """Pads `buf` with zero bytes to an 8-byte boundary."""
        while len(buf) % 8 != 0:
            buf.append(0)

    shstr_off = len(buf)
    buf.extend(shstrtab)
    pad8()

    # .rodata: RTTI type strings + FileToc names + FileToc payload
    rodata_off = len(buf)
    rodata_va = base_va + rodata_off
    rtti_entries = [
        b"N7asic_sw7deepsea3FooE\x00",
        b"N3xla9jellyfish3BarE\x00",
        b"N9megascale3BazE\x00",
        b"N10tpu_driver3QuxE\x00",
        b"N3tpu3MuxE\x00",
    ]
    rtti_vaddrs: list[int] = []
    for entry in rtti_entries:
        rtti_vaddrs.append(base_va + len(buf))
        buf.extend(entry)
    toc_name_va = base_va + len(buf)
    buf.extend(b"viperfish_scs_barnacore.bin\x00")
    empty_name_va = base_va + len(buf)
    buf.extend(b"\x00")
    toc_data_va = base_va + len(buf)
    toc_payload = b"hello-tpu-toc"
    buf.extend(toc_payload)
    # Unterminated tail string for nul <= name_off coverage
    unterm_name_va = base_va + len(buf)
    rodata_len = len(buf) - rodata_off
    pad8()

    # protodesc_cold: valid 2-byte varint name (>128 chars), non-proto, non-0x0A, truncated varint
    pdesc_off = len(buf)
    pdesc_va = base_va + pdesc_off
    long_proto_name = (
        "platforms/deepsea/jellyfish/pufferfish/dragonfish/ghostlite/6acc60406/"
        + ("a" * 65)
        + "_tac_tec.proto"
    ).encode("ascii")
    # Encode length as 2-byte varint
    plen = len(long_proto_name)
    varint_len = bytes([(plen & 0x7F) | 0x80, plen >> 7])
    fd_valid = b"\x0a" + varint_len + long_proto_name
    fd_valid_va = base_va + len(buf)
    buf.extend(fd_valid)

    fd_non_proto = b"\x0a\x08notproto"
    fd_non_proto_va = base_va + len(buf)
    buf.extend(fd_non_proto)

    fd_not_0a = b"\x12\x08badstart"
    fd_not_0a_va = base_va + len(buf)
    buf.extend(fd_not_0a)

    fd_trunc_varint = b"\x0a" + (b"\x80" * 9)
    fd_trunc_va = base_va + len(buf)
    buf.extend(fd_trunc_varint)

    fd_over_str = b"\x0a\x50short" + b"1234"
    fd_over_str_va = base_va + len(buf)
    buf.extend(fd_over_str)
    pdesc_len = len(buf) - pdesc_off
    pad8()

    # .data.rel.ro: DescriptorTables + FileToc chain + PJRT_Extension_Base headers
    drel_off = len(buf)
    drel_va = base_va + drel_off

    def add_desc_table(flags: int, sz: int) -> int:
        """Appends a synthetic `DescriptorTable` struct to `buf`.

        Args:
            flags: `DescriptorTable` flags word.
            sz: Encoded `FileDescriptorProto` byte length.

        Returns:
            Virtual address of the appended `DescriptorTable`.
        """
        va = base_va + len(buf)
        buf.extend(struct.pack("<IIQQQ", flags, sz, 0, 0, 0))
        return va

    tbl_valid = add_desc_table(0, len(fd_valid))
    tbl_non_proto = add_desc_table(0, len(fd_non_proto))
    tbl_not_0a = add_desc_table(0, len(fd_not_0a))
    tbl_trunc = add_desc_table(0, len(fd_trunc_varint))
    tbl_over_str = add_desc_table(0, len(fd_over_str))
    tbl_bad_flags = add_desc_table(1, 16)

    # FileToc entries (40 bytes each)
    toc0_va = base_va + len(buf)
    buf.extend(struct.pack("<QQQ", 0, 0, len(toc_payload)) + hashlib.md5(toc_payload).digest())
    toc1_empty_nm_va = base_va + len(buf)
    buf.extend(struct.pack("<QQQ", 0, 0, 4) + (b"\x00" * 16))
    toc2_unmapped_va = base_va + len(buf)
    buf.extend(struct.pack("<QQQ", 0, 0, 4) + (b"\x00" * 16))
    toc3_end_va = base_va + len(buf)
    buf.extend(b"\x00" * 40)

    # PJRT_Extension_Base node (size=64, ext_type=9) + non-matching node
    buf.extend(struct.pack("<QIQ", 64, 9, 0) + (b"\x00" * 16))
    buf.extend(struct.pack("<QIQ", 13, 99, 0) + (b"\x00" * 16))
    drel_len = len(buf) - drel_off
    pad8()

    ftoc_off = len(buf)
    ftoc_va = base_va + ftoc_off
    buf.extend(b"\x00" * 16)
    ftoc_len = 16
    pad8()

    # .eh_frame: 1 CIE + 1 non-zero FDE + 1 zero-range FDE + zero terminator
    eh_off = len(buf)
    eh_va = base_va + eh_off
    cie_body = struct.pack("<IB", 0, 1) + b"\x00\x01\x78\x10\x00\x00\x00"
    buf.extend(struct.pack("<I", len(cie_body)) + cie_body)
    fde1_cie_ptr = (len(buf) - eh_off) + 4
    fde1_body = struct.pack("<IiI", fde1_cie_ptr, 0x2000, 0x80)
    buf.extend(struct.pack("<I", len(fde1_body)) + fde1_body)
    fde2_cie_ptr = (len(buf) - eh_off) + 4
    fde2_body = struct.pack("<IiI", fde2_cie_ptr, 0x3000, 0)
    buf.extend(struct.pack("<I", len(fde2_body)) + fde2_body)
    buf.extend(struct.pack("<I", 0))
    eh_len = len(buf) - eh_off
    pad8()

    # .text: cmp [rdi], imm8/imm32, mov rax, [rdi+disp8], Gasket 0xDC, and VFIO 0x3B ioctl moves
    text_off = len(buf)
    text_va = base_va + text_off
    buf.extend(b"\x48\x83\x3f\x20")  # struct_size = 32
    buf.extend(b"\x48\x83\x3f\x21")  # unaligned 33
    buf.extend(b"\x48\x81\x3f" + struct.pack("<I", 256))  # struct_size = 256
    buf.extend(b"\x48\x81\x3f" + struct.pack("<I", 9999))  # out of range
    buf.extend(b"\x48\x8b\x47\x10")  # disp = 16
    buf.extend(b"\x48\x8b\x47\x13")  # unaligned disp 19
    buf.extend(b"\xba" + struct.pack("<I", 0x4008DC00))  # Gasket RESET
    buf.extend(b"\xba" + struct.pack("<I", 0x4008DC55))  # Gasket nr > 0x20
    buf.extend(b"\xbe" + struct.pack("<I", 0x00003B71))  # VFIO MAP_DMA
    buf.extend(b"\xbe" + struct.pack("<I", 0x00003B01))  # VFIO nr < 0x64
    text_len = len(buf) - text_off
    pad8()

    # .rela.dyn (SHT_RELA = 4, entsize = 24; r_info low32 = 8 R_X86_64_RELATIVE)
    rela_off = len(buf)
    relas: list[bytes] = []

    def add_rela(r_off: int, r_add: int) -> None:
        """Appends an `R_X86_64_RELATIVE` relocation entry to `relas`.

        Args:
            r_off: Relocation target virtual address.
            r_add: Signed relocation addend virtual address.
        """
        relas.append(struct.pack("<QQq", r_off, 8, r_add))

    # RTTI reference counts: 2 refs -> vmi, 1 ref -> si, 0 refs -> class
    add_rela(drel_va, rtti_vaddrs[0])
    add_rela(drel_va + 8, rtti_vaddrs[0])
    add_rela(drel_va + 16, rtti_vaddrs[1])

    # DescriptorTable relocations + edge cases
    add_rela(4, fd_valid_va)  # offset < 8
    add_rela(0x999999, fd_valid_va)  # unmapped table_vaddr
    add_rela(tbl_valid + 8, fd_valid_va)
    add_rela(tbl_non_proto + 8, fd_non_proto_va)
    add_rela(tbl_not_0a + 8, fd_not_0a_va)
    add_rela(tbl_trunc + 8, fd_trunc_va)
    add_rela(tbl_over_str + 8, fd_over_str_va)
    add_rela(tbl_bad_flags + 8, fd_valid_va)

    # filewrapper_toc relocations
    add_rela(ftoc_va, toc0_va)
    add_rela(toc0_va, toc_name_va)
    add_rela(toc0_va + 8, toc_data_va)
    add_rela(toc1_empty_nm_va, empty_name_va)
    add_rela(toc1_empty_nm_va + 8, toc_data_va)
    add_rela(toc2_unmapped_va, unterm_name_va)
    add_rela(toc2_unmapped_va + 8, 0x999999)
    add_rela(toc3_end_va, toc_name_va)

    rela_blob = b"".join(relas)
    buf.extend(rela_blob)
    rela_len = len(rela_blob)
    pad8()

    shoff = len(buf)

    def shdr(nm: bytes, sh_type: int, addr: int, off: int, sz: int, entsz: int = 0) -> bytes:
        """Packs a 64-byte `Elf64_Shdr` section header entry.

        Args:
            nm: NUL-terminated section name key in `sh_offsets`.
            sh_type: ELF `sh_type` constant.
            addr: Section virtual address (`sh_addr`).
            off: Section file offset (`sh_offset`).
            sz: Section byte length (`sh_size`).
            entsz: Fixed entry size (`sh_entsize`).

        Returns:
            Packed 64-byte `Elf64_Shdr`.
        """
        return struct.pack(
            "<IIQQQQIIQQ",
            sh_offsets[nm],
            sh_type,
            2,
            addr,
            off,
            sz,
            0,
            0,
            8,
            entsz,
        )

    shdrs = [
        shdr(b"", 0, 0, 0, 0),
        shdr(b".shstrtab", 3, 0, shstr_off, len(shstrtab)),
        shdr(b".rodata", 1, rodata_va, rodata_off, rodata_len),
        shdr(b".rela.dyn", 4, base_va + rela_off, rela_off, rela_len, 24),
        shdr(b".bss", 8, 0x900000, shoff, 64),
    ]
    if include_pdesc:
        shdrs.append(shdr(b"protodesc_cold", 1, pdesc_va, pdesc_off, pdesc_len))
    if include_ftoc:
        shdrs.append(shdr(b"filewrapper_toc", 1, ftoc_va, ftoc_off, ftoc_len))
    if include_eh_frame:
        shdrs.append(shdr(b".eh_frame", 1, eh_va, eh_off, eh_len))
    if include_text:
        shdrs.append(shdr(b".text", 1, text_va, text_off, text_len))
        shdrs.append(shdr(b".data.rel.ro", 1, drel_va, drel_off, drel_len))

    buf.extend(b"".join(shdrs))
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + (b"\x00" * 8)
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        3,
        62,
        1,
        0,
        0,
        shoff,
        0,
        ehdr_sz,
        0,
        0,
        64,
        len(shdrs),
        1,
    )
    buf[:ehdr_sz] = ehdr
    return bytes(buf)


def test_re_extract_and_pre_commit_entrypoints_and_tables(tmp_path: Path) -> None:
    """Tests `re_extract` table extractors and `__main__` blocks on `re_extract` & `pre_commit`.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    elf_full = _build_forensics_elf64()
    protos = rx.extract_descriptor_table_protos(elf_full)
    assert len(protos) == 1
    assert str(protos[0]["name"]).endswith("_tac_tec.proto")

    toc = rx.extract_filewrapper_toc_entries(elf_full)
    assert len(toc) == 1
    assert toc[0]["md5_verified"] is True

    # Test unterm_name_va branch where name_off & data_off are mapped but nul == -1
    elf_minimal = _build_forensics_elf64(
        include_pdesc=False,
        include_ftoc=False,
        include_eh_frame=False,
        include_text=False,
    )
    assert rx.extract_descriptor_table_protos(elf_minimal) == []
    assert rx.extract_filewrapper_toc_entries(elf_minimal) == []

    # Cover nul <= name_off when data_va IS mapped by testing a small ELF with unterminated name
    secs = [rx.ElfSectionHeader(".rodata", 1, 2, 0x1000, 0, 4, 0, 0)]
    assert rx._vaddr_to_elf_offset(secs, 0x1002) == 2
    assert rx._vaddr_to_elf_offset(secs, 0x9999) is None

    # Exercise 0xBA (MOV edx, imm32) and 0xE8 (CALL rel32) branches in disassemble_x86_64_prologue
    edx_rep = rx.disassemble_x86_64_prologue(
        b"\xba\x04\x00\x00\x00"  # imm_edx=4 (< 8, ignored)
        + b"\xba\x28\x00\x00\x00"  # imm_edx=40 (8 <= imm_edx <= 512, captured)
        + b"\xe8\x00\x00\x00\x00"  # CALL rel32 -> seen_call = True
        + b"\xba\x30\x00\x00\x00"  # imm_edx after CALL (ignored)
        + b"\xbe\x38\x00\x00\x00"  # imm_esi after CALL (ignored)
        + b"\xc3"
    )
    assert edx_rep.expected_struct_size == 40
    call_first_rep = rx.disassemble_x86_64_prologue(b"\xe8\x00\x00\x00\x00\xbe\x20\x00\x00\x00\xc3")
    assert call_first_rep.expected_struct_size is None

    # Exercise __main__ of scripts/re_extract.py (passing --repo-root to real workspace)
    repo_root = Path(__file__).resolve().parent.parent.parent
    with (
        patch.object(sys, "argv", ["re_extract.py", "--repo-root", str(repo_root)]),
        pytest.raises(SystemExit) as rx_exit,
    ):
        runpy.run_path(str(Path(rx.__file__)), run_name="__main__")
    assert rx_exit.value.code == 0

    # Exercise __main__ of scripts/pre_commit.py using `--help` (fast, zero side effects)
    with (
        patch.object(sys, "argv", ["pre_commit.py", "--help"]),
        pytest.raises(SystemExit) as pc_exit,
    ):
        runpy.run_path(str(Path(pc.__file__)), run_name="__main__")
    assert pc_exit.value.code == 0

    _ = tmp_path


def test_re_extract_filewrapper_unterminated_cstring() -> None:
    """Covers the `nul <= name_off` branch in `extract_filewrapper_toc_entries`."""
    # Construct ELF where name_va points to the end of the buffer without a NUL terminator
    shstr = b"\x00.shstrtab\x00.rodata\x00.data.rel.ro\x00filewrapper_toc\x00.rela.dyn\x00"
    ehdr_sz = 64
    buf = bytearray(b"\x00" * ehdr_sz)
    shstr_off = len(buf)
    buf.extend(shstr)
    while len(buf) % 8 != 0:
        buf.append(0)
    drel_off = len(buf)
    drel_va = 0x200000 + drel_off
    # One 40B FileToc entry + trailing zero FileToc
    buf.extend(struct.pack("<QQQ", 0, 0, 2) + (b"\x00" * 16) + (b"\x00" * 40))
    drel_len = 80
    ftoc_off = len(buf)
    ftoc_va = 0x200000 + ftoc_off
    buf.extend(b"\x00" * 8)
    rela_off = len(buf)
    ro_va = 0x300000
    relas = (
        struct.pack("<QQq", ftoc_va, 8, drel_va)
        + struct.pack("<QQq", drel_va, 8, ro_va)
        + struct.pack("<QQq", drel_va + 8, 8, ro_va)
    )
    buf.extend(relas)
    shoff = len(buf)

    def mk_sh(nm_off: int, tp: int, va: int, off: int, sz: int, esz: int = 0) -> bytes:
        """Packs a 64-byte `Elf64_Shdr` from a string-table offset.

        Args:
            nm_off: Offset into `.shstrtab`.
            tp: ELF `sh_type` constant.
            va: Section virtual address.
            off: Section file offset.
            sz: Section byte length.
            esz: Fixed entry size.

        Returns:
            Packed 64-byte `Elf64_Shdr`.
        """
        return struct.pack("<IIQQQQIIQQ", nm_off, tp, 2, va, off, sz, 0, 0, 8, esz)

    # Place .rodata at the VERY END of the file with NO NUL bytes (`b"XY"`)!
    ro_off = shoff + 6 * 64
    shdrs = b"".join(
        [
            mk_sh(0, 0, 0, 0, 0),
            mk_sh(1, 3, 0, shstr_off, len(shstr)),
            mk_sh(11, 1, ro_va, ro_off, 2),
            mk_sh(19, 1, drel_va, drel_off, drel_len),
            mk_sh(32, 1, ftoc_va, ftoc_off, 8),
            mk_sh(48, 4, 0x400000, rela_off, len(relas), 24),
        ]
    )
    buf.extend(shdrs)
    buf.extend(b"XY")
    ehdr = (
        b"\x7fELF"
        + bytes([2, 1, 1, 0])
        + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 6, 1)
    )
    buf[:64] = ehdr
    assert rx.extract_filewrapper_toc_entries(bytes(buf)) == []
    assert rx.extract_static_csr_maps(bytes(buf)) == {}


def test_extract_static_csr_maps_full_coverage() -> None:
    """Tests `_classify_static_csr_shard_symbol` and `extract_static_csr_maps` branches."""
    assert rx._classify_static_csr_shard_symbol("other_fn") is None
    assert rx._classify_static_csr_shard_symbol("PerformanceCounterNameToStringENS_") is None
    unk_sym = "_ZN3unk31PerformanceCounterNameToString0ENS_"
    assert rx._classify_static_csr_shard_symbol(unk_sym) is None
    for tag, fam in (
        ("3jxc", "jxc"),
        ("3pfc", "pfc"),
        ("3plc", "plc"),
        ("3vlc", "vlc"),
        ("3vfc", "vfc"),
        ("3glc", "glc"),
        ("3gfc", "gfc"),
    ):
        assert (
            rx._classify_static_csr_shard_symbol(f"_ZN{tag}31PerformanceCounterNameToString0ENS_")
            == fam
        )

    base_va = 0x200000
    shstr = b"\x00.shstrtab\x00.rodata\x00.text\x00.strtab\x00.symtab\x00"
    buf = bytearray(b"\x00" * 64)
    shstr_off = len(buf)
    buf.extend(shstr)
    while len(buf) % 8 != 0:
        buf.append(0)

    ro_off = len(buf)
    got_va = base_va + ro_off
    buf.extend(struct.pack("<Q", 0))
    pool_va = base_va + len(buf)
    buf.extend(b"MGT_USER_PCIE_COUNTERVF_VLC_DOORBELL")
    while len(buf) % 8 != 0:
        buf.append(0)
    rel_multi_va = base_va + len(buf)
    buf.extend(struct.pack("<HHHH", 0, 21, 10, 5))
    while len(buf) % 8 != 0:
        buf.append(0)
    rel_single_va = base_va + len(buf)
    buf.extend(struct.pack("<HHHH", 21, 36, 8, 2))
    while len(buf) % 8 != 0:
        buf.append(0)
    ranges_va = base_va + len(buf)
    buf.extend(struct.pack("<QIIHHI", 0x402008, 8, 0, 2, 0, 0))
    ro_len = len(buf) - ro_off

    text_off = len(buf)
    fn0_va = base_va + len(buf)
    fn0 = bytearray()
    fn0.extend(b"\x48\x8d\x35" + struct.pack("<i", got_va - (fn0_va + 7)))
    fn0.extend(b"\x4c\x8d\x05\x00\x00\x00\x00\x90")
    r_ip = fn0_va + len(fn0) + 7
    fn0.extend(
        b"\x4c\x8d\x05" + struct.pack("<i", ranges_va - r_ip) + b"\xba" + struct.pack("<I", 1)
    )
    fn0.extend(b"\x48\xba" + struct.pack("<q", rel_multi_va - got_va))
    fn0.extend(b"\x48\xb9" + struct.pack("<q", pool_va - got_va))
    fn0.extend(b"\xc3" * 12)
    buf.extend(fn0)
    while len(buf) % 8 != 0:
        buf.append(0)

    fn1_va = base_va + len(buf)
    fn1 = bytearray()
    fn1.extend(b"\x48\x8d\x87" + struct.pack("<i", -0x10500))
    fn1.extend(b"\x48\x3d" + struct.pack("<I", 9))
    fn1.extend(b"\x48\x3d" + struct.pack("<I", 1))
    rel1_ip = fn1_va + len(fn1) + 7
    fn1.extend(b"\x48\x8d\x15" + struct.pack("<i", rel_single_va - rel1_ip))
    got1_ip = fn1_va + len(fn1) + 7
    fn1.extend(b"\x48\x8d\x35" + struct.pack("<i", got_va - got1_ip))
    fn1.extend(b"\x48\xb8" + struct.pack("<q", pool_va - got_va))
    fn1.extend(b"\xc3" * 12)
    buf.extend(fn1)
    while len(buf) % 8 != 0:
        buf.append(0)

    fn2_va = base_va + len(buf)
    fn2 = b"\x90" * 16
    buf.extend(fn2)
    text_len = len(buf) - text_off
    while len(buf) % 8 != 0:
        buf.append(0)

    strtab_off = len(buf)
    strtab = bytearray(b"\x00")
    s_other = len(strtab)
    strtab.extend(b"helper_fn\x00")
    s_unmapped = len(strtab)
    strtab.extend(b"_ZN3jxc31PerformanceCounterNameToString7ENS_\x00")
    s_fn0 = len(strtab)
    strtab.extend(b"_ZN3jxc31PerformanceCounterNameToString0ENS_\x00")
    s_fn1 = len(strtab)
    strtab.extend(b"_ZN3vlc31PerformanceCounterNameToString1ENS_\x00")
    s_fn2 = len(strtab)
    strtab.extend(b"_ZN3pfc31PerformanceCounterNameToString2ENS_\x00")
    s_nonul = len(strtab)
    strtab.extend(b"nonul")
    buf.extend(strtab)
    strtab_len = len(strtab)
    while len(buf) % 8 != 0:
        buf.append(0)

    symtab_off = len(buf)
    syms = b"".join(
        [
            struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0),
            struct.pack("<IBBHQQ", s_other, 0x12, 0, 3, fn2_va, 16),
            struct.pack("<IBBHQQ", s_unmapped, 0x12, 0, 3, 0x99990000, 16),
            struct.pack("<IBBHQQ", s_fn0, 0x12, 0, 3, fn0_va, len(fn0)),
            struct.pack("<IBBHQQ", s_fn1, 0x12, 0, 3, fn1_va, len(fn1)),
            struct.pack("<IBBHQQ", s_fn2, 0x12, 0, 3, fn2_va, len(fn2)),
            struct.pack("<IBBHQQ", s_nonul, 0x12, 0, 3, fn2_va, 16),
        ]
    )
    buf.extend(syms)
    symtab_len = len(syms)
    while len(buf) % 8 != 0:
        buf.append(0)

    shoff = len(buf)

    def mk_sh(nm: int, tp: int, va: int, off: int, sz: int, lk: int = 0, esz: int = 0) -> bytes:
        """Packs a 64-byte `Elf64_Shdr` with optional `sh_link`.

        Args:
            nm: Offset into `.shstrtab`.
            tp: ELF `sh_type` constant.
            va: Section virtual address.
            off: Section file offset.
            sz: Section byte length.
            lk: Linked section index (`sh_link`).
            esz: Fixed entry size (`sh_entsize`).

        Returns:
            Packed 64-byte `Elf64_Shdr`.
        """
        return struct.pack("<IIQQQQIIQQ", nm, tp, 2 if va else 0, va, off, sz, lk, 0, 8, esz)

    buf.extend(
        b"".join(
            [
                mk_sh(0, 0, 0, 0, 0),
                mk_sh(1, 3, 0, shstr_off, len(shstr)),
                mk_sh(11, 1, base_va + ro_off, ro_off, ro_len),
                mk_sh(19, 1, base_va + text_off, text_off, text_len),
                mk_sh(25, 3, 0, strtab_off, strtab_len),
                mk_sh(33, 2, 0, symtab_off, symtab_len, 4, 24),
            ]
        )
    )
    buf[:64] = (
        b"\x7fELF"
        + bytes([2, 1, 1, 0])
        + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 6, 1)
    )
    csr_maps = rx.extract_static_csr_maps(bytes(buf))
    assert len(csr_maps["jxc"]) == 1
    assert csr_maps["jxc"][0]["name"] == "MGT_USER_PCIE_COUNTER"
    assert csr_maps["jxc"][0]["bar"] == 2
    assert len(csr_maps["vlc"]) == 1
    assert csr_maps["vlc"][0]["name"] == "VF_VLC_DOORBELL"
    assert csr_maps["vlc"][0]["bar"] == 0
    assert csr_maps["pfc"] == []


def test_ghidra_lift_isa_and_abi_full_coverage(tmp_path: Path) -> None:
    """Tests `scripts/ghidra_lift_isa_and_abi.py` across all static and headless paths.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0)):
        assert gl.default_command_runner(["true"]) == 0

    elf_full = _build_forensics_elf64()
    elf_path = tmp_path / "libtpu_synth.so"
    elf_path.write_bytes(elf_full)

    report = gl.lift_elf_binary(elf_path)
    assert report["rtti_class_count"] == 5
    assert report["eh_frame_function_count"] == 1
    pjrt_abi = report["pjrt_abi"]
    assert isinstance(pjrt_abi, dict)
    assert 32 in pjrt_abi["observed_struct_sizes"]
    assert 256 in pjrt_abi["observed_struct_sizes"]
    assert 16 in pjrt_abi["observed_field_displacements"]
    assert 9 in pjrt_abi["extension_type_ids"]

    isa_drv = report["isa_and_driver"]
    assert isinstance(isa_drv, dict)
    assert set(isa_drv["vliw_families"]) == {"jfc", "dfc", "pfc", "vfc", "glc", "gfc"}
    assert set(isa_drv["sparsecore_subengines"]) == {"scs", "tac", "tec", "barnacore"}
    assert 0x4008DC00 in isa_drv["gasket_ioctl_cmds"]
    assert 0x00003B71 in isa_drv["vfio_ioctl_cmds"]

    # Minimal ELF without .eh_frame / .text / .data.rel.ro
    elf_min = _build_forensics_elf64(
        include_pdesc=False,
        include_ftoc=False,
        include_eh_frame=False,
        include_text=False,
    )
    assert gl.extract_eh_frame_function_bounds(elf_min) == []
    assert gl.lift_pjrt_args_and_extensions(elf_min).observed_struct_sizes == ()
    assert gl.lift_isa_and_driver_ioctls(elf_min).gasket_ioctl_cmds == ()

    # Missing binary error branches
    missing_so = tmp_path / "missing.so"
    with pytest.raises(gl.BinaryLiftError, match="not found"):
        gl.lift_elf_binary(missing_so)
    with pytest.raises(gl.BinaryLiftError, match="does not exist"):
        gl.run_ghidra_headless(Path("analyzeHeadless"), tmp_path / "gp", missing_so)

    # Test discover_ghidra_headless, run_ghidra_headless_lift, and verify_lift_against_golden
    fake_ghidra_bin = tmp_path / "ghidra_install" / "support" / "analyzeHeadless"
    fake_ghidra_bin.parent.mkdir(parents=True)
    fake_ghidra_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_ghidra_bin.chmod(0o755)
    assert gl.discover_ghidra_headless(explicit_path=fake_ghidra_bin) == fake_ghidra_bin
    assert gl.discover_ghidra_headless(explicit_path=tmp_path / "nope") is None
    assert (
        gl.discover_ghidra_headless(env={"GHIDRA_INSTALL_DIR": str(tmp_path / "ghidra_install")})
        == fake_ghidra_bin
    )
    assert (
        gl.discover_ghidra_headless(
            env={"PATH": str(fake_ghidra_bin.parent)},
            search_roots=(),
        )
        == fake_ghidra_bin
    )
    cask_bin = tmp_path / "cask" / "11.3" / "ghidra_11.3_PUBLIC" / "support" / "analyzeHeadless"
    cask_bin.parent.mkdir(parents=True)
    cask_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert (
        gl.discover_ghidra_headless(env={"PATH": ""}, search_roots=(tmp_path / "cask",)) == cask_bin
    )
    assert (
        gl.discover_ghidra_headless(
            env={"GHIDRA_INSTALL_DIR": str(tmp_path / "empty_dir"), "PATH": ""},
            search_roots=(tmp_path / "empty_cask",),
        )
        is None
    )

    empty_cask = tmp_path / "empty_cask"
    empty_cask.mkdir()
    assert (
        gl.discover_ghidra_headless(
            env={"PATH": ""},
            search_roots=(empty_cask,),
        )
        is None
    )

    fb_report = gl.run_ghidra_headless_lift(
        elf_path,
        project_dir=tmp_path / "gp_fb",
        env={"PATH": ""},
        search_roots=(),
    )
    assert fb_report["ghidra_headless_status"] == "fallback_elf_disassembly"

    def _writing_runner(cmd: list[str]) -> int:
        """Simulates a headless Ghidra runner writing valid output JSON.

        Args:
            cmd: Command-line argument list passed to the headless runner.
        """
        proj = Path(cmd[1])
        (proj / "ghidra_lift_output.json").write_text(
            '{"ghidra_functions": [{"name": "GetPjrtApi", "entry": "0x1000", "size": 5}]}',
            encoding="utf-8",
        )
        return 0

    exec_report = gl.run_ghidra_headless_lift(
        elf_path,
        project_dir=tmp_path / "gp_exec",
        ghidra_headless_bin=fake_ghidra_bin,
        runner=_writing_runner,
    )
    assert exec_report["ghidra_headless_status"] == "executed"
    assert exec_report["ghidra_functions_count"] == 1
    with pytest.raises(gl.BinaryLiftError, match="exited with status 2"):
        gl.run_ghidra_headless_lift(
            elf_path,
            project_dir=tmp_path / "gp_fail",
            ghidra_headless_bin=fake_ghidra_bin,
            runner=lambda _cmd: 2,
        )

    repo_root = Path(__file__).resolve().parents[2]
    assert gl.verify_lift_against_golden({"vtable_layouts": "bad"}, repo_root) != []
    assert gl.verify_lift_against_golden(fb_report, repo_root) != []

    # Runner returning 0 without writing output JSON and with non-list ghidra_functions
    no_json_report = gl.run_ghidra_headless_lift(
        elf_path,
        project_dir=tmp_path / "gp_no_json",
        ghidra_headless_bin=fake_ghidra_bin,
        runner=lambda _cmd: 0,
    )
    assert no_json_report["ghidra_functions_count"] == 0

    def _bad_json_runner(cmd: list[str]) -> int:
        """Simulates a headless Ghidra runner writing non-list ghidra_functions JSON.

        Args:
            cmd: Command-line argument list passed to the headless runner.
        """
        proj = Path(cmd[1])
        (proj / "ghidra_lift_output.json").write_text(
            '{"ghidra_functions": "nope"}', encoding="utf-8"
        )
        return 0

    bad_json_report = gl.run_ghidra_headless_lift(
        elf_path,
        project_dir=tmp_path / "gp_bad_json",
        ghidra_headless_bin=fake_ghidra_bin,
        runner=_bad_json_runner,
    )
    assert bad_json_report["ghidra_functions_count"] == 0

    # Exercise _extract_symtab_index edge cases (tiny symtab, st_value=0, non-matching, nonul)
    raw_strtab = (
        b"\x00UnrelatedSymbol"
        + (b"_" * 48)
        + b"\x00_ZN4pjrt4SymAE\x00PJRT_Alias\x00_ZN4pjrt4SymBE\x00PJRT_Unterm"
    )
    off_unrelated = raw_strtab.index(b"UnrelatedSymbol")
    off_sym_a = raw_strtab.index(b"_ZN4pjrt4SymAE")
    off_alias = raw_strtab.index(b"PJRT_Alias")
    off_sym_b = raw_strtab.index(b"_ZN4pjrt4SymBE")
    off_unterm = raw_strtab.index(b"PJRT_Unterm")
    raw_symtab = b"".join(
        [
            struct.pack("<IBBHQQ", 0, 0x12, 0, 1, 0, 0),  # st_value == 0
            struct.pack("<IBBHQQ", 9999, 0x12, 0, 1, 0x1000, 8),  # st_name >= len(strtab)
            struct.pack("<IBBHQQ", off_unrelated, 0x12, 0, 1, 0x1010, 8),  # non-matching prefix
            struct.pack("<IBBHQQ", off_sym_a, 0x12, 0, 1, 0x1020, 8),  # _ZN4pjrt first
            struct.pack("<IBBHQQ", off_alias, 0x12, 0, 1, 0x1020, 8),  # non-_ZN4pjrt duplicate addr
            struct.pack("<IBBHQQ", off_sym_b, 0x12, 0, 1, 0x1020, 8),  # _ZN4pjrt override addr
            struct.pack("<IBBHQQ", off_unterm, 0x12, 0, 1, 0x1030, 8),  # nul == -1
        ]
    )
    sym_blob = raw_strtab + raw_symtab
    sym_secs = [
        rx.ElfSectionHeader(".dynsym", 11, 2, 0, 0, 12, 0, 0),  # sh_size < 24
        rx.ElfSectionHeader(".dynstr", 3, 2, 0, 0, 1, 0, 0),
        rx.ElfSectionHeader(".strtab", 3, 2, 0, 0, len(raw_strtab), 0, 0),
        rx.ElfSectionHeader(".symtab", 2, 2, 0, len(raw_strtab), len(raw_symtab), 0, 0),
    ]
    s_loc, a_sym = gl._extract_symtab_index(sym_blob, sym_secs)
    assert a_sym[0x1020] == "_ZN4pjrt4SymBE"
    assert "PJRT_Unterm" not in s_loc

    # Exercise _scan_x86_mov_lea_stores GOT/reloc/disp8/disp32/non-RIP-LEA branches
    got_va = 0x5000
    got_bytes = struct.pack("<QQ", 0x7000, 0x8000)
    got_secs = [rx.ElfSectionHeader(".got", 1, 3, got_va, 0, len(got_bytes), 0, 0)]
    scan_code = bytearray()
    scan_code.extend(b"\x48\xc7\x07" + struct.pack("<I", 64))  # struct_size = 64
    scan_code.extend(b"\xc7\x47\x08" + struct.pack("<I", 5))  # ext_type = 5
    scan_code.extend(b"\x48\x8d\x00")  # non-RIP-relative LEA (modrm != 0x05)
    # LEA rbx, [rip + disp_to_got] (0x48 0x8D 0x1D <disp32>)
    disp_got = got_va - (0x2000 + len(scan_code) + 7)
    scan_code.extend(b"\x48\x8d\x1d" + struct.pack("<i", disp_got))
    # MOVABS rcx, 0 (0x48 0xB9 <imm64>) -> got_disp_reg[1] = 0 (hits reloc_map)
    scan_code.extend(b"\x48\xb9" + struct.pack("<q", 0))
    # MOVABS rdx, 8 (0x48 0xBA <imm64>) -> got_disp_reg[2] = 8 (hits elf_bytes GOT read)
    scan_code.extend(b"\x48\xba" + struct.pack("<q", 8))
    # MOVABS rsi, 64 -> got_disp_reg[6] = 64 (out-of-bounds goff -> None)
    scan_code.extend(b"\x48\xbe" + struct.pack("<q", 64))
    # MOV rax, [rbx + rbp*8] (idx_reg=5 not in got_disp_reg) -> sib = (3<<6)|(5<<3)|3 = 0xEB
    scan_code.extend(b"\x48\x8b\x04\xeb")
    # MOV rax, [rbx + rcx*8] (idx_reg=1 -> reloc_map[0x5000] = 0x9000) -> sib = 0xCB
    scan_code.extend(b"\x48\x8b\x04\xcb")
    # MOV [rdi + 8], rax (mod=1 disp8=8 valid) & [rdi + 4], rax (disp8=4 invalid)
    scan_code.extend(b"\x48\x89\x47\x08\x48\x89\x47\x04")
    # MOV rax, [rbx + rdx*8] (idx_reg=2 -> GOT elf_bytes = 0x8000) -> sib = 0xD3
    scan_code.extend(b"\x48\x8b\x04\xd3")
    # MOV [rdi + 0x100], rax (mod=2 disp32=0x100 valid) & [rdi + 4], rax (mod=2 disp32=4 invalid)
    scan_code.extend(b"\x48\x89\x87" + struct.pack("<i", 0x100))
    scan_code.extend(b"\x48\x89\x87" + struct.pack("<i", 4))
    # MOV [rdi], rax (mod=0), MOV [rcx + 8], rax (rm=1), and out-of-bounds GOT read (sib=0xF3)
    scan_code.extend(b"\x48\x89\x07\x48\x89\x41\x08\x48\x8b\x04\xf3")
    st_sz, hdr_int, sl_map = gl._scan_x86_mov_lea_stores(
        bytes(scan_code),
        0x2000,
        got_vaddr=got_va,
        elf_bytes=got_bytes,
        sections=got_secs,
        reloc_map={got_va: 0x9000},
    )
    assert (st_sz, hdr_int) == (64, 5)
    assert sl_map == {8: 0x9000, 0x100: 0x8000}
    # Also test _scan_x86_mov_lea_stores with elf_bytes=None on unmapped GOT slot
    _, _, sl_no_elf = gl._scan_x86_mov_lea_stores(
        bytes(scan_code),
        0x2000,
        got_vaddr=got_va,
        elf_bytes=None,
        sections=None,
        reloc_map={},
    )
    assert sl_no_elf == {}

    # Build a synthetic ELF exercising Creator PJRT, Extension forwarders, Profiler, SDK & Driver
    def _build_creator_and_relro_elf(mode: str) -> bytes:
        """Constructs a synthetic ELF64 test image exercising ABI lifting branches.

        Args:
            mode: Layout variant selector controlling symbol and section emission.
        """
        sh_str = (
            b"\x00.shstrtab\x00.rodata\x00.data.rel.ro\x00.data\x00.text\x00.strtab\x00.symtab\x00"
        )
        ebuf = bytearray(b"\x00" * 64)
        sh_off = len(ebuf)
        ebuf.extend(sh_str)
        while len(ebuf) % 8 != 0:
            ebuf.append(0)
        bva = 0x300000

        ro_o = len(ebuf)
        prof_va = bva + len(ebuf)
        ebuf.extend(struct.pack("<QQQ", 32, 1, 0))  # profiler_extension (size=32, type=1)
        ro_l = len(ebuf) - ro_o

        dr_o = len(ebuf)
        ext_relro_va = bva + len(ebuf)
        ebuf.extend(struct.pack("<QQQ", 32, 5, 0))
        ebuf.extend(struct.pack("<QQQii", 512, ext_relro_va, 24, 0, 117))
        ebuf.extend(b"\x00" * (512 - 32))
        dr_l = len(ebuf) - dr_o

        da_o = len(ebuf)
        ebuf.extend(b"\x00" * 4)  # .data with sh_size=4 (< 8)
        da_l = 4
        while len(ebuf) % 8 != 0:
            ebuf.append(0)

        tx_o = len(ebuf)
        # Slot target with struct_size check 32
        slot_fn_va = bva + len(ebuf)
        ebuf.extend(b"\x48\x83\x3f\x20\x72\x02\x31\xc0\xc3" + b"\x90" * 23)
        # CreatePjrtApi: struct_size=64, minor=117, 0x28->slot_fn_va, 0x30->0x999999, 0x38->0
        create_pjrt_va = bva + len(ebuf)
        cp_code = bytearray()
        cp_code.extend(b"\x48\xc7\x00" + struct.pack("<I", 64))
        cp_code.extend(b"\x49\xb9" + struct.pack("<ii", 0, 117))
        disp_slot = slot_fn_va - (create_pjrt_va + len(cp_code) + 7)
        cp_code.extend(b"\x48\x8d\x05" + struct.pack("<i", disp_slot) + b"\x48\x89\x40\x28")
        disp_unmapped = 0x999999 - (create_pjrt_va + len(cp_code) + 7)
        cp_code.extend(b"\x48\x8d\x05" + struct.pack("<i", disp_unmapped) + b"\x48\x89\x40\x30")
        cp_code.extend(b"\xc3")
        ebuf.extend(cp_code)

        # Direct extension creator (size=32, type=5)
        ext_direct_va = bva + len(ebuf)
        ebuf.extend(b"\x48\xc7\x07\x20\x00\x00\x00\xc7\x47\x08\x05\x00\x00\x00\xc3")
        # Impl extension creator for tail-jump (size=40, type=7)
        ext_impl_va = bva + len(ebuf)
        ebuf.extend(b"\x48\xc7\x07\x28\x00\x00\x00\xc7\x47\x08\x07\x00\x00\x00\xc3")
        # Forwarder #1 -> jumps to ext_impl_va
        ext_fwd_ok_va = bva + len(ebuf)
        ebuf.extend(b"\xe9" + struct.pack("<i", ext_impl_va - (ext_fwd_ok_va + 5)))
        # Forwarder #2 -> jumps to unmapped target
        ext_fwd_bad_va = bva + len(ebuf)
        ebuf.extend(b"\xe9" + struct.pack("<i", 0x888888 - (ext_fwd_bad_va + 5)))
        # Forwarder #3 -> Jumps to symbol at unmapped section addr (j_off is None)
        ext_fwd_unmap_va = bva + len(ebuf)
        ebuf.extend(b"\xe9" + struct.pack("<i", 0x777777 - (ext_fwd_unmap_va + 5)))
        # Empty creator (len < 5, no E9) & >=5 creator with no E9
        ext_short_va = bva + len(ebuf)
        ebuf.extend(b"\xc3\x90\x90\x90")
        ext_no_jmp_va = bva + len(ebuf)
        ebuf.extend(b"\x90\x90\x90\x90\x90\xc3")

        # GetTpuPjrtApi calling creators
        get_pjrt_va = bva + len(ebuf)
        gp_code = bytearray()
        for callee_va in (
            ext_direct_va,
            ext_fwd_ok_va,
            ext_fwd_bad_va,
            ext_fwd_unmap_va,
            ext_short_va,
            ext_no_jmp_va,
            0x666666,  # unmapped creator symbol (e_off is None)
            slot_fn_va,  # non-extension call
        ):
            gp_code.extend(
                b"\xe8" + struct.pack("<i", callee_va - (get_pjrt_va + len(gp_code) + 5))
            )
        gp_code.extend(b"\xc3")
        ebuf.extend(gp_code)

        # CreateLibtpuSdkApi: first immediate 16, then 144 (or 16-only when mode != "creator")
        sdk_va = bva + len(ebuf)
        sdk_bytes = (
            b"\xbf\x10\x00\x00\x00\xbf\x90\x00\x00\x00\xc3"
            if mode == "creator"
            else b"\xbf\x10\x00\x00\x00\xc3"
        )
        ebuf.extend(sdk_bytes)

        # Embedding & Gasket helpers
        emb_ok_va = bva + len(ebuf)
        ebuf.extend(b"\x48\x83\x3f\x30\x72\x02\x31\xc0\xc3" + b"\x90" * 23)
        emb_plain_va = bva + len(ebuf)
        ebuf.extend(b"\x31\xc0\xc3\x90\x90\x90\x90\x90")
        gasket_va = bva + len(ebuf)
        ebuf.extend(b"\xba\x01\xdc\x08\x40\xc3\x90\x90")
        tx_l = len(ebuf) - tx_o

        sym_defs: list[tuple[bytes, int, int]] = [
            (b"PJRT_SlotFn", slot_fn_va, 32),
            (b"TpuDriver_Initialize", emb_plain_va, 8),
            (b"TpuEmbeddingEngine_Ok", emb_ok_va, 32),
            (b"TpuEmbeddingEngine_Plain", emb_plain_va, 8),
            (b"TpuEmbeddingEngine_Unmapped", 0x555555, 16),
            (b"GasketIoctlFn", gasket_va, 8),
            (b"VfioUnmappedFn", 0x555550, 8),
        ]
        if mode.startswith("creator"):
            sym_defs.extend(
                [
                    (b"_ZN4pjrt13CreatePjrtApiEv", create_pjrt_va, len(cp_code)),
                    (
                        b"_ZN4pjrt10tpu_plugin22PJRT_Plugin_InitializeEP27PJRT_Plugin_Initialize_Args",
                        slot_fn_va,
                        32,
                    ),
                    (b"_ZN4pjrt10tpu_plugin13GetTpuPjrtApiEv", get_pjrt_va, len(gp_code)),
                    (b"_ZN4pjrt20CreateDirectExtensionEv", ext_direct_va, 15),
                    (b"_ZN4pjrt22CreateForwardExtensionEv", ext_fwd_ok_va, 5),
                    (b"_ZN4pjrt26CreateForwardImplExtensionEv", ext_impl_va, 15),
                    (b"_ZN4pjrt25CreateBadForwardExtensionEv", ext_fwd_bad_va, 5),
                    (b"_ZN4pjrt27CreateUnmapForwardExtensionEv", ext_fwd_unmap_va, 5),
                    (b"_ZN4pjrt24CreateUnmapImplExtensionEv", 0x777777, 15),
                    (b"_ZN4pjrt20CreateShortExtensionEv", ext_short_va, 4),
                    (b"_ZN4pjrt20CreateNoJmpExtensionEv", ext_no_jmp_va, 6),
                    (b"_ZN4pjrt23CreateUnmappedExtensionEv", 0x666666, 8),
                    (b"_ZN6libtpu3sdk18CreateLibtpuSdkApiEv", sdk_va, len(sdk_bytes)),
                ]
            )
            if mode == "creator":
                sym_defs.append((b"_ZN4pjrt10tpu_plugin18profiler_extensionE", prof_va, 24))
            elif mode == "creator_unmap_prof":
                sym_defs.append((b"_ZN4pjrt10tpu_plugin18profiler_extensionE", 0x999990, 24))
        else:
            # Exercise unmapped c_off, g_off, prof_off, sdk_off == None + relro fallback!
            sym_defs.extend(
                [
                    (b"_ZN4pjrt13CreatePjrtApiEv", 0x444440, 16),
                    (b"_ZN4pjrt10tpu_plugin13GetTpuPjrtApiEv", 0x444450, 16),
                    (b"_ZN4pjrt10tpu_plugin18profiler_extensionE", 0x444460, 24),
                    (b"_ZN6libtpu3sdk18CreateLibtpuSdkApiEv", 0x444480, 16),
                ]
            )

        st_o = len(ebuf)
        st_bytes = bytearray(b"\x00")
        sy_entries = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
        for s_nm, s_va, s_sz in sym_defs:
            nm_idx = len(st_bytes)
            st_bytes.extend(s_nm + b"\x00")
            sy_entries.append(struct.pack("<IBBHQQ", nm_idx, 0x12, 0, 5, s_va, s_sz))
        ebuf.extend(st_bytes)
        st_l = len(st_bytes)
        while len(ebuf) % 8 != 0:
            ebuf.append(0)
        sy_o = len(ebuf)
        for ent in sy_entries:
            ebuf.extend(ent)
        sy_l = len(ebuf) - sy_o

        def _s_idx(nm: bytes) -> int:
            """Looks up the byte offset of section name `nm` in `.shstrtab`.

            Args:
                nm: Null-free section name bytes.
            """
            return sh_str.index(nm + b"\x00")

        sh_tbl = len(ebuf)
        for nm_i, tp, fl, va, of, sz, lk in (
            (0, 0, 0, 0, 0, 0, 0),
            (_s_idx(b".shstrtab"), 3, 0, 0, sh_off, len(sh_str), 0),
            (_s_idx(b".rodata"), 1, 2, bva + ro_o, ro_o, ro_l, 0),
            (_s_idx(b".data.rel.ro"), 1, 3, bva + dr_o, dr_o, dr_l, 0),
            (_s_idx(b".data"), 1, 3, bva + da_o, da_o, da_l, 0),
            (_s_idx(b".text"), 1, 6, bva + tx_o, tx_o, tx_l, 0),
            (_s_idx(b".strtab"), 3, 0, 0, st_o, st_l, 0),
            (_s_idx(b".symtab"), 2, 0, 0, sy_o, sy_l, 6),
        ):
            ebuf.extend(
                struct.pack("<IIQQQQIIQQ", nm_i, tp, fl, va, of, sz, lk, 0, 8, 24 if tp == 2 else 0)
            )

        hdr = struct.pack(
            "<4sBBBBB7xHHIQQQIHHHHHH",
            b"\x7fELF",
            2,
            1,
            1,
            0,
            0,
            3,
            62,
            1,
            0,
            0,
            sh_tbl,
            0,
            64,
            0,
            0,
            64,
            8,
            1,
        )
        ebuf[:64] = hdr
        return bytes(ebuf)

    creator_elf = _build_creator_and_relro_elf("creator")
    creator_path = tmp_path / "creator_synth.so"
    creator_path.write_bytes(creator_elf)
    creator_vt = gl.lift_vtable_and_entrypoint_layouts(creator_elf)
    assert creator_vt["pjrt_api_struct_size"] == 64
    assert creator_vt["pjrt_api_minor"] == 117
    assert creator_vt["extensions_count"] == 3
    assert creator_vt["libtpu_sdk_api_struct_size"] == 144
    assert creator_vt["tpu_driver_fn_struct_size"] == 224
    assert 0x4008DC01 in gl.lift_isa_and_driver_ioctls(creator_elf).gasket_ioctl_cmds
    assert 32 in gl.lift_pjrt_args_and_extensions(creator_elf).observed_struct_sizes

    no_prof_vt = gl.lift_vtable_and_entrypoint_layouts(
        _build_creator_and_relro_elf("creator_no_prof")
    )
    assert no_prof_vt["extensions_count"] == 2
    assert no_prof_vt["libtpu_sdk_api_struct_size"] == 0
    unmap_prof_vt = gl.lift_vtable_and_entrypoint_layouts(
        _build_creator_and_relro_elf("creator_unmap_prof")
    )
    assert unmap_prof_vt["extensions_count"] == 2

    relro_elf = _build_creator_and_relro_elf("relro")
    relro_vt = gl.lift_vtable_and_entrypoint_layouts(relro_elf)
    assert relro_vt["pjrt_api_struct_size"] == 512
    assert relro_vt["pjrt_api_minor"] == 117
    assert relro_vt["extensions_count"] == 1

    # Verify golden manifest pass path deterministically offline
    synth_golden_root = tmp_path / "golden_repo"
    synth_re_dir = synth_golden_root / "docs" / "reverse_engineering"
    synth_re_dir.mkdir(parents=True)
    (synth_re_dir / "golden_binary_manifest.json").write_text(
        json.dumps(
            {
                "libtpu_so": {
                    "pjrt_api_struct_size": 64,
                    "pjrt_api_version_minor": 117,
                    "libtpu_sdk_api_struct_size": 144,
                }
            }
        ),
        encoding="utf-8",
    )
    (synth_re_dir / "golden_struct_layouts.json").write_text(
        json.dumps({"extensions": [1, 2, 3]}),
        encoding="utf-8",
    )
    assert gl.verify_lift_against_golden({"vtable_layouts": creator_vt}, synth_golden_root) == []

    # CLI modes + __main__
    assert gl.main(["--binary", str(elf_path)]) == 0
    assert gl.main(["--binary", str(creator_path), "--verify-golden", str(synth_golden_root)]) == 0
    assert gl.main(["--binary", str(elf_path), "--verify-golden", str(repo_root)]) == 1
    assert (
        gl.main(
            [
                "--binary",
                str(elf_path),
                "--ghidra-headless",
                "analyzeHeadless",
                "--ghidra-project-dir",
                str(tmp_path / "ghidra_out"),
            ],
            runner=lambda _cmd: 0,
        )
        == 0
    )
    assert gl.main(["--binary", str(missing_so)]) == 1

    with (
        patch.object(sys, "argv", ["ghidra_lift_isa_and_abi.py", "--binary", str(elf_path)]),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(str(Path(gl.__file__)), run_name="__main__")
    assert exc_info.value.code == 0


def test_differential_oracle_full_coverage(tmp_path: Path) -> None:
    """Tests `scripts/differential_oracle.py` corpus, wire decoder, PJRT backend, and MMIO trace.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    with pytest.raises(do.DifferentialOracleError, match="target_count must be >= 1"):
        do.build_differential_corpus(0)

    corpus = do.build_differential_corpus(25)
    assert len(corpus) == 25
    assert {c.dialect_kind for c in corpus} == {"stablehlo", "shardy", "mosaic_tpu"}

    with pytest.raises(do.DifferentialOracleError, match="not found"):
        do.LibtpuSharedLibraryBackend(tmp_path / "absent.so")

    fake_so = tmp_path / "fake_libtpu.so"
    fake_so.write_bytes(b"placeholder")

    null_cdll = SimpleNamespace(GetPjrtApi=lambda: 0)
    with (
        patch.object(ctypes, "CDLL", return_value=null_cdll),
        pytest.raises(do.DifferentialOracleError, match="returned NULL"),
    ):
        do.LibtpuSharedLibraryBackend(fake_so)

    # Test undersized struct_size and NULL slot error paths on synthetic PJRT_Api buffer
    tiny_api = (ctypes.c_uint64 * 8)(16, 0, 24, 0, 0, 0, 0, 0)
    tiny_cdll = SimpleNamespace(GetPjrtApi=lambda: ctypes.addressof(tiny_api))
    with patch.object(ctypes, "CDLL", return_value=tiny_cdll):
        tiny_backend = do.LibtpuSharedLibraryBackend(fake_so)
        assert tiny_backend.api_pointer == ctypes.addressof(tiny_api)
        with pytest.raises(do.DifferentialOracleError, match="too small"):
            tiny_backend.compile_to_serialized_executable(corpus[0])

    null_slot_api = (ctypes.c_uint64 * 143)(1144)
    null_slot_cdll = SimpleNamespace(GetPjrtApi=lambda: ctypes.addressof(null_slot_api))
    with patch.object(ctypes, "CDLL", return_value=null_slot_cdll):
        ns_backend = do.LibtpuSharedLibraryBackend(fake_so)
        with pytest.raises(do.DifferentialOracleError, match="is NULL"):
            ns_backend.compile_to_serialized_executable(corpus[0])

    # Test real PJRT compilation, serialization, error handling, and H2D -> Execute -> D2H smoke!
    real_lib = Path(libtpu.get_library_path())
    assert real_lib.exists(), f"Expected built libtpu shared library at {real_lib}"
    real_backend = do.LibtpuSharedLibraryBackend(real_lib)
    assert real_backend.api_pointer != 0
    summaries = do.run_differential_corpus(real_backend, corpus[:3])
    corpus_72 = do.build_differential_corpus(72)
    assert len(corpus_72) == 72
    assert {c.dialect_kind for c in corpus_72[64:72]} == {"ironwood_mx", "whole_step_donation"}
    mx_don_summaries = do.run_differential_corpus(real_backend, corpus_72[64:72])
    assert len(mx_don_summaries) == 8
    assert all(0 < s.byte_length <= 300 for s in mx_don_summaries)
    corpus_80 = do.build_differential_corpus(80)
    assert len(corpus_80) == 80
    assert {c.dialect_kind for c in corpus_80[72:80]} == {
        "ironwood_mosaic_mx",
        "fused_outer_adamw",
        "rabenseifner_ocs_pod",
    }
    ext_80_summaries = do.run_differential_corpus(real_backend, corpus_80[72:80])
    assert len(ext_80_summaries) == 8
    assert all(0 < s.byte_length <= 300 for s in ext_80_summaries)
    assert len(summaries) == 3
    assert summaries[0].byte_length > 12
    assert len(summaries[0].wire_field_numbers) >= 1

    smoke_out = real_backend.compile_and_execute_smoke()
    assert smoke_out == [11.0, 22.0, 33.0, 44.0]
    real_backend._destroy_event_if_set(0)

    # Exercise PJRT_Error_Message + PJRT_Error_Destroy path on invalid MLIR program
    bad_case = do.OracleProgramCase(
        case_id="bad_mlir",
        generation="v5e",
        topology_spec="2x2",
        dialect_kind="stablehlo",
        op_name="invalid",
        mlir_text="SYNTAX_ERROR",
    )
    with pytest.raises(do.DifferentialOracleError):
        real_backend.compile_to_serialized_executable(bad_case)

    # Exercise mock vtable branches: NULL error message, topo_handle==0, and smoke 0-devices cleanup
    noop_err_cb = do._PJRT_VOID_FN_PROTO(lambda _arg: None)
    always_err_cb = do._PJRT_FN_PROTO(lambda _arg: 0xDEAD)
    ok_cb = do._PJRT_FN_PROTO(lambda _arg: 0)

    def _set_client_cb(raw_ptr: int) -> int:
        """Populates a synthetic non-zero client handle in `PJRT_Client_Create_Args`.

        Args:
            raw_ptr: Raw integer address of `PJRT_Client_Create_Args`.
        """
        c_args = do.PJRT_Client_Create_Args.from_address(raw_ptr)
        c_args.client = 0xBEEF
        return 0

    set_client_fn = do._PJRT_FN_PROTO(_set_client_cb)
    mock_api = (ctypes.c_uint64 * 143)(0)
    mock_api[0] = 1144
    mock_api[0x028 // 8] = ctypes.cast(noop_err_cb, ctypes.c_void_p).value or 0
    mock_api[0x030 // 8] = ctypes.cast(noop_err_cb, ctypes.c_void_p).value or 0
    mock_api[0x040 // 8] = ctypes.cast(ok_cb, ctypes.c_void_p).value or 0
    mock_api[0x078 // 8] = ctypes.cast(set_client_fn, ctypes.c_void_p).value or 0
    mock_api[0x080 // 8] = ctypes.cast(ok_cb, ctypes.c_void_p).value or 0
    mock_api[0x0A8 // 8] = ctypes.cast(ok_cb, ctypes.c_void_p).value or 0
    mock_api[0x2B8 // 8] = ctypes.cast(always_err_cb, ctypes.c_void_p).value or 0
    mock_cdll = SimpleNamespace(GetPjrtApi=lambda: ctypes.addressof(mock_api))
    with patch.object(ctypes, "CDLL", return_value=mock_cdll):
        mock_backend = do.LibtpuSharedLibraryBackend(fake_so)
        with pytest.raises(do.DifferentialOracleError, match="PJRT call at 0x2b8 failed"):
            mock_backend.compile_to_serialized_executable(corpus[0])
        with pytest.raises(do.DifferentialOracleError, match="0 addressable devices"):
            mock_backend.compile_and_execute_smoke()
        # Also test client_handle == 0 cleanup branch when client_create leaves client = None
        mock_api[0x078 // 8] = ctypes.cast(ok_cb, ctypes.c_void_p).value or 0
        with pytest.raises(do.DifferentialOracleError, match="0 addressable devices"):
            mock_backend.compile_and_execute_smoke()

    # Wire decoder: LTPUEXEC envelope + error branches, wire_type 0/1/2/5, and protobuf errors
    case0 = corpus[0]
    with pytest.raises(do.DifferentialOracleError, match="Truncated LTPUEXEC binary header"):
        do.decode_serialized_executable_wire_summary(case0, b"LTPUEXECshort")
    with pytest.raises(do.DifferentialOracleError, match="Unsupported LTPUEXEC format version"):
        do.decode_serialized_executable_wire_summary(
            case0, b"LTPUEXEC" + struct.pack("<IBI", 2, 0, 0) + b"\x00" * 8
        )
    with pytest.raises(do.DifferentialOracleError, match="Truncated LTPUEXEC format section"):
        do.decode_serialized_executable_wire_summary(
            case0, b"LTPUEXEC" + struct.pack("<IBI", 1, 0, 99) + b"\x00" * 8
        )
    with pytest.raises(do.DifferentialOracleError, match="Truncated LTPUEXEC source section"):
        do.decode_serialized_executable_wire_summary(
            case0,
            b"LTPUEXEC" + struct.pack("<IBI", 1, 0, 4) + b"mlir" + struct.pack("<I", 99) + b"abcd",
        )
    with pytest.raises(do.DifferentialOracleError, match="Mismatched LTPUEXEC payload length"):
        do.decode_serialized_executable_wire_summary(
            case0,
            b"LTPUEXEC"
            + struct.pack("<IBI", 1, 0, 4)
            + b"mlir"
            + struct.pack("<I", 2)
            + b"ok"
            + struct.pack("<I", 99),
        )

    all_wire_types = (
        b"\x08\x96\x01"  # field 1, varint 150
        + b"\x11"
        + (b"\x00" * 8)  # field 2, fixed64
        + b"\x1a\x03abc"  # field 3, len-delimited
        + b"\x25"
        + (b"\x00" * 4)  # field 4, fixed32
    )
    summary_all = do.decode_serialized_executable_wire_summary(case0, all_wire_types)
    assert summary_all.wire_field_numbers == (1, 2, 3, 4)

    # Length-prefixed Google `libtpu.so` `PJRT_Executable_Serialize` envelope (`>= 64` bytes)
    lp_hdr = b"\x08\x01\x10\x01\x1a\x20" + (b"\xaa" * 32)
    lp_blob = bytes([len(lp_hdr)]) + lp_hdr + (b"\xff" * 40)
    lp_summary = do.decode_serialized_executable_wire_summary(case0, lp_blob)
    assert lp_summary.wire_field_numbers == (1, 2, 3)

    # Plain `>= 64`-byte protobuf payload (non-length-prefixed envelope branch)
    plain_64 = b"\x12\x40" + (b"z" * 64)
    assert do.decode_serialized_executable_wire_summary(case0, plain_64).wire_field_numbers == (2,)

    # `v7x` fallback to `TPU v6 lite:2x2` when older reference `libtpu.so` lacks `TPU7x`
    v7x_case = do.OracleProgramCase(
        case_id="v7x_fb",
        generation="v7x",
        topology_spec="TPU7x:2x2x1",
        dialect_kind="stablehlo",
        op_name="stablehlo.add",
        mlir_text=case0.mlir_text,
    )
    orig_call = real_backend._call_pjrt
    seen_topos: list[bytes] = []

    def _mock_v7x_fb(slot: int, args_obj: ctypes.Structure) -> None:
        """Simulates `PJRT_TopologyDescription_Create` rejecting `TPU7x` once before falling back.

        Args:
            slot: PJRT vtable byte offset.
            args_obj: Typed `ctypes.Structure` argument payload.
        """
        if slot == 0x2B8:
            tname = getattr(args_obj, "topology_name", b"")
            seen_topos.append(tname)
            if tname == b"TPU7x:2x2x1":
                raise do.DifferentialOracleError("Invalid TPU external name: TPU7x")
        orig_call(slot, args_obj)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(real_backend, "_call_pjrt", _mock_v7x_fb)
        fb_bytes = real_backend.compile_to_serialized_executable(v7x_case)
        assert len(fb_bytes) > 0
        assert seen_topos == [b"TPU7x:2x2x1", b"TPU v6 lite:2x2"]

        def _always_fail(slot: int, args_obj: ctypes.Structure) -> None:
            """Simulates an unconditional `PJRT_TopologyDescription_Create` failure.

            Args:
                slot: PJRT vtable byte offset.
                args_obj: Typed `ctypes.Structure` argument payload.
            """
            if slot == 0x2B8:
                raise do.DifferentialOracleError("boom")
            orig_call(slot, args_obj)

        mp.setattr(real_backend, "_call_pjrt", _always_fail)
        with pytest.raises(do.DifferentialOracleError, match="boom"):
            real_backend.compile_to_serialized_executable(case0)

    with pytest.raises(do.DifferentialOracleError, match="Truncated protobuf varint"):
        do.decode_serialized_executable_wire_summary(case0, b"\x80")
    with pytest.raises(do.DifferentialOracleError, match="exceeded 64-bit"):
        do.decode_serialized_executable_wire_summary(case0, b"\x80" * 11)
    with pytest.raises(do.DifferentialOracleError, match="zero protobuf field"):
        do.decode_serialized_executable_wire_summary(case0, b"\x00")
    with pytest.raises(do.DifferentialOracleError, match="Unsupported protobuf wire type"):
        do.decode_serialized_executable_wire_summary(case0, b"\x0b")  # wire_type 3
    with pytest.raises(do.DifferentialOracleError, match="Truncated length-delimited"):
        do.decode_serialized_executable_wire_summary(case0, b"\x0a\x10abc")

    # LD_PRELOAD C source & MMIO trace JSONL parser/archiver
    c_src = do.generate_ld_preload_mmio_tracer_c_source()
    assert "RTLD_NEXT" in c_src
    assert "userfaultfd" in c_src
    assert "SIGSEGV" in c_src
    assert "0x10000000L" in c_src
    assert "reset_on_open" in c_src

    trace_jsonl = (
        NL
        + '{"seq": 1, "kind": "ioctl", "fd_or_bar": 3, "offset_or_cmd": 15217, "value_or_size": 32}'
        + NL
    )
    events = do.parse_mmio_trace_jsonl(trace_jsonl)
    assert len(events) == 1
    out_trace = do.archive_golden_mmio_trace(events, tmp_path / "traces" / "trace0.json")
    assert out_trace.exists()

    with pytest.raises(do.DifferentialOracleError, match="Invalid MMIO trace"):
        do.parse_mmio_trace_jsonl('{"bad": true}')

    # CSR symbolizer & golden bring-up trace synthesis/validation across v4, v5e, v5p, v6e, v7x
    with pytest.raises(do.DifferentialOracleError, match="Unsupported TPU generation"):
        do.load_csr_symbol_lookup("v99")
    with pytest.raises(do.DifferentialOracleError, match="not found"):
        do.load_csr_symbol_lookup("v4", csr_map_path=tmp_path / "missing_csr.json")
    bad_csr_file = tmp_path / "bad_csr.json"
    bad_csr_file.write_text("{not_json", encoding="utf-8")
    with pytest.raises(do.DifferentialOracleError, match="Malformed CSR register map"):
        do.load_csr_symbol_lookup("v4", csr_map_path=bad_csr_file)

    for sku_gen in ("v4", "v5e", "v5p", "v6e", "v7x"):
        golden_ev = do.synthesize_golden_bringup_trace(sku_gen)
        sym_tr = do.symbolize_sequencer_trace(sku_gen, golden_ev)
        assert do.validate_golden_bringup_transitions(sku_gen, sym_tr) is True

    # Exercise `equals` zero-poll predicate, VFIO ioctl, unknown ioctl, and validation error paths
    zero_poll_events = [
        do.MmioTraceEvent(
            seq=1, kind="mmio_read", fd_or_bar=0, offset_or_cmd=0xDEAD, value_or_size=1
        ),
        do.MmioTraceEvent(
            seq=2, kind="mmio_read", fd_or_bar=0, offset_or_cmd=0xDEAD, value_or_size=0
        ),
        do.MmioTraceEvent(
            seq=3, kind="ioctl", fd_or_bar=3, offset_or_cmd=0x0000_3B6E, value_or_size=0x3B
        ),
        do.MmioTraceEvent(seq=4, kind="ioctl", fd_or_bar=3, offset_or_cmd=0x9999, value_or_size=0),
    ]
    zp_tr = do.symbolize_sequencer_trace("v4", zero_poll_events, csr_lookup={})
    assert zp_tr[0].poll_predicate == "equals"
    assert zp_tr[1].register_name == "VFIO_DEVICE_SET_IRQS"
    assert zp_tr[2].register_name == "IOCTL_0x00009999"

    # Read-only `capture_hib_trace_report` + `--capture-hib-trace` CLI branches
    with pytest.raises(do.DifferentialOracleError, match="Unsupported capture-hib-trace"):
        do.capture_hib_trace_report("v2")
    synth_rep = do.capture_hib_trace_report("v5e", library_path=real_lib)
    assert synth_rep["trace_source"] == "synthesized_golden_readonly"
    assert synth_rep["dot128_aot_summary"] is not None
    jsonl_file = tmp_path / "live_hib.jsonl"
    jsonl_file.write_text(trace_jsonl, encoding="utf-8")
    live_rep = do.capture_hib_trace_report("v4", trace_jsonl_path=jsonl_file)
    assert live_rep["trace_source"] == "live_ld_preload_jsonl"
    hib_out = tmp_path / "hib" / "v6e_capture.json"
    assert (
        do.main(
            [
                "--capture-hib-trace",
                "v6e",
                "--library",
                str(real_lib),
                "--trace-jsonl",
                str(jsonl_file),
                "--output",
                str(hib_out),
            ]
        )
        == 0
    )
    assert hib_out.is_file()
    assert do.main(["--capture-hib-trace", "v5p"]) == 0

    with pytest.raises(do.DifferentialOracleError, match="Unsupported golden bring-up SKU"):
        do.synthesize_golden_bringup_trace("v2")
    with pytest.raises(do.DifferentialOracleError, match="Unsupported generation in golden"):
        do.validate_golden_bringup_transitions("v2", [])
    with pytest.raises(do.DifferentialOracleError, match="missing ordered stage"):
        do.validate_golden_bringup_transitions("v4", zp_tr)

    v4_base = do.symbolize_sequencer_trace("v4", do.synthesize_golden_bringup_trace("v4"))
    early_bar2 = [
        do.SequencerStateTransition(
            stage_index=0,
            generation="v4",
            bar_index=2,
            byte_offset=0x0403_A000,
            register_name="pxc_tc_0_tcs_core_state.CORE_RESET",
            access_kind="mmio_write",
            mask=0xFFFF_FFFF_FFFF_FFFF,
            expected_value=0,
            poll_predicate="none",
            delay_us=0,
        ),
        *v4_base,
    ]
    with pytest.raises(do.DifferentialOracleError, match="BAR2 MMIO touched"):
        do.validate_golden_bringup_transitions("v4", early_bar2)

    bad_pll = [
        do.SequencerStateTransition(
            stage_index=t.stage_index,
            generation=t.generation,
            bar_index=t.bar_index,
            byte_offset=t.byte_offset,
            register_name=t.register_name,
            access_kind=t.access_kind,
            mask=t.mask,
            expected_value=1 if t.register_name == "hib_pll.PLL_LOCK_STATUS" else t.expected_value,
            poll_predicate=t.poll_predicate,
            delay_us=t.delay_us,
        )
        for t in v4_base
    ]
    with pytest.raises(do.DifferentialOracleError, match="PLL lock transition"):
        do.validate_golden_bringup_transitions("v4", bad_pll)

    bad_island = [
        do.SequencerStateTransition(
            stage_index=t.stage_index,
            generation=t.generation,
            bar_index=t.bar_index,
            byte_offset=t.byte_offset,
            register_name=t.register_name,
            access_kind=t.access_kind,
            mask=t.mask,
            expected_value=(
                1 if t.register_name == "hib_pll.CLOCK_ISLAND_POWER_STATUS" else t.expected_value
            ),
            poll_predicate=t.poll_predicate,
            delay_us=t.delay_us,
        )
        for t in v4_base
    ]
    with pytest.raises(do.DifferentialOracleError, match="Clock island transition"):
        do.validate_golden_bringup_transitions("v4", bad_island)

    no_run_status = [t for t in v4_base if "RUN_STATUS" not in t.register_name]
    with pytest.raises(do.DifferentialOracleError, match="RUN_STATUS == 1"):
        do.validate_golden_bringup_transitions("v4", no_run_status)

    # CLI paths + __main__
    preload_out = tmp_path / "c" / "tracer.c"
    assert do.main(["--emit-preload-c", str(preload_out)]) == 0
    assert preload_out.exists()
    golden_dir = tmp_path / "golden_traces"
    assert do.main(["--emit-golden-traces", str(golden_dir)]) == 0
    assert (golden_dir / "v7x_golden_bringup.json").is_file()
    assert do.main(["--corpus-count", "7"]) == 0
    assert do.main(["--corpus-count", "2", "--library", str(real_lib)]) == 0
    assert do.main(["--corpus-count", "0"]) == 1

    with (
        patch.object(sys, "argv", ["differential_oracle.py", "--corpus-count", "2"]),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(str(Path(do.__file__)), run_name="__main__")
    assert exc_info.value.code == 0


def _pb_ld(field_no: int, payload: bytes) -> bytes:
    """Encodes a protobuf length-delimited (`wire_type == 2`) field for unit tests.

    Args:
        field_no: 1-based protobuf field tag number.
        payload: Raw length-delimited byte slice.

    Returns:
        Wire-encoded protobuf tag + varint length + `payload`.
    """
    out = bytearray()
    for val in ((field_no << 3) | 2, len(payload)):
        cur = val
        while cur >= 0x80:
            out.append((cur & 0x7F) | 0x80)
            cur >>= 7
        out.append(cur)
    out.extend(payload)
    return bytes(out)


def _zstd_raw_frame(payload: bytes) -> bytes:
    """Encodes `payload` (`<= 255` bytes) as a valid RFC 8878 single-segment raw Zstd frame.

    Args:
        payload: Uncompressed byte payload (`len <= 255`).

    Returns:
        Valid Zstandard (`0xFD2FB528`) frame bytes.
    """
    block_hdr = ((len(payload) << 3) | 1).to_bytes(3, "little")
    return b"\x28\xb5\x2f\xfd\x20" + bytes([len(payload)]) + block_hdr + payload


def test_differential_oracle_live_workloads_and_segment_extractor(tmp_path: Path) -> None:
    """Tests `IMEM`/`CMEM` Zstd extraction, 7 reference workloads, and live `LD_PRELOAD` runner.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    raw_imem = b"\x53" * 64
    zstd_imem = _zstd_raw_frame(raw_imem)
    assert do.default_zstd_decompress(zstd_imem) == raw_imem

    assert do.extract_imem_and_cmem_from_serialized_executable(b"") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"LTPUEXEC...") == (b"", b"")

    # Malformed wire edge cases in `_scan_proto_memory_segments` and >=64B length-prefix guard
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x80" * 70) == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x00" + b"\x08\x01" * 35) == (
        b"",
        b"",
    )
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x08\x80") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x09abc") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x15ab") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x12\x80") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x12\x10abc") == (b"", b"")
    assert do.extract_imem_and_cmem_from_serialized_executable(b"\x0b") == (b"", b"")

    # Nested TpuMemorySegmentSetProto (Zstd IMEM, raw CMEM, fallthrough, fixed32/64, direct Zstd)
    seg_desc = b"\x08\x01\x10\x01"
    imem_set = b"\x08\x01" + _pb_ld(2, seg_desc) + _pb_ld(3, zstd_imem) + b"\x29" + (b"\x00" * 8)
    cmem_raw = b"\xaa" * 32
    cmem_set = b"\x08\x02" + _pb_ld(2, seg_desc) + _pb_ld(3, cmem_raw) + b"\x35" + (b"\x00" * 4)
    fallthrough_set = (
        b"\x08\x63" + _pb_ld(2, b"tiny") + _pb_ld(3, b"0123456789abcdef") + _pb_ld(4, zstd_imem)
    )
    outer_prog = _pb_ld(8, imem_set) + _pb_ld(8, cmem_set) + _pb_ld(9, fallthrough_set)
    # Wrap in >=64B length-prefixed PJRT envelope
    hdr_stub = b"\x08\x01\x10\x01\x18\x01\x20\x01"
    prefixed_exec = bytes([len(hdr_stub)]) + outer_prog
    ext_imem, ext_cmem = do.extract_imem_and_cmem_from_serialized_executable(prefixed_exec)
    assert ext_imem == raw_imem + raw_imem
    assert ext_cmem == cmem_raw

    # Non-matching >=64B protobuf returning empty `(b"", b"")`
    non_match_64 = _pb_ld(5, b"x" * 70)
    assert do.extract_imem_and_cmem_from_serialized_executable(non_match_64) == (b"", b"")

    # 7 reference workloads & worker script
    with pytest.raises(do.DifferentialOracleError, match="Unsupported reference workload"):
        do.build_reference_trace_workloads("v2")
    ref_v6e = do.build_reference_trace_workloads("v6e")
    assert len(ref_v6e) == 7
    worker_src = do.generate_jax_reference_workload_worker_script()
    for wname in do.REFERENCE_TRACE_WORKLOADS:
        assert wname in worker_src

    assert do.default_live_subprocess_runner([sys.executable, "-c", "pass"], {"PATH": ""}) == 0

    # Error paths in `run_live_reference_workload_traces`
    with pytest.raises(do.DifferentialOracleError, match="Unsupported live workload"):
        do.run_live_reference_workload_traces("v2", tmp_path / "bad_gen")
    with pytest.raises(do.DifferentialOracleError, match="Failed compiling LD_PRELOAD"):
        do.run_live_reference_workload_traces(
            "v6e",
            tmp_path / "cc_fail",
            subprocess_runner=lambda _cmd, _env: 2,
        )

    def _fail_on_second_workload(cmd: list[str], _env: Mapping[str, str]) -> int:
        """Fails on `vector_add_f32` after succeeding on `cc` and `scalar_add`.

        Args:
            cmd: Subprocess command vector.
            _env: Subprocess environment mapping.

        Returns:
            Exit code (`0` or `3`).
        """
        if len(cmd) >= 3 and cmd[2] == "vector_add_f32":
            return 3
        return 0

    with pytest.raises(do.DifferentialOracleError, match="vector_add_f32"):
        do.run_live_reference_workload_traces(
            "v6e",
            tmp_path / "w_fail",
            subprocess_runner=_fail_on_second_workload,
        )

    # Full 7-workload simulated live capture exercising existing jsonl unlink, LD_PRELOAD append,
    # present/absent jsonl & meta files, and non-empty/empty IMEM & CMEM writes.
    cap_dir = tmp_path / "live_v6e"
    cap_dir.mkdir(parents=True, exist_ok=True)
    (cap_dir / "scalar_add.mmio.jsonl").write_text("stale", encoding="utf-8")

    def _simulated_live_runner(cmd: list[str], env: Mapping[str, str]) -> int:
        """Simulates `cc` and the 7 `LD_PRELOAD` JAX reference workload subprocesses.

        Args:
            cmd: Subprocess command vector.
            env: Subprocess environment mapping.

        Returns:
            Zero exit code.
        """
        if cmd[0] == "cc":
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELF")
            return 0
        w_nm = cmd[2]
        ex_p = Path(cmd[3])
        mt_p = Path(cmd[4])
        tr_p = Path(env["LIBTPU_TRACE_OUT"])
        if w_nm != "4_chip_all_reduce":
            tr_p.write_text(
                '{"seq":1,"kind":"open","fd_or_bar":3,"offset_or_cmd":2,"value_or_size":0}\n'
                '{"seq":2,"kind":"ioctl","fd_or_bar":3,"offset_or_cmd":15210,"value_or_size":4}\n',
                encoding="utf-8",
            )
            ex_p.write_bytes(outer_prog)
            mt_p.write_text(json.dumps({"workload": w_nm, "device_count": 4}), encoding="utf-8")
        else:
            ex_p.write_bytes(b"LTPUEXEC_EMPTY")
        return 0

    live_report = do.capture_hib_trace_report(
        "v6e",
        run_live_workloads=True,
        artifacts_dir=cap_dir,
        subprocess_runner=_simulated_live_runner,
    )
    assert live_report["trace_source"] == "live_official_libtpu_0_0_54_ld_preload"
    ref_list = live_report["reference_workloads"]
    assert isinstance(ref_list, list) and len(ref_list) == 7
    assert (cap_dir / "scalar_add.imem.bin").is_file()
    assert (cap_dir / "scalar_add.cmem.bin").is_file()

    # Exercise `LD_PRELOAD` append branch + default `artifacts_dir=None` branch inside `tmp_path`
    with patch.dict("os.environ", {"LD_PRELOAD": "existing_hook.so"}):
        prev_cwd = Path.cwd()
        try:
            import os as _os

            _os.chdir(tmp_path)
            def_rep = do.capture_hib_trace_report(
                "v5e",
                run_live_workloads=True,
                subprocess_runner=_simulated_live_runner,
            )
            assert def_rep["generation"] == "v5e"
        finally:
            _os.chdir(prev_cwd)

    # Exercise Riegeli `xla.TpuExecutableProto` container unpacking across 64 KiB block boundaries,
    # truncated chunk headers, malformed varints, and oversized record lengths.
    def _encode_uvarint(val: int) -> bytes:
        """Encodes a non-negative integer into protobuf unsigned varint bytes.

        Args:
            val: Non-negative integer.

        Returns:
            Encoded varint byte sequence.
        """
        out = bytearray()
        v = val
        while True:
            b_part = v & 0x7F
            v >>= 7
            if v:
                out.append(b_part | 0x80)
            else:
                out.append(b_part)
                return bytes(out)

    def _build_riegeli_stream(rec_blobs: list[bytes]) -> bytes:
        """Builds a Riegeli stream with 24-byte block headers every 65,536 bytes.

        Args:
            rec_blobs: List of uncompressed record payloads (chunk 0 is metadata).

        Returns:
            Raw Riegeli container bytes.
        """
        raw_chunks = bytearray()
        # Signature chunk `'s'` (data_size=0, num_rec=0)
        raw_chunks.extend(struct.pack("<QQQQQ", 1, 0, 2, ord("s"), 0))
        for rec in rec_blobs:
            sz_var = _encode_uvarint(len(rec))
            pdata = b"\x00" + _encode_uvarint(len(sz_var)) + sz_var + rec
            raw_chunks.extend(
                struct.pack("<QQQQQ", 3, len(pdata), 4, ord("r") | (1 << 8), len(rec))
            )
            raw_chunks.extend(pdata)
        # Interleave 24-byte BlockHeaders at every 65,536-byte boundary
        out = bytearray()
        src_pos = 0
        while src_pos < len(raw_chunks):
            if (len(out) % 65536) == 0:
                out.extend(struct.pack("<QQQ", 0x1122, 0, 64))
            space = 65536 - (len(out) % 65536)
            take = min(space, len(raw_chunks) - src_pos)
            out.extend(raw_chunks[src_pos : src_pos + take])
            src_pos += take
        if (len(out) % 65536) == 0:
            out.extend(struct.pack("<QQQ", 0x1122, 0, 64))
        return bytes(out)

    # Build a >65 KiB Riegeli container so both chunk header/payload straddle a 64 KiB boundary
    big_imem_pad = b"\x55" * 65600
    big_seg = b"\x08\x01\x12\x02\x08\x01\x1a" + _encode_uvarint(len(big_imem_pad)) + big_imem_pad
    big_outer = b"\x0a" + _encode_uvarint(len(big_seg)) + big_seg
    # Add a trailing chunk so `cur` crosses a boundary and exercises header straddling too
    pad_meta = b"\x0a\x16xla.TpuExecutableProto" + (b"X" * (65536 - 24 - 40 - 40 - 30))
    riegeli_full = _build_riegeli_stream([pad_meta, big_outer, _pb_ld(8, cmem_set)])
    ifrt_hdr = b"pjrt_ifrt_header"
    ifrt_prefixed = _encode_uvarint(len(ifrt_hdr)) + ifrt_hdr + riegeli_full
    r_imem, r_cmem = do.extract_imem_and_cmem_from_serialized_executable(ifrt_prefixed)
    assert r_imem == big_imem_pad
    assert len(r_cmem) >= 8
    exact_lp = _encode_uvarint(len(big_outer)) + big_outer
    assert do.extract_imem_and_cmem_from_serialized_executable(exact_lp) == (big_imem_pad, b"")

    # Edge branches: truncated chunk header across 64 KiB boundary, bad varint, oversized rec size,
    # exact 65,536 end alignment
    exact_64k = bytearray(struct.pack("<QQQ", 1, 0, 64))
    exact_64k.extend(struct.pack("<QQQQQ", 1, 65536 - 64, 2, ord("s"), 0))
    exact_64k.extend(b"\x00" * (65536 - 64))
    exact_64k.extend(struct.pack("<QQQ", 1, 0, 64))
    exact_64k.extend(b"\x00" * 16)  # < 40 bytes after block header -> `len(hdr) < 40` break
    assert do._unpack_riegeli_executable_proto_bytes(bytes(exact_64k)) == b""

    trunc_hdr_cross = bytearray(struct.pack("<QQQ", 1, 0, 64))
    trunc_hdr_cross.extend(struct.pack("<QQQQQ", 1, 65536 - 64 - 20, 2, ord("s"), 0))
    trunc_hdr_cross.extend(b"\x00" * (65536 - 64 - 20))
    trunc_hdr_cross.extend(b"\x01" * 20)  # hits 65536 mid-header, then +24 block header + 10 bytes
    trunc_hdr_cross.extend(struct.pack("<QQQ", 1, 0, 64))
    trunc_hdr_cross.extend(b"\x02" * 10)
    assert do._unpack_riegeli_executable_proto_bytes(bytes(trunc_hdr_cross)) == b""

    bad_var_chunk = bytearray(struct.pack("<QQQ", 1, 0, 64))
    bad_var_chunk.extend(struct.pack("<QQQQQ", 1, 0, 2, ord("s"), 0))
    bad_pdata = b"\x00\x80\x80\x80\x80\x80\x80\x80\x80\x80\x80\x01"
    bad_var_chunk.extend(struct.pack("<QQQQQ", 3, len(bad_pdata), 4, ord("r") | (1 << 8), 4))
    bad_var_chunk.extend(bad_pdata)
    assert do._unpack_riegeli_executable_proto_bytes(bytes(bad_var_chunk)) == b""

    oversized_rec = bytearray(struct.pack("<QQQ", 1, 0, 64))
    oversized_rec.extend(struct.pack("<QQQQQ", 1, 0, 2, ord("s"), 0))
    ov_pdata = b"\x00\x01\x7fABC"  # claims record size 127 > len("ABC")
    oversized_rec.extend(struct.pack("<QQQQQ", 3, len(ov_pdata), 4, ord("r") | (1 << 8), 127))
    oversized_rec.extend(ov_pdata)
    assert do._unpack_riegeli_executable_proto_bytes(bytes(oversized_rec)) == b""

    # Exercise `TpuMemorySegmentProto` sub-segment table slicing (`CODE` + `DATA` in unified HBM)
    data_desc = b"\x08\x02\x10\x01\x1a\x02\x10\x10"  # kind=2 (DATA), offset=0, size=16
    code_desc = b"\x08\x01\x10\x01\x1a\x04\x08\x10\x10\x20"  # kind=1 (CODE), offset=16, size=32
    bss_desc = b"\x08\x03\x10\x01\x20\x40"  # kind=3 (NOBITS), no span
    oob_desc = b"\x08\x01\x10\x01\x1a\x04\x08\x00\x10\x7f"  # size=127 > len(raw_blob)
    unified_blob = (b"\xcc" * 16) + (b"\x55" * 32)
    unified_set = (
        b"\x08\x01"
        + _pb_ld(2, data_desc)
        + _pb_ld(2, code_desc)
        + _pb_ld(2, bss_desc)
        + _pb_ld(2, oob_desc)
        + _pb_ld(3, unified_blob)
    )
    u_imem, u_cmem = do.extract_imem_and_cmem_from_serialized_executable(_pb_ld(8, unified_set))
    assert u_imem == b"\x55" * 32
    assert u_cmem == b"\xcc" * 16

    # Edge cases in `_parse_segment_descriptor_span`
    assert do._parse_segment_descriptor_span(b"\x09abcd") is None
    assert do._parse_segment_descriptor_span(b"\x08\x80") is None
    assert do._parse_segment_descriptor_span(b"\x08\x01\x1a\x03\x12\x01x") is None
    assert do._parse_segment_descriptor_span(b"\x08\x01\x1a\x02\x08\x80") is None
    assert do._parse_segment_descriptor_span(b"\x08\x01\x1a\x04\x08\x00\x18\x01") is None
    assert do._parse_segment_descriptor_span(b"\x08\x01\x22\x01x") is None


def _build_isa_and_bootloader_elf(zstd_payload_64: bytes, zstd_payload_short: bytes) -> bytes:
    """Builds a synthetic ELF64 with `filewrapper_toc` bootloaders and `.symtab` ISA encoders.

    Args:
        zstd_payload_64: Protobuf-wrapped Zstandard `CODE` segment decompressing to `>= 64` bytes.
        zstd_payload_short: Protobuf-wrapped Zstandard `CODE` segment decompressing to `< 64` bytes.

    Returns:
        Serialized ELF64 shared object bytes.
    """
    base_va = 0x200000
    buf = bytearray(b"\x00" * 64)
    shstr = (
        b"\x00.shstrtab\x00.rodata\x00.text\x00.data.rel.ro\x00"
        b"filewrapper_toc\x00.rela.dyn\x00.strtab\x00.symtab\x00"
    )
    sh_offs = {
        nm: shstr.index(nm + b"\x00")
        for nm in (
            b".shstrtab",
            b".rodata",
            b".text",
            b".data.rel.ro",
            b"filewrapper_toc",
            b".rela.dyn",
            b".strtab",
            b".symtab",
        )
    }

    def align8() -> None:
        """Pads `buf` to an 8-byte alignment boundary."""
        while len(buf) % 8 != 0:
            buf.append(0)

    shstr_off = len(buf)
    buf.extend(shstr)
    align8()

    ro_off = len(buf)
    nm0_va = base_va + len(buf)
    buf.extend(b"continuation_bootloader_program_tensorcore_ghostlite_default.binarypb\x00")
    dat0_va = base_va + len(buf)
    buf.extend(zstd_payload_64)
    nm1_va = base_va + len(buf)
    buf.extend(b"continuation_bootloader_program_sparsecore_viperfish_default.binarypb\x00")
    dat1_va = base_va + len(buf)
    buf.extend(zstd_payload_short)
    nm2_va = base_va + len(buf)
    buf.extend(b"continuation_bootloader_program_sparsecore_empty.binarypb\x00")
    dat2_va = base_va + len(buf)
    plain_pb = b"\x08\x01"
    buf.extend(plain_pb)
    ro_len = len(buf) - ro_off
    align8()

    tx_off = len(buf)
    tx_va = base_va + tx_off
    # CodecBase 6-byte getters (`mov eax, imm32; ret`) + 1 non-0xB8 getter
    c_bpb_va = base_va + len(buf)
    buf.extend(b"\xb8\x40\x00\x00\x00\xc3")
    c_bpc_va = base_va + len(buf)
    buf.extend(b"\xb8\x01\x00\x00\x00\xc3")
    c_bpdc_va = base_va + len(buf)
    buf.extend(b"\xb8\x40\x00\x00\x00\xc3")
    c_nonb8_va = base_va + len(buf)
    buf.extend(b"\x31\xc0\x90\x90\x90\xc3")
    # Encoder machine code exercising:
    # 1) disp >= max_bundle_bytes (`0f b7 42 3f ...` for max_b=51)
    # 2) inv == 0 (`81 e1 ff ff ff ff`)
    # 3) non-contiguous inv (`81 e1 fa ff ff ff` -> inv=5)
    # 4) width == 32 (`81 e1 00 00 00 00`)
    # 5) valid 20-bit clear-mask (`0f b7 42 04 81 e1 01 00 e0 ff`)
    # 6) load with no matching AND in window (`0f b6 42 02` + nops)
    enc_pfc_va = base_va + len(buf)
    enc_code = (
        b"\x0f\xb7\x42\x3f\x81\xe1\x01\x00\xe0\xff"
        + b"\x0f\xb7\x42\x02\x81\xe1\xff\xff\xff\xff"
        + b"\x81\xe1\xfa\xff\xff\xff"
        + b"\x81\xe1\x00\x00\x00\x00"
        + b"\x0f\xb7\x42\x04\x81\xe1\x01\x00\xe0\xff"
        + b"\x0f\xb6\x42\x06"
        + (b"\x90" * 32)
    )
    buf.extend(enc_code)
    enc_glc_va = base_va + len(buf)
    buf.extend(b"\x0f\xb7\x42\x36\x81\xe1\x01\x00\xe0\x00\xc3\x90")
    tx_len = len(buf) - tx_off
    align8()

    dr_off = len(buf)
    dr_va = base_va + dr_off
    toc0_va = base_va + len(buf)
    buf.extend(
        struct.pack("<QQQ", 0, 0, len(zstd_payload_64)) + hashlib.md5(zstd_payload_64).digest()
    )
    toc1_va = base_va + len(buf)
    buf.extend(
        struct.pack("<QQQ", 0, 0, len(zstd_payload_short))
        + hashlib.md5(zstd_payload_short).digest()
    )
    toc2_va = base_va + len(buf)
    buf.extend(struct.pack("<QQQ", 0, 0, len(plain_pb)) + (b"\x00" * 16))
    buf.extend(b"\x00" * 40)
    dr_len = len(buf) - dr_off
    align8()

    ft_off = len(buf)
    ft_va = base_va + ft_off
    buf.extend(b"\x00" * 8)
    ft_len = 8
    align8()

    rel_off = len(buf)
    relocs = [
        (ft_va, toc0_va),
        (toc0_va, nm0_va),
        (toc0_va + 8, dat0_va),
        (toc1_va, nm1_va),
        (toc1_va + 8, dat1_va),
        (toc2_va, nm2_va),
        (toc2_va + 8, dat2_va),
    ]
    for r_va, r_add in relocs:
        buf.extend(struct.pack("<QQq", r_va, 8, r_add))
    rel_len = len(buf) - rel_off
    align8()

    str_off = len(buf)
    sym_specs = [
        (
            b"_ZNK7asic_sw7deepsea3gxc3glc3isa19TensorCoreCodecBase17GetBytesPerBundleEv",
            c_bpb_va,
            6,
        ),
        (
            b"_ZNK7asic_sw7deepsea3gxc3glc3isa19TensorCoreCodecBase21GetBundlesPerDmaChunkEv",
            c_bpc_va,
            6,
        ),
        (
            b"_ZNK7asic_sw7deepsea3gxc3glc3isa19TensorCoreCodecBase19GetBytesPerDmaChunkEv",
            c_bpdc_va,
            6,
        ),
        (
            b"_ZNK7asic_sw7deepsea3vxc3isa19TensorCoreCodecBase17GetBytesPerBundleEv",
            c_nonb8_va,
            6,
        ),
        (
            b"_ZNK7asic_sw7deepsea3pxc3isa19TensorCoreCodecBase17GetBytesPerBundleEv",
            0x999999,
            6,
        ),
        (
            b"_ZNK7asic_sw7deepsea3pxc3isa19TensorCoreCodecBase9TinyDummyEv",
            c_bpb_va,
            4,
        ),
        (
            b"_ZNK7asic_sw7deepsea3pxc3isa27TensorCoreImmediatesEncoder6EncodeEv",
            enc_pfc_va,
            len(enc_code),
        ),
        (
            b"_ZNK7asic_sw7deepsea3gxc3glc3isa27TensorCoreImmediatesEncoder6EncodeEv",
            enc_glc_va,
            12,
        ),
        (
            b"_ZNK7asic_sw7deepsea3gxc3gfc3isa20SparseCoreDmaEncoder6EncodeEv",
            0x999999,
            16,
        ),
        (
            b"_ZNK7asic_sw7deepsea3vxc3vfc3isa20SparseCoreDmaEncoder6EncodeEv",
            enc_glc_va,
            4,
        ),
    ]
    str_parts = [b"\x00"]
    sym_rows = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
    scur = 1
    for sbytes, sva, ssz in sym_specs:
        sym_rows.append(struct.pack("<IBBHQQ", scur, 0x12, 0, 2, sva, ssz))
        str_parts.append(sbytes + b"\x00")
        scur += len(sbytes) + 1
    str_blob = b"".join(str_parts)
    buf.extend(str_blob)
    str_len = len(str_blob)
    align8()

    sym_off = len(buf)
    sym_blob = b"".join(sym_rows)
    buf.extend(sym_blob)
    sym_len = len(sym_blob)
    align8()

    shoff = len(buf)
    shdrs = [
        struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        struct.pack(
            "<IIQQQQIIQQ", sh_offs[b".shstrtab"], 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0
        ),
        struct.pack(
            "<IIQQQQIIQQ", sh_offs[b".rodata"], 1, 2, base_va + ro_off, ro_off, ro_len, 0, 0, 8, 0
        ),
        struct.pack("<IIQQQQIIQQ", sh_offs[b".text"], 1, 6, tx_va, tx_off, tx_len, 0, 0, 16, 0),
        struct.pack(
            "<IIQQQQIIQQ", sh_offs[b".data.rel.ro"], 1, 3, dr_va, dr_off, dr_len, 0, 0, 8, 0
        ),
        struct.pack(
            "<IIQQQQIIQQ", sh_offs[b"filewrapper_toc"], 1, 3, ft_va, ft_off, ft_len, 0, 0, 8, 0
        ),
        struct.pack(
            "<IIQQQQIIQQ",
            sh_offs[b".rela.dyn"],
            4,
            2,
            base_va + rel_off,
            rel_off,
            rel_len,
            0,
            0,
            8,
            24,
        ),
        struct.pack("<IIQQQQIIQQ", sh_offs[b".strtab"], 3, 0, 0, str_off, str_len, 0, 0, 1, 0),
        struct.pack("<IIQQQQIIQQ", sh_offs[b".symtab"], 2, 0, 0, sym_off, sym_len, 7, 1, 8, 24),
    ]
    buf.extend(b"".join(shdrs))
    ehdr = (
        b"\x7fELF"
        + bytes([2, 1, 1, 0])
        + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(shdrs), 1)
    )
    buf[:64] = ehdr
    return bytes(buf)


def test_filetoc_catalog_and_isa_bitfield_lifter_full_coverage(tmp_path: Path) -> None:
    """Tests `extract_filewrapper_toc_catalog` and `lift_hardware_isa_bitfield_specs` 100% branches.

    Args:
        tmp_path: Temporary directory fixture provided by pytest.
    """
    # 1. All 10 `_classify_filetoc_resource` branches
    expected_cats = [
        (
            "continuation_bootloader_program_tensorcore_glc.binarypb",
            "continuation_bootloader_tensorcore",
        ),
        (
            "continuation_bootloader_program_sparsecore_glc.binarypb",
            "continuation_bootloader_sparsecore",
        ),
        ("ghostlite_chip_configs_default.binarypb", "chip_configs"),
        ("ghostlite_chip_parts.binarypb", "chip_parts"),
        ("current_tpu_runtime_abi.binarypb", "runtime_abi_and_platform_configs"),
        ("architectural_resources.binarypb", "architectural_resources"),
        ("glc_pf_csrs.br", "gcsr_defaults_brotli"),
        ("glc_error_collector_error_sources.br", "error_sources_brotli"),
        ("barna_core_constant_param_pfc.binarypb", "barnacore_and_embedding_configs"),
        ("stepwatch_config.textproto", "templates_and_route_tables"),
    ]
    for fname, cat in expected_cats:
        assert rx._classify_filetoc_resource(fname) == cat

    # 2. All `_find_first_zstd_proto_field` wire branches
    z64 = _zstd_raw_frame(b"\x53" * 64)
    z16 = _zstd_raw_frame(b"\x55" * 16)
    long_filler = b"x" * 140
    nested_z64 = (
        b"\x08\x81\x01"
        + b"\x11"
        + (b"\x00" * 8)
        + b"\x1d"
        + (b"\x00" * 4)
        + _pb_ld(2, long_filler)
        + _pb_ld(8, _pb_ld(3, z64))
    )
    assert rx._find_first_zstd_proto_field(nested_z64) == z64
    assert rx._find_first_zstd_proto_field(b"") is None
    assert rx._find_first_zstd_proto_field(b"\x80") is None
    assert rx._find_first_zstd_proto_field(b"\x80" * 11) is None
    assert rx._find_first_zstd_proto_field(b"\x00") is None
    assert rx._find_first_zstd_proto_field(b"\x0b") is None
    assert rx._find_first_zstd_proto_field(b"\x11abc") is None
    assert rx._find_first_zstd_proto_field(b"\x12\x80") is None
    assert rx._find_first_zstd_proto_field(b"\x12\x20abc") is None

    # 3. `extract_filewrapper_toc_catalog` (no ftoc, malformed ftoc entries, and bootloader Zstd)
    assert rx.extract_filewrapper_toc_catalog(_build_forensics_elf64(include_ftoc=False)) == {
        "entry_count": 0,
        "category_counts": {},
        "entries": [],
    }
    forensics_cat = rx.extract_filewrapper_toc_catalog(_build_forensics_elf64(include_ftoc=True))
    assert forensics_cat["entry_count"] == 1

    synth_elf = _build_isa_and_bootloader_elf(nested_z64, _pb_ld(3, z16))
    synth_elf_p = tmp_path / "synth_isa.so"
    synth_elf_p.write_bytes(synth_elf)
    cat_full = rx.extract_filewrapper_toc_catalog(synth_elf)
    assert cat_full["entry_count"] == 3

    cat_out = tmp_path / "out" / "filetoc_catalog.json"
    assert rx.main(["--export-filetoc-catalog", str(cat_out)]) == 1
    assert rx.main(["--binary", str(synth_elf_p), "--export-filetoc-catalog", str(cat_out)]) == 0
    assert cat_out.is_file()

    # 4. `_classify_deepsea_encoder_symbol` all branches
    assert gl._classify_deepsea_encoder_symbol("unrelated") is None
    assert (
        gl._classify_deepsea_encoder_symbol("_ZNK7asic_sw7deepsea3unk3isa9FooEncoder6EncodeEv")
        is None
    )
    assert gl._classify_deepsea_encoder_symbol(
        "_ZNK7asic_sw7deepsea3pxc25BarnaCoreChannelEncoder6EncodeEv"
    ) == (
        "pfc",
        "barnacore_channel",
        "BarnaCoreChannel",
    )
    assert gl._classify_deepsea_encoder_symbol(
        "_ZNK7asic_sw7deepsea3pxc3isa27BarnaCoreSequencerEncoder6EncodeEv"
    ) == (
        "pfc",
        "barnacore_sequencer",
        "BarnaCoreSequencer",
    )
    assert gl._classify_deepsea_encoder_symbol(
        "_ZNK7asic_sw7deepsea3vxc3isa30SparseCoreTecVectorAlu0Encoder6EncodeEv"
    ) == (
        "vfc",
        "sparsecore_tec",
        "SparseCoreTecVectorAlu0",
    )
    assert gl._classify_deepsea_encoder_symbol(
        "_ZNK7asic_sw7deepsea3glc3isa26SparseCoreTacStreamEncoder6EncodeEv"
    ) == (
        "glc",
        "sparsecore_tac",
        "SparseCoreTacStream",
    )
    assert gl._classify_deepsea_encoder_symbol(
        "_ZNK7asic_sw7deepsea3gfc3isa20SparseCoreDmaEncoder6EncodeEv"
    ) == (
        "gfc",
        "sparsecore_scs",
        "SparseCoreDma",
    )
    assert gl._classify_deepsea_encoder_symbol("_ZNK7asic_sw7deepsea3glc3isaEncoder6EncodeEv") == (
        "glc",
        "tensorcore",
        "BundleSlot",
    )

    # 5. `lift_hardware_isa_bitfield_specs` + `--export-isa-bitfields` CLI
    lifted = gl.lift_hardware_isa_bitfield_specs(synth_elf)
    spec_cnt = lifted["bitfield_spec_count"]
    assert isinstance(spec_cnt, int) and spec_cnt >= 20
    isa_out = tmp_path / "out" / "isa_specs.json"
    assert (
        gl.main(["--binary", str(tmp_path / "missing.so"), "--export-isa-bitfields", str(isa_out)])
        == 1
    )
    assert gl.main(["--binary", str(synth_elf_p), "--export-isa-bitfields", str(isa_out)]) == 0
    assert isa_out.is_file()
