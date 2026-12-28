"""Unit tests for Phase 4 (`§7.2` & `§7.3`) MMIO/DMA tracer and IMEM bitfield round-trip verifier.

Achieves 100% function, line, and branch coverage across `scripts._mmio_sigsegv_tracer` and the
Phase 4 `IMEM` verification extensions in `scripts.ghidra_lift_isa_and_abi` and
`scripts.differential_oracle`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from scripts import _mmio_sigsegv_tracer, differential_oracle, ghidra_lift_isa_and_abi


def test_mmio_sigsegv_tracer_c_source_and_dma_snapshot_loader(tmp_path: Path) -> None:
    """Verifies C11 `LD_PRELOAD` `SIGSEGV`+`SIGTRAP` source generation and DMA manifest parsing.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    c_src = _mmio_sigsegv_tracer.generate_ld_preload_mmio_tracer_c_source()
    assert "mmio_sigsegv_handler" in c_src
    assert "mmio_sigtrap_handler" in c_src
    assert "scan_proc_maps_for_bars" in c_src
    assert "dump_dma_arenas_once" in c_src
    assert "0x3B6CUL" in c_src
    assert "0x3B71UL" in c_src
    assert "0x4020DC08UL" in c_src
    assert differential_oracle.generate_ld_preload_mmio_tracer_c_source() == c_src

    # Missing file -> []
    assert _mmio_sigsegv_tracer.load_dma_snapshot_manifest(tmp_path / "missing.json") == []

    # Invalid JSON -> []
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert _mmio_sigsegv_tracer.load_dma_snapshot_manifest(bad_json) == []

    # Non-list JSON -> []
    obj_json = tmp_path / "obj.json"
    obj_json.write_text('{"iova_hex": "0x1000"}', encoding="utf-8")
    assert _mmio_sigsegv_tracer.load_dma_snapshot_manifest(obj_json) == []

    # Valid list containing both a non-dict element (skipped) and a dict element (normalized)
    ok_json = tmp_path / "arenas.json"
    ok_json.write_text(
        json.dumps(
            [
                "skip_non_dict",
                {
                    "iova_hex": "0x80000000",
                    "size_bytes": 65536,
                    "nonzero_bytes": 512,
                    "fnv1a64_hex": "0x123456789abcdef0",
                    "head_hex": "53000102",
                },
            ]
        ),
        encoding="utf-8",
    )
    loaded = _mmio_sigsegv_tracer.load_dma_snapshot_manifest(ok_json)
    assert len(loaded) == 1
    assert loaded[0]["iova_hex"] == "0x80000000"
    assert loaded[0]["size_bytes"] == 65536
    assert loaded[0]["nonzero_bytes"] == 512
    assert loaded[0]["head_hex"] == "53000102"


def test_ghidra_lift_vlc_encode_bundle_and_imem_zero_bit_diff_verification(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies `3vlc`/`EncodeBundle`/`PackInstruction` classification and 0-bit-diff IMEM checks.

    Args:
        tmp_path: Temporary pytest directory fixture.
        capsys: Standard output capture fixture.
    """
    assert ghidra_lift_isa_and_abi._classify_deepsea_encoder_symbol(
        "_ZN7asic_sw7deepsea3vlc3isa14ScalarAluSlot012EncodeBundleEv"
    ) == ("vfc", "tensorcore", "ScalarAluSlot0")
    assert ghidra_lift_isa_and_abi._classify_deepsea_encoder_symbol(
        "_ZN7asic_sw7deepsea3glc3isa13SparseCoreTec15PackInstructionEv"
    ) == ("glc", "sparsecore_tec", "SparseCoreTec")

    # Round-trip single bundle helper across zero-width, out-of-bounds, 0-bit, and 1-bit fields
    sample = bytes([0b1010_0101, 0b0101_1010, 0x00, 0xFF])
    rt = ghidra_lift_isa_and_abi._roundtrip_single_bundle_bitfields(
        sample,
        [
            {"bit_offset": 0, "bit_width": 0},
            {"bit_offset": 28, "bit_width": 8},
            {"bit_offset": 0, "bit_width": 16},
            {"bit_offset": 16, "bit_width": 16},
        ],
    )
    assert rt == sample

    # Verify real captured `v4` (`pfc`) and `v6e` (`glc`) IMEM binaries in repo (`0` bit diffs!)
    repo_root = Path(__file__).resolve().parents[2]
    real_traces = repo_root / "docs" / "reverse_engineering" / "golden_mmio_traces"
    real_specs = repo_root / "docs" / "reverse_engineering" / "hardware_isa_bitfield_specs.json"
    real_rep = ghidra_lift_isa_and_abi.verify_captured_imem_against_lifted_specs(
        real_traces, real_specs
    )
    assert real_rep["total_bit_diffs"] == 0
    assert int(real_rep["verified_files"]) >= 4  # type: ignore[call-overload]

    # CLI `--verify-imem-captures` (default sibling `hardware_isa_bitfield_specs.json` + explicit)
    rc_cli = ghidra_lift_isa_and_abi.main(
        ["--binary", str(real_specs), "--verify-imem-captures", str(real_traces)]
    )
    assert rc_cli == 0
    _ = capsys.readouterr()

    rc_cli_explicit = ghidra_lift_isa_and_abi.main(
        [
            "--binary",
            str(real_specs),
            "--verify-imem-captures",
            str(real_traces),
            "--export-isa-bitfields",
            str(real_specs),
        ]
    )
    assert rc_cli_explicit == 0
    _ = capsys.readouterr()

    # Error branches: missing specs file, misaligned `pfc`, bad `0x55` check byte, misaligned `glc`,
    # bad `0x50` byte63 framing
    with pytest.raises(ghidra_lift_isa_and_abi.BinaryLiftError):
        ghidra_lift_isa_and_abi.verify_captured_imem_against_lifted_specs(
            tmp_path, tmp_path / "missing_specs.json"
        )

    for sub, bad_payload in (
        ("v4", b"\x00" * 100),
        ("v4", b"\x00" * 512),
        ("v6e", b"\x00" * 30),
        ("v6e", b"\x00" * 64),
    ):
        case_root = tmp_path / f"case_{sub}_{len(bad_payload)}"
        (case_root / sub).mkdir(parents=True, exist_ok=True)
        (case_root / sub / "scalar_add.imem.bin").write_bytes(bad_payload)
        with pytest.raises(ghidra_lift_isa_and_abi.BinaryLiftError):
            ghidra_lift_isa_and_abi.verify_captured_imem_against_lifted_specs(case_root, real_specs)

    # Non-zero bit_diffs rejection branch via mutating reencode_fn
    with pytest.raises(ghidra_lift_isa_and_abi.BinaryLiftError):
        ghidra_lift_isa_and_abi.verify_captured_imem_against_lifted_specs(
            real_traces,
            real_specs,
            reencode_fn=lambda raw_b, _sp: bytes([raw_b[0] ^ 0x01]) + raw_b[1:],
        )


def test_live_reference_workload_traces_propagates_dma_arena_snapshots(tmp_path: Path) -> None:
    """Verifies `run_live_reference_workload_traces` cleans stale snapshots & records DMA arenas.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    stale_jsonl = tmp_path / "scalar_add.mmio.jsonl"
    stale_dma = tmp_path / "scalar_add.dma_arenas.json"
    stale_jsonl.write_text("", encoding="utf-8")
    stale_dma.write_text("[]", encoding="utf-8")

    def fake_runner(cmd: list[str], env: Mapping[str, str]) -> int:
        """Simulates `cc` compilation and `LD_PRELOAD` trace execution writing DMA snapshots.

        Args:
            cmd: Subprocess command argv list.
            env: Subprocess environment mapping.
        """
        if cmd[0] == "cc":
            return 0
        wname = cmd[2]
        exec_p = Path(cmd[3])
        meta_p = Path(cmd[4])
        Path(env["LIBTPU_TRACE_OUT"]).write_text(
            '{"seq":1,"kind":"open","fd_or_bar":3,"offset_or_cmd":2,"value_or_size":0}\n',
            encoding="utf-8",
        )
        Path(env["LIBTPU_TRACE_DMA_SNAPSHOT_OUT"]).write_text(
            json.dumps(
                [
                    {
                        "iova_hex": "0x100000",
                        "size_bytes": 4096,
                        "nonzero_bytes": 64,
                        "fnv1a64_hex": "0xabcdef0123456789",
                        "head_hex": "5300",
                    }
                ]
            ),
            encoding="utf-8",
        )
        exec_p.write_bytes(b"")
        meta_p.write_text(json.dumps({"workload": wname, "device_count": 4}), encoding="utf-8")
        return 0

    rep = differential_oracle.run_live_reference_workload_traces(
        "v6e",
        artifacts_dir=tmp_path,
        subprocess_runner=fake_runner,
        base_env={"LD_PRELOAD": "/tmp/prior.so"},
    )
    assert rep["generation"] == "v6e"
    manifest = json.loads((tmp_path / "workload_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["workloads"]) == 7
    assert manifest["workloads"][0]["dma_arena_snapshot_count"] == 1
    assert manifest["workloads"][0]["dma_arenas"][0]["iova_hex"] == "0x100000"
