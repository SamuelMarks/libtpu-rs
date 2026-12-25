"""Unit tests for Phase 4 (`scripts/emulated_tpu_benchmark_tables.py` & `update_benchmarks.py`).

Achieves 100.00% line, function, and branch coverage across `emulated_tpu_benchmark_tables.py`
and all Section 5.9 ingestion, local-run, rendering, and budget-assertion branches in
`scripts/update_benchmarks.py`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import pytest

from scripts import emulated_tpu_benchmark_tables as etables
from scripts import update_benchmarks as ubench
from scripts.emulated_tpu_benchmark_tables import (
    BEGIN_EMULATED_TPU_CPU_MARKER,
    END_EMULATED_TPU_CPU_MARKER,
    EmulatedTpuCpuSection,
    EmulatedTpuVsCpuRow,
    IsaScalingRow,
    PreQuotaBugCatchRow,
)


def _sample_diff_row(
    name: str,
    category: str = "jax",
    framework: str = "jax",
    dtype: str = "bf16",
    *,
    speedup: float = 20.0,
    max_diff: float = 1.0e-6,
    gflops: float = 1400.0,
    ttft_ms: float = 0.0,
    itl_ms: float = 0.0,
    parity_passed: bool = True,
) -> EmulatedTpuVsCpuRow:
    """Constructs a valid `EmulatedTpuVsCpuRow` fixture.

    Args:
        name: Workload name.
        category: Workload category.
        framework: Framework label.
        dtype: Dtype label.
        speedup: Warm speedup ratio over CPU.
        max_diff: Normalized max abs diff vs `float64` reference.
        gflops: Emulated TPU throughput in GFLOP/s.
        ttft_ms: Optional serving prefill TTFT ms.
        itl_ms: Optional serving decode ITL ms.
        parity_passed: Parity status boolean.
    """
    return {
        "name": name,
        "category": category,
        "framework": framework,
        "dtype": dtype,
        "shape_desc": "1024x1024",
        "virtual_chip_topology": "2,2,1" if "4chip" in name else "1,1,1",
        "host_os_arch": "Darwin arm64",
        "active_simd_isa": "aarch64_neon_bf16",
        "cpu_cold_ms": 20.0,
        "tpu_cold_ms": 9.0,
        "speedup_cold_vs_cpu": 2.22,
        "cpu_warm_median_ms": 20.0,
        "tpu_warm_min_ms": 0.9,
        "tpu_warm_median_ms": 20.0 / speedup,
        "cpu_gflops_per_sec": 450.0,
        "tpu_gflops_per_sec": gflops,
        "cpu_tokens_per_sec": 120.0 if category == "serving" else 0.0,
        "tpu_tokens_per_sec": 950.0 if category == "serving" else 0.0,
        "cpu_ttft_ms": ttft_ms * 2.5 if ttft_ms > 0.0 else 0.0,
        "tpu_ttft_ms": ttft_ms,
        "cpu_itl_ms": itl_ms * 3.0 if itl_ms > 0.0 else 0.0,
        "tpu_itl_ms": itl_ms,
        "speedup_warm_vs_cpu": speedup,
        "max_abs_diff_vs_f64_ref": max_diff,
        "parity_passed": parity_passed,
        "cpu_note": "",
    }


def _build_valid_emulated_section() -> EmulatedTpuCpuSection:
    """Constructs a complete `EmulatedTpuCpuSection` satisfying all Phase 4 budgets."""
    isa_rows: list[IsaScalingRow] = [
        {
            "workload": "gemm_1024_bf16",
            "dtype": "bf16",
            "shape_desc": "1024x1024x1024",
            "simd_isa": "scalar_portable",
            "warm_min_ms": 42.0,
            "warm_median_ms": 43.0,
            "gflops_per_sec": 49.9,
            "speedup_vs_scalar": 1.0,
            "max_abs_diff_vs_scalar": 0.0,
        },
        {
            "workload": "gemm_1024_bf16",
            "dtype": "bf16",
            "shape_desc": "1024x1024x1024",
            "simd_isa": "aarch64_neon_bf16",
            "warm_min_ms": 1.45,
            "warm_median_ms": 1.49,
            "gflops_per_sec": 1441.0,
            "speedup_vs_scalar": 28.86,
            "max_abs_diff_vs_scalar": 0.0,
        },
    ]
    diff_rows: list[EmulatedTpuVsCpuRow] = [
        _sample_diff_row("jax_gemm_1024_bf16", speedup=3.24),
        _sample_diff_row("jax_gemm_2048_bf16", speedup=2.84),
        _sample_diff_row("jax_gemm_2048_fp8_e4m3", dtype="fp8_e4m3", speedup=2.45),
        _sample_diff_row("jax_gemm_1024_f32", dtype="f32", speedup=1.76, max_diff=1.0e-6),
        _sample_diff_row("jax_pallas_mosaic_block_kernel", dtype="f32", speedup=42.9),
        _sample_diff_row("keras3_mixed_bf16_swiglu_mlp", "keras3", "keras3", speedup=2.8),
        _sample_diff_row("jax_shard_map_4chip_3d_megatron_tp", speedup=2.9),
        _sample_diff_row(
            "jax_sparsecore_1m_adagrad_probed", dtype="f32", speedup=210.0, gflops=0.2
        ),
        _sample_diff_row(
            "jax_sparsecore_1m_adagrad_donated", dtype="f32", speedup=14.5, gflops=0.3
        ),
        _sample_diff_row("pytorch_gemm_1024_f32", "pytorch", "pytorch", dtype="f32", speedup=1.58),
        *[_sample_diff_row(f"extra_cat14_{idx}", speedup=12.0) for idx in range(13)],
        _sample_diff_row(
            "serving_prefill_4chip_tp_bf16_fp8",
            "serving",
            "jax",
            "bf16+fp8",
            speedup=2.6,
            ttft_ms=8.5,
        ),
        _sample_diff_row(
            "serving_decode_pallas_paged_kv_bf16",
            "serving",
            "jax",
            "bf16",
            speedup=9.4,
            itl_ms=1.2,
        ),
    ]
    bugs: list[PreQuotaBugCatchRow] = [
        {
            "name": f"catcher_{idx}",
            "category": "cat",
            "passed": True,
            "diagnostic_code": "PJRT_CODE_8",
            "elapsed_ms": 0.4,
            "summary": "caught",
        }
        for idx in range(5)
    ]
    return {
        "recorded_at_utc": "2026-12-22T00:00:00Z",
        "host_os_arch": "Darwin arm64",
        "host_logical_cores": 12,
        "python_version": "3.9.13",
        "libtpu_version": "0.0.54",
        "active_simd_isa": "aarch64_neon_bf16",
        "physical_simd_isa": "aarch64_neon_bf16",
        "unelided_dense_mode": True,
        "iterations": 7,
        "isa_scaling": isa_rows,
        "differential_workloads": diff_rows,
        "bug_catchers": bugs,
    }


def test_parse_render_and_local_run_emulated_tpu_section(tmp_path: Path) -> None:
    """Covers `parse_emulated_tpu_report_file`, `render_emulated_tpu_cpu_section`, and local run.

    Args:
        tmp_path: Pytest temporary directory.
    """
    with pytest.raises(ValueError, match="Failed reading"):
        etables.parse_emulated_tpu_report_file(tmp_path / "missing.json")

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        etables.parse_emulated_tpu_report_file(non_dict)

    empty_key = tmp_path / "empty.json"
    empty_key.write_text('{"isa_scaling": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="isa_scaling"):
        etables.parse_emulated_tpu_report_file(empty_key)

    sec = _build_valid_emulated_section()
    ok_file = tmp_path / "valid_report.json"
    ok_file.write_text(json.dumps(sec), encoding="utf-8")
    parsed = etables.parse_emulated_tpu_report_file(ok_file)
    assert parsed["active_simd_isa"] == "aarch64_neon_bf16"

    md = etables.render_emulated_tpu_cpu_section(parsed)
    assert "Table 5.9A" in md
    assert "Table 5.9B" in md
    assert "Table 5.9C" in md
    assert "Category 1–4 Summary (Geomean)" in md
    assert "5/5 passed" in md

    # Cover `unelided_dense_mode=False` and empty `non_serving` branch in renderer
    serving_only = copy.deepcopy(parsed)
    serving_only["unelided_dense_mode"] = False
    serving_only["differential_workloads"] = [
        r for r in parsed["differential_workloads"] if r["category"] == "serving"
    ]
    md_serv = etables.render_emulated_tpu_cpu_section(serving_only)
    assert "default, recorded" in md_serv
    assert "Category 1–4 Summary" not in md_serv

    # Cover `run_emulated_tpu_local_section` via mocked Phase 3 runners
    with (
        mock.patch(
            "scripts.virtual_tpu_cpu_benchmarks.run_isa_scaling_suite",
            return_value=sec["isa_scaling"],
        ),
        mock.patch(
            "scripts.virtual_tpu_cpu_benchmarks.run_differential_suite",
            return_value=sec["differential_workloads"],
        ),
        mock.patch(
            "scripts.virtual_tpu_cpu_benchmarks.run_pre_quota_bug_catchers",
            return_value=sec["bug_catchers"],
        ),
    ):
        local_sec = etables.run_emulated_tpu_local_section(iterations=3, quick=True)
    assert local_sec["iterations"] == 3
    etables.assert_emulated_tpu_cpu_budgets(local_sec)


def test_assert_emulated_tpu_cpu_budgets_all_failure_branches() -> None:
    """Covers every regression budget guard inside `assert_emulated_tpu_cpu_budgets`."""
    base = _build_valid_emulated_section()
    etables.assert_emulated_tpu_cpu_budgets(base)

    # 0. `unelided_dense_mode` False
    s0 = copy.deepcopy(base)
    s0["unelided_dense_mode"] = False
    with pytest.raises(ValueError, match="un-elided"):
        etables.assert_emulated_tpu_cpu_budgets(s0)

    # 1a. SIMD speedup < 8.0x
    s1 = copy.deepcopy(base)
    s1["isa_scaling"][1]["speedup_vs_scalar"] = 4.0
    with pytest.raises(ValueError, match="gemm_1024_bf16"):
        etables.assert_emulated_tpu_cpu_budgets(s1)

    # 1b. SIMD max_abs_diff_vs_scalar > 1e-5
    s1b = copy.deepcopy(base)
    s1b["isa_scaling"][1]["max_abs_diff_vs_scalar"] = 1.0e-3
    with pytest.raises(ValueError, match="max_abs_diff_vs_scalar"):
        etables.assert_emulated_tpu_cpu_budgets(s1b)

    # 2. Dense JAX BF16/FP8 speedup < 1.5x
    s2 = copy.deepcopy(base)
    s2["differential_workloads"][0]["speedup_warm_vs_cpu"] = 1.1
    with pytest.raises(ValueError, match="jax_gemm_1024_bf16"):
        etables.assert_emulated_tpu_cpu_budgets(s2)

    # 3. Pallas Mosaic speedup < 15.0x
    s3 = copy.deepcopy(base)
    for r in s3["differential_workloads"]:
        if r["name"] == "jax_pallas_mosaic_block_kernel":
            r["speedup_warm_vs_cpu"] = 5.0
    with pytest.raises(ValueError, match="jax_pallas_mosaic_block_kernel"):
        etables.assert_emulated_tpu_cpu_budgets(s3)

    # 4. Keras 3 / 4-chip 3D Megatron TP speedup < 1.5x
    s4 = copy.deepcopy(base)
    for r in s4["differential_workloads"]:
        if r["name"] == "keras3_mixed_bf16_swiglu_mlp":
            r["speedup_warm_vs_cpu"] = 1.2
    with pytest.raises(ValueError, match="keras3_mixed_bf16_swiglu_mlp"):
        etables.assert_emulated_tpu_cpu_budgets(s4)

    # 5. SparseCore 1M speedup < 8.0x
    s5 = copy.deepcopy(base)
    for r in s5["differential_workloads"]:
        if r["name"] == "jax_sparsecore_1m_adagrad_donated":
            r["speedup_warm_vs_cpu"] = 3.0
            r["tpu_warm_median_ms"] = 2.5
    with pytest.raises(ValueError, match="jax_sparsecore_1m_adagrad_donated"):
        etables.assert_emulated_tpu_cpu_budgets(s5)

    s5b = copy.deepcopy(base)
    for r in s5b["differential_workloads"]:
        if r["name"] == "jax_sparsecore_1m_adagrad_probed":
            r["speedup_warm_vs_cpu"] = 3.0
    with pytest.raises(ValueError, match="jax_sparsecore_1m_adagrad_probed"):
        etables.assert_emulated_tpu_cpu_budgets(s5b)

    # 5c. < 25 differential workloads, per-row warm speedup < 1.15x, and geomean < 7.50x
    s5_short = copy.deepcopy(base)
    s5_short["differential_workloads"] = s5_short["differential_workloads"][:20]
    with pytest.raises(ValueError, match="requires >= 25 workloads"):
        etables.assert_emulated_tpu_cpu_budgets(s5_short)

    s5_row_loss = copy.deepcopy(base)
    for r in s5_row_loss["differential_workloads"]:
        if r["name"] == "pytorch_gemm_1024_f32":
            r["speedup_warm_vs_cpu"] = 1.05
    with pytest.raises(ValueError, match="warm speedup regressions"):
        etables.assert_emulated_tpu_cpu_budgets(s5_row_loss)

    s5_low_geo = copy.deepcopy(base)
    for r in s5_low_geo["differential_workloads"]:
        if r["name"].startswith("extra_cat14_") or r["name"] == "pytorch_gemm_1024_f32":
            r["speedup_warm_vs_cpu"] = 1.20
    with pytest.raises(ValueError, match="Category 1-4 warm geomean"):
        etables.assert_emulated_tpu_cpu_budgets(s5_low_geo)

    # 6. Numerical parity failure
    s6 = copy.deepcopy(base)
    for r in s6["differential_workloads"]:
        if r["name"] == "jax_gemm_1024_f32":
            r["max_abs_diff_vs_f64_ref"] = 1.0e-3
    with pytest.raises(ValueError, match="failed numerical parity"):
        etables.assert_emulated_tpu_cpu_budgets(s6)

    # 7. Bug-catcher failure, missing diagnostic code on `*_catch`, & multi-OS profile failure
    s7 = copy.deepcopy(base)
    s7["bug_catchers"][0]["passed"] = False
    with pytest.raises(ValueError, match="bug-detection suite failed"):
        etables.assert_emulated_tpu_cpu_budgets(s7)

    s7_real = copy.deepcopy(base)
    real_codes = (
        "PJRT_CODE_8",
        "PJRT_CODE_3",
        "PJRT_CODE_11",
        "PJRT_CODE_9",
        "VPU_BF16_FP8_FTZ_VERIFIED",
    )
    for idx, code_str in enumerate(real_codes):
        s7_real["bug_catchers"][idx]["name"] = f"real_{idx}_catch"
        s7_real["bug_catchers"][idx]["diagnostic_code"] = code_str
    etables.assert_emulated_tpu_cpu_budgets(s7_real)

    s7_missing_code = copy.deepcopy(s7_real)
    s7_missing_code["bug_catchers"][4]["diagnostic_code"] = "PJRT_CODE_8"
    with pytest.raises(ValueError, match="missing diagnostic codes"):
        etables.assert_emulated_tpu_cpu_budgets(s7_missing_code)

    s7_bad_hp = copy.deepcopy(s7_real)
    hp_bad = etables.summarize_emulated_host_profile(s7_bad_hp)
    hp_bad["bug_catchers_passed"] = 4
    s7_bad_hp["host_profiles"] = {"Windows x86_64": hp_bad}
    with pytest.raises(ValueError, match="Windows x86_64"):
        etables.assert_emulated_tpu_cpu_budgets(s7_bad_hp)


def test_multi_host_arch_section_5_9_merge_and_render(tmp_path: Path) -> None:
    """Covers 4-OS multi-architecture merging (`Darwin`, `Linux arm64/x86_64`, `Windows x86_64`).

    Args:
        tmp_path: Pytest temporary directory.
    """
    darwin = _build_valid_emulated_section()
    merged = etables.merge_emulated_tpu_host_report(None, darwin)
    assert "Darwin arm64" in merged.get("host_profiles", {})

    for arch_str, isa_str in (
        ("Linux aarch64", "aarch64_neon_bf16"),
        ("Linux x86_64", "x86_amx_bf16"),
        ("Windows x86_64", "x86_avx2_fma"),
        ("FreeBSD riscv64", "scalar_portable"),
    ):
        other = copy.deepcopy(darwin)
        other["host_os_arch"] = arch_str
        other["active_simd_isa"] = isa_str
        other["physical_simd_isa"] = isa_str
        merged = etables.merge_emulated_tpu_host_report(merged, other)

    # Primary host remains `Darwin arm64`, while all 5 OS profiles are retained & rendered
    assert merged["host_os_arch"] == "Darwin arm64"
    assert len(merged.get("host_profiles", {})) == 5

    # Cover `incoming` carrying pre-populated `host_profiles`, empty `host_os_arch`, & round-trip
    merged = etables.merge_emulated_tpu_host_report(None, merged)
    blank_arch = copy.deepcopy(darwin)
    blank_arch["host_os_arch"] = ""
    existing_blank = copy.deepcopy(darwin)
    existing_blank["host_os_arch"] = ""
    merged_blank = etables.merge_emulated_tpu_host_report(existing_blank, blank_arch)
    assert merged_blank["host_os_arch"] == ""

    rep_file = tmp_path / "multi_os.json"
    rep_file.write_text(json.dumps(merged), encoding="utf-8")
    reparsed = etables.parse_emulated_tpu_report_file(rep_file)
    assert "Windows x86_64" in reparsed.get("host_profiles", {})

    rendered = etables.render_emulated_tpu_cpu_section(reparsed)
    assert "Table 5.9D" in rendered
    for expected_arch in (
        "Darwin arm64",
        "Linux aarch64",
        "Linux x86_64",
        "Windows x86_64",
        "FreeBSD riscv64",
    ):
        assert expected_arch in rendered
    etables.assert_emulated_tpu_cpu_budgets(reparsed)


def test_update_benchmarks_integration_with_section_5_9(tmp_path: Path) -> None:
    """Covers `update_benchmarks.py` Section 5.9 ingestion, rendering, copy, and budget hooks.

    Args:
        tmp_path: Pytest temporary directory.
    """
    real_md = (Path(__file__).resolve().parents[2] / "BENCHMARKS.md").read_text(encoding="utf-8")
    insert_block = (
        f"\n### 5.9 Emulated TPU on CPU\n\n"
        f"{BEGIN_EMULATED_TPU_CPU_MARKER}\nplaceholder\n{END_EMULATED_TPU_CPU_MARKER}\n\n"
    )
    patched_md = real_md.replace(ubench.BEGIN_JSON_MARKER, insert_block + ubench.BEGIN_JSON_MARKER)
    md_file = tmp_path / "BENCHMARKS.md"
    md_file.write_text(patched_md, encoding="utf-8")

    sec = _build_valid_emulated_section()
    rep_path = tmp_path / "emulated_rep.json"
    rep_path.write_text(json.dumps(sec), encoding="utf-8")

    assert (
        ubench.main(
            [
                f"--benchmarks-md={md_file}",
                f"--ingest-emulated-tpu-report={rep_path}",
                "--assert-budgets",
            ]
        )
        == 0
    )
    assert ubench.main([f"--benchmarks-md={md_file}", "--check", "--assert-budgets"]) == 0
    rendered_text = md_file.read_text(encoding="utf-8")
    assert "Table 5.9A" in rendered_text

    # Cover `_copy_optional_manifest_sections` preserving `emulated_tpu_cpu`
    loaded_manifest = ubench.extract_embedded_manifest(rendered_text)
    bare_target: ubench.BenchmarkManifest = {
        "schema_version": loaded_manifest["schema_version"],
        "artifact_footprints": loaded_manifest["artifact_footprints"],
        "cloud_tpu_differential": loaded_manifest["cloud_tpu_differential"],
        "local_microbenchmarks": loaded_manifest["local_microbenchmarks"],
    }
    copied = ubench._copy_optional_manifest_sections(loaded_manifest, bare_target)
    assert "emulated_tpu_cpu" in copied

    # Cover invalid `--ingest-emulated-tpu-report` -> exit code `1`
    assert (
        ubench.main(
            [
                f"--benchmarks-md={md_file}",
                f"--ingest-emulated-tpu-report={tmp_path / 'bad.json'}",
            ]
        )
        == 1
    )

    # Cover `--run-emulated-tpu-local` CLI branch and failing budget assertion
    bad_sec = copy.deepcopy(sec)
    bad_sec["unelided_dense_mode"] = False
    with mock.patch(
        "scripts.update_benchmarks.run_emulated_tpu_local_section",
        return_value=bad_sec,
    ):
        assert (
            ubench.main(
                [
                    f"--benchmarks-md={md_file}",
                    "--run-emulated-tpu-local",
                    "--assert-budgets",
                ]
            )
            == 1
        )
