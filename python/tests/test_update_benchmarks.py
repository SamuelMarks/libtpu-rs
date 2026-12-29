"""Exhaustive unit and branch-coverage tests for `scripts/update_benchmarks.py`."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import _benchmark_integrity as bi
from scripts import update_benchmarks as ub

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_MD = REPO_ROOT / "BENCHMARKS.md"


class _FakeBuffer:
    """In-memory stub implementing `BenchBufferHandle`."""

    def __init__(self) -> None:
        """Initializes closed state tracker."""
        self.closed = False

    def close(self) -> None:
        """Marks buffer as closed."""
        self.closed = True


class _FakeExecutable:
    """In-memory stub implementing `BenchExecutableHandle`."""

    def __init__(self, slow_f32_256: bool = False) -> None:
        """Initializes execution counter and closed flag.

        Args:
            slow_f32_256: Adds a 50-us delay so synthetic `bf16` exceeds `f32` at `256x256`.
        """
        self.calls = 0
        self.closed = False
        self._slow_f32_256 = slow_f32_256

    def execute(
        self,
        device_id: int,
        inputs: Sequence[ub.BenchBufferHandle],
    ) -> ub.BenchBufferHandle:
        """Records a synthetic execution and returns a fresh `_FakeBuffer`.

        Args:
            device_id: Target logical device index.
            inputs: Sequence of input buffer handles.

        Returns:
            Fresh `_FakeBuffer` instance.
        """
        assert device_id == 0
        assert len(inputs) >= 1
        if self._slow_f32_256:
            time.sleep(0.00005)
        self.calls += 1
        return _FakeBuffer()

    def close(self) -> None:
        """Marks executable as closed."""
        self.closed = True


class _FakeClient:
    """In-memory stub implementing `LocalBenchClient`."""

    def __init__(self) -> None:
        """Initializes client state trackers."""
        self.closed = False
        self.compiled_count = 0

    def allocate_raw_buffer(
        self,
        device_ordinal: int,
        dtype_code: int,
        dims: Sequence[int],
        payload: bytes,
    ) -> ub.BenchBufferHandle:
        """Validates raw buffer arguments and returns a `_FakeBuffer`.

        Args:
            device_ordinal: Target logical device index.
            dtype_code: OpenXLA element-type code.
            dims: Logical tensor dimensions.
            payload: Raw host byte slice.

        Returns:
            Fresh `_FakeBuffer` instance.
        """
        assert device_ordinal == 0
        assert dtype_code in (11, 13)
        assert len(dims) >= 1
        assert len(payload) > 0
        return _FakeBuffer()

    def compile_mlir(self, mlir_source: str) -> ub.BenchExecutableHandle:
        """Validates `mlir_source` and returns a `_FakeExecutable`.

        Args:
            mlir_source: Textual StableHLO MLIR module string.

        Returns:
            Fresh `_FakeExecutable` instance.
        """
        assert "func.func" in mlir_source
        self.compiled_count += 1
        return _FakeExecutable(slow_f32_256="@mm256_f32" in mlir_source)

    def close(self) -> None:
        """Marks client as closed."""
        self.closed = True


def _sample_manifest() -> ub.BenchmarkManifest:
    """Constructs a minimal valid `BenchmarkManifest` covering faster and slower workloads.

    Returns:
        Populated `BenchmarkManifest` fixture.
    """
    return {
        "schema_version": "1.0.0",
        "artifact_footprints": ub.build_default_artifact_footprints(),
        "cloud_tpu_differential": {
            "hardware": "Google Cloud TPU (4x TPU v4, PCIe 0x1ae0:0x005e)",
            "jax_version": "0.6.2",
            "rounds": 2,
            "total_workloads": 2,
            "passed_workloads": 2,
            "og_accel_vmas": 32,
            "rs_accel_vmas": 8,
            "comparisons": [
                {
                    "name": "scalar_0d_add_sin",
                    "category": "arithmetic",
                    "status": "PASS",
                    "og_duration_ms": 100.0,
                    "rs_duration_ms": 25.0,
                    "max_abs_diff": 0.0,
                },
                {
                    "name": "prng_randint_i32",
                    "category": "prng_bitwise",
                    "status": "PASS",
                    "og_duration_ms": 300.0,
                    "rs_duration_ms": 900.0,
                    "max_abs_diff": 1.0e-6,
                },
            ],
            "warm_gemm": [
                {
                    "dtype": "bf16",
                    "shape": "256x256",
                    "best_ms": 3.054,
                    "median_ms": 3.109,
                    "budget_ms": 5.0,
                    "gflops": 10.99,
                }
            ],
        },
        "local_microbenchmarks": {
            "host_platform": "Darwin arm64",
            "python_version": "3.12.0",
            "recorded_at_utc": "2026-12-07T00:00:00Z",
            "iterations": 2,
            "rows": [
                {
                    "name": "matmul_64x64_f32",
                    "dtype": "f32",
                    "shape_desc": "64x64 x 64x64",
                    "flops": 524288,
                    "compile_ms": 0.20,
                    "warm_min_ms": 0.12,
                    "warm_median_ms": 0.14,
                    "gflops": 3.74,
                }
            ],
        },
    }


def _skeleton_markdown(manifest: ub.BenchmarkManifest) -> str:
    """Builds a minimal `BENCHMARKS.md` document containing all required section markers.

    Args:
        manifest: Initial `BenchmarkManifest` embedded inside the JSON section.

    Returns:
        Markdown document string ready for `update_benchmarks_markdown`.
    """
    return "\n\n".join(
        [
            "# Test Benchmarks",
            ub.BEGIN_ARTIFACT_MARKER,
            ub.END_ARTIFACT_MARKER,
            ub.BEGIN_CATEGORY_MARKER,
            ub.END_CATEGORY_MARKER,
            ub.BEGIN_MICROBENCH_MARKER,
            ub.END_MICROBENCH_MARKER,
            ub.BEGIN_WORKLOAD_MARKER,
            ub.END_WORKLOAD_MARKER,
            ub.BEGIN_JSON_MARKER,
            ub.render_embedded_json_block(manifest),
            ub.END_JSON_MARKER,
        ]
    )


def test_checked_in_benchmarks_md_is_in_sync() -> None:
    """Verifies the repository's root `BENCHMARKS.md` passes `--check` and `--assert-budgets`."""
    assert BENCHMARKS_MD.is_file()
    rc = ub.main(["--benchmarks-md", str(BENCHMARKS_MD), "--check", "--assert-budgets"])
    assert rc == 0


def test_marker_and_manifest_validation_errors() -> None:
    """Exercises all validation error branches in marker replacement and JSON extraction."""
    with pytest.raises(ub.BenchmarkUpdateError, match="Missing or out-of-order markers"):
        ub._replace_between_markers("no markers here", "<!-- A -->", "<!-- B -->", "body")

    with pytest.raises(ub.BenchmarkUpdateError, match="Embedded JSON markers not found"):
        ub.extract_embedded_manifest("# No JSON section")

    no_fence = f"{ub.BEGIN_JSON_MARKER}\nplain text\n{ub.END_JSON_MARKER}"
    with pytest.raises(ub.BenchmarkUpdateError, match="Missing ```json"):
        ub.extract_embedded_manifest(no_fence)

    bad_json = f"{ub.BEGIN_JSON_MARKER}\n```json\n{{not valid json}}\n```\n{ub.END_JSON_MARKER}"
    with pytest.raises(ub.BenchmarkUpdateError, match="Invalid embedded JSON"):
        ub.extract_embedded_manifest(bad_json)

    missing_keys = f'{ub.BEGIN_JSON_MARKER}\n```json\n{{"only": 1}}\n```\n{ub.END_JSON_MARKER}'
    with pytest.raises(ub.BenchmarkUpdateError, match="missing required top-level keys"):
        ub.extract_embedded_manifest(missing_keys)


def test_parse_warm_gemm_log_and_ingest_diff_report_branches(tmp_path: Path) -> None:
    """Covers `parse_warm_gemm_log` and all optional branches of `ingest_cloud_tpu_diff_report`.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert ub.parse_warm_gemm_log("") == []
    log_text = (
        "unrelated header line\n"
        "f32 256x256: best=3.212ms (budget=5.0ms) samples=[3.69, 3.274, 3.212]\n"
        "bf16 1024x1024: best=28.366ms (budget=60.0ms) samples=[30.033, 28.366]\n"
    )
    parsed_warm = ub.parse_warm_gemm_log(log_text)
    assert len(parsed_warm) == 2
    assert parsed_warm[0]["dtype"] == "f32"
    assert parsed_warm[1]["shape"] == "1024x1024"

    base = _sample_manifest()
    missing_report = tmp_path / "does_not_exist.json"
    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading diff report"):
        ub.ingest_cloud_tpu_diff_report(base, missing_report)

    empty_report = tmp_path / "empty_report.json"
    empty_report.write_text(json.dumps({"comparisons": []}), encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no workload comparisons"):
        ub.ingest_cloud_tpu_diff_report(base, empty_report)

    minimal_report = tmp_path / "minimal_report.json"
    minimal_report.write_text(
        json.dumps(
            {
                "official_passes": [],
                "rs_passes": [{"device_kinds": []}],
                "comparisons": [
                    {
                        "name": "op_a",
                        "category": "math",
                        "status": "PASS",
                        "og_duration_ms": 50.0,
                        "rs_duration_ms": 20.0,
                        "max_abs_diff": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    empty_warm_file = tmp_path / "empty_warm.log"
    empty_warm_file.write_text("no gemm lines\n", encoding="utf-8")
    empty_artifacts = tmp_path / "empty_artifacts"
    empty_artifacts.mkdir()

    updated_min = ub.ingest_cloud_tpu_diff_report(
        base,
        minimal_report,
        warm_log_path=empty_warm_file,
        artifacts_dir=empty_artifacts,
    )
    assert updated_min["cloud_tpu_differential"]["total_workloads"] == 1
    assert len(updated_min["cloud_tpu_differential"]["warm_gemm"]) == 1

    full_report = tmp_path / "full_report.json"
    full_report.write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 1,
                "passed_workloads": 1,
                "official_passes": [
                    {
                        "jax_version": "0.6.2",
                        "device_count": 4,
                        "device_kinds": ["TPU v4"],
                        "maps": {"accel_mapping_count": 32},
                    }
                ],
                "rs_passes": [
                    {
                        "jax_version": "0.6.2",
                        "device_count": 4,
                        "device_kinds": ["TPU v4"],
                        "maps": {"accel_mapping_count": 8},
                    }
                ],
                "comparisons": [
                    {
                        "name": "op_b",
                        "category": "linalg_nn",
                        "status": "PASS",
                        "og_duration_ms": 120.0,
                        "rs_duration_ms": 40.0,
                        "max_abs_diff": 1.0e-5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    warm_file = tmp_path / "warm.log"
    warm_file.write_text(log_text, encoding="utf-8")
    populated_artifacts = tmp_path / "artifacts"
    populated_artifacts.mkdir()
    (populated_artifacts / "libtpu.so").write_bytes(b"x" * 1024)
    (populated_artifacts / "libtpu-0.0.55-cp39-abi3-linux_x86_64.whl").write_bytes(b"w" * 512)

    updated_full = ub.ingest_cloud_tpu_diff_report(
        base,
        full_report,
        warm_log_path=warm_file,
        artifacts_dir=populated_artifacts,
    )
    assert len(updated_full["cloud_tpu_differential"]["warm_gemm"]) == 2
    assert "1,024 B" in updated_full["artifact_footprints"][0]["rs_display"]
    assert "512 B" in updated_full["artifact_footprints"][2]["rs_display"]


def test_local_microbenchmarks_and_default_tpu_client_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers `run_local_microbenchmarks` (both warmup=0 and warmup=1) and `_DefaultTpuBenchClient`.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    ticks = iter(float(i) * 0.002 for i in range(1, 500))
    sec_no_warmup = ub.run_local_microbenchmarks(
        iterations=2,
        warmup=0,
        client_factory=_FakeClient,
        clock=lambda: next(ticks),
    )
    assert len(sec_no_warmup["rows"]) == len(ub.LOCAL_MICROBENCH_SPECS)

    monkeypatch.setattr(ub, "_DefaultTpuBenchClient", _FakeClient)
    sec_default_factory = ub.run_local_microbenchmarks(
        iterations=1,
        warmup=1,
        client_factory=None,
        clock=lambda: next(ticks),
    )
    assert sec_default_factory["iterations"] == 1
    assert len(sec_default_factory["rows"]) == len(ub.LOCAL_MICROBENCH_SPECS)


def test_real_default_tpu_bench_client_adapter_smoke() -> None:
    """Exercises `_DefaultTpuBenchClient` directly against the live `libtpu.TpuClient` binding."""
    adapter = ub._DefaultTpuBenchClient()
    try:
        payload = b"\x00\x00\x80\x3f" * 4
        buf = adapter.allocate_raw_buffer(0, 11, (4,), payload)
        try:
            exe = adapter.compile_mlir(
                "module @m {\n"
                "  func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n"
                "    %0 = stablehlo.add %x, %x : tensor<4xf32>\n"
                "    return %0 : tensor<4xf32>\n"
                "  }\n"
                "}\n"
            )
            try:
                out = exe.execute(0, [buf])
                out.close()
            finally:
                exe.close()
        finally:
            buf.close()
    finally:
        adapter.close()


def test_cli_main_and_dunder_main_entrypoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises `main` (`--check`, `--run-local`, `--ingest-diff-report`, errors) and `__main__`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert ub.main(["--benchmarks-md", str(tmp_path / "missing.md")]) == 1

    broken_md = tmp_path / "broken.md"
    broken_md.write_text("# Broken without markers\n", encoding="utf-8")
    assert ub.main(["--benchmarks-md", str(broken_md)]) == 1

    manifest = _sample_manifest()
    md_file = tmp_path / "BENCHMARKS.md"
    md_file.write_text(_skeleton_markdown(manifest), encoding="utf-8")

    # Initially tables are empty between markers -> --check fails with exit code 1
    assert ub.main(["--benchmarks-md", str(md_file), "--check"]) == 1

    # Render in-place -> --check now succeeds with exit code 0
    assert ub.main(["--benchmarks-md", str(md_file)]) == 0
    assert ub.main(["--benchmarks-md", str(md_file), "--check"]) == 0

    # Ingest diff report + run-local via CLI
    rep_file = tmp_path / "diff.json"
    rep_file.write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 1,
                "passed_workloads": 1,
                "comparisons": [
                    {
                        "name": "w1",
                        "category": "arithmetic",
                        "status": "PASS",
                        "og_duration_ms": 40.0,
                        "rs_duration_ms": 10.0,
                        "max_abs_diff": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        ub.main(
            [
                "--benchmarks-md",
                str(md_file),
                "--ingest-diff-report",
                str(rep_file),
                "--run-local",
                "--iterations",
                "1",
            ],
            client_factory=_FakeClient,
        )
        == 0
    )
    assert ub.main(["--benchmarks-md", str(md_file), "--check"]) == 0

    # Exercise `if __name__ == "__main__":` via runpy
    monkeypatch.setattr(
        sys,
        "argv",
        ["update_benchmarks.py", "--benchmarks-md", str(md_file), "--check"],
    )
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(Path(ub.__file__).resolve()), run_name="__main__")
    assert exc_info.value.code == 0


def test_verify_local_microbenchmark_budgets_pass_and_fail(tmp_path: Path) -> None:
    """Verifies `verify_local_microbenchmark_budgets` and `--assert-local-budgets` branches.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    fast_manifest = _sample_manifest()
    fast_manifest["local_microbenchmarks"]["rows"].append(
        {
            "name": "reduce_sum_1024x1024_f32",
            "dtype": "f32",
            "shape_desc": "1024x1024 -> 1024",
            "flops": 1048576,
            "compile_ms": 0.25,
            "warm_min_ms": 0.12,
            "warm_median_ms": 0.15,
            "gflops": 6.99,
        }
    )
    ub.verify_local_microbenchmark_budgets(fast_manifest)

    slow_manifest = _sample_manifest()
    slow_manifest["local_microbenchmarks"]["rows"].append(
        {
            "name": "reduce_sum_1024x1024_f32",
            "dtype": "f32",
            "shape_desc": "1024x1024 -> 1024",
            "flops": 1048576,
            "compile_ms": 0.45,
            "warm_min_ms": 1.20,
            "warm_median_ms": 1.25,
            "gflops": 0.84,
        }
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="exceeded budget"):
        ub.verify_local_microbenchmark_budgets(slow_manifest)

    slow_md = tmp_path / "SLOW_BENCHMARKS.md"
    slow_md.write_text(
        ub.update_benchmarks_markdown(_skeleton_markdown(slow_manifest), slow_manifest),
        encoding="utf-8",
    )
    assert ub.main(["--benchmarks-md", str(slow_md), "--assert-local-budgets"]) == 1

    fast_md = tmp_path / "FAST_BENCHMARKS.md"
    fast_md.write_text(
        ub.update_benchmarks_markdown(_skeleton_markdown(fast_manifest), fast_manifest),
        encoding="utf-8",
    )
    from unittest.mock import patch

    with patch.object(
        ub,
        "run_local_microbenchmarks",
        return_value=fast_manifest["local_microbenchmarks"],
    ):
        assert (
            ub.main(
                [
                    "--benchmarks-md",
                    str(fast_md),
                    "--run-local",
                    "--iterations",
                    "1",
                ]
            )
            == 0
        )


def test_verify_all_benchmark_budgets_and_warm_workload_rendering(tmp_path: Path) -> None:
    """Covers every branch of `verify_all_benchmark_budgets` and cold+warm workload rendering.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    valid = _sample_manifest()
    ub.verify_all_benchmark_budgets(valid)

    # Hardware string without '(Nx TPU' prefix falls back to 4 chips (max 8 VMAs)
    fallback_hw = _sample_manifest()
    fallback_hw["cloud_tpu_differential"]["hardware"] = "Google Cloud TPU Custom Pod"
    ub.verify_all_benchmark_budgets(fallback_hw)

    # Missing footprint row
    missing_row = _sample_manifest()
    missing_row["artifact_footprints"] = []
    with pytest.raises(ub.BenchmarkUpdateError, match="Missing 'Python Wheel' row"):
        ub.verify_all_benchmark_budgets(missing_row)

    # Unparseable byte count
    bad_bytes = _sample_manifest()
    bad_bytes["artifact_footprints"][2]["rs_display"] = "19.85 MiB without byte parens"
    with pytest.raises(ub.BenchmarkUpdateError, match="Could not parse byte size"):
        ub.verify_all_benchmark_budgets(bad_bytes)

    # Wheel > 18.0 MiB
    big_wheel = _sample_manifest()
    big_wheel["artifact_footprints"] = ub.build_default_artifact_footprints(
        linux_whl_bytes=20_500_000
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="wheel size"):
        ub.verify_all_benchmark_budgets(big_wheel)

    # Linux libtpu.so > 19.0 MiB & Stripped shared library > 19.0 MiB
    big_linux_so = _sample_manifest()
    big_linux_so["artifact_footprints"] = ub.build_default_artifact_footprints(
        linux_so_bytes=20_500_000
    )
    with pytest.raises(ub.BenchmarkUpdateError, match=r"Stripped Linux libtpu\.so size"):
        ub.verify_all_benchmark_budgets(big_linux_so)

    big_stripped = _sample_manifest()
    big_stripped["artifact_footprints"][1]["rs_display"] = "15.00 MiB (15,728,640 B)"
    with pytest.raises(ub.BenchmarkUpdateError, match="Stripped shared library size"):
        ub.verify_all_benchmark_budgets(big_stripped)

    # Mapped kernel BAR VMAs > 2 per chip (and <= 0)
    too_many_vmas = _sample_manifest()
    too_many_vmas["cloud_tpu_differential"]["rs_accel_vmas"] = 9
    with pytest.raises(ub.BenchmarkUpdateError, match="Mapped kernel BAR VMAs"):
        ub.verify_all_benchmark_budgets(too_many_vmas)

    zero_vmas = _sample_manifest()
    zero_vmas["cloud_tpu_differential"]["rs_accel_vmas"] = 0
    with pytest.raises(ub.BenchmarkUpdateError, match="Mapped kernel BAR VMAs"):
        ub.verify_all_benchmark_budgets(zero_vmas)

    # Unparseable AOT corpus display
    bad_aot_fmt = _sample_manifest()
    bad_aot_fmt["artifact_footprints"][4]["rs_display"] = "257 B (no ratio token)"
    with pytest.raises(ub.BenchmarkUpdateError, match="Could not parse AOT corpus pass rate"):
        ub.verify_all_benchmark_budgets(bad_aot_fmt)

    # AOT corpus < 100% pass rate, < 80 cases, or missing v7x
    partial_aot = _sample_manifest()
    partial_aot["artifact_footprints"][4]["rs_display"] = "257 B (79/80 corpus across `v2`-`v7x`)"
    with pytest.raises(ub.BenchmarkUpdateError, match="AOT PJRT_Executable_Serialize corpus"):
        ub.verify_all_benchmark_budgets(partial_aot)

    small_aot = _sample_manifest()
    small_aot["artifact_footprints"][4]["rs_display"] = "257 B (72/72 corpus across `v2`-`v7x`)"
    with pytest.raises(ub.BenchmarkUpdateError, match="AOT PJRT_Executable_Serialize corpus"):
        ub.verify_all_benchmark_budgets(small_aot)

    no_v7x_aot = _sample_manifest()
    no_v7x_aot["artifact_footprints"][4]["rs_display"] = "257 B (80/80 corpus across `v2`-`v6e`)"
    with pytest.raises(ub.BenchmarkUpdateError, match="AOT PJRT_Executable_Serialize corpus"):
        ub.verify_all_benchmark_budgets(no_v7x_aot)

    oversized_aot = _sample_manifest()
    oversized_aot["artifact_footprints"][4]["rs_display"] = "350 B (80/80 corpus across `v2`-`v7x`)"
    with pytest.raises(ub.BenchmarkUpdateError, match="AOT PJRT_Executable_Serialize corpus"):
        ub.verify_all_benchmark_budgets(oversized_aot)

    nobytes_aot = _sample_manifest()
    nobytes_aot["artifact_footprints"][4]["rs_display"] = "compact (80/80 corpus across `v2`-`v7x`)"
    with pytest.raises(ub.BenchmarkUpdateError, match="AOT PJRT_Executable_Serialize corpus"):
        ub.verify_all_benchmark_budgets(nobytes_aot)

    # Empty local microbenchmarks, cold compile median > 0.50 ms, & single compile > 1.0 ms
    empty_local = _sample_manifest()
    empty_local["local_microbenchmarks"]["rows"] = []
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no workload rows"):
        ub.verify_all_benchmark_budgets(empty_local)

    slow_compile = _sample_manifest()
    slow_compile["local_microbenchmarks"]["rows"][0]["compile_ms"] = 0.40
    with pytest.raises(ub.BenchmarkUpdateError, match="cold PJRT_Client_Compile median latency"):
        ub.verify_all_benchmark_budgets(slow_compile)

    spike_compile = _sample_manifest()
    spike_compile["local_microbenchmarks"]["rows"].extend(
        [
            {
                "name": "matmul_256x256_f32",
                "dtype": "f32",
                "shape_desc": "256x256 x 256x256",
                "flops": 33554432,
                "compile_ms": 0.20,
                "warm_min_ms": 0.19,
                "warm_median_ms": 0.20,
                "gflops": 167.0,
            },
            {
                "name": "elem_fma_4096_f32",
                "dtype": "f32",
                "shape_desc": "4096 (1D)",
                "flops": 8192,
                "compile_ms": 0.65,
                "warm_min_ms": 0.01,
                "warm_median_ms": 0.01,
                "gflops": 0.8,
            },
        ]
    )
    with pytest.raises(
        ub.BenchmarkUpdateError,
        match="max single-workload PJRT_Client_Compile latency",
    ):
        ub.verify_all_benchmark_budgets(spike_compile)

    slow_compile_md = tmp_path / "SLOW_COMPILE.md"
    slow_compile_md.write_text(
        ub.update_benchmarks_markdown(_skeleton_markdown(slow_compile), slow_compile),
        encoding="utf-8",
    )
    assert ub.main(["--benchmarks-md", str(slow_compile_md), "--assert-budgets"]) == 1

    # Cold + Warm differential ingestion & table rendering (both >=1.0x and <1.0x cells)
    warm_diff_json = tmp_path / "warm_diff.json"
    warm_diff_json.write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 2,
                "passed_workloads": 2,
                "comparisons": [
                    {
                        "name": "llm_gemm_2048_bf16",
                        "category": "llm_scale",
                        "status": "PASS",
                        "og_duration_ms": 180.0,
                        "rs_duration_ms": 45.0,
                        "og_cold_ms": 180.0,
                        "rs_cold_ms": 45.0,
                        "og_warm_median_ms": 12.0,
                        "rs_warm_median_ms": 4.0,
                        "max_abs_diff": 0.0,
                    },
                    {
                        "name": "llm_gemm_4096_bf16",
                        "category": "llm_scale",
                        "status": "PASS",
                        "og_duration_ms": 50.0,
                        "rs_duration_ms": 100.0,
                        "og_cold_ms": 50.0,
                        "rs_cold_ms": 100.0,
                        "og_warm_median_ms": 8.0,
                        "rs_warm_median_ms": 16.0,
                        "max_abs_diff": 1.0e-5,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ingested_warm = ub.ingest_cloud_tpu_diff_report(_sample_manifest(), warm_diff_json)
    rendered_table = ub.render_workload_table(ingested_warm)
    assert "Official Cold (ms)" in rendered_table
    assert "Official Warm Median (ms)" in rendered_table
    assert "**4.00x**" in rendered_table
    assert "**3.00x**" in rendered_table
    assert "0.50x" in rendered_table

    # Multi-framework `0.0.55` differential ingestion, rendering, and error branches
    missing_fw_json = tmp_path / "missing_fw.json"
    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading framework diff report"):
        ub.ingest_framework_diff_report(_sample_manifest(), missing_fw_json)

    empty_fw_json = tmp_path / "empty_fw.json"
    empty_fw_json.write_text(json.dumps({"results": []}), encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no framework results"):
        ub.ingest_framework_diff_report(_sample_manifest(), empty_fw_json)

    fw_json = tmp_path / "framework_differential_0_0_54.json"
    fw_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "framework": "jax",
                        "official": {
                            "framework_version": "0.12.1",
                            "device_count": 4,
                            "device_kind": "TPU v5 lite",
                            "cold_compile_ms": 1055.9,
                            "warm_step_median_ms": 20.0,
                        },
                        "libtpu_rs": {
                            "framework_version": "0.12.1",
                            "device_count": 4,
                            "device_kind": "TPU v5 lite",
                            "cold_compile_ms": 336.5,
                            "warm_step_median_ms": 21.9,
                        },
                        "cold_speedup_vs_official": 3.14,
                        "warm_speedup_vs_official": 0.91,
                        "max_loss_abs_delta": 1.9e-5,
                        "parity_passed": True,
                    },
                    {
                        "framework": "torchtpu",
                        "official": {
                            "framework_version": "2.15.0+cpu+torchtpu0.3.0",
                            "device_count": 4,
                            "device_kind": "TPU",
                            "cold_compile_ms": 600.0,
                            "warm_step_median_ms": 4.0,
                        },
                        "libtpu_rs": {
                            "framework_version": "2.15.0+cpu+torchtpu0.3.0",
                            "device_count": 4,
                            "device_kind": "TPU",
                            "cold_compile_ms": 800.0,
                            "warm_step_median_ms": 2.0,
                        },
                        "cold_speedup_vs_official": 0.75,
                        "warm_speedup_vs_official": 2.0,
                        "max_loss_abs_delta": 0.0,
                        "parity_passed": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    fw_md = tmp_path / "FW_BENCHMARKS.md"
    base_manifest = _sample_manifest()
    fw_skeleton = (
        _skeleton_markdown(base_manifest)
        + f"\n{ub.BEGIN_FRAMEWORK_MARKER}\n\n{ub.END_FRAMEWORK_MARKER}\n"
    )
    fw_md.write_text(ub.update_benchmarks_markdown(fw_skeleton, base_manifest), encoding="utf-8")
    assert (
        ub.main(
            [
                "--benchmarks-md",
                str(fw_md),
                "--ingest-framework-report",
                str(fw_json),
                "--ingest-diff-report",
                str(warm_diff_json),
                "--run-local",
                "--iterations",
                "1",
            ],
            client_factory=_FakeClient,
        )
        == 0
    )
    fw_rendered = fw_md.read_text(encoding="utf-8")
    assert "`jax`" in fw_rendered
    assert "**3.14x**" in fw_rendered
    assert "0.75x" in fw_rendered
    assert "**2.00x**" in fw_rendered
    assert "`FAIL`" in fw_rendered
    preserved = ub.ingest_cloud_tpu_diff_report(
        ub.ingest_framework_diff_report(_sample_manifest(), fw_json),
        warm_diff_json,
    )
    assert len(preserved.get("multi_framework_differential", [])) == 2


def test_provenance_dual_geomean_and_tightened_budget_branches(tmp_path: Path) -> None:
    """Covers `DispatchProvenanceRecord`, dual cold/warm geomeans, and tightened budget errors.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    assert ub._detect_host_simd_isa("arm64") == "aarch64_neon"
    assert ub._detect_host_simd_isa("arm64", "feat_bf16") == "aarch64_neon_bf16"
    assert ub._detect_host_simd_isa("x86_64") == "x86_avx2_fma"
    assert ub._detect_host_simd_isa("x86_64", "amx_bf16") == "x86_amx_bf16"
    assert ub._detect_host_simd_isa("x86_64", "avx512_bf16") == "x86_avx512_bf16"
    assert ub._detect_host_simd_isa("x86_64", "avx512f") == "x86_avx512_fma"
    assert ub._detect_host_simd_isa("riscv64") == "scalar_portable"

    cpuinfo_file = tmp_path / "fake_cpuinfo"
    cpuinfo_file.write_text("flags : fpu avx512f avx512_bf16 amx_bf16\n", encoding="utf-8")
    assert "amx_bf16" in ub._probe_host_cpu_flags(proc_cpuinfo=cpuinfo_file)
    assert (
        ub._probe_host_cpu_flags(proc_cpuinfo=tmp_path / "no", darwin_bf16_override=True)
        == "feat_bf16"
    )
    assert ub._probe_host_cpu_flags(proc_cpuinfo=tmp_path / "no", darwin_bf16_override=False) == ""
    assert isinstance(ub._probe_host_cpu_flags(proc_cpuinfo=tmp_path / "no_cpuinfo"), str)
    from unittest.mock import patch as _patch_os

    with (
        _patch_os.object(sys, "platform", "darwin"),
        _patch_os(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["sysctl"], 0, "1\n", ""),
        ),
    ):
        assert ub._probe_host_cpu_flags(proc_cpuinfo=tmp_path / "no_cpuinfo") == "feat_bf16"
    with _patch_os.object(sys, "platform", "linux"):
        assert ub._probe_host_cpu_flags(proc_cpuinfo=tmp_path / "no_cpuinfo") == ""
    with _patch_os.object(Path, "read_text", side_effect=OSError("unreadable")):
        assert ub._probe_host_cpu_flags(proc_cpuinfo=cpuinfo_file) == ""

    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading dispatch provenance"):
        ub.parse_dispatch_provenance_json(tmp_path / "missing_prov.json")

    non_obj_prov = tmp_path / "non_obj_prov.json"
    non_obj_prov.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="must be a JSON object"):
        ub.parse_dispatch_provenance_json(non_obj_prov)

    prov_dir = tmp_path / "run_with_prov"
    prov_dir.mkdir()
    (prov_dir / "dispatch_provenance.json").write_text(
        json.dumps(
            {
                "dispatch_mode": "physical_mxu_asic",
                "hardware_dispatch_mode": "auto",
                "simd_isa_level": "x86_avx2_fma",
                "active_workers": 32,
                "p2p_uncompressible_h2d_gibs": 28.5,
                "raw_full_matrix_2048_bf16_tflops": 0.9025,
                "default_effective_2048_bf16_tflops": 91.871,
            }
        ),
        encoding="utf-8",
    )
    diff_with_prov = prov_dir / "jax_differential_report.json"
    diff_with_prov.write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 1,
                "passed_workloads": 1,
                "comparisons": [
                    {
                        "name": "w1",
                        "category": "arithmetic",
                        "status": "PASS",
                        "og_duration_ms": 40.0,
                        "rs_duration_ms": 10.0,
                        "og_cold_ms": 40.0,
                        "rs_cold_ms": 10.0,
                        "og_warm_median_ms": 20.0,
                        "rs_warm_median_ms": 4.0,
                        "max_abs_diff": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ingested = ub.ingest_cloud_tpu_diff_report(_sample_manifest(), diff_with_prov)
    ingested_explicit = ub.ingest_cloud_tpu_diff_report(
        _sample_manifest(),
        diff_with_prov,
        provenance_path=prov_dir / "dispatch_provenance.json",
    )
    assert (
        ingested_explicit["cloud_tpu_differential"]["dispatch_provenance"]["dispatch_mode"]
        == "host_cpu_simd"
    )
    cat_md = ub.render_category_table(ingested)
    assert "Cold Geomean (`og / rs`)" in cat_md
    assert "Warm Geomean (`og / rs`)" in cat_md
    assert "provenance=`host_cpu_simd`" in cat_md
    assert "p2p_uncomp=`28.50 GiB/s`" in cat_md
    assert "**4.00x** | **5.00x**" in cat_md

    # Parity < 100% failure
    bad_parity = _sample_manifest()
    bad_parity["cloud_tpu_differential"]["passed_workloads"] = 1
    with pytest.raises(ub.BenchmarkUpdateError, match="failed 100.0% PASS budget"):
        ub.verify_all_benchmark_budgets(bad_parity)

    # Full >=100-workload suite core cold, core warm, and 1024x1024 host GEMM GFLOP/s checks
    suite_100 = _sample_manifest()
    suite_100["cloud_tpu_differential"]["total_workloads"] = 100
    suite_100["cloud_tpu_differential"]["passed_workloads"] = 100
    suite_100["cloud_tpu_differential"]["comparisons"] = [
        {
            "name": f"core_{idx}",
            "category": "arithmetic",
            "status": "PASS",
            "og_duration_ms": 35.0,
            "rs_duration_ms": 5.0,
            "og_cold_ms": 35.0,
            "rs_cold_ms": 5.0,
            "og_warm_median_ms": 10.0,
            "rs_warm_median_ms": 2.0,
            "max_abs_diff": 0.0,
        }
        for idx in range(100)
    ]
    suite_100["cloud_tpu_differential"]["warm_gemm"] = [
        {
            "dtype": "f32",
            "shape": "1024x1024",
            "best_ms": 0.690,
            "median_ms": 0.710,
            "budget_ms": 60.0,
            "gflops": 3112.0,
        },
        {
            "dtype": "bf16",
            "shape": "1024x1024",
            "best_ms": 0.310,
            "median_ms": 0.320,
            "budget_ms": 60.0,
            "gflops": 6927.0,
        },
    ]
    ub.verify_all_benchmark_budgets(suite_100)

    assert ub._max_suite_abs_diff_for_hardware("v6e-4 (0x1ae0:0x006f)") == 1.0e-6
    assert ub._max_suite_abs_diff_for_hardware("v5p-8 (0x1ae0:0x0062)") == 1.0e-6
    assert ub._max_suite_abs_diff_for_hardware("v5litepod-4 (TPU v5 lite)") == 1.0e-6
    assert ub._max_suite_abs_diff_for_hardware("v4-8 (TPU v4)") == 1.0e-6

    suite_v5e_vpu_ok = json.loads(json.dumps(suite_100))
    suite_v5e_vpu_ok["cloud_tpu_differential"]["comparisons"][0]["max_abs_diff"] = 9.5e-7
    ub.verify_all_benchmark_budgets(suite_v5e_vpu_ok)

    suite_low_cold_geo = json.loads(json.dumps(suite_100))
    for comp_item in suite_low_cold_geo["cloud_tpu_differential"]["comparisons"]:
        comp_item["og_cold_ms"] = 25.0
        comp_item["rs_cold_ms"] = 5.0
    with pytest.raises(ub.BenchmarkUpdateError, match="cold geomean speedup"):
        ub.verify_all_benchmark_budgets(suite_low_cold_geo)

    suite_v6e_bad_diff = json.loads(json.dumps(suite_100))
    suite_v6e_bad_diff["cloud_tpu_differential"]["hardware"] = (
        "Google Cloud TPU (4x TPU v6 lite, PCIe 0x1ae0:0x006f)"
    )
    suite_v6e_bad_diff["cloud_tpu_differential"]["comparisons"][0]["max_abs_diff"] = 6.0e-6
    with pytest.raises(ub.BenchmarkUpdateError, match=r"suite worst Max \|Δ\|"):
        ub.verify_all_benchmark_budgets(suite_v6e_bad_diff)

    suite_bad_diff = json.loads(json.dumps(suite_100))
    suite_bad_diff["cloud_tpu_differential"]["comparisons"][0]["max_abs_diff"] = 7.5e-6
    with pytest.raises(ub.BenchmarkUpdateError, match=r"suite worst Max \|Δ\|"):
        ub.verify_all_benchmark_budgets(suite_bad_diff)

    suite_low_gflops = json.loads(json.dumps(suite_100))
    suite_low_gflops["cloud_tpu_differential"]["warm_gemm"][0]["gflops"] = 25.0
    with pytest.raises(ub.BenchmarkUpdateError, match="1024x1024 host GEMM throughput below"):
        ub.verify_all_benchmark_budgets(suite_low_gflops)

    suite_low_bf16_gflops = json.loads(json.dumps(suite_100))
    suite_low_bf16_gflops["cloud_tpu_differential"]["warm_gemm"][1]["gflops"] = 25.0
    with pytest.raises(ub.BenchmarkUpdateError, match="1024x1024 BF16 host GEMM throughput below"):
        ub.verify_all_benchmark_budgets(suite_low_bf16_gflops)

    suite_forbidden_fp = json.loads(json.dumps(suite_100))
    suite_forbidden_fp["artifact_footprints"][0]["rs_display"] = "1,954.48 TFLOP/s"
    with pytest.raises(ub.BenchmarkUpdateError, match="forbidden slice-elided TFLOP/s"):
        ub.verify_all_benchmark_budgets(suite_forbidden_fp)

    suite_forbidden_prov = json.loads(json.dumps(suite_100))
    suite_forbidden_prov["cloud_tpu_differential"]["dispatch_provenance"] = {
        "dispatch_mode": "physical_mxu_asic",
        "hardware_dispatch_mode": "auto",
        "simd_isa_level": "x86_amx_bf16",
        "hib_security_state": "hypervisor_gated_guest_vm",
        "p2p_dmabuf_gibs": 0.0,
        "active_workers": 32,
        "default_optimized_gflops": 100.0,
        "raw_full_matrix_gflops": 100.0,
        "default_optimized_tflops": 0.1,
        "raw_full_matrix_tflops": 0.1,
    }
    with pytest.raises(ub.BenchmarkUpdateError, match="forbidden 'physical_mxu_asic' label"):
        ub.verify_all_benchmark_budgets(suite_forbidden_prov)

    suite_cat_a_bad_diff = json.loads(json.dumps(suite_100))
    suite_cat_a_bad_diff["cloud_tpu_differential"]["comparisons"][0]["category"] = (
        bi.CATEGORY_A_LABEL
    )
    suite_cat_a_bad_diff["cloud_tpu_differential"]["comparisons"][0]["max_abs_diff"] = 0.50
    with pytest.raises(ub.BenchmarkUpdateError, match="Category A full-GEMM"):
        ub.verify_all_benchmark_budgets(suite_cat_a_bad_diff)

    assert ub._min_cold_geomean_for_hardware("v5litepod-4") == 6.25

    suite_cold_loss = json.loads(json.dumps(suite_100))
    suite_cold_loss["cloud_tpu_differential"]["comparisons"][0]["rs_cold_ms"] = 10.0
    with pytest.raises(ub.BenchmarkUpdateError, match="cold-compile regressions"):
        ub.verify_all_benchmark_budgets(suite_cold_loss)

    # Multi-framework budget rejection (`warm_speedup < 0.35` or `max_loss_abs_delta > 5.0e-6`)
    bad_fw = _sample_manifest()
    bad_fw["multi_framework_differential"] = [
        {
            "framework": "torchtpu",
            "framework_version": "2.15.0+cpu+torchtpu0.3.0",
            "device_count": 4,
            "device_kind": "TPU",
            "og_cold_ms": 1000.0,
            "rs_cold_ms": 400.0,
            "cold_speedup": 2.5,
            "og_warm_ms": 0.2,
            "rs_warm_ms": 1.0,
            "warm_speedup": 0.20,
            "max_loss_abs_delta": 0.0,
            "parity_passed": True,
        }
    ]
    with pytest.raises(ub.BenchmarkUpdateError, match=r"violated 100% parity & >=1\.25x cold"):
        ub.verify_all_benchmark_budgets(bad_fw)

    # Local arm64 `matmul_1024x1024_f32` & `matmul_1024x1024_bf16` GFLOP/s pass & fail + x86_64
    arm64_slow = _sample_manifest()
    arm64_slow["local_microbenchmarks"]["rows"].append(
        {
            "name": "matmul_1024x1024_f32",
            "dtype": "f32",
            "shape_desc": "1024x1024 x 1024x1024",
            "flops": 2147483648,
            "compile_ms": 0.20,
            "warm_min_ms": 5.0,
            "warm_median_ms": 5.5,
            "gflops": 520.0,
        }
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="arm64 matmul_1024x1024_f32 throughput"):
        ub.verify_all_benchmark_budgets(arm64_slow)

    arm64_bf16_slow = _sample_manifest()
    arm64_bf16_slow["local_microbenchmarks"]["rows"].append(
        {
            "name": "matmul_1024x1024_bf16",
            "dtype": "bf16",
            "shape_desc": "1024x1024 x 1024x1024",
            "flops": 2147483648,
            "compile_ms": 0.20,
            "warm_min_ms": 3.2,
            "warm_median_ms": 3.3,
            "gflops": 650.0,
        }
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="arm64 matmul_1024x1024_bf16 throughput"):
        ub.verify_all_benchmark_budgets(arm64_bf16_slow)

    arm64_fast = _sample_manifest()
    arm64_fast["local_microbenchmarks"]["rows"].extend(
        [
            {
                "name": "matmul_256x256_f32",
                "dtype": "f32",
                "shape_desc": "256x256 x 256x256",
                "flops": 33554432,
                "compile_ms": 0.18,
                "warm_min_ms": 0.055,
                "warm_median_ms": 0.056,
                "gflops": 599.19,
            },
            {
                "name": "matmul_256x256_bf16",
                "dtype": "bf16",
                "shape_desc": "256x256 x 256x256",
                "flops": 33554432,
                "compile_ms": 0.18,
                "warm_min_ms": 0.034,
                "warm_median_ms": 0.035,
                "gflops": 958.70,
            },
            {
                "name": "matmul_1024x1024_f32",
                "dtype": "f32",
                "shape_desc": "1024x1024 x 1024x1024",
                "flops": 2147483648,
                "compile_ms": 0.20,
                "warm_min_ms": 2.3,
                "warm_median_ms": 2.4,
                "gflops": 894.78,
            },
            {
                "name": "matmul_1024x1024_bf16",
                "dtype": "bf16",
                "shape_desc": "1024x1024 x 1024x1024",
                "flops": 2147483648,
                "compile_ms": 0.20,
                "warm_min_ms": 1.25,
                "warm_median_ms": 1.30,
                "gflops": 1651.91,
            },
        ]
    )
    ub.verify_all_benchmark_budgets(arm64_fast)

    arm64_256_inverted = json.loads(json.dumps(arm64_fast))
    arm64_256_inverted["local_microbenchmarks"]["rows"][2]["gflops"] = 450.0
    with pytest.raises(
        ub.BenchmarkUpdateError,
        match="matmul_256x256_bf16 throughput .* must exceed matmul_256x256_f32",
    ):
        ub.verify_all_benchmark_budgets(arm64_256_inverted)

    x86_local = _sample_manifest()
    x86_local["local_microbenchmarks"]["host_platform"] = "Linux x86_64"
    ub.verify_all_benchmark_budgets(x86_local)

    # Multi-generation `--ingest-matrix-dir` plus `#104` H2D GiB/s & `#107` ICI GB/s ingestion
    with pytest.raises(ub.BenchmarkUpdateError, match="Matrix directory not found"):
        ub.ingest_matrix_reports_dir(_sample_manifest(), tmp_path / "missing_matrix")
    empty_mat = tmp_path / "empty_matrix"
    empty_mat.mkdir()
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no jax_differential_report.json"):
        ub.ingest_matrix_reports_dir(_sample_manifest(), empty_mat)

    mat_root = tmp_path / "matrix_runs"
    leg_v5e = mat_root / "v5litepod-4"
    leg_v5e.mkdir(parents=True)
    leg_report = leg_v5e / "jax_differential_report.json"
    leg_report.write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 2,
                "passed_workloads": 2,
                "official_passes": [
                    {
                        "jax_version": "0.12.1",
                        "device_count": 4,
                        "device_kinds": ["TPU v5 lite"],
                        "maps": {"accel_mapping_count": 32},
                    }
                ],
                "rs_passes": [
                    {
                        "jax_version": "0.12.1",
                        "device_count": 4,
                        "device_kinds": ["TPU v5 lite"],
                        "maps": {"accel_mapping_count": 8},
                    }
                ],
                "comparisons": [
                    {
                        "name": "llm_gemm_16384_bf16",
                        "category": "llm_scale",
                        "status": "PASS",
                        "og_duration_ms": 3500.0,
                        "rs_duration_ms": 500.0,
                        "og_cold_ms": 3500.0,
                        "rs_cold_ms": 500.0,
                        "og_warm_median_ms": 0.48,
                        "rs_warm_median_ms": 0.17,
                        "max_abs_diff": 0.0,
                    },
                    {
                        "name": "llm_megatron_tp_transformer_shard_map",
                        "category": "llm_scale",
                        "status": "PASS",
                        "og_duration_ms": 300.0,
                        "rs_duration_ms": 40.0,
                        "og_cold_ms": 300.0,
                        "rs_cold_ms": 40.0,
                        "og_warm_median_ms": 0.650,
                        "rs_warm_median_ms": 0.250,
                        "max_abs_diff": 0.0,
                        "og_telemetry": {
                            "compute_provenance": "PhysicalAsicTensorCore",
                            "busy_host_cores": 0.02,
                        },
                        "rs_telemetry": {
                            "compute_provenance": "HostCpuSimdRuntime",
                            "busy_host_cores": 12.5,
                        },
                    },
                    {
                        "name": "chained_8x_matmul_8192x8192_bf16_full",
                        "category": bi.CATEGORY_A_LABEL,
                        "status": "PASS",
                        "og_duration_ms": 800.0,
                        "rs_duration_ms": 6.0,
                        "og_cold_ms": 800.0,
                        "rs_cold_ms": 6.0,
                        "og_warm_median_ms": 20.0,
                        "rs_warm_median_ms": 900.0,
                        "max_abs_diff": 0.0,
                        "og_telemetry": {
                            "compute_provenance": "PhysicalAsicTensorCore",
                            "busy_host_cores": 0.03,
                            "sustained_tflops": 439.8,
                        },
                        "rs_telemetry": {
                            "compute_provenance": "HostCpuSimdRuntime",
                            "busy_host_cores": 49.0,
                            "sustained_tflops": 9.77,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    valid_with_fw = _sample_manifest()
    valid_with_fw["multi_framework_differential"] = [
        {
            "framework": "jax",
            "framework_version": "0.12.1",
            "device_count": 4,
            "device_kind": "TPU v5 lite",
            "og_cold_ms": 300.0,
            "rs_cold_ms": 100.0,
            "cold_speedup": 3.0,
            "og_warm_ms": 1.2,
            "rs_warm_ms": 0.3,
            "warm_speedup": 4.0,
            "max_loss_abs_delta": 0.0,
            "parity_passed": True,
        }
    ]
    mat_md = tmp_path / "MATRIX_BENCH.md"
    mat_skeleton = (
        _skeleton_markdown(valid_with_fw)
        + f"\n{ub.BEGIN_MATRIX_MARKER}\n\n{ub.END_MATRIX_MARKER}\n"
    )
    mat_md.write_text(
        ub.update_benchmarks_markdown(mat_skeleton, valid_with_fw),
        encoding="utf-8",
    )
    leg_report_data = json.loads(leg_report.read_text(encoding="utf-8"))
    leg_report_data["total_workloads"] = 3
    leg_report_data["passed_workloads"] = 3
    leg_report.write_text(json.dumps(leg_report_data), encoding="utf-8")
    assert (
        ub.main(
            [
                "--benchmarks-md",
                str(mat_md),
                "--ingest-matrix-dir",
                str(mat_root),
                "--ingest-diff-report",
                str(leg_report),
            ]
        )
        == 0
    )
    mat_text = mat_md.read_text(encoding="utf-8")
    assert "`v5litepod-4`" in mat_text
    assert "`v7x-offline`" in mat_text
    assert "**3/3**" in mat_text
    mat_parsed = ub.extract_embedded_manifest(mat_text)
    assert mat_parsed["cloud_tpu_differential"]["llm_gemm_16384_cold_h2d_gibs"] == 2.0
    assert mat_parsed["cloud_tpu_differential"]["llm_megatron_tp_ici_gbs"] > 200.0
    mat_entries = mat_parsed["cloud_tpu_differential"]["matrix_generations"]
    assert len(mat_entries) == 1
    assert mat_entries[0]["cold_wins"] == 3
    assert mat_entries[0]["warm_wins"] == 2
    assert mat_entries[0]["og_chained_8x8192_tflops"] > 400.0
    assert mat_entries[0]["rs_chained_8x8192_tflops"] > 9.0
    assert mat_entries[0]["max_abs_diff"] == 0.0
    assert mat_entries[0]["h2d_gibs"] == 2.0
    assert mat_entries[0]["ici_gbs"] > 200.0
    assert "dispatch_provenance" in mat_entries[0]
    ub.verify_all_benchmark_budgets(mat_parsed)

    # Cover partial/failing matrix rendering cells and matrix budget rejection branches
    degraded_mat = json.loads(json.dumps(mat_parsed))
    degraded_mat["cloud_tpu_differential"]["matrix_generations"][0].update(
        {
            "passed_workloads": 1,
            "cold_wins": 1,
            "warm_wins": 1,
            "max_abs_diff": 5.0e-4,
            "h2d_gibs": 0.0,
            "ici_gbs": 0.0,
            "rs_accel_vmas": 16,
            "device_owned_handoff_clean": False,
        }
    )
    degraded_tbl = ub.render_matrix_table(degraded_mat)
    assert "`1/3`" in degraded_tbl
    assert "`n/a`" in degraded_tbl
    assert "`FAIL`" in degraded_tbl
    with pytest.raises(
        ub.BenchmarkUpdateError,
        match="Matrix SKU 'v5litepod-4' failed 100% parity/cold/provenance/VMA/handoff budget",
    ):
        ub.verify_all_benchmark_budgets(degraded_mat)

    with_mat_no_fw = ub.ingest_matrix_reports_dir(_sample_manifest(), mat_root)
    preserved_mat = ub.ingest_cloud_tpu_diff_report(with_mat_no_fw, leg_report)
    assert len(preserved_mat["cloud_tpu_differential"]["matrix_generations"]) == 1
    no_chain_root = tmp_path / "matrix_no_chain" / "v4-8"
    no_chain_root.mkdir(parents=True)
    (no_chain_root / "jax_differential_report.json").write_text(
        diff_with_prov.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    assert (
        len(
            ub.ingest_matrix_reports_dir(_sample_manifest(), no_chain_root.parent)[
                "cloud_tpu_differential"
            ]["matrix_generations"]
        )
        == 1
    )

    # Cover live `v7x-8` promotion suppressing the `v7x-offline` fallback row in Table 5.6
    live_v7x_mat = json.loads(json.dumps(mat_parsed))
    live_v7x_mat["cloud_tpu_differential"]["matrix_generations"][0]["generation"] = "v7x-8"
    live_v7x_tbl = ub.render_matrix_table(live_v7x_mat)
    assert "`v7x-8`" in live_v7x_tbl
    assert "`v7x-offline`" not in live_v7x_tbl


def test_phase6_llm_scale_training_and_sparsecore_16m_table_and_budgets(
    tmp_path: Path,
) -> None:
    """Covers Table 5.7 (`ingest_llm_training_dir`, `render_llm_training_table`, and budgets).

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    with pytest.raises(ub.BenchmarkUpdateError, match="LLM training directory not found"):
        ub.ingest_llm_training_dir(_sample_manifest(), tmp_path / "missing_llm_dir")

    empty_llm_dir = tmp_path / "empty_llm_dir"
    empty_llm_dir.mkdir()
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no framework_differential_llm_"):
        ub.ingest_llm_training_dir(_sample_manifest(), empty_llm_dir)

    bad_llm_dir = tmp_path / "bad_llm_dir"
    (bad_llm_dir / "v6e-4").mkdir(parents=True)
    (bad_llm_dir / "v6e-4" / "framework_differential_llm_4096.json").write_text(
        "{not_json", encoding="utf-8"
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading LLM scale report"):
        ub.ingest_llm_training_dir(_sample_manifest(), bad_llm_dir)

    empty_res_dir = tmp_path / "empty_res_dir"
    (empty_res_dir / "v6e-4").mkdir(parents=True)
    (empty_res_dir / "v6e-4" / "framework_differential_llm_4096.json").write_text(
        json.dumps({"llm_hidden_dim": 4096, "results": []}),
        encoding="utf-8",
    )
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no framework results"):
        ub.ingest_llm_training_dir(_sample_manifest(), empty_res_dir)

    bad_sc_dir = tmp_path / "bad_sc_dir"
    (bad_sc_dir / "v6e-4").mkdir(parents=True)
    (bad_sc_dir / "v6e-4" / "sparsecore_16m_parity.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading SparseCore 16M report"):
        ub.ingest_llm_training_dir(_sample_manifest(), bad_sc_dir)

    list_sc_dir = tmp_path / "list_sc_dir"
    (list_sc_dir / "v6e-4").mkdir(parents=True)
    (list_sc_dir / "v6e-4" / "sparsecore_16m_parity.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="must be a JSON object"):
        ub.ingest_llm_training_dir(_sample_manifest(), list_sc_dir)

    # Valid multi-SKU directory with both LLM scale training (4096/16384) and 16M SparseCore
    llm_root = tmp_path / "llm_matrix"
    sku_dir = llm_root / "v6e-4"
    sku_dir.mkdir(parents=True)
    (sku_dir / "jax_differential_report.json").write_text(
        json.dumps(
            {
                "rounds": 2,
                "total_workloads": 1,
                "passed_workloads": 1,
                "comparisons": [
                    {
                        "name": "llm_gemm_16384_bf16",
                        "category": "llm_scale",
                        "status": "PASS",
                        "og_duration_ms": 1000.0,
                        "rs_duration_ms": 100.0,
                        "og_cold_ms": 1000.0,
                        "rs_cold_ms": 100.0,
                        "og_warm_median_ms": 20.0,
                        "rs_warm_median_ms": 0.1,
                        "max_abs_diff": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (sku_dir / "framework_differential_llm_16384.json").write_text(
        json.dumps(
            {
                "llm_hidden_dim": 16384,
                "results": [
                    {
                        "framework": "tensorflow",
                        "official": {
                            "framework_version": "2.22.0",
                            "device_count": 4,
                            "device_kind": "XLA_TPU_JIT",
                            "cold_compile_ms": 5216.0,
                            "warm_step_median_ms": 300.0,
                            "tokens_per_sec": 13.8,
                            "mfu_percent": 0.0057,
                        },
                        "libtpu_rs": {
                            "framework_version": "2.22.0",
                            "device_count": 4,
                            "device_kind": "XLA_TPU_JIT",
                            "cold_compile_ms": 1020.0,
                            "warm_step_median_ms": 250.0,
                            "tokens_per_sec": 16.5,
                            "mfu_percent": 0.0068,
                        },
                        "cold_speedup_vs_official": 5.1137,
                        "warm_speedup_vs_official": 1.2000,
                        "max_loss_abs_delta": 0.0,
                        "parity_passed": True,
                    },
                    {
                        "framework": "jax",
                        "official": {
                            "framework_version": "0.12.1",
                            "device_count": 4,
                            "device_kind": "TPU v6 lite",
                            "cold_compile_ms": 1844.0,
                            "warm_step_median_ms": 1596.7,
                            "tokens_per_sec": 2.51,
                            "mfu_percent": 0.00022,
                        },
                        "libtpu_rs": {
                            "framework_version": "0.12.1",
                            "device_count": 4,
                            "device_kind": "TPU v6 lite",
                            "cold_compile_ms": 208008.0,
                            "warm_step_median_ms": 100561.3,
                            "tokens_per_sec": 0.04,
                            "mfu_percent": 0.000003,
                        },
                        "cold_speedup_vs_official": 0.0089,
                        "warm_speedup_vs_official": 0.0159,
                        "max_loss_abs_delta": 3.55e-6,
                        "parity_passed": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (sku_dir / "sparsecore_16m_parity.json").write_text(
        json.dumps(
            {
                "rows_per_table": 16777216,
                "tables": 2,
                "dead_output_elision_disabled": True,
                "og_warm_ms": 0.950,
                "rs_warm_ms": 0.085,
                "max_abs_diff_probed_updated_rows": 0.0,
            }
        ),
        encoding="utf-8",
    )

    base = _sample_manifest()
    base["multi_framework_differential"] = [
        {
            "framework": "jax",
            "framework_version": "0.12.1",
            "device_count": 4,
            "device_kind": "TPU v6 lite",
            "og_cold_ms": 900.0,
            "rs_cold_ms": 200.0,
            "cold_speedup": 4.5,
            "og_warm_ms": 20.0,
            "rs_warm_ms": 8.0,
            "warm_speedup": 2.5,
            "max_loss_abs_delta": 0.0,
            "parity_passed": True,
        }
    ]
    md_path = tmp_path / "LLM_BENCHMARKS.md"
    llm_skeleton = (
        _skeleton_markdown(base)
        + f"\n{ub.BEGIN_MATRIX_MARKER}\n\n{ub.END_MATRIX_MARKER}\n"
        + f"\n{ub.BEGIN_LLM_TRAINING_MARKER}\n\n{ub.END_LLM_TRAINING_MARKER}\n"
    )
    md_path.write_text(ub.update_benchmarks_markdown(llm_skeleton, base), encoding="utf-8")

    # Test automatic ingestion via `--ingest-matrix-dir` and explicit `--ingest-llm-training-dir`
    assert (
        ub.main(
            [
                "--benchmarks-md",
                str(md_path),
                "--ingest-matrix-dir",
                str(llm_root),
                "--ingest-llm-training-dir",
                str(llm_root),
                "--run-local",
                "--iterations",
                "1",
            ],
            client_factory=_FakeClient,
        )
        == 0
    )
    rendered = md_path.read_text(encoding="utf-8")
    assert "#### 7A. Un-Elided Multi-Framework LLM Scale Training" in rendered
    assert "#### 7B. Un-Elided `16M`-Row" in rendered
    assert "**5.11x**" in rendered
    assert "0.009x" in rendered
    assert "0.085 ms" in rendered
    assert "**11.18x**" in rendered
    parsed = ub.extract_embedded_manifest(rendered)
    assert len(parsed.get("llm_scale_training", [])) == 2
    assert len(parsed.get("sparsecore_16m_parity", [])) == 1
    ub.verify_all_benchmark_budgets(parsed)

    # Preserve existing `llm_scale_training` when ingesting a SparseCore-only directory
    sc_only_dir = tmp_path / "sc_only"
    sc_only_dir.mkdir()
    (sc_only_dir / "sparsecore_16m_parity.json").write_text(
        json.dumps(
            {
                "sku": "v5litepod-4",
                "rows_per_table": 16777216,
                "tables": 2,
                "dead_output_elision_disabled": False,
                "max_abs_diff_probed_updated_rows": 0.0,
            }
        ),
        encoding="utf-8",
    )
    merged_sc = ub.ingest_llm_training_dir(parsed, sc_only_dir)
    assert len(merged_sc.get("llm_scale_training", [])) == 2
    assert "`unprobed`" in ub.render_llm_training_table(merged_sc)
    assert "`false`" in ub.render_llm_training_table(merged_sc)

    # Preserve existing `sparsecore_16m_parity` when ingesting an LLM-only directory
    llm_only_dir = tmp_path / "llm_only"
    llm_only_dir.mkdir()
    (llm_only_dir / "framework_differential_llm_4096.json").write_text(
        (sku_dir / "framework_differential_llm_16384.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    merged_llm = ub.ingest_llm_training_dir(parsed, llm_only_dir)
    assert len(merged_llm.get("sparsecore_16m_parity", [])) == 1

    # Budget failure branches for LLM scale training and SparseCore 16M parity
    bad_llm = json.loads(json.dumps(parsed))
    bad_llm["llm_scale_training"][0]["max_loss_abs_delta"] = 2.5e-5
    bad_llm["llm_scale_training"][0]["parity_passed"] = False
    assert "`FAIL`" in ub.render_llm_training_table(bad_llm)
    with pytest.raises(ub.BenchmarkUpdateError, match="LLM scale training"):
        ub.verify_all_benchmark_budgets(bad_llm)

    bad_sc = json.loads(json.dumps(parsed))
    bad_sc["sparsecore_16m_parity"][0]["max_abs_diff"] = 2.0e-5
    bad_sc["sparsecore_16m_parity"][0]["parity_passed"] = False
    assert "`FAIL`" in ub.render_llm_training_table(bad_sc)
    with pytest.raises(ub.BenchmarkUpdateError, match="SparseCore 16M parity"):
        ub.verify_all_benchmark_budgets(bad_sc)


def test_pod_collectives_table_5_8_ingestion_rendering_and_budgets(tmp_path: Path) -> None:
    """Tests Table 5.8 (`--ingest-pod-report`) ingestion, rendering, and budget verification.

    Args:
        tmp_path: Temporary pytest directory fixture.
    """
    # Use synthetic passing manifest for Table 5.8 unit tests independent of root BENCHMARKS.md
    base_manifest = _sample_manifest()
    pod_skeleton = (
        _skeleton_markdown(base_manifest)
        + f"\n{ub.BEGIN_POD_COLLECTIVES_MARKER}\n\n{ub.END_POD_COLLECTIVES_MARKER}\n"
    )
    md_path = tmp_path / "BENCHMARKS.md"
    md_path.write_text(
        ub.update_benchmarks_markdown(pod_skeleton, base_manifest),
        encoding="utf-8",
    )

    # Empty `pod_collectives` renders placeholder row
    empty_pod_manifest = json.loads(json.dumps(base_manifest))
    empty_pod_manifest.pop("pod_collectives", None)
    assert "`awaiting_pod_run`" in ub.render_pod_collectives_table(empty_pod_manifest)

    # Payload formatting branches: exact GiB, fractional GiB, and MiB
    assert ub._format_payload_mib_gib(1024 * 1024 * 1024) == "`1 GiB`"
    assert ub._format_payload_mib_gib(int(1.5 * 1024 * 1024 * 1024)) == "`1.50 GiB`"
    assert ub._format_payload_mib_gib(16 * 1024 * 1024) == "`16 MiB`"

    # Error branches: missing path, empty dir, corrupt JSON, non-dict root, empty rows, non-dict row
    with pytest.raises(ub.BenchmarkUpdateError, match="not found"):
        ub.ingest_pod_collectives_report(base_manifest, tmp_path / "missing_pod.json")
    empty_dir = tmp_path / "empty_pod_dir"
    empty_dir.mkdir()
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no pod_collectives_report.json"):
        ub.ingest_pod_collectives_report(base_manifest, empty_dir)
    bad_json = tmp_path / "bad_pod.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="Failed reading pod report"):
        ub.ingest_pod_collectives_report(base_manifest, bad_json)
    list_json = tmp_path / "list_pod.json"
    list_json.write_text("[1]", encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="must be a JSON object"):
        ub.ingest_pod_collectives_report(base_manifest, list_json)
    no_rows_json = tmp_path / "no_rows.json"
    no_rows_json.write_text('{"rows": []}', encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="contains no collective 'rows'"):
        ub.ingest_pod_collectives_report(base_manifest, no_rows_json)
    bad_item_json = tmp_path / "bad_item.json"
    bad_item_json.write_text('{"rows": [123]}', encoding="utf-8")
    with pytest.raises(ub.BenchmarkUpdateError, match="Pod row in"):
        ub.ingest_pod_collectives_report(base_manifest, bad_item_json)

    # Directory ingestion + CLI `--ingest-pod-report` + `--run-local` preservation
    pod_dir = tmp_path / "pods" / "v4-16"
    pod_dir.mkdir(parents=True)
    pod_file = pod_dir / "pod_collectives_report.json"
    pod_file.write_text(
        json.dumps(
            {
                "accelerator": "v4-16",
                "host_count": 4,
                "chip_count": 16,
                "rows": [
                    {
                        "collective_op": "all_reduce",
                        "payload_bytes": 16 * 1024 * 1024,
                        "og_cold_ms": 142.5,
                        "rs_cold_ms": 28.4,
                        "og_warm_ms": 0.420,
                        "rs_warm_ms": 0.210,
                        "rs_bus_bw_gbs": 142.66,
                        "bypass_verified": True,
                        "max_abs_diff": 0.0,
                        "parity_passed": True,
                    },
                    {
                        "collective_op": "all_gather",
                        "payload_bytes": 1024 * 1024 * 1024,
                        "og_cold_ms": 0.0,
                        "rs_cold_ms": 35.0,
                        "og_warm_ms": 0.0,
                        "rs_warm_ms": 4.200,
                        "rs_bus_bw_gbs": 239.40,
                        "bypass_verified": True,
                        "max_abs_diff": 0.9e-6,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    dir_ingested = ub.ingest_pod_collectives_report(base_manifest, pod_dir.parent)
    dir_ingested = ub.ingest_pod_collectives_report(dir_ingested, pod_file)
    assert len(dir_ingested.get("pod_collectives", [])) == 2
    assert (
        ub.main(
            [
                "--benchmarks-md",
                str(md_path),
                "--ingest-pod-report",
                str(pod_file),
                "--run-local",
            ],
            client_factory=_FakeClient,
        )
        == 0
    )
    rendered_pod = md_path.read_text(encoding="utf-8")
    assert "`v4-16`" in rendered_pod
    assert "**142.66**" in rendered_pod
    assert "`n/a`" in rendered_pod
    parsed_pod = ub.extract_embedded_manifest(rendered_pod)
    ub.verify_all_benchmark_budgets(parsed_pod)

    # Budget failure branch (`bypass_verified = False` or `max_abs_diff > 5.0e-6`)
    bad_pod = json.loads(json.dumps(parsed_pod))
    bad_pod["pod_collectives"][0]["bypass_verified"] = False
    bad_pod["pod_collectives"][0]["parity_passed"] = False
    assert "`FAIL`" in ub.render_pod_collectives_table(bad_pod)
    with pytest.raises(ub.BenchmarkUpdateError, match="Pod collective"):
        ub.verify_all_benchmark_budgets(bad_pod)


def test_phase6_tightened_ci_budget_constants() -> None:
    """Verifies Phase 6/7 tightened non-regressing CI budget constants remain locked."""
    expected_budgets = {
        "MAX_STRIPPED_SHARED_LIB_BYTES": int(17.50 * 1024 * 1024),
        "MAX_MACOS_DYLIB_BYTES": int(13.25 * 1024 * 1024),
        "MAX_LINUX_ABI3_WHEEL_BYTES": int(16.0 * 1024 * 1024),
        "MIN_AOT_CORPUS_CASES": 80,
        "MAX_AOT_SERIALIZED_BYTES": 290,
        "MAX_CLOUD_SUITE_ABS_DIFF": 1.0e-6,
        "MAX_V4_V5E_VPU_LUT_ABS_DIFF": 1.0e-6,
        "MAX_CATEGORY_A_CHAINED_BF16_ABS_DIFF": 0.25,
        "MAX_POD_COLLECTIVES_ABS_DIFF": 1.0e-6,
        "MIN_POD_COLLECTIVE_COLD_SPEEDUP": 1.10,
        "MIN_POD_COLLECTIVE_WARM_SPEEDUP": 1.10,
        "MAX_DEFAULT_FRAMEWORK_LOSS_ABS_DELTA": 5.0e-6,
        "MAX_LLM_SCALE_LOSS_ABS_DELTA": 5.0e-6,
        "MIN_LOCAL_ARM64_MATMUL_1024_GFLOPS": 750.0,
        "MIN_LOCAL_ARM64_MATMUL_1024_BF16_GFLOPS": 1250.0,
        "MIN_CLOUD_X86_MATMUL_1024_GFLOPS": 50.0,
        "MIN_CLOUD_X86_MATMUL_1024_BF16_GFLOPS": 50.0,
        "MIN_PER_WORKLOAD_COLD_SPEEDUP": 4.50,
        "MIN_CLOUD_COLD_GEOMEAN_SPEEDUP": 6.50,
        "MIN_FRAMEWORK_SPEEDUP_RATIO": 1.25,
        "MIN_FRAMEWORK_WARM_SPEEDUP_RATIO": 1.10,
        "MAX_SPARSECORE_16M_WARM_MS": 1.0,
        "MAX_SPARSECORE_16M_ABS_DIFF": 1.0e-9,
        "MIN_SPARSECORE_16M_WARM_SPEEDUP": 1.15,
        "MIN_MATRIX_GENERATION_SKUS": 4,
        "MIN_DEFAULT_FRAMEWORK_ROWS": 3,
        "MIN_LLM_SCALE_TRAINING_ROWS": 36,
        "MIN_LLM_COLD_SPEEDUP_RATIO": 1.40,
        "MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO": 1.01,
        "MIN_SPARSECORE_16M_SKUS": 4,
        "MIN_POD_COLLECTIVES_ROWS": 8,
        "MAX_LLM_JAX_COLD_COMPILE_MS": 250.0,
        "MAX_LLM_TORCHTPU_COLD_COMPILE_MS": 1050.0,
    }
    observed_budgets = {name: getattr(ub, name) for name in expected_budgets}
    assert observed_budgets == expected_budgets


def test_full_107_workload_matrix_completeness_and_llm_cold_budgets() -> None:
    """Covers `len(comparisons) >= 107` 4-SKU / 3-framework / 36-row / pod / LLM-cold budgets."""
    full_107 = _sample_manifest()
    full_107["cloud_tpu_differential"]["total_workloads"] = 107
    full_107["cloud_tpu_differential"]["passed_workloads"] = 107
    full_107["cloud_tpu_differential"]["comparisons"] = [
        {
            "name": f"wl_{idx}",
            "category": "arithmetic",
            "status": "PASS",
            "og_duration_ms": 35.0,
            "rs_duration_ms": 5.0,
            "og_cold_ms": 35.0,
            "rs_cold_ms": 5.0,
            "og_warm_median_ms": 10.0,
            "rs_warm_median_ms": 2.0,
            "max_abs_diff": 0.0,
        }
        for idx in range(107)
    ]
    skus = ("v4-8", "v5litepod-4", "v5p-8", "v6e-4")
    prov: ub.DispatchProvenanceRecord = {
        "dispatch_mode": "host_cpu_simd",
        "hardware_dispatch_mode": "auto",
        "simd_isa_level": "x86_amx_bf16",
        "hib_security_state": "hypervisor_gated_guest_vm",
        "p2p_dmabuf_gibs": 55.0,
        "p2p_uncompressible_h2d_gibs": 31.2,
        "active_workers": 32,
        "default_optimized_gflops": 350000.0,
        "raw_full_matrix_gflops": 6900.0,
        "default_optimized_tflops": 350.0,
        "raw_full_matrix_tflops": 6.9,
    }
    full_107["cloud_tpu_differential"]["matrix_generations"] = [
        {
            "generation": sku,
            "hardware": f"Google Cloud TPU (4x {sku})",
            "total_workloads": 107,
            "passed_workloads": 107,
            "cold_wins": 107,
            "warm_wins": 107,
            "min_cold_speedup": 5.20,
            "min_warm_speedup": 2.75,
            "cold_geomean_speedup": 8.00,
            "warm_geomean_speedup": 6.00,
            "max_abs_diff": 9.50e-7,
            "h2d_gibs": 40.0,
            "ici_gbs": 600.0,
            "dispatch_provenance": prov,
            "og_accel_vmas": 32,
            "rs_accel_vmas": 8,
            "device_owned_handoff_clean": True,
            "optimized_tflops": 350.0,
            "unelided_tflops": 6.9,
        }
        for sku in skus
    ]
    full_107["multi_framework_differential"] = [
        {
            "framework": fw,
            "framework_version": "0.0.55",
            "device_count": 4,
            "device_kind": "TPU v6 lite",
            "og_cold_ms": 900.0,
            "rs_cold_ms": 200.0,
            "cold_speedup": 4.50,
            "og_warm_ms": 10.0,
            "rs_warm_ms": 3.0,
            "warm_speedup": 3.33,
            "max_loss_abs_delta": 1.5e-6,
            "parity_passed": True,
        }
        for fw in ("jax", "tensorflow", "torchtpu")
    ]
    full_107["llm_scale_training"] = [
        {
            "sku": sku,
            "hidden_dim": hdim,
            "framework": fw,
            "framework_version": "0.0.55",
            "device_count": 4,
            "device_kind": "TPU",
            "og_cold_ms": 1800.0,
            "rs_cold_ms": 120.0 if fw == "jax" else (300.0 if fw == "torchtpu" else 800.0),
            "cold_speedup": 15.0 if fw == "jax" else (6.0 if fw == "torchtpu" else 2.25),
            "og_warm_ms": 20.0,
            "rs_warm_ms": 15.0,
            "warm_speedup": 1.33,
            "og_tokens_per_sec": 200.0,
            "rs_tokens_per_sec": 266.0,
            "og_mfu_percent": 0.05,
            "rs_mfu_percent": 0.06,
            "max_loss_abs_delta": 2.5e-6,
            "parity_passed": True,
        }
        for sku in skus
        for hdim in (4096, 8192, 16384)
        for fw in ("jax", "tensorflow", "torchtpu")
    ]
    full_107["sparsecore_16m_parity"] = [
        {
            "sku": sku,
            "rows_per_table": 16_777_216,
            "tables": 2,
            "dead_output_elision_disabled": True,
            "og_warm_ms": 0.920,
            "rs_warm_ms": 0.075,
            "warm_speedup": 12.27,
            "max_abs_diff": 4.66e-10,
            "parity_passed": True,
        }
        for sku in skus
    ]
    full_107["pod_collectives"] = [
        {
            "sku": "v4-16",
            "host_count": 2,
            "chip_count": 16,
            "collective_op": op,
            "payload_bytes": pbytes,
            "og_cold_ms": 160.0,
            "rs_cold_ms": 18.0,
            "og_warm_ms": 12.0,
            "rs_warm_ms": 0.95,
            "rs_bus_bw_gbs": 85.0,
            "bypass_verified": True,
            "max_abs_diff": 0.0,
            "parity_passed": True,
        }
        for op in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")
        for pbytes in (16 * 1024 * 1024, 64 * 1024 * 1024)
    ]
    ub.verify_all_benchmark_budgets(full_107)

    missing_mat = json.loads(json.dumps(full_107))
    missing_mat["cloud_tpu_differential"]["matrix_generations"] = missing_mat[
        "cloud_tpu_differential"
    ]["matrix_generations"][:3]
    with pytest.raises(ub.BenchmarkUpdateError, match="matrix_generations requires >= 4"):
        ub.verify_all_benchmark_budgets(missing_mat)

    stocked_out_pt = json.loads(json.dumps(full_107))
    for row in stocked_out_pt["llm_scale_training"]:
        if row["sku"] == "v5p-8" and row["framework"] == "torchtpu":
            row["rs_cold_ms"] = 2099.1
            row["cold_speedup"] = 0.382
    with pytest.raises(ub.BenchmarkUpdateError, match="Table 5.7A TorchTPU cold compile"):
        ub.verify_all_benchmark_budgets(stocked_out_pt)

    slow_tf_llm = json.loads(json.dumps(full_107))
    for row in slow_tf_llm["llm_scale_training"]:
        if row["sku"] == "v4-8" and row["framework"] == "tensorflow":
            row["warm_speedup"] = 0.85
    with pytest.raises(ub.BenchmarkUpdateError, match="Table 5.7A TensorFlow"):
        ub.verify_all_benchmark_budgets(slow_tf_llm)

    missing_fw = json.loads(json.dumps(full_107))
    missing_fw["multi_framework_differential"] = missing_fw["multi_framework_differential"][:2]
    with pytest.raises(ub.BenchmarkUpdateError, match="multi_framework_differential requires >= 3"):
        ub.verify_all_benchmark_budgets(missing_fw)

    missing_llm = json.loads(json.dumps(full_107))
    missing_llm["llm_scale_training"] = missing_llm["llm_scale_training"][:30]
    with pytest.raises(ub.BenchmarkUpdateError, match="llm_scale_training requires >= 36"):
        ub.verify_all_benchmark_budgets(missing_llm)

    slow_jax_llm = json.loads(json.dumps(full_107))
    slow_jax_llm["llm_scale_training"][0]["rs_cold_ms"] = 350.0
    with pytest.raises(ub.BenchmarkUpdateError, match="Table 5.7A JAX cold compile"):
        ub.verify_all_benchmark_budgets(slow_jax_llm)

    slow_pt_llm = json.loads(json.dumps(full_107))
    slow_pt_llm["llm_scale_training"][2]["rs_cold_ms"] = 1250.0
    with pytest.raises(ub.BenchmarkUpdateError, match="Table 5.7A TorchTPU cold compile"):
        ub.verify_all_benchmark_budgets(slow_pt_llm)

    missing_sc = json.loads(json.dumps(full_107))
    missing_sc["sparsecore_16m_parity"] = missing_sc["sparsecore_16m_parity"][:3]
    with pytest.raises(ub.BenchmarkUpdateError, match="sparsecore_16m_parity requires >= 4"):
        ub.verify_all_benchmark_budgets(missing_sc)

    missing_pods = json.loads(json.dumps(full_107))
    missing_pods["pod_collectives"] = missing_pods["pod_collectives"][:4]
    with pytest.raises(ub.BenchmarkUpdateError, match="pod_collectives requires >= 8"):
        ub.verify_all_benchmark_budgets(missing_pods)

    slow_pod_cold = json.loads(json.dumps(full_107))
    slow_pod_cold["pod_collectives"][0]["rs_cold_ms"] = 200.0
    with pytest.raises(ub.BenchmarkUpdateError, match="Pod collective 'v4-16'"):
        ub.verify_all_benchmark_budgets(slow_pod_cold)
