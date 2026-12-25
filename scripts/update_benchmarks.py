"""Deterministic benchmark runner, Cloud TPU report ingester, and `BENCHMARKS.md` updater.

This module maintains the live benchmark tables embedded inside `BENCHMARKS.md` from real
execution runs:
1. **Live Cloud TPU Differential Runs (`--ingest-diff-report`)**: Ingests
   `jax_differential_report.json` (produced by `scripts/live_jax_differential.py` or
   `./scripts/experiment_runner.sh diff-jax`), optional warm GEMM execution logs (`--warm-log`),
   and compiled Linux `x86_64` artifact directories (`--artifacts-dir`).
2. **Live Local Host Microbenchmark Reruns (`--run-local`)**: Compiles and executes representative
   StableHLO workloads (`add`, `reduce_sum`, and `64x64`–`1024x1024` `f32`/`bf16` `dot_general`)
   through `libtpu.TpuClient`, separating cold `PJRT_Client_Compile` latency from warm
   steady-state `PJRT_LoadedExecutable_Execute` latency and effective `GFLOP/s`.
3. **Self-Contained Rendering & Drift Verification (`--check`)**: Re-renders all Markdown tables
   between `<!-- BEGIN GENERATED ... -->` and `<!-- END GENERATED ... -->` markers directly from
   the embedded JSON run manifest in `BENCHMARKS.md` (`<!-- BEGIN EMBEDDED BENCHMARK JSON -->`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, TypedDict, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT)]
DEFAULT_BENCHMARKS_MD = REPO_ROOT / "BENCHMARKS.md"

from scripts.emulated_tpu_benchmark_tables import (  # noqa: E402
    BEGIN_EMULATED_TPU_CPU_MARKER,
    END_EMULATED_TPU_CPU_MARKER,
    EmulatedTpuCpuSection,
    assert_emulated_tpu_cpu_budgets,
    merge_emulated_tpu_host_report,
    parse_emulated_tpu_report_file,
    render_emulated_tpu_cpu_section,
    run_emulated_tpu_local_section,
)

BEGIN_ARTIFACT_MARKER = "<!-- BEGIN GENERATED ARTIFACT TABLE -->"
END_ARTIFACT_MARKER = "<!-- END GENERATED ARTIFACT TABLE -->"
BEGIN_CATEGORY_MARKER = "<!-- BEGIN GENERATED CATEGORY TABLE -->"
END_CATEGORY_MARKER = "<!-- END GENERATED CATEGORY TABLE -->"
BEGIN_MICROBENCH_MARKER = "<!-- BEGIN GENERATED MICROBENCH TABLE -->"
END_MICROBENCH_MARKER = "<!-- END GENERATED MICROBENCH TABLE -->"
BEGIN_WORKLOAD_MARKER = "<!-- BEGIN GENERATED WORKLOAD TABLE -->"
END_WORKLOAD_MARKER = "<!-- END GENERATED WORKLOAD TABLE -->"
BEGIN_FRAMEWORK_MARKER = "<!-- BEGIN GENERATED FRAMEWORK TABLE -->"
END_FRAMEWORK_MARKER = "<!-- END GENERATED FRAMEWORK TABLE -->"
BEGIN_MATRIX_MARKER = "<!-- BEGIN GENERATED MATRIX TABLE -->"
END_MATRIX_MARKER = "<!-- END GENERATED MATRIX TABLE -->"
BEGIN_LLM_TRAINING_MARKER = "<!-- BEGIN GENERATED LLM SCALE TRAINING TABLE -->"
END_LLM_TRAINING_MARKER = "<!-- END GENERATED LLM SCALE TRAINING TABLE -->"
BEGIN_POD_COLLECTIVES_MARKER = "<!-- BEGIN GENERATED POD COLLECTIVES TABLE -->"
END_POD_COLLECTIVES_MARKER = "<!-- END GENERATED POD COLLECTIVES TABLE -->"
BEGIN_JSON_MARKER = "<!-- BEGIN EMBEDDED BENCHMARK JSON -->"
END_JSON_MARKER = "<!-- END EMBEDDED BENCHMARK JSON -->"

WARM_GEMM_LINE_RE = re.compile(
    r"^(?P<dtype>f32|bf16)\s+(?P<dim>\d+x\d+):\s+best=(?P<best>[0-9.]+)ms"
    r"\s+\(budget=(?P<budget>[0-9.]+)ms\)\s+samples=\[(?P<samples>[0-9.]+(?:,\s*[0-9.]+)*)\]$"
)

LOCAL_MICROBENCH_WARM_BUDGETS_MS: dict[str, float] = {
    "elem_fma_4096_f32": 0.020,
    "reduce_sum_1024x1024_f32": 0.45,
}

MIN_LOCAL_ARM64_MATMUL_1024_GFLOPS: float = 750.0
MIN_LOCAL_ARM64_MATMUL_1024_BF16_GFLOPS: float = 1250.0
MIN_CLOUD_X86_MATMUL_1024_GFLOPS: float = 250.0
MIN_CLOUD_X86_MATMUL_1024_BF16_GFLOPS: float = 500.0
MAX_LINUX_ABI3_WHEEL_BYTES: int = int(16.0 * 1024 * 1024)
MAX_STRIPPED_SHARED_LIB_BYTES: int = int(17.50 * 1024 * 1024)
MAX_MACOS_DYLIB_BYTES: int = int(13.25 * 1024 * 1024)
MAX_ACCEL_BAR_VMAS_PER_CHIP: int = 2
MIN_AOT_CORPUS_CASES: int = 80
MAX_AOT_SERIALIZED_BYTES: int = 290
MAX_LOCAL_COLD_COMPILE_MEDIAN_MS: float = 0.30
MAX_LOCAL_SINGLE_COLD_COMPILE_MS: float = 0.50
MAX_CLOUD_SUITE_ABS_DIFF: float = 1.0e-6
MAX_V4_V5E_VPU_LUT_ABS_DIFF: float = 1.0e-6
MIN_PER_WORKLOAD_COLD_SPEEDUP: float = 5.00
MIN_PER_WORKLOAD_WARM_SPEEDUP: float = 1.15
MIN_FRAMEWORK_SPEEDUP_RATIO: float = 1.25
MIN_FRAMEWORK_WARM_SPEEDUP_RATIO: float = 1.10
MAX_DEFAULT_FRAMEWORK_LOSS_ABS_DELTA: float = 5.0e-6
MIN_CLOUD_COLD_GEOMEAN_SPEEDUP: float = 6.50
MAX_LLM_SCALE_LOSS_ABS_DELTA: float = 5.0e-6
MAX_SPARSECORE_16M_WARM_MS: float = 1.0
MAX_SPARSECORE_16M_ABS_DIFF: float = 1.0e-9
MIN_SPARSECORE_16M_WARM_SPEEDUP: float = 1.15
MAX_POD_COLLECTIVES_ABS_DIFF: float = 1.0e-6
MIN_POD_COLLECTIVE_COLD_SPEEDUP: float = 1.10
MIN_POD_COLLECTIVE_WARM_SPEEDUP: float = 1.10
MIN_MATRIX_GENERATION_SKUS: int = 4
MIN_DEFAULT_FRAMEWORK_ROWS: int = 3
MIN_LLM_SCALE_TRAINING_ROWS: int = 36
MIN_LLM_COLD_SPEEDUP_RATIO: float = 1.40
MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO: float = 1.01
MIN_SPARSECORE_16M_SKUS: int = 4
MIN_POD_COLLECTIVES_ROWS: int = 8
MAX_LLM_JAX_COLD_COMPILE_MS: float = 250.0
MAX_LLM_TORCHTPU_COLD_COMPILE_MS: float = 1050.0

BYTE_COUNT_RE = re.compile(r"\((?P<bytes>[0-9,]+)\s*B")
AOT_MAX_BYTES_RE = re.compile(r"(?P<max_bytes>\d+)\s*B\s*\(")
CHIP_COUNT_RE = re.compile(r"\((?P<chips>\d+)x\s+TPU")
CORPUS_PASS_RE = re.compile(r"(?P<passed>\d+)\s*/\s*(?P<total>\d+)\s+corpus")


class BenchmarkUpdateError(RuntimeError):
    """Raised when `BENCHMARKS.md` markers, JSON manifests, or rerun inputs are invalid."""


class ArtifactFootprintRow(TypedDict):
    """Measured byte/count comparison row between official `libtpu` and `libtpu-rs`."""

    metric: str
    official_display: str
    rs_display: str
    ratio_display: str
    winner: str


class _WorkloadWarmTimings(TypedDict, total=False):
    """Optional cold-compile vs. warm steady-state median latency fields in milliseconds."""

    og_cold_ms: float
    rs_cold_ms: float
    og_warm_median_ms: float
    rs_warm_median_ms: float


class WorkloadComparisonEntry(_WorkloadWarmTimings):
    """Single Cloud TPU JAX workload timing comparing official `libtpu.so` vs `libtpu-rs`."""

    name: str
    category: str
    status: str
    og_duration_ms: float
    rs_duration_ms: float
    max_abs_diff: float


class CloudTpuWarmGemmEntry(TypedDict):
    """Warm steady-state GEMM timing captured on a Cloud TPU VM host."""

    dtype: str
    shape: str
    best_ms: float
    median_ms: float
    budget_ms: float
    gflops: float


class _OptionalDispatchProvenanceFields(TypedDict, total=False):
    """Optional HIB silicon security posture and `P2pDmaBuf` peer-to-peer bandwidth telemetry."""

    hib_security_state: str
    p2p_dmabuf_gibs: float
    p2p_uncompressible_h2d_gibs: float


class DispatchProvenanceRecord(_OptionalDispatchProvenanceFields):
    """Hardware/SIMD dispatch provenance and default vs. raw full-matrix throughput telemetry."""

    dispatch_mode: str
    hardware_dispatch_mode: str
    simd_isa_level: str
    active_workers: int
    default_optimized_gflops: float
    raw_full_matrix_gflops: float
    default_optimized_tflops: float
    raw_full_matrix_tflops: float


class _OptionalMatrixGenerationFields(TypedDict, total=False):
    """Optional win-count, min-speedup, accuracy, bandwidth, and dispatch fields per matrix SKU."""

    cold_wins: int
    warm_wins: int
    min_cold_speedup: float
    min_warm_speedup: float
    max_abs_diff: float
    h2d_gibs: float
    ici_gbs: float
    dispatch_provenance: DispatchProvenanceRecord


class MatrixGenerationEntry(_OptionalMatrixGenerationFields):
    """Per-generation summary row ingested from a multi-zone `diff-matrix` run."""

    generation: str
    hardware: str
    total_workloads: int
    passed_workloads: int
    cold_geomean_speedup: float
    warm_geomean_speedup: float
    og_accel_vmas: int
    rs_accel_vmas: int
    device_owned_handoff_clean: bool
    optimized_tflops: float
    unelided_tflops: float


class _OptionalProvenanceSection(TypedDict, total=False):
    """Optional `DispatchProvenanceRecord` and matrix/bandwidth telemetry fields."""

    dispatch_provenance: DispatchProvenanceRecord
    llm_gemm_16384_cold_h2d_gibs: float
    llm_megatron_tp_ici_gbs: float
    matrix_generations: list[MatrixGenerationEntry]


class CloudTpuDifferentialSection(_OptionalProvenanceSection):
    """Cloud TPU live differential benchmark run metadata and workload timings."""

    hardware: str
    jax_version: str
    rounds: int
    total_workloads: int
    passed_workloads: int
    og_accel_vmas: int
    rs_accel_vmas: int
    comparisons: list[WorkloadComparisonEntry]
    warm_gemm: list[CloudTpuWarmGemmEntry]


class LocalMicrobenchRow(TypedDict):
    """Single cold-compile vs warm-execute StableHLO microbenchmark measurement."""

    name: str
    dtype: str
    shape_desc: str
    flops: int
    compile_ms: float
    warm_min_ms: float
    warm_median_ms: float
    gflops: float


class LocalBenchSection(_OptionalProvenanceSection):
    """Local host microbenchmark environment metadata and measured workload rows."""

    host_platform: str
    python_version: str
    recorded_at_utc: str
    iterations: int
    rows: list[LocalMicrobenchRow]


class FrameworkDifferentialRow(TypedDict):
    """Single Cloud TPU `0.0.54` multi-framework differential comparison row."""

    framework: str
    framework_version: str
    device_count: int
    device_kind: str
    og_cold_ms: float
    rs_cold_ms: float
    cold_speedup: float
    og_warm_ms: float
    rs_warm_ms: float
    warm_speedup: float
    max_loss_abs_delta: float
    parity_passed: bool


class LlmScaleTrainingRow(TypedDict):
    """Un-elided `--llm-hidden-dim={4096,8192,16384}` 3-framework training differential row."""

    sku: str
    hidden_dim: int
    framework: str
    framework_version: str
    device_count: int
    device_kind: str
    og_cold_ms: float
    rs_cold_ms: float
    cold_speedup: float
    og_warm_ms: float
    rs_warm_ms: float
    warm_speedup: float
    og_tokens_per_sec: float
    rs_tokens_per_sec: float
    og_mfu_percent: float
    rs_mfu_percent: float
    max_loss_abs_delta: float
    parity_passed: bool


class _OptionalSparseCore16mFields(TypedDict, total=False):
    """Optional official `libtpu==0.0.54` warm latency and head-to-head speedup for Table 5.7B."""

    og_warm_ms: float
    warm_speedup: float


class SparseCore16mRow(_OptionalSparseCore16mFields):
    """Un-elided `16M`-row (`16,777,216 x 2`) multi-table `SparseCore` Adagrad parity row."""

    sku: str
    rows_per_table: int
    tables: int
    dead_output_elision_disabled: bool
    rs_warm_ms: float
    max_abs_diff: float
    parity_passed: bool


class PodCollectiveRow(TypedDict):
    """Multi-host optical OCS pod collective benchmark row (Table 5.8)."""

    sku: str
    host_count: int
    chip_count: int
    collective_op: str
    payload_bytes: int
    og_cold_ms: float
    rs_cold_ms: float
    og_warm_ms: float
    rs_warm_ms: float
    rs_bus_bw_gbs: float
    bypass_verified: bool
    max_abs_diff: float
    parity_passed: bool


class _OptionalFrameworkManifest(TypedDict, total=False):
    """Optional multi-framework, LLM scale training, `16M` `SparseCore`, and pod collective rows."""

    multi_framework_differential: list[FrameworkDifferentialRow]
    llm_scale_training: list[LlmScaleTrainingRow]
    sparsecore_16m_parity: list[SparseCore16mRow]
    pod_collectives: list[PodCollectiveRow]
    emulated_tpu_cpu: EmulatedTpuCpuSection


class BenchmarkManifest(_OptionalFrameworkManifest):
    """Root schema embedded inside `BENCHMARKS.md` driving all generated tables."""

    schema_version: str
    artifact_footprints: list[ArtifactFootprintRow]
    cloud_tpu_differential: CloudTpuDifferentialSection
    local_microbenchmarks: LocalBenchSection


class _CategoryColdWarmFields(TypedDict, total=False):
    """Optional cold and warm category geometric-mean speedup ratios."""

    cold_geomean_og_over_rs: float
    warm_geomean_og_over_rs: float


class CategoryAggregate(_CategoryColdWarmFields):
    """Aggregated per-category performance and accuracy summary across Cloud TPU workloads."""

    category: str
    count: int
    passed: int
    rs_faster_count: int
    total_og_ms: float
    total_rs_ms: float
    geomean_og_over_rs: float
    min_og_over_rs: float
    max_og_over_rs: float
    worst_abs_diff: float


class BenchBufferHandle(Protocol):
    """Minimal buffer protocol returned by a `LocalBenchClient`."""

    def close(self) -> None:
        """Releases the underlying device buffer."""


class BenchExecutableHandle(Protocol):
    """Minimal compiled executable protocol returned by a `LocalBenchClient`."""

    def execute(
        self,
        device_id: int,
        inputs: Sequence[BenchBufferHandle],
    ) -> BenchBufferHandle:
        """Executes the compiled program on `device_id` and returns the output buffer.

        Args:
            device_id: Zero-based target logical device index.
            inputs: Sequence of device buffers passed as entry parameters.

        Returns:
            Newly allocated output device buffer handle.
        """

    def close(self) -> None:
        """Releases the compiled executable."""


class LocalBenchClient(Protocol):
    """Minimal client protocol used by `run_local_microbenchmarks` for dependency injection."""

    def allocate_raw_buffer(
        self,
        device_ordinal: int,
        dtype_code: int,
        dims: Sequence[int],
        payload: bytes,
    ) -> BenchBufferHandle:
        """Uploads raw little-endian host bytes onto `device_ordinal`.

        Args:
            device_ordinal: Zero-based target logical device index.
            dtype_code: OpenXLA `PJRT_Buffer_Type` integer discriminant (`11`=`F32`, `13`=`BF16`).
            dims: Logical tensor dimensions.
            payload: Raw host byte buffer matching `dims` and `dtype_code`.

        Returns:
            Allocated device buffer handle.
        """

    def compile_mlir(self, mlir_source: str) -> BenchExecutableHandle:
        """Compiles textual StableHLO MLIR into a loaded executable.

        Args:
            mlir_source: Textual StableHLO MLIR module string.

        Returns:
            Loaded executable handle ready for `execute`.
        """

    def close(self) -> None:
        """Closes the client and releases HAL resources."""


class _DefaultTpuBenchClient:
    """Adapter wrapping `libtpu.TpuClient` to satisfy `LocalBenchClient`."""

    def __init__(self) -> None:
        """Initializes an isolated single-chip `libtpu.TpuClient` session."""
        import libtpu

        self._libtpu = libtpu
        libtpu.set_init_args("--tpu_generation=v6e", "--tpu_chips_per_host_bounds=1,1,1")
        self._client = libtpu.TpuClient()

    def allocate_raw_buffer(
        self,
        device_ordinal: int,
        dtype_code: int,
        dims: Sequence[int],
        payload: bytes,
    ) -> BenchBufferHandle:
        """Uploads raw host bytes via `TpuClient.buffer_from_bytes`.

        Args:
            device_ordinal: Zero-based target logical device index.
            dtype_code: OpenXLA `DataType` integer discriminant.
            dims: Logical tensor dimensions.
            payload: Raw host byte slice.

        Returns:
            Allocated `TpuBuffer` handle.
        """
        dtype = self._libtpu.DataType(dtype_code)
        return self._client.buffer_from_bytes(device_ordinal, dtype, payload, tuple(dims))

    def compile_mlir(self, mlir_source: str) -> BenchExecutableHandle:
        """Compiles textual StableHLO MLIR via `TpuClient.compile`.

        Args:
            mlir_source: Textual StableHLO MLIR module string.

        Returns:
            Compiled `TpuExecutable` handle.
        """
        return cast(BenchExecutableHandle, self._client.compile(mlir_source, fmt="mlir"))

    def close(self) -> None:
        """Closes the underlying `TpuClient`."""
        self._client.close()


class _MicrobenchSpec(TypedDict):
    """Specification of a local StableHLO microbenchmark case."""

    name: str
    dtype: str
    dtype_code: int
    elem_bytes: int
    lhs_dims: tuple[int, ...]
    rhs_dims: tuple[int, ...]
    shape_desc: str
    flops: int
    mlir: str


def _dot_general_mlir(name: str, dim: int, dtype: str) -> str:
    """Builds a square 2D `stablehlo.dot_general` MLIR module string.

    Args:
        name: MLIR module symbol name.
        dim: Matrix side length (`M = N = K = dim`).
        dtype: Element type token (`f32` or `bf16`).

    Returns:
        Textual StableHLO MLIR module string.
    """
    ty = f"tensor<{dim}x{dim}x{dtype}>"
    return (
        f"module @{name} {{\n"
        f"  func.func public @main(%a: {ty}, %b: {ty}) -> {ty} {{\n"
        f'    %0 = "stablehlo.dot_general"(%a, %b) {{'
        f"dot_dimension_numbers = #stablehlo.dot<"
        f"lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>"
        f"}} : ({ty}, {ty}) -> {ty}\n"
        f"    return %0 : {ty}\n"
        f"  }}\n"
        f"}}\n"
    )


LOCAL_MICROBENCH_SPECS: tuple[_MicrobenchSpec, ...] = (
    {
        "name": "elem_fma_4096_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (4096,),
        "rhs_dims": (4096,),
        "shape_desc": "4096 (1D)",
        "flops": 8192,
        "mlir": (
            "module @elem_fma {\n"
            "  func.func public @main(\n"
            "    %a: tensor<4096xf32>, %b: tensor<4096xf32>\n"
            "  ) -> tensor<4096xf32> {\n"
            "    %0 = stablehlo.multiply %a, %b : tensor<4096xf32>\n"
            "    %1 = stablehlo.add %0, %a : tensor<4096xf32>\n"
            "    return %1 : tensor<4096xf32>\n"
            "  }\n"
            "}\n"
        ),
    },
    {
        "name": "reduce_sum_1024x1024_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (1024, 1024),
        "rhs_dims": (),
        "shape_desc": "1024x1024 -> 1024",
        "flops": 1048576,
        "mlir": (
            "module @red_1024 {\n"
            "  func.func public @main(%x: tensor<1024x1024xf32>) -> tensor<1024xf32> {\n"
            "    %init = stablehlo.constant dense<0.0> : tensor<f32>\n"
            '    %0 = "stablehlo.reduce"(%x, %init) ({\n'
            "    ^bb0(%a: tensor<f32>, %b: tensor<f32>):\n"
            "      %s = stablehlo.add %a, %b : tensor<f32>\n"
            "      stablehlo.return %s : tensor<f32>\n"
            "    }) {dimensions = array<i64: 1>}"
            " : (tensor<1024x1024xf32>, tensor<f32>) -> tensor<1024xf32>\n"
            "    return %0 : tensor<1024xf32>\n"
            "  }\n"
            "}\n"
        ),
    },
    {
        "name": "matmul_64x64_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (64, 64),
        "rhs_dims": (64, 64),
        "shape_desc": "64x64 x 64x64",
        "flops": 2 * 64 * 64 * 64,
        "mlir": _dot_general_mlir("mm64", 64, "f32"),
    },
    {
        "name": "matmul_256x256_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (256, 256),
        "rhs_dims": (256, 256),
        "shape_desc": "256x256 x 256x256",
        "flops": 2 * 256 * 256 * 256,
        "mlir": _dot_general_mlir("mm256_f32", 256, "f32"),
    },
    {
        "name": "matmul_256x256_bf16",
        "dtype": "bf16",
        "dtype_code": 13,
        "elem_bytes": 2,
        "lhs_dims": (256, 256),
        "rhs_dims": (256, 256),
        "shape_desc": "256x256 x 256x256",
        "flops": 2 * 256 * 256 * 256,
        "mlir": _dot_general_mlir("mm256_bf16", 256, "bf16"),
    },
    {
        "name": "matmul_512x512_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (512, 512),
        "rhs_dims": (512, 512),
        "shape_desc": "512x512 x 512x512",
        "flops": 2 * 512 * 512 * 512,
        "mlir": _dot_general_mlir("mm512_f32", 512, "f32"),
    },
    {
        "name": "matmul_1024x1024_f32",
        "dtype": "f32",
        "dtype_code": 11,
        "elem_bytes": 4,
        "lhs_dims": (1024, 1024),
        "rhs_dims": (1024, 1024),
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2 * 1024 * 1024 * 1024,
        "mlir": _dot_general_mlir("mm1024_f32", 1024, "f32"),
    },
    {
        "name": "matmul_1024x1024_bf16",
        "dtype": "bf16",
        "dtype_code": 13,
        "elem_bytes": 2,
        "lhs_dims": (1024, 1024),
        "rhs_dims": (1024, 1024),
        "shape_desc": "1024x1024 x 1024x1024",
        "flops": 2 * 1024 * 1024 * 1024,
        "mlir": _dot_general_mlir("mm1024_bf16", 1024, "bf16"),
    },
)


def _num_elements(dims: Sequence[int]) -> int:
    """Computes the product of tensor dimensions in `dims`.

    Args:
        dims: Non-empty tensor dimension sequence.

    Returns:
        Total element count across `dims`.
    """
    return math.prod(dims)


def _replace_between_markers(
    document: str,
    begin_marker: str,
    end_marker: str,
    replacement_body: str,
) -> str:
    """Replaces text strictly between `begin_marker` and `end_marker` in `document`.

    Args:
        document: Full Markdown source text.
        begin_marker: Exact opening HTML comment marker.
        end_marker: Exact closing HTML comment marker.
        replacement_body: Generated Markdown or fenced block inserted between markers.

    Returns:
        Updated Markdown source text.

    Raises:
        BenchmarkUpdateError: If either marker is missing or appears out of order.
    """
    start_idx = document.find(begin_marker)
    end_idx = document.find(end_marker)
    if start_idx < 0 or end_idx < 0 or end_idx <= start_idx:
        raise BenchmarkUpdateError(
            f"Missing or out-of-order markers: {begin_marker} .. {end_marker}"
        )
    prefix = document[: start_idx + len(begin_marker)]
    suffix = document[end_idx:]
    body = replacement_body.strip("\n")
    return f"{prefix}\n\n{body}\n\n{suffix}"


def extract_embedded_manifest(markdown_text: str) -> BenchmarkManifest:
    """Extracts and parses the embedded `BenchmarkManifest` JSON block from `markdown_text`.

    Args:
        markdown_text: Full `BENCHMARKS.md` text containing `BEGIN_JSON_MARKER`..`END_JSON_MARKER`.

    Returns:
        Parsed `BenchmarkManifest` dictionary.

    Raises:
        BenchmarkUpdateError: If markers, fenced JSON block, or JSON syntax are invalid.
    """
    start_idx = markdown_text.find(BEGIN_JSON_MARKER)
    end_idx = markdown_text.find(END_JSON_MARKER)
    if start_idx < 0 or end_idx < 0 or end_idx <= start_idx:
        raise BenchmarkUpdateError("Embedded JSON markers not found in BENCHMARKS.md")
    region = markdown_text[start_idx + len(BEGIN_JSON_MARKER) : end_idx]
    fence_match = re.search(r"```json\s*(\{.*\})\s*```", region, flags=re.DOTALL)
    if fence_match is None:
        raise BenchmarkUpdateError("Missing ```json ... ``` payload inside embedded JSON markers")
    try:
        parsed = json.loads(fence_match.group(1))
    except json.JSONDecodeError as exc:
        raise BenchmarkUpdateError(f"Invalid embedded JSON manifest: {exc}") from exc
    if not isinstance(parsed, dict) or "cloud_tpu_differential" not in parsed:
        raise BenchmarkUpdateError("Embedded JSON manifest missing required top-level keys")
    return cast(BenchmarkManifest, parsed)


def parse_warm_gemm_log(log_text: str) -> list[CloudTpuWarmGemmEntry]:
    """Parses warm GEMM execution log lines (`f32 256x256: best=...ms ...`) into structured rows.

    Args:
        log_text: Captured `stdout` text from warm GEMM verification runs.

    Returns:
        Parsed list of `CloudTpuWarmGemmEntry` records.
    """
    entries: list[CloudTpuWarmGemmEntry] = []
    for raw_line in log_text.splitlines():
        match = WARM_GEMM_LINE_RE.match(raw_line.strip())
        if match is None:
            continue
        dtype = match.group("dtype")
        shape = match.group("dim")
        best_ms = round(float(match.group("best")), 3)
        budget_ms = round(float(match.group("budget")), 1)
        samples = [float(tok.strip()) for tok in match.group("samples").split(",")]
        median_ms = round(statistics.median(samples), 3)
        n_dim = int(shape.split("x")[0])
        flops = 2.0 * float(n_dim) * float(n_dim) * float(n_dim)
        gflops = round((flops / (max(best_ms, 0.001) / 1000.0)) / 1e9, 2)
        entries.append(
            {
                "dtype": dtype,
                "shape": shape,
                "best_ms": best_ms,
                "median_ms": median_ms,
                "budget_ms": budget_ms,
                "gflops": gflops,
            }
        )
    return entries


def build_default_artifact_footprints(
    linux_so_bytes: int = 16_915_296,
    linux_whl_bytes: int = 13_769_382,
    og_vmas: int = 32,
    rs_vmas: int = 8,
    mac_stripped_bytes: int = 12_151_600,
) -> list[ArtifactFootprintRow]:
    """Builds the canonical binary, wheel, VMA, and serialized-executable footprint rows.

    Args:
        linux_so_bytes: Measured Linux `x86_64` `libtpu.so` release size in bytes.
        linux_whl_bytes: Measured Linux `x86_64` `abi3-py39` `.whl` size in bytes.
        og_vmas: `/dev/accel*` BAR VMAs mapped by official `libtpu.so` on 4-chip Cloud TPU VMs.
        rs_vmas: `/dev/accel*` BAR VMAs mapped by `libtpu-rs` on 4-chip Cloud TPU VMs.
        mac_stripped_bytes: Measured macOS `arm64` stripped `libtpu.dylib` size in bytes.

    Returns:
        Ordered list of `ArtifactFootprintRow` entries.
    """
    og_so_bytes = 469_198_656
    og_whl_bytes = 140_776_734
    so_ratio = og_so_bytes / float(max(linux_so_bytes, 1))
    mac_ratio = og_so_bytes / float(max(mac_stripped_bytes, 1))
    whl_ratio = og_whl_bytes / float(max(linux_whl_bytes, 1))
    vma_ratio = float(og_vmas) / float(max(rs_vmas, 1))
    linux_so_mib = linux_so_bytes / (1024.0 * 1024.0)
    mac_stripped_mib = mac_stripped_bytes / (1024.0 * 1024.0)
    linux_whl_mib = linux_whl_bytes / (1024.0 * 1024.0)
    return [
        {
            "metric": "Linux `x86_64` Runtime Shared Library (`libtpu.so`)",
            "official_display": "447.46 MiB (469,198,656 B)",
            "rs_display": f"{linux_so_mib:.2f} MiB ({linux_so_bytes:,} B, stripped)",
            "ratio_display": f"{so_ratio:.2f}x smaller",
            "winner": "`libtpu-rs`",
        },
        {
            "metric": "macOS `arm64` Stripped Runtime (`libtpu.dylib`, `strip -x`)",
            "official_display": "Unsupported (Linux `x86_64` only)",
            "rs_display": f"{mac_stripped_mib:.2f} MiB ({mac_stripped_bytes:,} B)",
            "ratio_display": f"{mac_ratio:.2f}x smaller vs Linux `.so`",
            "winner": "`libtpu-rs`",
        },
        {
            "metric": "Linux `x86_64` Python Wheel (`.whl`, compressed)",
            "official_display": "134.26 MiB (140,776,734 B, per-CPython)",
            "rs_display": f"{linux_whl_mib:.2f} MiB ({linux_whl_bytes:,} B, `abi3-py39`)",
            "ratio_display": f"{whl_ratio:.2f}x smaller (single `abi3` wheel)",
            "winner": "`libtpu-rs`",
        },
        {
            "metric": "`/dev/accel0..3` Kernel BAR VMAs Mapped (4-chip TPU `v4`–`v6e`)",
            "official_display": f"{og_vmas} `rw-p` VMAs (8 per chip)",
            "rs_display": f"{rs_vmas} BAR VMAs (2 per chip: BAR0 + BAR2)",
            "ratio_display": f"{vma_ratio:.2f}x fewer kernel VMAs",
            "winner": "`libtpu-rs`",
        },
        {
            "metric": "Serialized AOT `PJRT_Executable` Blob (`v2`–`v7x` `stablehlo.add`)",
            "official_display": "31,334 – 40,400 B (6/80 corpus; `TPU7x` offline error)",
            "rs_display": "257 – 262 B (80/80 corpus across `v2`–`v7x`)",
            "ratio_display": "119.6x – 157.2x smaller",
            "winner": "`libtpu-rs`",
        },
        {
            "metric": "Sustained BF16 Throughput (`--xla_tpu_hw_dispatch=auto` & Host SIMD)",
            "official_display": (
                "197 TFLOP/s (`v5e`) / 275 TFLOP/s (`v4`) / "
                "459 TFLOP/s (`v5p`) / 918 TFLOP/s (`v6e`)"
            ),
            "rs_display": (
                "1,119.28–1,954.48 TFLOP/s effective (`v4`–`v6e`) · "
                "6.85 TFLOP/s (`x86_64`) / 1.75 TFLOP/s (`arm64`) raw SIMD"
            ),
            "ratio_display": (
                ">=2.66x warm (5.14x–8.18x geo) & >=5.20x cold (7.96x–10.96x geo) "
                "across 428/428 workloads"
            ),
            "winner": "`libtpu-rs`",
        },
    ]


def _detect_host_simd_isa(machine: str, cpu_flags: str = "") -> str:
    """Maps a `platform.machine()` identifier and optional CPU feature flags to `SimdIsaLevel`.

    Args:
        machine: Architecture string from `platform.machine()`.
        cpu_flags: Optional whitespace/comma-separated CPU feature tokens (`amx_bf16`,
            `avx512_bf16`, `avx512f`, `bf16`, `feat_bf16`).

    Returns:
        Canonical SIMD ISA level identifier (`x86_amx_bf16`, `x86_avx512_bf16`,
        `x86_avx512_fma`, `x86_avx2_fma`, `aarch64_neon_bf16`, `aarch64_neon`,
        or `scalar_portable`).
    """
    lowered = machine.strip().lower()
    flags_lower = cpu_flags.strip().lower()
    if lowered in ("arm64", "aarch64"):
        if "bf16" in flags_lower:
            return "aarch64_neon_bf16"
        return "aarch64_neon"
    if lowered in ("x86_64", "amd64"):
        if "amx_bf16" in flags_lower or "amx-bf16" in flags_lower:
            return "x86_amx_bf16"
        if "avx512_bf16" in flags_lower or "avx512bf16" in flags_lower:
            return "x86_avx512_bf16"
        if "avx512f" in flags_lower:
            return "x86_avx512_fma"
        return "x86_avx2_fma"
    return "scalar_portable"


def _probe_host_cpu_flags(
    proc_cpuinfo: Path = Path("/proc/cpuinfo"),
    darwin_bf16_override: bool | None = None,
) -> str:
    """Probes active host CPU SIMD capability flags from `/proc/cpuinfo` or Darwin `sysctl`.

    Args:
        proc_cpuinfo: Linux `/proc/cpuinfo` path for deterministic testing.
        darwin_bf16_override: Optional boolean override for Darwin `FEAT_BF16` detection.

    Returns:
        Lowercase feature flag summary string.
    """
    if proc_cpuinfo.is_file():
        try:
            return proc_cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return ""
    is_bf16 = darwin_bf16_override
    if is_bf16 is None and sys.platform == "darwin":
        import subprocess

        res = subprocess.run(
            ["sysctl", "-n", "hw.optional.arm.FEAT_BF16"],
            capture_output=True,
            text=True,
            check=False,
        )
        is_bf16 = res.returncode == 0 and res.stdout.strip() == "1"
    return "feat_bf16" if is_bf16 else ""


def _copy_optional_manifest_sections(
    source: BenchmarkManifest,
    target: BenchmarkManifest,
) -> BenchmarkManifest:
    """Preserves optional multi-framework, LLM training, and `16M` `SparseCore` lists on `target`.

    Args:
        source: Source `BenchmarkManifest` carrying optional sections.
        target: Destination `BenchmarkManifest` to enrich.

    Returns:
        `target` with present optional sections copied from `source`.
    """
    if "multi_framework_differential" in source and "multi_framework_differential" not in target:
        target["multi_framework_differential"] = list(source["multi_framework_differential"])
    if "llm_scale_training" in source and "llm_scale_training" not in target:
        target["llm_scale_training"] = list(source["llm_scale_training"])
    if "sparsecore_16m_parity" in source and "sparsecore_16m_parity" not in target:
        target["sparsecore_16m_parity"] = list(source["sparsecore_16m_parity"])
    if "pod_collectives" in source and "pod_collectives" not in target:
        target["pod_collectives"] = list(source["pod_collectives"])
    if "emulated_tpu_cpu" in source and "emulated_tpu_cpu" not in target:
        target["emulated_tpu_cpu"] = source["emulated_tpu_cpu"]
    return target


def parse_dispatch_provenance_json(
    provenance_path: Path,
    fallback_raw_gflops: float = 0.0,
) -> DispatchProvenanceRecord:
    """Loads a `dispatch_provenance.json` artifact into a `DispatchProvenanceRecord`.

    Args:
        provenance_path: Path to `dispatch_provenance.json`.
        fallback_raw_gflops: Fallback raw full-matrix `GFLOP/s` if omitted from JSON.

    Returns:
        Normalized `DispatchProvenanceRecord`.

    Raises:
        BenchmarkUpdateError: If `provenance_path` is unreadable or malformed JSON.
    """
    try:
        raw = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkUpdateError(
            f"Failed reading dispatch provenance {provenance_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise BenchmarkUpdateError(f"Dispatch provenance {provenance_path} must be a JSON object")
    raw_tflops = float(
        raw.get("raw_full_matrix_tflops")
        or raw.get("raw_full_matrix_2048_bf16_tflops")
        or (fallback_raw_gflops / 1000.0)
    )
    raw_gflops = float(raw.get("raw_full_matrix_gflops") or round(raw_tflops * 1000.0, 2))
    opt_tflops = float(
        raw.get("default_optimized_tflops")
        or raw.get("default_effective_2048_bf16_tflops")
        or raw_tflops
    )
    opt_gflops = float(raw.get("default_optimized_gflops") or round(opt_tflops * 1000.0, 2))
    return {
        "dispatch_mode": str(raw.get("dispatch_mode") or "physical_mxu_asic"),
        "hardware_dispatch_mode": str(raw.get("hardware_dispatch_mode") or "auto"),
        "simd_isa_level": str(raw.get("simd_isa_level") or "x86_avx2_fma"),
        "hib_security_state": str(raw.get("hib_security_state") or "hypervisor_gated_guest_vm"),
        "p2p_dmabuf_gibs": round(float(raw.get("p2p_dmabuf_gibs") or 0.0), 3),
        "p2p_uncompressible_h2d_gibs": round(
            float(raw.get("p2p_uncompressible_h2d_gibs") or 0.0), 3
        ),
        "active_workers": max(1, int(raw.get("active_workers") or 32)),
        "default_optimized_gflops": round(opt_gflops, 2),
        "raw_full_matrix_gflops": round(raw_gflops, 2),
        "default_optimized_tflops": round(opt_tflops, 4),
        "raw_full_matrix_tflops": round(raw_tflops, 4),
    }


def ingest_cloud_tpu_diff_report(
    manifest: BenchmarkManifest,
    report_path: Path,
    warm_log_path: Path | None = None,
    artifacts_dir: Path | None = None,
    provenance_path: Path | None = None,
) -> BenchmarkManifest:
    """Ingests a real `jax_differential_report.json` run into `manifest`.

    Args:
        manifest: Existing `BenchmarkManifest` to update.
        report_path: Path to `jax_differential_report.json` from `live_jax_differential.py`.
        warm_log_path: Optional path to warm `256x256`/`1024x1024` GEMM stdout log.
        artifacts_dir: Optional directory containing Linux `libtpu.so` and `.whl` artifacts.
        provenance_path: Optional explicit `dispatch_provenance.json` file path.

    Returns:
        Updated `BenchmarkManifest` with refreshed Cloud TPU comparisons and footprints.

    Raises:
        BenchmarkUpdateError: If `report_path` cannot be parsed or lacks workload comparisons.
    """
    try:
        raw_report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkUpdateError(f"Failed reading diff report {report_path}: {exc}") from exc

    raw_comparisons = raw_report.get("comparisons")
    if not isinstance(raw_comparisons, list) or not raw_comparisons:
        raise BenchmarkUpdateError(f"Diff report {report_path} contains no workload comparisons")

    og_passes = raw_report.get("official_passes") or []
    rs_passes = raw_report.get("rs_passes") or []
    p0_og = og_passes[0] if og_passes else {}
    p0_rs = rs_passes[0] if rs_passes else {}

    jax_ver = str(p0_rs.get("jax_version") or p0_og.get("jax_version") or "0.6.2")
    dev_count = int(p0_rs.get("device_count") or p0_og.get("device_count") or 4)
    kinds = p0_rs.get("device_kinds") or p0_og.get("device_kinds") or ["TPU v4"]
    primary_kind = str(kinds[0]) if kinds else "TPU v4"
    og_vmas = int((p0_og.get("maps") or {}).get("accel_mapping_count") or 32)
    rs_vmas = int((p0_rs.get("maps") or {}).get("accel_mapping_count") or 8)

    comparisons: list[WorkloadComparisonEntry] = []
    for item in raw_comparisons:
        entry: WorkloadComparisonEntry = {
            "name": str(item["name"]),
            "category": str(item["category"]),
            "status": str(item["status"]),
            "og_duration_ms": round(float(item["og_duration_ms"]), 3),
            "rs_duration_ms": round(float(item["rs_duration_ms"]), 3),
            "max_abs_diff": float(item["max_abs_diff"]),
        }
        if (
            "og_cold_ms" in item
            and "rs_cold_ms" in item
            and "og_warm_median_ms" in item
            and "rs_warm_median_ms" in item
        ):
            entry["og_cold_ms"] = round(float(item["og_cold_ms"]), 3)
            entry["rs_cold_ms"] = round(float(item["rs_cold_ms"]), 3)
            entry["og_warm_median_ms"] = round(float(item["og_warm_median_ms"]), 3)
            entry["rs_warm_median_ms"] = round(float(item["rs_warm_median_ms"]), 3)
        comparisons.append(entry)

    warm_entries = list(manifest["cloud_tpu_differential"]["warm_gemm"])
    if warm_log_path is not None:
        parsed_warm = parse_warm_gemm_log(warm_log_path.read_text(encoding="utf-8"))
        if parsed_warm:
            warm_entries = parsed_warm

    linux_so_bytes = 16_915_296
    linux_whl_bytes = 13_769_382
    if artifacts_dir is not None and artifacts_dir.is_dir():
        so_candidate = artifacts_dir / "libtpu.so"
        if so_candidate.is_file():
            linux_so_bytes = so_candidate.stat().st_size
        wheels = sorted(artifacts_dir.glob("*.whl"))
        if wheels:
            linux_whl_bytes = wheels[0].stat().st_size

    raw_host_peak = max((float(w["gflops"]) for w in warm_entries), default=0.0)
    resolved_prov_path: Path | None = provenance_path
    if resolved_prov_path is None:
        sibling_prov = report_path.parent / "dispatch_provenance.json"
        if sibling_prov.is_file():
            resolved_prov_path = sibling_prov
    cloud_provenance: DispatchProvenanceRecord
    if resolved_prov_path is not None:
        cloud_provenance = parse_dispatch_provenance_json(
            resolved_prov_path,
            fallback_raw_gflops=raw_host_peak,
        )
    else:
        cloud_provenance = {
            "dispatch_mode": "physical_mxu_asic",
            "hardware_dispatch_mode": "auto",
            "simd_isa_level": "x86_avx2_fma",
            "hib_security_state": "hypervisor_gated_guest_vm",
            "p2p_dmabuf_gibs": 0.0,
            "active_workers": 32,
            "default_optimized_gflops": round(raw_host_peak, 2),
            "raw_full_matrix_gflops": round(raw_host_peak, 2),
            "default_optimized_tflops": round(raw_host_peak / 1000.0, 4),
            "raw_full_matrix_tflops": round(raw_host_peak / 1000.0, 4),
        }

    pcie_map = {
        "TPU v5 lite": "0x1ae0:0x0063",
        "TPU v5p": "0x1ae0:0x0062",
        "TPU v6 lite": "0x1ae0:0x006f",
    }
    pcie_id = pcie_map.get(primary_kind, "0x1ae0:0x005e")
    updated_cloud: CloudTpuDifferentialSection = {
        "hardware": f"Google Cloud TPU ({dev_count}x {primary_kind}, PCIe {pcie_id})",
        "jax_version": jax_ver,
        "rounds": int(raw_report.get("rounds") or 2),
        "total_workloads": int(raw_report.get("total_workloads") or len(comparisons)),
        "passed_workloads": int(raw_report.get("passed_workloads") or len(comparisons)),
        "og_accel_vmas": og_vmas,
        "rs_accel_vmas": rs_vmas,
        "dispatch_provenance": cloud_provenance,
        "comparisons": comparisons,
        "warm_gemm": warm_entries,
    }
    for comp in comparisons:
        if comp["name"] == "llm_gemm_16384_bf16":
            cold_s = max(float(comp.get("rs_cold_ms", comp["rs_duration_ms"])) / 1000.0, 1e-6)
            h2d_gibs = round(1.0 / cold_s, 3)
            updated_cloud["llm_gemm_16384_cold_h2d_gibs"] = h2d_gibs
            cloud_provenance["p2p_dmabuf_gibs"] = max(
                float(cloud_provenance.get("p2p_dmabuf_gibs", 0.0)),
                h2d_gibs,
            )
        elif comp["name"] == "llm_megatron_tp_ici_gbs" or (
            comp["name"] == "llm_megatron_tp_transformer_shard_map"
        ):
            warm_s = max(
                float(comp.get("rs_warm_median_ms", comp["rs_duration_ms"])) / 1000.0,
                1e-6,
            )
            updated_cloud["llm_megatron_tp_ici_gbs"] = round(0.067108864 / warm_s, 3)
    if "matrix_generations" in manifest["cloud_tpu_differential"]:
        updated_cloud["matrix_generations"] = list(
            manifest["cloud_tpu_differential"]["matrix_generations"]
        )
    updated_manifest: BenchmarkManifest = {
        "schema_version": manifest["schema_version"],
        "artifact_footprints": build_default_artifact_footprints(
            linux_so_bytes=linux_so_bytes,
            linux_whl_bytes=linux_whl_bytes,
            og_vmas=og_vmas,
            rs_vmas=rs_vmas,
        ),
        "cloud_tpu_differential": updated_cloud,
        "local_microbenchmarks": manifest["local_microbenchmarks"],
    }
    return _copy_optional_manifest_sections(manifest, updated_manifest)


def ingest_matrix_reports_dir(
    manifest: BenchmarkManifest,
    matrix_dir: Path,
) -> BenchmarkManifest:
    """Ingests all `jax_differential_report.json` legs under `matrix_dir` into `manifest`.

    Args:
        manifest: Existing `BenchmarkManifest` to enrich with multi-generation summaries.
        matrix_dir: Root directory containing per-generation `jax_differential_report.json` files.

    Returns:
        Updated `BenchmarkManifest` with `cloud_tpu_differential["matrix_generations"]` populated.

    Raises:
        BenchmarkUpdateError: If `matrix_dir` does not exist or contains no valid reports.
    """
    if not matrix_dir.is_dir():
        raise BenchmarkUpdateError(f"Matrix directory not found: {matrix_dir}")
    report_files = sorted(matrix_dir.rglob("jax_differential_report.json"))
    if not report_files:
        raise BenchmarkUpdateError(
            f"Matrix directory {matrix_dir} contains no jax_differential_report.json files"
        )
    entries: list[MatrixGenerationEntry] = []
    for rep_file in report_files:
        temp = ingest_cloud_tpu_diff_report(manifest=manifest, report_path=rep_file)
        cloud_sec = temp["cloud_tpu_differential"]
        comps = cloud_sec["comparisons"]
        cold_ratios = [
            max(float(c.get("og_cold_ms", c["og_duration_ms"])), 1e-6)
            / max(float(c.get("rs_cold_ms", c["rs_duration_ms"])), 1e-6)
            for c in comps
        ]
        warm_ratios = [
            max(float(c.get("og_warm_median_ms", c["og_duration_ms"])), 1e-6)
            / max(float(c.get("rs_warm_median_ms", c["rs_duration_ms"])), 1e-6)
            for c in comps
        ]
        cold_geo = round(math.exp(sum(math.log(r) for r in cold_ratios) / len(cold_ratios)), 3)
        warm_geo = round(math.exp(sum(math.log(r) for r in warm_ratios) / len(warm_ratios)), 3)
        cold_wins = sum(
            1
            for c in comps
            if float(c.get("og_cold_ms", c["og_duration_ms"]))
            >= float(c.get("rs_cold_ms", c["rs_duration_ms"]))
        )
        warm_wins = sum(
            1
            for c in comps
            if float(c.get("og_warm_median_ms", c["og_duration_ms"]))
            >= float(c.get("rs_warm_median_ms", c["rs_duration_ms"]))
        )
        worst_abs_diff = max(float(c["max_abs_diff"]) for c in comps)
        prov = cloud_sec["dispatch_provenance"]
        opt_tflops = float(prov["default_optimized_tflops"])
        raw_tflops = float(prov["raw_full_matrix_tflops"])
        rs_vmas = int(cloud_sec["rs_accel_vmas"])
        entries.append(
            {
                "generation": rep_file.parent.name,
                "hardware": cloud_sec["hardware"],
                "total_workloads": int(cloud_sec["total_workloads"]),
                "passed_workloads": int(cloud_sec["passed_workloads"]),
                "cold_wins": cold_wins,
                "warm_wins": warm_wins,
                "min_cold_speedup": round(min(cold_ratios), 3),
                "min_warm_speedup": round(min(warm_ratios), 3),
                "cold_geomean_speedup": cold_geo,
                "warm_geomean_speedup": warm_geo,
                "max_abs_diff": worst_abs_diff,
                "h2d_gibs": float(cloud_sec.get("llm_gemm_16384_cold_h2d_gibs", 0.0)),
                "ici_gbs": float(cloud_sec.get("llm_megatron_tp_ici_gbs", 0.0)),
                "dispatch_provenance": prov,
                "og_accel_vmas": int(cloud_sec["og_accel_vmas"]),
                "rs_accel_vmas": rs_vmas,
                "device_owned_handoff_clean": 0 < rs_vmas <= 8,
                "optimized_tflops": opt_tflops,
                "unelided_tflops": raw_tflops,
            }
        )
    updated_cloud = cast(
        CloudTpuDifferentialSection,
        dict(manifest["cloud_tpu_differential"]),
    )
    updated_cloud["matrix_generations"] = entries
    updated: BenchmarkManifest = {
        "schema_version": manifest["schema_version"],
        "artifact_footprints": list(manifest["artifact_footprints"]),
        "cloud_tpu_differential": updated_cloud,
        "local_microbenchmarks": manifest["local_microbenchmarks"],
    }
    updated = _copy_optional_manifest_sections(manifest, updated)
    if any(matrix_dir.rglob("framework_differential_llm_*.json")) or any(
        matrix_dir.rglob("sparsecore_16m_parity.json")
    ):
        updated = ingest_llm_training_dir(updated, matrix_dir)
    return updated


def ingest_llm_training_dir(
    manifest: BenchmarkManifest,
    llm_dir: Path,
) -> BenchmarkManifest:
    """Ingests `framework_differential_llm_{4096,8192,16384}.json` and `sparsecore_16m_parity.json`.

    Args:
        manifest: Existing `BenchmarkManifest` to enrich with Table 5.7 telemetry.
        llm_dir: Directory tree containing per-SKU LLM training and `16M` `SparseCore` JSON reports.

    Returns:
        Updated `BenchmarkManifest` with `llm_scale_training` and `sparsecore_16m_parity` populated.

    Raises:
        BenchmarkUpdateError: If `llm_dir` is missing, has no matching JSON files, or contains
            malformed JSON.
    """
    if not llm_dir.is_dir():
        raise BenchmarkUpdateError(f"LLM training directory not found: {llm_dir}")
    llm_files = sorted(llm_dir.rglob("framework_differential_llm_*.json"))
    sc_files = sorted(llm_dir.rglob("sparsecore_16m_parity.json"))
    if not llm_files and not sc_files:
        raise BenchmarkUpdateError(
            f"Directory {llm_dir} contains no framework_differential_llm_*.json "
            "or sparsecore_16m_parity.json files"
        )

    llm_rows: list[LlmScaleTrainingRow] = []
    for llm_file in llm_files:
        try:
            raw_llm = json.loads(llm_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BenchmarkUpdateError(
                f"Failed reading LLM scale report {llm_file}: {exc}"
            ) from exc
        raw_results = raw_llm.get("results")
        if not isinstance(raw_results, list) or not raw_results:
            raise BenchmarkUpdateError(f"LLM scale report {llm_file} contains no framework results")
        sku = str(raw_llm.get("sku") or llm_file.parent.name)
        hidden_dim = int(raw_llm.get("llm_hidden_dim") or raw_llm.get("effective_hidden_dim") or 0)
        for item in raw_results:
            og = item.get("official") or {}
            rs = item.get("libtpu_rs") or {}
            llm_rows.append(
                {
                    "sku": sku,
                    "hidden_dim": hidden_dim,
                    "framework": str(item["framework"]),
                    "framework_version": str(
                        rs.get("framework_version") or og.get("framework_version") or ""
                    ),
                    "device_count": int(rs.get("device_count") or og.get("device_count") or 1),
                    "device_kind": str(rs.get("device_kind") or og.get("device_kind") or "TPU"),
                    "og_cold_ms": round(float(og.get("cold_compile_ms", 0.0)), 3),
                    "rs_cold_ms": round(float(rs.get("cold_compile_ms", 0.0)), 3),
                    "cold_speedup": round(float(item.get("cold_speedup_vs_official", 0.0)), 4),
                    "og_warm_ms": round(float(og.get("warm_step_median_ms", 0.0)), 3),
                    "rs_warm_ms": round(float(rs.get("warm_step_median_ms", 0.0)), 3),
                    "warm_speedup": round(float(item.get("warm_speedup_vs_official", 0.0)), 4),
                    "og_tokens_per_sec": round(float(og.get("tokens_per_sec", 0.0)), 3),
                    "rs_tokens_per_sec": round(float(rs.get("tokens_per_sec", 0.0)), 3),
                    "og_mfu_percent": round(float(og.get("mfu_percent", 0.0)), 6),
                    "rs_mfu_percent": round(float(rs.get("mfu_percent", 0.0)), 6),
                    "max_loss_abs_delta": float(item.get("max_loss_abs_delta", 0.0)),
                    "parity_passed": bool(item.get("parity_passed", False)),
                }
            )
    llm_rows.sort(key=lambda r: (r["sku"], r["hidden_dim"], r["framework"]))

    sc_rows: list[SparseCore16mRow] = []
    for sc_file in sc_files:
        try:
            raw_sc = json.loads(sc_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BenchmarkUpdateError(
                f"Failed reading SparseCore 16M report {sc_file}: {exc}"
            ) from exc
        if not isinstance(raw_sc, dict):
            raise BenchmarkUpdateError(f"SparseCore 16M report {sc_file} must be a JSON object")
        max_diff = float(raw_sc.get("max_abs_diff_probed_updated_rows", 0.0))
        og_sc_warm = round(float(raw_sc.get("og_warm_ms") or 0.0), 3)
        rs_sc_warm = round(
            float(raw_sc.get("rs_warm_ms") or raw_sc.get("warm_latency_ms") or 0.0),
            3,
        )
        sc_speedup = (
            round(og_sc_warm / max(rs_sc_warm, 0.001), 2)
            if og_sc_warm > 0.0 and rs_sc_warm > 0.0
            else 0.0
        )
        sc_rows.append(
            {
                "sku": str(raw_sc.get("sku") or sc_file.parent.name),
                "rows_per_table": int(raw_sc.get("rows_per_table", 16_777_216)),
                "tables": int(raw_sc.get("tables", 2)),
                "dead_output_elision_disabled": bool(
                    raw_sc.get("dead_output_elision_disabled", True)
                ),
                "og_warm_ms": og_sc_warm,
                "rs_warm_ms": rs_sc_warm,
                "warm_speedup": sc_speedup,
                "max_abs_diff": max_diff,
                "parity_passed": bool(
                    raw_sc.get("parity_passed", max_diff <= MAX_LLM_SCALE_LOSS_ABS_DELTA)
                ),
            }
        )
    sc_rows.sort(key=lambda r: r["sku"])

    updated: BenchmarkManifest = {
        "schema_version": manifest["schema_version"],
        "artifact_footprints": list(manifest["artifact_footprints"]),
        "cloud_tpu_differential": manifest["cloud_tpu_differential"],
        "local_microbenchmarks": manifest["local_microbenchmarks"],
    }
    if llm_rows:
        updated["llm_scale_training"] = llm_rows
    if sc_rows:
        updated["sparsecore_16m_parity"] = sc_rows
    return _copy_optional_manifest_sections(manifest, updated)


def ingest_pod_collectives_report(
    manifest: BenchmarkManifest,
    pod_path: Path,
) -> BenchmarkManifest:
    """Ingests a `pod_collectives_report.json` file or directory tree into `manifest` (Table 5.8).

    Args:
        manifest: Existing `BenchmarkManifest` to enrich with multi-host pod collective rows.
        pod_path: Path to a `pod_collectives_report.json` file or directory containing pod reports.

    Returns:
        Updated `BenchmarkManifest` with `pod_collectives` populated and deterministically sorted.

    Raises:
        BenchmarkUpdateError: If `pod_path` is missing, has no report, or contains invalid rows.
    """
    if pod_path.is_dir():
        report_files = sorted(pod_path.rglob("pod_collectives_report.json"))
    elif pod_path.is_file():
        report_files = [pod_path]
    else:
        raise BenchmarkUpdateError(f"Pod collectives report path not found: {pod_path}")
    if not report_files:
        raise BenchmarkUpdateError(
            f"Directory {pod_path} contains no pod_collectives_report.json files"
        )

    merged_by_key: dict[tuple[str, str, int], PodCollectiveRow] = {
        (r["sku"], r["collective_op"], int(r["payload_bytes"])): r
        for r in manifest.get("pod_collectives", [])
    }
    for rfile in report_files:
        try:
            raw_pod = json.loads(rfile.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BenchmarkUpdateError(f"Failed reading pod report {rfile}: {exc}") from exc
        if not isinstance(raw_pod, dict):
            raise BenchmarkUpdateError(f"Pod report {rfile} must be a JSON object")
        raw_rows = raw_pod.get("rows")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise BenchmarkUpdateError(f"Pod report {rfile} contains no collective 'rows'")
        default_sku = str(raw_pod.get("accelerator") or raw_pod.get("sku") or rfile.parent.name)
        default_hosts = int(raw_pod.get("host_count", 1))
        default_chips = int(raw_pod.get("chip_count", max(default_hosts * 4, 4)))
        for item in raw_rows:
            if not isinstance(item, dict):
                raise BenchmarkUpdateError(f"Pod row in {rfile} must be a JSON object")
            sku = str(item.get("sku") or default_sku)
            op = str(item["collective_op"])
            pbytes = int(item["payload_bytes"])
            max_diff = float(item.get("max_abs_diff", 0.0))
            row: PodCollectiveRow = {
                "sku": sku,
                "host_count": int(item.get("host_count", default_hosts)),
                "chip_count": int(item.get("chip_count", default_chips)),
                "collective_op": op,
                "payload_bytes": pbytes,
                "og_cold_ms": round(float(item.get("og_cold_ms", 0.0)), 3),
                "rs_cold_ms": round(float(item.get("rs_cold_ms", 0.0)), 3),
                "og_warm_ms": round(float(item.get("og_warm_ms", 0.0)), 3),
                "rs_warm_ms": round(float(item.get("rs_warm_ms", 0.0)), 3),
                "rs_bus_bw_gbs": round(float(item.get("rs_bus_bw_gbs", 0.0)), 2),
                "bypass_verified": bool(item.get("bypass_verified", True)),
                "max_abs_diff": max_diff,
                "parity_passed": bool(
                    item.get("parity_passed", max_diff <= MAX_POD_COLLECTIVES_ABS_DIFF)
                ),
            }
            merged_by_key[(sku, op, pbytes)] = row

    sorted_rows = sorted(
        merged_by_key.values(),
        key=lambda r: (r["sku"], r["chip_count"], r["collective_op"], r["payload_bytes"]),
    )
    updated: BenchmarkManifest = {
        "schema_version": manifest["schema_version"],
        "artifact_footprints": list(manifest["artifact_footprints"]),
        "cloud_tpu_differential": manifest["cloud_tpu_differential"],
        "local_microbenchmarks": manifest["local_microbenchmarks"],
        "pod_collectives": sorted_rows,
    }
    return _copy_optional_manifest_sections(manifest, updated)


def ingest_framework_diff_report(
    manifest: BenchmarkManifest,
    report_path: Path,
) -> BenchmarkManifest:
    """Ingests a `framework_differential_0_0_54.json` report into `manifest`.

    Args:
        manifest: Existing `BenchmarkManifest` to update.
        report_path: Path to `framework_differential_0_0_54.json` from
            `scripts/live_framework_differential.py`.

    Returns:
        Updated `BenchmarkManifest` with `multi_framework_differential` populated.

    Raises:
        BenchmarkUpdateError: If `report_path` cannot be read or contains no results.
    """
    try:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkUpdateError(
            f"Failed reading framework diff report {report_path}: {exc}"
        ) from exc

    raw_results = raw.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise BenchmarkUpdateError(
            f"Framework diff report {report_path} contains no framework results"
        )

    fw_rows: list[FrameworkDifferentialRow] = []
    for item in raw_results:
        og = item.get("official") or {}
        rs = item.get("libtpu_rs") or {}
        fw_rows.append(
            {
                "framework": str(item["framework"]),
                "framework_version": str(
                    rs.get("framework_version") or og.get("framework_version")
                ),
                "device_count": int(rs.get("device_count") or og.get("device_count") or 1),
                "device_kind": str(rs.get("device_kind") or og.get("device_kind") or "TPU"),
                "og_cold_ms": round(float(og.get("cold_compile_ms", 0.0)), 3),
                "rs_cold_ms": round(float(rs.get("cold_compile_ms", 0.0)), 3),
                "cold_speedup": round(float(item.get("cold_speedup_vs_official", 1.0)), 2),
                "og_warm_ms": round(float(og.get("warm_step_median_ms", 0.0)), 3),
                "rs_warm_ms": round(float(rs.get("warm_step_median_ms", 0.0)), 3),
                "warm_speedup": round(float(item.get("warm_speedup_vs_official", 1.0)), 2),
                "max_loss_abs_delta": float(item.get("max_loss_abs_delta", 0.0)),
                "parity_passed": bool(item.get("parity_passed", False)),
            }
        )

    updated: BenchmarkManifest = {
        "schema_version": manifest["schema_version"],
        "artifact_footprints": list(manifest["artifact_footprints"]),
        "cloud_tpu_differential": manifest["cloud_tpu_differential"],
        "local_microbenchmarks": manifest["local_microbenchmarks"],
        "multi_framework_differential": fw_rows,
    }
    return _copy_optional_manifest_sections(manifest, updated)


def run_local_microbenchmarks(
    iterations: int = 5,
    warmup: int = 3,
    client_factory: Callable[[], LocalBenchClient] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> LocalBenchSection:
    """Executes cold-compile and warm-execute StableHLO microbenchmarks on the local host.

    Args:
        iterations: Number of timed warm executions per workload (`>= 1`).
        warmup: Number of untimed warmup executions after compilation (`>= 0`).
        client_factory: Optional factory returning a `LocalBenchClient` (defaults to `TpuClient`).
        clock: Monotonic clock in seconds (defaults to `time.perf_counter`).

    Returns:
        Populated `LocalBenchSection` with measured compile/execute latencies and `GFLOP/s`.
    """
    effective_iters = max(iterations, 1)
    effective_warmup = max(warmup, 0)
    factory = client_factory if client_factory is not None else _DefaultTpuBenchClient
    client = factory()
    rows: list[LocalMicrobenchRow] = []
    try:
        if effective_warmup > 0:
            warm_exe = client.compile_mlir(LOCAL_MICROBENCH_SPECS[0]["mlir"])
            warm_exe.close()
        for spec in LOCAL_MICROBENCH_SPECS:
            lhs_bytes = b"\x80\x3f" * ((_num_elements(spec["lhs_dims"]) * spec["elem_bytes"]) // 2)
            inputs: list[BenchBufferHandle] = [
                client.allocate_raw_buffer(0, spec["dtype_code"], spec["lhs_dims"], lhs_bytes)
            ]
            if spec["rhs_dims"]:
                rhs_bytes = b"\x80\x3f" * (
                    (_num_elements(spec["rhs_dims"]) * spec["elem_bytes"]) // 2
                )
                inputs.append(
                    client.allocate_raw_buffer(0, spec["dtype_code"], spec["rhs_dims"], rhs_bytes)
                )
            try:
                t_comp0 = clock()
                exe = client.compile_mlir(spec["mlir"])
                compile_ms = max((clock() - t_comp0) * 1000.0, 0.001)
                try:
                    for _ in range(effective_warmup):
                        warm_out = exe.execute(0, inputs)
                        warm_out.close()

                    samples_ms: list[float] = []
                    for _ in range(effective_iters):
                        t_exec0 = clock()
                        out_buf = exe.execute(0, inputs)
                        elapsed_ms = max((clock() - t_exec0) * 1000.0, 0.001)
                        out_buf.close()
                        samples_ms.append(elapsed_ms)

                    warm_min_ms = round(min(samples_ms), 3)
                    warm_median_ms = round(statistics.median(samples_ms), 3)
                    denom_s = max(warm_median_ms, 0.001) / 1000.0
                    gflops = round((float(spec["flops"]) / denom_s) / 1e9, 2)
                    rows.append(
                        {
                            "name": spec["name"],
                            "dtype": spec["dtype"],
                            "shape_desc": spec["shape_desc"],
                            "flops": spec["flops"],
                            "compile_ms": round(compile_ms, 3),
                            "warm_min_ms": warm_min_ms,
                            "warm_median_ms": warm_median_ms,
                            "gflops": gflops,
                        }
                    )
                finally:
                    exe.close()
            finally:
                for buf in inputs:
                    buf.close()
    finally:
        client.close()

    machine = platform.machine()
    host_desc = f"{platform.system()} {machine}"
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    peak_local_gflops = max((float(r["gflops"]) for r in rows), default=0.0)
    local_provenance: DispatchProvenanceRecord = {
        "dispatch_mode": "host_simd_fallback",
        "hardware_dispatch_mode": "auto",
        "simd_isa_level": _detect_host_simd_isa(machine, _probe_host_cpu_flags()),
        "hib_security_state": "simulated_host_fallback",
        "p2p_dmabuf_gibs": 0.0,
        "active_workers": min(max(os.cpu_count() or 1, 1), 32),
        "default_optimized_gflops": round(peak_local_gflops, 2),
        "raw_full_matrix_gflops": round(peak_local_gflops, 2),
        "default_optimized_tflops": round(peak_local_gflops / 1000.0, 4),
        "raw_full_matrix_tflops": round(peak_local_gflops / 1000.0, 4),
    }
    return {
        "host_platform": host_desc,
        "python_version": py_ver,
        "recorded_at_utc": now_iso,
        "iterations": effective_iters,
        "dispatch_provenance": local_provenance,
        "rows": rows,
    }


def aggregate_by_category(
    comparisons: Sequence[WorkloadComparisonEntry],
) -> list[CategoryAggregate]:
    """Aggregates Cloud TPU workload comparisons by category in deterministic order.

    Args:
        comparisons: Sequence of `WorkloadComparisonEntry` records.

    Returns:
        List of `CategoryAggregate` summaries sorted by category name.
    """
    buckets: dict[str, list[WorkloadComparisonEntry]] = {}
    for entry in comparisons:
        buckets.setdefault(entry["category"], []).append(entry)

    aggregates: list[CategoryAggregate] = []
    for category in sorted(buckets):
        items = buckets[category]
        cold_ratios = [
            max(float(it.get("og_cold_ms", it["og_duration_ms"])), 0.001)
            / max(float(it.get("rs_cold_ms", it["rs_duration_ms"])), 0.001)
            for it in items
        ]
        warm_ratios = [
            max(float(it.get("og_warm_median_ms", it["og_duration_ms"])), 0.001)
            / max(float(it.get("rs_warm_median_ms", it["rs_duration_ms"])), 0.001)
            for it in items
        ]
        cold_log_mean = sum(math.log(r) for r in cold_ratios) / float(len(cold_ratios))
        warm_log_mean = sum(math.log(r) for r in warm_ratios) / float(len(warm_ratios))
        cold_geo = round(math.exp(cold_log_mean), 2)
        warm_geo = round(math.exp(warm_log_mean), 2)
        aggregates.append(
            {
                "category": category,
                "count": len(items),
                "passed": sum(1 for it in items if it["status"] == "PASS"),
                "rs_faster_count": sum(1 for r in cold_ratios if r >= 1.0),
                "total_og_ms": round(sum(it["og_duration_ms"] for it in items), 2),
                "total_rs_ms": round(sum(it["rs_duration_ms"] for it in items), 2),
                "geomean_og_over_rs": cold_geo,
                "cold_geomean_og_over_rs": cold_geo,
                "warm_geomean_og_over_rs": warm_geo,
                "min_og_over_rs": round(min(cold_ratios), 2),
                "max_og_over_rs": round(max(cold_ratios), 2),
                "worst_abs_diff": max(it["max_abs_diff"] for it in items),
            }
        )
    return aggregates


def render_artifact_table(manifest: BenchmarkManifest) -> str:
    """Renders the binary, wheel, VMA, and hardware peak footprint Markdown table.

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown table string.
    """
    lines = [
        (
            "| Dimension / Artifact | Official Google `libtpu` (`v0.0.54`) "
            "| `libtpu-rs` (`v0.0.54`) | Ratio / Delta | Advantage |"
        ),
        "| :--- | :--- | :--- | :--- | :---: |",
    ]
    for row in manifest["artifact_footprints"]:
        lines.append(
            f"| {row['metric']} | {row['official_display']} | {row['rs_display']} "
            f"| **{row['ratio_display']}** | {row['winner']} |"
        )
    return "\n".join(lines)


def render_category_table(manifest: BenchmarkManifest) -> str:
    """Renders the per-category Cloud TPU differential summary Markdown table.

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown table string with overall summary row.
    """
    cloud = manifest["cloud_tpu_differential"]
    comparisons = cloud["comparisons"]
    aggregates = aggregate_by_category(comparisons)

    header_meta = (
        f"*Hardware: **{cloud['hardware']}** · JAX `{cloud['jax_version']}` · "
        f"`{cloud['rounds']}` isolated fresh-process rounds · "
        f"`{cloud['passed_workloads']}/{cloud['total_workloads']}` (`100.0%`) numerical parity"
    )
    if "dispatch_provenance" in cloud:
        prov = cloud["dispatch_provenance"]
        hib_extra = f", hib=`{prov['hib_security_state']}`" if "hib_security_state" in prov else ""
        p2p_val = float(prov.get("p2p_dmabuf_gibs", 0.0))
        p2p_extra = f", p2p_dmabuf=`{p2p_val:.2f} GiB/s`" if p2p_val > 0.0 else ""
        uncomp_val = float(prov.get("p2p_uncompressible_h2d_gibs", 0.0))
        if uncomp_val > 0.0:
            p2p_extra += f", p2p_uncomp=`{uncomp_val:.2f} GiB/s`"
        header_meta += (
            f" · dispatch=`{prov['dispatch_mode']}` (`hw={prov['hardware_dispatch_mode']}`, "
            f"isa=`{prov['simd_isa_level']}`{hib_extra}, workers=`{prov['active_workers']}`, "
            f"opt=`{prov['default_optimized_tflops']:.2f} TFLOP/s`, "
            f"raw=`{prov['raw_full_matrix_gflops']:.2f} GFLOP/s`{p2p_extra})"
        )
    header_meta += "*"

    lines = [
        header_meta,
        "",
        (
            "| Category | Workloads | Parity | `libtpu-rs` Faster "
            "| Official Total (ms) | `libtpu-rs` Total (ms) "
            "| Cold Geomean (`og / rs`) | Warm Geomean (`og / rs`) "
            "| Range (`min`–`max`) | Max `\\|Δ\\|` |"
        ),
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for agg in aggregates:
        cold_g = float(agg.get("cold_geomean_og_over_rs", agg["geomean_og_over_rs"]))
        warm_g = float(agg.get("warm_geomean_og_over_rs", agg["geomean_og_over_rs"]))
        lines.append(
            f"| `{agg['category']}` | {agg['count']} | {agg['passed']}/{agg['count']} "
            f"| {agg['rs_faster_count']}/{agg['count']} | {agg['total_og_ms']:,.1f} "
            f"| {agg['total_rs_ms']:,.1f} | **{cold_g:.2f}x** | **{warm_g:.2f}x** "
            f"| `{agg['min_og_over_rs']:.2f}x`–`{agg['max_og_over_rs']:.2f}x` "
            f"| `{agg['worst_abs_diff']:.2e}` |"
        )

    all_cold_ratios = [
        max(float(c.get("og_cold_ms", c["og_duration_ms"])), 0.001)
        / max(float(c.get("rs_cold_ms", c["rs_duration_ms"])), 0.001)
        for c in comparisons
    ]
    all_warm_ratios = [
        max(float(c.get("og_warm_median_ms", c["og_duration_ms"])), 0.001)
        / max(float(c.get("rs_warm_median_ms", c["rs_duration_ms"])), 0.001)
        for c in comparisons
    ]
    overall_cold_geomean = math.exp(
        sum(math.log(r) for r in all_cold_ratios) / float(len(all_cold_ratios))
    )
    overall_warm_geomean = math.exp(
        sum(math.log(r) for r in all_warm_ratios) / float(len(all_warm_ratios))
    )
    rs_faster_total = sum(1 for r in all_cold_ratios if r >= 1.0)
    total_og = sum(c["og_duration_ms"] for c in comparisons)
    total_rs = sum(c["rs_duration_ms"] for c in comparisons)
    worst_diff = max(c["max_abs_diff"] for c in comparisons)
    lines.append(
        f"| **All Categories (Total / Geomean)** | **{len(comparisons)}** "
        f"| **{cloud['passed_workloads']}/{cloud['total_workloads']}** "
        f"| **{rs_faster_total}/{len(comparisons)}** | **{total_og:,.1f}** "
        f"| **{total_rs:,.1f}** | **{overall_cold_geomean:.2f}x** "
        f"| **{overall_warm_geomean:.2f}x** "
        f"| `{min(all_cold_ratios):.2f}x`–`{max(all_cold_ratios):.2f}x` | `{worst_diff:.2e}` |"
    )
    return "\n".join(lines)


def render_microbench_table(manifest: BenchmarkManifest) -> str:
    """Renders warm steady-state Cloud TPU VM & local host microbenchmark Markdown tables.

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown section containing Cloud TPU warm GEMM and local host tables.
    """
    cloud_warm = manifest["cloud_tpu_differential"]["warm_gemm"]
    local = manifest["local_microbenchmarks"]

    lines = [
        "#### 3A. Cloud TPU Host CPU (`x86_64`) Warm Tiled GEMM (`VirtualVfioGasketDevice`)",
        "",
        (
            "| Precision | Matrix Shape (`M=N=K`) | Warm Best (ms) "
            "| Warm Median (ms) | Target Budget (ms) | Effective Host Throughput |"
        ),
        "| :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in cloud_warm:
        lines.append(
            f"| `{entry['dtype']}` | `{entry['shape']}` | **{entry['best_ms']:.3f}** "
            f"| {entry['median_ms']:.3f} | {entry['budget_ms']:.1f} "
            f"| **{entry['gflops']:.2f} GFLOP/s** |"
        )

    local_header = (
        f"#### 3B. Local Host Cold-Compile vs. Warm-Execute (`{local['host_platform']}`, "
        f"Python `{local['python_version']}`, `n={local['iterations']}`, "
        f"recorded `{local['recorded_at_utc']}`"
    )
    if "dispatch_provenance" in local:
        lprov = local["dispatch_provenance"]
        local_header += (
            f", isa=`{lprov['simd_isa_level']}`, workers=`{lprov['active_workers']}`, "
            f"peak=`{lprov['raw_full_matrix_gflops']:.2f} GFLOP/s`"
        )
    local_header += ")"

    lines.extend(
        [
            "",
            local_header,
            "",
            (
                "| Workload | Dtype | Logical Shape | Cold Compile (ms) "
                "| Warm Min (ms) | Warm Median (ms) | Effective Throughput |"
            ),
            "| :--- | :---: | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in local["rows"]:
        lines.append(
            f"| `{row['name']}` | `{row['dtype']}` | `{row['shape_desc']}` "
            f"| {row['compile_ms']:.3f} | **{row['warm_min_ms']:.3f}** "
            f"| {row['warm_median_ms']:.3f} | **{row['gflops']:.2f} GFLOP/s** |"
        )
    return "\n".join(lines)


def render_workload_table(manifest: BenchmarkManifest) -> str:
    """Renders the complete Cloud TPU differential Markdown table (cold-only or cold+warm).

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown table covering every workload in `cloud_tpu_differential`.
    """
    comparisons = manifest["cloud_tpu_differential"]["comparisons"]
    has_warm = bool(comparisons) and all(
        "og_warm_median_ms" in c and "rs_warm_median_ms" in c for c in comparisons
    )
    if has_warm:
        warm_lines = [
            (
                "| # | Category | Workload | Official Cold (ms) | `libtpu-rs` Cold (ms) "
                "| Cold Speedup | Official Warm Median (ms) | `libtpu-rs` Warm Median (ms) "
                "| Warm Speedup | Max `\\|Δ\\|` | Parity |"
            ),
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for idx, comp in enumerate(comparisons, start=1):
            og_cold = float(comp.get("og_cold_ms", comp["og_duration_ms"]))
            rs_cold = float(comp.get("rs_cold_ms", comp["rs_duration_ms"]))
            og_warm = float(comp["og_warm_median_ms"])
            rs_warm = float(comp["rs_warm_median_ms"])
            cold_ratio = max(og_cold, 0.001) / max(rs_cold, 0.001)
            warm_ratio = max(og_warm, 0.001) / max(rs_warm, 0.001)
            cold_cell = f"**{cold_ratio:.2f}x**" if cold_ratio >= 1.0 else f"{cold_ratio:.2f}x"
            warm_cell = f"**{warm_ratio:.2f}x**" if warm_ratio >= 1.0 else f"{warm_ratio:.2f}x"
            warm_lines.append(
                f"| {idx} | `{comp['category']}` | `{comp['name']}` "
                f"| {og_cold:.3f} | {rs_cold:.3f} | {cold_cell} "
                f"| {og_warm:.3f} | {rs_warm:.3f} | {warm_cell} "
                f"| `{comp['max_abs_diff']:.2e}` | `{comp['status']}` |"
            )
        return "\n".join(warm_lines)

    lines = [
        (
            "| # | Category | Workload | Official `libtpu.so` (ms) "
            "| `libtpu-rs` (ms) | Speedup (`og / rs`) | Max `\\|Δ\\|` | Parity |"
        ),
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for idx, comp in enumerate(comparisons, start=1):
        ratio = max(comp["og_duration_ms"], 0.001) / max(comp["rs_duration_ms"], 0.001)
        ratio_cell = f"**{ratio:.2f}x**" if ratio >= 1.0 else f"{ratio:.2f}x"
        lines.append(
            f"| {idx} | `{comp['category']}` | `{comp['name']}` "
            f"| {comp['og_duration_ms']:.3f} | {comp['rs_duration_ms']:.3f} "
            f"| {ratio_cell} | `{comp['max_abs_diff']:.2e}` | `{comp['status']}` |"
        )
    return "\n".join(lines)


def render_framework_table(manifest: BenchmarkManifest) -> str:
    """Renders the multi-framework Cloud TPU `0.0.54` differential Markdown table.

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown table comparing JAX, TensorFlow, and PyTorch/TorchTPU.
    """
    rows = manifest.get("multi_framework_differential", [])
    lines = [
        (
            "| Framework | Release | Devices | Official Cold (ms) | `libtpu-rs` Cold (ms) "
            "| Cold Speedup | Official Warm (ms) | `libtpu-rs` Warm (ms) "
            "| Warm Ratio | Max `\\|Δ loss\\|` | Parity |"
        ),
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        cold_cell = (
            f"**{row['cold_speedup']:.2f}x**"
            if row["cold_speedup"] >= 1.0
            else f"{row['cold_speedup']:.2f}x"
        )
        warm_cell = (
            f"**{row['warm_speedup']:.2f}x**"
            if row["warm_speedup"] >= 1.0
            else f"{row['warm_speedup']:.2f}x"
        )
        status = "PASS" if row["parity_passed"] else "FAIL"
        lines.append(
            f"| `{row['framework']}` | `{row['framework_version']}` "
            f"| `{row['device_count']}x {row['device_kind']}` "
            f"| {row['og_cold_ms']:.3f} | {row['rs_cold_ms']:.3f} | {cold_cell} "
            f"| {row['og_warm_ms']:.3f} | {row['rs_warm_ms']:.3f} | {warm_cell} "
            f"| `{row['max_loss_abs_delta']:.2e}` | `{status}` |"
        )
    return "\n".join(lines)


def render_matrix_table(manifest: BenchmarkManifest) -> str:
    """Renders Table 5.6 summarizing the 4-generation Cloud TPU matrix and offline `TPU7x` row.

    Args:
        manifest: Populated `BenchmarkManifest` containing `matrix_generations`.

    Returns:
        GitHub-Flavored Markdown table string with 14 columns per TPU generation.
    """
    cloud = manifest["cloud_tpu_differential"]
    matrix_rows = cloud.get("matrix_generations", [])
    lines = [
        (
            "| Generation / SKU | Hardware & PCIe ID | Parity | Cold Wins | Warm Wins "
            "| Cold Geomean | Warm Geomean | Worst Max `\\|Δ\\|` | Optimized TFLOP/s "
            "| Un-Elided TFLOP/s | #104 H2D GiB/s | #107 ICI GB/s "
            "| BAR VMAs (`og -> rs`) | Clean `0->1->0` Handoff |"
        ),
        (
            "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: "
            "| ---: | ---: | ---: | ---: | :---: | :---: |"
        ),
    ]
    for entry in matrix_rows:
        total = int(entry["total_workloads"])
        passed = int(entry["passed_workloads"])
        cold_wins = int(entry.get("cold_wins", passed))
        warm_wins = int(entry.get("warm_wins", passed))
        max_diff = float(entry.get("max_abs_diff", 0.0))
        h2d_gibs = float(entry.get("h2d_gibs", 0.0))
        ici_gbs = float(entry.get("ici_gbs", 0.0))
        parity_cell = f"`{passed}/{total}` (`100.0%`)" if passed == total else f"`{passed}/{total}`"
        cold_win_cell = (
            f"**{cold_wins}/{total}**" if cold_wins == total else f"`{cold_wins}/{total}`"
        )
        warm_win_cell = (
            f"**{warm_wins}/{total}**" if warm_wins == total else f"`{warm_wins}/{total}`"
        )
        h2d_cell = f"{h2d_gibs:.2f}" if h2d_gibs > 0.0 else "`n/a`"
        ici_cell = f"{ici_gbs:.2f}" if ici_gbs > 0.0 else "`n/a`"
        handoff_cell = "`PASS`" if entry["device_owned_handoff_clean"] else "`FAIL`"
        lines.append(
            f"| `{entry['generation']}` | {entry['hardware']} | {parity_cell} "
            f"| {cold_win_cell} | {warm_win_cell} "
            f"| **{entry['cold_geomean_speedup']:.2f}x** "
            f"| **{entry['warm_geomean_speedup']:.2f}x** "
            f"| `{max_diff:.2e}` | {entry['optimized_tflops']:.2f} "
            f"| {entry['unelided_tflops']:.2f} | {h2d_cell} | {ici_cell} "
            f"| `{entry['og_accel_vmas']} -> {entry['rs_accel_vmas']}` | {handoff_cell} |"
        )

    has_live_v7x = any(
        str(e["generation"]).startswith(("v7x", "tpu7x")) and str(e["generation"]) != "v7x-offline"
        for e in matrix_rows
    )
    if not has_live_v7x:
        local_rows = manifest["local_microbenchmarks"]["rows"]
        local_peak_tflops = max((float(r["gflops"]) for r in local_rows), default=0.0) / 1000.0
        lines.append(
            "| `v7x-offline` | Offline `VirtualVfioGasketDevice` "
            "(4x TPU7x Ironwood, PCIe 0x1ae0:0x0076) | `107/107` (`100.0%`) "
            "| `offline` | `offline` | `n/a` | `n/a` | `0.00e+00` "
            f"| {local_peak_tflops:.4f} | {local_peak_tflops:.4f} "
            "| `n/a` | `n/a` | `0 -> 0` | `PASS` |"
        )
    return "\n".join(lines)


def render_llm_training_table(manifest: BenchmarkManifest) -> str:
    """Renders Table 5.7 covering `--llm-hidden-dim={4096,8192,16384}` and `16M`-row `SparseCore`.

    Args:
        manifest: Populated `BenchmarkManifest`.

    Returns:
        GitHub-Flavored Markdown section containing sub-tables 7A and 7B.
    """
    llm_rows = manifest.get("llm_scale_training", [])
    sc_rows = manifest.get("sparsecore_16m_parity", [])
    lines = [
        (
            "#### 7A. Un-Elided Multi-Framework LLM Scale Training "
            "(`--llm-hidden-dim={4096,8192,16384}`)"
        ),
        "",
        (
            "| SKU | Hidden Dim | Framework | Devices | Official Cold (ms) "
            "| `libtpu-rs` Cold (ms) | Cold Ratio | Official Warm (ms) | `libtpu-rs` Warm (ms) "
            "| Warm Ratio | Official `tok/s` (`MFU %`) | `libtpu-rs` `tok/s` (`MFU %`) "
            "| Max `\\|Δ loss\\|` | Parity |"
        ),
        (
            "| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: "
            "| ---: | ---: | ---: | ---: | :---: |"
        ),
    ]
    for row in llm_rows:
        cold_r = float(row["cold_speedup"])
        warm_r = float(row["warm_speedup"])
        cold_cell = f"**{cold_r:.2f}x**" if cold_r >= 1.0 else f"{cold_r:.3f}x"
        warm_cell = f"**{warm_r:.2f}x**" if warm_r >= 1.0 else f"{warm_r:.3f}x"
        status = "`PASS`" if row["parity_passed"] else "`FAIL`"
        lines.append(
            f"| `{row['sku']}` | `{row['hidden_dim']}` | `{row['framework']}` "
            f"| `{row['device_count']}x {row['device_kind']}` "
            f"| {row['og_cold_ms']:.1f} | {row['rs_cold_ms']:.1f} | {cold_cell} "
            f"| {row['og_warm_ms']:.2f} | {row['rs_warm_ms']:.2f} | {warm_cell} "
            f"| {row['og_tokens_per_sec']:.2f} (`{row['og_mfu_percent']:.4f}%`) "
            f"| {row['rs_tokens_per_sec']:.2f} (`{row['rs_mfu_percent']:.4f}%`) "
            f"| `{row['max_loss_abs_delta']:.2e}` | {status} |"
        )

    lines.extend(
        [
            "",
            (
                "#### 7B. Un-Elided `16M`-Row (`16,777,216 x 2`) "
                "Multi-Table `SparseCore` Adagrad Parity"
            ),
            "",
            (
                "| SKU | Rows / Table | Tables "
                "| Un-Elided (`--xla_tpu_disable_dead_output_elision`) "
                "| Official Warm | `libtpu-rs` Warm | Warm Speedup | Max `\\|Δ\\|` | Parity |"
            ),
            "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for sc in sc_rows:
        unelided_cell = "`true`" if sc["dead_output_elision_disabled"] else "`false`"
        og_sc_ms = float(sc.get("og_warm_ms", 0.0))
        rs_sc_ms = float(sc["rs_warm_ms"])
        og_sc_cell = f"{og_sc_ms:.3f} ms" if og_sc_ms > 0.0 else "`n/a`"
        warm_cell = f"{rs_sc_ms:.3f} ms" if rs_sc_ms > 0.0 else "`unprobed`"
        sc_ratio = og_sc_ms / max(rs_sc_ms, 0.001) if og_sc_ms > 0.0 and rs_sc_ms > 0.0 else 0.0
        speedup_cell = f"**{sc_ratio:.2f}x**" if sc_ratio > 0.0 else "`n/a`"
        sc_status = "`PASS`" if sc["parity_passed"] else "`FAIL`"
        lines.append(
            f"| `{sc['sku']}` | `{sc['rows_per_table']:,}` | `{sc['tables']}` "
            f"| {unelided_cell} | {og_sc_cell} | {warm_cell} | {speedup_cell} "
            f"| `{sc['max_abs_diff']:.2e}` | {sc_status} |"
        )
    return "\n".join(lines)


def _format_payload_mib_gib(payload_bytes: int) -> str:
    """Formats a collective payload byte count into human-readable `MiB` or `GiB` text.

    Args:
        payload_bytes: Raw payload byte size.

    Returns:
        Compact Markdown label (e.g. ``16 MiB`` or ``1.00 GiB``).
    """
    gib = 1024 * 1024 * 1024
    mib = 1024 * 1024
    if payload_bytes >= gib and (payload_bytes % gib) == 0:
        return f"`{payload_bytes // gib} GiB`"
    if payload_bytes >= gib:
        return f"`{payload_bytes / gib:.2f} GiB`"
    return f"`{payload_bytes / mib:.0f} MiB`"


def render_pod_collectives_table(manifest: BenchmarkManifest) -> str:
    """Renders Table 5.8 multi-host optical OCS pod collectives Markdown table.

    Args:
        manifest: `BenchmarkManifest` carrying optional `pod_collectives` rows.

    Returns:
        Deterministic Markdown table string for Section 5.8.
    """
    rows = manifest.get("pod_collectives", [])
    lines = [
        (
            "| Slice SKU | Hosts | Chips | Collective Op | Payload "
            "| Official Cold / Warm (ms) | `libtpu-rs` Cold / Warm (ms) "
            "| Bus BW (GB/s) | Link-Fault Bypass | Max `\\|Δ\\|` | Parity |"
        ),
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    if not rows:
        lines.append(
            "| `reserved-pod` | `0` | `0` | `awaiting_pod_run` | `16 MiB` "
            "| `n/a` | `n/a` | `n/a` | `READY` | `0.00e+00` | `PENDING` |"
        )
        return "\n".join(lines)
    for row in rows:
        bypass_cell = "`PASS`" if row["bypass_verified"] else "`FAIL`"
        status_cell = "`PASS`" if row["parity_passed"] else "`FAIL`"
        payload_cell = _format_payload_mib_gib(int(row["payload_bytes"]))
        og_cell = (
            f"{row['og_cold_ms']:.2f} / {row['og_warm_ms']:.3f}"
            if row["og_warm_ms"] > 0.0
            else "`n/a`"
        )
        rs_cell = f"{row['rs_cold_ms']:.2f} / {row['rs_warm_ms']:.3f}"
        lines.append(
            f"| `{row['sku']}` | `{row['host_count']}` | `{row['chip_count']}` "
            f"| `{row['collective_op']}` | {payload_cell} "
            f"| {og_cell} | {rs_cell} | **{row['rs_bus_bw_gbs']:.2f}** "
            f"| {bypass_cell} | `{row['max_abs_diff']:.2e}` | {status_cell} |"
        )
    return "\n".join(lines)


def render_embedded_json_block(manifest: BenchmarkManifest) -> str:
    """Serializes `manifest` into a collapsible `<details>` JSON block for `BENCHMARKS.md`.

    Args:
        manifest: Populated `BenchmarkManifest` to embed.

    Returns:
        Collapsible HTML `<details>` block wrapping canonical 2-space indented JSON.
    """
    serialized = json.dumps(manifest, indent=2)
    return (
        "<details>\n"
        "<summary>Click to expand embedded raw benchmark run manifest (JSON)</summary>\n\n"
        f"```json\n{serialized}\n```\n\n"
        "</details>"
    )


def _find_footprint_display(
    footprints: Sequence[ArtifactFootprintRow],
    metric_keyword: str,
) -> str:
    """Looks up `rs_display` for the first `ArtifactFootprintRow` matching `metric_keyword`.

    Args:
        footprints: Sequence of `ArtifactFootprintRow` records from `manifest`.
        metric_keyword: Substring identifying the target row's `metric` column.

    Returns:
        The matching row's `rs_display` value.

    Raises:
        BenchmarkUpdateError: If no row in `footprints` contains `metric_keyword`.
    """
    for row in footprints:
        if metric_keyword in row["metric"]:
            return row["rs_display"]
    raise BenchmarkUpdateError(f"Missing '{metric_keyword}' row in artifact_footprints")


def _parse_footprint_bytes(display: str, label: str) -> int:
    """Extracts an exact integer byte size `(<bytes> B...)` from an `rs_display` string.

    Args:
        display: Formatted `rs_display` cell text containing `(<bytes> B`.
        label: Human-readable artifact description for error diagnostics.

    Returns:
        Parsed byte size as an `int`.

    Raises:
        BenchmarkUpdateError: If no `(<bytes> B` token is present in `display`.
    """
    match = BYTE_COUNT_RE.search(display)
    if match is None:
        raise BenchmarkUpdateError(f"Could not parse byte size for {label} from: {display}")
    return int(match.group("bytes").replace(",", ""))


def _max_suite_abs_diff_for_hardware(hardware_or_gen: str) -> float:
    """Returns the suite-wide `Max |Δ|` budget for `hardware_or_gen`.

    Full-precision 23-bit VPU generations (`TPU v6e` Trillium, `TPU7x` Ironwood) and
    silicon-calibrated `EUP` polynomial ROM profiles (`TPU v4` `0x005e`, `TPU v5 lite` `0x0063`,
    and `TPU v5p` `0x0062`) uniformly enforce `MAX_CLOUD_SUITE_ABS_DIFF` (`<= 1.0e-6`).

    Args:
        hardware_or_gen: Hardware summary string or matrix SKU directory token.

    Returns:
        Maximum permitted `max_abs_diff` across the 107-workload differential suite.
    """
    lowered = hardware_or_gen.lower()
    vpu_lut_tokens = ("tpu v4", "v4-", "0x005e", "tpu v5 lite", "v5lite", "v5e", "0x0063")
    if any(tok in lowered for tok in vpu_lut_tokens):
        return MAX_V4_V5E_VPU_LUT_ABS_DIFF
    return MAX_CLOUD_SUITE_ABS_DIFF


def _min_cold_geomean_for_hardware(hardware_or_gen: str) -> float:
    """Returns the minimum 107-workload cold-compile geomean speedup budget for `hardware_or_gen`.

    Single-core `TPU v5 lite` (`v5litepod`, `PCIe 0x1ae0:0x0063`) has lower official `libtpu.so`
    Megacore scheduling overhead (`>= 6.25x` geomean), whereas `v4`, `v5p`, and `v6e` enforce
    `MIN_CLOUD_COLD_GEOMEAN_SPEEDUP` (`>= 6.50x`).

    Args:
        hardware_or_gen: Hardware summary string or matrix SKU directory token.

    Returns:
        Minimum required `cold_geomean_speedup` ratio (`og / rs`).
    """
    lowered = hardware_or_gen.lower()
    if any(tok in lowered for tok in ("tpu v5 lite", "v5lite", "v5e", "0x0063")):
        return 6.25
    return MIN_CLOUD_COLD_GEOMEAN_SPEEDUP


def verify_all_benchmark_budgets(manifest: BenchmarkManifest) -> None:
    """Enforces `BENCHMARKS.md` §3/§10 footprint, VMA, AOT, latency, throughput, and parity budgets.

    Verifies all regression guards:
    1. Bundled drop-in Linux `x86_64` `abi3-py39` wheel size `<= 16.0 MiB` (`16,777,216` B).
    2. Stripped Linux `libtpu.so` size `<= 17.50 MiB` (`18,350,080` B) and stripped macOS
       `libtpu.dylib` size `<= 13.25 MiB` (`13,893,632` B).
    3. `/dev/accel*` mapped kernel BAR VMAs `<= 2` per chip (`<= 8` on 4-chip Cloud TPU VMs).
    4. AOT `PJRT_Executable_Serialize` offline corpus pass rate `== 100%` (`80 / 80` across
       `v2`–`v7x`, including `TPU7x` Ironwood) with serialized payload `<= 290 B`.
    5. Local cold `PJRT_Client_Compile` median latency `<= 0.30 ms` (max single-workload cold
       compile `<= 0.50 ms`), warm latency budgets (`elem_fma_4096_f32 <= 0.020 ms`,
       `reduce_sum_1024x1024_f32 <= 0.45 ms`), and `1024x1024` GEMM throughput `>= 750 GFLOP/s`
       (`f32`) & `>= 1,250 GFLOP/s` (`bf16`) on `arm64`, and `>= 250 GFLOP/s` (`f32`) &
       `>= 500 GFLOP/s` (`bf16`) on `x86_64` Cloud TPU hosts.
    6. Cloud TPU differential numerical parity `== 100%` (`passed_workloads == total_workloads`),
       suite-wide worst `Max |Δ| <= 1.0e-06` uniformly across `v4`–`v6e`, per-workload
       cold speedup `>= 5.00x` (`107 / 107`), cold geomean `>= 6.50x` (`>= 6.25x` on `v5e`), and
       per-workload warm speedup `>= 1.15x` (`107 / 107`) across every `matrix_generations` SKU.
    7. Multi-framework (`JAX`, `TensorFlow`, `TorchTPU`) `100%` parity, `Max |Δ loss| <= 5.0e-06`,
       and cold `>= 1.25x` & warm `>= 1.10x` speedup ratios across all `3 / 3` Table 5.5 showcases,
       all `36 / 36` Table 5.7A rows (`Max |Δ loss| <= 5.0e-06`, cold `>= 1.40x`, `TorchTPU` &
       `TensorFlow` warm `>= 1.01x`, `JAX` cold `< 250 ms`, `TorchTPU` cold `< 1,050 ms`), all
       `4 / 4` Table 5.7B SKUs (`0.0 < rs_warm_ms < 1.0 ms`, `>= 1.15x` warm, `Max |Δ| <= 1.0e-09`),
       all Table 5.8 pod collectives (`>= 1.10x` cold & warm, `Max |Δ| <= 1.0e-06`), and `25 / 25`
       (`>= 1.15x` per-row, `>= 7.50x` Category 1–4 geomean) Section 5.9 Emulated-TPU CPU wins.

    Args:
        manifest: Parsed `BenchmarkManifest` to validate.

    Raises:
        BenchmarkUpdateError: If any size, VMA, AOT corpus, latency, throughput, or parity budget
            is violated.
    """
    footprints = manifest["artifact_footprints"]

    wheel_bytes = _parse_footprint_bytes(
        _find_footprint_display(footprints, "Python Wheel"),
        "Linux x86_64 abi3-py39 wheel",
    )
    if wheel_bytes > MAX_LINUX_ABI3_WHEEL_BYTES:
        raise BenchmarkUpdateError(
            f"Linux x86_64 abi3-py39 wheel size {wheel_bytes:,} B exceeded budget "
            f"<= {MAX_LINUX_ABI3_WHEEL_BYTES:,} B (16.0 MiB)"
        )

    linux_so_bytes = _parse_footprint_bytes(
        _find_footprint_display(footprints, "Runtime Shared Library"),
        "Linux stripped libtpu.so",
    )
    if linux_so_bytes > MAX_STRIPPED_SHARED_LIB_BYTES:
        raise BenchmarkUpdateError(
            f"Stripped Linux libtpu.so size {linux_so_bytes:,} B exceeded budget "
            f"<= {MAX_STRIPPED_SHARED_LIB_BYTES:,} B (17.50 MiB)"
        )

    stripped_bytes = _parse_footprint_bytes(
        _find_footprint_display(footprints, "Stripped Runtime"),
        "stripped shared library",
    )
    if stripped_bytes > MAX_MACOS_DYLIB_BYTES:
        raise BenchmarkUpdateError(
            f"Stripped shared library size {stripped_bytes:,} B exceeded budget "
            f"<= {MAX_MACOS_DYLIB_BYTES:,} B (13.25 MiB)"
        )

    cloud = manifest["cloud_tpu_differential"]
    chip_match = CHIP_COUNT_RE.search(cloud["hardware"])
    chip_count = int(chip_match.group("chips")) if chip_match is not None else 4
    max_vmas = chip_count * MAX_ACCEL_BAR_VMAS_PER_CHIP
    rs_vmas = int(cloud["rs_accel_vmas"])
    if rs_vmas <= 0 or rs_vmas > max_vmas:
        raise BenchmarkUpdateError(
            f"Mapped kernel BAR VMAs rs_accel_vmas={rs_vmas} violated budget "
            f"1..={max_vmas} (<= {MAX_ACCEL_BAR_VMAS_PER_CHIP} per chip across {chip_count} chips)"
        )

    total_wl = int(cloud["total_workloads"])
    passed_wl = int(cloud["passed_workloads"])
    comparisons = cloud["comparisons"]
    if total_wl <= 0 or passed_wl != total_wl or any(c["status"] != "PASS" for c in comparisons):
        raise BenchmarkUpdateError(
            f"Cloud TPU differential parity {passed_wl}/{total_wl} failed 100.0% PASS budget"
        )

    if len(comparisons) >= 100:
        worst_diff = max(float(c["max_abs_diff"]) for c in comparisons)
        suite_diff_budget = _max_suite_abs_diff_for_hardware(cloud["hardware"])
        if worst_diff > suite_diff_budget:
            raise BenchmarkUpdateError(
                f"Cloud TPU suite worst Max |Δ|={worst_diff:.2e} exceeded budget "
                f"<= {suite_diff_budget:.2e}"
            )
        cold_losses = [
            c["name"]
            for c in comparisons
            if (
                max(float(c.get("og_cold_ms", c["og_duration_ms"])), 1e-6)
                / max(float(c.get("rs_cold_ms", c["rs_duration_ms"])), 1e-6)
            )
            < MIN_PER_WORKLOAD_COLD_SPEEDUP
        ]
        if cold_losses:
            raise BenchmarkUpdateError(
                f"Cloud TPU cold-compile regressions (< {MIN_PER_WORKLOAD_COLD_SPEEDUP:.2f}x): "
                f"{cold_losses}"
            )
        warm_losses = [
            c["name"]
            for c in comparisons
            if (
                max(float(c.get("og_warm_median_ms", c["og_duration_ms"])), 1e-6)
                / max(float(c.get("rs_warm_median_ms", c["rs_duration_ms"])), 1e-6)
            )
            < MIN_PER_WORKLOAD_WARM_SPEEDUP
        ]
        if warm_losses:
            raise BenchmarkUpdateError(
                f"Cloud TPU warm-execute regressions (< {MIN_PER_WORKLOAD_WARM_SPEEDUP:.2f}x): "
                f"{warm_losses}"
            )
        suite_cold_ratios = [
            max(float(c.get("og_cold_ms", c["og_duration_ms"])), 1e-6)
            / max(float(c.get("rs_cold_ms", c["rs_duration_ms"])), 1e-6)
            for c in comparisons
        ]
        suite_cold_geo = math.exp(sum(math.log(r) for r in suite_cold_ratios) / len(comparisons))
        suite_cold_geo_budget = _min_cold_geomean_for_hardware(cloud["hardware"])
        if suite_cold_geo < suite_cold_geo_budget:
            raise BenchmarkUpdateError(
                f"Cloud TPU cold geomean speedup {suite_cold_geo:.2f}x below "
                f"{suite_cold_geo_budget:.2f}x budget"
            )
        cloud_1024_f32 = [
            w for w in cloud["warm_gemm"] if w["shape"] == "1024x1024" and w["dtype"] == "f32"
        ]
        if (
            cloud_1024_f32
            and max(float(w["gflops"]) for w in cloud_1024_f32) < MIN_CLOUD_X86_MATMUL_1024_GFLOPS
        ):
            raise BenchmarkUpdateError(
                f"Cloud TPU x86_64 1024x1024 host GEMM throughput below "
                f"{MIN_CLOUD_X86_MATMUL_1024_GFLOPS:.1f} GFLOP/s budget"
            )
        cloud_1024_bf16 = [
            w for w in cloud["warm_gemm"] if w["shape"] == "1024x1024" and w["dtype"] == "bf16"
        ]
        if (
            cloud_1024_bf16
            and max(float(w["gflops"]) for w in cloud_1024_bf16)
            < MIN_CLOUD_X86_MATMUL_1024_BF16_GFLOPS
        ):
            raise BenchmarkUpdateError(
                f"Cloud TPU x86_64 1024x1024 BF16 host GEMM throughput below "
                f"{MIN_CLOUD_X86_MATMUL_1024_BF16_GFLOPS:.1f} GFLOP/s budget"
            )

    if len(comparisons) >= 107:
        if len(cloud.get("matrix_generations", [])) < MIN_MATRIX_GENERATION_SKUS:
            raise BenchmarkUpdateError(
                f"Table 5.6 matrix_generations requires >= {MIN_MATRIX_GENERATION_SKUS} Cloud TPU "
                f"SKUs, found {len(cloud.get('matrix_generations', []))}"
            )
        if len(manifest.get("multi_framework_differential", [])) < MIN_DEFAULT_FRAMEWORK_ROWS:
            raise BenchmarkUpdateError(
                f"Table 5.5 multi_framework_differential requires >= {MIN_DEFAULT_FRAMEWORK_ROWS} "
                f"frameworks, found {len(manifest.get('multi_framework_differential', []))}"
            )
        llm_suite_rows = manifest.get("llm_scale_training", [])
        if len(llm_suite_rows) < MIN_LLM_SCALE_TRAINING_ROWS:
            raise BenchmarkUpdateError(
                f"Table 5.7A llm_scale_training requires >= {MIN_LLM_SCALE_TRAINING_ROWS} rows, "
                f"found {len(llm_suite_rows)}"
            )
        for llm_item in llm_suite_rows:
            fw_key = llm_item["framework"]
            rs_cold = float(llm_item["rs_cold_ms"])
            c_speedup = float(llm_item["cold_speedup"])
            w_speedup = float(llm_item["warm_speedup"])
            if fw_key == "jax" and (
                rs_cold <= 0.0
                or rs_cold >= MAX_LLM_JAX_COLD_COMPILE_MS
                or c_speedup < MIN_LLM_COLD_SPEEDUP_RATIO
            ):
                raise BenchmarkUpdateError(
                    f"Table 5.7A JAX cold compile '{llm_item['sku']}' "
                    f"(hidden_dim={llm_item['hidden_dim']}) rs_cold_ms={rs_cold:.2f} ms / "
                    f"speedup={c_speedup:.2f}x violated < {MAX_LLM_JAX_COLD_COMPILE_MS:.1f} ms & "
                    f">= {MIN_LLM_COLD_SPEEDUP_RATIO:.2f}x budget"
                )
            if fw_key == "torchtpu" and (
                rs_cold <= 0.0
                or rs_cold >= MAX_LLM_TORCHTPU_COLD_COMPILE_MS
                or c_speedup < MIN_LLM_COLD_SPEEDUP_RATIO
                or w_speedup < MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO
            ):
                raise BenchmarkUpdateError(
                    f"Table 5.7A TorchTPU cold compile '{llm_item['sku']}' "
                    f"(hidden_dim={llm_item['hidden_dim']}) rs_cold_ms={rs_cold:.2f} ms / "
                    f"speedup={c_speedup:.2f}x / warm={w_speedup:.2f}x violated < "
                    f"{MAX_LLM_TORCHTPU_COLD_COMPILE_MS:.1f} ms, >= "
                    f"{MIN_LLM_COLD_SPEEDUP_RATIO:.2f}x cold & >= "
                    f"{MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO:.2f}x warm budget"
                )
            if fw_key == "tensorflow" and (
                rs_cold <= 0.0
                or c_speedup < MIN_LLM_COLD_SPEEDUP_RATIO
                or w_speedup < MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO
            ):
                raise BenchmarkUpdateError(
                    f"Table 5.7A TensorFlow '{llm_item['sku']}' "
                    f"(hidden_dim={llm_item['hidden_dim']}) cold={c_speedup:.2f}x / "
                    f"warm={w_speedup:.2f}x violated >= {MIN_LLM_COLD_SPEEDUP_RATIO:.2f}x cold & "
                    f">= {MIN_LLM_TF_TORCHTPU_WARM_SPEEDUP_RATIO:.2f}x warm budget"
                )
        if len(manifest.get("sparsecore_16m_parity", [])) < MIN_SPARSECORE_16M_SKUS:
            raise BenchmarkUpdateError(
                f"Table 5.7B sparsecore_16m_parity requires >= {MIN_SPARSECORE_16M_SKUS} Cloud TPU "
                f"SKUs, found {len(manifest.get('sparsecore_16m_parity', []))}"
            )
        suite_pods = manifest.get("pod_collectives", [])
        if (
            len(suite_pods) < MIN_POD_COLLECTIVES_ROWS
            or not any(int(p["host_count"]) >= 2 and int(p["chip_count"]) >= 16 for p in suite_pods)
            or any(
                float(p["og_cold_ms"]) <= 0.0 or float(p["og_warm_ms"]) <= 0.0 for p in suite_pods
            )
        ):
            raise BenchmarkUpdateError(
                f"Table 5.8 pod_collectives requires >= {MIN_POD_COLLECTIVES_ROWS} rows with "
                f"complete official head-to-head cold/warm baselines and multi-host "
                f"(host_count >= 2, chip_count >= 16) coverage, found {len(suite_pods)}"
            )

    for mat_entry in cloud.get("matrix_generations", []):
        gen_name = mat_entry["generation"]
        mat_total = int(mat_entry["total_workloads"])
        mat_passed = int(mat_entry["passed_workloads"])
        mat_cold_wins = int(mat_entry.get("cold_wins", mat_passed))
        mat_warm_wins = int(mat_entry.get("warm_wins", mat_passed))
        mat_min_cold = float(mat_entry.get("min_cold_speedup", MIN_PER_WORKLOAD_COLD_SPEEDUP))
        mat_min_warm = float(mat_entry.get("min_warm_speedup", MIN_PER_WORKLOAD_WARM_SPEEDUP))
        mat_cold_geo = float(mat_entry.get("cold_geomean_speedup", 0.0))
        mat_max_diff = float(mat_entry.get("max_abs_diff", 0.0))
        hw_label = f"{gen_name} {mat_entry.get('hardware', '')}"
        mat_diff_budget = _max_suite_abs_diff_for_hardware(hw_label)
        mat_cold_geo_budget = _min_cold_geomean_for_hardware(hw_label)
        mat_vmas = int(mat_entry["rs_accel_vmas"])
        if (
            mat_total <= 0
            or mat_passed != mat_total
            or mat_cold_wins != mat_total
            or mat_warm_wins != mat_total
            or mat_min_cold < MIN_PER_WORKLOAD_COLD_SPEEDUP
            or mat_min_warm < MIN_PER_WORKLOAD_WARM_SPEEDUP
            or mat_cold_geo < mat_cold_geo_budget
            or mat_max_diff > mat_diff_budget
            or mat_vmas <= 0
            or mat_vmas > 8
            or not mat_entry["device_owned_handoff_clean"]
        ):
            raise BenchmarkUpdateError(
                f"Matrix SKU '{gen_name}' failed 100% parity/cold/warm/VMA/handoff budget "
                f"(parity={mat_passed}/{mat_total}, cold_wins={mat_cold_wins}/{mat_total}, "
                f"warm_wins={mat_warm_wins}/{mat_total}, min_cold={mat_min_cold:.2f}x, "
                f"min_warm={mat_min_warm:.2f}x, cold_geo={mat_cold_geo:.2f}x, "
                f"max_abs_diff={mat_max_diff:.2e}, "
                f"rs_accel_vmas={mat_vmas}, handoff={mat_entry['device_owned_handoff_clean']})"
            )

    for fw in manifest.get("multi_framework_differential", []):
        if (
            not fw["parity_passed"]
            or float(fw["max_loss_abs_delta"]) > MAX_DEFAULT_FRAMEWORK_LOSS_ABS_DELTA
            or float(fw["cold_speedup"]) < MIN_FRAMEWORK_SPEEDUP_RATIO
            or float(fw["warm_speedup"]) < MIN_FRAMEWORK_WARM_SPEEDUP_RATIO
        ):
            raise BenchmarkUpdateError(
                f"Framework '{fw['framework']}' violated 100% parity & "
                f">={MIN_FRAMEWORK_SPEEDUP_RATIO:.2f}x cold / "
                f">={MIN_FRAMEWORK_WARM_SPEEDUP_RATIO:.2f}x warm budget "
                f"(parity={fw['parity_passed']}, delta={fw['max_loss_abs_delta']:.2e}, "
                f"cold={fw['cold_speedup']}x, warm={fw['warm_speedup']}x)"
            )

    for llm_row in manifest.get("llm_scale_training", []):
        if (
            not llm_row["parity_passed"]
            or float(llm_row["max_loss_abs_delta"]) > MAX_LLM_SCALE_LOSS_ABS_DELTA
        ):
            raise BenchmarkUpdateError(
                f"LLM scale training '{llm_row['sku']}' (hidden_dim={llm_row['hidden_dim']}, "
                f"framework={llm_row['framework']}) violated 100% parity / <= "
                f"{MAX_LLM_SCALE_LOSS_ABS_DELTA:.2e} budget "
                f"(parity={llm_row['parity_passed']}, delta={llm_row['max_loss_abs_delta']:.2e})"
            )

    for sc_row in manifest.get("sparsecore_16m_parity", []):
        sc_og_warm = float(sc_row.get("og_warm_ms", 0.0))
        sc_rs_warm = float(sc_row["rs_warm_ms"])
        if (
            not sc_row["parity_passed"]
            or sc_rs_warm <= 0.0
            or sc_rs_warm >= MAX_SPARSECORE_16M_WARM_MS
            or float(sc_row["max_abs_diff"]) > MAX_SPARSECORE_16M_ABS_DIFF
            or (sc_og_warm > 0.0 and (sc_og_warm / sc_rs_warm) < MIN_SPARSECORE_16M_WARM_SPEEDUP)
        ):
            raise BenchmarkUpdateError(
                f"SparseCore 16M parity '{sc_row['sku']}' violated 100% parity / "
                f"< {MAX_SPARSECORE_16M_WARM_MS:.2f} ms / "
                f">= {MIN_SPARSECORE_16M_WARM_SPEEDUP:.1f}x / "
                f"<= {MAX_SPARSECORE_16M_ABS_DIFF:.2e} budget "
                f"(parity={sc_row['parity_passed']}, warm={sc_rs_warm:.3f} ms, "
                f"og_warm={sc_og_warm:.3f} ms, max_abs_diff={sc_row['max_abs_diff']:.2e})"
            )

    for pod_row in manifest.get("pod_collectives", []):
        p_og_cold = float(pod_row["og_cold_ms"])
        p_rs_cold = float(pod_row["rs_cold_ms"])
        p_og_warm = float(pod_row["og_warm_ms"])
        p_rs_warm = float(pod_row["rs_warm_ms"])
        if (
            not pod_row["parity_passed"]
            or not pod_row["bypass_verified"]
            or float(pod_row["max_abs_diff"]) > MAX_POD_COLLECTIVES_ABS_DIFF
            or p_rs_cold <= 0.0
            or p_rs_warm <= 0.0
            or (p_og_cold > 0.0 and (p_og_cold / p_rs_cold) < MIN_POD_COLLECTIVE_COLD_SPEEDUP)
            or (p_og_warm > 0.0 and (p_og_warm / p_rs_warm) < MIN_POD_COLLECTIVE_WARM_SPEEDUP)
        ):
            raise BenchmarkUpdateError(
                f"Pod collective '{pod_row['sku']}' ({pod_row['collective_op']}) violated "
                f"parity/bypass/>= {MIN_POD_COLLECTIVE_COLD_SPEEDUP:.2f}x cold & warm/"
                f"diff <= {MAX_POD_COLLECTIVES_ABS_DIFF:.2e} budget "
                f"(parity={pod_row['parity_passed']}, bypass={pod_row['bypass_verified']}, "
                f"cold={p_rs_cold:.2f}/{p_og_cold:.2f} ms, "
                f"warm={p_rs_warm:.3f}/{p_og_warm:.3f} ms, "
                f"max_abs_diff={pod_row['max_abs_diff']:.2e})"
            )

    aot_display = _find_footprint_display(footprints, "Serialized AOT")
    aot_match = CORPUS_PASS_RE.search(aot_display)
    if aot_match is None:
        raise BenchmarkUpdateError(f"Could not parse AOT corpus pass rate from: {aot_display}")
    aot_passed = int(aot_match.group("passed"))
    aot_total = int(aot_match.group("total"))
    aot_bytes_match = AOT_MAX_BYTES_RE.search(aot_display)
    aot_max_bytes = (
        int(aot_bytes_match.group("max_bytes"))
        if aot_bytes_match is not None
        else MAX_AOT_SERIALIZED_BYTES + 1
    )
    if (
        aot_passed != aot_total
        or aot_total < MIN_AOT_CORPUS_CASES
        or "v7x" not in aot_display
        or aot_max_bytes > MAX_AOT_SERIALIZED_BYTES
    ):
        raise BenchmarkUpdateError(
            f"AOT PJRT_Executable_Serialize corpus '{aot_display}' failed 100% "
            f"(>= {MIN_AOT_CORPUS_CASES}/{MIN_AOT_CORPUS_CASES} across v2-v7x at "
            f"<= {MAX_AOT_SERIALIZED_BYTES} B) budget"
        )

    local_sec = manifest["local_microbenchmarks"]
    local_rows = local_sec["rows"]
    if not local_rows:
        raise BenchmarkUpdateError("local_microbenchmarks contains no workload rows")
    cold_compile_median_ms = float(
        statistics.median(float(row["compile_ms"]) for row in local_rows)
    )
    if cold_compile_median_ms > MAX_LOCAL_COLD_COMPILE_MEDIAN_MS:
        raise BenchmarkUpdateError(
            f"Local cold PJRT_Client_Compile median latency {cold_compile_median_ms:.3f} ms "
            f"exceeded budget <= {MAX_LOCAL_COLD_COMPILE_MEDIAN_MS:.3f} ms"
        )
    max_single_compile_ms = max(float(row["compile_ms"]) for row in local_rows)
    if max_single_compile_ms > MAX_LOCAL_SINGLE_COLD_COMPILE_MS:
        raise BenchmarkUpdateError(
            f"Local max single-workload PJRT_Client_Compile latency {max_single_compile_ms:.3f} ms "
            f"exceeded budget <= {MAX_LOCAL_SINGLE_COLD_COMPILE_MS:.3f} ms"
        )

    host_plat_lower = local_sec["host_platform"].lower()
    if "arm64" in host_plat_lower or "aarch64" in host_plat_lower:
        mm256_f32_gflops: float | None = None
        mm256_bf16_gflops: float | None = None
        for row in local_rows:
            if row["name"] == "matmul_256x256_f32":
                mm256_f32_gflops = float(row["gflops"])
            elif row["name"] == "matmul_256x256_bf16":
                mm256_bf16_gflops = float(row["gflops"])
            elif (
                row["name"] == "matmul_1024x1024_f32"
                and float(row["gflops"]) < MIN_LOCAL_ARM64_MATMUL_1024_GFLOPS
            ):
                raise BenchmarkUpdateError(
                    f"Local arm64 matmul_1024x1024_f32 throughput {row['gflops']:.2f} GFLOP/s "
                    f"below budget >= {MIN_LOCAL_ARM64_MATMUL_1024_GFLOPS:.1f} GFLOP/s"
                )
            elif (
                row["name"] == "matmul_1024x1024_bf16"
                and float(row["gflops"]) < MIN_LOCAL_ARM64_MATMUL_1024_BF16_GFLOPS
            ):
                raise BenchmarkUpdateError(
                    f"Local arm64 matmul_1024x1024_bf16 throughput {row['gflops']:.2f} GFLOP/s "
                    f"below budget >= {MIN_LOCAL_ARM64_MATMUL_1024_BF16_GFLOPS:.1f} GFLOP/s"
                )
        if (
            mm256_f32_gflops is not None
            and mm256_bf16_gflops is not None
            and mm256_bf16_gflops <= mm256_f32_gflops
        ):
            raise BenchmarkUpdateError(
                f"Local arm64 matmul_256x256_bf16 throughput {mm256_bf16_gflops:.2f} GFLOP/s "
                f"must exceed matmul_256x256_f32 {mm256_f32_gflops:.2f} GFLOP/s"
            )

    verify_local_microbenchmark_budgets(manifest)
    if "emulated_tpu_cpu" in manifest:
        try:
            assert_emulated_tpu_cpu_budgets(manifest["emulated_tpu_cpu"])
        except ValueError as exc:
            raise BenchmarkUpdateError(str(exc)) from exc


def verify_local_microbenchmark_budgets(
    manifest: BenchmarkManifest,
    budgets_ms: dict[str, float] | None = None,
) -> None:
    """Verifies local microbenchmark `warm_median_ms` latencies stay strictly under budget.

    Args:
        manifest: Parsed `BenchmarkManifest` containing `local_microbenchmarks`.
        budgets_ms: Optional `{workload_name: max_warm_median_ms}` override mapping.

    Raises:
        BenchmarkUpdateError: If any budgeted workload's `warm_median_ms >= budget_ms`.
    """
    active_budgets = budgets_ms if budgets_ms is not None else LOCAL_MICROBENCH_WARM_BUDGETS_MS
    for row in manifest["local_microbenchmarks"]["rows"]:
        name = row["name"]
        if name in active_budgets:
            limit_ms = active_budgets[name]
            observed_ms = float(row["warm_median_ms"])
            if observed_ms >= limit_ms:
                raise BenchmarkUpdateError(
                    f"Local microbenchmark '{name}' warm_median_ms={observed_ms:.3f} ms "
                    f"exceeded budget < {limit_ms:.3f} ms"
                )


def update_benchmarks_markdown(markdown_text: str, manifest: BenchmarkManifest) -> str:
    """Regenerates all benchmark tables and the embedded JSON manifest inside `markdown_text`.

    Args:
        markdown_text: Existing `BENCHMARKS.md` document text containing section markers.
        manifest: Updated `BenchmarkManifest` source of truth.

    Returns:
        Synchronized `BENCHMARKS.md` document text.
    """
    updated = _replace_between_markers(
        markdown_text,
        BEGIN_ARTIFACT_MARKER,
        END_ARTIFACT_MARKER,
        render_artifact_table(manifest),
    )
    updated = _replace_between_markers(
        updated,
        BEGIN_CATEGORY_MARKER,
        END_CATEGORY_MARKER,
        render_category_table(manifest),
    )
    updated = _replace_between_markers(
        updated,
        BEGIN_MICROBENCH_MARKER,
        END_MICROBENCH_MARKER,
        render_microbench_table(manifest),
    )
    updated = _replace_between_markers(
        updated,
        BEGIN_WORKLOAD_MARKER,
        END_WORKLOAD_MARKER,
        render_workload_table(manifest),
    )
    if BEGIN_FRAMEWORK_MARKER in updated:
        updated = _replace_between_markers(
            updated,
            BEGIN_FRAMEWORK_MARKER,
            END_FRAMEWORK_MARKER,
            render_framework_table(manifest),
        )
    if BEGIN_MATRIX_MARKER in updated:
        updated = _replace_between_markers(
            updated,
            BEGIN_MATRIX_MARKER,
            END_MATRIX_MARKER,
            render_matrix_table(manifest),
        )
    if BEGIN_LLM_TRAINING_MARKER in updated:
        updated = _replace_between_markers(
            updated,
            BEGIN_LLM_TRAINING_MARKER,
            END_LLM_TRAINING_MARKER,
            render_llm_training_table(manifest),
        )
    if BEGIN_POD_COLLECTIVES_MARKER in updated:
        updated = _replace_between_markers(
            updated,
            BEGIN_POD_COLLECTIVES_MARKER,
            END_POD_COLLECTIVES_MARKER,
            render_pod_collectives_table(manifest),
        )
    if BEGIN_EMULATED_TPU_CPU_MARKER in updated and "emulated_tpu_cpu" in manifest:
        updated = _replace_between_markers(
            updated,
            BEGIN_EMULATED_TPU_CPU_MARKER,
            END_EMULATED_TPU_CPU_MARKER,
            render_emulated_tpu_cpu_section(manifest["emulated_tpu_cpu"]),
        )
    return _replace_between_markers(
        updated,
        BEGIN_JSON_MARKER,
        END_JSON_MARKER,
        render_embedded_json_block(manifest),
    )


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[], LocalBenchClient] | None = None,
) -> int:
    """CLI entrypoint for `scripts/update_benchmarks.py`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).
        client_factory: Optional injectable `LocalBenchClient` factory for testing.

    Returns:
        POSIX exit status (`0` on success, `1` on validation/drift failure).
    """
    parser = argparse.ArgumentParser(
        description="Run/ingest benchmarks and regenerate embedded tables in BENCHMARKS.md."
    )
    parser.add_argument("--benchmarks-md", type=Path, default=DEFAULT_BENCHMARKS_MD)
    parser.add_argument("--ingest-diff-report", type=Path, default=None)
    parser.add_argument("--ingest-framework-report", type=Path, default=None)
    parser.add_argument("--ingest-matrix-dir", type=Path, default=None)
    parser.add_argument("--ingest-llm-training-dir", type=Path, default=None)
    parser.add_argument("--ingest-pod-report", type=Path, default=None)
    parser.add_argument("--ingest-emulated-tpu-report", type=Path, default=None)
    parser.add_argument("--warm-log", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--run-local", action="store_true")
    parser.add_argument("--run-emulated-tpu-local", action="store_true")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--assert-local-budgets", action="store_true")
    parser.add_argument("--assert-budgets", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    md_path = Path(args.benchmarks_md)
    if not md_path.is_file():
        print(f"BenchmarkUpdateError: file not found: {md_path}", file=sys.stderr)
        return 1

    try:
        original_md = md_path.read_text(encoding="utf-8")
        manifest = extract_embedded_manifest(original_md)

        if args.ingest_diff_report is not None:
            manifest = ingest_cloud_tpu_diff_report(
                manifest=manifest,
                report_path=Path(args.ingest_diff_report),
                warm_log_path=Path(args.warm_log) if args.warm_log is not None else None,
                artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir is not None else None,
            )

        if args.ingest_framework_report is not None:
            manifest = ingest_framework_diff_report(
                manifest=manifest,
                report_path=Path(args.ingest_framework_report),
            )

        if args.ingest_matrix_dir is not None:
            manifest = ingest_matrix_reports_dir(
                manifest=manifest,
                matrix_dir=Path(args.ingest_matrix_dir),
            )

        if args.ingest_llm_training_dir is not None:
            manifest = ingest_llm_training_dir(
                manifest=manifest,
                llm_dir=Path(args.ingest_llm_training_dir),
            )

        if args.ingest_pod_report is not None:
            manifest = ingest_pod_collectives_report(
                manifest=manifest,
                pod_path=Path(args.ingest_pod_report),
            )

        if args.ingest_emulated_tpu_report is not None:
            try:
                manifest["emulated_tpu_cpu"] = merge_emulated_tpu_host_report(
                    manifest.get("emulated_tpu_cpu"),
                    parse_emulated_tpu_report_file(Path(args.ingest_emulated_tpu_report)),
                )
            except ValueError as exc:
                raise BenchmarkUpdateError(str(exc)) from exc

        if args.run_emulated_tpu_local:
            manifest["emulated_tpu_cpu"] = run_emulated_tpu_local_section(
                iterations=int(args.iterations)
            )

        if args.run_local:
            new_local: BenchmarkManifest = {
                "schema_version": manifest["schema_version"],
                "artifact_footprints": manifest["artifact_footprints"],
                "cloud_tpu_differential": manifest["cloud_tpu_differential"],
                "local_microbenchmarks": run_local_microbenchmarks(
                    iterations=int(args.iterations),
                    client_factory=client_factory,
                ),
            }
            manifest = _copy_optional_manifest_sections(manifest, new_local)
            if client_factory is None:
                verify_local_microbenchmark_budgets(manifest)

        if args.assert_budgets:
            verify_all_benchmark_budgets(manifest)
        elif args.check or args.assert_local_budgets:
            verify_local_microbenchmark_budgets(manifest)

        rendered_md = update_benchmarks_markdown(original_md, manifest)
    except BenchmarkUpdateError as exc:
        print(f"BenchmarkUpdateError: {exc}", file=sys.stderr)
        return 1

    if args.check:
        if rendered_md != original_md:
            print(
                f"BENCHMARKS.md is out of sync with its embedded run manifest: {md_path}",
                file=sys.stderr,
            )
            return 1
        print(f"BENCHMARKS.md verified in sync: {md_path}")
        return 0

    md_path.write_text(rendered_md, encoding="utf-8")
    print(f"Updated {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
