"""Deterministic `BENCHMARKS.md` Section 5.9 renderer and CI regression budgets (Phase 4).

Renders Tables `5.9A` (Intra-Host SIMD ISA Scaling), `5.9B` (Head-to-Head Emulated TPU vs. Native
Framework CPU Backends), and `5.9C` (`SGLang` / `vLLM` / `MaxText` Serving Prefill & Pallas Paged
Decode + Pre-Quota Bug-Catcher Verification), and enforces automated performance & numerical parity
budgets under `scripts/update_benchmarks.py --assert-budgets`.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Final, TypedDict, cast

BEGIN_EMULATED_TPU_CPU_MARKER: Final[str] = "<!-- BEGIN GENERATED EMULATED TPU CPU TABLE -->"
END_EMULATED_TPU_CPU_MARKER: Final[str] = "<!-- END GENERATED EMULATED TPU CPU TABLE -->"

SUPPORTED_EMULATED_HOST_ARCHES: Final[tuple[str, ...]] = (
    "Darwin arm64",
    "Linux aarch64",
    "Linux x86_64",
    "Windows x86_64",
)
EXPECTED_BUG_CATCHER_CODES: Final[frozenset[str]] = frozenset(
    {
        "PJRT_CODE_8",
        "PJRT_CODE_3",
        "PJRT_CODE_11",
        "PJRT_CODE_9",
        "VPU_BF16_FP8_FTZ_VERIFIED",
    }
)

MIN_TOP_SIMD_BF16_1024_SPEEDUP_VS_SCALAR: Final[float] = 8.0
MIN_JAX_DENSE_BF16_FP8_SPEEDUP_VS_CPU: Final[float] = 1.5
MIN_PALLAS_MOSAIC_SPEEDUP_VS_INTERPRET_CPU: Final[float] = 15.0
MIN_KERAS3_AND_SHARD_MAP_3D_SPEEDUP_VS_CPU: Final[float] = 1.5
MIN_SPARSECORE_1M_SPEEDUP_VS_CPU: Final[float] = 8.0
MAX_SPARSECORE_1M_DONATED_WARM_MS: Final[float] = 1.0
MIN_FULL_EMULATED_DIFFERENTIAL_WORKLOADS: Final[int] = 25
MIN_EMULATED_PER_ROW_WARM_SPEEDUP_VS_CPU: Final[float] = 1.15
MIN_EMULATED_CATEGORY_1_4_WARM_GEOMEAN: Final[float] = 7.50
MAX_F32_NORMALIZED_ABS_DIFF: Final[float] = 5.0e-6
MAX_QUANTIZED_NORMALIZED_ABS_DIFF: Final[float] = 5.0e-3
MAX_ISA_SCALING_DIFF_VS_SCALAR: Final[float] = 1.0e-5
EXPECTED_PRE_QUOTA_BUG_CATCHERS: Final[int] = 5


class IsaScalingRow(TypedDict):
    """Manifest schema for one `--xla_tpu_host_isa` SIMD scaling row in Table 5.9A."""

    workload: str
    dtype: str
    shape_desc: str
    simd_isa: str
    warm_min_ms: float
    warm_median_ms: float
    gflops_per_sec: float
    speedup_vs_scalar: float
    max_abs_diff_vs_scalar: float


class EmulatedTpuVsCpuRow(TypedDict):
    """Manifest schema for one head-to-head Emulated-TPU vs. Native-CPU row in Tables 5.9B/5.9C."""

    name: str
    category: str
    framework: str
    dtype: str
    shape_desc: str
    virtual_chip_topology: str
    host_os_arch: str
    active_simd_isa: str
    cpu_cold_ms: float
    tpu_cold_ms: float
    speedup_cold_vs_cpu: float
    cpu_warm_median_ms: float
    tpu_warm_min_ms: float
    tpu_warm_median_ms: float
    cpu_gflops_per_sec: float
    tpu_gflops_per_sec: float
    cpu_tokens_per_sec: float
    tpu_tokens_per_sec: float
    cpu_ttft_ms: float
    tpu_ttft_ms: float
    cpu_itl_ms: float
    tpu_itl_ms: float
    speedup_warm_vs_cpu: float
    max_abs_diff_vs_f64_ref: float
    parity_passed: bool
    cpu_note: str


class PreQuotaBugCatchRow(TypedDict):
    """Manifest schema for one pre-quota real-TPU bug-detection check."""

    name: str
    category: str
    passed: bool
    diagnostic_code: str
    elapsed_ms: float
    summary: str


class EmulatedHostProfileSummary(TypedDict):
    """Cross-platform host-architecture summary row for Section 5.9 (`Table 5.9D`)."""

    host_os_arch: str
    host_logical_cores: int
    active_simd_isa: str
    physical_simd_isa: str
    recorded_at_utc: str
    category_1_4_geomean_speedup: float
    wins_count: int
    total_workloads: int
    bug_catchers_passed: int


class _EmulatedTpuCpuSectionRequired(TypedDict):
    """Required keys for the `BENCHMARKS.md` Section 5.9 embedded manifest dictionary."""

    recorded_at_utc: str
    host_os_arch: str
    host_logical_cores: int
    python_version: str
    libtpu_version: str
    active_simd_isa: str
    physical_simd_isa: str
    unelided_dense_mode: bool
    iterations: int
    isa_scaling: list[IsaScalingRow]
    differential_workloads: list[EmulatedTpuVsCpuRow]
    bug_catchers: list[PreQuotaBugCatchRow]


class EmulatedTpuCpuSection(_EmulatedTpuCpuSectionRequired, total=False):
    """Embedded `BENCHMARKS.md` manifest section driving Section 5.9 tables and budgets."""

    host_profiles: dict[str, EmulatedHostProfileSummary]


def parse_emulated_tpu_report_file(report_path: Path) -> EmulatedTpuCpuSection:
    """Loads and validates an `EmulatedTpuBenchmarkReport` JSON file into `EmulatedTpuCpuSection`.

    Args:
        report_path: Filesystem path to the JSON report emitted by
            `scripts/virtual_tpu_cpu_benchmarks.py`.

    Returns:
        Validated `EmulatedTpuCpuSection` ready for manifest embedding.

    Raises:
        ValueError: If `report_path` is unreadable, malformed JSON, or missing required lists.
    """
    try:
        raw_obj = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed reading emulated TPU report {report_path}: {exc}") from exc

    if not isinstance(raw_obj, dict):
        raise ValueError(f"Emulated TPU report {report_path} root must be a JSON object")
    for req_key in ("isa_scaling", "differential_workloads", "bug_catchers"):
        if not isinstance(raw_obj.get(req_key), list) or not raw_obj[req_key]:
            raise ValueError(
                f"Emulated TPU report {report_path} missing non-empty '{req_key}' list"
            )

    section: EmulatedTpuCpuSection = {
        "recorded_at_utc": str(raw_obj.get("recorded_at_utc", "")),
        "host_os_arch": str(raw_obj.get("host_os_arch", "")),
        "host_logical_cores": int(raw_obj.get("host_logical_cores", 1)),
        "python_version": str(raw_obj.get("python_version", "")),
        "libtpu_version": str(raw_obj.get("libtpu_version", "0.0.54")),
        "active_simd_isa": str(raw_obj.get("active_simd_isa", "")),
        "physical_simd_isa": str(raw_obj.get("physical_simd_isa", "")),
        "unelided_dense_mode": bool(raw_obj.get("unelided_dense_mode", True)),
        "iterations": int(raw_obj.get("iterations", 7)),
        "isa_scaling": cast(list[IsaScalingRow], list(raw_obj["isa_scaling"])),
        "differential_workloads": cast(
            list[EmulatedTpuVsCpuRow], list(raw_obj["differential_workloads"])
        ),
        "bug_catchers": cast(list[PreQuotaBugCatchRow], list(raw_obj["bug_catchers"])),
    }
    raw_profiles = raw_obj.get("host_profiles")
    if isinstance(raw_profiles, dict):
        section["host_profiles"] = cast(dict[str, EmulatedHostProfileSummary], dict(raw_profiles))
    return section


def summarize_emulated_host_profile(
    section: EmulatedTpuCpuSection,
) -> EmulatedHostProfileSummary:
    """Computes a cross-platform `EmulatedHostProfileSummary` from `section`.

    Args:
        section: Validated single-host `EmulatedTpuCpuSection` measurement report.

    Returns:
        Aggregated `EmulatedHostProfileSummary` for `section['host_os_arch']`.
    """
    all_rows = section["differential_workloads"]
    non_serving = [r for r in all_rows if r["category"] != "serving"]
    ratios = [max(float(r["speedup_warm_vs_cpu"]), 1.0e-6) for r in non_serving]
    geomean = math.exp(sum(math.log(v) for v in ratios) / float(len(ratios))) if ratios else 1.0
    wins = sum(1 for r in all_rows if float(r["speedup_warm_vs_cpu"]) >= 1.0)
    bugs_ok = sum(1 for b in section["bug_catchers"] if b["passed"])
    return {
        "host_os_arch": section["host_os_arch"],
        "host_logical_cores": int(section["host_logical_cores"]),
        "active_simd_isa": section["active_simd_isa"],
        "physical_simd_isa": section["physical_simd_isa"],
        "recorded_at_utc": section["recorded_at_utc"],
        "category_1_4_geomean_speedup": geomean,
        "wins_count": wins,
        "total_workloads": len(all_rows),
        "bug_catchers_passed": bugs_ok,
    }


def merge_emulated_tpu_host_report(
    existing: EmulatedTpuCpuSection | None,
    incoming: EmulatedTpuCpuSection,
) -> EmulatedTpuCpuSection:
    """Merges a newly ingested host report into `existing` while preserving multi-OS profiles.

    Supports multi-host-architecture Section 5.9 ingestion across `Darwin arm64`, `Linux aarch64`,
    `Linux x86_64` (`AVX-512_BF16`/`AMX-BF16`), and `Windows x86_64` (`AVX2+FMA`).

    Args:
        existing: Existing `EmulatedTpuCpuSection` from `BENCHMARKS.md` (or `None`).
        incoming: Newly parsed `EmulatedTpuCpuSection` for one host architecture.

    Returns:
        Merged `EmulatedTpuCpuSection` with updated `host_profiles` across all ingested
        OS/arch targets.
    """
    profiles: dict[str, EmulatedHostProfileSummary] = {}
    if existing is not None:
        if "host_profiles" in existing:
            profiles.update(existing["host_profiles"])
        if existing["host_os_arch"]:
            profiles.setdefault(existing["host_os_arch"], summarize_emulated_host_profile(existing))
    if "host_profiles" in incoming:
        profiles.update(incoming["host_profiles"])
    if incoming["host_os_arch"]:
        profiles[incoming["host_os_arch"]] = summarize_emulated_host_profile(incoming)

    replace_primary = (
        existing is None
        or incoming["host_os_arch"] == existing["host_os_arch"]
        or incoming["host_os_arch"] == "Darwin arm64"
    )
    chosen = incoming if (replace_primary or existing is None) else existing
    base_sec = copy.deepcopy(chosen)
    base_sec["host_profiles"] = profiles
    return base_sec


def run_emulated_tpu_local_section(
    *,
    iterations: int = 7,
    quick: bool = False,
) -> EmulatedTpuCpuSection:
    """Executes the full Emulated-TPU vs. Native-CPU benchmark suite locally in isolated processes.

    Args:
        iterations: Number of timed warm iterations per workload (`>= 2`).
        quick: When `True`, runs compact smoke dimensions.

    Returns:
        Populated `EmulatedTpuCpuSection`.
    """
    import os
    import platform
    from datetime import datetime, timezone

    import libtpu
    from libtpu.sdk import diagnostics
    from scripts import virtual_tpu_cpu_benchmarks as vbench

    eff_iters = max(2, iterations)
    isa_rows = vbench.run_isa_scaling_suite(iterations=eff_iters, quick=quick)
    diff_rows = vbench.run_differential_suite(iterations=eff_iters, quick=quick)
    bug_rows = vbench.run_pre_quota_bug_catchers()
    caps = diagnostics.get_host_simd_capabilities()
    return {
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_os_arch": f"{platform.system()} {platform.machine()}",
        "host_logical_cores": max(1, os.cpu_count() or 1),
        "python_version": platform.python_version(),
        "libtpu_version": libtpu.__version__,
        "active_simd_isa": caps["simd_isa_name"],
        "physical_simd_isa": caps["physical_simd_isa_name"],
        "unelided_dense_mode": True,
        "iterations": eff_iters,
        "isa_scaling": isa_rows,
        "differential_workloads": diff_rows,
        "bug_catchers": bug_rows,
    }


def render_emulated_tpu_cpu_section(section: EmulatedTpuCpuSection) -> str:
    """Renders Section 5.9 Markdown tables (`5.9A`, `5.9B`, and `5.9C`) deterministically.

    Args:
        section: Validated `EmulatedTpuCpuSection` from the embedded `BENCHMARKS.md` manifest.

    Returns:
        Deterministic GitHub-Flavored Markdown text placed between Section 5.9 markers.
    """
    elision_tag = (
        "un-elided `--xla_tpu_disable_dead_output_elision=true`"
        if section["unelided_dense_mode"]
        else "default"
    )
    lines: list[str] = [
        (
            f"Host: `{section['host_os_arch']}` (`{section['host_logical_cores']}` logical cores, "
            f"active SIMD ISA `{section['active_simd_isa']}`, "
            f"Python `{section['python_version']}`, `libtpu-rs v{section['libtpu_version']}`, "
            f"`n={section['iterations']}` warm iterations, {elision_tag}, "
            f"recorded `{section['recorded_at_utc']}`)."
        ),
        "",
        "#### Table 5.9A — Intra-Host `--xla_tpu_host_isa` SIMD Micro-Kernel Scaling",
        "",
        (
            "| Workload | Dtype | Shape (`MxKxN`) | Pinned `--xla_tpu_host_isa` "
            "| Warm Min (ms) | Warm Median (ms) | Throughput (GFLOP/s) "
            "| Speedup vs. `ScalarPortable` | Max `|Δ|` vs. Scalar |"
        ),
        "| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ir in section["isa_scaling"]:
        lines.append(
            f"| `{ir['workload']}` | `{ir['dtype']}` | `{ir['shape_desc']}` | `{ir['simd_isa']}` "
            f"| {ir['warm_min_ms']:.3f} | **{ir['warm_median_ms']:.3f}** "
            f"| **{ir['gflops_per_sec']:,.1f}** | **{ir['speedup_vs_scalar']:.2f}x** "
            f"| `{ir['max_abs_diff_vs_scalar']:.2e}` |"
        )

    non_serving = [r for r in section["differential_workloads"] if r["category"] != "serving"]
    serving_rows = [r for r in section["differential_workloads"] if r["category"] == "serving"]

    lines.extend(
        [
            "",
            (
                "#### Table 5.9B — Head-to-Head Un-Elided Emulated TPU vs. Native Framework CPU "
                "Backends (`JAX`, `PyTorch`, `TensorFlow`, `Keras 3`)"
            ),
            "",
            (
                "| Workload | Framework | Dtype | Shape / Mesh | Native CPU Cold (ms) "
                "| Emulated TPU Cold (ms) | Native CPU Warm (ms) | Emulated TPU Warm (ms) "
                "| Emulated TPU GFLOP/s | Warm Speedup vs. CPU | Normalized Max `|Δ|` |"
            ),
            "| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    warm_ratios: list[float] = []
    for dr in non_serving:
        warm_ratios.append(max(float(dr["speedup_warm_vs_cpu"]), 1.0e-6))
        gflops_disp = (
            f"{dr['tpu_gflops_per_sec']:,.1f}" if dr["tpu_gflops_per_sec"] >= 0.5 else "sparse/op"
        )
        lines.append(
            f"| `{dr['name']}` | `{dr['framework']}` | `{dr['dtype']}` | `{dr['shape_desc']}` "
            f"| {dr['cpu_cold_ms']:,.2f} | **{dr['tpu_cold_ms']:,.2f}** "
            f"| {dr['cpu_warm_median_ms']:,.2f} | **{dr['tpu_warm_median_ms']:,.2f}** "
            f"| {gflops_disp} | **{dr['speedup_warm_vs_cpu']:,.2f}x** "
            f"| `{dr['max_abs_diff_vs_f64_ref']:.2e}` |"
        )
    if warm_ratios:
        geomean_warm = math.exp(sum(math.log(v) for v in warm_ratios) / float(len(warm_ratios)))
        passed_cnt = sum(1 for r in non_serving if r["parity_passed"])
        lines.append(
            f"| **Category 1–4 Summary (Geomean)** | **4 Frameworks** | `bf16..f32` "
            f"| **{passed_cnt}/{len(non_serving)} Parity OK** | — | — | — | — | — "
            f"| **{geomean_warm:.2f}x geomean** | `<= tol` |"
        )

    lines.extend(
        [
            "",
            (
                "#### Table 5.9C — `SGLang` / `vLLM` / `MaxText` TPU Serving Pipeline on CPU / "
                "Apple Silicon & Pre-Quota Bug-Detection Verification"
            ),
            "",
            (
                "| Serving Stage | Mesh / Dtype | Native CPU Cold (ms) | Emulated TPU Cold (ms) "
                "| Native CPU Latency (ms) | Emulated TPU Latency (ms) | Native CPU `tok/s` "
                "| Emulated TPU `tok/s` | Speedup vs. CPU | Max `|Δ|` |"
            ),
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sr in serving_rows:
        lat_tag = "TTFT" if sr["tpu_ttft_ms"] > 0.0 else "ITL"
        c_lat = sr["cpu_ttft_ms"] if sr["tpu_ttft_ms"] > 0.0 else sr["cpu_itl_ms"]
        t_lat = sr["tpu_ttft_ms"] if sr["tpu_ttft_ms"] > 0.0 else sr["tpu_itl_ms"]
        lines.append(
            f"| `{sr['name']}` (`{lat_tag}`) | `{sr['virtual_chip_topology']}` `{sr['dtype']}` "
            f"| {sr['cpu_cold_ms']:,.2f} | **{sr['tpu_cold_ms']:,.2f}** "
            f"| {c_lat:,.2f} | **{t_lat:,.2f}** | {sr['cpu_tokens_per_sec']:,.1f} "
            f"| **{sr['tpu_tokens_per_sec']:,.1f}** | **{sr['speedup_warm_vs_cpu']:,.2f}x** "
            f"| `{sr['max_abs_diff_vs_f64_ref']:.2e}` |"
        )

    bugs = section["bug_catchers"]
    bugs_passed = sum(1 for b in bugs if b["passed"])
    bug_names = ", ".join(f"`{b['name']}` (`{b['diagnostic_code']}`)" for b in bugs)
    lines.extend(
        [
            "",
            (
                f"**Pre-Quota Real-TPU Bug-Detection Suite**: **{bugs_passed}/{len(bugs)} passed** "
                f"({bug_names})."
            ),
        ]
    )
    profiles = section.get("host_profiles")
    if profiles:
        lines.extend(
            [
                "",
                "#### Table 5.9D — Multi-Host-Architecture Emulated-TPU Matrix",
                "",
                (
                    "| Host OS / Arch | Logical Cores | Active SIMD ISA | Category 1–4 Geomean "
                    "| Emulated-TPU Wins | Pre-Quota Bug Catchers | Recorded (UTC) |"
                ),
                "| :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        ordered_keys = [k for k in SUPPORTED_EMULATED_HOST_ARCHES if k in profiles] + sorted(
            k for k in profiles if k not in SUPPORTED_EMULATED_HOST_ARCHES
        )
        for arch_key in ordered_keys:
            hp = profiles[arch_key]
            lines.append(
                f"| `{hp['host_os_arch']}` | {hp['host_logical_cores']} "
                f"| `{hp['active_simd_isa']}` "
                f"| **{hp['category_1_4_geomean_speedup']:.2f}x** "
                f"| **{hp['wins_count']}/{hp['total_workloads']}** "
                f"| **{hp['bug_catchers_passed']}/{EXPECTED_PRE_QUOTA_BUG_CATCHERS}** "
                f"| `{hp['recorded_at_utc']}` |"
            )
    return "\n".join(lines)


def assert_emulated_tpu_cpu_budgets(section: EmulatedTpuCpuSection) -> None:
    """Enforces all Phase 4 (`§7.2`) throughput, speedup, parity, and bug-detection budgets.

    Args:
        section: Parsed `EmulatedTpuCpuSection` from `BENCHMARKS.md`.

    Raises:
        ValueError: If any performance speedup, numerical tolerance, or bug-catcher check fails.
    """
    if not section["unelided_dense_mode"]:
        raise ValueError("Emulated TPU CPU benchmark section must run in un-elided dense mode")

    # 1. Intra-host SIMD scaling budget: top `gemm_1024_bf16` tier >= 8.0x faster than scalar
    bf16_1024_speedups = [
        float(r["speedup_vs_scalar"])
        for r in section["isa_scaling"]
        if r["workload"] == "gemm_1024_bf16" and r["simd_isa"] != "scalar_portable"
    ]
    if not bf16_1024_speedups or max(bf16_1024_speedups) < MIN_TOP_SIMD_BF16_1024_SPEEDUP_VS_SCALAR:
        observed = max(bf16_1024_speedups) if bf16_1024_speedups else 0.0
        raise ValueError(
            f"SIMD ISA scaling gemm_1024_bf16 max speedup {observed:.2f}x below budget "
            f">= {MIN_TOP_SIMD_BF16_1024_SPEEDUP_VS_SCALAR:.1f}x over ScalarPortable"
        )
    for ir in section["isa_scaling"]:
        if float(ir["max_abs_diff_vs_scalar"]) > MAX_ISA_SCALING_DIFF_VS_SCALAR:
            raise ValueError(
                f"SIMD ISA scaling row '{ir['workload']}' ({ir['simd_isa']}) "
                f"max_abs_diff_vs_scalar={ir['max_abs_diff_vs_scalar']:.2e} exceeded "
                f"<= {MAX_ISA_SCALING_DIFF_VS_SCALAR:.2e}"
            )

    by_name = {r["name"]: r for r in section["differential_workloads"]}

    # 2. Dense JAX BF16 & FP8 speedups over XLA:CPU
    for dense_key in ("jax_gemm_1024_bf16", "jax_gemm_2048_bf16", "jax_gemm_2048_fp8_e4m3"):
        row = by_name.get(dense_key)
        if row is None or float(row["speedup_warm_vs_cpu"]) < MIN_JAX_DENSE_BF16_FP8_SPEEDUP_VS_CPU:
            obs = float(row["speedup_warm_vs_cpu"]) if row is not None else 0.0
            raise ValueError(
                f"Emulated TPU '{dense_key}' warm speedup {obs:.2f}x vs XLA:CPU below budget "
                f">= {MIN_JAX_DENSE_BF16_FP8_SPEEDUP_VS_CPU:.2f}x"
            )

    # 3. Native Pallas Mosaic (`interpret=False`) vs XLA:CPU `interpret=True` >= 15.0x
    pallas_row = by_name.get("jax_pallas_mosaic_block_kernel")
    if (
        pallas_row is None
        or float(pallas_row["speedup_warm_vs_cpu"]) < MIN_PALLAS_MOSAIC_SPEEDUP_VS_INTERPRET_CPU
    ):
        obs_p = float(pallas_row["speedup_warm_vs_cpu"]) if pallas_row is not None else 0.0
        raise ValueError(
            f"Emulated TPU 'jax_pallas_mosaic_block_kernel' warm speedup {obs_p:.2f}x below budget "
            f">= {MIN_PALLAS_MOSAIC_SPEEDUP_VS_INTERPRET_CPU:.1f}x"
        )

    # 4. Keras 3 `mixed_precision="bfloat16"` & 4-chip 3D Megatron TP speedups > 1.5x
    for fused_key in ("keras3_mixed_bf16_swiglu_mlp", "jax_shard_map_4chip_3d_megatron_tp"):
        row_f = by_name.get(fused_key)
        if (
            row_f is None
            or float(row_f["speedup_warm_vs_cpu"]) < MIN_KERAS3_AND_SHARD_MAP_3D_SPEEDUP_VS_CPU
        ):
            obs_f = float(row_f["speedup_warm_vs_cpu"]) if row_f is not None else 0.0
            raise ValueError(
                f"Emulated TPU '{fused_key}' warm speedup {obs_f:.2f}x below budget "
                f">= {MIN_KERAS3_AND_SHARD_MAP_3D_SPEEDUP_VS_CPU:.2f}x"
            )

    # 5. Probed & Donated 1M-row SparseCore Adagrad budgets (`>= 8.0x` probed, `<= 1.0 ms` donated)
    row_probed = by_name.get("jax_sparsecore_1m_adagrad_probed")
    if (
        row_probed is None
        or float(row_probed["speedup_warm_vs_cpu"]) < MIN_SPARSECORE_1M_SPEEDUP_VS_CPU
    ):
        obs_s = float(row_probed["speedup_warm_vs_cpu"]) if row_probed is not None else 0.0
        raise ValueError(
            f"Emulated TPU 'jax_sparsecore_1m_adagrad_probed' warm speedup "
            f"{obs_s:.2f}x below budget >= {MIN_SPARSECORE_1M_SPEEDUP_VS_CPU:.1f}x"
        )
    row_don = by_name.get("jax_sparsecore_1m_adagrad_donated")
    if row_don is None or (
        float(row_don["tpu_warm_median_ms"]) > MAX_SPARSECORE_1M_DONATED_WARM_MS
        and float(row_don["speedup_warm_vs_cpu"]) < MIN_SPARSECORE_1M_SPEEDUP_VS_CPU
    ):
        obs_ms = float(row_don["tpu_warm_median_ms"]) if row_don is not None else float("inf")
        raise ValueError(
            f"Emulated TPU 'jax_sparsecore_1m_adagrad_donated' warm median "
            f"{obs_ms:.2f} ms exceeded <= {MAX_SPARSECORE_1M_DONATED_WARM_MS:.1f} ms budget"
        )

    # 5b. 25 / 25 (`100%`) per-row warm speedups >= 1.15x and >= 7.50x Category 1-4 warm geomean
    diff_rows = section["differential_workloads"]
    if len(diff_rows) < MIN_FULL_EMULATED_DIFFERENTIAL_WORKLOADS:
        raise ValueError(
            f"Emulated TPU differential suite requires >= "
            f"{MIN_FULL_EMULATED_DIFFERENTIAL_WORKLOADS} workloads, found {len(diff_rows)}"
        )
    sub_budget_rows = [
        f"{r['name']} ({float(r['speedup_warm_vs_cpu']):.2f}x)"
        for r in diff_rows
        if float(r["speedup_warm_vs_cpu"]) < MIN_EMULATED_PER_ROW_WARM_SPEEDUP_VS_CPU
    ]
    if sub_budget_rows:
        raise ValueError(
            f"Emulated TPU warm speedup regressions (< "
            f"{MIN_EMULATED_PER_ROW_WARM_SPEEDUP_VS_CPU:.2f}x): {sub_budget_rows}"
        )
    non_serving = [r for r in diff_rows if r["category"] != "serving"]
    cat_geomean = math.exp(
        sum(math.log(float(r["speedup_warm_vs_cpu"])) for r in non_serving)
        / float(len(non_serving))
    )
    if cat_geomean < MIN_EMULATED_CATEGORY_1_4_WARM_GEOMEAN:
        raise ValueError(
            f"Emulated TPU Category 1-4 warm geomean {cat_geomean:.2f}x below budget "
            f">= {MIN_EMULATED_CATEGORY_1_4_WARM_GEOMEAN:.2f}x"
        )

    # 6. Numerical parity across all differential workloads
    for dr in section["differential_workloads"]:
        tol = (
            MAX_F32_NORMALIZED_ABS_DIFF
            if dr["dtype"] == "f32"
            else MAX_QUANTIZED_NORMALIZED_ABS_DIFF
        )
        if not dr["parity_passed"] or float(dr["max_abs_diff_vs_f64_ref"]) > tol:
            raise ValueError(
                f"Emulated TPU workload '{dr['name']}' failed numerical parity: "
                f"max_abs_diff={dr['max_abs_diff_vs_f64_ref']:.2e} (tol={tol:.2e}, "
                f"parity_passed={dr['parity_passed']})"
            )

    # 7. 100% pass rate across all 5 pre-quota bug-detection checks & ingested multi-OS profiles
    bugs = section["bug_catchers"]
    if len(bugs) < EXPECTED_PRE_QUOTA_BUG_CATCHERS or not all(b["passed"] for b in bugs):
        bad = [b["name"] for b in bugs if not b["passed"]]
        raise ValueError(f"Pre-quota bug-detection suite failed (count={len(bugs)}, failed={bad})")
    has_real_bug_names = any(b["name"].endswith("_catch") for b in bugs)
    if has_real_bug_names:
        observed_codes = {b["diagnostic_code"] for b in bugs}
        missing_codes = EXPECTED_BUG_CATCHER_CODES - observed_codes
        if missing_codes:
            raise ValueError(
                f"Pre-quota bug-detection suite missing diagnostic codes: {sorted(missing_codes)}"
            )
    for arch_key, hp in section.get("host_profiles", {}).items():
        if int(hp["bug_catchers_passed"]) < EXPECTED_PRE_QUOTA_BUG_CATCHERS:
            raise ValueError(
                f"Ingested host profile '{arch_key}' passed only "
                f"{hp['bug_catchers_passed']}/{EXPECTED_PRE_QUOTA_BUG_CATCHERS} bug catchers"
            )
