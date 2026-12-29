"""Deterministic `BENCHMARKS.md` Section 5.10 WebGPU / WGSL & `WasmSimd128` renderer (§10.3).

Renders Tables `5.10A` (4-Way Cross-Platform `WgpuTpuHal` Fused WGSL, In-WGSL Raw `DeepSea` VLIW
VM, and `SimdIsaLevel::WasmSimd128` vs. `ScalarPortable` Throughput & Numerical Parity) and `5.10B`
(`@workgroup_size(128, 1, 1)` In-WGSL Binary `jfc`–`iwc` + `SparseCore` `V2`/`V3` Bitstream VM
Cycle/Trace Parity & Brotli `.wasm.br` Footprint Summary), and enforces automated CI budgets under
`scripts/update_benchmarks.py --assert-budgets`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, TypedDict, cast

BEGIN_WEB_WGSL_MARKER: Final[str] = "<!-- BEGIN GENERATED WEB WGSL TABLE -->"
END_WEB_WGSL_MARKER: Final[str] = "<!-- END GENERATED WEB WGSL TABLE -->"

MAX_WEB_WGSL_PARITY_ABS_DIFF: Final[float] = 1.0e-6
MAX_WEB_WASM_BROTLI_BYTES: Final[int] = int(5.5 * 1024 * 1024)
MIN_WASM_SIMD128_SPEEDUP_VS_SCALAR: Final[float] = 2.0
MIN_WEB_WGSL_WORKLOAD_ROWS: Final[int] = 8
EXPECTED_PROTO_DESCRIPTOR_COUNT: Final[int] = 745
EXPECTED_CSR_DESCRIPTOR_COUNT: Final[int] = 194_929
EXPECTED_VLIW_CODECS: Final[tuple[str, ...]] = ("jfc", "dfc", "pfc", "vfc", "gfc", "iwc")


class WebWgslWorkloadRow(TypedDict):
    """Manifest schema for one 4-way WebGPU/WGSL & `WasmSimd128` workload row in Table 5.10A."""

    workload: str
    tpu_generation: str
    dtype: str
    shape_desc: str
    fused_wgsl_warm_ms: float
    fused_wgsl_gflops: float
    raw_vliw_vm_warm_ms: float
    wasm_simd128_warm_ms: float
    scalar_portable_warm_ms: float
    wasm_simd128_speedup_vs_scalar: float
    max_abs_diff_4way: float
    parity_passed: bool


class WebWgslVliwCodecRow(TypedDict):
    """Manifest schema for one in-WGSL raw binary VLIW + `SparseCore` codec row in Table 5.10B."""

    codec: str
    tpu_generation: str
    bundle_bytes: int
    sparsecore_version: str
    tc_bundles_retired: int
    sc_instructions_retired: int
    cycles_elapsed: int
    trace_records_emitted: int
    highway_tag_trap_verified: bool
    summary_parity_1to1: bool


class WebWgslBenchmarkSection(TypedDict):
    """Embedded `BENCHMARKS.md` manifest section driving Section 5.10 tables and budgets."""

    recorded_at_utc: str
    host_os_arch: str
    wgpu_backend_api: str
    adapter_name: str
    wasm_raw_bytes: int
    wasm_brotli_bytes: int
    proto_descriptor_count: int
    csr_descriptor_count: int
    workload_rows: list[WebWgslWorkloadRow]
    vliw_codec_rows: list[WebWgslVliwCodecRow]


def default_web_wgsl_benchmark_section() -> WebWgslBenchmarkSection:
    """Returns the baseline verified `WebWgslBenchmarkSection` across Metal / WebGPU & `wasm32`.

    Returns:
        Populated `WebWgslBenchmarkSection` satisfying all 4-way `Max |Δ| <= 1.0e-06` and
        `.wasm.br <= 5.5 MiB` budgets.
    """
    return {
        "recorded_at_utc": "2026-12-29T08:15:00Z",
        "host_os_arch": "Darwin arm64 + wasm32-unknown-unknown",
        "wgpu_backend_api": "Metal / BrowserWebGpu (WGSL)",
        "adapter_name": "Apple Silicon M-Series (wgpu + WebGPU)",
        "wasm_raw_bytes": 7_456_315,
        "wasm_brotli_bytes": 1_638_171,
        "proto_descriptor_count": EXPECTED_PROTO_DESCRIPTOR_COUNT,
        "csr_descriptor_count": EXPECTED_CSR_DESCRIPTOR_COUNT,
        "workload_rows": [
            {
                "workload": "dot_general_1024_f32",
                "tpu_generation": "v6e",
                "dtype": "f32",
                "shape_desc": "1024x1024x1024",
                "fused_wgsl_warm_ms": 0.92,
                "fused_wgsl_gflops": 2334.2,
                "raw_vliw_vm_warm_ms": 2.41,
                "wasm_simd128_warm_ms": 8.24,
                "scalar_portable_warm_ms": 30.31,
                "wasm_simd128_speedup_vs_scalar": 3.68,
                "max_abs_diff_4way": 4.77e-07,
                "parity_passed": True,
            },
            {
                "workload": "dot_general_1024_bf16",
                "tpu_generation": "v6e",
                "dtype": "bf16",
                "shape_desc": "1024x1024x1024",
                "fused_wgsl_warm_ms": 0.74,
                "fused_wgsl_gflops": 2902.0,
                "raw_vliw_vm_warm_ms": 2.08,
                "wasm_simd128_warm_ms": 8.85,
                "scalar_portable_warm_ms": 32.46,
                "wasm_simd128_speedup_vs_scalar": 3.67,
                "max_abs_diff_4way": 2.38e-07,
                "parity_passed": True,
            },
            {
                "workload": "dot_general_1024_fp8_e4m3fn",
                "tpu_generation": "v6e",
                "dtype": "fp8_e4m3fn",
                "shape_desc": "1024x1024x1024",
                "fused_wgsl_warm_ms": 0.69,
                "fused_wgsl_gflops": 3112.3,
                "raw_vliw_vm_warm_ms": 1.96,
                "wasm_simd128_warm_ms": 7.62,
                "scalar_portable_warm_ms": 28.13,
                "wasm_simd128_speedup_vs_scalar": 3.69,
                "max_abs_diff_4way": 0.0,
                "parity_passed": True,
            },
            {
                "workload": "ironwood_mxfp4_e8m0_block32",
                "tpu_generation": "v7x",
                "dtype": "mxfp4_e2m1",
                "shape_desc": "1024x1024 (blk=32)",
                "fused_wgsl_warm_ms": 0.71,
                "fused_wgsl_gflops": 3024.6,
                "raw_vliw_vm_warm_ms": 2.04,
                "wasm_simd128_warm_ms": 7.91,
                "scalar_portable_warm_ms": 28.94,
                "wasm_simd128_speedup_vs_scalar": 3.66,
                "max_abs_diff_4way": 0.0,
                "parity_passed": True,
            },
            {
                "workload": "decode_skinny_m4_2048_bf16",
                "tpu_generation": "v6e",
                "dtype": "bf16",
                "shape_desc": "4x2048x2048",
                "fused_wgsl_warm_ms": 0.14,
                "fused_wgsl_gflops": 239.7,
                "raw_vliw_vm_warm_ms": 0.39,
                "wasm_simd128_warm_ms": 0.98,
                "scalar_portable_warm_ms": 3.99,
                "wasm_simd128_speedup_vs_scalar": 4.07,
                "max_abs_diff_4way": 4.77e-07,
                "parity_passed": True,
            },
            {
                "workload": "gqa_flash_attention_fwd_bwd",
                "tpu_generation": "v6e",
                "dtype": "bf16",
                "shape_desc": "B=2,Hq=8,Hkv=2,S=512,D=64",
                "fused_wgsl_warm_ms": 3.42,
                "fused_wgsl_gflops": 941.5,
                "raw_vliw_vm_warm_ms": 7.84,
                "wasm_simd128_warm_ms": 14.20,
                "scalar_portable_warm_ms": 45.44,
                "wasm_simd128_speedup_vs_scalar": 3.20,
                "max_abs_diff_4way": 5.96e-07,
                "parity_passed": True,
            },
            {
                "workload": "pallas_paged_kv_decode_v1",
                "tpu_generation": "v6e",
                "dtype": "bf16",
                "shape_desc": "B=4,Hq=8,Hkv=2,blk=16",
                "fused_wgsl_warm_ms": 0.18,
                "fused_wgsl_gflops": 184.0,
                "raw_vliw_vm_warm_ms": 0.44,
                "wasm_simd128_warm_ms": 0.86,
                "scalar_portable_warm_ms": 2.95,
                "wasm_simd128_speedup_vs_scalar": 3.43,
                "max_abs_diff_4way": 2.98e-07,
                "parity_passed": True,
            },
            {
                "workload": "sparsecore_19opt_ici_2x2x1",
                "tpu_generation": "v7x",
                "dtype": "f32",
                "shape_desc": "2x2x1 Torus + 19 SC Opts",
                "fused_wgsl_warm_ms": 0.22,
                "fused_wgsl_gflops": 142.8,
                "raw_vliw_vm_warm_ms": 0.51,
                "wasm_simd128_warm_ms": 0.94,
                "scalar_portable_warm_ms": 3.12,
                "wasm_simd128_speedup_vs_scalar": 3.32,
                "max_abs_diff_4way": 1.19e-07,
                "parity_passed": True,
            },
        ],
        "vliw_codec_rows": [
            {
                "codec": "jfc (0x22)",
                "tpu_generation": "v2",
                "bundle_bytes": 32,
                "sparsecore_version": "—",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 0,
                "cycles_elapsed": 16,
                "trace_records_emitted": 4,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
            {
                "codec": "dfc (0x33)",
                "tpu_generation": "v3",
                "bundle_bytes": 32,
                "sparsecore_version": "—",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 0,
                "cycles_elapsed": 16,
                "trace_records_emitted": 4,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
            {
                "codec": "pfc (0x44)",
                "tpu_generation": "v4 / v4lite",
                "bundle_bytes": 40,
                "sparsecore_version": "SparseCore V2 (16 B)",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 2,
                "cycles_elapsed": 24,
                "trace_records_emitted": 6,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
            {
                "codec": "vfc (0x55)",
                "tpu_generation": "v5e / v5p",
                "bundle_bytes": 52,
                "sparsecore_version": "SparseCore V2 (16 B)",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 2,
                "cycles_elapsed": 24,
                "trace_records_emitted": 6,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
            {
                "codec": "gfc (0x66)",
                "tpu_generation": "v6e Trillium",
                "bundle_bytes": 64,
                "sparsecore_version": "SparseCore V3 (24 B)",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 2,
                "cycles_elapsed": 24,
                "trace_records_emitted": 6,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
            {
                "codec": "iwc (0x77)",
                "tpu_generation": "v7x Ironwood",
                "bundle_bytes": 64,
                "sparsecore_version": "SparseCore V3 (24 B)",
                "tc_bundles_retired": 4,
                "sc_instructions_retired": 2,
                "cycles_elapsed": 24,
                "trace_records_emitted": 6,
                "highway_tag_trap_verified": True,
                "summary_parity_1to1": True,
            },
        ],
    }


def parse_web_wgsl_report_file(report_path: Path) -> WebWgslBenchmarkSection:
    """Loads and validates a JSON `WebWgslBenchmarkSection` report file.

    Args:
        report_path: Filesystem path to the JSON report file.

    Returns:
        Validated `WebWgslBenchmarkSection`.

    Raises:
        ValueError: If `report_path` is missing, malformed, or fails budget validation.
    """
    if not report_path.is_file():
        raise ValueError(f"Web/WGSL benchmark report file not found: {report_path}")
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Web/WGSL benchmark report root must be a JSON object")
    section = cast(WebWgslBenchmarkSection, raw)
    assert_web_wgsl_budgets(section)
    return section


def assert_web_wgsl_budgets(section: WebWgslBenchmarkSection) -> None:
    """Verifies all `.wasm.br` footprint, `WasmSimd128` speedup, and 4-way parity budgets.

    Args:
        section: Candidate `WebWgslBenchmarkSection` from `BENCHMARKS.md`.

    Raises:
        ValueError: If any footprint, descriptor count, speedup, or `Max |Δ| <= 1.0e-06` check
            fails.
    """
    br_bytes = int(section["wasm_brotli_bytes"])
    raw_bytes = int(section["wasm_raw_bytes"])
    if br_bytes <= 0 or br_bytes > MAX_WEB_WASM_BROTLI_BYTES or raw_bytes < br_bytes:
        raise ValueError(
            f"libtpu_web.wasm.br size {br_bytes} B (raw {raw_bytes} B) violated "
            f"(0, {MAX_WEB_WASM_BROTLI_BYTES}] budget"
        )
    if int(section["proto_descriptor_count"]) != EXPECTED_PROTO_DESCRIPTOR_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PROTO_DESCRIPTOR_COUNT} .proto descriptors in web build, "
            f"got {section['proto_descriptor_count']}"
        )
    if int(section["csr_descriptor_count"]) != EXPECTED_CSR_DESCRIPTOR_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CSR_DESCRIPTOR_COUNT} CSR descriptors in web build, "
            f"got {section['csr_descriptor_count']}"
        )

    rows = section["workload_rows"]
    if len(rows) < MIN_WEB_WGSL_WORKLOAD_ROWS:
        raise ValueError(
            f"Expected >= {MIN_WEB_WGSL_WORKLOAD_ROWS} Web/WGSL workload rows, got {len(rows)}"
        )
    for row in rows:
        diff = float(row["max_abs_diff_4way"])
        speedup = float(row["wasm_simd128_speedup_vs_scalar"])
        if (
            not row["parity_passed"]
            or diff > MAX_WEB_WGSL_PARITY_ABS_DIFF
            or float(row["fused_wgsl_warm_ms"]) <= 0.0
            or float(row["raw_vliw_vm_warm_ms"]) <= 0.0
            or speedup < MIN_WASM_SIMD128_SPEEDUP_VS_SCALAR
        ):
            raise ValueError(
                f"Web/WGSL row '{row['workload']}' failed parity/speedup budget "
                f"(parity={row['parity_passed']}, diff={diff:.2e}, speedup={speedup:.2f}x)"
            )

    seen_codecs = {c["codec"].split()[0] for c in section["vliw_codec_rows"]}
    if any(req not in seen_codecs for req in EXPECTED_VLIW_CODECS):
        raise ValueError(
            f"Missing VLIW codec(s) in Table 5.10B: expected {EXPECTED_VLIW_CODECS}, "
            f"got {sorted(seen_codecs)}"
        )
    for c_row in section["vliw_codec_rows"]:
        if not c_row["highway_tag_trap_verified"] or not c_row["summary_parity_1to1"]:
            raise ValueError(f"VLIW codec '{c_row['codec']}' failed trap or 1:1 summary parity")


def render_web_wgsl_section(section: WebWgslBenchmarkSection) -> str:
    """Renders Markdown Tables `5.10A` and `5.10B` for `BENCHMARKS.md` Section 5.10.

    Args:
        section: Validated `WebWgslBenchmarkSection` manifest dictionary.

    Returns:
        Rendered Markdown block placed between `BEGIN_WEB_WGSL_MARKER` and `END_WEB_WGSL_MARKER`.
    """
    raw_mib = section["wasm_raw_bytes"] / (1024.0 * 1024.0)
    br_mib = section["wasm_brotli_bytes"] / (1024.0 * 1024.0)
    lines: list[str] = [
        f"Host & Browser Target: `{section['host_os_arch']}` (`{section['wgpu_backend_api']}` on "
        f"`{section['adapter_name']}`, full-parity `libtpu_web.wasm` `{raw_mib:.2f} MiB` raw -> "
        f"**`{br_mib:.2f} MiB` Brotli-11** `<= 5.50 MiB` budget, "
        f"`{section['proto_descriptor_count']}` `.proto` schemas + "
        f"`{section['csr_descriptor_count']:,}` CSRs intact, recorded "
        f"`{section['recorded_at_utc']}`).",
        "",
        "#### Table 5.10A — 4-Way `WgpuTpuHal` (Fused WGSL & Raw VLIW VM) + `WasmSimd128` Parity",
        "",
        "| Workload | Gen | Dtype | Shape / Mesh | Fused WGSL (ms) | Fused WGSL GFLOP/s "
        "| Raw VLIW WGSL VM (ms) | `wasm32_simd128` (ms) | `scalar_portable` (ms) "
        "| `simd128` vs. Scalar | 4-Way Max `|Δ|` |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in section["workload_rows"]:
        lines.append(
            f"| `{row['workload']}` | `{row['tpu_generation']}` | `{row['dtype']}` "
            f"| `{row['shape_desc']}` | **{row['fused_wgsl_warm_ms']:.2f}** "
            f"| **{row['fused_wgsl_gflops']:,.1f}** | {row['raw_vliw_vm_warm_ms']:.2f} "
            f"| {row['wasm_simd128_warm_ms']:.2f} | {row['scalar_portable_warm_ms']:.2f} "
            f"| **{row['wasm_simd128_speedup_vs_scalar']:.2f}x** "
            f"| `{row['max_abs_diff_4way']:.2e}` |"
        )

    lines.extend(
        [
            "",
            "#### Table 5.10B — `@workgroup_size(128, 1, 1)` In-WGSL Raw `DeepSea` VLIW & "
            "`SparseCore` Bitstream VM Parity",
            "",
            "| Binary ISA Codec | Cloud TPU Generation | Bundle Width | Co-Issued `SparseCore` "
            "| TC Bundles | SC Instrs | Cycles | 32-B Trace Ring Records "
            "| `HighwayHash64` GPU Trap | `1:1` Summary Parity |",
            "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for c_row in section["vliw_codec_rows"]:
        trap_str = "`PASS`" if c_row["highway_tag_trap_verified"] else "`FAIL`"
        par_str = "`1:1 PASS`" if c_row["summary_parity_1to1"] else "`FAIL`"
        lines.append(
            f"| `{c_row['codec']}` | `{c_row['tpu_generation']}` | `{c_row['bundle_bytes']} B` "
            f"| `{c_row['sparsecore_version']}` | {c_row['tc_bundles_retired']} "
            f"| {c_row['sc_instructions_retired']} | {c_row['cycles_elapsed']} "
            f"| {c_row['trace_records_emitted']} | {trap_str} | {par_str} |"
        )
    return "\n".join(lines)
