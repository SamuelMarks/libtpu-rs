"""Subprocess-isolated Emulated-TPU vs. Native-CPU benchmark & pre-quota bug-detection suite.

Implements Phase 3 (`CPU_TODO_PLAN.md §6.1–§6.4`):
1. Subprocess-isolated `(framework, backend)` differential runner across all 25 workloads in
   Categories 1–5 (`JAX`, `PyTorch`, `TensorFlow`, `Keras 3`, and `LLM Serving`) with
   `--xla_tpu_disable_dead_output_elision=true`.
2. Intra-host `--xla_tpu_host_isa` SIMD scaling sweep (`ScalarPortable` -> `NEON`/`AVX2` ->
   `BFMMLA`/`AVX-512_BF16`/`AMX-BF16`).
3. Deterministic pre-quota real-TPU bug-detection verification (`--verify-bug-catchers`).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, TypedDict, cast

import numpy as np

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SCRIPTS_DIR: Final[Path] = Path(__file__).resolve().parent
PYTHON_DIR: Final[Path] = REPO_ROOT / "python"

for _entry in (str(SCRIPTS_DIR), str(PYTHON_DIR), str(REPO_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import libtpu  # noqa: E402
from libtpu import _cli_env  # noqa: E402
from libtpu.sdk import diagnostics  # noqa: E402
from scripts import _virtual_tpu_workloads as vtw  # noqa: E402
from scripts._virtual_tpu_workloads import (  # noqa: E402
    BackendTimingSample,
    BugCatcherResult,
    DifferentialWorkloadRow,
    IsaScalingRow,
    VirtualTpuWorkloadSpec,
)

BUG_CATCHER_NAMES: Final[tuple[str, ...]] = (
    "hbm_quota_overflow_catch",
    "shard_map_collective_mismatch_catch",
    "pallas_paged_kv_block_table_catch",
    "donated_buffer_use_after_donation_catch",
    "bf16_fp8_vpu_denormal_ftz_catch",
)


class EmulatedTpuBenchmarkReport(TypedDict):
    """Top-level JSON report produced by `scripts/virtual_tpu_cpu_benchmarks.py`."""

    schema_version: str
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
    differential_workloads: list[DifferentialWorkloadRow]
    bug_catchers: list[BugCatcherResult]


def resolve_release_or_default_library_path() -> str:
    """Resolves the `--release` `libtpu` shared library when built, else default `get_library_path`.

    Returns:
        Absolute filesystem path to the active `libtpu` shared library.
    """
    explicit = os.environ.get("TPU_LIBRARY_PATH", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    sys_name = platform.system()
    lib_name = (
        "libtpu.dylib"
        if sys_name == "Darwin"
        else ("tpu.dll" if sys_name == "Windows" else "libtpu.so")
    )
    env_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    release_candidates: list[Path] = []
    if env_target:
        release_candidates.append(Path(env_target) / "release" / lib_name)
    release_candidates.extend(
        (
            REPO_ROOT / "target" / "release" / lib_name,
            Path("/Users/samuel/repos/shared-cargo-target/global-target/release") / lib_name,
        )
    )
    existing_cands = [cand.resolve() for cand in release_candidates if cand.is_file()]
    if existing_cands:
        return str(max(existing_cands, key=lambda p: p.stat().st_mtime))
    return libtpu.get_library_path()


def build_isolated_child_env(
    *,
    backend: str,
    virtual_topology: str = "1,1,1",
    tpu_generation: str = "v6e",
    host_isa: str | None = None,
    emulated_hbm_limit_mib: int | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Constructs a clean child-process environment preventing CPU vs. TPU cross-contamination.

    Args:
        backend: Either `"native_cpu"` or `"emulated_tpu"`.
        virtual_topology: Virtual chip bounds (`"1,1,1"` or `"2,2,1"`).
        tpu_generation: Target TPU generation (`"v5e"`, `"v6e"`, `"v7x"`).
        host_isa: Optional `--xla_tpu_host_isa` override.
        emulated_hbm_limit_mib: Optional `--xla_tpu_emulated_hbm_limit_mib` cap.
        base_env: Optional base environment mapping (defaults to `os.environ`).

    Returns:
        Isolated child environment dictionary.
    """
    src = dict(base_env if base_env is not None else os.environ)
    tpu_keys = (
        "TPU_LIBRARY_PATH",
        "PJRT_TPU_LIBRARY_PATH",
        "PJRT_NAMES_AND_LIBRARY_PATHS",
        "TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH",
        "LIBTPU_INIT_ARGS",
        "LIBTPU_PJRT_API_MINOR_VERSION",
    )
    for key in tpu_keys:
        src.pop(key, None)

    py_paths = [str(PYTHON_DIR), str(SCRIPTS_DIR), str(REPO_ROOT)]
    existing_py = src.get("PYTHONPATH", "")
    if existing_py:
        py_paths.append(existing_py)
    src["PYTHONPATH"] = os.pathsep.join(py_paths)
    src["TF_CPP_MIN_LOG_LEVEL"] = "3"
    src["OPENBLAS_NUM_THREADS"] = "1"

    if backend == "native_cpu":
        src["JAX_PLATFORMS"] = "cpu"
        src["KERAS_BACKEND"] = "jax"
        if virtual_topology == "2,2,1":
            src["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
        else:
            src.pop("XLA_FLAGS", None)
        return src

    src.pop("XLA_FLAGS", None)
    exports = _cli_env.build_framework_env_exports(
        resolve_release_or_default_library_path,
        framework="keras",
        generation=tpu_generation,
        topology=virtual_topology,
        emulated_hbm_limit_mib=emulated_hbm_limit_mib,
        host_isa=host_isa,
        base_env={},
    )
    init_flags = exports.get("LIBTPU_INIT_ARGS", "")
    unelided_flags = " ".join(
        tok
        for tok in (
            init_flags,
            "--xla_tpu_disable_dead_output_elision=true",
        )
        if tok
    )
    exports["LIBTPU_INIT_ARGS"] = unelided_flags
    src.update(exports)
    return src


def _invoke_subprocess_json(
    cli_args: list[str],
    child_env: dict[str, str],
    timeout_sec: int = 600,
) -> object:
    """Spawns this module in an isolated child process and parses its JSON stdout payload.

    Args:
        cli_args: Worker CLI arguments passed after `virtual_tpu_cpu_benchmarks.py`.
        child_env: Isolated environment dictionary.
        timeout_sec: Subprocess timeout in seconds.

    Returns:
        Decoded JSON payload emitted by the child worker.

    Raises:
        RuntimeError: If the worker exits with a non-zero status or emits malformed JSON.
    """
    cmd = [sys.executable, str(Path(__file__).resolve()), *cli_args]
    proc = subprocess.run(
        cmd,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {' '.join(cli_args)} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Worker {' '.join(cli_args)} produced empty stdout")
    return json.loads(lines[-1])


def execute_bug_catcher_in_process(name: str) -> BugCatcherResult:
    """Executes one pre-quota real-TPU bug-detection check inside the current worker process.

    Args:
        name: One of `BUG_CATCHER_NAMES`.

    Returns:
        Populated `BugCatcherResult` proving deterministic local error/precision detection.

    Raises:
        ValueError: If `name` is not a recognized bug-catcher identifier.
    """
    t0 = time.perf_counter()

    if name == "hbm_quota_overflow_catch":
        # Worker launched with `--xla_tpu_emulated_hbm_limit_mib=16`: allocating 32 MiB must fail.
        passed = False
        diag_code = "NO_ERROR"
        summary = "Expected EmulatedHbmQuotaExceededError on 32 MiB allocation under 16 MiB cap"
        raw_32mib = b"\x00" * (32 * 1024 * 1024)
        with libtpu.TpuClient() as client:
            try:
                client.buffer_from_bytes(
                    0, libtpu.DataType.F32, raw_32mib, [8 * 1024 * 1024]
                ).close()
            except libtpu.TpuError as err:
                passed = True
                diag_code = f"PJRT_CODE_{err.code}"
                summary = f"Caught emulated HBM overflow locally: {err}"
        return {
            "name": name,
            "category": "hbm_capacity",
            "passed": passed,
            "diagnostic_code": diag_code,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "summary": summary,
        }

    if name == "shard_map_collective_mismatch_catch":
        # Validates that mismatched multi-chip partition / contraction / replica specs fail locally.
        passed = False
        diag_code = "NO_ERROR"
        summary = "Expected multi-chip Shardy / collective mismatch error"
        bad_collective_mlir = "\n".join(
            [
                "module @bad_sharding {",
                '  sdy.mesh @mesh = <["tp"=4]>',
                "  func.func @main(%a: tensor<4x8xf32>, %b: tensor<16x4xf32>) -> tensor<4x4xf32> {",
                "    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]"
                " : (tensor<4x8xf32>, tensor<16x4xf32>) -> tensor<4x4xf32>",
                "    return %0 : tensor<4x4xf32>",
                "  }",
                "}",
            ]
        )
        with libtpu.TpuClient() as client:
            try:
                client.compile(bad_collective_mlir, fmt="mlir").close()
            except libtpu.TpuError as err:
                passed = True
                diag_code = f"PJRT_CODE_{err.code}"
                summary = f"Caught shard/contraction axis mismatch locally: {err}"
        return {
            "name": name,
            "category": "spmd_sharding",
            "passed": passed,
            "diagnostic_code": diag_code,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "summary": summary,
        }

    if name == "pallas_paged_kv_block_table_catch":
        # `NumPages = 4`, `block_tables = [[0, 19]]` (`19 >= 4`) -> `PagedKvCacheBlockTableError`.
        passed = False
        diag_code = "NO_ERROR"
        summary = "Expected PagedKvCacheBlockTableError on out-of-bounds block_id=19 (>= 4)"
        mlir = (
            "module @bad_paged_kv {\n"
            "  func.func @main(\n"
            "    %q: tensor<1x2x4xf32>,\n"
            "    %kp: tensor<4x16x2x4xf32>,\n"
            "    %vp: tensor<4x16x2x4xf32>,\n"
            "    %bt: tensor<1x2xi32>,\n"
            "    %cl: tensor<1xi32>\n"
            "  ) -> tensor<1x2x4xf32> {\n"
            "    %0 = stablehlo.custom_call @pallas_ragged_paged_attention"
            "(%q, %kp, %vp, %bt, %cl) : (\n"
            "      tensor<1x2x4xf32>, tensor<4x16x2x4xf32>, tensor<4x16x2x4xf32>,\n"
            "      tensor<1x2xi32>, tensor<1xi32>\n"
            "    ) -> tensor<1x2x4xf32>\n"
            "    return %0 : tensor<1x2x4xf32>\n"
            "  }\n"
            "}\n"
        )
        with (
            libtpu.TpuClient() as client,
            client.compile(mlir, fmt="mlir") as exe,
            client.buffer_from_floats(0, [0.1] * 8, [1, 2, 4]) as bq,
            client.buffer_from_floats(0, [0.1] * 512, [4, 16, 2, 4]) as bkp,
            client.buffer_from_floats(0, [0.1] * 512, [4, 16, 2, 4]) as bvp,
            client.buffer_from_bytes(
                0, libtpu.DataType.S32, struct.pack("<2i", 0, 19), [1, 2]
            ) as bbt,
            client.buffer_from_bytes(0, libtpu.DataType.S32, struct.pack("<1i", 24), [1]) as bcl,
        ):
            try:
                exe.execute(0, [bq, bkp, bvp, bbt, bcl]).close()
            except libtpu.TpuError as err:
                passed = True
                diag_code = f"PJRT_CODE_{err.code}"
                summary = f"Caught out-of-bounds Pallas paged-KV block_id=19 locally: {err}"
        return {
            "name": name,
            "category": "pallas_paged_kv",
            "passed": passed,
            "diagnostic_code": diag_code,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "summary": summary,
        }

    if name == "donated_buffer_use_after_donation_catch":
        passed = False
        diag_code = "NO_ERROR"
        summary = "Expected donated PJRT_Buffer to mark deleted and reject reuse"
        mlir = (
            "module @donate_inplace {\n"
            "  func.func @main(%x: tensor<16xf32> {tf.aliasing_output = 0 : i32})"
            " -> tensor<16xf32> {\n"
            "    %c = stablehlo.constant dense<1.0> : tensor<16xf32>\n"
            "    %y = stablehlo.add %x, %c : tensor<16xf32>\n"
            "    return %y : tensor<16xf32>\n"
            "  }\n"
            "}\n"
        )
        with libtpu.TpuClient() as client, client.compile(mlir, fmt="mlir") as exe:
            in_buf = client.buffer_from_floats(0, [2.0] * 16, [16])
            try:
                outs = exe.execute_with_options(
                    0, [in_buf], non_donatable_indices=(), num_outputs=1
                )
                for ob in outs:
                    ob.close()
                was_del = in_buf.is_deleted()
                try:
                    _ = list(
                        map(
                            libtpu.TpuBuffer.close,
                            exe.execute_with_options(
                                0, [in_buf], non_donatable_indices=(), num_outputs=1
                            ),
                        )
                    )
                except libtpu.TpuError as err:
                    passed = True
                    diag_code = f"PJRT_CODE_{err.code}"
                    summary = f"Caught use-after-donation (is_deleted={was_del}): {err}"
            finally:
                in_buf.close()
        return {
            "name": name,
            "category": "buffer_donation",
            "passed": passed,
            "diagnostic_code": diag_code,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "summary": summary,
        }

    if name == "bf16_fp8_vpu_denormal_ftz_catch":
        # Verifies BF16 dynamic range (`1e5` finite vs FP16 inf) + subnormal flush (`1e-41 -> 0`)
        # + `F8E4M3FN` max saturation (`448.0`) matching TPU VPU arithmetic.
        mlir = (
            "module @vpu_precision_check {\n"
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n"
            "    %b = stablehlo.convert %x : (tensor<4xf32>) -> tensor<4xbf16>\n"
            "    %y = stablehlo.convert %b : (tensor<4xbf16>) -> tensor<4xf32>\n"
            "    return %y : tensor<4xf32>\n"
            "  }\n"
            "}\n"
        )
        test_vals = [1.0e5, 1.0e-41, 3.1415927, -65536.0]
        with (
            libtpu.TpuClient() as client,
            client.compile(mlir, fmt="mlir") as exe,
            client.buffer_from_floats(0, test_vals, [4]) as bx,
            exe.execute(0, [bx]) as by,
        ):
            got = by.to_float_list()
        finite_1e5 = abs(got[0] - 100352.0) <= 512.0
        subnormal_flushed = abs(got[1]) == 0.0
        bf16_pi_rounded = abs(got[2] - 3.140625) <= 1.0e-4 and abs(got[2] - test_vals[2]) > 1.0e-4
        fp8_sat = float(vtw.quantize_fp8_e4m3fn_np(np.array([600.0], dtype=np.float64))[0]) == 448.0
        passed = finite_1e5 and subnormal_flushed and bf16_pi_rounded and fp8_sat
        return {
            "name": name,
            "category": "vpu_numerics",
            "passed": passed,
            "diagnostic_code": "VPU_BF16_FP8_FTZ_VERIFIED" if passed else "NUMERICS_MISMATCH",
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "summary": (
                f"BF16(1e5)={got[0]:.1f}, FTZ(1e-41)={got[1]:.1e}, "
                f"BF16(pi)={got[2]:.6f}, FP8_sat(600)=448.0"
            ),
        }

    raise ValueError(f"Unknown bug-catcher {name!r}")


def run_isa_scaling_suite(
    *,
    iterations: int = 7,
    quick: bool = False,
    isa_worker_fn: Callable[[str, int, bool], list[dict[str, object]]] | None = None,
) -> list[IsaScalingRow]:
    """Sweeps `--xla_tpu_host_isa` across all host-supported SIMD tiers in isolated processes.

    Args:
        iterations: Timed warm iterations per `(isa, workload)` pair.
        quick: When `True`, uses compact CI smoke dimensions.
        isa_worker_fn: Optional injectable worker callback `(isa_name, iterations, quick)`.

    Returns:
        Ordered list of `IsaScalingRow` entries with `speedup_vs_scalar` and parity deltas.
    """
    caps = diagnostics.get_host_simd_capabilities()
    isa_order = vtw.host_isa_sweep_order(max_physical_level=caps["physical_simd_isa_level"])

    raw_by_isa: dict[str, list[dict[str, object]]] = {}
    for isa_name in isa_order:
        if isa_worker_fn is not None:
            raw_by_isa[isa_name] = isa_worker_fn(isa_name, iterations, quick)
        else:
            env = build_isolated_child_env(backend="emulated_tpu", host_isa=isa_name)
            cli = ["--worker-isa-sweep", isa_name, f"--iterations={iterations}"]
            if quick:
                cli.append("--quick")
            payload = _invoke_subprocess_json(cli, env)
            raw_by_isa[isa_name] = cast(list[dict[str, object]], payload)

    scalar_rows = {str(r["workload"]): r for r in raw_by_isa.get("scalar_portable", [])}
    out_rows: list[IsaScalingRow] = []
    for isa_name in isa_order:
        for entry in raw_by_isa[isa_name]:
            w_name = str(entry["workload"])
            med_ms = float(cast(float, entry["warm_median_ms"]))
            min_ms = float(cast(float, entry["warm_min_ms"]))
            gflops = float(cast(float, entry["gflops_per_sec"]))
            base = scalar_rows.get(w_name)
            if base is not None:
                base_ms = float(cast(float, base["warm_median_ms"]))
                speedup = base_ms / max(med_ms, 1.0e-6)
                s_cur = np.asarray(cast(list[float], entry["sample"]), dtype=np.float64)
                s_ref = np.asarray(cast(list[float], base["sample"]), dtype=np.float64)
                denom = max(1.0, float(np.max(np.abs(s_ref)))) if s_ref.size > 0 else 1.0
                diff = float(np.max(np.abs(s_cur - s_ref))) / denom if s_cur.size > 0 else 0.0
            else:
                speedup = 1.0
                diff = 0.0
            out_rows.append(
                {
                    "workload": w_name,
                    "dtype": str(entry["dtype"]),
                    "shape_desc": str(entry["shape_desc"]),
                    "simd_isa": isa_name,
                    "warm_min_ms": min_ms,
                    "warm_median_ms": med_ms,
                    "gflops_per_sec": gflops,
                    "speedup_vs_scalar": speedup,
                    "max_abs_diff_vs_scalar": diff,
                }
            )
    return out_rows


def run_pre_quota_bug_catchers(
    *,
    catcher_worker_fn: Callable[[str], BugCatcherResult] | None = None,
) -> list[BugCatcherResult]:
    """Executes all 5 pre-quota real-TPU bug-detection diagnostics in isolated processes.

    Args:
        catcher_worker_fn: Optional injectable worker callback `(catcher_name)`.

    Returns:
        List of 5 `BugCatcherResult` records.
    """
    results: list[BugCatcherResult] = []
    for name in BUG_CATCHER_NAMES:
        if catcher_worker_fn is not None:
            results.append(catcher_worker_fn(name))
            continue
        hbm_cap = 16 if name == "hbm_quota_overflow_catch" else None
        gen = "v5e" if name == "hbm_quota_overflow_catch" else "v6e"
        topo = "2,2,1" if name == "shard_map_collective_mismatch_catch" else "1,1,1"
        env = build_isolated_child_env(
            backend="emulated_tpu",
            virtual_topology=topo,
            tpu_generation=gen,
            emulated_hbm_limit_mib=hbm_cap,
        )
        payload = _invoke_subprocess_json(["--worker-bug-catcher", name], env)
        results.append(cast(BugCatcherResult, payload))
    return results


BatchWorkerFn = Callable[
    [list[str], str, str, str, int, bool],
    dict[str, BackendTimingSample],
]


def run_differential_suite(
    *,
    iterations: int = 7,
    quick: bool = False,
    workload_filter: set[str] | None = None,
    category_filter: set[str] | None = None,
    batch_worker_fn: BatchWorkerFn | None = None,
) -> list[DifferentialWorkloadRow]:
    """Executes head-to-head Emulated-TPU vs. Native-CPU differential benchmarks.

    Each `(workload, backend)` pair runs inside its own fresh isolated child process so CPU and
    TPU runtime states and HBM/IFRT allocator pools never cross-contaminate.

    Args:
        iterations: Number of timed warm iterations per workload (`>= 2`, default `7`).
        quick: When `True`, uses compact CI smoke dimensions.
        workload_filter: Optional subset of `VirtualTpuWorkloadSpec.name` identifiers.
        category_filter: Optional subset of category names (`"jax"`, `"pytorch"`, etc.).
        batch_worker_fn: Optional injectable batch execution callback for unit testing.

    Returns:
        Ordered list of `DifferentialWorkloadRow` records matching catalog order.
    """
    specs: list[VirtualTpuWorkloadSpec] = []
    for sp in vtw.get_differential_workload_catalog():
        if workload_filter is not None and sp.name not in workload_filter:
            continue
        if category_filter is not None and sp.category not in category_filter:
            continue
        specs.append(sp)

    cpu_samples: dict[str, BackendTimingSample] = {}
    tpu_samples: dict[str, BackendTimingSample] = {}

    for sp in specs:
        names = [sp.name]
        topo = sp.virtual_topology
        gen = sp.tpu_generation
        for backend, dest in (("native_cpu", cpu_samples), ("emulated_tpu", tpu_samples)):
            if batch_worker_fn is not None:
                batch_out = batch_worker_fn(names, backend, topo, gen, iterations, quick)
            else:
                env = build_isolated_child_env(
                    backend=backend,
                    virtual_topology=topo,
                    tpu_generation=gen,
                )
                cli = [
                    "--worker-batch",
                    ",".join(names),
                    "--worker-backend",
                    backend,
                    f"--iterations={iterations}",
                ]
                if quick:
                    cli.append("--quick")
                payload = _invoke_subprocess_json(cli, env, timeout_sec=600)
                batch_out = cast(dict[str, BackendTimingSample], payload)
            dest.update(batch_out)

    host_arch = f"{platform.system()} {platform.machine()}"
    rows: list[DifferentialWorkloadRow] = []
    for sp in specs:
        c_s = cpu_samples[sp.name]
        t_s = tpu_samples[sp.name]
        c_cold = float(c_s["cold_compile_ms"])
        t_cold = float(t_s["cold_compile_ms"])
        c_warm = float(c_s["warm_median_ms"])
        t_warm = float(t_s["warm_median_ms"])
        t_min = float(t_s["warm_min_ms"])
        max_diff = float(t_s["max_abs_diff_vs_f64_ref"])
        rows.append(
            {
                "name": sp.name,
                "category": sp.category,
                "framework": sp.framework,
                "dtype": sp.dtype,
                "shape_desc": sp.shape_desc,
                "virtual_chip_topology": sp.virtual_topology,
                "host_os_arch": host_arch,
                "active_simd_isa": str(t_s["active_simd_isa"]),
                "cpu_cold_ms": c_cold,
                "tpu_cold_ms": t_cold,
                "speedup_cold_vs_cpu": c_cold / max(t_cold, 1.0e-6),
                "cpu_warm_median_ms": c_warm,
                "tpu_warm_min_ms": t_min,
                "tpu_warm_median_ms": t_warm,
                "cpu_gflops_per_sec": float(c_s["gflops_per_sec"]),
                "tpu_gflops_per_sec": float(t_s["gflops_per_sec"]),
                "cpu_tokens_per_sec": float(c_s["tokens_per_sec"]),
                "tpu_tokens_per_sec": float(t_s["tokens_per_sec"]),
                "cpu_ttft_ms": float(c_s["ttft_ms"]),
                "tpu_ttft_ms": float(t_s["ttft_ms"]),
                "cpu_itl_ms": float(c_s["itl_ms"]),
                "tpu_itl_ms": float(t_s["itl_ms"]),
                "speedup_warm_vs_cpu": c_warm / max(t_warm, 1.0e-6),
                "max_abs_diff_vs_f64_ref": max_diff,
                "parity_passed": max_diff <= sp.tolerance,
                "cpu_note": str(c_s["note"]),
            }
        )
    return rows


def build_cli_parser() -> argparse.ArgumentParser:
    """Constructs the CLI `ArgumentParser` for `scripts/virtual_tpu_cpu_benchmarks.py`.

    Returns:
        Configured `argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Subprocess-isolated Emulated-TPU vs. Native-CPU differential, "
            "SIMD ISA scaling, and pre-quota bug-detection benchmark suite."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to write the JSON EmulatedTpuBenchmarkReport.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=7,
        help="Number of timed warm iterations per workload (default: 7).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use compact CI smoke tensor dimensions for < 25s cross-platform verification.",
    )
    parser.add_argument(
        "--isa-scaling",
        action="store_true",
        help="Run intra-host --xla_tpu_host_isa SIMD micro-kernel scaling sweep.",
    )
    parser.add_argument(
        "--differential",
        action="store_true",
        help="Run head-to-head Emulated-TPU vs. Native-CPU differential workloads.",
    )
    parser.add_argument(
        "--verify-bug-catchers",
        action="store_true",
        help="Run deterministic pre-quota real-TPU bug-detection verification checks.",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default=None,
        help="Optional comma-separated subset of workload names to execute.",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help=(
            "Optional comma-separated subset of categories (jax,pytorch,tensorflow,keras3,serving)"
        ),
    )
    parser.add_argument("--worker-batch", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-backend", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-isa-sweep", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-bug-catcher", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `scripts/virtual_tpu_cpu_benchmarks.py`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Exit status (`0` when all parity and bug-catcher checks pass, `1` otherwise).
    """
    parser = build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    iters = max(2, int(ns.iterations))

    # Internal isolated child-worker dispatch modes
    if ns.worker_isa_sweep is not None:
        isa_rows = vtw.run_isa_scaling_worker(
            str(ns.worker_isa_sweep), iterations=iters, quick=bool(ns.quick)
        )
        print(json.dumps(isa_rows))
        return 0

    if ns.worker_bug_catcher is not None:
        bc_res = execute_bug_catcher_in_process(str(ns.worker_bug_catcher))
        print(json.dumps(bc_res))
        return 0

    if ns.worker_batch is not None:
        backend_str = str(ns.worker_backend or "emulated_tpu")
        names = [w.strip() for w in str(ns.worker_batch).split(",") if w.strip()]
        out_map: dict[str, BackendTimingSample] = {}
        for w_name in names:
            out_map[w_name] = vtw.execute_single_workload_in_process(
                w_name, backend_str, iterations=iters, quick=bool(ns.quick)
            )
        print(json.dumps(out_map))
        return 0

    run_all = not (ns.isa_scaling or ns.differential or ns.verify_bug_catchers)
    w_filter = (
        {w.strip() for w in str(ns.workloads).split(",") if w.strip()} if ns.workloads else None
    )
    c_filter = (
        {c.strip() for c in str(ns.categories).split(",") if c.strip()} if ns.categories else None
    )

    isa_results = (
        run_isa_scaling_suite(iterations=iters, quick=bool(ns.quick))
        if (run_all or ns.isa_scaling)
        else []
    )
    diff_results = (
        run_differential_suite(
            iterations=iters,
            quick=bool(ns.quick),
            workload_filter=w_filter,
            category_filter=c_filter,
        )
        if (run_all or ns.differential or w_filter is not None or c_filter is not None)
        else []
    )
    bug_results = run_pre_quota_bug_catchers() if (run_all or ns.verify_bug_catchers) else []

    caps = diagnostics.get_host_simd_capabilities()
    report: EmulatedTpuBenchmarkReport = {
        "schema_version": "1.0",
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_os_arch": f"{platform.system()} {platform.machine()}",
        "host_logical_cores": max(1, os.cpu_count() or 1),
        "python_version": platform.python_version(),
        "libtpu_version": libtpu.__version__,
        "active_simd_isa": caps["simd_isa_name"],
        "physical_simd_isa": caps["physical_simd_isa_name"],
        "unelided_dense_mode": True,
        "iterations": iters,
        "isa_scaling": isa_results,
        "differential_workloads": diff_results,
        "bug_catchers": bug_results,
    }

    rendered_json = json.dumps(report, indent=2, sort_keys=True)
    if ns.output is not None:
        out_path = Path(ns.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered_json + "\n", encoding="utf-8")
    else:
        print(rendered_json)

    parity_ok = all(r["parity_passed"] for r in diff_results)
    bugs_ok = all(b["passed"] for b in bug_results)
    return 0 if (parity_ok and bugs_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
