"""Live 3-framework Cloud TPU differential harness for `libtpu` (`0.0.55`).

Orchestrates isolated subprocess runs comparing **(A) official PyPI `libtpu==0.0.55`**
against **(B) `libtpu-rs==0.0.55`** across:
- **JAX (`0.12.2+`)** (`examples/jax_tpu_showcase.py --json`)
- **TensorFlow (`2.22.1` / `tensorflow-tpu`)** (`examples/tensorflow_tpu_showcase.py --json`)
- **PyTorch (`2.15.0` + `TorchTPU` `0.3.0`)** (`examples/torchtpu_showcase.py --json`)
- **Cross-Framework DLPack & AOT Interop** (`examples/multi_framework_dlpack_interop.py --json`)

Also snapshots `/sys/class/accel/accel*/device/is_device_owned` before and after every
subprocess to prove clean `0 -> 1 -> 0` `/dev/accel*` / VFIO lock release across
consecutive JAX -> TensorFlow -> PyTorch (TorchTPU) switches on the same TPU VM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]

from scripts._benchmark_integrity import (  # noqa: E402
    WorkloadProvenanceTelemetryDict,
    compute_telemetry_delta,
    enforce_benchmark_env_no_memoization,
    sample_rusage_and_counters,
)

DEFAULT_FRAMEWORKS: tuple[str, ...] = ("jax", "tensorflow", "torchtpu", "interop")

LLM_HIDDEN_DIM_CHOICES: tuple[int, ...] = (4096, 8192, 16384)

FRAMEWORK_SCRIPTS: dict[str, str] = {
    "jax": "examples/jax_tpu_showcase.py",
    "tensorflow": "examples/tensorflow_tpu_showcase.py",
    "torchtpu": "examples/torchtpu_showcase.py",
    "interop": "examples/multi_framework_dlpack_interop.py",
}


class FrameworkDifferentialError(RuntimeError):
    """Raised when a live framework subprocess or device-ownership invariant fails."""


@dataclass(frozen=True)
class SubprocessRunRecord:
    """Captured JSON metrics and `is_device_owned` hygiene around one subprocess pass.

    Attributes:
        label: Backend label (`"official_0_0_55"` or `"libtpu_rs_0_0_55"`).
        library_path: `TPU_LIBRARY_PATH` supplied to the subprocess.
        loaded_maps_library: Library path observed in `/proc/self/maps` by the worker.
        maps_isolated: Whether `/proc/self/maps` matched `library_path` (or non-Linux).
        owned_before: Snapshot of `accel*` `is_device_owned` values before launch.
        owned_after: Snapshot of `accel*` `is_device_owned` values after exit.
        ownership_released_cleanly: Whether all `owned_after` entries are `"0"`.
        framework_version: Framework version reported by the worker.
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of addressable TPU cores reported by the worker.
        device_kind: Hardware SKU string reported by the worker.
        loss_history: Per-step scalar training losses.
        max_abs_diff_vs_ref: Worker's internal max abs drift vs. float64 reference.
        cold_compile_ms: Cold first-step compilation + execution latency in ms.
        warm_step_median_ms: Warm steady-state median step latency in ms.
        all_checks_passed: Whether all internal showcase assertions passed.
        max_accel_bar_vmas: Maximum `/dev/accel*` BAR VMA count observed in `/proc/self/maps`.
        bar_vmas_within_budget: Whether `max_accel_bar_vmas <= 2` per `/dev/accel*` chip.
        estimated_gflops_per_sec: Steady-state throughput in GFLOP/s during warm steps.
        tokens_per_sec: Steady-state LLM token/sample throughput (`tokens/s`) during warm steps.
        mfu_percent: Estimated Model FLOPs Utilization (`MFU %`) against SKU peak BF16 TFLOP/s.
        hbm_usage_chip0: Chip-0 HBM memory usage reading from `telemetry_snapshot`.
        telemetry: Optional `getrusage` host-CPU core utilization and provenance summary.
    """

    label: str
    library_path: str
    loaded_maps_library: str
    maps_isolated: bool
    owned_before: dict[str, str]
    owned_after: dict[str, str]
    ownership_released_cleanly: bool
    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    cold_compile_ms: float
    warm_step_median_ms: float
    all_checks_passed: bool
    max_accel_bar_vmas: int = 0
    bar_vmas_within_budget: bool = True
    estimated_gflops_per_sec: float = 0.0
    tokens_per_sec: float = 0.0
    mfu_percent: float = 0.0
    hbm_usage_chip0: str = "0"
    telemetry: WorkloadProvenanceTelemetryDict | None = None

    def to_dict(self) -> dict[str, object]:
        """Serializes this subprocess run record into a JSON-compatible dictionary.

        Returns:
            Dictionary representation of all subprocess telemetry fields.
        """
        out: dict[str, object] = {
            "label": self.label,
            "library_path": self.library_path,
            "loaded_maps_library": self.loaded_maps_library,
            "maps_isolated": self.maps_isolated,
            "owned_before": dict(self.owned_before),
            "owned_after": dict(self.owned_after),
            "ownership_released_cleanly": self.ownership_released_cleanly,
            "framework_version": self.framework_version,
            "backend_mode": self.backend_mode,
            "device_count": self.device_count,
            "device_kind": self.device_kind,
            "loss_history": list(self.loss_history),
            "max_abs_diff_vs_ref": self.max_abs_diff_vs_ref,
            "cold_compile_ms": self.cold_compile_ms,
            "warm_step_median_ms": self.warm_step_median_ms,
            "all_checks_passed": self.all_checks_passed,
            "max_accel_bar_vmas": self.max_accel_bar_vmas,
            "bar_vmas_within_budget": self.bar_vmas_within_budget,
            "estimated_gflops_per_sec": self.estimated_gflops_per_sec,
            "tokens_per_sec": self.tokens_per_sec,
            "mfu_percent": self.mfu_percent,
            "hbm_usage_chip0": self.hbm_usage_chip0,
        }
        if self.telemetry is not None:
            out["telemetry"] = dict(self.telemetry)
        return out


@dataclass(frozen=True)
class FrameworkComparisonSummary:
    """Head-to-head comparison between official `libtpu==0.0.55` and `libtpu-rs==0.0.55`.

    Attributes:
        framework: Framework key (`"jax"`, `"tensorflow"`, `"torchtpu"`, `"interop"`).
        official: `SubprocessRunRecord` for official `libtpu==0.0.55`.
        libtpu_rs: `SubprocessRunRecord` for `libtpu-rs==0.0.55`.
        max_loss_abs_delta: Max `|loss_official[i] - loss_rs[i]|` across training steps.
        warm_speedup_vs_official: Ratio `official.warm_step_median_ms / rs.warm_step_median_ms`.
        cold_speedup_vs_official: Ratio `official.cold_compile_ms / rs.cold_compile_ms`.
        parity_passed: Whether both runs passed, released `/dev/accel*`, and matched losses.
    """

    framework: str
    official: SubprocessRunRecord
    libtpu_rs: SubprocessRunRecord
    max_loss_abs_delta: float
    warm_speedup_vs_official: float
    cold_speedup_vs_official: float
    parity_passed: bool

    def to_dict(self) -> dict[str, object]:
        """Serializes this head-to-head framework comparison to a dictionary.

        Returns:
            JSON-serializable dictionary summarizing official vs `libtpu-rs` parity.
        """
        return {
            "framework": self.framework,
            "official": self.official.to_dict(),
            "libtpu_rs": self.libtpu_rs.to_dict(),
            "max_loss_abs_delta": self.max_loss_abs_delta,
            "warm_speedup_vs_official": self.warm_speedup_vs_official,
            "cold_speedup_vs_official": self.cold_speedup_vs_official,
            "parity_passed": self.parity_passed,
        }


SubprocessRunnerFn = Callable[
    [Sequence[str], dict[str, str], Path], subprocess.CompletedProcess[str]
]


def _default_subprocess_runner(
    cmd: Sequence[str],
    env: dict[str, str],
    cwd: Path,
) -> subprocess.CompletedProcess[str]:
    """Executes an isolated worker subprocess and captures UTF-8 stdout/stderr.

    Args:
        cmd: Command argv sequence.
        env: Complete environment variable mapping for the child process.
        cwd: Working directory for the child process.

    Returns:
        Completed subprocess result.
    """
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def read_accel_ownership_snapshot(
    sysfs_accel_root: Path = Path("/sys/class/accel"),
) -> dict[str, str]:
    """Reads `is_device_owned` across all `/sys/class/accel/accel*` TPU character devices.

    Args:
        sysfs_accel_root: Root `sysfs` directory (`Path("/sys/class/accel")` on Linux).

    Returns:
        Mapping from device directory name (e.g. `"accel0"`) to `"0"` or `"1"` (empty
        dict on hosts without `/sys/class/accel`).
    """
    if not sysfs_accel_root.is_dir():
        return {}
    snapshot: dict[str, str] = {}
    for entry in sorted(sysfs_accel_root.glob("accel*")):
        for rel_candidates in (entry / "device" / "is_device_owned", entry / "is_device_owned"):
            if rel_candidates.is_file():
                try:
                    snapshot[entry.name] = rel_candidates.read_text(encoding="utf-8").strip()
                except OSError:
                    snapshot[entry.name] = "unreadable"
                break
    return snapshot


def discover_official_libtpu_for_python(
    python_bin: str,
    *,
    repo_root: Path,
    runner: SubprocessRunnerFn = _default_subprocess_runner,
) -> str:
    """Locates the official PyPI `libtpu.so` installed inside `python_bin`'s site-packages.

    Args:
        python_bin: Path to a Python interpreter (e.g. `.venv-jax/bin/python`).
        repo_root: Repository root directory (excluded from `site-packages` search).
        runner: Injectable subprocess runner.

    Returns:
        Filesystem path to the installed `libtpu/libtpu.so` (or `libtpu.dylib`).

    Raises:
        FrameworkDifferentialError: If `python_bin` does not contain an installed `libtpu` wheel.
    """
    probe_code = (
        "import site, sys, pathlib\n"
        "roots = [pathlib.Path(p) for p in site.getsitepackages() + [site.getusersitepackages()]]\n"
        "for r in roots:\n"
        "    for name in ('libtpu.so', 'libtpu.dylib', 'tpu.dll'):\n"
        "        cand = r / 'libtpu' / name\n"
        "        if cand.is_file():\n"
        "            print(cand.resolve())\n"
        "            sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    res = runner([python_bin, "-c", probe_code], dict(os.environ), repo_root)
    resolved = res.stdout.strip().splitlines()
    if res.returncode != 0 or not resolved:
        err_msg = res.stderr.strip()
        raise FrameworkDifferentialError(
            f"Could not locate official installed libtpu binary in {python_bin}: {err_msg}"
        )
    return resolved[0].strip()


def _lookup_sku_bf16_peak_tflops_per_chip(device_kind: str) -> float:
    """Returns per-chip peak BF16 systolic TFLOP/s for `MFU %` estimation.

    Args:
        device_kind: Hardware SKU string reported by the framework worker.

    Returns:
        Per-chip peak BF16 TFLOP/s (`275.0` for `v4`, `197.0` for `v5e`, `459.0` for
        `v5p`, `918.0` for `v6e`, `4614.0` for `v7x`, or `197.0` fallback).
    """
    normalized = device_kind.lower()
    if "v7" in normalized or "ironwood" in normalized:
        return 4614.0
    if "v6" in normalized or "trillium" in normalized:
        return 918.0
    if "v5p" in normalized:
        return 459.0
    if "v4" in normalized:
        return 275.0
    return 197.0


def _verify_maps_isolation(expected_library: str, observed_maps_library: str) -> bool:
    """Checks whether `/proc/self/maps` confirmed binary isolation for `expected_library`.

    Args:
        expected_library: `TPU_LIBRARY_PATH` configured for the subprocess.
        observed_maps_library: `loaded_maps_library` reported by the subprocess JSON.

    Returns:
        `True` if `observed_maps_library` is `"unavailable"`/`"unmapped"` (e.g. macOS
        or Python-only adapter) or resolves to the same real path as `expected_library`.
    """
    if observed_maps_library in ("unavailable", "unmapped"):
        return True
    if observed_maps_library.startswith("CONFLICT:"):
        return False
    try:
        return Path(expected_library).resolve() == Path(observed_maps_library).resolve()
    except (OSError, ValueError):
        return expected_library == observed_maps_library


def run_single_framework_pass(
    *,
    framework: str,
    label: str,
    python_bin: str,
    library_path: str,
    repo_root: Path,
    steps: int = 4,
    batch_size: int = 8,
    hidden_dim: int = 32,
    sysfs_accel_root: Path = Path("/sys/class/accel"),
    runner: SubprocessRunnerFn = _default_subprocess_runner,
) -> SubprocessRunRecord:
    """Executes one isolated showcase subprocess against `library_path` and checks hygiene.

    Args:
        framework: Framework identifier (`"jax"`, `"tensorflow"`, `"torchtpu"`, `"interop"`).
        label: Run label (`"official_0_0_55"` or `"libtpu_rs_0_0_55"`).
        python_bin: Target Python interpreter executable.
        library_path: Explicit `TPU_LIBRARY_PATH` for this run.
        repo_root: Path to the `libtpu-rs` repository root.
        steps: Number of training steps (`>= 1`).
        batch_size: Global batch size (`>= 1`).
        hidden_dim: Even hidden dimension (`>= 4`).
        sysfs_accel_root: Path to `/sys/class/accel` for `is_device_owned` snapshots.
        runner: Injectable subprocess execution callable.

    Returns:
        Validated `SubprocessRunRecord` for the completed subprocess.

    Raises:
        FrameworkDifferentialError: If `framework` is unknown, the subprocess exits
            non-zero, or stdout does not contain valid showcase JSON.
    """
    if framework not in FRAMEWORK_SCRIPTS:
        raise FrameworkDifferentialError(f"Unsupported framework '{framework}'")
    script_rel = FRAMEWORK_SCRIPTS[framework]
    owned_before = read_accel_ownership_snapshot(sysfs_accel_root)

    env = dict(os.environ)
    py_path_entries = [str(repo_root), str(repo_root / "python")]
    existing_py_path = env.get("PYTHONPATH", "")
    if existing_py_path:
        py_path_entries.append(existing_py_path)
    env["PYTHONPATH"] = os.pathsep.join(py_path_entries)
    env["TPU_LIBRARY_PATH"] = library_path
    env["TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH"] = library_path
    env.pop("PJRT_TPU_LIBRARY_PATH", None)
    is_official = label.startswith("official")
    try:
        enforce_benchmark_env_no_memoization(
            env,
            require_unelided=(hidden_dim >= 4096),
            is_official_libtpu=is_official,
        )
    except ValueError as exc:
        raise FrameworkDifferentialError(str(exc)) from exc

    cmd = [
        python_bin,
        str(repo_root / script_rel),
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--hidden-dim",
        str(hidden_dim),
        "--json",
    ]
    rusage_before = sample_rusage_and_counters(include_children=True)
    proc = runner(cmd, env, repo_root)
    rusage_after = sample_rusage_and_counters(include_children=True)
    owned_after = read_accel_ownership_snapshot(sysfs_accel_root)
    if proc.returncode != 0:
        combined_diag = "\n".join(
            part for part in (proc.stderr.strip(), proc.stdout.strip()) if part
        )
        raise FrameworkDifferentialError(
            f"[{framework}:{label}] subprocess exited {proc.returncode}: {combined_diag}"
        )
    raw_out = proc.stdout.strip()
    json_start = raw_out.find("{")
    if json_start < 0:
        raise FrameworkDifferentialError(
            f"[{framework}:{label}] missing JSON payload in stdout: {raw_out!r}"
        )
    try:
        payload = json.loads(raw_out[json_start:])
    except json.JSONDecodeError as exc:
        raise FrameworkDifferentialError(
            f"[{framework}:{label}] malformed JSON output: {exc}"
        ) from exc

    loaded_maps = str(payload.get("loaded_maps_library", "unavailable"))
    maps_ok = _verify_maps_isolation(library_path, loaded_maps)
    released_ok = all(val == "0" for val in owned_after.values())
    losses_raw = payload.get("loss_history", [])
    losses = tuple(float(x) for x in losses_raw) if isinstance(losses_raw, list) else ()
    telemetry_raw = payload.get("telemetry_snapshot", {})
    telemetry_dict = telemetry_raw if isinstance(telemetry_raw, dict) else {}
    raw_vmas = str(telemetry_dict.get("max_accel_bar_vmas", "0"))
    max_vmas = int(raw_vmas) if raw_vmas.isdigit() else 0
    hbm_chip0 = str(telemetry_dict.get("hbm_usage_chip0", "0"))
    warm_ms = float(payload.get("warm_step_median_ms", 0.0))
    device_count = int(payload.get("device_count", 0))
    device_kind = str(payload.get("device_kind", "unknown"))
    step_flops = float(12 * batch_size * hidden_dim * hidden_dim)
    gflops_per_s = (step_flops / (warm_ms * 1e6)) if warm_ms > 0.0 else 0.0
    tokens_per_s = (float(batch_size) * 1000.0 / warm_ms) if warm_ms > 0.0 else 0.0
    peak_gflops = (
        _lookup_sku_bf16_peak_tflops_per_chip(device_kind) * 1000.0 * float(max(device_count, 1))
    )
    mfu_pct = min(100.0, (gflops_per_s / peak_gflops) * 100.0)
    run_telemetry = compute_telemetry_delta(
        rusage_before,
        rusage_after,
        is_official_libtpu=is_official,
        workload_name=f"{framework}_h{hidden_dim}",
        warm_median_ms=warm_ms,
        explicit_flops=int(step_flops) if hidden_dim >= 4096 else None,
    )

    return SubprocessRunRecord(
        label=label,
        library_path=library_path,
        loaded_maps_library=loaded_maps,
        maps_isolated=maps_ok,
        owned_before=owned_before,
        owned_after=owned_after,
        ownership_released_cleanly=released_ok,
        framework_version=str(payload.get("framework_version", "unknown")),
        backend_mode=str(payload.get("backend_mode", "unknown")),
        device_count=device_count,
        device_kind=device_kind,
        loss_history=losses,
        max_abs_diff_vs_ref=float(payload.get("max_abs_diff_vs_ref", 0.0)),
        cold_compile_ms=float(payload.get("cold_compile_ms", 0.0)),
        warm_step_median_ms=warm_ms,
        all_checks_passed=bool(payload.get("all_checks_passed", False)),
        max_accel_bar_vmas=max_vmas,
        bar_vmas_within_budget=max_vmas <= 2,
        estimated_gflops_per_sec=gflops_per_s,
        tokens_per_sec=tokens_per_s,
        mfu_percent=mfu_pct,
        hbm_usage_chip0=hbm_chip0,
        telemetry=run_telemetry,
    )


def compare_framework_runs(
    framework: str,
    official: SubprocessRunRecord,
    libtpu_rs: SubprocessRunRecord,
    *,
    loss_tolerance: float = 5e-2,
) -> FrameworkComparisonSummary:
    """Computes numerical drift, speedup ratios, and hygiene parity between two runs.

    Args:
        framework: Framework identifier (`"jax"`, `"tensorflow"`, `"torchtpu"`, `"interop"`).
        official: Baseline `SubprocessRunRecord` against official `libtpu==0.0.55`.
        libtpu_rs: Candidate `SubprocessRunRecord` against `libtpu-rs==0.0.55`.
        loss_tolerance: Maximum allowed elementwise `|Δ loss|` across steps.

    Returns:
        Populated `FrameworkComparisonSummary`.
    """
    paired_deltas = [abs(a - b) for a, b in zip(official.loss_history, libtpu_rs.loss_history)]
    max_delta = max(paired_deltas) if paired_deltas else float("inf")
    same_len = len(official.loss_history) == len(libtpu_rs.loss_history) > 0
    warm_speedup = (
        official.warm_step_median_ms / max(libtpu_rs.warm_step_median_ms, 1e-6)
        if official.warm_step_median_ms > 0.0
        else 1.0
    )
    cold_speedup = (
        official.cold_compile_ms / max(libtpu_rs.cold_compile_ms, 1e-6)
        if official.cold_compile_ms > 0.0
        else 1.0
    )
    parity_ok = (
        same_len
        and math.isfinite(max_delta)
        and max_delta <= loss_tolerance
        and official.all_checks_passed
        and libtpu_rs.all_checks_passed
        and official.maps_isolated
        and libtpu_rs.maps_isolated
        and libtpu_rs.bar_vmas_within_budget
        and official.ownership_released_cleanly
        and libtpu_rs.ownership_released_cleanly
    )
    return FrameworkComparisonSummary(
        framework=framework,
        official=official,
        libtpu_rs=libtpu_rs,
        max_loss_abs_delta=max_delta,
        warm_speedup_vs_official=warm_speedup,
        cold_speedup_vs_official=cold_speedup,
        parity_passed=parity_ok,
    )


def run_multi_framework_differential(
    *,
    repo_root: Path,
    rs_lib: str,
    official_lib: str | None = None,
    frameworks: Sequence[str] = DEFAULT_FRAMEWORKS,
    python_bins: dict[str, str] | None = None,
    steps: int = 4,
    batch_size: int = 8,
    hidden_dim: int = 32,
    llm_hidden_dim: int | None = None,
    loss_tolerance: float = 5e-2,
    output_json: Path | None = None,
    sysfs_accel_root: Path = Path("/sys/class/accel"),
    runner: SubprocessRunnerFn = _default_subprocess_runner,
) -> dict[str, object]:
    """Runs official `libtpu==0.0.55` vs `libtpu-rs==0.0.55` across all requested frameworks.

    Args:
        repo_root: Path to `libtpu-rs` repository root.
        rs_lib: Filesystem path to built `libtpu-rs` `libtpu.so` / `libtpu.dylib`.
        official_lib: Optional explicit path to official `libtpu==0.0.55` `libtpu.so`
            (auto-discovered per framework venv when `None`).
        frameworks: Ordered sequence of frameworks to test consecutively.
        python_bins: Optional per-framework Python interpreter mapping.
        steps: Training steps per showcase subprocess.
        batch_size: Batch size per showcase subprocess.
        hidden_dim: Even hidden dimension per showcase subprocess.
        llm_hidden_dim: Optional LLM-scale hidden dimension override (`4096`, `8192`, or `16384`).
        loss_tolerance: Maximum allowed `|Δ loss|` between official and `libtpu-rs`.
        output_json: Optional output path for `framework_differential_0_0_55.json`.
        sysfs_accel_root: Optional `/sys/class/accel` root for `is_device_owned` checks.
        runner: Injectable subprocess execution callable.

    Returns:
        Complete JSON-compatible differential report dictionary.
    """
    if llm_hidden_dim is not None and llm_hidden_dim not in LLM_HIDDEN_DIM_CHOICES:
        raise FrameworkDifferentialError(
            f"Unsupported llm_hidden_dim={llm_hidden_dim}; expected one of {LLM_HIDDEN_DIM_CHOICES}"
        )
    effective_hidden_dim = llm_hidden_dim if llm_hidden_dim is not None else hidden_dim
    bins = dict(python_bins) if python_bins is not None else {}
    summaries: list[FrameworkComparisonSummary] = []

    for fw in frameworks:
        py_exec = bins.get(fw, sys.executable)
        active_official = (
            official_lib
            if official_lib is not None
            else discover_official_libtpu_for_python(py_exec, repo_root=repo_root, runner=runner)
        )
        off_rec = run_single_framework_pass(
            framework=fw,
            label="official_0_0_55",
            python_bin=py_exec,
            library_path=active_official,
            repo_root=repo_root,
            steps=steps,
            batch_size=batch_size,
            hidden_dim=effective_hidden_dim,
            sysfs_accel_root=sysfs_accel_root,
            runner=runner,
        )
        rs_rec = run_single_framework_pass(
            framework=fw,
            label="libtpu_rs_0_0_55",
            python_bin=py_exec,
            library_path=rs_lib,
            repo_root=repo_root,
            steps=steps,
            batch_size=batch_size,
            hidden_dim=effective_hidden_dim,
            sysfs_accel_root=sysfs_accel_root,
            runner=runner,
        )
        summaries.append(compare_framework_runs(fw, off_rec, rs_rec, loss_tolerance=loss_tolerance))

    overall_passed = bool(summaries) and all(item.parity_passed for item in summaries)
    report: dict[str, object] = {
        "target_version": "0.0.55",
        "pjrt_api_version": "0.120",
        "rs_library_path": rs_lib,
        "frameworks_tested": list(frameworks),
        "effective_hidden_dim": effective_hidden_dim,
        "llm_hidden_dim": llm_hidden_dim,
        "overall_parity_passed": overall_passed,
        "results": [item.to_dict() for item in summaries],
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: SubprocessRunnerFn = _default_subprocess_runner,
) -> int:
    """CLI entrypoint for `scripts/live_framework_differential.py`.

    Args:
        argv: Optional CLI argument list (defaults to `sys.argv[1:]`).
        runner: Injectable subprocess runner for deterministic unit testing.

    Returns:
        `0` when all requested frameworks achieve numerical and ownership parity, else `1`.
    """
    parser = argparse.ArgumentParser(
        description="Run live 3-framework differential validation (official 0.0.55 vs libtpu-rs)."
    )
    parser.add_argument("--rs-lib", required=True, help="Path to libtpu-rs libtpu.so/dylib.")
    parser.add_argument(
        "--official-lib",
        default=None,
        help="Optional explicit path to official libtpu==0.0.55 libtpu.so.",
    )
    parser.add_argument(
        "--frameworks",
        default=",".join(DEFAULT_FRAMEWORKS),
        help="Comma-separated framework list (jax,tensorflow,torchtpu,interop).",
    )
    parser.add_argument("--jax-python", default=sys.executable, help="Python for JAX venv.")
    parser.add_argument(
        "--tensorflow-python",
        "--tf-python",
        default=sys.executable,
        help="Python for TensorFlow venv.",
    )
    parser.add_argument(
        "--torchtpu-python",
        default=sys.executable,
        help="Python for PyTorch/TorchTPU venv.",
    )
    parser.add_argument(
        "--interop-python",
        default=sys.executable,
        help="Python for multi-framework DLPack interop.",
    )
    parser.add_argument("--steps", type=int, default=4, help="Training steps per showcase.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per showcase.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Even hidden dim >= 4.")
    parser.add_argument(
        "--llm-hidden-dim",
        type=int,
        choices=LLM_HIDDEN_DIM_CHOICES,
        default=None,
        help="Opt-in LLM-scale dense hidden dim override (4096, 8192, or 16384).",
    )
    parser.add_argument(
        "--loss-tolerance",
        type=float,
        default=5e-2,
        help="Max allowed |delta loss| between official and libtpu-rs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/framework_differential_0_0_55.json"),
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to libtpu-rs workspace root.",
    )
    parser.add_argument(
        "--sysfs-accel-root",
        type=Path,
        default=Path("/sys/class/accel"),
        help="Path to /sys/class/accel for is_device_owned verification.",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    fw_list = [tok.strip() for tok in str(ns.frameworks).split(",") if tok.strip()]
    py_map = {
        "jax": str(ns.jax_python),
        "tensorflow": str(ns.tensorflow_python),
        "torchtpu": str(ns.torchtpu_python),
        "interop": str(ns.interop_python),
    }
    try:
        report = run_multi_framework_differential(
            repo_root=Path(ns.repo_root).resolve(),
            rs_lib=str(ns.rs_lib),
            official_lib=ns.official_lib,
            frameworks=fw_list,
            python_bins=py_map,
            steps=int(ns.steps),
            batch_size=int(ns.batch_size),
            hidden_dim=int(ns.hidden_dim),
            llm_hidden_dim=int(ns.llm_hidden_dim) if ns.llm_hidden_dim is not None else None,
            loss_tolerance=float(ns.loss_tolerance),
            output_json=Path(ns.output),
            sysfs_accel_root=Path(ns.sysfs_accel_root),
            runner=runner,
        )
    except FrameworkDifferentialError as exc:
        print(f"FrameworkDifferentialError: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if bool(report["overall_parity_passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
