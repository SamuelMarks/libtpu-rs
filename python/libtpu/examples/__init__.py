"""Strongly-typed multi-framework showcase examples for `libtpu` (`0.0.54`).

Provides shared configuration dataclasses, structured telemetry/parity metrics,
`/proc/self/maps` loaded-library verification, `libtpu.sdk` hardware telemetry
snapshots, and CLI argument/JSON helpers shared across the JAX (`0.12.1+`),
TensorFlow (`2.22.0` / `tensorflow-tpu`), PyTorch (`2.15.0` + `TorchTPU` `0.3.0`),
and cross-framework DLPack/AOT interoperability showcases.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

import libtpu
from libtpu.sdk import slice as tpu_slice
from libtpu.sdk import tpumonitoring, tpuz

__version__: str = "0.0.54"


class FrameworkHandleProtocol(Protocol):
    """Structural protocol typing dynamic optional ML framework modules and tensors."""

    def __getattr__(self, name: str) -> FrameworkHandleProtocol:
        """Resolves a nested submodule, attribute, or tensor method.

        Args:
            name: Attribute identifier.

        Returns:
            Typed `FrameworkHandleProtocol` handle.
        """

    def __call__(self, *args: object, **kwargs: object) -> FrameworkHandleProtocol:
        """Invokes a framework callable, op, or decorator.

        Args:
            *args: Positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            Typed `FrameworkHandleProtocol` result.
        """

    def __iter__(self) -> Iterator[FrameworkHandleProtocol]:
        """Iterates over a framework sequence or tuple return.

        Returns:
            Iterator of `FrameworkHandleProtocol` items.
        """

    def __getitem__(self, key: object) -> FrameworkHandleProtocol:
        """Indexes or slices a framework tensor, tuple, or mapping.

        Args:
            key: Index, slice, or mapping key.

        Returns:
            Indexed `FrameworkHandleProtocol`.
        """

    def __setitem__(self, key: object, value: object) -> None:
        """Writes into a framework ref or mutable container (e.g., Pallas `Ref`).

        Args:
            key: Slice or index key.
            value: Assigned tensor or scalar value.
        """

    def __enter__(self) -> FrameworkHandleProtocol:
        """Enters a framework context manager (e.g., `strategy.scope()`, `GradientTape`).

        Returns:
            Context value as `FrameworkHandleProtocol`.
        """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> object:
        """Exits a framework context manager.

        Args:
            exc_type: Exception class if raised.
            exc_val: Exception instance if raised.
            exc_tb: Traceback if raised.

        Returns:
            Optional exception suppression flag.
        """

    def __add__(self, other: object) -> FrameworkHandleProtocol:
        """Elementwise tensor addition.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Sum `FrameworkHandleProtocol`.
        """

    def __radd__(self, other: object) -> FrameworkHandleProtocol:
        """Reflected elementwise tensor addition.

        Args:
            other: Left-hand scalar operand.

        Returns:
            Sum `FrameworkHandleProtocol`.
        """

    def __sub__(self, other: object) -> FrameworkHandleProtocol:
        """Elementwise tensor subtraction.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Difference `FrameworkHandleProtocol`.
        """

    def __rsub__(self, other: object) -> FrameworkHandleProtocol:
        """Reflected elementwise tensor subtraction.

        Args:
            other: Left-hand scalar operand.

        Returns:
            Difference `FrameworkHandleProtocol`.
        """

    def __mul__(self, other: object) -> FrameworkHandleProtocol:
        """Elementwise tensor multiplication.

        Args:
            other: Right-hand tensor or scalar operand.

        Returns:
            Product `FrameworkHandleProtocol`.
        """

    def __rmul__(self, other: object) -> FrameworkHandleProtocol:
        """Reflected elementwise tensor multiplication.

        Args:
            other: Left-hand scalar operand.

        Returns:
            Product `FrameworkHandleProtocol`.
        """

    def __truediv__(self, other: object) -> FrameworkHandleProtocol:
        """Elementwise tensor division.

        Args:
            other: Right-hand tensor or scalar divisor.

        Returns:
            Quotient `FrameworkHandleProtocol`.
        """

    def __neg__(self) -> FrameworkHandleProtocol:
        """Unary elementwise tensor negation.

        Returns:
            Negated `FrameworkHandleProtocol`.
        """

    def __float__(self) -> float:
        """Converts a 0-D scalar framework tensor to Python `float`.

        Returns:
            Scalar `float`.
        """

    def __int__(self) -> int:
        """Converts a scalar framework handle or count to Python `int`.

        Returns:
            Scalar `int`.
        """


def as_framework_handle(obj: object) -> FrameworkHandleProtocol:
    """Narrows a dynamically imported optional ML framework module to `FrameworkHandleProtocol`.

    Args:
        obj: Imported framework `ModuleType` or runtime handle.

    Returns:
        `obj` typed as `FrameworkHandleProtocol`.
    """
    return cast(FrameworkHandleProtocol, obj)


def to_numpy_f32(tensor: FrameworkHandleProtocol) -> npt.NDArray[np.float32]:
    """Materializes a host-resident framework tensor (`tensor.numpy()`) as `float32`.

    Args:
        tensor: Host-resident PyTorch or TensorFlow tensor handle.

    Returns:
        `np.ndarray` of `np.float32` elements.
    """
    return np.asarray(cast(npt.NDArray[np.float32], tensor.numpy()), dtype=np.float32)


@dataclass(frozen=True)
class ExampleRunConfig:
    """Immutable configuration for running a `libtpu` framework showcase workload.

    Attributes:
        steps: Number of optimizer training steps to execute (`>= 1`).
        batch_size: Global batch size across addressable TPU chips (`>= 1`).
        hidden_dim: Hidden feature dimension (`>= 4`, divisible by `2`).
        learning_rate: AdamW learning rate (`> 0.0`).
        seed: Deterministic PRNG seed.
        prefer_live_framework: When `True`, resolves the installed live framework
            (`jax`, `tensorflow`, `torch` + `torch_tpu`) before falling back to the
            deterministic `libtpu.TpuClient` PJRT C-ABI adapter.
        configure_env: When `True`, calls `libtpu.configure_library_path(...)` prior
            to framework initialization.
        trace_dir: Optional directory for profiler `XPlane` / `XSpace` capture.
    """

    steps: int = 4
    batch_size: int = 8
    hidden_dim: int = 32
    learning_rate: float = 1e-2
    seed: int = 42
    prefer_live_framework: bool = True
    configure_env: bool = True
    trace_dir: Path | None = None


@dataclass(frozen=True)
class ExampleRunMetrics:
    """Structured numerical, latency, and telemetry report emitted by a showcase run.

    Attributes:
        framework: Target ML framework identifier (`"jax"`, `"tensorflow"`,
            `"torchtpu"`, or `"multi_framework_interop"`).
        framework_version: Active framework release string (or `"libtpu-pjrt-0.0.54"`
            when using the deterministic `libtpu.TpuClient` C-ABI adapter).
        backend_mode: `"live"` when executing the external framework directly, or
            `"libtpu_pjrt_fallback"` when executing via `libtpu.TpuClient`.
        libtpu_version: Active `libtpu.__version__` string (`"0.0.54"`).
        libtpu_library_path: Resolved filesystem path to `libtpu.so` / `libtpu.dylib`.
        loaded_maps_library: Path matched in `/proc/self/maps` (or `"unavailable"`).
        device_count: Number of addressable TPU devices used by the workload.
        device_kind: Hardware device kind string (e.g., `"TPU v5 lite"`, `"TPU v6 lite"`).
        loss_history: Per-step scalar training losses across `steps` iterations.
        max_abs_diff_vs_ref: Maximum absolute elementwise drift vs. reference output.
        cold_compile_ms: First-step compilation + execution wall time in milliseconds.
        warm_step_median_ms: Median steady-state warm step wall time in milliseconds.
        telemetry_snapshot: Key-value snapshot from `libtpu.sdk` (`tpumonitoring`,
            `tpuz`, and `slice`).
        extra_checks: Named boolean invariants verified during the showcase run.
    """

    framework: str
    framework_version: str
    backend_mode: str
    libtpu_version: str
    libtpu_library_path: str
    loaded_maps_library: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    cold_compile_ms: float
    warm_step_median_ms: float
    telemetry_snapshot: dict[str, str]
    extra_checks: dict[str, bool]

    def all_checks_passed(self) -> bool:
        """Returns whether every loss is finite, monotonic-non-exploding, and checks pass.

        Returns:
            `True` when `loss_history` is non-empty, all values are finite,
            `max_abs_diff_vs_ref` is finite, and all `extra_checks` are `True`.
        """
        if not self.loss_history:
            return False
        if not all(math.isfinite(val) for val in self.loss_history):
            return False
        if not math.isfinite(self.max_abs_diff_vs_ref):
            return False
        return all(self.extra_checks.values())

    def to_dict(self) -> dict[str, object]:
        """Serializes this metrics record into a JSON-compatible dictionary.

        Returns:
            Dictionary mapping field names to JSON-serializable primitives.
        """
        return {
            "framework": self.framework,
            "framework_version": self.framework_version,
            "backend_mode": self.backend_mode,
            "libtpu_version": self.libtpu_version,
            "libtpu_library_path": self.libtpu_library_path,
            "loaded_maps_library": self.loaded_maps_library,
            "device_count": self.device_count,
            "device_kind": self.device_kind,
            "loss_history": list(self.loss_history),
            "max_abs_diff_vs_ref": self.max_abs_diff_vs_ref,
            "cold_compile_ms": self.cold_compile_ms,
            "warm_step_median_ms": self.warm_step_median_ms,
            "telemetry_snapshot": dict(self.telemetry_snapshot),
            "extra_checks": dict(self.extra_checks),
            "all_checks_passed": self.all_checks_passed(),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serializes this metrics record into a formatted JSON string.

        Args:
            indent: Indentation width for `json.dumps`, or `None` for compact single-line JSON.

        Returns:
            JSON string representation of `to_dict()`.
        """
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def validate_run_config(config: ExampleRunConfig) -> None:
    """Validates numerical and structural invariants on an `ExampleRunConfig`.

    Args:
        config: Candidate `ExampleRunConfig` to validate.

    Raises:
        ValueError: If `steps < 1`, `batch_size < 1`, `hidden_dim < 4`,
            `hidden_dim % 2 != 0`, or `learning_rate <= 0.0`.
    """
    if config.steps < 1:
        raise ValueError(f"steps must be >= 1, got {config.steps}")
    if config.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {config.batch_size}")
    if config.hidden_dim < 4 or config.hidden_dim % 2 != 0:
        raise ValueError(f"hidden_dim must be an even integer >= 4, got {config.hidden_dim}")
    if config.learning_rate <= 0.0 or not math.isfinite(config.learning_rate):
        raise ValueError(f"learning_rate must be finite and > 0.0, got {config.learning_rate}")


def resolve_active_library_path() -> str:
    """Resolves the active `libtpu` shared object path honoring `TPU_LIBRARY_PATH`.

    Returns:
        `TPU_LIBRARY_PATH` when set to an existing file, otherwise `libtpu.get_library_path()`.
    """
    env_lib = os.environ.get("TPU_LIBRARY_PATH", "")
    return env_lib if (env_lib and Path(env_lib).is_file()) else libtpu.get_library_path()


def is_libtpu_rs_binary(library_path: str) -> bool:
    """Checks whether `library_path` is a `libtpu-rs` binary rather than official `libtpu.so`.

    Loads `library_path` directly via `ctypes.CDLL` (without loading any secondary binary
    into `/proc/self/maps`) and probes for the `libtpu_rs_status_free` symbol.

    Args:
        library_path: Filesystem path to the candidate `libtpu` shared library.

    Returns:
        `True` if `library_path` loads and exports `libtpu_rs_status_free`, else `False`.
    """
    try:
        cdll = ctypes.CDLL(library_path)
    except OSError:
        return False
    return hasattr(cdll, "libtpu_rs_status_free")


def inspect_loaded_libtpu_in_maps(*, maps_path: Path = Path("/proc/self/maps")) -> str:
    """Inspects `/proc/self/maps` to verify binary isolation of the mapped `libtpu` library.

    Args:
        maps_path: Path to a Linux `procfs` memory-mappings file.

    Returns:
        Filesystem path of the unique mapped `libtpu` shared object,
        `"CONFLICT:<path1>;<path2>"` if multiple distinct `libtpu` binaries are mapped,
        `"unmapped"` if no `libtpu` entry is present, or `"unavailable"` if unreadable.
    """
    try:
        raw_text = maps_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unavailable"
    distinct_paths: list[str] = []
    for line in raw_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6:
            mapped_file = parts[5].strip()
            lower_name = Path(mapped_file).name.lower()
            if (
                "libtpu" in lower_name
                and "libtpu_py" not in lower_name
                and (".so" in lower_name or ".dylib" in lower_name or ".dll" in lower_name)
                and mapped_file not in distinct_paths
            ):
                distinct_paths.append(mapped_file)
    if not distinct_paths:
        return "unmapped"
    if len(distinct_paths) > 1:
        return "CONFLICT:" + ";".join(distinct_paths)
    return distinct_paths[0]


def inspect_accel_bar_vmas_in_maps(
    *,
    maps_path: Path = Path("/proc/self/maps"),
) -> dict[str, int]:
    """Counts per-chip `/dev/accel*` BAR virtual memory areas (VMAs) in `/proc/self/maps`.

    Args:
        maps_path: Path to a Linux `procfs` memory-mappings file.

    Returns:
        Mapping from device node name (e.g. `"accel0"`) to VMA count (`<= 2` expected).
    """
    try:
        raw_text = maps_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    counts: dict[str, int] = {}
    for line in raw_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) == 6:
            mapped_file = parts[5].strip()
            if mapped_file.startswith("/dev/accel"):
                dev_name = Path(mapped_file).name
                counts[dev_name] = counts.get(dev_name, 0) + 1
    return counts


def collect_sdk_telemetry_snapshot(
    *,
    library_path: str | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> dict[str, str]:
    """Queries `libtpu.sdk` or `GetLibtpuSdkApi` without breaking `/proc/self/maps` isolation.

    Args:
        library_path: Optional explicit `libtpu` binary path (defaults to active library).
        maps_path: Optional `procfs` memory-mappings file for BAR VMA counting.

    Returns:
        Dictionary summarizing core state, HBM usage readings, chip coordinates,
        host worker name, `max_accel_bar_vmas`, and a captured `XSpace` byte count.
    """
    active_lib = library_path if library_path is not None else resolve_active_library_path()
    vma_counts = inspect_accel_bar_vmas_in_maps(maps_path=maps_path)
    max_vmas = str(max(vma_counts.values(), default=0))
    if not is_libtpu_rs_binary(active_lib):
        sdk_ptr = probe_libtpu_sdk_api_ptr(active_lib)
        return {
            "binary_flavor": "official_libtpu",
            "sdk_api_ptr": f"0x{sdk_ptr:016x}",
            "max_accel_bar_vmas": max_vmas,
        }
    with tpumonitoring.SdkClient() as sdk_client:
        hbm_metric = sdk_client.get_metric("tpu.runtime.hbm.usage_bytes")
        duty_metric = sdk_client.get_metric("tpu.runtime.tensorcore.duty_cycle_pct")
        core_summary = sdk_client.get_core_state_summary(include_hlo_info=True)
    coords = tpu_slice.get_chip_coordinates()
    first_coord = coords[0].coordinates
    host_name = tpu_slice.get_host_name(0)
    xspace_bytes = tpuz.collect_xspace(duration_ms=5)
    return {
        "binary_flavor": "libtpu_rs",
        "chip_count": str(len(coords)),
        "chip0_coords": ",".join(str(axis) for axis in first_coord),
        "host_name": host_name,
        "hbm_usage_chip0": hbm_metric.data()[0],
        "duty_cycle_chip0": duty_metric.data()[0],
        "core_summary": core_summary.splitlines()[0],
        "xspace_bytes": str(len(xspace_bytes)),
        "max_accel_bar_vmas": max_vmas,
    }


def probe_libtpu_sdk_api_ptr(library_path: str) -> int:
    """Probes `GetLibtpuSdkApi()` on `library_path` without touching `libtpu-rs`.

    Args:
        library_path: Filesystem path to the candidate `libtpu` shared object.

    Returns:
        Unsigned pointer address of `LibtpuSdk_Api`, or `0` if unavailable.
    """
    try:
        cdll = ctypes.CDLL(library_path)
        fn = cdll.GetLibtpuSdkApi
    except (OSError, AttributeError):
        return 0
    fn.argtypes = []
    fn.restype = ctypes.c_void_p
    raw_ptr = fn()
    return int(raw_ptr) if raw_ptr else 0


def compute_step_timings_ms(step_durations_ms: Sequence[float]) -> tuple[float, float]:
    """Splits per-step durations into `(cold_compile_ms, warm_step_median_ms)`.

    Args:
        step_durations_ms: Non-empty sequence of per-step wall times in milliseconds.

    Returns:
        Tuple `(cold_compile_ms, warm_step_median_ms)` where `warm_step_median_ms`
        uses steps `[1..]` when `len >= 2`, or `step_durations_ms[0]` for 1-step runs.

    Raises:
        ValueError: If `step_durations_ms` is empty.
    """
    if not step_durations_ms:
        raise ValueError("step_durations_ms must contain at least one timing sample")
    cold_ms = float(step_durations_ms[0])
    warm_samples = [float(val) for val in step_durations_ms[1:]]
    warm_median = float(statistics.median(warm_samples)) if warm_samples else cold_ms
    return (cold_ms, warm_median)


def parse_example_cli_args(
    argv: Sequence[str] | None = None,
    *,
    description: str = "Run a libtpu 0.0.54 multi-framework TPU showcase.",
) -> tuple[ExampleRunConfig, bool]:
    """Parses standard CLI flags shared across all `libtpu` framework examples.

    Args:
        argv: Optional list of CLI argument strings (defaults to `sys.argv[1:]`).
        description: Human-readable help summary for `argparse.ArgumentParser`.

    Returns:
        Tuple `(config, emit_json)` containing the validated `ExampleRunConfig`
        and whether `--json` machine-readable output was requested.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--steps", type=int, default=4, help="Number of training steps.")
    parser.add_argument("--batch-size", type=int, default=8, help="Global batch size.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Even hidden dimension >= 4.")
    parser.add_argument("--learning-rate", type=float, default=1e-2, help="AdamW learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--fallback-only",
        action="store_true",
        help="Force deterministic libtpu.TpuClient PJRT C-ABI adapter execution.",
    )
    parser.add_argument(
        "--no-configure-env",
        action="store_true",
        help="Skip libtpu.configure_library_path() environment mutation.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help="Optional directory for profiler trace capture.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON metrics summary to stdout.",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    cfg = ExampleRunConfig(
        steps=int(ns.steps),
        batch_size=int(ns.batch_size),
        hidden_dim=int(ns.hidden_dim),
        learning_rate=float(ns.learning_rate),
        seed=int(ns.seed),
        prefer_live_framework=not bool(ns.fallback_only),
        configure_env=not bool(ns.no_configure_env),
        trace_dir=ns.trace_dir,
    )
    validate_run_config(cfg)
    return (cfg, bool(ns.json))


def emit_example_result(metrics: ExampleRunMetrics, *, emit_json: bool) -> int:
    """Formats and prints an `ExampleRunMetrics` report to stdout and returns an exit code.

    Args:
        metrics: Completed `ExampleRunMetrics` report from a showcase workload.
        emit_json: When `True`, prints JSON (`indent=2`); otherwise prints a human summary.

    Returns:
        `0` if `metrics.all_checks_passed()` is `True`, else `1`.
    """
    if emit_json:
        print(metrics.to_json(indent=2))
    else:
        losses_fmt = ", ".join(f"{val:.6f}" for val in metrics.loss_history)
        print(
            f"[{metrics.framework}] version={metrics.framework_version} "
            f"mode={metrics.backend_mode} libtpu={metrics.libtpu_version} "
            f"devices={metrics.device_count} ({metrics.device_kind})"
        )
        print(
            f"  losses=[{losses_fmt}] max_abs_diff={metrics.max_abs_diff_vs_ref:.3e} "
            f"cold_ms={metrics.cold_compile_ms:.2f} warm_ms={metrics.warm_step_median_ms:.2f} "
            f"passed={metrics.all_checks_passed()}"
        )
    return 0 if metrics.all_checks_passed() else 1


__all__ = [
    "ExampleRunConfig",
    "ExampleRunMetrics",
    "FrameworkHandleProtocol",
    "__version__",
    "as_framework_handle",
    "collect_sdk_telemetry_snapshot",
    "compute_step_timings_ms",
    "emit_example_result",
    "inspect_accel_bar_vmas_in_maps",
    "inspect_loaded_libtpu_in_maps",
    "is_libtpu_rs_binary",
    "libtpu",
    "parse_example_cli_args",
    "probe_libtpu_sdk_api_ptr",
    "resolve_active_library_path",
    "to_numpy_f32",
    "validate_run_config",
]
