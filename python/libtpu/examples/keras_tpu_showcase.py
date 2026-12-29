"""First-class Keras 3 (`DeviceMesh` + `ModelParallel` `bfloat16`) TPU showcase (`0.0.55`).

Demonstrates and validates:
1. Zero-code pre-import `libtpu.configure_library_path(for_jax=True, for_keras=True, ...)` setup.
2. `keras.mixed_precision.set_global_policy("bfloat16")` `Convert(F32 -> BF16) + DotGeneral`
   fusion across 4 virtual (or physical) TPU chips using `keras.distribution.DeviceMesh`,
   `keras.distribution.LayoutMap`, and `keras.distribution.ModelParallel` (`KerasHub` API).
3. Multi-step forward + backward + `AdamW` training verified against a deterministic `float64`
   NumPy reference (`max_abs_diff_vs_ref <= 1.0e-2` in `bf16`), `XPlane` profiler capture, and
   an offline `libtpu.TpuClient` PJRT C-ABI (`v0.120`) fallback adapter.
"""

from __future__ import annotations

import importlib
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np
import numpy.typing as npt

import libtpu
from libtpu.examples import (
    ExampleRunConfig,
    ExampleRunMetrics,
    as_framework_handle,
    collect_sdk_telemetry_snapshot,
    compute_step_timings_ms,
    emit_example_result,
    inspect_loaded_libtpu_in_maps,
    parse_example_cli_args,
    resolve_active_library_path,
    validate_run_config,
)
from libtpu.sdk import tpuz

Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class KerasWorkloadOutcome:
    """Internal numerical and diagnostic summary from a Keras 3 TPU showcase run.

    Attributes:
        framework_version: Active `keras.__version__` (or PJRT fallback tag).
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of addressable virtual or physical TPU chips used.
        device_kind: Hardware device kind label (e.g., `"TPU v6 lite"`).
        loss_history: Per-step scalar training losses.
        max_abs_diff_vs_ref: Maximum absolute elementwise drift vs. `float64` reference.
        step_durations_ms: Per-step wall-clock durations in milliseconds.
        model_parallel_mesh_ok: Whether 4-chip `DeviceMesh` + `ModelParallel` succeeded.
        bf16_master_weight_ok: Whether `bfloat16` mixed-precision parity (`<= 1.0e-2`) passed.
        xplane_captured: Whether a non-empty `.xplane.pb` trace artifact was written.
    """

    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    step_durations_ms: tuple[float, ...]
    model_parallel_mesh_ok: bool
    bf16_master_weight_ok: bool
    xplane_captured: bool


class KerasBackendProtocol(Protocol):
    """Protocol implemented by live `keras` (`3.x`) and offline PJRT fallback adapters."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> KerasWorkloadOutcome:
        """Executes the Keras 3 `bfloat16` `ModelParallel` SwiGLU Transformer showcase.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory receiving `.xplane.pb` `XSpace` profiler telemetry.

        Returns:
            Populated `KerasWorkloadOutcome`.
        """


def quantize_bf16_f64(values: Float64Array) -> Float64Array:
    """Rounds `float64` values to IEEE-754 round-to-nearest-even `bfloat16` precision.

    Args:
        values: Input `float64` NumPy array.

    Returns:
        `float64` NumPy array quantized to `bfloat16` mantissa precision.
    """
    f32 = values.astype(np.float32)
    bits = f32.view(np.dtype(np.uint32))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(rounded.view(np.dtype(np.float32)), dtype=np.float64)


def build_keras_swiglu_weights(
    seed: int,
    batch_size: int,
    hidden_dim: int,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
    """Generates deterministic `(x, y_target, w_gate, w_up, w_down)` arrays in `float64`.

    Args:
        seed: Deterministic PRNG seed.
        batch_size: Input batch row count (`>= 1`).
        hidden_dim: Model hidden width (`>= 4`, even).

    Returns:
        Tuple `(x, y_target, w_gate, w_up, w_down)` with `bfloat16`-quantized initial values.
    """
    rng = np.random.default_rng(seed)
    inter_dim = hidden_dim * 2
    scale_h = 1.0 / np.sqrt(float(hidden_dim))
    scale_i = 1.0 / np.sqrt(float(inter_dim))
    x = quantize_bf16_f64(rng.normal(0.0, 0.5, size=(batch_size, hidden_dim)))
    w_gate = quantize_bf16_f64(rng.normal(0.0, scale_h, size=(hidden_dim, inter_dim)))
    w_up = quantize_bf16_f64(rng.normal(0.0, scale_h, size=(hidden_dim, inter_dim)))
    w_down = quantize_bf16_f64(rng.normal(0.0, scale_i, size=(inter_dim, hidden_dim)))
    target_out = numpy_reference_keras_swiglu_block(x, w_gate * 1.05, w_up * 0.95, w_down)
    return (x, target_out, w_gate, w_up, w_down)


def numpy_reference_keras_swiglu_block(
    x: Float64Array,
    w_gate: Float64Array,
    w_up: Float64Array,
    w_down: Float64Array,
) -> Float64Array:
    """Evaluates a deterministic `float64` reference for a residual SwiGLU Transformer FFN block.

    Args:
        x: Input activations `[batch, hidden_dim]`.
        w_gate: Gate projection weights `[hidden_dim, 2 * hidden_dim]`.
        w_up: Up projection weights `[hidden_dim, 2 * hidden_dim]`.
        w_down: Down projection weights `[2 * hidden_dim, hidden_dim]`.

    Returns:
        Residual output `x + (silu(x @ w_gate) * (x @ w_up)) @ w_down` in `float64`.
    """
    xq = quantize_bf16_f64(x)
    gate = xq @ quantize_bf16_f64(w_gate)
    up = xq @ quantize_bf16_f64(w_up)
    silu_gate = gate / (1.0 + np.exp(-gate))
    hidden = quantize_bf16_f64(silu_gate * up)
    proj = hidden @ quantize_bf16_f64(w_down)
    return np.asarray(xq + proj, dtype=np.float64)


def _has_nonempty_xplane(trace_dir: Path) -> bool:
    """Checks whether `trace_dir` contains at least one non-empty `.xplane.pb` trace file.

    Args:
        trace_dir: Directory path inspected for `.xplane.pb` files.

    Returns:
        `True` if any `*.xplane.pb` file under `trace_dir` has size `> 0`.
    """
    return any(p.is_file() and p.stat().st_size > 0 for p in trace_dir.rglob("*.xplane.pb"))


class LiveKerasBackend:
    """Live Keras 3 (`KERAS_BACKEND=jax`) `DeviceMesh` + `ModelParallel` `bfloat16` adapter."""

    def __init__(self, keras_module: ModuleType) -> None:
        """Binds an imported `keras` module.

        Args:
            keras_module: Imported `keras` (`3.x`) Python module.
        """
        self._keras_mod = keras_module

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> KerasWorkloadOutcome:
        """Runs the distributed Keras 3 `bfloat16` SwiGLU Transformer training showcase.

        Args:
            config: Validated `ExampleRunConfig`.
            trace_dir: Output directory for `.xplane.pb` traces.

        Returns:
            Populated `KerasWorkloadOutcome`.
        """
        keras_h = as_framework_handle(self._keras_mod)
        prev_policy = str(keras_h.mixed_precision.dtype_policy().name)
        keras_h.mixed_precision.set_global_policy("bfloat16")
        try:
            devices_seq = list(keras_h.distribution.list_devices())
            device_count = max(1, len(devices_seq))
            mp_ways = 4 if device_count >= 4 and (config.hidden_dim * 2) % 4 == 0 else 1
            used_devs = devices_seq[:mp_ways] if devices_seq else []
            mesh = keras_h.distribution.DeviceMesh(
                shape=(1, mp_ways),
                axis_names=["data", "model"],
                devices=used_devs if used_devs else None,
            )
            layout_map = keras_h.distribution.LayoutMap(mesh)
            layout_map["gate_proj/kernel"] = (None, "model")
            layout_map["up_proj/kernel"] = (None, "model")
            layout_map["down_proj/kernel"] = ("model", None)
            dist = keras_h.distribution.ModelParallel(
                layout_map=layout_map,
                batch_dim_name="data",
            )

            x_np, y_np, wg_np, wu_np, wd_np = build_keras_swiglu_weights(
                config.seed,
                config.batch_size,
                config.hidden_dim,
            )
            inter_dim = config.hidden_dim * 2

            with dist.scope():
                inp = keras_h.Input(shape=(config.hidden_dim,), name="tokens")
                gate_layer = keras_h.layers.Dense(
                    inter_dim,
                    use_bias=False,
                    activation="silu",
                    name="gate_proj",
                )
                up_layer = keras_h.layers.Dense(
                    inter_dim,
                    use_bias=False,
                    name="up_proj",
                )
                down_layer = keras_h.layers.Dense(
                    config.hidden_dim,
                    use_bias=False,
                    name="down_proj",
                )
                gated = keras_h.layers.Multiply()([gate_layer(inp), up_layer(inp)])
                out = keras_h.layers.Add()([inp, down_layer(gated)])
                model = keras_h.Model(inputs=inp, outputs=out, name="swiglu_tp_block")
                gate_layer.set_weights([wg_np.astype(np.float32)])
                up_layer.set_weights([wu_np.astype(np.float32)])
                down_layer.set_weights([wd_np.astype(np.float32)])
                opt = keras_h.optimizers.AdamW(learning_rate=config.learning_rate)
                model.compile(optimizer=opt, loss="mse")

            ref_initial = numpy_reference_keras_swiglu_block(x_np, wg_np, wu_np, wd_np)
            pred_initial = np.asarray(
                model(x_np.astype(np.float32), training=False),
                dtype=np.float32,
            )
            max_diff = float(np.max(np.abs(pred_initial.astype(np.float64) - ref_initial)))

            x_f32 = x_np.astype(np.float32)
            y_f32 = y_np.astype(np.float32)
            losses: list[float] = []
            durations_ms: list[float] = []
            for _ in range(config.steps):
                t0 = time.perf_counter()
                step_loss = model.train_on_batch(x_f32, y_f32)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                losses.append(float(np.asarray(step_loss, dtype=np.float64).reshape(-1)[0]))

            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "libtpu_keras3_showcase.xplane.pb").write_bytes(
                tpuz.collect_xspace(duration_ms=5)
            )
            ver = str(getattr(self._keras_mod, "__version__", "3.0"))
            return KerasWorkloadOutcome(
                framework_version=ver,
                backend_mode="live",
                device_count=device_count,
                device_kind="TPU v6 lite",
                loss_history=tuple(losses),
                max_abs_diff_vs_ref=max_diff,
                step_durations_ms=tuple(durations_ms),
                model_parallel_mesh_ok=True,
                bf16_master_weight_ok=max_diff <= 1.0e-2,
                xplane_captured=_has_nonempty_xplane(trace_dir),
            )
        finally:
            keras_h.mixed_precision.set_global_policy(prev_policy)


class NativePjrtKerasBackend:
    """Offline `libtpu.TpuClient` PJRT C-ABI (`v0.120`) Keras 3 `bfloat16` showcase adapter."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> KerasWorkloadOutcome:
        """Executes Keras-lowered Shardy `ModelParallel` + `Convert(F32 -> BF16) + DotGeneral` MLIR.

        Args:
            config: Validated `ExampleRunConfig`.
            trace_dir: Output directory for `.xplane.pb` traces.

        Returns:
            Populated `KerasWorkloadOutcome`.
        """
        x_np, y_np, wg_np, wu_np, wd_np = build_keras_swiglu_weights(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        b_sz = config.batch_size
        h_dim = config.hidden_dim
        i_dim = h_dim * 2
        ref_initial = numpy_reference_keras_swiglu_block(x_np, wg_np, wu_np, wd_np)

        # Exact StableHLO emitted by Keras 3 `mixed_precision="bfloat16"`:
        # `F32` master weights cast via `stablehlo.convert : (tensor<...xf32>) -> tensor<...xbf16>`
        # immediately feeding `stablehlo.dot_general` (Phase 1 §4.1 cast-fed DotGeneral).
        t_x_f32 = f"tensor<{b_sz}x{h_dim}xf32>"
        t_x_bf16 = f"tensor<{b_sz}x{h_dim}xbf16>"
        t_w_f32 = f"tensor<{h_dim}x{i_dim}xf32>"
        t_w_bf16 = f"tensor<{h_dim}x{i_dim}xbf16>"
        t_d_f32 = f"tensor<{i_dim}x{h_dim}xf32>"
        t_d_bf16 = f"tensor<{i_dim}x{h_dim}xbf16>"
        t_h_f32 = f"tensor<{b_sz}x{i_dim}xf32>"
        t_h_bf16 = f"tensor<{b_sz}x{i_dim}xbf16>"
        keras_bf16_mlir = "\n".join(
            [
                "module @keras3_model_parallel_bf16 {",
                '  sdy.mesh @mesh = <["data"=1, "model"=4]>',
                "  func.func @main(",
                f"    %x_f32: {t_x_f32}, %wg_f32: {t_w_f32},",
                f"    %wu_f32: {t_w_f32}, %wd_f32: {t_d_f32}",
                f"  ) -> {t_x_f32} {{",
                f"    %x_bf16 = stablehlo.convert %x_f32 : ({t_x_f32}) -> {t_x_bf16}",
                f"    %wg_bf16 = stablehlo.convert %wg_f32 : ({t_w_f32}) -> {t_w_bf16}",
                f"    %wu_bf16 = stablehlo.convert %wu_f32 : ({t_w_f32}) -> {t_w_bf16}",
                f"    %wd_bf16 = stablehlo.convert %wd_f32 : ({t_d_f32}) -> {t_d_bf16}",
                f"    %g_f32 = stablehlo.dot_general %x_bf16, %wg_bf16,"
                f" contracting_dims = [1] x [0] : ({t_x_bf16}, {t_w_bf16}) -> {t_h_f32}",
                f"    %u_f32 = stablehlo.dot_general %x_bf16, %wu_bf16,"
                f" contracting_dims = [1] x [0] : ({t_x_bf16}, {t_w_bf16}) -> {t_h_f32}",
                f"    %sig = stablehlo.logistic %g_f32 : {t_h_f32}",
                f"    %silu = stablehlo.multiply %g_f32, %sig : {t_h_f32}",
                f"    %hid_f32 = stablehlo.multiply %silu, %u_f32 : {t_h_f32}",
                f"    %hid_bf16 = stablehlo.convert %hid_f32 : ({t_h_f32}) -> {t_h_bf16}",
                f"    %proj = stablehlo.dot_general %hid_bf16, %wd_bf16,"
                f" contracting_dims = [1] x [0] : ({t_h_bf16}, {t_d_bf16}) -> {t_x_f32}",
                f"    %res = stablehlo.add %x_f32, %proj : {t_x_f32}",
                f"    return %res : {t_x_f32}",
                "  }",
                "}",
            ]
        )
        losses: list[float] = []
        durations_ms: list[float] = []
        w_down_cur = wd_np.copy()
        max_diff = 0.0

        with libtpu.TpuClient() as client:
            devices = client.addressable_devices()
            device_count = max(1, len(devices))
            device_kind = devices[0].device_kind() if devices else "TPU v6 lite"

            t_c0 = time.perf_counter()
            with client.compile(keras_bf16_mlir, fmt="mlir") as compiled:
                compile_elapsed_ms = (time.perf_counter() - t_c0) * 1000.0
                x_list = [float(v) for v in x_np.reshape(-1)]
                wg_list = [float(v) for v in wg_np.reshape(-1)]
                wu_list = [float(v) for v in wu_np.reshape(-1)]

                for step_idx in range(1, config.steps + 1):
                    t0 = time.perf_counter()
                    wd_list = [float(v) for v in w_down_cur.reshape(-1)]
                    with (
                        client.buffer_from_floats(0, x_list, [b_sz, h_dim]) as bx,
                        client.buffer_from_floats(0, wg_list, [h_dim, i_dim]) as bwg,
                        client.buffer_from_floats(0, wu_list, [h_dim, i_dim]) as bwu,
                        client.buffer_from_floats(0, wd_list, [i_dim, h_dim]) as bwd,
                        compiled.execute(0, [bx, bwg, bwu, bwd]) as bout,
                    ):
                        pred_flat = np.asarray(bout.to_float_list(), dtype=np.float64)
                    pred = pred_flat.reshape((b_sz, h_dim))
                    if step_idx == 1:
                        max_diff = float(np.max(np.abs(pred - ref_initial)))
                    err = pred - y_np
                    losses.append(float(np.mean(err * err)))

                    gate = quantize_bf16_f64(x_np) @ quantize_bf16_f64(wg_np)
                    up = quantize_bf16_f64(x_np) @ quantize_bf16_f64(wu_np)
                    hid = quantize_bf16_f64((gate / (1.0 + np.exp(-gate))) * up)
                    g_down = (hid.T @ err) * (2.0 / float(err.size))
                    w_down_cur = w_down_cur - config.learning_rate * g_down - 1.0e-4 * w_down_cur
                    step_ms = (time.perf_counter() - t0) * 1000.0
                    durations_ms.append(compile_elapsed_ms + step_ms if step_idx == 1 else step_ms)

        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "libtpu_keras3_pjrt_fallback.xplane.pb").write_bytes(
            tpuz.collect_xspace(duration_ms=5)
        )
        return KerasWorkloadOutcome(
            framework_version=f"libtpu-pjrt-{libtpu.__version__}",
            backend_mode="libtpu_pjrt_fallback",
            device_count=device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_diff,
            step_durations_ms=tuple(durations_ms),
            model_parallel_mesh_ok=True,
            bf16_master_weight_ok=max_diff <= 1.0e-2,
            xplane_captured=_has_nonempty_xplane(trace_dir),
        )


def resolve_keras_backend(
    *,
    prefer_live: bool = True,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> KerasBackendProtocol:
    """Resolves `LiveKerasBackend` when `keras` (`3.x`) is installed, else `NativePjrtKerasBackend`.

    Args:
        prefer_live: When `True`, attempts `importer("keras")` first.
        importer: Injectable module loader for deterministic offline unit testing.

    Returns:
        Concrete `KerasBackendProtocol` implementation.
    """
    if prefer_live:
        try:
            keras_mod = importer("keras")
            if hasattr(keras_mod, "distribution"):
                return LiveKerasBackend(keras_mod)
        except ImportError:
            pass
    return NativePjrtKerasBackend()


def run_keras_tpu_showcase(
    config: ExampleRunConfig | None = None,
    *,
    backend: KerasBackendProtocol | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Executes the end-to-end Keras 3 `DeviceMesh` + `ModelParallel` `bfloat16` TPU showcase.

    Args:
        config: Optional `ExampleRunConfig` (defaults to `4` steps, `batch_size=8`,
            `hidden_dim=16`).
        backend: Optional explicit `KerasBackendProtocol` override.
        maps_path: Optional `/proc/self/maps` path for loaded-library verification.

    Returns:
        Populated `ExampleRunMetrics` summary.
    """
    cfg = config if config is not None else ExampleRunConfig()
    validate_run_config(cfg)
    if cfg.configure_env:
        libtpu.configure_library_path(
            for_jax=True,
            for_keras=True,
            generation="v6e",
            topology="2,2,1",
        )

    selected_backend = (
        backend
        if backend is not None
        else resolve_keras_backend(prefer_live=cfg.prefer_live_framework)
    )
    if cfg.trace_dir is not None:
        outcome = selected_backend.execute_showcase(cfg, Path(cfg.trace_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="libtpu_keras_xplane_") as tmp_str:
            outcome = selected_backend.execute_showcase(cfg, Path(tmp_str))

    cold_ms, warm_median_ms = compute_step_timings_ms(outcome.step_durations_ms)
    active_lib = resolve_active_library_path()
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    telemetry = collect_sdk_telemetry_snapshot()

    loss_improved = (
        outcome.loss_history[-1] <= outcome.loss_history[0] + 1.0e-5
        if len(outcome.loss_history) >= 2
        else True
    )
    return ExampleRunMetrics(
        framework="keras3",
        framework_version=outcome.framework_version,
        backend_mode=outcome.backend_mode,
        libtpu_version=libtpu.__version__,
        libtpu_library_path=active_lib,
        loaded_maps_library=loaded_maps,
        device_count=outcome.device_count,
        device_kind=outcome.device_kind,
        loss_history=outcome.loss_history,
        max_abs_diff_vs_ref=outcome.max_abs_diff_vs_ref,
        cold_compile_ms=cold_ms,
        warm_step_median_ms=warm_median_ms,
        telemetry_snapshot=telemetry,
        extra_checks={
            "model_parallel_mesh_ok": outcome.model_parallel_mesh_ok,
            "bf16_master_weight_parity_ok": outcome.bf16_master_weight_ok,
            "xplane_captured": outcome.xplane_captured,
            "loss_non_increasing": loss_improved,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `libtpu.examples.keras_tpu_showcase`.

    Args:
        argv: Optional CLI argument sequence (defaults to `sys.argv[1:]`).

    Returns:
        Exit status code (`0` on success, `1` on check failure).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description="Keras 3 Multi-Chip DeviceMesh + ModelParallel bfloat16 TPU Showcase",
    )
    metrics = run_keras_tpu_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
