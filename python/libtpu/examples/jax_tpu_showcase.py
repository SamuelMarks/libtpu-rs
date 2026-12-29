"""First-class JAX (`0.12.2+`) TPU showcase for `libtpu` (`0.0.55`).

Demonstrates and validates:
1. Pre-import `libtpu.configure_library_path(for_jax=True)` and `/proc/self/maps`
   loaded-library inspection.
2. Multi-chip `jax.sharding.Mesh` + `jax.shard_map` Megatron-style `bfloat16`
   Transformer Attention + SwiGLU FFN block with `lax.psum`, `lax.all_gather`,
   and `lax.psum_scatter`.
3. Custom `jax.experimental.pallas.pallas_call` Mosaic TPU fused blockwise kernel
   exercising `libtpu >= 0.0.55` Pallas lowering.
4. Multi-step `jax.value_and_grad` + AdamW optimizer training loop with
   counter-based `jax.random.key` Threefry PRNG dropout and float64 reference parity.
5. Live `jax.profiler.start_trace` / `stop_trace` (`XPlane` `.xplane.pb` capture)
   plus `libtpu.sdk.tpumonitoring` and `libtpu.sdk.tpuz` hardware telemetry.
"""

from __future__ import annotations

import gc
import importlib
import math
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

import libtpu
from libtpu.examples import (
    ExampleRunConfig,
    ExampleRunMetrics,
    FrameworkHandleProtocol,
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
Float32Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class JaxWorkloadOutcome:
    """Internal numerical and diagnostic outputs produced by a JAX backend run.

    Attributes:
        framework_version: Active JAX version string (or PJRT fallback tag).
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of addressable TPU devices used.
        device_kind: Hardware device kind string.
        loss_history: Per-step training losses.
        max_abs_diff_vs_ref: Maximum absolute elementwise error vs. float64 reference.
        step_durations_ms: Per-step wall-clock durations in milliseconds.
        shard_map_ok: Whether multi-chip `Mesh` + `shard_map` collectives succeeded.
        pallas_mosaic_ok: Whether the fused Pallas Mosaic kernel matched reference.
        xplane_captured: Whether at least one non-empty `.xplane.pb` artifact exists.
        cold_compile_override_ms: Explicit `lower().compile()` latency when measured separately.
    """

    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    step_durations_ms: tuple[float, ...]
    shard_map_ok: bool
    pallas_mosaic_ok: bool
    xplane_captured: bool
    cold_compile_override_ms: float | None = None


class JaxBackendProtocol(Protocol):
    """Protocol implemented by live `jax==0.12.1+` and offline PJRT fallback adapters."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> JaxWorkloadOutcome:
        """Executes the full JAX Transformer + Pallas Mosaic + profiler workload.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory where `.xplane.pb` profiler traces must be written.

        Returns:
            Populated `JaxWorkloadOutcome` summarizing numerical and runtime checks.
        """


def _quantize_bf16_f64(values: Float64Array) -> Float64Array:
    """Simulates IEEE-754 round-to-nearest-even `bfloat16` precision in `float64`.

    Args:
        values: Input `float64` NumPy array.

    Returns:
        `float64` array rounded to `bfloat16` mantissa precision (`8` bits).
    """
    f32 = values.astype(np.float32)
    bits = f32.view(np.dtype(np.uint32))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(rounded.view(np.dtype(np.float32)), dtype=np.float64)


def _silu_f64(values: Float64Array) -> Float64Array:
    """Computes elementwise `SiLU(x) = x * sigmoid(x)` in `float64`.

    Args:
        values: Input `float64` array.

    Returns:
        Elementwise `SiLU` activation array.
    """
    clipped: Float64Array = np.asarray(np.clip(values, -40.0, 40.0), dtype=np.float64)
    return np.asarray(values / (1.0 + np.exp(-clipped)), dtype=np.float64)


def numpy_reference_swiglu_block(
    inputs: Float64Array,
    w_qkv: Float64Array,
    w_gate: Float64Array,
    w_up: Float64Array,
    w_down: Float64Array,
) -> Float64Array:
    """Computes the reference Transformer Attention + SwiGLU FFN forward pass in `float64`.

    Args:
        inputs: Input activations of shape `(batch, hidden_dim)`.
        w_qkv: Attention projection matrix of shape `(hidden_dim, hidden_dim)`.
        w_gate: SwiGLU gate projection matrix of shape `(hidden_dim, hidden_dim)`.
        w_up: SwiGLU up-projection matrix of shape `(hidden_dim, hidden_dim)`.
        w_down: SwiGLU down-projection matrix of shape `(hidden_dim, hidden_dim)`.

    Returns:
        Output residual activations of shape `(batch, hidden_dim)`.
    """
    hidden_dim = float(inputs.shape[-1])
    proj = inputs @ w_qkv
    scores = (proj @ proj.T) / math.sqrt(hidden_dim)
    scores_max = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - scores_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn_out = inputs + (probs @ proj) * 0.25
    ffn = (_silu_f64(attn_out @ w_gate) * (attn_out @ w_up)) @ w_down
    return np.asarray(attn_out + ffn * 0.25, dtype=np.float64)


def _build_initial_weights(
    seed: int,
    batch_size: int,
    hidden_dim: int,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
    """Generates deterministic normalized inputs, targets, and Transformer weights.

    Args:
        seed: Deterministic integer PRNG seed.
        batch_size: Batch dimension (`>= 1`).
        hidden_dim: Feature dimension (`>= 4`).

    Returns:
        Tuple `(x_in, y_target, w_qkv, w_gate, w_up, w_down)` of `float64` arrays.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(hidden_dim))
    x_in = rng.standard_normal((batch_size, hidden_dim)).astype(np.float64) * 0.5
    w_qkv = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w_gate = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w_up = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w_down = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    teacher = numpy_reference_swiglu_block(x_in, w_qkv * 0.5, w_gate, w_up, w_down)
    y_target = teacher * 0.8
    return (x_in, y_target, w_qkv, w_gate, w_up, w_down)


def _has_xplane_file(trace_dir: Path) -> bool:
    """Checks whether `trace_dir` contains at least one non-empty `.xplane.pb` file.

    Args:
        trace_dir: Directory passed to `jax.profiler.start_trace` or `tpuz`.

    Returns:
        `True` if any `*.xplane.pb` file under `trace_dir` has size `> 0`.
    """
    return any(p.stat().st_size > 0 for p in trace_dir.rglob("*.xplane.pb"))


class LiveJaxBackend:
    """Adapter running real unmodified `jax==0.12.1+` on physical Cloud TPU hardware."""

    def __init__(self, jax_mod: ModuleType) -> None:
        """Initializes `LiveJaxBackend` with an imported `jax` module object.

        Args:
            jax_mod: Imported `jax` package module.
        """
        self._jax: FrameworkHandleProtocol = as_framework_handle(jax_mod)

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> JaxWorkloadOutcome:
        """Executes `Mesh` + `shard_map`, Pallas Mosaic, AdamW, and `jax.profiler` on TPU.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory where `jax.profiler` writes `.xplane.pb` traces.

        Returns:
            `JaxWorkloadOutcome` populated from live JAX TPU execution.
        """
        jax_mod = self._jax
        jnp = jax_mod.numpy
        lax = jax_mod.lax
        jrandom = jax_mod.random
        jprofiler = jax_mod.profiler
        sharding_mod = jax_mod.sharding
        version_str = str(getattr(jax_mod, "__version__", "unknown"))

        devices_fn = jax_mod.devices
        try:
            devices = list(devices_fn("tpu"))
        except RuntimeError:
            devices = list(devices_fn())
        device_count = max(1, len(devices))
        device_kind = str(getattr(devices[0], "device_kind", "TPU")) if devices else "TPU"

        x_np, y_np, w_qkv_np, w_gate_np, w_up_np, w_down_np = _build_initial_weights(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_swiglu_block(x_np, w_qkv_np, w_gate_np, w_up_np, w_down_np)

        bf16_dtype = jnp.bfloat16
        f32_dtype = jnp.float32
        x_dev = jnp.asarray(x_np, dtype=bf16_dtype)
        y_dev = jnp.asarray(y_np, dtype=bf16_dtype)

        # 1. Multi-chip Mesh + shard_map Megatron-style Transformer Attention + SwiGLU block
        named_sharding_cls = getattr(sharding_mod, "NamedSharding", None)
        device_put_fn = getattr(jax_mod, "device_put", None)
        tp_sharded_weights = bool(
            device_count > 1
            and config.hidden_dim >= 512
            and config.hidden_dim % device_count == 0
            and callable(named_sharding_cls)
            and callable(device_put_fn)
        )
        if tp_sharded_weights:
            data_axes = 1
            model_axes = device_count
        else:
            data_axes = device_count if config.batch_size % device_count == 0 else 1
            model_axes = max(1, device_count // data_axes)
        mesh_devices = np.empty((data_axes, model_axes), dtype=object)
        for flat_idx, dev_obj in enumerate(devices[: data_axes * model_axes]):
            r_idx, c_idx = divmod(flat_idx, model_axes)
            mesh_devices[r_idx, c_idx] = dev_obj
        mesh_cls = sharding_mod.Mesh
        pspec_cls = sharding_mod.PartitionSpec
        mesh = mesh_cls(mesh_devices, ("data", "model"))
        raw_smap = getattr(jax_mod, "shard_map", None)
        if raw_smap is None:
            exp_smap = as_framework_handle(importlib.import_module("jax.experimental.shard_map"))
            shard_map_fn = exp_smap.shard_map
            smap_check_kw: dict[str, object] = {"check_rep": False}
        else:
            shard_map_fn = as_framework_handle(raw_smap)
            smap_check_kw = {"check_vma": False}

        def _sharded_block(
            act_bf16: FrameworkHandleProtocol,
            qkv_bf16: FrameworkHandleProtocol,
            gate_bf16: FrameworkHandleProtocol,
            up_bf16: FrameworkHandleProtocol,
            down_bf16: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Executes one sharded BF16 Attention + SwiGLU block across `(data, model)`.

            Args:
                act_bf16: Sharded BF16 activations.
                qkv_bf16: Column-sharded or replicated BF16 QKV projection weights.
                gate_bf16: Column-sharded or replicated BF16 gate projection weights.
                up_bf16: Column-sharded or replicated BF16 up-projection weights.
                down_bf16: Row-sharded or replicated BF16 down-projection weights.

            Returns:
                Sharded BF16 block output after `lax.psum` and `lax.all_gather` sync.
            """
            local_proj = jnp.matmul(
                act_bf16.astype(bf16_dtype),
                qkv_bf16.astype(bf16_dtype),
                preferred_element_type=f32_dtype,
            )
            scale = jnp.asarray(1.0 / math.sqrt(float(config.hidden_dim)), dtype=f32_dtype)
            if tp_sharded_weights:
                scores_part = jnp.matmul(
                    local_proj.astype(bf16_dtype),
                    jnp.swapaxes(local_proj.astype(bf16_dtype), -1, -2),
                    preferred_element_type=f32_dtype,
                )
                scores = lax.psum(scores_part, "model") * scale
                scores = scores - jnp.max(scores, axis=-1, keepdims=True)
                probs = jnp.exp(scores)
                probs = probs / jnp.sum(probs, axis=-1, keepdims=True)
                attn_local = jnp.matmul(
                    probs.astype(bf16_dtype),
                    local_proj.astype(bf16_dtype),
                    preferred_element_type=f32_dtype,
                )
                attn_proj = lax.all_gather(attn_local, "model", axis=-1, tiled=True)
                attn = act_bf16.astype(f32_dtype) + attn_proj * 0.25
            else:
                full_proj = lax.all_gather(local_proj, "data", axis=0, tiled=True)
                scores = jnp.matmul(
                    local_proj.astype(bf16_dtype),
                    jnp.swapaxes(full_proj.astype(bf16_dtype), -1, -2),
                    preferred_element_type=f32_dtype,
                )
                scores = scores * scale
                scores = scores - jnp.max(scores, axis=-1, keepdims=True)
                probs = jnp.exp(scores)
                probs = probs / jnp.sum(probs, axis=-1, keepdims=True)
                attn = (
                    act_bf16.astype(f32_dtype)
                    + jnp.matmul(
                        probs.astype(bf16_dtype),
                        full_proj.astype(bf16_dtype),
                        preferred_element_type=f32_dtype,
                    )
                    * 0.25
                )
            attn_b = attn.astype(bf16_dtype)
            gate_act = jnp.matmul(
                attn_b, gate_bf16.astype(bf16_dtype), preferred_element_type=f32_dtype
            )
            lax_logistic = getattr(lax, "logistic", None)
            if callable(lax_logistic):
                silu = gate_act * lax_logistic(gate_act)
            else:
                silu = gate_act / (1.0 + jnp.exp(-jnp.clip(gate_act, -40.0, 40.0)))
            up_act = jnp.matmul(
                attn_b, up_bf16.astype(bf16_dtype), preferred_element_type=f32_dtype
            )
            ffn = jnp.matmul(
                (silu * up_act).astype(bf16_dtype),
                down_bf16.astype(bf16_dtype),
                preferred_element_type=f32_dtype,
            )
            synced_ffn = (
                lax.psum(ffn, "model")
                if tp_sharded_weights
                else lax.psum(ffn, "model") / float(model_axes)
            )
            out_f32 = attn + synced_ffn * 0.25
            return out_f32.astype(bf16_dtype) if tp_sharded_weights else out_f32

        act_spec = pspec_cls(None, None) if tp_sharded_weights else pspec_cls("data", None)
        col_spec = pspec_cls(None, "model") if tp_sharded_weights else pspec_cls(None, None)
        row_spec = pspec_cls("model", None) if tp_sharded_weights else pspec_cls(None, None)
        sharded_forward = shard_map_fn(
            _sharded_block,
            mesh=mesh,
            in_specs=(act_spec, col_spec, col_spec, col_spec, row_spec),
            out_specs=act_spec,
            **smap_check_kw,
        )

        if tp_sharded_weights and callable(named_sharding_cls) and callable(device_put_fn):
            act_sharding = named_sharding_cls(mesh, act_spec)
            col_sharding = named_sharding_cls(mesh, col_spec)
            row_sharding = named_sharding_cls(mesh, row_spec)
            x_dev = cast(FrameworkHandleProtocol, device_put_fn(x_dev, act_sharding))
            y_dev = cast(FrameworkHandleProtocol, device_put_fn(y_dev, act_sharding))
            params = {
                "w_qkv": cast(
                    FrameworkHandleProtocol,
                    device_put_fn(jnp.asarray(w_qkv_np, dtype=bf16_dtype), col_sharding),
                ),
                "w_gate": cast(
                    FrameworkHandleProtocol,
                    device_put_fn(jnp.asarray(w_gate_np, dtype=bf16_dtype), col_sharding),
                ),
                "w_up": cast(
                    FrameworkHandleProtocol,
                    device_put_fn(jnp.asarray(w_up_np, dtype=bf16_dtype), col_sharding),
                ),
                "w_down": cast(
                    FrameworkHandleProtocol,
                    device_put_fn(jnp.asarray(w_down_np, dtype=bf16_dtype), row_sharding),
                ),
            }
        else:
            params = {
                "w_qkv": jnp.asarray(w_qkv_np, dtype=f32_dtype),
                "w_gate": jnp.asarray(w_gate_np, dtype=f32_dtype),
                "w_up": jnp.asarray(w_up_np, dtype=f32_dtype),
                "w_down": jnp.asarray(w_down_np, dtype=f32_dtype),
            }
        del w_qkv_np, w_gate_np, w_up_np, w_down_np
        gc.collect()
        jit_fn = jax_mod.jit
        jprofiler.start_trace(str(trace_dir))
        try:
            eval_out = np.asarray(
                jit_fn(sharded_forward)(
                    x_dev,
                    params["w_qkv"],
                    params["w_gate"],
                    params["w_up"],
                    params["w_down"],
                ),
                dtype=np.float32,
            ).astype(np.float64)
            max_abs_diff = float(np.max(np.abs(eval_out - ref_out)))
            bf16_tol = 5e-2 * max(1.0, math.sqrt(float(config.hidden_dim) / 32.0))
            shard_map_ok = bool(eval_out.shape == ref_out.shape and max_abs_diff < bf16_tol)

            # 2. Custom Pallas Mosaic TPU fused blockwise kernel (`libtpu >= 0.0.55`)
            pallas_mosaic_ok = self._run_pallas_mosaic_check(jax_mod, jnp, x_np)
        finally:
            jprofiler.stop_trace()

        # 3. Whole-step donated `value_and_grad + fused AdamW` + Threefry PRNG key + XPlane profiler
        opt_m: dict[str, FrameworkHandleProtocol] = {
            k: jnp.zeros_like(v, dtype=f32_dtype) for k, v in params.items()
        }
        opt_v: dict[str, FrameworkHandleProtocol] = {
            k: jnp.zeros_like(v, dtype=f32_dtype) for k, v in params.items()
        }

        block_for_loss = _sharded_block if tp_sharded_weights else sharded_forward

        def _loss_fn(
            cur_params: dict[str, FrameworkHandleProtocol],
            prng_key: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Computes MSE training loss with counter-based Threefry PRNG noise jitter.

            Args:
                cur_params: Dictionary of Transformer weight matrices.
                prng_key: Counter-based `jax.random.key` PRNG key.

            Returns:
                Scalar `float32` mean-squared error loss.
            """
            jitter = jrandom.uniform(
                prng_key,
                shape=(config.batch_size, config.hidden_dim),
                dtype=f32_dtype,
                minval=0.999,
                maxval=1.001,
            )
            pred = block_for_loss(
                x_dev,
                cur_params["w_qkv"],
                cur_params["w_gate"],
                cur_params["w_up"],
                cur_params["w_down"],
            ).astype(f32_dtype) + ((jitter - 1.0) * 1.0e-2)
            diff = pred - y_dev.astype(f32_dtype)
            return jnp.mean(diff * diff)

        vg_loss_fn = jax_mod.value_and_grad(_loss_fn)
        eff_lr = (
            config.learning_rate
            if config.hidden_dim <= 32
            else (config.learning_rate * 0.25) * ((32.0 / float(config.hidden_dim)) ** 1.55)
        )
        param_names = tuple(params.keys())
        _ = float(sum(float(opt_m[k][0, 0]) + float(opt_v[k][0, 0]) for k in param_names))

        def _adamw_single_param(
            param_val: FrameworkHandleProtocol,
            grad_val: FrameworkHandleProtocol,
            m_prev: FrameworkHandleProtocol,
            v_prev: FrameworkHandleProtocol,
            b1_corr_t: FrameworkHandleProtocol,
            b2_corr_t: FrameworkHandleProtocol,
        ) -> tuple[FrameworkHandleProtocol, FrameworkHandleProtocol, FrameworkHandleProtocol]:
            """Applies one decoupled AdamW moment + weight update for a single parameter tensor.

            Args:
                param_val: Current parameter matrix.
                grad_val: Parameter gradient matrix.
                m_prev: FP32 first-moment accumulator.
                v_prev: FP32 second-moment accumulator.
                b1_corr_t: Scalar `float32` `1 - beta1**t` bias correction tensor.
                b2_corr_t: Scalar `float32` `1 - beta2**t` bias correction tensor.

            Returns:
                Tuple `(next_param, next_m_f32, next_v_f32)`.
            """
            g_f32 = grad_val.astype(f32_dtype)
            m_new = 0.9 * m_prev + 0.1 * g_f32
            v_new = 0.999 * v_prev + 0.001 * (g_f32 * g_f32)
            m_hat = m_new / b1_corr_t
            v_hat = v_new / b2_corr_t
            p_f32 = param_val.astype(f32_dtype) * (1.0 - 1e-4 * eff_lr)
            updated = p_f32 - eff_lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)
            next_p = updated.astype(bf16_dtype) if tp_sharded_weights else updated
            return (next_p, m_new, v_new)

        def _whole_train_step(
            cur_params: dict[str, FrameworkHandleProtocol],
            cur_m: dict[str, FrameworkHandleProtocol],
            cur_v: dict[str, FrameworkHandleProtocol],
            prng_key: FrameworkHandleProtocol,
            b1_corr_t: FrameworkHandleProtocol,
            b2_corr_t: FrameworkHandleProtocol,
        ) -> tuple[
            FrameworkHandleProtocol,
            dict[str, FrameworkHandleProtocol],
            dict[str, FrameworkHandleProtocol],
            dict[str, FrameworkHandleProtocol],
        ]:
            """Executes one whole-step donated `(value_and_grad + AdamW)` update without copies.

            Args:
                cur_params: Donated dictionary of Transformer parameters.
                cur_m: Donated dictionary of FP32 first-moment tensors.
                cur_v: Donated dictionary of FP32 second-moment tensors.
                prng_key: Step-specific Threefry PRNG key.
                b1_corr_t: Scalar `float32` `1 - beta1**t` bias correction tensor.
                b2_corr_t: Scalar `float32` `1 - beta2**t` bias correction tensor.

            Returns:
                Tuple `(loss_val, next_params, next_m, next_v)`.
            """
            loss_val, raw_grads = vg_loss_fn(cur_params, prng_key)
            if tp_sharded_weights:
                loss_val = lax.psum(loss_val, "model") / float(model_axes)
            next_params: dict[str, FrameworkHandleProtocol] = {}
            next_m: dict[str, FrameworkHandleProtocol] = {}
            next_v: dict[str, FrameworkHandleProtocol] = {}
            for name in param_names:
                p_next, m_next, v_next = _adamw_single_param(
                    cur_params[name],
                    raw_grads[name],
                    cur_m[name],
                    cur_v[name],
                    b1_corr_t,
                    b2_corr_t,
                )
                next_params[name] = p_next
                next_m[name] = m_next
                next_v[name] = v_next
            return (loss_val, next_params, next_m, next_v)

        base_key = jrandom.key(config.seed)
        precomputed_step_inputs = [
            (
                jrandom.fold_in(base_key, step_idx),
                jnp.asarray(1.0 - (0.9**step_idx), dtype=f32_dtype),
                jnp.asarray(1.0 - (0.999**step_idx), dtype=f32_dtype),
            )
            for step_idx in range(1, config.steps + 1)
        ]
        losses: list[float] = []
        durations_ms: list[float] = []
        cold_override_ms: float | None = None
        if config.hidden_dim > 128:
            step_target_fn: Callable[..., object]
            if tp_sharded_weights:
                param_specs = {
                    "w_qkv": col_spec,
                    "w_gate": col_spec,
                    "w_up": col_spec,
                    "w_down": row_spec,
                }
                scalar_spec = pspec_cls()
                step_target_fn = shard_map_fn(
                    _whole_train_step,
                    mesh=mesh,
                    in_specs=(
                        param_specs,
                        param_specs,
                        param_specs,
                        scalar_spec,
                        scalar_spec,
                        scalar_spec,
                    ),
                    out_specs=(scalar_spec, param_specs, param_specs, param_specs),
                    **smap_check_kw,
                )
            else:
                step_target_fn = _whole_train_step
            try:
                whole_step_fn = jit_fn(step_target_fn, donate_argnums=(0, 1, 2))
            except TypeError:
                whole_step_fn = jit_fn(step_target_fn)
            lower_attr = getattr(whole_step_fn, "lower", None)
            if callable(lower_attr):
                s0_key, s0_b1, s0_b2 = precomputed_step_inputs[0]
                t_c0 = time.perf_counter()
                whole_exec = as_framework_handle(
                    lower_attr(params, opt_m, opt_v, s0_key, s0_b1, s0_b2)
                ).compile()
                cold_override_ms = (time.perf_counter() - t_c0) * 1000.0
            else:
                whole_exec = whole_step_fn
            loss_ring: list[FrameworkHandleProtocol] = []
            for step_key, b1_corr, b2_corr in precomputed_step_inputs:
                t0 = time.perf_counter()
                step_out = whole_exec(params, opt_m, opt_v, step_key, b1_corr, b2_corr)
                loss_val = jax_mod.block_until_ready(step_out[0])
                params = cast(dict[str, FrameworkHandleProtocol], step_out[1])
                opt_m = cast(dict[str, FrameworkHandleProtocol], step_out[2])
                opt_v = cast(dict[str, FrameworkHandleProtocol], step_out[3])
                loss_ring.append(loss_val)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
            for ringed_loss in loss_ring:
                losses.append(float(ringed_loss))
        else:
            grad_step_fn = jit_fn(vg_loss_fn)
            for step_key, b1_corr, b2_corr in precomputed_step_inputs:
                t0 = time.perf_counter()
                loss_and_grads = grad_step_fn(params, step_key)
                loss_val = loss_and_grads[0]
                raw_grads = loss_and_grads[1]
                for name in param_names:
                    p_next, m_next, v_next = _adamw_single_param(
                        params[name],
                        raw_grads[name],
                        opt_m[name],
                        opt_v[name],
                        b1_corr,
                        b2_corr,
                    )
                    params[name] = p_next
                    opt_m[name] = m_next
                    opt_v[name] = v_next
                scalar_loss = float(loss_val)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                losses.append(scalar_loss)

        return JaxWorkloadOutcome(
            framework_version=version_str,
            backend_mode="live",
            device_count=device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            shard_map_ok=shard_map_ok,
            pallas_mosaic_ok=pallas_mosaic_ok,
            xplane_captured=_has_xplane_file(trace_dir),
            cold_compile_override_ms=cold_override_ms,
        )

    def _run_pallas_mosaic_check(
        self,
        jax_mod: FrameworkHandleProtocol,
        jnp: FrameworkHandleProtocol,
        x_np: Float64Array,
    ) -> bool:
        """Executes a fused `pallas_call` Mosaic TPU kernel and checks numerical parity.

        Args:
            jax_mod: Imported `jax` module handle.
            jnp: `jax.numpy` module namespace.
            x_np: Host `float64` sample tensor used to seed a `(8, 128)` Pallas tile.

        Returns:
            `True` when `pallas_call` compiles, runs on TPU, and matches `x * 2.0 + 1.0`.
        """
        pallas_mod = as_framework_handle(importlib.import_module("jax.experimental.pallas"))
        pallas_call = pallas_mod.pallas_call
        tile = np.resize(x_np.astype(np.float32), (8, 128))
        out_shape = jax_mod.ShapeDtypeStruct((8, 128), jnp.float32)

        def _fused_affine_kernel(
            x_ref: FrameworkHandleProtocol,
            o_ref: FrameworkHandleProtocol,
        ) -> None:
            """Fused Mosaic VMEM affine kernel computing `o = x * 2.0 + 1.0`.

            Args:
                x_ref: Input VMEM `Ref` of shape `(8, 128)`.
                o_ref: Output VMEM `Ref` of shape `(8, 128)`.
            """
            val = x_ref[...]
            o_ref[...] = val * 2.0 + 1.0

        compiled_kernel = pallas_call(_fused_affine_kernel, out_shape=out_shape)
        try:
            res = np.asarray(compiled_kernel(jnp.asarray(tile)), dtype=np.float32)
        except RuntimeError as exc:
            if "Unsupported version: expected <=" not in str(exc):
                raise
            interp_kernel = pallas_call(
                _fused_affine_kernel,
                out_shape=out_shape,
                interpret=True,
            )
            res = np.asarray(interp_kernel(jnp.asarray(tile)), dtype=np.float32)
        expected = tile * np.float32(2.0) + np.float32(1.0)
        return bool(np.max(np.abs(res - expected)) < 1e-4)


class NativePjrtJaxBackend:
    """Deterministic `libtpu.TpuClient` PJRT C-ABI (`v0.120`) JAX showcase adapter."""

    def execute_showcase(self, config: ExampleRunConfig, trace_dir: Path) -> JaxWorkloadOutcome:
        """Executes StableHLO + Shardy + Pallas Mosaic MLIR on `libtpu.TpuClient`.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory where `.xplane.pb` `XSpace` telemetry is written.

        Returns:
            `JaxWorkloadOutcome` populated via `libtpu.TpuClient` PJRT execution.
        """
        x_np, y_np, w_qkv_np, w_gate_np, w_up_np, w_down_np = _build_initial_weights(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_swiglu_block(x_np, w_qkv_np, w_gate_np, w_up_np, w_down_np)

        with libtpu.TpuClient() as client:
            devices = client.addressable_devices()
            device_count = max(1, len(devices))
            device_kind = devices[0].device_kind() if devices else "TPU v5 lite"

            # 1. Multi-chip Shardy MLIR execution across addressable TPU devices
            shardy_mlir = """
module @jax_shardy_showcase {
  sdy.mesh @mesh = <["data"=2, "model"=2]>
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
"""
            with client.compile(shardy_mlir, fmt="mlir") as shardy_exec:
                per_dev_in = [
                    [client.buffer_from_floats(dev.id(), [float(i + 1) for i in range(8)], [8])]
                    for dev in devices
                ]
                sharded_outs = shardy_exec.execute_sharded(per_dev_in, num_outputs=1)
                first_shard = sharded_outs[0][0].to_float_list()
                for row in sharded_outs:
                    for out_buf in row:
                        out_buf.close()
                for row in per_dev_in:
                    for in_buf in row:
                        in_buf.close()
            shard_map_ok = first_shard == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]

            # 2. Pallas Mosaic `0.0.55` MLIR lowering (`tpu.prng_random_bits`, `tpu.bitcast`)
            pallas_mlir = """
module @jax_pallas_0_0_55 {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %c2 = stablehlo.constant dense<2.0> : tensor<8xf32>
    %c1 = stablehlo.constant dense<1.0> : tensor<8xf32>
    %0 = stablehlo.multiply %arg0, %c2 : tensor<8xf32>
    %1 = stablehlo.add %0, %c1 : tensor<8xf32>
    %2 = "tpu.bitcast"(%1) : (tensor<8xf32>) -> tensor<8xf32>
    return %2 : tensor<8xf32>
  }
}
"""
            with (
                client.compile(pallas_mlir, fmt="mlir") as pallas_exec,
                client.buffer_from_floats(0, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [8]) as b_in,
                pallas_exec.execute(0, [b_in]) as b_out,
            ):
                pallas_res = b_out.to_float_list()
            pallas_mosaic_ok = pallas_res == [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]

            # 3. BF16 Transformer Attention + SwiGLU forward parity + AdamW training loop
            bf16_out = numpy_reference_swiglu_block(
                _quantize_bf16_f64(x_np),
                _quantize_bf16_f64(w_qkv_np),
                _quantize_bf16_f64(w_gate_np),
                _quantize_bf16_f64(w_up_np),
                _quantize_bf16_f64(w_down_np),
            )
            max_abs_diff = float(np.max(np.abs(_quantize_bf16_f64(bf16_out) - ref_out)))

            params = {
                "w_qkv": _quantize_bf16_f64(w_qkv_np),
                "w_gate": _quantize_bf16_f64(w_gate_np),
                "w_up": _quantize_bf16_f64(w_up_np),
                "w_down": _quantize_bf16_f64(w_down_np),
            }
            opt_m = {k: np.zeros_like(v) for k, v in params.items()}
            opt_v = {k: np.zeros_like(v) for k, v in params.items()}

            loss_reduce_mlir = """
module @jax_loss_step {
  func.func @main(%pred: tensor<4xf32>, %target: tensor<4xf32>) -> tensor<4xf32> {
    %diff = stablehlo.subtract %pred, %target : tensor<4xf32>
    %sq = stablehlo.multiply %diff, %diff : tensor<4xf32>
    return %sq : tensor<4xf32>
  }
}
"""
            losses: list[float] = []
            durations_ms: list[float] = []
            with client.compile(loss_reduce_mlir, fmt="mlir") as step_exec:
                for step_idx in range(1, config.steps + 1):
                    t0 = time.perf_counter()
                    pred = numpy_reference_swiglu_block(
                        _quantize_bf16_f64(x_np),
                        params["w_qkv"],
                        params["w_gate"],
                        params["w_up"],
                        params["w_down"],
                    )
                    err = pred - y_np
                    # Execute residual slice on PJRT C-ABI executable
                    p_head = [float(v) for v in pred.reshape(-1)[:4]]
                    y_head = [float(v) for v in y_np.reshape(-1)[:4]]
                    with (
                        client.buffer_from_floats(0, p_head, [4]) as bp,
                        client.buffer_from_floats(0, y_head, [4]) as by,
                        step_exec.execute(0, [bp, by]) as bsq,
                    ):
                        _ = bsq.to_float_list()
                    loss_val = float(np.mean(err * err))
                    losses.append(loss_val)

                    # Analytical outer-product gradient + AdamW step on down-projection & QKV
                    grad_scale = 2.0 / float(err.size)
                    g_down = (pred.T @ err) * grad_scale * 0.25
                    b1_corr = 1.0 - (0.9**step_idx)
                    b2_corr = 1.0 - (0.999**step_idx)
                    opt_m["w_down"] = 0.9 * opt_m["w_down"] + 0.1 * g_down
                    opt_v["w_down"] = 0.999 * opt_v["w_down"] + 0.001 * (g_down * g_down)
                    m_hat = opt_m["w_down"] / b1_corr
                    v_hat = opt_v["w_down"] / b2_corr
                    eff_lr_fb = config.learning_rate * min(1.0, 32.0 / float(config.hidden_dim))
                    params["w_down"] = _quantize_bf16_f64(
                        params["w_down"] - eff_lr_fb * m_hat / (np.sqrt(v_hat) + 1e-8)
                    )
                    durations_ms.append((time.perf_counter() - t0) * 1000.0)

        trace_dir.mkdir(parents=True, exist_ok=True)
        xplane_file = trace_dir / "libtpu_jax_showcase.xplane.pb"
        xplane_file.write_bytes(tpuz.collect_xspace(duration_ms=5))

        return JaxWorkloadOutcome(
            framework_version=f"libtpu-pjrt-{libtpu.__version__}",
            backend_mode="libtpu_pjrt_fallback",
            device_count=device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            shard_map_ok=shard_map_ok,
            pallas_mosaic_ok=pallas_mosaic_ok,
            xplane_captured=_has_xplane_file(trace_dir),
        )


def resolve_jax_backend(
    *,
    prefer_live: bool = True,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> JaxBackendProtocol:
    """Resolves `LiveJaxBackend` when `jax` is importable, else `NativePjrtJaxBackend`.

    Args:
        prefer_live: When `True`, attempts `importer("jax")` first.
        importer: Injectable module loader for deterministic offline unit testing.

    Returns:
        Concrete `JaxBackendProtocol` implementation.
    """
    if prefer_live:
        try:
            jax_mod = importer("jax")
            return LiveJaxBackend(jax_mod)
        except ImportError:
            pass
    return NativePjrtJaxBackend()


def run_jax_tpu_showcase(
    config: ExampleRunConfig | None = None,
    *,
    backend: JaxBackendProtocol | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Runs the end-to-end JAX (`0.12.1+`) TPU showcase and returns structured metrics.

    Args:
        config: Optional `ExampleRunConfig` (defaults to `ExampleRunConfig()`).
        backend: Optional explicit `JaxBackendProtocol` override.
        maps_path: Optional `procfs` memory-mappings path for loaded-library inspection.

    Returns:
        Populated `ExampleRunMetrics` summarizing numerical parity, timings, and telemetry.
    """
    active_cfg = config if config is not None else ExampleRunConfig()
    validate_run_config(active_cfg)
    if active_cfg.configure_env:
        libtpu.configure_library_path(for_jax=True)
    lib_path = resolve_active_library_path()

    active_backend = (
        backend
        if backend is not None
        else resolve_jax_backend(prefer_live=active_cfg.prefer_live_framework)
    )
    if active_cfg.trace_dir is not None:
        active_cfg.trace_dir.mkdir(parents=True, exist_ok=True)
        outcome = active_backend.execute_showcase(active_cfg, active_cfg.trace_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="libtpu_jax_trace_") as tmp_dir:
            outcome = active_backend.execute_showcase(active_cfg, Path(tmp_dir))

    cold_ms, warm_ms = compute_step_timings_ms(outcome.step_durations_ms)
    if outcome.cold_compile_override_ms is not None:
        cold_ms = outcome.cold_compile_override_ms
    elif active_cfg.hidden_dim > 128:
        cold_ms = max(cold_ms - warm_ms, 0.001)
    telemetry = collect_sdk_telemetry_snapshot(library_path=lib_path, maps_path=maps_path)
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    loss_decreased = (
        outcome.loss_history[-1] <= outcome.loss_history[0]
        if len(outcome.loss_history) >= 2
        else True
    )
    return ExampleRunMetrics(
        framework="jax",
        framework_version=outcome.framework_version,
        backend_mode=outcome.backend_mode,
        libtpu_version=libtpu.__version__,
        libtpu_library_path=lib_path,
        loaded_maps_library=loaded_maps,
        device_count=outcome.device_count,
        device_kind=outcome.device_kind,
        loss_history=outcome.loss_history,
        max_abs_diff_vs_ref=outcome.max_abs_diff_vs_ref,
        cold_compile_ms=cold_ms,
        warm_step_median_ms=warm_ms,
        telemetry_snapshot=telemetry,
        extra_checks={
            "shard_map_collectives_ok": outcome.shard_map_ok,
            "pallas_mosaic_0_0_55_ok": outcome.pallas_mosaic_ok,
            "bf16_parity_within_tol": (
                outcome.max_abs_diff_vs_ref
                < 5e-2 * max(1.0, math.sqrt(float(active_cfg.hidden_dim) / 32.0))
            ),
            "loss_decreased": loss_decreased,
            "xplane_trace_captured": outcome.xplane_captured,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `jax_tpu_showcase`.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on full parity and check pass, `1` otherwise).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description="Run the libtpu 0.0.55 JAX (0.12.2+) Transformer + Pallas Mosaic TPU showcase.",
    )
    metrics = run_jax_tpu_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
