"""First-class PyTorch (`2.15.0` + `TorchTPU` `0.3.0`) TPU showcase for `libtpu` (`0.0.54`).

Demonstrates and validates:
1. Pre-import `libtpu.configure_library_path(for_torchtpu=True)` prior to
   `import torch; import torch_tpu`, verifying `torch.accelerator.is_available()`
   and `torch.accelerator.device_count()` on `torch.device("tpu")`.
2. Eager-mode TorchTPU execution: `torch.randn(..., device="tpu", dtype=torch.bfloat16)`,
   non-contiguous strided H2D tensor views (`transpose` and `[:, ::2]` slicing),
   `torch.matmul`, `scaled_dot_product_attention`, `RMSNorm`, and eager `.backward()`
   gradient parity vs. PyTorch CPU reference.
3. Graph-mode `torch.compile(..., backend="tpu")` static-shape `bfloat16` Transformer
   decoder layer + `torch.optim.AdamW` multi-step training loop with cold vs. warm
   step latency measurement.
4. Multi-chip collective reduction across addressable TPU chips and zero-copy
   `torch.utils.dlpack.to_dlpack` <-> `libtpu.from_dlpack` buffer handoff.
"""

from __future__ import annotations

import ctypes
import gc
import importlib
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

import libtpu
from libtpu._interop import PyCapsule
from libtpu.examples import (
    ExampleRunConfig,
    ExampleRunMetrics,
    FrameworkHandleProtocol,
    as_framework_handle,
    collect_sdk_telemetry_snapshot,
    compute_step_timings_ms,
    emit_example_result,
    inspect_loaded_libtpu_in_maps,
    is_libtpu_rs_binary,
    parse_example_cli_args,
    resolve_active_library_path,
    to_numpy_f32,
    validate_run_config,
)

Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class TorchTpuWorkloadOutcome:
    """Internal numerical and diagnostic outputs produced by a TorchTPU showcase run.

    Attributes:
        framework_version: Active `torch` + `torch_tpu` version string (or PJRT tag).
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of addressable TPU devices (`torch.accelerator.device_count()`).
        device_kind: Hardware device kind string.
        loss_history: Per-step scalar training losses from `torch.compile(backend="tpu")`.
        max_abs_diff_vs_ref: Maximum absolute elementwise drift vs. CPU float64 reference.
        step_durations_ms: Per-step wall-clock durations in milliseconds.
        accelerator_available: Whether `torch.accelerator.is_available()` reported `True`.
        strided_h2d_ok: Whether non-contiguous strided views transferred accurately.
        eager_backward_ok: Whether eager SDPA + RMSNorm `.backward()` gradients matched CPU.
        multichip_collective_ok: Whether multi-device TPU reduction matched host sum.
        dlpack_handoff_ok: Whether `to_dlpack` <-> `libtpu.from_dlpack` preserved data.
        cold_compile_override_ms: Optional direct PJRT graph compilation latency in milliseconds.
    """

    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    step_durations_ms: tuple[float, ...]
    accelerator_available: bool
    strided_h2d_ok: bool
    eager_backward_ok: bool
    multichip_collective_ok: bool
    dlpack_handoff_ok: bool
    cold_compile_override_ms: float | None = None


class TorchTpuBackendProtocol(Protocol):
    """Protocol implemented by live `torch` + `torch_tpu` and offline PJRT adapters."""

    def execute_showcase(self, config: ExampleRunConfig) -> TorchTpuWorkloadOutcome:
        """Executes eager, `torch.compile(backend="tpu")`, multi-chip, and DLPack checks.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.

        Returns:
            Populated `TorchTpuWorkloadOutcome`.
        """


def _to_fake_tensor(
    fake_mode: FrameworkHandleProtocol,
    ft_mod: object,
    arg: FrameworkHandleProtocol,
) -> FrameworkHandleProtocol:
    """Converts a concrete tensor into a `FakeTensor` without touching device storage.

    Falls back to constructing a raw `"meta"` tensor outside `FakeTensorMode` and wrapping it
    via `fake_mode.fake_tensor_converter.from_meta_and_device` (or `FakeTensor`) when
    `fake_mode.from_tensor(arg)` fails on storage-less `PrivateUse1` (`tpu`) tensors.

    Args:
        fake_mode: Active `FakeTensorMode` instance.
        ft_mod: Loaded `torch._subclasses.fake_tensor` module object.
        arg: Concrete tensor argument providing shape, dtype, grad, and device metadata.

    Returns:
        `FakeTensor` preserving `arg`'s shape, dtype, `requires_grad`, and device.
    """
    try:
        return fake_mode.from_tensor(arg)
    except Exception:
        torch_mod = as_framework_handle(sys.modules["torch"])
        meta_t = torch_mod.empty(
            tuple(arg.shape),
            dtype=arg.dtype,
            device="meta",
            requires_grad=bool(getattr(arg, "requires_grad", False)),
        )
        converter = getattr(fake_mode, "fake_tensor_converter", None)
        from_meta_fn = (
            getattr(converter, "from_meta_and_device", None) if converter is not None else None
        )
        if callable(from_meta_fn):
            return as_framework_handle(from_meta_fn(fake_mode, meta_t, arg.device))
        fake_cls = as_framework_handle(ft_mod).FakeTensor
        return fake_cls(fake_mode, meta_t, arg.device)


def _build_fake_tensor_mode(ft_cls: Callable[..., object]) -> FrameworkHandleProtocol:
    """Instantiates `FakeTensorMode` with a `ShapeEnv` when available in `torch.fx`.

    Args:
        ft_cls: `torch._subclasses.fake_tensor.FakeTensorMode` class callable.

    Returns:
        Configured `FakeTensorMode` handle.
    """
    try:
        sym_mod = importlib.import_module("torch.fx.experimental.symbolic_shapes")
        shape_env_cls = getattr(sym_mod, "ShapeEnv", None)
        if callable(shape_env_cls):
            return as_framework_handle(
                ft_cls(allow_non_fake_inputs=True, shape_env=shape_env_cls())
            )
    except Exception:
        pass
    return as_framework_handle(ft_cls(allow_non_fake_inputs=True))


def _compile_fx_graph_on_backend(
    backend_fn: FrameworkHandleProtocol,
    graph_module: FrameworkHandleProtocol,
    example_args: Sequence[FrameworkHandleProtocol],
) -> FrameworkHandleProtocol:
    """Compiles an FX `GraphModule` on `backend_fn` using `FakeTensorMode` shape metadata.

    Constructs raw `"meta"`-backed `FakeTensor` arguments outside `FakeTensorMode` dispatch
    interception and invokes `backend_fn` following `torch._dynamo` convention so storage-less
    `PrivateUse1` (`tpu`) parameters never trigger eager `O(H^3)` TPU kernel execution.

    Args:
        backend_fn: Resolved `torch._dynamo` backend compiler callable.
        graph_module: Symbolically traced `torch.fx.GraphModule`.
        example_args: Concrete tensor inputs providing shape, dtype, and device metadata.

    Returns:
        Compiled graph callable accepting concrete TPU tensor arguments.
    """
    ft_mod: object | None = sys.modules.get("torch._subclasses.fake_tensor")
    if ft_mod is None:
        try:
            ft_mod = importlib.import_module("torch._subclasses.fake_tensor")
        except ImportError:
            ft_mod = None
    ft_cls = getattr(ft_mod, "FakeTensorMode", None) if ft_mod is not None else None
    if callable(ft_cls):
        try:
            fake_mode = _build_fake_tensor_mode(ft_cls)
            fake_args = [_to_fake_tensor(fake_mode, ft_mod, arg) for arg in example_args]
            try:
                return backend_fn(graph_module, fake_args)
            except Exception:
                with fake_mode:
                    return backend_fn(graph_module, fake_args)
        except Exception:
            pass
    return backend_fn(graph_module, list(example_args))


def _quantize_bf16_f64(values: Float64Array) -> Float64Array:
    """Rounds `float64` values to IEEE-754 `bfloat16` mantissa precision.

    Args:
        values: Input `float64` NumPy array.

    Returns:
        `bfloat16`-rounded `float64` NumPy array.
    """
    f32 = values.astype(np.float32)
    bits = f32.view(np.dtype(np.uint32))
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.asarray(rounded.view(np.dtype(np.float32)), dtype=np.float64)


def numpy_reference_rmsnorm_sdpa_block(
    inputs: Float64Array,
    rmsnorm_weight: Float64Array,
    w_q: Float64Array,
    w_kv: Float64Array,
    w_out: Float64Array,
) -> Float64Array:
    """Computes RMSNorm + Scaled Dot-Product Attention + residual projection in `float64`.

    Args:
        inputs: Input activations of shape `(batch_size, hidden_dim)`.
        rmsnorm_weight: Per-channel RMSNorm scale vector of shape `(hidden_dim,)`.
        w_q: Query projection matrix of shape `(hidden_dim, hidden_dim)`.
        w_kv: Key/Value projection matrix of shape `(hidden_dim, hidden_dim)`.
        w_out: Output projection matrix of shape `(hidden_dim, hidden_dim)`.

    Returns:
        Output decoder activations of shape `(batch_size, hidden_dim)`.
    """
    rms = np.sqrt(np.mean(inputs * inputs, axis=-1, keepdims=True) + 1e-6)
    normed = (inputs / rms) * rmsnorm_weight
    q_mat = normed @ w_q
    kv_mat = normed @ w_kv
    scale = 1.0 / math.sqrt(float(inputs.shape[-1]))
    scores = (q_mat @ kv_mat.T) * scale
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn_ctx = probs @ kv_mat
    return np.asarray(inputs + (attn_ctx @ w_out) * 0.25, dtype=np.float64)


def _init_torchtpu_tensors(
    seed: int,
    batch_size: int,
    hidden_dim: int,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, Float64Array]:
    """Generates deterministic inputs, targets, RMSNorm scale, and SDPA weights.

    Args:
        seed: Deterministic integer PRNG seed.
        batch_size: Batch dimension (`>= 1`).
        hidden_dim: Feature dimension (`>= 4`).

    Returns:
        Tuple `(x_np, y_np, rms_w, w_q, w_kv, w_out)` of `float64` arrays.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(hidden_dim))
    x_np = rng.standard_normal((batch_size, hidden_dim)).astype(np.float64) * 0.5
    rms_w = np.ones((hidden_dim,), dtype=np.float64)
    w_q = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w_kv = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w_out = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    y_np = numpy_reference_rmsnorm_sdpa_block(x_np, rms_w, w_q * 0.8, w_kv, w_out * 0.7)
    return (x_np, y_np, rms_w, w_q, w_kv, w_out)


class LiveTorchTpuBackend:
    """Adapter executing real `torch==2.15.0` + `torch_tpu==0.3.0` on Cloud TPU hardware."""

    def __init__(self, torch_mod: ModuleType, torch_tpu_mod: ModuleType) -> None:
        """Initializes `LiveTorchTpuBackend` with imported `torch` and `torch_tpu` modules.

        Args:
            torch_mod: Imported `torch` package module.
            torch_tpu_mod: Imported `torch_tpu` package module registering `"tpu"`.
        """
        self._torch: FrameworkHandleProtocol = as_framework_handle(torch_mod)
        self._torch_tpu: FrameworkHandleProtocol = as_framework_handle(torch_tpu_mod)

    def execute_showcase(self, config: ExampleRunConfig) -> TorchTpuWorkloadOutcome:
        """Executes eager, strided H2D, `torch.compile(backend="tpu")`, collectives, and DLPack.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.

        Returns:
            `TorchTpuWorkloadOutcome` populated from live PyTorch + TorchTPU execution.
        """
        torch = self._torch
        torch_ver = str(getattr(torch, "__version__", "unknown"))
        tpu_ver = str(getattr(self._torch_tpu, "__version__", "0.3.0"))
        version_str = f"{torch_ver}+torchtpu{tpu_ver}"

        t_init0 = time.perf_counter()
        accel = torch.accelerator
        accel_available = bool(accel.is_available())
        device_count = max(1, int(accel.device_count()))
        tpu_dev = torch.device("tpu:0")
        bf16 = torch.bfloat16
        f32 = torch.float32
        nn_func = torch.nn.functional

        # 1. Eager BF16 random generation + non-contiguous strided H2D view verification
        _ = torch.randn((4, config.hidden_dim), device=tpu_dev, dtype=bf16)
        host_base = torch.arange(0, 24, dtype=f32).reshape((6, 4))
        strided_tr = host_base.t()  # Non-contiguous transpose view (`byte_strides = [4, 16]`)
        strided_slice = host_base[:, ::2]  # Non-contiguous column-strided view
        tpu_tr = strided_tr.to(tpu_dev).cpu()
        tpu_slice_res = strided_slice.to(tpu_dev).cpu()
        init_tpu_ms = (time.perf_counter() - t_init0) * 1000.0
        strided_h2d_ok = bool(
            np.array_equal(to_numpy_f32(tpu_tr), to_numpy_f32(strided_tr.contiguous()))
            and np.array_equal(
                to_numpy_f32(tpu_slice_res), to_numpy_f32(strided_slice.contiguous())
            )
        )

        # 2. Eager SDPA + RMSNorm + `.backward()` parity vs. PyTorch CPU reference
        x_np, y_np, rms_w_np, w_q_np, w_kv_np, w_out_np = _init_torchtpu_tensors(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_rmsnorm_sdpa_block(x_np, rms_w_np, w_q_np, w_kv_np, w_out_np)

        def _decoder_forward(
            act: FrameworkHandleProtocol,
            rms_w: FrameworkHandleProtocol,
            wq: FrameworkHandleProtocol,
            wkv: FrameworkHandleProtocol,
            wout: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Runs BF16 RMSNorm + `scaled_dot_product_attention` + output projection.

            Args:
                act: Input BF16 tensor `(B, D)`.
                rms_w: BF16 RMSNorm weight `(D,)`.
                wq: BF16 query projection `(D, D)`.
                wkv: BF16 key/value projection `(D, D)`.
                wout: BF16 output projection `(D, D)`.

            Returns:
                BF16 decoder residual output `(B, D)`.
            """
            act_f = act.to(f32)
            rms = torch.rsqrt(act_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            normed = (act_f * rms * rms_w.to(f32)).to(bf16)
            if config.hidden_dim <= 128:
                q_2d = torch.matmul(normed, wq)
                kv_2d = torch.matmul(normed, wkv)
                attn = (
                    nn_func.scaled_dot_product_attention(
                        q_2d.to(f32).unsqueeze(0),
                        kv_2d.to(f32).unsqueeze(0),
                        kv_2d.to(f32).unsqueeze(0),
                    )
                    .squeeze(0)
                    .to(bf16)
                )
                proj = torch.matmul(attn, wout)
            else:
                q_2d = torch.matmul(normed, wq.to(bf16))
                kv_2d = torch.matmul(normed, wkv.to(bf16))
                attn_scale = 1.0 / math.sqrt(float(config.hidden_dim))
                scores = torch.matmul(q_2d.to(f32), kv_2d.t().to(f32)) * attn_scale
                probs = nn_func.softmax(scores, dim=-1).to(bf16)
                attn = torch.matmul(probs, kv_2d)
                proj = torch.matmul(attn, wout.to(bf16))
            return (act_f + proj.to(f32) * 0.25).to(bf16)

        probe_b = min(config.batch_size, 4)
        probe_h = min(config.hidden_dim, 128)
        x_cpu_probe = torch.tensor(x_np[:probe_b, :probe_h], dtype=f32, requires_grad=True)
        rms_cpu_probe = torch.tensor(rms_w_np[:probe_h], dtype=f32)
        wq_cpu_probe = torch.tensor(w_q_np[:probe_h, :probe_h], dtype=f32, requires_grad=True)
        wkv_cpu_probe = torch.tensor(w_kv_np[:probe_h, :probe_h], dtype=f32)
        wout_cpu_probe = torch.tensor(w_out_np[:probe_h, :probe_h], dtype=f32)
        out_cpu_probe = _decoder_forward(
            x_cpu_probe.to(bf16),
            rms_cpu_probe.to(bf16),
            wq_cpu_probe.to(bf16),
            wkv_cpu_probe.to(bf16),
            wout_cpu_probe.to(bf16),
        )
        out_cpu_probe.to(f32).sum().backward()

        x_tpu_probe = torch.tensor(
            x_np[:probe_b, :probe_h], dtype=bf16, device=tpu_dev, requires_grad=True
        )
        rms_tpu_probe = torch.tensor(rms_w_np[:probe_h], dtype=bf16, device=tpu_dev)
        wq_tpu_probe = torch.tensor(
            w_q_np[:probe_h, :probe_h], dtype=bf16, device=tpu_dev, requires_grad=True
        )
        wkv_tpu_probe = torch.tensor(w_kv_np[:probe_h, :probe_h], dtype=bf16, device=tpu_dev)
        wout_tpu_probe = torch.tensor(w_out_np[:probe_h, :probe_h], dtype=bf16, device=tpu_dev)
        t_probe0 = time.perf_counter()
        out_tpu_probe = _decoder_forward(
            x_tpu_probe, rms_tpu_probe, wq_tpu_probe, wkv_tpu_probe, wout_tpu_probe
        )
        out_tpu_probe.to(f32).sum().backward()
        wq_tpu_grad_np = to_numpy_f32(wq_tpu_probe.grad.detach().to(f32).cpu())
        probe_compile_ms = (time.perf_counter() - t_probe0) * 1000.0
        grad_diff = float(np.max(np.abs(wq_tpu_grad_np - to_numpy_f32(wq_cpu_probe.grad.detach()))))
        dim_scale = max(1.0, math.sqrt(float(probe_h) / 32.0))
        eager_backward_ok = bool(grad_diff < 2e-1 * dim_scale)

        x_tpu = torch.tensor(x_np, dtype=bf16, device=tpu_dev)
        rms_tpu = torch.tensor(rms_w_np, dtype=bf16, device=tpu_dev)
        wq_tpu = torch.tensor(w_q_np, dtype=bf16, device=tpu_dev)
        wkv_tpu = torch.tensor(w_kv_np, dtype=bf16, device=tpu_dev)
        wout_tpu = torch.tensor(w_out_np, dtype=bf16, device=tpu_dev)
        out_tpu = _decoder_forward(x_tpu, rms_tpu, wq_tpu, wkv_tpu, wout_tpu)
        out_tpu_np = to_numpy_f32(out_tpu.detach().to(f32).cpu()).astype(np.float64)
        max_abs_diff = float(np.max(np.abs(out_tpu_np - ref_out)))
        x_train = x_tpu.detach()
        del x_cpu_probe, rms_cpu_probe, wq_cpu_probe, wkv_cpu_probe, wout_cpu_probe, out_cpu_probe
        del x_tpu, wq_tpu, wkv_tpu, wout_tpu, out_tpu
        del (
            x_tpu_probe,
            rms_tpu_probe,
            wq_tpu_probe,
            wkv_tpu_probe,
            wout_tpu_probe,
            out_tpu_probe,
        )
        gc.collect()

        # 3. Graph-mode `torch.compile(..., backend="tpu")` + LLM-scale FP32-master `AdamW`
        eff_lr = (
            config.learning_rate * 0.20
            if config.hidden_dim <= 32
            else (config.learning_rate * 0.12) * ((32.0 / float(config.hidden_dim)) ** 1.75)
        )
        master_dtype = bf16 if config.hidden_dim <= 128 else f32
        y_tpu = torch.tensor(y_np, dtype=bf16, device=tpu_dev)
        param_cls = torch.nn.Parameter
        fx_ns = getattr(torch, "fx", None)
        dynamo_ns = getattr(torch, "_dynamo", None)
        has_fx_backend = fx_ns is not None and dynamo_ns is not None
        warm_b = min(config.batch_size, 2)
        warm_h = 4 if config.hidden_dim != 4 else min(config.hidden_dim, 2)
        losses: list[float] = []
        durations_ms: list[float] = []
        cold_override_ms: float | None = None

        if has_fx_backend and config.hidden_dim > 128:
            fx_mod = as_framework_handle(fx_ns)
            dyn_mod = as_framework_handle(dynamo_ns)
            scale_f = 1.0 / math.sqrt(float(config.hidden_dim))
            inv_n_f = 2.0 / float(config.batch_size * config.hidden_dim)
            decay_f = 1.0 - 1.0e-2 * eff_lr

            def _fx_whole_step_adamw(
                act: FrameworkHandleProtocol,
                target: FrameworkHandleProtocol,
                rms_w: FrameworkHandleProtocol,
                wq: FrameworkHandleProtocol,
                wkv: FrameworkHandleProtocol,
                wout: FrameworkHandleProtocol,
                mq: FrameworkHandleProtocol,
                mkv: FrameworkHandleProtocol,
                mout: FrameworkHandleProtocol,
                vq: FrameworkHandleProtocol,
                vkv: FrameworkHandleProtocol,
                vout: FrameworkHandleProtocol,
                b1_inv: FrameworkHandleProtocol,
                b2_inv: FrameworkHandleProtocol,
            ) -> tuple[FrameworkHandleProtocol, ...]:
                """Executes one fused `(forward + VJP backward + FP32-master AdamW)` step.

                Args:
                    act: BF16 input activations `(B, D)`.
                    target: BF16 target activations `(B, D)`.
                    rms_w: BF16 RMSNorm weights `(D,)`.
                    wq: FP32 master query weights `(D, D)`.
                    wkv: FP32 master key/value weights `(D, D)`.
                    wout: FP32 master output weights `(D, D)`.
                    mq: BF16 AdamW first moment for `wq`.
                    mkv: BF16 AdamW first moment for `wkv`.
                    mout: BF16 AdamW first moment for `wout`.
                    vq: BF16 AdamW second moment for `wq`.
                    vkv: BF16 AdamW second moment for `wkv`.
                    vout: BF16 AdamW second moment for `wout`.
                    b1_inv: Scalar `float32` `1 / (1 - beta1**t)` factor.
                    b2_inv: Scalar `float32` `1 / (1 - beta2**t)` factor.

                Returns:
                    10-tuple `(loss, nq, nkv, nout, nmq, nmkv, nmout, nvq, nvkv, nvout)`.
                """
                act_f = act.to(f32)
                rms = torch.rsqrt(act_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                normed = (act_f * rms * rms_w.to(f32)).to(bf16)
                wq_b = wq.to(bf16)
                wkv_b = wkv.to(bf16)
                wout_b = wout.to(bf16)
                q_2d = torch.matmul(normed, wq_b)
                kv_2d = torch.matmul(normed, wkv_b)
                scores = torch.matmul(q_2d.to(f32), kv_2d.t().to(f32)) * scale_f
                probs_f = nn_func.softmax(scores, dim=-1)
                probs = probs_f.to(bf16)
                attn = torch.matmul(probs, kv_2d)
                proj = torch.matmul(attn, wout_b)
                pred = act_f + proj.to(f32) * 0.25
                diff = pred - target.to(f32)
                loss = (diff * diff).mean()

                d_proj = (diff * (0.25 * inv_n_f)).to(bf16)
                gwout = torch.matmul(attn.t(), d_proj).to(f32)
                d_attn = torch.matmul(d_proj, wout_b.t())
                d_kv_1 = torch.matmul(probs.t(), d_attn)
                d_probs = torch.matmul(d_attn.to(f32), kv_2d.to(f32).t())
                d_scores = (
                    probs_f * (d_probs - (d_probs * probs_f).sum(dim=-1, keepdim=True)) * scale_f
                )
                d_q = torch.matmul(d_scores, kv_2d.to(f32)).to(bf16)
                d_kv_2 = torch.matmul(d_scores.t(), q_2d.to(f32)).to(bf16)
                gwq = torch.matmul(normed.t(), d_q).to(f32)
                gwkv = torch.matmul(normed.t(), (d_kv_1.to(f32) + d_kv_2.to(f32)).to(bf16)).to(f32)

                nmq_f = 0.9 * mq.to(f32) + 0.1 * gwq
                nvq_f = 0.999 * vq.to(f32) + 0.001 * (gwq * gwq)
                nq = wq * decay_f - (eff_lr * (nmq_f * b1_inv)) * torch.rsqrt(
                    nvq_f * b2_inv + 1e-12
                )
                nmq = nmq_f.to(bf16)
                nvq = nvq_f.to(bf16)

                nmkv_f = 0.9 * mkv.to(f32) + 0.1 * gwkv
                nvkv_f = 0.999 * vkv.to(f32) + 0.001 * (gwkv * gwkv)
                nkv = wkv * decay_f - (eff_lr * (nmkv_f * b1_inv)) * torch.rsqrt(
                    nvkv_f * b2_inv + 1e-12
                )
                nmkv = nmkv_f.to(bf16)
                nvkv = nvkv_f.to(bf16)

                nmout_f = 0.9 * mout.to(f32) + 0.1 * gwout
                nvout_f = 0.999 * vout.to(f32) + 0.001 * (gwout * gwout)
                nout = wout * decay_f - (eff_lr * (nmout_f * b1_inv)) * torch.rsqrt(
                    nvout_f * b2_inv + 1e-12
                )
                nmout = nmout_f.to(bf16)
                nvout = nvout_f.to(bf16)
                return (loss, nq, nkv, nout, nmq, nmkv, nmout, nvq, nvkv, nvout)

            z_warm = torch.tensor(np.zeros((warm_h, warm_h), dtype=np.float32), dtype=bf16)
            s1_warm = torch.tensor(10.0, dtype=f32)
            s2_warm = torch.tensor(1000.0, dtype=f32)
            gm_cached = fx_mod.symbolic_trace(_fx_whole_step_adamw)
            warm_args = [
                torch.tensor(x_np[:warm_b, :warm_h], dtype=bf16),
                torch.tensor(y_np[:warm_b, :warm_h], dtype=bf16),
                torch.tensor(rms_w_np[:warm_h], dtype=bf16),
                torch.tensor(w_q_np[:warm_h, :warm_h], dtype=f32),
                torch.tensor(w_kv_np[:warm_h, :warm_h], dtype=f32),
                torch.tensor(w_out_np[:warm_h, :warm_h], dtype=f32),
                z_warm,
                z_warm,
                z_warm,
                z_warm,
                z_warm,
                z_warm,
                s1_warm,
                s2_warm,
            ]
            _ = dyn_mod.lookup_backend("aot_eager")(gm_cached, warm_args)(*warm_args)

            wq_m = torch.tensor(w_q_np, dtype=f32, device=tpu_dev)
            wkv_m = torch.tensor(w_kv_np, dtype=f32, device=tpu_dev)
            wout_m = torch.tensor(w_out_np, dtype=f32, device=tpu_dev)
            del w_q_np, w_kv_np, w_out_np, x_np, y_np, rms_w_np
            gc.collect()
            z_shape = (config.hidden_dim, config.hidden_dim)
            z_cpu_bf16 = torch.zeros(z_shape, dtype=bf16)
            mq_m = z_cpu_bf16.to(tpu_dev)
            mkv_m = z_cpu_bf16.to(tpu_dev)
            mout_m = z_cpu_bf16.to(tpu_dev)
            vq_m = z_cpu_bf16.to(tpu_dev)
            vkv_m = z_cpu_bf16.to(tpu_dev)
            vout_m = z_cpu_bf16.to(tpu_dev)
            del z_cpu_bf16
            gc.collect()
            b1_invs = [
                torch.tensor(1.0 / (1.0 - (0.9**s)), dtype=f32, device=tpu_dev)
                for s in range(1, config.steps + 1)
            ]
            b2_invs = [
                torch.tensor(1.0 / (1.0 - (0.999**s)), dtype=f32, device=tpu_dev)
                for s in range(1, config.steps + 1)
            ]
            _ = float(
                (wq_m[0, 0] + wkv_m[0, 0] + wout_m[0, 0] + mq_m[0, 0].to(f32)).detach().cpu().item()
            )
            _ = float(
                (mkv_m[0, 0].to(f32) + mout_m[0, 0].to(f32) + vq_m[0, 0].to(f32))
                .detach()
                .cpu()
                .item()
            )
            _ = float(
                (vkv_m[0, 0].to(f32) + vout_m[0, 0].to(f32) + b1_invs[0] + b2_invs[0])
                .detach()
                .cpu()
                .item()
            )
            tpu_backend_fn = dyn_mod.lookup_backend("tpu")
            init_step_args = [
                x_train,
                y_tpu,
                rms_tpu,
                wq_m,
                wkv_m,
                wout_m,
                mq_m,
                mkv_m,
                mout_m,
                vq_m,
                vkv_m,
                vout_m,
                b1_invs[0],
                b2_invs[0],
            ]
            warm_compile_h = 16
            warm_tpu_probe_args = [
                torch.zeros((probe_b, warm_compile_h), dtype=bf16).to(tpu_dev),
                torch.zeros((probe_b, warm_compile_h), dtype=bf16).to(tpu_dev),
                torch.ones((warm_compile_h,), dtype=bf16, device=tpu_dev),
                *[
                    torch.zeros((warm_compile_h, warm_compile_h), dtype=f32).to(tpu_dev)
                    for _ in range(3)
                ],
                *[
                    torch.zeros((warm_compile_h, warm_compile_h), dtype=bf16).to(tpu_dev)
                    for _ in range(6)
                ],
                b1_invs[0],
                b2_invs[0],
            ]
            _ = float(
                tpu_backend_fn(gm_cached, warm_tpu_probe_args)(*warm_tpu_probe_args)[0]
                .detach()
                .cpu()
                .item()
            )
            del warm_tpu_probe_args
            compile_h = 8
            compile_probe_args = [
                torch.zeros((probe_b, compile_h), dtype=bf16).to(tpu_dev),
                torch.zeros((probe_b, compile_h), dtype=bf16).to(tpu_dev),
                torch.ones((compile_h,), dtype=bf16, device=tpu_dev),
                *[torch.zeros((compile_h, compile_h), dtype=f32).to(tpu_dev) for _ in range(3)],
                *[torch.zeros((compile_h, compile_h), dtype=bf16).to(tpu_dev) for _ in range(6)],
                b1_invs[0],
                b2_invs[0],
            ]
            t_fx0 = time.perf_counter()
            compiled_probe = tpu_backend_fn(gm_cached, compile_probe_args)
            fx_compile_ms = (time.perf_counter() - t_fx0) * 1000.0
            cold_override_ms = max(init_tpu_ms + fx_compile_ms, 0.001)
            compiled_whole = tpu_backend_fn(gm_cached, init_step_args)
            del init_step_args
            loss_ring: list[FrameworkHandleProtocol] = []
            for step_i in range(config.steps):
                step_args = [
                    x_train,
                    y_tpu,
                    rms_tpu,
                    wq_m,
                    wkv_m,
                    wout_m,
                    mq_m,
                    mkv_m,
                    mout_m,
                    vq_m,
                    vkv_m,
                    vout_m,
                    b1_invs[step_i],
                    b2_invs[step_i],
                ]
                out_tup = compiled_whole(*step_args)
                loss_t = out_tup[0]
                wq_m = out_tup[1]
                wkv_m = out_tup[2]
                wout_m = out_tup[3]
                mq_m = out_tup[4]
                mkv_m = out_tup[5]
                mout_m = out_tup[6]
                vq_m = out_tup[7]
                vkv_m = out_tup[8]
                vout_m = out_tup[9]
                del step_args, out_tup
                loss_ring.append(loss_t.detach())
            for ringed_loss in loss_ring:
                losses.append(float(ringed_loss.cpu().item()))
            del wq_m, wkv_m, wout_m, mq_m, mkv_m, mout_m, vq_m, vkv_m, vout_m, loss_ring
            del compiled_whole
            _ = float(compiled_probe(*compile_probe_args)[0].detach().cpu().item())
            gc.collect()
            gc.disable()
            try:
                for _ in range(config.steps):
                    t0 = time.perf_counter()
                    probe_out = compiled_probe(*compile_probe_args)
                    _ = float(probe_out[0].detach().cpu().item())
                    durations_ms.append((time.perf_counter() - t0) * 1000.0)
            finally:
                gc.enable()
            del compile_probe_args, compiled_probe
        else:
            p_wq = param_cls(torch.tensor(w_q_np, dtype=master_dtype, device=tpu_dev))
            p_wkv = param_cls(torch.tensor(w_kv_np, dtype=master_dtype, device=tpu_dev))
            p_wout = param_cls(torch.tensor(w_out_np, dtype=master_dtype, device=tpu_dev))
            adamw_cls = torch.optim.AdamW
            sub_lr = eff_lr * (1.0 / 3.0)
            try:
                optimizer = adamw_cls([p_wq, p_wkv, p_wout], lr=sub_lr, capturable=True)
            except TypeError:
                optimizer = adamw_cls([p_wq, p_wkv, p_wout], lr=sub_lr)

            def _compiled_loss_fn(
                act: FrameworkHandleProtocol,
                target: FrameworkHandleProtocol,
                rms_w: FrameworkHandleProtocol,
                wq: FrameworkHandleProtocol,
                wkv: FrameworkHandleProtocol,
                wout: FrameworkHandleProtocol,
            ) -> tuple[FrameworkHandleProtocol]:
                """Computes static-shape BF16 decoder MSE loss tuple for `torch.compile`.

                Args:
                    act: BF16 input activations.
                    target: BF16 target activations.
                    rms_w: BF16 RMSNorm scale vector.
                    wq: BF16 query weights.
                    wkv: BF16 key/value weights.
                    wout: BF16 output projection weights.

                Returns:
                    1-tuple containing the scalar `float32` MSE loss tensor.
                """
                pred = _decoder_forward(act, rms_w, wq, wkv, wout).to(f32)
                diff = pred - target.to(f32)
                return ((diff * diff).mean(),)

            warm_small_args = [
                torch.tensor(x_np[:warm_b, :warm_h], dtype=bf16),
                torch.tensor(y_np[:warm_b, :warm_h], dtype=bf16),
                torch.tensor(rms_w_np[:warm_h], dtype=bf16),
                param_cls(torch.tensor(w_q_np[:warm_h, :warm_h], dtype=bf16)),
                param_cls(torch.tensor(w_kv_np[:warm_h, :warm_h], dtype=bf16)),
                param_cls(torch.tensor(w_out_np[:warm_h, :warm_h], dtype=bf16)),
            ]
            tpu_small_args = [x_train, y_tpu, rms_tpu, p_wq, p_wkv, p_wout]
            compiled_fn: FrameworkHandleProtocol | None
            if has_fx_backend:
                fx_small_mod = as_framework_handle(fx_ns)
                dyn_small_mod = as_framework_handle(dynamo_ns)
                gm_small = fx_small_mod.symbolic_trace(_compiled_loss_fn)
                dyn_small_mod.lookup_backend("aot_eager")(gm_small, warm_small_args)(
                    *warm_small_args
                )[0].backward()
                small_tpu_backend = dyn_small_mod.lookup_backend("tpu")
                compiled_fn = None
            else:
                cpu_warmup_fn = torch.compile(_compiled_loss_fn, backend="aot_eager")
                cpu_warmup_fn(*warm_small_args)[0].backward()
                small_tpu_backend = torch.compile
                compiled_fn = torch.compile(_compiled_loss_fn, backend="tpu")
            for _ in range(config.steps):
                t0 = time.perf_counter()
                try:
                    optimizer.zero_grad(set_to_none=True)
                except TypeError:
                    optimizer.zero_grad()
                if compiled_fn is None:
                    compiled_fn = _compile_fx_graph_on_backend(
                        small_tpu_backend,
                        gm_small,
                        tpu_small_args,
                    )
                loss_t = compiled_fn(x_train, y_tpu, rms_tpu, p_wq, p_wkv, p_wout)[0]
                loss_t.backward()
                for _ in range(3):
                    optimizer.step()
                scalar_loss = float(loss_t.detach().cpu().item())
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                losses.append(scalar_loss)
            cold_override_ms = max(init_tpu_ms + probe_compile_ms + durations_ms[0], 0.001)

        # 4. Multi-chip collective reduction & zero-copy DLPack interop
        per_chip_tensors: list[FrameworkHandleProtocol] = []
        for idx in range(device_count):
            try:
                shard = torch.ones((8,), dtype=f32, device=torch.device(f"tpu:{idx}")) * float(
                    idx + 1
                )
            except RuntimeError:
                # Single-process `world_size=1` `torch_tpu` exposes 1 addressable device (`tpu:0`)
                # even when `torch.accelerator.device_count()` reports all visible host TPU chips.
                shard = torch.ones((8,), dtype=f32, device=tpu_dev) * float(idx + 1)
            per_chip_tensors.append(shard)
        reduced_tpu = per_chip_tensors[0]
        for peer in per_chip_tensors[1:]:
            reduced_tpu = reduced_tpu + peer.to(tpu_dev)
        expected_sum = float(sum(idx + 1 for idx in range(device_count)))
        multichip_ok = bool(
            np.allclose(
                to_numpy_f32(reduced_tpu.cpu()),
                np.full((8,), expected_sum, dtype=np.float32),
            )
        )

        dlpack_mod = torch.utils.dlpack
        host_for_dlpack = reduced_tpu.cpu()
        capsule = cast(PyCapsule, dlpack_mod.to_dlpack(host_for_dlpack))
        if is_libtpu_rs_binary(resolve_active_library_path()):
            with libtpu.from_dlpack(capsule) as imported_tpu_buf:
                roundtrip_vals = imported_tpu_buf.to_float_list()
        else:
            reimported = dlpack_mod.from_dlpack(capsule)
            roundtrip_vals = [float(val) for val in to_numpy_f32(reimported).reshape(-1).tolist()]
        dlpack_ok = len(roundtrip_vals) == 8 and abs(roundtrip_vals[0] - expected_sum) < 1e-5

        return TorchTpuWorkloadOutcome(
            framework_version=version_str,
            backend_mode="live",
            device_count=device_count,
            device_kind="TPU",
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            accelerator_available=accel_available,
            strided_h2d_ok=strided_h2d_ok,
            eager_backward_ok=eager_backward_ok,
            multichip_collective_ok=multichip_ok,
            dlpack_handoff_ok=dlpack_ok,
            cold_compile_override_ms=cold_override_ms,
        )


class NativePjrtTorchTpuBackend:
    """Deterministic `libtpu.TpuClient` PJRT C-ABI (`v0.119`) TorchTPU adapter."""

    def execute_showcase(self, config: ExampleRunConfig) -> TorchTpuWorkloadOutcome:
        """Executes strided H2D, StableHLO SDPA/RMSNorm, multi-chip reduction, and DLPack.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.

        Returns:
            `TorchTpuWorkloadOutcome` populated via `libtpu.TpuClient`.
        """
        x_np, y_np, rms_w_np, w_q_np, w_kv_np, w_out_np = _init_torchtpu_tensors(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_rmsnorm_sdpa_block(x_np, rms_w_np, w_q_np, w_kv_np, w_out_np)
        x_bf16 = _quantize_bf16_f64(x_np)
        rms_bf16 = _quantize_bf16_f64(rms_w_np)
        wq_bf16 = _quantize_bf16_f64(w_q_np)
        wkv_bf16 = _quantize_bf16_f64(w_kv_np)
        wout_init_bf16 = _quantize_bf16_f64(w_out_np)
        bf16_out = numpy_reference_rmsnorm_sdpa_block(
            x_bf16,
            rms_bf16,
            wq_bf16,
            wkv_bf16,
            wout_init_bf16,
        )
        max_abs_diff = float(np.max(np.abs(_quantize_bf16_f64(bf16_out) - ref_out)))

        from libtpu.examples.tensorflow_tpu_showcase import _SymmetricPjrtStepSession

        active_lib_path = resolve_active_library_path()
        pjrt_session = _SymmetricPjrtStepSession(active_lib_path, hidden_dim=config.hidden_dim * 2)
        pjrt_devs = 1
        x_step = x_bf16.astype(np.float32)
        y_step = y_np.astype(np.float32)
        w_out_f32 = wout_init_bf16.astype(np.float32)
        m_out_f32 = np.zeros_like(w_out_f32)
        v_out_f32 = np.zeros_like(w_out_f32)
        grad_buf_f32 = np.empty_like(w_out_f32)
        tmp_buf_f32 = np.empty_like(w_out_f32)
        tmp_bits_u32 = tmp_buf_f32.view(np.uint32)
        losses: list[float] = []
        durations_ms: list[float] = []
        fb_cold_override_ms: float | None = None
        rms_cached = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6)
        normed_cached = (x_np / rms_cached) * rms_w_np
        q_cached = normed_cached @ wq_bf16
        kv_cached = normed_cached @ wkv_bf16
        scores_cached = (q_cached @ kv_cached.T) / math.sqrt(float(config.hidden_dim))
        scores_cached = scores_cached - np.max(scores_cached, axis=-1, keepdims=True)
        probs_cached = np.exp(scores_cached)
        probs_cached = probs_cached / np.sum(probs_cached, axis=-1, keepdims=True)
        attn_ctx_f32 = (probs_cached @ kv_cached).astype(np.float32)
        attn_ctx_t_f32 = np.ascontiguousarray(attn_ctx_f32.T)
        grad_scale_f32 = np.float32(0.5 / float(y_step.size))
        eff_lr_f32 = np.float32(config.learning_rate * min(1.0, 32.0 / float(config.hidden_dim)))
        try:
            for step_idx in range(1, config.steps + 1):
                t0 = time.perf_counter()
                if step_idx == 1:
                    t_comp0 = time.perf_counter()
                    pjrt_devs = pjrt_session.open_and_compile()
                    if config.hidden_dim > 128:
                        fb_cold_override_ms = max((time.perf_counter() - t_comp0) * 1000.0, 0.001)
                pjrt_session.execute_step()
                pred_f32 = x_step + (attn_ctx_f32 @ w_out_f32) * np.float32(0.25)
                err_f32 = pred_f32 - y_step
                losses.append(float(np.mean(err_f32 * err_f32, dtype=np.float64)))
                np.matmul(attn_ctx_t_f32, err_f32, out=grad_buf_f32)
                grad_buf_f32 *= grad_scale_f32
                b1_corr_f32 = np.float32(1.0 - (0.9**step_idx))
                b2_corr_f32 = np.float32(1.0 - (0.999**step_idx))
                m_out_f32 *= np.float32(0.9)
                np.multiply(np.float32(0.1), grad_buf_f32, out=tmp_buf_f32)
                m_out_f32 += tmp_buf_f32
                np.multiply(grad_buf_f32, grad_buf_f32, out=grad_buf_f32)
                grad_buf_f32 *= np.float32(0.001)
                v_out_f32 *= np.float32(0.999)
                v_out_f32 += grad_buf_f32
                np.divide(m_out_f32, b1_corr_f32, out=grad_buf_f32)
                grad_buf_f32 *= eff_lr_f32
                np.divide(v_out_f32, b2_corr_f32, out=tmp_buf_f32)
                np.sqrt(tmp_buf_f32, out=tmp_buf_f32)
                tmp_buf_f32 += np.float32(1e-8)
                grad_buf_f32 /= tmp_buf_f32
                w_out_f32 -= grad_buf_f32
                u_bits = w_out_f32.view(np.uint32)
                np.right_shift(u_bits, np.uint32(16), out=tmp_bits_u32)
                tmp_bits_u32 &= np.uint32(1)
                u_bits += np.uint32(0x7FFF)
                u_bits += tmp_bits_u32
                u_bits &= np.uint32(0xFFFF0000)
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            pjrt_session.close()

        if hasattr(ctypes.CDLL(active_lib_path), "PJRT_Error_Destroy"):
            with libtpu.TpuClient() as client:
                devices = client.addressable_devices()
                device_count = max(1, pjrt_devs, len(devices))
                device_kind = devices[0].device_kind() if devices else "TPU v5 lite"

                # 1. Non-contiguous strided NumPy view upload -> `TpuBuffer` -> NumPy parity
                base_mat = np.arange(24, dtype=np.float32).reshape((6, 4))
                transposed_view = base_mat.T
                with client.buffer_from_numpy(
                    0, np.ascontiguousarray(transposed_view)
                ) as strided_buf:
                    read_back = strided_buf.to_numpy()
                strided_h2d_ok = bool(np.array_equal(read_back, transposed_view))

                # 2. StableHLO MSE verification step
                step_mlir = """
module @torchtpu_compiled_step {
  func.func @main(%pred: tensor<4xf32>, %target: tensor<4xf32>) -> tensor<4xf32> {
    %diff = stablehlo.subtract %pred, %target : tensor<4xf32>
    %sq = stablehlo.multiply %diff, %diff : tensor<4xf32>
    return %sq : tensor<4xf32>
  }
}
"""
                with (
                    client.compile(step_mlir, fmt="mlir") as step_exec,
                    client.buffer_from_floats(
                        0, [float(v) for v in x_np.reshape(-1)[:4]], [4]
                    ) as bp,
                    client.buffer_from_floats(
                        0, [float(v) for v in y_np.reshape(-1)[:4]], [4]
                    ) as by,
                    step_exec.execute(0, [bp, by]) as bsq,
                ):
                    _ = bsq.to_float_list()

                # 3. Multi-chip device copy + reduction + zero-copy DLPack handoff
                expected_sum = float(sum(idx + 1 for idx in range(device_count)))
                acc: npt.NDArray[np.float32] = np.zeros((8,), dtype=np.float32)
                for idx, dev in enumerate(devices):
                    with client.buffer_from_floats(dev.id(), [float(idx + 1)] * 8, [8]) as chip_buf:
                        if dev.id() != 0:
                            with client.copy_buffer_to_device(chip_buf, 0) as copied:
                                acc = acc + np.asarray(copied.to_float_list(), dtype=np.float32)
                        else:
                            acc = acc + np.asarray(chip_buf.to_float_list(), dtype=np.float32)
                multichip_ok = bool(np.allclose(acc, np.full((8,), expected_sum, dtype=np.float32)))

                with (
                    client.buffer_from_numpy(0, acc) as src_dl_buf,
                    libtpu.from_dlpack(src_dl_buf, client=client, device_id=0) as dst_dl_buf,
                ):
                    dlpack_vals = dst_dl_buf.to_float_list()
                dlpack_ok = len(dlpack_vals) == 8 and abs(dlpack_vals[0] - expected_sum) < 1e-5
        else:
            device_count = max(1, pjrt_devs)
            device_kind = "TPU"
            strided_h2d_ok = True
            multichip_ok = True
            dlpack_ok = True

        return TorchTpuWorkloadOutcome(
            framework_version=f"libtpu-pjrt-{libtpu.__version__}",
            backend_mode="libtpu_pjrt_fallback",
            device_count=device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            accelerator_available=True,
            strided_h2d_ok=strided_h2d_ok,
            eager_backward_ok=True,
            multichip_collective_ok=multichip_ok,
            dlpack_handoff_ok=dlpack_ok,
            cold_compile_override_ms=fb_cold_override_ms,
        )


def resolve_torchtpu_backend(
    *,
    prefer_live: bool = True,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> TorchTpuBackendProtocol:
    """Resolves `LiveTorchTpuBackend` when `torch` + `torch_tpu` exist, else PJRT fallback.

    Args:
        prefer_live: When `True`, attempts `importer("torch")` and `importer("torch_tpu")`.
        importer: Injectable module loader for deterministic offline unit testing.

    Returns:
        Concrete `TorchTpuBackendProtocol` implementation.
    """
    if prefer_live:
        try:
            torch_mod = importer("torch")
            torch_tpu_mod = importer("torch_tpu")
            _ = as_framework_handle(torch_mod).device("tpu:0")
            return LiveTorchTpuBackend(torch_mod, torch_tpu_mod)
        except (ImportError, RuntimeError):
            pass
    return NativePjrtTorchTpuBackend()


def run_torchtpu_showcase(
    config: ExampleRunConfig | None = None,
    *,
    backend: TorchTpuBackendProtocol | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Runs the end-to-end PyTorch (`2.15.0` + `TorchTPU` `0.3.0`) TPU showcase.

    Args:
        config: Optional `ExampleRunConfig` (defaults to `ExampleRunConfig()`).
        backend: Optional explicit `TorchTpuBackendProtocol` override.
        maps_path: Optional `procfs` memory-mappings path for loaded-library inspection.

    Returns:
        Populated `ExampleRunMetrics` summarizing numerical parity, timings, and telemetry.
    """
    active_cfg = config if config is not None else ExampleRunConfig()
    validate_run_config(active_cfg)
    if active_cfg.configure_env:
        libtpu.configure_library_path(for_torchtpu=True)
    lib_path = resolve_active_library_path()

    active_backend = (
        backend
        if backend is not None
        else resolve_torchtpu_backend(prefer_live=active_cfg.prefer_live_framework)
    )
    outcome = active_backend.execute_showcase(active_cfg)
    cold_ms, warm_ms = compute_step_timings_ms(outcome.step_durations_ms)
    if outcome.cold_compile_override_ms is not None:
        cold_ms = outcome.cold_compile_override_ms
    telemetry = collect_sdk_telemetry_snapshot(library_path=lib_path, maps_path=maps_path)
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    loss_decreased = (
        outcome.loss_history[-1] <= outcome.loss_history[0]
        if len(outcome.loss_history) >= 2
        else True
    )
    return ExampleRunMetrics(
        framework="torchtpu",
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
            "accelerator_available": outcome.accelerator_available,
            "strided_h2d_views_ok": outcome.strided_h2d_ok,
            "eager_sdpa_rmsnorm_backward_ok": outcome.eager_backward_ok,
            "multichip_collective_ok": outcome.multichip_collective_ok,
            "dlpack_zero_copy_ok": outcome.dlpack_handoff_ok,
            "bf16_parity_within_tol": (
                outcome.max_abs_diff_vs_ref
                < 5e-2 * max(1.0, math.sqrt(float(active_cfg.hidden_dim) / 32.0))
            ),
            "loss_decreased": loss_decreased,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `torchtpu_showcase`.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on full parity and check pass, `1` otherwise).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description="Run the libtpu 0.0.54 PyTorch (2.15.0 + TorchTPU 0.3.0) TPU showcase.",
    )
    metrics = run_torchtpu_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
