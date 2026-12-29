"""Unit tests for Phase 3 Emulated-TPU vs. Native-CPU benchmark & bug-detection scripts.

Achieves 100.00% line, function, and branch coverage across:
- `scripts/_virtual_tpu_workloads.py`
- `scripts/_virtual_tpu_framework_eval.py`
- `scripts/virtual_tpu_cpu_benchmarks.py`
"""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest import mock

import numpy as np
import numpy.typing as npt
import pytest

import libtpu
from scripts import _virtual_tpu_framework_eval as fw_eval
from scripts import _virtual_tpu_workloads as vtw
from scripts import virtual_tpu_cpu_benchmarks as bench

F32Array = npt.NDArray[np.float32]
F64Array = npt.NDArray[np.float64]
I32Array = npt.NDArray[np.int32]


class _AtIndexed:
    """Indexed `.at[idx]` view supporting `.add(...)`."""

    def __init__(self, base: npt.NDArray[np.generic], idx: object) -> None:
        """Stores `base` and `idx`.

        Args:
            base: Source NumPy array.
            idx: Target index object.
        """
        self._base = base
        self._idx = idx

    def add(self, upd: object) -> _MockArray:
        """Applies out-of-place `np.add.at` scatter-addition.

        Args:
            upd: Update array.
        """
        out = np.asarray(self._base).copy()
        idx_np = np.asarray(getattr(self._idx, "arr", self._idx))
        upd_np = np.asarray(getattr(upd, "arr", upd))
        np.add.at(out, idx_np, upd_np)
        return _MockArray(out)


class _AtAccessor:
    """NumPy-backed `.at[idx].add(upd)` stand-in for mock JAX arrays."""

    def __init__(self, base: npt.NDArray[np.generic]) -> None:
        """Binds `base` array.

        Args:
            base: Source NumPy array.
        """
        self._base = base

    def __getitem__(self, idx: object) -> _AtIndexed:
        """Captures target scatter indices.

        Args:
            idx: Index expression.
        """
        return _AtIndexed(self._base, idx)


class _MockArray:
    """Lightweight NumPy array wrapper emulating JAX/PyTorch/TF tensor methods."""

    def __init__(self, arr: object) -> None:
        """Wraps `arr` as a NumPy `ndarray`.

        Args:
            arr: Array-like payload.
        """
        raw = getattr(arr, "arr", arr)
        self.arr: npt.NDArray[np.generic] = np.asarray(raw)

    def __array__(self, dtype: object = None) -> npt.NDArray[np.generic]:
        """Implements NumPy `__array__` coercion protocol.

        Args:
            dtype: Optional target dtype.
        """
        if dtype is None:
            return self.arr
        return self.arr.astype(cast(np.dtype[np.generic], dtype))

    @property
    def at(self) -> _AtAccessor:
        """Returns `.at` scatter helper."""
        return _AtAccessor(self.arr)

    def astype(self, dt: object) -> _MockArray:
        """Casts wrapped array to `dt`.

        Args:
            dt: Target NumPy dtype.
        """
        _ = dt
        return _MockArray(self.arr.astype(np.float32))

    def reshape(self, shape: tuple[int, ...]) -> _MockArray:
        """Reshapes wrapped array.

        Args:
            shape: Target tuple of dimensions.
        """
        return _MockArray(self.arr.reshape(shape))

    def to(self, _dt: object) -> _MockArray:
        """PyTorch `.to(dtype)` stand-in.

        Args:
            _dt: Target dtype token.
        """
        return _MockArray(self.arr.astype(np.float32))

    def detach(self) -> _MockArray:
        """PyTorch `.detach()` stand-in."""
        return self

    def numpy(self) -> npt.NDArray[np.generic]:
        """PyTorch/TensorFlow `.numpy()` stand-in."""
        return self.arr

    def backward(self) -> None:
        """PyTorch `.backward()` no-op stand-in."""

    def __getitem__(self, key: object) -> _MockArray:
        """Slices wrapped array.

        Args:
            key: Index or slice tuple.
        """
        unwrapped = getattr(key, "arr", key)
        if isinstance(unwrapped, tuple):
            norm_key = tuple(getattr(k, "arr", k) for k in unwrapped)
            return _MockArray(self.arr[cast(tuple[slice, ...], norm_key)])
        return _MockArray(self.arr[cast(slice, unwrapped)])

    def __setitem__(self, key: object, val: object) -> None:
        """Mutates slice in place (used by Pallas VMEM `o_ref[...] = ...`).

        Args:
            key: Target slice.
            val: Source array or wrapper.
        """
        self.arr[cast(slice, key)] = np.asarray(getattr(val, "arr", val))

    def __add__(self, other: object) -> _MockArray:
        """Elementwise addition.

        Args:
            other: Right operand.
        """
        return _MockArray(self.arr + np.asarray(getattr(other, "arr", other)))

    def __radd__(self, other: object) -> _MockArray:
        """Reflected elementwise addition.

        Args:
            other: Left operand.
        """
        return _MockArray(np.asarray(getattr(other, "arr", other)) + self.arr)

    def __mul__(self, other: object) -> _MockArray:
        """Elementwise multiplication.

        Args:
            other: Right operand.
        """
        return _MockArray(self.arr * np.asarray(getattr(other, "arr", other)))

    def __rmul__(self, other: object) -> _MockArray:
        """Reflected elementwise multiplication.

        Args:
            other: Left operand.
        """
        return _MockArray(np.asarray(getattr(other, "arr", other)) * self.arr)

    def __truediv__(self, other: object) -> _MockArray:
        """Elementwise division.

        Args:
            other: Divisor operand.
        """
        return _MockArray(self.arr / np.asarray(getattr(other, "arr", other)))

    def __neg__(self) -> _MockArray:
        """Unary negation."""
        return _MockArray(-self.arr.astype(np.float32))


def _u(x: object) -> npt.NDArray[np.generic]:
    """Unwraps `_MockArray` or array-like `x` to a NumPy `ndarray`.

    Args:
        x: Wrapped or raw array.
    """
    return np.asarray(getattr(x, "arr", x))


def _uf(x: object) -> F32Array:
    """Unwraps `_MockArray` or array-like `x` to a `float32` NumPy `ndarray`.

    Args:
        x: Wrapped or raw numeric array.
    """
    return np.asarray(getattr(x, "arr", x), dtype=np.float32)


def _build_mock_framework_modules(
    *,
    num_devices: int = 4,
    fail_pallas_native: bool = True,
    bad_uniform: bool = False,
    fail_keras: bool = False,
) -> dict[str, ModuleType]:
    """Builds NumPy-backed mock `jax`, `pallas`, `shard_map`, `sharding`, `torch`, `tf`, `keras`.

    Args:
        num_devices: Number of virtual devices exposed by `jax.devices()` / `keras`.
        fail_pallas_native: When `True`, `pallas_call(..., interpret=False)` raises `ValueError`.
        bad_uniform: When `True`, `jax.random.uniform` returns out-of-range values (`2.0`).
        fail_keras: When `True`, `keras.mixed_precision.dtype_policy()` raises `RuntimeError`.
    """
    jax_mod = ModuleType("jax")
    jnp_ns = SimpleNamespace(
        bfloat16=np.float32,
        float8_e4m3fn=np.float32,
        float32=np.float32,
        bool_=np.bool_,
        asarray=lambda a: _MockArray(a),
        matmul=lambda a, b, **_kw: _MockArray(np.matmul(_uf(a), _uf(b)).astype(np.float32)),
        maximum=lambda a, b: _MockArray(np.maximum(_u(a), _u(b))),
        max=lambda a, axis=-1, keepdims=False: _MockArray(
            np.max(_uf(a), axis=axis, keepdims=True) if keepdims else np.max(_uf(a), axis=axis)
        ),
        abs=lambda a: _MockArray(np.abs(_uf(a))),
        log2=lambda a: _MockArray(np.log2(_uf(a))),
        ceil=lambda a: _MockArray(np.ceil(_uf(a))),
        exp2=lambda a: _MockArray(np.exp2(_uf(a))),
        round=lambda a: _MockArray(np.round(_uf(a))),
        sqrt=lambda a: _MockArray(np.sqrt(_uf(a))),
        mean=lambda a: _MockArray(
            np.array(float(np.mean(_u(a).astype(np.float64))), dtype=np.float32)
        ),
        ones=lambda sh, dtype=np.bool_: _MockArray(np.ones(sh, dtype=dtype)),
        tril=lambda a: _MockArray(np.tril(_u(a).astype(np.bool_))),
        where=lambda c, x, y: _MockArray(np.where(_u(c).astype(np.bool_), _u(x), _u(y))),
        einsum=lambda sub, a, b: _MockArray(
            np.einsum(sub, _u(a).astype(np.float64), _u(b).astype(np.float64)).astype(np.float32)
        ),
        repeat=lambda a, repeats, axis: _MockArray(np.repeat(_u(a), repeats=repeats, axis=axis)),
        arange=lambda n: _MockArray(np.arange(n, dtype=np.int32)),
        less=lambda a, b: _MockArray(np.less(_u(a), _u(b))),
    )

    def _softmax(x: object, axis: int = -1) -> _MockArray:
        """Computes softmax over `_MockArray`.

        Args:
            x: Input logit wrapper.
            axis: Softmax reduction axis.
        """
        arr = _u(x).astype(np.float64)
        sh = arr - np.max(arr, axis=axis, keepdims=True)
        ex = np.exp(sh)
        return _MockArray((ex / np.sum(ex, axis=axis, keepdims=True)).astype(np.float32))

    def _val_and_grad(
        fn: Callable[..., _MockArray],
    ) -> Callable[..., tuple[_MockArray, _MockArray]]:
        """Wraps `fn` returning `(loss, zero_grad_like_arg0)`.

        Args:
            fn: Scalar loss function.
        """

        def _wrapped(*args: object) -> tuple[_MockArray, _MockArray]:
            """Evaluates `fn` and returns synthetic gradient.

            Args:
                *args: Forward operands.
            """
            loss = fn(*args)
            return (loss, _MockArray(np.zeros_like(_u(args[0]))))

        return _wrapped

    def _uniform(_key: object, shape: tuple[int, ...], dtype: object = np.float32) -> _MockArray:
        """Generates deterministic uniform values (or `2.0` when `bad_uniform=True`).

        Args:
            _key: PRNG key token.
            shape: Output shape.
            dtype: Output dtype.
        """
        _ = dtype
        if bad_uniform:
            return _MockArray(np.full(shape, 2.0, dtype=np.float32))
        return _MockArray(
            np.linspace(0.0, 1.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
        )

    jax_mod.__dict__.update(
        {
            "__version__": "0.4.30",
            "numpy": jnp_ns,
            "lax": SimpleNamespace(
                Precision=SimpleNamespace(HIGHEST="HIGHEST"),
                psum=lambda x, _axis: x,
            ),
            "nn": SimpleNamespace(
                sigmoid=lambda x: _MockArray(1.0 / (1.0 + np.exp(-_u(x).astype(np.float64)))),
                softmax=_softmax,
            ),
            "random": SimpleNamespace(PRNGKey=lambda s: s, uniform=_uniform),
            "devices": lambda: [f"dev:{i}" for i in range(num_devices)],
            "device_put": lambda a, *_sh: _MockArray(a),
            "block_until_ready": lambda a: a,
            "jit": lambda fn, **_kw: fn,
            "value_and_grad": _val_and_grad,
            "ShapeDtypeStruct": lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype),
        }
    )

    pallas_mod = ModuleType("jax.experimental.pallas")

    def _pallas_call(
        kernel_fn: Callable[..., None],
        *,
        out_shape: SimpleNamespace,
        interpret: bool = False,
        **_kw: object,
    ) -> Callable[..., _MockArray]:
        """Mock `pallas.pallas_call` supporting `fail_pallas_native` and tile execution.

        Args:
            kernel_fn: Mosaic VMEM kernel.
            out_shape: Output shape descriptor.
            interpret: Pallas interpret mode flag.
            **_kw: Optional `grid`, `in_specs`, `out_specs`.
        """
        if not interpret and fail_pallas_native:

            def _fail(*_args: object) -> _MockArray:
                """Simulates `XLA:CPU` `ValueError` when `interpret=False`.

                Args:
                    *_args: Input tensors.
                """
                raise ValueError("Only interpret mode is supported on CPU backend")

            return _fail

        def _exec(*args: object) -> _MockArray:
            """Executes `kernel_fn` over full buffers.

            Args:
                *args: Input tensors.
            """
            out = _MockArray(np.zeros(out_shape.shape, dtype=np.float32))
            wrapped_ins = [_MockArray(a) for a in args]
            kernel_fn(*wrapped_ins, out)
            return out

        return _exec

    pallas_mod.__dict__.update(
        {
            "pallas_call": _pallas_call,
            "BlockSpec": lambda block_shape, index_map: (block_shape, index_map),
        }
    )

    shmap_mod = ModuleType("jax.experimental.shard_map")
    shmap_mod.__dict__["shard_map"] = lambda fn, **_kw: fn

    sharding_mod = ModuleType("jax.sharding")
    sharding_mod.__dict__.update(
        {
            "Mesh": lambda devs, axes: (devs, axes),
            "PartitionSpec": lambda *axes: axes,
            "NamedSharding": lambda mesh, spec: (mesh, spec),
        }
    )

    torch_mod = ModuleType("torch")
    torch_mod.__dict__.update(
        {
            "__version__": "2.8.0",
            "bfloat16": "bf16",
            "float32": "f32",
            "tensor": lambda a, **_kw: _MockArray(np.asarray(a, dtype=np.float32)),
            "matmul": lambda a, b: _MockArray(np.matmul(_uf(a), _uf(b)).astype(np.float32)),
            "relu": lambda a: _MockArray(np.maximum(_uf(a), np.float32(0.0))),
            "mean": lambda a: _MockArray(
                np.array(float(np.mean(_u(a).astype(np.float64))), dtype=np.float32)
            ),
        }
    )

    tf_mod = ModuleType("tensorflow")

    def _scatter_nd_add(base: object, idx: object, upd: object) -> _MockArray:
        """Emulates `tf.tensor_scatter_nd_add`.

        Args:
            base: Source 2D array.
            idx: `[K, 1]` index tensor.
            upd: `[K, D]` update slice.
        """
        out = _u(base).astype(np.float32).copy()
        np.add.at(out, _u(idx).astype(np.int32).reshape(-1), _u(upd).astype(np.float32))
        return _MockArray(out)

    tf_mod.__dict__.update(
        {
            "__version__": "2.16.2",
            "bfloat16": "bf16",
            "float32": "f32",
            "constant": lambda a: _MockArray(a),
            "cast": lambda a, _dt: _MockArray(_u(a).astype(np.float32)),
            "expand_dims": lambda a, axis: _MockArray(np.expand_dims(_u(a), axis=axis)),
            "linalg": SimpleNamespace(
                matmul=lambda a, b: _MockArray(np.matmul(_u(a), _u(b)).astype(np.float32))
            ),
            "math": SimpleNamespace(
                sqrt=lambda a: _MockArray(np.sqrt(_uf(a))),
                sigmoid=lambda a: _MockArray(1.0 / (1.0 + np.exp(-_u(a).astype(np.float64)))),
            ),
            "tensor_scatter_nd_add": _scatter_nd_add,
            "gather_nd": lambda t, idx: _MockArray(_u(t)[_u(idx).astype(np.intp).reshape(-1)]),
            "function": lambda fn, **_kw: fn,
        }
    )

    keras_mod = ModuleType("keras")
    weights_box: dict[str, F64Array] = {}

    class _Scope:
        """Mock distribution context manager."""

        def __enter__(self) -> _Scope:
            """Enters scope."""
            return self

        def __exit__(self, *_a: object) -> None:
            """Exits scope.

            Args:
                *_a: Exception triple.
            """

    class _KDense:
        """Mock Keras `Dense` layer."""

        def __init__(self, _u_cnt: int, **_kw: object) -> None:
            """Records layer `name`.

            Args:
                _u_cnt: Output units.
                **_kw: Keyword arguments.
            """
            self._name = str(_kw.get("name", ""))

        def __call__(self, x: object) -> object:
            """Symbolic forward call.

            Args:
                x: Input symbol.
            """
            return x

        def set_weights(self, ws: list[F32Array]) -> None:
            """Captures weight matrix.

            Args:
                ws: Single-element weight list.
            """
            weights_box[self._name] = ws[0].astype(np.float64)

    class _KModel:
        """Mock Keras `Model` evaluating SwiGLU MLP."""

        def __init__(self, **_kw: object) -> None:
            """Initializes mock model.

            Args:
                **_kw: Model arguments.
            """

        def __call__(self, xb: object, **_kw: object) -> _MockArray:
            """Computes SwiGLU forward pass.

            Args:
                xb: Input batch.
                **_kw: Optional `training` flag.
            """
            x64 = _u(xb).astype(np.float64)
            g = x64 @ weights_box["gate_proj"]
            u = x64 @ weights_box["up_proj"]
            h = (g / (1.0 + np.exp(-g))) * u
            return _MockArray((x64 + h @ weights_box["down_proj"]).astype(np.float32))

    def _dtype_policy() -> SimpleNamespace:
        """Returns mock policy or raises `RuntimeError` when `fail_keras=True`."""
        if fail_keras:
            raise RuntimeError("keras backend mismatch")
        return SimpleNamespace(name="float32")

    keras_mod.__dict__.update(
        {
            "__version__": "3.10.0",
            "mixed_precision": SimpleNamespace(
                dtype_policy=_dtype_policy,
                set_global_policy=lambda _p: None,
            ),
            "distribution": SimpleNamespace(
                list_devices=lambda: [f"dev:{i}" for i in range(num_devices)],
                DeviceMesh=lambda **_kw: object(),
                LayoutMap=lambda _m: {},
                ModelParallel=lambda **_kw: SimpleNamespace(scope=lambda: _Scope()),
                DataParallel=lambda **_kw: SimpleNamespace(scope=lambda: _Scope()),
            ),
            "Input": lambda **_kw: object(),
            "layers": SimpleNamespace(
                Dense=_KDense,
                Multiply=lambda: lambda xs: xs[0],
                Add=lambda: lambda xs: xs[0],
            ),
            "Model": _KModel,
        }
    )

    return {
        "jax": jax_mod,
        "jax.experimental.pallas": pallas_mod,
        "jax.experimental.shard_map": shmap_mod,
        "jax.sharding": sharding_mod,
        "torch": torch_mod,
        "tensorflow": tf_mod,
        "keras": keras_mod,
    }


def test_workloads_catalog_quantization_isa_and_pjrt_helpers() -> None:
    """Covers `_virtual_tpu_workloads.py` helpers, catalog, ISA sweep order, and PJRT GEMM."""
    catalog = vtw.get_differential_workload_catalog()
    assert len(catalog) == 25
    assert len(vtw.get_isa_scaling_specs(quick=True)) == 4
    assert len(vtw.get_isa_scaling_specs(quick=False)) == 6
    assert vtw.IsaScalingSpec("g", "bf16", 4, 8, 16).flops() == 2 * 4 * 8 * 16

    arr = np.array([-500.0, -1.25, 0.0, 1.25, 500.0], dtype=np.float64)
    assert vtw.quantize_bf16_np(arr).shape == (5,)
    assert float(vtw.quantize_fp8_e4m3fn_np(arr)[-1]) == 448.0
    with mock.patch("importlib.import_module", side_effect=ImportError("no ml_dtypes")):
        assert float(vtw.quantize_fp8_e4m3fn_np(arr)[-1]) == 448.0

    blk = np.linspace(-3.0, 3.0, 64, dtype=np.float64).reshape((2, 32))
    assert vtw.mxfp_quantize_blocks(blk, 32, True).shape == (2, 32)
    assert vtw.mxfp_quantize_blocks(blk, 32, False).shape == (2, 32)
    assert (
        vtw.normalized_max_diff(np.array([], dtype=np.float64), np.array([], dtype=np.float64))
        == 0.0
    )

    assert vtw.host_isa_sweep_order("arm64") == vtw.ARM64_ISA_ORDER
    assert vtw.host_isa_sweep_order("x86_64", max_physical_level=4) == (
        "scalar_portable",
        "x86_avx2_fma",
        "x86_avx512_fma",
    )
    assert vtw.host_isa_sweep_order("x86_64", max_physical_level=-1) == ("scalar_portable",)
    assert vtw.host_isa_sweep_order("riscv64") == ("scalar_portable",)

    isa_rows = vtw.run_isa_scaling_worker("scalar_portable", iterations=3, quick=True)
    assert len(isa_rows) == 4

    s_cpu = vtw.build_sample(
        fw_ver="1.0",
        mode="cpu",
        cold_ms=1.0,
        timings=[0.5, 0.6],
        flops=0,
        tokens=0,
        max_diff=0.0,
        backend="native_cpu",
    )
    assert s_cpu["gflops_per_sec"] == 0.0
    assert s_cpu["tokens_per_sec"] == 0.0

    with pytest.raises(ValueError, match="Unsupported backend"):
        vtw.execute_single_workload_in_process("jax_gemm_1024_bf16", "cuda")
    with pytest.raises(ValueError, match="Unknown workload"):
        vtw.execute_single_workload_in_process("nonexistent_op", "native_cpu")


def test_all_25_workloads_across_live_mocks_emulated_tpu_and_fallbacks() -> None:
    """Covers every branch of `scripts/_virtual_tpu_framework_eval.py` across all 25 specs."""
    mods_4dev = _build_mock_framework_modules(num_devices=4, fail_pallas_native=True)

    for spec in vtw.get_differential_workload_catalog():
        cpu_res = vtw.execute_single_workload_in_process(
            spec.name,
            "native_cpu",
            iterations=2,
            quick=True,
            importer=lambda name: mods_4dev[name],
        )
        assert cpu_res["status"] == "OK"

        # Emulated TPU path: exercise PJRT `TpuClient` evaluators & mock live JAX/Keras paths
        if (
            spec.framework in ("pytorch", "tensorflow")
            or spec.name == "serving_decode_pallas_paged_kv_bf16"
        ):
            tpu_res = vtw.execute_single_workload_in_process(
                spec.name,
                "emulated_tpu",
                iterations=2,
                quick=True,
                importer=lambda name: mods_4dev[name],
            )
            assert tpu_res["status"] == "OK"
        else:
            tpu_mock = vtw.execute_single_workload_in_process(
                spec.name,
                "emulated_tpu",
                iterations=2,
                quick=True,
                importer=lambda name: _build_mock_framework_modules(
                    num_devices=4, fail_pallas_native=False
                )[name],
            )
            assert tpu_mock["status"] == "OK"

    # Additional branch coverage:
    # 1. `num_devices=0` (`len(devs) < 4` unsharded `shard_map` & empty Keras `DataParallel`),
    #    `fail_pallas_native=False` on `native_cpu`, and `bad_uniform=True` on Threefry!
    mods_0dev = _build_mock_framework_modules(
        num_devices=0,
        fail_pallas_native=False,
        bad_uniform=True,
    )
    for extra_name in (
        "jax_pallas_mosaic_block_kernel",
        "jax_threefry_prng_1m",
        "jax_shard_map_4chip_3d_megatron_tp",
        "keras3_mixed_bf16_swiglu_mlp",
        "keras3_model_parallel_4chip_transformer",
    ):
        r0 = vtw.execute_single_workload_in_process(
            extra_name,
            "native_cpu",
            iterations=2,
            quick=True,
            importer=lambda name: mods_0dev[name],
        )
        assert r0["status"] == "OK"

    # 2. `fail_keras=True` falling through to `emulated_tpu` (`cast_fed_bf16_swiglu` MLIR)
    #    AND `native_cpu` (mock `tensorflow` `_tf_mlp`)!
    mods_fail_k = _build_mock_framework_modules(num_devices=1, fail_keras=True)
    assert (
        vtw.execute_single_workload_in_process(
            "keras3_mixed_bf16_swiglu_mlp",
            "emulated_tpu",
            iterations=2,
            quick=True,
            importer=lambda name: mods_fail_k[name],
        )["backend_mode"]
        == "cast_fed_bf16_swiglu"
    )
    assert (
        vtw.execute_single_workload_in_process(
            "keras3_mixed_bf16_swiglu_mlp",
            "native_cpu",
            iterations=2,
            quick=True,
            importer=lambda name: mods_fail_k[name],
        )["backend_mode"]
        == "tf_xla_cpu"
    )

    # 3. `ImportError` fallback branches across JAX, Serving decode, PyTorch, TF, and Keras!
    def _always_missing(_name: str) -> object:
        """Raises `ImportError` for every optional ML package.

        Args:
            _name: Module name.
        """
        raise ImportError("missing")

    for fb_name in (
        "jax_gemm_1024_bf16",
        "jax_gemm_1024_fp8_e4m3",
        "jax_gemm_1024_f32",
        "serving_prefill_4chip_tp_bf16_fp8",
        "serving_decode_pallas_paged_kv_bf16",
        "pytorch_gemm_1024_bf16",
        "pytorch_sdpa_rmsnorm_train_step_bf16",
        "tf_gemm_1024_bf16",
        "tf_tpu_embedding_sparsecore_lookup_update",
        "keras3_mixed_bf16_swiglu_mlp",
    ):
        assert (
            vtw.execute_single_workload_in_process(
                fb_name, "native_cpu", iterations=2, quick=True, importer=_always_missing
            )["status"]
            == "OK"
        )
    spec_f32 = vtw.VirtualTpuWorkloadSpec(
        "jax_gemm_1024_f32", "jax", "jax", "f32", "64x64", 1, 0, "1,1,1", "v6e", 1e-4
    )
    assert fw_eval.eval_fallback_jax_workload(spec_f32, "emulated_tpu", 2, True)["status"] == "OK"


def test_benchmark_runner_env_subprocesses_bug_catchers_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covers `scripts/virtual_tpu_cpu_benchmarks.py` at 100.00% line and branch coverage.

    Args:
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest environment/attribute patcher.
        capsys: Pytest stdout/stderr capture fixture.
    """
    fake_lib = tmp_path / "fake_libtpu.so"
    fake_lib.write_bytes(b"stub")
    monkeypatch.setenv("TPU_LIBRARY_PATH", str(fake_lib))
    assert bench.resolve_release_or_default_library_path() == str(fake_lib)

    monkeypatch.delenv("TPU_LIBRARY_PATH", raising=False)
    fake_rel_dir = tmp_path / "release"
    fake_rel_dir.mkdir(parents=True, exist_ok=True)
    for rel_lib_name in ("libtpu.dylib", "libtpu.so", "tpu.dll"):
        (fake_rel_dir / rel_lib_name).write_bytes(b"stub")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path))
    resolved_default = bench.resolve_release_or_default_library_path()
    assert Path(resolved_default).parent == fake_rel_dir.resolve()
    assert os.path.basename(resolved_default).startswith(("libtpu", "tpu"))
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    with (
        mock.patch.dict(os.environ, {"CARGO_TARGET_DIR": ""}),
        mock.patch("pathlib.Path.is_file", return_value=False),
    ):
        assert bench.resolve_release_or_default_library_path() == libtpu.get_library_path()

    cpu_env_1 = bench.build_isolated_child_env(
        backend="native_cpu",
        virtual_topology="1,1,1",
        base_env={"TPU_LIBRARY_PATH": "/bad", "XLA_FLAGS": "--old"},
    )
    assert cpu_env_1["JAX_PLATFORMS"] == "cpu"
    assert "XLA_FLAGS" not in cpu_env_1

    cpu_env_4 = bench.build_isolated_child_env(
        backend="native_cpu",
        virtual_topology="2,2,1",
        base_env={"PYTHONPATH": "/custom/py"},
    )
    assert "--xla_force_host_platform_device_count=4" in cpu_env_4["XLA_FLAGS"]
    assert "/custom/py" in cpu_env_4["PYTHONPATH"]

    tpu_env = bench.build_isolated_child_env(
        backend="emulated_tpu",
        virtual_topology="2,2,1",
        tpu_generation="v6e",
        host_isa="scalar_portable",
        emulated_hbm_limit_mib=64,
        base_env={},
    )
    assert "--tpu_driver_mode=simulated" in tpu_env["LIBTPU_INIT_ARGS"]
    assert "--xla_tpu_disable_dead_output_elision=true" in tpu_env["LIBTPU_INIT_ARGS"]
    assert "--xla_tpu_emulated_hbm_limit_mib=64" in tpu_env["LIBTPU_INIT_ARGS"]

    # Subprocess error branches (`returncode != 0` and empty stdout)
    with (
        mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["cmd"], 1, stdout="o", stderr="e"),
        ),
        pytest.raises(RuntimeError, match="failed"),
    ):
        bench._invoke_subprocess_json(["--bad"], tpu_env)

    with (
        mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["cmd"], 0, stdout="\n  \n", stderr=""),
        ),
        pytest.raises(RuntimeError, match="empty stdout"),
    ):
        bench._invoke_subprocess_json(["--empty"], tpu_env)

    # Execute in-process bug-catchers + unknown name ValueError
    with pytest.raises(ValueError, match="Unknown bug-catcher"):
        bench.execute_bug_catcher_in_process("not_a_catcher")

    for bc_inproc in (
        "shard_map_collective_mismatch_catch",
        "pallas_paged_kv_block_table_catch",
        "donated_buffer_use_after_donation_catch",
        "bf16_fp8_vpu_denormal_ftz_catch",
    ):
        res_bc = bench.execute_bug_catcher_in_process(bc_inproc)
        assert res_bc["passed"] is True

    # Exercise `hbm_quota_overflow_catch` both uncapped, capped in-process, and via subprocess
    assert bench.execute_bug_catcher_in_process("hbm_quota_overflow_catch")["passed"] is False
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--tpu_driver_mode=simulated --xla_tpu_emulated_hbm_limit_mib=16",
    )
    assert bench.execute_bug_catcher_in_process("hbm_quota_overflow_catch")["passed"] is True
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)

    sub_bugs = bench.run_pre_quota_bug_catchers()
    assert len(sub_bugs) == 5
    assert all(b["passed"] for b in sub_bugs)

    # Exercise `quick=False` subprocess CLI construction branches in `run_isa_scaling_suite`
    # and `run_differential_suite` via mocked `_invoke_subprocess_json`
    with (
        mock.patch.object(vtw, "host_isa_sweep_order", return_value=("scalar_portable",)),
        mock.patch.object(
            bench,
            "_invoke_subprocess_json",
            return_value=[
                {
                    "workload": "w",
                    "dtype": "bf16",
                    "shape_desc": "4x4x4",
                    "simd_isa": "scalar_portable",
                    "warm_min_ms": 0.1,
                    "warm_median_ms": 0.1,
                    "gflops_per_sec": 1.0,
                    "sample": [1.0],
                }
            ],
        ),
    ):
        assert len(bench.run_isa_scaling_suite(iterations=2, quick=False)) == 1

    with mock.patch.object(
        bench,
        "_invoke_subprocess_json",
        return_value={
            "jax_gemm_1024_bf16": vtw.build_sample(
                fw_ver="1.0",
                mode="live",
                cold_ms=1.0,
                timings=[0.5, 0.5],
                flops=100,
                tokens=0,
                max_diff=0.0,
                backend="native_cpu",
            )
        },
    ):
        assert (
            len(
                bench.run_differential_suite(
                    iterations=2,
                    quick=False,
                    workload_filter={"jax_gemm_1024_bf16"},
                )
            )
            == 1
        )

    # Injectable callbacks for ISA scaling, bug-catchers, and differential suites
    inj_bugs = bench.run_pre_quota_bug_catchers(
        catcher_worker_fn=lambda n: {
            "name": n,
            "category": "c",
            "passed": True,
            "diagnostic_code": "OK",
            "elapsed_ms": 0.1,
            "summary": "ok",
        }
    )
    assert len(inj_bugs) == 5

    # Cover `base is None` & `sample == []` in `run_isa_scaling_suite`
    with mock.patch.object(vtw, "host_isa_sweep_order", return_value=("aarch64_neon",)):
        no_base_rows = bench.run_isa_scaling_suite(
            iterations=2,
            quick=True,
            isa_worker_fn=lambda isa, _it, _q: [
                {
                    "workload": "w",
                    "dtype": "bf16",
                    "shape_desc": "4x4x4",
                    "simd_isa": isa,
                    "warm_min_ms": 0.1,
                    "warm_median_ms": 0.1,
                    "gflops_per_sec": 1.0,
                    "sample": [],
                }
            ],
        )
    assert no_base_rows[0]["speedup_vs_scalar"] == 1.0

    empty_sample_rows = bench.run_isa_scaling_suite(
        iterations=2,
        quick=True,
        isa_worker_fn=lambda isa, _it, _q: [
            {
                "workload": "w",
                "dtype": "bf16",
                "shape_desc": "4x4x4",
                "simd_isa": isa,
                "warm_min_ms": 0.1,
                "warm_median_ms": 0.1,
                "gflops_per_sec": 1.0,
                "sample": [],
            }
        ],
    )
    assert empty_sample_rows[0]["max_abs_diff_vs_scalar"] == 0.0

    def _fake_batch(
        names: list[str],
        backend: str,
        _topo: str,
        _gen: str,
        _iters: int,
        _quick: bool,
    ) -> dict[str, vtw.BackendTimingSample]:
        """Returns deterministic synthetic `BackendTimingSample` rows.

        Args:
            names: Workload names.
            backend: Backend label.
            _topo: Topology string.
            _gen: Generation string.
            _iters: Iteration count.
            _quick: Quick flag.
        """
        return {
            n: vtw.build_sample(
                fw_ver="1.0",
                mode=backend,
                cold_ms=2.0,
                timings=[0.5, 0.5],
                flops=1000,
                tokens=16,
                max_diff=0.0,
                backend=backend,
            )
            for n in names
        }

    diff_filtered = bench.run_differential_suite(
        iterations=2,
        quick=True,
        workload_filter={"jax_gemm_1024_bf16"},
        category_filter={"jax"},
        batch_worker_fn=_fake_batch,
    )
    assert len(diff_filtered) == 1
    diff_cat_only = bench.run_differential_suite(
        iterations=2,
        quick=True,
        category_filter={"keras3"},
        batch_worker_fn=_fake_batch,
    )
    assert len(diff_cat_only) == 2

    # CLI worker modes + full subprocess CLI modes (`--output` and stdout)
    assert bench.main(["--worker-isa-sweep=scalar_portable", "--iterations=2", "--quick"]) == 0
    _ = capsys.readouterr()
    assert bench.main(["--worker-bug-catcher=bf16_fp8_vpu_denormal_ftz_catch"]) == 0
    _ = capsys.readouterr()
    assert (
        bench.main(
            [
                "--worker-batch=pytorch_gemm_1024_f32",
                "--worker-backend=emulated_tpu",
                "--iterations=2",
                "--quick",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    out_json = tmp_path / "bench_report.json"
    assert (
        bench.main(
            [
                "--isa-scaling",
                "--differential",
                "--workloads=pytorch_gemm_1024_f32",
                "--categories=pytorch",
                "--iterations=2",
                "--quick",
                f"--output={out_json}",
            ]
        )
        == 0
    )
    parsed_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed_rep["differential_workloads"]) == 1
    assert len(parsed_rep["isa_scaling"]) >= 4

    assert bench.main(["--verify-bug-catchers"]) == 0
    stdout_rep = json.loads(capsys.readouterr().out)
    assert len(stdout_rep["bug_catchers"]) == 5

    # `__main__` entrypoint via `runpy.run_path`
    script_path = Path(bench.__file__).resolve()
    with (
        mock.patch.object(
            sys,
            "argv",
            [str(script_path), "--worker-bug-catcher=bf16_fp8_vpu_denormal_ftz_catch"],
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        runpy.run_path(str(script_path), run_name="__main__")
    assert exc_info.value.code == 0
    _ = capsys.readouterr()
