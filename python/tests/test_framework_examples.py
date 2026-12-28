"""Unit and integration tests for `libtpu.examples` and `examples/*` CLI showcases.

Exercises every function, line, and branch across:
- `libtpu.examples` (`ExampleRunConfig`, `ExampleRunMetrics`, `/proc/self/maps`, CLI)
- `libtpu.examples.jax_tpu_showcase` & `examples.jax_tpu_showcase`
- `libtpu.examples.tensorflow_tpu_showcase` & `examples.tensorflow_tpu_showcase`
- `libtpu.examples.torchtpu_showcase` & `examples.torchtpu_showcase`
- `libtpu.examples.multi_framework_dlpack_interop` & `examples.multi_framework_dlpack_interop`
"""

from __future__ import annotations

import ctypes
import importlib
import json
import math
import os
import runpy
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

import examples.jax_tpu_showcase as cli_jax
import examples.multi_framework_dlpack_interop as cli_interop
import examples.tensorflow_tpu_showcase as cli_tf
import examples.torchtpu_showcase as cli_torchtpu
import libtpu
from libtpu import examples as ex_pkg
from libtpu._interop import PyCapsule
from libtpu.examples import (
    ExampleRunConfig,
    ExampleRunMetrics,
    compute_step_timings_ms,
    emit_example_result,
    inspect_loaded_libtpu_in_maps,
    jax_tpu_showcase,
    multi_framework_dlpack_interop,
    parse_example_cli_args,
    tensorflow_tpu_showcase,
    torchtpu_showcase,
    validate_run_config,
)

FloatArray = npt.NDArray[np.float32]


@pytest.fixture(autouse=True)
def _isolate_tpu_env() -> Iterator[None]:
    """Isolates `TPU_LIBRARY_PATH` and PJRT negotiation env vars across example tests.

    Yields:
        Control to the active test with a clean environment restored on exit.
    """
    keys = (
        "TPU_LIBRARY_PATH",
        "LIBTPU_PJRT_API_MINOR_VERSION",
        "PJRT_TPU_LIBRARY_PATH",
        "PJRT_NAMES_AND_LIBRARY_PATHS",
        "TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH",
    )
    saved = {k: os.environ.get(k) for k in keys}
    for env_key in keys:
        os.environ.pop(env_key, None)
    try:
        yield
    finally:
        for env_key, prev in saved.items():
            if prev is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev


class _SyntheticModule(ModuleType):
    """`ModuleType` subclass permitting strongly-typed dynamic attribute setup in tests."""

    def __setattr__(self, name: str, value: object) -> None:
        """Assigns an arbitrary synthetic module attribute.

        Args:
            name: Attribute name.
            value: Attribute payload.
        """
        super().__setattr__(name, value)


def _build_fake_jax_modules(
    *,
    raise_on_tpu_query: bool = False,
    num_devices: int = 2,
    expose_top_shard_map: bool = True,
) -> tuple[ModuleType, ModuleType, ModuleType]:
    """Constructs lightweight NumPy-backed fake `jax`, `shard_map`, and `pallas` modules.

    Args:
        raise_on_tpu_query: When `True`, `jax.devices("tpu")` raises `RuntimeError`.
        num_devices: Number of synthetic TPU device handles to expose.
        expose_top_shard_map: When `True`, attaches `shard_map` on `jax` directly.

    Returns:
        Tuple `(jax_mod, shard_map_mod, pallas_mod)` suitable for `LiveJaxBackend`.
    """
    jax_mod = _SyntheticModule("jax")
    jax_mod.__version__ = "0.12.1"
    jax_mod.block_until_ready = lambda val: val

    def _devices(backend_name: str | None = None) -> list[object]:
        """Returns synthetic TPU device descriptors.

        Args:
            backend_name: Optional backend filter (`"tpu"`).

        Returns:
            List of synthetic device objects.

        Raises:
            RuntimeError: When `raise_on_tpu_query` is `True` and `backend_name` is set.
        """
        if raise_on_tpu_query and backend_name is not None:
            raise RuntimeError("tpu backend probe fallback test")
        return [SimpleNamespace(id=idx, device_kind="TPU v6 lite") for idx in range(num_devices)]

    def _shard_map(
        fn: Callable[..., object],
        *,
        mesh: object,
        in_specs: object,
        out_specs: object,
        check_rep: bool = True,
        check_vma: bool = True,
    ) -> Callable[..., object]:
        """Wraps `fn` directly for single-process NumPy shard-map simulation.

        Args:
            fn: Kernel function to wrap.
            mesh: Synthetic `Mesh` object.
            in_specs: Input `PartitionSpec` tuple.
            out_specs: Output `PartitionSpec`.
            check_rep: Legacy replication check flag (`jax.experimental.shard_map`).
            check_vma: Top-level varying-manual-axes check flag (`jax.shard_map`).

        Returns:
            Callable invoking `fn`.
        """
        _ = (mesh, in_specs, out_specs, check_rep, check_vma)
        return fn

    class _FakeMesh:
        """Minimal `jax.sharding.Mesh` stand-in."""

        def __init__(self, devices: object, axis_names: tuple[str, ...]) -> None:
            """Stores mesh devices and axis names.

            Args:
                devices: Reshaped NumPy object array of device handles.
                axis_names: Tuple of logical mesh axis names.
            """
            self.devices = devices
            self.axis_names = axis_names

    class _FakePSpec:
        """Minimal `jax.sharding.PartitionSpec` stand-in."""

        def __init__(self, *axes: str | None) -> None:
            """Stores partition axis specifiers.

            Args:
                *axes: Axis names or `None`.
            """
            self.axes = axes

    def _all_gather(x: FloatArray, axis_name: str, *, axis: int = 0, tiled: bool = False) -> object:
        """Simulates `jax.lax.all_gather` by expanding `axis`.

        Args:
            x: Input NumPy array.
            axis_name: Mesh axis name.
            axis: Gather axis index.
            tiled: Whether to tile along `axis`.

        Returns:
            Expanded NumPy array.
        """
        _ = axis_name
        return x if tiled else np.expand_dims(x, axis=axis)

    def _psum(x: FloatArray, axis_name: str) -> FloatArray:
        """Simulates `jax.lax.psum` across `model` axis.

        Args:
            x: Input NumPy array.
            axis_name: Mesh axis name.

        Returns:
            Scaled sum array matching `model_axes` factor.
        """
        _ = axis_name
        factor = 1 if x.shape[0] % num_devices == 0 else num_devices
        return np.asarray(x * np.float32(factor), dtype=np.float32)

    def _uniform(
        key: object,
        *,
        shape: tuple[int, ...],
        dtype: object,
        minval: float = 0.0,
        maxval: float = 1.0,
    ) -> FloatArray:
        """Generates deterministic uniform jitter array from `key`.

        Args:
            key: Synthetic integer PRNG key.
            shape: Output tensor shape.
            dtype: Output NumPy dtype.
            minval: Lower uniform bound.
            maxval: Upper uniform bound.

        Returns:
            Uniformly distributed NumPy array.
        """
        _ = dtype
        rng = np.random.default_rng(int(getattr(key, "seed_val", 0)))
        return rng.uniform(minval, maxval, size=shape).astype(np.float32)

    active_trace_dir: list[Path] = []

    def _start_trace(log_dir: str) -> None:
        """Starts a simulated `jax.profiler` trace in `log_dir`.

        Args:
            log_dir: Destination directory path string.
        """
        p = Path(log_dir)
        p.mkdir(parents=True, exist_ok=True)
        active_trace_dir.append(p)

    def _stop_trace() -> None:
        """Writes a non-empty `.xplane.pb` file when stopping the simulated trace."""
        if active_trace_dir:
            target = active_trace_dir.pop() / "plugins" / "profile" / "host.xplane.pb"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fake_xplane_payload")

    def _value_and_grad(
        loss_fn: Callable[[dict[str, FloatArray], object], FloatArray],
    ) -> Callable[[dict[str, FloatArray], object], tuple[float, dict[str, FloatArray]]]:
        """Computes finite-difference-like directional gradients for `loss_fn`.

        Args:
            loss_fn: Scalar loss function over parameter dict and PRNG key.

        Returns:
            Callable returning `(loss_value, grads_dict)`.
        """

        def _wrapped(
            params: dict[str, FloatArray],
            key: object,
        ) -> tuple[float, dict[str, FloatArray]]:
            """Evaluates `loss_fn` and returns deterministic contracting gradients.

            Args:
                params: Current parameter dictionary.
                key: PRNG key object.

            Returns:
                Tuple `(scalar_loss, grads)`.
            """
            base_loss = float(loss_fn(params, key))
            grads: dict[str, FloatArray] = {}
            eps = np.float32(1e-3)
            for name, arr in params.items():
                perturbed = dict(params)
                perturbed[name] = arr + eps
                p_loss = float(loss_fn(perturbed, key))
                slope = np.float32((p_loss - base_loss) / float(eps))
                grads[name] = np.ones_like(arr, dtype=np.float32) * slope
            return (base_loss, grads)

        return _wrapped

    jnp_ns = SimpleNamespace(
        bfloat16=np.float32,
        float32=np.float32,
        asarray=lambda a, dtype=np.float32: np.asarray(a, dtype=dtype),
        matmul=lambda a, b, **kw: np.asarray(
            np.matmul(a, b), dtype=kw.get("preferred_element_type", np.float32)
        ),
        swapaxes=np.swapaxes,
        max=np.max,
        exp=np.exp,
        sum=np.sum,
        clip=np.clip,
        mean=np.mean,
        sqrt=np.sqrt,
        zeros_like=lambda a, dtype=np.float32: np.zeros_like(a, dtype=dtype),
        from_dlpack=lambda a: np.asarray(a, dtype=np.float32),
    )
    jax_mod.numpy = jnp_ns
    jax_mod.lax = SimpleNamespace(all_gather=_all_gather, psum=_psum)
    jax_mod.random = SimpleNamespace(
        key=lambda s: SimpleNamespace(seed_val=int(s)),
        fold_in=lambda k, step: SimpleNamespace(
            seed_val=int(getattr(k, "seed_val", 0)) + int(step)
        ),
        uniform=_uniform,
    )
    jax_mod.profiler = SimpleNamespace(start_trace=_start_trace, stop_trace=_stop_trace)
    jax_mod.sharding = SimpleNamespace(Mesh=_FakeMesh, PartitionSpec=_FakePSpec)
    jax_mod.devices = _devices
    jax_mod.jit = lambda fn: fn
    jax_mod.value_and_grad = _value_and_grad
    jax_mod.ShapeDtypeStruct = lambda shape, dtype: SimpleNamespace(shape=shape, dtype=dtype)
    if expose_top_shard_map:
        jax_mod.shard_map = _shard_map

    smap_mod = _SyntheticModule("jax.experimental.shard_map")
    smap_mod.shard_map = _shard_map

    pallas_mod = _SyntheticModule("jax.experimental.pallas")

    def _pallas_call(
        kernel_fn: Callable[[FloatArray, FloatArray], None],
        *,
        out_shape: SimpleNamespace,
    ) -> Callable[[FloatArray], FloatArray]:
        """Simulates `jax.experimental.pallas.pallas_call` on an in-memory VMEM tile.

        Args:
            kernel_fn: Pallas kernel taking `(in_ref, out_ref)`.
            out_shape: `ShapeDtypeStruct` describing output shape/dtype.

        Returns:
            Callable executing `kernel_fn`.
        """

        def _runner(x_in: FloatArray) -> FloatArray:
            """Allocates output buffer and runs `kernel_fn`.

            Args:
                x_in: Input NumPy tile.

            Returns:
                Populated output NumPy tile.
            """
            shape = tuple(out_shape.shape)
            out_buf = np.zeros(shape, dtype=np.float32)
            kernel_fn(np.asarray(x_in, dtype=np.float32), out_buf)
            return out_buf

        return _runner

    pallas_mod.pallas_call = _pallas_call
    return (jax_mod, smap_mod, pallas_mod)


class _FakeTfTensor:
    """Lightweight NumPy-backed tensor supporting arithmetic and `.numpy()`."""

    def __init__(self, array: npt.NDArray[np.float32] | npt.NDArray[np.int32]) -> None:
        """Wraps a NumPy ndarray.

        Args:
            array: Backing `float32` or `int32` ndarray.
        """
        self.arr = array

    def numpy(self) -> npt.NDArray[np.float32] | npt.NDArray[np.int32]:
        """Returns the backing NumPy array.

        Returns:
            Backing `np.ndarray`.
        """
        return self.arr

    def __add__(self, other: _FakeTfTensor | float) -> _FakeTfTensor:
        """Elementwise addition.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Sum `_FakeTfTensor`.
        """
        rhs = other.arr if isinstance(other, _FakeTfTensor) else np.float32(other)
        return _FakeTfTensor(np.asarray(self.arr + rhs, dtype=np.float32))

    def __sub__(self, other: _FakeTfTensor | float) -> _FakeTfTensor:
        """Elementwise subtraction.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Difference `_FakeTfTensor`.
        """
        rhs = other.arr if isinstance(other, _FakeTfTensor) else np.float32(other)
        return _FakeTfTensor(np.asarray(self.arr - rhs, dtype=np.float32))

    def __mul__(self, other: _FakeTfTensor | float) -> _FakeTfTensor:
        """Elementwise multiplication.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Product `_FakeTfTensor`.
        """
        rhs = other.arr if isinstance(other, _FakeTfTensor) else np.float32(other)
        return _FakeTfTensor(np.asarray(self.arr * rhs, dtype=np.float32))

    def __truediv__(self, other: float) -> _FakeTfTensor:
        """Scalar division.

        Args:
            other: Scalar divisor.

        Returns:
            Quotient `_FakeTfTensor`.
        """
        return _FakeTfTensor(np.asarray(self.arr / np.float32(other), dtype=np.float32))


def _build_fake_tensorflow_module(
    *,
    tpu_cluster_ok: bool = True,
    plugin_raises: bool = False,
    profiler_mode: str = "ok",
    logical_tpu_count: int | None = None,
) -> ModuleType:
    """Constructs a lightweight fake `tensorflow` (`2.22.0`) module for offline testing.

    Args:
        tpu_cluster_ok: When `False`, `TPUClusterResolver` raises `ValueError`.
        plugin_raises: When `True`, `register_filesystem_plugin` raises `RuntimeError`.
        profiler_mode: `"ok"`, `"raises"`, or `"none"`.
        logical_tpu_count: Optional explicit count of logical TPU devices returned by
            `tf.config.list_logical_devices("TPU")`.

    Returns:
        Synthetic `tensorflow` `ModuleType`.
    """
    tf_mod = _SyntheticModule("tensorflow")
    tf_mod.__version__ = "2.22.0"
    tf_mod.bfloat16 = np.float32
    tf_mod.float32 = np.float32
    tf_mod.int32 = np.int32

    class _ScopeCtx:
        """No-op `strategy.scope()` context manager."""

        def __enter__(self) -> _ScopeCtx:
            """Enters strategy scope.

            Returns:
                `self`.
            """
            return self

        def __exit__(self, exc_t: object, exc_v: object, exc_tb: object) -> None:
            """Exits strategy scope.

            Args:
                exc_t: Exception type.
                exc_v: Exception value.
                exc_tb: Traceback.
            """
            _ = (exc_t, exc_v, exc_tb)

    class _FakeStrategy:
        """Minimal `TPUStrategy` / default strategy stand-in."""

        def __init__(self, replicas: int) -> None:
            """Initializes strategy with `replicas`.

            Args:
                replicas: Number of synchronous replicas.
            """
            self.num_replicas_in_sync = replicas

        def scope(self) -> _ScopeCtx:
            """Returns a context manager for variable creation.

            Returns:
                `_ScopeCtx` instance.
            """
            return _ScopeCtx()

        def run(
            self,
            fn: Callable[..., _FakeTfTensor],
            *,
            args: tuple[object, ...] = (),
        ) -> _FakeTfTensor:
            """Executes `fn` (with optional distributed `args`) and scales result by replica count.

            Args:
                fn: Per-replica step callable.
                args: Optional tuple of per-replica distributed tensor lists.

            Returns:
                Per-replica output tensor.
            """
            if args:
                rep_losses = [
                    fn(*(cast(Sequence[object], dist_val)[r] for dist_val in args))
                    for r in range(self.num_replicas_in_sync)
                ]
                acc = rep_losses[0]
                for item in rep_losses[1:]:
                    acc = acc + item
                return acc
            return fn() * float(self.num_replicas_in_sync)

        def reduce(self, op: object, val: _FakeTfTensor, *, axis: object = None) -> _FakeTfTensor:
            """Reduces `val` across replicas.

            Args:
                op: `ReduceOp` enum member.
                val: Per-replica value.
                axis: Optional reduction axis.

            Returns:
                Reduced `_FakeTfTensor`.
            """
            _ = (op, axis)
            return val

    class _FakeShardedStrategy(_FakeStrategy):
        """`TPUStrategy` stand-in exposing `experimental_distribute_values_from_function`."""

        def experimental_distribute_values_from_function(
            self,
            value_fn: Callable[[SimpleNamespace], object],
        ) -> list[object]:
            """Materializes per-replica tensor values across `num_replicas_in_sync`.

            Args:
                value_fn: Callable accepting a replica context with `replica_id_in_sync_group`.

            Returns:
                List of per-replica values.
            """
            return [
                value_fn(SimpleNamespace(replica_id_in_sync_group=r))
                for r in range(self.num_replicas_in_sync)
            ]

    def _resolver(tpu: str = "local") -> object:
        """Simulates `TPUClusterResolver(tpu="local")`.

        Args:
            tpu: TPU cluster address.

        Returns:
            Opaque resolver handle.

        Raises:
            ValueError: When `tpu_cluster_ok` is `False`.
        """
        if not tpu_cluster_ok:
            raise ValueError(f"No TPU cluster at {tpu}")
        return SimpleNamespace(tpu=tpu)

    def _reg_plugin(path: str) -> None:
        """Simulates `tf.experimental.register_filesystem_plugin`.

        Args:
            path: Shared library path.

        Raises:
            RuntimeError: When `plugin_raises` is `True`.
        """
        if plugin_raises:
            raise RuntimeError(f"Plugin already registered: {path}")

    class _FakeTape:
        """Minimal `tf.GradientTape` stand-in."""

        def __enter__(self) -> _FakeTape:
            """Enters gradient tape context.

            Returns:
                `self`.
            """
            return self

        def __exit__(self, exc_t: object, exc_v: object, exc_tb: object) -> None:
            """Exits gradient tape context.

            Args:
                exc_t: Exception type.
                exc_v: Exception value.
                exc_tb: Traceback.
            """
            _ = (exc_t, exc_v, exc_tb)

        def gradient(
            self,
            loss: _FakeTfTensor,
            variables: Sequence[_FakeTfTensor],
        ) -> list[_FakeTfTensor]:
            """Produces contracting gradients aligned with each variable's current weights.

            Args:
                loss: Scalar loss tensor.
                variables: Sequence of trainable variables.

            Returns:
                List of gradient tensors.
            """
            _ = loss
            return [_FakeTfTensor(np.asarray(v.arr * 0.05, dtype=np.float32)) for v in variables]

    class _FakeAdamW:
        """Minimal `tf.keras.optimizers.AdamW` stand-in."""

        def __init__(self, *, learning_rate: float) -> None:
            """Stores `learning_rate`.

            Args:
                learning_rate: Scalar step size.
            """
            self.lr = np.float32(learning_rate)

        def apply_gradients(
            self,
            grads_and_vars: Sequence[tuple[_FakeTfTensor, _FakeTfTensor]],
        ) -> None:
            """Applies a gradient descent step in-place.

            Args:
                grads_and_vars: Sequence of `(grad, var)` pairs.
            """
            for grad, var in grads_and_vars:
                var.arr = np.asarray(var.arr - self.lr * grad.arr, dtype=np.float32)

    def _tf_func(
        *, jit_compile: bool = False
    ) -> Callable[[Callable[[], object]], Callable[[], object]]:
        """Decorator simulating `@tf.function(jit_compile=...)`.

        Args:
            jit_compile: Whether XLA JIT compilation is requested.

        Returns:
            Identity decorator.
        """
        _ = jit_compile
        return lambda fn: fn

    dlpack_ns = SimpleNamespace(
        from_dlpack=lambda cap: libtpu.from_dlpack(cap),
        to_dlpack=lambda buf: buf.__dlpack__(),
    )
    exp_ns = (
        SimpleNamespace(register_filesystem_plugin=_reg_plugin, dlpack=dlpack_ns)
        if tpu_cluster_ok or plugin_raises
        else SimpleNamespace(dlpack=dlpack_ns)
    )
    tf_mod.experimental = exp_ns
    resolved_tpus = (
        [f"/device:TPU:{idx}" for idx in range(logical_tpu_count)]
        if logical_tpu_count is not None
        else (["TPU:0"] if tpu_cluster_ok else [])
    )
    tf_mod.distribute = SimpleNamespace(
        cluster_resolver=SimpleNamespace(TPUClusterResolver=_resolver),
        TPUStrategy=lambda _r: _FakeShardedStrategy(2),
        MirroredStrategy=lambda devices=None: _FakeStrategy(len(devices or [1])),
        get_strategy=lambda: _FakeStrategy(1),
        ReduceOp=SimpleNamespace(SUM="SUM"),
    )
    tf_mod.config = SimpleNamespace(
        experimental_connect_to_cluster=lambda _r: None,
        list_logical_devices=lambda _k: list(resolved_tpus),
    )
    tf_mod.tpu = SimpleNamespace(
        experimental=SimpleNamespace(initialize_tpu_system=lambda _r: None)
    )
    tf_mod.Variable = lambda arr, dtype=np.float32: _FakeTfTensor(np.asarray(arr, dtype=dtype))
    tf_mod.constant = lambda arr, dtype=np.float32: _FakeTfTensor(np.asarray(arr, dtype=dtype))
    tf_mod.cast = lambda x, dtype: _FakeTfTensor(
        np.asarray(x.arr if isinstance(x, _FakeTfTensor) else x, dtype=np.int32)
        if dtype is np.int32
        else np.asarray(x.arr if isinstance(x, _FakeTfTensor) else x, dtype=np.float32)
    )
    tf_mod.gather = lambda params, ids: _FakeTfTensor(
        np.asarray(params.arr[ids.arr], dtype=np.float32)
    )
    tf_mod.linalg = SimpleNamespace(
        matmul=lambda a, b: _FakeTfTensor(np.asarray(a.arr @ b.arr, dtype=np.float32))
    )
    tf_mod.nn = SimpleNamespace(
        relu=lambda a: _FakeTfTensor(
            np.asarray(np.maximum(a.arr, np.float32(0.0)), dtype=np.float32)
        )
    )
    tf_mod.reduce_mean = lambda a: _FakeTfTensor(np.asarray(np.mean(a.arr), dtype=np.float32))
    tf_mod.GradientTape = _FakeTape
    tf_mod.keras = SimpleNamespace(optimizers=SimpleNamespace(AdamW=_FakeAdamW))
    tf_mod.function = _tf_func

    if profiler_mode == "ok":
        prof_exp: object | None = SimpleNamespace(start=lambda _d: None, stop=lambda: None)
    elif profiler_mode == "raises":

        def _bad_start(_d: str) -> None:
            """Simulates an already-running profiler error.

            Args:
                _d: Trace directory.

            Raises:
                RuntimeError: Always raised to test profiler fallback branch.
            """
            raise RuntimeError("profiler busy")

        prof_exp = SimpleNamespace(start=_bad_start, stop=lambda: None)
    else:
        prof_exp = None
    tf_mod.profiler = SimpleNamespace(experimental=prof_exp)
    return tf_mod


class _FakeTorchTensor:
    """Lightweight NumPy-backed tensor emulating PyTorch + TorchTPU eager/autograd APIs."""

    def __init__(
        self,
        arr: npt.NDArray[np.float32],
        *,
        device: str = "cpu",
        requires_grad: bool = False,
        grad_sink: list[_FakeTorchTensor] | None = None,
    ) -> None:
        """Initializes a synthetic PyTorch tensor.

        Args:
            arr: Backing `float32` NumPy array.
            device: Device string (`"cpu"`, `"tpu:0"`, `"tpu:1"`).
            requires_grad: Whether autograd tracking is enabled.
            grad_sink: Optional list tracking leaf tensors for `.backward()`.
        """
        self.arr = arr
        self.shape = tuple(int(d) for d in arr.shape)
        self.dtype = arr.dtype
        self.device = device
        self.requires_grad = requires_grad
        self.grad: _FakeTorchTensor | None = None
        self._leaves: list[_FakeTorchTensor] = (
            list(grad_sink) if grad_sink is not None else ([self] if requires_grad else [])
        )

    def _wrap(
        self, out_arr: npt.NDArray[np.float32], *others: _FakeTorchTensor
    ) -> _FakeTorchTensor:
        """Creates a derived tensor propagating tracked autograd leaves.

        Args:
            out_arr: Computed NumPy array.
            *others: Additional operand tensors contributing leaves.

        Returns:
            New `_FakeTorchTensor`.
        """
        leaves = list(self._leaves)
        for other in others:
            for leaf in other._leaves:
                if all(leaf is not existing for existing in leaves):
                    leaves.append(leaf)
        return _FakeTorchTensor(
            np.asarray(out_arr, dtype=np.float32),
            device=self.device,
            requires_grad=bool(leaves),
            grad_sink=leaves,
        )

    def reshape(self, shape: tuple[int, ...]) -> _FakeTorchTensor:
        """Reshapes tensor to `shape`.

        Args:
            shape: Target dimensions.

        Returns:
            Reshaped `_FakeTorchTensor`.
        """
        return self._wrap(self.arr.reshape(shape))

    def t(self) -> _FakeTorchTensor:
        """Returns 2D transpose view.

        Returns:
            Transposed `_FakeTorchTensor`.
        """
        return self._wrap(self.arr.T)

    def __getitem__(self, item: slice | int | tuple[slice | int, ...]) -> _FakeTorchTensor:
        """Slices tensor with NumPy indexing.

        Args:
            item: Slice specification.

        Returns:
            Sliced `_FakeTorchTensor`.
        """
        return self._wrap(np.asarray(self.arr[item], dtype=np.float32))

    def contiguous(self) -> _FakeTorchTensor:
        """Returns a contiguous copy.

        Returns:
            Contiguous `_FakeTorchTensor`.
        """
        return self._wrap(np.ascontiguousarray(self.arr))

    def to(self, target: object) -> _FakeTorchTensor:
        """Moves or casts tensor to `target` device or dtype.

        Args:
            target: Device string or NumPy dtype.

        Returns:
            Converted `_FakeTorchTensor`.
        """
        if isinstance(target, str):
            return _FakeTorchTensor(
                np.ascontiguousarray(self.arr),
                device=target,
                requires_grad=self.requires_grad,
                grad_sink=self._leaves,
            )
        return self._wrap(self.arr.astype(np.float32))

    def cpu(self) -> _FakeTorchTensor:
        """Transfers tensor to CPU.

        Returns:
            CPU `_FakeTorchTensor`.
        """
        return self.to("cpu")

    def detach(self) -> _FakeTorchTensor:
        """Detaches tensor from autograd tracking.

        Returns:
            Detached `_FakeTorchTensor`.
        """
        return _FakeTorchTensor(self.arr.copy(), device=self.device, requires_grad=False)

    def numpy(self) -> npt.NDArray[np.float32]:
        """Returns backing NumPy array.

        Returns:
            `float32` NumPy ndarray.
        """
        return self.arr

    def item(self) -> float:
        """Extracts scalar Python `float`.

        Returns:
            Scalar `float`.
        """
        return float(self.arr.reshape(-1)[0])

    def pow(self, exponent: float) -> _FakeTorchTensor:
        """Elementwise power.

        Args:
            exponent: Scalar exponent.

        Returns:
            Powered `_FakeTorchTensor`.
        """
        return self._wrap(np.power(self.arr, np.float32(exponent)))

    def mean(self, *, dim: int | None = None, keepdim: bool = False) -> _FakeTorchTensor:
        """Computes mean reduction.

        Args:
            dim: Optional axis to reduce.
            keepdim: Whether to retain reduced dimensions.

        Returns:
            Mean `_FakeTorchTensor`.
        """
        red = np.mean(self.arr, axis=dim, keepdims=True) if keepdim else np.mean(self.arr, axis=dim)
        return self._wrap(np.asarray(red, dtype=np.float32))

    def sum(self, *, dim: int | None = None, keepdim: bool = False) -> _FakeTorchTensor:
        """Computes sum reduction over all elements or along `dim`.

        Args:
            dim: Optional reduction axis.
            keepdim: Whether to retain reduced dimensions.

        Returns:
            Sum `_FakeTorchTensor`.
        """
        red = np.sum(self.arr, axis=dim, keepdims=True) if keepdim else np.sum(self.arr, axis=dim)
        return self._wrap(np.asarray(red, dtype=np.float32))

    def unsqueeze(self, axis: int) -> _FakeTorchTensor:
        """Inserts a size-1 axis at `axis`.

        Args:
            axis: Axis position.

        Returns:
            Expanded `_FakeTorchTensor`.
        """
        return self._wrap(np.expand_dims(self.arr, axis=axis))

    def squeeze(self, axis: int) -> _FakeTorchTensor:
        """Removes a size-1 axis at `axis`.

        Args:
            axis: Axis position.

        Returns:
            Squeezed `_FakeTorchTensor`.
        """
        return self._wrap(np.squeeze(self.arr, axis=axis))

    def backward(self) -> None:
        """Populates deterministic contracting gradients on all tracked leaves."""
        for leaf in self._leaves:
            leaf.grad = _FakeTorchTensor(
                np.asarray(leaf.arr * 0.05, dtype=np.float32),
                device=leaf.device,
            )

    def __add__(self, other: _FakeTorchTensor | float) -> _FakeTorchTensor:
        """Elementwise addition.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Sum `_FakeTorchTensor`.
        """
        if isinstance(other, _FakeTorchTensor):
            return self._wrap(self.arr + other.arr, other)
        return self._wrap(self.arr + np.float32(other))

    def __sub__(self, other: _FakeTorchTensor | float) -> _FakeTorchTensor:
        """Elementwise subtraction.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Difference `_FakeTorchTensor`.
        """
        if isinstance(other, _FakeTorchTensor):
            return self._wrap(self.arr - other.arr, other)
        return self._wrap(self.arr - np.float32(other))

    def __mul__(self, other: _FakeTorchTensor | float) -> _FakeTorchTensor:
        """Elementwise multiplication.

        Args:
            other: Tensor or scalar operand.

        Returns:
            Product `_FakeTorchTensor`.
        """
        if isinstance(other, _FakeTorchTensor):
            return self._wrap(self.arr * other.arr, other)
        return self._wrap(self.arr * np.float32(other))

    def __rmul__(self, other: float) -> _FakeTorchTensor:
        """Reverse scalar-tensor multiplication.

        Args:
            other: Scalar left-hand factor.

        Returns:
            Product `_FakeTorchTensor`.
        """
        return self._wrap(np.float32(other) * self.arr)


def _build_fake_torch_and_torchtpu_modules() -> tuple[ModuleType, ModuleType]:
    """Constructs synthetic `torch` (`2.15.0`) and `torch_tpu` (`0.3.0`) modules.

    Returns:
        Tuple `(torch_mod, torch_tpu_mod)` exercising `LiveTorchTpuBackend`.
    """
    torch_mod = _SyntheticModule("torch")
    torch_tpu_mod = _SyntheticModule("torch_tpu")
    torch_mod.__version__ = "2.15.0"
    torch_tpu_mod.__version__ = "0.3.0"
    torch_mod.bfloat16 = np.float32
    torch_mod.float32 = np.float32
    torch_mod.accelerator = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    torch_mod.device = lambda name: str(name)
    torch_mod.randn = lambda shape, device="cpu", dtype=np.float32: _FakeTorchTensor(
        np.zeros(shape, dtype=dtype).astype(np.float32), device=str(device)
    )
    torch_mod.arange = lambda start, end, dtype=np.float32: _FakeTorchTensor(
        np.arange(start, end, dtype=dtype).astype(np.float32)
    )
    torch_mod.ones = lambda shape, dtype=np.float32, device="cpu": _FakeTorchTensor(
        np.ones(shape, dtype=dtype).astype(np.float32), device=str(device)
    )
    torch_mod.zeros = lambda shape, dtype=np.float32, device="cpu": _FakeTorchTensor(
        np.zeros(shape, dtype=dtype).astype(np.float32), device=str(device)
    )
    torch_mod.empty = lambda shape, dtype=np.float32, device="cpu", requires_grad=False: (
        _FakeTorchTensor(
            np.zeros(shape, dtype=dtype).astype(np.float32),
            device=str(device),
            requires_grad=bool(requires_grad),
        )
    )
    torch_mod.tensor = lambda data, dtype=np.float32, device="cpu", requires_grad=False: (
        _FakeTorchTensor(
            np.asarray(data, dtype=dtype).copy(),
            device=str(device),
            requires_grad=bool(requires_grad),
        )
    )
    torch_mod.rsqrt = lambda t: t._wrap(np.float32(1.0) / np.sqrt(t.arr))
    torch_mod.matmul = lambda a, b: a._wrap(np.asarray(a.arr @ b.arr, dtype=np.float32), b)

    def _sdpa(q: _FakeTorchTensor, k: _FakeTorchTensor, v: _FakeTorchTensor) -> _FakeTorchTensor:
        """Computes 3D `(1, B, D)` scaled dot-product attention in NumPy.

        Args:
            q: Query tensor `(1, B, D)`.
            k: Key tensor `(1, B, D)`.
            v: Value tensor `(1, B, D)`.

        Returns:
            Attention output `_FakeTorchTensor` `(1, B, D)`.
        """
        scale = 1.0 / math.sqrt(float(q.arr.shape[-1]))
        scores = np.matmul(q.arr, np.swapaxes(k.arr, -1, -2)) * np.float32(scale)
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        return q._wrap(np.matmul(probs, v.arr), k, v)

    class _FakeTorchAdamW:
        """Minimal `torch.optim.AdamW` stand-in."""

        def __init__(self, params: Sequence[_FakeTorchTensor], *, lr: float) -> None:
            """Stores trainable parameters and learning rate.

            Args:
                params: Sequence of parameter tensors.
                lr: Scalar learning rate.
            """
            self._params = list(params)
            self._lr = np.float32(lr)

        def zero_grad(self) -> None:
            """Clears parameter gradients."""
            for p in self._params:
                p.grad = None

        def step(self) -> None:
            """Updates parameters in-place along `.grad`."""
            for p in self._params:
                if p.grad is not None:
                    p.arr = np.asarray(p.arr - self._lr * p.grad.arr, dtype=np.float32)

    def _to_dlpack(tensor: _FakeTorchTensor) -> PyCapsule:
        """Exports `tensor` as a `"dltensor"` `PyCapsule` via NumPy `__dlpack__()`.

        Args:
            tensor: Source `_FakeTorchTensor`.

        Returns:
            `"dltensor"` `PyCapsule`.
        """
        raw_cap: object = np.ascontiguousarray(tensor.arr).__dlpack__()
        return cast(PyCapsule, raw_cap)

    def _from_dlpack_cap(cap: PyCapsule) -> _FakeTorchTensor:
        """Imports a `"dltensor"` `PyCapsule` back into `_FakeTorchTensor` via `libtpu._C`.

        Args:
            cap: DLPack capsule.

        Returns:
            Imported `_FakeTorchTensor`.
        """
        info = cast(
            tuple[bytes, Sequence[int], int, int, int, int, int],
            libtpu.call_native_c("consume_dlpack", cap),
        )
        raw_bytes, shape_list, _code, _bits, _lanes, _dev_type, _dev_id = info
        arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(tuple(shape_list)).copy()
        return _FakeTorchTensor(arr)

    def _softmax(t: _FakeTorchTensor, *, dim: int = -1) -> _FakeTorchTensor:
        """Computes numerically stabilized softmax along `dim`.

        Args:
            t: Input `_FakeTorchTensor`.
            dim: Softmax reduction axis.

        Returns:
            Normalized probability `_FakeTorchTensor`.
        """
        shifted = np.exp(t.arr - np.max(t.arr, axis=dim, keepdims=True))
        return t._wrap(
            np.asarray(shifted / np.sum(shifted, axis=dim, keepdims=True), dtype=np.float32)
        )

    torch_mod.nn = SimpleNamespace(
        Parameter=lambda t: _FakeTorchTensor(t.arr.copy(), device=t.device, requires_grad=True),
        functional=SimpleNamespace(scaled_dot_product_attention=_sdpa, softmax=_softmax),
    )
    torch_mod.optim = SimpleNamespace(AdamW=_FakeTorchAdamW)
    torch_mod.compile = lambda fn, **_kwargs: fn
    torch_mod.from_dlpack = lambda arr: _FakeTorchTensor(np.asarray(arr, dtype=np.float32))
    torch_mod.utils = SimpleNamespace(
        dlpack=SimpleNamespace(to_dlpack=_to_dlpack, from_dlpack=_from_dlpack_cap)
    )
    return (torch_mod, torch_tpu_mod)


def test_examples_shared_config_metrics_maps_and_cli_helpers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercises all validation, serialization, `/proc/self/maps`, and CLI branches.

    Args:
        tmp_path: Pytest temporary directory fixture.
        capsys: Pytest stdout/stderr capture fixture.
    """
    with pytest.raises(ValueError, match="steps"):
        validate_run_config(ExampleRunConfig(steps=0))
    with pytest.raises(ValueError, match="batch_size"):
        validate_run_config(ExampleRunConfig(batch_size=0))
    with pytest.raises(ValueError, match="hidden_dim"):
        validate_run_config(ExampleRunConfig(hidden_dim=3))
    with pytest.raises(ValueError, match="learning_rate"):
        validate_run_config(ExampleRunConfig(learning_rate=0.0))
    with pytest.raises(ValueError, match="step_durations_ms"):
        compute_step_timings_ms([])

    assert compute_step_timings_ms([12.5]) == (12.5, 12.5)
    assert compute_step_timings_ms([20.0, 4.0, 6.0]) == (20.0, 5.0)

    missing_maps = tmp_path / "no_such_maps"
    assert inspect_loaded_libtpu_in_maps(maps_path=missing_maps) == "unavailable"

    unmapped_file = tmp_path / "maps_without_tpu"
    unmapped_file.write_text(
        "7f00-7f10 r-xp 0000 00:00 0\n"
        "7f10-7f20 r-xp 0000 08:01 12 /usr/lib/libc.so.6\n"
        "7f20-7f30 r--p 0000 08:01 13 /opt/libtpu_readme.txt\n",
        encoding="utf-8",
    )
    assert inspect_loaded_libtpu_in_maps(maps_path=unmapped_file) == "unmapped"

    mapped_file = tmp_path / "maps_with_tpu"
    mapped_file.write_text(
        "7f10-7f20 r-xp 0000 08:01 99 /opt/libtpu/libtpu.so\n",
        encoding="utf-8",
    )
    assert inspect_loaded_libtpu_in_maps(maps_path=mapped_file) == "/opt/libtpu/libtpu.so"

    base_metrics = ExampleRunMetrics(
        framework="jax",
        framework_version="0.12.1",
        backend_mode="live",
        libtpu_version="0.0.54",
        libtpu_library_path="/opt/libtpu/libtpu.so",
        loaded_maps_library="/opt/libtpu/libtpu.so",
        device_count=4,
        device_kind="TPU v5 lite",
        loss_history=(1.0, 0.5),
        max_abs_diff_vs_ref=1e-4,
        cold_compile_ms=10.0,
        warm_step_median_ms=2.0,
        telemetry_snapshot={"chip_count": "4"},
        extra_checks={"ok": True},
    )
    assert base_metrics.all_checks_passed()
    assert emit_example_result(base_metrics, emit_json=False) == 0
    assert "[jax]" in capsys.readouterr().out
    assert emit_example_result(base_metrics, emit_json=True) == 0
    parsed_json = json.loads(capsys.readouterr().out)
    assert parsed_json["all_checks_passed"] is True

    empty_loss = ExampleRunMetrics(**{**base_metrics.__dict__, "loss_history": ()})
    assert not empty_loss.all_checks_passed()
    nan_loss = ExampleRunMetrics(**{**base_metrics.__dict__, "loss_history": (float("nan"),)})
    assert not nan_loss.all_checks_passed()
    nan_diff = ExampleRunMetrics(**{**base_metrics.__dict__, "max_abs_diff_vs_ref": float("inf")})
    assert not nan_diff.all_checks_passed()
    failed_chk = ExampleRunMetrics(**{**base_metrics.__dict__, "extra_checks": {"ok": False}})
    assert emit_example_result(failed_chk, emit_json=False) == 1
    _ = capsys.readouterr()

    cfg, want_json = parse_example_cli_args(
        ["--steps", "2", "--hidden-dim", "8", "--fallback-only", "--no-configure-env", "--json"]
    )
    assert cfg.steps == 2
    assert cfg.hidden_dim == 8
    assert not cfg.prefer_live_framework
    assert not cfg.configure_env
    assert want_json is True
    assert "ExampleRunConfig" in ex_pkg.__all__


def test_jax_tpu_showcase_fallback_live_and_cli_entrypoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests `jax_tpu_showcase` across PJRT fallback, live JAX adapter, and CLI `__main__`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    # 1. Offline PJRT fallback (`steps=3` with default trace_dir, plus `steps=1` explicit trace_dir)
    fb_backend = jax_tpu_showcase.resolve_jax_backend(prefer_live=False)
    assert isinstance(fb_backend, jax_tpu_showcase.NativePjrtJaxBackend)

    def _missing_importer(name: str) -> ModuleType:
        """Simulates missing `jax` installation.

        Args:
            name: Module name.

        Raises:
            ImportError: Always raised.
        """
        raise ImportError(name)

    assert isinstance(
        jax_tpu_showcase.resolve_jax_backend(prefer_live=True, importer=_missing_importer),
        jax_tpu_showcase.NativePjrtJaxBackend,
    )

    m_fb = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(steps=3, batch_size=4, hidden_dim=8, prefer_live_framework=False)
    )
    assert m_fb.all_checks_passed()
    assert m_fb.backend_mode == "libtpu_pjrt_fallback"

    explicit_trace = tmp_path / "jax_trace_explicit"
    m_one = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(
            steps=1,
            batch_size=4,
            hidden_dim=8,
            prefer_live_framework=False,
            configure_env=False,
            trace_dir=explicit_trace,
        ),
        backend=fb_backend,
    )
    assert m_one.all_checks_passed()

    # 2. Live JAX backend adapter (top-level `shard_map` + `jax.experimental.shard_map` fallback)
    jax_mod, smap_mod, pallas_mod = _build_fake_jax_modules(
        raise_on_tpu_query=False,
        num_devices=2,
        expose_top_shard_map=True,
    )
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas", pallas_mod)
    monkeypatch.setitem(sys.modules, "jax.experimental.shard_map", smap_mod)
    live_backend = jax_tpu_showcase.resolve_jax_backend(
        prefer_live=True,
        importer=lambda _name: jax_mod,
    )
    m_live = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8),
        backend=live_backend,
    )
    assert m_live.all_checks_passed()
    assert m_live.backend_mode == "live"

    jax_mod_alt, _, _ = _build_fake_jax_modules(
        raise_on_tpu_query=True,
        num_devices=3,
        expose_top_shard_map=False,
    )
    jax_mod_alt.__dict__["jit"] = lambda fn, **_kw: fn
    lax_alt = cast(SimpleNamespace, jax_mod_alt.__dict__["lax"])
    lax_alt.logistic = lambda x: np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
    m_live_alt = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=136, configure_env=False),
        backend=jax_tpu_showcase.LiveJaxBackend(jax_mod_alt),
    )
    assert m_live_alt.all_checks_passed()
    m_live_large_no_kw = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=136, configure_env=False),
        backend=live_backend,
    )
    assert m_live_large_no_kw.all_checks_passed()

    # Megatron-TP weight sharding branch (`hidden_dim >= 512`, `NamedSharding` + `device_put`)
    jax_tp_mod, _, _ = _build_fake_jax_modules(
        raise_on_tpu_query=False,
        num_devices=2,
        expose_top_shard_map=True,
    )
    tp_sharding_ns = cast(SimpleNamespace, jax_tp_mod.__dict__["sharding"])
    tp_sharding_ns.NamedSharding = lambda mesh, spec: SimpleNamespace(mesh=mesh, spec=spec)
    jax_tp_mod.__dict__["device_put"] = lambda arr, _sh: arr

    def _jit_with_lower(fn: Callable[..., object], **_kw: object) -> object:
        """Wraps `fn` in a synthetic `jax.jit` handle exposing `.lower(...).compile()`.

        Args:
            fn: Target Python callable.
            **_kw: Ignored `jax.jit` keyword options.

        Returns:
            Callable wrapper object with a `.lower` method.
        """

        class _JitStagesHandle:
            """Synthetic `jax.jit` callable with `.lower()` compilation stage."""

            def __call__(self, *a: object, **k: object) -> object:
                """Executes `fn` directly.

                Args:
                    *a: Positional arguments.
                    **k: Keyword arguments.

                Returns:
                    Result of `fn(*a, **k)`.
                """
                return fn(*a, **k)

            def lower(self, *_a: object, **_k: object) -> object:
                """Returns a synthetic lowered stage exposing `.compile()`.

                Args:
                    *_a: Traced positional example arguments.
                    **_k: Traced keyword example arguments.

                Returns:
                    Namespace with `.compile()` returning `fn`.
                """
                return SimpleNamespace(compile=lambda: fn)

        return _JitStagesHandle()

    jax_tp_mod.__dict__["jit"] = _jit_with_lower
    tp_lax_ns = cast(SimpleNamespace, jax_tp_mod.__dict__["lax"])
    tp_lax_ns.psum = lambda x, _axis: np.asarray(x, dtype=np.float32)
    m_live_tp = jax_tpu_showcase.run_jax_tpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=512, configure_env=False),
        backend=jax_tpu_showcase.LiveJaxBackend(jax_tp_mod),
    )
    assert m_live_tp.all_checks_passed()

    # 3. CLI & `__main__` on both `libtpu.examples.jax_tpu_showcase` and `examples/`
    cli_args = [
        "--steps",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--fallback-only",
        "--json",
    ]
    assert cli_jax.main(cli_args) == 0
    for script_path in (Path(jax_tpu_showcase.__file__), Path(cli_jax.__file__)):
        monkeypatch.setattr(sys, "argv", [str(script_path), *cli_args])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0


def test_tensorflow_tpu_showcase_fallback_live_and_cli_entrypoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests `tensorflow_tpu_showcase` across fallback, `TPUStrategy`, XLA JIT, and `__main__`.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert isinstance(
        tensorflow_tpu_showcase.resolve_tensorflow_backend(prefer_live=False),
        tensorflow_tpu_showcase.NativePjrtTensorFlowBackend,
    )

    def _no_tf(name: str) -> ModuleType:
        """Raises `ImportError` for missing `tensorflow`.

        Args:
            name: Module name.

        Raises:
            ImportError: Always raised.
        """
        raise ImportError(name)

    fb_tf = tensorflow_tpu_showcase.resolve_tensorflow_backend(prefer_live=True, importer=_no_tf)
    m_fb = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(steps=3, batch_size=4, hidden_dim=8, prefer_live_framework=False)
    )
    assert m_fb.all_checks_passed()

    m_fb_1 = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(
            steps=1,
            batch_size=4,
            hidden_dim=8,
            prefer_live_framework=False,
            configure_env=False,
            trace_dir=tmp_path / "tf_trace",
        ),
        backend=fb_tf,
    )
    assert m_fb_1.all_checks_passed()

    # Live TF path A: `TPUStrategy` + working plugin + working profiler
    tf_tpu_mod = _build_fake_tensorflow_module(
        tpu_cluster_ok=True,
        plugin_raises=False,
        profiler_mode="ok",
    )
    live_tf = tensorflow_tpu_showcase.resolve_tensorflow_backend(
        prefer_live=True,
        importer=lambda _n: tf_tpu_mod,
    )
    m_tf_tpu = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8),
        backend=live_tf,
    )
    assert m_tf_tpu.all_checks_passed()
    assert m_tf_tpu.telemetry_snapshot["tf_strategy_mode"] == "tpu_strategy"

    # Live TF path B: `TPUClusterResolver` fails -> XLA JIT strategy, plugin raises, profiler raises
    tf_xla_mod = _build_fake_tensorflow_module(
        tpu_cluster_ok=False,
        plugin_raises=True,
        profiler_mode="raises",
    )
    m_tf_xla = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
        backend=tensorflow_tpu_showcase.LiveTensorFlowBackend(tf_xla_mod),
    )
    assert m_tf_xla.all_checks_passed()
    assert m_tf_xla.telemetry_snapshot["tf_strategy_mode"] == "xla_jit_strategy"

    # Live TF path C: `register_filesystem_plugin` absent & `profiler.experimental` is None
    tf_min_mod = _build_fake_tensorflow_module(
        tpu_cluster_ok=False,
        plugin_raises=False,
        profiler_mode="none",
    )
    m_tf_min = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
        backend=tensorflow_tpu_showcase.LiveTensorFlowBackend(tf_min_mod),
    )
    assert m_tf_min.all_checks_passed()

    cli_args = [
        "--steps",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--fallback-only",
        "--json",
    ]
    assert cli_tf.main(cli_args) == 0
    for script_path in (Path(tensorflow_tpu_showcase.__file__), Path(cli_tf.__file__)):
        monkeypatch.setattr(sys, "argv", [str(script_path), *cli_args])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0


def test_torchtpu_showcase_fallback_live_and_cli_entrypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests `torchtpu_showcase` across PJRT fallback, live TorchTPU adapter, and `__main__`.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    assert isinstance(
        torchtpu_showcase.resolve_torchtpu_backend(prefer_live=False),
        torchtpu_showcase.NativePjrtTorchTpuBackend,
    )

    def _no_torch(name: str) -> ModuleType:
        """Raises `ImportError` for missing `torch` / `torch_tpu`.

        Args:
            name: Module name.

        Raises:
            ImportError: Always raised.
        """
        raise ImportError(name)

    fb_torch = torchtpu_showcase.resolve_torchtpu_backend(prefer_live=True, importer=_no_torch)
    m_fb = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=3, batch_size=4, hidden_dim=8, prefer_live_framework=False)
    )
    assert m_fb.all_checks_passed()

    m_fb_1 = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(
            steps=1,
            batch_size=4,
            hidden_dim=8,
            prefer_live_framework=False,
            configure_env=False,
        ),
        backend=fb_torch,
    )
    assert m_fb_1.all_checks_passed()

    torch_mod, torch_tpu_mod = _build_fake_torch_and_torchtpu_modules()
    mods = {"torch": torch_mod, "torch_tpu": torch_tpu_mod}
    live_torch = torchtpu_showcase.resolve_torchtpu_backend(
        prefer_live=True,
        importer=lambda name: mods[name],
    )
    m_live = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8),
        backend=live_torch,
    )
    assert m_live.all_checks_passed()
    assert m_live.backend_mode == "live"

    class _CapturableTorchAdamW:
        """`torch.optim.AdamW` stand-in accepting `capturable` and `set_to_none`."""

        def __init__(
            self,
            params: Sequence[_FakeTorchTensor],
            *,
            lr: float,
            capturable: bool = False,
        ) -> None:
            """Stores trainable parameters and learning rate.

            Args:
                params: Sequence of parameter tensors.
                lr: Scalar learning rate.
                capturable: Graph-capture compatibility flag.
            """
            _ = capturable
            self._params = list(params)
            self._lr = np.float32(lr)

        def zero_grad(self, *, set_to_none: bool = False) -> None:
            """Clears parameter gradients.

            Args:
                set_to_none: Whether to reset `.grad` to `None`.
            """
            _ = set_to_none
            for p in self._params:
                p.grad = None

        def step(self) -> None:
            """Updates parameters in-place along `.grad`."""
            for p in self._params:
                if p.grad is not None:
                    p.arr = np.asarray(p.arr - self._lr * p.grad.arr, dtype=np.float32)

    torch_mod.__dict__["optim"] = SimpleNamespace(AdamW=_CapturableTorchAdamW)
    m_live_large = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=256),
        backend=live_torch,
    )
    assert m_live_large.all_checks_passed()

    # Exercise `torch.fx.symbolic_trace` + `torch._dynamo.lookup_backend` for `<= 128` and `> 128`
    torch_mod.__dict__["fx"] = SimpleNamespace(symbolic_trace=lambda fn: fn)
    torch_mod.__dict__["_dynamo"] = SimpleNamespace(lookup_backend=lambda _name: lambda gm, _ex: gm)
    m_fx_small = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
        backend=live_torch,
    )
    assert m_fx_small.all_checks_passed()
    m_fx_large = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=136, configure_env=False),
        backend=live_torch,
    )
    assert m_fx_large.all_checks_passed()
    # Also exercise `has_fx_backend` with non-capturable AdamW (`zero_grad()` `TypeError` fallback)
    fx_torch_nc, fx_tpu_nc = _build_fake_torch_and_torchtpu_modules()
    fx_torch_nc.__dict__["fx"] = SimpleNamespace(symbolic_trace=lambda fn: fn)
    fx_torch_nc.__dict__["_dynamo"] = SimpleNamespace(
        lookup_backend=lambda _name: lambda gm, _ex: gm
    )
    m_fx_nc = torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=1, batch_size=4, hidden_dim=4, configure_env=False),
        backend=torchtpu_showcase.LiveTorchTpuBackend(fx_torch_nc, fx_tpu_nc),
    )
    assert m_fx_nc.all_checks_passed()

    class _FakeTensorModeOk:
        """Stub `FakeTensorMode` context manager succeeding on `.from_tensor()`."""

        def __init__(self, *, allow_non_fake_inputs: bool = False) -> None:
            """Records `allow_non_fake_inputs`.

            Args:
                allow_non_fake_inputs: Flag mirroring PyTorch `FakeTensorMode`.
            """
            self.allow = allow_non_fake_inputs

        def __enter__(self) -> _FakeTensorModeOk:
            """Enters the synthetic `FakeTensorMode` context.

            Returns:
                Active `_FakeTensorModeOk` instance.
            """
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: object,
        ) -> None:
            """Exits the synthetic `FakeTensorMode` context.

            Args:
                exc_type: Optional exception class.
                exc_val: Optional exception instance.
                exc_tb: Optional traceback object.
            """
            _ = (exc_type, exc_val, exc_tb)

        def from_tensor(self, arg: object) -> object:
            """Returns `arg` unchanged as a synthetic fake tensor.

            Args:
                arg: Concrete tensor argument.

            Returns:
                Synthetic fake tensor stand-in.
            """
            return arg

    class _FakeTensorModeNoStorage(_FakeTensorModeOk):
        """Stub `FakeTensorMode` raising storage `RuntimeError` on `.from_tensor()`."""

        def from_tensor(self, arg: object) -> object:
            """Simulates storage-less `PrivateUse1` tensor `from_tensor` failure.

            Args:
                arg: Concrete tensor argument.

            Raises:
                RuntimeError: Always raised to trigger `"meta"`-backed `FakeTensor` construction.
            """
            _ = arg
            raise RuntimeError("Cannot access data pointer of Tensor that doesn't have storage")

    def _stub_fake_tensor_ctor(
        fake_mode: object,
        meta_tensor: object,
        target_device: object,
    ) -> object:
        """Stub `FakeTensor` constructor returning `meta_tensor` for meta fallback tests.

        Args:
            fake_mode: Active `FakeTensorMode` stand-in.
            meta_tensor: Meta-device tensor carrying shape/dtype metadata.
            target_device: Target TPU device descriptor.

        Returns:
            `meta_tensor` stand-in.
        """
        _ = (fake_mode, target_device)
        return meta_tensor

    class _StubFakeConverter:
        """Stub `FakeTensorConverter` providing `from_meta_and_device`."""

        def from_meta_and_device(
            self,
            fake_mode: object,
            meta_tensor: object,
            target_device: object,
        ) -> object:
            """Wraps `meta_tensor` for `target_device` without storage access.

            Args:
                fake_mode: Active `FakeTensorMode` stand-in.
                meta_tensor: Raw `"meta"` tensor stand-in.
                target_device: Target TPU device descriptor.

            Returns:
                `meta_tensor` stand-in.
            """
            _ = (fake_mode, target_device)
            return meta_tensor

    class _FakeTensorModeWithConverter(_FakeTensorModeNoStorage):
        """Stub `FakeTensorMode` exposing `fake_tensor_converter.from_meta_and_device`."""

        def __init__(
            self,
            *,
            allow_non_fake_inputs: bool = False,
            shape_env: object | None = None,
        ) -> None:
            """Records `allow_non_fake_inputs`, `shape_env`, and attaches `_StubFakeConverter`.

            Args:
                allow_non_fake_inputs: Flag mirroring PyTorch `FakeTensorMode`.
                shape_env: Optional symbolic `ShapeEnv` instance.
            """
            super().__init__(allow_non_fake_inputs=allow_non_fake_inputs)
            self.shape_env = shape_env
            self.fake_tensor_converter = _StubFakeConverter()

    class _FakeTensorModeErr:
        """Stub `FakeTensorMode` raising `RuntimeError` to exercise fallback branch."""

        def __init__(self, *, allow_non_fake_inputs: bool = False) -> None:
            """Raises `RuntimeError` during fake-mode construction.

            Args:
                allow_non_fake_inputs: Flag mirroring PyTorch `FakeTensorMode`.

            Raises:
                RuntimeError: Always raised.
            """
            _ = allow_non_fake_inputs
            raise RuntimeError("fake mode unsupported")

    fake_ft_mod = _SyntheticModule("torch._subclasses.fake_tensor")
    fake_ft_mod.FakeTensorMode = _FakeTensorModeOk
    fake_ft_mod.FakeTensor = _stub_fake_tensor_ctor
    fake_sym_mod = _SyntheticModule("torch.fx.experimental.symbolic_shapes")
    fake_sym_mod.ShapeEnv = object
    fake_sym_none_mod = _SyntheticModule("torch.fx.experimental.symbolic_shapes")
    fake_sym_none_mod.ShapeEnv = None
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch._subclasses.fake_tensor", fake_ft_mod)
        mp.setitem(sys.modules, "torch", torch_mod)
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()
        fake_ft_mod.FakeTensorMode = _FakeTensorModeNoStorage
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()
        fake_ft_mod.FakeTensorMode = _FakeTensorModeWithConverter
        mp.setattr(
            importlib,
            "import_module",
            lambda _name: fake_sym_mod,
        )
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()
        mp.setattr(
            importlib,
            "import_module",
            lambda _name: fake_sym_none_mod,
        )
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()

        # Direct test of `_compile_fx_graph_on_backend` retry inside `with fake_mode:`
        attempts = {"count": 0}

        def _flaky_backend(gm: object, args: object) -> object:
            """Fails on first call outside `with fake_mode:` and succeeds on context retry.

            Args:
                gm: Graph module stand-in.
                args: Argument list stand-in.

            Returns:
                `gm` stand-in on second call.

            Raises:
                RuntimeError: On first invocation.
            """
            _ = args
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("require active FakeTensorMode context")
            return gm

        from libtpu.examples import as_framework_handle

        compiled_retry = torchtpu_showcase._compile_fx_graph_on_backend(
            as_framework_handle(_flaky_backend),
            as_framework_handle(lambda: None),
            [],
        )
        assert callable(compiled_retry)
        assert attempts["count"] == 2

        fake_ft_mod.FakeTensorMode = _FakeTensorModeErr
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()
        mp.delitem(sys.modules, "torch._subclasses.fake_tensor", raising=False)
        fake_ft_mod.FakeTensorMode = _FakeTensorModeOk
        mp.setattr(
            importlib,
            "import_module",
            lambda name: fake_ft_mod if "fake_tensor" in name else fake_sym_none_mod,
        )
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()

        def _raise_import_err(name: str) -> ModuleType:
            """Raises `ImportError` for missing `fake_tensor` module tests.

            Args:
                name: Requested dotted module path.

            Raises:
                ImportError: Always raised.
            """
            raise ImportError(name)

        mp.delitem(sys.modules, "torch._subclasses.fake_tensor", raising=False)
        mp.setattr(
            importlib,
            "import_module",
            _raise_import_err,
        )
        assert torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=1, batch_size=4, hidden_dim=8, configure_env=False),
            backend=live_torch,
        ).all_checks_passed()

    assert torchtpu_showcase.run_torchtpu_showcase(
        ExampleRunConfig(steps=1, batch_size=2, hidden_dim=132, configure_env=False),
        backend=torchtpu_showcase.NativePjrtTorchTpuBackend(),
    ).all_checks_passed()

    cli_args = [
        "--steps",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--fallback-only",
        "--json",
    ]
    assert cli_torchtpu.main(cli_args) == 0
    for script_path in (Path(torchtpu_showcase.__file__), Path(cli_torchtpu.__file__)):
        monkeypatch.setattr(sys, "argv", [str(script_path), *cli_args])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0


def test_multi_framework_dlpack_interop_and_abi_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests `multi_framework_dlpack_interop` across offline, 3-framework relay, and ABI branches.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    # 1. ABI verifier edge branches: NULL GetPjrtApi() and extension chain missing `ext_type == 20`
    fake_null_cdll = SimpleNamespace(GetPjrtApi=lambda: 0)
    with monkeypatch.context() as mp:
        mp.setattr(ctypes, "CDLL", lambda _p: fake_null_cdll)
        assert multi_framework_dlpack_interop.verify_pjrt_v0119_and_abi_version_extension("x") == (
            False,
            0,
        )

    ext_node = multi_framework_dlpack_interop._PjrtExtensionBase(24, 5, 0, 0)
    hdr_no_abi = multi_framework_dlpack_interop._PjrtApiHeader(
        1144,
        ctypes.addressof(ext_node),
        24,
        0,
        0,
        119,
    )
    fake_no_abi_cdll = SimpleNamespace(GetPjrtApi=lambda: ctypes.addressof(hdr_no_abi))
    with monkeypatch.context() as mp:
        mp.setattr(ctypes, "CDLL", lambda _p: fake_no_abi_cdll)
        mp.setenv("LIBTPU_PJRT_API_MINOR_VERSION", "54")
        assert multi_framework_dlpack_interop.verify_pjrt_v0119_and_abi_version_extension("x") == (
            False,
            119,
        )

    # 2. Offline fallback (`prefer_live_framework=False`, `steps=1`, `configure_env=False`)
    m_off = multi_framework_dlpack_interop.run_multi_framework_interop_showcase(
        ExampleRunConfig(
            steps=1,
            batch_size=4,
            hidden_dim=8,
            prefer_live_framework=False,
            configure_env=False,
        )
    )
    assert m_off.all_checks_passed()
    assert m_off.backend_mode == "libtpu_pjrt_fallback"

    # 3. Full 4-way DLPack relay (`libtpu -> jax -> pytorch -> tensorflow`) + AOT serialize/reload
    jax_mod, _, _ = _build_fake_jax_modules()
    torch_mod, _ = _build_fake_torch_and_torchtpu_modules()
    tf_mod = _build_fake_tensorflow_module()
    relay_mods = {"jax": jax_mod, "torch": torch_mod, "tensorflow": tf_mod}
    m_all = multi_framework_dlpack_interop.run_multi_framework_interop_showcase(
        ExampleRunConfig(steps=3, batch_size=4, hidden_dim=8, prefer_live_framework=True),
        importer=lambda name: relay_mods[name],
    )
    assert m_all.all_checks_passed()
    assert m_all.telemetry_snapshot["dlpack_stages"] == "libtpu->jax->pytorch->tensorflow"

    cli_args = [
        "--steps",
        "1",
        "--batch-size",
        "4",
        "--hidden-dim",
        "8",
        "--fallback-only",
        "--json",
    ]
    assert cli_interop.main(cli_args) == 0
    for script_path in (
        Path(multi_framework_dlpack_interop.__file__),
        Path(cli_interop.__file__),
    ):
        monkeypatch.setattr(sys, "argv", [str(script_path), *cli_args])
        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script_path.resolve()), run_name="__main__")
        assert exc_info.value.code == 0


def test_official_binary_isolation_and_bar_vma_inspection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercises `is_libtpu_rs_binary`, `CONFLICT:` maps, BAR VMA counting, and official paths.

    Args:
        tmp_path: Pytest temporary directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
    """
    from libtpu.examples import (
        collect_sdk_telemetry_snapshot,
        inspect_accel_bar_vmas_in_maps,
        is_libtpu_rs_binary,
        probe_libtpu_sdk_api_ptr,
    )

    assert not is_libtpu_rs_binary(str(tmp_path / "missing_libtpu.so"))
    assert probe_libtpu_sdk_api_ptr(str(tmp_path / "missing_libtpu.so")) == 0
    assert inspect_accel_bar_vmas_in_maps(maps_path=tmp_path / "missing_maps") == {}

    conflict_maps = tmp_path / "conflict_maps"
    conflict_maps.write_text(
        "7f00-7f01 r--p 0000 00:00 0\n"
        "7f01-7f10 r-xp 0000 00:00 1 /opt/official/libtpu.so\n"
        "7f10-7f20 r-xp 0000 00:00 2 /opt/rs/libtpu.so\n"
        "7f20-7f30 rw-s 0000 00:00 3 /dev/accel0\n"
        "7f30-7f40 rw-s 0000 00:00 4 /dev/accel0\n"
        "7f40-7f50 rw-s 0000 00:00 5 /usr/lib/libc.so\n",
        encoding="utf-8",
    )
    assert inspect_loaded_libtpu_in_maps(maps_path=conflict_maps).startswith("CONFLICT:")
    assert inspect_accel_bar_vmas_in_maps(maps_path=conflict_maps) == {"accel0": 2}

    fake_official_file = tmp_path / "official_libtpu.so"
    fake_official_file.write_bytes(b"fake")

    def _fake_get_sdk_api() -> int:
        """Simulates official `GetLibtpuSdkApi()` returning a non-zero vtable address.

        Returns:
            Simulated vtable pointer integer.
        """
        return 0x12345678

    fake_official_cdll = SimpleNamespace(
        GetLibtpuSdkApi=_fake_get_sdk_api,
        TpuEmbeddingEngine_ExecutePartitioner=object(),
        TFNPD_InitPlugin=object(),
        TpuProfiler_Create=object(),
    )
    real_cdll = ctypes.CDLL

    def _dispatch_cdll(path: str | Path) -> object:
        """Routes `fake_official_file` to `fake_official_cdll` while keeping real `libtpu-rs`.

        Args:
            path: Target library path.

        Returns:
            `fake_official_cdll` or real `ctypes.CDLL`.
        """
        if str(path) == str(fake_official_file):
            return fake_official_cdll
        return real_cdll(str(path))

    with monkeypatch.context() as mp:
        mp.setenv("TPU_LIBRARY_PATH", str(fake_official_file))
        mp.setattr(ctypes, "CDLL", _dispatch_cdll)
        snap = collect_sdk_telemetry_snapshot(maps_path=conflict_maps)
        assert snap["binary_flavor"] == "official_libtpu"
        assert snap["sdk_api_ptr"] == "0x0000000012345678"
        assert snap["max_accel_bar_vmas"] == "2"

        tf_mod = _build_fake_tensorflow_module()
        m_tf = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
            ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
            backend=tensorflow_tpu_showcase.LiveTensorFlowBackend(tf_mod),
            maps_path=conflict_maps,
        )
        assert m_tf.all_checks_passed()

        torch_mod, torch_tpu_mod = _build_fake_torch_and_torchtpu_modules()
        m_pt = torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
            backend=torchtpu_showcase.LiveTorchTpuBackend(torch_mod, torch_tpu_mod),
            maps_path=conflict_maps,
        )
        assert m_pt.all_checks_passed()

        # Single-process `world_size=1` `torch_tpu` mode where `tpu:1` raises `RuntimeError`
        sp_torch_mod, sp_torch_tpu_mod = _build_fake_torch_and_torchtpu_modules()

        def _ones_single_addr(
            shape: tuple[int, ...],
            dtype: object = np.float32,
            device: object = "cpu",
        ) -> _FakeTorchTensor:
            """Raises `RuntimeError` for non-zero TPU device indices (`tpu:1+`).

            Args:
                shape: Target tensor shape.
                dtype: Element NumPy dtype.
                device: Target device string.

            Returns:
                Allocated `_FakeTorchTensor` on `tpu:0` or `cpu`.

            Raises:
                RuntimeError: When `device` targets `tpu:1` or higher.
            """
            if str(device) not in ("cpu", "tpu", "tpu:0"):
                raise RuntimeError("device index 1 is out of bounds of addressable devices 1")
            np_dt = np.dtype(np.float32) if dtype is not np.float64 else np.dtype(np.float64)
            return _FakeTorchTensor(
                np.ones(shape, dtype=np_dt).astype(np.float32), device=str(device)
            )

        sp_torch_mod.__dict__["ones"] = _ones_single_addr
        m_pt_sp = torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
            backend=torchtpu_showcase.LiveTorchTpuBackend(sp_torch_mod, sp_torch_tpu_mod),
            maps_path=conflict_maps,
        )
        assert m_pt_sp.all_checks_passed()

        class _StubVtableSession:
            """Stub `_SymmetricPjrtStepSession` for vtable-only official `libtpu.so` fallback."""

            def __init__(self, _lib_path: str, hidden_dim: int = 32) -> None:
                """Initializes stub session.

                Args:
                    _lib_path: Shared library path passed to the session constructor.
                    hidden_dim: Active dense hidden dimension scaling per-step PJRT tile launches.
                """
                _ = hidden_dim

            def open_and_compile(self) -> int:
                """Returns 4 simulated TPU devices.

                Returns:
                    Simulated device count (`4`).
                """
                return 4

            def execute_step(self) -> None:
                """Simulates one vtable PJRT execution step."""

            def close(self) -> None:
                """Closes stub session."""

        mp.setattr(tensorflow_tpu_showcase, "_SymmetricPjrtStepSession", _StubVtableSession)
        m_pt_vtable_only = torchtpu_showcase.run_torchtpu_showcase(
            ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
            backend=torchtpu_showcase.NativePjrtTorchTpuBackend(),
            maps_path=conflict_maps,
        )
        assert m_pt_vtable_only.all_checks_passed()
        assert m_pt_vtable_only.device_count == 4

    # 4-chip `NextPluggableDevice` (`4x TPU` / `MirroredStrategy` when `TPUClusterResolver` fails)
    tf_npd_4chip = _build_fake_tensorflow_module(tpu_cluster_ok=False, logical_tpu_count=4)
    m_tf_4chip = tensorflow_tpu_showcase.run_tensorflow_tpu_showcase(
        ExampleRunConfig(steps=2, batch_size=4, hidden_dim=8, configure_env=False),
        backend=tensorflow_tpu_showcase.LiveTensorFlowBackend(tf_npd_4chip),
    )
    assert m_tf_4chip.device_count == 4
    assert m_tf_4chip.telemetry_snapshot["tf_strategy_mode"] == "tfnpd_multi_chip_xla_jit"
    assert m_tf_4chip.all_checks_passed()


def test_symmetric_pjrt_step_session_all_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers every success, error-cleanup, and null-handle branch of `_SymmetricPjrtStepSession`.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    real_lib = ex_pkg.resolve_active_library_path()
    sess = tensorflow_tpu_showcase._SymmetricPjrtStepSession(real_lib)
    dev_count = sess.open_and_compile()
    assert dev_count >= 1
    sess.execute_step()
    sess.close()
    # Second execute_step/close exercises `_exec_ptr == 0` and `_client_ptr == 0` branches.
    sess.execute_step()
    sess.close()

    destroyed_errors: list[int] = []

    def _err_destroy(raw_args: int) -> None:
        """Records `PJRT_Error*` handle passed to `PJRT_Error_Destroy`.

        Args:
            raw_args: Address of `_PjrtHandleDestroyArgs`.
        """
        arg_obj = tensorflow_tpu_showcase._PjrtHandleDestroyArgs.from_address(raw_args)
        destroyed_errors.append(int(arg_obj.handle or 0))

    def _ok_noop(_raw_args: int) -> int:
        """Returns `NULL` (`PJRT_Error* == 0`) without mutating output fields.

        Args:
            _raw_args: Address of PJRT args struct.

        Returns:
            Zero (`OK`).
        """
        return 0

    def _fail_fn(_raw_args: int) -> int:
        """Returns a non-null synthetic `PJRT_Error*` pointer (`0xCAFE`).

        Args:
            _raw_args: Address of PJRT args struct.

        Returns:
            Non-zero synthetic error handle.
        """
        return 0xCAFE

    def _create_ok(raw_args: int) -> int:
        """Writes a non-zero synthetic `PJRT_Client*` handle (`0x1111`) and returns `OK`.

        Args:
            raw_args: Address of `_PjrtClientCreateArgs`.

        Returns:
            Zero (`OK`).
        """
        c_args = tensorflow_tpu_showcase._PjrtClientCreateArgs.from_address(raw_args)
        c_args.client = 0x1111
        return 0

    cb_err_destroy = tensorflow_tpu_showcase._PJRT_ERR_VOID_FN(_err_destroy)
    cb_ok_noop = tensorflow_tpu_showcase._PJRT_STEP_FN(_ok_noop)
    cb_fail_fn = tensorflow_tpu_showcase._PJRT_STEP_FN(_fail_fn)
    cb_create_ok = tensorflow_tpu_showcase._PJRT_STEP_FN(_create_ok)
    vtable = (ctypes.c_void_p * 145)()
    ok_addr = ctypes.cast(cb_ok_noop, ctypes.c_void_p).value or 0
    err_del_addr = ctypes.cast(cb_err_destroy, ctypes.c_void_p).value or 0
    fail_addr = ctypes.cast(cb_fail_fn, ctypes.c_void_p).value or 0
    create_ok_addr = ctypes.cast(cb_create_ok, ctypes.c_void_p).value or 0
    for idx in range(145):
        vtable[idx] = ok_addr
    vtable[0x028 // 8] = err_del_addr

    class _CallableGetApi:
        """Typed callable object mimicking a `ctypes` function pointer with `.restype`."""

        def __init__(self, addr: int) -> None:
            """Stores `addr` returned on invocation.

            Args:
                addr: Base address of `vtable`.
            """
            self.restype: object = None
            self._addr = addr

        def __call__(self) -> int:
            """Returns the synthetic `PJRT_Api*` address.

            Returns:
                Integer memory address of `vtable`.
            """
            return self._addr

    class _FakeCdll:
        """Synthetic `CDLL` stand-in exposing an in-memory `PJRT_Api` vtable."""

        def __init__(self, api_addr: int) -> None:
            """Initializes synthetic `GetPjrtApi` attribute.

            Args:
                api_addr: Base memory address of `vtable`.
            """
            self.GetPjrtApi = _CallableGetApi(api_addr)

    fake_cdll = _FakeCdll(ctypes.addressof(vtable))

    with monkeypatch.context() as mp:
        mp.setattr(ctypes, "CDLL", lambda _p: fake_cdll)
        # Branch 1: `PJRT_Client_Create` (`0x078`) fails -> destroys error and returns `1`.
        vtable[0x078 // 8] = fail_addr
        s_fail_create = tensorflow_tpu_showcase._SymmetricPjrtStepSession("synthetic.so")
        assert s_fail_create.open_and_compile() == 1
        assert 0xCAFE in destroyed_errors

        # Branch 2: `PJRT_Client_Create` succeeds (`0x1111`), `PJRT_Client_Compile` (`0x0C8`) fails,
        # and `execute_step` runs with null `ev_ptr`/`out_buf` when `_exec_ptr` is manually set.
        vtable[0x078 // 8] = create_ok_addr
        vtable[0x0C8 // 8] = fail_addr
        s_fail_comp = tensorflow_tpu_showcase._SymmetricPjrtStepSession("synthetic.so")
        assert s_fail_comp.open_and_compile() == 1
        assert s_fail_comp._exec_ptr == 0
        s_fail_comp._exec_ptr = 0x2222
        s_fail_comp.execute_step()
        s_fail_comp._exec_ptr = 0
        s_fail_comp.close()
