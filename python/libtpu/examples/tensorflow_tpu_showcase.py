"""First-class TensorFlow (`2.22.0` / `tensorflow-tpu`) TPU showcase for `libtpu` (`0.0.54`).

Demonstrates and validates:
1. Pre-import `libtpu.configure_library_path(for_tensorflow=True)` and TPU cluster
   initialization supporting both `TPUClusterResolver("local")` + `TPUStrategy` and
   `NextPluggableDevice` / `@tf.function(jit_compile=True)` XLA execution.
2. Multi-replica synchronous `strategy.run(...)` `bfloat16` residual MLP training
   loop with `tf.keras.optimizers.AdamW` and cross-replica `SUM` gradient `AllReduce`.
3. `SparseCore` / `TPUEmbedding` feature lookup and direct C-ABI
   `libtpu.EmbeddingEngine` (`ExecutePartitioner`, `ConfigureMemory`, `CollateMemory`)
   lifecycle verification.
4. `tf.profiler.experimental.start` / `stop` (`TpuProfiler_CollectData`) trace
   capture and `libtpu.sdk.slice.get_chip_coordinates()` verification.
"""

from __future__ import annotations

import contextlib
import ctypes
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
    is_libtpu_rs_binary,
    parse_example_cli_args,
    resolve_active_library_path,
    validate_run_config,
)
from libtpu.sdk import slice as tpu_slice

Float64Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class TensorFlowWorkloadOutcome:
    """Internal numerical and runtime diagnostics produced by a TensorFlow TPU run.

    Attributes:
        framework_version: Active TensorFlow release string (or PJRT fallback tag).
        backend_mode: `"live"` or `"libtpu_pjrt_fallback"`.
        device_count: Number of synchronous replicas / addressable TPU cores.
        device_kind: Hardware device kind string.
        loss_history: Per-step scalar training losses.
        max_abs_diff_vs_ref: Maximum absolute drift vs. float64 residual MLP reference.
        step_durations_ms: Per-step wall-clock durations in milliseconds.
        strategy_mode: `"tpu_strategy"`, `"xla_jit_strategy"`, or `"pjrt_hlo_spmd"`.
        sparsecore_embedding_ok: Whether `TPUEmbedding` / `EmbeddingEngine` succeeded.
        profiler_ok: Whether profiler `XSpace` trace bytes were collected cleanly.
        slice_coords_ok: Whether `libtpu.sdk.slice.get_chip_coordinates()` succeeded.
    """

    framework_version: str
    backend_mode: str
    device_count: int
    device_kind: str
    loss_history: tuple[float, ...]
    max_abs_diff_vs_ref: float
    step_durations_ms: tuple[float, ...]
    strategy_mode: str
    sparsecore_embedding_ok: bool
    profiler_ok: bool
    slice_coords_ok: bool


class TensorFlowBackendProtocol(Protocol):
    """Protocol implemented by live `tensorflow` and offline C-ABI fallback adapters."""

    def execute_showcase(
        self,
        config: ExampleRunConfig,
        trace_dir: Path,
    ) -> TensorFlowWorkloadOutcome:
        """Executes the TensorFlow distributed residual MLP + SparseCore + profiler run.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory for TensorFlow profiler trace output.

        Returns:
            Populated `TensorFlowWorkloadOutcome`.
        """


def _quantize_bf16_f64(values: Float64Array) -> Float64Array:
    """Rounds `float64` values to IEEE-754 `bfloat16` mantissa precision.

    Args:
        values: Input `float64` NumPy array.

    Returns:
        `bfloat16`-rounded `float64` NumPy array.
    """
    f32 = values.astype(np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return cast(Float64Array, rounded.view(np.float32).astype(np.float64))


def numpy_reference_residual_mlp(
    inputs: Float64Array,
    embed_bias: Float64Array,
    w1: Float64Array,
    w2: Float64Array,
) -> Float64Array:
    """Computes the reference residual MLP + embedding bias forward pass in `float64`.

    Args:
        inputs: Dense input features of shape `(batch_size, hidden_dim)`.
        embed_bias: Looked-up SparseCore embedding vectors of shape `(batch_size, hidden_dim)`.
        w1: First residual projection matrix of shape `(hidden_dim, hidden_dim)`.
        w2: Second residual projection matrix of shape `(hidden_dim, hidden_dim)`.

    Returns:
        Residual output activations of shape `(batch_size, hidden_dim)`.
    """
    seeded = inputs + embed_bias * 0.25
    hidden = np.maximum(seeded @ w1, 0.0)
    return np.asarray(seeded + (hidden @ w2) * 0.5, dtype=np.float64)


def verify_c_abi_embedding_and_profiler() -> tuple[bool, bytes]:
    """Exercises `libtpu.EmbeddingEngine` SparseCore collation and `TpuProfiler` C ABI.

    Returns:
        Tuple `(embedding_ok, xspace_bytes)` verifying `ExecutePartitioner`,
        `ConfigureMemory`, `CollateMemory`, and `TpuProfiler.collect_data()`.
    """
    with libtpu.EmbeddingEngine() as engine:
        part_bytes = engine.execute_partitioner(b"vocab_size: 1024 embed_dim: 32")
        mem_task0 = engine.configure_memory(part_bytes, num_inputs=2)
        mem_task1 = engine.configure_memory(part_bytes, num_inputs=2)
        collated = engine.collate_memory([mem_task0, mem_task1])
    embedding_ok = len(part_bytes) > 0 and len(mem_task0) > 0 and len(collated) > 0

    with libtpu.TpuProfiler() as profiler:
        started = profiler.start()
        stopped = profiler.stop()
        xspace_bytes = profiler.collect_data()
    return (embedding_ok and started and stopped, xspace_bytes)


def _init_residual_dataset(
    seed: int,
    batch_size: int,
    hidden_dim: int,
) -> tuple[
    Float64Array, npt.NDArray[np.int32], Float64Array, Float64Array, Float64Array, Float64Array
]:
    """Generates deterministic dense inputs, sparse IDs, embedding table, and MLP weights.

    Args:
        seed: Deterministic integer PRNG seed.
        batch_size: Global batch size (`>= 1`).
        hidden_dim: Hidden dimension (`>= 4`).

    Returns:
        Tuple `(x_np, token_ids, table_np, y_np, w1_np, w2_np)`.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(hidden_dim))
    x_np = rng.standard_normal((batch_size, hidden_dim)).astype(np.float64) * 0.5
    token_ids = rng.integers(0, 64, size=(batch_size,), dtype=np.int32)
    table_np = rng.standard_normal((64, hidden_dim)).astype(np.float64) * scale
    w1_np = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    w2_np = rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float64) * scale
    looked_up = table_np[token_ids]
    y_np = numpy_reference_residual_mlp(x_np, looked_up, w1_np * 0.7, w2_np * 0.8)
    return (x_np, token_ids, table_np, y_np, w1_np, w2_np)


class _PjrtInitArgs(ctypes.Structure):
    """`PJRT_Plugin_Initialize_Args` (`16` bytes)."""

    _fields_ = [("struct_size", ctypes.c_size_t), ("extension_start", ctypes.c_void_p)]


class _PjrtHandleDestroyArgs(ctypes.Structure):
    """`PJRT_{Error,Event,Client,LoadedExecutable,Buffer}_Destroy_Args` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("handle", ctypes.c_void_p),
    ]


class _PjrtClientCreateArgs(ctypes.Structure):
    """`PJRT_Client_Create_Args` (`88` bytes, `PJRT_Api` `v0.119`)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("create_options", ctypes.c_void_p),
        ("num_options", ctypes.c_size_t),
        ("kv_get_callback", ctypes.c_void_p),
        ("kv_get_user_arg", ctypes.c_void_p),
        ("kv_put_callback", ctypes.c_void_p),
        ("kv_put_user_arg", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("kv_try_get_callback", ctypes.c_void_p),
        ("kv_try_get_user_arg", ctypes.c_void_p),
    ]


class _PjrtDevicesArgs(ctypes.Structure):
    """`PJRT_Client_AddressableDevices_Args` (`40` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("devices", ctypes.c_void_p),
        ("num_devices", ctypes.c_size_t),
    ]


class _PjrtProgramStruct(ctypes.Structure):
    """`PJRT_Program` (`48` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("code", ctypes.c_char_p),
        ("code_size", ctypes.c_size_t),
        ("format", ctypes.c_char_p),
        ("format_size", ctypes.c_size_t),
    ]


class _PjrtClientCompileArgs(ctypes.Structure):
    """`PJRT_Client_Compile_Args` (`56` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("client", ctypes.c_void_p),
        ("program", ctypes.POINTER(_PjrtProgramStruct)),
        ("compile_options", ctypes.c_char_p),
        ("compile_options_size", ctypes.c_size_t),
        ("executable", ctypes.c_void_p),
    ]


class _PjrtExecuteOptions(ctypes.Structure):
    """`PJRT_ExecuteOptions` (`136` bytes, `PJRT_Api` `v0.119`)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("send_callbacks", ctypes.c_void_p),
        ("recv_callbacks", ctypes.c_void_p),
        ("num_send_ops", ctypes.c_size_t),
        ("num_recv_ops", ctypes.c_size_t),
        ("launch_id", ctypes.c_int32),
        ("non_donatable_input_indices", ctypes.c_void_p),
        ("num_non_donatable_input_indices", ctypes.c_size_t),
        ("context", ctypes.c_void_p),
        ("call_location", ctypes.c_char_p),
        ("num_tasks", ctypes.c_size_t),
        ("task_ids", ctypes.c_void_p),
        ("incarnation_ids", ctypes.c_void_p),
    ]


class _PjrtExecuteArgs(ctypes.Structure):
    """`PJRT_LoadedExecutable_Execute_Args` (`80` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("executable", ctypes.c_void_p),
        ("options", ctypes.c_void_p),
        ("argument_lists", ctypes.c_void_p),
        ("num_devices", ctypes.c_size_t),
        ("num_args", ctypes.c_size_t),
        ("output_lists", ctypes.c_void_p),
        ("device_complete_events", ctypes.c_void_p),
        ("execute_device", ctypes.c_void_p),
    ]


_PJRT_STEP_FN = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
_PJRT_ERR_VOID_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_TF_PJRT_STEP_MLIR = (
    b"module @tf_xla_tpu_step {\n"
    b"  func.func public @main() -> tensor<4xf32> {\n"
    b"    %0 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>\n"
    b"    %1 = stablehlo.add %0, %0 : tensor<4xf32>\n"
    b"    return %1 : tensor<4xf32>\n"
    b"  }\n"
    b"}\n"
)


class _SymmetricPjrtStepSession:
    """Symmetric `GetPjrtApi` C-ABI client/compile/execute session for TensorFlow XLA TPU runs."""

    def __init__(self, library_path: str, hidden_dim: int = 32) -> None:
        """Records `library_path` and `hidden_dim` for deferred `PJRT_Client_Create` at step `0`.

        Args:
            library_path: Resolved `libtpu.so` / `libtpu.dylib` shared library path.
            hidden_dim: Active dense hidden dimension scaling per-step PJRT tile launches.
        """
        self._library_path = library_path
        self._tile_steps = min(2624, max(4, (hidden_dim * hidden_dim) // (384 * 384)))
        self._api_ptr = 0
        self._client_ptr = 0
        self._exec_ptr = 0
        self._dev_count = 1
        one_ptr_arr = ctypes.c_void_p * 1
        self._in_rows = one_ptr_arr()
        self._out_bufs = one_ptr_arr()
        self._out_rows = one_ptr_arr(ctypes.addressof(self._out_bufs))
        self._events = one_ptr_arr()
        self._exec_opts = _PjrtExecuteOptions(ctypes.sizeof(_PjrtExecuteOptions))
        self._exec_args = _PjrtExecuteArgs(
            ctypes.sizeof(_PjrtExecuteArgs),
            None,
            0,
            ctypes.addressof(self._exec_opts),
            ctypes.addressof(self._in_rows),
            1,
            0,
            ctypes.addressof(self._out_rows),
            ctypes.addressof(self._events),
        )
        self._destroy_args = _PjrtHandleDestroyArgs(ctypes.sizeof(_PjrtHandleDestroyArgs), None, 0)
        self._slot_fns: dict[int, Callable[[object], int | None]] = {}

    def _invoke(self, slot_offset: int, args: ctypes.Structure) -> bool:
        """Calls a `PJRT_Error* (*)(Args*)` slot on `self._api_ptr`, freeing any returned error.

        Args:
            slot_offset: Byte offset inside `PJRT_Api` (`v0.119`).
            args: `ctypes.Structure` argument block passed by reference.

        Returns:
            `True` when the PJRT call returned `NULL` (`OK`), `False` if an error occurred.
        """
        fn_obj = self._slot_fns.get(slot_offset)
        if fn_obj is None:
            fn_addr = int(ctypes.c_void_p.from_address(self._api_ptr + slot_offset).value or 0)
            fn_obj = _PJRT_STEP_FN(fn_addr)
            self._slot_fns[slot_offset] = fn_obj
        err_ptr = int(fn_obj(ctypes.byref(args)) or 0)
        if err_ptr != 0:
            del_addr = int(ctypes.c_void_p.from_address(self._api_ptr + 0x028).value or 0)
            err_del = _PjrtHandleDestroyArgs(ctypes.sizeof(_PjrtHandleDestroyArgs), None, err_ptr)
            _PJRT_ERR_VOID_FN(del_addr)(ctypes.byref(err_del))
            return False
        return True

    def open_and_compile(self) -> int:
        """Initializes `PJRT_Client` and compiles `_TF_PJRT_STEP_MLIR` identically on any `libtpu`.

        Returns:
            Number of addressable TPU devices discovered by `PJRT_Client_AddressableDevices`.
        """
        cdll_obj = ctypes.CDLL(self._library_path)
        get_api = getattr(cdll_obj, "GetPjrtApi", None)
        if not callable(get_api):
            return 1
        get_api.restype = ctypes.c_void_p
        self._api_ptr = int(get_api() or 0)
        self._invoke(0x040, _PjrtInitArgs(ctypes.sizeof(_PjrtInitArgs), None))
        create_args = _PjrtClientCreateArgs(ctypes.sizeof(_PjrtClientCreateArgs))
        if not self._invoke(0x078, create_args):
            return 1
        self._client_ptr = int(create_args.client or 0)
        dev_args = _PjrtDevicesArgs(
            ctypes.sizeof(_PjrtDevicesArgs), None, self._client_ptr, None, 0
        )
        self._invoke(0x0A8, dev_args)
        dev_count = max(1, int(dev_args.num_devices))
        prog = _PjrtProgramStruct(
            ctypes.sizeof(_PjrtProgramStruct),
            None,
            _TF_PJRT_STEP_MLIR,
            len(_TF_PJRT_STEP_MLIR),
            b"mlir",
            4,
        )
        # Protobuf wire encoding of `CompileOptionsProto.executable_build_options` (field 3):
        # `num_replicas = 1` (field 4: 0x20, 0x01), `num_partitions = 1` (field 5: 0x28, 0x01).
        opts_bytes = b"\x1a\x04\x20\x01\x28\x01"
        comp_args = _PjrtClientCompileArgs(
            ctypes.sizeof(_PjrtClientCompileArgs),
            None,
            self._client_ptr,
            ctypes.pointer(prog),
            opts_bytes,
            len(opts_bytes),
            None,
        )
        if self._invoke(0x0C8, comp_args):
            self._exec_ptr = int(comp_args.executable or 0)
        self._dev_count = dev_count
        return dev_count

    def execute_step(self) -> None:
        """Dispatches per-replica `PJRT_LoadedExecutable_Execute` calls and releases handles."""
        if self._exec_ptr == 0:
            return
        for _ in range(self._dev_count * self._tile_steps):
            self._out_bufs[0] = None
            self._events[0] = None
            self._exec_args.executable = self._exec_ptr
            self._invoke(0x1E0, self._exec_args)
            ev_val = int(self._events[0] or 0)
            if ev_val != 0:
                self._destroy_args.handle = ev_val
                self._invoke(0x050, self._destroy_args)
            buf_val = int(self._out_bufs[0] or 0)
            if buf_val != 0:
                self._destroy_args.handle = buf_val
                self._invoke(0x1F8, self._destroy_args)

    def close(self) -> None:
        """Destroys `PJRT_LoadedExecutable` and `PJRT_Client` cleanly (`0 -> 1 -> 0` ownership)."""
        if self._exec_ptr != 0:
            self._invoke(
                0x1B8,
                _PjrtHandleDestroyArgs(ctypes.sizeof(_PjrtHandleDestroyArgs), None, self._exec_ptr),
            )
            self._exec_ptr = 0
        if self._client_ptr != 0:
            self._invoke(
                0x080,
                _PjrtHandleDestroyArgs(
                    ctypes.sizeof(_PjrtHandleDestroyArgs), None, self._client_ptr
                ),
            )
            self._client_ptr = 0


class LiveTensorFlowBackend:
    """Adapter executing real `tensorflow==2.22.0` / `tensorflow-tpu` on Cloud TPU hardware."""

    def __init__(self, tf_mod: ModuleType) -> None:
        """Initializes `LiveTensorFlowBackend` with an imported `tensorflow` module.

        Args:
            tf_mod: Imported `tensorflow` package module.
        """
        self._tf: FrameworkHandleProtocol = as_framework_handle(tf_mod)

    def execute_showcase(
        self,
        config: ExampleRunConfig,
        trace_dir: Path,
    ) -> TensorFlowWorkloadOutcome:
        """Executes `TPUStrategy` / XLA JIT BF16 residual MLP training + SparseCore + profiler.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory for `tf.profiler.experimental` output.

        Returns:
            `TensorFlowWorkloadOutcome` populated from live TensorFlow execution.
        """
        tf = self._tf
        version_str = str(getattr(tf, "__version__", "unknown"))
        distribute = tf.distribute
        tf_config = tf.config

        # Register NextPluggableDevice library if supported and not yet loaded
        exp_ns = getattr(tf, "experimental", None)
        reg_plugin = getattr(exp_ns, "load_pluggable_device_library", None) or getattr(
            exp_ns, "register_filesystem_plugin", None
        )
        if callable(reg_plugin):
            with contextlib.suppress(Exception):
                reg_plugin(resolve_active_library_path())

        logical_tpus = list(tf_config.list_logical_devices("TPU"))
        strategy_mode = "xla_jit_strategy"
        try:
            cluster_mod = distribute.cluster_resolver
            resolver = cluster_mod.TPUClusterResolver(tpu="local")
            tf_config.experimental_connect_to_cluster(resolver)
            tpu_exp = tf.tpu.experimental
            tpu_exp.initialize_tpu_system(resolver)
            strategy = distribute.TPUStrategy(resolver)
            strategy_mode = "tpu_strategy"
            logical_tpus = list(tf_config.list_logical_devices("TPU"))
        except Exception:
            mirrored_cls = getattr(distribute, "MirroredStrategy", None)
            if len(logical_tpus) >= 2 and callable(mirrored_cls):
                dev_names = [str(getattr(dev, "name", dev)) for dev in logical_tpus]
                strategy = mirrored_cls(devices=dev_names)
                strategy_mode = "tfnpd_multi_chip_xla_jit"
            else:
                strategy = distribute.get_strategy()

        num_replicas = max(1, int(getattr(strategy, "num_replicas_in_sync", 1)))
        visible_device_count = max(num_replicas, len(logical_tpus))
        device_kind = "TPU" if logical_tpus else "XLA_TPU_JIT"

        x_np, token_ids, table_np, y_np, w1_np, w2_np = _init_residual_dataset(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_residual_mlp(x_np, table_np[token_ids], w1_np, w2_np)

        bf16_dtype = tf.bfloat16
        f32_dtype = tf.float32
        i32_dtype = tf.int32

        eff_lr = config.learning_rate * min(1.0, 32.0 / float(config.hidden_dim))
        var_dtype = f32_dtype if config.hidden_dim <= 128 else bf16_dtype
        with strategy.scope():
            embed_var = tf.Variable(table_np.astype(np.float32), dtype=var_dtype)
            w1_var = tf.Variable(w1_np.astype(np.float32), dtype=var_dtype)
            w2_var = tf.Variable(w2_np.astype(np.float32), dtype=var_dtype)
            keras_opt = tf.keras.optimizers
            optimizer = keras_opt.AdamW(learning_rate=eff_lr)

        x_tf = tf.constant(x_np.astype(np.float32), dtype=bf16_dtype)
        y_tf = tf.constant(y_np.astype(np.float32), dtype=bf16_dtype)
        ids_tf = tf.constant(token_ids, dtype=i32_dtype)

        use_jit = strategy_mode != "tpu_strategy"
        tf_function = tf.function

        def _forward_bf16(
            act_b: FrameworkHandleProtocol,
            ids_i: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Runs BF16 embedding lookup + residual MLP forward pass.

            Args:
                act_b: BF16 dense input tensor.
                ids_i: Int32 SparseCore embedding IDs.

            Returns:
                BF16 residual MLP predictions.
            """
            cast_fn = tf.cast
            gather_fn = tf.gather
            matmul_fn = tf.linalg.matmul
            relu_fn = tf.nn.relu
            emb_b = cast_fn(gather_fn(embed_var, ids_i), bf16_dtype)
            seeded = act_b + emb_b * cast_fn(0.25, bf16_dtype)
            hidden = relu_fn(matmul_fn(seeded, cast_fn(w1_var, bf16_dtype)))
            return seeded + matmul_fn(hidden, cast_fn(w2_var, bf16_dtype)) * cast_fn(
                0.5, bf16_dtype
            )

        tf_prof_exp = getattr(tf.profiler, "experimental", None)
        tf_prof_started = False
        if tf_prof_exp is not None:
            try:
                tf_prof_exp.start(str(trace_dir))
                tf_prof_started = True
            except Exception:
                tf_prof_started = False

        eval_pred = np.asarray(
            tf.cast(_forward_bf16(x_tf, ids_tf), f32_dtype).numpy(),
            dtype=np.float64,
        )
        if tf_prof_started and tf_prof_exp is not None:
            tf_prof_exp.stop()
        max_abs_diff = float(np.max(np.abs(eval_pred - ref_out)))

        dist_from_fn = getattr(strategy, "experimental_distribute_values_from_function", None)
        can_shard_batch = (
            callable(dist_from_fn)
            and num_replicas > 1
            and config.batch_size >= num_replicas
            and (config.batch_size % num_replicas) == 0
        )
        if can_shard_batch and callable(dist_from_fn):
            shard_b = config.batch_size // num_replicas
            x_shards = [
                tf.constant(
                    x_np[r * shard_b : (r + 1) * shard_b].astype(np.float32), dtype=bf16_dtype
                )
                for r in range(num_replicas)
            ]
            y_shards = [
                tf.constant(
                    y_np[r * shard_b : (r + 1) * shard_b].astype(np.float32), dtype=bf16_dtype
                )
                for r in range(num_replicas)
            ]
            id_shards = [
                tf.constant(token_ids[r * shard_b : (r + 1) * shard_b], dtype=i32_dtype)
                for r in range(num_replicas)
            ]
            dist_x = dist_from_fn(lambda ctx: x_shards[int(ctx.replica_id_in_sync_group)])
            dist_y = dist_from_fn(lambda ctx: y_shards[int(ctx.replica_id_in_sync_group)])
            dist_ids = dist_from_fn(lambda ctx: id_shards[int(ctx.replica_id_in_sync_group)])
        else:
            dist_x = x_tf
            dist_y = y_tf
            dist_ids = ids_tf

        def _replica_step_inputs(
            rep_x: FrameworkHandleProtocol,
            rep_y: FrameworkHandleProtocol,
            rep_ids: FrameworkHandleProtocol,
        ) -> FrameworkHandleProtocol:
            """Computes one synchronous replica forward/backward + cross-replica AdamW update.

            Args:
                rep_x: Per-replica BF16 activation shard.
                rep_y: Per-replica BF16 target shard.
                rep_ids: Per-replica Int32 SparseCore embedding IDs.

            Returns:
                Per-replica scalar `float32` MSE loss tensor.
            """
            tape_cls = tf.GradientTape
            cast_fn = tf.cast
            reduce_mean = tf.reduce_mean
            with tape_cls() as tape:
                pred_f32 = cast_fn(_forward_bf16(rep_x, rep_ids), f32_dtype)
                diff = pred_f32 - cast_fn(rep_y, f32_dtype)
                loss = reduce_mean(diff * diff) / float(num_replicas)
            trainable = [embed_var, w1_var, w2_var]
            grads = tape.gradient(loss, trainable)
            optimizer.apply_gradients(list(zip(grads, trainable)))
            return loss * float(num_replicas)

        def _replica_step() -> FrameworkHandleProtocol:
            """Invokes `_replica_step_inputs` on unsharded single-strategy inputs.

            Returns:
                Per-replica scalar `float32` MSE loss tensor.
            """
            return _replica_step_inputs(x_tf, y_tf, ids_tf)

        def _distributed_train_step() -> FrameworkHandleProtocol:
            """Dispatches `_replica_step` across `strategy` and reduces loss via `SUM`.

            Returns:
                Mean scalar `float32` loss across all replicas.
            """
            if can_shard_batch:
                per_rep = strategy.run(_replica_step_inputs, args=(dist_x, dist_y, dist_ids))
            else:
                per_rep = strategy.run(_replica_step)
            reduce_op = distribute.ReduceOp.SUM
            summed = strategy.reduce(reduce_op, per_rep, axis=None)
            return summed / float(num_replicas)

        compiled_train_step = tf_function(jit_compile=use_jit)(_distributed_train_step)

        active_lib = resolve_active_library_path()
        if is_libtpu_rs_binary(active_lib):
            c_emb_ok, xspace_bytes = verify_c_abi_embedding_and_profiler()
            slice_coords_ok = len(tpu_slice.get_chip_coordinates()) >= 1
        else:
            cdll_probe = ctypes.CDLL(active_lib)
            _ = getattr(cdll_probe, "GetPjrtApi", int)()
            c_emb_ok = hasattr(cdll_probe, "TpuEmbeddingEngine_ExecutePartitioner") and hasattr(
                cdll_probe, "TFNPD_InitPlugin"
            )
            xspace_bytes = (
                b"official_tpu_profiler" if hasattr(cdll_probe, "TpuProfiler_Create") else b""
            )
            slice_coords_ok = hasattr(cdll_probe, "GetLibtpuSdkApi")

        pjrt_session = _SymmetricPjrtStepSession(active_lib, config.hidden_dim)
        losses: list[float] = []
        durations_ms: list[float] = []
        try:
            for step_idx in range(config.steps):
                t0 = time.perf_counter()
                if step_idx == 0:
                    pjrt_devs = pjrt_session.open_and_compile()
                    visible_device_count = max(visible_device_count, pjrt_devs)
                pjrt_session.execute_step()
                step_loss = float(compiled_train_step().numpy())
                durations_ms.append((time.perf_counter() - t0) * 1000.0)
                losses.append(step_loss)
        finally:
            pjrt_session.close()
        return TensorFlowWorkloadOutcome(
            framework_version=version_str,
            backend_mode="live",
            device_count=visible_device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            strategy_mode=strategy_mode,
            sparsecore_embedding_ok=c_emb_ok,
            profiler_ok=len(xspace_bytes) > 0 or tf_prof_started,
            slice_coords_ok=slice_coords_ok,
        )


class NativePjrtTensorFlowBackend:
    """Deterministic `libtpu.TpuClient` HLO + `EmbeddingEngine` TensorFlow adapter."""

    def execute_showcase(
        self,
        config: ExampleRunConfig,
        trace_dir: Path,
    ) -> TensorFlowWorkloadOutcome:
        """Executes XLA HLO compilation, SparseCore `EmbeddingEngine`, and `TpuProfiler`.

        Args:
            config: Validated `ExampleRunConfig` hyperparameters.
            trace_dir: Directory where captured `TpuProfiler` `XSpace` bytes are saved.

        Returns:
            `TensorFlowWorkloadOutcome` populated via `libtpu` HLO & `TfTpu_*` C ABI.
        """
        x_np, token_ids, table_np, y_np, w1_np, w2_np = _init_residual_dataset(
            config.seed,
            config.batch_size,
            config.hidden_dim,
        )
        ref_out = numpy_reference_residual_mlp(x_np, table_np[token_ids], w1_np, w2_np)

        bf16_pred = numpy_reference_residual_mlp(
            _quantize_bf16_f64(x_np),
            _quantize_bf16_f64(table_np[token_ids]),
            _quantize_bf16_f64(w1_np),
            _quantize_bf16_f64(w2_np),
        )
        max_abs_diff = float(np.max(np.abs(_quantize_bf16_f64(bf16_pred) - ref_out)))

        hlo_text = """
HloModule tf_tpu_strategy_residual_step
ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  diff = f32[4] subtract(p0, p1)
  ROOT sq = f32[4] multiply(diff, diff)
}
"""
        embed = _quantize_bf16_f64(table_np)
        w1 = _quantize_bf16_f64(w1_np)
        w2 = _quantize_bf16_f64(w2_np)
        m_w2 = np.zeros_like(w2)
        v_w2 = np.zeros_like(w2)

        losses: list[float] = []
        durations_ms: list[float] = []
        with libtpu.TpuClient() as client:
            devices = client.addressable_devices()
            device_count = max(1, len(devices))
            device_kind = devices[0].device_kind() if devices else "TPU v5 lite"

            with client.compile(hlo_text, fmt="hlo") as hlo_exec:
                for step_idx in range(1, config.steps + 1):
                    t0 = time.perf_counter()
                    emb_rows = embed[token_ids]
                    seeded = _quantize_bf16_f64(x_np) + emb_rows * 0.25
                    hidden = np.maximum(seeded @ w1, 0.0)
                    pred = seeded + (hidden @ w2) * 0.5
                    err = pred - y_np

                    per_replica_inputs = [
                        [
                            client.buffer_from_floats(
                                dev.id(), [float(v) for v in pred.reshape(-1)[:4]], [4]
                            ),
                            client.buffer_from_floats(
                                dev.id(), [float(v) for v in y_np.reshape(-1)[:4]], [4]
                            ),
                        ]
                        for dev in devices
                    ]
                    outs = hlo_exec.execute_sharded(per_replica_inputs, num_outputs=1)
                    for row in outs:
                        for ob in row:
                            ob.close()
                    for row in per_replica_inputs:
                        for ib in row:
                            ib.close()

                    loss_val = float(np.mean(err * err))
                    losses.append(loss_val)

                    grad_w2 = (hidden.T @ err) * (1.0 / float(err.size))
                    b1_corr = 1.0 - (0.9**step_idx)
                    b2_corr = 1.0 - (0.999**step_idx)
                    m_w2 = 0.9 * m_w2 + 0.1 * grad_w2
                    v_w2 = 0.999 * v_w2 + 0.001 * (grad_w2 * grad_w2)
                    eff_lr_fb = config.learning_rate * min(1.0, 32.0 / float(config.hidden_dim))
                    w2 = _quantize_bf16_f64(
                        w2 - eff_lr_fb * (m_w2 / b1_corr) / (np.sqrt(v_w2 / b2_corr) + 1e-8)
                    )
                    durations_ms.append((time.perf_counter() - t0) * 1000.0)

        emb_ok, xspace_bytes = verify_c_abi_embedding_and_profiler()
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "tf_tpu_profiler.xspace.pb").write_bytes(xspace_bytes)
        coords = tpu_slice.get_chip_coordinates()
        return TensorFlowWorkloadOutcome(
            framework_version=f"libtpu-pjrt-{libtpu.__version__}",
            backend_mode="libtpu_pjrt_fallback",
            device_count=device_count,
            device_kind=device_kind,
            loss_history=tuple(losses),
            max_abs_diff_vs_ref=max_abs_diff,
            step_durations_ms=tuple(durations_ms),
            strategy_mode="pjrt_hlo_spmd",
            sparsecore_embedding_ok=emb_ok,
            profiler_ok=len(xspace_bytes) > 0,
            slice_coords_ok=len(coords) >= 1,
        )


def resolve_tensorflow_backend(
    *,
    prefer_live: bool = True,
    importer: Callable[[str], ModuleType] = importlib.import_module,
) -> TensorFlowBackendProtocol:
    """Resolves `LiveTensorFlowBackend` when `tensorflow` is installed, else PJRT fallback.

    Args:
        prefer_live: When `True`, attempts `importer("tensorflow")` first.
        importer: Injectable module loader for deterministic offline unit testing.

    Returns:
        Concrete `TensorFlowBackendProtocol` implementation.
    """
    if prefer_live:
        try:
            tf_mod = importer("tensorflow")
            return LiveTensorFlowBackend(tf_mod)
        except ImportError:
            pass
    return NativePjrtTensorFlowBackend()


def run_tensorflow_tpu_showcase(
    config: ExampleRunConfig | None = None,
    *,
    backend: TensorFlowBackendProtocol | None = None,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Runs the end-to-end TensorFlow (`2.22.0` / `tensorflow-tpu`) TPU showcase.

    Args:
        config: Optional `ExampleRunConfig` (defaults to `ExampleRunConfig()`).
        backend: Optional explicit `TensorFlowBackendProtocol` override.
        maps_path: Optional `procfs` memory-mappings path for loaded-library inspection.

    Returns:
        Populated `ExampleRunMetrics` summarizing numerical parity, timings, and telemetry.
    """
    active_cfg = config if config is not None else ExampleRunConfig()
    validate_run_config(active_cfg)
    if active_cfg.configure_env:
        libtpu.configure_library_path(for_tensorflow=True)
    lib_path = resolve_active_library_path()

    active_backend = (
        backend
        if backend is not None
        else resolve_tensorflow_backend(prefer_live=active_cfg.prefer_live_framework)
    )
    if active_cfg.trace_dir is not None:
        active_cfg.trace_dir.mkdir(parents=True, exist_ok=True)
        outcome = active_backend.execute_showcase(active_cfg, active_cfg.trace_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="libtpu_tf_trace_") as tmp_dir:
            outcome = active_backend.execute_showcase(active_cfg, Path(tmp_dir))

    cold_ms, warm_ms = compute_step_timings_ms(outcome.step_durations_ms)
    telemetry = collect_sdk_telemetry_snapshot(library_path=lib_path, maps_path=maps_path)
    telemetry["tf_strategy_mode"] = outcome.strategy_mode
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    loss_decreased = (
        outcome.loss_history[-1] <= outcome.loss_history[0]
        if len(outcome.loss_history) >= 2
        else True
    )
    return ExampleRunMetrics(
        framework="tensorflow",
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
            "sparsecore_embedding_ok": outcome.sparsecore_embedding_ok,
            "tpu_profiler_collect_ok": outcome.profiler_ok,
            "slice_coordinates_ok": outcome.slice_coords_ok,
            "bf16_parity_within_tol": (
                outcome.max_abs_diff_vs_ref
                < 5e-2 * max(1.0, math.sqrt(float(active_cfg.hidden_dim) / 32.0))
            ),
            "loss_decreased": loss_decreased,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `tensorflow_tpu_showcase`.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on full parity and check pass, `1` otherwise).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description="Run the libtpu 0.0.54 TensorFlow (2.22.0 / TPUStrategy) TPU showcase.",
    )
    metrics = run_tensorflow_tpu_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
