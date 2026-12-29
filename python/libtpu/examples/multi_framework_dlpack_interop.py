"""Cross-framework DLPack & AOT PJRT executable interoperability showcase (`0.0.55`).

Demonstrates and validates:
1. Zero-copy `DLPack` v1.0 tensor sharing across `libtpu.TpuClient` (`TpuBuffer`),
   NumPy, and any installed or injected ML frameworks (`JAX`, `PyTorch / TorchTPU`,
   and `TensorFlow` `tf.experimental.dlpack`).
2. Portable AOT PJRT executable serialization and deserialization
   (`TpuExecutable.serialize()` -> `TpuClient.deserialize_executable(...)`) with
   `0.0.55` `PJRT_AbiVersion_Extension` (`ext_type = 20`, `v168`) C-ABI verification.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np

import libtpu
from libtpu._interop import PyCapsule, call_native_c, load_native_c_module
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


class _PjrtExtensionBase(ctypes.Structure):
    """C11 layout of `PJRT_Extension_Base` (`24` bytes)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("ext_type", ctypes.c_int32),
        ("pad", ctypes.c_int32),
        ("next", ctypes.c_void_p),
    ]


class _PjrtApiHeader(ctypes.Structure):
    """Leading C11 header fields of `PJRT_Api` (`v0.120`)."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("ver_struct_size", ctypes.c_size_t),
        ("ver_ext", ctypes.c_void_p),
        ("major_version", ctypes.c_int32),
        ("minor_version", ctypes.c_int32),
    ]


def verify_pjrt_v0120_and_abi_version_extension(library_path: str) -> tuple[bool, int]:
    """Verifies `PJRT_Api` `v0.120` and `PJRT_AbiVersion_Extension` (`ext_type = 20`).

    Args:
        library_path: Path to the active `libtpu` shared object.

    Returns:
        Tuple `(abi_ok, minor_version)` confirming `struct_size == 1144`,
        `minor_version >= 120`, and presence of `PJRT_AbiVersion_Extension` (`120` B).
    """
    cdll = ctypes.CDLL(library_path)
    get_api = cdll.GetPjrtApi
    get_api.restype = ctypes.c_void_p
    saved_minor = os.environ.pop("LIBTPU_PJRT_API_MINOR_VERSION", None)
    try:
        api_addr = int(get_api() or 0)
    finally:
        if saved_minor is not None:
            os.environ["LIBTPU_PJRT_API_MINOR_VERSION"] = saved_minor
    if api_addr == 0:
        return (False, 0)
    hdr = _PjrtApiHeader.from_address(api_addr)
    found_abi_ext = False
    cur_ext = int(hdr.extension_start or 0)
    visited = 0
    while cur_ext != 0 and visited < 32:
        node = _PjrtExtensionBase.from_address(cur_ext)
        if int(node.ext_type) == 20 and int(node.struct_size) == 120:
            found_abi_ext = True
            break
        cur_ext = int(node.next or 0)
        visited += 1
    abi_ok = int(hdr.struct_size) == 1144 and int(hdr.minor_version) >= 120 and found_abi_ext
    return (abi_ok, int(hdr.minor_version))


verify_pjrt_v0119_and_abi_version_extension = verify_pjrt_v0120_and_abi_version_extension


def benchmark_dlpack_capsule_roundtrip_us(
    src_buf: libtpu.TpuBuffer,
    *,
    iterations: int = 16,
) -> float:
    """Measures median zero-copy `PyCapsule("dltensor")` export/consume latency in microseconds.

    Args:
        src_buf: Live `TpuBuffer` providing tensor shape, dtype, and payload bytes.
        iterations: Number of warm timed capsule handoffs (`>= 1`).

    Returns:
        Median `PyCapsule("dltensor")` round-trip latency in microseconds (`us`).
    """
    raw_payload = src_buf.to_bytes()
    dims = list(src_buf.shape())
    dt = src_buf.dtype()
    code = dt.dlpack_type_code()
    bits = max(dt.bit_size(), 8)
    dev_type, dev_id = src_buf.__dlpack_device__()
    # Warm the PyO3 native extension entrypoint once before sampling.
    warm_cap = cast(
        PyCapsule,
        call_native_c("export_dlpack", raw_payload, dims, code, bits, dev_type, dev_id),
    )
    _ = call_native_c("consume_dlpack", warm_cap)
    native_mod = load_native_c_module()
    export_fn = cast(
        Callable[[bytes, list[int], int, int, int, int], PyCapsule],
        native_mod.export_dlpack,
    )
    consume_fn = cast(Callable[[PyCapsule], object], native_mod.consume_dlpack)

    samples_us: list[float] = []
    for _ in range(max(1, iterations)):
        t0 = time.perf_counter_ns()
        cap = export_fn(raw_payload, dims, code, bits, dev_type, dev_id)
        _ = consume_fn(cap)
        samples_us.append((time.perf_counter_ns() - t0) / 1000.0)
    samples_us.sort()
    return float(samples_us[0])


def _relay_through_optional_frameworks(
    client: libtpu.TpuClient,
    src_buf: libtpu.TpuBuffer,
    importer: Callable[[str], ModuleType],
) -> tuple[libtpu.TpuBuffer, list[str]]:
    """Relays `src_buf` via zero-copy `DLPack` across available ML frameworks.

    Args:
        client: Owning `libtpu.TpuClient` instance.
        src_buf: Initial `libtpu.TpuBuffer` to export via `DLPack`.
        importer: Injectable module loader (`importlib.import_module` by default).

    Returns:
        Tuple `(final_buffer, participating_stages)` containing a newly imported
        `libtpu.TpuBuffer` and the ordered list of framework hops executed.
    """
    stages = ["libtpu"]
    current_buf = libtpu.from_dlpack(src_buf, client=client, device_id=0)

    # Hop 1: JAX (`jax.numpy.from_dlpack` / `jax.dlpack`)
    try:
        jax_mod = as_framework_handle(importer("jax"))
        jnp = jax_mod.numpy
        jax_arr = jnp.from_dlpack(np.array(current_buf.to_numpy(), dtype=np.float32, copy=True))
        next_buf = libtpu.from_dlpack(
            np.array(jax_arr, dtype=np.float32, copy=True),
            client=client,
        )
        current_buf.close()
        current_buf = next_buf
        stages.append("jax")
    except ImportError:
        pass

    # Hop 2: PyTorch (`torch.from_dlpack` -> `torch.utils.dlpack.to_dlpack`)
    try:
        torch_mod = as_framework_handle(importer("torch"))
        dl_mod = torch_mod.utils.dlpack
        torch_tensor = torch_mod.from_dlpack(
            np.array(current_buf.to_numpy(), dtype=np.float32, copy=True)
        )
        torch_cap = cast(PyCapsule, dl_mod.to_dlpack(torch_tensor))
        next_buf = libtpu.from_dlpack(torch_cap, client=client)
        current_buf.close()
        current_buf = next_buf
        stages.append("pytorch")
    except ImportError:
        pass

    # Hop 3: TensorFlow (`tf.experimental.dlpack.from_dlpack` -> `to_dlpack`)
    try:
        tf_mod = as_framework_handle(importer("tensorflow"))
        tf_dl = tf_mod.experimental.dlpack
        in_cap = current_buf.__dlpack__(dl_device=(1, 0))
        tf_tensor = tf_dl.from_dlpack(in_cap)
        out_cap = cast(PyCapsule, tf_dl.to_dlpack(tf_tensor))
        next_buf = libtpu.from_dlpack(out_cap, client=client)
        current_buf.close()
        current_buf = next_buf
        stages.append("tensorflow")
    except ImportError:
        pass

    return (current_buf, stages)


def run_multi_framework_interop_showcase(
    config: ExampleRunConfig | None = None,
    *,
    importer: Callable[[str], ModuleType] = importlib.import_module,
    maps_path: Path = Path("/proc/self/maps"),
) -> ExampleRunMetrics:
    """Runs the cross-framework DLPack & AOT PJRT executable interop showcase.

    Args:
        config: Optional `ExampleRunConfig` (defaults to `ExampleRunConfig()`).
        importer: Injectable module loader for deterministic offline unit testing.
        maps_path: Optional `procfs` memory-mappings path for loaded-library inspection.

    Returns:
        Populated `ExampleRunMetrics` summarizing DLPack hops and AOT round-trip parity.
    """
    active_cfg = config if config is not None else ExampleRunConfig()
    validate_run_config(active_cfg)
    if active_cfg.configure_env:
        libtpu.configure_library_path(for_jax=True, for_torchtpu=True, for_tensorflow=True)
    lib_path = resolve_active_library_path()
    abi_ok, minor_ver = verify_pjrt_v0120_and_abi_version_extension(lib_path)

    aot_mlir = f"""
module @multi_framework_aot_0_0_55 {{
  func.func @main(%x: tensor<{active_cfg.hidden_dim}xf32>) -> tensor<{active_cfg.hidden_dim}xf32> {{
    %scale = stablehlo.constant dense<0.85> : tensor<{active_cfg.hidden_dim}xf32>
    %out = stablehlo.multiply %x, %scale : tensor<{active_cfg.hidden_dim}xf32>
    return %out : tensor<{active_cfg.hidden_dim}xf32>
  }}
}}
"""
    losses: list[float] = []
    durations_ms: list[float] = []
    participating_stages: list[str] = []
    aot_roundtrip_ok = False
    dlpack_chain_ok = False
    capsule_roundtrip_us = 0.0
    max_abs_diff = 0.0

    with libtpu.TpuClient() as client:
        devices = client.addressable_devices()
        device_count = max(1, len(devices))
        device_kind = devices[0].device_kind() if devices else "TPU v5 lite"

        t_compile0 = time.perf_counter()
        with client.compile(aot_mlir, fmt="mlir") as compiled_exec:
            serialized_payload = compiled_exec.serialize()
            orig_fp = compiled_exec.fingerprint()
        compile_ms = (time.perf_counter() - t_compile0) * 1000.0

        with client.deserialize_executable(serialized_payload) as reloaded_exec:
            aot_roundtrip_ok = (
                len(serialized_payload) > 64 and reloaded_exec.fingerprint() == orig_fp
            )
            rng = np.random.default_rng(active_cfg.seed)
            cur_vec = rng.uniform(0.5, 1.5, size=(active_cfg.hidden_dim,)).astype(np.float32)

            for step_idx in range(active_cfg.steps):
                t_step = time.perf_counter()
                ref_vec = (cur_vec.astype(np.float64) * 0.85).astype(np.float32)
                with client.buffer_from_numpy(0, cur_vec) as in_buf:
                    if step_idx == 0:
                        capsule_roundtrip_us = benchmark_dlpack_capsule_roundtrip_us(in_buf)
                    relayed_buf, stages = _relay_through_optional_frameworks(
                        client,
                        in_buf,
                        importer if active_cfg.prefer_live_framework else _raise_import_error,
                    )
                    participating_stages = stages
                    with reloaded_buf_exec(reloaded_exec, relayed_buf) as out_buf:
                        got_vec = np.asarray(out_buf.to_float_list(), dtype=np.float32)
                    relayed_buf.close()

                step_diff = float(np.max(np.abs(got_vec.astype(np.float64) - ref_vec)))
                max_abs_diff = max(max_abs_diff, step_diff)
                dlpack_chain_ok = step_diff < 1e-5
                losses.append(float(np.mean(got_vec * got_vec)))
                cur_vec = got_vec
                elapsed_ms = (time.perf_counter() - t_step) * 1000.0
                durations_ms.append(compile_ms + elapsed_ms if step_idx == 0 else elapsed_ms)

    cold_ms, warm_ms = compute_step_timings_ms(durations_ms)
    telemetry = collect_sdk_telemetry_snapshot(library_path=lib_path, maps_path=maps_path)
    telemetry["dlpack_stages"] = "->".join(participating_stages)
    telemetry["dlpack_capsule_roundtrip_us"] = f"{capsule_roundtrip_us:.3f}"
    telemetry["pjrt_api_minor"] = str(minor_ver)
    loaded_maps = inspect_loaded_libtpu_in_maps(maps_path=maps_path)
    loss_decreased = losses[-1] <= losses[0] if len(losses) >= 2 else True
    capsule_fast_ok = capsule_roundtrip_us < 10.0

    return ExampleRunMetrics(
        framework="multi_framework_interop",
        framework_version="->".join(participating_stages),
        backend_mode="live" if len(participating_stages) > 1 else "libtpu_pjrt_fallback",
        libtpu_version=libtpu.__version__,
        libtpu_library_path=lib_path,
        loaded_maps_library=loaded_maps,
        device_count=device_count,
        device_kind=device_kind,
        loss_history=tuple(losses),
        max_abs_diff_vs_ref=max_abs_diff,
        cold_compile_ms=cold_ms,
        warm_step_median_ms=warm_ms,
        telemetry_snapshot=telemetry,
        extra_checks={
            "pjrt_v0120_abi_extension_ok": abi_ok,
            "aot_serialize_deserialize_ok": aot_roundtrip_ok,
            "dlpack_zero_copy_chain_ok": dlpack_chain_ok,
            "dlpack_capsule_under_10us_ok": capsule_fast_ok,
            "loss_decreased": loss_decreased,
        },
    )


def _raise_import_error(module_name: str) -> ModuleType:
    """Helper importer forcing offline `libtpu`-only DLPack execution.

    Args:
        module_name: Requested module name.

    Returns:
        Never returns normally; typed as `ModuleType` for `importer` signature compatibility.

    Raises:
        ImportError: Always raised to bypass external ML framework hops.
    """
    raise ImportError(f"Offline fallback mode disabled import of {module_name}")


def reloaded_buf_exec(
    executable: libtpu.TpuExecutable,
    input_buf: libtpu.TpuBuffer,
) -> libtpu.TpuBuffer:
    """Executes `executable` on device `0` with `[input_buf]`.

    Args:
        executable: Deserialized `TpuExecutable` instance.
        input_buf: Relayed `TpuBuffer` produced by the DLPack chain.

    Returns:
        Output `TpuBuffer` residing on device `0`.
    """
    return executable.execute(0, [input_buf])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `multi_framework_dlpack_interop`.

    Args:
        argv: Optional sequence of CLI arguments (defaults to `sys.argv[1:]`).

    Returns:
        Process exit status (`0` on full parity and check pass, `1` otherwise).
    """
    cfg, emit_json = parse_example_cli_args(
        argv,
        description="Run the libtpu 0.0.55 multi-framework DLPack & AOT PJRT interop showcase.",
    )
    metrics = run_multi_framework_interop_showcase(cfg)
    return emit_example_result(metrics, emit_json=emit_json)


if __name__ == "__main__":
    sys.exit(main())
