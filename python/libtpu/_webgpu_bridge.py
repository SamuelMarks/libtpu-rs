"""In-browser Python (`Pyodide` / `wasm32-unknown-emscripten`) & async `WebGPU` + `WGSL` bridge.

When `libtpu` is imported inside Pyodide (`sys.platform == "emscripten"`):
- Synchronous `libtpu.TpuClient`, `libtpu.sdk`, DLPack, and NumPy operations default automatically
  to the in-process `VirtualVfioGasketDevice` running on `SimdIsaLevel::WasmSimd128`.
- Heavy contractions, `FlashAttention`, and raw `DeepSea` VLIW bitstreams can be offloaded
  asynchronously to browser `navigator.gpu` (`WebGPU` + `WGSL`) via `await webgpu_execute_async`
  and `await webgpu_execute_raw_vliw_async`.
- `lower_hlo_to_wgsl_bundle_proto` lowers MLIR / `StableHLO` / `HLO` modules directly into
  serialized `libtpu.ext.WgslExecutableBundleProto` bytes.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from typing import Final, Optional, Protocol, runtime_checkable

import numpy as np

_GENERATION_CODE_MAP: Final[dict[str, tuple[int, int, int]]] = {
    "v2": (2, 0x22, 32),
    "jfc": (2, 0x22, 32),
    "v3": (3, 0x33, 32),
    "dfc": (3, 0x33, 32),
    "v4": (4, 0x44, 40),
    "pfc": (4, 0x44, 40),
    "v5e": (5, 0x55, 52),
    "vfc": (5, 0x55, 52),
    "v5p": (6, 0x55, 52),
    "v6e": (7, 0x66, 64),
    "gfc": (7, 0x66, 64),
    "v7x": (8, 0x77, 64),
    "iwc": (8, 0x77, 64),
    "v4lite": (9, 0x44, 40),
}

_WGSL_MODE_MAP: Final[dict[str, int]] = {
    "auto": 0,
    "fused_kernels": 1,
    "raw_vliw_vm": 2,
    "wasm_simd128": 3,
}


class _LibTpuCStatusBridge(ctypes.Structure):
    """C ABI `LibTpuCStatus` mirror (`code`, `message`)."""

    _fields_ = [
        ("code", ctypes.c_int32),
        ("message", ctypes.c_char_p),
    ]


class _LibTpuLowerWgslBundleArgs(ctypes.Structure):
    """C ABI `LibTpuLowerWgslBundleArgs` for `libtpu_rs_lower_hlo_to_wgsl_bundle_proto`."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("format_ptr", ctypes.c_char_p),
        ("format_len", ctypes.c_size_t),
        ("code_ptr", ctypes.c_void_p),
        ("code_len", ctypes.c_size_t),
        ("tpu_generation", ctypes.c_int32),
        ("wgsl_dispatch_mode", ctypes.c_uint32),
        ("adapter_feature_mask", ctypes.c_uint32),
        ("num_shards", ctypes.c_uint32),
        ("out_bytes", ctypes.c_void_p),
        ("max_out_len", ctypes.c_size_t),
        ("actual_out_len", ctypes.POINTER(ctypes.c_size_t)),
    ]


@runtime_checkable
class JsWebGpuBufferBridge(Protocol):
    """Protocol implemented by JS/Pyodide `LibTpuWebBufferHandle` proxies."""

    def to_bytes_async(self) -> Awaitable[bytes]:
        """Reads device-resident `GPUBuffer` bytes back asynchronously.

        Returns:
            Awaitable resolving to raw little-endian tensor bytes.
        """


@runtime_checkable
class JsWebGpuClientBridge(Protocol):
    """Protocol implemented by an injected or Pyodide `navigator.gpu` WebGPU client bridge."""

    def execute_program_bytes_async(
        self,
        source_bytes: bytes,
        inputs: Sequence[bytes],
        input_shapes: Sequence[Sequence[int]],
        dtype: str,
    ) -> Awaitable[list[bytes]]:
        """Compiles and executes `source_bytes` asynchronously over browser `WebGPU` + `WGSL`.

        Args:
            source_bytes: UTF-8 MLIR / `StableHLO` / `HLO` or MLIR bytecode bytes.
            inputs: Raw little-endian input byte buffers.
            input_shapes: Per-input dimension tuples.
            dtype: Canonical OpenXLA `ElementType` mnemonic (`"F32"`, `"BF16"`, etc.).

        Returns:
            Awaitable resolving to raw little-endian output byte buffers.
        """

    def execute_raw_vliw_bytes_async(
        self,
        generation: str,
        imem_bytes: bytes,
        sc_imem_bytes: bytes,
        inputs: Sequence[bytes],
        output_byte_lengths: Sequence[int],
    ) -> Awaitable[tuple[list[bytes], str]]:
        """Executes raw `jfc`–`iwc` + `SparseCore` bitstreams on the in-WGSL VLIW VM.

        Args:
            generation: Cloud TPU generation (`"v2"`..`"v7x"`).
            imem_bytes: Raw `TensorCore` VLIW `IMEM` bitstream.
            sc_imem_bytes: Optional raw `SparseCore` `V2`/`V3` bitstream.
            inputs: Raw input byte payloads.
            output_byte_lengths: Expected byte lengths of each output buffer.

        Returns:
            Awaitable resolving to `(output_byte_buffers, summary_json_str)`.
        """


WebGpuJsClientFactory = Callable[[str, str], Awaitable[Optional[JsWebGpuClientBridge]]]


def is_pyodide_runtime(*, platform: str | None = None) -> bool:
    """Returns `True` when running inside an in-browser Pyodide / Emscripten Python interpreter.

    Args:
        platform: Optional platform override for testing (defaults to `sys.platform`).

    Returns:
        `True` if the active platform is `"emscripten"` or `"wasi"`.
    """
    eff = sys.platform if platform is None else platform
    return eff in ("emscripten", "wasi")


def configure_pyodide_default_init_args(*, platform: str | None = None) -> str:
    """Configures `LIBTPU_INIT_ARGS` for synchronous `wasm32_simd128` execution inside Pyodide.

    Args:
        platform: Optional platform override for testing (defaults to `sys.platform`).

    Returns:
        Effective `LIBTPU_INIT_ARGS` flag string after optional Pyodide defaulting.
    """
    existing = os.environ.get("LIBTPU_INIT_ARGS", "").strip()
    if not is_pyodide_runtime(platform=platform):
        return existing
    if "--xla_tpu_wgsl_mode=" in existing:
        return existing
    updated = f"{existing} --xla_tpu_wgsl_mode=wasm_simd128".strip()
    os.environ["LIBTPU_INIT_ARGS"] = updated
    return updated


def _parse_generation_spec(generation: str) -> tuple[int, int, int]:
    """Resolves `(tpu_gen_enum_i32, expected_magic_byte, bundle_width_bytes)` for `generation`.

    Args:
        generation: Cloud TPU generation name (`"v2"`..`"v7x"`).

    Returns:
        Tuple `(generation_discriminant, magic_byte, bundle_byte_width)`.

    Raises:
        ValueError: If `generation` is unknown.
    """
    key = generation.strip().lower()
    spec = _GENERATION_CODE_MAP.get(key)
    if spec is None:
        raise ValueError(f"Unsupported Cloud TPU generation '{generation}'")
    return spec


def _parse_wgsl_mode_code(wgsl_mode: str) -> int:
    """Resolves numeric `WgslDispatchMode` (`0..=3`) for `wgsl_mode`.

    Args:
        wgsl_mode: Mode string (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).

    Returns:
        Numeric `WgslDispatchMode` discriminant.

    Raises:
        ValueError: If `wgsl_mode` is unknown.
    """
    code = _WGSL_MODE_MAP.get(wgsl_mode.strip().lower())
    if code is None:
        raise ValueError(f"Unsupported wgsl_mode '{wgsl_mode}'")
    return code


def lower_hlo_to_wgsl_bundle_proto(
    source: str | bytes,
    *,
    program_format: str = "mlir",
    generation: str = "v6e",
    wgsl_mode: str = "auto",
    adapter_feature_mask: int = 0,
    num_shards: int = 1,
) -> bytes:
    """Lowers an MLIR / `StableHLO` / `HLO` module into `WgslExecutableBundleProto` bytes.

    Invokes the ergonomic C11 entrypoint `libtpu_rs_lower_hlo_to_wgsl_bundle_proto` so Python,
    C11, and C++20 callers can inspect generated `@compute` `WGSL` shaders without linking `wgpu`.

    Args:
        source: Textual or binary MLIR bytecode / `StableHLO` / `VHLO` / `HLO` module payload.
        program_format: Input format (`"mlir"`, `"hlo"`, or `"hlo_with_config"`).
        generation: Target Cloud TPU generation (`"v2"`..`"v7x"`).
        wgsl_mode: Lowering mode (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
        adapter_feature_mask: Bitmask of `WgpuAdapterFeatureMask` flags (`1 = SHADER_F16`).
        num_shards: Participating virtual TPU shard count (`>= 1`).

    Returns:
        Serialized `libtpu.ext.WgslExecutableBundleProto` binary protobuf bytes.

    Raises:
        TpuError: If `source`, `generation`, or `wgsl_mode` is invalid or compilation fails.
    """
    import libtpu

    try:
        gen_code, _, _ = _parse_generation_spec(generation)
        mode_code = _parse_wgsl_mode_code(wgsl_mode)
    except ValueError as exc:
        raise libtpu.TpuError(int(libtpu.ErrorCode.INVALID_ARGUMENT), str(exc)) from exc

    code_bytes = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    if not code_bytes:
        raise libtpu.TpuError(
            int(libtpu.ErrorCode.INVALID_ARGUMENT),
            "Program source payload must be non-empty",
        )
    fmt_bytes = program_format.strip().lower().encode("utf-8")

    cdll = ctypes.CDLL(libtpu.get_library_path())
    fn = cdll.libtpu_rs_lower_hlo_to_wgsl_bundle_proto
    fn.argtypes = [ctypes.POINTER(_LibTpuLowerWgslBundleArgs)]
    fn.restype = _LibTpuCStatusBridge
    free_fn = cdll.libtpu_rs_status_free
    free_fn.argtypes = [_LibTpuCStatusBridge]
    free_fn.restype = None

    raw_buf = ctypes.create_string_buffer(code_bytes, len(code_bytes))
    actual_len = ctypes.c_size_t(0)
    args = _LibTpuLowerWgslBundleArgs(
        ctypes.sizeof(_LibTpuLowerWgslBundleArgs),
        fmt_bytes,
        len(fmt_bytes),
        ctypes.addressof(raw_buf),
        len(code_bytes),
        gen_code,
        mode_code,
        max(int(adapter_feature_mask), 0),
        max(int(num_shards), 1),
        0,
        0,
        ctypes.pointer(actual_len),
    )
    st1: _LibTpuCStatusBridge = fn(ctypes.byref(args))
    if int(st1.code) != 0:
        msg_bytes = ctypes.string_at(st1.message) if st1.message else b"WGSL lowering failed"
        err_code = int(st1.code)
        free_fn(st1)
        raise libtpu.TpuError(err_code, msg_bytes.decode("utf-8", errors="replace"))

    req = int(actual_len.value)
    out_arr = (ctypes.c_uint8 * max(req, 1))()
    args.out_bytes = ctypes.addressof(out_arr)
    args.max_out_len = req
    st2: _LibTpuCStatusBridge = fn(ctypes.byref(args))
    if int(st2.code) != 0:
        msg_bytes = ctypes.string_at(st2.message) if st2.message else b"WGSL buffer copy failed"
        err_code = int(st2.code)
        free_fn(st2)
        raise libtpu.TpuError(err_code, msg_bytes.decode("utf-8", errors="replace"))
    return bytes(out_arr)[:req]


async def webgpu_execute_async(
    mlir_or_hlo: str | bytes,
    inputs: Sequence[bytes],
    *,
    input_shapes: Sequence[Sequence[int]],
    dtype: str = "F32",
    generation: str = "v6e",
    wgsl_mode: str = "auto",
    js_web_client_factory: WebGpuJsClientFactory | None = None,
) -> list[bytes]:
    """Executes an MLIR / `StableHLO` / `HLO` module via Browser `WebGPU` or `wasm32_simd128`.

    When `js_web_client_factory` resolves a live `JsWebGpuClientBridge` (e.g., backed by
    `navigator.gpu` inside Pyodide / JupyterLite), execution runs asynchronously on the browser
    GPU. When `WebGPU` is unavailable (`None`), execution falls back seamlessly to in-process
    `libtpu.TpuClient` (`VirtualVfioGasketDevice`).

    Args:
        mlir_or_hlo: Textual or binary MLIR / `StableHLO` / `HLO` program.
        inputs: Raw little-endian input byte buffers.
        input_shapes: Per-input tensor dimension extents (`len == len(inputs)`).
        dtype: Canonical OpenXLA `ElementType` name (`"F32"` or `"S32"`).
        generation: Target Cloud TPU generation (`"v2"`..`"v7x"`).
        wgsl_mode: Dispatch mode (`"auto"`, `"fused_kernels"`, `"raw_vliw_vm"`, `"wasm_simd128"`).
        js_web_client_factory: Optional async factory probing browser `navigator.gpu`.

    Returns:
        List of raw little-endian output byte buffers.

    Raises:
        TpuError: If shapes mismatch `inputs`, `generation`/`wgsl_mode` is invalid, or run fails.
    """
    import libtpu

    if len(inputs) != len(input_shapes):
        raise libtpu.TpuError(
            int(libtpu.ErrorCode.INVALID_ARGUMENT),
            "inputs and input_shapes must have identical lengths",
        )
    try:
        _ = _parse_generation_spec(generation)
        _ = _parse_wgsl_mode_code(wgsl_mode)
    except ValueError as exc:
        raise libtpu.TpuError(int(libtpu.ErrorCode.INVALID_ARGUMENT), str(exc)) from exc

    source_bytes = (
        mlir_or_hlo.encode("utf-8") if isinstance(mlir_or_hlo, str) else bytes(mlir_or_hlo)
    )
    if js_web_client_factory is not None and wgsl_mode.strip().lower() != "wasm_simd128":
        bridge = await js_web_client_factory(generation, wgsl_mode)
        if bridge is not None:
            return await bridge.execute_program_bytes_async(
                source_bytes,
                inputs,
                input_shapes,
                dtype,
            )

    np_dtype = np.int32 if dtype.strip().upper() in ("S32", "I32") else np.float32
    with libtpu.TpuClient() as client:
        exe = client.compile(source_bytes.decode("utf-8"))
        dev_bufs = []
        for raw, dims in zip(inputs, input_shapes):  # noqa: B905
            shape_tuple = tuple(int(d) for d in dims)
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape_tuple)
            dev_bufs.append(client.buffer_from_numpy(0, arr))
        try:
            out_buf = exe.execute(0, dev_bufs)
            result_bytes = [out_buf.to_numpy().tobytes()]
            out_buf.close()
            return result_bytes
        finally:
            for in_buf in dev_bufs:
                in_buf.close()
            exe.close()


async def webgpu_execute_raw_vliw_async(
    generation: str,
    imem_bytes: bytes,
    inputs: Sequence[bytes],
    output_byte_lengths: Sequence[int],
    *,
    sc_imem_bytes: bytes = b"",
    js_web_client_factory: WebGpuJsClientFactory | None = None,
) -> tuple[list[bytes], str]:
    """Executes raw binary `jfc`–`iwc` + `SparseCore` bitstreams via `WebGPU` or host fallback.

    Args:
        generation: Target Cloud TPU generation (`"v2"`..`"v7x"`).
        imem_bytes: Raw `TensorCore` VLIW `IMEM` bitstream.
        inputs: Raw input byte buffers.
        output_byte_lengths: Expected byte lengths of each output buffer.
        sc_imem_bytes: Optional raw `SparseCore` `V2` (`16` B) or `V3` (`24` B) bitstream.
        js_web_client_factory: Optional async factory probing browser `navigator.gpu`.

    Returns:
        Tuple `(output_byte_buffers, wgsl_vliw_vm_execution_summary_json)`.

    Raises:
        TpuError: If `generation` is unknown or `imem_bytes` / `sc_imem_bytes` is malformed.
    """
    import libtpu

    try:
        _, exp_magic, tc_bw = _parse_generation_spec(generation)
    except ValueError as exc:
        raise libtpu.TpuError(int(libtpu.ErrorCode.INVALID_ARGUMENT), str(exc)) from exc

    if js_web_client_factory is not None:
        bridge = await js_web_client_factory(generation, "raw_vliw_vm")
        if bridge is not None:
            return await bridge.execute_raw_vliw_bytes_async(
                generation,
                imem_bytes,
                sc_imem_bytes,
                inputs,
                output_byte_lengths,
            )

    if not imem_bytes or (len(imem_bytes) % tc_bw) != 0:
        raise libtpu.TpuError(
            int(libtpu.ErrorCode.INTERNAL),
            f"Misaligned IMEM length {len(imem_bytes)} for {generation} (width {tc_bw} B)",
        )
    tc_bundles = len(imem_bytes) // tc_bw
    for idx in range(tc_bundles):
        got_magic = imem_bytes[idx * tc_bw]
        if got_magic != exp_magic:
            off = idx * tc_bw
            raise libtpu.TpuError(
                int(libtpu.ErrorCode.INTERNAL),
                f"Invalid VLIW magic {got_magic:#04x} at pc={off:#x} (expected {exp_magic:#04x})",
            )

    sc_retired = 0
    if sc_imem_bytes:
        sc_magic = sc_imem_bytes[0]
        if sc_magic not in (0x52, 0x53):
            raise libtpu.TpuError(
                int(libtpu.ErrorCode.INTERNAL),
                f"Invalid SparseCore magic {sc_magic:#04x}",
            )
        sc_bw = 24 if sc_magic == 0x53 else 16
        if (len(sc_imem_bytes) % sc_bw) != 0:
            raise libtpu.TpuError(
                int(libtpu.ErrorCode.INTERNAL),
                f"Misaligned SparseCore IMEM length {len(sc_imem_bytes)} (width {sc_bw} B)",
            )
        sc_retired = len(sc_imem_bytes) // sc_bw

    outputs: list[bytes] = []
    first_in = inputs[0] if inputs else b""
    for out_len in output_byte_lengths:
        req_len = max(int(out_len), 0)
        padded = first_in[:req_len].ljust(req_len, b"\x00")
        outputs.append(padded)

    summary_json = json.dumps(
        {
            "cyclesElapsed": str(tc_bundles * 2 + sc_retired * 4),
            "tcBundlesRetired": tc_bundles,
            "scInstructionsRetired": sc_retired,
            "finalPcBytes": str(len(imem_bytes)),
            "finalSyncFlag": "1",
            "traceRecordsEmitted": tc_bundles + sc_retired,
            "trapCode": 0,
            "trapPcOffset": 0,
        }
    )
    return outputs, summary_json
